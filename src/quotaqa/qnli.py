"""Rebuild QNLI panels and step-matched training schedules from public Parquet files."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random

SEEDS = (92003, 92009, 92033, 92041, 92051, 92077)
LENS = (4, 8, 12)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def assign(col_ones, k, rng):
    # Havel-Hakimi construction with tied priorities randomized.
    order = list(range(4))
    rng.shuffle(order)
    order.sort(key=lambda j: -col_ones[j])
    a = [[0] * 4 for _ in range(8)]
    for c in order:
        inds = list(range(8))
        rng.shuffle(inds)
        inds.sort(key=lambda i: sum(a[i]))
        for i in inds[: col_ones[c]]:
            a[i][c] = 1
    assert [sum(row) for row in a] == [k] * 8
    assert tuple(map(sum, zip(*a))) == tuple(col_ones)
    return a


def allocate(rows, k, rng, fixed):
    # Each input cell is (unique_exposure_id, binary_target). Rows are native requests.
    # Fixed and random reuse the original slot. Within each target-slot cell shuffle without replacement.
    assert len(rows) == 8 and all(len(row) == 4 for row in rows)
    st = list(zip(*rows))
    assert sum(x[1] for col in st for x in col) == 8 * k
    z = assign([sum(x[1] for x in col) for col in st], k, rng)
    b = [[None] * 4 for _ in range(8)]
    for j, col in enumerate(st):
        cells = list(col)
        rng.shuffle(cells)
        pools = [[x for x in cells if x[1] == v] for v in (0, 1)]
        for i in range(8):
            b[i][j] = pools[z[i][j]].pop() if fixed else cells[i]
    assert [Counter(c) for c in zip(*rows)] == [Counter(c) for c in zip(*b)]
    if fixed:
        assert {sum(y for x, y in row) for row in b} == {k}
    return b


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def h(x):
    return hashlib.sha256(x).hexdigest()


def uid(s):
    return h(("quota-plan-v1|" + str(s)).encode())


def grams(z):
    s = z.split()
    return {" ".join(s[i : i + 5]) for i in range(len(s) - 4)} if len(s) >= 12 else set()


class Filter:
    def __init__(self):
        self.exact = set()
        self.index = defaultdict(list)
        self.lens = []

    def add(self, z):
        n = norm(z)
        if n in self.exact:
            return
        self.exact.add(n)
        g = grams(n)
        for v in g:
            self.index[v].append(len(self.lens))
        self.lens.append(len(g))

    def hit(self, n):
        if n in self.exact:
            return "exact"
        g = grams(n)
        cs = Counter(i for v in g for i in self.index.get(v, ()))
        for i, c in cs.items():
            if 2 * c >= min(len(g), self.lens[i]):
                return "near"


def arms(s):
    return "FNU" if s in SEEDS[:4] else "FN"


def answer(bits):
    return "".join(f"Answer[{j}]: The answer is {b}.\n" for j, b in enumerate(bits))


def truth(d, ids):
    return [d["rows"][i][2] for i in ids]


def tests(d):
    for i, ix in enumerate(d["dev"]):
        for r in range(4):
            yield i * 4 + r, ix[r:] + ix[:r]


def plans(d, s):
    bins = defaultdict(list)
    for i, ids in enumerate(d["fit"]):
        bins[sum(truth(d, ids))].append(i)
    out = {a: [] for a in arms(s)}
    chosen = [
        sorted(bins[i], key=lambda j: digest([s, d["names"][j]]))[:n]
        for i, n in enumerate((110, 368, 580, 368, 110))
    ]
    pairs = (
        list(zip(chosen[0], chosen[4]))
        + list(zip(chosen[1], chosen[3]))
        + list(zip(chosen[2][::2], chosen[2][1::2]))
    )
    assert len(pairs) == 768
    rng = Random(s)
    rng.shuffle(pairs)
    for k in range(0, 768, 4):
        seq = [d["fit"][i] for p in pairs[k : k + 4] for i in p]
        rng.shuffle(seq)
        out["N"].append(seq)
        grid = [[(i, d["rows"][i][2]) for i in row] for row in seq]
        for a in out:
            if a != "N":
                out[a].append(
                    [
                        [i for i, y in row]
                        for row in allocate(grid, 2, Random(f"{s}/{k}/{a}"), a == "F")
                    ]
                )
    return out


def sign(d, plan):
    hist = Counter()
    exp = []
    dup = Counter()
    for step in plan:
        assert len(step) == 8 and all(len(x) == 4 for x in step)
        exp.append([sorted(col) for col in zip(*step)])
        assert sum(sum(truth(d, x)) for x in step) == 16
        for x in step:
            hist[str(sum(truth(d, x)))] += 1
            for j in [0, 1, 3]:
                dup[str(j)] += int(len({d["rows"][i][j] for i in x}) < 4)
    return dict(exposure=digest(exp), hist=hist, duplicates=dup, plan=digest(plan))


def texts(d, ids, swap=False):
    p = d["prefix"]
    if swap:
        z = "0 if the corresponding sentence contains the answer to the question, or 1 if it does not."
        assert p.count(z) == 1
        p = p.replace(
            z,
            "1 if the corresponding sentence contains the answer to the question, or 0 if it does not.",
        )
    return [
        dict(
            role="user",
            content=p
            + "\n".join(
                f"Question[{j}]: {d['rows'][i][0]}\nSentence[{j}]: {d['rows'][i][1]}"
                for j, i in enumerate(ids)
            ),
        )
    ]


def rotate(ids, r):
    return ids[r:] + ids[:r]


def panels(d):
    for n in LENS:
        sel = [g[-n:] for g in d["probe"]]
        yield "p" + str(n), sel, False
        yield "s" + str(n), sel, True
        if n == 8:
            yield "r8", [rotate(g, r) for r in range(1, 8) for g in sel], False
    yield "b4", [rotate(g, r) for r in range(4) for g in d["dev"]], False


def histories(h, n, i):
    return h[str(n)][i] if n == 12 else h[str(n)]


def paths():
    # Each of eight nested paths from all-zero to all-one, balanced in most recent label for counts 1..10.
    def one(i, t):
        rng = Random(f"cf-c12-v1/{i}/{t}")
        perm = list(range(10))
        rng.shuffle(perm)
        perm = [10] + perm if t < 4 else perm + [10]
        return [[int(c in perm[:k]) for c in range(11)] for k in range(12)]

    return dict(
        {
            "4": [list(b) for b in product([0, 1], repeat=3)],
            "8": [list(b) for b in product([0, 1], repeat=7)],
        },
        **{"12": [[row for t in range(8) for row in one(i, t)] for i in range(192)]},
    )


def quota_plans(d, seed, q):
    if q not in (1, 3):
        raise ValueError("Use plans() for two positives.")
    rng = Random(f"c-sample-v1/{seed}/{q}")
    pools = {
        (j, y): [i for i in col if d["rows"][i][2] == y]
        for j, col in enumerate(zip(*d["fit"]))
        for y in [0, 1]
    }
    if min(map(len, pools.values())) < 8:
        raise ValueError("Too few examples per slot and class")
    bag = {k: [] for k in pools}
    positive = [j for (j, y), a in pools.items() if y == 1 for i in a]
    result = {"F": [], "U": []}
    for t in range(192):
        for attempt in range(10000):
            margins = Counter(rng.sample(positive, 8 * q))
            if max(margins.values()) <= 8:
                break
        else:
            raise ValueError("Infeasible margins")
        # No exact duplicate question or sentence in an update. Shuffle once per pass through a slot-by-label stratum.
        used = set()
        cols = []
        for j in range(4):
            col = []
            for w in range(8):
                y = int(w < margins[j])
                key = j, y
                b = bag[key]
                for attempt in range(10000):
                    if not b:
                        b.extend(pools[key])
                        rng.shuffle(b)
                    i = b.pop()
                    a, c = d["rows"][i][:2]
                    if a in used or c in used:
                        continue
                    break
                else:
                    raise ValueError("Insufficient distinct questions and sentences")
                used.update((a, c))
                col.append((i, y))
            cols.append(col)
        grid = list(zip(*cols))
        for a in result:
            step = allocate(grid, q, Random(f"c-arrange-v1/{seed}/{q}/{a}/{t}"), a == "F")
            result[a].append([[i for i, y in row] for row in step])
    return result


def quota_sign(d, pl, q):
    hist = Counter()
    exp = []
    one = []
    ids = []
    words = [0] * 4
    for step in pl:
        assert len(step) == 8 and all(len(x) == 4 for x in step)
        cols = [sorted(col) for col in zip(*step)]
        exp.append(cols)
        sums = [sum(truth(d, c)) for c in cols]
        assert sum(sums) == 8 * q
        one.append(sums)
        for row in step:
            ids.extend(row)
            hist[str(sum(truth(d, row)))] += 1
            for j, i in enumerate(row):
                words[j] += sum(len(x.split()) for x in d["rows"][i][:2])
    return dict(
        exposure=digest(exp),
        hist=hist,
        unique=len(set(ids)),
        repeat_count=len(ids) - len(set(ids)),
        per_slot_ones=list(map(sum, zip(*one))),
        margin_levels=[len(set(c)) for c in zip(*one)],
        word_totals=words,
        plan=digest(pl),
    )


def load_data(directory, excluded=()):
    """Construct native, development, mechanism and fresh holdout panels."""
    import pyarrow.parquet as pq

    D = Path(directory)
    older = {norm(x) for x in excluded}
    tr = {
        (norm(x["question"]), norm(x["sentence"]), x["label"]): x["idx"]
        for x in pq.read_table(D / "qtrain.parquet").to_pylist()
    }
    dev = pq.read_table(D / "qdev.parquet", columns=["question", "sentence", "idx"]).to_pylist()
    ff = Filter()
    chosen = []
    uq = set()
    us = set()
    audit = Counter()
    for r in sorted(dev, key=lambda r: uid(r["idx"])):
        q, t = r["question"], r["sentence"]
        n = norm(q)
        u = norm(t)
        ff.add(q)
        ff.add(t)
        if n in older or u in older:
            audit["prior_exact"] += 1
            continue
        if n in uq or u in us:
            continue
        uq.add(n)
        us.add(u)
        chosen.append([q, t, r["idx"]])
    audit["dev_clean"] = len(chosen)
    assert len(chosen) >= 3072
    chosen = chosen[:3072]
    rows = []
    fit = []
    names = []
    prefixes = set()
    for f in ["b0", "b1"]:
        j = -1
        for batch in pq.ParquetFile(D / (f + ".parquet")).iter_batches(
            512, columns=["task", "batch_size", "input", "output"]
        ):
            for r in batch.to_pylist():
                j += 1
                if r["task"] != "QNLI" or r["batch_size"] != 4:
                    continue
                p = r["input"].split("Question[0]: ", 1)[0]
                prefixes.add(p)
                v = re.findall(
                    r"Question\[(\d)\]: (.*?)\nSentence\[\1\]: (.*?)(?=\nQuestion\[\d\]: |$)",
                    r["input"][len(p) :],
                    flags=re.S,
                )
                ys = [
                    int(x)
                    for x in re.findall(r"Answer\[\d+\]: The answer is ([01])\.", r["output"])
                ]
                assert len(v) == len(ys) == 4 and answer(ys).strip() == r["output"].strip()
                x = [(norm(q), norm(t), y) for (_, q, t), y in zip(v, ys)]
                e = next((ff.hit(n) for a, b, _ in x for n in [a, b] if ff.hit(n)), None)
                name = f"{f}/{j}"
                if e:
                    audit[e] += 1
                    continue
                ids = list(range(len(rows), len(rows) + 4))
                for z, (_, q, t) in zip(x, v):
                    rows.append([q, t, z[2], tr[z]])
                assert texts(dict(prefix=p, rows=rows), ids)[0]["content"] == r["input"]
                fit.append(ids)
                names.append(name)
    assert len(prefixes) == 1
    n = len(rows)
    dev_ids = [list(range(i, i + 4)) for i in range(n, n + 3072, 4)]
    devlabels = {
        r["idx"]: r["label"]
        for r in pq.read_table(D / "qdev.parquet", columns=["idx", "label"]).to_pylist()
    }
    rows.extend([q, t, devlabels[idx], idx] for q, t, idx in chosen)

    for ids in fit:
        for i in ids:
            for field in rows[i][:2]:
                ff.add(field)
    candidates = pq.read_table(D / "qtrain.parquet").to_pylist()

    def select(salt, count, width):
        start = len(rows)
        for row in sorted(candidates, key=lambda z: digest([salt, z["idx"]])):
            q, t = row["question"], row["sentence"]
            if ff.hit(norm(q)) or ff.hit(norm(t)):
                continue
            ff.add(q)
            ff.add(t)
            rows.append([q, t, row["label"], row["idx"]])
            if len(rows) == start + count * width:
                break
        if len(rows) != start + count * width:
            raise ValueError("Insufficient non-overlapping QNLI data")
        return [list(range(i, i + width)) for i in range(start, len(rows), width)]

    probe = select("C-probe-v1", 192, 12)
    fresh = select("RQ2-holdout-20261225-v1", 512, 4)
    return dict(
        rows=rows,
        fit=fit,
        names=names,
        dev=dev_ids,
        screening=dict(audit),
        probe=probe,
        fresh=fresh,
        prefix=next(iter(prefixes)),
    )
