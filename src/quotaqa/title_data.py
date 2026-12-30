"""Raw title-selection examples and overlap control for the 3B readers."""

import json
import re
from collections import Counter
from pathlib import Path

from .qnli import digest, norm
from .titles import messages, parse, target

SEEDS = (90113, 90121, 90127, 90149)


def rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def grams(s):
    w = s.split()
    return {hash(tuple(w[i : i + 5])) for i in range(len(w) - 4)} if len(w) >= 12 else set()


class Block:
    def __init__(self):
        self.index = {}
        self.look = []
        self.exact = set()
        self.title = set()

    def add(self, v):
        n = norm(v)
        if n in self.exact:
            return
        self.exact.add(n)
        g = grams(n)
        i = len(self.look)
        self.look.append(len(g))
        for k in g:
            b = self.index.get(k)
            if b is None:
                self.index[k] = i
            elif isinstance(b, int):
                self.index[k] = [b, i]
            else:
                b.append(i)

    def check(self, v):
        n = norm(v)
        if n in self.exact:
            return "exact"
        g = grams(n)
        c = Counter()
        for k in g:
            b = self.index.get(k)
            if b is not None:
                if isinstance(b, int):
                    c[b] += 1
                else:
                    c.update(b)
        for i, p in c.items():
            if p * 2 >= min(len(g), self.look[i]):
                return "near"


def source(musique, hotpot):
    import pyarrow.parquet as pq

    for r in rows(musique):
        ps = [[v["title"], "Sentence 0: " + v["paragraph_text"]] for v in r["paragraphs"]]
        good = [i for i, v in enumerate(r["paragraphs"]) if v["is_supporting"]]
        yield dict(
            id=r["id"],
            q=r["question"],
            p=ps,
            gold=good,
            set="M",
            atoms=[t["id"] for t in r["question_decomposition"]],
        )
    for b in pq.ParquetFile(hotpot).iter_batches(500):
        for r in b.to_pylist():
            ps = [
                [t, "\n".join(f"Sentence {i}: {v}" for i, v in enumerate(s))]
                for t, s in zip(r["context"]["title"], r["context"]["sentences"])
            ]
            good = [j for j, (t, _) in enumerate(ps) if t in set(r["supporting_facts"]["title"])]
            yield dict(id=r["id"], q=r["question"], p=ps, gold=good, set="H")


def evaluate(items, ts, sysm):
    xs = []
    excl = {}
    for x in items:
        p = x["p"]
        n = 20 if x["set"] == "M" else 10
        if (
            len(p) != n
            or len({norm(t) for t, s in p}) != n
            or any("\n" in t or not norm(t) for t, s in p)
        ):
            excl[x["id"]] = "title_or_count"
            continue
        assert len(x["gold"]) in ((2, 3, 4) if n == 20 else (2,))
        x["budget"] = {}
        xs.append(x)

    for m, (tok, render) in ts.items():
        for i in range(0, len(xs), 128):
            sub = xs[i : i + 128]

            def lengths(ss):
                return [len(z.ids) for z in tok.encode_batch(ss, add_special_tokens=False)]

            ll = lengths([render(messages(sysm["O"], x, range(len(x["p"])))) for x in sub])
            ans = lengths([target([t for t, _ in x["p"]]) for x in sub])
            for x, prompt_size, h in zip(sub, ll, ans):
                x["budget"][m] = [prompt_size, h + 32]
                if prompt_size + h + 64 > 8192:
                    excl[x["id"]] = "over8192"
    return [x for x in xs if x["id"] not in excl], excl


def checkrow(row, ff, sysm):
    a, b, c = [x["content"] for x in row["messages"]]
    assert a == sysm["O"]
    q = b.split("\n\nInformation Sources:")[0][10:]
    p = re.split(r"\nParagraph \d+ \(", b)
    if len(p) != 11:
        return "structure"
    p = [i.split("):\nSentence 0: ", 1) for i in p[1:]]
    if any(len(u) != 2 for u in p):
        return "structure"
    if len({norm(t) for t, s in p}) != 10:
        return "titles"
    if any(norm(t) in ff.title for t, s in p):
        return "shared_support_title"
    conflict = ff.check(q)
    if conflict:
        return "q_" + conflict
    for t, s in p:
        conflict = ff.check(re.sub(r"\nSentence \d+: ", " ", s))
        if conflict:
            return "p_" + conflict
    parsed = parse(c, [t for t, s in p], True)
    if len(parsed[0]) != 2 or not parsed[1]:
        return "training_format"


def training(shards, ts, sysm, ev):
    """Filter and rank ten public training shards using held-out titles and text."""
    import pyarrow.parquet as pq

    ff = Block()
    for x in ev:
        ff.add(x["q"])
        for j, (t, s) in enumerate(x["p"]):
            if j in x["gold"]:
                ff.title.add(norm(t))
            ff.add(re.sub(r"(^|\n)Sentence \d+: ", " ", s))
    fs = list(shards)
    ids = [i for f in fs for i in pq.read_table(f, columns=["source_id"])["source_id"].to_pylist()]
    assert len(set(ids)) == len(ids) == 90447
    ranks = {s: sorted(ids, key=lambda i: digest([s, i]))[:6200] for s in SEEDS}
    pool = set().union(*ranks.values())
    eligible = {}
    excl = {}
    lengths = {}
    for f in fs:
        for b in pq.ParquetFile(f).iter_batches(256, columns=["source_id", "messages"]):
            rs = []
            for r in b.to_pylist():
                i = r["source_id"]
                if i not in pool:
                    continue
                cause = checkrow(r, ff, sysm)
                if cause:
                    excl[i] = cause
                    continue
                rs.append(r)
            if not rs:
                continue
            for m, (tk, render) in ts.items():
                prompts = tk.encode_batch(
                    [render(r["messages"][:2]) for r in rs], add_special_tokens=False
                )
                targets = tk.encode_batch(
                    [r["messages"][2]["content"] for r in rs], add_special_tokens=False
                )
                for r, p, t in zip(rs, prompts, targets):
                    i = r["source_id"]
                    n = len(p.ids) + len(t.ids) + 1
                    lengths.setdefault(i, {})[m] = n
                    if n > 4096:
                        excl[i] = "length"
            for r in rs:
                if r["source_id"] not in excl:
                    eligible[r["source_id"]] = r["messages"]
    assert len(eligible) + len(excl) == len(pool)
    plans = {s: [i for i in ranks[s] if i in eligible][:1536] for s in SEEDS}
    assert all(len(v) == 1536 for v in plans.values())
    ids = sorted(set().union(*plans.values()))
    return [dict(id=i, msg=eligible[i], length=lengths[i]) for i in ids], plans, excl


def batches(training_rows, plans, seed):
    by_id = {x["id"]: x["msg"] for x in training_rows}
    ids = plans[seed]
    for j in range(0, len(ids), 8):
        yield [dict(prompt=by_id[i][:2], goal=by_id[i][2]["content"]) for i in ids[j : j + 8]]
