"""Deterministic training groups and randomization schedules. The item indices here are local."""

import hashlib
import itertools
from random import Random

STEPS = 192
NSTEP = 192
SIZE = 192
LENS = (4, 6, 8)


def color(r, x, y):
    """Edge color 4-regular bipartite multigraph. Preserve item ID and both orders across F,U."""
    right = {k: i for i, row in enumerate(y) for k in row}
    left = [r.sample(row, 4) for row in x]
    out = {}
    for c in range(4):
        match = {}

        def visit(i, seen):
            for k in left[i]:
                j = right[k]
                if j in seen:
                    continue
                seen.add(j)
                if j not in match or visit(match[j][0], seen):
                    match[j] = (i, k)
                    return True
            return False

        for i in r.sample(range(8), 8):
            assert visit(i, set())
        for i, k in match.values():
            out[k] = c
            left[i].remove(k)
    assert len(out) == 32
    return out


def plans(d, seed):
    y = [x["y"] for x in d["rows"]]
    bins = [[i for i in d["fit"] if y[i] == j] for j in [0, 1]]
    r = Random(seed)
    out = {"F": [], "U": []}
    for step in range(STEPS):
        n, p = [r.sample(ls, 16) for ls in bins]
        mixed = r.sample(n + p, 32)
        u = [mixed[i : i + 4] for i in range(0, 32, 4)]
        f = [r.sample(p[i : i + 2] + n[i : i + 2], 4) for i in range(0, 16, 2)]
        # Three independent colorings. Each slot permutation is uniform conditional on the groups.
        pos, display, tag = [color(r, f, u) for _ in range(3)]
        for a, group in [("F", f), ("U", u)]:
            one = []
            for row in group:
                idx = sorted(row, key=display.get)
                one.append(
                    dict(
                        idx=idx,
                        letters="".join("ABCD"[tag[k]] for k in idx),
                        order=sorted(range(4), key=lambda j: pos[idx[j]]),
                    )
                )
            out[a].append(one)
    swaps = set(Random(seed + 41351).sample(range(STEPS), 48))
    out["M"] = [out["F" if i in swaps else "U"][i] for i in range(STEPS)]

    order = sorted(swaps) + sorted(
        set(range(192)) - swaps,
        key=lambda i: hashlib.sha256(("acl-q4-v1|%s|%d" % (seed, i)).encode("ascii")).hexdigest(),
    )
    for arm, n in zip(["M50", "M75", "M90", "M95"], [96, 144, 173, 182]):
        mask = set(order[:n])
        out[arm] = [out["F" if i in mask else "U"][i] for i in range(STEPS)]
    out["M25"] = out.pop("M")
    return out


def hx(*a):
    return hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()


def perm(key, id, vs):
    return sorted(vs, key=lambda i: hx(key, id, i))


def views(i):
    paired = perm("rev2-column", i, range(10))
    names = perm("rev2-letter", i, range(5))
    order = perm("rev2-order", i, range(5))

    def view(ab):
        mask = [int(hx("rev2-bit", i, ab, j)[0], 16) % 2 for j in range(5)]

        def group(b):
            row = [paired[j + 5 * (b ^ mask[j])] for j in range(5)]
            return [row, [row[j] for j in names], [row[j] for j in order]]

        return [group(b) for b in (0, 1)]

    return [view(j) for j in [0, 1]]


def lengths(bank):
    rng = Random(712035)
    items = [j for row in bank["main"] for j in row["idx"]]
    assert len(set(items)) == 1580
    rng.shuffle(items)
    result = []
    for i in range(SIZE):
        idx = items[8 * i : 8 * i + 8]
        names = "".join(rng.sample("ABCD", 4) + rng.sample("EF", 2) + rng.sample("GH", 2))
        o = rng.sample(range(4), 4)
        u = rng.sample(range(4, 6), 2)
        v = rng.sample(range(6, 8), 2)
        rec = {}
        for n, order in [(4, o), (6, u + o), (8, v + u + o)]:
            # Random nested order of the first n-2 bits. Hold the nearest bit fixed within a sweep.
            perm = rng.sample(range(n - 2), n - 2)
            pre = [
                [int(j in perm[:k]) for j in range(n - 2)] + [b]
                for b in range(2)
                for k in range(n - 1)
            ]
            rec[str(n)] = dict(idx=idx[:n], letters=names[:n], order=order, pre=pre)
        result.append(rec)
    return result


SYS = "Judge each item independently. Any number of the listed items may be true, including zero or all. Follow the requested ID order. Reply only with space-separated ID=0 or ID=1 pairs. 1 means true and 0 means false."


def make(q, v, y, src, dst, letters):
    body = (
        q
        + "\nItems:\n"
        + "\n".join(letters[j] + ": " + v[j] for j in src)
        + "\nOutput order: "
        + " ".join(letters[j] for j in dst)
    )
    goal = " ".join(letters[j] + "=" + str(y[j]) for j in dst)
    return dict(
        prompt=[dict(role="system", content=SYS), dict(role="user", content=body)],
        goal=goal,
        names=[letters[j] for j in dst],
        gold=[y[j] for j in dst],
        dst=dst,
    )


def plan(data, seed, arm):
    rng = Random(seed)
    nat = data["nat"]
    pool = data["fit"]
    result = []
    bins = Random(seed + 172453)
    queue = []
    for _ in range(NSTEP):
        batch = []
        if arm == "N":
            for x in rng.sample(nat, 8):
                y = x["y"]
                v = x["v"]
                n = len(y)
                batch.append(
                    dict(
                        id=x["id"],
                        sel=list(range(n)),
                        **make(
                            x["q"],
                            v,
                            y,
                            rng.sample(range(n), n),
                            rng.sample(range(n), n),
                            rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ"[:n], n),
                        ),
                    )
                )
        else:
            for x in rng.sample(pool, 4):
                if not queue:
                    queue = [0] + [1] * 4 + [2] * 3
                    bins.shuffle(queue)
                z = queue.pop()
                k = {"F": 2, "V": 1, "B": z}[arm]
                y = x["y"]
                v = x["v"]
                p, h = [rng.sample([i for i, c in enumerate(y) if c == bit], 4) for bit in (1, 0)]
                st = [p[:k] + h[: 4 - k], p[k:] + h[4 - k :]]
                if rng.random() < 0.5:
                    st.reverse()
                for sel in st:
                    src = rng.sample(range(4), 4)
                    dst = rng.sample(range(4), 4)
                    letters = rng.sample("ABCD", 4)
                    batch.append(
                        dict(
                            id=x["id"],
                            sel=sel,
                            **make(
                                x["q"], [v[i] for i in sel], [y[i] for i in sel], src, dst, letters
                            ),
                        )
                    )
        result.append(batch)
    return result


def orders(b, full):
    seq = b["order"]
    cyc = [seq[i:] + seq[:i] for i in range(4)]
    return cyc + (
        [list(x) for x in itertools.permutations(seq) if list(x) not in cyc] if full else []
    )


def multirc_requests(d, small=False):
    for x in d["probe"] if small else d["orig"]:
        a = x["dst"]
        for j in range(len(a)):
            u = x["id"] + "_" + str(j)
            yield dict(
                id=u,
                orig=u,
                t="O",
                j=j,
                **make(x["q"], x["v"], x["y"], x["src"], a[j:] + a[:j], x["letters"]),
            )
