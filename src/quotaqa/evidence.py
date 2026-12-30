"""Passage grouping, anchor selection and evidence edits for HotpotQA and SciQ."""

from .grouping import hx, perm
from .qnli import norm


def rotations(order):
    return [order[k:] + order[:k] for k in range(len(order))]


def clean(t):
    return " ".join(t.split())


def stream(m, s):
    return m + "_" + str(s)


def structural(r):
    c = r["context"]
    sf = r["supporting_facts"]
    ts = c["title"]
    s = set(sf["title"])
    q = norm(r["question"])
    if not (len(ts) == len(set(ts)) == 10 and len(s) == 2 and s.issubset(ts)):
        return "structure"
    if (
        not q
        or not all(clean(t) for t in ts)
        or not all(clean(" ".join(t)) for t in c["sentences"])
    ):
        return "empty"
    if len(sf["sent_id"]) != len(sf["title"]) or not all(
        0 <= i < len(c["sentences"][ts.index(t)]) for t, i in zip(sf["title"], sf["sent_id"])
    ):
        return "sentence_index"
    if len(set(clean(" ".join(x)) for x in c["sentences"])) != 10:
        return "duplicate_passage"


def fields(r):
    ts = r["context"]["title"]
    s = set(r["supporting_facts"]["title"])
    return [
        "[" + clean(t) + "] " + clean(" ".join(z)) for t, z in zip(ts, r["context"]["sentences"])
    ], [j for j, t in enumerate(ts) if t in s]


def hp(r):
    id = r["id"]
    v, ys = fields(r)
    p = perm("hp-test-group-v1", id, range(10))
    gs = [
        [perm("hp-eval-" + k, id, b) for k in ["display", "id", "output"]] for b in (p[:5], p[5:])
    ]
    a, o = perm("hp-anchor-v1", id, ys)
    b = int(a in p[5:])
    co = o in gs[b][0]
    cand = gs[1 - b if co else b][0]
    d = perm("hp-swap-v1", id, [i for i in cand if i not in ys])[0]
    u, other = (o, d) if co else (d, o)
    rlast = (gs[b][2].index(a) + 1) % 5
    idx = rotations(gs[b][2])[rlast]
    assert idx[4] == a
    gold = dict(
        id=id,
        ys=ys,
        title=[norm(t) for t in r["supporting_facts"]["title"]],
        kind=r["type"],
        a=a,
        o=o,
        b=b,
        co=co,
        z=1 + idx.index(o) if co else 0,
    )
    return (
        dict(id=id, q="Question: " + clean(r["question"]), v=v, g=gs),
        gold,
        dict(id=id, b=b, last=rlast, u=u, l=other),
    )


def group(id, ys, m, s):
    key = "hp-stream-" + stream(m, s) + "-"
    u = perm(key + "uniform", id, range(10))
    neg = perm(key + "fixed", id, [i for i in range(10) if i not in ys])
    a, b = perm(key + "positive", id, ys)
    f = [a] + neg[:4] + [b] + neg[4:]
    out = {k: [[], []] for k in "FU"}
    for what in ["display", "id", "output"]:
        left = perm(key + what, id, f[:5])
        right = perm(key + what, id, f[5:])
        pairs = []
        for i in left:
            j = next(j for j in right if (i in u[:5]) != (j in u[:5]))
            pairs.append([i, j])
            right.remove(j)
        for label, idx in zip("FU", [f, u]):
            for z in range(2):
                out[label][z].append(
                    [next(i for i in pair if i in idx[z * 5 : z * 5 + 5]) for pair in pairs]
                )
    return out


def fit(r, m, s):
    v, ys = fields(r)
    return dict(
        id=r["id"],
        q="Question: " + clean(r["question"]),
        v=v,
        y=[int(i in ys) for i in range(10)],
        kind=r["type"],
        **group(r["id"], ys, m, s),
    )


def sciq(records, keep):
    """Preserve original row IDs for deterministic answer shuffles."""
    ss = []
    labels = []
    for i, r in enumerate(records):
        if i not in keep:
            continue
        gold = clean(r["correct_answer"])
        txt = sorted([gold] + [clean(r["distractor" + str(j)]) for j in (1, 2, 3)])
        v = [txt[k] for k in perm("sq-display-v1", i, range(4))]
        q = (
            "Passage: "
            + clean(r["support"])
            + "\nQuestion: "
            + clean(r["question"])
            + "\nWhich one of the four choices is correct?"
        )
        ss.append(
            dict(
                id=i, q=q, v=v, g=[list(range(4)), list(range(4)), perm("sq-order-v1", i, range(4))]
            )
        )
        labels.append(dict(id=i, y=v.index(gold), cluster=hx(norm(r["support"]))))
    return ss, labels
