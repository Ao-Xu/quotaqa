"""Group overlapping BoolQ items before splitting disjoint training pools."""

from collections import Counter, defaultdict
from random import Random

from .qnli import norm


def grams(t):
    w = norm(t).split()
    return set(zip(*(w[i:] for i in range(5))))


def groups(d):
    p = {i: i for i in d["fit"]}
    idx = defaultdict(list)
    sz = {}

    def get(i):
        while p[i] != i:
            i = p[i]
        return i

    exact = {}
    for i in d["fit"]:
        row = d["rows"][i]
        g = grams(row["p"])
        sz[i] = len(g)
        for k in ("q", "p", "title"):
            p[get(i)] = get(exact.setdefault((k, norm(row[k])), i))
        for j, n in Counter(j for t in g for j in idx[t]).items():
            if n * 2 >= min(sz[i], sz[j]):
                p[get(i)] = get(j)
        for t in g:
            idx[t].append(i)
    sets = defaultdict(list)
    for k in p:
        sets[get(k)].append(k)
    return list(sets.values())


def partition(d, cc, seed):
    cc = list(cc)
    rng = Random(seed)
    rng.shuffle(cc)
    pools = [[], []]
    counts = [[0, 0], [0, 0]]
    for ids in sorted(cc, key=len, reverse=True):
        y = [d["rows"][i]["y"] for i in ids]
        cost = [sum(y.count(j) * (2 * w[j] + y.count(j)) for j in (0, 1)) for w in counts]
        k = rng.choice([j for j, c in enumerate(cost) if c == min(cost)])
        pools[k].extend(ids)
        for j in [0, 1]:
            counts[k][j] += y.count(j)
    return dict(zip("AB", pools))
