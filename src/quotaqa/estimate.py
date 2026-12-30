"""Numerical functions used for the reported predictions. All bootstrap draws resample whole units."""

import itertools

import numpy as np

B = 20000


def interval(x, level=0.95):
    a = (1 - level) / 2
    return np.quantile(x, [a, 1 - a], axis=0)


def summarize(v, bs, level=0.95):
    lo, hi = interval(bs, level)
    return dict(mean=float(v), lo=float(lo), hi=float(hi), level=level)


def bootstrap(values, cl=None, seed=982033):
    # rows = items. Keep all outcomes of a source cluster together, weight by item count.
    v = np.asarray(values, float)
    n = len(v)
    v = v.reshape(n, -1)
    labels = np.unique(np.arange(n) if cl is None else cl, return_inverse=True)[1]
    counts = np.bincount(labels)
    m = len(counts)
    sums = np.zeros((m, v.shape[1]))
    np.add.at(sums, labels, v)
    rng = np.random.default_rng(seed)
    for i in range(0, B, 500):
        q = min(B - i, 500)
        idx = rng.integers(m, size=(q, m))
        w = (
            np.bincount((idx + np.arange(q)[:, None] * m).ravel(), minlength=q * m)
            .reshape(q, m)
            .astype(float)
        )
        yield (w @ sums) / (w @ counts)[:, None]


def table(per, cl=None, level=0.95, seed=982033):
    v = np.stack(list(per.values()), axis=1)
    a = np.concatenate(list(bootstrap(v, cl, seed)))
    return {k: summarize(v[:, i].mean(), a[:, i], level) for i, k in enumerate(per)}


def sensitivity(mat, cl=None, level=0.95):
    # input [seed q,seed l,question]. Cross matching is within each family F vs U.
    p, r, n = mat.shape
    avg = mat.mean(-1)
    vals = avg.mean()
    loo = np.r_[(avg.sum() - avg.sum(1)) / ((p - 1) * r), (avg.sum() - avg.sum(0)) / (p * (r - 1))]
    rng = np.random.default_rng(29154)
    w = rng.multinomial(p, np.full(p, 1 / p), size=B) / p
    v = rng.multinomial(r, np.full(r, 1 / r), size=B) / r
    rep = np.concatenate(list(bootstrap(mat.transpose(2, 0, 1), cl, seed=442136))).reshape(B, p, r)
    both = (rep * w[:, :, None] * v[:, None, :]).sum((1, 2))
    return dict(
        average=vals,
        minimum=avg.min(),
        maximum=avg.max(),
        positive=int((avg > 0).sum()),
        pairs=p * r,
        matched=np.diag(avg).mean(),
        min_loo=loo.min(),
        max_loo=loo.max(),
        paired_seed_resample_lo=interval(both, level)[0],
        paired_seed_resample_hi=interval(both, level)[1],
        level=level,
    )


def unroll(gaps):
    # Last two axes in input are left rotation and output position. Match by item.
    return np.stack([np.roll(gaps[..., r, :], r, axis=-1) for r in range(gaps.shape[-2])], axis=-2)


def err(gaps, y):
    return ((unroll(gaps) > 0) != y[..., None, :]).astype("f8")


def center(x):
    return x - x.mean(-2, keepdims=True)


def dot(q, l):
    return np.einsum("airo,biro->abi", q, l, optimize=True) / (q.shape[-1] * q.shape[-2]) * 100


def measure(q, l, cl, level=0.95):
    # [condition(F or dose,U), seed, unit, rotation, item], error = 0/1
    qq, ll = center(q), center(l)
    ff, uu, fu, uf = dot(qq[0], ll[0]), dot(qq[1], ll[1]), dot(qq[0], ll[1]), dot(qq[1], ll[0])
    tq, tl = qq[0] - qq[1], ll[0] - ll[1]
    pair = (ff + uu - fu - uf) / 2
    assert np.allclose(pair, dot(tq, tl) / 2)
    rho = (
        pair.mean(-1)
        * 0.02
        / np.sqrt((tq**2).mean((1, 2, 3))[:, None] * (tl**2).mean((1, 2, 3))[None, :])
    )

    def m(a):
        return a.mean((0, 1))

    delta = ff - uu
    raw = dot(q[0], l[0]) - dot(q[1], l[1])
    prod = 100 * (q[0].mean() * l[0].mean() - q[1].mean() * l[1].mean())
    est = table(
        dict(
            T=m(delta),
            paired=m(pair),
            H_FF=m(ff),
            H_UU=m(uu),
            H_FU=m(fu),
            H_UF=m(uf),
            shared_delta=m(raw),
        ),
        cl,
        level,
    )
    return (
        dict(
            **est,
            T_seeds=sensitivity(delta, cl, level),
            paired_seeds=sensitivity(pair, cl, 0.95),
            rho=float(rho.mean()),
            individual_product=prod,
            across_items=raw.mean() - prod - delta.mean(),
            q_acc=100 * (1 - q.mean((1, 2, 3, 4))),
            l_acc=100 * (1 - l.mean((1, 2, 3, 4))),
        ),
        delta,
        pair,
    )


def supports(x, y):
    return np.take_along_axis(x, y[None, :, None, None, :], axis=-1)


def costs(q, l, y):
    # [seed,question,layout,rotation,passage]. Average two gold passages.
    qm = (supports(q, y) <= 0).astype("f8")
    lm = (supports(l, y) <= 0).astype("f8")
    q0 = qm.mean(3)
    l0 = lm.mean(3)

    def dotg(a, b):
        return (a[:, None] * b[None, :]).mean(tuple(range(3, a.ndim + 1))) * 100

    shared = dotg(q0, l0)
    ind = dotg(q0, l0[:, :, ::-1])
    both = dotg(qm, lm)
    sameorder = dotg(qm, lm[:, :, ::-1])
    assert np.allclose(
        shared - ind, dotg(q0[:, :, 0] - q0[:, :, 1], l0[:, :, 0] - l0[:, :, 1]) * 0.5
    )
    assert np.array_equal(qm.mean(2), qm[:, :, ::-1].mean(2)) and np.array_equal(
        lm.mean(2), lm[:, :, ::-1].mean(2)
    )
    return dict(
        shared=shared,
        ind=ind,
        G=shared - ind,
        shared_both=both,
        ind_shared_order=sameorder,
        G_shared_order=both - sameorder,
        order_shared_group=both - shared,
        order_ind_group=sameorder - ind,
    )


def top_prob(scores, y):
    # A success requires both positives and no negatives above their lower score.
    # If the second score ties multiple candidates, average over uniform tie-breaking.
    n = len(y)
    ix = np.arange(n)
    z0 = scores[ix, :, :, y[:, 0]]
    z1 = scores[ix, :, :, y[:, 1]]
    t = np.minimum(z0, z1)
    m = (scores > t[..., None]).sum(-1)
    b = (scores == t[..., None]).sum(-1)
    equal = z0 == z1
    return (m == (~equal).astype(int)) * np.where(equal, 2 / np.maximum(1, b * (b - 1)), 1 / b)


def top(q, l, y):
    # Sum uncalibrated signed margins, enumerate 25 answer-order pairs and 16 seed pairs.
    n = len(y)
    arr = np.empty((2, 2, len(q), len(l), n))
    for u, v, i, j in itertools.product(range(2), range(2), range(len(q)), range(len(l))):
        scores = q[i, :, u, :, None, :] + l[j, :, v, None, :, :]
        arr[u, v, i, j] = 100 * top_prob(scores, y).mean((1, 2))
    sh = (arr[0, 0] + arr[1, 1]) / 2
    ind = (arr[0, 1] + arr[1, 0]) / 2
    return dict(top_shared=sh, top_ind=ind, top_gain=ind - sh)


def curves(g, n, gold):
    # ns x 192 x (n self + 2*(n-1) forced), bit b=0 first then b=1.
    u = g[..., :n] > 0
    v = (g[..., n:] > 0).reshape(len(g), len(gold), 2, n - 1).astype(float)
    cond = {}
    for b in (0, 1):
        for k in range(n - 1):
            cond[f"yes_b{b}_total{k + b}"] = v[:, :, b, k]
    # common changes 1->2 ... n-3->n-2 can hold either bit fixed
    diff = -np.diff(v, axis=-1)
    waves = {}
    for b in (0, 1):
        for k in range(n - 2):
            waves[f"drop_b{b}_to{k + b + 1}"] = diff[:, :, b, k]
    for count in range(2, n - 1):
        waves[f"drop_to{count}"] = (diff[:, :, 0, count - 1] + diff[:, :, 1, count - 2]) / 2
    r = dict(
        accuracy=(u == gold[None, :, :]).mean(-1),
        last_acc=u[..., -1] == gold[None, :, -1],
        p2=u.sum(-1) == 2,
        phalf=u.sum(-1) == n // 2,
        positive_frac=u.mean(-1),
        preceding_bit=(v[:, :, 0, 1:] - v[:, :, 1, :-1]).mean(-1),
        flank=(v[:, :, 0, 0] - v[:, :, -1, -1]),
        **waves,
        **cond,
    )
    if n > 4:
        r["absolute_minus_half"] = r["drop_to2"] - r["drop_to%d" % (n // 2)]
    return {k: 100 * np.asarray(x, float) for k, x in r.items()}


def components(x, order, y):
    """Decompose disjoint-pool alignment across 24 orders into position and residual terms."""
    # x has axes [family,arm,split,side,pack,permutation,answer slot].
    inv = np.argsort(order, axis=-1)
    a = np.take_along_axis(x, inv[None, None, None, None], -1)
    q = a[0].reshape(2, 6, len(y), 24, 4) > 0
    l = a[1, :, :, ::-1].reshape(2, 6, len(y), 24, 4) > 0
    e = (q != y[None, None, :, None, :]).astype(float)
    f = (l != y[None, None, :, None, :]).astype(float)
    stats = {}
    within = []
    cp = []
    eachq = []
    eachl = []
    j = (e * f).mean(3)
    ind = e.mean(3) * f.mean(3)
    for p in range(4):
        mask = (inv == p)[None, None]
        assert np.all(mask.sum(3) == 6)
        u = (e * mask).sum(3) / 6
        v = (f * mask).sum(3) / 6
        w = (e * f * mask).sum(3) / 6 - u * v
        within.append(w)
        cp.append(u * v)
        eachq.append(u)
        eachl.append(v)
        stats["within_pos" + str(p + 1)] = w.mean(-1)
        stats["errQ_pos" + str(p + 1)] = u.mean(-1)
        stats["errL_pos" + str(p + 1)] = v.mean(-1)
    samepos = np.mean(cp, 0)
    total = j - ind
    within = np.mean(within, 0)
    between = samepos - ind
    assert np.allclose(total, within + between, atol=1e-14, rtol=0)
    assert np.allclose(
        between, np.mean((np.array(eachq) - e.mean(3)) * (np.array(eachl) - f.mean(3)), axis=0)
    )
    stats.update(
        total=total.mean(-1),
        between=between.mean(-1),
        within=within.mean(-1),
        shared_error=j.mean(-1),
        matched_error=samepos.mean(-1),
        independent_error=ind.mean(-1),
        accQ=1 - e.mean((3, 4)),
        accL=1 - f.mean((3, 4)),
        twoQ=(q.sum(-1) == 2).mean(-1),
        twoL=(l.sum(-1) == 2).mean(-1),
        cyclic=(
            (e[:, :, :, :4] * f[:, :, :, :4]).mean(3)
            - e[:, :, :, :4].mean(3) * f[:, :, :, :4].mean(3)
        ).mean(-1),
    )
    return stats
