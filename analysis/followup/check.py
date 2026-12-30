"""Check central estimates from recorded predictions. Python 3.10 and NumPy."""

from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent


def compare(name, value, target, tol=0.00051):
    print(name, np.round(value, 6))
    np.testing.assert_allclose(value, target, atol=tol, rtol=0)


def boolq():
    with np.load(here / "boolq.npz", allow_pickle=False) as a:
        y = a["y"]
        pos = a["order"].argsort(axis=-1)
        raw = np.take_along_axis(a["raw"], pos[None, None, None, None], -1)
    err = (raw > 0) != y[:, None, :]
    q, l = err[0], err[1][:, :, ::-1]
    acc = 100 * (1 - err.mean((2, 3, 4, 5, 6)))
    compare("Individual accuracy loss (Qwen, Llama)", acc[:, 1] - acc[:, 0], [12.87, 12.08], 0.0051)
    shared = (q & l).mean(-2)
    independent = q.mean(-2) * l.mean(-2)

    def contrast(v):
        return 100 * (v[0] - v[1])

    def hold(k):
        mask = pos == k
        assert (mask.sum(-2) == 6).all()
        return contrast((q & l & mask).sum(-2) / 6 - (q & mask).sum(-2) * (l & mask).sum(-2) / 36)

    overall = contrast(shared - independent)
    each = np.stack([hold(k) for k in range(4)])
    within = each.mean(0)
    compare(
        "Total, between, within, third slot",
        [overall.mean(), (overall - within).mean(), within.mean(), each[2].mean()],
        [5.293, 4.586, 0.707, 2.479],
    )
    compare("Two positives", within[:, :, y.sum(-1) == 2].mean(), 0.503)
    assert (within.mean((-1, -2)) > 0).all()


def both(a):
    return a[0, :, None] & a[1, None, :]


def fused(m):
    return (m[0, :, None] + m[1, None, :]) > 0


def qnli():
    with np.load(here / "qnli.npz", allow_pickle=False) as a:
        y = a["y"]
        g = {k: a[k] for k in ("F", "N", "U")}
        for i in range(4):
            assert np.array_equal(a["ids"][i::4], np.roll(a["ids"][::4], -i, axis=1))

    def step(rule, h):
        code = np.zeros(h.shape[:-1], np.int64)
        for bit in h.transpose(3, 0, 1, 2):
            code = 2 * code + 1 + bit
        score = g["U" if rule == "B" else rule][:, : h.shape[1]]
        margin = np.take_along_axis(score, code[..., None], -1)[..., 0]
        label = margin > 0
        if rule == "B":
            used = h.sum(-1)
            remaining = 4 - h.shape[-1]
            label = np.where(used >= 2, False, np.where(used + remaining <= 2, True, label))
        return label, margin

    def history(rule, n):
        h = np.zeros((2, n, len(y), 0), bool)
        for _ in range(3):
            h = np.concatenate((h, step(rule, h)[0][..., None]), -1)
        return h

    def replay(h, rule):
        d = h[0, :, None, :, 2] != h[1, None, :, :, 2]
        changed = h.copy()
        changed[..., 2] = y[:, 2]
        before, b = step(rule, h)
        after, a = step(rule, changed)
        delta = (both(after != y[:, 3]).astype(int) - both(before != y[:, 3])) * d
        fused_gain = ((fused(b) != y[:, 3]).astype(int) - (fused(a) != y[:, 3])) * d
        return d, delta, fused_gain

    m = np.array([[25 * replay(history(h, 4), r)[1].mean() for r in "FB"] for h in "FBUN"])
    compare(
        "Coverage loss by history and final decision",
        m,
        [[1.693, 1.696], [0.443, 0.439], [0.582, 0.575], [0.494, 0.497]],
    )
    h = history("F", 6)
    d, change, gain = replay(h, "F")
    flag = d & both(h[..., 0] != h[..., 1])
    assert (d.size, d.sum(), flag.sum(), (change > 0).sum(), (change < 0).sum()) == (
        73728,
        14062,
        6766,
        5433,
        228,
    )
    assert not np.any((change > 0) & ~flag) and not np.any((change < 0) & flag)
    z = h.copy()
    z[..., 2] = y[:, 2]
    proxy = (both((z.sum(-1) < 2) != y[:, 3]).astype(int) - both((h.sum(-1) < 2) != y[:, 3])) * d
    assert (proxy[d] == change[d]).sum() == 14050
    compare(
        "Four-item loss and fused changes",
        [25 * change.mean(), 25 * gain.mean(), 25 * (gain * ~flag).mean()],
        [1.765, -1.500, -0.071],
    )
    forced = h.copy()
    forced[..., 2] = ~y[:, 2]
    ok = both(step("F", z)[0] != y[:, 3])
    bad = both(step("F", forced)[0] != y[:, 3])
    imposed = ok.astype(int) - bad
    meet = y.sum(-1) == 2
    compare(
        "Controlled and natural changes by key",
        [[100 * t[..., m].mean() for m in (meet, ~meet)] for t in (imposed, change)],
        [[-53.42, 26.62], [0.93, 10.68]],
        0.0051,
    )
    compare(
        "Natural change conditional on dispute",
        [100 * change[d & m].mean() for m in (meet, ~meet)],
        [8.64, 44.52],
        0.0051,
    )


def selector():
    a = np.load(here / "selector.npz", allow_pickle=False)
    k = a["K"]
    h = a["hotpot"]
    assert h.sum() == 256 and (k[h] == 2).all()
    m = (k > 2) & ~h
    assert m.sum() == 528
    counts = a["pub8_count"][:, 0]
    hits = a["pub8_hits"][:, 0]
    assert not a["pub8_valid"][m, 0].any()
    assert (counts[m] == 2).sum() == 2100
    assert (hits[m].sum(-1) < k[m, None]).all()
    assert (hits[m].any(1).sum(-1) == k[m]).sum() == 112
    assert (a["panel_line_two"][:, m].all(-1).sum(-1) == [5, 528]).all()
    assert a["panel_literal_two"][1, m].all(-1).sum() == 523
    recall = hits.sum(-1) / k[:, None]
    compare("HotpotQA all found", 100 * (recall[h] == 1).mean(), 95.12, 0.0051)
    compare(
        "MuSiQue recall",
        [100 * recall[(~h) & (k == s)].mean() for s in [2, 3, 4]],
        [91.97, 63.91, 47.96],
        0.0051,
    )

    def paired(model, prompt):
        key = model + "_" + prompt
        return 100 * (a[key + "_joint"] - a[key + "_offdiag"])[m].mean()

    v = np.array([paired("pub8", t) for t in "NO"])
    compare("Joint omission contrast (N, O)", v, [0.019, 0.625])
    compare("Difference from base reader", v - [paired("base8", t) for t in "NO"], [0.052, 0.185])
    a.close()


if __name__ == "__main__":
    boolq()
    qnli()
    selector()
    print("All three follow-up checks passed.")
