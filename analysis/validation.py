"""HotpotQA validation order contrast and training-stream sensitivity. No training."""

import os

for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[v] = "1"
from pathlib import Path

import numpy as np

B = 20000


def ci(v, alpha=0.05):
    assert np.isfinite(v).all()
    return np.quantile(v, [alpha / 2, 1 - alpha / 2], axis=0)


def crossed(x, cluster=None, seed=598047):
    # x shape [Q-run,L-run,group,endpoint]. Return cluster-only and cluster+two family draws.
    n, m, N, D = x.shape
    if cluster is None:
        cluster = np.arange(N)
    idx = np.unique(cluster, return_inverse=True)[1].reshape(-1)
    k = idx.max() + 1
    count = np.bincount(idx)
    s = np.zeros((k, n, m, D))
    np.add.at(s, idx, x.transpose(2, 0, 1, 3))
    rng = np.random.default_rng(seed)
    c = []
    b = []
    for start in range(0, B, 200):
        t = min(B - start, 200)
        W = rng.integers(k, size=(t, k))
        C = (
            np.bincount((W + np.arange(t)[:, None] * k).ravel(), minlength=t * k)
            .reshape(t, k)
            .astype(float)
        )
        Y = (C @ s.reshape(k, -1)).reshape(t, n, m, D) / (C @ count)[:, None, None, None]
        c.append(Y.mean((1, 2)))
        l, r = rng.integers(n, size=(t, n)), rng.integers(m, size=(t, m))
        b.append(Y[np.arange(t)[:, None, None], l[:, :, None], r[:, None, :], :].mean((1, 2)))
    return np.concatenate(c), np.concatenate(b)


def statrows(arm, x, names, cluster=None, alpha=0.05):
    c, b = crossed(x, cluster)
    base = x.mean((0, 1, 2))
    pairs = x.mean(2)
    lc, hc = ci(c, alpha)
    lb, hb = ci(b, alpha)
    return [
        dict(
            arm=arm,
            outcome=k,
            estimate=base[i],
            group_lo=lc[i],
            group_hi=hc[i],
            both_lo=lb[i],
            both_hi=hb[i],
            pair_min=pairs[:, :, i].min(),
            pair_max=pairs[:, :, i].max(),
            n_positive=(pairs[:, :, i] > 0).sum(),
            pairs=pairs.shape[0] * pairs.shape[1],
            level=1 - alpha,
        )
        for i, k in enumerate(names)
    ]


H = {}
with np.load(
    Path(__file__).resolve().parent / "data" / "validation_support.npz", allow_pickle=False
) as d:
    for f in ["F", "U"]:
        e = d[f]
        assert e.shape == (2, 4, 7323, 5, 2)
        q, l = e - e.mean(-2, keepdims=True)
        H[f] = 100 * (q[:, None] * l[None]).mean((-1, -2))
    cl = d["cl"]
    diff = H["F"] - H["U"]
    result = statrows("HotpotQA", diff[..., None], ["order cost"], cl, alpha=0.025)[0]
print(result)
np.testing.assert_allclose(
    [result[k] for k in ("estimate", "group_lo", "group_hi", "both_lo", "both_hi")],
    [0.190, 0.156, 0.224, -0.136, 0.593],
    atol=0.000501,
    rtol=0,
)
assert result["n_positive"] == 11 and result["pairs"] == 16
print("Validation order checks passed.")
