"""CPU replay of the added exploratory analyses. All tests use archived predictions.
Rates are percentages. Differences are pp.
"""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
from pathlib import Path

import numpy as np

from quotaqa.estimate import center, top_prob

root = Path(__file__).resolve().parent / "data"


def load(name):
    with np.load(root / (name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def expect(value, ref, tol=0.00051):
    if abs(value - ref) > tol:
        raise ValueError((value, ref))


def stat(est, boot):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(mean=float(est), lo=float(lo), hi=float(hi))


def weights(n, seed=827311, reps=10000):
    rng = np.random.default_rng(seed)
    for i in range(0, reps, 250):
        b = min(250, reps - i)
        ix = rng.integers(n, size=(b, n))
        yield (
            np.bincount((ix + np.arange(b)[:, None] * n).ravel(), minlength=b * n)
            .reshape(b, n)
            .astype(float)
        )


def cluster(measures, cl=None):
    v = np.column_stack(list(measures.values()))
    if cl is None:
        cl = np.arange(len(v))
    idx = np.unique(cl, return_inverse=True)[1].reshape(-1)
    a = np.zeros((idx.max() + 1, v.shape[1] + 1))
    np.add.at(a, idx, np.column_stack([v, np.ones(len(v))]))
    mat = np.concatenate([w @ a for w in weights(len(a))])
    return {k: stat(v[:, j].mean(), mat[:, j] / mat[:, -1]) for j, k in enumerate(measures)}


def reversal():
    d = load("quota")
    y = np.stack([np.roll(d["gold"], -r, axis=1) for r in range(4)], axis=1)
    assert y.shape == (395, 4, 4)
    k = d["gold"].sum(-1)
    values = {}
    for arm in "FU":
        # Components 3 and 5 score item 4 after the generated vs inverted third bit.
        # We never change the first two answers or select on the correctness of the third.
        x = d[arm] > 0
        own_right = x[..., 2] == y[..., 2]

        def joint(third_correct):
            last = np.where(own_right == third_correct, x[..., 3], x[..., 5])
            q, l = (last != y[..., 3]).mean(1)
            return 100 * (q * l).mean(1)

        pre, post = joint(False), joint(True)
        values[arm + "_wrong"] = pre
        values[arm + "_correct"] = post
        values[arm + "_change"] = post - pre
    values["diff"] = values["F_change"] - values["U_change"]
    out = {}
    for key, mask in [(str(i), k == i) for i in range(5)] + [
        ("mismatch", k != 2),
        ("match", k == 2),
        ("pooled", k >= 0),
    ]:
        out[key] = dict(n=int(mask.sum()), **cluster({s: z[mask] for s, z in values.items()}))
    # Recompute each stratum mean within the same 395-request resample for the interaction.
    t = values["diff"]

    def interaction(w):
        a = w @ (t * (k != 2)) / (w @ (k != 2))
        b = w @ (t * (k == 2)) / (w @ (k == 2))
        return a - b

    out["interaction"] = stat(
        interaction(np.ones(395)), np.concatenate([interaction(w) for w in weights(395)])
    )
    for key, v in zip(
        ["0", "1", "2", "3", "4", "pooled", "mismatch"],
        [49.826, 21.709, -44.942, 20.716, 45.599, 1.479, 26.685],
    ):
        expect(out[key]["F_change"]["mean"], v)
    expect(out["interaction"]["mean"], 71.429)
    return out


def natural(panel):
    d = load("scale")
    y = np.stack([np.roll(d[panel + "_gold"], -r, axis=-1) for r in range(4)], axis=1)
    use = y[..., 3] == 0
    assert np.all(use.sum(-1) == 3)
    values = {}
    counts = {}
    for rule, tag in enumerate(("F", "B")):
        q, l = d[panel + "3"][:, rule, ..., :4] > 0
        both = q[:, None, ..., 3] & l[None, ..., 3]
        first = (
            np.all(q[:, :, :, :3] == y[..., :3], -1)[:, None]
            & np.all(l[:, :, :, :3] == y[..., :3], -1)[None]
        )
        event = both & first & use
        values[tag + "_all"] = 100 * (both & use).sum((0, 1, 3)) / 27
        values[tag + "_three"] = 100 * event.sum((0, 1, 3)) / 27
        counts[tag] = [int(event.sum()), int(9 * use.sum())]
    values["difference"] = values["F_three"] - values["B_three"]
    assert counts == (
        {"F": [17262, 44064], "B": [814, 44064]}
        if panel == "R"
        else {"F": [8430, 21168], "B": [348, 21168]}
    )
    return dict(counts=counts, **cluster(values, d[panel + "_cluster"]))


def alignment():
    d = load("disjoint")
    x = d["scores"]
    u, v = [
        center(((z > 0) != d["gold"][:, None, :]).astype(float)) for z in (x[0], x[1, :, :, ::-1])
    ]
    obs = np.stack([t.mean((-2, -1)).reshape(2, 6, -1) for t in (u * v, u * u, v * v)])

    def parts(mean):
        h, q, l = mean
        s = np.sqrt(q * l)
        rho = h / s
        a = 50 * (s[0] + s[1]) * (rho[0] - rho[1])
        b = 50 * (rho[0] + rho[1]) * (s[0] - s[1])
        assert np.allclose(a + b, 100 * (h[0] - h[1]))
        return np.stack([a, b]).mean(1)

    point = parts(obs.mean(-1))
    boot = np.concatenate([parts(obs @ (w.T / 395)) for w in weights(395, 100233)], axis=1)
    expect(point[0], 2.501)
    expect(point[1], 2.451)
    return {k: stat(point[i], boot[i]) for i, k in enumerate(["alignment", "scale"])}


def transform(x, method):
    if method == "raw":
        return x
    if method == "rank":
        a, b = x[..., None, :], x[..., :, None]
        return (a < b).sum(-1) + 0.5 * (a == b).sum(-1)
    z = x.astype(float)
    if method == "prob":
        return 1 / (1 + np.exp(-z))
    if method == "standard":
        return (z - z.mean(-1, keepdims=True)) / np.maximum(z.std(-1, keepdims=True), 1e-12)
    raise KeyError(method)


def retrieval():
    d = load("layout")
    y = d["ys"]
    q, l = d["q3F"], d["llF"]
    vals = {}
    for name in ["raw", "rank", "standard", "prob", "q_twice", "l_twice"]:
        same = name.endswith("_twice")
        if same:
            u = v = q if name == "q_twice" else l
        else:
            u, v = transform(q, name), transform(l, name)
        pairs = [(i, j) for i in range(4) for j in range(4) if not same or i == j]
        cells = np.zeros((2, 2, len(y)))
        for i, j in pairs:
            for a, b in [(0, 0), (1, 1), (0, 1), (1, 0)]:
                z = u[i, :, a, :, None, :] + v[j, :, b, None, :, :]
                cells[a, b] += 100 * top_prob(z, y).mean((1, 2)) / len(pairs)
        s = (cells[0, 0] + cells[1, 1]) / 2
        t = (cells[0, 1] + cells[1, 0]) / 2
        vals[name + "_shared"] = s
        vals[name + "_ind"] = t
        vals[name + "_gain"] = t - s
    vals["cross_minus_llama"] = vals["raw_ind"] - vals["l_twice_ind"]
    out = cluster(vals)
    for key, val in zip(
        (
            "raw_gain",
            "rank_gain",
            "standard_gain",
            "prob_gain",
            "q_twice_gain",
            "l_twice_gain",
            "cross_minus_llama",
        ),
        (5.5125, -2.6662, 2.7085, 7.2782, 5.3241, 6.6135, 0.2457),
    ):
        expect(out[key]["mean"], val)
    return out


def run():
    out = dict(
        boolq=reversal(),
        replication=natural("R"),
        test=natural("M"),
        split=alignment(),
        retrieval=retrieval(),
    )
    for key, rec in out.items():
        print(key)
        for k, x in rec.items():
            if k == "counts":
                print(k, x)
                continue
            v = x["F_change"] if "F_change" in x else x
            print(k, "%.5f [%.5f, %.5f]" % (v["mean"], v["lo"], v["hi"]))
    return out


if __name__ == "__main__":
    result = run()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
