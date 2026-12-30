"""Item-aligned estimands and counterfactual replay of binary answer histories."""

import numpy as np


def _binary(x):
    x = np.asarray(x)
    if x.size == 0 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected a nonempty binary array")
    return x.astype(bool)


def order_cost(first, second):
    """Excess joint error in pp. Shape (..., orders, items), already aligned by item."""
    a, b = _binary(first), _binary(second)
    if a.shape != b.shape or a.ndim < 2 or a.shape[-2] < 2:
        raise ValueError("Two aligned arrays with at least two orders are required")
    return float(100 * ((a - a.mean(-2, keepdims=True)) * (b - b.mean(-2, keepdims=True))).mean())


def _tree(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] != 15 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite binary logit differences of shape (..., trials, 15)")
    return x


def step(raw, h):
    """Read the next node for a batch of binary prefixes, using heap indices."""
    index = np.zeros(h.shape[:-1], int)
    for bit in np.moveaxis(h, -1, 0):
        index = 2 * index + 1 + bit
    return np.take_along_axis(raw, index[..., None], axis=-1)[..., 0]


def rollout(raw, at=None, verdict=None):
    """Greedy labels and pre-decision margins. Optionally force one zero-based slot."""
    raw = _tree(raw)
    if (at is None) != (verdict is None) or (at is not None and at not in range(4)):
        raise ValueError("Supply a bit and a slot in [0, 3] together")
    h = np.empty((*raw.shape[:-1], 0), bool)
    scores = []
    for j in range(4):
        r = step(raw, h)
        scores.append(r)
        bit = r > 0
        if j == at:
            bit = np.broadcast_to(_binary(verdict), bit.shape)
        h = np.concatenate((h, bit[..., None]), axis=-1)
    return h, np.stack(scores, -1)


def _branches(raw, prefix):
    base = 7 + 4 * prefix[..., 0].astype(int) + 2 * prefix[..., 1].astype(int)
    return np.take_along_axis(raw, base[..., None] + np.arange(2), -1)


def paired_trials(first, second, gold):
    """Return per-request arrays. Rows are one aligned model pair, not bootstrap units."""
    a, b = _tree(first), _tree(second)
    y = _binary(gold)
    if a.ndim != 2 or a.shape != b.shape or y.shape != (len(a), 4):
        raise ValueError("Expected matching (n, 15) trees and (n, 4) labels")
    own = np.stack([rollout(t)[0] for t in (a, b)])
    third = own[:, :, 2]
    last = np.stack([_branches(t, p) for t, p in zip((a, b), own)])
    err = ((last > 0) != y[None, :, 3, None]).astype(int)
    switch = err[:, :, 1] - err[:, :, 0]
    result = {"dispute": third[0] != third[1], "k": y.sum(-1), "gamma": 0.5 * switch[0] * switch[1]}
    for label, bits in (("own", third), ("right", y[:, 2]), ("wrong", ~y[:, 2])):
        v = np.broadcast_to(bits, third.shape)
        scores = np.take_along_axis(last, v[..., None].astype(int), axis=-1)[..., 0]
        errors = (scores > 0) != y[:, 3]
        result[label] = dict(
            joint=errors.all(axis=0),
            individual=errors.mean(axis=0),
            disagree=errors[0] != errors[1],
            fused=(scores.sum(axis=0) > 0) != y[:, 3],
        )
    return result


def summarize(first, second, gold):
    """Slot-four errors on third-slot disputes. Rates and changes use percentage points."""
    v = paired_trials(first, second, gold)
    output = {}
    for name, subset in (("all", True), ("k2", v["k"] == 2), ("other", v["k"] != 2)):
        m = v["dispute"] & subset
        r = output[name] = {"n": int(m.sum())}
        if not m.any():
            continue

        def rate(x):
            return float(100 * np.mean(x[m]))

        for key in ("own", "wrong", "right"):
            r[key] = {metric: rate(x) for metric, x in v[key].items()}
        before, after = v["own"]["joint"], v["right"]["joint"]
        r["gamma_pp"] = rate(v["gamma"])
        r["lost"] = int((m & ~before & after).sum())
        r["rescued"] = int((m & before & ~after).sum())
        r["joint_change_pp"] = r["right"]["joint"] - r["own"]["joint"]
        r["fused_change_pp"] = r["right"]["fused"] - r["own"]["fused"]
    return output
