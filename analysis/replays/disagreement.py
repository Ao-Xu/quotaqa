"""Check the disagreement decomposition against both trees."""

import csv

import numpy as np
from replay import here, load, rollout


def rows(name):
    with (here / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


rates = {
    (r["panel"], r["metric"], r["history"]): r for r in rows("history_rates.csv") if r["k"] == "K2"
}
contrasts = {(r["panel"], r["metric"]): r for r in rows("coupling_intervals.csv") if r["k"] == "K2"}


def fourth(h, y):
    a, b = h[0, :, None, :, 3], h[1, None, :, :, 3]
    ea, eb = a != y[:, 3], b != y[:, 3]
    mean = (ea.astype(float) + eb) / 2
    different = (a != b).astype(float)
    joint = (ea & eb).astype(float)
    np.testing.assert_array_equal(joint, mean - different / 2)
    return dict(individual=mean, disagree=different, joint=joint)


def by_group(x):
    return x.reshape(*x.shape[:2], -1, 4).sum(axis=(0, 1, 3))


for panel, n, g, expected in [
    ("initial", 4890, 169, [(-4.41, -9.80, 0.54), (-18.02, -28.62, -7.99), (4.60, 1.17, 8.08)]),
    ("new", 2940, 126, [(1.19, -5.18, 7.66), (-14.90, -27.27, -2.51), (8.64, 3.87, 14.00)]),
]:
    if panel == "initial":
        x = load("decisions/margins")["F"]
        y = load("decisions/branches")["QNLI_gold"]
    else:
        data = load("followup/qnli")
        x, y = data["F"], data["y"]
    own, _ = rollout(x)
    right, _ = rollout(x, 2, y[:, 2])
    wrong, _ = rollout(x, 2, ~y[:, 2])
    np.testing.assert_array_equal(own[..., :2], right[..., :2])
    dispute = own[0, :, None, :, 2] != own[1, None, :, :, 2]
    mask = dispute & (y.sum(axis=1) == 2)
    counts = by_group(mask)
    keep = counts > 0
    assert mask.sum() == n and keep.sum() == g
    values = {h: fourth(seq, y) for h, seq in zip("NCW", (own, right, wrong))}
    print(panel, n, "disputes across", g, "groups")
    for metric, ci in zip(("individual", "disagree", "joint"), expected):
        for h, v in values.items():
            r = rates[panel, metric, h]
            assert int(r["n"]) == n and v[metric][mask].sum() == float(r["sum"])
        delta = (values["C"][metric] - values["N"][metric]) * mask
        pp = 100 * delta.sum() / n
        equal = 100 * np.mean(by_group(delta)[keep] / counts[keep])
        ref = contrasts[panel, metric + "_C_minus_N_given_dispute"]
        np.testing.assert_allclose(
            [pp, equal],
            [float(ref["rate_pp"]), float(ref["equally_weight_eligible_groups_pp"])],
            atol=1e-10,
            rtol=0,
        )
        assert tuple(round(float(ref[k]), 2) for k in ("rate_pp", "p025", "p975")) == ci
        print(f"{metric} per dispute {pp:+.3f} pp, per group {equal:+.3f} pp")
    loss, gain = delta > 0, delta < 0
    print("losses", loss.sum(), "in", (by_group(loss) > 0).sum(), "groups, rescues", gain.sum())
    if panel == "new":
        assert (loss.sum(), gain.sum()) == (294, 40)
        assert (dispute.sum(), dispute.size * 4) == (14062, 294912)
        assert np.all((y[:, 2] == y[:, 3])[np.where(loss)[2]])
        one = own[..., :2].sum(axis=-1) == 1
        assert np.all((one[0, :, None, :] & one[1, None, :, :])[loss])
print("Both panels and the trial-level error decomposition passed")
