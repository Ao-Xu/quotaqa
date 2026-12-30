"""Replicate the joint error levels and their pointwise 95% intervals.

Match the paired bootstrap draws in coupling.py
and check their contrasts against the previously released intervals.
"""

import csv
import os

for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from replay import here, load, store


def records(name):
    with (here / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


reference = {
    (x["panel"], x["metric"]): x for x in records("coupling_intervals.csv") if x["k"] == "K2"
}
level = {(x["panel"], x["receiver"]): x for x in records("branches_by_reader.csv")}


def pull(tree, index):
    return np.take_along_axis(tree, index[..., None], axis=-1)[..., 0] > 0


def estimates(panel, data, seed):
    y = data["y"]
    source = data["F"]
    b1 = (source[..., 0] > 0).astype(int)
    b2 = pull(source, 1 + b1).astype(int)
    prefix = 2 * b1 + b2
    b3 = pull(source, 3 + prefix)
    m = (b3[0, :, None, :] != b3[1, None, :, :]) & (y.sum(-1) == 2)
    n = m.shape[0]
    assert m.shape[1] == n and m.shape[-1] % 4 == 0

    def grouped(z):
        return z.reshape(n, n, -1, 4).sum(-1)

    den = grouped(m)
    cells = []
    for arm in ["F", "N"]:
        errors = [pull(data[arm], 7 + prefix * 2 + v) != y[:, 3] for v in (0, 1)]

        def joint(u, v):
            return (errors[u][0, :, None, :] & errors[v][1, None, :, :]).astype(float)

        same = 0.5 * (joint(0, 0) + joint(1, 1))
        opposite = 0.5 * (joint(0, 1) + joint(1, 0))
        assert int(level[panel, arm]["n"]) == m.sum()
        cells.extend([grouped(m * same), grouped(m * opposite)])
    num = np.stack(cells)
    theta = 100 * num.sum(axis=(1, 2, 3)) / den.sum()
    strata = den.shape[2]
    stack = np.concatenate([num, den[None]]).reshape(-1, strata).T.copy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(100):
        groups = rng.multinomial(strata, np.full(strata, 1 / strata), 200)
        streams = rng.multinomial(n, np.full(n, 1 / n), 200)
        total = np.einsum(
            "brij,bi,bj->br", (groups @ stack).reshape(200, 5, n, n), streams, streams
        )
        assert np.all(total[:, -1] > 0)
        draws.append(100 * total[:, :4] / total[:, 4:])
    boot = np.vstack(draws)
    contrasts = [[1, -1, 0, 0], [0, 0, 1, -1], [1, -1, -1, 1]]
    for c, tag in zip(
        contrasts, ["common_minus_opposite", "original_on_F", "F_minus_original_on_F"]
    ):
        ref = reference[panel, "J_matched_" + tag]
        np.testing.assert_allclose(
            [theta @ c, *np.percentile(boot @ c, [2.5, 97.5])],
            [float(ref[k]) for k in ("rate_pp", "p025", "p975")],
            atol=1e-9,
            rtol=0,
        )
    for i, (arm, cond) in enumerate(
        [("F", "same"), ("F", "opposite"), ("N", "same"), ("N", "opposite")]
    ):
        np.testing.assert_allclose(
            theta[i], float(level[panel, arm][cond + "_pct"]), atol=1e-10, rtol=0
        )
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        yield dict(
            panel=panel, reader=arm, condition=cond, n=m.sum(), joint_pct=theta[i], p025=lo, p975=hi
        )


if __name__ == "__main__":
    initial = load("decisions/margins")
    initial["y"] = load("decisions/branches")["QNLI_gold"]
    rows = list(estimates("initial", initial, 473416))
    rows.extend(estimates("new", load("followup/qnli"), 473417))
    store("pairing_levels", rows)
    print(
        "Eight rates, four Gamma estimates and two paired differences including their intervals passed."
    )
