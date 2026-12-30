"""Offline point checks for the title, verdict and quota experiments."""

import csv
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

p = Path(__file__).resolve().parent


def load(name):
    return np.load(p / (name + ".npz"), allow_pickle=False)


def rows(name):
    with (p / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def expect(x, y, tol=0.00501):
    assert_allclose(x, y, rtol=0, atol=tol)


t = load("titles")
strict = t["strict"][:, 1:].mean((1, 2, 4)) * 100
expect(strict, [[86.56, 4.36], [94.99, 93.92]])
expect(t["counts"][1, :, 1:, ..., 2].sum((1, 2, 3)), [5, 5])
print("Strict title rates by reader and prompt (%)", strict.round(2))
d = load("branches")
m = load("margins")
policy_table = {(r["arm"], r["policy"]): r for r in rows("B_policy")}


def get(x, ind):
    return np.take_along_axis(x, ind[..., None], axis=-1)[..., 0]


def free(x):
    h = np.zeros(x.shape[:-1], int)
    path = []
    for t0 in range(4):
        sc = get(x, h)
        path.append(sc)
        if t0 == 2:
            alt = get(x, 2 * h + 1 + (sc <= 0))
        h = 2 * h + 1 + (sc > 0)
    return np.stack(path + [alt], axis=-1)


def score(a):
    v = free(m[a])
    assert_array_equal(v > 0, d["QNLI_" + a])
    x1, x2 = np.broadcast_arrays(v[0, :, None], v[1, None, :])
    y = d["QNLI_gold"][None, None]
    fire = (x1[..., 2] > 0) != (x2[..., 2] > 0)

    def edit(x):
        z = x[..., :4].copy()
        z[..., 2] = np.where(fire, np.where(y[..., 2], 1.0, -1.0), x[..., 2])
        w = z.copy()
        w[..., 3] = np.where(fire & ((x[..., 2] > 0) != y[..., 2]), x[..., 4], x[..., 3])
        return x[..., :4], z, w

    scores = []
    for label, qa, la in zip(("Natural", "Output", "Feedback"), edit(x1), edit(x2)):
        q, l = (qa > 0) == y, (la > 0) == y
        ind = (q.astype(float) + l) / 2
        gain = q | l
        fused = (qa + la > 0) == y
        actual = 100 * np.array(
            [ind.mean(), gain.mean(), fused.mean(), ind[..., 3].mean(), gain[..., 3].mean()]
        )
        ref = policy_table[a, label]
        expect(actual[[0, 1, 2, 4]], [100 - float(ref[k]) for k in ("I", "J", "P", "last")], 1.0e-8)
        scores.append(actual)
    print("QNLI", a, "columns: accuracy, coverage, fusion, last accuracy and coverage (%)")
    print(np.round(scores, 3))
    if a == "F":
        expect(
            scores,
            [
                [76.18, 85.01, 78.70, 65.85, 76.71],
                [78.64, 85.01, 80.91, 65.85, 76.71],
                [77.69, 83.22, 79.47, 62.04, 69.55],
            ],
        )
        expect(scores[2] - scores[0], [1.51, -1.79, 0.77, -3.81, -7.16])
    return scores[0][1] - scores[2][1]


cost = [score(a) for a in "FNU"]
expect([cost[0] - cost[1], cost[1], cost[2]], [1.782, 0.008, -0.002], 0.00051)
for task, a, expected in [
    ("QNLI", "F", [-55.59, 25.67]),
    ("BoolQ", "F", [-44.94, 26.68]),
    ("QNLI", "U", [0.02, 0.07]),
    ("BoolQ", "U", [-0.12, 0.07]),
]:
    x = d[task + "_" + a]
    gold = d[task + "_gold"]
    y = gold[None, None]
    q, l = np.broadcast_arrays(x[0, :, None], x[1, None, :])

    def joint(right):
        def miss(z):
            return np.where((z[..., 2] == y[..., 2]) == right, z[..., 3], z[..., 4]) != y[..., 3]

        return miss(q) & miss(l)

    delta = 100 * (joint(True).astype(float) - joint(False)).mean((0, 1))
    k2 = gold.sum(-1) == 2
    contrast = [delta[k2].mean(), delta[~k2].mean()]
    expect(contrast, expected)
    print(task, a, "supplied correct minus incorrect at K=2 and K!=2 (pp)", np.round(contrast, 3))
probe = load("probe")
z = probe["responses"]
flips = (z[..., 0::2] & ~z[..., 1::2]).mean(3)
joint = 100 * flips.prod(2).mean(2)
matrix = np.stack([joint[..., 0], joint[..., 1:3].mean(-1), joint[..., 3]], -1)
expect(matrix[:, 0], np.diag([92.55, 99.67, 93.42]))
assert matrix[:, 1].max() < 0.4
for r in rows("C_joint_flip"):
    val = matrix[int(r["q"]) - 1, "FU".index(r["arm"]), int(r["ones_in_first_two"])]
    expect(val, float(r["percent"]), 1.0e-9)
print("Switch matrices (%)", matrix[:, 0].round(3), matrix[:, 1].round(3))
extrap = []
for q in [1, 3]:
    fixed, shuffled = [probe["choice_8_%d_%s" % (q, a)].mean((0, 1, 2)) for a in "FU"]
    excess = np.diff(shuffled - fixed)
    assert (-np.diff(fixed)).argmax() + 1 == (1 if q == 1 else 7)
    extrap.append([excess[2 * q - 1] - excess[3], excess[2 * q - 1] - excess[q - 1]])
effects = 100 * np.mean(extrap, 0)
expect(effects, [13.776, -26.020], 0.00051)
print("Length-eight contrasts (pp)", np.round(effects, 3))
import branch_audit  # noqa: F401 - runs the corresponding regression checks

for key, num in [("QNLI_F", (10563, 8221, 0)), ("BoolQ_F", (1316, 736, 0))]:
    task, a = key.split("_")
    r = next(
        r
        for r in rows("breakdown")
        if (r["dataset"], r["arm"], r["stratum"]) == (task, a, "both_one")
    )
    assert tuple(int(r[k]) for k in ("events", "new_losses", "recoveries")) == num
import replay  # noqa: F401 - runs the corresponding regression checks
import title_check  # noqa: F401 - runs the corresponding regression checks

print("All decision checks passed.")
