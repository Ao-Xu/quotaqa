"""Shared order and dose response."""

import sys
from pathlib import Path

import numpy as np
from figure_style import canvas, finish, gray, heat, line, navy, rect, rows, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import inputs, training

from quotaqa.estimate import center, dot, err, table


# Logits for splits are already aligned on the item axis. Reverse Llama's
# training-half axis only for the disjoint comparison, then average directions.
def by_split(disjoint):
    z = inputs("disjoint")
    q, l = z["scores"]
    if disjoint:
        l = l[:, :, ::-1]
    q, l = [center(((g > 0) != z["gold"][:, None, :]).astype(float)) for g in (q, l)]
    # conditions [fixed,uniform], 3 splits, 2 directions, 395 groups.
    h = np.array([[(u * v).mean((-1, -2)) * 100 for v in l] for u in q])
    loss = h[0, 0] - h[1, 1]
    return h.mean((2, 3, 4))[::-1, ::-1], np.r_[loss.mean((1, 2)), loss.mean()]


matrix, diff = by_split(True)
_, same = by_split(False)
assert np.allclose(matrix, [[0.02, 0.10], [0.03, 4.97]], rtol=0, atol=0.005)
assert np.allclose(same, [5.27, 4.45, 6.05, 5.25], rtol=0, atol=0.005)
assert np.allclose(diff, [4.21, 4.46, 6.18, 4.95], rtol=0, atol=0.005)


def schedule():
    data = inputs("quota")
    pct = training()
    reference = err(data["U"][..., :4], data["gold"])
    ref = dot(*center(reference)).mean((0, 1))
    for i, k in enumerate(["U", "M25", "M50", "M75", "M90", "M95", "F"]):
        errors = err(data[k][..., :4], data["gold"])
        v = dot(*center(errors)).mean((0, 1)) - ref
        est = table({"T": v}, level=0.9875 if 2 <= i <= 5 else 0.95)["T"]
        yield pct[k], est["mean"], est["lo"], est["hi"]


m = matrix
dose = list(schedule())
assert len(dose) == 7
assert np.allclose(
    dose,
    [
        [40.54, 0, 0, 0],
        [55.05, 0.016, -0.004, 0.036],
        [70.21, 0.058, 0.029, 0.090],
        [85.45, 0.524, 0.416, 0.640],
        [94.24, 1.893, 1.607, 2.196],
        [96.94, 2.968, 2.496, 3.445],
        [100.0, 6.084, 5.409, 6.784],
    ],
    rtol=0,
    atol=[0.005, 0.00051, 0.00051, 0.00051],
)
slots = {
    r["metric"]: r
    for r in rows("followup/estimates/boolq/intervals.csv")
    if r["condition"] == "contrast" and r["panel"] == "all"
}
assert (
    abs(
        sum(float(slots["within_pos" + str(i + 1)]["value"]) for i in range(4)) / 4
        - float(slots["within"]["value"])
    )
    < 1e-8
)
a = canvas(135)
for x0, x1, ttl in [
    (0, 137, "(a)  Training rules"),
    (151, 296, "(b)  Quota frequency"),
    (310, 454, "(c)  Answer position"),
]:
    t(x0 + 0.6, 6.5, ttl, 10.35, True, al="left")
    line(x0, 14, x1, w=0.7)
t(68.5, 23.3, "Four rotations, disjoint sets", 9.3, it=True)
t(223.5, 23.3, "Four rotations, original pool", 9.3, it=True)
t(382, 23.3, "All 24 orders, disjoint sets", 9.3, it=True)
t(89, 37.5, "Llama", 9.4, True)
line(42, 44, 137, w=0.4)
t(19, 52.5, "Qwen", 9.2, True)
t(65.5, 52.5, "Uniform", 9)
t(113, 52.5, "Fixed", 9)
for i in range(2):
    t(19, 74 + i * 28, ["Uniform", "Fixed"][i], 9)
    for j in range(2):
        heat(42 + j * 47.5, 60 + i * 28, 47.5, 28, m[i][j], 5)
t(68.5, 126, "Shared-order cost", 9.25)


def axis(x0, x1, ymax, yticks, lab):
    t((x0 + x1) / 2, 37, lab, 9.2)

    def y(val):
        return 103 - 57 * val / ymax

    for pos in yticks:
        t(x0 - 4, y(pos), pos, 8.65, al="right")
        line(x0, y(pos), x1, w=0.4, c="#DCE1E6")
    line(x0, 45, x0, 103, w=0.55)
    line(x0, 103, x1, w=0.55)
    return y


def ribbon(xs, estimates, Y):
    # The shading joins the original interval endpoints, without smoothing.
    mid, lo, hi = np.array(estimates, dtype=float).T
    assert np.all(lo <= mid) and np.all(mid <= hi)
    a.fill_between(xs, Y(lo), Y(hi), color="#589ACA", alpha=0.36, linewidth=0, zorder=0.8)
    a.plot(
        xs,
        Y(mid),
        color=navy,
        linewidth=1.08,
        zorder=1.5,
        marker="o",
        markersize=4.05,
        markeredgecolor="white",
        markeredgewidth=0.42,
        markerfacecolor=navy,
    )


y = axis(166, 290, 7, [0, 2, 4, 6], "Difference in order cost")


def x(v):
    return 169 + 117 * (v - 40) / 60


for v in [40, 60, 80, 100]:
    t(x(v), 111, v, 8.6)
    line(x(v), 103, x(v), 105, 0.5)
ribbon([x(k[0]) for k in dose], [k[1:] for k in dose], y)
t(x(100) - 6, y(6.084), "6.08", 8.7, True, al="right")
t(x(96.94) - 7, y(2.968), "2.97", 8.7, True, al="right")
t(226, 126, "Balanced training requests (%)", 9.15)
y = axis(326, 451, 3, [0, 1, 2, 3], "Within-slot difference")
mean = float(slots["within"]["value"])
a.plot([326, 451], [y(mean)] * 2, lw=0.68, color=gray, ls=(0, (3, 2)))
rect(327, y(mean) - 15.9, 42, 10.1, "white")
t(328, y(mean) - 10.6, "Mean 0.71", 8.65, al="left")
xs = [340 + j * 32 for j in range(4)]
vals = [
    [float(slots["within_pos" + str(i)][f]) for f in ["value", "low", "high"]] for i in range(1, 5)
]
ribbon(xs, vals, y)
for j, xx in enumerate(xs):
    t(xx, 111, j + 1, 8.6)
t(xs[2] - 7, y(vals[2][0]), "2.48", 8.7, True, al="right")
t(386, 126, "Answer slot", 9.15)
finish("order")
