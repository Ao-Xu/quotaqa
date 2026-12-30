"""Disagreement resolution and coverage."""

import matplotlib as mpl
from figure_style import canvas, finish, gray, heat, ink, light, line, num, rect, rows, rule, t
from matplotlib.patches import Rectangle

a = canvas(217)
stats = {(r["panel"], r["measure"]): r for r in rows("replays/boot_pointwise.csv")}
t(1, 6.4, "(a)  Joint error on item 4 (%)", 10.4, True, al="left")
# Each record contains three rates and two paired contrasts on the same disputes.
records = []
for panel in ["QNLI_768", "QNLI_512"]:
    for key in ["K2", "other"]:

        def row(suffix):
            return stats[panel, key + "_" + suffix]

        rates = [float(row("J_" + s)["estimate"]) for s in "WNC"]
        n = int(row("J_N")["denominator"])
        changes = []
        for j, k in enumerate(["controlled_D", "policy_D"]):
            v, lo, hi = [float(row(k)[f]) for f in ["estimate", "p025", "p975"]]
            assert -40 < lo < v < hi < 60
            assert abs(v - rates[2] + rates[j]) < 1e-8
            assert all(int(row(p)["denominator"]) == n for p in ("J_W", "J_C", k))
            changes.append((v, lo, hi))
        records.append((key, n, rates, changes))
mpl.rcParams["hatch.linewidth"] = 0.42
fill = ["#3B8AB9", "#F9DAB6"]
outline = ["#164B6A", "#965022"]


def column(x, y, w, h, j, secondary=False):
    faces = ["#AED2E7", "#FCEAD8"] if secondary else fill
    edges = ["#44728F", "#B27646"] if secondary else outline
    a.add_patch(
        Rectangle(
            (x - w / 2, y),
            w,
            h,
            facecolor=faces[j],
            edgecolor=edges[j],
            lw=0.48,
            hatch=None if not j else "////",
            zorder=1.1,
        )
    )


def bar_key(x, y, j, label):
    column(x, y - 2.90, 10, 5.9, j)
    t(x + 8, y, label, 9.1, al="left")


t(227, 6.4, "Change (pp)", 9.75, True, al="left")
bar_key(301, 6.4, 0, "Right − Wrong")
bar_key(391, 6.4, 1, "Right − Own")
line(0.4, 14, 211, w=0.76)
line(226, 14, 453.6, w=0.76)
for x, s in [(14, "Panel"), (44, "Key"), (77, "Disputes")]:
    t(x, 22.1, s, 8.9)
for x, s in [(115, "Wrong"), (155, "Right"), (195, "Own")]:
    t(x, 22.1, s, 9.1, True)
line(0.4, 29, 211, w=0.4)


def X(v):
    return 321.4 + 1.66 * v


xleft, xright = 226.5, 452.9
for v in [-40, -20, 0, 20, 40, 60]:
    t(X(v), 22.1, str(v).replace("-", "−"), 8.7, v == 0)
    line(X(v), 27.4, X(v), 29, w=0.4, c=gray)
    line(X(v), 29, X(v), 109.5, w=0.63 if v == 0 else 0.36, c=rule if v == 0 else "#D5DCE1")
a.add_patch(
    Rectangle(
        (xleft, 29), xright - xleft, 80.5, facecolor="none", lw=0.46, edgecolor=rule, zorder=1.5
    )
)
for i, title in enumerate(("Initial", "New")):
    t(14, 49 + i * 40.4, title, 9.2, True)
for k, (key, n, rates, changes) in enumerate(records):
    yy = 39 + k * 20.15
    t(44, yy, "K = 2" if key == "K2" else "K ≠ 2", 8.95, key == "K2", it=True)
    t(77, yy, format(n, ","), 8.95)
    rect(138, yy - 9.66, 34, 19.32, "#E2EBF1" if key == "K2" else "#F1F4F6")
    for j, (x, v) in enumerate(zip([115, 195, 155], rates)):
        t(x, yy, f"{v:.2f}", 9.3, j == 2)
    for j, (v, lo, hi) in enumerate(changes):
        # Share the visual style of panel (c) and keep a single zero for both contrasts.
        height = 7.8
        z = yy + (j - 0.5) * height
        column(
            (X(v) + X(0)) / 2, z - height / 2, abs(X(v) - X(0)), height, j, secondary=key != "K2"
        )
        a.plot([X(lo), X(hi)], [z, z], color=ink, lw=0.65, zorder=2, solid_capstyle="butt")
        for end in (lo, hi):
            a.plot(
                [X(end), X(end)],
                [z - 2.1, z + 2.1],
                color=ink,
                lw=0.62,
                zorder=2,
                solid_capstyle="butt",
            )
        annot = t(
            X(lo) - 2.9 if v < 0 else X(hi) + 2.9,
            yy + 0.45 + (j - 0.5) * 9.0,
            num(v),
            9 if key == "K2" else 8.8,
            key == "K2",
            al="right" if v < 0 else "left",
        )
        annot.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.03))
line(0.4, 69.2, 211, w=0.5, c=light)
line(xleft, 69.2, xright, w=0.5, c=light)
line(0.4, 109.5, 211, w=0.72)
t(1, 120.2, "(b)  Joint switches on item 4 (%)", 10.15, True, al="left")
t(227, 120.2, "(c)  Joint error (%)", 10.15, True, al="left")
line(0.4, 128, 211, w=0.72)
line(226, 128, 453.6, w=0.72)
data = rows("decisions/C_joint_flip.csv")
for j, arm in enumerate(["F", "U"]):
    x0 = 17.5 + j * 100
    t(x0 + 46.5, 136.5, "Fixed" if not j else "Shuffled", 9.15, True)
    line(x0, 144, x0 + 93, w=0.4)
    for k in range(3):
        t(x0 + 15.5 + k * 31, 151.5, ["00", "01 / 10", "11"][k], 8.65)
        for i in range(3):
            v = next(
                float(r["percent"])
                for r in data
                if r["arm"] == arm and int(r["q"]) == i + 1 and int(r["ones_in_first_two"]) == k
            )
            heat(x0 + k * 31, 159 + i * 18, 31, 18, v, 100)
t(7.4, 151.5, "q", 9.5, True, it=True)
for i in range(3):
    t(7.4, 168 + i * 18, i + 1, 9.6, True)
line(0, 158.6, 211, w=0.43)
line(0, 213.8, 211, w=0.76)
g = {(r["panel"], r["metric"]): r for r in rows("replays/coupling_intervals.csv") if r["k"] == "K2"}
# Each gap uses the matched, paired bootstrap distribution, not a subtraction of limits.
panels = []
for idx, pan in enumerate(["initial", "new"]):
    r, s, d = [
        g[pan, "J_matched_" + tag]
        for tag in ["common_minus_opposite", "original_on_F", "F_minus_original_on_F"]
    ]
    assert abs(float(r["rate_pp"]) - float(s["rate_pp"]) - float(d["rate_pp"])) < 1e-6
    assert all(int(x["denominator"]) == records[2 * idx][1] for x in (r, s, d))
    assert all(float(x["p025"]) <= float(x["rate_pp"]) <= float(x["p975"]) for x in (r, s, d))
    panels.append((pan.title(), format(int(r["denominator"]), ","), r, s, d))
levels = {(r["panel"], r["reader"], r["condition"]): r for r in rows("replays/pairing_levels.csv")}
for j, lab in enumerate(("Same bit", "Opposite bits")):
    xx = 335 + 58 * j
    bar_key(xx, 120.15, j, lab)


def pair_bars(pan, arm, x, width, gamma, Y, n):
    pts = []
    for j, condition in enumerate(("same", "opposite")):
        row = levels[pan, arm, condition]
        v, low, high = [float(row[f]) for f in ("joint_pct", "p025", "p975")]
        assert 0 <= low <= v <= high < 30 and int(row["n"]) == int(n.replace(",", ""))
        center = x + (j - 0.5) * width
        column(center, Y(v), width, Y(0) - Y(v), j)
        a.plot(
            [center, center], [Y(low), Y(high)], color=ink, lw=0.65, zorder=2, solid_capstyle="butt"
        )
        for end in [low, high]:
            a.plot(
                [center - 2.1, center + 2.1],
                [Y(end), Y(end)],
                color=ink,
                lw=0.62,
                zorder=2,
                solid_capstyle="butt",
            )
        pts.append(v)
    assert abs(pts[0] - pts[1] - float(gamma["rate_pp"])) < 1e-9


def box_axes(left, right, Y, ticks, labels=True):
    for v in ticks:
        line(left, Y(v), right, w=0.36, c="#D5DCE1")
        if labels:
            line(left - 1.65, Y(v), left, w=0.4, c=gray)
            t(left - 3.6, Y(v), v, 8.4, al="right")
    a.add_patch(
        Rectangle(
            (left, Y(30)),
            right - left,
            Y(0) - Y(30),
            facecolor="none",
            lw=0.46,
            edgecolor=rule,
            zorder=1.5,
        )
    )


def Y(v):
    return 190 - 1.55 * v


for i, (panel, n, r, s, d) in enumerate(panels):
    left = 244 + i * 107.7
    right = left + 101.2
    t((left + right) / 2, 135.65, f"{panel} (n = {n})", 9.0, True)
    box_axes(left, right, Y, [0, 10, 20, 30], i == 0)
    for m, (arm, gamma) in enumerate([("F", r), ("N", s)]):
        x = left + 25.3 + 50.6 * m
        pair_bars(panel.lower(), arm, x, 15.2, gamma, Y, n)
        t(x, 196.8, "Fixed" if not m else "Original", 8.85)
        t(x, 207.85, num(gamma["rate_pp"]), 9.1, not m)
t(239, 207.85, "Γ (pp)", 8.65, True)
line(226, 213.8, 453.6, w=0.76)
finish("verdict")
