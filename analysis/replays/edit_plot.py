"""Joint errors under controlled edits."""

import csv

import numpy as np
from figure_style import (
    W,
    canvas,
    cold,
    finish,
    ink,
    light,
    line,
    num,
    out,
    rect,
    rows,
    t,
    warm,
)
from replay import joint_decomp, load, rollout

br = load("decisions/branches")
new = load("followup/qnli")
ref = {(r["panel"], r["key"]): r for r in rows("replays/same_disputes.csv") if r["arm"] == "F"}
est = {}
for tag, G, seed in [("BoolQ_395", 395, 779), ("QNLI_768", 768, 473416), ("QNLI_512", 512, 473417)]:
    if G == 512:
        y = new["y"]
        p, _ = rollout(new["F"])
        alt = rollout(new["F"], 2, ~p[..., 2])[0][..., 3]
    else:
        code = "BoolQ" if G == 395 else "QNLI"
        y = br[code + "_gold"]
        arr = br[code + "_F"]
        p, alt = arr[..., :4], arr[..., 4]
    rec, C, W0, N, d = joint_decomp(tag, "F", y, p, alt)
    ns = C.shape[0]
    assert C.shape == (ns, ns, 4 * G)

    def mat(a):
        return np.broadcast_to(a, d.shape).reshape(ns * ns, G, 4).sum(2).astype(float)

    mats = []
    for key in ["K2", "Kother"]:
        sel = (y.sum(1) == 2) if key == "K2" else (y.sum(1) != 2)
        mats.extend(mat(a) for a in [sel, (C - W0) * sel, d & sel, (C - N) * (d & sel)])
    M = np.vstack(mats)
    # Same intact-group and matched-stream bootstrap as decisions/replay_intervals.py
    rng = np.random.RandomState(seed) if G == 395 else np.random.default_rng(seed)
    tot = []
    for start in range(0, 20000, 200):
        g = rng.multinomial(G, [1 / G] * G, 200).astype(float)
        u = rng.multinomial(ns, [1 / ns] * ns, 200).astype(float)
        w = (u[:, None, :] * u[:, :, None]).reshape(200, -1)
        v = M.dot(g.T).reshape(2, 4, ns * ns, 200)
        ab = np.einsum("ijmk,km->ijk", v, w)
        assert (ab[:, [0, 2]] > 0).all()
        tot.append(100 * ab[:, [1, 3, 3]] / ab[:, [0, 2, 0]])
    ci = np.percentile(np.concatenate(tot, axis=-1), [2.5, 97.5], axis=-1)
    for i, r in enumerate(rec[:2]):
        k = (tag, r["key"])
        vals = [r[f] for f in ["controlled_all", "policy_D", "policy_all"]]
        for f in ["trials", "disputes", "controlled_all", "policy_D", "policy_all"]:
            assert abs(r[f] - float(ref[k][f])) < 1.0e-9
        assert abs(vals[2] - vals[1] * r["disputes"] / r["trials"]) < 1.0e-9
        if G != 395:
            ri = next(
                row
                for row in rows("replays/coupling_intervals.csv")
                if row["metric"] == "joint_C_minus_N_given_dispute"
                and row["panel"] == ("new" if G == 512 else "initial")
                and row["k"] == ("K2" if i == 0 else "other")
            )
            np.testing.assert_allclose(
                ci[:, i, 1], [float(ri["p025"]), float(ri["p975"])], atol=1e-10
            )
        est[k] = [r["disputes"], r["trials"], list(zip(vals, *ci[:, i, :]))]
        print(k, est[k][:2], np.array(est[k][2]).round(2).tolist())
with (out / "edits.csv").open("w", encoding="utf-8", newline="") as fp:
    wr = csv.writer(fp)
    wr.writerow(
        ["panel", "stratum", "disputes", "trials", "comparison", "change_pp", "p025", "p975"]
    )
    for (tag, k), (n, m, ar) in est.items():
        for label, trip in zip(["controlled_all", "policy_D", "policy_all"], ar):
            wr.writerow([tag, k, n, m, label, *trip])
a = canvas(140)
blue = "#175886"
rust = "#AD4C1B"
line(0, 0.7, W, w=0.85, c=ink)
t(5, 13, "Gold", 8.7, True, al="left")
t(5, 23, "count", 8.7, True, al="left")
t(61, 18, "Panel", 9.25, True)
t(117, 13, "Disputes", 8.7, True)
t(117, 23, "/ trials", 8.7)
line(0, 32, W, w=0.6)
line(0, 78, W, w=0.55, c=light)
line(0, 123, W, w=0.6)
for i, (k, c) in enumerate([("K2", blue), ("Kother", rust)]):
    yy = 55 + i * 45
    rect(0, yy - 22, 29.5, 44, cold if i == 0 else warm)
    t(14.75, yy, "K = 2" if i == 0 else "K ≠ 2", 9.5, True)
    for j, (code, s) in enumerate(
        zip(["BoolQ_395", "QNLI_768", "QNLI_512"], ["BoolQ", "QNLI initial", "QNLI new"])
    ):
        n, m, ar = est[code, k]
        y = yy - 14.5 + j * 14.5
        t(34, y, s, 8.75, al="left")
        t(112.5, y, format(n, ","), 8.45, al="right")
        t(116, y, "/", 8)
        t(141.5, y, format(m, ","), 8.45, al="right")
for h, (title, sub, mn, mx, ticks) in enumerate(
    [
        ("(a) Imposed error", "Right − Wrong, all trials", -66, 36, [-60, -30, 0, 30]),
        ("(b) Disputed items", "Right − Own, disputes", -8, 54, [0, 15, 30, 45]),
        ("(c) Policy effect", "Write-back − Output only", -1.6, 13.6, [0, 4, 8, 12]),
    ]
):
    left = 149 + 103 * h
    t(left + 48, 10, title, 9.45, True)
    t(left + 48, 22, sub, 8.45, False, it=True)

    def x(v):
        return left + 66 * (v - mn) / (mx - mn)

    if h:
        line(left - 4, 5, left - 4, 123, w=0.35, c=light)
    for v in ticks:
        line(x(v), 32, x(v), 123, w=0.69 if v == 0 else 0.38, c="#546775" if v == 0 else "#CFD7DE")
        line(x(v), 123, x(v), 125, w=0.48)
        t(x(v), 132, str(v).replace("-", "−"), 8.45)
    for i, (k, c, mk) in enumerate([("K2", blue, "o"), ("Kother", rust, "D")]):
        for j, code in enumerate(["BoolQ_395", "QNLI_768", "QNLI_512"]):
            y = 55 + 45 * i - 14.5 + j * 14.5
            v, l, u = est[code, k][2][h]
            assert mn < l < v < u < mx
            a.plot([x(l), x(u)], [y, y], lw=1.25, color=c, zorder=1)
            for q in [l, u]:
                a.plot([x(q)] * 2, [y - 2, y + 2], lw=0.85, color=c, zorder=1)
            a.plot(
                x(v),
                y,
                marker=mk,
                ms=3.85 if i == 0 else 3.5,
                mfc=c,
                mec="white",
                mew=0.38,
                zorder=2,
            )
            t(left + 95, y, num(v), 9, j == 2, al="right")
finish("edits")
