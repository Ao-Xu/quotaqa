"""Reconstruct natural states, matched replays, prefix flags and marginal switches.
All changes are in percentage points. Blank cells are undefined."""

import csv
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent


def read(name):
    with np.load(P / (name + ".npz"), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def save(name, rows):
    with (P / (name + ".csv")).open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


d = read("branches")
g = read("margins")


def pred(scores, prefix):
    n = np.zeros(prefix.shape[:-1], int)
    for j in range(prefix.shape[-1]):
        n = n * 2 + 1 + prefix[..., j]
    return np.take_along_axis(scores, n[..., None], -1)[..., 0] > 0


def free(scores):
    z = np.zeros(scores.shape[:-1] + (5,), dtype=bool)
    for j in range(4):
        z[..., j] = pred(scores, z[..., :j])
    v = z[..., :3].copy()
    v[..., 2] = ~v[..., 2]
    z[..., 4] = pred(scores, v)
    return z


for a, x in g.items():
    assert (free(x) == d["QNLI_" + a]).all()


def diff(u, v):
    return u.astype(float) - v.astype(float)


def current(a, Y):
    x, l = np.broadcast_arrays(a[0, :, None], a[1, None, :])
    y = Y[None, None]
    qw = x[..., 2] != y[..., 2]
    lw = l[..., 2] != y[..., 2]
    mask = (x[..., 0] != x[..., 1]) & (l[..., 0] != l[..., 1])
    before = (x[..., 3] != y[..., 3]) & (l[..., 3] != y[..., 3])

    def joint(correct):
        return (np.where(qw == correct, x[..., 4], x[..., 3]) != y[..., 3]) & (
            np.where(lw == correct, l[..., 4], l[..., 3]) != y[..., 3]
        )

    after = joint(True)
    forced = diff(after, joint(False))
    one = qw ^ lw
    change = diff(after, before)
    return qw, lw, one, mask, before, after, forced, change


rows = []
out = []
gated = []
for task, arm in [("QNLI", "F"), ("QNLI", "N"), ("QNLI", "U"), ("BoolQ", "F"), ("BoolQ", "U")] + [
    ("BoolQ", "M" + str(i)) for i in [25, 50, 75, 90, 95]
]:
    y = d[task + "_gold"]
    b = d[task + "_" + arm]
    qw, lw, one, flag, pre, post, force, delta = current(b, y)
    both = qw & lw
    assert (delta[~(qw | lw)] == 0).all()

    def avg(x, m):
        return 100 * x[m].mean() if m.any() else ""

    def count(x):
        return int(x.sum())

    for label, test in [
        ("all", np.ones(len(y), bool)),
        ("K2", y.sum(-1) == 2),
        ("other", y.sum(-1) != 2),
    ]:
        z = np.broadcast_to(test, one.shape)
        for name, state in [
            ("all", np.ones_like(z)),
            ("both_wrong", both),
            ("Q_wrong_only", qw & ~lw),
            ("L_wrong_only", lw & ~qw),
            ("both_right", ~qw & ~lw),
            ("dispute", one),
        ]:
            m = z & state
            rows.append(
                dict(
                    task=task,
                    arm=arm,
                    K=label,
                    state=name,
                    n=count(m),
                    base=count(z),
                    fraction=count(m) / count(z),
                    J4_before=avg(pre, m),
                    J4_after=avg(post, m),
                    delta_J4_pp=avg(delta, m),
                    contribution_pp=100 * delta[m].sum() / count(z),
                    delta_J_all4_pp=avg((delta - both) / 4, m),
                )
            )
        out.append(
            dict(
                task=task,
                arm=arm,
                K=label,
                forced_J4_pp=avg(force, z),
                correct_all_J4_pp=avg(delta, z),
                dispute_J4_pp=avg(delta * one, z),
                dispute_given_fire_pp=avg(delta, one & z),
                both_wrong_given_pp=avg(delta, both & z),
                mass_both_wrong_pct=avg(both, z),
                mass_dispute_pct=avg(one, z),
                correct_all_coverage_pp=-avg((delta - both) / 4, z),
                dispute_coverage_pp=-avg(delta * one / 4, z),
            )
        )
    loss = (delta > 0) & one
    gain = (delta < 0) & one
    risk = one & flag

    def div(a, b):
        return 100 * a / b if b else ""

    gated.append(
        dict(
            task=task,
            arm=arm,
            N=one.size,
            disputes=count(one),
            flagged=count(risk),
            loss=count(loss),
            recovery=count(gain),
            loss_flagged=count(loss & flag),
            recovery_flagged=count(gain & flag),
            precision_pct=div(count(loss & flag), count(risk)),
            recall_pct=div(count(loss & flag), count(loss)),
            write_vs_output_pp=-25 * (delta * one).mean(),
        )
    )
save("states", rows)
save("policies", out)
save("flag", gated)


# Replay identical prefixes, disagreements and verdicts for each target arm.
# Conditioning on the source disputes is a descriptive transport, not free inference of the target.
def replay(src, tgt, seeds):
    y = d["QNLI_gold"]
    s = d["QNLI_" + src][:, :seeds]
    x, l = s[0, :, :, :3], s[1, :, :, :3]
    mask = x[:, None, :, 2] != l[None, :, :, 2]

    def err(m, h):
        a = g[tgt][m, :seeds]
        pre = pred(a, h) != y[:, 3]
        z = h.copy()
        z[..., 2] = y[:, 2]
        post = pred(a, z) != y[:, 3]
        return pre, post

    q0, q1 = err(0, x)
    l0, l1 = err(1, l)
    J0 = q0[:, None] & l0[None, :]
    J1 = q1[:, None] & l1[None, :]
    change = diff(J1, J0) * mask
    return mask, J0, J1, change


replays = []


def cmean(x, z):
    return 100 * x[z].mean()


for n, arms in [(6, "FN"), (4, "FNU")]:
    for src in arms:
        for target in arms:
            mask, b0, b1, delta = replay(src, target, n)
            replays.append(
                dict(
                    streams=n,
                    source=src,
                    reader=target,
                    events=mask.size,
                    disputes=int(mask.sum()),
                    joint_before_disputed_pct=cmean(b0, mask),
                    joint_after_disputed_pct=cmean(b1, mask),
                    per_dispute_J4_pp=cmean(delta, mask),
                    over_all_rotations_J4_pp=100 * delta.mean(),
                    cost_per_item_pp=25 * delta.mean(),
                    min_J4_pp=100 * delta.mean(-1).min(),
                    max_J4_pp=100 * delta.mean(-1).max(),
                )
            )
save("same_history", replays)
# Under independent sampling of model indices, marginal response products
# within each history code are a baseline for the joint switch statistic.
s = read("probe")["responses"]
flip = (s[..., ::2] & ~s[..., 1::2]).mean(axis=3)
flips = []
for i in range(3):
    for j, a in enumerate("FU"):
        for name, k in [("00", [0]), ("01/10", [1, 2]), ("11", [3])]:
            a1, a2 = flip[i, j]
            joint = (a1 * a2)[:, k].mean()
            prod = (a1.mean(0) * a2.mean(0))[k].mean()
            flips.append(
                dict(
                    q=i + 1,
                    arm=a,
                    prefix=name,
                    qwen_pct=100 * a1[:, k].mean(),
                    llama_pct=100 * a2[:, k].mean(),
                    both_pct=100 * joint,
                    marginal_product_pct=100 * prod,
                    excess_pp=100 * (joint - prod),
                )
            )
save("switch_product", flips)
for row in out:
    if row["arm"] == "F":
        print(row["task"], row["K"], " ".join("%s=%.3f" % (k, v) for k, v in list(row.items())[3:]))
for row in replays[:4]:
    print("history", row["source"], row["reader"], round(row["per_dispute_J4_pp"], 5))
for row in [flips[0], flips[7], flips[14]]:
    print(row)

np.testing.assert_allclose(
    [v["per_dispute_J4_pp"] for v in replays[:4]], [36.41, 0.02, 21.71, 0.42], atol=0.00501, rtol=0
)
np.testing.assert_allclose(
    [
        v["contribution_pp"]
        for v in rows
        if v["arm"] == "F" and v["K"] == "K2" and v["state"] in ("both_wrong", "dispute")
    ],
    [-0.808, 0.579, -2.889, 0.236],
    atol=0.000501,
    rtol=0,
)
assert all(abs(flips[i]["excess_pp"]) < 0.09 for i in (0, 7, 14))
assert gated[0]["loss"] == gated[0]["loss_flagged"] == 8221 and gated[0]["flagged"] == 10563
assert gated[1]["loss_flagged"] == 23 and gated[1]["flagged"] == 3837
print("Matched histories and state decomposition passed.")
