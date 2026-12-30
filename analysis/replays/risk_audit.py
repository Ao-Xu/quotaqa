"""Paired strata and prefix checks. Post hoc and descriptive.
The three histories below use identical groups, rotations and paired readers.
D is selected on unmodified answers to item 3 before either overwrite.
"""

from replay import both, joint_decomp, load, rollout, step, store

br = load("decisions/branches")
old = load("decisions/margins")
new = load("followup/qnli")
extra = []
free = []
for nm, y, g in [
    ("QNLI_768", br["QNLI_gold"], old),
    ("QNLI_512", new["y"], new),
    ("BoolQ_395", br["BoolQ_gold"], None),
]:
    if g is None:
        p = br["BoolQ_F"][..., :4]
        other = br["BoolQ_F"][..., 4]
    else:
        p = rollout(g["F"])[0]
        other = rollout(g["F"], 2, ~p[..., 2])[0][..., 3]
    _, C, W, N, d = joint_decomp(nm, "F", y, p, other)
    key = y.sum(-1) == 2
    eq = y[:, 2] == y[:, 3]
    flag = both(p[..., 0] != p[..., 1])
    miscount = both(p[..., :2].sum(-1) != y[:, :2].sum(-1))

    def groups(mask):
        return int(mask.reshape(*mask.shape[:2], -1, 4).any(axis=(0, 1, 3)).sum())

    for k, label in [(key, "K2"), (~key, "other")]:
        t = k & d
        lost = t & (C > N)
        saved = t & (C < N)
        if label == "K2":
            assert not (lost & ~(flag & eq & miscount)).any()
        extra.append(
            dict(
                panel=nm,
                key=label,
                disputes=t.sum(),
                groups_with_dispute=groups(t),
                lost=lost.sum(),
                groups_with_loss=groups(lost),
                rescues=saved.sum(),
                lost_flagged=(lost & flag).sum(),
                lost_flagged_equal=(lost & flag & eq).sum(),
                lost_prefix_wrong_count=(lost & miscount).sum(),
                flagged=(t & flag).sum(),
                flagged_equal=(t & flag & eq).sum(),
                both_wrong_start=(W * t).sum(),
                own_start=(N * t).sum(),
                correct_start=(C * t).sum(),
            )
        )
    if g is None:
        continue
    for source in ["F", "U"]:
        h = rollout(g[source][:, :4])[0][..., :2]
        # Both readers start 01 or 10. Neither is forced at step 3.
        # B is identical to U there. Keep all these histories in the denominator.
        risk = both(h.sum(-1) == 1)
        for arm in ["F", "U"]:
            third = step(g[arm][:, :4], h) > 0
            D = third[0, :, None, :] != third[1, None, :, :]
            for u, label in [(eq, "equal"), (~eq, "different")]:
                t = risk & u
                free.append(
                    dict(
                        panel=nm,
                        source_slots12=source,
                        third_rule=arm,
                        y3_y4=label,
                        opportunities=t.sum(),
                        disputes=(t & D).sum(),
                        dispute_percent=100 * D[t].mean(),
                        groups=groups(t),
                    )
                )
store("lost_and_rescued", extra)
store("third_choice", free)
