"""Paired pointwise intervals and descriptive sensitivity. No multiplicity claims.
Run python -B sensitivity.py.
Use common stream draws for both families, recross all pairs, resample entire
groups with replacement, keep all four rotations and recompute denominators.
"""

import numpy as np
from replay import both, fuse, joint, load, pair_avg, rollout, step, store

intervals = []
nboot = 20000


def run_boot(panel, pack, seed):
    # pack: label -> numerator, denominator, both with shape [stream,stream,group*4]
    names = list(pack)
    n, _, r = pack[names[0]][0].shape
    G = r // 4
    data = np.stack([np.stack(pack[k], axis=0) for k in names], axis=0).astype(float)
    data = data.reshape(len(names) * 2, n * n, G, 4).sum(-1)
    # Rows are intact question groups. Column index bundles the metric with the
    # pair of matched streams. Sum over rotations before the bootstrap.
    t = data.reshape(-1, G).T.copy()

    def rates(z):
        v = z.reshape(*z.shape[:-1], len(names), 2)
        assert np.all(v[..., 1] > 0)
        return 100 * v[..., 0] / v[..., 1]

    val = rates(data.sum((1, 2)))
    rng = np.random.default_rng(seed)
    arr = []
    for start in range(0, nboot, 200):
        u = rng.multinomial(G, np.ones(G) / G, size=200)
        w = rng.multinomial(n, np.ones(n) / n, size=200)
        v = (w[:, :, None] * w[:, None, :]).reshape(200, n * n)
        counts = (u @ t).reshape(200, -1, n * n)
        arr.append(rates((counts * v[:, None, :]).sum(-1)))
    vals = np.concatenate(arr)
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    for i, k in enumerate(names):
        den = pack[k][1]
        ng = np.any(den.reshape(n, n, G, 4) > 0, axis=(0, 1, 3)).sum()
        intervals.append(
            dict(
                panel=panel,
                streams=n,
                measure=k,
                estimate=val[i],
                p025=lo[i],
                p975=hi[i],
                denominator=int(den.sum()),
                contributing_groups=int(ng),
                all_groups=G,
                bootstraps=nboot,
            )
        )


def prop(x, d):
    return x * d, d


def checks(panel, raw, y, seed):
    f = raw["F"]
    p, orig = rollout(f)
    d = p[0, :, None, :, 2] != p[1, None, :, :, 2]
    W = joint(rollout(f, 2, ~y[:, 2])[0][..., 3], y[:, 3])
    C = joint(rollout(f, 2, y[:, 2])[0][..., 3], y[:, 3])
    N = joint(p[..., 3], y[:, 3])
    pack = {}
    for key, sel in [("K2", y.sum(-1) == 2), ("other", y.sum(-1) != 2)]:
        for label, v in [
            ("J_W", W),
            ("J_N", N),
            ("J_C", C),
            ("controlled_D", C - W),
            ("policy_D", C - N),
            ("starting_state_D", N - W),
        ]:
            pack[key + "_" + label] = prop(v, d & sel)

    def gain(name, j):
        base, log = rollout(raw[name])
        a = base[0, :, None, :, j] != base[1, None, :, :, j]
        _, edited = rollout(raw[name], j, y[:, j])
        z = (fuse(edited) == y).astype(int) - (fuse(log) == y)
        return z[..., j + 1 :].sum(-1) * a / 4

    for j in (0, 1, 2):
        g = gain("F", j)
        h = gain("N", j)
        for label, v in [("fixed", g), ("original", h), ("contrast", g - h)]:
            pack["fusion_slot" + str(j + 1) + "_" + label] = (v, np.ones_like(g))
    # Quantify consistency within disputes at the matched K. Also assessed
    # for a subgroup with a high-risk prefix; no ground truth used to trigger.
    run_boot(panel, pack, seed)

    def predict(kind, h):
        if kind == "F":
            return step(raw[kind][:, :4], h) > 0
        need = 2 - h.sum(-1)
        return np.where(
            need <= 0, False, np.where(need >= 4 - h.shape[-1], True, step(raw["U"][:, :4], h) > 0)
        )

    rows = {}
    for a in "BF":
        for b in "BF":
            h = np.empty((2, 4, len(y), 0), bool)
            for reader in [a, a, b]:
                h = np.concatenate((h, predict(reader, h)[..., None]), -1)
            d = h[0, :, None, :, 2] != h[1, None, :, :, 2]
            z = h.copy()
            z[..., 2] = y[:, 2]
            for c in "BF":
                err = joint(predict(c, z), y[:, 3]) - joint(predict(c, h), y[:, 3])
                rows[a + b + c] = err * d / 4
    rows.update(
        swap_last_F=rows["FFF"] - rows["FFB"],
        swap_third_F=rows["FFF"] - rows["FBF"],
        swap_third_B=rows["BFB"] - rows["BBB"],
        swap_first_two_F=rows["FFF"] - rows["BFF"],
        swap_first_two_B=rows["FBB"] - rows["BBB"],
    )
    run_boot(panel, {"loss_" + k: (v, np.ones_like(v)) for k, v in rows.items()}, seed + 11)
    # Same two generated answers for each reader, neither forced at item 3.
    # Gold equality is a retrospective stratum; it does not randomize the fourth item.
    h = rollout(raw["F"][:, :4])[0][..., :2]
    valid = both(h.sum(-1) == 1)
    equal = y[:, 2] == y[:, 3]
    local = {}

    def outcomes(a):
        third = step(raw[a][:, :4], h) > 0
        return (third[0, :, None, :] != third[1, None, :, :]).astype(float), pair_avg(
            (third == y[:, 2]).astype(float)
        )

    df, af = outcomes("F")
    du, au = outcomes("U")
    for label, mask in [("equal", valid & equal), ("different", valid & ~equal)]:
        for key, x in [
            ("dispute_F", df),
            ("dispute_U", du),
            ("dispute_FminusU", df - du),
            ("acc_F", af),
            ("acc_U", au),
            ("acc_FminusU", af - au),
        ]:
            local["third_" + label + "_" + key] = prop(x, mask)
    run_boot(panel, local, seed + 22)


if __name__ == "__main__":
    old = load("decisions/margins")
    new = load("followup/qnli")
    checks("QNLI_512", new, new["y"], 8120)
    checks("QNLI_768", old, load("decisions/branches")["QNLI_gold"], 8500)
    store("boot_pointwise", intervals)
    for x in intervals:
        key = x["measure"]
        if key.startswith("K2") or "slot" in key and key.endswith("fixed") or "swap" in key:
            print(
                x["panel"],
                key,
                x["contributing_groups"],
                *(round(x[k], 4) for k in ("estimate", "p025", "p975")),
            )
