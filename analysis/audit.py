"""Run with Python and NumPy on CPU. Writes no files. All error effects are in pp."""

import os

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
from pathlib import Path

import numpy as np

from quotaqa.estimate import center, costs, curves, dot, err, sensitivity, table, top
from quotaqa.grouping import lengths, plans

ROOT = Path(__file__).resolve().parent / "data"


def inputs(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as d:
        return dict(d)


def check(value, ref, tol=0.000501):
    assert abs(value - ref) < tol, (value, ref)


def fmt(r):
    return "%.4f [%.4f, %.4f]" % (r["mean"], r["lo"], r["hi"])


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exposure(b):
    return sorted(
        (idx, j, r["letters"][j], r["order"].index(j)) for r in b for j, idx in enumerate(r["idx"])
    )


def training():
    labels = inputs("fit")["labels"].astype(int).tolist()
    bank = dict(rows=[{"y": v} for v in labels], fit=list(range(len(labels))))
    hashes = json.loads((ROOT / "plans.json").read_text())
    freq = {}
    for seed, hs in hashes.items():
        plan = plans(bank, int(seed))
        for arm in hs:
            assert digest(plan[arm]) == hs[arm]
        for a, pp in plan.items():
            assert all(exposure(b) == exposure(c) for b, c in zip(plan["F"], pp))
            freq.setdefault(a, []).append(
                100 * np.mean([sum(labels[k] for k in r["idx"]) == 2 for b in pp for r in b])
            )
    return {k: np.mean(v) for k, v in freq.items()}


def disjoint():
    z = inputs("disjoint")
    x = z["scores"]
    # Qwen and Llama train on opposite halves. Slots in this file already align by item.
    q, l = [
        center(((g > 0) != z["gold"][:, None, :]).astype(float))
        for g in (x[0].reshape(2, 6, -1, 4, 4), x[1, :, :, ::-1].reshape(2, 6, -1, 4, 4))
    ]
    ff, vv, fv, vf = [
        (q[j] * l[k]).mean((-1, -2)) * 100 for j, k in ((0, 0), (1, 1), (0, 1), (1, 0))
    ]
    print("Disjoint BoolQ. H(FF,VV,FV,VF)", *[round(u.mean(), 5) for u in (ff, vv, fv, vf)])
    check((ff - vv).mean(), 4.952)
    check((ff + vv - fv - vf).mean() / 2, 2.431)
    print("T by split", (ff - vv).reshape(3, 2, -1).mean((1, 2)))


def paired(q, l, cl=None, level=0.95, seed_check=False):
    u, v = center(q), center(l)
    ff, vv, fv, vf = [dot(u[j], v[k]) for j, k in ((0, 0), (1, 1), (0, 1), (1, 0))]
    t = ff - vv
    a = (ff + vv - fv - vf) / 2
    assert np.allclose(a, dot(u[0] - u[1], v[0] - v[1]) / 2)
    c = table(dict(T=t.mean((0, 1)), A=a.mean((0, 1))), cl, level)
    msg = "T " + fmt(c["T"]) + "  A " + fmt(c["A"])
    if seed_check:
        r = sensitivity(t, cl, level)
        msg += "  seed interval [%.5f, %.5f]" % (
            r["paired_seed_resample_lo"],
            r["paired_seed_resample_hi"],
        )
    print(msg)
    return t.mean()


def quota():
    s = training()
    d = inputs("quota")
    y = d["gold"]
    print(
        "Quota strength. Updates, realized balance, individual accuracy, excess loss, partner swap"
    )
    for a, n, t in zip(
        ["U", "M25", "M50", "M75", "M90", "M95", "F"],
        [0, 48, 96, 144, 173, 182, 192],
        [0, 0.016, 0.058, 0.524, 1.893, 2.968, 6.084],
    ):
        u = err(d[a][..., :4], y)
        v = err(d["U"][..., :4], y)
        print(
            "%3d %6.2f%% %5.2f %5.2f" % (n, s[a], 100 - 100 * u[0].mean(), 100 - 100 * u[1].mean()),
            end=" ",
        )
        if not n:
            print("reference")
            continue
        q, l = [np.stack(pair) for pair in zip(u, v)]
        check(paired(q, l, level=0.9875 if n in (96, 144, 173, 182) else 0.95, seed_check=True), t)


def mctest(q, l, y, c):
    yr = np.stack([np.roll(y, -r, axis=-1) for r in range(4)], axis=1)
    idx = yr[..., :3] @ np.array([4, 2, 1])
    ok = yr[..., 3] == 0
    assert ok.sum() == 4896
    vals = {}
    for a, name in enumerate(["F", "V"]):
        z = (q[a, ..., 4:] > 0).mean(0) * (l[a, ..., 4:] > 0).mean(0)

        def take(t):
            return np.take_along_axis(z, t[..., None], axis=-1)[..., 0]

        gold = take(idx)
        extra = sum(take(idx | b) * ((idx & b) == 0) for b in [1, 2, 4]) / 2
        moved = sum(take(np.full_like(idx, b)) * ((idx & b) == 0) for b in [1, 2, 4]) / 2
        for key, p in [
            ("extra", extra),
            ("correct", gold),
            ("moved", moved),
            ("change", gold - extra),
        ]:
            vals[name + "_" + key] = (p * ok).sum(-1) * 100 / 3
    ci = table(vals, c)
    for k in ci:
        print(k, fmt(ci[k]))
    return ci["F_correct"]["mean"]


def scale():
    d = inputs("scale")
    b = inputs("quota")
    for n, bt, mt, pc in [("3", 6.165, 4.667, 67.695), ("7", 4.280, 7.235, 93.323)]:
        print("Qwen " + n + "B. BoolQ, MCTest test, one corrected answer on MCTest train+dev")
        q = d["B7"] if n == "7" else np.stack([b[a][0, :3, ..., :4] for a in "FU"])
        l = np.stack([b[a][1, ..., :4] for a in "FU"])
        check(paired(err(q, b["gold"]), err(l, b["gold"])), bt)
        q = d["M7"] if n == "7" else d["M3"][0]
        check(
            paired(
                err(q[..., :4], d["M_gold"]), err(d["M3"][1, ..., :4], d["M_gold"]), d["M_cluster"]
            ),
            mt,
        )
        q = d["R7"] if n == "7" else d["R3"][0]
        check(mctest(q, d["R3"][1], d["R_gold"], d["R_cluster"]), pc)
    h = inputs("prefix_support")
    print("HotpotQA prefix probe. Missing, correct, misplaced")
    for arm in ("FF", "UU"):
        print(arm, [round(100 * h[arm + "_" + k].mean(), 4) for k in ["p0", "true", "wrong_one"]])
    check(100 * h["FF_true"].mean(), 99.158)


def lengths_panel():
    d = inputs("length")
    nmax = 0
    total = 0
    print(
        "Length transfer. Model, length, training, drop at 2, drop at half, half in free generation"
    )
    # Check the exact nested designs on sequentially numbered items.
    nested = lengths({"main": [dict(idx=list(range(i, i + 4))) for i in range(0, 1580, 4)]})
    for p in nested:
        assert p["8"]["order"][-4:] == p["4"]["order"] == p["6"]["order"][-4:]
    for m in ("q3", "ll", "q7"):
        for n in (4, 6, 8):
            for a in "FU":
                z = curves(d[f"{m}_{a}_{n}"], n, d["y" + str(n)])
                half = "drop_to" + str(n // 2)
                print(
                    m,
                    n,
                    a,
                    "%.3f" % z["drop_to2"].mean(),
                    fmt(table({"d": z[half].mean(0)})["d"]),
                    "%.3f" % z["phalf"].mean(),
                )
                if a == "F":
                    for b in (0, 1):
                        x = np.stack(
                            [z[f"drop_b{b}_to{k}"].mean(1) for k in range(b + 1, n + b - 1)]
                        )
                        nmax += int(((x.argmax(0) + 1 + b) == n // 2).sum())
                        total += x.shape[1]
    print("Peak at half", nmax, total)
    assert (nmax, total) == (65, 66)


def layout():
    d = inputs("layout")
    y = d["ys"]
    m = {}
    w = {}
    for t in ["FF", "UU", "FU", "UF"]:
        q, l = d["q3" + t[0]], d["ll" + t[1]]
        v = costs(q, l, y)
        m[t] = v["G"]
        if t[0] == t[1]:
            v.update(top(q, l, y))
        for k, a in v.items():
            w[t + "_" + k] = a.mean((0, 1))
    w["delta"] = w["FF_G"] - w["UU_G"]
    w["pair"] = (w["FF_G"] + w["UU_G"] - w["FU_G"] - w["UF_G"]) / 2
    ci = table(w)
    ci.update(table({k: w[k] for k in ("FF_G", "delta")}, level=0.975))
    for k in (
        "FF_shared",
        "FF_ind",
        "FF_G",
        "FF_order_shared_group",
        "FF_top_shared",
        "FF_top_ind",
        "FF_top_gain",
        "UU_G",
        "UU_top_gain",
        "delta",
        "pair",
    ):
        print(k, fmt(ci[k]))
    check(ci["FF_G"]["mean"], 6.254)
    check(ci["delta"]["mean"], 5.599)
    check(ci["FF_top_gain"]["mean"], 5.513)
    change = d["together"][:, 0] != d["together"][:, 1]
    print(
        "Switched co-membership",
        change.sum(),
        w["FF_G"][change].mean(),
        w["FF_G"][change].sum() / w["FF_G"].sum(),
    )
    print("Seed sensitivity for difference", sensitivity(m["FF"] - m["UU"], level=0.975))


if __name__ == "__main__":
    import corrections
    import index_check

    index_check.run()
    disjoint()
    quota()
    scale()
    lengths_panel()
    layout()
    corrections.run()
    print("All numerical checks passed.")
