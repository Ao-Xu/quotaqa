"""Exploratory prefix replays. These contrasts were selected after seeing the original results."""

import csv
import hashlib
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
inputs = {
    "decisions/branches": "4c83ab859c1c05565028e7ee3c9a38907a2a15c13409c90743f35b60b0c13538",
    "decisions/margins": "04bf0df8916813b8b66daf382d22d9b1cb5a2d1dc704da9702a3bd2890571b3e",
    "followup/qnli": "a49dee146aab89858924c39e70694c686d57b017f8c82caad6faaa01b8c24356",
    "followup/boolq": "ea31ec322596a5ea325734e3ca5eaf565600ebd81bdbcde0e2dc8314eae0409a",
}


def load(name):
    path = here.parent / (name + ".npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs[name], name
    with np.load(path, allow_pickle=False) as v:
        return dict(v)


def store(name, rows):
    with (here / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def both(x):
    return x[0, :, None] & x[1, None, :]


def pair_avg(x):
    return (x[0, :, None] + x[1, None, :]) / 2.0


def fuse(x):
    return x[0, :, None] + x[1, None, :] > 0


def joint(p, y):
    return both(p != y).astype(int)


def step(raw, h):
    index = np.zeros_like(h[..., 0], dtype=int) if h.shape[-1] else np.zeros(h.shape[:-1], int)
    for k in range(h.shape[-1]):
        index = 2 * index + 1 + h[..., k]
    return np.take_along_axis(raw, index[..., None], axis=-1)[..., 0]


def rollout(raw, at=None, verdict=None):
    h = np.empty((*raw.shape[:-1], 0), bool)
    scores = []
    for j in range(4):
        r = step(raw, h)
        scores.append(r)
        bit = r > 0
        if j == at:
            bit = np.broadcast_to(verdict, bit.shape)
        h = np.concatenate((h, bit[..., None]), axis=-1)
    return h, np.stack(scores, -1)


def contrast(x, mask):
    return 100 * x[mask].mean()


def joint_decomp(panel, arm, y, p, other):
    # Predictions after the free prefix vs. after flipping bit 3. For a binary label
    # flipping changes a correct answer to a wrong answer or conversely.
    d = p[0, :, None, :, 2] != p[1, None, :, :, 2]
    good = np.where(p[..., 2] == y[:, 2], p[..., 3], other)
    wrong = np.where(p[..., 2] != y[:, 2], p[..., 3], other)
    C = joint(good, y[:, 3])
    N = joint(p[..., 3], y[:, 3])
    W = joint(wrong, y[:, 3])
    agree = p[..., 2] == y[:, 2]
    # A dispute samples a particular state. The two contrasts share both
    # this population and the corrected state; only their starting states differ.
    out = []
    for lab, sel in [
        ("K2", y.sum(1) == 2),
        ("Kother", y.sum(1) != 2),
        ("all", np.ones(len(y), bool)),
    ]:
        a = np.broadcast_to(sel, d.shape)
        b = a & d
        assert np.array_equal((C - W)[b], ((C - N) + (N - W))[b])
        out.append(
            dict(
                panel=panel,
                arm=arm,
                key=lab,
                trials=int(a.sum()),
                disputes=int(b.sum()),
                controlled_all=contrast(C - W, a),
                policy_all=contrast((C - N) * d, a),
                verify_everyone=contrast(C - N, a),
                both_wrong_start_D=contrast(W, b),
                own_start_D=contrast(N, b),
                both_right_end_D=contrast(C, b),
                controlled_D=contrast(C - W, b),
                policy_D=contrast(C - N, b),
                first_repair_D=contrast(N - W, b),
                controlled_minus_policy_D=contrast(N - W, b),
                own_correct_would_be_spoiled_D=contrast(W - N, b),
                both_naturally_wrong=int((a & both(~agree)).sum()),
            )
        )
    return out, C, W, N, d


def position(panel, arm, raw, y):
    free, orig = rollout(raw)
    out = []
    for j in range(3):
        d = free[0, :, None, :, j] != free[1, None, :, :, j]
        write, after = rollout(raw, j, y[:, j])
        assert np.array_equal(orig[..., : j + 1], after[..., : j + 1])
        # Both policies return exactly the same outcome up to and incl. the edited slot.
        # One must therefore score ONLY the suffix and mask out all agreements.
        s = slice(j + 1, None)
        delta = joint(write[..., s], y[:, s]) - joint(free[..., s], y[:, s])
        dg = (fuse(after[..., s]) == y[:, s]).astype(int) - (fuse(orig[..., s]) == y[:, s])
        da = pair_avg((write[..., s] == y[:, s]).astype(float) - (free[..., s] == y[:, s]))
        c = (delta * d[..., None]).sum(-1)
        f = (dg * d[..., None]).sum(-1)
        a = (da * d[..., None]).sum(-1)
        out.append(
            dict(
                panel=panel,
                arm=arm,
                corrected_slot=j + 1,
                trials=int(d.size),
                disputes=int(d.sum()),
                write_minus_output_fused=25 * f.mean(),
                write_minus_output_coverage=-25 * c.mean(),
                write_minus_output_mean_accuracy=25 * a.mean(),
                delta_joint_next=100 * (delta[..., 0] * d).mean(),
                delta_joint_last=100 * (delta[..., -1] * d).mean(),
                loss_pair_count=int((f.mean(-1) < 0).sum()),
                pairs=f.shape[0] ** 2,
            )
        )
    return out


def boolq_slots():
    a = load("followup/boolq")
    pos = a["order"].argsort(axis=-1)
    y = a["y"]
    err = (np.take_along_axis(a["raw"], pos[None, None, None, None], -1) > 0) != y[:, None, :]
    q, l = err[0], err[1][:, :, ::-1]
    out = []
    for what, idx in [("cycle", slice(0, 4)), ("all24", slice(0, 24))]:
        for name, sel in [
            ("K2", y.sum(1) == 2),
            ("Kother", y.sum(1) != 2),
            ("all", np.ones(len(y), bool)),
        ]:
            for i, arm in enumerate(["Fixed", "Uniform"]):
                x, z = q[i][:, :, sel, idx, :], l[i][:, :, sel, idx, :]
                x0 = x - x.mean(-2, keepdims=True)
                z0 = z - z.mean(-2, keepdims=True)
                h = (x0 * z0).mean()
                v = np.sqrt((x0 * x0).mean() * (z0 * z0).mean())
                out.append(
                    dict(
                        panel=what,
                        stratum=name,
                        arm=arm,
                        n_groups=int(sel.sum()),
                        acc_qwen=100 * (1 - x.mean()),
                        acc_llama=100 * (1 - z.mean()),
                        H_pp=100 * h,
                        rho=h / v,
                    )
                )
    return out


def hybrids(panel, sc, y):
    # B is strict quota completion over the shuffled model. Replace complete
    # decision policies at slots 1-2, 3 and 4, feeding each its realized prefix.
    # Read the same four paired streams for every row.
    def predict(source, h):
        if source == "F":
            return step(sc["F"][:, :4], h) > 0
        assert source == "B"
        raw = step(sc["U"][:, :4], h) > 0
        left = 4 - h.shape[-1]
        need = 2 - h.sum(-1)
        return np.where(need <= 0, False, np.where(need >= left, True, raw))

    rows = []
    for first in "BF":
        for third in "BF":
            h = np.empty((2, 4, len(y), 0), bool)
            for src in [first, first, third]:
                h = np.concatenate((h, predict(src, h)[..., None]), -1)
            d = h[0, :, None, :, 2] != h[1, None, :, :, 2]
            flag = both(h[..., 0] != h[..., 1])
            changed = h.copy()
            changed[..., 2] = y[:, 2]
            for final in "BF":
                before = joint(predict(final, h), y[:, 3])
                after = joint(predict(final, changed), y[:, 3])
                effect = (after - before) * d
                rows.append(
                    dict(
                        panel=panel,
                        slots12=first,
                        slot3=third,
                        slot4=final,
                        trials=int(d.size),
                        disputes=int(d.sum()),
                        dispute_rate=100 * d.mean(),
                        flagged=int((flag & d).sum()),
                        losses=int((effect > 0).sum()),
                        rescues=int((effect < 0).sum()),
                        L_pp=25 * effect.mean(),
                        cond_pp=100 * effect[d].mean(),
                    )
                )
    return rows


if __name__ == "__main__":
    br = load("decisions/branches")
    old = load("decisions/margins")
    new = load("followup/qnli")
    decomp = []
    pos = []
    rules = []
    for name, raw, y in [("QNLI_768", old, br["QNLI_gold"]), ("QNLI_512", new, new["y"])]:
        for arm in "FNU":
            p, b = rollout(raw[arm])
            a = rollout(raw[arm], 2, ~p[..., 2])[0][..., 3]
            if raw is old:
                assert np.array_equal(p, br["QNLI_" + arm][..., :4])
                assert np.array_equal(a, br["QNLI_" + arm][..., 4])
            rows, C, W, N, d = joint_decomp(name, arm, y, p, a)
            decomp += rows
            pos += position(name, arm, raw[arm], y)
            if arm == "F":
                assert d.sum() == (14062 if raw is new else 21750)
                np.testing.assert_allclose(
                    [r["controlled_all"] for r in rows[:2]],
                    [-53.42, 26.62] if raw is new else [-55.59, 25.67],
                    atol=0.006,
                )
                np.testing.assert_allclose(
                    pos[-1]["write_minus_output_fused"], -1.50 if raw is new else -1.44, atol=0.006
                )
        rules += hybrids(name, raw, y)
    for arm in ("F", "U", "M95", "M90", "M75", "M50", "M25"):
        ext = br["BoolQ_" + arm]
        rows, *_ = joint_decomp("BoolQ_395", arm, br["BoolQ_gold"], ext[..., :4], ext[..., 4])
        decomp += rows
    store("same_disputes", decomp)
    store("corrected_slots", pos)
    store("hybrid_replay", rules)
    store("boolq_strata", boolq_slots())
    print(
        "Checked original histories, dispute counts, supplied-error effects and fused slot-3 losses."
    )
