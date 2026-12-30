"""Pointwise, post-hoc paired stream and intact-group bootstrap. Do not interpret as preregistered."""

import os

for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[v] = "1"
from replay import current, d, np, replay, save

R = 20000
results = []
for dataset, ns, seed in [("QNLI", 6, 771), ("BoolQ", 4, 779)]:
    y = d[dataset + "_gold"]
    ss = d[dataset + "_F"]
    qw, lw, dispute, flag, pre, post, force, delta = current(ss, y)
    wrong = qw & lw
    m2 = y.sum(-1) == 2
    assert not (np.diff(m2.astype(int).reshape(-1, 4), axis=1)).any()
    G = len(y) // 4
    stats = []

    def add(label, measure, valid):
        sel = np.broadcast_to(valid, dispute.shape)
        values = measure * sel

        def rm(a):
            return np.ascontiguousarray(a.reshape(ns * ns, G, 4).sum(2), dtype=float)

        stats.append((label, rm(values), rm(sel)))

    for k, z in [("K2", m2), ("other", ~m2)]:
        for name, mask in [
            ("two_wrong", wrong),
            ("disputed", dispute),
            ("Q_only", qw & ~lw),
            ("L_only", lw & ~qw),
        ]:
            add(name + "_" + k, delta, z & mask)
        add("correct_all_" + k, delta, z)
        add("forced_" + k, force, z)
    add("coverage_all_correct_vs_none", -(delta - wrong) / 4, True)
    add("coverage_dispute_write_vs_output", -delta * dispute / 4, True)
    add("flag_PPV", (delta > 0), flag & dispute)
    add("flag_recall", flag, (delta > 0) & dispute)
    if dataset == "QNLI":
        for src in "FN":
            m, _, _, cf = replay(src, "F", ns)
            v, _, _, cn = replay(src, "N", ns)
            assert np.array_equal(m, v)
            for name, q in [("F", cf), ("N", cn), ("F_minus_N", cf - cn)]:
                add("matched_" + src + "_" + name, q, m)
    shapes = len(stats)
    # For each group, keep all four rotations. Match training stream weights
    # across conditions and families. Cross every resampled stream pair.
    M = np.vstack([mat for name, A, W in stats for mat in [A, W]])
    rng = np.random.RandomState(seed)
    tot = []
    for start in range(0, R, 200):
        g = rng.multinomial(G, [1 / G] * G, 200).astype(float)
        u = rng.multinomial(ns, [1 / ns] * ns, 200).astype(float)
        w = (u[:, None, :] * u[:, :, None]).reshape(200, -1)
        v = M.dot(g.T).reshape(shapes, 2, ns * ns, 200)
        ab = np.einsum("ijmk,km->ijk", v, w)
        tot.append(
            100
            * np.divide(
                ab[:, 0, :],
                ab[:, 1, :],
                out=np.full_like(ab[:, 0, :], np.nan),
                where=ab[:, 1, :] > 0,
            )
        )
    boot = np.concatenate(tot, axis=-1)
    for i, (label, A, W) in enumerate(stats):
        val = 100 * A.sum() / W.sum()
        pair = 100 * np.divide(
            A.sum(-1), W.sum(-1), out=np.full(ns * ns, np.nan), where=W.sum(-1) > 0
        )
        lo, hi = np.nanpercentile(boot[i], [2.5, 97.5])
        results.append(
            dict(
                task=dataset,
                metric=label,
                events=int(W.sum()),
                active_groups=int((W.sum(0) > 0).sum()),
                mean=val,
                p025=lo,
                p975=hi,
                valid_draws=int(np.isfinite(boot[i]).sum()),
                pairs=ns * ns,
                min_pair=np.nanmin(pair),
                max_pair=np.nanmax(pair),
            )
        )
        if label.startswith(("two_wrong", "disputed", "matched", "coverage_", "flag_")):
            print(
                dataset,
                label,
                int(W.sum()),
                int((W.sum(0) > 0).sum()),
                "%.3f [%.3f, %.3f] minmax %.3f %.3f"
                % (val, lo, hi, np.nanmin(pair), np.nanmax(pair)),
            )
save("uncertainty", results)

for label, target in [
    ("matched_F_F_minus_N", (36.39, 32.86, 39.87)),
    ("matched_N_F_minus_N", (21.29, 16.82, 25.96)),
    ("two_wrong_K2", (-13.79, -26.86, 0.59)),
]:
    row = next(v for v in results if v["task"] == "QNLI" and v["metric"] == label)
    np.testing.assert_allclose(
        [row[k] for k in ("mean", "p025", "p975")], target, atol=0.00501, rtol=0
    )
    assert row["valid_draws"] == R
    if label.startswith("matched"):
        assert row["min_pair"] > 0
print("Replay interval checks passed.")
