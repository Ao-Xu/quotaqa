"""Recompute the paired analyses and check the reference estimates."""

import csv
import os
import subprocess
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

root = Path(__file__).resolve().parent
for f in ("replay.py", "risk_audit.py", "sensitivity.py"):
    subprocess.run([sys.executable, "-B", str(root / f)], check=True)


def read(stem):
    with (root / (stem + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def compare(values, target, atol):
    np.testing.assert_allclose(np.asarray(values, float), target, atol=atol, rtol=0)


panel = "QNLI_512"
a = [
    x
    for x in read("same_disputes")
    if x["panel"] == panel and x["arm"] == "F" and x["key"] != "all"
]
b = [x for x in read("lost_and_rescued") if x["panel"] == panel]
c = {x["measure"]: x for x in read("boot_pointwise") if x["panel"] == panel}
d = {
    x["slots12"] + x["slot3"] + x["slot4"]: x for x in read("hybrid_replay") if x["panel"] == panel
}
out = []
for i, (v, r) in enumerate(zip(a, b)):
    n, m = int(v["trials"]), int(v["disputes"])
    W, N, C = [int(r[k]) for k in ["both_wrong_start", "own_start", "correct_start"]]
    lost, saved = int(r["lost"]), int(r["rescues"])
    assert (n, m, lost, saved) == [(27360, 2940, 294, 40), (46368, 11122, 5139, 188)][i]
    assert m == int(r["disputes"]) and lost - saved == C - N
    values = [100 * z / m for z in [W, N, C, C - W, C - N]]
    compare(
        values, [[31.12, 1.97, 10.61, -20.51, 8.64], [5.68, 14.09, 58.60, 52.92, 44.52]][i], 0.0051
    )
    compare(
        [
            c[r["key"] + "_" + k]["estimate"]
            for k in ("J_W", "J_N", "J_C", "controlled_D", "policy_D")
        ],
        values,
        1e-8,
    )
    compare([v["policy_all"]], [(C - N) * 100 / n], 1e-8)
    out.append(
        dict(
            stratum=r["key"],
            trials=n,
            disputes=m,
            groups_with_disputes=r["groups_with_dispute"],
            lost=lost,
            rescues=saved,
            net=lost - saved,
            per_group_coverage_cost_pp=25 * (lost - saved) / 73728,
        )
    )
net = sum(row["net"] for row in out)
assert net == 5205
for row in out:
    row["net_share_pct"] = 100 * row["net"] / net
compare([out[-1]["net_share_pct"]], [95.12], 0.005)
with (root / "coverage.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for code, target in zip(("FFF", "FFB", "FBF", "BFF", "BBB"), (1.693, 1.696, 0.509, 1.344, 0.439)):
    assert int(d[code]["trials"]) == 32768
    compare([d[code]["L_pp"], c["loss_" + code]["estimate"]], [target, target], 0.00051)
compare(
    [c["loss_swap_third_F"][s] for s in ("estimate", "p025", "p975")],
    [1.184, 0.818, 1.561],
    0.00051,
)
for arm, vals in [("fixed", [-1.074, -1.448, -1.500]), ("original", [-0.003, 0.003, -0.001])]:
    compare([c["fusion_slot" + str(j) + "_" + arm]["estimate"] for j in (1, 2, 3)], vals, 0.00051)
print("All matched-history and decision-substitution checks passed.")
