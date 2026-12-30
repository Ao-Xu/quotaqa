"""Joint omissions from the permissive parser. Padded positions have zero weight."""

import csv
import json
from pathlib import Path

import numpy as np

p = Path(__file__).resolve().parent
with np.load(p / "title_hits.npz", allow_pickle=False) as f:
    a = f["hits"]
    n = f["support_count"]
ids = json.loads((p / "panels.json").read_text(encoding="utf8"))["MuSiQue_dev_ids"]
assert np.array_equal(n, np.array([int(q[0]) for q in ids]))
assert np.sum(n == 3) == 344 and np.sum(n == 4) == 184
valid = (np.arange(4) < n[:, None])[:, None, :]
assert a.shape == (2, 2, 5, 528, 4, 4)
rows = []
for prompt, pr in enumerate(["examples", "removed"]):
    for name, i in [("base", slice(0, 1)), ("fit", slice(1, None))]:
        miss = 1.0 - a[prompt, :, i].mean(1)
        same = 100 * ((miss.prod(0) * valid).sum(-1).mean(-1) / n).mean()
        ind = 100 * ((miss.mean(2).prod(0) * valid[:, 0, :]).sum(-1) / n).mean()
        rows.append(
            dict(
                prompt=pr,
                stage=name,
                parser="permissive",
                shared=same,
                independent=ind,
                order_pp=same - ind,
            )
        )
assert np.allclose([x["shared"] for x in rows], [52.94, 38.09, 51.78, 45.62], rtol=0, atol=0.005)
with (p / "A_permissive.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

np.testing.assert_allclose(
    [x["order_pp"] for x in rows if x["stage"] == "fit"], [0.613, 0.319], rtol=0, atol=0.000501
)
with (p / "A_pairs.csv").open(encoding="utf8", newline="") as f:
    standard = [
        r
        for r in csv.DictReader(f)
        if r["panel"] == "M34"
        and r["template"] == "O"
        and r["candidates"] == "20"
        and r["parser"] == "valid_lines"
    ]
lookup = {r["level"]: float(r["joint"]) for r in standard}
np.testing.assert_allclose([lookup["base"], lookup["fit"]], [95.20, 38.09], rtol=0, atol=0.00501)
for r in rows:
    print(
        "Permissive",
        r["prompt"],
        r["stage"],
        "shared %.2f%%, order %.3f pp" % (r["shared"], r["order_pp"]),
    )
