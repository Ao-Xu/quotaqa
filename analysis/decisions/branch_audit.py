"""Each row is a paired rotation event. No labels are used for the prefix flag."""

import csv
from pathlib import Path

import numpy as np

p = Path(__file__).resolve().parent
d = np.load(p / "branches.npz", allow_pickle=False)
rows = []
for key in d.files:
    task, rule = key.split("_")
    if rule == "gold":
        continue
    y = d[task + "_gold"][None, None]
    x = d[key]
    q, l = np.broadcast_arrays(x[0, :, None], x[1, None, :])
    fire = q[..., 2] != l[..., 2]
    mark = (q[..., 0] != q[..., 1]) & (l[..., 0] != l[..., 1])
    same = y[..., 2] == y[..., 3]

    def last(z):
        return np.where(fire & (z[..., 2] != y[..., 2]), z[..., 4], z[..., 3])

    before = (q[..., 3] != y[..., 3]) & (l[..., 3] != y[..., 3])
    after = (last(q) != y[..., 3]) & (last(l) != y[..., 3])
    new = after & ~before
    recovered = before & ~after
    if key == "QNLI_F":
        assert (fire.sum(), new.sum(), recovered.sum()) == (21750, 8221, 301)
        assert new.any(axis=(0, 1)).sum() == 690
        assert new.reshape(*new.shape[:2], -1, 4).any(axis=(0, 1, 3)).sum() == 427
        i = 184 * 4
        assert (y[0, 0, i] == [1, 0, 1, 1]).all()
        assert (q[:, :, i, :4] == [1, 0, 0, 1]).all() and (l[:, :, i, :4] == [1, 0, 1, 0]).all()
        assert not last(q)[:, :, i].any() and not last(l)[:, :, i].any()
    assert (fire | (before == after)).all()
    for name, condition in [
        ("all", fire),
        ("both_one", fire & mark),
        ("other", fire & ~mark),
        ("both_one_gold_same", fire & mark & same),
        ("both_one_gold_differ", fire & mark & ~same),
    ]:
        sel = condition
        rows.append(
            dict(
                dataset=task,
                arm=rule,
                stratum=name,
                events=int(sel.sum()),
                groups=int(sel.reshape(*sel.shape[:2], -1, 4).any(axis=(0, 1, 3)).sum()),
                new_losses=int(new[sel].sum()),
                recoveries=int(recovered[sel].sum()),
                joint_before=int(before[sel].sum()),
                joint_after=int(after[sel].sum()),
                delta_pp=100 * (int(new[sel].sum()) - int(recovered[sel].sum())) / before.size,
            )
        )
    if rule in ("F", "N", "U"):
        print(key, [(r["events"], r["new_losses"], r["recoveries"]) for r in rows[-5:]])
with (p / "breakdown.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
