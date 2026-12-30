"""Audit the binary disagreement version of H on the disjoint BoolQ sets."""

from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
z = np.load(base / "data/disjoint.npz", allow_pickle=False)
q, l = z["scores"] > 0
l = l[:, :, ::-1]
assert q.shape == l.shape == (2, 3, 2, 395, 4, 4)


# pair all of the four rotations, including coincidences, and compare to their diagonal
def paired(a, b):
    return (a[..., :, None, :] * b[..., None, :, :]).mean((-1, -2, -3))


def gap(a, b):
    return paired(a, b) - (a * b).mean((-1, -2))


ind = (paired(q, ~l) + paired(~q, l)).mean((1, 2, 3))
shared = (q != l).mean((1, 2, 3, 4, 5))
g = z["gold"][:, None, :]
H = -gap(q != g, l != g).mean((1, 2, 3))
assert np.allclose((ind - shared) / 2, H, atol=1e-12, rtol=0)
a, b = 100 * (ind - shared)
assert [round(v, 2) for v in (a, b, a - b, (a - b) / 2)] == [9.94, 0.04, 9.90, 4.95]
assert np.allclose(ind * 100, [28.54, 13.58], rtol=0, atol=0.005)
assert np.allclose(shared * 100, [18.60, 13.54], rtol=0, atol=0.005)
print("Disagreement in percent (fixed, uniform)")
print("Independent orders", ind * 100)
print("Shared orders", shared * 100)
print("Reduction under fixed minus reduction under uniform (pp)", a - b)
print("Disjoint BoolQ disagreement and coverage checks passed.")
