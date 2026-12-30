from argparse import Namespace

import numpy as np
import pytest

from quotaqa import estimate
from quotaqa.cli import compare
from quotaqa.metrics import order_cost, paired_trials, rollout, summarize


def test_order_alignment_and_covariance():
    r = np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0]])
    aligned = estimate.unroll(r)
    assert order_cost(aligned, aligned) == 0
    assert order_cost(r, r) == 25
    assert order_cost(r, 1 - r) == -25


def test_uniform_top_two_ties():
    scores = np.zeros((1, 2, 3, 10))
    gold = np.array([[3, 6]])
    np.testing.assert_allclose(estimate.top_prob(scores, gold), 1 / 45)
    scores[..., 3] = 1
    np.testing.assert_allclose(estimate.top_prob(scores, gold), 1 / 9)


def test_causal_path_and_hook():
    tree = -np.ones((1, 15))
    tree[0, [0, 5, 12]] = 1
    y, _ = rollout(tree)
    assert y.tolist() == [[True, False, True, True]]
    forced, margin = rollout(tree, 2, 0)
    assert forced.tolist() == [[True, False, False, False]]
    assert margin[0, 2] > 0


def test_write_back_can_destroy_coverage():
    a = -np.ones((1, 15))
    b = a.copy()
    b[0, 3] = 1
    a[0, 8] = b[0, 8] = 1
    y = np.array([[0, 0, 1, 0]])
    view = summarize(a, b, y)
    assert view["all"]["lost"] == 1
    assert view["all"]["joint_change_pp"] == 100
    assert view["all"]["gamma_pp"] == 50
    assert view["k2"] == {"n": 0}


def test_pair_identity_and_fixed_margins():
    rng = np.random.default_rng(17)
    a, b = rng.normal(size=(2, 96, 15))
    y = rng.integers(2, size=(96, 4))
    v = paired_trials(a, b, y)
    for name in ("own", "right", "wrong"):
        z = v[name]
        np.testing.assert_array_equal(z["joint"], z["individual"] - 0.5 * z["disagree"])
    # Directly enumerate the two shared and two opposite histories.
    err = [[rollout(t, 2, j)[0][:, 3] != y[:, 3] for j in (0, 1)] for t in (a, b)]
    direct = sum(
        (1 if j == k else -1) * 0.5 * (err[0][j] & err[1][k]) for j in (0, 1) for k in (0, 1)
    )
    np.testing.assert_array_equal(direct, v["gamma"])
    np.testing.assert_array_equal(v["dispute"], paired_trials(b, a, y)["dispute"])


def test_alignment_guard(tmp_path):
    paths = [tmp_path / f"{i}.npz" for i in range(2)]
    for i, p in enumerate(paths):
        np.savez(p, y=np.zeros((1, 4)), ids=np.roll(np.arange(4), i), panel="dev")
    with pytest.raises(ValueError, match="item order"):
        compare(Namespace(first=paths[0], second=paths[1]))


@pytest.mark.parametrize("bad", [np.ones((1, 16)), np.full((1, 15), np.nan)])
def test_malformed_tree(bad):
    with pytest.raises(ValueError):
        rollout(bad)


def test_position_only_errors_have_zero_within_position_alignment():
    from quotaqa.grouping import orders

    order = np.asarray([orders({"order": list(range(4))}, True)])
    scores = np.ones((2, 2, 3, 2, 1, 24, 4))
    scores[:, 0, ..., :2] = -1
    stats = estimate.components(scores, order, np.zeros((1, 4)))
    np.testing.assert_allclose(stats["between"][0], 0.25)
    np.testing.assert_allclose(stats["within"], 0.0)
