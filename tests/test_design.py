"""Properties of the randomizers. Every example is constructed in memory."""

from itertools import product
from random import Random

from quotaqa import evidence, grouping, qnli, screens, titles
from quotaqa.cli import rotated


def test_all_feasible_quota_margins():
    rng = Random(123)
    for margins in product(range(9), repeat=4):
        if sum(margins) not in (8, 16, 24):
            continue
        k = sum(margins) // 8
        matrix = qnli.assign(margins, k, rng)
        assert tuple(map(sum, zip(*matrix))) == margins
        assert all(sum(row) == k for row in matrix)


def test_matched_allocation():
    rng = Random(5)
    for k in (1, 2, 3):
        cells = list(enumerate(rng.sample([0] * (32 - 8 * k) + [1] * (8 * k), 32)))
        original = [cells[i : i + 4] for i in range(0, len(cells), 4)]
        for fixed in (True, False):
            result = qnli.allocate(original, k, rng, fixed)
            assert list(map(sorted, zip(*result))) == list(map(sorted, zip(*original)))
            if fixed:
                assert all(sum(y for _, y in row) == k for row in result)


def test_boolq_schedules():
    d = dict(fit=list(range(80)), rows=[dict(y=i % 2) for i in range(80)])
    plans = grouping.plans(d, 17)

    def locations(batch):
        return {
            i: (j, r["letters"][j], r["order"].index(j))
            for r in batch
            for j, i in enumerate(r["idx"])
        }

    for fixed, uniform in zip(plans["F"], plans["U"]):
        assert len(locations(fixed)) == 32
        assert locations(fixed) == locations(uniform)
        assert all(sum(j % 2 for j in g["idx"]) == 2 for g in fixed)
    previous = set()
    for arm, n in zip(("M25", "M50", "M75", "M90", "M95"), (48, 96, 144, 173, 182)):
        selected = {i for i, r in enumerate(plans[arm]) if r is plans["F"][i]}
        assert previous < selected and len(selected) == n
        previous = selected


def test_rotations_do_not_interleave_questions():
    assert rotated([[0, 1, 2, 3], [4, 5, 6, 7]])[3:5] == [[3, 0, 1, 2], [4, 5, 6, 7]]


def test_group_screen_links_transitive_overlap():
    d = {"fit": list(range(4)), "rows": [dict(q=str(i), title=str(i), p=str(i)) for i in range(4)]}
    d["rows"][1]["title"] = "0"
    d["rows"][2]["p"] = "1"
    groups = screens.groups(d)
    assert sorted(map(len, groups)) == [1, 3]
    a, b = screens.partition(dict(rows=[dict(y=i % 2) for i in range(4)]), groups, 1).values()
    assert not set(a) & set(b)
    assert sorted(a + b) == list(range(4))


def test_passage_layouts_match_by_slot():
    for j in range(12):
        plans = evidence.group(str(j), [2, 7], "q", 13)
        assert all(len(set(g[0]) & {2, 7}) == 1 for g in plans["F"])
        for axis in range(3):

            def slots(layout):
                return {item: i for row in layout for i, item in enumerate(row[axis])}

            assert slots(plans["F"]) == slots(plans["U"])
        for layout in grouping.views(str(j)):
            for axis in range(3):
                assert sorted(v for row in layout for v in row[axis]) == list(range(10))


def test_strict_title_parsing():
    candidates = ["one", "two", "three"]
    assert titles.parse(titles.target(["three", "one"]), candidates, True) == [
        [2, 0],
        True,
        0,
        0,
        0,
    ]
    malformed = titles.target(["one", "missing", "one"])
    assert titles.parse(malformed, candidates, True) == [[0], False, 1, 0, 1]
    assert not titles.parse(titles.target(["one"]), candidates, False)[1]
