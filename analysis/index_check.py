"""Check public keys and the row, passage and rotation axes. Optional raw sources can be joined by identifier."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from quotaqa.grouping import hx, lengths, perm, views

ROOT = Path(__file__).resolve().parent / "data"


def read(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as f:
        return {
            k: f[k]
            for k in f.files
            if k.endswith(("_gold", "_cluster"))
            or k in ("gold", "ys", "orders", "together", "labels", "cl", "y4", "y6", "y8")
        }


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for part in iter(lambda: fp.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def get_index():
    p = ROOT / "index.json"
    assert digest(p) == "72dbc5a9dab928e41feb33cacbd2c3ebc2ce0d2b9764f310b8b4ec81600c4def"
    return json.loads(p.read_text("utf-8"))


def run():
    d = get_index()
    extra = ROOT / "other-panels.json"
    assert digest(extra) == "65efc139e6c22855fae70014af72186d80b2b81326d036b4187ca4a575d08a26"
    panels = json.loads(extra.read_text("utf-8"))["panels"]
    for name, n in [
        ("multirc_dev", 953),
        ("multirc_natural_train", 3112),
        ("wikiqa", 560),
        ("quail", 1984),
        ("Cosmos", 2926),
        ("LogiQA", 630),
        ("sciq", 875),
    ]:
        rows = panels[name]
        assert len(rows) == n
        if name == "multirc_natural_train":
            assert len(set(rows)) == n
            continue
        assert len({r.get("id", r.get("row")) for r in rows}) == n
        for row in rows:
            assert sorted(row["order"]) == list(range(len(row["order"])))
    b = d["boolq"]
    y = read("fit")["labels"]
    assert len(set(b["fit"])) == len(y) == 3887
    for part in b["parts"]:
        assert sorted(part["A"] + part["B"]) == list(range(3887))
        assert sum(y[part["A"]]) == sum(y[part["B"]]) == 1227
    assert len(b["parts"]) == 3
    assert len(b["main"]) == 395
    assert len({v for row in b["main"] for v in row["idx"]}) == 1580
    s = read("scale")
    g = read("disjoint")["gold"]
    by_row = {j: int(y) for row, ys in zip(b["main"], g) for j, y in zip(row["idx"], ys)}
    assert all(
        sorted(r["letters"]) == list("ABCD") and sorted(r["order"]) == list(range(4))
        for r in b["main"]
    )

    def ordered(r):
        return [by_row[r["idx"][j]] for j in r["order"]]

    y0 = [ordered(r) for r in b["main"]]
    assert np.array_equal(y0, read("quota")["gold"]) and np.array_equal(y0, s["B_gold"])
    nested = lengths(b)
    for k in "468":
        assert np.array_equal([ordered(r[k]) for r in nested], read("length")["y" + k])
    assert len(set(x["id"] for x in d["multirc"])) == 242
    for p, n in [("M", 196), ("R", 408)]:
        rows = d["mctest"][p]
        assert len(rows) == len({(x["doc"], x["question"]) for x in rows}) == 4 * n
        assert len(set(x["doc"] for x in rows)) == n
        assert len(set(zip([r["doc"] for r in rows], s[p + "_cluster"]))) == n
        assert all(sorted(r["order"]) == list(range(4)) for r in rows)
    h = d["hotpot"]
    streams = h["fit"]
    assert len(streams) == 8 and all(len(x) == 768 for x in streams.values())
    fit = {r["id"] for st in streams.values() for r in st}
    assert len(fit) == 6144
    for st in streams.values():
        for r in st:

            def settings(a):
                pair = r[a]
                assert sorted(i for row in pair for i in row[0]) == list(range(10))
                return {
                    j: (i, row[1].index(j), row[2].index(j))
                    for row in pair
                    for i, j in enumerate(row[0])
                }

            assert settings("F") == settings("U")
    val = h["validation"]
    assert len(set(r["id"] for r in val)) == 7323
    for r in val:
        q = r["id"]
        a, o = perm("hp-anchor-v1", q, r["ys"])
        first = perm("hp-test-group-v1", q, range(10))[:5]
        assert a == r["target"] and ((a in first) == (o in first)) == r["co"]
    assert np.array_equal([r["cluster"] for r in val if r["co"]], read("prefix_support")["cl"])
    layout = h["layout"] + h["layout_reserve"]
    assert len(layout) == len(set(layout)) == 2176
    assert (
        len(set(layout) | set(h["prior_unfitted"]) | fit | {r["id"] for r in val})
        == 2176 + 6404 + 7323
    )
    assert layout == sorted(layout, key=lambda q: hx("rev2-fresh-v1", q))
    z = read("layout")
    for i, q in enumerate(h["layout"]):
        for a, pair in enumerate(views(q)):
            assert bool(z["together"][i, a]) == any(set(z["ys"][i]) <= set(g[0]) for g in pair)
            for j in range(5):
                assert np.array_equal(
                    z["orders"][i, a, j], sum((r[2][j:] + r[2][:j] for r in pair), [])
                )
    print(
        "Public index and stored axes agree. BoolQ 395 groups, MultiRC 242, MCTest 2416, HotpotQA 6144/7323/2048."
    )


def join(paths):
    import pyarrow.parquet as pq

    d = get_index()
    files = {f: next(p / f for p in paths if (p / f).exists()) for f in d["sha256"]}
    for k, p in files.items():
        assert digest(p) == d["sha256"][k], k
    b = d["boolq"]
    for f, idx, y in [
        ("train.parquet", b["fit"], read("fit")["labels"]),
        (
            "validation.parquet",
            [j for row in b["main"] for j in row["idx"]],
            read("disjoint")["gold"].ravel(),
        ),
    ]:
        assert np.array_equal(
            pq.read_table(files[f], columns=["answer"])["answer"].to_numpy()[idx], y
        )
    with zipfile.ZipFile(files["multi.zip"]) as z:
        qs = {
            "m%dq%d" % (a["idx"], q["idx"]): [e["label"] for e in q["answers"]]
            for a in map(json.loads, z.read("MultiRC/train.jsonl").splitlines())
            for q in a["passage"]["questions"]
        }
        assert all(qs[r["id"]] == r["labels"] for r in d["multirc"])
    print("BoolQ and MultiRC source labels agree.")
    keys = {}
    with (
        zipfile.ZipFile(files["mctest.zip"]) as m,
        zipfile.ZipFile(files["MCTestAnswers.zip"]) as t,
    ):
        for size in (160, 500):
            for split in ("train", "dev", "test"):
                stem = "mc%d.%s" % (size, split)
                docs = m.read("MCTest/" + stem + ".tsv").decode("utf-8-sig").splitlines()
                ans = (
                    (
                        t.read("MCTestAnswers/" + stem + ".ans")
                        if split == "test"
                        else m.read("MCTest/" + stem + ".ans")
                    )
                    .decode("utf-8-sig")
                    .splitlines()
                )
                assert len(docs) == len(ans)
                for doc, k in zip(docs, ans):
                    keys[doc.split("\t")[0]] = k.split()
    s = read("scale")
    for p, rows in d["mctest"].items():
        for i, r in enumerate(rows):
            correct = "ABCD".index(keys[r["doc"]][r["question"]])
            assert np.array_equal([int(j == correct) for j in r["order"]], s[p + "_gold"][i]), (
                p,
                i,
                r["doc"],
            )
    print("MCTest story, question and option keys agree.")
    h = d["hotpot"]
    fit = {r["id"]: r for lst in h["fit"].values() for r in lst}
    y = {r["id"]: r["ys"] for r in h["validation"]}
    y.update(zip(h["layout"], read("layout")["ys"].tolist()))
    wanted = set(fit) | set(y)
    for name in ["hotpot.parquet", "train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]:
        for b in pq.ParquetFile(files[name]).iter_batches(
            batch_size=512, columns=["id", "context.title", "supporting_facts.title"]
        ):
            for row in b.to_pylist():
                i = row["id"]
                if i not in wanted:
                    continue
                wanted.remove(i)
                supports = set(row["supporting_facts"]["title"])
                gold = [k for k, t in enumerate(row["context"]["title"]) if t in supports]
                assert len(gold) == 2
                if i in fit:
                    assert all(len(set(r[0]) & set(gold)) == 1 for r in fit[i]["F"])
                else:
                    assert sorted(y[i]) == gold
    assert not wanted
    print("HotpotQA support indices and fixed training counts agree.")


if __name__ == "__main__":
    import sys

    run()
    if len(sys.argv) > 1:
        join([Path(p) for p in sys.argv[1:]])
