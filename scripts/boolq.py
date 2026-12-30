"""Rebuild the original-pool training batches. GPU fitting is opt-in and requires local weights."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from quotaqa.grouping import plans


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare(directory, inputs, seed, arm, validation=None):
    import pyarrow.parquet as pq

    with ZipFile(inputs) as z:
        d = json.loads(z.read("data/index.json"))
        plan_hashes = json.loads(z.read("data/plans.json"))
    files = {
        "train.parquet": directory / "train.parquet",
        "validation.parquet": (validation or directory) / "validation.parquet",
    }
    for name, p in files.items():
        assert digest(p) == d["sha256"][name]

    def rows(name):
        return [
            dict(q=r["question"], p=r["passage"], y=int(r["answer"]))
            for r in pq.read_table(files[name]).to_pylist()
        ]

    raw = rows("train.parquet")
    fit = d["boolq"]["fit"]
    bank = dict(rows=[raw[j] for j in fit], fit=list(range(len(fit))))
    sched = plans(bank, seed)[arm]
    assert plan_digest(sched) == plan_hashes[str(seed)][arm]
    dev = dict(rows=rows("validation.parquet"))
    test = []
    for k, row in enumerate(d["boolq"]["main"]):
        for rot in range(4):
            o = row["order"]
            test.append(dict(row, order=o[rot:] + o[:rot], id=4 * k + rot))
    print("Checked", len(sched), "updates and", len(test), "evaluation rotations.")
    return bank, sched, dev, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser.add_argument("data", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--seed", type=int, choices=[71317, 71327, 71339, 71347], default=71317)
    parser.add_argument("--arm", choices=["F", "U", "M25", "M50", "M75", "M90", "M95"], default="F")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.model is None) != (args.output is None):
        parser.error("Supply both --model and --output for training.")
    bank, sched, dev, test = prepare(
        args.data, args.inputs, args.seed, args.arm, args.validation_dir
    )
    if args.model is None:
        return
    from quotaqa import boolq, reader

    args.output.mkdir(exist_ok=False, parents=True)
    model = reader.load_reader(str(args.model), args.seed)
    for i, group in enumerate(sched):
        progress = reader.step(model, [boolq.make(bank, r) for r in group])
        if (i + 1) % 16 == 0:
            print(i + 1, progress, flush=True)
    model.save(args.output / "adapter")
    rec = [dict(boolq.make(dev, r), id=r["id"]) for r in test]
    outputs, _ = boolq.measure(model, rec, reader.Quiet(), False)
    z = np.asarray([outputs[i][0] + outputs[i][2:] for i in range(len(test))], dtype=np.float32)
    assert z.shape == (1580, 6) and np.isfinite(z).all()
    y = np.array([r["gold"] for r in rec], bool).reshape(395, 4, 4)
    ids = np.array([[r["idx"][j] for j in r["order"]] for r in test]).reshape(395, 4, 4)
    np.savez_compressed(
        args.output / "scores.npz",
        y=y,
        ids=ids,
        scores=z.reshape(395, 4, 6),
        seed=args.seed,
        arm=args.arm,
    )


if __name__ == "__main__":
    main()
