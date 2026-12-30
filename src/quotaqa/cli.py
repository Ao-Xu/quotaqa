"""Local entry points. Import accelerator dependencies only for fitting or scoring."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import qnli
from .metrics import summarize


def rotated(groups):
    """Keep the request as the outer unit. The four rotations are dependent."""
    return [row[i:] + row[:i] for row in groups for i in range(4)]


def schedule(bank, seed, k):
    if k == 2:
        return qnli.plans(bank, seed)
    if seed not in qnli.SEEDS[:4]:
        raise ValueError("Noncentral counts use the first four seeds")
    return qnli.quota_plans(bank, seed, k)


def check(args):
    bank = qnli.load_data(args.data)
    print("requests", {k: len(bank[k]) for k in ("fit", "dev", "probe", "fresh")})
    for k in (1, 2, 3):
        for seed in qnli.SEEDS if k == 2 else qnli.SEEDS[:4]:
            schedules = schedule(bank, seed, k)
            audits = {
                arm: qnli.sign(bank, plan) if k == 2 else qnli.quota_sign(bank, plan, k)
                for arm, plan in schedules.items()
            }
            if len({v["exposure"] for v in audits.values()}) != 1:
                raise ValueError("Mismatched item-by-slot exposure")
            if dict(audits["F"]["hist"]) != {str(k): 192 * 8}:
                raise ValueError("Fixed quota violated")
            print(k, seed, ",".join(schedules), audits["F"]["exposure"])


def fit(args):
    from . import probe, reader

    if args.output.exists():
        raise FileExistsError(args.output)
    bank = qnli.load_data(args.data)
    plans = schedule(bank, args.seed, args.count)
    if args.arm not in plans:
        raise ValueError("Unsupported arm for this count and seed")
    model = reader.load_reader(str(args.model), args.seed)
    probe.frame(model, 4)
    for i, batch in enumerate(plans[args.arm], 1):
        requests = [
            dict(prompt=qnli.texts(bank, x), goal=qnli.answer(qnli.truth(bank, x))) for x in batch
        ]
        info = reader.step(model, requests, date_string=probe.DATE)
        if i % 16 == 0:
            print(i, info, flush=True)
    args.output.mkdir(parents=True)
    model.save(args.output)


def score(args):
    from . import probe, reader

    if args.output.exists():
        raise FileExistsError(args.output)
    bank = qnli.load_data(args.data)
    model = reader.load_reader(str(args.model), args.seed, args.adapter)
    groups = rotated(bank[args.panel])
    scores = probe.trees(model, bank, groups, args.batch_size)
    y = np.array([qnli.truth(bank, g) for g in groups], dtype=bool)
    ids = np.array([[bank["rows"][i][3] for i in g] for g in groups])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, margins=scores, y=y, ids=ids, panel=args.panel)


def compare(args):
    with (
        np.load(args.first, allow_pickle=False) as a,
        np.load(args.second, allow_pickle=False) as b,
    ):
        if any(not np.array_equal(a[k], b[k]) for k in ("ids", "y", "panel")):
            raise ValueError("Check panel names, item order and labels before pairing")
        result = summarize(a["margins"], b["margins"], a["y"])
    print(json.dumps(result, indent=2))


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = argparse.ArgumentParser(description="QNLI quota learning and replay")
    sub = parser.add_subparsers(required=True)
    for name, func in (("check", check), ("fit", fit), ("score", score), ("compare", compare)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name == "compare":
            p.add_argument("first", type=Path)
            p.add_argument("second", type=Path)
            continue
        p.add_argument("--data", required=True, type=Path)
        if name == "check":
            continue
        p.add_argument("--seed", choices=qnli.SEEDS, default=qnli.SEEDS[0], type=int)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "fit":
            p.add_argument("--arm", required=True, choices=list("FNU"))
            p.add_argument("--count", choices=(1, 2, 3), default=2, type=int)
        else:
            p.add_argument("--adapter", type=Path, required=True)
            p.add_argument("--panel", choices=("fresh", "dev"), default="fresh")
            p.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
