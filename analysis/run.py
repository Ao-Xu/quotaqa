"""Run analysis checks in isolated scratch space with external inputs."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CHECKS = (
    "index_check.py",
    "audit.py",
    "decisions/check.py",
    "decisions/replay_intervals.py",
    "validation.py",
    "followup/check.py",
    "replays/check.py",
    "replays/coupling.py",
    "replays/pairing_levels.py",
    "replays/disagreement.py",
    "replays/disjoint_disagreement.py",
)
FIGURES = ("replays/order_plot.py", "replays/plot.py", "replays/edit_plot.py")


def stage(zip_path, work):
    """Read only numerical inputs. Never import or unpack supplied Python files."""
    with ZipFile(zip_path) as z:
        for member in z.infolist():
            name = member.filename
            if "\\" in name or ":" in name or ".." in name.split("/") or name.startswith("/"):
                raise ValueError("Invalid path in input archive")
            rel = Path(name)
            if (
                not rel.parts
                or rel.parts[0] not in {"data", "decisions", "followup"}
                or rel.suffix not in {".npz", ".json", ".csv"}
            ):
                continue
            target = work / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as f, target.open("xb") as out:
                shutil.copyfileobj(f, out)
    sources = [
        p
        for folder in (HERE, HERE / "decisions", HERE / "followup", HERE / "replays")
        for p in folder.glob("*.py")
        if p.name != "run.py"
    ]
    for p in sources:
        dest = work / p.relative_to(HERE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)


def run(inputs, output, figures=False):
    if not inputs.is_file():
        raise FileNotFoundError(inputs)
    if output.exists():
        raise FileExistsError(output)
    env = dict(
        os.environ,
        PYTHONPATH=str(HERE.parent / "src"),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    env.pop("PYTHONOPTIMIZE", None)
    with TemporaryDirectory(prefix="quotaqa-") as temp:
        work = Path(temp)
        stage(inputs, work)
        output.mkdir(parents=True)
        original = {p: p.read_bytes() for p in work.rglob("*.csv")}
        jobs = [(cmd,) for cmd in CHECKS]
        if figures:
            jobs.extend((cmd, str(output / "figures")) for cmd in FIGURES)
        for i, args in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {args[0]}", flush=True)
            with (output / (args[0].replace("/", "-")[:-3] + ".log")).open("wb") as log:
                proc = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", *args],
                    cwd=work,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                print(Path(log.name).read_text("utf8", errors="replace")[-1600:], file=sys.stderr)
                proc.check_returncode()
        for p in work.rglob("*.csv"):
            if p in original and original[p] == p.read_bytes():
                continue
            dest = output / p.relative_to(work)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    print(f"Completed {len(jobs)} steps. Reports in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="External inputs.zip")
    parser.add_argument("--output", type=Path, required=True, help="A new report directory")
    parser.add_argument("--figures", action="store_true", help="Also render the empirical figures")
    args = parser.parse_args()
    run(args.inputs.resolve(), args.output.resolve(), args.figures)
