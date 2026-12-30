"""Check that code in a supplied archive never becomes part of a replay."""

import runpy
from pathlib import Path
from zipfile import ZipFile

import pytest

stage = runpy.run_path(str(Path(__file__).resolve().parents[1] / "analysis" / "run.py"))["stage"]


def test_stage_keeps_repo_code(tmp_path):
    inputs = tmp_path / "input.zip"
    with ZipFile(inputs, "w") as z:
        z.writestr("data/index.json", "{}")
        z.writestr("decisions/check.py", "unexpected")
        z.writestr("data/eval.py", "unexpected")
        z.writestr("data/weights.bin", b"")
    work = tmp_path / "work"
    stage(inputs, work)
    assert (work / "data/index.json").is_file()
    assert not (work / "data/eval.py").exists()
    assert not (work / "data/weights.bin").exists()
    assert (work / "decisions/check.py").read_bytes() == (
        Path(__file__).resolve().parents[1] / "analysis/decisions/check.py"
    ).read_bytes()


@pytest.mark.parametrize(
    "name", ["data/../../escape.csv", "data/..\\escape.csv", "/tmp/file.csv", "C:/file.json"]
)
def test_reject_nonlocal_paths(tmp_path, name):
    inputs = tmp_path / "input.zip"
    with ZipFile(inputs, "w") as z:
        z.writestr(name, "x")
    with pytest.raises(ValueError, match="Invalid path"):
        stage(inputs, tmp_path / "work")
