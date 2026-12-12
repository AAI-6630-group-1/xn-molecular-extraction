"""Tests for pipeline/run.py: stage order, resume rules and stopping at a failed stage. No models load."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import run as runner  # noqa: E402


def _args(argv: list[str]):
    """Parse runner arguments the way main() does, without running anything."""
    captured = {}

    def fake_run(run_dir, stages, args):
        captured.update(run_dir=run_dir, stages=stages, args=args)
        return 0

    original = runner.run
    runner.run = fake_run
    try:
        assert runner.main(argv) == 0
    finally:
        runner.run = original
    return captured


def _fake_run_folder(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    for paper in ("19", "2", "16"):
        (run_dir / "papers" / paper).mkdir(parents=True)
    (run_dir / "run.json").write_text("{}\n", encoding="utf-8")
    return run_dir


def test_new_run_does_every_stage_in_order(tmp_path):
    got = _args(["--out", str(tmp_path / "new")])
    assert got["stages"] == list(runner.STAGES)


def test_one_pdf_is_not_scored(tmp_path):
    got = _args(["--out", str(tmp_path / "new"), "--pdf", "x.pdf", "--paper-id", "x"])
    assert "score" not in got["stages"] and got["stages"][0] == "frontend"


def test_resume_starts_at_the_named_stage(tmp_path):
    run_dir = _fake_run_folder(tmp_path)
    got = _args(["--run", str(run_dir), "--from", "assembly"])
    assert got["stages"] == ["assembly", "export", "score"]


@pytest.mark.parametrize("argv", [
    ["--run", "{run}"],                          # --run without --from
    ["--run", "{run}", "--from", "frontend"],    # the front end needs a new folder
    ["--out", "{new}", "--from", "reading"],     # --out always starts at the front end
    ["--out", "{new}", "--pdf", "x.pdf"],        # --pdf without --paper-id
])
def test_bad_combinations_are_refused(tmp_path, argv):
    run_dir = _fake_run_folder(tmp_path)
    argv = [a.format(run=run_dir, new=tmp_path / "new") for a in argv]
    with pytest.raises(SystemExit):
        runner.main(argv)


def test_frontend_command_uses_captions_and_ocr(tmp_path):
    args = _args(["--out", str(tmp_path / "new")])["args"]
    (command,) = runner.stage_commands("frontend", tmp_path / "new", args)
    assert command[2] == "pipeline.frontend"
    assert command[command.index("--table-strategy") + 1] == "captions"
    assert command[command.index("--ocr") + 1] == "tesseract"


def test_linking_runs_once_per_paper_in_paper_order(tmp_path):
    run_dir = _fake_run_folder(tmp_path)
    args = _args(["--run", str(run_dir), "--from", "linking"])["args"]
    commands = runner.stage_commands("linking", run_dir, args)
    assert [Path(c[-1]).name for c in commands] == ["2", "16", "19"]


def test_a_failed_stage_stops_the_run_and_is_recorded(tmp_path, monkeypatch):
    run_dir = _fake_run_folder(tmp_path)
    args = _args(["--run", str(run_dir), "--from", "assembly"])["args"]
    calls = []

    def fake_subprocess(command, cwd):
        calls.append(command)
        return subprocess.CompletedProcess(command, 3 if "pipeline.assembly" in command else 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_subprocess)
    assert runner.run(run_dir, ["assembly", "export", "score"], args) == 3
    assert len(calls) == 1  # export and score never ran
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["runner"]["status"] == "error at assembly"
    assert meta["runner"]["steps"][0]["exit"] == 3
    assert meta["status"] == "error at assembly"
    assert "predictions.csv" not in meta["notes"]


def test_a_finished_run_replaces_the_front_end_status(tmp_path, monkeypatch):
    run_dir = _fake_run_folder(tmp_path)
    (run_dir / "run.json").write_text(json.dumps({
        "status": "frontend_complete",
        "notes": "Front-end stage only: reading, linking, assembly and export are not run, so there is no predictions.csv.",
    }) + "\n", encoding="utf-8")
    args = _args(["--run", str(run_dir), "--from", "assembly"])["args"]
    monkeypatch.setattr(runner.subprocess, "run", lambda command, cwd: subprocess.CompletedProcess(command, 0))
    assert runner.run(run_dir, ["assembly", "export", "score"], args) == 0
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete"
    assert meta["notes"] == "Stages run by pipeline.run: assembly, export, score. predictions.csv is written."
