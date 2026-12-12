"""Run the whole pipeline with one command: PDF in, SMILES out, then the score.

Each stage keeps its own command (`python -m pipeline.<stage>`), and this
runner calls them in order, each as its own process, stopping at the first
stage that fails:

    frontend      pages, text, molecule regions, crops and tables (--ocr tesseract)
    placeholders  splits drawings at a framed LINKER box into two parts
    reading       MolGlyph and MolScribe read every crop, plus a consensus row
    linking       compound labels to drawings and table rows (once per paper)
    assembly      scaffold plus table substituents into full molecules
    export        predictions.csv and provenance
    score         benchmarks/score.py against the ground truth (internal papers only)

Six internal papers (data/internal/<id>.pdf), every stage, scored:

    uv run python -m pipeline.run --out data/pipeline_runs/2026-12-12_final

One PDF of your own (no ground truth, so no score):

    uv run python -m pipeline.run --pdf paper.pdf --paper-id mypaper --out data/pipeline_runs/mypaper

Resume an existing run from a stage (the earlier stages' files are reused):

    uv run python -m pipeline.run --run data/pipeline_runs/2026-12-12_final --from assembly

The commands that ran, their exit codes and times go into run.json under
`runner`, so a run records how it was made.

AI disclosure: Claude Code wrote this file at Will's request (#24), for his
review. It only calls the stage commands the four module owners wrote; it adds
no processing of its own. Tested on a fresh six-paper run before the PR.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pipeline.stage_io import paper_dirs

REPO = Path(__file__).resolve().parents[1]
STAGES = ("frontend", "placeholders", "reading", "linking", "assembly", "export", "score")


def stage_commands(stage: str, run_dir: Path, args: argparse.Namespace) -> list[list[str]]:
    """The command lines for one stage. Linking runs once per paper; the others once per run."""
    python = [sys.executable, "-m"]
    if stage == "frontend":
        source = (["--pdf", str(args.pdf), "--paper-id", args.paper_id] if args.pdf
                  else ["--pdf-dir", str(args.pdf_dir), "--papers", *args.papers])
        ocr = [] if args.no_ocr else ["--ocr", "tesseract"]
        return [python + ["pipeline.frontend", "--table-strategy", "captions", *ocr,
                          "--device", args.device, *source, "--out", str(run_dir)]]
    if stage == "reading":
        return [python + ["pipeline.reading", str(run_dir), "--device", args.device]]
    if stage == "linking":
        return [python + ["pipeline.linking", str(paper_dir)] for paper_dir in paper_dirs(run_dir)]
    if stage == "score":
        return [[sys.executable, str(REPO / "benchmarks" / "score.py"), str(run_dir)]]
    return [python + [f"pipeline.{stage}", str(run_dir)]]


def selected_stages(start: str, scored: bool) -> list[str]:
    """The stages to run: from `start` to the end, without scoring when there is no ground truth."""
    stages = list(STAGES[STAGES.index(start):])
    return stages if scored else [s for s in stages if s != "score"]


def record(run_dir: Path, log: list[dict], status: str) -> None:
    """Write the commands run so far under `runner` in run.json (skipped if the front end never made one)."""
    path = run_dir / "run.json"
    if not path.is_file():
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["runner"] = {"status": status, "command": ["python", "-m", "pipeline.run", *sys.argv[1:]], "steps": log}
    # The front end writes status "frontend_complete" and a note that no predictions exist. Once the
    # runner has gone further, say what actually ran so the top of run.json is not stale (#25).
    stages = list(dict.fromkeys(step["stage"] for step in log))
    meta["status"] = status
    meta["notes"] = (f"Stages run by pipeline.run: {', '.join(stages)}."
                     + (" predictions.csv is written." if status == "complete" and "export" in stages else ""))
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def run(run_dir: Path, stages: list[str], args: argparse.Namespace) -> int:
    """Run each stage's commands in order; stop at the first nonzero exit and return it."""
    log: list[dict] = []
    for stage in stages:
        # Built just before the stage runs: linking needs the papers/ folders the front end makes.
        for command in stage_commands(stage, run_dir, args):
            print(f"\n=== {stage}: {' '.join(command[1:])}", flush=True)
            started = time.monotonic()
            code = subprocess.run(command, cwd=REPO).returncode
            log.append({"stage": stage, "command": command[1:], "exit": code,
                        "seconds": round(time.monotonic() - started, 1),
                        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            if code != 0:
                print(f"\n{stage} failed (exit {code}); later stages were not run.", file=sys.stderr)
                record(run_dir, log, f"error at {stage}")
                return code
    record(run_dir, log, "complete")
    print(f"\nDone: {run_dir / 'predictions.csv'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path, help="a new run folder, e.g. data/pipeline_runs/<date>_<name>")
    where.add_argument("--run", type=Path, help="an existing run folder to continue (with --from)")
    parser.add_argument("--from", dest="start", choices=STAGES, help="first stage to run (default: frontend for "
                        "--out; required with --run)")
    parser.add_argument("--pdf", type=Path, help="one PDF instead of the six internal papers (needs --paper-id)")
    parser.add_argument("--paper-id", help="paper_id for --pdf")
    parser.add_argument("--pdf-dir", type=Path, default=REPO / "data" / "internal", help="folder of <paper_id>.pdf")
    parser.add_argument("--papers", nargs="+", default=["1", "2", "4", "6", "16", "19"],
                        help="paper IDs in --pdf-dir (default: the six internal papers)")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps, for detection and reading")
    parser.add_argument("--no-ocr", action="store_true", help="skip tesseract (tables without a text layer stay empty)")
    parser.add_argument("--no-score", action="store_true", help="stop after export")
    args = parser.parse_args(argv)

    if args.pdf and not args.paper_id:
        parser.error("--pdf needs --paper-id")
    if args.run:
        if not args.start:
            parser.error("--run needs --from <stage>")
        if args.start == "frontend":
            parser.error("the front end writes a new folder: use --out instead of --run")
        if not (args.run / "run.json").is_file():
            parser.error(f"{args.run} has no run.json; is it a pipeline run folder?")
    elif args.start not in (None, "frontend"):
        parser.error("--out starts a new run from the front end; use --run to resume an existing one")
    run_dir = args.out or args.run
    scored = not (args.pdf or args.no_score)
    return run(run_dir, selected_stages(args.start or "frontend", scored), args)


if __name__ == "__main__":
    sys.exit(main())
