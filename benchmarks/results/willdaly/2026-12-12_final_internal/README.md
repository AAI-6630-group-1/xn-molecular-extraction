# Final run: all six internal papers, full pipeline (2026-12-12)

The Phase 2 final run, after the Dec 11 code freeze. Part of #25.

Code at `main` 0cae143 (nothing merged after PR #129 on Dec 6), laptop CPU
(M1 Pro), Tesseract 5.5.5 for table OCR. Settings and package versions are in
`run.json`.

```bash
uv sync --extra ocr
uv run python -m pipeline.run --out data/pipeline_runs/2026-12-12_final --device cpu
```

`pipeline.run` runs every stage (front end, placeholders, reading, linking,
assembly, export) and then `benchmarks/score.py`. A dry run on the same commit
on Dec 11 produced a byte-identical `predictions.csv` (after sorting), so the
pipeline is deterministic on this machine.

Left out (about 120 MB): page images, crops, `text.jsonl` (the papers' full
text stays out of the public repo, see PR #127) and `pages.jsonl` (it only
points to the page images). Rerun the command above to get them.

## Scores

| Paper | GT | Output | Correct | Precision | Recall |
|---|---|---|---|---|---|
| 1 | 17 | 17 | 17 | 100% | 100% |
| 2 | 34 | 32 | 30 | 93.8% | 88.2% |
| 4 | 60 | 25 | 20 | 80.0% | 33.3% |
| 6 | 1 | 1 | 0 | 0% | 0% |
| 16 | 4 | 8 | 2 | 25.0% | 50.0% |
| 19 | 104 | 62 | 59 | 95.2% | 56.7% |
| Pooled | 220 | 145 | 128 | 88.3% | 58.2% |
| Macro | | | | 65.7% | 54.7% |

Earlier runs on the same papers (committed `scores.csv` files, not rerun):

| Run | Correct / output | Pooled P | Pooled R |
|---|---|---|---|
| MolDetV2 + MolGlyph (`2026-10-06_moldetv2-molglyph-pad0_internal`) | 64 / 164 | 39.0% | 29.1% |
| BioMiner (`2026-10-13_biominer_internal`) | 73 / 108 | 67.6% | 33.2% |
| First Phase 2 chain (`2026-11-17_all6-reading_internal`) | 102 / 120 | 85.0% | 46.4% |
| This run | 128 / 145 | 88.3% | 58.2% |

Paper 2 (10 to 30 correct) and paper 4 (14 to 20) account for the gain since
Nov 17, from the table reading and assembly work in PRs #125, #126 and #128.

## Where recall is still lost (from `run.json`)

- Assembly: 70 of 202 table rows produce a molecule. 116 of the 132 abstentions
  are linking: 71 rows have no compound label and 45 activity-table rows name
  a compound with no matching drawing.
- Export: 154 drawings are held back because a `*` R-group position was never
  resolved.
- Papers 6 and 16 (#122) had no fix by the freeze. Paper 6 is 0 of 1, as in
  every earlier run.

## AI disclosure

AI tool(s) used: Claude Code.
Purpose: run the final pipeline, check it against the Dec 11 dry run, and
write this page.
Specific contribution: Claude Code ran the command above, compared its
predictions with the dry run, copied the small output files here (removing a
local absolute path from `run.json`), and drafted this README. Will decided to
run the final pipeline on Dec 12 and to commit it.
