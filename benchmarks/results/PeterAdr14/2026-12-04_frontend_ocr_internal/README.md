# Front end with OCR, six internal papers (2026-12-04)

Run by Peter (PeterAdr14) for #121 (part of 2.4, #9). Code: this branch, `pipeline/frontend.py` and `pipeline/ocr.py` (commit in `run.json`).
Model: MolDetV2, 300 dpi, 960 px, conf 0.5, pad 10 px. OCR: Tesseract (version in `run.json`).

```bash
uv run python -m pipeline.frontend --table-strategy captions --ocr tesseract --out data/pipeline_runs/frontend-ocr
```

Compared with `../2026-11-10_frontend_internal/` (the run before OCR):

| | Before OCR | This run |
|---|---|---|
| Boxes | 233 `molecule` | 232 `molecule`, 1 `non_molecule` (paper 6: a box inside the whole NR-7h drawing) |
| Tables | 25: 18 ok, 7 abstain | 25: 21 ok, 4 abstain |
| Tables that changed | | `2-p5-tab0` (21 rows, 7 columns), `4-p4-tab0` (7 rows), `4-p8-tab1` (3 rows), all read by OCR (`text_source: ocr`) |
| Still abstain | | paper 1 Table 1 (no structures), paper 19 Tables 2, 7, 11 |

The OCR'd tables have correct row labels and drawing links; some headings and a few value cells (half-life, one warhead) are wrong or empty, see
`pipeline/FRONTEND.md`. The chain (reading, assembly, export, score) has NOT been rerun on this output. Page images, crops and `text.jsonl` (the papers'
full text, removed on 2026-12-06 and gitignored) are not committed (papers 1, 2 and 6 are CC BY-NC-ND).
Rerun the command above to regenerate them.
