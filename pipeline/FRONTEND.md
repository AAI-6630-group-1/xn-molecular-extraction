# Front end, detection and tables (Peter, #47)

XN task 2.3, module 1 of the pipeline in [README.md](README.md). Landing page: [`PeterAdr14/README.md`](PeterAdr14/README.md). PRs #111 and #113.
Code: [`frontend.py`](frontend.py) and, for tables with no text layer, [`ocr.py`](ocr.py). Tests: [`tests/test_frontend*.py`](tests) and [`tests/test_ocr.py`](tests/test_ocr.py). Helper scripts: [`tools/`](tools). File formats: [`INTERFACES.md`](INTERFACES.md).
Its readers are the reading stage ([`READING.md`](READING.md)) and the R-group assembly stage ([`ASSEMBLY_EXPORT.md`](ASSEMBLY_EXPORT.md)).

## What it does

The front end is the first stage of the pipeline. From a PDF of a paper it produces everything later stages need that does not require
reading a molecule: page images, the PDF's own text, the places where molecules are drawn (with a gate that says how sure it is), crops of
those drawings, and the tables of the paper as raw rows and cells, each linked to the drawings and text blocks it contains.

```
PDF -> render pages (300 dpi) -> MolDetV2 finds molecule boxes -> gate + crops   -> regions.csv, crops/
    -> PDF text blocks                                                        -> text.jsonl
    -> "Table N." captions + drawn rules + words, linked to the boxes          -> tables.jsonl
    -> a table whose text is not in the PDF: render it, OCR it (--ocr tesseract)  -> tables.jsonl, text_source "ocr"
```

## Inputs and outputs

| | |
|---|---|
| Input | One PDF per paper, `<paper_id>.pdf` (default folder `data/internal/`), or any PDF with `--pdf` and `--paper-id` |
| Output folder | A new `--out` directory (an existing one is refused, so a run is never overwritten) |

Per paper, under `<out>/papers/<paper_id>/`:

| File | Content |
|---|---|
| `pages.jsonl` | One record per page: image path, size in pixels and PDF points, rotation, and the pixel-to-PDF matrix (from `smoke.py`) |
| `text.jsonl` | The PDF's text blocks with their boxes (from `smoke.py`) |
| `regions.csv` | One row per detected box: `box_id` (`<paper>-p<page>-<n>`), box in PDF points, `gate` (`molecule`, `uncertain`, `non_molecule`), `confidence`, `reason`, `crop_path`, padded crop box |
| `crops/<box_id>.png` | The cropped drawing (not committed: rendered from the papers) |
| `tables.jsonl` | One record per table: `table_id`, `page`, `bbox`, `scaffold_box_id`, `columns` (headings), `rows` (each with a `label` and `cells`), `status` (`ok` or `abstain`), `reason`, `caption`, `notes`, `text_source` |

Each cell has `text`, its `box`, `evidence_block_ids` (the text blocks it was read from) and `box_id` (the drawing inside it, if any). `text_source` is `pdf`
for text taken from the PDF and `ocr` for text read from a rendered image; OCR cells have no text blocks behind them, so their `evidence_block_ids` is empty.
`<out>/run.json` records versions, settings, PDF hashes, the commit and a status for each stage. Field definitions: [`INTERFACES.md`](INTERFACES.md).

## Run it

```bash
uv run python -m pipeline.frontend --table-strategy captions --out data/pipeline_runs/frontend-all
uv run python -m pipeline.frontend --check data/pipeline_runs/frontend-all
```

`--check` verifies required fields, unique IDs, and that every `box_id`, `scaffold_box_id` and `evidence_block_ids` reference resolves.
The run also checks itself when it finishes. Options: `--papers`, `--pdf-dir`, `--pdf` with `--paper-id`, `--dpi` (300), `--conf` (0.5),
`--floor` (boxes between floor and conf become `uncertain`; default off), `--pad` (10 px), `--device` (cpu), `--skip-detection` (tables only),
and `--table-strategy` (`captions`, or PyMuPDF's `lines`, `lines_strict`, `text`; the default is still `lines`, so pass `captions` explicitly).

Tables whose text is not in the PDF are read by OCR when asked (it is optional and off by default, because it needs the `tesseract` program):

```bash
brew install tesseract
uv add --optional ocr pytesseract          # once; then `uv sync --extra ocr`
uv run python -m pipeline.frontend --table-strategy captions --ocr tesseract --out data/pipeline_runs/frontend-ocr
```

`--ocr tesseract` needs `--table-strategy captions`, stops with the fix if the program is missing, and records the setting and the tesseract
version in `run.json`. Without it, such tables are handled as before (built from their detected drawings only, or kept as `abstain`).

## Where the code is

`frontend.py` is divided into banner-marked sections, in this order:

| Section | Main functions |
|---|---|
| Data types, detector | `Detection`, `RawTable`, `Settings`, `MolDetV2Detector` (the only part that needs the model) |
| Geometry | `transform_box` / `pixel_box_to_pdf` (all four corners, so rotated pages work), `overlap_fraction`, `box_gap` |
| Gate and regions | `gate_detection`, `suppress_contained` (a box inside a larger, as confident box is a duplicate), `make_regions` |
| Tables from PyMuPDF | `raw_tables_from_page`, `table_record`, `pick_scaffold`, `blocks_in_cell`, `box_in_cell` |
| Tables from captions and rules | `collect_rule_pieces`, `rule_groups`, `locate_table`, `extract_grid`, `split_two_up`, `grid_from_drawings`, `captioned_tables` |
| Tables read by OCR | `grid_from_ocr_cells` (ruled tables), `image_table_box` and `grid_from_ocr_words` (picture tables with no rules), `row_bands`, `ocr_image_table` |
| OCR (`ocr.py`) | `OcrRegion` (`words`, `text`, `heading`, `substituent`, `subscript_digit`, `ink_rows`), `number_r_headings`, `TesseractOcr` (the only part that needs PyMuPDF) |
| Running and checking | `process_paper`, `run_frontend`, `validate_run`, `main` |

Anything that needs PyMuPDF or the model sits in a few thin functions; the rest is plain Python and is tested without a PDF. Tests:
`tests/test_frontend.py` (geometry, gate, records, checks), `tests/test_frontend_captions.py` (the caption method on coordinates taken from the real
papers), `tests/test_frontend_ocr.py` (the OCR table builders, with a scripted stand-in for the OCR), `tests/test_ocr.py` (geometry and numbering without OCR,
and the readings on synthetic images, skipped without tesseract), `tests/test_frontend_pdf.py` (end to end on synthetic PDFs, including rotated pages and, with
tesseract, tables that are pictures). Helper scripts in `tools/` list, show and draw a run's
tables (`list_tables.py`, `show_table.py`, `draw_table_page.py`) and explain why a table is empty (`explain_table.py`, `inspect_page_rules.py`).

## Technical methods

**Pretrained model.** Molecule detection uses MolDetV2 (a YOLO11-nano detector, weights `moldet_v2_yolo11n_960_doc.pt` from the Hugging Face repo
`UniParser/MolDetv2`), run through Ultralytics. It was chosen from the team's own measurements, not from its paper alone: Will's detector sweep
(`benchmarks/willdaly/detector_sweep/README.md`) found 142 of 148 molecules (95.9% recall) on 19 labeled journal pages and 98.9% recall on 428 patent
pages at 960 px and confidence 0.5, and that no larger input size or tiling found any extra molecule on the six internal papers. It is small enough to run
on a CPU. The settings (960 px, 0.5) follow that sweep.

**Transfer learning and augmentation.** None. The front end only runs inference with the weights as released: no fine-tuning, no training, no
augmentation.

**Preprocessing.** Pages are rendered at 300 dpi as RGB with no binarization or denoising. The detector letterboxes each page to 960 px itself, and the
image is flipped to the BGR order Ultralytics expects. Each box is cropped from the full-resolution page with a 10 px margin, and every box is mapped back to
PDF points through the page's pixel-to-PDF matrix (all four corners, so rotated pages stay correct).

**Gate.** A box is `molecule` at confidence >= 0.5, `uncertain` between `--floor` and 0.5, and `non_molecule` if a side is under 16 px or its aspect ratio
exceeds 15:1. Rejected boxes are kept with a reason, never dropped. The thresholds are placeholders and have not been tuned.

**Tables are rule-based, not learned.** PyMuPDF's table finder alone was not enough on the journal tables: with its default settings it found a table region for
9 of the 21 `Table N.` captions in papers 2, 4 and 19, mostly the header band with no data rows, and the text-based setting produced page-sized regions. These
tables draw their header rules as one piece per column, have no row lines, and end in a thin closing rule. So the table method starts at each caption and takes
the columns from the pieces of the header rule, the rows from the text lines below, footnotes from trailing lines that cross the column grid, and copies a
header cell that spans several columns into each column it covers. Words inside detected drawings are ignored, a table printed two compounds per row is split
into one row per compound, and the drawing between the caption and the table becomes `scaffold_box_id`. A table with no text layer (numbers drawn as
outlines or an embedded picture) is read by OCR when `--ocr tesseract` is given, and otherwise built from its detected drawings only; one that cannot be built is kept as
an `abstain` record with the reason.

**Narrow columns.** A column's rule piece can be short (paper 2 Table 1's X column is 11.3 pt wide). Pieces of 4 pt and more are collected, but a group of pieces
counts as a rule only if one of them is at least 15 pt wide, so the short bond segments of a drawing never look like a rule.

**Duplicate boxes.** A box with at least 90% of its area inside a larger box of equal or higher confidence is a duplicate: it is kept in `regions.csv` as
`non_molecule` with the reason `inside <box_id>` and no crop. On paper 6 the detector found the whole NR-7h drawing (0.87) and its right half (0.50), which was read
as a different, wrong molecule. Across the 233 boxes of the six papers that is the only box this removes, and it produced no correct molecule.

**OCR for tables with no text layer (optional).** Tesseract, run on a 600 dpi render of the table, because the two kinds of table need different handling:
(1) *A ruled table whose text is outlined* (paper 2 Table 1) is read cell by cell on the rule's columns. Whole-region OCR is unreliable there (12 to 16 of 21
labels, noise in the narrow X column) because the grid lines confuse page segmentation, while one cell per call read all 21 labels, all 21 X letters and every value.
Row bands come from the label column's text lines and the detected drawings. A cell that holds a detected drawing is not read (it links to its drawing by `box_id`).
A substituent cell (a short bond and an atom label) is read by cutting the bond away, reading the letters several ways and taking the plurality, accepted only if it
is a plausible token (`H`, `F`, `Cl`, `OH`, ...); no consensus leaves the cell empty, so a wrong substituent is never invented. The subscripts of `R1`..`R4` are read from the
heading's corner and a missing digit is filled in only from consecutive, increasing digits. (2) *A table with no rules that is an embedded picture* (paper 4 Tables 1 and 5) is read as a whole at the picture's own resolution, and laid out from the
drawings detected in it: one row per label and drawing, columns from the white space between words, text inside a drawing's columns dropped as noise from the structures.
A ruled table is read by OCR only if it holds at least one detected drawing: OCR of paper 1 Table 1 (kinase data, no structures) gave junk labels and a footnote as a row, which the label check below could not tell from real ones, and a table with no structures has nothing for assembly anyway. A table read by OCR is returned only if it looks like a table: every row holds a drawing (picture tables), at least 80% of the rows have a label, and a heading was read. Otherwise the original `abstain` stays.

## Test evidence

Unit and integration tests: `uv run pytest pipeline/tests` passes. The front end has 64 tests plus 40 for the duplicate-box rule, narrow columns and OCR. 85 of them are in the four unit-test files and need no PDF (five of those read
synthetic images and are skipped without tesseract); the other new ones are PDF-level tests (two are skipped without tesseract).

Run on the six internal papers with OCR (`benchmarks/results/PeterAdr14/2026-12-04_frontend_ocr_internal/`, with `run.json`; the run before OCR is
`2026-11-10_frontend_internal/`, and the two differ in exactly three tables, listed below, and one duplicate box in paper 6):

| | Result |
|---|---|
| Boxes | 233 (papers 1, 2, 4, 6, 16, 19: 18, 74, 77, 2, 8, 54), the same count as the team baseline; 232 are `molecule` and 1 (paper 6) is a `non_molecule` duplicate |
| Tables | 25 `Table N.` captions found; 21 built (`ok`, 3 of them by OCR); 4 `abstain`, each with its reason in the file (before OCR: 18 and 7) |
| Scaffold links | 9 distinct scaffold drawings linked (before OCR: 7) |
| Abstains | paper 1 Table 1 (no text layer; it holds no structures, so OCR is not used); paper 19 Tables 7 and 11 (structure tables with no rule grid; OCR read them badly and the quality gate refused them); paper 19 Table 2 (cut by the page edge) |

**Tables read by OCR (paper 2 Table 1 and paper 4 Tables 1 and 5).** These three have no text in the PDF: paper 2 Table 1's text is outlined, and paper 4's two tables are
600 ppi embedded pictures. With `--ocr tesseract` they come out as `ok` records with `text_source: ocr`:

| Table | Columns, rows | What is read |
|---|---|---|
| Paper 2 Table 1 (page 5) | 7, 21 | headings `Compound Name, R1, R2, R3, R4, X` and the IC50 heading; labels `1` to `21`; X is `C` in every row but 16 (`N`); R3 is `H` (rows 11 and 16: `F` and `-`); every R2 and R4 cell and 14 of the 21 R1 cells link to their drawing; IC50 values; scaffold `2-p5-0` |
| Paper 4 Table 1 (page 4) | 5, 7 | rows `JB170, 42, 43, 44, 45, 51, 46`, each with its linker drawing and its DC50 and Dmax; half-life read for 5 of 7 rows; scaffold `4-p4-0` |
| Paper 4 Table 5 (page 8) | 6, 3 | rows `46, CCT400028, 50` with drawing, warhead (`thalidomide` and `PD` read, one empty), DC50, Dmax, half-life; scaffold `4-p8-2` |

I checked these against the page images by hand. The 28 cells of paper 2 Table 1 that OCR read as substituents (R3 in every row; R1 in rows 10 and 12 to 17) are 27 right and 1 empty, none wrong; the empty one is row 13's R1, a bare bond (a methyl) with no letter to read. In a harder test on 63 cells with narrower crops the readings were 54 right, 6 empty, 0 wrong. Compared with the run without OCR, exactly these three tables change among the 25 on the six papers; paper 19 Tables 7 and 11 are also picture-like structure tables, OCR read them badly (labels missing, 52 rows for Table 11), the quality gate refused them, and they stay `abstain`. Reading paper 2 Table 1 cell by cell takes about 35 s.
In the picture tables the row labels, the drawing links and the DC50 and Dmax values are right, but the OCR is not exact: some headings are noisy (`Aurora Structure`, `DCs0`), the half-life cells of Table 1 rows `42` and `43` are empty (the page has values), and Table 5's `CCT400028` warhead cell is empty. These columns do not feed assembly.

**Sample input and output.** Input: `data/internal/19.pdf`, page 8 (paper 19 is J. Med. Chem. 2026, doi:10.1021/acs.jmedchem.6c00689, licensed CC-BY 4.0).
Output for its Table 9, from `uv run python pipeline/tools/show_table.py <run> 19 8 1` (first rows of 13):

```
19-p8-tab0  status=ok  scaffold=19-p8-0
caption: Table 9. Affinity of 7-Azaindoles (A = CH) and 1H- Pyrazolo[3,4-b]pyridines (A = N) to MKK4 and BRaf ...
headings: ['Compound', 'A', 'Ra', 'Rb', 'Rc', 'Rd', 'Binding Affinity [PoC @ 100 nM] MKK4', 'Binding Affinity [PoC @ 100 nM] BRaf']
  19-p8-tab0-r0 ['VMF', 'CH', '-F', '-H', '-H', '-F', '14', '16']
  19-p8-tab0-r1 ['20a', 'CH', '-H', '-H', '-H', '-H', '53', '100']
  19-p8-tab0-r2 ['20b', 'CH', '-F', '-H', '-H', '-H', '16', '31']
  19-p8-tab0-r3 ['20c', 'CH', '-H', '-F', '-H', '-H', '32', '94']
  19-p8-tab0-r4 ['20d', 'CH', '-H', '-H', '-F', '-H', '100', '91']
```

The scaffold drawing above this table is `19-p8-0` in `regions.csv`; the assembly stage joins it with these rows.

**Consumed by the later stages (paper 19).** The reading, assembly and export stages used this module's output unchanged. Bijay ran the reading stage on
paper 19 at commit `793caa0`, which contains this module and its `run.json` (PRs #111 and #113). It read the 54 regions with MolGlyph (54 read) and MolScribe
(53 read, 1 abstained); the consensus matched the readers on 23 boxes and kept MolGlyph's answer on the other 31 (24 disagreements, 7 where only MolGlyph gave a
valid SMILES). Assembly and export then produced 62 molecules, 59 of them correct against the 104-row answer key for paper 19: precision 95.2%, recall 56.7%
(`benchmarks/results/ArkAngel101/2026-11-17_p19-reading_internal/scores.csv`). Will's earlier run with a stand-in reading stage gives the same 59 of 62
(`benchmarks/results/willdaly/2026-11-13_p19-*`), because MolGlyph was valid on every crop, so this shows that the stages connect, not how much the front end
adds. Why 45 of the 104 answer rows are matched by no output is not analysed here (see `export_rejections.jsonl` and `matches.csv` in that folder).

**All six papers through the chain, before OCR.** Will ran the full chain on this module's output for all six papers
(`benchmarks/results/willdaly/2026-11-17_all6-reading_internal/`), and I reproduced it on 2026-11-21 with identical per-paper counts. The chain returned 120
molecules, 102 of them correct against the 220-row answer key (pooled precision 85.0%, recall 46.4%). Per paper (output / correct / answer rows): paper 1:
17 / 17 / 17; paper 2: 12 / 10 / 34; paper 4: 19 / 14 / 60; paper 6: 2 / 0 / 1; paper 16: 8 / 2 / 4; paper 19: 62 / 59 / 104. For comparison, the Phase 1 baseline on
the same papers (MolDetV2 with MolGlyph on every crop, no assembly; `benchmarks/results/willdaly/2026-10-06_moldetv2-molglyph-pad0_internal`, as listed in Will's
README for the run above) gave 64 correct of 164 outputs (39.0% precision, 29.1% recall). Of the 233 crops, 84 were exported directly as complete molecules, 146 were
rejected because a `*` remained in their SMILES (R-group pieces and scaffolds), and 3 were not read by either reader; 43 exported molecules were assembled from a
scaffold and a table row. These are the results of the whole chain (detection, the two readers, assembly and the export rule), not of the front end alone, and papers 6
and 16 have too few answer rows to say much. For paper 2, the records of Table 1 abstained in assembly with "table has no R-group column" (seen on its first rows),
because this module could not read that table's outlined headings; paper 2's recall was 10 of 34. The chain has not yet been rerun on the OCR output, so none of the numbers above
includes the three tables read by OCR.

## Limits

- OCR is optional: it needs the `tesseract` program and `pytesseract`, and is not rotation-aware (a rotated page is skipped). It reads only tables that have no text in the PDF.
- A table of structures that is neither ruled nor a picture with several detected drawings (paper 19 Tables 7 and 11 are picture-like but not credible) stays `abstain`.
- OCR'd headings are noisy (`Dimax (%)`); R headings are numbered from their subscripts, and left as an unnumbered `R` if the digits read are not a sequence.
- A bare bond with no letter (a methyl drawn as a line) and a dash cell read as empty text; an empty R cell makes assembly abstain on that row. Paper 2 Table 1 row 13 has one.
- Whether assembly can use the OCR'd tables is for its stage: paper 4's drawing columns are headed `Structure` and `Linker`, which are not R-group headings, and paper 2's X column is a ring atom.
- OCR is not used on tables without structures (paper 1 Table 1 stays `abstain`: its OCR read was mostly junk). It reads digits wrongly now and then (`4.7` as `4./` in one test), so values from OCR need a look.
- A cell whose text wraps becomes two rows; tables that continue on the next page are not joined.
- With `--skip-detection`, atom labels of drawings can leak into cell text.
- Gate thresholds are untuned; `role` is always `unknown`; `captions` is not yet the default strategy.

## AI disclosure

Claude (Anthropic) drafted `frontend.py`, `ocr.py`, their tests and the helper scripts, working from page geometry and run output that Peter produced and pasted back.
The OCR method was developed and measured by Claude on the course PDFs (Tesseract 5.3.4, with pdfplumber and pdftoppm standing in for PyMuPDF in its sandbox); Peter ran every
test and every run on the six papers on his machine and checked the output.
