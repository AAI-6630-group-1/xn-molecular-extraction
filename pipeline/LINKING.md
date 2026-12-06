# Label linking (Jin, #46)

`linking.py` reads one paper's stage files and writes `links.jsonl`, with the
fields in [INTERFACES.md](INTERFACES.md). It ties compound labels such as 12a to
drawings, and R-group table rows to their scaffold, using box positions only.

```bash
uv run python -m pipeline.linking data/pipeline_runs/<run_id>/papers/<paper_id>
uv run pytest pipeline/tests/test_linking.py
```

## Rules

1. **Label:** a text record whose whole text is one compound label, such as `12a`,
   `7`, `NR-7h`, `S3` or `(14b)`. Text inside a table is never a drawing's label,
   and an OCR line that repeats a PDF label at the same place is dropped.
2. **Table rows:** each row links to the table's scaffold. This is the front end's
   `scaffold_box_id` if it is set, otherwise the closest scaffold above the table
   on the same page (a region with role `scaffold`, or one whose reading contains
   `*`). A drawing inside a table cell links to its row.
3. **Other drawings:** the closest label that overlaps the drawing sideways and
   sits below it (or in its lower half), within 0.6 drawing heights. A label
   above the drawing counts 1.5 times farther. Each label goes to one drawing.
4. **Abstain**, with a reason, when there is no label, when two labels are equally
   close, or when a closer drawing already took the label. Non-molecule regions
   get no link. A `scaffold_box_id` that is not a molecule region is an `error`.

## Fixture

`tests/fixtures/papers/fixture/` is a two-page paper made by hand: a complete
drawing with label 12a, a scaffold above a two-row R-group table (one row has a
drawn substituent), a non-molecule plot, a drawing between two equally close
labels, and a drawing with no label. `expected_links.jsonl` is the output the
tests expect.

## First check on the internal papers

`python -m pipeline.check_linking` runs the linker on the six internal papers. It
uses the 233 MolDetV2 boxes and MolGlyph readings from Will's committed Phase 1
run, and no tables. The text comes either from the PDF text layer or from OCR
of the page images. A link is confirmed when the answer key has that label and
its SMILES equals MolGlyph's reading of the box.

| Text records | Boxes linked (of 233) | Confirmed | Wrong | Can't check |
|---|---|---|---|---|
| PDF blocks | 0 | 0 | 0 | 0 |
| PDF lines | 4 | 1 | 0 | 3 |
| PDF words | 22 | 1 | 6 | 15 |
| OCR lines (RapidOCR) | 59 | 27 | 5 | 27 |

In these papers, the labels under drawings are part of the figure images, not
the PDF text, so the text layer has almost nothing to link. The words near the
boxes come mostly from captions and reaction conditions (`140 °C`, `MKK4`).

With OCR, the same rules link 59 boxes: 27 of the 32 links that can be checked
are right. The 5 wrong links took nearby text that looks like a label: a protein
(`NTRK1`), a residue (`Glu179`), an atom group inside the drawing (`NH2`) and two
neighbouring compound names. Of the 163 boxes with no label nearby, 125 are
scaffolds or fragments (MolGlyph's reading has `*`) whose labels sit in R-group
tables, so they need the table step; 30 are complete answer-key molecules whose
label the rules missed.

`ocr_text.py` makes the OCR records. It renders the 29 pages that have boxes at
300 dpi and runs RapidOCR on CPU (about 5 minutes in all), in its own
environment (`requirements-ocr.txt`, about 120 MB to download), and writes
`text.jsonl` records with `source=ocr` to `data/liba-jin/ocr_text/`.

## Update (Nov 14): fake labels, activity tables, paper 19

- **Fake labels.** Text shaped like a label but naming something else is skipped:
  proteins and kinases (`MKK4`, `NTRK1`), residues (`Glu179`), atom groups (`NH2`)
  and R positions (`R2`). OCR's `l` for the digit 1 is fixed (`1la` → `11a`).
  On the six papers with OCR this gives 50 links: 24 confirmed, 2 wrong (before:
  59, 27 and 5). Three right links were lost with the wrong ones.
- **Activity tables.** A table with no R column (IC50, ADME) lists compounds shown
  elsewhere. Its rows now link to the drawing with the same label, or abstain.
  Before, they were wrongly tied to the nearest scaffold above the table.
- **OCR on a run.** `ocr_text.py --paper-dir <run>/papers/<id>` writes
  `ocr_text.jsonl` into the paper folder, and `linking.py` uses it if present.

**Paper 19 with Peter's front end** (`--table-strategy captions`, Will's
readings from `2026-11-13_p19-linkers-labels_internal`): 48 R-group rows link to
the front end's scaffold, and 12 drawings get a label from OCR (`7`, `8`, `11a`,
`A2`–`A4`, `B1`–`B9`). Assembly and export then give the same score as with an
empty `links.jsonl`: 59 correct of 62 (recall 56.7%).

The 45 missed compounds are not a linking problem. The activity rows name
compounds `13`–`19`, `20f`–`25` and `36`–`47`, and their structures are drawn in
Tables 2, 7 and 11 (pages 4, 7 and 9), which the front end abstains on (no closing
rule found). Table 5's 20 rows are kinases, not compounds. So no drawing in the
run carries those labels, and the activity rows abstain. Reading those three
tables in the front end is the step that would add them; once it does, the same
linking rules apply.

## Update (Dec 4): fixes from Will's review of PR #123

- **OCR copies of PDF labels.** OCR reads whole pages, so a label that is in the
  PDF text comes back a second time from OCR at almost the same place, and the
  two copies tied for the drawing. Now an OCR line is dropped when the PDF text
  has the same label at an overlapping place (table text included, so an OCR
  copy of a table label can't become a drawing's label). `check_linking.py` has
  a new last table for this case, PDF lines plus OCR lines:

  | PDF lines plus OCR lines | Linked (of 233) | Confirmed | Wrong | Ties |
  |---|---|---|---|---|
  | Before | 47 | 24 | 2 | 6 |
  | After | 50 | 24 | 2 | 2 |

  This is now the same as OCR lines alone (50, 24, 2). The test
  `test_ocr_copy_of_a_pdf_label_does_not_tie` is Will's repro on the fixture.
- **More text that is not a label:** activity measures (`IC50`, `pIC50`, `EC50`,
  `Ki2`), figure references (`Fig1`), `Cl2` and `Br2`, and years (`2026`). This
  changes nothing on the six papers; it keeps OCR of plot axes and figure
  panels from naming a drawing.
- **Activity rows** link only to drawings labelled on their own. A compound
  defined by an R-group row (scaffold plus substituents) has no drawing of its
  own, so its activity row abstains. This does not change the score: assembly
  builds that compound from its R-group row.
- `ocr_text.py` takes `--boxes` and `--pdfs` like `check_linking.py`, and its
  docstring gives the macOS/Linux and Windows commands.

## Next steps

- Front end: Tables 2, 7 and 11 of paper 19 (largest gain on this paper).
- Look at the complete molecules whose label was missed, for example labels
  beside the drawing rather than below it.

## Open questions

- OCR: does the front end add OCR text to `text.jsonl`, or does linking run OCR
  itself? Can RapidOCR go in the shared environment?
- Text unit: lines work better than blocks for labels, because a block can merge
  a label with nearby text.
- A table row with no scaffold gets `box_id` null. The contract does not say
  whether `box_id` may be null.
- Cross-page tables are not handled yet; their rows abstain.
- The answer key's names mix labels (`7`), phrases (`Compound 1h`) and drug names
  (`Tivozanib`), so many links cannot be checked automatically.

## AI disclosure

AI tool used: Claude Code. It wrote the module, the fixture, the tests,
`check_linking.py`, `ocr_text.py` and this page at Jin's request, and ran the
checks above.
