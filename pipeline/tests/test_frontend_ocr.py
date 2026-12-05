"""Tests for the OCR table builders in pipeline/frontend.py, with a scripted stand-in for the OCR (no OCR program needed).

Two kinds of table have no text layer. A ruled one (paper 2 Table 1: outlined text) is read cell by cell on the rule's
columns; one with no rules that is an embedded picture (paper 4 Tables 1 and 5) is read as a whole and laid out from
the drawings detected in it. The numbers below are invented; the real tables are described in pipeline/FRONTEND.md.

AI disclosure: Claude (Anthropic) drafted these tests for Peter Adranly; run them and read any failure first.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline import frontend
from pipeline.frontend import RawCell, RawTable, Settings, TableLayout


class FakeRegion:
    """Answers by where the box is. `items` are (x, y, kind, value) in page points; kind is text, sub, head or digit."""

    def __init__(self, items=(), label_bands=(), words=()):
        self.items, self.bands, self.word_list = list(items), list(label_bands), list(words)

    def _at(self, kind, box):
        return [v for x, y, k, v in self.items if k == kind and box[0] <= x < box[2] and box[1] <= y < box[3]]

    def ink_rows(self, x0, x1, y0, y1, min_height_pt=3.0):
        return [b for b in self.bands if y0 <= b[0] and b[1] <= y1]

    def words(self, psm=6, min_conf=40, mask=()):
        self.last_mask = list(mask)
        return [dict(w) for w in self.word_list]

    def text(self, box, psm=7, pad_pt=1.0):
        return " ".join(self._at("text", box))

    def heading(self, box, pad_pt=1.0):
        return " ".join(self._at("head", box))

    def substituent(self, box, pad_pt=1.0):
        found = self._at("sub", box)
        return found[0] if found else None

    def subscript_digit(self, box):
        found = self._at("digit", box)
        return found[0] if found else None


# --- a ruled table: label, R1, R2 and X columns; three rows 30 pt apart; drawings in the R1 cells of rows 1 and 2 ---
COLS = [(50.0, 80.0), (80.5, 110.0), (110.5, 140.0), (140.5, 150.0)]
LAYOUT = TableLayout(top_y=100.0, header_bottom_y=120.0, closing_y=220.0, columns=COLS, group_spans=[], inner_ys=[])
ROW_Y = [135.0, 165.0, 195.0]
DRAWINGS = [(85.0, 125.0, 105.0, 145.0), (85.0, 155.0, 105.0, 175.0)]


def ruled_region(labels=("1", "2", "3"), subs=("H", "F", "Cl")):
    items = [(65, 110, "head", "Compd"), (95, 110, "head", "Ry"), (125, 110, "head", "R;"), (145, 110, "head", "X"),
             (95, 110, "digit", "1"), (125, 110, "digit", "2")]
    for y, label, sub in zip(ROW_Y, labels, subs):
        items += [(65, y, "text", label), (125, y, "sub", sub), (145, y, "text", "C")]
    return FakeRegion(items, [(y - 3, y + 3) for y in ROW_Y])


def test_row_bands_run_from_halfway_to_the_neighbouring_row():
    bands = frontend.row_bands(120.0, 220.0, [(132, 138), (162, 168), (192, 198)], [])
    assert bands == [(120.0, 150.0), (150.0, 180.0), (180.0, 220.0)]


def test_a_group_of_drawings_with_no_label_near_it_is_a_row_of_its_own():
    unlabelled = (85.0, 185.0, 105.0, 205.0)                                       # centre 195, 30 pt from the last label
    bands = frontend.row_bands(120.0, 220.0, [(132, 138), (162, 168)], [unlabelled])
    assert len(bands) == 3
    near_a_label = (85.0, 128.0, 105.0, 148.0)                                      # centre 138: the first row's own drawing
    assert len(frontend.row_bands(120.0, 220.0, [(132, 138), (162, 168)], [near_a_label])) == 2


def test_with_no_labels_the_drawings_make_the_rows():
    drawings = [(85.0, y - 10, 105.0, y + 10) for y in (135.0, 165.0, 195.0)]
    assert len(frontend.row_bands(120.0, 220.0, [], drawings)) == 3
    assert frontend.row_bands(120.0, 220.0, [], []) == []                           # nothing to anchor a row on


def test_a_ruled_table_is_read_cell_by_cell_with_numbered_headings():
    grid = frontend.grid_from_ocr_cells(LAYOUT, DRAWINGS, ruled_region())
    assert [c.text for c in grid[0]] == ["Compd", "R1", "R2", "X"]                  # "Ry" and "R;" numbered from the digits
    assert [row[0].text for row in grid[1:]] == ["1", "2", "3"]
    assert [row[2].text for row in grid[1:]] == ["H", "F", "Cl"] and all(row[3].text == "C" for row in grid[1:])
    assert [row[1].text for row in grid[1:]] == ["", "", ""]                        # drawings are not read, and row 3 is empty


def test_a_cell_with_a_drawing_gets_a_box_that_links_to_it_even_when_the_drawing_is_taller_than_its_text():
    grid = frontend.grid_from_ocr_cells(LAYOUT, DRAWINGS, ruled_region())
    raw = RawTable(bbox=(50.0, 100.0, 150.0, 220.0), grid=grid, caption="Table 1. x", text_source="ocr")
    regions = [{"page": 1, "box_id": f"7-p1-{i}", "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "gate": "molecule"}
               for i, b in enumerate(DRAWINGS)]
    record = frontend.table_record("7", 1, 0, raw, [], regions)                       # no text blocks: the text came from OCR
    assert record["status"] == "ok" and record["reason"] is None and record["text_source"] == "ocr"
    assert [r["cells"][1]["box_id"] for r in record["rows"]] == ["7-p1-0", "7-p1-1", None]
    assert [c["heading"] for c in record["columns"]] == ["Compd", "R1", "R2", "X"]


def test_a_ruled_table_whose_labels_are_mostly_unreadable_is_not_believed():
    grid = frontend.grid_from_ocr_cells(LAYOUT, DRAWINGS, ruled_region(labels=("1", "", "")))
    assert grid == []                                                                # 1 of 3 labelled: the caller falls back


def test_ocr_text_is_accepted_without_text_blocks_but_pdf_text_still_needs_them():
    grid = [[RawCell("Compd", None), RawCell("X", None)], [RawCell("1", None), RawCell("C", None)]]
    assert frontend.table_record("7", 1, 0, RawTable((0, 0, 1, 1), grid, text_source="ocr"), [], [])["status"] == "ok"
    assert frontend.table_record("7", 1, 0, RawTable((0, 0, 1, 1), [[c for c in grid[0]], grid[1]]), [], [])["status"] == "abstain"


# --- the same kind of table without rules, as an embedded picture ---
PICTURE = (50.0, 100.0, 300.0, 300.0)
LINKERS = [(100.0, 125.0, 180.0, 155.0), (100.0, 165.0, 180.0, 195.0), (100.0, 205.0, 180.0, 235.0)]


def w(text, x0, y0, x1, y1):
    return {"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "conf": 90.0}


def picture_words():
    words = [w("Compd", 52, 106, 78, 116), w("Structure", 120, 106, 160, 116), w("DC50", 205, 106, 225, 116),
             w("(nM)", 227, 106, 245, 116), w("Dmax", 262, 106, 290, 116)]
    for y, label, a, b in zip((140, 180, 220), ("A1", "B22", "C3"), ("6.9", "17", "4.7"), ("56", "68", "70")):
        words += [w(label, 52, y - 5, 70, y + 5), w(a, 212, y - 5, 228, y + 5), w(b, 264, y - 5, 276, y + 5)]
    return words + [w("O", 120, 140, 130, 150), w("H", 150, 158, 158, 166)]          # atom labels read from the structures


def test_a_picture_table_is_laid_out_from_the_words_and_the_drawings():
    grid = frontend.grid_from_ocr_words(picture_words(), LINKERS, PICTURE)
    assert [c.text for c in grid[0]] == ["Compd", "Structure", "DC50 (nM)", "Dmax"]
    assert [[c.text for c in row] for row in grid[1:]] == [["A1", "", "6.9", "56"], ["B22", "", "17", "68"], ["C3", "", "4.7", "70"]]
    assert not any(c.text in ("O", "H") for row in grid for c in row)                 # structure noise is dropped
    for row, linker in zip(grid[1:], LINKERS):                                         # the drawing column's cell holds its drawing
        cell = row[1].bbox
        assert cell[0] <= linker[0] and linker[2] <= cell[2] and cell[1] <= linker[1] and linker[3] <= cell[3] + 5


def test_a_picture_table_is_refused_when_it_does_not_look_like_a_table():
    words = picture_words()
    no_labels = [x for x in words if not x["text"] in ("A1", "B22", "C3")]
    assert frontend.grid_from_ocr_words(no_labels, LINKERS, PICTURE) is None
    one_label = [x for x in words if x["text"] not in ("B22", "C3")]
    assert frontend.grid_from_ocr_words(one_label, LINKERS, PICTURE) is None          # 1 of 3 rows labelled
    assert frontend.grid_from_ocr_words(words, LINKERS[:2], PICTURE) is None          # fewer than three drawings
    assert frontend.grid_from_ocr_words([x for x in words if x["y0"] > 120], LINKERS, PICTURE) is None   # no heading read


def test_a_row_without_a_drawing_is_not_a_row_of_a_structure_table():
    words = picture_words() + [w("D4", 52, 255, 70, 265), w("9.9", 212, 255, 228, 265)]
    grid = frontend.grid_from_ocr_words(words, LINKERS, PICTURE)
    assert [row[0].text for row in grid[1:]] == ["A1", "B22", "C3"]


def test_the_picture_of_a_table_is_the_one_with_the_drawings_and_no_text():
    caption = (50.0, 60.0, 300.0, 90.0)
    scaffold_picture = (50.0, 92.0, 300.0, 99.0)                                     # holds no row drawings
    assert frontend.image_table_box(caption, LINKERS, [], [scaffold_picture, PICTURE]) == PICTURE
    text_layer = [w(f"t{i}", 60 + i, 150, 70 + i, 160) for i in range(6)]
    assert frontend.image_table_box(caption, LINKERS, text_layer, [PICTURE]) is None   # it has a text layer after all
    other_column = (320.0, 100.0, 560.0, 300.0)
    assert frontend.image_table_box(caption, LINKERS, [], [other_column]) is None
    far_below = (50.0, 900.0, 300.0, 1100.0)
    assert frontend.image_table_box(caption, [(100.0, 950.0, 180.0, 980.0)] * 3, [], [far_below]) is None


# --- table_from_caption: when OCR is used and when it is not ---
CAPTION = {"x0": 50.0, "y0": 60.0, "x1": 150.0, "y1": 80.0, "text": "Table 1. A table"}


def ruled_rules():
    pieces = ([(100.0, a, b) for a, b in COLS] + [(120.0, a, b) for a, b in COLS] + [(220.0, 50.0, 150.0)])
    return frontend.rule_groups(pieces)


def test_a_ruled_table_with_no_text_layer_is_read_by_ocr_when_an_engine_is_given():
    region = ruled_region()
    raw = frontend.table_from_caption(CAPTION, ruled_rules(), [], DRAWINGS, None, render=lambda box: region)
    assert raw.text_source == "ocr" and raw.reason is None and raw.notes is None
    assert [row[0].text for row in raw.grid[1:]] == ["1", "2", "3"]


def test_without_an_engine_the_same_table_falls_back_as_before():
    raw = frontend.table_from_caption(CAPTION, ruled_rules(), [], DRAWINGS, None)
    assert raw.text_source == "pdf" and "no text layer" in raw.reason


def test_a_table_with_a_text_layer_never_calls_the_ocr():
    words = [w("Compd", 60, 105, 75, 115), w("X", 143, 105, 148, 115)]
    for y, label in zip(ROW_Y, ("1", "2", "3")):
        words += [w(label, 62, y - 4, 66, y + 4), w("C", 143, y - 4, 148, y + 4)]

    def render(box):
        raise AssertionError("OCR must not run when the PDF has the text")
    raw = frontend.table_from_caption(CAPTION, ruled_rules(), words, [], None, render=render)
    assert raw.text_source == "pdf" and len(raw.grid) == 4


def test_ocr_that_finds_nothing_credible_leaves_the_old_fallback_in_place():
    raw = frontend.table_from_caption(CAPTION, ruled_rules(), [], DRAWINGS, None, render=lambda box: FakeRegion())
    assert raw.text_source == "pdf" and "no text layer" in raw.reason
    assert frontend.table_from_caption(CAPTION, ruled_rules(), [], DRAWINGS, None, render=lambda box: None).text_source == "pdf"


def test_a_picture_table_without_rules_is_read_by_ocr():
    caption = {"x0": 50.0, "y0": 60.0, "x1": 300.0, "y1": 90.0, "text": "Table 5. Structures"}
    region = FakeRegion(words=picture_words())
    raw = frontend.table_from_caption(caption, [], [], LINKERS, None, render=lambda box: region, image_boxes=[PICTURE])
    assert raw.text_source == "ocr" and raw.bbox == PICTURE and raw.block == (50.0, 60.0, 300.0, 300.0)
    assert [row[0].text for row in raw.grid[1:]] == ["A1", "B22", "C3"]
    plain = frontend.table_from_caption(caption, [], [], LINKERS, None)                 # no engine: the old abstain
    assert plain.reason and plain.grid == [] and plain.text_source == "pdf"


def test_the_scaffold_of_a_picture_table_is_the_drawing_above_it():
    caption = {"x0": 50.0, "y0": 60.0, "x1": 300.0, "y1": 90.0, "text": "Table 5. Structures"}
    raw = frontend.table_from_caption(caption, [], [], LINKERS, None, render=lambda box: FakeRegion(words=picture_words()),
                                      image_boxes=[PICTURE])
    scaffold = {"page": 1, "box_id": "7-p1-9", "x0": 100.0, "y0": 92.0, "x1": 250.0, "y1": 98.0, "gate": "molecule"}
    rows = [{"page": 1, "box_id": f"7-p1-{i}", "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "gate": "molecule"} for i, b in enumerate(LINKERS)]
    record = frontend.table_record("7", 1, 0, raw, [], rows + [scaffold])
    assert record["scaffold_box_id"] == "7-p1-9" and [r["cells"][1]["box_id"] for r in record["rows"]] == ["7-p1-0", "7-p1-1", "7-p1-2"]


# --- settings ---
def test_ocr_needs_the_caption_strategy_and_a_known_engine(tmp_path):
    with pytest.raises(ValueError, match="captions"):
        frontend.run_frontend({"7": Path("missing.pdf")}, tmp_path / "run", Settings(ocr="tesseract", table_strategy="lines"))
    with pytest.raises(ValueError, match="off or tesseract"):
        frontend.run_frontend({"7": Path("missing.pdf")}, tmp_path / "run2", Settings(ocr="abc"))
    assert Settings().ocr == "off"


def test_the_drawings_are_whited_out_before_a_picture_table_is_read():
    caption = {"x0": 50.0, "y0": 60.0, "x1": 300.0, "y1": 90.0, "text": "Table 5. Structures"}
    region = FakeRegion(words=picture_words())
    frontend.table_from_caption(caption, [], [], LINKERS, None, render=lambda box: region, image_boxes=[PICTURE])
    assert region.last_mask == LINKERS


def test_a_ruled_table_with_no_drawing_is_not_read_by_ocr():
    def render(box):
        raise AssertionError("OCR must not run on a table that holds no structures")
    raw = frontend.table_from_caption(CAPTION, ruled_rules(), [], [], None, render=render)
    assert raw.text_source == "pdf" and "no text layer" in raw.reason
