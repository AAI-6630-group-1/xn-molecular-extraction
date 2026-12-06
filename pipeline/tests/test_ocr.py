"""Tests for pipeline/ocr.py.

The geometry, the ink-row finder and the R-heading numbering need no OCR. The readings need the tesseract program and
pytesseract and are skipped without them; they use synthetic images drawn with Pillow's bundled font, so no paper
content is in the repository. What the real tables gave (paper 2 Table 1 and paper 4 Tables 1 and 5) is in
pipeline/FRONTEND.md.

AI disclosure: Claude (Anthropic) drafted these tests for Peter Adranly; run them and read any failure first.
"""
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline import ocr

DPI = 600
S = DPI / 72
needs_tesseract = pytest.mark.skipif(not ocr.ocr_available(), reason="needs the tesseract program and pytesseract")


def sheet(width_pt, height_pt):
    return Image.new("L", (int(width_pt * S), int(height_pt * S)), 255)


def write(image, x_pt, y_pt, text, size):
    ImageDraw.Draw(image).text((x_pt * S, y_pt * S), text, fill=0, font=ImageFont.load_default(size=size))


def bond(image, x_pt, y_pt, height_pt=9.4):
    """A short zigzag line, taller than any letter beside it: the bond of a substituent cell."""
    x, y, h = x_pt * S, y_pt * S, height_pt * S
    ImageDraw.Draw(image).line([(x, y + h), (x + h * .22, y + h * .7), (x + h * .05, y + h * .45), (x + h * .3, y + h * .2),
                                (x + h * .4, y)], fill=0, width=4)


# ---------------------------------------------------------------------------------------------------------
# No OCR needed
# ---------------------------------------------------------------------------------------------------------
def test_a_region_converts_between_points_and_pixels_and_clamps_to_its_image():
    region = ocr.OcrRegion(Image.new("L", (1000, 800), 255), 100.0, 200.0, DPI)
    assert region.to_px((110, 210, 120, 220)) == (83, 83, 167, 167)
    assert region.to_px((0, 0, 5000, 5000)) == (0, 0, 1000, 800)                   # clamped, never negative or too big
    x0, y0, x1, y1 = region.to_pt((83, 83, 167, 167))
    assert (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)) == (110.0, 210.0, 120.0, 220.0)


def test_ink_rows_find_the_text_lines_of_a_column_and_ignore_specks():
    image = sheet(60, 100)
    draw = ImageDraw.Draw(image)
    for top in (10, 40, 70):                                                       # three 4 pt tall lines of text
        draw.rectangle([10 * S, top * S, 20 * S, (top + 4) * S], fill=0)
    draw.rectangle([10 * S, 90 * S, 20 * S, 91 * S], fill=0)                       # a 1 pt speck: not a line
    rows = ocr.OcrRegion(image, 0.0, 0.0, DPI).ink_rows(0, 60, 0, 100)
    assert len(rows) == 3
    for (a, b), top in zip(rows, (10, 40, 70)):
        assert abs(a - top) < 0.3 and abs(b - (top + 4)) < 0.3


def test_ink_rows_are_reported_in_page_coordinates():
    image = sheet(60, 50)
    ImageDraw.Draw(image).rectangle([10 * S, 20 * S, 20 * S, 24 * S], fill=0)
    (a, b), = ocr.OcrRegion(image, 100.0, 300.0, DPI).ink_rows(100, 160, 300, 350)
    assert abs(a - 320) < 0.3 and abs(b - 324) < 0.3                                # origin (100, 300) is added back


def test_r_headings_are_numbered_from_the_digits_that_were_read():
    heads = ["Compound Name", "Ry", "R;", "R;", "R4", "X", "IC50 (nM)"]
    digits = [None, "1", "2", "3", None, None, None]
    assert ocr.number_r_headings(heads, digits) == ["Compound Name", "R1", "R2", "R3", "R4", "X", "IC50 (nM)"]


def test_a_missing_digit_is_filled_in_only_between_or_beside_consecutive_digits():
    assert ocr.number_r_headings(["Ry", "R,", "R;", "Ry"], [None, "2", "3", None]) == ["R1", "R2", "R3", "R4"]
    assert ocr.number_r_headings(["Ry", "R,", "R;"], [None, None, "3"]) == ["R1", "R2", "R3"]
    assert ocr.number_r_headings(["R,", "Ry", "R;"], ["1", None, "3"]) == ["R1", "R2", "R3"]     # a gap of one between 1 and 3
    assert ocr.number_r_headings(["Ry", "Ry", "R;"], [None, None, "1"]) == ["R", "R", "R"]       # would need R0 and R-1


def test_digits_that_do_not_make_a_sequence_are_not_used_and_unread_ones_stay_unnumbered():
    assert ocr.number_r_headings(["Ry", "R,"], ["3", "2"]) == ["R", "R"]            # decreasing: nothing is trusted
    assert ocr.number_r_headings(["Ry", "R,", "R;"], ["1", None, "4"]) == ["R", "R", "R"]  # not consecutive
    assert ocr.number_r_headings(["Ry", "Ry"], [None, None]) == ["R", "R"]          # nothing read: an unnumbered R column


def test_headings_that_are_not_r_headings_are_left_alone():
    heads = ["Compd", "Ra", "Rb", "IC50", "A", "Rate"]
    assert ocr.number_r_headings(heads, [None] * 6) == heads                         # lettered R's and words stay as read


def test_ocr_available_says_yes_or_no():
    assert ocr.ocr_available() in (True, False)


# ---------------------------------------------------------------------------------------------------------
# Readings (need tesseract)
# ---------------------------------------------------------------------------------------------------------
@needs_tesseract
def test_words_come_back_in_page_points_with_the_region_origin_added():
    image = sheet(200, 120)
    for x, y, text in ((10, 10, "Compd"), (90, 10, "DC50"), (10, 40, "JB170"), (90, 40, "6.9")):
        write(image, x, y, text, 44)
    words = ocr.OcrRegion(image, 100.0, 200.0, DPI).words()
    found = {w["text"]: w for w in words}
    assert {"Compd", "DC50", "JB170", "6.9"} <= set(found)
    assert abs(found["Compd"]["x0"] - 110) < 3 and abs(found["Compd"]["y0"] - 211) < 4      # (10, 10) plus the origin
    assert found["JB170"]["y0"] > found["Compd"]["y0"] + 20 and found["6.9"]["x0"] > found["JB170"]["x1"]


@needs_tesseract
def test_a_cell_is_read_as_one_line_of_text():
    image = sheet(200, 120)
    write(image, 10, 40, "JB170", 44)
    write(image, 90, 40, "6.9", 44)
    region = ocr.OcrRegion(image, 0.0, 0.0, DPI)
    assert region.text((5, 35, 70, 60)) == "JB170" and region.text((85, 35, 150, 60)) == "6.9"
    assert region.text((150, 80, 190, 110)) == ""                                     # an empty cell reads as nothing


@needs_tesseract
def test_a_substituent_cell_is_read_by_cutting_the_bond_away_and_voting():
    tokens = ["H", "F", "Cl", "Br", "OH"]
    right = 0
    for token in tokens:
        image = sheet(40, 30)
        bond(image, 8, 10)
        write(image, 17, 12, token, 51)
        got = ocr.OcrRegion(image, 0.0, 0.0, DPI).substituent((0, 0, 40, 30))
        assert got in (token, ""), (token, got)                                      # a miss is empty, never another token
        right += got == token
    assert right >= 4


@needs_tesseract
def test_a_cell_without_a_bond_is_not_a_substituent_cell():
    image = sheet(40, 30)
    write(image, 10, 10, "42", 51)
    assert ocr.OcrRegion(image, 0.0, 0.0, DPI).substituent((0, 0, 40, 30)) is None   # the caller reads it as plain text


@needs_tesseract
def test_an_r_heading_and_its_subscript_digit_are_read():
    for digit in "123":
        image = sheet(40, 30)
        write(image, 8, 6, "R", 64)
        write(image, 21, 17, digit, 36)
        region = ocr.OcrRegion(image, 0.0, 0.0, DPI)
        assert region.heading((0, 0, 40, 30)) in (f"R{digit}", "R")
        assert region.subscript_digit((0, 0, 40, 30)) in (digit, None)               # a read digit is never another digit
    image = sheet(40, 30)
    write(image, 14, 6, "X", 64)
    assert ocr.OcrRegion(image, 0.0, 0.0, DPI).heading((0, 0, 40, 30)) == "X"


def test_masked_boxes_are_painted_white_and_the_original_is_untouched():
    region = ocr.OcrRegion(Image.new("L", (1000, 800), 0), 100.0, 200.0, DPI)
    out = region.masked([(110, 210, 120, 220)])
    assert out.getpixel((120, 120)) == 255 and out.getpixel((10, 10)) == 0
    assert region.image.getpixel((120, 120)) == 0


@needs_tesseract
def test_words_beside_drawings_are_read_once_the_drawings_are_masked():
    """Left in, boxes between the columns make Tesseract read only the header (seen on a real run of this test)."""
    image = sheet(300, 140)
    for x, text in ((5, "Compd"), (100, "Structure"), (200, "Value")):
        write(image, x, 5, text, 83)
    boxes = []
    for k, (label, value) in enumerate((("A12", "6.9"), ("B34", "17"), ("C56", "4.7"))):
        y = 37.5 + 32.5 * k
        write(image, 5, y + 7.5, label, 83)
        write(image, 200, y + 7.5, value, 83)
        ImageDraw.Draw(image).rectangle([95 * S, y * S, 175 * S, (y + 25) * S], outline=0, width=6)
        boxes.append((135.0, 100 + y, 215.0, 125 + y))
    got = [w["text"] for w in ocr.OcrRegion(image, 40.0, 100.0, DPI).words(mask=boxes)]
    assert {"A12", "B34", "C56"} <= set(got)
