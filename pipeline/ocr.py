"""OCR for table cells whose text is not in the PDF's text layer (optional, off by default).

Some journal tables carry no text. Their numbers and headings are vector outlines (paper 2 Table 1) or the whole table is
an embedded raster picture (paper 4 Tables 1 and 5), so PyMuPDF finds no words in them. This module renders such a region
at 600 dpi, reads it with Tesseract and hands the table builder in `pipeline/frontend.py` the same kind of word dicts the
text layer would have given. Nothing here imports pytesseract until OCR is used (`--ocr tesseract`), and a missing program
is reported with its fix, never skipped silently.

What was measured on the real papers, and why the reading is built the way it is:

- Whole-region OCR is fine for a table with no grid lines (paper 4: every row label and number read) but fails on a ruled
  table (paper 2: 12 to 16 of 21 labels, noise such as "c}" and "|" in the narrow X column), because the grid lines and the
  drawings confuse page segmentation. So a ruled table is read cell by cell, one text line per cell.
- A substituent cell holds a short bond and an atom label ("H", "Cl", "OH"). Tesseract cannot read the label next to the
  bond ("val"), and it is unstable on a lone small glyph ("H" or "+4" from almost the same pixels). So the bond is cut away
  (a tall component to the left of the letters), the letters are read several ways, and the answer is the plurality, accepted
  only if it is a plausible substituent token. A cell with no consensus is left empty: wrong text would build a wrong
  molecule, while an empty cell only makes assembly abstain on that row. On paper 2 Table 1, R1 to R3: 54 cells right,
  6 empty, 0 wrong.
- The subscript of "R1".."R4" reads as "Ri", "R,", "R;", "Ry". The digit is read from the lower right corner of the
  heading (a lone "1" is a thin 4x11 px stroke, recognised by its shape), and a missing digit is filled in only when the
  digits that were read are consecutive and increasing.

AI disclosure: Claude (Anthropic) drafted this module and its tests for Peter Adranly, from experiments on the course papers.
"""
from __future__ import annotations

import collections
import math
import re
import shutil
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

Box = tuple[float, float, float, float]

OCR_DPI = 600
MIN_WORD_CONF = 40.0        # Tesseract confidence below which a word of a whole-region read is dropped
MIN_CELL_CONF = 20.0        # the same for a one-cell read
INK = 140                   # grey level below which a pixel counts as ink
MIN_PART_PT2 = 0.4          # an ink component smaller than this (square points) is dust
BOND_RATIO = 1.5            # a leftmost component this many times taller than the rest is a bond, not a letter
CELL_PAD_PT = 1.0           # keep this much inside a cell box so the neighbouring rules are not read
VOTE_HEIGHTS = (80, 110, 150)   # glyph heights (px) and page-segmentation modes of the readings that are voted on
VOTE_MODES = (10, 8, 7)
MIN_VOTES = 2
SUBSTITUENT_TOKENS = frozenset({
    "H", "F", "Cl", "Br", "I", "OH", "SH", "NH2", "CN", "NO2", "CF3", "OCF3", "OMe", "OEt", "Me", "Et",
    "N", "O", "S", "NH", "CH3", "COOH"})
R_HEADING = re.compile(r"R(\d{0,2})|R[,;.:|iIlLyY!]")   # "R", "R1", and Tesseract's readings of R with a subscript
R_NOISE = re.compile(r"R[\s,;.:|!iIlLyY]*\d{0,2}")      # what a heading "R" plus subscript is read as, before cleaning
ONE_ASPECT = 1.75           # a lone ink stroke this many times taller than wide, when OCR fails, is a "1"


def ocr_available() -> bool:
    """True if the tesseract program and the pytesseract package are both installed."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def tesseract_version() -> str | None:
    try:
        import pytesseract
        return str(pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001 - any failure means "not available"
        return None


def _tesseract():
    try:
        import pytesseract
    except ImportError as error:
        raise RuntimeError("OCR needs pytesseract and the tesseract program: "
                           "`uv add --optional ocr pytesseract` and `brew install tesseract`") from error
    return pytesseract


def _components(ink: np.ndarray, scale: float) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    """Connected ink components as (x, y, w, h, area, label), left to right, dust removed."""
    import cv2
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"), connectivity=8)
    min_area = MIN_PART_PT2 * scale * scale
    parts = [(int(stats[i][0]), int(stats[i][1]), int(stats[i][2]), int(stats[i][3]), int(stats[i][4]), i)
             for i in range(1, count) if stats[i][4] >= min_area]
    return labels, sorted(parts)


def _enlarge(image: Image.Image, height: int, border: int = 0) -> Image.Image:
    factor = max(1, math.ceil(height / max(1, image.height)))
    if factor > 1:
        image = image.resize((image.width * factor, image.height * factor), Image.LANCZOS)
    if border:
        image = Image.fromarray(np.pad(np.asarray(image), border, constant_values=255))
    return image


@dataclass
class OcrRegion:
    """A grayscale render of part of a page, with its place on the page, and the readings made from it."""
    image: Image.Image          # mode "L"
    x0: float                   # top-left corner of the image in PDF points
    y0: float
    dpi: float = OCR_DPI

    @property
    def scale(self) -> float:
        return self.dpi / 72.0

    def to_px(self, box: Box) -> tuple[int, int, int, int]:
        s = self.scale
        left, top = int(round((box[0] - self.x0) * s)), int(round((box[1] - self.y0) * s))
        right, bottom = int(round((box[2] - self.x0) * s)), int(round((box[3] - self.y0) * s))
        return (max(0, left), max(0, top), min(self.image.width, right), min(self.image.height, bottom))

    def to_pt(self, px_box: tuple[float, float, float, float]) -> Box:
        s = self.scale
        return (self.x0 + px_box[0] / s, self.y0 + px_box[1] / s, self.x0 + px_box[2] / s, self.y0 + px_box[3] / s)

    def _crop(self, box: Box, pad_pt: float = 0.0) -> Image.Image | None:
        left, top, right, bottom = self.to_px(box)
        pad = int(round(pad_pt * self.scale))
        left, top, right, bottom = left + pad, top + pad, right - pad, bottom - pad
        return self.image.crop((left, top, right, bottom)) if right > left and bottom > top else None

    def ink_rows(self, x0: float, x1: float, y0: float, y1: float, min_height_pt: float = 3.0) -> list[tuple[float, float]]:
        """Vertical runs (in PDF points) that hold ink inside the box: where the text lines of a column are."""
        crop = self._crop((x0, y0, x1, y1))
        if crop is None:
            return []
        rows = (np.asarray(crop) < INK).any(axis=1).astype(int)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], rows, [0]))))
        top_px = self.to_px((x0, y0, x1, y1))[1]
        s = self.scale
        return [(self.y0 + (top_px + a) / s, self.y0 + (top_px + b) / s)
                for a, b in zip(edges[::2], edges[1::2]) if (b - a) >= min_height_pt * s]

    def masked(self, mask) -> Image.Image:
        """A copy of the image with the given boxes (PDF points) painted white."""
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for box in mask:
            left, top, right, bottom = self.to_px(box)
            draw.rectangle([left, top, right, bottom], fill=255)
        return image

    def words(self, psm: int = 6, min_conf: float = MIN_WORD_CONF, mask=()) -> list[dict]:
        """Words of the whole region as {x0, y0, x1, y1, text, conf} in PDF points (the shape of the text layer's words).

        `mask` boxes (the detected drawings) are painted white first: left in, they break Tesseract's layout analysis and
        it reads only the header of a picture table, and the atom labels inside them are noise anyway.
        """
        tess = _tesseract()
        image = self.masked(mask) if mask else self.image
        data = tess.image_to_data(image, config=f"--psm {psm}", output_type=tess.Output.DICT)
        out = []
        for i, text in enumerate(data["text"]):
            text, conf = text.strip(), float(data["conf"][i])
            if not text or conf < min_conf:
                continue
            x0, y0, x1, y1 = self.to_pt((data["left"][i], data["top"][i], data["left"][i] + data["width"][i],
                                         data["top"][i] + data["height"][i]))
            out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text, "conf": conf})
        return out

    @staticmethod
    def _tokens(crop: Image.Image, psm: int) -> list[tuple[str, float]]:
        tess = _tesseract()
        data = tess.image_to_data(_enlarge(crop, 90), config=f"--psm {psm}", output_type=tess.Output.DICT)
        return [(t.strip(), float(c)) for t, c in zip(data["text"], data["conf"]) if t.strip() and float(c) >= 0]

    def text(self, box: Box, psm: int = 7, pad_pt: float = CELL_PAD_PT) -> str:
        """The text of one body cell. psm 7 is one line (labels, letters, numbers)."""
        crop = self._crop(box, pad_pt)
        if crop is None:
            return ""
        return " ".join(t for t, c in self._tokens(crop, psm) if c >= MIN_CELL_CONF)

    def heading(self, box: Box, pad_pt: float = CELL_PAD_PT) -> str:
        """The text of a header cell: read in three modes, keeping the reading Tesseract is most sure of.

        A reading that looks like "R" plus a subscript ("Ry", "R,", "R 4") always wins, because the subscript is read
        separately and Tesseract is unsure of it; a single letter is upper-cased ("x" is the X column).
        """
        crop = self._crop(box, pad_pt)
        if crop is None:
            return ""
        readings = []
        for psm in (6, 7, 8):
            tokens = self._tokens(crop, psm)
            if tokens:
                readings.append((" ".join(t for t, _ in tokens), sum(c for _, c in tokens) / len(tokens)))
        r_like = [r for r in readings if R_NOISE.fullmatch(r[0])]
        text = max(r_like or readings, key=lambda r: r[1], default=("", 0.0))[0]
        if R_NOISE.fullmatch(text):
            text = re.sub(r"\s+", "", text)
        elif len(text) == 1 and text.isalpha():
            text = text.upper()
        return text

    def substituent(self, box: Box, pad_pt: float = CELL_PAD_PT) -> str | None:
        """Read a cell that holds a bond and an atom label ("H", "Cl", "OH").

        None if the cell has no bond-like component (read it with `text` instead); "" if the label cannot be read
        with enough agreement; otherwise a token from SUBSTITUENT_TOKENS.
        """
        crop = self._crop(box, pad_pt)
        if crop is None:
            return None
        ink = np.asarray(crop) < INK
        labels, parts = _components(ink, self.scale)
        if len(parts) < 2 or parts[0][3] < BOND_RATIO * float(np.median([p[3] for p in parts[1:]])):
            return None
        keep = np.zeros(ink.shape, dtype=bool)
        for part in parts[1:]:                                      # everything right of the bond
            keep[labels == part[5]] = True
        ys, xs = np.nonzero(keep)
        glyphs = Image.fromarray(np.where(keep, 0, 255).astype("uint8")).crop(
            (max(0, xs.min() - 8), max(0, ys.min() - 8), xs.max() + 9, ys.max() + 9))
        tess = _tesseract()
        readings = []
        for height in VOTE_HEIGHTS:
            image = _enlarge(glyphs, height, border=40)
            for psm in VOTE_MODES:
                token = tess.image_to_string(image, config=f"--psm {psm}").strip().replace(" ", "")
                if token in SUBSTITUENT_TOKENS:
                    readings.append(token)
        ranked = collections.Counter(readings).most_common()
        if not ranked or ranked[0][1] < MIN_VOTES or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
            return ""                                               # no consensus: leave the cell empty
        return ranked[0][0]

    def subscript_digit(self, box: Box, corner: float = 0.30) -> str | None:
        """The digit of an "R1".."R9" heading, read from its lower right corner (None if it cannot be read)."""
        crop = self._crop(box, CELL_PAD_PT)
        if crop is None:
            return None
        ink = np.asarray(crop) < INK
        if not ink.any():
            return None
        ys, xs = np.nonzero(ink)
        left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
        width, height = right - left + 1, bottom - top + 1
        corner_ink = ink[int(top + 0.5 * height): bottom + 1, int(right - corner * width): right + 1]
        _, parts = _components(corner_ink, self.scale)
        if len(parts) == 1 and parts[0][3] >= ONE_ASPECT * parts[0][2]:
            return "1"                                              # a lone thin vertical stroke is a "1"
        glyph = Image.fromarray(np.where(corner_ink, 0, 255).astype("uint8"))
        tess = _tesseract()
        token = tess.image_to_string(_enlarge(glyph, 90, border=40),
                                     config="--psm 10 -c tessedit_char_whitelist=123456789").strip()
        return token if len(token) == 1 else None


def number_r_headings(texts: list[str], digits: list[str | None]) -> list[str]:
    """Turn OCR'd "R" headings into "R1".."Rn", using the subscript digits that were read.

    `digits[i]` is the digit read for heading i (or None). A heading that Tesseract read as "Ri", "R," ... becomes "R" plus
    its digit. A missing digit is filled in only when the digits that were read are strictly increasing and consecutive;
    otherwise the heading stays an unnumbered "R", which assembly treats as a varied position without a number.
    Headings that are not R headings (including lettered ones such as "Ra") are returned unchanged.
    """
    cleaned = list(texts)
    candidates = [i for i, t in enumerate(texts) if R_HEADING.fullmatch(t.strip())]
    values: list[int | None] = []
    for i in candidates:
        own = R_HEADING.fullmatch(texts[i].strip()).group(1)
        read = own or digits[i]
        values.append(int(read) if read and read.isdigit() else None)
    known = [(k, v) for k, v in enumerate(values) if v is not None]
    consistent = bool(known) and all(y[1] > x[1] and y[1] - x[1] == y[0] - x[0] for x, y in zip(known, known[1:]))
    numbers: list[int | None] = list(values)
    if consistent:
        for k, value in enumerate(values):
            if value is None:
                before = [kv for kv in known if kv[0] < k]
                after = [kv for kv in known if kv[0] > k]
                guess = before[-1][1] + (k - before[-1][0]) if before else after[0][1] - (after[0][0] - k)
                if guess < 1:                       # the digits read would need an R0: they cannot all be right
                    consistent = False
                    break
                numbers[k] = guess
    for k, i in enumerate(candidates):
        cleaned[i] = f"R{numbers[k]}" if consistent and numbers[k] is not None else "R"
    return cleaned


class TesseractOcr:
    """Renders a page region with PyMuPDF and returns it as an OcrRegion (the only part that needs PyMuPDF)."""

    def __init__(self, dpi: int = OCR_DPI) -> None:
        self.dpi = dpi

    def render(self, page, box: Box) -> OcrRegion | None:
        import pymupdf
        if page.rotation:                                 # the contract's boxes are unrotated; OCR is not rotation-aware
            return None
        pix = page.get_pixmap(clip=pymupdf.Rect(*box), dpi=self.dpi, colorspace=pymupdf.csGRAY, alpha=False)
        image = Image.frombuffer("L", (pix.width, pix.height), pix.samples, "raw", "L", pix.stride, 1)
        scale = self.dpi / 72.0
        return OcrRegion(image.copy(), pix.x / scale, pix.y / scale, self.dpi)
