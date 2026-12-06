"""Front end for the Phase 2 pipeline: pages, text, candidate molecule regions and raw table geometry.

Implements the "front end, detection and filter" stage of pipeline/INTERFACES.md (contract 0.1). For every
paper it writes, under <out>/papers/<paper_id>/:

    pages.jsonl, text.jsonl    page images, the pixel-to-PDF matrix and native PDF text (pipeline/smoke.py)
    regions.csv, crops/        MolDetV2 candidates with a gate (molecule / uncertain / non_molecule) and crops
    tables.jsonl               raw table geometry and cell text, linked to regions and text blocks

and <out>/run.json (versions, settings, PDF hashes, a status for each stage). Reading, linking, assembly and
export belong to other owners and are not written here. Run from the repo root:

    uv run python -m pipeline.frontend --out data/pipeline_runs/frontend-all
    uv run python -m pipeline.frontend --pdf data/internal/2.pdf --paper-id 2 --out data/pipeline_runs/frontend-paper2
    uv run python -m pipeline.frontend --papers 2 4 19 --skip-detection --out data/pipeline_runs/tables-only
    uv run python -m pipeline.frontend --table-strategy captions --ocr tesseract --out data/pipeline_runs/frontend-ocr
    uv run python -m pipeline.frontend --check data/pipeline_runs/frontend-all

Choices that INTERFACES.md leaves open are marked DECISION so the team can confirm or change them.

AI disclosure: Claude (Anthropic) drafted this module and its tests for Peter Adranly. The detector call follows
benchmarks/willdaly/run_track3.py. Read and run it before relying on it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from pipeline import ocr as ocr_tools
from pipeline.smoke import REGION_COLUMNS, git_revision, render_document, write_jsonl

REPO = Path(__file__).resolve().parents[1]
PAPERS = ["1", "2", "4", "6", "16", "19"]
Box = tuple[float, float, float, float]

# DECISION: padded crop coordinates are extra regions.csv columns after the contract's required ones
# (INTERFACES.md asks for separate crop coordinates when padding enlarges a detection).
CROP_COLUMNS = ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]
REGION_FIELDS = REGION_COLUMNS + CROP_COLUMNS

VALID_GATES = {"molecule", "non_molecule", "uncertain"}
VALID_STATUS = {"ok", "abstain", "error"}
TABLE_KEYS = ("paper_id", "page", "table_id", "bbox", "scaffold_box_id", "columns", "rows", "status", "reason")
# DECISION: two extra keys beyond the contract, always present (null when unknown): the table's caption text and
# its footnote lines. The linker needs the caption to match "Table 3" mentions in the text.
TABLE_EXTRA_KEYS = ("caption", "notes", "text_source")
COLUMN_KEYS = ("column_id", "heading")
ROW_KEYS = ("row_id", "label", "cells")
CELL_KEYS = ("cell_id", "column_id", "text", "box_id", "bbox", "evidence_block_ids")

# DECISION: gate thresholds are placeholders. Tune them on Patent300, not on the six internal papers.
MIN_SIDE_PX = 16        # a box with a shorter side is not a drawing (substituent cells are about 55 px wide at 300 dpi)
MAX_ASPECT = 15.0       # rules, borders and underlines
SCAFFOLD_MAX_GAP_PT = 200.0
SCAFFOLD_AMBIGUITY_PT = 10.0


# ---------------------------------------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    """One detector box in pixels of the rendered page image."""
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float


@dataclass
class RawCell:
    text: str                      # "" when the cell holds no text
    bbox: Box | None               # None for a merged or missing cell


@dataclass
class RawTable:
    bbox: Box
    grid: list[list[RawCell]]      # row 0 is treated as the header row
    caption: str | None = None     # "Table 3. ..." text when the table was found from its caption
    notes: str | None = None       # footnote lines under the table
    block: Box | None = None       # caption through closing rule; scaffold drawings are looked for inside it
    reason: str | None = None      # set when a table was seen but could not be built: it becomes an abstain record
    text_source: str = "pdf"       # "pdf" (the text layer) or "ocr" (read from a rendered image; no text blocks behind it)


@dataclass
class Settings:
    dpi: int = 300                 # run_track3.py default; the papers' raster figures sit at about 300 dpi
    conf: float = 0.5              # accept threshold: Will's sweep found nothing better than 960 px / 0.5
    floor: float | None = None     # detector floor; boxes between floor and conf become "uncertain"
    pad: int = 10                  # pixels added around each box for the crop
    device: str = "cpu"
    table_strategy: str = "lines"  # "lines", "lines_strict", "text" (PyMuPDF find_tables) or "captions" (see below)
    vertical_strategy: str | None = None    # set either of these two to choose the strategies separately
    horizontal_strategy: str | None = None
    skip_detection: bool = False   # tables only: no regions, so no cell box_id and no scaffold_box_id
    ocr: str = "off"               # "tesseract": read tables that have no text layer by OCR (needs --table-strategy captions)

    def __post_init__(self) -> None:
        if self.floor is None:
            self.floor = self.conf


# ---------------------------------------------------------------------------------------------------------
# Detector (the only part that needs the model stack; tests inject a fake)
# ---------------------------------------------------------------------------------------------------------
class MolDetV2Detector:
    """MolDetV2 (YOLO11n, 960 px "doc" weights) through Ultralytics, as in benchmarks/willdaly/run_track3.py."""

    WEIGHTS = ("UniParser/MolDetv2", "moldet_v2_yolo11n_960_doc.pt")

    def __init__(self, conf_floor: float, device: str = "cpu") -> None:
        from huggingface_hub import hf_hub_download  # imported here so tests and --skip-detection need no models
        from ultralytics import YOLO

        self.model = YOLO(hf_hub_download(*self.WEIGHTS))
        self.conf_floor, self.device = conf_floor, device

    def __call__(self, image: np.ndarray) -> list[Detection]:
        # Ultralytics treats numpy input as BGR, so flip the RGB channels (as run_track3.py does).
        result = self.model.predict(image[..., ::-1], imgsz=960, conf=self.conf_floor, device=self.device,
                                    verbose=False)[0]
        return [Detection(*xyxy, conf) for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


# ---------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------
def apply_matrix(matrix: list[float], x: float, y: float) -> tuple[float, float]:
    """x' = a*x + c*y + e, y' = b*x + d*y + f (the contract's pixel_to_pdf convention)."""
    a, b, c, d, e, f = matrix
    return a * x + c * y + e, b * x + d * y + f


def transform_box(box: Box, matrix: list[float]) -> Box:
    """Transform all four corners, then take min/max, so rotated pages stay correct."""
    x0, y0, x1, y1 = box
    corners = [apply_matrix(matrix, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    return min(xs), min(ys), max(xs), max(ys)


pixel_box_to_pdf = transform_box   # the same operation, named for its main use: rendered pixels -> PDF points


def rounded(box: Box, digits: int = 2) -> Box:
    return tuple(round(float(v), digits) for v in box)  # type: ignore[return-value]


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap_fraction(inner: Box, outer: Box) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    if width <= 0 or height <= 0 or area(inner) == 0:
        return 0.0
    return width * height / area(inner)


def box_gap(a: Box, b: Box) -> float:
    """Distance between two rectangles (0 when they touch or overlap)."""
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------------------------------------
# Gate and regions
# ---------------------------------------------------------------------------------------------------------
def gate_detection(det: Detection, accept: float, min_side_px: float = MIN_SIDE_PX,
                   max_aspect: float = MAX_ASPECT) -> tuple[str, str | None]:
    """Return (gate, reason). Rejected regions are kept as non_molecule with a reason, never dropped."""
    width, height = det.x1 - det.x0, det.y1 - det.y0
    if min(width, height) <= 0:
        return "non_molecule", "empty box"
    if min(width, height) < min_side_px:
        return "non_molecule", f"box side under {min_side_px:g} px"
    if max(width, height) / min(width, height) > max_aspect:
        return "non_molecule", f"aspect ratio over {max_aspect:g}:1"
    if det.confidence >= accept:
        return "molecule", None
    return "uncertain", f"detector confidence {det.confidence:.2f} below {accept:g}"


CONTAINED_SHARE = 0.9      # a box with this share of its area inside a larger, as confident box is a duplicate of it


def suppress_contained(made: list[tuple[dict, tuple[int, int, int, int] | None]]) -> None:
    """Reject, in place, boxes that sit inside a larger box of equal or higher confidence.

    Paper 6 page 19: the whole NR-7h drawing was found (confidence 0.87) and so was its right half (0.50), and the
    half was read as a different, wrong molecule. The duplicate stays in regions.csv as non_molecule with the box
    that contains it, so the lost recall can be audited; its crop is not written. A small box with a higher
    confidence than the large box around it is ambiguous and is kept.
    """
    kept = [i for i, (record, _) in enumerate(made) if record["gate"] != "non_molecule"]
    box = lambda r: (r["x0"], r["y0"], r["x1"], r["y1"])
    for i in kept:
        record = made[i][0]
        for j in kept:
            other = made[j][0]
            if i == j or area(box(record)) >= area(box(other)) or other["gate"] == "non_molecule":
                continue
            if overlap_fraction(box(record), box(other)) >= CONTAINED_SHARE and other["confidence"] >= record["confidence"]:
                record.update(gate="non_molecule", reason=f"inside {other['box_id']}", crop_path="",
                              crop_x0="", crop_y0="", crop_x1="", crop_y1="")
                made[i] = (record, None)
                break


def make_regions(paper_id: str, page_no: int, page: dict, detections: list[Detection], accept: float,
                 pad: int) -> list[tuple[dict, tuple[int, int, int, int] | None]]:
    """One (regions.csv record, crop pixel box or None) per detection, in detector order.

    box_id is <paper>-p<page>-<n> with n the detector's output index, the same as Track 3's IDs. Coordinates
    are PDF points (unrotated); the crop pixel box is for cutting the page image.
    """
    matrix = page["pixel_to_pdf"]
    out = []
    for n, det in enumerate(detections):
        box_id = f"{paper_id}-p{page_no}-{n}"
        gate, reason = gate_detection(det, accept)
        x0, y0, x1, y1 = rounded(pixel_box_to_pdf((det.x0, det.y0, det.x1, det.y1), matrix))
        record = {"paper_id": paper_id, "page": page_no, "box_id": box_id, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                  "crop_path": "", "role": "unknown", "gate": gate, "confidence": round(det.confidence, 4),
                  "reason": reason or "", "crop_x0": "", "crop_y0": "", "crop_x1": "", "crop_y1": ""}
        crop_px = None
        if gate != "non_molecule":
            crop_px = (max(0, int(det.x0) - pad), max(0, int(det.y0) - pad),
                       min(page["width_px"], int(det.x1) + pad), min(page["height_px"], int(det.y1) + pad))
            cx0, cy0, cx1, cy1 = rounded(pixel_box_to_pdf(crop_px, matrix))
            record.update(crop_path=f"papers/{paper_id}/crops/{box_id}.png",
                          crop_x0=cx0, crop_y0=cy0, crop_x1=cx1, crop_y1=cy1)
        out.append((record, crop_px))
    suppress_contained(out)
    return out


# ---------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------
def raw_tables_from_page(page, strategy: str = "lines", vertical: str | None = None,
                         horizontal: str | None = None) -> list[RawTable]:
    """Find tables with PyMuPDF and return their cell grid. Kept thin: everything after this is plain Python.

    find_tables reports coordinates as the page is displayed (rotated), but the contract and the text blocks use
    unrotated coordinates, so every box is mapped back with the page's derotation matrix (the identity when the
    page is not rotated). A real-PDF test showed this: on a 90 degree page the table box came back rotated.
    """
    unrotate = list(page.derotation_matrix)
    if vertical or horizontal:   # e.g. horizontal="lines", vertical="text" for journal tables with only horizontal rules
        options = {"vertical_strategy": vertical or "lines", "horizontal_strategy": horizontal or "lines"}
    else:
        options = {"strategy": strategy}
    tables = []
    for table in page.find_tables(**options).tables:
        text_rows = table.extract()
        grid = []
        for i, row in enumerate(table.rows):
            cells = []
            for j, bbox in enumerate(row.cells):
                value = text_rows[i][j] if i < len(text_rows) and j < len(text_rows[i]) else None
                cells.append(RawCell(text=str(value).strip() if value else "",
                                     bbox=transform_box(tuple(float(v) for v in bbox), unrotate) if bbox else None))
            grid.append(cells)
        tables.append(RawTable(bbox=transform_box(tuple(float(v) for v in table.bbox), unrotate), grid=grid))
    return tables


def blocks_in_cell(blocks: list[dict], cell: Box, min_overlap: float = 0.5) -> list[str]:
    """IDs of the text blocks that hold the cell's text, in reading order.

    A block belongs to the cell when most of the block lies inside it, or when the block covers most of the cell.
    The second case matters: PyMuPDF often groups a whole table row or header into one block that spans several
    cells, and that block is then evidence for each of them.
    """
    chosen = []
    for b in blocks:
        box = (b["x0"], b["y0"], b["x1"], b["y1"])
        if overlap_fraction(box, cell) >= min_overlap or overlap_fraction(cell, box) >= min_overlap:
            chosen.append(b)
    return [b["block_id"] for b in sorted(chosen, key=lambda b: (b["y0"], b["x0"]))]


def box_in_cell(regions: list[dict], cell: Box, min_overlap: float = 0.5) -> str | None:
    """The molecule/uncertain region that lies mostly inside the cell (a drawing in a table cell), else None."""
    best = None
    for r in regions:
        if r["gate"] not in ("molecule", "uncertain"):
            continue
        share = overlap_fraction((r["x0"], r["y0"], r["x1"], r["y1"]), cell)
        if share >= min_overlap and (best is None or share > best[0]):
            best = (share, r["box_id"])
    return best[1] if best else None


def pick_scaffold(regions: list[dict], table: Box, within: Box | None = None) -> str | None:
    """DECISION: heuristic scaffold guess, the nearest molecule region outside the table within 200 pt.

    Returns None when nothing is close or two candidates are about equally near. Label linking (Jin) makes
    the real association; the contract allows null here.
    """
    candidates = []
    for r in regions:
        box = (r["x0"], r["y0"], r["x1"], r["y1"])
        if r["gate"] != "molecule" or overlap_fraction(box, table) >= 0.5:
            continue
        if within is not None and overlap_fraction(box, within) < 0.5:
            continue                      # only drawings inside the table's own block (caption to closing rule)
        gap = box_gap(box, table)
        if gap <= SCAFFOLD_MAX_GAP_PT:
            candidates.append((gap, r["box_id"]))
    candidates.sort()
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < SCAFFOLD_AMBIGUITY_PT:
        return None
    return candidates[0][1]


def table_record(paper_id: str, page_no: int, index: int, raw: RawTable, blocks: list[dict],
                 regions: list[dict]) -> dict:
    """Build one tables.jsonl record. Every contract field is present; unavailable values are null.

    DECISION: row 0 of the grid is the header row. A row's `label` is the raw text of its first cell (often the
    compound number); deciding what it means is the linker's and assembler's job. row_id is
    <table_id>-r<n> counting data rows from 0 and cell_id is <row_id>c<column>, the convention of the assembly
    fixture in pipeline/tests/fixtures/assembly_run (unique across the tables of a paper).
    """
    table_id = f"{paper_id}-p{page_no}-tab{index}"
    page_blocks = [b for b in blocks if b["page"] == page_no]
    page_regions = [r for r in regions if r["page"] == page_no]
    grid = raw.grid
    n_cols = max((len(row) for row in grid), default=0)
    header = grid[0] if grid else []
    columns = [{"column_id": f"c{j}", "heading": (header[j].text or None) if j < len(header) else None}
               for j in range(n_cols)]

    has_text, matched = False, False
    rows = []
    for i, row in enumerate(grid):
        row_id = f"{table_id}-r{i - 1}"
        cells = []
        for j, cell in enumerate(row):
            evidence = blocks_in_cell(page_blocks, cell.bbox) if cell.bbox else []
            has_text = has_text or bool(cell.text)
            matched = matched or bool(evidence)
            if i == 0:
                continue  # header cells feed the checks above and the column headings
            cells.append({"cell_id": f"{row_id}c{j}", "column_id": f"c{j}", "text": cell.text,
                          "box_id": box_in_cell(page_regions, cell.bbox) if cell.bbox else None,
                          "bbox": list(rounded(cell.bbox)) if cell.bbox else None,
                          "evidence_block_ids": evidence})
        if i > 0:
            rows.append({"row_id": row_id, "label": (row[0].text or None) if row else None, "cells": cells})

    if raw.reason:
        status, reason = "abstain", raw.reason
    elif len(grid) < 2 or n_cols < 2:
        status, reason = "abstain", "table has fewer than two rows or two columns"
    elif not has_text:
        status, reason = "abstain", "no text found in the table cells"
    elif raw.text_source == "pdf" and not matched:
        status, reason = "abstain", ("cell text found but no text block overlaps the cells; the coordinates or "
                                     "the block granularity do not match the text blocks")
    else:
        status, reason = "ok", None
    return {"paper_id": paper_id, "page": page_no, "table_id": table_id,
            "bbox": list(rounded(raw.bbox)), "scaffold_box_id": pick_scaffold(page_regions, raw.bbox, raw.block),
            "columns": columns, "rows": rows, "status": status, "reason": reason,
            "caption": raw.caption, "notes": raw.notes, "text_source": raw.text_source}


# ---------------------------------------------------------------------------------------------------------
# Caption-anchored tables (journal tables whose rules are drawn in pieces and whose rows have no lines)
# ---------------------------------------------------------------------------------------------------------
CAPTION_TABLE = re.compile(r"^\s*Table\s+S?\d+\.")
CAPTION_ANY = re.compile(r"^\s*(Table|Figure|Scheme|Chart)\s+S?\d+\.")
RULE_TOL = 0.75            # pt: rule pieces closer than this in y are one rule (rectangles draw each edge)
MIN_RULE_WIDTH = 15.0      # a rule needs at least one piece this wide (short bond segments alone are not a rule)
MIN_PIECE_WIDTH = 4.0      # but a narrow column (paper 2's 11 pt "X" column) has a narrow piece of the same rule
FULL_WIDTH = 0.9           # a header rule must cover this share of the closing rule's width
CLOSING_WIDTH = 0.8        # the closing rule must be this share of the caption's width
SENTENCE_GAP = 8.0         # pt: words closer than this all along a line make it running text (a footnote)
FOOTNOTE_MARKER = re.compile(r"^([a-z](?=[A-Z])|[*\u2020\u2021\u00a7#])")   # "aLigands", "bNone.", "*Not", dagger, section sign


@dataclass
class TableLayout:
    top_y: float
    header_bottom_y: float
    closing_y: float
    columns: list[tuple[float, float]]      # one x-range per column, from the header-bottom rule's pieces
    group_spans: list[tuple[float, float]]  # header cells on the top rule (a cell can span several columns)
    inner_ys: list[float]                   # rules between top and header bottom (group-header underlines)


def collect_rule_pieces(page) -> list[tuple[float, float, float]]:
    """Horizontal rule pieces (y, x0, x1) from the segments and thin rectangles inside every drawing path."""
    pieces = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= 0.5 and abs(p2.x - p1.x) >= MIN_PIECE_WIDTH:
                    pieces.append(((p1.y + p2.y) / 2, min(p1.x, p2.x), max(p1.x, p2.x)))
            elif kind in ("re", "qu"):
                rect = item[1] if kind == "re" else item[1].rect
                if rect.height <= 2.5 and rect.width >= MIN_PIECE_WIDTH:
                    pieces.append((rect.y0, rect.x0, rect.x1))
    return pieces


def merged_width(spans: list[tuple[float, float]]) -> float:
    total, end = 0.0, None
    for x0, x1 in sorted(spans):
        if end is None or x0 > end:
            total += x1 - x0
            end = x1
        elif x1 > end:
            total += x1 - end
            end = x1
    return total


def normalize_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Clean the pieces of one rule: drop a wide piece that is just the union of narrower ones (a rectangle edge drawn
    beside per-column segments), then merge pieces that are the same piece drawn twice."""
    spans = sorted(spans)
    kept = [s for s in spans if sum(1 for o in spans if o != s and o[0] >= s[0] - 0.6 and o[1] <= s[1] + 0.6) < 2]
    merged: list[tuple[float, float]] = []
    for x0, x1 in kept:
        if merged:
            px0, px1 = merged[-1]
            if min(px1, x1) - max(px0, x0) > 0.5 * min(px1 - px0, x1 - x0):
                merged[-1] = (min(px0, x0), max(px1, x1))
                continue
        merged.append((x0, x1))
    return merged


def rule_groups(pieces: list[tuple[float, float, float]], tol: float = RULE_TOL) -> list[dict]:
    """Group rule pieces that sit at (nearly) the same height into rules, top to bottom."""
    grouped: list[list[tuple[float, float, float]]] = []
    for piece in sorted(pieces):
        if grouped and piece[0] - grouped[-1][-1][0] <= tol:
            grouped[-1].append(piece)
        else:
            grouped.append([piece])
    rules = []
    for items in grouped:
        spans = normalize_spans([(p[1], p[2]) for p in items])
        if max(s[1] - s[0] for s in spans) < MIN_RULE_WIDTH:
            continue                      # only short segments at this height: bonds of a drawing, not a table rule
        rules.append({"y": sum(p[0] for p in items) / len(items), "spans": spans,
                      "x0": min(s[0] for s in spans), "x1": max(s[1] for s in spans), "coverage": merged_width(spans)})
    return rules


def x_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def next_caption_below(caption: dict, captions: list[dict]) -> float | None:
    """y of the nearest caption below this one in the same column. A caption in the other column of a two-column page
    does not bound this table (paper 19 page 8: a left-column figure caption sat above a right-column table's rules)."""
    width = caption["x1"] - caption["x0"]
    ys = [c["y0"] for c in captions if c["y0"] > caption["y1"]
          and x_overlap(c["x0"], c["x1"], caption["x0"], caption["x1"]) >= 0.2 * min(width, c["x1"] - c["x0"])]
    return min(ys) if ys else None


def same_extent(rule: dict, other: dict, tol: float = 2.0) -> bool:
    return abs(rule["x0"] - other["x0"]) <= tol and abs(rule["x1"] - other["x1"]) <= tol


def locate_table(caption: Box, rules: list[dict], next_caption_y: float | None = None) -> tuple[TableLayout | None, str | None]:
    """Find a table's rules below its caption. Returns (layout, None) or (None, reason).

    Journal tables have a top rule and a header-bottom rule drawn in one piece per column, then body rows (sometimes
    with row rules), then a closing rule. The closing rule is either a single piece or a third rule drawn in the same
    pieces as the header. The pieces of the header-bottom rule are the columns.
    """
    width = caption[2] - caption[0]
    rules = [r for r in rules if x_overlap(r["x0"], r["x1"], caption[0], caption[2]) >= 0.5 * min(r["x1"] - r["x0"], width)]
    below = [r for r in rules if r["y"] > caption[3] and (next_caption_y is None or r["y"] < next_caption_y)]
    singles = [r for r in below if len(r["spans"]) == 1 and r["x1"] - r["x0"] >= CLOSING_WIDTH * width]
    multis = [r for r in below if len(r["spans"]) >= 2 and (not singles or r["y"] < singles[0]["y"])]
    reference = max((m["coverage"] for m in multis), default=0.0)
    full = [m for m in multis if m["coverage"] >= FULL_WIDTH * reference] if reference else []
    if len(full) < 2:
        return None, "fewer than two full-width header rules between the caption and the closing rule"

    closing = None
    if singles:
        top, bottom = full[0], full[-1]
        after = [r for r in singles if r["y"] > bottom["y"]]
        run = []
        for r in after:                      # row rules: a run of single rules as wide as the header
            if same_extent(r, bottom):
                run.append(r)
            else:
                break
        if len(run) >= 3:
            closing = after[len(run)] if len(after) > len(run) else run[-1]
        elif after:
            closing = after[0]
    elif len(full) >= 3 and full[-1]["y"] - full[-2]["y"] >= 30 and len(full[-1]["spans"]) == len(full[-2]["spans"]) \
            and same_extent(full[-1], full[-2]):
        top, bottom, closing = full[0], full[-2], full[-1]       # closing rule drawn in the header's own pieces
    if closing is None:
        return None, "no closing rule found below the header (the table may continue on the next page)"
    inside = [r for r in rules if caption[3] < r["y"] < closing["y"]]
    return TableLayout(top["y"], bottom["y"], closing["y"], sorted(bottom["spans"]), sorted(top["spans"]),
                       [r["y"] for r in inside if top["y"] < r["y"] < bottom["y"]]), None


def cluster_lines(words: list[dict]) -> list[list[dict]]:
    """Group words into text lines by vertical centre; the tolerance follows the font size so subscripts stay put."""
    if not words:
        return []
    heights = sorted(w["y1"] - w["y0"] for w in words)
    tol = max(1.5, 0.5 * heights[len(heights) // 2])
    lines: list[tuple[float, list[dict]]] = []
    for w in sorted(words, key=lambda w: (w["y0"] + w["y1"]) / 2):
        centre = (w["y0"] + w["y1"]) / 2
        if lines and abs(centre - lines[-1][0]) <= tol:
            members = lines[-1][1] + [w]
            lines[-1] = (sum((m["y0"] + m["y1"]) / 2 for m in members) / len(members), members)
        else:
            lines.append((centre, [w]))
    return [sorted(members, key=lambda w: w["x0"]) for _, members in lines]


def straddles_columns(line: list[dict], columns: list[tuple[float, float]]) -> bool:
    """True if any word overlaps two columns or sits in a gap: running text does not follow the column grid."""
    for w in line:
        hits = sum(1 for c in columns if min(w["x1"], c[1]) - max(w["x0"], c[0]) > 1.0)
        centre = (w["x0"] + w["x1"]) / 2
        in_a_column = any(c[0] <= centre <= c[1] for c in columns)
        if hits >= 2 or (not in_a_column and columns[0][0] <= centre <= columns[-1][1]):
            return True
    return False


def is_footnote_line(line: list[dict], columns: list[tuple[float, float]], gap_before: float | None,
                     spacing: float | None) -> bool:
    """Decide whether a trailing line under the table is a footnote and not a data row.

    A footnote (1) has three or more words and crosses the column grid, or (2) is a short single cluster that starts
    with a footnote marker ("aNot determined."), or (3) is a single cluster sitting well below the previous row.
    Dense numeric rows in narrow columns have small gaps too, so small gaps alone prove nothing.
    """
    if not line:
        return False
    one_cluster = all(b["x0"] - a["x1"] < SENTENCE_GAP for a, b in zip(line, line[1:]))
    if len(line) >= 3 and straddles_columns(line, columns):
        return True
    if one_cluster and FOOTNOTE_MARKER.match(line[0]["text"]):
        return True
    return one_cluster and gap_before is not None and spacing is not None and gap_before >= 1.5 * spacing


def join_words(words: list[dict]) -> str:
    return " ".join(w["text"] for w in words)


def extract_grid(layout: TableLayout, words: list[dict], exclude: list[Box]) -> tuple[list[list[RawCell]], str | None]:
    """Build the cell grid (row 0 = header) from the words between the rules; return (grid, footnote text).

    Words inside `exclude` boxes (detected molecule drawings: their atom labels) are ignored. Body rows are text
    lines; trailing running-text lines are footnotes. A header cell that spans several columns on the top rule is
    copied to each column it covers, ahead of the text that sits above that column alone.
    """
    columns = layout.columns
    left, right = columns[0][0] - 5, columns[-1][1] + 5
    bounds = [(columns[i][1] + columns[i + 1][0]) / 2 for i in range(len(columns) - 1)]

    def column_of(xc: float) -> int:
        return next((i for i, b in enumerate(bounds) if xc < b), len(columns) - 1)

    usable = []
    for w in words:
        box = (w["x0"], w["y0"], w["x1"], w["y1"])
        xc, yc = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
        if left <= xc <= right and layout.top_y <= yc <= layout.closing_y \
                and not any(overlap_fraction(box, e) >= 0.5 for e in exclude):
            usable.append(w)
    header_words = [w for w in usable if (w["y0"] + w["y1"]) / 2 < layout.header_bottom_y]
    body_words = [w for w in usable if (w["y0"] + w["y1"]) / 2 >= layout.header_bottom_y]

    group_limit = layout.inner_ys[0] if layout.inner_ys else None
    headings: list[list[dict]] = [[] for _ in columns]
    for line in cluster_lines(header_words):
        for w in line:
            xc, yc = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
            targets = [column_of(xc)]
            if group_limit is not None and yc < group_limit:
                span = next((s for s in layout.group_spans if s[0] <= xc <= s[1]), None)
                if span:
                    targets = [i for i, c in enumerate(columns) if span[0] <= (c[0] + c[1]) / 2 <= span[1]] or targets
            for i in targets:
                headings[i].append(w)
    grid = [[RawCell(join_words(headings[i]), (c[0], layout.top_y, c[1], layout.header_bottom_y))
             for i, c in enumerate(columns)]]

    lines = cluster_lines(body_words)
    notes: list[list[dict]] = []
    centres = [sum((w["y0"] + w["y1"]) / 2 for w in line) / len(line) for line in lines]
    steps = sorted(b - a for a, b in zip(centres, centres[1:]))
    spacing = steps[len(steps) // 2] if steps else None            # typical distance between rows
    while lines and is_footnote_line(lines[-1], columns, centres[-1] - centres[-2] if len(centres) > 1 else None, spacing):
        notes.insert(0, lines.pop())
        centres.pop()
    for line in lines:
        y0, y1 = min(w["y0"] for w in line), max(w["y1"] for w in line)
        cells: list[list[dict]] = [[] for _ in columns]
        for w in line:
            cells[column_of((w["x0"] + w["x1"]) / 2)].append(w)
        grid.append([RawCell(join_words(cells[i]), (c[0], y0, c[1], y1)) for i, c in enumerate(columns)])
    note_text = " ".join(join_words(line) for line in notes) or None
    return grid, note_text


MIN_DRAWINGS = 3           # a table with no text layer needs this many detected drawings to be built from them


def split_two_up(grid: list[list[RawCell]]) -> list[list[RawCell]]:
    """Turn a table printed two compounds per row into one compound per row.

    A "two-up" table repeats its columns side by side (Entry R BRaf MKK4 Entry R BRaf MKK4). It is split only when the
    two halves have identical, non-empty headings and both label columns hold text labels (10a, Kinase names), so a
    numeric table such as "Mean SD Mean SD" is left alone. The left rows come first, then the right rows; the cells keep
    their own boxes, and the header row is the left half.
    """
    if len(grid) < 2 or len(grid[0]) < 4 or len(grid[0]) % 2:
        return grid
    half = len(grid[0]) // 2
    norm = lambda cells: [" ".join(c.text.lower().split()) for c in cells]
    if norm(grid[0][:half]) != norm(grid[0][half:]) or not any(norm(grid[0][:half])):
        return grid
    body = grid[1:]
    for offset in (0, half):
        labels = [row[offset].text for row in body if row[offset].text]
        if not labels or sum(any(ch.isalpha() for ch in t) for t in labels) < 0.5 * len(labels):
            return grid
    left = [row[:half] for row in body if any(c.text for c in row[:half])]
    right = [row[half:] for row in body if any(c.text for c in row[half:])]
    return [grid[0][:half]] + left + right


def rows_of_boxes(boxes: list[Box]) -> list[list[Box]]:
    """Group drawings into table rows by vertical centre (a row's drawings differ in height, so use centres)."""
    if not boxes:
        return []
    heights = sorted(b[3] - b[1] for b in boxes)
    tol = max(5.0, 0.6 * heights[len(heights) // 2])
    rows: list[tuple[float, list[Box]]] = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        centre = (b[1] + b[3]) / 2
        if rows and abs(centre - rows[-1][0]) <= tol:
            members = rows[-1][1] + [b]
            rows[-1] = (sum((m[1] + m[3]) / 2 for m in members) / len(members), members)
        else:
            rows.append((centre, [b]))
    return [members for _, members in rows]


def grid_from_drawings(layout: TableLayout, boxes: list[Box]) -> list[list[RawCell]]:
    """Body rows of a table whose text cannot be read: one row per group of drawings, one cell per column.

    A drawing belongs to the column its centre falls in; each cell's box grows to contain its drawings so they link
    to it. Cells carry no text. Which R-position a column holds is unknown here (its header is outlined too).
    """
    columns = layout.columns
    edges = [columns[0][0]] + [(columns[i][1] + columns[i + 1][0]) / 2 for i in range(len(columns) - 1)] + [columns[-1][1]]

    def column_of(box: Box) -> int:
        xc = (box[0] + box[2]) / 2
        return next((i for i in range(len(columns)) if xc < edges[i + 1]), len(columns) - 1)

    rows = []
    for members in rows_of_boxes(boxes):
        y0, y1 = min(b[1] for b in members), max(b[3] for b in members)
        cells = []
        for i in range(len(columns)):
            mine = [b for b in members if column_of(b) == i]
            x0 = min([edges[i]] + [b[0] for b in mine])
            x1 = max([edges[i + 1]] + [b[2] for b in mine])
            cells.append(RawCell("", (x0, y0, x1, y1)))
        rows.append(cells)
    return rows


# ---------------------------------------------------------------------------------------------------------
# Tables with no text layer, read by OCR (optional: --ocr tesseract; the OCR itself is in pipeline/ocr.py)
# ---------------------------------------------------------------------------------------------------------
COLUMN_GAP_PT = 5.0         # whitespace at least this wide between two items splits a rule-less table into columns
MIN_TEXT_WORDS = 5          # a picture with this many text-layer words inside it has a text layer after all
MIN_LABELLED = 0.8          # an OCR'd table is believed only if at least this share of its rows has a label
IMAGE_MAX_BELOW_PT = 250.0  # the picture of a table starts at most this far under its caption


def merge_intervals(intervals: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if merged and a - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def reading_order(words: list[dict]) -> list[dict]:
    return [w for line in cluster_lines(words) for w in line]


def row_bands(top: float, bottom: float, label_bands: list[tuple[float, float]], drawings: list[Box]) -> list[tuple[float, float]]:
    """Vertical extent of each table row of a table without row lines.

    A row is anchored on each text line of the label column, plus one for every group of drawings that no label is
    near. A row's extent runs from halfway to the row above to halfway to the row below, so a drawing taller than
    its text still falls inside its own row.
    """
    centres = sorted((a + b) / 2 for a, b in label_bands)
    drawing_centres = sorted(sum((b[1] + b[3]) / 2 for b in row) / len(row) for row in rows_of_boxes(drawings))
    steps = sorted(b - a for a, b in zip(centres or drawing_centres, (centres or drawing_centres)[1:]))
    pitch = steps[len(steps) // 2] if steps else max(1.0, bottom - top)
    for c in drawing_centres:
        if all(abs(c - k) > 0.5 * pitch for k in centres):
            centres.append(c)
    if not centres:
        return []                                                   # nothing to anchor a row on
    centres.sort()
    edges = [top] + [(a + b) / 2 for a, b in zip(centres, centres[1:])] + [bottom]
    return list(zip(edges[:-1], edges[1:]))


def grid_from_ocr_cells(layout: TableLayout, drawings: list[Box], region) -> list[list[RawCell]]:
    """Grid of a ruled table whose text is not in the PDF (paper 2 Table 1), read cell by cell.

    The columns are the rule's pieces; the rows come from the label column's text lines (and the drawings). A cell
    that holds a detected drawing is left without text and is linked to its drawing by box_id. Any other cell is read
    as a substituent (a bond and an atom label) if it looks like one, else as one line of text. Headings are read
    in three modes and the subscripts of "R1".."R4" are read from the heading's corner.
    """
    cols = layout.columns
    edges = [cols[0][0]] + [(cols[i][1] + cols[i + 1][0]) / 2 for i in range(len(cols) - 1)] + [cols[-1][1]]
    body = (cols[0][0], layout.header_bottom_y, cols[-1][1], layout.closing_y)
    drawings = [b for b in drawings if overlap_fraction(b, body) >= 0.5]
    header_boxes = [(c[0], layout.top_y, c[1], layout.header_bottom_y) for c in cols]
    headings = [region.heading(b) for b in header_boxes]
    digits = [region.subscript_digit(b) if ocr_tools.R_HEADING.fullmatch(h.strip()) else None
              for b, h in zip(header_boxes, headings)]
    grid = [[RawCell(h, b) for h, b in zip(ocr_tools.number_r_headings(headings, digits), header_boxes)]]
    labels = region.ink_rows(cols[0][0] + 1, cols[0][1] - 1, layout.header_bottom_y + 1, layout.closing_y - 1)
    for y0, y1 in row_bands(layout.header_bottom_y, layout.closing_y, labels, drawings):
        row = []
        for i, c in enumerate(cols):
            cell = (edges[i], y0, edges[i + 1], y1)
            if any(edges[i] <= (b[0] + b[2]) / 2 < edges[i + 1] and y0 <= (b[1] + b[3]) / 2 < y1 for b in drawings):
                text = ""                                           # a drawing: linked by box_id, not read
            else:
                inner = (c[0], y0, c[1], y1)
                token = region.substituent(inner)
                text = token if token is not None else region.text(inner)
            row.append(RawCell(text, cell))
        grid.append(row)
    labelled = sum(1 for row in grid[1:] if row[0].text.strip())
    if len(grid) < 3 or labelled < MIN_LABELLED * (len(grid) - 1):
        return []                                                   # not credible as a table: let the caller abstain
    return grid


def image_table_box(caption: Box, drawings: list[Box], words: list[dict], image_boxes) -> Box | None:
    """The embedded picture that holds a table's body (paper 4 Tables 1 and 5): below the caption, in its column, with
    several detected drawings inside and no text layer. The largest such picture."""
    best, best_area = None, 0.0
    for image in image_boxes:
        if not caption[3] - 5 <= image[1] <= caption[3] + IMAGE_MAX_BELOW_PT or x_overlap(image[0], image[2], caption[0], caption[2]) < 5:
            continue
        inside = [b for b in drawings if overlap_fraction(b, image) >= 0.5]
        text = [w for w in words if overlap_fraction((w["x0"], w["y0"], w["x1"], w["y1"]), image) >= 0.5]
        if len(inside) >= MIN_DRAWINGS and len(text) < MIN_TEXT_WORDS and area(image) > best_area:
            best, best_area = tuple(image), area(image)
    return best


def grid_from_ocr_words(words: list[dict], drawings: list[Box], region_box: Box) -> list[list[RawCell]] | None:
    """Grid of a table with no rules, from OCR words and the drawings detected in it (paper 4 Tables 1 and 5).

    Rows are anchored on the label words (the words left of every drawing that contain a digit: JB170, 42, CCT400028)
    and the drawings. Everything above the first label is the header. Words inside a drawing, and any word sitting in
    a drawing's columns below the header, are noise read from the structures and are dropped. Columns are the gaps of
    white space between what is left. Returns None if no rows can be found.
    """
    drawings = [b for b in drawings if overlap_fraction(b, region_box) >= 0.5]
    if len(drawings) < MIN_DRAWINGS:
        return None
    box_of = lambda w: (w["x0"], w["y0"], w["x1"], w["y1"])
    cx = lambda w: (w["x0"] + w["x1"]) / 2
    cy = lambda w: (w["y0"] + w["y1"]) / 2
    words = [w for w in words if not any(overlap_fraction(box_of(w), d) >= 0.5 for d in drawings)]
    left_of_drawings = min(b[0] for b in drawings)
    labels = [w for w in words if cx(w) < left_of_drawings and re.search(r"\d", w["text"])]
    if not labels:
        return None
    centres = sorted(sum((b[1] + b[3]) / 2 for b in row) / len(row) for row in rows_of_boxes(drawings))
    steps = sorted(b - a for a, b in zip(centres, centres[1:]))
    pitch = steps[len(steps) // 2] if steps else 20.0
    header_bottom = max(region_box[1], min(cy(w) for w in labels) - pitch / 2)
    header = [w for w in words if cy(w) < header_bottom]
    drawing_columns = merge_intervals([(b[0] - 2, b[2] + 2) for b in drawings], 0.0)
    body = [w for w in words if cy(w) >= header_bottom and not any(a <= cx(w) <= b for a, b in drawing_columns)]
    columns = merge_intervals([(w["x0"], w["x1"]) for w in body] + [(b[0], b[2]) for b in drawings], COLUMN_GAP_PT)

    def column_of(x: float) -> int:
        for i, (a, b) in enumerate(columns):
            if a - COLUMN_GAP_PT / 2 <= x <= b + COLUMN_GAP_PT / 2:
                return i
        return min(range(len(columns)), key=lambda i: min(abs(x - columns[i][0]), abs(x - columns[i][1])))

    headings: list[list[dict]] = [[] for _ in columns]
    for w in reading_order(header):
        headings[column_of(cx(w))].append(w)
    grid = [[RawCell(join_words(headings[i]), (a, region_box[1], b, header_bottom)) for i, (a, b) in enumerate(columns)]]
    label_bands = [(w["y0"], w["y1"]) for w in labels]
    for y0, y1 in row_bands(header_bottom, region_box[3], label_bands, drawings):
        if not any(y0 <= (b[1] + b[3]) / 2 < y1 for b in drawings):
            continue                                                # a row of a structure table holds a structure
        cells: list[list[dict]] = [[] for _ in columns]
        for w in body:
            if y0 <= cy(w) < y1:
                cells[column_of(cx(w))].append(w)
        grid.append([RawCell(join_words(reading_order(cells[i])), (a - 1, y0, b + 1, y1)) for i, (a, b) in enumerate(columns)])
    labelled = sum(1 for row in grid[1:] if row[0].text.strip())
    if len(grid) < 3 or labelled < MIN_LABELLED * (len(grid) - 1) or not any(c.text for c in grid[0]):
        return None                                                 # a table that is not credible is not returned
    return grid


def ocr_image_table(caption: Box, caption_text: str, drawings: list[Box], words: list[dict], image_boxes, render) -> RawTable | None:
    """Read a rule-less table that is an embedded picture; None if there is no such picture or OCR finds no rows."""
    region_box = image_table_box(caption, drawings, words, image_boxes)
    region = render(region_box) if region_box else None
    if region is None:
        return None
    inside = [b for b in drawings if overlap_fraction(b, region_box) >= 0.5]
    grid = grid_from_ocr_words(region.words(mask=inside), drawings, region_box)
    if grid is None or len(grid) < 2 or not any(c.text for row in grid[1:] for c in row):
        return None
    block = (caption[0], caption[1], max(caption[2], region_box[2]), region_box[3])
    return RawTable(bbox=region_box, grid=grid, caption=caption_text, block=block, text_source="ocr")


def table_from_caption(caption: dict, rules: list[dict], words: list[dict], exclude: list[Box],
                       next_caption_y: float | None, render=None, image_boxes=()) -> RawTable:
    box = (caption["x0"], caption["y0"], caption["x1"], caption["y1"])
    text = " ".join(caption["text"].split())
    layout, reason = locate_table(box, rules, next_caption_y)
    if layout is None:
        read = ocr_image_table(box, text, exclude, words, image_boxes, render) if render is not None else None
        return read or RawTable(bbox=box, grid=[], caption=text, block=box, reason=reason)
    grid, notes = extract_grid(layout, words, exclude)
    grid = split_two_up(grid)
    bbox = (layout.columns[0][0], layout.top_y, layout.columns[-1][1], layout.closing_y)
    block = (box[0], box[1], max(box[2], bbox[2]), layout.closing_y)
    reason, source = None, "pdf"
    if len(grid) < 2:
        header_has_text = any(c.text for c in grid[0])
        drawings = [b for b in exclude if overlap_fraction(b, bbox) >= 0.5 and (b[1] + b[3]) / 2 >= layout.header_bottom_y]
        # only a table whose rows hold structures is worth OCR: assembly needs nothing else, and OCR of a plain data table
        # (paper 1 Table 1) gave junk labels and a footnote as a row that the label check could not tell from real ones
        region = render((bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)) if render is not None and drawings else None
        read = grid_from_ocr_cells(layout, drawings, region) if region is not None else []
        if len(read) >= 2 and any(c.text for row in read[1:] for c in row):
            grid, notes, source = split_two_up(read), None, "ocr"      # the text was read from the rendered page
        elif len(drawings) >= MIN_DRAWINGS:
            grid = grid[:1] + grid_from_drawings(layout, drawings)
            reason = (f"no text layer in the table; rows built from {len(drawings)} detected drawings only "
                      f"(labels and values need OCR)")
        elif not header_has_text:
            reason = "no text layer in the table's area (its contents are an image, outlined text or drawings)"
        else:
            reason = "no body text between the header rule and the closing rule"
    return RawTable(bbox=bbox, grid=grid, caption=text, notes=notes, block=block, reason=reason, text_source=source)


def captioned_tables(page, page_no: int, blocks: list[dict], regions: list[dict], ocr=None) -> list[RawTable]:
    """One table per 'Table N.' caption on the page, built from the rules and words between caption and closing rule.

    Needs the molecule regions found so far on this page so atom labels of drawings are not read as cell text. With an
    `ocr` engine (pipeline/ocr.py), a table that has no text layer is read from a render of the page instead.
    """
    page_blocks = [b for b in blocks if b["page"] == page_no]
    captions = sorted((b for b in page_blocks if CAPTION_TABLE.match(b["text"])), key=lambda b: b["y0"])
    if not captions:
        return []
    rules = rule_groups(collect_rule_pieces(page))
    words = [{"x0": w[0], "y0": w[1], "x1": w[2], "y1": w[3], "text": w[4]} for w in page.get_text("words")]
    exclude = [(r["x0"], r["y0"], r["x1"], r["y1"]) for r in regions
               if r["page"] == page_no and r["gate"] in ("molecule", "uncertain")]
    all_captions = [b for b in page_blocks if CAPTION_ANY.match(b["text"])]
    render = (lambda region_box: ocr.render(page, region_box)) if ocr is not None else None
    image_boxes = [tuple(i["bbox"]) for i in page.get_image_info()] if ocr is not None and hasattr(page, "get_image_info") else []
    return [table_from_caption(c, rules, words, exclude, next_caption_below(c, all_captions), render, image_boxes)
            for c in captions]


# ---------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_regions(path: Path, regions: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=REGION_FIELDS)
        writer.writeheader()
        writer.writerows(regions)


def count_by(items: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item[key]] = counts.get(item[key], 0) + 1
    return counts


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for package in ("pymupdf", "ultralytics", "torch", "numpy", "pillow"):
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[package] = "not installed"
    return out


# ---------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------
def process_paper(pdf: Path, paper_id: str, out: Path, detector, settings: Settings, ocr=None) -> dict:
    """Render, detect, gate and find tables for one paper; write its files; return counts."""
    with pymupdf.open(pdf) as doc:
        if not doc.is_pdf or doc.needs_pass or len(doc) == 0:
            raise ValueError(f"paper {paper_id}: input must be a readable, nonempty, unencrypted PDF")
        page_count, block_count = render_document(doc, out, paper_id, settings.dpi)
        paper_dir = out / "papers" / paper_id
        pages = read_jsonl(paper_dir / "pages.jsonl")
        blocks = read_jsonl(paper_dir / "text.jsonl")
        regions: list[dict] = []
        tables: list[dict] = []
        for page in pages:
            page_no = page["page"]
            if detector is not None:
                with Image.open(out / page["image_path"]) as picture:
                    image = np.asarray(picture.convert("RGB"))
                for record, crop_px in make_regions(paper_id, page_no, page, detector(image), settings.conf,
                                                    settings.pad):
                    if crop_px is not None:
                        x0, y0, x1, y1 = crop_px
                        Image.fromarray(image[y0:y1, x0:x1]).save(out / record["crop_path"])
                    regions.append(record)
            if settings.table_strategy == "captions":
                raw_tables = captioned_tables(doc[page_no - 1], page_no, blocks, regions, ocr)
            else:
                raw_tables = raw_tables_from_page(doc[page_no - 1], settings.table_strategy,
                                                  settings.vertical_strategy, settings.horizontal_strategy)
            for index, raw in enumerate(raw_tables):
                tables.append(table_record(paper_id, page_no, index, raw, blocks, regions))
        write_regions(paper_dir / "regions.csv", regions)
        write_jsonl(paper_dir / "tables.jsonl", tables)
    return {"pages": page_count, "text_blocks": block_count, "regions": len(regions),
            "by_gate": count_by(regions, "gate"), "tables": len(tables), "tables_by_status": count_by(tables, "status")}


def run_frontend(papers: dict[str, Path], out: Path, settings: Settings, detector=None, dataset: str = "internal",
                 command: list[str] | None = None, ocr=None) -> dict:
    """Run the front end over `papers` ({paper_id: pdf}) into a NEW directory and write run.json.

    Failures are recorded in run.json and re-raised: an exception never becomes a successful empty run.
    """
    for paper_id in papers:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", paper_id):
            raise ValueError("paper_id must be a simple identifier, not a path")
    if not 0 <= settings.floor <= settings.conf <= 1:
        raise ValueError("need 0 <= floor <= conf <= 1")
    if not 72 <= settings.dpi <= 600:
        raise ValueError("dpi must be between 72 and 600")
    if settings.ocr not in ("off", "tesseract"):
        raise ValueError("ocr must be off or tesseract")
    if settings.ocr == "tesseract":
        if settings.table_strategy != "captions":
            raise ValueError("--ocr reads the tables found by --table-strategy captions")
        if ocr is None:
            if not ocr_tools.ocr_available():
                raise RuntimeError("--ocr tesseract needs the tesseract program and the pytesseract package: "
                                   "`brew install tesseract` and `uv add --optional ocr pytesseract`")
            ocr = ocr_tools.TesseractOcr()
    inputs = {pid: {"file": Path(pdf).name, "sha256": hashlib.sha256(Path(pdf).resolve(strict=True).read_bytes()).hexdigest()}
              for pid, pdf in papers.items()}
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)  # existing output directories are refused, as in smoke.py
    meta: dict = {
        "schema_version": "0.1", "task": "frontend", "dataset": dataset, "tool": "phase2-frontend",
        "paper_ids": list(papers), "inputs": inputs, "git_commit": git_revision(),
        "hardware": f"{platform.machine()} {platform.system()} {platform.release()}, {settings.device}",
        "versions": package_versions(),
        "settings": {"dpi": settings.dpi, "accept_conf": settings.conf, "detector_floor": settings.floor,
                     "pad_px": settings.pad, "device": settings.device, "table_strategy": settings.table_strategy,
                     "vertical_strategy": settings.vertical_strategy, "horizontal_strategy": settings.horizontal_strategy,
                     "skip_detection": settings.skip_detection, "ocr": settings.ocr, "min_side_px": MIN_SIDE_PX,
                     "max_aspect": MAX_ASPECT},
        "command": command or ["python", "-m", "pipeline.frontend"], "status": "running", "stages": {},
        "notes": "Front-end stage only: reading, linking, assembly and export are not run, so there is no predictions.csv.",
    }
    try:
        if settings.skip_detection:
            detector = None
        elif detector is None:
            detector = MolDetV2Detector(settings.floor, settings.device)
            meta["versions"]["moldetv2_weights"] = "/".join(MolDetV2Detector.WEIGHTS)
        if settings.ocr == "tesseract":
            meta["versions"]["tesseract"] = ocr_tools.tesseract_version()
        per_paper = {}
        for paper_id, pdf in papers.items():
            per_paper[paper_id] = process_paper(Path(pdf), paper_id, out, detector, settings, ocr)
            stats = per_paper[paper_id]
            print(f"paper {paper_id}: {stats['pages']} pages, {stats['regions']} regions {stats['by_gate']}, "
                  f"{stats['tables']} tables {stats['tables_by_status']}", flush=True)
        regions = sum(s["regions"] for s in per_paper.values())
        tables = sum(s["tables"] for s in per_paper.values())
        meta["stages"]["render_text"] = {"status": "complete", "pages": sum(s["pages"] for s in per_paper.values()),
                                         "text_blocks": sum(s["text_blocks"] for s in per_paper.values())}
        stage = {"status": "stub" if settings.skip_detection else "complete", "regions": regions, "tables": tables}
        if settings.skip_detection:
            stage["reason"] = "detection skipped (--skip-detection): tables only, so cells carry no box_id"
        meta["stages"]["detect_gate_tables"] = stage
        meta["papers"] = per_paper
        meta["status"] = "frontend_complete"
    except Exception as error:
        meta["status"] = "error"
        meta["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        meta["runtime_s"] = round(time.perf_counter() - started, 3)
        (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------------------------------------
# Checking a run (use before sending files to the team)
# ---------------------------------------------------------------------------------------------------------
def _is_box(value, nullable: bool = False) -> bool:
    if value is None:
        return nullable
    return isinstance(value, list) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value)


def validate_run(run_dir: Path) -> list[str]:
    """Return a list of problems with a front-end run; an empty list means the files agree with the contract.

    Checks the fields INTERFACES.md requires, unique IDs, and that every reference (cell box_id, scaffold_box_id,
    evidence_block_ids) resolves within the same paper.
    """
    run_dir = Path(run_dir)
    problems: list[str] = []
    if not (run_dir / "run.json").is_file():
        problems.append("run.json is missing")
    papers_dir = run_dir / "papers"
    if not papers_dir.is_dir():
        return problems + ["papers/ is missing"]
    seen_boxes: set[str] = set()
    for paper_dir in sorted(p for p in papers_dir.iterdir() if p.is_dir()):
        pid = paper_dir.name
        missing = [n for n in ("pages.jsonl", "text.jsonl", "regions.csv", "tables.jsonl") if not (paper_dir / n).is_file()]
        if missing:
            problems.append(f"{pid}: missing {', '.join(missing)}")
            continue
        blocks = {b["block_id"]: b for b in read_jsonl(paper_dir / "text.jsonl")}
        with (paper_dir / "regions.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            lacking = [c for c in REGION_COLUMNS if c not in (reader.fieldnames or [])]
            region_rows = list(reader)
        if lacking:
            problems.append(f"{pid}: regions.csv lacks columns {', '.join(lacking)}")
        box_ids: set[str] = set()
        for row in region_rows:
            box_id = row.get("box_id", "")
            if box_id in seen_boxes:
                problems.append(f"{pid}: duplicate box_id {box_id}")
            seen_boxes.add(box_id)
            box_ids.add(box_id)
            if row.get("gate") not in VALID_GATES:
                problems.append(f"{pid}: {box_id} has gate {row.get('gate')!r}")
            if row.get("crop_path") and not (run_dir / row["crop_path"]).is_file():
                problems.append(f"{pid}: {box_id} crop file {row['crop_path']} is missing")
        table_ids: set[str] = set()
        for table in read_jsonl(paper_dir / "tables.jsonl"):
            tid = table.get("table_id", "?")
            absent = [k for k in TABLE_KEYS if k not in table]
            if absent:
                problems.append(f"{pid}: table {tid} lacks {', '.join(absent)}")
                continue
            if tid in table_ids:
                problems.append(f"{pid}: duplicate table_id {tid}")
            table_ids.add(tid)
            if table["paper_id"] != pid:
                problems.append(f"{pid}: table {tid} names paper {table['paper_id']}")
            if table["status"] not in VALID_STATUS:
                problems.append(f"{pid}: table {tid} has status {table['status']!r}")
            if not _is_box(table["bbox"]):
                problems.append(f"{pid}: table {tid} bbox is not four numbers")
            if table["scaffold_box_id"] is not None and table["scaffold_box_id"] not in box_ids:
                problems.append(f"{pid}: table {tid} scaffold_box_id {table['scaffold_box_id']} is not a region")
            column_ids = set()
            for column in table["columns"]:
                absent = [k for k in COLUMN_KEYS if k not in column]
                if absent:
                    problems.append(f"{pid}: table {tid} column lacks {', '.join(absent)}")
                else:
                    column_ids.add(column["column_id"])
            for row in table["rows"]:
                absent = [k for k in ROW_KEYS if k not in row]
                if absent:
                    problems.append(f"{pid}: table {tid} row lacks {', '.join(absent)}")
                    continue
                for cell in row["cells"]:
                    absent = [k for k in CELL_KEYS if k not in cell]
                    if absent:
                        problems.append(f"{pid}: table {tid} cell lacks {', '.join(absent)}")
                        continue
                    where = f"{pid}: table {tid} {cell['cell_id']}"
                    if cell["column_id"] not in column_ids:
                        problems.append(f"{where} names unknown column {cell['column_id']}")
                    if cell["box_id"] is not None and cell["box_id"] not in box_ids:
                        problems.append(f"{where} box_id {cell['box_id']} is not a region")
                    if not _is_box(cell["bbox"], nullable=True):
                        problems.append(f"{where} bbox is not four numbers or null")
                    for block_id in cell["evidence_block_ids"]:
                        if block_id not in blocks:
                            problems.append(f"{where} evidence block {block_id} does not exist")
                        elif blocks[block_id]["page"] != table["page"]:
                            problems.append(f"{where} evidence block {block_id} is on another page")
    return problems


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="new run directory, e.g. data/pipeline_runs/frontend-all")
    parser.add_argument("--check", type=Path, metavar="RUN_DIR", help="validate an existing run and exit")
    parser.add_argument("--pdf", type=Path, help="one PDF (needs --paper-id); default is the six internal papers")
    parser.add_argument("--paper-id", help="paper_id for --pdf")
    parser.add_argument("--pdf-dir", type=Path, default=REPO / "data" / "internal", help="folder holding <paper_id>.pdf")
    parser.add_argument("--papers", nargs="+", default=PAPERS, help="paper IDs inside --pdf-dir (default: all six)")
    parser.add_argument("--dpi", type=int, default=Settings.dpi)
    parser.add_argument("--conf", type=float, default=Settings.conf, help="accept threshold for gate=molecule")
    parser.add_argument("--floor", type=float, help="detector floor; boxes below --conf but above this become uncertain "
                                                    "(default: same as --conf, so no uncertain boxes)")
    parser.add_argument("--pad", type=int, default=Settings.pad, help="pixels around each box for the crop")
    parser.add_argument("--device", default=Settings.device)
    parser.add_argument("--table-strategy", choices=["lines", "lines_strict", "text", "captions"],
                        default=Settings.table_strategy,
                        help="captions: one table per 'Table N.' caption, from the drawn rules and words (journal tables)")
    parser.add_argument("--vertical-strategy", choices=["lines", "lines_strict", "text"],
                        help="column detection; with --horizontal-strategy it replaces --table-strategy")
    parser.add_argument("--horizontal-strategy", choices=["lines", "lines_strict", "text"], help="row detection")
    parser.add_argument("--skip-detection", action="store_true", help="tables only (no MolDetV2, no weights needed)")
    parser.add_argument("--ocr", choices=["off", "tesseract"], default=Settings.ocr,
                        help="tesseract: read tables that have no text layer (outlined text, embedded pictures) by OCR; "
                             "needs --table-strategy captions, the tesseract program and pytesseract")
    args = parser.parse_args(argv)

    if args.check:
        problems = validate_run(args.check)
        print("\n".join(problems) if problems else f"{args.check}: no problems found")
        return 1 if problems else 0
    if args.out is None:
        parser.error("--out is required (or use --check RUN_DIR)")
    if args.pdf:
        if not args.paper_id:
            parser.error("--pdf needs --paper-id")
        papers, dataset = {args.paper_id: args.pdf}, "custom"
    else:
        papers, dataset = {pid: args.pdf_dir / f"{pid}.pdf" for pid in args.papers}, "internal"
        missing = [str(p) for p in papers.values() if not p.is_file()]
        if missing:
            parser.error("PDF not found: " + ", ".join(missing) + " (see data/README.md for the internal papers)")
    settings = Settings(dpi=args.dpi, conf=args.conf, floor=args.floor, pad=args.pad, device=args.device,
                        table_strategy=args.table_strategy, vertical_strategy=args.vertical_strategy,
                        horizontal_strategy=args.horizontal_strategy, skip_detection=args.skip_detection, ocr=args.ocr)
    run_frontend(papers, args.out, settings, dataset=dataset, command=["python", "-m", "pipeline.frontend", *sys.argv[1:]])
    problems = validate_run(args.out)
    if problems:
        print("PROBLEMS:\n" + "\n".join(problems))
        return 1
    print(f"Wrote {args.out}; the files agree with INTERFACES.md (checked references and required fields).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
