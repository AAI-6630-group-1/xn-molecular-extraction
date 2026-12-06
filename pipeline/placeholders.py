"""Split a drawing at a framed text placeholder (a `LINKER` box) so each side can be read.

Some papers draw a series as one template with a box standing in for the part
that varies, then draw that part row by row in a table (paper 4 Table 1: a
thalidomide, a `LINKER` box, then the Aurora A ligand; the table draws each
linker). Readers can't read the template whole: MolGlyph returns an invalid
SMILES for paper 4's. Read on its own, each side reads correctly once the box
is replaced by an `R` where each bond met it.

For every accepted region with a crop, this stage looks for a framed box (two
long horizontal lines joined by two vertical ones, with a shadow allowed).
When a horizontal box has exactly one bond on each side, it:

1. whites out the box and its shadow,
2. writes `R` at the point where each bond touched the box,
3. cuts the crop at the box's centre, and
4. adds each side as a new region (`<box_id>-part1`, `-part2`) with
   `role=scaffold`, `gate=molecule` and `parent_box_id=<box_id>`.

The parent region is left as it is. Assembly (pipeline/assembly.py) joins a
table's drawn linker between the two parts. Run it after the front end and
before reading:

    python -m pipeline.placeholders data/pipeline_runs/<run_id>

AI disclosure: Claude Code wrote this file at Will's request, for his review,
after testing on paper 4 that MolGlyph reads each relabelled side correctly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline.stage_io import paper_dirs, read_csv, update_stage, write_csv

DARK = 128          # a pixel darker than this is ink (the box shadow is lighter)
INK_OR_SHADOW = 235  # lighter than this counts as white paper
MIN_LINE_PX = 60    # a box edge is at least this long ...
MIN_LINE_FRACTION = 0.12  # ... and at least this share of the crop width
MAX_SHADOW_PX = 25  # how far a drop shadow may extend the box
PART_SUFFIXES = ("-part1", "-part2")


def _runs(row: np.ndarray, min_length: int) -> list[tuple[int, int]]:
    """Dark runs in one pixel row, as (start, end) with end exclusive, at least `min_length` long."""
    padded = np.concatenate(([False], row, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(start, end) for start, end in zip(edges[::2], edges[1::2]) if end - start >= min_length]


def find_frames(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Axis-aligned rectangles drawn in ink, as (x0, y0, x1, y1) pixel boxes.

    A frame is two long horizontal lines with the same ends, 15 px to half the
    crop height apart, whose ends are joined by vertical lines, with ink
    inside (its text). Rings and bonds don't make such shapes; a frame as wide
    as the crop is a page border, not a placeholder, so it is skipped.
    """
    height, width = gray.shape
    dark = gray < DARK
    min_length = max(MIN_LINE_PX, int(MIN_LINE_FRACTION * width))
    lines = [(y, start, end) for y in range(height) for start, end in _runs(dark[y], min_length)]
    frames = []
    for top, x0, x1 in lines:
        for bottom, bx0, bx1 in lines:
            if not (15 <= bottom - top <= height // 2 and abs(bx0 - x0) <= 4 and abs(bx1 - x1) <= 4):
                continue
            left, right = min(x0, bx0), max(x1, bx1) - 1
            if right - left > 0.8 * width:
                continue
            sides = dark[top:bottom + 1, [left, right]].mean(axis=0)
            inside = dark[top + 3:bottom - 2, left + 3:right - 2]
            if sides.min() >= 0.8 and inside.size and inside.any():
                frames.append((left, top, right, bottom))
    return _merge(frames)


def _merge(frames: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Collapse the near-duplicate boxes that 2-px-thick lines produce into one."""
    merged: list[tuple[int, int, int, int]] = []
    for frame in sorted(frames):
        for i, kept in enumerate(merged):
            if all(abs(a - b) <= 4 for a, b in zip(frame, kept)):
                merged[i] = tuple(min(a, b) if k < 2 else max(a, b) for k, (a, b) in enumerate(zip(kept, frame)))
                break
        else:
            merged.append(frame)
    return merged


def _with_shadow(gray: np.ndarray, frame: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Grow the frame over a drop shadow: each side moves out while the line beyond it is mostly not white."""
    x0, y0, x1, y1 = frame
    height, width = gray.shape
    grey = gray < INK_OR_SHADOW
    for _ in range(MAX_SHADOW_PX):
        moved = False
        if x1 + 1 < width and grey[y0:y1 + 1, x1 + 1].mean() >= 0.5:
            x1, moved = x1 + 1, True
        if y1 + 1 < height and grey[y1 + 1, x0:x1 + 1].mean() >= 0.5:
            y1, moved = y1 + 1, True
        if x0 > 0 and grey[y0:y1 + 1, x0 - 1].mean() >= 0.5:
            x0, moved = x0 - 1, True
        if y0 > 0 and grey[y0 - 1, x0:x1 + 1].mean() >= 0.5:
            y0, moved = y0 - 1, True
        if not moved:
            break
    return x0, y0, x1, y1


def _clusters(positions: np.ndarray, gap: int = 6) -> list[int]:
    """Centres of groups of pixel positions that are less than `gap` apart."""
    if positions.size == 0:
        return []
    groups = np.split(positions, np.flatnonzero(np.diff(positions) >= gap) + 1)
    return [int(group.mean()) for group in groups]


def bond_ends(gray: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[str, int, int]]:
    """Where bonds touch the box from outside, as (side, x, y): ink in the 3-px band around it."""
    x0, y0, x1, y1 = box
    height, width = gray.shape
    dark = gray < DARK
    ends = []
    if x0 >= 3:
        ends += [("left", x0, y) for y in _clusters(y0 + np.flatnonzero(dark[y0:y1 + 1, x0 - 3:x0].any(axis=1)))]
    if x1 + 3 < width:
        ends += [("right", x1, y) for y in _clusters(y0 + np.flatnonzero(dark[y0:y1 + 1, x1 + 1:x1 + 4].any(axis=1)))]
    if y0 >= 3:
        ends += [("top", x, y0) for x in _clusters(x0 + np.flatnonzero(dark[y0 - 3:y0, x0:x1 + 1].any(axis=0)))]
    if y1 + 3 < height:
        ends += [("bottom", x, y1) for x in _clusters(x0 + np.flatnonzero(dark[y1 + 1:y1 + 4, x0:x1 + 1].any(axis=0)))]
    return ends


def split_crop(image: Image.Image) -> list[Image.Image] | None:
    """The two sides of a drawing split at its placeholder box, each with an `R` at its bond, or None.

    Only the clear case is split: one horizontal box, one bond end in each
    half of it. A bond end is labelled at the box edge it touched, with the
    `R` drawn inside the whited-out box so it sits where the bond stops.
    """
    gray = np.asarray(image.convert("L"))
    frames = [f for f in find_frames(gray) if f[2] - f[0] > f[3] - f[1]]
    if len(frames) != 1:
        return None
    box = _with_shadow(gray, frames[0])
    ends = bond_ends(gray, box)
    centre = (box[0] + box[2]) // 2
    if sorted(x < centre for _, x, _ in ends) != [False, True]:
        return None
    relabelled = image.convert("RGB")
    draw = ImageDraw.Draw(relabelled)
    draw.rectangle(box, fill="white")
    font = ImageFont.load_default(size=max(12, int(0.5 * (frames[0][3] - frames[0][1]))))
    anchors = {"left": "lm", "right": "rm", "top": "mt", "bottom": "mb"}
    for side, x, y in ends:
        draw.text((x, y), "R", fill="black", font=font, anchor=anchors[side])
    return [relabelled.crop((0, 0, centre, image.height)),
            relabelled.crop((centre, 0, image.width, image.height))]


def _part_region(parent: dict, suffix: str, crop_path: str, x_range: tuple[float, float]) -> dict:
    """A regions.csv row for one side: the parent's row with its own ID, crop and horizontal extent."""
    part = {**parent, "box_id": parent["box_id"] + suffix, "crop_path": crop_path, "role": "scaffold",
            "gate": "molecule", "parent_box_id": parent["box_id"],
            "reason": f"side of {parent['box_id']} split at a framed placeholder"}
    for prefix in ("", "crop_"):
        if parent.get(prefix + "x0") not in (None, ""):
            part[prefix + "x0"], part[prefix + "x1"] = (f"{v:.2f}" for v in x_range)
    return part


def split_paper(run_dir: Path, paper_dir: Path) -> int:
    """Add part regions (and their crops) for every placeholder drawing in one paper; returns how many split."""
    regions = read_csv(paper_dir / "regions.csv")
    if not regions:
        return 0
    columns = list(regions[0].keys())
    if "parent_box_id" not in columns:
        columns.append("parent_box_id")
    regions = [r for r in regions if not r.get("parent_box_id")]  # rerunning replaces earlier parts
    added, split = [], 0
    for region in regions:
        if region["gate"] != "molecule" or not region["crop_path"]:
            continue
        image = Image.open(run_dir / region["crop_path"])
        parts = split_crop(image)
        if parts is None:
            continue
        split += 1
        # The crop spans crop_x0..crop_x1 in PDF points; the cut sits at the same fraction of it.
        x0 = float(region.get("crop_x0") or region["x0"])
        x1 = float(region.get("crop_x1") or region["x1"])
        cut = x0 + (x1 - x0) * parts[0].width / image.width
        for part, suffix, x_range in zip(parts, PART_SUFFIXES, ((x0, cut), (cut, x1))):
            crop_path = str(Path(region["crop_path"]).with_name(region["box_id"] + suffix + ".png"))
            part.save(run_dir / crop_path)
            added.append(_part_region(region, suffix, crop_path, x_range))
    write_csv(paper_dir / "regions.csv", columns, regions + added)
    return split


def split_run(run_dir: Path) -> dict:
    """Run the stage on every paper of a front-end run and record it in run.json."""
    counts = {paper_dir.name: split_paper(run_dir, paper_dir) for paper_dir in paper_dirs(run_dir)}
    info = {"status": "complete", "drawings_split": counts}
    update_stage(run_dir, "placeholders", info)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, help="a front-end run folder under data/pipeline_runs/")
    args = parser.parse_args()
    print(split_run(args.run_dir))


if __name__ == "__main__":
    main()
