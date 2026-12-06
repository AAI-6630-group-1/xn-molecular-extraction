"""Tests for pipeline/placeholders.py on drawn images (no reader needed).

AI disclosure: Claude Code wrote these tests at Will's request, for his review.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.placeholders import bond_ends, find_frames, split_crop, split_paper


def template(shadow=True, right_bond=True):
    """A white image with a framed box (and shadow), a bond into its left edge and one out of its right."""
    image = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(image)
    if shadow:
        draw.rectangle((212, 82, 412, 142), fill=(170, 170, 170))
    draw.rectangle((200, 70, 400, 130), fill="white", outline="black", width=2)
    draw.text((260, 90), "LINKER", fill="black")
    draw.line((120, 40, 199, 75), fill="black", width=2)        # bond to the left edge
    if right_bond:
        draw.line((413, 138, 500, 170), fill="black", width=2)  # bond from past the shadow
    draw.ellipse((60, 20, 120, 60), outline="black", width=2)    # stand-ins for the two halves
    draw.ellipse((500, 150, 560, 190), outline="black", width=2)
    return image


def test_finds_one_frame_and_two_bond_ends():
    gray = np.asarray(template().convert("L"))
    frames = find_frames(gray)
    assert len(frames) == 1 and abs(frames[0][0] - 200) <= 2 and abs(frames[0][2] - 400) <= 2
    assert sorted(side for side, _, _ in bond_ends(gray, (200, 70, 413, 143))) == ["left", "right"]


def test_split_gives_two_sides_with_the_box_removed():
    parts = split_crop(template())
    assert parts is not None and len(parts) == 2
    left, right = (np.asarray(p.convert("L")) for p in parts)
    assert left.shape[1] + right.shape[1] == 600
    # the frame's long edges are gone: no row has a 150-px ink run any more
    assert all((row < 128).sum() < 150 for half in (left, right) for row in half)


def test_no_split_when_one_side_has_no_bond():
    assert split_crop(template(right_bond=False)) is None


def test_no_split_without_a_frame():
    image = Image.new("RGB", (300, 120), "white")
    ImageDraw.Draw(image).regular_polygon((150, 60, 40), 6, outline="black", width=2)  # a ring
    assert split_crop(image) is None


def test_split_paper_adds_part_regions(tmp_path):
    paper = tmp_path / "papers" / "4"
    (paper / "crops").mkdir(parents=True)
    template().save(paper / "crops" / "4-p4-0.png")
    columns = "paper_id,page,box_id,x0,y0,x1,y1,crop_path,role,gate,confidence,reason,crop_x0,crop_y0,crop_x1,crop_y1"
    row = "4,4,4-p4-0,10,10,610,210,papers/4/crops/4-p4-0.png,unknown,molecule,0.9,,0,0,600,200"
    (paper / "regions.csv").write_text(columns + "\n" + row + "\n")
    assert split_paper(tmp_path, paper) == 1
    assert split_paper(tmp_path, paper) == 1  # rerunning replaces the parts, not adds more
    regions = list(csv.DictReader((paper / "regions.csv").open()))
    assert [r["box_id"] for r in regions] == ["4-p4-0", "4-p4-0-part1", "4-p4-0-part2"]
    assert {r["parent_box_id"] for r in regions[1:]} == {"4-p4-0"}
    assert all((tmp_path / r["crop_path"]).is_file() for r in regions)
    assert float(regions[1]["x1"]) == float(regions[2]["x0"])
