"""Render the three reader crops from the original 2474 x 3508 Timp-p01 scan."""

import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from homr.number_recognition import StaffLines, crop_at, crop_below_at, down_crop_lines

# Zero-based staff and measure, then rest x, top line and bottom line in page pixels.
# These landmarks belong to the scan, before homr straightens each staff image.
RESTS = (
    (0, 0, 548, 715.5, 784.0),
    (0, 2, 903, 715.5, 784.5),  # fermata with no printed count
    (2, 0, 413, 1194.0, 1260.0),
    (5, 0, 489, 1855.0, 1923.5),
    (7, 4, 1901, 2331.0, 2400.0),
)


def render(page: Path, output: Path) -> None:
    gray = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (3508, 2474):
        raise ValueError("Expected the original 2474 x 3508 Timp-p01 scan")
    output.mkdir(parents=True, exist_ok=True)
    for staff, measure, x, top, bottom in RESTS:
        lines = StaffLines(top, (bottom - top) / 4)
        crops = (
            ("centre", crop_at(gray, x, lines)),
            ("down", crop_at(gray, x, down_crop_lines(lines))),
            ("below", crop_below_at(gray, x, lines)),
        )
        height, width = crops[0][1].shape
        zoom, margin = 3, 8
        column = width * zoom + margin
        sheet = Image.new("L", (3 * column + margin, height * zoom + 50), 255)
        draw = ImageDraw.Draw(sheet)
        draw.text((margin, 5), f"{page.stem}   staff {staff}   measure {measure}", fill=0)
        for i, (label, crop) in enumerate(crops):
            left = margin + i * column
            draw.text((left, 24), label, fill=0)
            enlarged = Image.fromarray(crop).resize(
                (width * zoom, height * zoom), Image.Resampling.NEAREST
            )
            sheet.paste(enlarged, (left, 42))
        sheet.save(output / f"{page.stem}-s{staff}-m{measure}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.page, args.output)
