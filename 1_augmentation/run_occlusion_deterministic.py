"""
Deterministic occlusion augmentation using PIL (no API call).

Implements the exact procedure described in prompt_occlusion_with_bbox.md:
  - Generates 10 copies of the input image.
  - Each copy has one solid black rectangle inserted inside the bounding box.
  - Rectangle area = 15% of the bounding box area (square).
  - Rectangle centers are sampled via stratified 3x3 grid coverage across the
    bounding box, ensuring left/center/right and top/middle/bottom regions are
    all represented. The 10th sample is drawn uniformly at random.
  - No pixels outside the rectangle are modified.

Usage:
    python run_occlusion_deterministic.py <image_path> <bbox_file>

    <bbox_file>: YOLO .txt file with one line: class_id x_center y_center width height

Output:
    A ZIP file containing 10 augmented images, saved next to the input file
    with suffix '_occlusion_det.zip'.
"""

import argparse
import io
import math
import os
import random
import sys
import zipfile

from PIL import Image, ImageDraw

NUM_IMAGES = 10
OCCLUSION_AREA_RATIO = 0.15
MAX_SIDE = 1024


def apply_occlusion(image_path: str, bbox: list[float]) -> str:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    iw, ih = img.size

    _, x_center, y_center, bw, bh = bbox

    # Convert normalized YOLO bbox to pixel coordinates.
    bx1 = int((x_center - bw / 2) * iw)
    by1 = int((y_center - bh / 2) * ih)
    bx2 = int((x_center + bw / 2) * iw)
    by2 = int((y_center + bh / 2) * ih)

    bbox_w = bx2 - bx1
    bbox_h = by2 - by1

    # Square rectangle with area = 15% of bbox area.
    rect_side = int(math.sqrt(OCCLUSION_AREA_RATIO * bbox_w * bbox_h))
    half = rect_side // 2

    # Valid center range ensuring rectangle stays fully within bbox.
    cx_min = bx1 + half
    cx_max = bx2 - half
    cy_min = by1 + half
    cy_max = by2 - half

    if cx_min > cx_max or cy_min > cy_max:
        print(
            "Warning: bounding box too small to fit occlusion rectangle.",
            file=sys.stderr,
        )

    # Stratified 3x3 grid: 9 cells cover all spatial regions, plus 1 random.
    cell_w = (cx_max - cx_min) / 3
    cell_h = (cy_max - cy_min) / 3

    centers = []
    for row in range(3):
        for col in range(3):
            cx = int(random.uniform(cx_min + col * cell_w, cx_min + (col + 1) * cell_w))
            cy = int(random.uniform(cy_min + row * cell_h, cy_min + (row + 1) * cell_h))
            centers.append((cx, cy))

    # 10th sample: purely uniform across the full bbox.
    cx = int(random.uniform(cx_min, cx_max))
    cy = int(random.uniform(cy_min, cy_max))
    centers.append((cx, cy))

    random.shuffle(centers)

    stem = os.path.splitext(image_path)[0]
    output_path = f"{stem}_occlusion_det.zip"

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, (cx, cy) in enumerate(centers[:NUM_IMAGES]):
            copy = img.copy()
            draw = ImageDraw.Draw(copy)
            draw.rectangle(
                [cx - half, cy - half, cx + half, cy + half],
                fill="black",
            )
            buf = io.BytesIO()
            copy.save(buf, format="PNG")
            zf.writestr(f"occlusion_{i + 1:02d}.png", buf.getvalue())

    return output_path


def read_bbox(bbox_file: str) -> list[float]:
    """Read the first bounding box from a YOLO annotation file."""
    with open(bbox_file, "r") as f:
        line = f.readline().strip()
    if not line:
        print(f"Error: bbox file is empty: {bbox_file}", file=sys.stderr)
        sys.exit(1)
    return [float(v) for v in line.split()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 10 occlusion-augmented images deterministically using PIL."
    )
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument(
        "bbox_file",
        help="YOLO .txt annotation file: class_id x_center y_center width height.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isfile(args.image_path):
        print(f"Error: image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(args.bbox_file):
        print(f"Error: bbox file not found: {args.bbox_file}", file=sys.stderr)
        sys.exit(1)

    bbox = read_bbox(args.bbox_file)
    output_path = apply_occlusion(args.image_path, bbox)
    print(f"Saved: {output_path}")
