"""
Standard augmentation using PIL (no API call).

Applies 10 common image augmentation operations, one per output image:

  1.  Horizontal flip
  2.  Vertical flip
  3.  Brightness increase  (+50 %)
  4.  Brightness decrease  (-50 %)
  5.  Contrast increase    (+80 %)
  6.  Contrast decrease    (-50 %)
  7.  Rotation             (+15 °, expand=False)
  8.  Rotation             (-15 °, expand=False)
  9.  Gaussian blur        (radius = 2)
  10. Sharpening           (PIL ImageFilter.SHARPEN applied twice)

No pixels outside the image are modified beyond what each operation requires.

Usage:
    python run_standard_augmentation.py <image_path>

Output:
    A ZIP file containing 10 augmented images, saved next to the input file
    with suffix '_standard_aug.zip'.
"""

import argparse
import io
import os
import sys
import zipfile

from PIL import Image, ImageEnhance, ImageFilter

MAX_SIDE = 1024
NUM_IMAGES = 10

# Each entry: (filename_stem, callable that takes an Image and returns an Image)
AUGMENTATIONS = [
    ("hflip",           lambda img: img.transpose(Image.FLIP_LEFT_RIGHT)),
    ("vflip",           lambda img: img.transpose(Image.FLIP_TOP_BOTTOM)),
    ("brightness_up",   lambda img: ImageEnhance.Brightness(img).enhance(1.5)),
    ("brightness_down", lambda img: ImageEnhance.Brightness(img).enhance(0.5)),
    ("contrast_up",     lambda img: ImageEnhance.Contrast(img).enhance(1.8)),
    ("contrast_down",   lambda img: ImageEnhance.Contrast(img).enhance(0.5)),
    ("rotate_cw",       lambda img: img.rotate(-15, resample=Image.BICUBIC, expand=False)),
    ("rotate_ccw",      lambda img: img.rotate(+15, resample=Image.BICUBIC, expand=False)),
    ("blur",            lambda img: img.filter(ImageFilter.GaussianBlur(radius=2))),
    ("sharpen",         lambda img: img.filter(ImageFilter.SHARPEN).filter(ImageFilter.SHARPEN)),
]

assert len(AUGMENTATIONS) == NUM_IMAGES


def apply_augmentations(image_path: str) -> str:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)

    stem = os.path.splitext(image_path)[0]
    output_path = f"{stem}_standard_aug.zip"

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, (name, fn) in enumerate(AUGMENTATIONS):
            augmented = fn(img.copy())
            buf = io.BytesIO()
            augmented.save(buf, format="PNG")
            zf.writestr(f"{i + 1:02d}_{name}.png", buf.getvalue())

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 10 standard-augmented images using PIL."
    )
    parser.add_argument("image_path", help="Path to the input image.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isfile(args.image_path):
        print(f"Error: image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    output_path = apply_augmentations(args.image_path)
    print(f"Saved: {output_path}")
