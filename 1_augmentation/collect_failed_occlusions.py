"""
Reads augmentation_results.csv from the output folder and copies all images
whose occlusion_ok field is False from the images folder to images_failed/.

Usage:
    python collect_failed_occlusions.py
"""

import csv
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "output", "augmentation_results.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
FAILED_DIR = os.path.join(BASE_DIR, "images_failed")


def main():
    if not os.path.isfile(CSV_PATH):
        print(f"Error: CSV not found at {CSV_PATH}", file=sys.stderr)
        sys.exit(1)

    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        failed = [row["image"] for row in reader if row["occlusion_ok"].strip().lower() == "false"]

    if not failed:
        print("No failed occlusions found.")
        return

    os.makedirs(FAILED_DIR, exist_ok=True)

    for image_file in failed:
        src = os.path.join(IMAGES_DIR, image_file)
        dst = os.path.join(FAILED_DIR, image_file)
        if not os.path.isfile(src):
            print(f"  WARNING: image not found: {src}", file=sys.stderr)
            continue
        shutil.copy2(src, dst)
        print(f"  Copied: {image_file}")

    print(f"\nDone. {len(failed)} image(s) copied to: {FAILED_DIR}")


if __name__ == "__main__":
    main()
