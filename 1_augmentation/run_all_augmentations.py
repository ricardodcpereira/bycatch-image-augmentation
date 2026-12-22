"""
Batch augmentation runner.

Iterates over all images in the 'images/' folder and runs the enabled
augmentation scripts for each image. Background augmentation uses
segmentation_masks.json (shared across all images). Occlusion augmentation
additionally requires a per-image YOLO bbox file in 'yolo-bboxes/'.

Output structure:
    output<N>/
        <image_stem>/
            <image_stem>_background_aug.zip
            <image_stem>_occlusion_aug.zip
            <image_stem>_occlusion_det.zip
            <image_stem>_standard_aug.zip

Usage:
    python run_all_augmentations.py [--runs N] [--start-run K]

    --runs N       Number of times to run the full pipeline (default: 1)
    --start-run K  Starting run index (default: 1); useful to resume a batch
"""

import argparse
import csv
import importlib.util
import os
import shutil
import sys
import tempfile
import time
import zipfile

RUN_BACKGROUND_AUGMENTATION = False
RUN_OCCLUSION_AUGMENTATION = False
RUN_OCCLUSION_DETERMINISTIC = False
RUN_STANDARD_AUGMENTATION = True

MAX_RETRIES = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
BBOXES_DIR = os.path.join(BASE_DIR, "yolo-bboxes")


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_once(bg_mod, occ_mod, occ_det_mod, std_mod, image_files: list[str], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    csv_rows: list[dict] = []
    total = len(image_files)

    for idx, image_file in enumerate(image_files, start=1):
        stem = os.path.splitext(image_file)[0]
        image_path = os.path.join(IMAGES_DIR, image_file)
        bbox_path = os.path.join(BBOXES_DIR, f"{stem}.txt")

        print(f"[{idx}/{total}] {image_file}")

        needs_bbox = RUN_OCCLUSION_AUGMENTATION or RUN_OCCLUSION_DETERMINISTIC
        if needs_bbox and not os.path.isfile(bbox_path):
            print(f"  WARNING: no bbox file found at {bbox_path}, skipping.")
            csv_rows.append({"image": image_file, "background_ok": False, "background_time_s": None, "occlusion_ok": False, "occlusion_time_s": None, "occlusion_det_ok": False, "occlusion_det_time_s": None, "standard_ok": False, "standard_time_s": None})
            continue

        image_output_dir = os.path.join(output_dir, stem)
        os.makedirs(image_output_dir, exist_ok=True)

        bg_ok = False
        occ_ok = False
        occ_det_ok = False
        std_ok = False
        bg_time = None
        occ_time = None
        occ_det_time = None
        std_time = None

        # Run scripts inside a temp directory so their output files land
        # in a controlled location before being moved to image_output_dir.
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_image = os.path.join(tmp_dir, image_file)
            shutil.copy2(image_path, tmp_image)

            bbox = occ_mod.read_bbox(bbox_path) if needs_bbox else None

            # --- Background augmentation ---
            if RUN_BACKGROUND_AUGMENTATION:
                dest = os.path.join(image_output_dir, f"{stem}_background_aug.zip")
                if os.path.isfile(dest):
                    bg_ok = zipfile.is_zipfile(dest)
                    print(f"  background -> skipped (already exists)")
                else:
                    for attempt in range(1, MAX_RETRIES + 1):
                        try:
                            t0 = time.time()
                            bg_out = bg_mod.run(tmp_image, bg_mod.DEFAULT_JSON)
                            bg_time = round(time.time() - t0, 2)
                            shutil.move(bg_out, dest)
                            bg_ok = zipfile.is_zipfile(dest)
                            print(f"  background -> {os.path.relpath(dest, BASE_DIR)}")
                            break
                        except BaseException as exc:
                            bg_time = round(time.time() - t0, 2)
                            print(f"  ERROR (background) attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}", file=sys.stderr)

            # --- Occlusion augmentation (API) ---
            if RUN_OCCLUSION_AUGMENTATION:
                dest = os.path.join(image_output_dir, f"{stem}_occlusion_aug.zip")
                if os.path.isfile(dest):
                    occ_ok = zipfile.is_zipfile(dest)
                    print(f"  occlusion      -> skipped (already exists)")
                else:
                    for attempt in range(1, MAX_RETRIES + 1):
                        try:
                            t0 = time.time()
                            occ_out = occ_mod.run(tmp_image, bbox)
                            occ_time = round(time.time() - t0, 2)
                            shutil.move(occ_out, dest)
                            occ_ok = zipfile.is_zipfile(dest)
                            print(f"  occlusion      -> {os.path.relpath(dest, BASE_DIR)}")
                            break
                        except BaseException as exc:
                            occ_time = round(time.time() - t0, 2)
                            print(f"  ERROR (occlusion) attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}", file=sys.stderr)

            # --- Occlusion augmentation (deterministic) ---
            if RUN_OCCLUSION_DETERMINISTIC:
                dest = os.path.join(image_output_dir, f"{stem}_occlusion_det.zip")
                if os.path.isfile(dest):
                    occ_det_ok = zipfile.is_zipfile(dest)
                    print(f"  occlusion (det) -> skipped (already exists)")
                else:
                    for attempt in range(1, MAX_RETRIES + 1):
                        try:
                            t0 = time.time()
                            occ_det_out = occ_det_mod.apply_occlusion(tmp_image, bbox)
                            occ_det_time = round(time.time() - t0, 2)
                            shutil.move(occ_det_out, dest)
                            occ_det_ok = zipfile.is_zipfile(dest)
                            print(f"  occlusion (det) -> {os.path.relpath(dest, BASE_DIR)}")
                            break
                        except BaseException as exc:
                            occ_det_time = round(time.time() - t0, 2)
                            print(f"  ERROR (occlusion det) attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}", file=sys.stderr)

            # --- Standard augmentation ---
            if RUN_STANDARD_AUGMENTATION:
                dest = os.path.join(image_output_dir, f"{stem}_standard_aug.zip")
                if os.path.isfile(dest):
                    std_ok = zipfile.is_zipfile(dest)
                    print(f"  standard        -> skipped (already exists)")
                else:
                    for attempt in range(1, MAX_RETRIES + 1):
                        try:
                            t0 = time.time()
                            std_out = std_mod.apply_augmentations(tmp_image)
                            std_time = round(time.time() - t0, 2)
                            shutil.move(std_out, dest)
                            std_ok = zipfile.is_zipfile(dest)
                            print(f"  standard        -> {os.path.relpath(dest, BASE_DIR)}")
                            break
                        except BaseException as exc:
                            std_time = round(time.time() - t0, 2)
                            print(f"  ERROR (standard) attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}", file=sys.stderr)

        csv_rows.append({
            "image": image_file,
            "background_ok": bg_ok,
            "background_time_s": bg_time,
            "occlusion_ok": occ_ok,
            "occlusion_time_s": occ_time,
            "occlusion_det_ok": occ_det_ok,
            "occlusion_det_time_s": occ_det_time,
            "standard_ok": std_ok,
            "standard_time_s": std_time,
        })

    csv_path = os.path.join(output_dir, "augmentation_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "background_ok", "background_time_s", "occlusion_ok", "occlusion_time_s", "occlusion_det_ok", "occlusion_det_time_s", "standard_ok", "standard_time_s"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"  CSV report: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Batch augmentation runner.")
    parser.add_argument("--runs", type=int, default=1, help="Number of times to run the full pipeline (default: 1)")
    parser.add_argument("--start-run", type=int, default=1, dest="start_run", help="Starting run index (default: 1)")
    args = parser.parse_args()

    bg_mod = load_module(
        "run_background_augmentation",
        os.path.join(BASE_DIR, "run_background_augmentation.py"),
    )
    occ_mod = load_module(
        "run_occlusion_augmentation",
        os.path.join(BASE_DIR, "run_occlusion_augmentation.py"),
    )
    occ_det_mod = load_module(
        "run_occlusion_deterministic",
        os.path.join(BASE_DIR, "run_occlusion_deterministic.py"),
    )
    std_mod = load_module(
        "run_standard_augmentation",
        os.path.join(BASE_DIR, "run_standard_augmentation.py"),
    )

    image_files = sorted(
        f for f in os.listdir(IMAGES_DIR)
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    )

    if not image_files:
        print(f"No images found in {IMAGES_DIR}", file=sys.stderr)
        sys.exit(1)

    end_run = args.start_run + args.runs - 1
    for run_idx in range(args.start_run, end_run + 1):
        output_dir = os.path.join(BASE_DIR, f"output{run_idx}")
        print(f"\n=== Run {run_idx}/{end_run} -> {os.path.relpath(output_dir, BASE_DIR)} ===")
        run_once(bg_mod, occ_mod, occ_det_mod, std_mod, image_files, output_dir)

    print(f"\nDone. Completed runs {args.start_run}-{end_run}.")


if __name__ == "__main__":
    main()
