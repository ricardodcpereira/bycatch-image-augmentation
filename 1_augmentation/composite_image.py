#!/usr/bin/env python3
"""
Composite real animal pixels onto a generated background,
then apply realism enhancement (degradation layer).

Usage:
    python composite_image.py \
        --real      path/to/real_image.png \
        --generated path/to/generated_image.png \
        --json      path/to/instances_default.json \
        --composite path/to/composite_output.png \
        --output    path/to/final_output.png
"""

import argparse
import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


# ── Image I/O ──────────────────────────────────────────────────────────────────

def read_image(path: str) -> np.ndarray:
    """Read PNG/JPEG and return float32 RGB array in [0, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        raise ValueError(f"Unsupported image format: {ext}")
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def write_image(arr: np.ndarray, path: str) -> None:
    """Write float32 RGB array to PNG/JPEG."""
    arr = np.clip(arr, 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    ext = os.path.splitext(path)[1].lower()
    if ext == ".png":
        img.save(path, format="PNG")
    elif ext in (".jpg", ".jpeg"):
        img.save(path, format="JPEG", quality=100)
    else:
        raise ValueError("Output must be PNG, JPG, or JPEG.")


def resize_to_match(path: str, width: int, height: int) -> np.ndarray:
    """Read image and resize to (width, height), return float32 RGB array."""
    img = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


# ── Mask builders ──────────────────────────────────────────────────────────────

def polygon_to_mask(segmentation: list, height: int, width: int) -> np.ndarray:
    """Convert COCO polygon segmentation list to boolean mask."""
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    for poly in segmentation:
        coords = [float(v) for v in poly]
        if len(coords) < 6 or len(coords) % 2 != 0:
            continue
        xy = list(zip(coords[0::2], coords[1::2]))
        draw.polygon(xy, fill=1)
    return np.array(mask_img, dtype=bool)


def rle_to_mask(counts: list, height: int, width: int) -> np.ndarray:
    """Convert uncompressed COCO RLE counts to boolean mask (column-major)."""
    counts = [int(c) for c in counts]
    total = height * width
    flat = np.zeros(total, dtype=bool)
    pos = 0
    for i, run in enumerate(counts):
        if i % 2 == 1 and run > 0:  # odd indices are foreground runs
            end = min(pos + run, total)
            flat[pos:end] = True
        pos += run
        if pos >= total:
            break
    return flat.reshape((height, width), order="F")  # COCO RLE is column-major


def annotation_to_mask(ann: dict, height: int, width: int) -> np.ndarray:
    """Detect segmentation type in one annotation and return a boolean mask."""
    seg = ann.get("segmentation")
    if seg is None:
        return np.zeros((height, width), dtype=bool)

    if isinstance(seg, list):
        return polygon_to_mask(seg, height, width)

    if isinstance(seg, dict) and "counts" in seg:
        counts = seg["counts"]
        if isinstance(counts, str):
            raise ValueError(
                "Compressed COCO RLE string detected. "
                "Only polygon or uncompressed RLE is supported."
            )
        size = seg.get("size", [height, width])
        h_rle, w_rle = int(size[0]), int(size[1])
        mask = rle_to_mask(counts, h_rle, w_rle)
        if mask.shape != (height, width):
            raise ValueError(
                f"RLE mask shape {mask.shape} does not match "
                f"image dimensions ({height}, {width})."
            )
        return mask

    raise ValueError("Unsupported segmentation format in annotation.")


# ── JSON / annotation helpers ──────────────────────────────────────────────────

def extract_mask_for_image(
    json_data: dict,
    target_filename: str,
    height: int,
    width: int,
) -> np.ndarray:
    """Build the combined foreground mask for one image from all its annotations."""
    images = json_data.get("images", [])
    annotations = json_data.get("annotations", [])
    if not images:
        raise ValueError("JSON has no 'images' section.")
    if not annotations:
        raise ValueError("JSON has no 'annotations' section.")

    target_basename = os.path.basename(target_filename)
    matched_img = next(
        (img for img in images if os.path.basename(img.get("file_name", "")) == target_basename),
        None,
    )
    if matched_img is None:
        raise ValueError(f"Could not find '{target_basename}' in JSON 'images'.")

    target_id = matched_img["id"]

    if "width" in matched_img and "height" in matched_img:
        if matched_img["width"] != width or matched_img["height"] != height:
            raise ValueError(
                f"Size mismatch: JSON says {matched_img['width']}x{matched_img['height']} "
                f"but real image is {width}x{height}."
            )

    anns = [a for a in annotations if a.get("image_id") == target_id]
    if not anns:
        raise ValueError(f"No annotations found for image_id = {target_id}.")

    print(f"  Matched image : {matched_img['file_name']}")
    print(f"  image_id      : {target_id}")
    print(f"  Annotations   : {len(anns)}")

    final_mask = np.zeros((height, width), dtype=bool)
    for i, ann in enumerate(anns):
        print(f"  Processing annotation {i + 1} / {len(anns)}")
        final_mask |= annotation_to_mask(ann, height, width)

    if not final_mask.any():
        raise ValueError("Mask is empty after processing all annotations.")

    return final_mask


# ── Step 1: Composite ──────────────────────────────────────────────────────────

def composite_step(
    real_img_path: str,
    gen_img_path: str,
    json_path: str,
    out_path: str,
) -> None:
    """Composite real animal pixels onto a generated background."""
    for p, label in [
        (real_img_path, "Real image"),
        (gen_img_path, "Generated image"),
        (json_path, "JSON file"),
    ]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} not found: {p}")

    real_img = read_image(real_img_path)
    h, w = real_img.shape[:2]

    print(f"  Real image : {os.path.basename(real_img_path)}  ({w} x {h})")

    gen_img = resize_to_match(gen_img_path, w, h)

    with open(json_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    mask = extract_mask_for_image(json_data, real_img_path, h, w)

    output = gen_img.copy()
    output[mask] = real_img[mask]

    write_image(output, out_path)
    print(f"  Saved composite : {out_path}")


# ── Step 2: Degradation / realism enhancement ──────────────────────────────────

def _blend(base: Image.Image, overlay: Image.Image, alpha: float) -> Image.Image:
    """Blend overlay onto base: result = base*(1-alpha) + overlay*alpha."""
    return Image.blend(base, overlay, alpha=alpha)


def degradation_step(real_img_path: str, comp_path: str, final_path: str) -> None:
    """Apply realism enhancement (blur, noise, brightness, JPEG compression)."""
    for p, label in [(real_img_path, "Original image"), (comp_path, "Composite image")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} not found: {p}")

    real_img = Image.open(real_img_path).convert("RGB")
    comp_img = Image.open(comp_path).convert("RGB")

    if comp_img.size != real_img.size:
        real_img = real_img.resize(comp_img.size, Image.LANCZOS)

    # Step 1: Subtle blend toward original appearance (2%)
    matched = _blend(comp_img, real_img, alpha=0.02)

    # Step 2: Reduce sharpness — Gaussian blur sigma ~0.7
    base_soft = matched.filter(ImageFilter.GaussianBlur(radius=0.7))

    # Step 3: Generate Gaussian noise layer (add noise to image, then blur)
    arr = np.array(base_soft, dtype=np.float32)
    noise = np.random.normal(0, 8, arr.shape).astype(np.float32)
    noise_layer = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    noise_layer = noise_layer.filter(ImageFilter.GaussianBlur(radius=1.2))

    # Step 4: Blend noise layer into softened image (5%)
    smooth_noisy = _blend(base_soft, noise_layer, alpha=0.05)

    # Step 5: Final smoothing pass — sigma ~0.3
    smooth_noisy = smooth_noisy.filter(ImageFilter.GaussianBlur(radius=0.3))

    # Slight brightness boost (+3%)
    smooth_noisy = ImageEnhance.Brightness(smooth_noisy).enhance(1.03)

    # Step 6: JPEG recompression at quality 75 to simulate camera/CCTV artefacts
    buf = io.BytesIO()
    smooth_noisy.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    final_img = Image.open(buf).convert("RGB")

    final_img.save(final_path, format="PNG")
    print(f"  Saved final image : {final_path}")


# ── Public API ─────────────────────────────────────────────────────────────────

def process_image(
    real_img_path: str,
    gen_img_path: str,
    json_path: str,
    composite_path: str,
    output_path: str,
) -> None:
    """
    Full pipeline: composite then degrade.

    Args:
        real_img_path:   Path to the original/real image.
        gen_img_path:    Path to the generated background image.
        json_path:       Path to the COCO segmentation JSON.
        composite_path:  Path to save the intermediate composite image.
        output_path:     Path to save the final realism-enhanced image.
    """
    print("=== Step 1: Composite ===")
    composite_step(
        real_img_path=real_img_path,
        gen_img_path=gen_img_path,
        json_path=json_path,
        out_path=composite_path,
    )

    print("\n=== Step 2: Degradation / Realism Enhancement ===")
    degradation_step(
        real_img_path=real_img_path,
        comp_path=composite_path,
        final_path=output_path,
    )

    print("\nDone.")


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Composite real animal pixels onto a generated background, "
            "then apply realism enhancement."
        )
    )
    parser.add_argument("--real",      required=True, help="Path to the original/real image")
    parser.add_argument("--generated", required=True, help="Path to the generated background image")
    parser.add_argument("--json",      required=True, help="Path to the COCO segmentation JSON")
    parser.add_argument("--composite", required=True, help="Path to save the intermediate composite image")
    parser.add_argument("--output",    required=True, help="Path to save the final enhanced image")
    args = parser.parse_args()

    process_image(
        real_img_path=args.real,
        gen_img_path=args.generated,
        json_path=args.json,
        composite_path=args.composite,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
