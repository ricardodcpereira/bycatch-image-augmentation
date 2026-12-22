"""
Background augmentation via OpenAI API (models: gpt-5-mini and gpt-image-1.5).

Usage:
    python run_background_augmentation.py <image_path> <json_path>

    <json_path>: COCO segmentation JSON containing annotations for the image.

Output:
    A ZIP file containing 5 augmented images, saved next to the input file
    with suffix '_background_aug.zip'.
"""

import argparse
import base64
import io
import os
import random
import sys
import tempfile
import zipfile

from PIL import Image
from openai import OpenAI

from composite_image import process_image

PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompts", "prompt_background_with_bbox.md")
DEFAULT_JSON = os.path.join(os.path.dirname(__file__), "segmentation_masks.json")
MODEL = "gpt-5-mini"
IMAGE_MODEL = "gpt-image-1.5"
IMAGE_QUALITY = "low"
NUM_IMAGES = 5
MAX_SIDE = 1024


VESSEL_COLORS = [
    "black",
    "dark navy blue",
    "haze grey",
    "light grey",
    "white",
    "dark forest green",
    "dark teal",
    "cobalt blue",
    "rust red",
    "signal orange",
    "sandy beige",
    "canary yellow",
    "chocolate brown",
    "dull olive green",
    "corroded orange brown",
]


def load_prompt() -> str:
    with open(PROMPT_FILE, "r") as f:
        template = f.read()
    return template.replace("{{RANDOM_COLOR}}", random.choice(VESSEL_COLORS))


def encode_image(image_path: str) -> tuple[str, str]:
    """Resize to MAX_SIDE on the longest side, then return (base64_data, mime_type)."""
    img = Image.open(image_path)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    fmt = "JPEG" if image_path.lower().endswith((".jpg", ".jpeg")) else "PNG"
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode(), mime


def run(image_path: str, json_path: str) -> str:
    prompt = load_prompt()
    image_b64, mime = encode_image(image_path)

    client = OpenAI(timeout=600.0, max_retries=0)
    images = []

    for i in range(NUM_IMAGES):
        try:
            response = client.responses.create(
                model=MODEL,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:{mime};base64,{image_b64}",
                            },
                            {
                                "type": "input_text",
                                "text": prompt,
                            },
                        ],
                    }
                ],
                tools=[{"type": "image_generation", "model": IMAGE_MODEL, "quality": IMAGE_QUALITY}],
            )
        except BaseException as exc:
            raise RuntimeError(f"API call failed on image {i + 1}: {type(exc).__name__}: {exc}") from exc

        img_bytes = None
        for item in response.output:
            if item.type == "image_generation_call":
                img_bytes = base64.b64decode(item.result)
                break

        if img_bytes is None:
            print(f"Warning: no image returned for call {i + 1}, skipping.", file=sys.stderr)
            continue

        with tempfile.TemporaryDirectory() as tmp:
            gen_path   = os.path.join(tmp, "generated.png")
            comp_path  = os.path.join(tmp, "composite.png")
            final_path = os.path.join(tmp, "final.png")

            with open(gen_path, "wb") as f:
                f.write(img_bytes)

            process_image(
                real_img_path=image_path,
                gen_img_path=gen_path,
                json_path=json_path,
                composite_path=comp_path,
                output_path=final_path,
            )

            with open(final_path, "rb") as f:
                images.append(f.read())

        print(f"  Generated {len(images)}/{NUM_IMAGES} background images...", file=sys.stderr)

    if not images:
        print("Error: no images were returned by the model.", file=sys.stderr)
        sys.exit(1)

    stem = os.path.splitext(image_path)[0]
    output_path = f"{stem}_background_aug.zip"
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, img_bytes in enumerate(images):
            zf.writestr(f"background_{i + 1:02d}.png", img_bytes)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 5 background-augmented versions of an EMS image."
    )
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument(
        "json_path",
        nargs="?",
        default=DEFAULT_JSON,
        help="COCO segmentation JSON containing annotations for the image (default: segmentation_masks.json).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isfile(args.image_path):
        print(f"Error: image not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(args.json_path):
        print(f"Error: JSON not found: {args.json_path}", file=sys.stderr)
        sys.exit(1)

    output_path = run(args.image_path, args.json_path)
    print(f"Saved: {output_path}")
