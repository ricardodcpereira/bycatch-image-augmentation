"""
Occlusion augmentation via OpenAI API (model: gpt-5-mini) using the code interpreter.

The model receives the image and bbox, runs Python in a sandbox to apply the
occlusions, and returns the edited images as files. We download those files and
package them into a ZIP.

Usage:
    python run_occlusion_augmentation.py <image_path> <bbox_file>

    <bbox_file>: YOLO .txt file with one line: class_id x_center y_center width height

Output:
    A ZIP file containing the augmented images, saved next to the input file
    with suffix '_occlusion_aug.zip'.
"""

import argparse
import base64
import io
import os
import sys
import zipfile

from PIL import Image
from openai import OpenAI

PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompts", "prompt_occlusion_with_bbox.md")
MODEL = "gpt-5-mini"
MAX_SIDE = 1024


def load_prompt(bbox_str: str) -> str:
    with open(PROMPT_FILE, "r") as f:
        template = f.read()
    return template.replace("[VALUES]", bbox_str)


def encode_image(image_path: str) -> tuple[str, str]:
    """Resize to MAX_SIDE on the longest side, then return (base64_data, mime_type)."""
    img = Image.open(image_path)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    fmt = "JPEG" if image_path.lower().endswith((".jpg", ".jpeg")) else "PNG"
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode(), mime


def run(image_path: str, bbox: list[float]) -> str:
    bbox_str = " ".join(str(v) for v in bbox)
    prompt = load_prompt(bbox_str)
    image_b64, mime = encode_image(image_path)

    client = OpenAI(timeout=600.0, max_retries=0)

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
                            # "detail": "low",
                        },
                        {
                            "type": "input_text",
                            "text": prompt,
                        },
                    ],
                }
            ],
            tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
        )
    except BaseException as exc:
        raise RuntimeError(f"API call failed: {type(exc).__name__}: {exc}") from exc

    if not response.output:
        print("Error: response contains no output items.", file=sys.stderr)
        sys.exit(1)

    # Locate the container ID and list its files.
    container_id = None
    for item in response.output:
        if item.type == "code_interpreter_call":
            container_id = item.container_id
            break

    if container_id is None:
        print("Error: no code_interpreter_call found in response.", file=sys.stderr)
        sys.exit(1)

    citations = [
        (container_id, cf.id, cf.path.split("/")[-1])
        for cf in client.containers.files.list(container_id).data
    ]

    if not citations:
        print("Error: no files found in container.", file=sys.stderr)
        sys.exit(1)

    zip_files = []
    image_files = []
    for container_id, file_id, filename in citations:
        content = client.containers.files.content.retrieve(file_id, container_id=container_id).read()
        if filename.endswith(".zip"):
            zip_files.append(content)
        else:
            image_files.append((content, filename))

    stem = os.path.splitext(image_path)[0]
    output_path = f"{stem}_occlusion_aug.zip"

    if zip_files:
        # Model produced a ZIP directly — save it as-is.
        with open(output_path, "wb") as f:
            f.write(zip_files[0])
    elif image_files:
        # Package individual images into a ZIP ourselves.
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for i, (img_bytes, _) in enumerate(image_files):
                zf.writestr(f"occlusion_{i + 1:02d}.png", img_bytes)
    else:
        print("Error: no downloadable files found in response.", file=sys.stderr)
        sys.exit(1)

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
        description="Generate occlusion-augmented versions of an EMS image via code interpreter."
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
    output_path = run(args.image_path, bbox)
    print(f"Saved: {output_path}")
