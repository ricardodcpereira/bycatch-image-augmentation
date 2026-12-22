You are given:
- One EMS-image containing a marine animal on a fishing vessel deck
- YOLO bounding box (normalized 0-1):

    class_id x_center y_center width height = [VALUES]

# Task

Generate a background-only version of this image: **remove the animal entirely and fill its region with a continuation of the surrounding background.** The animal must not appear anywhere in the output.

The rest of the image (outside the bounding box) must also be replaced with a new background that is the same surface type but a clearly different color or tone.

# Background Requirements

**Color:** The new background must have a noticeably different dominant color from the original - use the color {{RANDOM_COLOR}}.

**Texture and surface:** Keep the same surface type as the original (e.g., metal grating stays metal grating). Do not introduce an unrelated environment.

**Camera style:** The output must look like EMS/CCTV surveillance footage:
- Overhead, wide-angle perspective with visible lens distortion — not eye-level or hand-held
- Flat, diffuse, cool or neutral lighting — no golden-hour warmth, no dramatic shadows
- Muted color palette, matching the resolution and noise grain of the original

# Output Constraints
- Return exactly one image.
- Keep original dimensions, resolution, and aspect ratio.
- No explanations.
