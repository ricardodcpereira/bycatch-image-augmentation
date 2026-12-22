You are given:
- One EMS-image that includes a marine animal 
- YOLO bounding box (normalized 0-1): 

	class_id x_center y_center width height = [VALUES]


# Objective

Create occlusion augmentation for ML training. Occlusions must be placed on regions of the animal that are visually ambiguous or shared with other species, while preserving the key distinguishing characteristics that uniquely identify this species.

# Procedure

1. Convert YOLO box to pixel coordinates.
2. Identify the species in the image and reason about:
   - Which body regions are distinctive and must remain visible (e.g. unique fin shape, coloration pattern, body outline).
   - Which body regions are visually ambiguous or common across species and are therefore good occlusion targets (e.g. generic body surface, non-distinctive areas).
3. Generate 10 augmented copies of the same image.
4. For each copy:
	- Insert one solid black rectangle
	- Area = 15% of bounding box area
	- Place the rectangle over an ambiguous or non-distinctive region of the animal, prioritizing variety across the 10 images
	- Rectangle fully contained within bounding box

# Hard Constraints
- Edit existing image only (no generation).
- Do not alter any pixels outside the rectangle.
- No crop, resize, recolor, lighting change, filters, blur, gradients, or transparency.
- No redraw or modification of animal anatomy.
- Rectangle must never exceed bounding box limits.
- Do not occlude the key distinguishing features of the species.

# Output

Return all 10 augmented images in one ZIP file.
