####################################################################
# Occlusion placement analysis: MLLM-placed (_occlusion_aug) vs
# random-placed (_occlusion_det) occlusions (Methods, Section 2.9;
# Results, Table 8 and Figure 5).
#
# Question: within the ~10 augmented copies of the SAME source image,
# does the MLLM place the black occlusion in nearly the same position
# on the animal, while random placement spreads it across the box?
#
# Method: in every augmented image, the occluder is located
# automatically (image downscaled to 200 px on the longest side,
# near-black pixels with grayscale intensity < 8/255, connected
# components with imager, components < 15 px or touching the image
# border discarded, largest remaining component kept). Its centre is
# expressed relative to the animal's bounding box (0,0 = top-left,
# 1,1 = bottom-right). For each source image, the within-image spread
# is sqrt(var(rx) + var(ry)) across its copies (at least 3 detected
# copies). Spreads are compared between methods with a paired
# two-sided Wilcoxon signed-rank test.
#
# Only the 164 source images that belong to the image dataset (listed
# in splits.json) are analysed.
#
# Output: ../data/occlusion_spread_by_photo.csv, read by
# Occlusion_spread_table.R and ../make_figures/figure_5_occlusion_spread.R
#
# Run from 4_analysis/occlusion_placement/. R with imager and dplyr.
####################################################################

# ---- 0. Packages -------------------------------------------------
# install.packages(c("imager", "dplyr"))
library(imager)
library(dplyr)

# ---- 1. Inputs -----------------------------------------------------
# (a) OCCLUSIONS_DIR: one folder per source image, each with two
#     subfolders:
#       <image>_occlusion_aug  -> MLLM-placed occlusions    (~10 images)
#       <image>_occlusion_det  -> random-placed occlusions (~10 images)
OCCLUSIONS_DIR <- "path/to/OCCLUSIONS"  # augmented images (not included in this repository)

# (b) LABELS_DIR: one YOLO bounding box label (.txt) per source image
#     (class x_center y_center width height, as fractions of the
#     image size), giving the position of the animal.
LABELS_DIR <- "path/to/yolo-bboxes"

# (c) SPLITS_PATH: the cross-validation splits; its image names define
#     which source images belong to the dataset.
SPLITS_PATH <- "path/to/splits.json"

OUTPUT_CSV <- "../data/occlusion_spread_by_photo.csv"

stopifnot(dir.exists(OCCLUSIONS_DIR), dir.exists(LABELS_DIR), file.exists(SPLITS_PATH))

# Image names in splits.json (read with a regular expression, base R)
splits_txt <- paste(readLines(SPLITS_PATH, warn = FALSE), collapse = "")
dataset_images <- unique(gsub('"', "", regmatches(
  splits_txt, gregexpr('"[^"]+\\.(png|jpg|jpeg)"', splits_txt, ignore.case = TRUE))[[1]]))
dataset_stems <- sub("\\.[^.]+$", "", dataset_images)

# ---- 2. Helper: find the synthetic black box in one image ---------
# Resizes for speed, thresholds near-black pixels, finds connected
# blobs, discards ones touching the image border (those are usually
# the natural black corners/vignette of the original image, not the
# synthetic box), and keeps the largest remaining blob.
find_box <- function(path, min_size = 15, max_dim = 200) {
  img <- tryCatch(load.image(path), error = function(e) NULL)
  if (is.null(img)) return(NULL)

  d <- dim(img)                       # width, height, depth, channels
  scale <- max_dim / max(d[1], d[2])
  new_w <- max(1, round(d[1] * scale))
  new_h <- max(1, round(d[2] * scale))
  img_small <- resize(img, new_w, new_h)
  gray <- grayscale(img_small)

  bw <- gray < (8/255)
  lab <- label(bw)
  df <- as.data.frame(lab)
  df <- df[df$value > 0, ]
  if (nrow(df) == 0) return(NULL)

  blobs <- df %>%
    group_by(value) %>%
    summarise(n = n(), x0 = min(x), x1 = max(x), y0 = min(y), y1 = max(y), .groups = "drop") %>%
    filter(n >= min_size) %>%
    filter(!(x0 == 1 | y0 == 1 | x1 == new_w | y1 == new_h))   # drop border-touching blobs

  if (nrow(blobs) == 0) return(NULL)
  best <- blobs %>% arrange(desc(n)) %>% slice(1)

  c(x0 = (best$x0 - 1) / new_w, y0 = (best$y0 - 1) / new_h,
    x1 = (best$x1 - 1) / new_w, y1 = (best$y1 - 1) / new_h)
}

# ---- 3. Helper: load the animal's bounding box for a image ---------
load_bbox <- function(folder) {
  p <- file.path(LABELS_DIR, paste0(folder, ".txt"))
  if (!file.exists(p)) return(NULL)
  line <- as.numeric(strsplit(trimws(readLines(p, n = 1)), "\\s+")[[1]])
  # line = class, x_center, y_center, width, height
  xc <- line[2]; yc <- line[3]; w <- line[4]; h <- line[5]
  c(x0 = xc - w/2, y0 = yc - h/2, x1 = xc + w/2, y1 = yc + h/2)
}

# CET is split across several species sub-codes in the filenames
cet_codes <- c("DBO", "DLP", "MEP", "MIW", "ODN")
get_class <- function(folder) {
  parts <- strsplit(folder, "_")[[1]]
  species <- parts[3]
  if (species %in% cet_codes) "CET" else species
}

# ---- 4. Scan every folder, every variant, both methods -------------
folders <- list.dirs(OCCLUSIONS_DIR, recursive = FALSE, full.names = FALSE)
folders <- folders[folders %in% dataset_stems]   # dataset images only
cat(sprintf("Source images in the dataset: %d\n", length(folders)))
img_ext <- "\\.(png|jpg|jpeg)$"

rows <- list()
for (i in seq_along(folders)) {
  folder <- folders[i]
  bbox <- load_bbox(folder)
  if (is.null(bbox)) next
  bw <- bbox["x1"] - bbox["x0"]; bh <- bbox["y1"] - bbox["y0"]
  if (bw <= 0 || bh <= 0) next
  cls <- get_class(folder)

  for (method in c("aug", "det")) {
    suffix <- if (method == "aug") "_occlusion_aug" else "_occlusion_det"
    d <- file.path(OCCLUSIONS_DIR, folder, paste0(folder, suffix))
    if (!dir.exists(d)) next
    files <- list.files(d, pattern = img_ext, ignore.case = TRUE, full.names = TRUE)

    for (f in files) {
      box <- find_box(f)
      if (is.null(box)) next
      cx <- (box["x0"] + box["x1"]) / 2
      cy <- (box["y0"] + box["y1"]) / 2
      rx <- (cx - bbox["x0"]) / bw
      ry <- (cy - bbox["y0"]) / bh
      rows[[length(rows) + 1]] <- data.frame(
        folder = folder, class = cls,
        method = if (method == "aug") "llm_placed" else "random_placed",
        file = basename(f), rx = as.numeric(rx), ry = as.numeric(ry)
      )
    }
  }
  if (i %% 20 == 0) cat(sprintf("processed %d / %d folders\n", i, length(folders)))
}

positions <- bind_rows(rows)
cat(sprintf("\nOccluders detected: %d (MLLM-placed = %d, random-placed = %d)\n",
            nrow(positions), sum(positions$method == "llm_placed"),
            sum(positions$method == "random_placed")))

# save raw results so you don't have to re-run the scan
saveRDS(positions, "occlusion_box_positions.rds")

# ---- 5. Within-image spread: how much does position move across ---
# ---- the ~10 variants of the SAME image, for each method? ---------
spread_by_photo <- positions %>%
  group_by(folder, class, method) %>%
  filter(n() >= 3) %>%                       # need at least 3 variants to measure spread
  summarise(spread = sqrt(var(rx) + var(ry)), n = n(), .groups = "drop")

cat("\n=== Mean within-image spread (lower = more consistently placed) ===\n")
spread_by_photo %>%
  group_by(method) %>%
  summarise(mean_spread = mean(spread), median_spread = median(spread), n_photos = n()) %>%
  print()

cat("\n=== Same thing, broken down by class ===\n")
spread_by_photo %>%
  group_by(class, method) %>%
  summarise(mean_spread = mean(spread), n_photos = n(), .groups = "drop") %>%
  arrange(class, method) %>%
  print(n = 20)

write.csv(spread_by_photo, OUTPUT_CSV, row.names = FALSE)
cat("\nSaved:", OUTPUT_CSV, "\n")

# ---- 6. Paired statistical test -----------------------------------
# MLLM-placed vs random-placed spread on the SAME images
paired <- merge(
  spread_by_photo[spread_by_photo$method == "llm_placed", c("folder", "spread")],
  spread_by_photo[spread_by_photo$method == "random_placed", c("folder", "spread")],
  by = "folder", suffixes = c("_llm", "_random"))

cat(sprintf("\nPaired images (both methods present): n = %d\n", nrow(paired)))
cat(sprintf("MLLM-placed more tightly clustered than random-placed in %.1f%% of images\n",
            100 * mean(paired$spread_llm < paired$spread_random)))

wt <- wilcox.test(paired$spread_llm, paired$spread_random, paired = TRUE)
cat(sprintf("Wilcoxon signed-rank test p-value: %.6f\n", wt$p.value))
