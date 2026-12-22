# Image augmentation for under-represented bycatch species in fisheries electronic monitoring

Code and prompts for the study
*"Evaluating image augmentation strategies for under-represented bycatch species in fisheries electronic monitoring"*
(manuscript in preparation for *Ecological Informatics*).

The study compares eight augmentation strategies for classifying five under-represented classes
(CET, cetaceans; FAL, silky shark; LMA, longfin mako; PLS, pelagic stingray; SBL, bluntnose sixgill shark)
within an eleven-class electronic monitoring (EM) image dataset from pelagic longliners.
Two classifiers are used: a convolutional neural network (CNN; ConvNeXt-Tiny) and a vision transformer
(ViT; Swin-V2-Tiny), both evaluated with 5-fold stratified cross-validation.

## Repository structure

```
1_augmentation/                     Generation of the augmented images
    prompts/                        Prompts sent to the OpenAI API
2_classification/                   Training and evaluation (image-level split, main results)
3_classification_split_by_animal/   Training and evaluation with folds split by handling event (Table S7)
4_analysis/
    statistics/                     Statistical tests and confidence intervals
    occlusion_placement/            Analysis of where the occlusions were placed
    make_tables/                    Script that builds the results tables
    make_figures/                   Scripts that draw Figures 3, 4, 5 and S1
```

The numbers give the order in which the steps were run.

## Method names

The code uses short names for the augmentation methods. They correspond to the terms in the paper as follows.

| Name in the code | Term in the paper |
|---|---|
| `baseline` | Baseline (no augmentation) |
| `standard` | Standard augmentation (geometric and photometric transformations) |
| `background` | Multimodal large language model (MLLM) background composition |
| `chatgpt_occlusions` | MLLM-placed occlusions |
| `random_occlusions` | Random-placed occlusions |
| `hybrid_chatgpt_occlusions`, `hybrid_random_occlusions` | Hybrid: background + occlusions |
| `super_hybrid_chatgpt_occlusions`, `super_hybrid_random_occlusions` | Super-hybrid: standard + background + occlusions |

In file names, `_occlusion_aug` marks MLLM-placed occlusions and `_occlusion_det` marks random-placed occlusions.

## 1. Augmentation (`1_augmentation/`)

| File | Purpose |
|---|---|
| `run_standard_augmentation.py` | 10 copies per image: horizontal and vertical flip, brightness ±50%, contrast +80% / −50%, rotation ±15°, Gaussian blur, sharpening |
| `run_background_augmentation.py` | 5 copies per image: a new vessel deck generated with the OpenAI API (`gpt-5-mini`, `gpt-image-1.5`), then the original animal pixels composited onto it |
| `composite_image.py` | Composites the segmented animal onto the generated background and applies a realism (degradation) layer |
| `run_occlusion_augmentation.py` | 10 copies per image with one black occlusion placed by the MLLM (`gpt-5-mini`, code interpreter) inside the animal's bounding box |
| `run_occlusion_deterministic.py` | 10 copies per image with one black square (15% of the bounding box area) placed by a script: stratified 3×3 grid plus one random position |
| `run_all_augmentations.py` | Runs the enabled methods for every image in `images/` (switches at the top of the file) |
| `collect_failed_occlusions.py` | Copies images whose occlusion generation failed to `images_failed/` for a new attempt |
| `prompts/prompt_background_with_bbox.md`, `prompts/prompt_occlusion_with_bbox.md` | Prompts sent to the API (also in Appendix A of the paper) |

Usage:

```bash
cd 1_augmentation
pip install -r requirements.txt
export OPENAI_API_KEY=...          # needed for the background and MLLM-placed occlusion methods only
python run_all_augmentations.py --runs 1
```

The source images go in `1_augmentation/images/`, one bounding box per image in `1_augmentation/yolo-bboxes/`
(YOLO format: class x_center y_center width height, relative to image size), and the animal segmentation masks
(COCO 1.0 format) in `1_augmentation/segmentation_masks.json`. Each method writes one ZIP per image to `output<N>/<image_stem>/`.
The occlusion methods were run five times (`--runs 5`), giving five occlusion sets.

## 2. Classification (`2_classification/`)

| File | Purpose |
|---|---|
| `0_split.py` | Stratified 5-fold split at the image level (writes `splits.json`) |
| `1_train.py` | Fine-tunes ConvNeXt-Tiny (`--arch cnn`) or Swin-V2-Tiny (`--arch vit`) from ImageNet weights for each fold |
| `2_eval.py` | Evaluates each fold on its test set: accuracy, precision, recall, F1-score, confusion matrices |
| `run_exp.py` | Runs training and evaluation for every architecture and augmentation method |
| `class_mapping_clf.json` | Class index mapping for the 11 classes |

Training settings (defaults in `1_train.py`): 25 epochs, batch size 32, AdamW with learning rate 1e-5 for the
backbone and 1e-3 for the new classification head, weight decay 0.05, 2 epochs of linear warm-up followed by
cosine annealing, and a stratified 15% validation split inside each training fold; the model with the lowest
validation loss is kept.

Expected data layout (relative to the folder the scripts are run from):

```
images/original/labels.csv                         filename,label
images/original/images/<filename>
images/augmented/background/<stem>/                background copies
images/augmented/standard/<stem>/                  standard copies
images/augmented/occlusions/output<k>/<stem>/random/    random-placed occlusions, set k (1-5)
images/augmented/occlusions/output<k>/<stem>/chatgpt/   MLLM-placed occlusions, set k (1-5)
```

Augmented copies are added to the training folds only, and only for images of the training fold.

```bash
cd 2_classification
pip install -r requirements.txt
python run_exp.py --splits splits.json
```

## 3. Split by handling event (`3_classification_split_by_animal/`)

The image-level split can place frames of the same animal in both training and test folds. As a check, the
experiments were repeated with folds grouped by handling event (`StratifiedGroupKFold`, 1,211 handling events),
so that all frames of one animal are in the same fold. The inner validation split is grouped in the same way,
and per-image predictions are saved. These results are reported in Table S7.

| File | Purpose |
|---|---|
| `0_split_grouped.py` | Builds the grouped folds from a table of images and animal IDs |
| `1_train.py`, `2_eval.py`, `run_exp.py` | As in `2_classification/`, with grouped validation split and saved predictions |

Run all commands from inside `3_classification_split_by_animal/`, with the data laid out as in `2_classification/`.
`0_split_grouped.py` writes `splits/splits_grouped.json` and `splits/groups_individuals.csv`, which the other
scripts read. The runs reported in the paper used `--seed 74`.

## 4. Analysis (`4_analysis/`)

| File | Purpose |
|---|---|
| `statistics/significance_tests.R` | Friedman test (with Iman-Davenport F) and Nemenyi post-hoc comparisons (Tables 4 and 5) |
| `statistics/anova_block_test.R` | Two-way ANOVA (F1 ~ Method + Fold) and Tukey HSD post-hoc comparisons (Tables 4 and 5) |
| `statistics/ci_vs_baseline.R` | Differences in F1-score from the baseline with 95% confidence intervals (Table S2) |
| `occlusion_placement/occlusion_box_placement_analysis.R` | Locates each occlusion, measures its within-image placement spread for the 164 source images in the dataset, runs the paired Wilcoxon test and writes `occlusion_spread_by_photo.csv` |
| `occlusion_placement/Occlusion_spread_table.R` | Mean placement spread by class and method (Table 8) |
| `make_tables/Results_Tables_data_augmentation.R` | Precision, recall and F1-score by class, method and architecture (Tables 2 and 6), and overall accuracy and macro F1-score (Table S1) |
| `make_figures/figures_3_4_f1_boxplots.R` | Per-fold F1-score by class, method and architecture (Figures 3 and 4) |
| `make_figures/figure_5_occlusion_spread.R` | Within-image placement spread by class and occlusion method (Figure 5) |
| `make_figures/figure_S1_ci_vs_baseline.R` | Differences in F1-score from the baseline with 95% confidence intervals (Figure S1) |

Run each R script from its own folder. All analyses, tables and figures use R 4.6.2 (base R and base graphics)
with the packages `dplyr` and `imager`. `imager` is used to locate the occlusions and to read the optional class
illustrations drawn in the figures (set `ICONS_DIR` at the top of each figure script; the illustrations are not
included). `occlusion_box_placement_analysis.R` needs the augmented occlusion images, the bounding box labels and
`splits.json`, which are not included; set `OCCLUSIONS_DIR`, `LABELS_DIR` and `SPLITS_PATH` at the top of the script.
Standard deviations are computed over the 5 folds with n = 5 in the denominator.

## Input data

The scripts in `4_analysis/` read three tables from `4_analysis/data/`: `per_fold_metrics.csv` (precision, recall and
F1-score per architecture, method, minority class and fold), `results_summary.csv` (mean and SD over the 5 folds per
architecture and method) and `occlusion_spread_by_photo.csv` (placement spread per source image and occlusion method).
The EM images, annotations, cross-validation splits, these tables and the trained models are not included in this
repository.

## Requirements

- Python 3.11 or newer. Augmentation: `numpy`, `opencv-python-headless`, `openai`, `Pillow`
  (`1_augmentation/requirements.txt`). Classification: `torch` 2.11, `torchvision` 0.26, `numpy`, `pandas`,
  `scikit-learn`, `Pillow`, `matplotlib`, `tqdm` (`2_classification/requirements.txt`).
- A GPU (NVIDIA CUDA or Apple Silicon MPS) for training.
- An OpenAI API key for the two MLLM-based augmentation methods.

## License

The code is released under the MIT License (see `LICENSE`).
