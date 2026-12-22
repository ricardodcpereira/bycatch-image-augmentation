import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ImageListDataset(Dataset):
    def __init__(self, items, class_to_idx, transform):
        self.items = items
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), self.class_to_idx[label]


def build_model(arch: str, num_classes: int):
    if arch == "vit":
        weights = models.Swin_V2_T_Weights.IMAGENET1K_V1
        model = models.swin_v2_t(weights=None)
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    elif arch == "cnn":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch!r}")
    return model, weights.transforms()


def load_model(arch: str, num_classes: int, weights_path: Path, device):
    model, preprocess = build_model(arch, num_classes)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, preprocess


def evaluate_fold(
    fold_idx: int,
    test_files,
    df,
    images_root: Path,
    class_to_idx,
    model,
    preprocess,
    batch_size: int,
    workers: int,
    device,
    output_dir: Path,
):
    classes = list(class_to_idx.keys())
    items = [(images_root / f, df.loc[f, "label"]) for f in test_files]

    ds = ImageListDataset(items, class_to_idx, preprocess)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    y_true, y_pred, y_prob = [], [], []
    with torch.inference_mode():
        for imgs, labels in tqdm(dl, desc=f"eval fold {fold_idx}"):
            logits = model(imgs.to(device))
            preds = logits.argmax(1).cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(torch.softmax(logits.float(), dim=1).cpu().tolist())

    # Per-image predictions (DataLoader has shuffle=False, so the order matches test_files).
    pred_df = pd.DataFrame({
        "filename": list(test_files),
        "fold": fold_idx,
        "true_label": [classes[i] for i in y_true],
        "pred_label": [classes[i] for i in y_pred],
    })
    prob_df = pd.DataFrame(y_prob, columns=[f"prob_{c}" for c in classes])
    pd.concat([pred_df, prob_df], axis=1).to_csv(output_dir / f"predictions_fold{fold_idx}.csv", index=False)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    txt_path = output_dir / f"output_fold{fold_idx}.txt"
    with txt_path.open("w") as out_f:
        out_f.write(f"──────── Fold {fold_idx} test-set performance ────────\n")
        out_f.write(f"Accuracy: {acc:.4f}\n")
        out_f.write(f"Macro Precision: {prec_macro:.4f}\n")
        out_f.write(f"Macro Recall   : {rec_macro:.4f}\n")
        out_f.write(f"Macro F1-score : {f1_macro:.4f}\n\n")
        out_f.write("Per-class metrics:\n")
        for cls, p, r, f in zip(classes, prec, rec, f1):
            out_f.write(f"{cls:20s}  P={p:.3f}  R={r:.3f}  F1={f:.3f}\n")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cm, interpolation="nearest")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — Fold {fold_idx}")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_fold{fold_idx}.png", dpi=300)
    plt.close()

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "per_class": {
            cls: {"precision": float(p), "recall": float(r), "f1": float(f)}
            for cls, p, r, f in zip(classes, prec, rec, f1)
        },
        "n_samples": len(y_true),
    }


def main(args):
    device = pick_device()
    print(f"Using device: {device}")

    splits = json.loads(Path(args.splits).read_text())
    df = pd.read_csv(args.labels_csv).set_index("filename")
    class_to_idx = json.loads(Path(args.class_map).read_text())

    images_root = Path(args.images_root)
    weights_dir = Path(args.weights_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arch_tag = "swin_v2_t" if args.arch == "vit" else "convnext_t"

    existing_summary_path = output_dir / "cv_eval_summary.json"
    existing_fold_metrics = {}
    if existing_summary_path.exists():
        existing_fold_metrics = {
            int(k): v
            for k, v in json.loads(existing_summary_path.read_text()).get("folds", {}).items()
        }

    fold_metrics = {}
    for split in splits:
        fold_idx = split["fold"]
        if args.fold is not None and fold_idx != args.fold:
            continue

        txt_path = output_dir / f"output_fold{fold_idx}.txt"
        if txt_path.exists():
            print(f"Skipping fold {fold_idx}: output already at {txt_path}")
            if fold_idx in existing_fold_metrics:
                fold_metrics[fold_idx] = existing_fold_metrics[fold_idx]
            continue

        weights_path = weights_dir / f"{arch_tag}_fold{fold_idx}.pth"
        if not weights_path.exists():
            print(f"Skipping fold {fold_idx}: weights not found at {weights_path}")
            continue

        model, preprocess = load_model(args.arch, len(class_to_idx), weights_path, device)
        fold_metrics[fold_idx] = evaluate_fold(
            fold_idx,
            split["test"],
            df,
            images_root,
            class_to_idx,
            model,
            preprocess,
            args.batch_size,
            args.workers,
            device,
            output_dir,
        )

    if fold_metrics:
        accs = [m["accuracy"] for m in fold_metrics.values()]
        f1s = [m["f1_macro"] for m in fold_metrics.values()]
        precs = [m["precision_macro"] for m in fold_metrics.values()]
        recs = [m["recall_macro"] for m in fold_metrics.values()]
        summary = {
            "folds": fold_metrics,
            "mean": {
                "accuracy": float(np.mean(accs)),
                "precision_macro": float(np.mean(precs)),
                "recall_macro": float(np.mean(recs)),
                "f1_macro": float(np.mean(f1s)),
            },
            "std": {
                "accuracy": float(np.std(accs)),
                "precision_macro": float(np.std(precs)),
                "recall_macro": float(np.std(recs)),
                "f1_macro": float(np.std(f1s)),
            },
        }
        with (output_dir / "cv_eval_summary.json").open("w") as f:
            json.dump(summary, f, indent=2)

        print("\n──────── Cross-validation summary ────────")
        print(f"Accuracy        : {summary['mean']['accuracy']:.4f} ± {summary['std']['accuracy']:.4f}")
        print(f"Macro Precision : {summary['mean']['precision_macro']:.4f} ± {summary['std']['precision_macro']:.4f}")
        print(f"Macro Recall    : {summary['mean']['recall_macro']:.4f} ± {summary['std']['recall_macro']:.4f}")
        print(f"Macro F1        : {summary['mean']['f1_macro']:.4f} ± {summary['std']['f1_macro']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cross-validated evaluation of Swin-V2-T / ConvNeXt-T")
    ap.add_argument("--splits", default="splits/splits_grouped.json")
    ap.add_argument("--labels-csv", default="images/original/labels.csv")
    ap.add_argument("--images-root", default="images/original/images")
    ap.add_argument("--weights-dir", default="output_cv",
                    help="Directory containing per-fold .pth files saved by 1_train.py.")
    ap.add_argument("--output-dir", default="output_eval")
    ap.add_argument("--class-map", default="class_mapping_clf.json")
    ap.add_argument("--arch", choices=["vit", "cnn"], default="cnn",
                    help="'vit' = Swin-V2-Tiny, 'cnn' = ConvNeXt-Tiny.")
    ap.add_argument("--fold", type=int, default=None, help="Evaluate only this fold (default: all).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    main(args)
