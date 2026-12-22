import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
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


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _list_images(directory: Path):
    if not directory.is_dir():
        return []
    return [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def collect_augmented_paths(
    stem: str,
    aug_root: Path,
    use_background: bool,
    use_standard: bool,
    use_random_occ: bool,
    use_chatgpt_occ: bool,
    occlusion_source: int,
):
    paths = []
    if use_background:
        paths.extend(_list_images(aug_root / "background" / stem))
    if use_standard:
        paths.extend(_list_images(aug_root / "standard" / stem))
    occ_base = aug_root / "occlusions" / f"output{occlusion_source}" / stem
    if use_random_occ:
        paths.extend(_list_images(occ_base / "random"))
    if use_chatgpt_occ:
        paths.extend(_list_images(occ_base / "chatgpt"))
    return paths


def build_train_items(
    train_df: pd.DataFrame,
    images_root: Path,
    aug_root: Path,
    use_background: bool,
    use_standard: bool,
    use_random_occ: bool,
    use_chatgpt_occ: bool,
    occlusion_source: int,
):
    items = []
    for _, row in train_df.iterrows():
        fname = row["filename"]
        label = row["label"]
        items.append((images_root / fname, label))
        if use_background or use_standard or use_random_occ or use_chatgpt_occ:
            stem = Path(fname).stem
            for p in collect_augmented_paths(
                stem, aug_root, use_background, use_standard,
                use_random_occ, use_chatgpt_occ, occlusion_source
            ):
                items.append((p, label))
    return items


def build_model(arch: str, num_classes: int):
    """Return (model, preprocess_transforms, head_module) for the requested architecture."""
    if arch == "vit":
        weights = models.Swin_V2_T_Weights.IMAGENET1K_V1
        model = models.swin_v2_t(weights=weights)
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        head = model.head
    elif arch == "cnn":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        head = model.classifier[2]
    else:
        raise ValueError(f"Unknown arch: {arch!r} (expected 'vit' or 'cnn')")
    return model, weights.transforms(), head


def build_optimizer(model, head, backbone_lr: float, head_lr: float, weight_decay: float):
    """AdamW with two parameter groups: small LR for backbone, larger LR for the new head."""
    head_param_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in head_param_ids]
    head_params = [p for p in head.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )


def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    """Linear warm-up followed by cosine annealing."""
    warmup_epochs = max(0, min(warmup_epochs, epochs - 1))
    if warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def train_one_fold(
    fold_idx: int,
    train_items,
    val_items,
    class_to_idx,
    preprocess,
    arch: str,
    epochs: int,
    batch_size: int,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    warmup_epochs: int,
    workers: int,
    output: Path,
    device,
):
    num_classes = len(class_to_idx)

    ds_train = ImageListDataset(train_items, class_to_idx, preprocess)
    ds_val = ImageListDataset(val_items, class_to_idx, preprocess)

    dl_train = DataLoader(ds_train, batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    model, _, head = build_model(arch, num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optim = build_optimizer(model, head, backbone_lr, head_lr, weight_decay)
    sched = build_scheduler(optim, epochs, warmup_epochs)

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        print(f"\n— Fold {fold_idx} | Epoch {epoch}/{epochs} —")
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(dl_train, desc="train", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optim.step()
            running_loss += loss.item()
        sched.step()
        print(f"train   loss {running_loss/len(dl_train):.4f}")

        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for imgs, labels in dl_val:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, labels).item()
        val_loss /= len(dl_val)
        print(f"valid   loss {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), output)
            print(f"New best model saved → {output}")

    return best_val


def main(args):
    device = pick_device()
    print(f"Using device: {device}")

    splits = json.loads(Path(args.splits).read_text())
    df = pd.read_csv(args.labels_csv).set_index("filename")

    classes = sorted(df["label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print("Classes:", class_to_idx)
    json.dump(class_to_idx, open("class_mapping_clf.json", "w"))

    images_root = Path(args.images_root)
    aug_root = Path(args.aug_root)

    groups = None
    if args.groups_csv and Path(args.groups_csv).exists():
        g = pd.read_csv(args.groups_csv)
        groups = dict(zip(g["filename"], g["individual"]))
        print(f"Grouped validation split by animal ({args.groups_csv}, {g['individual'].nunique()} animals)")
    else:
        print("WARNING: no groups file; validation split is random by image")

    _, preprocess, _ = build_model(args.arch, num_classes=len(classes))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_results = {}

    for split in splits:
        fold_idx = split["fold"]
        if args.fold is not None and fold_idx != args.fold:
            continue

        train_files = split["train"]
        train_labels = [df.loc[f, "label"] for f in train_files]

        if groups is not None:
            # Grouped validation split: whole animals go to validation, none shared with training.
            # One split of StratifiedGroupKFold with n_splits = round(1 / val_size) (0.15 -> 7 -> ~14%).
            train_groups = [groups[f] for f in train_files]
            n_splits = max(2, round(1 / args.val_size))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
            tr_idx, val_idx = next(sgkf.split(train_files, train_labels, train_groups))
            tr_files = [train_files[i] for i in tr_idx]
            val_files = [train_files[i] for i in val_idx]
            assert not {groups[f] for f in tr_files} & {groups[f] for f in val_files}
        else:
            tr_files, val_files, _, _ = train_test_split(
                train_files,
                train_labels,
                test_size=args.val_size,
                random_state=args.seed,
                stratify=train_labels,
            )

        train_df = pd.DataFrame({"filename": tr_files, "label": [df.loc[f, "label"] for f in tr_files]})
        val_df = pd.DataFrame({"filename": val_files, "label": [df.loc[f, "label"] for f in val_files]})

        train_items = build_train_items(
            train_df,
            images_root,
            aug_root,
            args.use_background,
            args.use_standard,
            args.use_random_occlusions,
            args.use_chatgpt_occlusions,
            args.occlusion_source,
        )
        val_items = [(images_root / r["filename"], r["label"]) for _, r in val_df.iterrows()]

        print(
            f"\n=== Fold {fold_idx} === "
            f"train={len(train_items)} (orig={len(tr_files)}) | val={len(val_items)}"
        )

        arch_tag = "swin_v2_t" if args.arch == "vit" else "convnext_t"
        fold_output = output_dir / f"{arch_tag}_fold{fold_idx}.pth"
        if fold_output.exists():
            print(f"Skipping fold {fold_idx}: weights already at {fold_output}")
            continue
        best_val = train_one_fold(
            fold_idx,
            train_items,
            val_items,
            class_to_idx,
            preprocess,
            args.arch,
            args.epochs,
            args.batch_size,
            args.lr,
            args.head_lr,
            args.weight_decay,
            args.warmup_epochs,
            args.workers,
            fold_output,
            device,
        )
        fold_results[fold_idx] = {"best_val_loss": best_val, "weights": str(fold_output)}

    json.dump(fold_results, open(output_dir / "cv_results.json", "w"), indent=2)
    print("\nCross-validation finished:", fold_results)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cross-validated fine-tuning of MaxViT-T with augmentations")
    ap.add_argument("--splits", default="splits/splits_grouped.json", help="Path to splits JSON file.")
    ap.add_argument("--groups-csv", default="splits/groups_individuals.csv",
                    help="filename,label,individual from 0_split_grouped.py; makes the validation split grouped by animal.")
    ap.add_argument("--labels-csv", default="images/original/labels.csv")
    ap.add_argument("--images-root", default="images/original/images")
    ap.add_argument("--aug-root", default="images/augmented")
    ap.add_argument("--output-dir", default="output_cv")
    ap.add_argument("--arch", choices=["vit", "cnn"], default="cnn",
                    help="'vit' = Swin-V2-Tiny, 'cnn' = ConvNeXt-Tiny.")
    ap.add_argument("--fold", type=int, default=None, help="Run only this fold (default: all).")
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="Backbone learning rate (small for pretrained features).")
    ap.add_argument("--head-lr", type=float, default=1e-3,
                    help="Learning rate for the freshly initialized classifier head.")
    ap.add_argument("--weight-decay", type=float, default=0.05,
                    help="AdamW weight decay (transformer-style default).")
    ap.add_argument("--warmup-epochs", type=int, default=2,
                    help="Linear warm-up epochs before cosine annealing.")
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--use-background", type=str2bool, nargs="?", const=True, default=False,
                    help="Include background-augmented images in training.")
    ap.add_argument("--use-standard", type=str2bool, nargs="?", const=True, default=False,
                    help="Include standard-augmented images in training.")
    ap.add_argument("--use-random-occlusions", type=str2bool, nargs="?", const=True, default=False,
                    help="Include random-based occlusion-augmented images in training.")
    ap.add_argument("--use-chatgpt-occlusions", type=str2bool, nargs="?", const=True, default=False,
                    help="Include MLLM-placed occlusion-augmented images in training.")
    ap.add_argument("--occlusion-source", type=int, choices=[1, 2, 3, 4, 5], default=1,
                    help="Which occlusion source (output1..output5) to use.")

    main(ap.parse_args())
