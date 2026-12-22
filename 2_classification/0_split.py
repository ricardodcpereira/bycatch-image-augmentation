import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def main():
    parser = argparse.ArgumentParser(
        description="Generate stratified k-fold splits of images for cross-validation."
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("images/original/labels.csv"),
        help="Path to the labels CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("splits.json"),
        help="Output JSON file with the k splits.",
    )
    parser.add_argument(
        "-k", "--folds", type=int, default=5, help="Number of folds."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    args = parser.parse_args()

    df = pd.read_csv(args.labels_csv)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    splits = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(df["filename"], df["label"])):
        splits.append({
            "fold": fold_idx,
            "train": df.iloc[train_idx]["filename"].tolist(),
            "test": df.iloc[test_idx]["filename"].tolist(),
        })

    with args.output.open("w") as f:
        json.dump(splits, f, indent=2)

    print(f"Wrote {args.folds} stratified folds for {len(df)} images to {args.output}")


if __name__ == "__main__":
    main()
