"""Animal-grouped stratified k-fold splits for the Chapter 2 images.

All frames of one animal (individual) go to the same fold, so no animal is in both training and test.
Folds are stratified by class (StratifiedGroupKFold). Output has the same format as splits.json
(list of {"fold", "train", "test"}), plus groups_individuals.csv (filename, label, individual) that
1_train.py uses to make the inner validation split grouped by animal too.

Usage:
  python 0_split_grouped.py --individuals-csv "<...>/individuals_images.csv" --ref-splits splits_random_ch2.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_IND = "individuals_images.csv"  # file, ch2_class, individual (one row per image)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--individuals-csv", type=Path, default=Path(DEFAULT_IND),
                    help="individuals_images.csv with columns file, ch2_class, individual.")
    ap.add_argument("--ref-splits", type=Path, default=Path("splits/splits_random_ch2.json"),
                    help="Original Chapter 2 splits.json; its file names are used exactly as written.")
    ap.add_argument("--labels-csv", type=Path, default=None,
                    help="Optional labels.csv (filename,label). If given, labels must agree with ch2_class.")
    ap.add_argument("--output", type=Path, default=Path("splits/splits_grouped.json"))
    ap.add_argument("--groups-out", type=Path, default=Path("splits/groups_individuals.csv"))
    ap.add_argument("-k", "--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ref = json.loads(args.ref_splits.read_text())
    files = sorted({f for s in ref for f in s["test"]})
    norm = lambda f: f.replace("..", ".")  # one Ch2 file is named '...103344..jpg'

    ind = pd.read_csv(args.individuals_csv, dtype={"vessel": str})
    ind["key"] = ind["file"].map(norm)
    ind = ind.drop_duplicates("key").set_index("key")
    df = pd.DataFrame({"filename": files})
    df["key"] = df.filename.map(norm)
    missing = sorted(set(df.key) - set(ind.index))
    assert not missing, f"{len(missing)} files have no individual ID, e.g. {missing[:3]}"
    df["label"] = df.key.map(ind["ch2_class"])
    df["individual"] = df.key.map(ind["individual"]).astype(int)

    if args.labels_csv is not None:
        lab = pd.read_csv(args.labels_csv).set_index("filename")["label"]
        bad = df[df.filename.map(lab) != df.label]
        assert bad.empty, f"{len(bad)} labels differ from labels.csv, e.g. {bad.head(3).to_dict('records')}"

    # an animal must have one class only
    assert (df.groupby("individual").label.nunique() == 1).all(), "an individual has more than one class"

    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits, fold_of = [], {}
    for k, (tr, te) in enumerate(sgkf.split(df.filename, df.label, df.individual)):
        splits.append({"fold": k, "train": df.filename.iloc[tr].tolist(), "test": df.filename.iloc[te].tolist()})
        for f in df.filename.iloc[te]:
            fold_of[f] = k

    # ---- checks
    allt = [f for s in splits for f in s["test"]]
    assert len(allt) == len(set(allt)) == len(df), "an image is in more than one test fold or missing"
    for s in splits:
        assert not set(s["train"]) & set(s["test"]), "train/test overlap"
        assert len(s["train"]) + len(s["test"]) == len(df)
    df["fold"] = df.filename.map(fold_of)
    assert (df.groupby("individual").fold.nunique() == 1).all(), "an individual is in more than one fold"

    args.output.write_text(json.dumps(splits, indent=2))
    df[["filename", "label", "individual"]].to_csv(args.groups_out, index=False)

    print(f"{len(df)} images, {df.individual.nunique()} animals, {args.folds} folds (seed {args.seed})")
    print("Check passed: every image in exactly one test fold; no animal in two folds; no train/test overlap.\n")
    img = pd.crosstab(df.label, df.fold); an = df.groupby(["label", "fold"]).individual.nunique().unstack(fill_value=0)
    order = df.label.value_counts().index
    tab = pd.DataFrame({f"f{k}": img.loc[order, k].astype(str) + " / " + an.loc[order, k].astype(str) for k in range(args.folds)})
    tab.insert(0, "total", df.label.value_counts().loc[order].astype(str) + " / " + df.groupby("label").individual.nunique().loc[order].astype(str))
    print("Test images / test animals per class and fold:")
    print(tab.to_string())
    print(f"\nWrote {args.output} and {args.groups_out}")


if __name__ == "__main__":
    main()
