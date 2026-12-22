import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ARCHS = ["vit", "cnn"]
OCCLUSION_SOURCES = [1, 2, 3, 4, 5]


def build_experiments(hybrid_source: int):
    """All (arch, aug_tag, flags, source) combinations to run."""
    exps = []
    for arch in ARCHS:
        # Baseline: no augmentation (no source dependency).
        exps.append({"arch": arch, "aug": "baseline", "flags": [], "source": None})

        # Background augmentation (no source dependency).
        exps.append({"arch": arch, "aug": "background",
                     "flags": ["--use-background"], "source": None})

        # Standard augmentation (no source dependency).
        exps.append({"arch": arch, "aug": "standard",
                     "flags": ["--use-standard"], "source": None})

        # Occlusion augmentations: each source treated as a separate experiment.
        for src in OCCLUSION_SOURCES:
            exps.append({"arch": arch, "aug": "random_occlusions",
                         "flags": ["--use-random-occlusions"], "source": src})
            exps.append({"arch": arch, "aug": "chatgpt_occlusions",
                         "flags": ["--use-chatgpt-occlusions"], "source": src})

        # Hybrid: background + occlusion for a single fixed source.
        exps.append({"arch": arch, "aug": "hybrid_random_occlusions",
                     "flags": ["--use-background", "--use-random-occlusions"], "source": hybrid_source})
        exps.append({"arch": arch, "aug": "hybrid_chatgpt_occlusions",
                     "flags": ["--use-background", "--use-chatgpt-occlusions"], "source": hybrid_source})

        # Super-hybrid: standard + background + occlusion for a single fixed source.
        exps.append({"arch": arch, "aug": "super_hybrid_random_occlusions",
                     "flags": ["--use-standard", "--use-background", "--use-random-occlusions"],
                     "source": hybrid_source})
        exps.append({"arch": arch, "aug": "super_hybrid_chatgpt_occlusions",
                     "flags": ["--use-standard", "--use-background", "--use-chatgpt-occlusions"],
                     "source": hybrid_source})
    return exps


def exp_dir(root: Path, arch: str, aug: str, source):
    parts = [arch, aug]
    if source is not None:
        parts.append(f"source{source}")
    return root.joinpath(*parts)


def run(cmd, log_file, header):
    print(f"\n>>> {header}")
    print("    " + " ".join(map(str, cmd)))
    log_file.write(f"\n\n{'='*60}\n{header}\n{'='*60}\n")
    log_file.write("CMD: " + " ".join(map(str, cmd)) + "\n")
    log_file.flush()
    res = subprocess.run([sys.executable] + [str(c) for c in cmd],
                         stdout=log_file, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        print(f"!!! FAILED ({res.returncode}). See log.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(
        description="Run train + eval for every (architecture, augmentation, source) combination."
    )
    ap.add_argument("--root", default="experiments_grouped",
                    help="Top-level directory under which all per-experiment folders are created.")
    ap.add_argument("--splits", default="splits/splits_grouped.json",
                    help="Path to the splits JSON file. Created via 0_split_grouped.py if missing.")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augs", nargs="+", default=None,
                    help="Restrict to these augmentation tags, e.g. --augs baseline")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip experiments whose eval summary already exists.")
    ap.add_argument("--archs", nargs="+", choices=ARCHS, default=ARCHS,
                    help="Restrict to a subset of architectures.")
    ap.add_argument("--hybrid-source", type=int, choices=OCCLUSION_SOURCES, default=1,
                    help="Occlusion source used for hybrid experiments (default: 1).")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    log_path = root / f"run_exp_{datetime.now():%Y%m%d_%H%M%S}.log"
    print(f"Logging to: {log_path}")

    with log_path.open("w") as log_file:
        log_file.write(f"Started: {datetime.now()}\nArgs: {vars(args)}\n")

        # Ensure splits.json exists (shared across all experiments for fair comparison).
        if not Path(args.splits).exists():
            split_cmd = [
                "0_split_grouped.py",
                "--output", args.splits,
                "-k", args.folds,
            ]
            if args.seed is not None:
                split_cmd += ["--seed", args.seed]
            ok = run(split_cmd, log_file, "Generate stratified k-fold splits")
            if not ok:
                sys.exit(1)
        else:
            print(f"Reusing existing splits: {args.splits}")

        experiments = [e for e in build_experiments(args.hybrid_source) if e["arch"] in args.archs]
        if args.augs:
            experiments = [e for e in experiments if e["aug"] in args.augs]
        total = len(experiments)
        print(f"Experiments to run: {total}")

        results = []
        for i, exp in enumerate(experiments, 1):
            arch, aug, flags, source = exp["arch"], exp["aug"], exp["flags"], exp["source"]
            edir = exp_dir(root, arch, aug, source)
            weights_dir = edir / "weights"
            eval_dir = edir / "eval"
            edir.mkdir(parents=True, exist_ok=True)

            tag = f"[{i}/{total}] arch={arch} aug={aug}" + (f" source={source}" if source else "")
            print(f"\n{'#'*70}\n# {tag}\n# dir={edir}\n{'#'*70}")

            summary_path = eval_dir / "cv_eval_summary.json"
            if args.skip_existing and summary_path.exists():
                print(f"--skip-existing: summary present, skipping ({summary_path})")
                results.append((tag, "skipped"))
                continue

            train_cmd = [
                "1_train.py",
                "--splits", args.splits,
                "--output-dir", weights_dir,
                "--arch", arch,
            ] + list(flags)
            if args.seed is not None:
                train_cmd += ["--seed", args.seed]
            if source is not None:
                train_cmd += ["--occlusion-source", source]

            eval_cmd = [
                "2_eval.py",
                "--splits", args.splits,
                "--weights-dir", weights_dir,
                "--output-dir", eval_dir,
                "--arch", arch,
            ]

            ok = run(train_cmd, log_file, f"TRAIN — {tag}")
            if not ok:
                results.append((tag, "train-failed"))
                continue
            ok = run(eval_cmd, log_file, f"EVAL — {tag}")
            if not ok:
                results.append((tag, "eval-failed"))
                continue
            results.append((tag, "ok"))

        log_file.write(f"\nFinished: {datetime.now()}\n")

    print("\n──────── Experiment summary ────────")
    for tag, status in results:
        print(f"{status:>14}  {tag}")
    print(f"\nLog: {log_path}")


if __name__ == "__main__":
    main()
