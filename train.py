"""
train.py  —  train any model on 2D image patches or 3D volumes
--------------------------------------------------------------
Everything can be set from the command line. Minimal run (no YAML editing):

    python train.py --model unet --images_dir /data/patches --masks_dir /data/masks --n_classes 2

3D volumes (.nii / .nii.gz / .npy):

    python train.py --model unet3plus --spatial_dims 3 --n_channels 1 \\
        --images_dir /data/vol/images --masks_dir /data/vol/masks --patch_size 64 128 128

A full example with fixed CSV splits and custom hyper-parameters:

    python train.py --model deeplabv3plus --images_dir ... --masks_dir ... \\
        --split_csv_dir splits/split_train_val_test --epochs 200 --batch_size 4 --lr 1e-4 \\
        --loss dice_ce --optimizer adamw --scheduler cosine --img_size 512 512 --log_dir logs/deeplab

Use a YAML instead of --model (flags and --set override the YAML):

    python train.py --config configs/unet.yaml --epochs 50
    python train.py --config configs/unet.yaml --set model.bilinear=true scheduler.name=step

Anything without a dedicated flag is set with --set section.key=value, e.g.
    --set model.pretrained=false model.base_filters=32 dataset.patches_per_volume=4

Outputs (one timestamped run folder under --log_dir):
    config.yaml                       resolved config + CLI overrides
    summary.csv                       per-fold best metrics + mean/std (updated after every fold)
    fold_k/metrics.csv                every epoch: train_* [+ val_*], final row: test_*
    fold_k/checkpoints/best_model.pth, last_model.pth
    fold_k/*.log                      console log of the fold

Seed behaviour
--------------
  All modes except training_only:
      Every fold uses the same base seed (training.seed, default 42).
      Data already differs between folds so seed variation is unnecessary.

  training_only mode:
      All folds see identical data (full dataset), so each fold gets a
      different seed to vary weight init, augmentation, dropout, and
      DataLoader shuffle order:
          fold 1  ->  base_seed + 1  (e.g. 43)
          fold 2  ->  base_seed + 2  (e.g. 44)
          ...
      Set training.seed in your config to control the base value.
"""

import argparse
import csv
import os
import random
import shutil
from datetime import datetime

import numpy as np
import torch
import yaml

from utils.config      import load_config, print_config, apply_overrides, validate_config
from utils.dataset     import get_splits
from utils.train_utils import ModelProcess
from modules           import get_model

# ── Seed ───────────────────────────────────────────────────────────────────────
def _set_seed(seed: int):
    """Set all relevant random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _fold_seed(base_seed: int, fold_num: int, eval_mode: str, seed_list: list = None) -> int:
    """
    Return the seed to use for a given fold.

    training_only : all folds have identical data, so each fold gets a
                    unique seed to vary weight init, augmentation, dropout,
                    and DataLoader shuffle order.
                    Seeds are taken from seed_list in order:
                      fold 1 -> seed_list[0], fold 2 -> seed_list[1], ...
                    If there are more folds than seeds, cycles back to
                    seed_list[0], seed_list[1], ... (modulo wrap).
                    If seed_list is None/empty, falls back to base_seed + fold_num.
    all other modes: every fold uses base_seed — data already differs
                     between folds.
    """
    if eval_mode == "training_only":
        if seed_list:
            return seed_list[(fold_num - 1) % len(seed_list)]
        return base_seed + fold_num
    return base_seed

# ── Args ───────────────────────────────────────────────────────────────────────
# Every dedicated flag maps onto one config key. Anything not covered here can be
# set with  --set section.key=value  (also overrides the flags).
_FLAG_TO_KEY = {
    "model":         "model.name",
    "n_channels":    "model.n_channels",
    "n_classes":     "model.n_classes",
    "spatial_dims":  "dataset.spatial_dims",
    "images_dir":    "dataset.images_dir",
    "masks_dir":     "dataset.masks_dir",
    "split_csv_dir": "dataset.split_csv_dir",
    "split_csv":     "dataset.split_csv",
    "img_size":      "dataset.img_size",        # 2D  : H W
    "patch_size":    "dataset.patch_size",      # 3D  : D H W
    "num_workers":   "dataset.num_workers",
    "val_split":     "dataset.val_split",
    "test_split":    "dataset.test_split",
    "fold_mode":     "training.fold_mode",
    "folds":         "training.n_folds",
    "eval_mode":     "training.eval_mode",
    "seed":          "training.seed",
    "epochs":        "training.epochs",
    "batch_size":    "training.batch_size",
    "lr":            "training.learning_rate",
    "weight_decay":  "training.weight_decay",
    "loss":          "training.loss",
    "patience":      "training.early_stopping_patience",
    "optimizer":     "optimizer.name",
    "momentum":      "optimizer.momentum",
    "scheduler":     "scheduler.name",
    "min_lr":        "scheduler.min_lr",
    "log_dir":       "logging.log_dir",
}

def parse_args():
    p = argparse.ArgumentParser(
        description="Semantic Segmentation Training (2D images / 3D volumes)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("config")
    g.add_argument("--config", type=str, default=None, help="YAML config. If omitted, --model selects configs/<model>.yaml (2D) or configs/3d/<model>_3d.yaml (3D)")
    g.add_argument("--model",  type=str, default=None, help="Model name from the registry (used when --config is not given)")
    g.add_argument("--set",    nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="Override ANY config key, e.g. --set model.pretrained=false scheduler.name=step")
    g = p.add_argument_group("run")
    g.add_argument("--device", type=str, default=None, help="cuda, cuda:0, cpu (default: auto)")
    g.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from (fold 1 only)")
    g = p.add_argument_group("data")
    g.add_argument("--spatial_dims", type=int, choices=[2, 3], default=None, help="2 = image patches, 3 = volumes")
    g.add_argument("--images_dir", type=str, default=None)
    g.add_argument("--masks_dir",  type=str, default=None)
    g.add_argument("--split_csv_dir", type=str, default=None, help="Folder of per-fold CSVs with train/val/test columns")
    g.add_argument("--split_csv",     type=str, default=None, help="Single split CSV (one fold)")
    g.add_argument("--img_size",   type=int, nargs=2, default=None, metavar=("H", "W"), help="2D input size")
    g.add_argument("--patch_size", type=int, nargs=3, default=None, metavar=("D", "H", "W"), help="3D patch / sliding-window size")
    g.add_argument("--num_workers", type=int, default=None)
    g.add_argument("--val_split",  type=float, default=None, help="Used only without split CSVs")
    g.add_argument("--test_split", type=float, default=None, help="Used only without split CSVs")
    g.add_argument("--augment", dest="augment", action="store_true",  default=None, help="Enable training augmentation")
    g.add_argument("--no_augment", dest="augment", action="store_false", help="Disable training augmentation")
    g = p.add_argument_group("model")
    g.add_argument("--n_channels", type=int, default=None, help="Input channels (3 = RGB, 1 = CT/MR)")
    g.add_argument("--n_classes",  type=int, default=None, help="Number of classes (2 = binary)")
    g = p.add_argument_group("training")
    g.add_argument("--fold_mode", type=str, choices=["single", "kfold"], default=None)
    g.add_argument("--folds",     type=int, default=None, help="Number of folds (kfold, random split)")
    g.add_argument("--eval_mode", type=str, choices=["train_val_test", "train_val", "train_test", "training_only"], default=None)
    g.add_argument("--seed",      type=str, default=None, help="Seed, or comma list for training_only folds")
    g.add_argument("--epochs",    type=int, default=None)
    g.add_argument("--batch_size", type=int, default=None)
    g.add_argument("--lr",        type=float, default=None, help="Learning rate")
    g.add_argument("--weight_decay", type=float, default=None)
    g.add_argument("--loss",      type=str, choices=["cross_entropy", "dice", "dice_ce"], default=None)
    g.add_argument("--patience",  type=int, default=None, help="Early-stopping patience (epochs)")
    g.add_argument("--optimizer", type=str, choices=["adam", "adamw", "sgd"], default=None)
    g.add_argument("--momentum",  type=float, default=None)
    g.add_argument("--scheduler", type=str, choices=["cosine", "step", "plateau"], default=None)
    g.add_argument("--min_lr",    type=float, default=None)
    g.add_argument("--amp", dest="amp", action="store_true",  default=None, help="Mixed precision on")
    g.add_argument("--no_amp", dest="amp", action="store_false", help="Mixed precision off")
    g = p.add_argument_group("output")
    g.add_argument("--log_dir", type=str, default=None, help="Run folder root (a timestamped sub-folder is created)")
    return p.parse_args()

def _flag_overrides(args) -> list:
    """Dedicated flags -> KEY=VALUE overrides (applied before --set, so --set wins)."""
    out = []
    for flag, key in _FLAG_TO_KEY.items():
        v = getattr(args, flag, None)
        if v is None or flag == "model":
            continue
        if isinstance(v, (list, tuple)):
            v = "[" + ",".join(str(x) for x in v) + "]"
        out.append(f"{key}={v}")
    if args.augment is not None: out.append(f"dataset.augment={str(args.augment).lower()}")
    if args.amp     is not None: out.append(f"training.amp={str(args.amp).lower()}")
    return out

def _resolve_config_path(args) -> str:
    """--config wins; otherwise pick the default config of --model for the requested dimensionality."""
    here = os.path.dirname(os.path.abspath(__file__))
    if args.config:
        return args.config
    if not args.model:
        raise SystemExit("error: give --config <file.yaml> or --model <name>  (see README for the model list)")
    d = args.spatial_dims or 2
    path = os.path.join(here, "configs", f"{args.model}.yaml") if d == 2 else \
           os.path.join(here, "configs", "3d", f"{args.model}_3d.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"error: no default config for model '{args.model}' ({d}D): {path}\n"
                         f"       pass --config or check the model name / 3D support.")
    return path

def _check_paths(cfg):
    """Fail early with a readable message instead of a deep traceback."""
    ds = cfg["dataset"]
    for key in ("images_dir", "masks_dir"):
        if not os.path.isdir(ds[key]):
            raise SystemExit(f"error: dataset.{key} does not exist: {ds[key]}\n"
                             f"       set it with --{key} <path> (or edit the YAML).")
    for key in ("split_csv_dir",):
        if ds.get(key) and not os.path.isdir(ds[key]):
            raise SystemExit(f"error: dataset.{key} does not exist: {ds[key]}")
    if ds.get("split_csv") and not os.path.isfile(ds["split_csv"]):
        raise SystemExit(f"error: dataset.split_csv does not exist: {ds['split_csv']}")

# ── Split CSV helpers ──────────────────────────────────────────────────────────
def _copy_split_csv(split_csv_path: str, run_dir: str):
    """Copy a single split CSV into the run directory."""
    if split_csv_path and os.path.isfile(split_csv_path):
        dest = os.path.join(run_dir, os.path.basename(split_csv_path))
        shutil.copy2(split_csv_path, dest)
        print(f"Split CSV saved : {dest}")
    elif split_csv_path:
        print(f"WARNING: split_csv not found, skipping copy: {split_csv_path}")

def _copy_split_csv_dir(split_csv_dir: str, run_dir: str):
    """
    Copy all CSV files from a split_csv_dir folder into the run directory,
    preserving the folder name so the record is self-contained.
    e.g. splits/split_train_val_test/ -> run_dir/split_train_val_test/
    """
    if not split_csv_dir or not os.path.isdir(split_csv_dir):
        if split_csv_dir:
            print(f"WARNING: split_csv_dir not found, "
                  f"skipping copy: {split_csv_dir}")
        return

    dest_dir = os.path.join(
        run_dir, os.path.basename(split_csv_dir.rstrip("/\\")))
    os.makedirs(dest_dir, exist_ok=True)
    copied = 0
    for fname in os.listdir(split_csv_dir):
        if fname.endswith(".csv"):
            shutil.copy2(os.path.join(split_csv_dir, fname),
                         os.path.join(dest_dir, fname))
            copied += 1
    print(f"Split CSVs saved: {dest_dir}/  ({copied} file(s))")

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    cfg_path = _resolve_config_path(args)
    cfg = load_config(cfg_path)
    if args.model and args.config and cfg["model"]["name"].lower() != args.model.lower():
        raise SystemExit(f"error: --model {args.model} conflicts with model.name={cfg['model']['name']} in {args.config}. "
                         f"Drop --config to use the default config of {args.model}.")
    overrides = _flag_overrides(args) + list(args.set)
    if overrides:
        print("\nApplying overrides:")
        cfg = apply_overrides(cfg, overrides)
        validate_config(cfg)
    _check_paths(cfg)
    print_config(cfg)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device : {device}")
    eval_mode = cfg["training"].get("eval_mode", "train_val_test").lower()
    fold_mode = cfg["training"].get("fold_mode", "single")
    raw_seed   = cfg["training"].get("seed", 42)
    seed_list  = [int(s.strip()) for s in str(raw_seed).split(",")]
    base_seed  = seed_list[0]   # used for all non-training_only modes

    # ── Datetime-stamped run directory ────────────────────────────────────────
    run_dir = os.path.join(cfg["logging"]["log_dir"], datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run dir: {run_dir}")

    # ── Save config snapshot ──────────────────────────────────────────────────
    saved_cfg_path = os.path.join(run_dir, "config.yaml")
    with open(saved_cfg_path, "w") as f:
        f.write(f"# base config: {cfg_path}\n")
        if overrides:
            f.write("# ── CLI overrides applied to this config ──\n")
            for item in overrides:
                f.write(f"#   {item}\n")
            f.write("\n")
        yaml.dump(dict(cfg), f, default_flow_style=False, sort_keys=False)
    print(f"Config saved to: {saved_cfg_path}")

    # ── Save split CSV record ─────────────────────────────────────────────────
    split_csv_dir = cfg["dataset"].get("split_csv_dir", None)
    split_csv     = cfg["dataset"].get("split_csv",     None)

    if split_csv_dir:
        _copy_split_csv_dir(split_csv_dir, run_dir)
    elif split_csv:
        _copy_split_csv(split_csv, run_dir)
    else:
        print("Split source   : random (no split CSV)")

    # ── Dataset splits ────────────────────────────────────────────────────────
    splits = get_splits(cfg)
    print(f"Mode   : {fold_mode} | Folds: {len(splits)} | eval_mode: {eval_mode}")

    if eval_mode == "training_only":
        fold_seeds_preview = ", ".join(str(s) for s in seed_list[:len(splits)])
        print(f"Seed strategy  : per-fold  [{fold_seeds_preview}]  "
              f"(one seed per fold from config)")
    else:
        print(f"Seed strategy  : fixed  (seed={base_seed} for all folds)")

    fold_results = []
    for split in splits:
        fold_num     = split["fold"]
        fold_dir     = os.path.join(run_dir, f"fold_{fold_num}")
        ckpt_dir     = os.path.join(fold_dir, "checkpoints")

        train_loader = split["train_loader"]
        val_loader   = split.get("val_loader")
        test_loader  = split.get("test_loader")
        fold_csv     = split.get("split_csv")

        n_train = len(train_loader.dataset) if train_loader else 0
        n_val   = len(val_loader.dataset)   if val_loader   else 0
        n_test  = len(test_loader.dataset)  if test_loader  else 0

        # ── Per-fold seed ─────────────────────────────────────────────────
        seed = _fold_seed(base_seed, fold_num, eval_mode, seed_list)
        _set_seed(seed)

        print(f"\n{'='*55}")
        print(f"Fold {fold_num}/{len(splits)} | "
              f"train={n_train} val={n_val} test={n_test} | seed={seed}")
        if fold_csv:
            print(f"  Split CSV: {os.path.basename(fold_csv)}")
        print(f"{'='*55}")

        # Fresh model per fold — weight init uses seed set above
        model   = get_model(cfg)
        process = ModelProcess(model, cfg, device, checkpoint_dir=ckpt_dir, log_dir=fold_dir)
        process.logger.info(
            f"Fold {fold_num} | eval_mode={eval_mode} | seed={seed}"
            + (" [per-fold seed: training_only mode]"
               if eval_mode == "training_only" else ""))

        if args.resume and fold_num == 1:
            process.load_checkpoint(args.resume)

        process.train(train_loader, val_loader=val_loader, test_loader=test_loader)

        # ── Collect best metrics for summary ──────────────────────────────
        best_ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pth"), map_location="cpu", weights_only=False)
        all_metrics = best_ckpt.get("metrics", {})

        # For train_val_test the final test row is appended to metrics.csv
        # post-loop (not stored in the checkpoint). Re-read it here.
        if eval_mode == "train_val_test":
            metrics_csv_path = os.path.join(fold_dir, "metrics.csv")
            if os.path.exists(metrics_csv_path):
                with open(metrics_csv_path, newline="") as _f:
                    rows = list(csv.DictReader(_f))
                final_row = next(
                    (r for r in reversed(rows)
                     if r.get("epoch", "").startswith("final")), {})
                test_cols = {k: float(v) for k, v in final_row.items()
                             if k.startswith("test_") and v}
                all_metrics.update(test_cols)

        # Gate summary columns by eval_mode
        def _keep(key: str) -> bool:
            if key.startswith("train_"): return True
            if key.startswith("val_"):
                return eval_mode in ("train_val_test", "train_val")
            if key.startswith("test_"):
                return eval_mode in ("train_val_test", "train_val", "train_test")
            return False

        fold_results.append(
            {"fold": fold_num, "seed": seed,
             **{k: v for k, v in all_metrics.items() if _keep(k)}})
        # rewritten after EVERY fold, so results survive an interrupted run
        summary_path = os.path.join(run_dir, "summary.csv")
        _write_summary(fold_results, summary_path)
        print(f"Summary updated: {summary_path}")
    print(f"\nAll folds complete. Results: {run_dir}")

def _write_summary(fold_results: list, path: str):
    """Write per-fold metrics + mean/std rows to summary CSV."""
    # seed column is informational only — exclude from mean/std calculation
    metric_keys = [k for k in fold_results[0].keys()
                   if k not in ("fold", "seed")]
    fieldnames  = ["fold", "seed"] + metric_keys

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in fold_results:
            writer.writerow(
                {k: (f"{v:.4f}" if isinstance(v, float) else v)
                 for k, v in row.items()})

        mean_row = {"fold": "mean", "seed": "-"}
        std_row  = {"fold": "std",  "seed": "-"}
        for k in metric_keys:
            vals = [r[k] for r in fold_results if isinstance(r.get(k), float)]
            if vals:
                mean_row[k] = f"{float(np.mean(vals)):.4f}"
                std_row[k]  = f"{float(np.std(vals)):.4f}"
        writer.writerow(mean_row)
        writer.writerow(std_row)

if __name__ == "__main__":
    main()
