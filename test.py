"""
test.py  —  evaluate a trained checkpoint (2D images or 3D volumes) and record ALL metrics to CSV
-------------------------------------------------------------------------------------------------
Same metrics as during training: loss (the training loss), pixel accuracy, mean IoU, Dice.

    # a folder of images + masks
    python test.py --config logs/.../config.yaml --checkpoint logs/.../fold_1/checkpoints/best_model.pth \\
                   --images_dir /data/test/images --masks_dir /data/test/masks --save_preds

    # only the test rows of a split CSV (images_dir / masks_dir taken from the config)
    python test.py --config logs/.../config.yaml --checkpoint .../best_model.pth \\
                   --split_csv splits/split_train_val_test/split_train_val_test_SRC_fold1.csv --split_col test

The config written by train.py (config.yaml inside the run folder) can be passed directly as --config.

Outputs in --output_dir (default: next to the checkpoint):
    test_results_<time>.csv         one row: aggregate metrics (+ checkpoint, epoch, dataset info)
    per_sample_metrics_<time>.csv   one row per image/volume: pixel_acc, mean_iou, dice, gt/pred foreground fraction
    predictions/                    (--save_preds) *_pred.png (2D) or *_pred.nii.gz / .npy (3D)
"""
import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.amp import autocast
from torch.utils.data import DataLoader, Subset

from modules               import get_model
from utils.config          import load_config, print_config, apply_overrides, validate_config
from utils.dataset         import SegmentationDataset, _load_csv_indices
from utils.metrics         import MetricTracker, pixel_accuracy, mean_iou, dice_score
from utils.augmentations   import get_val_augmentations
from utils.inference3d     import forward_logits
from utils.train_utils     import build_loss


def parse_args():
    p = argparse.ArgumentParser(description="Segmentation Model Evaluation (2D / 3D)")
    p.add_argument("--config",     required=True, help="YAML config (the config.yaml saved in the run folder works)")
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--images_dir", default=None, help="Override dataset.images_dir")
    p.add_argument("--masks_dir",  default=None, help="Override dataset.masks_dir")
    p.add_argument("--split_csv",  default=None, help="Evaluate only the files listed in this CSV column")
    p.add_argument("--split_col",  default="test", help="CSV column to evaluate (train | val | test)")
    p.add_argument("--device",     default=None, help="cuda, cuda:0, cpu (default: auto)")
    p.add_argument("--batch_size", type=int, default=None, help="2D only (3D always uses 1 volume per step)")
    p.add_argument("--save_preds", action="store_true", help="Save predicted masks / volumes")
    p.add_argument("--output_dir", default=None, help="Where results are written (default: checkpoint folder)")
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="Override any config key")
    return p.parse_args()


def load_model(cfg, checkpoint_path, device):
    model = get_model(cfg)
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Loaded checkpoint: {checkpoint_path}\nTrained epoch    : {ckpt.get('epoch', 'unknown')}")
    return model, ckpt.get("epoch", "unknown")


def build_eval_loader(cfg, images_dir, masks_dir, batch_size, num_workers, split_csv=None, split_col="test"):
    ds_cfg = cfg["dataset"]
    if ds_cfg.get("spatial_dims", 2) == 3:                       # 3D: full volumes, batch size 1
        from utils.dataset3d import SegmentationDataset3D
        dataset = SegmentationDataset3D(images_dir, masks_dir, n_channels=cfg["model"]["n_channels"],
                                        patch_size=ds_cfg["patch_size"], mode="eval",
                                        clip_percentiles=ds_cfg.get("clip_percentiles"))
        batch_size = 1
    else:
        dataset = SegmentationDataset(images_dir=images_dir, masks_dir=masks_dir,
                                      img_size=tuple(ds_cfg.get("img_size", [512, 512])),
                                      transform=get_val_augmentations())
    indices = list(range(len(dataset)))
    if split_csv:
        indices = _load_csv_indices(split_csv, dataset, split_col)
        if not indices:
            raise SystemExit(f"No files in column '{split_col}' of {split_csv}")
    names  = [dataset.image_paths[i] for i in indices]
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    print(f"Dataset          : {len(indices)} {'volumes' if ds_cfg.get('spatial_dims', 2) == 3 else 'images'}"
          + (f"  (CSV column '{split_col}')" if split_csv else ""))
    return loader, names


def save_predictions(preds_batch, image_paths, output_dir, n_classes):
    """2D -> PNG (binary stored as 0/255, multi-class as class ids); 3D -> .nii.gz / .npy label volume."""
    os.makedirs(output_dir, exist_ok=True)
    for pred, img_path in zip(preds_batch, image_paths):
        if pred.dim() == 3:
            from utils.dataset3d import save_volume, split_name
            stem, ext = split_name(Path(img_path))
            save_volume(pred.numpy(), os.path.join(output_dir, f"{stem}_pred{ext}"), ref_path=img_path)
            continue
        arr = pred.numpy().astype(np.uint8)
        if n_classes == 2:
            arr = arr * 255
        Image.fromarray(arr).save(os.path.join(output_dir, Path(img_path).stem + "_pred.png"))


@torch.no_grad()
def evaluate(model, loader, names, cfg, device, save_preds, pred_dir):
    n_classes = cfg["model"]["n_classes"]
    amp       = cfg["training"].get("amp", True) and device.type == "cuda"
    criterion = build_loss(cfg["training"].get("loss", "cross_entropy"), n_classes)
    tracker, rows, k = MetricTracker(), [], 0

    for images, masks in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        with autocast("cuda", enabled=amp):
            logits = forward_logits(model, images, cfg, amp=amp)
            loss   = criterion(logits, masks)
        preds, m_cpu, n = logits.argmax(dim=1).cpu(), masks.cpu(), images.size(0)

        tracker.update("loss",      loss.item(),                          n=n)
        tracker.update("pixel_acc", pixel_accuracy(preds, m_cpu),         n=n)
        tracker.update("mean_iou",  mean_iou(preds, m_cpu, n_classes),    n=n)
        tracker.update("dice",      dice_score(preds, m_cpu, n_classes),  n=n)

        for b in range(n):
            rows.append({"sample": names[k + b].name,
                         "pixel_acc": pixel_accuracy(preds[b], m_cpu[b]),
                         "mean_iou":  mean_iou(preds[b], m_cpu[b], n_classes),
                         "dice":      dice_score(preds[b], m_cpu[b], n_classes),
                         "gt_fg_fraction":   float((m_cpu[b] > 0).float().mean()),
                         "pred_fg_fraction": float((preds[b] > 0).float().mean())})
        if save_preds:
            save_predictions(preds, [str(p) for p in names[k:k + n]], pred_dir, n_classes)
        k += n
    return tracker.summary(), rows


def _write_csv(path, rows, fmt=True):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if fmt and isinstance(v, float) else v) for k, v in r.items()})


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    if args.set:
        cfg = apply_overrides(cfg, args.set); validate_config(cfg)
    print_config(cfg)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device           : {device}")
    images_dir = args.images_dir or cfg["dataset"]["images_dir"]
    masks_dir  = args.masks_dir  or cfg["dataset"]["masks_dir"]
    for d in (images_dir, masks_dir):
        if not os.path.isdir(d):
            raise SystemExit(f"error: folder does not exist: {d}")
    output_dir = args.output_dir or os.path.dirname(args.checkpoint)
    os.makedirs(output_dir, exist_ok=True)
    pred_dir = os.path.join(output_dir, "predictions") if args.save_preds else None

    model, trained_epoch = load_model(cfg, args.checkpoint, device)
    loader, names = build_eval_loader(cfg, images_dir, masks_dir,
                                      args.batch_size or cfg["training"]["batch_size"],
                                      cfg["dataset"].get("num_workers", 4), args.split_csv, args.split_col)

    print("\nRunning evaluation ...")
    metrics, rows = evaluate(model, loader, names, cfg, device, args.save_preds, pred_dir)

    print("\n" + "=" * 45 + "\n Evaluation Results\n" + "=" * 45)
    for k, v in metrics.items():
        print(f"  {k:<15}: {v:.4f}")
    print("=" * 45)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    agg = {"timestamp": ts, "checkpoint": args.checkpoint, "trained_epoch": trained_epoch,
           "images_dir": images_dir, "split_csv": args.split_csv or "", "split_col": args.split_col if args.split_csv else "",
           "n_samples": len(rows), **metrics}
    _write_csv(os.path.join(output_dir, f"test_results_{ts}.csv"), [agg])
    _write_csv(os.path.join(output_dir, f"per_sample_metrics_{ts}.csv"), rows)
    print(f"\nResults saved to : {os.path.join(output_dir, f'test_results_{ts}.csv')}")
    print(f"Per-sample CSV   : {os.path.join(output_dir, f'per_sample_metrics_{ts}.csv')}")
    if args.save_preds:
        print(f"Predictions saved: {pred_dir}")


if __name__ == "__main__":
    main()
