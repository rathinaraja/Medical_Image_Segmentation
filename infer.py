"""
infer.py  —  predict masks for new images / volumes (no ground truth needed)
-----------------------------------------------------------------------------
    # 2D patches  -> <name>_pred.png          (binary: 0/255, multi-class: class ids)
    python infer.py --config logs/.../config.yaml --checkpoint logs/.../best_model.pth \\
                    --images_dir /data/new_patches --output_dir predictions

    # 3D volumes  -> <name>_pred.nii.gz / .npy   (label volume, same geometry as the input)
    python infer.py --config logs/.../config.yaml --checkpoint .../best_model.pth --images_dir /data/new_volumes

Besides the masks, predictions.csv lists every input with the fraction of pixels/voxels per class.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.amp import autocast
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

from modules           import get_model
from utils.config      import load_config, print_config, apply_overrides, validate_config
from utils.inference3d import forward_logits


class PatchDataset(Dataset):
    """Images only (2D)."""
    IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

    def __init__(self, images_dir, img_size=(512, 512)):
        self.img_size    = img_size
        self.image_paths = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in self.IMG_EXTENSIONS)
        if not self.image_paths:
            raise RuntimeError(f"No images found in: {images_dir}")
        print(f"Found {len(self.image_paths)} images in {images_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = TF.resize(image, self.img_size, interpolation=Image.BILINEAR)
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return image, str(self.image_paths[idx])


def parse_args():
    p = argparse.ArgumentParser(description="Segmentation Inference (2D / 3D, no masks needed)")
    p.add_argument("--config",     required=True, help="YAML config (the config.yaml saved in the run folder works)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images_dir", required=True, help="Folder with input images / volumes")
    p.add_argument("--output_dir", default=None, help="Default: <images_dir>/../predictions")
    p.add_argument("--device",     default=None)
    p.add_argument("--batch_size", type=int, default=None, help="2D only")
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="Override any config key")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    if args.set:
        cfg = apply_overrides(cfg, args.set); validate_config(cfg)
    print_config(cfg)

    if not os.path.isdir(args.images_dir):
        raise SystemExit(f"error: folder does not exist: {args.images_dir}")
    device     = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    is3d       = cfg["dataset"].get("spatial_dims", 2) == 3
    n_classes  = cfg["model"]["n_classes"]
    amp        = cfg["training"].get("amp", True) and device.type == "cuda"
    num_workers = cfg["dataset"].get("num_workers", 4)
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.images_dir.rstrip("/\\")), "predictions")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Device      : {device}\nOutput dir  : {output_dir}")

    model = get_model(cfg)
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Checkpoint  : {args.checkpoint}  (epoch {ckpt.get('epoch', '?')})")

    if is3d:
        from utils.dataset3d import VolumeInferenceDataset, save_volume, split_name
        dataset    = VolumeInferenceDataset(args.images_dir, cfg["model"]["n_channels"], cfg["dataset"].get("clip_percentiles"))
        batch_size = 1
    else:
        dataset    = PatchDataset(args.images_dir, tuple(cfg["dataset"].get("img_size", [512, 512])))
        batch_size = args.batch_size or cfg["training"]["batch_size"]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    rows, saved = [], 0
    print("\nRunning inference ...")
    with torch.no_grad():
        for images, paths in loader:
            images = images.to(device, non_blocking=True)
            with autocast("cuda", enabled=amp):
                logits = forward_logits(model, images, cfg, amp=amp)
            preds = logits.argmax(dim=1).cpu().numpy()
            for pred, src in zip(preds, paths):
                if is3d:
                    stem, ext = split_name(Path(src))
                    out_name  = f"{stem}_pred{ext}"
                    save_volume(pred, os.path.join(output_dir, out_name), ref_path=src)
                else:
                    out_name = Path(src).stem + "_pred.png"
                    arr = (pred * 255 if n_classes == 2 else pred).astype(np.uint8)
                    Image.fromarray(arr).save(os.path.join(output_dir, out_name))
                row = {"input": Path(src).name, "prediction": out_name}
                row.update({f"frac_class_{c}": f"{float((pred == c).mean()):.4f}" for c in range(n_classes)})
                rows.append(row)
                saved += 1
            print(f"  Processed {saved}/{len(dataset)}", end="\r")

    csv_path = os.path.join(output_dir, "predictions.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nDone. {saved} predictions saved to: {output_dir}\nSummary CSV: {csv_path}")


if __name__ == "__main__":
    main()
