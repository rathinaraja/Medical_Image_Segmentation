"""
utils/dataset3d.py
------------------
3D (volumetric) counterpart of SegmentationDataset.

Supported file formats  : .nii / .nii.gz (needs `pip install nibabel`)  and  .npy
Layout (identical to 2D): images_dir/<case>.<ext>   masks_dir/<case>.<ext>   (same stem; ext may differ)

Axis conventions (internal tensors are always [C, D, H, W] / [D, H, W])
  .npy    image: [D,H,W] or [C,D,H,W];   mask: [D,H,W]
  NIfTI   image: [X,Y,Z] or [X,Y,Z,C];   mask: [X,Y,Z]   ->  D = Z,  H = X,  W = Y
Masks hold integer class ids (0,1,2..); binary masks stored as 0/255 are mapped to 0/1.

Two modes
  mode="train" : returns a random patch_size crop (with foreground oversampling) + augmentation.
                 `patches_per_volume` repeats every volume per epoch (an epoch has more iterations).
  mode="eval"  : returns the FULL volume (batch size is forced to 1 by the loader);
                 inference uses sliding windows (utils/inference3d.py).
"""
import random
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

VOL_EXTENSIONS = (".nii.gz", ".nii", ".npy")


def split_name(p: Path):
    n = p.name
    if n.lower().endswith(".nii.gz"):
        return n[:-7], ".nii.gz"
    return p.stem, p.suffix.lower()


def _nib():
    try:
        import nibabel as nib
        return nib
    except ImportError as e:
        raise ImportError("NIfTI support needs nibabel:  pip install nibabel") from e


def load_volume(path, is_mask=False) -> np.ndarray:
    """Image -> float32 [C,D,H,W];  mask -> int64 [D,H,W]."""
    path = Path(path)
    _, ext = split_name(path)
    if ext == ".npy":
        arr = np.load(path)
        if is_mask:
            return arr.astype(np.int64)
        arr = arr.astype(np.float32)
        return arr[None] if arr.ndim == 3 else arr
    if ext in (".nii", ".nii.gz"):
        arr = np.asanyarray(_nib().load(str(path)).dataobj)
        if is_mask:
            return np.transpose(arr, (2, 0, 1)).astype(np.int64)
        arr = arr.astype(np.float32)
        return np.transpose(arr, (2, 0, 1))[None] if arr.ndim == 3 else np.transpose(arr, (3, 2, 0, 1))
    raise ValueError(f"Unsupported volume format: {path.name}")


def save_volume(pred: np.ndarray, out_path, ref_path=None):
    """Save a predicted label volume [D,H,W] as .npy or .nii(.gz). For NIfTI the affine of ref_path is reused."""
    out_path = Path(out_path)
    _, ext = split_name(out_path)
    pred = pred.astype(np.uint8)
    if ext == ".npy":
        np.save(out_path, pred)
        return
    nib = _nib()
    arr = np.transpose(pred, (1, 2, 0))                 # back to [X,Y,Z]
    affine, header = np.eye(4), None
    if ref_path is not None and split_name(Path(ref_path))[1] in (".nii", ".nii.gz"):
        ref = nib.load(str(ref_path)); affine, header = ref.affine, ref.header
    nib.save(nib.Nifti1Image(arr, affine, header), str(out_path))


def _normalize(img: np.ndarray, clip: Optional[Sequence[float]]) -> np.ndarray:
    """Per-channel z-score over the volume (non-zero voxels if the volume has a zero background)."""
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        v = img[c]
        nz = v[v != 0]
        ref = nz if nz.size > 0.1 * v.size else v.ravel()
        if clip:
            lo, hi = np.percentile(ref, clip)
            v = np.clip(v, lo, hi); ref = np.clip(ref, lo, hi)
        out[c] = (v - ref.mean()) / (ref.std() + 1e-8)
    return out


def _pad_to_min(arr, size, value=0):
    """Pad the last len(size) axes of arr up to at least `size`."""
    nd = len(size)
    pads = [(0, 0)] * (arr.ndim - nd)
    for s, t in zip(arr.shape[-nd:], size):
        extra = max(0, t - s)
        pads.append((extra // 2, extra - extra // 2))
    return np.pad(arr, pads, constant_values=value) if any(p != (0, 0) for p in pads) else arr


class SegmentationDataset3D(Dataset):
    def __init__(self, images_dir, masks_dir, n_channels=1, patch_size=(64, 128, 128),
                 mode="train", transform=None, fg_oversample=0.33,
                 patches_per_volume=1, clip_percentiles=None):
        self.images_dir, self.masks_dir = Path(images_dir), Path(masks_dir)
        self.n_channels  = n_channels
        self.patch_size  = tuple(patch_size)
        self.mode        = mode
        self.transform   = transform
        self.fg_oversample = fg_oversample
        self.clip        = clip_percentiles
        self.full_volume = (mode == "eval")                     # read by utils.dataset._make_loader
        self.patches_per_volume = patches_per_volume if mode == "train" else 1

        self.image_paths = sorted(p for p in self.images_dir.iterdir()
                                  if p.name.lower().endswith(VOL_EXTENSIONS))
        if not self.image_paths:
            raise RuntimeError(f"No .nii/.nii.gz/.npy volumes found in {images_dir}")
        self.mask_paths = []
        for p in self.image_paths:
            stem, _ = split_name(p)
            m = next((self.masks_dir / f"{stem}{e}" for e in VOL_EXTENSIONS
                      if (self.masks_dir / f"{stem}{e}").exists()), None)
            if m is None:
                raise FileNotFoundError(f"No matching mask for '{p.name}' in {masks_dir}")
            self.mask_paths.append(m)

    def __len__(self):
        return len(self.image_paths)

    def _crop(self, img, msk):
        ps = self.patch_size
        img, msk = _pad_to_min(img, ps), _pad_to_min(msk, ps)
        D, H, W = msk.shape
        if random.random() < self.fg_oversample and msk.any():
            zz, yy, xx = np.nonzero(msk)
            k = random.randrange(len(zz))
            ctr = (zz[k], yy[k], xx[k])
            start = [int(np.clip(c - p // 2, 0, s - p)) for c, p, s in zip(ctr, ps, (D, H, W))]
        else:
            start = [random.randint(0, s - p) for p, s in zip(ps, (D, H, W))]
        sl = tuple(slice(s, s + p) for s, p in zip(start, ps))
        return img[(slice(None),) + sl], msk[sl]

    def __getitem__(self, idx):
        img = load_volume(self.image_paths[idx])
        msk = load_volume(self.mask_paths[idx], is_mask=True)
        if img.shape[0] != self.n_channels:
            raise ValueError(f"{self.image_paths[idx].name}: {img.shape[0]} channel(s) but model.n_channels={self.n_channels}")
        if img.shape[1:] != msk.shape:
            raise ValueError(f"Image/mask shape mismatch for {self.image_paths[idx].name}: {img.shape[1:]} vs {msk.shape}")
        if msk.max() > 1 and set(np.unique(msk).tolist()) <= {0, 255}:
            msk = (msk // 255)
        img = _normalize(img, self.clip)
        if self.mode == "train":
            img, msk = self._crop(img, msk)
            if self.transform:
                img, msk = self.transform(img, msk)
        return (torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(msk, dtype=np.int64)))


class VolumeInferenceDataset(Dataset):
    """Images only (no masks) — used by infer.py. Returns (normalised [C,D,H,W], path)."""
    def __init__(self, images_dir, n_channels=1, clip_percentiles=None):
        self.n_channels, self.clip = n_channels, clip_percentiles
        self.image_paths = sorted(p for p in Path(images_dir).iterdir() if p.name.lower().endswith(VOL_EXTENSIONS))
        if not self.image_paths:
            raise RuntimeError(f"No .nii/.nii.gz/.npy volumes found in {images_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = _normalize(load_volume(self.image_paths[idx]), self.clip)
        return torch.from_numpy(np.ascontiguousarray(img)), str(self.image_paths[idx])
