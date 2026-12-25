# SegFramework: a 2D / 3D Semantic Segmentation Benchmark

A PyTorch framework for benchmarking semantic-segmentation architectures on **any** image/mask dataset, 2D (PNG/JPG/TIFF) or 3D (NIfTI/NumPy volumes). One command trains, validates and tests a model with k-fold or single-split protocols, writes every metric to CSV, and produces predictions.

- 15 architectures in one registry (CNN, Transformer, foundation-model-style, Mamba-style); 6 of them also run in 3D.
- Everything is configurable from the command line (`--model`, `--lr`, `--img_size`, ... and a generic `--set section.key=value`).
- Train / validation / test results are saved as CSV during training and again at evaluation time.
- nnU-Net is **not** part of this code base; it is run through its own pipeline.

---

## Table of Contents

1. [Models](#1-models)
2. [Installation](#2-installation)
3. [Project structure](#3-project-structure)
4. [Quick start (end to end)](#4-quick-start-end-to-end)
5. [Data preparation](#5-data-preparation) (incl. image sizes and CPU/GPU)
6. [Training: command-line reference](#6-training-command-line-reference)
7. [Configuration files](#7-configuration-files)
8. [Outputs and CSV files](#8-outputs-and-csv-files)
9. [Testing, inference and visualisation](#9-testing-inference-and-visualisation)
10. [3D details](#10-3d-details)
11. [Per-model notes](#11-per-model-notes)
12. [Optional data utilities](#12-optional-data-utilities)
13. [Public datasets for benchmarking](#13-public-datasets-for-benchmarking)
14. [Adding a new model](#14-adding-a-new-model)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. Models

Sorted by publication year. **3D** = the model also runs on volumes (`--spatial_dims 3`).

| # | Architecture (`--model`) | Year | Type | 3D | Notes |
|---|---|---|---|:-:|---|
| 1 | U-Net (`unet`) | 2015 | CNN | yes | Encoder-decoder with skip connections |
| 2 | SegNet (`segnet`) | 2015 | CNN | no | Max-pooling indices for up-sampling |
| 3 | Attention U-Net (`attention_unet`) | 2018 | CNN + attention | yes | Attention gates on skips |
| 4 | UNet++ (`unetpp`) | 2018 | CNN | yes | Nested dense skips (`deep_supervision` option) |
| 5 | DeepLabv3+ (`deeplabv3plus`) | 2018 | CNN | yes | ResNet-N-D encoder + ASPP + light decoder |
| 6 | UNet 3+ (`unet3plus`) | 2020 | CNN | yes | Full-scale skips (no deep supervision / CGM) |
| 7 | nnU-Net | 2021 | CNN | external | Separate pipeline (`nnUNet/` folder, not in this repo) |
| 8 | SegFormer (`segformer`) | 2021 | Transformer | no | Hierarchical ViT + MLP decoder |
| 9 | Swin-UNet (`swinunet`) | 2021 | Transformer | no | Swin U-shaped network, fixed 224 input |
| 10 | Mask2Former (`mask2former`) | 2022 | Transformer | yes | Masked-attention query decoder, **simplified** (see below) |
| 11 | TransUNet (`transunet`) | 2024 | Hybrid | no | CNN encoder + Transformer bottleneck |
| 12 | SAM2-UNet (`sam2unet`) | 2024 | Foundation-style | no | timm ViT-B/16 encoder + adapters + U-Net decoder |
| 13 | KongNet (`kongnet`) | 2025 | CNN + attention | no | SCSE attention |
| 14 | MCP-MedSAM (`mcpmedsam`) | 2025 | Lightweight ViT | no | Lightweight encoder trained from scratch |
| 15 | Swin-UMamba (`swinumamba`) | 2025 | Hybrid Mamba | no | Swin encoder + Mamba-style decoder |
| 16 | SAMba-UNet (`sambaunet`) | 2026 | Hybrid Mamba | no | ViT encoder + Mamba-style bottleneck + conv decoder |

Fidelity notes (state these when reporting results):

- **Mask2Former**: keeps learnable queries, masked cross-attention and semantic inference. The pixel decoder is a convolutional FPN, there is no Hungarian matching or auxiliary losses, and the semantic scores are returned as log-probabilities so the framework's `cross_entropy | dice | dice_ce` losses apply. Defaults: 50 queries, 6 decoder layers.
- **Mamba models** (`swinumamba`, `sambaunet`) use simplified pure-PyTorch state-space blocks, not the CUDA `mamba_ssm` kernels.
- **`sam2unet`** uses a timm ViT-B/16 (ImageNet weights) as encoder, not the original SAM2 Hiera encoder. **`sambaunet`** is a loose re-implementation. **`mcpmedsam`** is a lightweight encoder trained from scratch.
- **DeepLabv3+ / Mask2Former** in 3D are trained from scratch; ImageNet weights exist only in 2D.

---

## 2. Installation

```bash
conda env create -f environment.yml && conda activate seg_framework   # or:
pip install -r requirements.txt
```

`requirements.txt` covers every module: torch, torchvision, timm, numpy, Pillow, PyYAML, scikit-learn, nibabel (NIfTI), matplotlib and scipy (visualisation). Install the PyTorch build that matches your CUDA version from pytorch.org if needed.

---

## 3. Project structure

```
train.py                  # train / validate / test (k-fold or single split), 2D and 3D
test.py                   # evaluate a checkpoint, write CSVs, optionally save predictions
infer.py                  # predict on new images / volumes without masks
visualization_generation.py   # 2D 5-panel figures (image, GT, prediction, ...) + viz_metrics.csv
configs/                  # one YAML per model (2D); configs/3d/ for the six 3D-capable models
modules/                  # model code; modules/__init__.py holds MODEL_REGISTRY
  common/                 #   N-D building blocks, N-D ResNet
utils/
  config.py               # YAML loading, CLI overrides, validation
  dataset.py, dataset3d.py, augmentations*.py   # data loading
  train_utils.py, metrics.py, logger.py, inference3d.py
  split_generator_random.py                 # build CSV splits
  split_generator_patient_level_stratified.py   # optional, slide-level splits
  data_augmentation_copy_paste.py           # optional, 2D class-balance augmentation
```

---

## 4. Quick start (end to end)

### 2D

```bash
# 1. data:   data/images/a.png ...   data/masks/a.png ...   (same file stems)
# 2. (optional) fixed k-fold splits
python utils/split_generator_random.py --images_dir data/images --dataset_name MYSET \
       --folds 5 --val_split 0.16 --test_split 0.2 --output_dir splits

# 3. train (5-fold, with fixed splits)
python train.py --model unet --images_dir data/images --masks_dir data/masks \
       --split_csv_dir splits/split_train_val_test --n_classes 2 --img_size 512 512 \
       --epochs 200 --batch_size 4 --log_dir logs/unet_myset

# 3b. or without CSVs: random split inside train.py
python train.py --model unet --images_dir data/images --masks_dir data/masks \
       --fold_mode single --val_split 0.16 --test_split 0.2

# 4. results:   logs/unet_myset/<timestamp>/summary.csv   (+ fold_k/metrics.csv)
# 5. re-test a checkpoint and save predicted masks
python test.py --config logs/unet_myset/<ts>/config.yaml \
       --checkpoint logs/unet_myset/<ts>/fold_1/checkpoints/best_model.pth \
       --split_csv splits/split_train_val_test/split_train_val_test_MYSET_fold1.csv --split_col test --save_preds
# 6. predict on new images
python infer.py --config logs/unet_myset/<ts>/config.yaml \
       --checkpoint logs/unet_myset/<ts>/fold_1/checkpoints/best_model.pth \
       --images_dir new_images --output_dir predictions
# 7. figures
python visualization_generation.py --config logs/unet_myset/<ts>/config.yaml \
       --checkpoint logs/unet_myset/<ts>/fold_1/checkpoints/best_model.pth \
       --images_dir data/images --masks_dir data/masks --output_dir viz --n 20 --random
```

### 3D

```bash
# data/images/case01.nii.gz   data/masks/case01.nii.gz   (same stems; .nii, .nii.gz or .npy)
python train.py --model unet3plus --spatial_dims 3 --n_channels 1 --n_classes 2 \
       --images_dir data/images --masks_dir data/masks \
       --patch_size 64 128 128 --batch_size 2 --epochs 300 --log_dir logs/unet3plus_ct
```

`--model X --spatial_dims 3` automatically loads `configs/3d/X_3d.yaml`. `test.py` and `infer.py` work the same way (sliding window, predictions written as `.nii.gz` or `.npy`).

---

## 5. Data preparation

| Item | Requirement |
|---|---|
| Layout | `images_dir` and `masks_dir`; image and mask share the **file stem** (`a.png` <-> `a.png` / `a_mask.png` is *not* matched; keep stems identical) |
| 2D images | PNG, JPG, TIFF, BMP; RGB (`n_channels: 3`) or grayscale (`n_channels: 1`) |
| 2D masks | Single-channel. Binary masks stored as 0/255 are mapped to 0/1 automatically. Multi-class masks hold class ids 0 .. `n_classes-1` |
| 3D volumes | `.nii`, `.nii.gz` (needs nibabel) or `.npy`; masks are integer labels (0/255 is mapped to 0/1) |
| Axes (3D) | Internally `[C, D, H, W]`. `.npy` = `[D,H,W]` or `[C,D,H,W]`; NIfTI `[X,Y,Z]` is read as D=Z, H=X, W=Y |
| Classes | `n_classes` counts the background (binary = 2) |
| Resizing | 2D images are resized to `img_size`; masks use nearest-neighbour |
| Splits | Either `split_csv_dir` (one CSV per fold, columns `train`, `val`, `test` holding file names **with extension**) or random splits made on the fly from `val_split` / `test_split` |

CSV file names must start with `split_` and contain `fold<k>`; `utils/split_generator_random.py` produces them (it recognises 2D and 3D extensions).

```bash
python utils/split_generator_random.py --images_dir data/images --dataset_name MYSET \
       --folds 5 --val_split 0.16 --test_split 0.2 --seed 42 --output_dir splits
# writes splits/split_train_val_test/, split_train_val/, split_train_test/, split_training_only/
```

Pick the folder that matches `--eval_mode` (`train_val_test`, `train_val`, `train_test`, `training_only`).

---

## 5a. Image size and hardware

**Varying image sizes.** Images and masks inside one dataset may have different shapes.
- 2D: every image and mask is resized to `dataset.img_size` (bilinear for images, nearest-neighbour for masks), so any mix of sizes works. Set `--img_size H W` per dataset (H and W divisible by 32 for most models). Predictions from `test.py` / `infer.py` are written at `img_size`, not at the original resolution; resize them back if needed. Models with a fixed size need a matching `model.img_size`: `swinunet` (224) and `transunet` (see section 11). All other models are fully convolutional or size-agnostic.
- 3D: volumes of different shapes are supported. Training uses random `patch_size` crops (volumes smaller than the patch are padded) and inference runs a sliding window over the full volume, so no resizing is needed. Resample to a common voxel spacing beforehand.
- A mask must have the same shape as its image.

**CPU / GPU.** `--device cpu`, `--device cuda`, `--device cuda:1` (also accepted by `test.py`, `infer.py` and `visualization_generation.py`). Without the flag, a GPU is used when available. `CUDA_VISIBLE_DEVICES=1` also works. Use `--no_amp` on CPU; AMP applies only to GPU. Single-GPU training only (no multi-GPU / DDP).

---

## 6. Training: command-line reference

`python train.py [flags]`. A flag overrides the YAML value. Without `--config`, `--model` selects `configs/<model>.yaml` (or `configs/3d/<model>_3d.yaml` with `--spatial_dims 3`).

| Flag | Config key | Meaning |
|---|---|---|
| `--config PATH` | n/a | Use this YAML (wins over `--model`) |
| `--model NAME` | `model.name` | Architecture, see section 1 |
| `--n_channels`, `--n_classes` | `model.*` | Input channels, classes incl. background |
| `--spatial_dims {2,3}` | `dataset.spatial_dims` | 2D or 3D |
| `--images_dir`, `--masks_dir` | `dataset.*` | Data folders |
| `--split_csv_dir` / `--split_csv` | `dataset.*` | Folder of fold CSVs / single CSV |
| `--img_size H W` | `dataset.img_size` | 2D input size |
| `--patch_size D H W` | `dataset.patch_size` | 3D training patch / sliding window |
| `--num_workers` | `dataset.num_workers` | Data-loader workers |
| `--val_split`, `--test_split` | `dataset.*` | Random-split fractions |
| `--augment` / `--no_augment` | `dataset.augment` | Toggle augmentation |
| `--fold_mode {single,kfold}` | `training.fold_mode` | Protocol |
| `--folds N` | `training.n_folds` | Number of folds |
| `--eval_mode` | `training.eval_mode` | `train_val_test`, `train_val`, `train_test`, `training_only` |
| `--seed`, `--epochs`, `--batch_size` | `training.*` | Basics |
| `--lr`, `--weight_decay` | `training.learning_rate`, `training.weight_decay` | Optimiser |
| `--loss` | `training.loss` | `cross_entropy`, `dice`, `dice_ce` |
| `--patience` | `training.early_stopping_patience` | Early stopping |
| `--optimizer`, `--momentum` | `optimizer.*` | `adam`, `adamw`, `sgd` |
| `--scheduler`, `--min_lr` | `scheduler.*` | `cosine`, `step`, `plateau` |
| `--amp` / `--no_amp` | `training.amp` | Mixed precision |
| `--log_dir` | `logging.log_dir` | Output root |
| `--device` | n/a | `cuda`, `cuda:1`, `cpu` |
| `--resume PATH` | n/a | Resume from a checkpoint |
| `--set a.b=v [c.d=v ...]` | any key | Generic override; may be repeated. Values are parsed as bool / null / int / float / list |

Examples:

```bash
python train.py --model segformer --images_dir D/img --masks_dir D/msk --img_size 512 512 --lr 6e-5
python train.py --model unetpp --set model.deep_supervision=false model.base_filters=32
python train.py --model transunet --set model.img_size=256 --img_size 256 256
python train.py --model sam2unet --set model.pretrained=false          # offline, no weight download
CUDA_VISIBLE_DEVICES=1 python train.py --model unet --device cuda
```

Paths and options are validated before training; a missing folder or CSV gives a readable error.

---

## 7. Configuration files

Each YAML has the sections `model`, `dataset`, `training`, `optimizer`, `scheduler`, `logging`. The shipped configs use placeholder paths (`data/images`, `data/masks`) and random splits; set the real paths on the command line or in the YAML.

| Section | Key | Meaning |
|---|---|---|
| `model` | `name`, `n_channels`, `n_classes`, model-specific options (e.g. `base_filters`, `bilinear`, `pretrained`, `img_size`) | See section 11 |
| `dataset` | `spatial_dims`, `images_dir`, `masks_dir`, `split_csv_dir`, `split_csv`, `img_size`, `num_workers`, `augment`, `val_split`, `test_split` | |
| `dataset` (3D) | `patch_size`, `patches_per_volume`, `fg_oversample`, `clip_percentiles`, `sw_overlap`, `sw_batch_size` | See section 10 |
| `training` | `fold_mode`, `n_folds`, `seed`, `eval_mode`, `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `amp`, `early_stopping_patience`, `loss` | |
| `optimizer` | `name`, `momentum` | |
| `scheduler` | `name`, `step_size`, `gamma`, `min_lr` | |
| `logging` | `log_dir`, `log_interval` | |

---

## 8. Outputs and CSV files

Each `train.py` run creates `<log_dir>/<timestamp>/`:

```
config.yaml                 # exact config used (header lists base config + CLI overrides)
summary.csv                 # one row per fold + mean + std; rewritten after every fold
fold_1/
  metrics.csv               # per-epoch train/val metrics; last row epoch=final_test holds test metrics
  <model>_fold_1_<time>.log
  checkpoints/best_model.pth, last_model.pth
fold_2/ ...
```

- `metrics.csv` columns: `epoch, lr, train_loss, train_acc, train_iou, train_dice, val_loss, val_acc, val_iou, val_dice, test_*` (test values appear in the `final_test` row).
- `summary.csv` columns: `fold, seed, train_*, val_*, test_*` (values from the best epoch / final test), followed by `mean` and `std` rows.
- `test.py` writes next to the checkpoint (or `--output_dir`): `test_results_<ts>.csv` (aggregate loss / pixel_acc / mean_iou / dice) and `per_sample_metrics_<ts>.csv` (one row per image or volume, with `gt_fg_fraction`, `pred_fg_fraction`). `--save_preds` adds a `predictions/` folder.
- `infer.py` writes the predicted masks and `predictions.csv` (`input, prediction, frac_class_k`).
- `visualization_generation.py` writes `*_viz.png` and `viz_metrics.csv`.

Metrics: pixel accuracy, mean IoU and Dice (macro over classes), computed over the whole test set.

---

## 9. Testing, inference and visualisation

```bash
python test.py  --config CFG --checkpoint CKPT [--images_dir D --masks_dir M] \
                [--split_csv FOLD.csv --split_col test] [--save_preds] [--output_dir OUT] [--set k=v]
python infer.py --config CFG --checkpoint CKPT --images_dir NEW --output_dir OUT [--set k=v]
python visualization_generation.py --config CFG --checkpoint CKPT --images_dir D --masks_dir M \
                --output_dir OUT [--n 20 --random]
```

- Use the `config.yaml` saved in the run folder so the architecture matches the checkpoint.
- Binary 2D predictions are saved as 0/255 PNG; multi-class as class-id PNG; 3D as `*_pred.nii.gz` (or `.npy`).
- `visualization_generation.py` is 2D only.

---

## 10. 3D details

- Training samples random `patch_size` crops (`[D,H,W]`, divisible by 16). `fg_oversample` is the probability that a patch is centred on a foreground voxel; `patches_per_volume` sets how many patches one volume contributes per epoch.
- Validation, test and inference use the full volume (batch size 1) with Gaussian-weighted sliding-window prediction (`sw_overlap`, `sw_batch_size`).
- Intensities are z-score normalised per volume; `clip_percentiles: [0.5, 99.5]` is recommended for CT / MR.
- Memory: use `base_filters: 16-32` (the 2D default of 64 needs more than 40 GB), reduce `patch_size` or `batch_size`, keep `amp: true` on GPU.
- 3D-capable models: `unet`, `unetpp`, `attention_unet`, `unet3plus`, `deeplabv3plus`, `mask2former`. Others raise a clear error listing these.
- Anisotropic spacing is not resampled by the framework; resample volumes to a common spacing beforehand.

---

## 11. Per-model notes

| Model | Note |
|---|---|
| `swinunet` | `model.img_size` and `dataset.img_size` must be 224 (window size 7) |
| `transunet` | `model.img_size` must equal the dataset size (default 512) |
| `deeplabv3plus`, `mask2former` | `model.pretrained: true` downloads torchvision ImageNet weights in 2D; use `false` offline |
| `sam2unet`, `sambaunet` | Use timm ImageNet weights when `pretrained: true`; download on first use |
| `unetpp` | `deep_supervision` is `false` by default (single output head); `true` averages 4 heads during training |
| all | `n_channels` / `n_classes` are set from the data; check them for grayscale or multi-class data |

Offline machines: download weights once on a connected machine (they are cached under `~/.cache/torch` and `~/.cache/huggingface`) and copy the cache, or train with `pretrained=false`.

---

## 12. Optional data utilities

- `utils/split_generator_patient_level_stratified.py`: same interface as the random generator, but splits by slide/patient so tiles of one slide never cross splits. File names must follow `{slide_name}_x{XXXXXX}_y{YYYYYY}.ext`.
- `utils/data_augmentation_copy_paste.py`: copies foreground tiles into background regions of mask/patch pairs to rebalance classes. Args: `--masks_dir --patches_dir --output_dir --tile_size --black_thresh --apply_pct --copies_per_mask --seed`.

---

## 13. Public datasets for benchmarking

Counts are as published by the dataset authors; links point to the official project or challenge pages. **Check the licence, the data-use agreement and the current download link before use** (some require registration or restrict commercial use). Recent benchmark collections that evaluate on these datasets: U-Bench (28 datasets, 10 modalities, arXiv 2510.07041), Touchstone (arXiv 2411.03670), AMOS (amos22.grand-challenge.org), SemSegBench (ADE20K, Cityscapes, PASCAL VOC).

### 13.1 Natural-image 2D

| Dataset | Content | Classes | Where |
|---|---|---|---|
| PASCAL VOC 2012 | Objects, images + masks | 21 | host.robots.ox.ac.uk/pascal/VOC/voc2012 |
| Cityscapes | Urban scenes, 5,000 fine annotations | 19 evaluated | cityscapes-dataset.com |
| ADE20K (SceneParsing) | Scenes, 150-class benchmark | 150 | ade20k.csail.mit.edu |

### 13.2 Medical 2D

| Dataset | Modality / task | Where |
|---|---|---|
| ISIC 2018 (Task 1) | Dermoscopy lesion segmentation, 2,594 training images | challenge.isic-archive.com |
| PH2 | Dermoscopy lesions | Search "PH2 dermoscopic database" (ADDI project) |
| Kvasir-SEG | Colonoscopy polyps, 1,000 images | datasets.simula.no/kvasir-seg |
| CVC-ClinicDB | Colonoscopy polyps, 612 frames | polyp.grand-challenge.org/CVCClinicDB |
| BUSI | Breast ultrasound, 780 images (benign / malignant / normal) | Kaggle "Breast Ultrasound Images Dataset" |
| DRIVE / CHASE_DB1 / STARE | Retinal vessels | drive.grand-challenge.org and project pages |
| Montgomery / Shenzhen | Chest X-ray lung masks | Search "Montgomery County X-ray set" (NLM) |
| DSB 2018 (BBBC038) | Fluorescence/brightfield nuclei | bbbc.broadinstitute.org/BBBC038 |

### 13.3 Histopathology 2D

| Dataset | Task | Where |
|---|---|---|
| GlaS | Gland segmentation, 165 images | warwick.ac.uk/fac/cross_fac/tia/data/glascontest |
| MoNuSeg | Nuclei, 44 images at 40x | monuseg.grand-challenge.org |
| MoNuSAC | Nuclei with 4 types | monusac-2020.grand-challenge.org |
| TNBC | Nuclei, triple-negative breast cancer | Search "TNBC nuclei segmentation dataset" |
| PanNuke | Nuclei, 7,901 patches (256x256), 19 tissues, 5 classes | warwick.ac.uk/fac/cross_fac/tia/data/pannuke |
| BCSS | Breast-cancer tissue regions | github.com/PathologyDataScience/BCSS |

### 13.4 Medical 3D

| Dataset | Modality / task | Where |
|---|---|---|
| Medical Segmentation Decathlon | 10 tasks, CT and MRI (liver, pancreas, lung, brain tumour, heart, hippocampus, prostate, spleen, colon, hepatic vessel) | medicaldecathlon.com |
| BTCV / Synapse multi-organ | 30 abdominal CT training cases, 13 organs | synapse.org (syn3193805) |
| AMOS22 | 600 scans (500 CT + 100 MRI), 15 organs | amos22.grand-challenge.org |
| TotalSegmentator (v2) | Whole-body CT, 117 structures | github.com/wasserth/TotalSegmentator |
| AbdomenAtlas 1.0 | 5,195 CT scans, abdominal organs (used by Touchstone) | github.com/MrGiovanni/AbdomenAtlas |
| ACDC | Cardiac cine-MRI, 150 patients | creatis.insa-lyon.fr/Challenge/acdc |
| BraTS | Multi-modal brain-tumour MRI | synapse.org (BraTS pages) |
| KiTS23 | Kidney, tumour, cyst CT | kits-challenge.org/kits23 |
| LiTS | Liver and tumour CT, 131 training scans | competitions.codalab.org (LiTS) |
| FLARE22 | Abdominal organs CT | flare22.grand-challenge.org |

Convert each dataset to the layout in section 5 (same file stems, integer masks) and set `--n_classes` accordingly.

---

## 14. Adding a new model

1. Create `modules/<name>/<name>_model.py` with `class MyNet(nn.Module)`; `forward(x)` returns logits `[B, n_classes, H, W]` (`[B, n_classes, D, H, W]` for 3D).
2. Constructor arguments must match the keys of the `model:` section; set `SUPPORTS_3D = True` and accept `spatial_dims` if the model runs in 3D.
3. Register it in `modules/__init__.py` (`MODEL_REGISTRY["name"] = MyNet`).
4. Copy `configs/unet.yaml` to `configs/<name>.yaml` and edit it. Then run `python train.py --model <name>`.

---

## 15. Troubleshooting

| Symptom | Fix |
|---|---|
| `ProxyError` / weight download fails | Offline machine: `--set model.pretrained=false` or copy the weight cache |
| Only the last `--set` applies | Fixed: repeated `--set` flags are merged; both `--set a=1 b=2` and `--set a=1 --set b=2` work |
| CUDA out of memory | Lower `--batch_size`, `--img_size` or (3D) `--patch_size`; use `base_filters` 16 |
| "does not support 3D" | Use one of the six 3D-capable models (section 10) |
| Checkpoint will not load | Use the `config.yaml` from the same run |
| Mask classes look wrong | Masks must hold ids 0..n_classes-1, or be 0/255 for binary |
| Split CSV not found | File names must start with `split_` and contain `fold<k>`; point `--split_csv_dir` to the mode sub-folder |
| NIfTI cannot be read | `pip install nibabel` |
