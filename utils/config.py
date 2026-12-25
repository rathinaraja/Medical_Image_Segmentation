"""
utils/config.py
---------------
YAML config loader with dot-access, defaults, and simple validation.
"""
import os
import yaml
from typing import Any

class ConfigDict(dict):
    """Dict subclass that supports attribute (dot) access."""

    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
            return ConfigDict(val) if isinstance(val, dict) else val
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")

    def __setattr__(self, key: str, value: Any):
        self[key] = value

    def __repr__(self):
        return f"ConfigDict({super().__repr__()})"

_DEFAULTS = {
    "dataset": {
        "spatial_dims": 2,          # 2 = image patches (PNG/JPG/TIF) | 3 = volumes (.nii/.nii.gz/.npy)
    },
    "training": {
        "amp": True,
        "early_stopping_patience": 15,
        "loss": "cross_entropy",
        "fold_mode": "single",
        "eval_mode": "train_val_test",
        "n_folds": 5,
    },
    "optimizer": {
        "name": "adam",
        "momentum": 0.9,
    },
    "scheduler": {
        "name": "cosine",
        "step_size": 30,
        "gamma": 0.1,
        "min_lr": 1e-6,
    },
    "logging": {
        "log_interval": 10,
    },
}

_REQUIRED_KEYS = {
    "model":    ["name", "n_channels", "n_classes"],
    "dataset":  ["images_dir", "masks_dir"],
    "training": ["epochs", "batch_size", "learning_rate"],
    "logging":  ["log_dir"],          # save_dir removed — managed by train.py
}

def _deep_merge(base: dict, override: dict) -> dict:
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged

def load_config(config_path: str) -> ConfigDict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _deep_merge(_DEFAULTS, user_cfg)
    _validate(cfg)
    return ConfigDict(cfg)          # log directories are created by train.py when a run starts

def _validate(cfg: dict):
    dims = cfg["dataset"].get("spatial_dims", 2)
    if dims not in (2, 3):
        raise ValueError(f"dataset.spatial_dims must be 2 or 3, got {dims!r}")
    if dims == 3:
        ps = cfg["dataset"].get("patch_size")
        if not (isinstance(ps, (list, tuple)) and len(ps) == 3):
            raise ValueError("3D mode needs dataset.patch_size: [D, H, W]  (e.g. [64, 128, 128])")
    for section, keys in _REQUIRED_KEYS.items():
        if section not in cfg:
            raise ValueError(f"Config missing section: [{section}]")
        for key in keys:
            if key not in cfg[section]:
                raise ValueError(f"Config [{section}] missing required key: '{key}'")

def validate_config(cfg: dict):
    """Re-run validation (call again after CLI overrides)."""
    _validate(cfg)

def apply_overrides(cfg: dict, overrides: list, verbose: bool = True) -> dict:
    """
    Apply KEY=VALUE overrides (dot notation, auto-cast) to a config dict.
        training.epochs=100   training.amp=false   dataset.patch_size=[64,128,128]
        model.name=unet       dataset.images_dir=/data/patches
    A missing LEAF key is created; a missing parent section raises KeyError.
    """
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be KEY=VALUE, got: '{item}'")
        key_path, _, value = item.partition("=")
        keys = key_path.strip().split(".")
        node = cfg
        for k in keys[:-1]:
            if k not in node:
                raise KeyError(f"Config key '{k}' not found in path '{key_path}'")
            node = node[k]
        v = value.strip()
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        elif v.lower() in ("null", "none", "~"):
            v = None
        elif v.startswith("["):
            v = yaml.safe_load(v)
        else:
            try:    v = int(v)
            except ValueError:
                try: v = float(v)
                except ValueError: pass
        node[keys[-1]] = v
        if verbose:
            print(f"  Config override: {key_path} = {v}")
    return cfg

def print_config(cfg: ConfigDict):
    print("=" * 50)
    print(" Configuration")
    print("=" * 50)
    print(yaml.dump(dict(cfg), default_flow_style=False, sort_keys=False))
    print("=" * 50)