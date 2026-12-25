"""
Model Registry
--------------
To register a new model:
  1. Add its folder under modules/
  2. Import it here and add to MODEL_REGISTRY
  3. Add a matching config under configs/
  4. Add a process class under process/
"""

from modules.unet.unet_model     import UNet
from modules.segnet.segnet_model import SegNet
try:                                   # nnU-Net is an optional, external baseline (see nnunet_README)
    from modules.nnunet.nnunet_model import NNUNet
except ImportError:
    NNUNet = None
from modules.attention_unet.attention_unet_model    import AttentionUNet
from modules.unetpp.unetpp_model                    import UNetPP
from modules.transunet.transunet_model              import TransUNet
from modules.swinunet.swinunet_model                import SwinUNet
from modules.segformer.segformer_model              import SegFormer
from modules.kongnet.kongnet_model               import KongNet
from modules.sam2unet.sam2unet_model             import SAM2UNet
from modules.swinumamba.swinumamba_model         import SwinUMamba
from modules.sambaunet.sambaunet_model           import SAMbaUNet
from modules.mcpmedsam.mcpmedsam_model           import MCPMedSAM
from modules.unet3plus.unet3plus_model           import UNet3Plus
from modules.deeplabv3plus.deeplabv3plus_model   import DeepLabV3Plus
from modules.mask2former.mask2former_model       import Mask2Former

MODEL_REGISTRY = {
    "unet":   UNet,
    "segnet": SegNet,
    "attention_unet": AttentionUNet,
    "unetpp": UNetPP,
    "transunet": TransUNet,
    "swinunet": SwinUNet,
    "segformer": SegFormer,
    "kongnet":    KongNet,
    "sam2unet":   SAM2UNet,
    "swinumamba": SwinUMamba,
    "sambaunet":  SAMbaUNet,
    "mcpmedsam":  MCPMedSAM,
    "unet3plus":     UNet3Plus,
    "deeplabv3plus": DeepLabV3Plus,
    "mask2former":   Mask2Former,
}
if NNUNet is not None:
    MODEL_REGISTRY["nnunet"] = NNUNet

def models_supporting_3d():
    return sorted(k for k, v in MODEL_REGISTRY.items() if getattr(v, "SUPPORTS_3D", False))

def get_model(cfg: dict):
    """Instantiate a model from config dict.

    Dimensionality comes from dataset.spatial_dims (2 | 3); model.spatial_dims overrides it.
    It is forwarded only to models that declare SUPPORTS_3D; the others stay 2D-only and
    raise a clear error if 3D is requested.
    """
    name = cfg["model"]["name"].lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    model_cls = MODEL_REGISTRY[name]
    model_cfg = {k: v for k, v in cfg["model"].items() if k != "name"}
    dims = model_cfg.pop("spatial_dims", None)
    if dims is None:
        dims = cfg.get("dataset", {}).get("spatial_dims", 2)
    if getattr(model_cls, "SUPPORTS_3D", False):
        model_cfg["spatial_dims"] = dims
    elif dims == 3:
        raise ValueError(f"Model '{name}' is 2D-only. 3D-capable models: {models_supporting_3d()}")
    return model_cls(**model_cfg)
