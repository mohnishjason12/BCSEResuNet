"""
Model Registry and Factory
Central repository mapping model identifiers to classes and generating metadata.
"""

import json
import os
from typing import Dict, Any, Type
import torch
import torch.nn as nn

from src.models.unet import UNet
from src.models.unet_3d import UNet3D
from src.models.attention_unet import AttentionUNet
from src.models.unet_plus_plus import UNetPlusPlus
from src.models.residual_unet import ResidualUNet
from src.models.nnunet import NNUnet2D
from src.models.transunet import TransUNet
from src.models.swin_unet import SwinUnet
from src.models.unetr import UNETR
from src.models.nnformer import NNFormer
from src.models.segformer3d import SegFormer3D
from src.models.g_cascade import GCASCADE
from src.models.proposed_biomarker import ProposedBiomarkerNet

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "unet": {
        "class": UNet,
        "dimension": "2D",
        "description": "Standard 2D U-Net baseline (Ronneberger et al. 2015)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "unet_3d": {
        "class": UNet3D,
        "dimension": "3D",
        "description": "Standard 3D U-Net baseline (Çiçek et al. 2016)",
        "default_input_shape": (1, 1, 16, 256, 256),
    },
    "attention_unet": {
        "class": AttentionUNet,
        "dimension": "2D",
        "description": "Attention U-Net baseline with gating (Oktay et al. 2018)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "unet_plus_plus": {
        "class": UNetPlusPlus,
        "dimension": "2D",
        "description": "Nested Dense U-Net++ baseline (Zhou et al. 2018)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "residual_unet": {
        "class": ResidualUNet,
        "dimension": "2D",
        "description": "Residual U-Net baseline (Zhang et al. 2018)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "nnunet": {
        "class": NNUnet2D,
        "dimension": "2D",
        "description": "Self-configuring plain-conv nnU-Net baseline (Isensee et al. 2021)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "transunet": {
        "class": TransUNet,
        "dimension": "2D",
        "description": "Hybrid CNN-Transformer TransUNet baseline (Chen et al. 2021)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "swin_unet": {
        "class": SwinUnet,
        "dimension": "2D",
        "description": "Pure Transformer Swin-Unet baseline (Cao et al. 2022)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "unetr": {
        "class": UNETR,
        "dimension": "3D",
        "description": "Volumetric UNETR 3D Transformer baseline (Hatamizadeh et al. 2022)",
        "default_input_shape": (1, 1, 16, 256, 256),
    },
    "nnformer": {
        "class": NNFormer,
        "dimension": "3D",
        "description": "3D nnFormer Interleaved Local-Global Transformer baseline (Zhou et al. 2023)",
        "default_input_shape": (1, 1, 16, 256, 256),
    },
    "segformer3d": {
        "class": SegFormer3D,
        "dimension": "3D",
        "description": "Hierarchical SegFormer3D baseline (Xie et al. 2021)",
        "default_input_shape": (1, 1, 16, 256, 256),
    },
    "g_cascade": {
        "class": GCASCADE,
        "dimension": "2D",
        "description": "G-CASCADE Gated Axial Attention baseline (Rahman & Marculescu 2023)",
        "default_input_shape": (1, 1, 256, 256),
    },
    "proposed_biomarker": {
        "class": ProposedBiomarkerNet,
        "dimension": "2D",
        "description": "Proposed Dual-Head SE-ResUNet with Aleatoric Uncertainty & MC Dropout",
        "default_input_shape": (1, 1, 256, 256),
    },
}


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(model_name: str, **kwargs) -> nn.Module:
    """Factory method to construct any model by registered name."""
    if model_name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{model_name}' not registered. Available: {list(MODEL_REGISTRY.keys())}"
        )
    model_cls = MODEL_REGISTRY[model_name]["class"]
    return model_cls(**kwargs)


def generate_model_registry_manifest(output_path: str = None) -> Dict[str, Any]:
    """Generate and save metadata for all 13 models (parameter count, input shapes, dimensions)."""
    manifest = {}
    for name, entry in MODEL_REGISTRY.items():
        try:
            model = build_model(name)
            params = count_parameters(model)
            dim = entry["dimension"]
            in_shape = list(entry["default_input_shape"])
            manifest[name] = {
                "name": name,
                "dimension": dim,
                "description": entry["description"],
                "parameter_count": params,
                "default_input_shape": in_shape,
                "status": "READY",
            }
            del model
        except Exception as e:
            manifest[name] = {
                "name": name,
                "dimension": entry["dimension"],
                "description": entry["description"],
                "parameter_count": None,
                "error": str(e),
                "status": "ERROR",
            }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest
