"""
NIfTI Parsing and Metadata Extraction Utilities
Provides robust file validation, header parsing, voxel spacing checks,
and physical volume calculations for cardiac MRI.
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import nibabel as nib


def parse_info_cfg(cfg_path: str) -> Dict[str, Any]:
    """
    Parse an ACDC patient Info.cfg file into a structured dictionary.
    Extracts ED frame, ES frame, Group, Height, Weight.
    """
    cfg_dict = {}
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Info.cfg not found at {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if key in ["ED", "ES", "NbFrame"]:
                cfg_dict[key] = int(val)
            elif key in ["Height", "Weight"]:
                cfg_dict[key] = float(val)
            else:
                cfg_dict[key] = val
    return cfg_dict


def validate_nifti_file(file_path: str) -> bool:
    """
    Verify that a NIfTI file exists, is non-empty, and can be read by nibabel without corruption.
    """
    p = Path(file_path)
    if not p.is_file():
        return False
    if p.stat().st_size == 0:
        return False
    try:
        img = nib.load(file_path)
        # Verify header is readable
        _ = img.header
        _ = img.shape
        return True
    except Exception:
        return False


def load_nifti(file_path: str) -> Tuple[np.ndarray, Tuple[float, float, float], np.ndarray]:
    """
    Safely load a NIfTI file.
    Returns:
        data: np.ndarray (float32 for image, int64 for mask)
        zooms: (dx, dy, dz) voxel spacing in mm
        affine: 4x4 affine matrix
    """
    if not validate_nifti_file(file_path):
        raise ValueError(f"Corrupted or invalid NIfTI file: {file_path}")

    img = nib.load(file_path)
    data = img.get_fdata(dtype=np.float32)
    header = img.header
    zooms = header.get_zooms()[:3]
    affine = img.affine
    return data, zooms, affine


def calculate_voxel_volume_ml(zooms: Tuple[float, float, float]) -> float:
    """
    Calculate physical voxel volume in milliliters (mL).
    Formula:
        voxel_volume_ml = dx_mm * dy_mm * dz_mm / 1000.0
    Since 1 mm^3 = 0.001 mL = 1e-3 cm^3.
    """
    dx, dy, dz = zooms
    voxel_volume_mm3 = float(dx * dy * dz)
    return voxel_volume_mm3 / 1000.0


def check_label_ids(mask_data: np.ndarray) -> set:
    """Return the set of unique integer label IDs in the mask."""
    int_mask = np.rint(mask_data).astype(np.int64)
    return set(np.unique(int_mask).tolist())
