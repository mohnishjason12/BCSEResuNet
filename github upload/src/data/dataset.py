"""
ACDC Dataset Loader and NIfTI Discovery
Provides recursive discovery, patient pairing, and PyTorch Datasets
for 2D slice-based, 3D volume-based, and paired patient-level training.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.nifti_utils import parse_info_cfg, load_nifti, calculate_voxel_volume_ml, validate_nifti_file
from src.data.preprocessing import normalize_intensity, resize_or_pad_2d, resize_volume_3d


def find_acdc_database_root(preferred_path: Optional[str] = None) -> str:
    """
    Locate the ACDC database root by checking preferred path, environment variable,
    common Kaggle mounts, and dynamically scanning /kaggle/input for the most complete dataset.
    """
    if os.environ.get("ACDC_DATABASE_ROOT") and os.path.exists(os.environ["ACDC_DATABASE_ROOT"]):
        return os.path.abspath(os.environ["ACDC_DATABASE_ROOT"])

    candidates = []
    if preferred_path:
        candidates.append(preferred_path)

    # Standard Kaggle mounts
    candidates.extend([
        "/kaggle/input/datasets/samdazel/automated-cardiac-diagnosis-challenge-miccai17/database",
        "/kaggle/input/datasets/samdazel/automated-cardiac-diagnosis-challenge-miccai17",
        "/kaggle/input/automated-cardiac-diagnosis-challenge-miccai17/database",
        "/kaggle/input/automated-cardiac-diagnosis-challenge-miccai17",
        "/kaggle/input/datasets/mohnishjason/acdc-cardiac-mri-urop/ACDC/database",
        "/kaggle/input/acdc-cardiac-mri-urop/ACDC/database",
        "/kaggle/input/acdc-dataset/database",
        "/kaggle/input/acdc-cardiac-mri/database",
        "/kaggle/input/acdc-cardiac-mri",
        "/kaggle/input/acdc-dataset",
        "/kaggle/input/cardiac-acdc/database",
        "/kaggle/input/cardiac-acdc",
    ])

    # Local workspace candidates
    candidates.extend([
        "/Users/mohnishjason/Desktop/ACDC/database",
        "database",
        "../database",
        "../../database",
    ])

    best_candidate = None
    max_patients = 0

    for c in candidates:
        if os.path.exists(c):
            try:
                cfg_count = sum(1 for _, _, files in os.walk(c) if "Info.cfg" in files)
                if cfg_count >= 150:
                    return os.path.abspath(c)
                if cfg_count > max_patients:
                    max_patients = cfg_count
                    best_candidate = os.path.abspath(c)
            except Exception:
                pass

    # Dynamic search across all mounted /kaggle/input datasets
    if os.path.exists("/kaggle/input"):
        try:
            total_cfgs = sum(1 for _, _, files in os.walk("/kaggle/input") if "Info.cfg" in files)
            if total_cfgs >= 150:
                # If a single candidate already holds 150, return it; otherwise return /kaggle/input to merge
                if max_patients >= 150 and best_candidate:
                    return best_candidate
                return "/kaggle/input"
            elif best_candidate and max_patients > 0:
                return best_candidate
            elif total_cfgs > 0:
                return "/kaggle/input"
        except Exception:
            pass

    if best_candidate and max_patients > 0:
        return best_candidate

    raise FileNotFoundError(
        f"ACDC database not found in candidate paths: {candidates}. "
        f"Please check mounted datasets with: !find /kaggle/input -name 'Info.cfg'"
    )


def discover_all_patients(root_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Recursively discover all patient directories using os.walk.
    Parses Info.cfg and pairs ED/ES images with their ground truth masks.
    """
    patients = {}
    for root, dirs, files in os.walk(root_dir):
        if "Info.cfg" in files:
            cfg_path = os.path.join(root, "Info.cfg")
            try:
                info = parse_info_cfg(cfg_path)
            except Exception as e:
                continue

            patient_dir = os.path.basename(root)
            ed_frame = info.get("ED")
            es_frame = info.get("ES")

            if ed_frame is None or es_frame is None:
                continue

            ed_img_name = f"{patient_dir}_frame{ed_frame:02d}.nii.gz"
            ed_gt_name = f"{patient_dir}_frame{ed_frame:02d}_gt.nii.gz"
            es_img_name = f"{patient_dir}_frame{es_frame:02d}.nii.gz"
            es_gt_name = f"{patient_dir}_frame{es_frame:02d}_gt.nii.gz"

            ed_img_path = os.path.join(root, ed_img_name)
            ed_gt_path = os.path.join(root, ed_gt_name)
            es_img_path = os.path.join(root, es_img_name)
            es_gt_path = os.path.join(root, es_gt_name)

            # Fallback without .gz if uncompressed
            if not os.path.exists(ed_img_path):
                ed_img_path = ed_img_path[:-3]
            if not os.path.exists(ed_gt_path):
                ed_gt_path = ed_gt_path[:-3]
            if not os.path.exists(es_img_path):
                es_img_path = es_img_path[:-3]
            if not os.path.exists(es_gt_path):
                es_gt_path = es_gt_path[:-3]

            # Validate files
            files_valid = all([
                validate_nifti_file(ed_img_path),
                validate_nifti_file(ed_gt_path),
                validate_nifti_file(es_img_path),
                validate_nifti_file(es_gt_path),
            ])

            if files_valid:
                if patient_dir not in patients:
                    patients[patient_dir] = {
                    "patient_id": patient_dir,
                    "patient_dir": root,
                    "info": info,
                    "ed": {
                        "frame_idx": ed_frame,
                        "image_path": ed_img_path,
                        "gt_path": ed_gt_path,
                    },
                    "es": {
                        "frame_idx": es_frame,
                        "image_path": es_img_path,
                        "gt_path": es_gt_path,
                    },
                }

    return patients


class ACDCSliceDataset(Dataset):
    """
    2D slice-level dataset for cardiac MRI training and evaluation.
    Each sample is a normalized 2D slice with its corresponding segmentation mask and physical spacing.
    """
    def __init__(
        self,
        patient_records: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
        target_size: Tuple[int, int] = (256, 256),
        is_training: bool = True,
        **kwargs,
    ):
        if isinstance(patient_records, dict):
            patient_records = list(patient_records.values())
        self.target_size = target_size
        self.is_training = is_training
        self.samples = []

        # Index all individual 2D slices across all patients and both cardiac phases (ED, ES)
        for record in patient_records:
            pid = record["patient_id"]
            for phase in ["ed", "es"]:
                img_path = record[phase]["image_path"]
                gt_path = record[phase]["gt_path"]

                img_vol, zooms, _ = load_nifti(img_path)
                num_slices = img_vol.shape[2]
                voxel_vol_ml = calculate_voxel_volume_ml(zooms)

                for s_idx in range(num_slices):
                    self.samples.append({
                        "patient_id": pid,
                        "phase": phase.upper(),
                        "slice_idx": s_idx,
                        "num_slices": num_slices,
                        "image_path": img_path,
                        "gt_path": gt_path,
                        "zooms": zooms,
                        "voxel_volume_ml": voxel_vol_ml,
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        info = self.samples[idx]
        img_vol, _, _ = load_nifti(info["image_path"])
        gt_vol, _, _ = load_nifti(info["gt_path"])

        s_idx = info["slice_idx"]
        raw_slice = img_vol[:, :, s_idx]
        raw_mask = gt_vol[:, :, s_idx]

        norm_slice = normalize_intensity(raw_slice)
        proc_img, proc_mask, orig_shape = resize_or_pad_2d(
            norm_slice, target_size=self.target_size, mask=raw_mask
        )

        if self.is_training:
            # Training augmentation: random horizontal and vertical flips (dataset.yaml)
            if np.random.rand() > 0.5:
                proc_img = np.fliplr(proc_img).copy()
                proc_mask = np.fliplr(proc_mask).copy()
            if np.random.rand() > 0.5:
                proc_img = np.flipud(proc_img).copy()
                proc_mask = np.flipud(proc_mask).copy()

        img_tensor = torch.from_numpy(proc_img).float().unsqueeze(0) # (1, H, W)
        mask_tensor = torch.from_numpy(proc_mask).long() # (H, W)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "patient_id": info["patient_id"],
            "phase": info["phase"],
            "slice_idx": s_idx,
            "num_slices": info["num_slices"],
            "voxel_volume_ml": info["voxel_volume_ml"],
            "orig_shape": orig_shape,
        }


class ACDCPatientPairDataset(Dataset):
    """
    Patient-level dataset returning complete 3D ED and ES short-axis stacks.
    Essential for differentiable patient-level biomarker computation and phase consistency loss.
    """
    def __init__(
        self,
        patient_records: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
        target_size: Tuple[int, int] = (256, 256),
        is_training: bool = True,
        **kwargs,
    ):
        if isinstance(patient_records, dict):
            patient_records = list(patient_records.values())
        self.records = patient_records
        self.target_size = target_size
        self.is_training = is_training

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        pid = rec["patient_id"]

        # Load ED
        ed_img_vol, ed_zooms, _ = load_nifti(rec["ed"]["image_path"])
        ed_gt_vol, _, _ = load_nifti(rec["ed"]["gt_path"])
        ed_vol_ml = calculate_voxel_volume_ml(ed_zooms)

        # Load ES
        es_img_vol, es_zooms, _ = load_nifti(rec["es"]["image_path"])
        es_gt_vol, _, _ = load_nifti(rec["es"]["gt_path"])
        es_vol_ml = calculate_voxel_volume_ml(es_zooms)

        num_ed_slices = ed_img_vol.shape[2]
        num_es_slices = es_img_vol.shape[2]

        # Process ED slices
        ed_slices = []
        ed_masks = []
        for s in range(num_ed_slices):
            sl = normalize_intensity(ed_img_vol[:, :, s])
            m = ed_gt_vol[:, :, s]
            p_sl, p_m, orig_shape_ed = resize_or_pad_2d(sl, self.target_size, mask=m)
            ed_slices.append(p_sl)
            ed_masks.append(p_m)

        # Process ES slices
        es_slices = []
        es_masks = []
        for s in range(num_es_slices):
            sl = normalize_intensity(es_img_vol[:, :, s])
            m = es_gt_vol[:, :, s]
            p_sl, p_m, orig_shape_es = resize_or_pad_2d(sl, self.target_size, mask=m)
            es_slices.append(p_sl)
            es_masks.append(p_m)

        ed_images_t = torch.from_numpy(np.stack(ed_slices, axis=0)).float().unsqueeze(1) # (N_ed, 1, H, W)
        ed_masks_t = torch.from_numpy(np.stack(ed_masks, axis=0)).long() # (N_ed, H, W)

        es_images_t = torch.from_numpy(np.stack(es_slices, axis=0)).float().unsqueeze(1) # (N_es, 1, H, W)
        es_masks_t = torch.from_numpy(np.stack(es_masks, axis=0)).long() # (N_es, H, W)

        return {
            "patient_id": pid,
            "ed_images": ed_images_t,
            "ed_masks": ed_masks_t,
            "ed_voxel_volume_ml": ed_vol_ml,
            "ed_zooms": ed_zooms,
            "ed_orig_shape": orig_shape_ed,
            "es_images": es_images_t,
            "es_masks": es_masks_t,
            "es_voxel_volume_ml": es_vol_ml,
            "es_zooms": es_zooms,
            "es_orig_shape": orig_shape_es,
        }


class ACDC3DVolumeDataset(Dataset):
    """
    3D volumetric dataset for 3D architectures (3D U-Net, UNETR, nnFormer, SegFormer3D).
    Yields 3D short-axis volumes standardized to (1, D, H, W).
    """
    def __init__(
        self,
        patient_records: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
        target_size: Tuple[int, int, int] = (16, 256, 256),
        is_training: bool = True,
        **kwargs,
    ):
        if isinstance(patient_records, dict):
            patient_records = list(patient_records.values())
        self.target_size = target_size
        self.is_training = is_training
        self.samples = []

        for record in patient_records:
            pid = record["patient_id"]
            for phase in ["ed", "es"]:
                self.samples.append({
                    "patient_id": pid,
                    "phase": phase.upper(),
                    "image_path": record[phase]["image_path"],
                    "gt_path": record[phase]["gt_path"],
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        info = self.samples[idx]
        img_vol, zooms, _ = load_nifti(info["image_path"]) # (H, W, D)
        gt_vol, _, _ = load_nifti(info["gt_path"])

        # Transpose to (D, H, W) for standard 3D conv convention
        img_vol_dhw = np.transpose(img_vol, (2, 0, 1))
        gt_vol_dhw = np.transpose(gt_vol, (2, 0, 1))

        norm_vol = normalize_intensity(img_vol_dhw)
        proc_vol, proc_mask, orig_shape = resize_volume_3d(
            norm_vol, target_size=self.target_size, mask=gt_vol_dhw
        )

        vol_t = torch.from_numpy(proc_vol).float().unsqueeze(0) # (1, D, H, W)
        mask_t = torch.from_numpy(proc_mask).long() # (D, H, W)
        voxel_vol_ml = calculate_voxel_volume_ml(zooms)

        return {
            "image": vol_t,
            "mask": mask_t,
            "patient_id": info["patient_id"],
            "phase": info["phase"],
            "voxel_volume_ml": voxel_vol_ml,
            "zooms": zooms,
            "orig_shape": orig_shape,
        }
