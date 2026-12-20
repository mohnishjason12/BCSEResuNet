"""
Image Preprocessing and Spatial Normalization
Handles intensity normalization, resizing, padding, cropping,
and coordinate/scale mapping back to physical image geometry.
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F


def normalize_intensity(
    image: np.ndarray,
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """
    Standardize MRI intensity using percentile clipping and z-score normalization.
    """
    img_flat = image.astype(np.float32)
    p_min, p_max = np.percentile(img_flat, clip_percentiles)
    clipped = np.clip(img_flat, p_min, p_max)
    mean = np.mean(clipped)
    std = np.std(clipped)
    if std < 1e-6:
        std = 1.0
    norm_img = (clipped - mean) / std
    return norm_img.astype(np.float32)


def resize_or_pad_2d(
    image: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int]]:
    """
    Resize or pad a 2D image and optional segmentation mask to target_size (H, W).
    Returns processed image, processed mask, and original shape.
    Uses bilinear interpolation for image and nearest neighbor for mask.
    """
    orig_shape = image.shape[:2]
    h, w = orig_shape
    th, tw = target_size

    # Convert to torch tensor: (1, 1, H, W)
    img_t = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
    img_resized = F.interpolate(img_t, size=(th, tw), mode="bilinear", align_corners=False)
    processed_image = img_resized.squeeze(0).squeeze(0).numpy()

    processed_mask = None
    if mask is not None:
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        mask_resized = F.interpolate(mask_t, size=(th, tw), mode="nearest")
        processed_mask = mask_resized.squeeze(0).squeeze(0).numpy().astype(np.int64)

    return processed_image, processed_mask, orig_shape


def restore_prediction_to_orig_size(
    pred_prob_2d: np.ndarray,
    orig_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Resample a predicted probability map (C, H, W) back to the original patient slice resolution.
    Uses bilinear interpolation for probabilities.
    """
    prob_t = torch.from_numpy(pred_prob_2d).float().unsqueeze(0) # (1, C, H, W)
    restored_t = F.interpolate(prob_t, size=orig_shape, mode="bilinear", align_corners=False)
    return restored_t.squeeze(0).numpy()


def resize_volume_3d(
    volume: np.ndarray,
    target_size: Tuple[int, int, int] = (16, 256, 256),
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int, int]]:
    """
    Resize 3D short axis volume (D, H, W) to fixed depth and spatial resolution.
    """
    orig_shape = volume.shape # (D, H, W)
    vol_t = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0) # (1, 1, D, H, W)
    vol_resized = F.interpolate(vol_t, size=target_size, mode="trilinear", align_corners=False)
    processed_vol = vol_resized.squeeze(0).squeeze(0).numpy()

    processed_mask = None
    if mask is not None:
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        mask_resized = F.interpolate(mask_t, size=target_size, mode="nearest")
        processed_mask = mask_resized.squeeze(0).squeeze(0).numpy().astype(np.int64)

    return processed_vol, processed_mask, orig_shape
