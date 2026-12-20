"""
Core Training and Validation Engine
Executes epoch loops, mixed precision optimization, and validation metric aggregation.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
import numpy as np


def train_epoch_2d(
    model: nn.Module,
    train_loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler: GradScaler = None,
    use_amp: bool = True,
    is_proposed: bool = False,
) -> float:
    """Train 2D model for one epoch over slices."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in train_loader:
        images = batch["image"].to(device) # (B, 1, H, W)
        masks = batch["mask"].to(device)   # (B, H, W)

        optimizer.zero_grad()

        with autocast(device_type="cuda" if "cuda" in device else "cpu", enabled=(use_amp and "cuda" in device)):
            if is_proposed:
                logits, log_var = model(images)
                loss = criterion(logits, log_var, masks)
            else:
                logits = model(images)
                loss = criterion(logits, masks)

        if use_amp and scaler is not None and "cuda" in device:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate_epoch_2d(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    device: str,
    is_proposed: bool = False,
    foreground_classes: tuple = (1, 2, 3),
) -> Tuple[float, float, Dict[str, float]]:
    """Validate 2D model on validation cohort and compute multiclass Dice."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    dice_scores = {c: [] for c in foreground_classes}
    eps = 1e-5

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            if is_proposed:
                logits, log_var = model(images)
                if hasattr(criterion, "uncertainty_loss_fn"):
                    loss = criterion.uncertainty_loss_fn(logits, log_var, masks)
                else:
                    loss = criterion(logits, masks)
            else:
                logits = model(images)
                loss = criterion(logits, masks)

            total_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(logits, dim=1) # (B, H, W)

            for c in foreground_classes:
                p_c = (preds == c)
                t_c = (masks == c)
                intersection = torch.sum(p_c & t_c).float().item()
                cardinality = (torch.sum(p_c) + torch.sum(t_c)).float().item()
                d_c = (2.0 * intersection + eps) / (cardinality + eps)
                dice_scores[c].append(d_c)

    mean_dice_per_class = {
        f"dice_class_{c}": float(np.mean(dice_scores[c])) if dice_scores[c] else 0.0
        for c in foreground_classes
    }
    mean_fg_dice = float(np.mean(list(mean_dice_per_class.values())))
    val_loss = total_loss / max(num_batches, 1)

    return val_loss, mean_fg_dice, mean_dice_per_class


def train_epoch_paired(
    model: nn.Module,
    train_loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler: GradScaler = None,
    use_amp: bool = True,
) -> float:
    """
    Train proposed model on matched patient ED/ES stacks for biomarker and phase losses.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in train_loader:
        # ed_images: (1, N_ed, 1, H, W) -> squeeze batch dim
        ed_imgs = batch["ed_images"].squeeze(0).to(device)
        ed_masks = batch["ed_masks"].squeeze(0).to(device)
        ed_vol_ml = batch["ed_voxel_volume_ml"].item()

        es_imgs = batch["es_images"].squeeze(0).to(device)
        es_masks = batch["es_masks"].squeeze(0).to(device)
        es_vol_ml = batch["es_voxel_volume_ml"].item()

        optimizer.zero_grad()

        with autocast(device_type="cuda" if "cuda" in device else "cpu", enabled=(use_amp and "cuda" in device)):
            ed_logits, ed_log_var = model(ed_imgs)
            es_logits, es_log_var = model(es_imgs)

            loss_dict = criterion(
                ed_logits, ed_log_var, ed_masks,
                es_logits, es_log_var, es_masks,
                ed_vol_ml, es_vol_ml,
            )
            loss = loss_dict["loss_total"]

        if use_amp and scaler is not None and "cuda" in device:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def train_epoch_3d(
    model: nn.Module,
    train_loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler: GradScaler = None,
    use_amp: bool = True,
) -> float:
    """Train 3D volumetric model for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in train_loader:
        images = batch["image"].to(device) # (B, 1, D, H, W)
        masks = batch["mask"].to(device)   # (B, D, H, W)

        optimizer.zero_grad()

        with autocast(device_type="cuda" if "cuda" in device else "cpu", enabled=(use_amp and "cuda" in device)):
            logits = model(images)
            loss = criterion(logits, masks)

        if use_amp and scaler is not None and "cuda" in device:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate_epoch_3d(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    device: str,
    foreground_classes: tuple = (1, 2, 3),
) -> Tuple[float, float, Dict[str, float]]:
    """Validate 3D volumetric model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    dice_scores = {c: [] for c in foreground_classes}
    eps = 1e-5

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(logits, dim=1)

            for c in foreground_classes:
                p_c = (preds == c)
                t_c = (masks == c)
                intersection = torch.sum(p_c & t_c).float().item()
                cardinality = (torch.sum(p_c) + torch.sum(t_c)).float().item()
                d_c = (2.0 * intersection + eps) / (cardinality + eps)
                dice_scores[c].append(d_c)

    mean_dice_per_class = {
        f"dice_class_{c}": float(np.mean(dice_scores[c])) if dice_scores[c] else 0.0
        for c in foreground_classes
    }
    mean_fg_dice = float(np.mean(list(mean_dice_per_class.values())))
    val_loss = total_loss / max(num_batches, 1)

    return val_loss, mean_fg_dice, mean_dice_per_class
