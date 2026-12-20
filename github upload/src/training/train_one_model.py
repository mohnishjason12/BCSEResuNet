"""
Single Model Training Runner with Resumption Logic
Trains one model architecture end-to-end with atomic checkpointing and session awareness.
"""

import os
import json
import time
from typing import Dict, Any, Optional
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from src.models.registry import build_model
from src.losses.segmentation_losses import BaselineSegmentationLoss
from src.losses.phase_consistency import ProposedModelLoss
from src.training.trainer import (
    train_epoch_2d,
    validate_epoch_2d,
    train_epoch_paired,
    train_epoch_3d,
    validate_epoch_3d,
)
from src.training.checkpoint_manager import CheckpointManager
from src.training.early_stopping import EarlyStopping
from src.training.session_manager import SessionManager
from src.reproducibility import seed_everything, seed_worker, get_generator


def train_model(
    model_name: str,
    model_config: Dict[str, Any],
    train_dataset: Any,
    val_dataset: Any,
    project_root: str,
    device: str = "cuda",
    min_epochs: int = 60,
    burn_in_epochs: Optional[int] = None,
    max_epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    session_manager: Optional[SessionManager] = None,
    **kwargs,
) -> Dict[str, Any]:
    burn_in = burn_in_epochs if burn_in_epochs is not None else min_epochs
    """
    Train a single model with full resumption support.
    Returns summary dictionary with final status, best epoch, and best metric.
    """
    seed_everything(42)

    dimension = model_config.get("dimension", "2D")
    is_3d = (dimension == "3D")
    is_proposed = (model_name == "proposed_biomarker")

    batch_size = model_config.get("batch_size", 8 if not is_3d else 2)
    checkpoints_dir = os.path.join(project_root, "experiments", "fresh_seed42", "checkpoints")
    logs_dir = os.path.join(project_root, "experiments", "fresh_seed42", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_file = os.path.join(logs_dir, f"{model_name}_training_log.json")

    # DataLoader
    g = get_generator(42)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size if not is_proposed else 1, # Proposed uses matched patient stacks
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
        num_workers=2,
        pin_memory=("cuda" in device),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=g,
        num_workers=2,
        pin_memory=("cuda" in device),
    )

    # Initialize model
    model = build_model(model_name).to(device)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=("cuda" in device))

    # Loss criterion
    if is_proposed:
        criterion = ProposedModelLoss(
            lambda_bio=model_config.get("lambda_bio", 0.1),
            lambda_phase=model_config.get("lambda_phase", 0.05),
            phase_tolerance_ml=model_config.get("phase_tolerance_ml", 5.0),
        ).to(device)
    else:
        criterion = BaselineSegmentationLoss().to(device)

    # Checkpoint and Early Stopping
    ckpt_mgr = CheckpointManager(checkpoints_dir, model_name)
    try:
        early_stopper = EarlyStopping(patience=patience, min_epochs=burn_in, burn_in_epochs=burn_in, mode="max")
    except TypeError:
        early_stopper = EarlyStopping(patience=patience, mode="max")
        early_stopper.min_epochs = burn_in
        early_stopper.burn_in_epochs = burn_in

    start_epoch = 1
    best_metric = 0.0
    history = []

    # Check for existing checkpoint to resume
    resumed = ckpt_mgr.load_latest_checkpoint(model, optimizer, scheduler, scaler, device=device)
    if resumed is not None:
        start_epoch = resumed["epoch"] + 1
        best_metric = resumed["best_metric"]
        try:
            early_stopper.load_state_dict(resumed.get("early_stopping_state", {}), current_epoch=resumed["epoch"])
        except TypeError:
            early_stopper.load_state_dict(resumed.get("early_stopping_state", {}))

        # Enforce current training policy: patience=15, min_epochs=60 (overriding any stale checkpoint values)
        early_stopper.patience = patience
        early_stopper.min_epochs = burn_in
        early_stopper.burn_in_epochs = burn_in
            
        # Ensure early_stop is not prematurely set before completing post-60 patience window
        effective_start = max(early_stopper.min_epochs - 1, early_stopper.best_epoch)
        if (resumed["epoch"] - effective_start) < early_stopper.patience:
            early_stopper.early_stop = False
            early_stopper.counter = max(0, resumed["epoch"] - effective_start)

        print(f"[{model_name}] Resumed from epoch {resumed['epoch']} with best metric {best_metric:.4f} (patience counter: {early_stopper.counter}/{early_stopper.patience})")
        if os.path.exists(log_file):
            try:
                with open(log_file, "r") as f:
                    history = json.load(f)
            except Exception:
                history = []

    if early_stopper.early_stop or start_epoch > max_epochs:
        print(f"[{model_name}] Already completed at epoch {start_epoch - 1}. Skipping.")
        return {
            "model_name": model_name,
            "status": "COMPLETED",
            "epochs_trained": start_epoch - 1,
            "best_metric": best_metric,
            "best_epoch": early_stopper.best_epoch,
        }

    status = "RUNNING"
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start_time = time.time()

        # Check session deadline
        if session_manager and session_manager.is_near_deadline():
            print(f"[{model_name}] Session deadline reached. Saving state and pausing gracefully.")
            status = "PAUSED_NEAR_DEADLINE"
            break

        # 1. Train one epoch
        if is_proposed:
            train_loss = train_epoch_paired(model, train_loader, optimizer, criterion, device, scaler)
        elif is_3d:
            train_loss = train_epoch_3d(model, train_loader, optimizer, criterion, device, scaler)
        else:
            train_loss = train_epoch_2d(model, train_loader, optimizer, criterion, device, scaler)

        # 2. Validate one epoch
        if is_3d:
            val_loss, val_mean_dice, val_class_dice = validate_epoch_3d(model, val_loader, criterion, device)
        else:
            val_loss, val_mean_dice, val_class_dice = validate_epoch_2d(model, val_loader, criterion, device, is_proposed=is_proposed)

        scheduler.step()
        epoch_duration = time.time() - epoch_start_time

        # 3. Check early stopping and best metric
        is_best = early_stopper.step(val_mean_dice, epoch)
        if is_best:
            best_metric = val_mean_dice

        # 4. Save atomic checkpoint
        ckpt_mgr.save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_metric=best_metric,
            early_stopping_state=early_stopper.state_dict(),
            config=model_config,
            is_best=is_best,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_mean_dice": round(val_mean_dice, 4),
            "val_class_dice": {k: round(v, 4) for k, v in val_class_dice.items()},
            "lr": float(scheduler.get_last_lr()[0]),
            "duration_sec": round(epoch_duration, 2),
            "is_best": is_best,
        }
        history.append(epoch_record)
        with open(log_file, "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"[{model_name}] Ep {epoch:03d}/{max_epochs:03d} | Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | Dice: {val_mean_dice:.4f} | Best: {best_metric:.4f} | "
            f"{epoch_duration:.1f}s"
        )

        if early_stopper.early_stop:
            print(f"[{model_name}] Early stopping triggered at epoch {epoch}.")
            status = "COMPLETED"
            break

    if epoch >= max_epochs:
        status = "COMPLETED"

    return {
        "model_name": model_name,
        "status": status,
        "epochs_trained": epoch,
        "best_metric": best_metric,
        "best_epoch": early_stopper.best_epoch,
    }
