"""
Master Experiment Runner
Coordinates multi-model batch execution, tracks progress in experiment_manifest.json,
and guarantees cross-session resumption on Kaggle GPU.
"""

import os
import json
import yaml
from typing import Dict, Any, List

from src.training.train_one_model import train_model
from src.training.session_manager import SessionManager
from src.data.dataset import find_acdc_database_root, discover_all_patients, ACDCSliceDataset, ACDCPatientPairDataset, ACDC3DVolumeDataset
from src.data.patient_splits import load_split_manifest, save_split_manifest


class ExperimentRunner:
    def __init__(self, project_root: str, session_deadline_minutes: float = 510.0):
        self.project_root = project_root
        self.exp_dir = os.path.join(project_root, "experiments", "fresh_seed42")
        self.manifest_path = os.path.join(self.exp_dir, "experiment_manifest.json")
        self.session_mgr = SessionManager(deadline_minutes=session_deadline_minutes)

        training_cfg_path = os.path.join(self.project_root, "configs", "training.yaml")
        self.training_cfg = {}
        if os.path.exists(training_cfg_path):
            with open(training_cfg_path, "r") as f:
                self.training_cfg = yaml.safe_load(f).get("training", {})

        os.makedirs(self.exp_dir, exist_ok=True)
        self.manifest = self._load_or_init_manifest()

    def _load_or_init_manifest(self) -> Dict[str, Any]:
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r") as f:
                return json.load(f)

        all_models = [
            "unet", "unet_3d", "attention_unet", "unet_plus_plus", "residual_unet",
            "nnunet", "transunet", "swin_unet", "unetr", "nnformer", "segformer3d",
            "g_cascade", "proposed_biomarker"
        ]
        manifest = {
            "experiment_id": "fresh_seed42",
            "seed": 42,
            "models": {
                m: {
                    "status": "PENDING",
                    "current_epoch": 0,
                    "best_epoch": 0,
                    "best_val_dice": 0.0,
                    "checkpoint_path": os.path.join(self.exp_dir, "checkpoints", "best", f"{m}_best.pt"),
                    "last_updated": None,
                    "error": None,
                }
                for m in all_models
            },
            "batches": {
                "batch_1": ["unet", "attention_unet", "residual_unet"],
                "batch_2": ["unet_plus_plus", "transunet", "swin_unet", "g_cascade"],
                "batch_3": ["unet_3d", "unetr", "nnformer", "segformer3d"],
                "batch_4": ["nnunet"],
                "batch_5": ["proposed_biomarker"],
            }
        }
        with open(self.manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    def save_manifest(self) -> None:
        with open(self.manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)

    def run_models(self, model_names: List[str], db_root: str, device: str = "cuda") -> None:
        """Run training for a specified list of models."""
        # Discover patients and splits
        split_manifest_path = os.path.join(self.exp_dir, "split_manifest.json")
        if not os.path.exists(split_manifest_path):
            save_split_manifest(split_manifest_path)
        splits = load_split_manifest(split_manifest_path)

        all_discovered = discover_all_patients(db_root)
        train_records = [all_discovered[pid] for pid in splits["train"] if pid in all_discovered]
        val_records = [all_discovered[pid] for pid in splits["val"] if pid in all_discovered]

        # Prepare datasets
        train_slice_ds = ACDCSliceDataset(train_records, is_training=True)
        val_slice_ds = ACDCSliceDataset(val_records, is_training=False)

        train_pair_ds = ACDCPatientPairDataset(train_records)
        val_pair_ds = ACDCPatientPairDataset(val_records)

        train_3d_ds = ACDC3DVolumeDataset(train_records)
        val_3d_ds = ACDC3DVolumeDataset(val_records)

        for name in model_names:
            if self.session_mgr.is_near_deadline():
                print(f"[MasterRunner] Deadline approached before starting {name}. Halting session.")
                break

            m_info = self.manifest["models"].get(name, {})
            min_epochs = self.training_cfg.get("min_epochs", 60)
            max_epochs = self.training_cfg.get("max_epochs", 100)
            patience = self.training_cfg.get("patience", 15)

            if m_info.get("status") == "COMPLETED":
                curr_ep = m_info.get("current_epoch", 0)
                # If stopped prematurely before min_epochs + patience, allow resuming
                if 0 < curr_ep < (min_epochs + patience) and curr_ep < max_epochs:
                    print(f"[MasterRunner] Model '{name}' stopped at epoch {curr_ep} (needs burn-in {min_epochs} + patience {patience} = {min_epochs + patience}). Resuming.")
                else:
                    print(f"[MasterRunner] Model '{name}' already COMPLETED. Skipping.")
                    continue

            config_path = os.path.join(self.project_root, "configs", "models", f"{name}.yaml")
            with open(config_path, "r") as f:
                model_cfg = yaml.safe_load(f)

            dim = model_cfg.get("dimension", "2D")
            is_3d = (dim == "3D")
            is_proposed = (name == "proposed_biomarker")

            if is_proposed:
                t_ds, v_ds = train_pair_ds, val_slice_ds
            elif is_3d:
                t_ds, v_ds = train_3d_ds, val_3d_ds
            else:
                t_ds, v_ds = train_slice_ds, val_slice_ds

            print(f"\n{'='*60}\n[MasterRunner] Commencing training for '{name}' ({dim})\n{'='*60}")
            self.manifest["models"][name]["status"] = "RUNNING"
            self.save_manifest()

            min_epochs = self.training_cfg.get("min_epochs", 60)
            max_epochs = self.training_cfg.get("max_epochs", 100)
            patience = self.training_cfg.get("patience", 15)

            try:
                res = train_model(
                    model_name=name,
                    model_config=model_cfg,
                    train_dataset=t_ds,
                    val_dataset=v_ds,
                    project_root=self.project_root,
                    device=device,
                    min_epochs=min_epochs,
                    max_epochs=max_epochs,
                    patience=patience,
                    session_manager=self.session_mgr,
                )
                self.manifest["models"][name]["status"] = res["status"]
                self.manifest["models"][name]["current_epoch"] = res["epochs_trained"]
                self.manifest["models"][name]["best_epoch"] = res["best_epoch"]
                self.manifest["models"][name]["best_val_dice"] = round(res["best_metric"], 4)
            except Exception as e:
                print(f"[MasterRunner] ERROR training '{name}': {e}")
                self.manifest["models"][name]["status"] = "FAILED"
                self.manifest["models"][name]["error"] = str(e)

            self.save_manifest()
