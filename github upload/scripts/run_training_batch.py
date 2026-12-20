"""
Batch Training Execution Script
Runs training for designated scheduling groups across resumable Kaggle sessions.
"""

import sys
import os
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.training.experiment_runner import ExperimentRunner
from src.data.dataset import find_acdc_database_root


BATCH_MAPPING = {
    "batch_1": ["unet", "attention_unet", "residual_unet"],
    "batch_2": ["unet_plus_plus", "transunet", "swin_unet", "g_cascade"],
    "batch_3": ["unet_3d", "unetr", "nnformer", "segformer3d"],
    "batch_4": ["nnunet"],
    "batch_5": ["proposed_biomarker"],
}


def main():
    parser = argparse.ArgumentParser(description="Run training batch for ACDC experiment")
    parser.add_argument("--batch", type=str, default="batch_1", help="Batch identifier: batch_1 to batch_5, or all")
    parser.add_argument("--model", type=str, default=None, help="Specific model name to train")
    parser.add_argument("--device", type=str, default="cuda", help="Target device: cuda or cpu")
    parser.add_argument("--db_root", type=str, default=None, help="ACDC database root directory")
    parser.add_argument("--deadline_minutes", type=float, default=510.0, help="Session limit in minutes (default 8.5h)")
    args = parser.parse_args()

    db_root = args.db_root if args.db_root else find_acdc_database_root()
    runner = ExperimentRunner(PROJECT_ROOT, session_deadline_minutes=args.deadline_minutes)


    if args.model:
        models_to_run = [args.model]
    elif args.batch == "all":
        models_to_run = [m for b in BATCH_MAPPING.values() for m in b]
    else:
        models_to_run = BATCH_MAPPING.get(args.batch, [])

    if not models_to_run:
        print(f"No models specified for batch '{args.batch}'. Available: {list(BATCH_MAPPING.keys())}")
        sys.exit(1)

    print(f"Executing batch '{args.batch}' on {args.device} with models: {models_to_run}")
    runner.run_models(models_to_run, db_root=db_root, device=args.device)


if __name__ == "__main__":
    main()
