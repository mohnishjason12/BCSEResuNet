"""
Experiment Resumption Script
Inspects experiment_manifest.json and automatically resumes the next pending or incomplete model.
"""

import sys
import os
import json
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.training.experiment_runner import ExperimentRunner
from src.data.dataset import find_acdc_database_root


def main():
    parser = argparse.ArgumentParser(description="Resume master experiment")
    parser.add_argument("--device", type=str, default="cuda", help="Target device: cuda or cpu")
    parser.add_argument("--deadline_minutes", type=float, default=510.0)
    args = parser.parse_args()

    manifest_path = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "experiment_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"Manifest not found at {manifest_path}. Initializing new experiment runner.")

    runner = ExperimentRunner(PROJECT_ROOT, session_deadline_minutes=args.deadline_minutes)
    db_root = find_acdc_database_root()

    # Find pending or paused models
    pending_models = []
    for m_name, m_info in runner.manifest.get("models", {}).items():
        if m_info.get("status") in ["PENDING", "PAUSED_NEAR_DEADLINE", "FAILED"]:
            pending_models.append(m_name)

    print(f"Found {len(pending_models)} incomplete models: {pending_models}")
    if pending_models:
        runner.run_models(pending_models, db_root=db_root, device=args.device)
    else:
        print("All 13 models are COMPLETED.")


if __name__ == "__main__":
    main()
