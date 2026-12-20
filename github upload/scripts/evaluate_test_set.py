"""
Held-Out Test Set Evaluation Script
Evaluates all successfully trained models on patients 101 to 150.
"""

import sys
import os
import argparse
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluation.evaluate_model import evaluate_test_cohort
from src.data.dataset import find_acdc_database_root


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on test cohort")
    parser.add_argument("--model", type=str, default=None, help="Specific model name, or None for all")
    parser.add_argument("--device", type=str, default="cuda", help="Target device")
    args = parser.parse_args()

    db_root = find_acdc_database_root()
    all_models = [
        "unet", "unet_3d", "attention_unet", "unet_plus_plus", "residual_unet",
        "nnunet", "transunet", "swin_unet", "unetr", "nnformer", "segformer3d",
        "g_cascade", "proposed_biomarker"
    ]

    target_models = [args.model] if args.model else all_models

    print(f"Commencing held-out test evaluation on {len(target_models)} models...")
    summaries = {}
    for m in target_models:
        print(f"\n--- Evaluating {m} ---")
        try:
            summary = evaluate_test_cohort(m, PROJECT_ROOT, db_root, device=args.device)
            summaries[m] = summary
        except Exception as e:
            print(f"Error evaluating {m}: {e}")

    summary_file = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "metrics", "all_models_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved overall test summaries to: {summary_file}")


if __name__ == "__main__":
    main()
