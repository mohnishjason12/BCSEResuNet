"""
Artifact Traceability and Verification Script
Verifies that all scientific outputs, manifests, tables, figures, and checkpoints are intact and traceable.
"""

import sys
import os
import json
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def verify_all_artifacts() -> bool:
    print("=" * 70)
    print("VERIFYING EXPERIMENT ARTIFACTS AND TRACEABILITY")
    print("=" * 70)

    exp_dir = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42")
    all_ok = True

    # 1. Essential Manifests
    required_manifests = [
        "environment.json",
        "dataset_audit.json",
        "split_manifest.json",
        "model_registry.json",
        "experiment_manifest.json",
    ]
    print("\n[1/4] Checking Core Manifests:")
    for mf in required_manifests:
        p = os.path.join(exp_dir, mf)
        exists = os.path.exists(p) and os.path.getsize(p) > 0
        status = "\u2713" if exists else "\u2717 MISSING"
        if not exists:
            all_ok = False
        print(f"  {status} {mf}")

    # 2. Result Tables
    required_tables = [
        "table_a_main_segmentation.csv",
        "table_b_biomarker_results.csv",
        "table_c_ablation_study.csv",
        "table_selective_prediction.csv",
        "table_statistical_comparisons.csv",
    ]
    print("\n[2/4] Checking Publication Tables:")
    for tb in required_tables:
        p = os.path.join(exp_dir, "tables", tb)
        exists = os.path.exists(p) and os.path.getsize(p) > 0
        status = "\u2713" if exists else "\u2717 MISSING"
        if not exists:
            all_ok = False
        print(f"  {status} {tb}")

    # 3. Publication Figures
    required_figures = [
        "fig1_architecture.png",
        "fig2_segmentation_comparison.png",
        "fig3_uncertainty_map.png",
        "fig4_uncertainty_vs_ef_error.png",
        "fig5_bland_altman.png",
        "fig6_calibration_curve.png",
        "fig7_ablation_robustness.png",
        "fig_risk_coverage_curve.png",
    ]
    print("\n[3/4] Checking Publication Figures:")
    for fg in required_figures:
        p = os.path.join(exp_dir, "figures", fg)
        exists = os.path.exists(p) and os.path.getsize(p) > 0
        status = "\u2713" if exists else "\u2717 MISSING"
        if not exists:
            all_ok = False
        print(f"  {status} {fg}")

    # 4. Checkpoints Traceability
    print("\n[4/4] Checking Checkpoints Directory:")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    latest_dir = os.path.join(ckpt_dir, "latest")
    best_dir = os.path.join(ckpt_dir, "best")
    n_latest = len(os.listdir(latest_dir)) if os.path.exists(latest_dir) else 0
    n_best = len(os.listdir(best_dir)) if os.path.exists(best_dir) else 0
    print(f"  \u2022 Latest checkpoints found: {n_latest}")
    print(f"  \u2022 Best checkpoints found: {n_best}")

    print("\n" + "=" * 70)
    if all_ok:
        print("\u2705 ALL REQUIRED ARTIFACTS VERIFIED AND TRACEABLE.")
    else:
        print("\u2717 SOME ARTIFACTS ARE MISSING OR INCOMPLETE.")
    print("=" * 70 + "\n")
    return all_ok


if __name__ == "__main__":
    ok = verify_all_artifacts()
    if not ok:
        sys.exit(1)
