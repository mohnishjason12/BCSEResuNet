"""
Session State Export and Archival Script
Saves session execution logs, checkpoint summaries, and creates portable session snapshots.
"""

import sys
import os
import json
import time
import zipfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def export_state():
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42")
    manifest_path = os.path.join(exp_dir, "experiment_manifest.json")
    history_path = os.path.join(exp_dir, "session_history.json")

    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

    # Inspect checkpoints
    latest_dir = os.path.join(exp_dir, "checkpoints", "latest")
    best_dir = os.path.join(exp_dir, "checkpoints", "best")
    latest_ckpts = os.listdir(latest_dir) if os.path.exists(latest_dir) else []
    best_ckpts = os.listdir(best_dir) if os.path.exists(best_dir) else []

    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r") as f:
                history = json.load(f)
        except Exception:
            history = []

    session_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "completed_models": [
            m for m, v in manifest.get("models", {}).items() if v.get("status") == "COMPLETED"
        ],
        "running_or_paused_models": [
            m for m, v in manifest.get("models", {}).items() if v.get("status") in ["RUNNING", "PAUSED_NEAR_DEADLINE"]
        ],
        "pending_models": [
            m for m, v in manifest.get("models", {}).items() if v.get("status") == "PENDING"
        ],
        "total_checkpoints_latest": len(latest_ckpts),
        "total_checkpoints_best": len(best_ckpts),
    }
    history.append(session_entry)

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Exported session state snapshot to: {history_path}")
    print(f"Completed models: {len(session_entry['completed_models'])}/13")
    print(f"Pending models: {len(session_entry['pending_models'])}/13")


if __name__ == "__main__":
    export_state()
