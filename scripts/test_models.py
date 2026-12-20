"""
Model Smoke Tests and Shape Validation Script
Executes forward-pass shape validation and parameter count audits across all 13 architectures.
"""

import sys
import os
import json
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.registry import build_model, count_parameters, MODEL_REGISTRY


def run_model_smoke_tests(device: str = "cpu") -> bool:
    print("=" * 75)
    print("EXECUTING ARCHITECTURE SMOKE TESTS (12 Baselines + Proposed Model)")
    print("=" * 75)

    all_passed = True
    manifest = {}

    for name, entry in MODEL_REGISTRY.items():
        dim = entry["dimension"]
        in_shape = entry["default_input_shape"]
        print(f"\nTesting [{name}] ({dim})...", end=" ")

        try:
            model = build_model(name).to(device)
            params = count_parameters(model)

            # Construct dummy input
            dummy_input = torch.randn(*in_shape, device=device)

            model.eval()
            with torch.no_grad():
                out = model(dummy_input)

            if name == "proposed_biomarker":
                logits, log_var = out
                assert logits.shape == (in_shape[0], 4, in_shape[2], in_shape[3]), f"Bad logits shape: {logits.shape}"
                assert log_var.shape == (in_shape[0], 1, in_shape[2], in_shape[3]), f"Bad log_var shape: {log_var.shape}"
                # Test MC Dropout inference
                mc_res = model.predict_mc_dropout(dummy_input, num_samples=3)
                assert mc_res["mean_probs"].shape == logits.shape
                out_shape_str = f"Logits: {list(logits.shape)}, LogVar: {list(log_var.shape)}"
            else:
                if dim == "3D":
                    assert out.shape == (in_shape[0], 4, in_shape[2], in_shape[3], in_shape[4]), f"Bad 3D out shape: {out.shape}"
                else:
                    assert out.shape == (in_shape[0], 4, in_shape[2], in_shape[3]), f"Bad 2D out shape: {out.shape}"
                out_shape_str = str(list(out.shape))

            print(f"PASSED | Params: {params:,} | Out: {out_shape_str}")

            manifest[name] = {
                "name": name,
                "dimension": dim,
                "description": entry["description"],
                "parameters": params,
                "input_shape": list(in_shape),
                "output_shape": out_shape_str,
                "status": "VERIFIED_READY",
            }
            del model, dummy_input

        except Exception as e:
            print(f"FAILED | Error: {e}")
            all_passed = False
            manifest[name] = {
                "name": name,
                "dimension": dim,
                "description": entry["description"],
                "parameters": None,
                "error": str(e),
                "status": "FAILED_SMOKE_TEST",
            }

    out_file = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "model_registry.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 75)
    if all_passed:
        print(f"\u2705 ALL 13 ARCHITECTURES PASSED SMOKE TESTS. Saved to: {out_file}")
    else:
        print("\u2717 SOME ARCHITECTURES FAILED SMOKE TESTS.")
    print("=" * 75 + "\n")
    return all_passed


if __name__ == "__main__":
    success = run_model_smoke_tests()
    if not success:
        sys.exit(1)
