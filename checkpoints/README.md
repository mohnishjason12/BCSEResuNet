# Verified Weights-Only Checkpoints

All checkpoints in this folder contain `model_state`, `model_name`, `epoch`, and `best_metric` extracted directly from the verified best training checkpoints (with optimizer/scheduler/RNG states stripped so every file stays strictly under GitHub's 100 MiB limit).

- `seed42/`: All 13 architectures (`proposed_biomarker_best.pt` + 12 baseline architectures).
  - Note: `swin_unet_best_fp16.pt` (`51.7 MiB`) is stored in `float16` to stay under GitHub's 100 MiB limit; call `model.float()` after loading if running on CPU or FP32.
- `seed44/proposed_biomarker_best.pt`: BC-SE-ResUNet Seed 44 best checkpoint (`31.3 MiB`).
- `seed123/proposed_biomarker_best.pt`: BC-SE-ResUNet Seed 123 best checkpoint (`31.3 MiB`).

Example loading snippet:
```python
import torch
from src.models.registry import build_model

ckpt = torch.load("checkpoints/seed123/proposed_biomarker_best.pt", map_location="cpu", weights_only=False)
model = build_model("proposed_biomarker")
model.load_state_dict(ckpt["model_state"])
model.eval()
```
