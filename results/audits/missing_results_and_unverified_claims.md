# MISSING RESULTS AND UNVERIFIED CLAIMS REGISTER
**Auditor:** Senior Medical Imaging Researcher & Research Integrity Auditor  

---

### 1. Unexecuted Seeds
* **Seed 48:** Mentioned in prompt template, but completely non-existent on disk. Replaced with verified Seed 42 companion run.
* **Seed 123 & Seed 2026:** Configured and packaged in collaborator guides, awaiting external collaborator GPU execution.

### 2. Isolated Single-Component Ablation Runs
* Standalone `+ Biomarker Loss Only` (without uncertainty) and `+ Uncertainty Only` (without biomarker loss) checkpoints were not trained in Seed 44.
* Earlier tables had legacy placeholders (0.9011, 0.9061) which were stripped out during this audit.
* The verified empirical ablation progression compares:
  1. Base Residual U-Net (0.8804)
  2. Full Model Scratch (0.8286)
  3. Full Model Transfer (0.8719)
  4. Uncertainty Triage (0.8890)

### 3. Between-Seed Sample Size Limitation
* Current sample standard deviations are computed across **$N=2$ seeds** (Seed 42 and Seed 44).
* Degrees of freedom: $\text{ddof} = 1$.
* While preliminary, the cross-seed variance for Proposed SE-ResUNet is exceptionally small ($\sigma = \pm 0.0001$).
