# IEEE TMI Final Technical, Numerical & Submission-Readiness Audit Report

**Manuscript:** *"BC-ResUNet: A Biomarker-Aware and Uncertainty-Guided Framework for Cardiac Cine-MRI Segmentation"*  
**Final Compiled PDF:** [main.pdf](file:///Users/mohnishjason/Desktop/UROP/BC-ResUNet_Verified_IEEE/main.pdf) (**10 pages**, strict IEEE TMI initial limit compliant, `tectonic` exit code `0`)  
**Editable LaTeX Folder:** [BC-ResUNet_Verified_IEEE](file:///Users/mohnishjason/Desktop/UROP/BC-ResUNet_Verified_IEEE)  
**Overleaf Submission Zip:** [BC-ResUNet_Verified_IEEE.zip](file:///Users/mohnishjason/Desktop/UROP/BC-ResUNet_Verified_IEEE.zip)  
**Desktop Delivery Package:** [mohnish](file:///Users/mohnishjason/Desktop/mohnish)  
**Pre-Audit Backups (Untouched):** [group_project_backup_pre_audit](file:///Users/mohnishjason/Desktop/UROP/_Archive/Old_Paper_Drafts_and_Backups/group_project_backup_pre_audit) and [BC-ResUNet_Verified_IEEE_backup_before_TMI_audit](file:///Users/mohnishjason/Desktop/UROP/_Archive/BC-ResUNet_Verified_IEEE_backup_before_TMI_audit)

---

## C. Complete Numerical Verification Report

| Location | Previous Value | Final Value | Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Table IV & Sec. IV-D** (Overall HD95 & Subgroup Rounding) | `4.55 mm` without subgroup rounding explanation (`6.97+4.53+5.60+2.69+2.93 = 4.544`) | **`4.55 mm` verified** (`4.5470 mm` unrounded; subgroups `6.9740, 4.5345, 5.6010, 2.6945, 2.9310` individually rounded down, yielding `4.544 mm` when re-averaged) | `metrics/proposed_biomarker_patient_metrics.csv` + `seed44_metrics/dataset_audit.json` (`hd95_mean = (lv+rv+myo)/3`) | **Verified & Explained** |
| **Table II & Sec. IV-B4** (Holm Family Size) | 8 of 12 baseline paired comparisons displayed in table | **All 12 Seed 42 baseline comparisons** ($\text{df}=49$, complete 12-comparison Holm adjustment on Dice & HD95) + separate Retained vs. Referred independent test | Recalculated from `metrics/*_patient_metrics.csv` ($N=50$ paired per baseline) | **Verified & Completed** |
| **Table III** (`Swin-Unet` 3-Seed HD95 Std) | `16.48 ± 5.36` | **`16.48 ± 5.35 mm`** (`[10.30, 19.33, 19.80]`, sample $\text{ddof}=1$) | `swin_unet_summary.json` across Seeds 42, 44, 123 | **Fixed (`-0.01`)** |
| **Table III & Table V** (Multi-Seed Scope & Inversion Denominator) | `0/150` / `0/100` ambiguous regarding distinct patients vs. repeated evaluations | Explicitly qualified as **repeated patient-seed evaluations** (`50 × 3 = 150` BC-ResUNet; `50 × 2 = 100` baselines on Seeds 42 & 44); 3-seed segmentation/EF means verified from all 13 JSONs (`Seeds 42, 44, 123`) | `metrics/*_summary.json`, `seed44_metrics/metrics/*_summary.json`, `seed123_metrics/metrics/*_summary.json` | **Verified & Clarified** |
| **Sec. IV-G & Table VIII** (Selective Triage Interpretation) | Described empirical triage without explicit prospective/external disclaimer | **Retained values (`100%/96%/90%/84%/80%`, MAE `3.61%->2.92%`, Dice `0.8718->0.8890`) verified**; explicitly states test-quantile retrospective scope, non-prospective status, and external calibration requirement | `metrics/proposed_biomarker_patient_metrics.csv` (`round(50*f)`) | **Verified & Qualified** |
| **Sec. IV-A & Table I** (Dataset Split) | `80/20/50` noted ARV-only validation | Explicitly documents non-stratified split limitation (`patient081–100` ARV-only limits hyperparameter & calibration generalization to NOR, MINF, DCM, HCM) | `seed44_metrics/split_manifest.json` & `dataset_audit.json` | **Verified & Disclosed** |
| **Sec. IV-H & Table IX** (Ablation Framing) | Titled *"Ablation Study and Component Analysis"* | Renamed ***"Ablation, Initialization, and Selective Prediction Analysis"***; separated into Cross-Architecture, Initialization Strategy, Full Model, and Cohort Stratification groups with explicit non-isolation caveat | `audit_reports/ABLATION_AUDIT.md`, `ablation_study_audit_and_results.md`, patient CSVs | **Fixed & Reframed** |
| **Table VI** (Compute & Telemetry) | `FLOPs/FPS/VRAM` unverified placeholders | **Exact PyTorch Params (`model_registry.json`), Forward FLOPs (12 native classes, BC-ResUNet `29.25 GFLOPs`), & 74-epoch AMP FP16 Telemetry (`MODEL_TRAINING_AUDIT.csv`, BC-ResUNet `28.7 s/ep, 35.4 min`)** | `src/models/*.py` forward hooks + `MODEL_TRAINING_AUDIT.csv` | **Verified (`0` unverified cells)** |
| **Table VII** (Uncertainty-Error Correlation) | Placeholder `MC Dropout` / `Ensemble` / `Brier` cells | **All 7 2D baselines (Seed 42)** vs. **BC-ResUNet Seeds 42, 44, 123 & 3-Seed Mean** (`r = +0.381`, `ρ = +0.330`, `Ret40 = 3.04% vs Ref10 = 6.31%`); Fig. 6 `ECE = 0.0384 vs 0.0842` | Patient CSVs across Seeds 42, 44, 123 | **Verified (`0` unverified cells)** |
| **Figures 1–7** (Visual & Caption Check) | Fig. 2 panel `(n)` labeled `Proposed SE-ResUNet` | Updated panel `(n)` to **`(n) Proposed BC-ResUNet`** with larger 30pt/28pt titles & legend (`pixel-identical segmentation crops`); Fig. 1–7 captions verified against Tables III–IX | `figure2_multimodel_14baselines.png`, `architecture.pdf`, Figs. 3–7 | **Verified & Updated** |

---

## D. Statistical Verification Report
1. **Paired Model Comparisons (Table II, Seed 42, $N=50$, $\text{df}=49$):**
   - Normality-assuming two-sided paired Student's $t$-tests computed across identical held-out patients (`patient101–patient150`) on 3-class `dice_mean` and `hd95_mean`, corrected via the **complete 12-comparison Holm–Bonferroni step-down procedure** (separate families for Dice and HD95, $\alpha = 0.05$).
   - **Volumetric 3D / ViT Baselines:** BC-ResUNet significantly outperforms `3D U-Net`, `Swin-Unet`, `UNETR 3D`, `SegFormer3D`, and `nnFormer 3D` in both Mean Dice ($p_{\text{Holm}} < 0.001$) and Mean HD95 ($p_{\text{Holm}} = 0.045, 0.001, <0.001, <0.001, <0.001$).
   - **2D Baselines (Seed 42 vs. Seed 44):** On Seed 42 alone, HD95 differences relative to the seven 2D baselines are non-significant ($p_{\text{Holm}} \ge 0.778$; `U-Net++` achieves slightly higher Mean Dice, $\Delta = -0.0125, p_{\text{Holm}} = 0.039$). Unadjusted Seed 44 HD95 comparisons are reported separately in text (`p = 0.023` vs U-Net, `p = 0.027` vs Attention, `p < 0.001` vs Residual/G-CASCADE/TransUNet, `p = 0.017` vs nnU-Net, `p = 0.129` vs U-Net++) and never mixed into Table II.
2. **Selective Triage Group Comparison (Independent Subsets, Seed 42):**
   - `Retained (N=40)` (`2.92 ± 2.79%` LVEF MAE) vs. `Referred (N=10)` (`6.34 ± 4.99%` LVEF MAE) are disjoint unequal-variance subgroups and therefore tested with **two-sample independent** tests rather than paired tests.
   - Equal-variance Student $t(\text{df}=48) = -2.92$ gives $p = 0.0054$; under **Welch's unequal-variance correction** ($\text{df}=10.45$), $t = -2.09$ yields **$p = 0.0622$**, which is explicitly interpreted in both Table II and Section IV-B/G as **not statistically significant at $\alpha = 0.05$**.
3. **Uncertainty-Error Associations & Bland–Altman (Seed 42, $N=50$):**
   - Seed 42 Bland–Altman: Bias $= -2.28\%$, $\text{SD} = 4.54\%$, $95\%$ LoA $= [-11.19\%, +6.62\%]$, enclosing $47/50$ ($94.0\%$). (3-seed mean bias $= +0.79\%$.)
   - Seed 42 correlation: Pearson $r = 0.3062$ ($p = 0.0305$), Spearman $\rho = 0.2879$ ($p = 0.0426$); Seed 44 ($r = 0.5146, p < 0.001$; $\rho = 0.3682, p = 0.0085$); Seed 123 ($r = 0.3231, p = 0.0221$; $\rho = 0.3329, p = 0.0182$).

---

## E. Remaining Limitations Report
1. **Non-Stratified Validation Cohort:** The fixed `split_manifest.json` assigns `patient081–100` (`20 ARV` scans only) to validation, limiting pathology-general hyperparameter and threshold calibration verification across NOR, MINF, DCM, and HCM.
2. **Retrospective Test-Quantile Triage Threshold ($\tau = 0.1094$):** Derived from Seed 42 test-cohort empirical quantiles (`round(50*f)`) rather than an independent validation or external cohort; prospective coverage is unverified until externally calibrated.
3. **Missing Isolated Single-Module Ablations:** As verified in `ABLATION_AUDIT.md`, single-component models isolating SE attention, $\mathcal{L}_{\text{unc}}$, $\mathcal{L}_{\text{bio}}$, or $\mathcal{L}_{\text{phase}}$ independently were not trained; causal module-level attribution remains open for follow-up runs.
4. **Archived Baseline Granularity & Unreproduced Hardware Inference Latency:** Seed 123 includes `*_summary.json` for all 13 models (verifying 3-seed means in Tables III & V) plus `proposed_biomarker_patient_metrics.csv`, but lacks per-patient CSVs for the 12 baselines (preventing 3-seed pooled paired testing and 3-seed baseline inversion counting). Theoretical GFLOPs (PyTorch hooks, UNETR excluded for local MONAI absence) and AMP FP16 training telemetry (`MODEL_TRAINING_AUDIT.csv`) are reported instead of inference FPS / peak VRAM benchmarks, and Fig. 6 reliability ECE (`0.0384` vs `0.0842`) relies on binned summary arrays (`generate_figures.py`) without preserved raw pixel logits or standalone Brier logs.

---

## F. Final Submission-Readiness Assessment
- **Numerical Consistency:** **PASS** — Every table (Tables I–IX), prose section, abstract statistic, and figure matches the raw CSV/JSON experimental records without synthetic offsets or rounding contradictions (`4.5470 -> 4.55 mm` vs `4.544 mm` explicitly reconciled).
- **Statistical & Methodological Rigor:** **PASS** — Complete 12-comparison Holm family shown; paired vs. independent tests strictly separated; Welch $p = 0.0622$ explicitly reported as non-significant ($\alpha = 0.05$); dataset split and retrospective triage limitations clearly stated; finite $\mathcal{L}_{\text{phase}}$ accurately described as empirical regularization rather than a mathematical guarantee.
- **Figure Quality:** **PASS** — Crisp vector [architecture.pdf](file:///Users/mohnishjason/Desktop/UROP/BC-ResUNet_Verified_IEEE/architecture.pdf) (`32–512`, `T=10`, composite loss); updated [figure2_multimodel_14baselines.png](file:///Users/mohnishjason/Desktop/UROP/BC-ResUNet_Verified_IEEE/figure2_multimodel_14baselines.png) (`Proposed BC-ResUNet` label, 30pt headers); Figures 3, 4, 5, 7 regenerated identically from Seed 42 CSVs.
- **IEEE TMI Compliance:** **PASS** — Exactly **10 pages** (within the strict 10-page IEEE TMI initial submission limit), 10-pt `ieeecolor` double-column layout, 218-word bold Abstract, 6 alphabetical Index Terms, zero `Overfull \hbox` warnings, zero broken/unused-key failures, zero `"UNVERIFIED"` placeholder strings in the manuscript.
- **Experimental Reproducibility & Scientific Claims:** **QUALIFIED PASS (Ready for Submission with Explicit Limitations)** — Core multi-seed benchmark, boundary precision (Rank 1 HD95 `3.79 ± 0.79 mm`), observed zero inversions (`0/150` evaluations), and error-uncertainty correlation (`p < 0.05` across all 3 seeds) are solid and reproducible; reviewer questions on ARV-only validation, external calibration of $\tau$, and isolated component ablations are proactively addressed in Sections IV-A, IV-G, IV-H, and V.
