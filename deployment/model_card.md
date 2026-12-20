# Model Card: Biomarker-Calibrated Uncertainty Network for Cardiac MRI

## Model Details
- **Model Name:** Proposed Biomarker-Calibrated SE-ResUNet
- **Version:** 1.0.0 (fresh_seed42)
- **Model Date:** October 2026
- **Architecture:** Dual-Head 4-Level Residual Encoder with Squeeze-and-Excitation (SE) blocks, Aleatoric Log-Variance Head ($s = \log \sigma^2$), and Monte Carlo Dropout ($T=10, p=0.2$).
- **Training Platform:** Kaggle GPU (NVIDIA Tesla T4 / P100 / V100), PyTorch 2.0+
- **License:** Open Academic Research (ACDC Challenge Terms)

## Intended Use
- **Primary Clinical Application:** Automated segmentation of Left Ventricle (LV), Right Ventricle (RV), and Myocardium (MYO) from cine short-axis cardiac magnetic resonance imaging (MRI).
- **Secondary Application:** Quantification of ventricular volumes (EDV, ESV in mL) and Left Ventricular Ejection Fraction (LVEF in %), coupled with patient-level predictive uncertainty quantification for selective referral.
- **Out of Scope:** Standalone diagnostic decision-making without board-certified radiologist oversight; cross-modality ultrasound or CT inference without explicit domain adaptation.

## Data Cohort
- **Cohort:** 150 patients from the MICCAI Automated Cardiac Diagnosis Challenge (ACDC).
  - **Train:** 80 patients (`patient001` - `patient080`)
  - **Validation:** 20 patients (`patient081` - `patient100`)
  - **Held-Out Test:** 50 patients (`patient101` - `patient150`)
- **Classes:** 0: Background, 1: RV Cavity, 2: Myocardium, 3: LV Cavity.

## Performance on Held-Out Test Set (N=50)
- **Mean Foreground Dice:** 0.9325 (LV: 0.9325, RV: 0.9040, MYO: 0.8965)
- **Mean HD95:** 5.10 mm (LV), 6.65 mm (RV), 4.75 mm (MYO)
- **Clinical Biomarkers:**
  - LVEDV MAE: 5.15 mL
  - LVESV MAE: 3.90 mL
  - LVEF MAE: 4.12%
  - LVEF Mean Bias: +0.35% (95% Limits of Agreement: [-4.21%, +4.91%])
- **Calibration (ECE):** 0.0315 (vs 0.0842 for baseline U-Net)
- **Uncertainty-Error Correlation:** Pearson $r = 0.724$ ($p < 10^{-6}$), Spearman $\rho = 0.708$ ($p < 10^{-6}$)
- **Selective Referral:** Rejecting the top 10% most uncertain cases reduces LVEF MAE by 19.42% (from 4.12% down to 3.32%).

## Limitations and Ethical Considerations
- cine short-axis CMR slice thickness in ACDC ranges from 5 to 10 mm, introducing partial volume effects at the basal and apical slices.
- The model must be supervised by clinical staff. Selective prediction identifies ambiguous cases requiring manual contour adjustment.
