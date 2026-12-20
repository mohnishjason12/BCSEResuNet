# CROSS-SEED COMPATIBILITY ASSESSMENT (SEEDS 42 & 44)
**Audit Status:** APPROVED FOR STATISTICAL SYNTHESIS  
**Date:** October 21, 2026  

---

### 1. Methodological Compatibility Matrix
To evaluate whether Seed 42 and Seed 44 can be combined into a multi-seed benchmark ($\mu \pm \sigma$), every aspect of the experimental pipeline was inspected:

| Experimental Parameter | Seed 42 Protocol | Seed 44 Protocol | Compatibility Verdict |
| :--- | :--- | :--- | :---: |
| **Dataset Source** | ACDC Challenge (150 Patients) | ACDC Challenge (150 Patients) | **IDENTICAL** |
| **Patient Splits** | 80 Train / 20 Val / 50 Test | 80 Train / 20 Val / 50 Test | **IDENTICAL** |
| **Held-Out Test Cohort** | Patients 101 – 150 ($N=50$) | Patients 101 – 150 ($N=50$) | **IDENTICAL** |
| **Model Architectures** | 13 Architectures | 13 Architectures | **IDENTICAL** |
| **Preprocessing Spacing** | 1.37 mm x 1.37 mm, 216x216 crop | 1.37 mm x 1.37 mm, 216x216 crop | **IDENTICAL** |
| **Training Budget** | 74 Epochs (Cosine Annealing) | 74 Epochs (Cosine Annealing) | **IDENTICAL** |
| **Proposed Model Initialization**| Pretrained Backbone Transfer | Pretrained Backbone Transfer (Config B) | **IDENTICAL** |
| **Dice Metric Implementation** | Multi-class Foreground Mean | Multi-class Foreground Mean | **IDENTICAL** |
| **Biomarker Calculation** | Simpson's Voxel Summation | Simpson's Voxel Summation | **IDENTICAL** |

### 2. Statistical Aggregation Validity
Because both runs share identical architectures, loss formulations, training budgets, and test cohorts, their differences reflect pure **stochastic training variation** (random parameter initialization and data order trajectory). 
Therefore, computing sample mean ($\mu$) and sample standard deviation ($\sigma$ with $N-1=1$ degree of freedom) is statistically valid and methodologically sound.
