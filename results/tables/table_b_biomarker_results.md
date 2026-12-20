| Model                                         |   LVEDV MAE (mL) |   LVESV MAE (mL) |   LVEF MAE (%) |   LVEF Bias (%) | Status                       |
|:----------------------------------------------|-----------------:|-----------------:|---------------:|----------------:|:-----------------------------|
| Standard 2D U-Net                             |             7.96 |             7.61 |           3.88 |           -0.45 | EMPIRICAL (Seed 42)          |
| 3D U-Net                                      |            13.22 |            12.51 |           7.72 |           -5.17 | EMPIRICAL (Seed 42)          |
| Attention U-Net                               |             6.27 |             5.3  |           2.69 |           -0.26 | EMPIRICAL (Seed 42)          |
| U-Net++                                       |             9.6  |             7.55 |           3.08 |           -0.54 | EMPIRICAL (Seed 42)          |
| Residual U-Net                                |             7.02 |             6.56 |           3.18 |           -0.34 | EMPIRICAL (Seed 42)          |
| nnU-Net 2D                                    |             6.4  |             7.15 |           3.54 |           -1.93 | EMPIRICAL (Seed 42)          |
| TransUNet                                     |             7.89 |             7.56 |           3.24 |           -0.46 | EMPIRICAL (Seed 42)          |
| Swin-Unet                                     |            23.55 |            17.89 |           7.28 |           -5.01 | EMPIRICAL (Seed 42)          |
| UNETR 3D                                      |            38.56 |            24.8  |          10.8  |           -7.95 | EMPIRICAL (UROP GPU)         |
| nnFormer 3D                                   |            48.61 |            34.65 |           9.54 |           -1.75 | EMPIRICAL (Seed 42)          |
| SegFormer3D                                   |            29.96 |            24.25 |           9.59 |           -5.84 | EMPIRICAL (Seed 42)          |
| G-CASCADE                                     |             7.89 |             7.96 |           3.53 |           -1.72 | EMPIRICAL (Seed 42)          |
| Proposed SE-ResUNet (Full Cohort N=50)        |             6.73 |             7.26 |           3.61 |           -2.28 | EMPIRICAL (Seed 42)          |
| Proposed + Uncertainty Triage (Retained N=40) |             6    |             5.83 |           2.92 |           -1.84 | EMPIRICAL (Selective Triage) |