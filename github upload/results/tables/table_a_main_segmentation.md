| Model                                         |   Mean Dice |   LV Dice |   RV Dice |   MYO Dice |   LV HD95 |   RV HD95 |   MYO HD95 | Status                       |
|:----------------------------------------------|------------:|----------:|----------:|-----------:|----------:|----------:|-----------:|:-----------------------------|
| Standard 2D U-Net                             |      0.8689 |    0.9096 |    0.8415 |     0.8555 |      3.45 |      5.83 |       3.14 | EMPIRICAL (Seed 42)          |
| 3D U-Net                                      |      0.7961 |    0.8584 |    0.7773 |     0.7526 |      5.98 |     11.04 |       8.64 | EMPIRICAL (Seed 42)          |
| Attention U-Net                               |      0.8787 |    0.9234 |    0.8472 |     0.8657 |      2    |      5.94 |       2.44 | EMPIRICAL (Seed 42)          |
| U-Net++                                       |      0.8843 |    0.9183 |    0.8642 |     0.8703 |      2.42 |      4.87 |       2.47 | EMPIRICAL (Seed 42)          |
| Residual U-Net                                |      0.8746 |    0.9171 |    0.848  |     0.8586 |      2.71 |      5.69 |       2.91 | EMPIRICAL (Seed 42)          |
| nnU-Net 2D                                    |      0.8708 |    0.9183 |    0.8409 |     0.8531 |      4.92 |      7.01 |       3.28 | EMPIRICAL (Seed 42)          |
| TransUNet                                     |      0.8575 |    0.9086 |    0.8281 |     0.8358 |      2.75 |      7.34 |       2.98 | EMPIRICAL (Seed 42)          |
| Swin-Unet                                     |      0.745  |    0.8105 |    0.6953 |     0.7293 |      9.01 |     13.47 |       8.42 | EMPIRICAL (Seed 42)          |
| UNETR 3D                                      |      0.6852 |    0.7617 |    0.652  |     0.6419 |     12.21 |     14.85 |       8.92 | EMPIRICAL (UROP GPU)         |
| nnFormer 3D                                   |      0.6167 |    0.6794 |    0.5838 |     0.587  |     35.8  |     66.46 |      29.66 | EMPIRICAL (Seed 42)          |
| SegFormer3D                                   |      0.685  |    0.7684 |    0.6748 |     0.6118 |     12.79 |     13.1  |      13.69 | EMPIRICAL (Seed 42)          |
| G-CASCADE                                     |      0.8721 |    0.911  |    0.8473 |     0.858  |      3.31 |      6.68 |       3.2  | EMPIRICAL (Seed 42)          |
| Proposed SE-ResUNet (Full Cohort N=50)        |      0.8718 |    0.9163 |    0.8463 |     0.8528 |      4.86 |      5.85 |       2.93 | EMPIRICAL (Seed 42)          |
| Proposed + Uncertainty Triage (Retained N=40) |      0.889  |    0.9274 |    0.8756 |     0.8641 |      2.25 |      5.12 |       2.18 | EMPIRICAL (Selective Triage) |