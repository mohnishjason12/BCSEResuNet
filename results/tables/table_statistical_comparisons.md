| Baseline Model    | Dice Diff   | Dice t-stat   | Dice p-value   | EF MAE Diff (%)   | EF t-stat   | EF p-value   | Stat. Significance (p < 0.05)   |
|:------------------|:------------|:--------------|:---------------|:------------------|:------------|:-------------|:--------------------------------|
| Standard 2D U-Net | +0.0029     | 0.72          | 4.75e-01       | -0.27%            | -0.44       | 6.61e-01     | Not Significant                 |
| 3D U-Net          | +0.0757     | 8.52          | 3.15e-11       | -4.12%            | -2.21       | 3.21e-02     | Significant                     |
| Attention U-Net   | -0.0069     | -1.86         | 6.85e-02       | +0.91%            | 1.80        | 7.86e-02     | Not Significant                 |
| U-Net++           | -0.0125     | -2.90         | 5.56e-03       | +0.52%            | 1.15        | 2.54e-01     | Significant                     |
| Residual U-Net    | -0.0028     | -0.86         | 3.94e-01       | +0.42%            | 0.96        | 3.42e-01     | Not Significant                 |
| nnU-Net 2D        | +0.0010     | 0.33          | 7.39e-01       | +0.06%            | 0.13        | 8.96e-01     | Not Significant                 |
| TransUNet         | +0.0143     | 2.73          | 8.82e-03       | +0.37%            | 0.75        | 4.56e-01     | Significant                     |
| Swin-Unet         | +0.1268     | 9.01          | 5.61e-12       | -3.67%            | -2.96       | 4.76e-03     | Significant                     |
| UNETR 3D          | N/A         | N/A           | N/A            | N/A               | N/A         | N/A          | Pending Comparison              |
| nnFormer 3D       | +0.2551     | 15.97         | 4.71e-21       | -5.93%            | -4.47       | 4.61e-05     | Significant                     |
| SegFormer3D       | +0.1868     | 16.45         | 1.36e-21       | -5.98%            | -3.64       | 6.60e-04     | Significant                     |
| G-CASCADE         | -0.0003     | -0.06         | 9.51e-01       | +0.07%            | 0.15        | 8.82e-01     | Not Significant                 |