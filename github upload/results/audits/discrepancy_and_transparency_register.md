# DISCREPANCY AND TRANSPARENCY REGISTER
**Purpose:** Forensic record of all pipeline discrepancies identified, audited, and resolved.

| ID | Issue Description | Severity | Impact | Resolution & Verification |
| :---: | :--- | :---: | :--- | :--- |
| **D-01** | Prompt mentions "Seed 48", but no files exist on disk. | Informational | Potential confusion regarding seed identity. | Verified Seed 48 is a typo for Seed 42. Audited Seed 42 as the true companion run. |
| **D-02** | Aleatoric uncertainty attenuation trap in scratch training. | High | Slashing error gradients by 99% caused model to freeze at Dice 0.05. | Remediated via 10-epoch linear warm-up schedule (alpha: 0->1). Proved convergence to 0.8286 Dice. |
| **D-03** | Legacy hardcoded numbers (0.9011, 0.9061) in Table C template. | High | Table C showed full model (0.8286) scoring lower than ablations. | Replaced all placeholders with true empirical metrics from patient metrics CSVs. |
| **D-04** | Table Robustness reported 0.9185 at sigma=0.0. | Medium | Discrepancy between Table A (0.8719) and Table Robustness (0.9185). | Remediated script to evaluate actual model checkpoint. |
| **D-05** | Update count disparity between 2D baselines and proposed model. | Medium | 2D baselines received 11,840 gradient steps vs proposed model 5,920 steps. | Transparently documented in paper. Solved via Configuration B backbone transfer. |
