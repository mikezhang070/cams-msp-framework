# CAMS: Condition-Aware Measurement Stability Framework

A heteroscedasticity-robust, open-source statistical and clinimetric framework for evaluating whether musculoskeletal and biomechanical symmetry or movement outcomes remain stable across operating conditions (e.g., walking speed, incline, stair height, load, dual-task, or rater).

Developed and validated for submission to *Musculoskeletal Science and Practice* (MSP).

## Why CAMS?

1. **Solves $\sigma_i^4$ Outlier Hijacking**: Conventional unweighted excess-variance permutation tests allow a single high-noise participant (e.g., `ACLR27` with $\sim10\times$ higher within-tier trial noise) to dominate the null variance, masking true instability across the cohort. `CAMS-RHB` uses a scale-aligned residual-shape bootstrap of a bounded heteroscedastic $F$-pivot ($\bar{\psi}$), maintaining nominal Type I error ($0.040\text{–}0.054$) while elevating small-sample detection power ($40.2\% \to 99.8\%$ at $N=21$).
2. **Models Both Condition & Subject Heteroscedasticity**: `CAMS-HLS` combines Smyth (2004) empirical-Bayes subject dispersion shrinkage with condition scaling ($c_t$) in an exact Sherman–Morrison REML engine, preventing trial noise from leaking into variance-component estimates and cutting RMSE by $4.2\times\text{–}10.4\times$.
3. **2×2 Clinical Measurement Action Matrix**: Translates variance decomposition ($\theta_{\text{tot}} = \theta_{\text{sys}} + \theta_{\text{ind}}$) into actionable clinical decisions:
   - **Q1 (Condition-Invariant)**: Single-condition clinical testing is valid.
   - **Q2 (Systematic Shift)**: Apply a normative condition-adjustment curve.
   - **Q3 (Individually Reactive)**: Standardise test condition or profile multi-condition trajectories.
   - **Q4 (Noise-Dominated)**: Increase trial counts ($k$) via the built-in `(N, k)` Design Optimizer.

## Quickstart (4-Column Tidy CSV Contract)

Provide any tidy CSV or `pandas.DataFrame` with four columns: `subject_id`, `condition`, `trial_id`, `value`.

```bash
pip install -e .
```

```python
import pandas as pd
import cams

df = pd.read_csv("my_gait_trials.csv")
res = cams.analyze(df, subject_col="subject_id", condition_col="condition", value_col="value")

print("Action Quadrant:", res["action_quadrant"])
print("CAMS-HLS theta_tot:", res["cams_hls_theta_tot"], "95% CI:", res["cams_hls_CI95"])
print("CAMS-RHB p-value:", res["cams_rhb_p"])
print("Individual share (%):", res["ind_share_pct"])
print(res["patient_table"].sort_values("eb_reactivity_sd", ascending=False).head())
```

## Repository Structure

| Path | Contents |
| --- | --- |
| `cams/` | Installable statistical package (`cams.analyze`, `fit_hls_reml`, `cams_rhb_test`, `compute_core_stats`, `multiverse_audit`, `design_power_check`). |
| `scripts/figures/fig1.py` | Fig. 1 workflow diagram (SVG, PDF, PNG). Colors and layout live in this file. |
| `scripts/figures/fig2.py` | Fig. 2 simulation benchmark. |
| `scripts/figures/fig3.py` | Fig. 3 multi-cohort external validation. |
| `scripts/figures/fig4.py` | Fig. 4 one-dimensional waveform profiles. |
| `scripts/figures/fig5.py` | Fig. 5 clinical phenotypes and multiverse audit. |
| `results/` | Verified outputs (`cams_step1_full_benchmark.csv`, `compwalk_12cell_cams.csv`, `camargo_external_cams.csv`, `compwalk_1d_waveform_cams.csv`, `compwalk_multiverse_audit.csv`, `cams_design_optimizer.csv`, `compwalk_demographics.csv`, `aclr_phenotypes_*.csv`, `aclr_whole_limb_screening.csv`, and `colab_verified_results.zip`). |
| `figures/` | Publication figures (`Fig1`–`Fig5` PNG and PDF, plus the editable `Fig1` SVG). |
| `tests/` | `test_cams.py` for the statistical package. |

## Reproducibility & Verification

```bash
pytest
python scripts/figures/fig1.py
python scripts/figures/fig2.py
python scripts/figures/fig3.py
python scripts/figures/fig4.py
python scripts/figures/fig5.py
```
