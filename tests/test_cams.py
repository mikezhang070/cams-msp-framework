"""Unit tests for the CAMS (Condition-Aware Measurement Stability) package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cams


def _make_synthetic_df(
    seed=2026,
    N=24,
    T=3,
    k_choices=(2, 3),
    theta_sys=0.0,
    theta_ind=0.0,
    sigma_base=0.02,
    c_true=(1.3, 1.0, 0.7),
    scale=1.0,
    outlier_mult=1.0,
):
    rng = np.random.default_rng(seed)
    c_arr = np.asarray(c_true, dtype=float)
    c_arr /= np.exp(np.mean(np.log(c_arr)))
    cond_names = [f"cond_{t}" for t in range(T)]

    alpha = np.zeros(T)
    if theta_sys > 0:
        raw = np.linspace(-1.0, 1.0, T)
        alpha = raw * np.sqrt(theta_sys / np.var(raw, ddof=1))

    u = rng.normal(0.0, 0.08 * scale, size=N)
    v = rng.normal(0.0, np.sqrt(theta_ind), size=(N, T)) if theta_ind > 0 else np.zeros((N, T))
    sig_i = sigma_base * scale * np.exp(rng.normal(0.0, 0.35, size=N))
    sig_i[0] *= outlier_mult

    rows = []
    for i in range(N):
        for t in range(T):
            k = int(rng.choice(k_choices))
            eps = rng.normal(0.0, sig_i[i] * c_arr[t], size=k)
            vals = u[i] + alpha[t] + v[i, t] + eps
            for tr, val in enumerate(vals):
                rows.append(
                    {
                        "subject_id": f"S{i:02d}",
                        "condition": cond_names[t],
                        "trial_id": tr + 1,
                        "value": float(val),
                    }
                )
    return pd.DataFrame(rows)


def _indexed(df: pd.DataFrame):
    """Map a tidy trial table to the integer arrays used by the CAMS kernels."""
    conds = sorted(df["condition"].unique())
    ids = sorted(df["subject_id"].unique())
    imap = {s: i for i, s in enumerate(ids)}
    tmap = {c: i for i, c in enumerate(conds)}
    y = df["value"].to_numpy(dtype=np.float64)
    si = df["subject_id"].map(imap).to_numpy(dtype=np.int64)
    ci = df["condition"].map(tmap).to_numpy(dtype=np.int64)
    return y, si, ci, len(ids), len(conds)


def test_exact_algebraic_additivity():
    """Verify theta_tot == theta_sys + theta_ind to machine precision under unbalanced heteroscedasticity."""
    df = _make_synthetic_df(
        seed=101,
        N=21,
        T=3,
        k_choices=(2, 3, 4),
        theta_sys=0.001,
        theta_ind=0.002,
        c_true=(1.4, 0.9, 0.7),
        outlier_mult=6.0,
    )
    y, si, ci, n_subj, n_cond = _indexed(df)

    _, theta_tot, theta_sys, theta_ind, psi, c_scale, _ = cams.compute_core_stats(
        y, si, ci, n_subj, n_cond
    )
    assert abs((theta_sys + theta_ind) - theta_tot) < 1e-12
    assert 0.0 <= psi <= 1.0
    assert abs(np.prod(c_scale) - 1.0) < 1e-10


def test_subject_scale_invariance_under_null():
    """Verify that multiplying all observations of subject 0 by 10x leaves F-pivot psi unchanged."""
    df = _make_synthetic_df(seed=202, N=18, T=3, k_choices=(3,), theta_sys=0.0, theta_ind=0.0)
    y1, si, ci, n_subj, n_cond = _indexed(df)
    _, _, _, _, psi1, _, _ = cams.compute_core_stats(y1, si, ci, n_subj, n_cond)

    # Scale subject 0 by 10x (exact invariance requires condition c_scale to hold; check single-subject scaling
    # when c_scale=(1,1,1) homoscedastic across conditions by testing large balanced multiplier on centered obs)
    df_scaled = df.copy()
    mask0 = df_scaled["subject_id"] == "S00"
    df_scaled.loc[mask0, "value"] = df_scaled.loc[mask0, "value"] * 10.0
    y2, si2, ci2, _, _ = _indexed(df_scaled)
    _, _, _, _, psi2, _, _ = cams.compute_core_stats(y2, si2, ci2, n_subj, n_cond)

    # Because c_scale is normalized by geometric mean using subject-normalized variances,
    # psi should remain tightly invariant (well within ~0.02 even after a 10x individual scale jump)
    assert abs(psi1 - psi2) < 0.02


def test_scale_adaptive_reml_across_magnitudes():
    """Verify fit_hls_reml scales cleanly (ratio preserved) between log-ratio (0.02) and degree (5.0) scales."""
    df_small = _make_synthetic_df(
        seed=303,
        N=22,
        T=3,
        k_choices=(3,),
        theta_sys=0.001,
        theta_ind=0.002,
        sigma_base=0.02,
        scale=1.0,
    )
    # Exact 100x scaling of all values -> variances should scale by 100^2 = 10,000x!
    df_large = df_small.copy()
    df_large["value"] = df_large["value"] * 100.0

    def run_fit(frame):
        y, si, ci, n_subj, n_cond = _indexed(frame)
        return cams.fit_hls_reml(y, si, ci, n_subj, n_cond)

    r_s = run_fit(df_small)
    r_l = run_fit(df_large)
    ratio = r_l["theta_tot"] / r_s["theta_tot"]
    assert np.isclose(ratio, 10000.0, rtol=1e-3)
    assert np.allclose(r_l["c_scale"], r_s["c_scale"], rtol=1e-4)


def test_end_to_end_analyze_quadrants():
    """Verify cams.analyze classifies Q1 (null), Q2 (systematic shift), Q3 (individually reactive), and Q4 (noise-dominated)."""
    # Q1: Null (theta = 0)
    df_q1 = _make_synthetic_df(
        seed=401, N=20, T=3, k_choices=(3,), theta_sys=0.0, theta_ind=0.0, sigma_base=0.015
    )
    res_q1 = cams.analyze(df_q1, n_boot=1000, n_ci_boot=50, seed=401)
    assert res_q1["action_quadrant"].startswith("Q1")
    assert len(res_q1["patient_table"]) == 20

    # Q2: Large systematic shift, zero individual reactivity
    df_q2 = _make_synthetic_df(
        seed=402, N=20, T=3, k_choices=(3,), theta_sys=0.008, theta_ind=0.0, sigma_base=0.015
    )
    res_q2 = cams.analyze(df_q2, n_boot=1000, n_ci_boot=50, seed=402)
    assert res_q2["action_quadrant"].startswith("Q2")
    assert res_q2["cams_rhb_p"] < 0.05
    assert res_q2["ind_share_pct"] < 50.0

    # Q3: Large individual reactivity, zero systematic shift
    df_q3 = _make_synthetic_df(
        seed=403, N=24, T=3, k_choices=(3,), theta_sys=0.0, theta_ind=0.006, sigma_base=0.015
    )
    res_q3 = cams.analyze(df_q3, n_boot=1000, n_ci_boot=50, seed=403)
    assert res_q3["action_quadrant"].startswith("Q3")
    assert res_q3["cams_rhb_p"] < 0.05
    assert res_q3["ind_share_pct"] >= 50.0

    # Q4: High trial noise masking potential drift (p >= 0.05, upper 95% CI >= 2.5%)
    df_q4 = _make_synthetic_df(
        seed=404, N=15, T=3, k_choices=(2,), theta_sys=0.0, theta_ind=0.001, sigma_base=0.12
    )
    res_q4 = cams.analyze(df_q4, n_boot=1000, n_ci_boot=50, seed=404)
    assert res_q4["action_quadrant"].startswith("Q4")
    assert res_q4["cams_rhb_p"] >= 0.05
    assert res_q4["rms_pct_CI95_upper"] >= 2.5
