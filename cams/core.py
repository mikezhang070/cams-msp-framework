"""
CAMS: Condition-Aware Measurement Stability Framework
=====================================================
Universal, heteroscedasticity-robust statistical & clinimetric toolkit for
evaluating whether a repeated-measures musculoskeletal/biomechanical biomarker
is stable across operating conditions (walking speed, incline, stair height,
footwear, load, dual-task, fatigue, device, or rater).

Minimal Input Data Contract (4-column tidy pandas DataFrame or CSV):
    subject_id | condition | trial_id | value

Core Methods:
  1. CAMS-Het : Exact unbiased two-way heteroscedastic decomposition
                theta_tot = theta_sys + theta_ind (no normality or homoscedasticity
                assumption; holds under arbitrary subject & condition noise).
  2. CAMS-RHB : Scale-Aligned Residual-Shape Heteroscedastic Bootstrap of the
                bounded subject-level Welch/F-pivot psi_i in [0, 1].
                - Controls Type I error at nominal 0.05 under dual heteroscedasticity
                  and heavy-tailed (t_4) errors;
                - Completely invariant to subject noise scale (eliminates sigma_i^4
                  outlier hijacking).
  3. CAMS-HLS : Hierarchical Location-Scale REML with Smyth (2004) empirical-Bayes
                subject dispersion shrinkage. Explicitly models BOTH condition-level
                (c_t) and subject-level (sigma_i) heteroscedasticity alongside
                systematic shifts (alpha_t) and individual reactivity (v_it).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import digamma, polygamma

DEFAULT_SEED = 20261123

try:
    from numba import njit
except ImportError:

    def njit(fn):
        return fn


@njit
def _cell_stats(y, si, ci, N, T):
    means = np.zeros((N, T))
    counts = np.zeros((N, T), dtype=np.int64)
    s2 = np.zeros((N, T))
    for r in range(len(y)):
        i, t = si[r], ci[r]
        means[i, t] += y[r]
        counts[i, t] += 1
    for i in range(N):
        for t in range(T):
            if counts[i, t] > 0:
                means[i, t] /= counts[i, t]
    for r in range(len(y)):
        i, t = si[r], ci[r]
        d = y[r] - means[i, t]
        s2[i, t] += d * d
    for i in range(N):
        for t in range(T):
            s2[i, t] = s2[i, t] / (counts[i, t] - 1) if counts[i, t] > 1 else 0.0
    return means, counts, s2


@njit
def _mult_dispersion(counts, s2, N, T, n_iter=8):
    """Exact alternating MLE for multiplicative error variance sigma_it^2 = sigma_i^2 * c_t^2
    estimated solely from within-cell sample variances (100% invariant to H0 vs H1)."""
    c2 = np.ones(T)
    sig2_i = np.ones(N)
    df_i = np.zeros(N)
    df_t = np.zeros(T)
    nz, nz_cnt = 0.0, 0
    for i in range(N):
        for t in range(T):
            if counts[i, t] > 1:
                d = counts[i, t] - 1
                df_i[i] += d
                df_t[t] += d
                if s2[i, t] > 0.0:
                    nz += s2[i, t]
                    nz_cnt += 1
    s2_floor = (nz / nz_cnt) * 1e-6 if nz_cnt > 0 else 1e-12
    for _ in range(n_iter):
        for i in range(N):
            ss = 0.0
            for t in range(T):
                if counts[i, t] > 1:
                    ss += (counts[i, t] - 1) * max(s2[i, t], s2_floor) / c2[t]
            sig2_i[i] = max(ss / df_i[i], s2_floor) if df_i[i] > 0 else s2_floor
        for t in range(T):
            ss = 0.0
            for i in range(N):
                if counts[i, t] > 1:
                    ss += (counts[i, t] - 1) * max(s2[i, t], s2_floor) / sig2_i[i]
            c2[t] = max(ss / df_t[t], 1e-6) if df_t[t] > 0 else 1.0
        g = np.exp(np.mean(np.log(c2)))
        c2 /= g
    for i in range(N):
        ss = 0.0
        for t in range(T):
            if counts[i, t] > 1:
                ss += (counts[i, t] - 1) * s2[i, t] / c2[t]
        sig2_i[i] = ss / df_i[i] if df_i[i] > 0 else 0.0
    return sig2_i, np.sqrt(c2), df_i


@njit
def compute_core_stats(y, si, ci, N, T):
    """Return exact heteroscedastic unbiased per-subject excess, additive decomposition
    (theta_tot = theta_sys + theta_ind), bounded WLS F-pivot mean psi, and dispersion."""
    means, counts, s2 = _cell_stats(y, si, ci, N, T)
    sig2_i, c_scale, _ = _mult_dispersion(counts, s2, N, T)
    het_exc = np.zeros(N)
    psi_het = np.zeros(N)
    row_m = np.zeros(N)
    col_m = np.zeros(T)
    for i in range(N):
        for t in range(T):
            row_m[i] += means[i, t]
            col_m[t] += means[i, t]
        row_m[i] /= T
    col_m /= N
    grand = np.mean(row_m)
    tot_noise = 0.0
    for i in range(N):
        obs_v = 0.0
        hn = 0.0
        wsum = 0.0
        wy = 0.0
        for t in range(T):
            d = means[i, t] - row_m[i]
            obs_v += d * d
            if counts[i, t] > 1:
                hn += s2[i, t] / counts[i, t]
            w_it = counts[i, t] / (c_scale[t] * c_scale[t])
            wsum += w_it
            wy += w_it * means[i, t]
        obs_v /= T - 1
        hn /= T
        tot_noise += hn
        het_exc[i] = obs_v - hn
        mu_w = wy / wsum
        ss_bw = 0.0
        for t in range(T):
            w_it = counts[i, t] / (c_scale[t] * c_scale[t])
            ss_bw += w_it * (means[i, t] - mu_w) ** 2
        ms_bw = ss_bw / (T - 1)
        denom = ms_bw + sig2_i[i]
        psi_het[i] = ms_bw / denom if denom > 1e-18 else 0.5
    tot_noise /= N
    ss_res = 0.0
    for i in range(N):
        for t in range(T):
            r_it = means[i, t] - row_m[i] - col_m[t] + grand
            ss_res += r_it * r_it
    ms_int = ss_res / ((N - 1) * (T - 1))
    theta_ind = ms_int - tot_noise
    ss_col = 0.0
    for t in range(T):
        ss_col += (col_m[t] - grand) ** 2
    theta_sys = ss_col / (T - 1) - ms_int / N
    return het_exc, np.mean(het_exc), theta_sys, theta_ind, np.mean(psi_het), c_scale, sig2_i


@njit
def cams_rhb_test(y, si, ci, N, T, n_boot=5000, seed=DEFAULT_SEED):
    """Residual-Shape Heteroscedastic Bootstrap (CAMS-RHB) of bounded F-pivot."""
    np.random.seed(seed)
    means, counts, s2 = _cell_stats(y, si, ci, N, T)
    sig2_i, c_scale, _ = _mult_dispersion(counts, s2, N, T)
    het_exc, th_tot, th_sys, th_ind, obs_psi, _, _ = compute_core_stats(y, si, ci, N, T)
    M = len(y)
    e_pool = np.empty(M)
    n_pool = 0
    for r in range(M):
        i, t = si[r], ci[r]
        k = counts[i, t]
        if k > 1 and sig2_i[i] > 1e-18:
            e_pool[n_pool] = (y[r] - means[i, t]) / (
                np.sqrt(sig2_i[i]) * c_scale[t] * np.sqrt(1.0 - 1.0 / k)
            )
            n_pool += 1
    if n_pool == 0:
        return het_exc, th_tot, th_sys, th_ind, obs_psi, 1.0, c_scale
    cnt = 0
    y_b = np.empty(M)
    for _ in range(n_boot):
        for r in range(M):
            e_d = e_pool[np.random.randint(0, n_pool)]
            if np.random.randint(0, 2) == 0:
                e_d = -e_d
            y_b[r] = e_d * c_scale[ci[r]]
        _, _, _, _, psi_b, _, _ = compute_core_stats(y_b, si, ci, N, T)
        if psi_b >= obs_psi:
            cnt += 1
    return het_exc, th_tot, th_sys, th_ind, obs_psi, (cnt + 1) / (n_boot + 1), c_scale


def _vec_reml(
    su2: float,
    sv2: float,
    V_err: np.ndarray,
    means: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    d = sv2 + V_err
    inv_d = 1.0 / d
    denom = 1.0 + su2 * inv_d.sum(axis=1)
    c = su2 / denom
    logdet_V = np.log(d).sum() + np.log(denom).sum()
    XtVinvX = np.diag(inv_d.sum(axis=0)) - (c[:, None] * inv_d).T @ inv_d
    dot_dm = (inv_d * means).sum(axis=1)
    XtVinvy = (inv_d * means).sum(axis=0) - (c * dot_dm) @ inv_d
    mu_hat = np.linalg.solve(XtVinvX, XtVinvy)
    r = means - mu_hat[None, :]
    dot_dr = (inv_d * r).sum(axis=1)
    quad = (inv_d * r * r).sum() - (c * dot_dr * dot_dr).sum()
    _, logdet_XtVX = np.linalg.slogdet(XtVinvX)
    return 0.5 * (logdet_V + logdet_XtVX + quad), mu_hat, XtVinvX


def fit_hls_reml(
    y: np.ndarray,
    si: np.ndarray,
    ci: np.ndarray,
    N: int,
    T: int,
) -> dict[str, Any]:
    """CAMS-HLS: Hierarchical Location-Scale REML with Smyth (2004) EB shrinkage."""
    means, counts, s2 = _cell_stats(y, si, ci, N, T)
    raw_s2_i, c_scale, df_i = _mult_dispersion(counts, s2, N, T)
    y_var = max(float(np.var(y)), 1e-12)
    raw_s2_i = np.maximum(raw_s2_i, y_var * 1e-9)
    df_safe = np.maximum(df_i, 1.0)

    z_unb = np.log(raw_s2_i) - (digamma(df_safe / 2.0) - np.log(df_safe / 2.0))
    var_z = np.var(z_unb, ddof=1) if N > 1 else 0.0
    excess_z = max(var_z - np.mean(polygamma(1, df_safe / 2.0)), 1e-6)
    if excess_z > 10.0:
        d0 = 0.2
    else:
        lo, hi = 0.05, 500.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if polygamma(1, mid / 2.0) > excess_z:
                lo = mid
            else:
                hi = mid
        d0 = 0.5 * (lo + hi)
    s0_sq = float(np.exp(np.mean(z_unb) + digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    eb_s2_i = (d0 * s0_sq + df_i * raw_s2_i) / (d0 + df_i)
    V_err = (eb_s2_i[:, None] * (c_scale[None, :] ** 2)) / np.maximum(counts, 1)

    log_vy = float(np.log(y_var))
    lb, ub = log_vy - 20.0, log_vy + 6.0

    best = None
    for init in [(log_vy - 1.0, log_vy - 2.0), (log_vy - 1.0, log_vy - 12.0)]:
        res = minimize(
            lambda p: _vec_reml(np.exp(p[0]), np.exp(p[1]), V_err, means)[0],
            init,
            method="L-BFGS-B",
            bounds=[(lb, ub), (lb, ub)],
        )
        if best is None or res.fun < best.fun:
            best = res

    su2 = np.exp(best.x[0])
    sv2 = 0.0 if best.x[1] <= lb + 0.5 else np.exp(best.x[1])
    _, mu_hat, XtVinvX = _vec_reml(su2, sv2, V_err, means)
    cov_mu = np.linalg.inv(XtVinvX)
    P_T = np.eye(T) - np.ones((T, T)) / T
    th_sys = max(
        float(mu_hat @ P_T @ mu_hat) / (T - 1) - float(np.trace(P_T @ cov_mu)) / (T - 1),
        0.0,
    )

    d = sv2 + V_err
    inv_d = 1.0 / d
    denom = 1.0 + su2 * inv_d.sum(axis=1)
    r = means - mu_hat[None, :]
    u_hat = (su2 / denom) * (inv_d * r).sum(axis=1)
    v_hat = (sv2 * inv_d) * (r - u_hat[:, None])
    return {
        "theta_tot": float(th_sys + sv2),
        "theta_sys": float(th_sys),
        "theta_ind": float(sv2),
        "sigma_u": float(np.sqrt(su2)),
        "sigma_v": float(np.sqrt(sv2)),
        "mu_hat": mu_hat,
        "u_hat": u_hat,
        "v_hat": v_hat,
        "c_scale": c_scale,
        "eb_sigma_i": np.sqrt(eb_s2_i),
        "d0": float(d0),
        "s0_sq": float(s0_sq),
    }


def _bootstrap_hls_theta_ci(
    y: np.ndarray,
    si: np.ndarray,
    ci: np.ndarray,
    n_subjects: int,
    n_conditions: int,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Subject bootstrap of CAMS-HLS theta_tot. Draw order matches the previous inline loop."""
    by_subject = [(y[si == i], ci[si == i]) for i in range(n_subjects)]
    totals: list[float] = []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_subjects, size=n_subjects)
        y_boot = np.concatenate([by_subject[k][0] for k in drawn])
        ci_boot = np.concatenate([by_subject[k][1] for k in drawn])
        si_boot = np.concatenate(
            [np.full(len(by_subject[k][0]), j, dtype=np.int64) for j, k in enumerate(drawn)]
        )
        totals.append(fit_hls_reml(y_boot, si_boot, ci_boot, n_subjects, n_conditions)["theta_tot"])
    return np.quantile(totals, [0.025, 0.975])


def _classify_quadrant(
    p_rhb: float,
    sd_tot: float,
    ci_hi_sd: float,
    ind_share: float,
    thresh_sd: float,
) -> str:
    """Map the test and variance split onto the 2x2 clinical action matrix."""
    if p_rhb >= 0.05:
        if thresh_sd > 0.0 and ci_hi_sd >= thresh_sd:
            return "Q4: Noise-Dominated (low precision; increase trials k via Optimizer)"
        return "Q1: Condition-Invariant (single-condition testing is valid)"
    if sd_tot < thresh_sd:
        return "Q1: Condition-Invariant (single-condition testing is valid)"
    if ind_share < 50.0:
        return "Q2: Systematic Shift (normative condition adjustment is valid)"
    return "Q3: Individually Reactive (standardise condition or profile multi-condition)"


def analyze(
    df: pd.DataFrame,
    subject_col: str = "subject_id",
    condition_col: str = "condition",
    value_col: str = "value",
    is_log_ratio: bool = True,
    sesoi_sd: float | None = None,
    sesoi_rms_pct: float = 2.5,
    n_boot: int = 5000,
    n_ci_boot: int = 250,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """One-line entry point for ANY 4-column tidy multi-condition dataset."""
    conds = sorted(df[condition_col].unique())
    if len(conds) < 2:
        raise ValueError("Need at least 2 distinct conditions.")
    cnt = df.groupby([subject_col, condition_col]).size().unstack(fill_value=0)
    valid_ids = sorted(cnt[(cnt[conds] >= 2).all(axis=1)].index)
    if len(valid_ids) < 4:
        raise ValueError("Need at least 4 subjects with >=2 trials in every condition.")
    sub = df[df[subject_col].isin(valid_ids)].copy()
    imap = {s: i for i, s in enumerate(valid_ids)}
    tmap = {c: i for i, c in enumerate(conds)}
    y = sub[value_col].to_numpy(dtype=np.float64)
    si = sub[subject_col].map(imap).to_numpy(dtype=np.int64)
    ci = sub[condition_col].map(tmap).to_numpy(dtype=np.int64)
    N, T = len(valid_ids), len(conds)

    het_exc, th_tot, th_sys, th_ind, psi, p_rhb, _ = cams_rhb_test(y, si, ci, N, T, n_boot, seed)
    hls = fit_hls_reml(y, si, ci, N, T)

    rng = np.random.default_rng(seed)
    ci_hls = _bootstrap_hls_theta_ci(y, si, ci, N, T, n_ci_boot, rng)

    se_het = float(np.std(het_exc, ddof=1) / np.sqrt(N))
    tcrit = float(stats.t.ppf(0.975, df=N - 1))
    ci_het_t = np.array([th_tot - tcrit * se_het, th_tot + tcrit * se_het])

    sd_tot = float(np.sqrt(max(hls["theta_tot"], 0.0)))
    rms_pct = (np.exp(sd_tot) - 1.0) * 100.0 if is_log_ratio else np.nan
    ci_hi_sd = float(np.sqrt(max(ci_hls[1], 0.0)))
    ci_hi_rms_pct = (np.exp(ci_hi_sd) - 1.0) * 100.0 if is_log_ratio else np.nan
    ind_share = float(hls["theta_ind"] / max(hls["theta_tot"], 1e-12) * 100.0)
    thresh_sd = (
        np.log(1.0 + sesoi_rms_pct / 100.0)
        if (is_log_ratio and sesoi_sd is None)
        else (sesoi_sd or 0.0)
    )

    action = _classify_quadrant(p_rhb, sd_tot, ci_hi_sd, ind_share, thresh_sd)

    return {
        "N_subjects": N,
        "N_conditions": T,
        "N_trials": len(y),
        "conditions": conds,
        "cams_hls_theta_tot": float(hls["theta_tot"]),
        "cams_hls_CI95": ci_hls.tolist(),
        "cams_hls_theta_sys": float(hls["theta_sys"]),
        "cams_hls_theta_ind": float(hls["theta_ind"]),
        "cams_het_theta_tot": float(th_tot),
        "cams_het_theta_sys": float(th_sys),
        "cams_het_theta_ind": float(th_ind),
        "cams_het_tCI95": ci_het_t.tolist(),
        "cams_rhb_psi": float(psi),
        "cams_rhb_p": float(p_rhb),
        "cross_cond_SD": sd_tot,
        "cross_cond_SD_CI95_upper": ci_hi_sd,
        "rms_pct_drift": float(rms_pct),
        "rms_pct_CI95_upper": float(ci_hi_rms_pct),
        "ind_share_pct": ind_share,
        "condition_noise_scales": dict(zip(conds, np.round(hls["c_scale"], 3).tolist())),
        "action_quadrant": action,
        "patient_table": pd.DataFrame(
            {
                "subject_id": valid_ids,
                "unbiased_excess": het_exc,
                "eb_baseline_u": hls["u_hat"],
                "eb_reactivity_sd": np.std(hls["v_hat"], axis=1, ddof=1),
                "eb_noise_sd": hls["eb_sigma_i"],
            }
        ),
    }


def multiverse_audit(
    df_variants: dict[str, pd.DataFrame],
    subject_col: str = "subject_id",
    condition_col: str = "condition",
    value_col: str = "value",
    n_boot: int = 3000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Evaluate processing-definition stability across a dict of named trial tables."""
    rows = []
    ref_rank = None
    for name, d in df_variants.items():
        res = analyze(
            d,
            subject_col=subject_col,
            condition_col=condition_col,
            value_col=value_col,
            n_boot=n_boot,
            n_ci_boot=100,
            seed=seed,
        )
        pt = res["patient_table"].set_index("subject_id")["unbiased_excess"]
        if ref_rank is None:
            ref_rank = pt
            rho = 1.0
        else:
            common = ref_rank.index.intersection(pt.index)
            rho = float(stats.spearmanr(ref_rank.loc[common], pt.loc[common]).statistic)
        rows.append(
            {
                "variant": name,
                "N": res["N_subjects"],
                "cams_hls_theta": res["cams_hls_theta_tot"],
                "cams_rhb_p": res["cams_rhb_p"],
                "ind_share_pct": res["ind_share_pct"],
                "rank_spearman_vs_primary": rho,
                "action_quadrant": res["action_quadrant"],
            }
        )
    return pd.DataFrame(rows)


def design_power_check(
    theta_sys: float,
    theta_ind: float,
    sigma_base: float,
    c_scale: Sequence[float] = (1.0, 1.0, 1.0),
    N_grid: Sequence[int] = (15, 25, 40),
    k_grid: Sequence[int] = (2, 3, 4),
    n_reps: int = 100,
    n_boot: int = 300,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Prospective (N subjects x k trials/condition) power & precision planner."""
    rng = np.random.default_rng(seed)
    c_arr = np.asarray(c_scale, dtype=float)
    c_arr = c_arr / np.exp(np.mean(np.log(c_arr)))
    T = len(c_arr)
    alpha_raw = np.linspace(-1.0, 1.0, T)
    alpha = (
        alpha_raw * np.sqrt(theta_sys / np.var(alpha_raw, ddof=1)) if theta_sys > 0 else np.zeros(T)
    )
    theta_true = theta_sys + theta_ind
    rows = []
    for N in N_grid:
        for k in k_grid:
            rej = 0
            ests = []
            for _ in range(n_reps):
                sig_i = sigma_base * np.exp(rng.normal(0.0, 0.4, size=N))
                u = rng.normal(0.0, 0.1, size=N)
                v = (
                    rng.normal(0.0, np.sqrt(theta_ind), size=(N, T))
                    if theta_ind > 0
                    else np.zeros((N, T))
                )
                y = np.concatenate(
                    [
                        u[i] + alpha[t] + v[i, t] + rng.normal(0.0, sig_i[i] * c_arr[t], size=k)
                        for i in range(N)
                        for t in range(T)
                    ]
                )
                si = np.repeat(np.arange(N, dtype=np.int64), T * k)
                ci = np.tile(np.repeat(np.arange(T, dtype=np.int64), k), N)
                _, _, _, _, _, p, _ = cams_rhb_test(
                    y, si, ci, N, T, n_boot, int(rng.integers(1, 2**31 - 1))
                )
                hls = fit_hls_reml(y, si, ci, N, T)
                rej += int(p < 0.05)
                ests.append(hls["theta_tot"])
            rmse = float(np.sqrt(np.mean((np.array(ests) - theta_true) ** 2)))
            rows.append(
                {
                    "N": N,
                    "k": k,
                    "total_trials": N * T * k,
                    "power_CAMS_RHB": rej / n_reps,
                    "rmse_CAMS_HLS": rmse,
                    "rel_rmse_pct": (rmse / max(theta_true, 1e-12)) * 100.0,
                }
            )
    return pd.DataFrame(rows)
