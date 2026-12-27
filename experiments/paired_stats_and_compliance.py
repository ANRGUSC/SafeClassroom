#!/usr/bin/env python3
"""
paired_stats_and_compliance.py — Zero-retraining Phase 1 statistical, risk-envelope,
initial-condition, and multi-window historical evaluation suite for results_final/.

Implements:
  - A2: Two-stage paired bootstrap 95% CIs (matched waves + whole-run resampling,
        10,000 replicates) for all Table 5 method contrasts against locked tolerance
        delta = max(0.02 * DP_any, 2.0) (Decision D1), plus formal Table 9 cell
        classifications (ties & operational exceptions flagged explicitly).
  - A3: Joint weekly compliance P(I_{t+1} <= X and u_t >= Y) and term-level
        violation probability P(any week violates) with complete-trajectory 95%
        bootstrap CIs at both policy-specific z = 90% limits (X*, Y*) and fixed
        administrator tolerances X_cap in {10, 20, 30} x Y_floor in {0, 25, 50}.
  - A4: Initial-condition sweep I_0 in {0, 1, 10, 20, 32} (tagging I_0 = 0 as
        outside training support [1, 32]) across all frozen checkpoints and baselines.
  - D3: Multi-window historical COVID-19 evaluation from aggregated_weekly_risk_levels.csv
        (73 weeks, 2020-03-22..2021-08-08): 4 strictly non-overlapping 15-week windows
        W1..W4 (with W4 == weekly_risk_sample_b.csv) plus all 59 sliding 15-week windows.

Outputs under {results_dir}/paired_stats/:
    - paired_contrasts_synthetic.csv
    - table9_formal_recommendations.csv
    - joint_compliance_policy_limits.csv
    - joint_compliance_fixed_targets.csv
    - initial_condition_sweep.csv
    - historical_4windows_summary.csv
    - historical_59sliding_summary.csv
    - historical_windows_metadata.json

Usage:
    python3 paired_stats_and_compliance.py --results-dir results_final --regime all
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from config import (
    EVAL_SEEDS_DATA,
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    HISTORICAL_DATA_FILE,
    MAX_WEEKS,
    OMEGA_VALUES,
    REAL_DATA_FILE,
    REGIMES,
    RESULTS_DIR,
    SAFETY_Z,
    TOTAL_STUDENTS,
    get_regime_params,
)
from experiments.evaluate import (
    build_upper_bound_solver,
    load_multi_checkpoints,
    make_cc_policy,
    make_myopic_policy,
    optimal_threshold_search,
    rollout,
)
from policies.rolling_horizon_policy import load_historical_4windows, make_rolling_horizon_policy

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
ACTIVE_AGENTS = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
I0_GRID = [0, 1, 10, 20, 32]
FIXED_X_CAPS = [10, 20, 30]
FIXED_Y_FLOORS = [0, 25, 50]


# ============================================================
# 1. TWO-STAGE PAIRED & TRAJECTORY-LEVEL BOOTSTRAP HELPERS
# ============================================================

def paired_bootstrap_diff_ci(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk_size: int = 2000,
) -> Dict[str, float]:
    """
    Two-stage paired percentile bootstrap CI for E[R_A - R_B].

    Parameters
    ----------
    mat_a : ndarray of shape (K_a, W)
        Per-(run, wave) rewards for method A (K_a = 1 for deterministic baselines).
    mat_b : ndarray of shape (K_b, W)
        Per-(run, wave) rewards for method B on the EXACT same ordered W waves.

    In each replicate:
      1) Resample W wave indices with replacement (shared between A and B so
         wave-to-wave difficulty cancels).
      2) For any multi-seed learner (K > 1), resample K whole training runs with
         replacement (preserving within-run correlation across waves).
    """
    mat_a = np.atleast_2d(np.asarray(mat_a, dtype=np.float64))
    mat_b = np.atleast_2d(np.asarray(mat_b, dtype=np.float64))
    K_a, W = mat_a.shape
    K_b, W_b = mat_b.shape
    assert W == W_b, f"Wave count mismatch: {W} vs {W_b}"

    point_diff = float(mat_a.mean() - mat_b.mean())
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)

    pos = 0
    while pos < n_boot:
        c = min(chunk_size, n_boot - pos)
        w_idx = rng.integers(0, W, size=(c, W))  # shared across A and B

        # Method A
        if K_a == 1:
            mean_a = mat_a[0, w_idx].mean(axis=1)
        else:
            # (K_a, c, W) -> mean over W -> (K_a, c)
            rw_a = mat_a[:, w_idx].mean(axis=2)
            r_idx_a = rng.integers(0, K_a, size=(c, K_a))
            mean_a = rw_a[r_idx_a, np.arange(c)[:, None]].mean(axis=1)

        # Method B
        if K_b == 1:
            mean_b = mat_b[0, w_idx].mean(axis=1)
        else:
            rw_b = mat_b[:, w_idx].mean(axis=2)
            r_idx_b = rng.integers(0, K_b, size=(c, K_b))
            mean_b = rw_b[r_idx_b, np.arange(c)[:, None]].mean(axis=1)

        boot_diffs[pos:pos + c] = mean_a - mean_b
        pos += c

    lo = float(np.percentile(boot_diffs, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean_a": float(mat_a.mean()),
        "mean_b": float(mat_b.mean()),
        "mean_diff": point_diff,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "boot_sd": float(np.std(boot_diffs, ddof=1)),
    }


def trajectory_bootstrap_rate_ci(
    mat: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 1,
    chunk_size: int = 2000,
) -> Tuple[float, float, float]:
    """
    Complete-trajectory two-stage bootstrap 95% CI for a per-trajectory rate
    (either weekly compliance rate averaged over the 15 weeks of each trajectory,
    or binary term-level violation indicator per trajectory).

    Resamples complete 15-week trajectories (waves and whole runs) to preserve
    within-term temporal dependence.
    """
    mat = np.atleast_2d(np.asarray(mat, dtype=np.float64))
    K, W = mat.shape
    point = float(mat.mean())
    if W < 2 and K < 2:
        return point, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        c = min(chunk_size, n_boot - pos)
        w_idx = rng.integers(0, W, size=(c, W))
        if K == 1:
            boots[pos:pos + c] = mat[0, w_idx].mean(axis=1)
        else:
            rw = mat[:, w_idx].mean(axis=2)
            r_idx = rng.integers(0, K, size=(c, K))
            boots[pos:pos + c] = rw[r_idx, np.arange(c)[:, None]].mean(axis=1)
        pos += c

    lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi


def classify_table9_l_vs_m(mean_diff: float, ci_lo: float, ci_hi: float, delta: float) -> Tuple[str, str]:
    """
    Table 9 recommendation rule comparing best learned policy L vs best myopic M
    using paired bootstrap CI of (L - M) and delta = max(0.02 * DP_any, 2.0).
    Tests clear first, then likely, then tie, else inconclusive.
    Returns (label, preferred) with label in {clear, likely, tie, inconclusive}
    and preferred in {L, M, inconclusive}.
    """
    if ci_lo > delta:
        return "clear", "L"
    if ci_hi < -delta:
        return "clear", "M"
    if ci_lo > 0.0 and mean_diff > delta:
        return "likely", "L"
    if ci_hi < 0.0 and mean_diff < -delta:
        return "likely", "M"
    if ci_lo >= -delta and ci_hi <= delta:
        return "tie", "M"
    return "inconclusive", "inconclusive"


def classify_against_delta(mean_diff: float, ci_lo: float, ci_hi: float, delta: float) -> str:
    """
    Formal decision classification against predeclared practical tolerance delta:
      - 'A_better_practical'    : ci_lo > delta (robustly exceeds practical threshold)
      - 'A_better_stat_above_d' : ci_lo > 0 and mean_diff > delta and ci_lo <= delta
      - 'practical_tie'         : -delta <= ci_lo and ci_hi <= delta (within +-delta)
      - 'B_better_practical'    : ci_hi < -delta
      - 'B_better_stat_above_d' : ci_hi < 0 and mean_diff < -delta and ci_hi >= -delta
      - 'inconclusive'          : wide CI straddling 0 and exceeding +-delta
    """
    if ci_lo >= -delta and ci_hi <= delta:
        return "practical_tie"
    if ci_lo > delta:
        return "A_better_practical"
    if ci_hi < -delta:
        return "B_better_practical"
    if ci_lo > 0.0 and mean_diff > delta:
        return "A_better_stat_above_d"
    if ci_hi < 0.0 and mean_diff < -delta:
        return "B_better_stat_above_d"
    return "inconclusive"


# ============================================================
# 2. COLLECT FULL TRAJECTORIES ON SYNTHETIC 50 WAVES (FOR A2 & A3)
# ============================================================

def collect_synthetic_trajectories_for_cell(
    regime: str,
    omega: float,
    alpha: float,
    beta: float,
    results_dir: str,
    eval_seeds: List[int],
    gamma: float = GAMMA,
) -> Dict[str, Dict]:
    """
    Collect full per-(run, wave) rewards and 15-week (infected_true, allowed)
    trajectories for all baselines, rolling-horizon controllers, and active learners.

    Returns dict keyed by canonical method name:
      {
        "rewards": (K, W) float64,
        "I_traj":  (K, W, T) int64,
        "U_traj":  (K, W, T) int64,
        "closed":  (K, W) float64 (% weeks closed),
        "churn":   (K, W) float64,
        "switches":(K, W) float64,
      }
    """
    W = len(eval_seeds)
    T = MAX_WEEKS
    out: Dict[str, Dict] = {}

    # Solve discrete & continuous DP per wave
    dp_disc_solvers = {
        s: build_upper_bound_solver(omega, s, "sinusoidal", alpha=alpha, beta=beta, gamma=gamma, use_continuous_actions=False)
        for s in eval_seeds
    }
    dp_cont_solvers = {
        s: build_upper_bound_solver(omega, s, "sinusoidal", alpha=alpha, beta=beta, gamma=gamma, use_continuous_actions=True)
        for s in eval_seeds
    }

    det_specs = [
        ("Myopic (U_3)", make_myopic_policy(omega, alpha=alpha, beta=beta, use_continuous=False), None),
        ("Myopic (U_any)", make_myopic_policy(omega, alpha=alpha, beta=beta, use_continuous=True), None),
        ("Critical Capacity", make_cc_policy(alpha=alpha, beta=beta), None),
        ("Rolling_H3 (U_3)", make_rolling_horizon_policy(3, omega, alpha, beta, gamma=gamma, use_continuous=False), None),
        ("Rolling_H5 (U_3)", make_rolling_horizon_policy(5, omega, alpha, beta, gamma=gamma, use_continuous=False), None),
        ("Rolling_H3 (U_any)", make_rolling_horizon_policy(3, omega, alpha, beta, gamma=gamma, use_continuous=True), None),
        ("Rolling_H5 (U_any)", make_rolling_horizon_policy(5, omega, alpha, beta, gamma=gamma, use_continuous=True), None),
        ("DP (U_3)", None, dp_disc_solvers),
        ("DP (U_any)", None, dp_cont_solvers),
    ]

    for mname, fn, sv_map in det_specs:
        rew = np.zeros((1, W), dtype=np.float64)
        I_t = np.zeros((1, W, T), dtype=np.int64)
        U_t = np.zeros((1, W, T), dtype=np.int64)
        cl = np.zeros((1, W), dtype=np.float64)
        ch = np.zeros((1, W), dtype=np.float64)
        sw = np.zeros((1, W), dtype=np.float64)
        for wi, s in enumerate(eval_seeds):
            m = rollout(
                policy_fn=fn, omega=omega, seed=s, risk_type="sinusoidal",
                upper_bound_solver=sv_map[s] if sv_map is not None else None,
                alpha=alpha, beta=beta,
            )
            rew[0, wi] = m["total_reward"]
            I_t[0, wi, :] = m["infected_true"][:T]
            U_t[0, wi, :] = m["allowed"][:T]
            cl[0, wi] = m["pct_weeks_closed"]
            ch[0, wi] = m["total_churn"]
            sw[0, wi] = m["weekly_switches"]
        out[mname] = {"rewards": rew, "I_traj": I_t, "U_traj": U_t, "closed": cl, "churn": ch, "switches": sw}

    # Learned checkpoints (K = 10)
    for tag in ACTIVE_AGENTS:
        ckpts = load_multi_checkpoints(regime, tag, omega, results_dir=results_dir)
        if not ckpts:
            continue
        K = len(ckpts)
        rew = np.zeros((K, W), dtype=np.float64)
        I_t = np.zeros((K, W, T), dtype=np.int64)
        U_t = np.zeros((K, W, T), dtype=np.int64)
        cl = np.zeros((K, W), dtype=np.float64)
        ch = np.zeros((K, W), dtype=np.float64)
        sw = np.zeros((K, W), dtype=np.float64)
        for ki, ck in enumerate(ckpts):
            pfn = ck["policy_fn"]
            for wi, s in enumerate(eval_seeds):
                m = rollout(policy_fn=pfn, omega=omega, seed=s, risk_type="sinusoidal", alpha=alpha, beta=beta)
                rew[ki, wi] = m["total_reward"]
                I_t[ki, wi, :] = m["infected_true"][:T]
                U_t[ki, wi, :] = m["allowed"][:T]
                cl[ki, wi] = m["pct_weeks_closed"]
                ch[ki, wi] = m["total_churn"]
                sw[ki, wi] = m["weekly_switches"]
        out[tag] = {"rewards": rew, "I_traj": I_t, "U_traj": U_t, "closed": cl, "churn": ch, "switches": sw}

    return out


# ============================================================
# 3. PART A2 & A3: PAIRED CONTRASTS, TABLE 9, AND JOINT COMPLIANCE
# ============================================================

KEY_CONTRASTS = [
    ("ppo_discrete", "Myopic (U_3)"),
    ("ddqn_replay", "Myopic (U_3)"),
    ("ppo_continuous", "Myopic (U_any)"),
    ("ppo_continuous", "Myopic (U_3)"),
    ("ppo_continuous", "ppo_discrete"),
    ("ppo_discrete", "ddqn_replay"),
    ("DP (U_any)", "DP (U_3)"),
    ("Myopic (U_any)", "Myopic (U_3)"),
    ("Rolling_H3 (U_3)", "Myopic (U_3)"),
    ("Rolling_H5 (U_3)", "Myopic (U_3)"),
    ("Rolling_H3 (U_any)", "Myopic (U_any)"),
    ("Rolling_H5 (U_any)", "Myopic (U_any)"),
    ("DP (U_3)", "Rolling_H5 (U_3)"),
    ("DP (U_any)", "Rolling_H5 (U_any)"),
    ("ppo_discrete", "Rolling_H5 (U_3)"),
    ("ppo_continuous", "Rolling_H5 (U_any)"),
    ("ddqn_replay", "Rolling_H5 (U_3)"),
    ("ddqn_replay", "Rolling_H5 (U_any)"),
    ("ppo_discrete", "Rolling_H5 (U_any)"),
    ("ddqn_replay", "Critical Capacity"),
    ("ppo_discrete", "Critical Capacity"),
    ("ppo_continuous", "Critical Capacity"),
]


def run_contrasts_and_compliance(
    regimes: List[str],
    results_dir: str,
    out_dir: str,
    n_boot: int = 10_000,
    delta_frac: float = 0.02,
    delta_floor: float = 2.0,
    do_contrasts: bool = True,
    do_compliance: bool = True,
):
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    contrast_rows: List[Dict] = []
    table9_rows: List[Dict] = []
    comp_policy_rows: List[Dict] = []
    comp_fixed_rows: List[Dict] = []

    for reg in regimes:
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        print(f"\n=== Paired Stats & Joint Compliance: {reg} ===")

        for om in omegas:
            print(f"  omega = {om:.1f} ...")
            cell = collect_synthetic_trajectories_for_cell(
                reg, om, alpha, beta, results_dir, eval_seeds, gamma=GAMMA
            )
            dp_any_mean = float(cell["DP (U_any)"]["rewards"].mean())
            dp_3_mean = float(cell["DP (U_3)"]["rewards"].mean())
            delta = float(max(delta_frac * abs(dp_any_mean), delta_floor))

            # --- Part A2: Paired Bootstrap Contrasts ---
            if do_contrasts:
                c_map = {}
                for idx_c, (ma, mb) in enumerate(KEY_CONTRASTS):
                    if ma not in cell or mb not in cell:
                        continue
                    res = paired_bootstrap_diff_ci(
                        cell[ma]["rewards"], cell[mb]["rewards"],
                        n_boot=n_boot, seed=1000 + idx_c,
                    )
                    cls = classify_against_delta(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
                    c_map[(ma, mb)] = (res, cls)
                    contrast_rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "method_a": ma,
                        "method_b": mb,
                        "contrast": f"{ma} - {mb}",
                        "dp_any_mean": round(dp_any_mean, 4),
                        "delta_tolerance": round(delta, 4),
                        "mean_a": round(res["mean_a"], 4),
                        "mean_b": round(res["mean_b"], 4),
                        "mean_diff": round(res["mean_diff"], 4),
                        "ci95_lo": round(res["ci95_lo"], 4),
                        "ci95_hi": round(res["ci95_hi"], 4),
                        "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
                        "classification": cls,
                    })

                # Formal Table 9 classification for this (regime, omega) cell
                res_ppoc_ppod, cls_ppoc_ppod = c_map.get(("ppo_continuous", "ppo_discrete"), (None, "missing"))
                res_ppod_m3, cls_ppod_m3 = c_map.get(("ppo_discrete", "Myopic (U_3)"), (None, "missing"))
                res_ppoc_ma, cls_ppoc_ma = c_map.get(("ppo_continuous", "Myopic (U_any)"), (None, "missing"))
                res_dp_gap, cls_dp_gap = c_map.get(("DP (U_any)", "DP (U_3)"), (None, "missing"))

                # Identify best deployable policy (excluding clairvoyant DP)
                deployable = [
                    k for k in ("Myopic (U_3)", "Myopic (U_any)", "Critical Capacity",
                                "Rolling_H5 (U_3)", "Rolling_H5 (U_any)",
                                "ddqn_replay", "ppo_discrete", "ppo_continuous")
                    if k in cell
                ]
                best_dep = max(deployable, key=lambda k: float(cell[k]["rewards"].mean()))
                best_dep_r = float(cell[best_dep]["rewards"].mean())

                # Table 9 recommendation rule (Part A.4):
                # L = learned policy with highest mean reward (ddqn_replay, ppo_discrete, ppo_continuous)
                # M = myopic rule with highest mean reward (Myopic (U_3), Myopic (U_any))
                # Use paired bootstrap CI of (L - M) against delta = max(0.02 * DP_any, 2.0):
                #   clear -> likely -> tie -> inconclusive
                rl_present = [a for a in ACTIVE_AGENTS if a in cell]
                best_L = max(rl_present, key=lambda a: float(cell[a]["rewards"].mean()))
                myop_candidates = [m for m in ("Myopic (U_3)", "Myopic (U_any)") if m in cell]
                best_M = max(myop_candidates, key=lambda m: float(cell[m]["rewards"].mean()))

                res_L_M = paired_bootstrap_diff_ci(
                    cell[best_L]["rewards"], cell[best_M]["rewards"],
                    n_boot=n_boot, seed=1900,
                )
                t9_label, t9_pref = classify_table9_l_vs_m(
                    res_L_M["mean_diff"], res_L_M["ci95_lo"], res_L_M["ci95_hi"], delta
                )
                if t9_label in ("clear", "likely"):
                    rec = f"prefer_{t9_pref}_{best_L if t9_pref == 'L' else best_M}"
                elif t9_label == "tie":
                    rec = f"M_sufficient_{best_M}"
                else:
                    rec = "inconclusive"

                # Flag operational exception: e.g., PPO-C closes MORE weeks than PPO-D
                closed_ppoc = float(cell["ppo_continuous"]["closed"].mean()) if "ppo_continuous" in cell else float("nan")
                closed_ppod = float(cell["ppo_discrete"]["closed"].mean()) if "ppo_discrete" in cell else float("nan")
                op_note = ""
                if not np.isnan(closed_ppoc) and not np.isnan(closed_ppod) and closed_ppoc > closed_ppod + 1.0:
                    op_note = f"PPO-C closes more weeks than PPO-D ({closed_ppoc:.1f}% vs {closed_ppod:.1f}%)"

                table9_rows.append({
                    "regime": reg,
                    "omega": float(om),
                    "L": best_L,
                    "M": best_M,
                    "L_mean": round(res_L_M["mean_a"], 4),
                    "M_mean": round(res_L_M["mean_b"], 4),
                    "L_minus_M_mean": round(res_L_M["mean_diff"], 4),
                    "L_minus_M_ci95_lo": round(res_L_M["ci95_lo"], 4),
                    "L_minus_M_ci95_hi": round(res_L_M["ci95_hi"], 4),
                    "L_minus_M_ci95": f"[{res_L_M['ci95_lo']:.2f}, {res_L_M['ci95_hi']:.2f}]",
                    "delta_tolerance": round(delta, 4),
                    "label": t9_label,
                    "preferred": t9_pref,
                    "formal_recommendation": rec,
                    "dp_3_mean": round(dp_3_mean, 2),
                    "dp_any_mean": round(dp_any_mean, 2),
                    "dp_any_minus_dp_3": round(dp_any_mean - dp_3_mean, 2),
                    "best_deployable": best_dep,
                    "best_deployable_reward": round(best_dep_r, 2),
                    "ppoc_minus_ppod_diff": round(res_ppoc_ppod["mean_diff"], 2) if res_ppoc_ppod else float("nan"),
                    "ppoc_minus_ppod_ci95": (
                        f"[{res_ppoc_ppod['ci95_lo']:.2f}, {res_ppoc_ppod['ci95_hi']:.2f}]"
                        if res_ppoc_ppod else ""
                    ),
                    "ppoc_vs_ppod_class": cls_ppoc_ppod,
                    "ppod_minus_myopic3_ci95": (
                        f"[{res_ppod_m3['ci95_lo']:.2f}, {res_ppod_m3['ci95_hi']:.2f}]"
                        if res_ppod_m3 else ""
                    ),
                    "ppoc_minus_myopic_any_ci95": (
                        f"[{res_ppoc_ma['ci95_lo']:.2f}, {res_ppoc_ma['ci95_hi']:.2f}]"
                        if res_ppoc_ma else ""
                    ),
                    "closed_pct_ppod": round(closed_ppod, 2),
                    "closed_pct_ppoc": round(closed_ppoc, 2),
                    "operational_exception": op_note,
                })

            # --- Part A3: Joint Weekly & Term-Level Compliance ---
            if do_compliance:
                for mname, dat in cell.items():
                    if mname.startswith("Rolling_H3"):
                        continue  # keep H5 + all main baselines/learners compact
                    I_t = dat["I_traj"]  # (K, W, T)
                    U_t = dat["U_traj"]  # (K, W, T)

                    # 1) At policy-specific marginal z = 90% limits (X*, Y*)
                    x_star, y_star = optimal_threshold_search(I_t.ravel(), U_t.ravel(), SAFETY_Z)
                    f_90 = float(om * y_star - (1.0 - om) * x_star)

                    wk_I_ok = (I_t <= x_star)
                    wk_U_ok = (U_t >= y_star)
                    wk_joint_ok = wk_I_ok & wk_U_ok
                    term_viol = np.any(~wk_joint_ok, axis=2).astype(np.float64)  # (K, W)
                    traj_joint_rate = wk_joint_ok.mean(axis=2)                   # (K, W)

                    j_pt, j_lo, j_hi = trajectory_bootstrap_rate_ci(traj_joint_rate, n_boot=n_boot, seed=2001)
                    tv_pt, tv_lo, tv_hi = trajectory_bootstrap_rate_ci(term_viol, n_boot=n_boot, seed=2002)

                    comp_policy_rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "agent": mname,
                        "n_checkpoints": int(I_t.shape[0]),
                        "n_eval_waves": int(I_t.shape[1]),
                        "z": int(SAFETY_Z),
                        "X_star": int(x_star),
                        "Y_star": int(y_star),
                        "F_90": round(f_90, 4),
                        "marginal_I_compliance_pct": round(100.0 * float(wk_I_ok.mean()), 2),
                        "marginal_U_compliance_pct": round(100.0 * float(wk_U_ok.mean()), 2),
                        "joint_weekly_compliance_pct": round(100.0 * j_pt, 2),
                        "joint_weekly_ci95_lo_pct": round(100.0 * j_lo, 2),
                        "joint_weekly_ci95_hi_pct": round(100.0 * j_hi, 2),
                        "term_violation_prob_pct": round(100.0 * tv_pt, 2),
                        "term_violation_ci95_lo_pct": round(100.0 * tv_lo, 2),
                        "term_violation_ci95_hi_pct": round(100.0 * tv_hi, 2),
                        "high_infection_flag_X_ge_50": bool(x_star >= 50),
                    })

                    # 2) At predeclared fixed operational school tolerances (X_cap, Y_floor)
                    for x_cap in FIXED_X_CAPS:
                        for y_floor in FIXED_Y_FLOORS:
                            wk_ok = (I_t <= x_cap) & (U_t >= y_floor)
                            t_viol = np.any(~wk_ok, axis=2).astype(np.float64)
                            t_rate = wk_ok.mean(axis=2)
                            jp, jl, jh = trajectory_bootstrap_rate_ci(t_rate, n_boot=min(n_boot, 4000), seed=3001)
                            vp, vl, vh = trajectory_bootstrap_rate_ci(t_viol, n_boot=min(n_boot, 4000), seed=3002)
                            comp_fixed_rows.append({
                                "regime": reg,
                                "omega": float(om),
                                "agent": mname,
                                "X_cap": int(x_cap),
                                "Y_floor": int(y_floor),
                                "joint_weekly_compliance_pct": round(100.0 * jp, 2),
                                "joint_weekly_ci95_lo_pct": round(100.0 * jl, 2),
                                "joint_weekly_ci95_hi_pct": round(100.0 * jh, 2),
                                "term_violation_prob_pct": round(100.0 * vp, 2),
                                "term_violation_ci95_lo_pct": round(100.0 * vl, 2),
                                "term_violation_ci95_hi_pct": round(100.0 * vh, 2),
                                "passes_joint_90": bool(jp >= 0.90),
                                "passes_joint_90_ci_lb": bool(jl >= 0.90),
                            })

    if do_contrasts:
        p1 = os.path.join(out_dir, "paired_contrasts_synthetic.csv")
        p2 = os.path.join(out_dir, "table9_formal_recommendations.csv")
        pd.DataFrame(contrast_rows).to_csv(p1, index=False)
        pd.DataFrame(table9_rows).to_csv(p2, index=False)
        print(f"\nSaved paired contrasts : {p1}")
        print(f"Saved Table 9 rules    : {p2}")

    if do_compliance:
        p3 = os.path.join(out_dir, "joint_compliance_policy_limits.csv")
        p4 = os.path.join(out_dir, "joint_compliance_fixed_targets.csv")
        pd.DataFrame(comp_policy_rows).to_csv(p3, index=False)
        pd.DataFrame(comp_fixed_rows).to_csv(p4, index=False)
        print(f"Saved policy-limit joint compliance : {p3}")
        print(f"Saved fixed-target joint compliance : {p4}")


# ============================================================
# 4. PART A4: INITIAL-CONDITION SWEEP I_0 in {0, 1, 10, 20, 32}
# ============================================================

def run_initial_condition_sweep(
    regimes: List[str],
    results_dir: str,
    out_dir: str,
    i0_values: List[int] = I0_GRID,
):
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    rows: List[Dict] = []

    for reg in regimes:
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        print(f"\n=== Initial-Condition Sweep (I_0 in {i0_values}): {reg} ===")

        for om in omegas:
            print(f"  omega = {om:.1f} ...")
            # Solve DP once per wave; simulate_with_env reuses the solved policy across all I_0!
            dp_d_solvers = {
                s: build_upper_bound_solver(om, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=False)
                for s in eval_seeds
            }
            dp_c_solvers = {
                s: build_upper_bound_solver(om, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=True)
                for s in eval_seeds
            }
            det_policies = [
                ("Myopic (U_3)", make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=False), None),
                ("Myopic (U_any)", make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=True), None),
                ("Critical Capacity", make_cc_policy(alpha=alpha, beta=beta), None),
                ("Rolling_H5 (U_3)", make_rolling_horizon_policy(5, om, alpha, beta, gamma=GAMMA, use_continuous=False), None),
                ("Rolling_H5 (U_any)", make_rolling_horizon_policy(5, om, alpha, beta, gamma=GAMMA, use_continuous=True), None),
                ("DP (U_3)", None, dp_d_solvers),
                ("DP (U_any)", None, dp_c_solvers),
            ]
            learned_ckpts = {
                tag: load_multi_checkpoints(reg, tag, om, results_dir=results_dir)
                for tag in ACTIVE_AGENTS
            }

            for i0 in i0_values:
                in_support = bool(1 <= int(i0) <= 32)
                dp_any_r = None
                myop3_r = None
                cell_means = {}

                for mname, fn, sv_map in det_policies:
                    w_rews = []
                    w_att, w_inf, w_cl = [], [], []
                    for s in eval_seeds:
                        m = rollout(
                            policy_fn=fn, omega=om, seed=s, risk_type="sinusoidal",
                            upper_bound_solver=sv_map[s] if sv_map is not None else None,
                            alpha=alpha, beta=beta, initial_infected=int(i0),
                        )
                        w_rews.append(m["total_reward"])
                        w_att.append(m["mean_attendance"])
                        w_inf.append(m["mean_infected"])
                        w_cl.append(m["pct_weeks_closed"])
                    mu = float(np.mean(w_rews))
                    cell_means[mname] = mu
                    if mname == "DP (U_any)":
                        dp_any_r = mu
                    if mname == "Myopic (U_3)":
                        myop3_r = mu
                    rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "I0": int(i0),
                        "in_training_support": in_support,
                        "agent": mname,
                        "n_checkpoints": 1,
                        "mean_reward": round(mu, 4),
                        "sd_across_seeds": float("nan"),
                        "mean_attendance": round(float(np.mean(w_att)), 4),
                        "mean_infected": round(float(np.mean(w_inf)), 4),
                        "pct_weeks_closed": round(float(np.mean(w_cl)), 2),
                    })

                for tag, ckpts in learned_ckpts.items():
                    if not ckpts:
                        continue
                    c_rews, c_att, c_inf, c_cl = [], [], [], []
                    for ck in ckpts:
                        w_rews, w_att, w_inf, w_cl = [], [], [], []
                        for s in eval_seeds:
                            m = rollout(
                                policy_fn=ck["policy_fn"], omega=om, seed=s, risk_type="sinusoidal",
                                alpha=alpha, beta=beta, initial_infected=int(i0),
                            )
                            w_rews.append(m["total_reward"])
                            w_att.append(m["mean_attendance"])
                            w_inf.append(m["mean_infected"])
                            w_cl.append(m["pct_weeks_closed"])
                        c_rews.append(float(np.mean(w_rews)))
                        c_att.append(float(np.mean(w_att)))
                        c_inf.append(float(np.mean(w_inf)))
                        c_cl.append(float(np.mean(w_cl)))
                    mu = float(np.mean(c_rews))
                    sd = float(np.std(c_rews, ddof=1)) if len(c_rews) > 1 else float("nan")
                    cell_means[tag] = mu
                    rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "I0": int(i0),
                        "in_training_support": in_support,
                        "agent": tag,
                        "n_checkpoints": len(ckpts),
                        "mean_reward": round(mu, 4),
                        "sd_across_seeds": round(sd, 4) if not np.isnan(sd) else float("nan"),
                        "mean_attendance": round(float(np.mean(c_att)), 4),
                        "mean_infected": round(float(np.mean(c_inf)), 4),
                        "pct_weeks_closed": round(float(np.mean(c_cl)), 2),
                    })

                # Backfill pct_of_dp_any & diff_vs_myopic3 & top_learned_agent for this (reg, om, i0)
                rl_present = [a for a in ACTIVE_AGENTS if a in cell_means]
                top_rl = max(rl_present, key=lambda a: cell_means[a]) if rl_present else ""
                for r in rows:
                    if r["regime"] == reg and r["omega"] == float(om) and r["I0"] == int(i0):
                        r["pct_of_dp_any"] = (
                            round(100.0 * r["mean_reward"] / dp_any_r, 2)
                            if (dp_any_r is not None and abs(dp_any_r) > 1e-9) else float("nan")
                        )
                        r["diff_vs_myopic_u3"] = (
                            round(r["mean_reward"] - myop3_r, 4)
                            if myop3_r is not None else float("nan")
                        )
                        r["top_learned_agent"] = top_rl

    out_path = os.path.join(out_dir, "initial_condition_sweep.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved initial-condition sweep : {out_path}")


# ============================================================
# 5. PART D3: MULTI-WINDOW HISTORICAL COVID-19 EVALUATION
# ============================================================

def run_historical_multiwindow_eval(
    regimes: List[str],
    results_dir: str,
    out_dir: str,
    historical_csv: str = HISTORICAL_DATA_FILE,
):
    if not os.path.exists(historical_csv):
        print(f"[WARN] Historical CSV not found ({historical_csv}); skipping multi-window evaluation.")
        return

    df_hist = pd.read_csv(historical_csv)
    dates_all = [str(x) for x in df_hist.iloc[:, 0].tolist()]
    risks_all = [float(x) for x in df_hist.iloc[:, 1].tolist()]
    n_total = len(risks_all)
    windows_4 = load_historical_4windows(historical_csv, MAX_WEEKS)

    # Verify W4 matches REAL_DATA_FILE exactly if present
    w4_matches_sample_b = False
    if os.path.exists(REAL_DATA_FILE):
        df_b = pd.read_csv(REAL_DATA_FILE)
        b_risks = [float(x) for x in df_b.iloc[:, 1].tolist()[:MAX_WEEKS]]
        w4_matches_sample_b = bool(np.allclose(windows_4[-1]["risks"], b_risks, atol=1e-12))

    # Save exact provenance & 15-value tables for Appendix C
    meta_out = {
        "source_csv": historical_csv,
        "total_weeks": int(n_total),
        "date_range": [dates_all[0], dates_all[-1]],
        "n_non_overlapping_windows": len(windows_4),
        "n_sliding_windows": int(n_total - MAX_WEEKS + 1),
        "W4_matches_weekly_risk_sample_b": w4_matches_sample_b,
        "windows": windows_4,
    }
    meta_path = os.path.join(out_dir, "historical_windows_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"\nSaved historical windows metadata : {meta_path} (W4 == sample_b: {w4_matches_sample_b})")

    eval_seed_d = int(EVAL_SEEDS_DATA[0])
    w4_rows: List[Dict] = []
    slide_rows: List[Dict] = []

    for reg in regimes:
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        print(f"\n=== Historical Multi-Window Eval (4 non-overlapping + {n_total - MAX_WEEKS + 1} sliding): {reg} ===")

        for om in omegas:
            print(f"  omega = {om:.1f} ...")
            learned_ckpts = {
                tag: load_multi_checkpoints(reg, tag, om, results_dir=results_dir)
                for tag in ACTIVE_AGENTS
            }
            myop3_fn = make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=False)
            myopa_fn = make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=True)
            cc_fn = make_cc_policy(alpha=alpha, beta=beta)
            rh5_3_fn = make_rolling_horizon_policy(5, om, alpha, beta, gamma=GAMMA, use_continuous=False)
            rh5_a_fn = make_rolling_horizon_policy(5, om, alpha, beta, gamma=GAMMA, use_continuous=True)

            # --- 1) Four strictly non-overlapping 15-week windows W1..W4 ---
            for win in windows_4:
                wid = win["window_id"]
                r_seq = win["risks"]
                dp3_sv = build_upper_bound_solver(
                    om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=GAMMA,
                    use_continuous_actions=False, risk_sequence=r_seq,
                )
                dpa_sv = build_upper_bound_solver(
                    om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=GAMMA,
                    use_continuous_actions=True, risk_sequence=r_seq,
                )
                det_list = [
                    ("Myopic (U_3)", myop3_fn, None),
                    ("Myopic (U_any)", myopa_fn, None),
                    ("Critical Capacity", cc_fn, None),
                    ("Rolling_H5 (U_3)", rh5_3_fn, None),
                    ("Rolling_H5 (U_any)", rh5_a_fn, None),
                    ("DP (U_3)", None, dp3_sv),
                    ("DP (U_any)", None, dpa_sv),
                ]
                dp3_r, dpa_r = float("nan"), float("nan")
                win_start_idx = len(w4_rows)

                for mname, fn, sv in det_list:
                    m = rollout(fn, om, eval_seed_d, "data", upper_bound_solver=sv,
                                alpha=alpha, beta=beta, risk_sequence=r_seq)
                    if mname == "DP (U_3)":
                        dp3_r = m["total_reward"]
                    elif mname == "DP (U_any)":
                        dpa_r = m["total_reward"]
                    x_s, y_s = optimal_threshold_search(m["infected_true"], m["allowed"], SAFETY_Z)
                    w4_rows.append({
                        "regime": reg, "omega": float(om), "window_id": wid,
                        "start_date": win["start_date"], "end_date": win["end_date"],
                        "risk_min": round(min(r_seq), 4), "risk_max": round(max(r_seq), 4),
                        "agent": mname, "n_checkpoints": 1,
                        "mean_reward": round(m["total_reward"], 4),
                        "sd_across_seeds": float("nan"),
                        "min_across_seeds": round(m["total_reward"], 4),
                        "max_across_seeds": round(m["total_reward"], 4),
                        "mean_attendance": round(m["mean_attendance"], 4),
                        "mean_infected": round(m["mean_infected"], 4),
                        "peak_infected": int(m["peak_infected"]),
                        "pct_weeks_closed": round(m["pct_weeks_closed"], 2),
                        "total_churn": round(m["total_churn"], 2),
                        "X_star": int(x_s), "Y_star": int(y_s),
                        "F_90": round(om * y_s - (1.0 - om) * x_s, 4),
                    })

                for tag, ckpts in learned_ckpts.items():
                    if not ckpts:
                        continue
                    rews, atts, infs, pks, cls_, chs = [], [], [], [], [], []
                    I_p, U_p = [], []
                    for ck in ckpts:
                        m = rollout(ck["policy_fn"], om, eval_seed_d, "data",
                                    alpha=alpha, beta=beta, risk_sequence=r_seq)
                        rews.append(m["total_reward"])
                        atts.append(m["mean_attendance"])
                        infs.append(m["mean_infected"])
                        pks.append(m["peak_infected"])
                        cls_.append(m["pct_weeks_closed"])
                        chs.append(m["total_churn"])
                        I_p.extend(m["infected_true"])
                        U_p.extend(m["allowed"])
                    x_s, y_s = optimal_threshold_search(I_p, U_p, SAFETY_Z)
                    w4_rows.append({
                        "regime": reg, "omega": float(om), "window_id": wid,
                        "start_date": win["start_date"], "end_date": win["end_date"],
                        "risk_min": round(min(r_seq), 4), "risk_max": round(max(r_seq), 4),
                        "agent": tag, "n_checkpoints": len(ckpts),
                        "mean_reward": round(float(np.mean(rews)), 4),
                        "sd_across_seeds": round(float(np.std(rews, ddof=1)), 4) if len(rews) > 1 else float("nan"),
                        "min_across_seeds": round(float(np.min(rews)), 4),
                        "max_across_seeds": round(float(np.max(rews)), 4),
                        "mean_attendance": round(float(np.mean(atts)), 4),
                        "mean_infected": round(float(np.mean(infs)), 4),
                        "peak_infected": round(float(np.mean(pks)), 2),
                        "pct_weeks_closed": round(float(np.mean(cls_)), 2),
                        "total_churn": round(float(np.mean(chs)), 2),
                        "X_star": int(x_s), "Y_star": int(y_s),
                        "F_90": round(om * y_s - (1.0 - om) * x_s, 4),
                    })

                for r in w4_rows[win_start_idx:]:
                    r["pct_of_dp_3"] = round(100.0 * r["mean_reward"] / dp3_r, 2) if abs(dp3_r) > 1e-9 else float("nan")
                    r["pct_of_dp_any"] = round(100.0 * r["mean_reward"] / dpa_r, 2) if abs(dpa_r) > 1e-9 else float("nan")

            # --- 2) All 59 overlapping sliding 15-week windows ---
            n_slide = n_total - MAX_WEEKS + 1
            slide_by_agent: Dict[str, List[float]] = {
                k: [] for k in ("Myopic (U_3)", "Myopic (U_any)", "Critical Capacity",
                                "DP (U_3)", "DP (U_any)", *ACTIVE_AGENTS)
            }
            for s_idx in range(n_slide):
                r_seq = risks_all[s_idx:s_idx + MAX_WEEKS]
                dp3_sv = build_upper_bound_solver(
                    om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=GAMMA,
                    use_continuous_actions=False, risk_sequence=r_seq,
                )
                dpa_sv = build_upper_bound_solver(
                    om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=GAMMA,
                    use_continuous_actions=True, risk_sequence=r_seq,
                )
                for mname, fn, sv in [
                    ("Myopic (U_3)", myop3_fn, None),
                    ("Myopic (U_any)", myopa_fn, None),
                    ("Critical Capacity", cc_fn, None),
                    ("DP (U_3)", None, dp3_sv),
                    ("DP (U_any)", None, dpa_sv),
                ]:
                    m = rollout(fn, om, eval_seed_d, "data", upper_bound_solver=sv,
                                alpha=alpha, beta=beta, risk_sequence=r_seq)
                    slide_by_agent[mname].append(m["total_reward"])

                for tag, ckpts in learned_ckpts.items():
                    if not ckpts:
                        continue
                    seed_rews = [
                        rollout(ck["policy_fn"], om, eval_seed_d, "data",
                                alpha=alpha, beta=beta, risk_sequence=r_seq)["total_reward"]
                        for ck in ckpts
                    ]
                    slide_by_agent[tag].append(float(np.mean(seed_rews)))

            dpa_arr = np.asarray(slide_by_agent["DP (U_any)"], dtype=np.float64)
            dp3_arr = np.asarray(slide_by_agent["DP (U_3)"], dtype=np.float64)
            myop3_arr = np.asarray(slide_by_agent["Myopic (U_3)"], dtype=np.float64)
            for ag_name, vals in slide_by_agent.items():
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=np.float64)
                slide_rows.append({
                    "regime": reg,
                    "omega": float(om),
                    "agent": ag_name,
                    "n_sliding_windows": int(len(arr)),
                    "mean_reward": round(float(arr.mean()), 4),
                    "sd_across_windows": round(float(arr.std(ddof=1)), 4),
                    "median_reward": round(float(np.median(arr)), 4),
                    "q25_reward": round(float(np.percentile(arr, 25)), 4),
                    "q75_reward": round(float(np.percentile(arr, 75)), 4),
                    "min_reward": round(float(arr.min()), 4),
                    "max_reward": round(float(arr.max()), 4),
                    "mean_pct_of_dp_3": round(100.0 * float(arr.mean()) / float(dp3_arr.mean()), 2) if abs(dp3_arr.mean()) > 1e-9 else float("nan"),
                    "mean_pct_of_dp_any": round(100.0 * float(arr.mean()) / float(dpa_arr.mean()), 2) if abs(dpa_arr.mean()) > 1e-9 else float("nan"),
                    "frac_windows_beating_myopic_u3": round(float(np.mean(arr > myop3_arr + 1e-9)), 4),
                })

    p_w4 = os.path.join(out_dir, "historical_4windows_summary.csv")
    p_sl = os.path.join(out_dir, "historical_59sliding_summary.csv")
    pd.DataFrame(w4_rows).to_csv(p_w4, index=False)
    pd.DataFrame(slide_rows).to_csv(p_sl, index=False)
    print(f"Saved 4-window historical summary  : {p_w4}")
    print(f"Saved 59-sliding historical summary: {p_sl}")


# ============================================================
# 6. MAIN CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Zero-retraining Phase 1 paired bootstrap, joint compliance, I_0 sweep, and multi-window historical suite."
    )
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--regime", choices=REGIME_ORDER + ["all"], default="all")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--delta-frac", type=float, default=0.02,
                        help="Predeclared practical tolerance fraction of DP_any (Decision D1).")
    parser.add_argument("--delta-floor", type=float, default=2.0,
                        help="Minimum practical tolerance in reward points (Decision D1).")
    parser.add_argument("--historical-csv", type=str, default=HISTORICAL_DATA_FILE)
    parser.add_argument("--parts", type=str, default="all",
                        help="Comma-separated subset of {contrasts,compliance,i0,historical} or 'all'.")
    args = parser.parse_args()

    regimes = REGIME_ORDER if args.regime == "all" else [args.regime]
    out_dir = os.path.join(args.results_dir, "paired_stats")
    os.makedirs(out_dir, exist_ok=True)

    parts = (
        {"contrasts", "compliance", "i0", "historical"}
        if args.parts.strip().lower() == "all"
        else {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    )

    if "contrasts" in parts or "compliance" in parts:
        run_contrasts_and_compliance(
            regimes=regimes,
            results_dir=args.results_dir,
            out_dir=out_dir,
            n_boot=args.n_boot,
            delta_frac=args.delta_frac,
            delta_floor=args.delta_floor,
            do_contrasts=("contrasts" in parts),
            do_compliance=("compliance" in parts),
        )
    if "i0" in parts:
        run_initial_condition_sweep(
            regimes=regimes,
            results_dir=args.results_dir,
            out_dir=out_dir,
        )
    if "historical" in parts:
        run_historical_multiwindow_eval(
            regimes=regimes,
            results_dir=args.results_dir,
            out_dir=out_dir,
            historical_csv=args.historical_csv,
        )

    print("\nPaired stats & compliance suite complete.")


if __name__ == "__main__":
    main()
