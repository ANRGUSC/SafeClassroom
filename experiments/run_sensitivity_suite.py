#!/usr/bin/env python3
"""
run_sensitivity_suite.py — Resume-safe parallel runner & evaluator for Phase 2
(Controlled Representation & State-Information Ablations: B1, B2, B3).

Keeps results_final/ strictly untouched; writes all new checkpoints and summaries
under results_final_sensitivity/. Never tunes or trains on historical CSV data.

Experiments:
  - b1: Matched 101-action Categorical PPO (ppo_cat101, ln|A|-scaled entropy
        0.01 * ln(3)/ln(101) = 0.0023805, 10-seed Option 1 tuning + K=10 full
        4,000-ep training across all 15 cells) PLUS common-hyperparameter check
        (lr = 0.003; raw vs ln|A|-normalized entropy across ppo_discrete,
        ppo_cat101, and ppo_continuous on 8 representative cells).
  - b2: Time-remaining state augmentation obs_mode="time" ([I/N, c_t, (T-t)/T])
        on 8 representative cells (K=10, 4,000 eps, --no-early-stop) + week-by-week
        delta report highlighting Weeks 14-15.
  - b3: Lagged-risk state augmentation obs_mode="lagged" ([I/N, c_t, c_{t-1}])
        on 8 representative cells (K=10, 4,000 eps, --no-early-stop).
  - eval-phase2: Evaluates all B1, B2, B3 checkpoints on the exact 50 synthetic
        test waves (+ W1..W4 historical windows for B1) with two-stage paired
        bootstrap 95% CIs.

Usage:
    python3 run_sensitivity_suite.py --stage phase2 --workers 8
    python3 run_sensitivity_suite.py --stage b1 --workers 8
    python3 run_sensitivity_suite.py --stage b2 --workers 8
    python3 run_sensitivity_suite.py --stage b3 --workers 8
    python3 run_sensitivity_suite.py --stage eval-phase2
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Enforce single-threaded BLAS/OpenMP per worker before importing numpy/torch
for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import pandas as pd

from config import (
    EVAL_SEEDS_DATA,
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    HISTORICAL_DATA_FILE,
    MAX_EPISODES,
    MAX_WEEKS,
    OMEGA_VALUES,
    REGIMES,
    SAFETY_Z,
    TOTAL_STUDENTS,
    VAL_REFS_FILE,
    VAL_SEEDS,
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
from policies.optimal_dp_policy import compute_validation_references
from experiments.paired_stats_and_compliance import (
    classify_against_delta,
    paired_bootstrap_diff_ci,
    trajectory_bootstrap_rate_ci,
)
from policies.rolling_horizon_policy import load_historical_4windows, make_rolling_horizon_policy

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]

# 8 representative cells covering every regime pattern for B1b, B2, B3
REP_CELLS: List[Tuple[str, List[float]]] = [
    ("baseline", [0.2, 0.4, 0.6]),
    ("indoor_amplifying", [0.2, 0.4, 0.6]),
    ("severe", [0.2, 0.6]),
]

# 8 representative cells for Phase 3 (C1 2x2 structural sensitivity)
C1_CELLS: List[Tuple[str, List[float]]] = [
    ("baseline", [0.1, 0.3, 0.5]),
    ("indoor_amplifying", [0.2, 0.4, 0.6]),
    ("severe", [0.2, 0.6]),
]

# 2x2 factorial primary arms (Decision D2: primary carryover rho_home = 0.30)
STRUCTURAL_ARMS_PRIMARY = [
    ("reset_quadratic", "reset", 0.0, "quadratic"),
    ("carryover_quadratic", "carryover", 0.30, "quadratic"),
    ("reset_linear", "reset", 0.0, "linear"),
    ("carryover_linear", "carryover", 0.30, "linear"),
]

# Extra frozen-policy sensitivity arms at rho_home in {0.25, 0.50} (Decision D2)
STRUCTURAL_ARMS_FROZEN_EXTRA = [
    ("carryover25_quadratic", "carryover", 0.25, "quadratic"),
    ("carryover50_quadratic", "carryover", 0.50, "quadratic"),
    ("carryover50_linear", "carryover", 0.50, "linear"),
]

# Entropy coefficient scaled by ln(3) / ln(101) so max entropy bonus matches U_3
ENT_COEF_U3 = 0.01
ENT_COEF_CAT101_SCALED = round(ENT_COEF_U3 * (math.log(3.0) / math.log(101.0)), 7)  # 0.0023805
ENT_COEF_PPOC_DEFAULT = 0.002
COMMON_LR = 0.003

# Frozen tuned LRs from results_final/ (and B1a for ppo_cat101)
DEFAULT_DDQN_LR = 0.001
DEFAULT_PPOD_LR = 0.003
DEFAULT_PPOC_LR = 0.01
DEFAULT_CAT101_LR = 0.003


def _run_cmd(cmd: List[str], label: str):
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = "1"
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, env=env, check=True)
    print(f"<<< [{label}] finished in {time.time() - t0:.1f}s", flush=True)


# ============================================================
# 1. STAGE B1: ppo_cat101 + COMMON-HYPERPARAMETER CHECK
# ============================================================

def run_stage_b1(args):
    py = sys.executable
    b1_dir = os.path.join(args.out_dir, "b1_representation")
    os.makedirs(b1_dir, exist_ok=True)

    # --- B1a: Option 1 tuning (10 tune seeds, 4,000 eps) for ppo_cat101 ---
    tune_cmd = [
        py, "agents/ppo_agent.py",
        "--stage", "tune",
        "--num-action-levels", "101",
        "--entropy-coef", str(ENT_COEF_CAT101_SCALED),
        "--agent-tag", "ppo_cat101",
        "--num-tune-seeds", str(args.num_tune_seeds),
        "--max-episodes", str(args.max_episodes),
        "--workers", str(args.workers),
        "--results-dir", b1_dir,
        "--no-plots",
    ]
    _run_cmd(tune_cmd, "B1a Tune ppo_cat101 (ln-scaled entropy)")

    # --- B1a: Full training across all 4 regimes (all 15 cells, K=10, 4,000 eps) ---
    for reg in REGIME_ORDER:
        train_cmd = [
            py, "agents/ppo_agent.py",
            "--stage", "train",
            "--regime", reg,
            "--num-action-levels", "101",
            "--entropy-coef", str(ENT_COEF_CAT101_SCALED),
            "--agent-tag", "ppo_cat101",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", b1_dir,
            "--no-plots",
        ]
        _run_cmd(train_cmd, f"B1a Train ppo_cat101 ({reg})")

    # --- B1b: Common-hyperparameter check (shared lr = 0.003) on 8 representative cells ---
    for reg, omegas in REP_CELLS:
        om_str = ",".join(str(w) for w in omegas)

        # 1) ppo_cat101 with RAW matched entropy (0.01) and shared lr = 0.003
        _run_cmd([
            py, "agents/ppo_agent.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--num-action-levels", "101",
            "--lr", str(COMMON_LR),
            "--entropy-coef", str(ENT_COEF_U3),
            "--agent-tag", "ppo_cat101_matched_raw",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", b1_dir,
            "--no-plots",
        ], f"B1b Train ppo_cat101_matched_raw ({reg})")

        # 2) ppo_cat101 with ln-normalized entropy (0.0023805) and shared lr = 0.003
        _run_cmd([
            py, "agents/ppo_agent.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--num-action-levels", "101",
            "--lr", str(COMMON_LR),
            "--entropy-coef", str(ENT_COEF_CAT101_SCALED),
            "--agent-tag", "ppo_cat101_matched_scaled",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", b1_dir,
            "--no-plots",
        ], f"B1b Train ppo_cat101_matched_scaled ({reg})")

        # 3) ppo_continuous with shared lr = 0.003 and its default entropy (0.002)
        _run_cmd([
            py, "agents/ppo_continuous_new.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--lr", str(COMMON_LR),
            "--entropy-coef", str(ENT_COEF_PPOC_DEFAULT),
            "--agent-tag", "ppo_continuous_matched_lr",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", b1_dir,
            "--no-plots",
        ], f"B1b Train ppo_continuous_matched_lr ({reg})")

        # 4) ppo_continuous with shared lr = 0.003 AND raw matched entropy (0.01)
        _run_cmd([
            py, "agents/ppo_continuous_new.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--lr", str(COMMON_LR),
            "--entropy-coef", str(ENT_COEF_U3),
            "--agent-tag", "ppo_continuous_matched_both",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", b1_dir,
            "--no-plots",
        ], f"B1b Train ppo_continuous_matched_both ({reg})")


# ============================================================
# 2. STAGES B2 & B3: TIME-REMAINING & LAGGED-RISK ABLATIONS
# ============================================================

def run_stage_obs_ablation(args, obs_mode: str):
    py = sys.executable
    sub_name = "b2_obs_time" if obs_mode == "time" else "b3_obs_lagged"
    obs_dir = os.path.join(args.out_dir, sub_name)
    os.makedirs(obs_dir, exist_ok=True)

    for reg, omegas in REP_CELLS:
        om_str = ",".join(str(w) for w in omegas)

        _run_cmd([
            py, "agents/ppo_agent.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--obs-mode", obs_mode,
            "--lr", str(DEFAULT_PPOD_LR),
            "--agent-tag", f"ppo_discrete_{obs_mode}",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", obs_dir,
            "--no-plots",
        ], f"{sub_name} Train ppo_discrete_{obs_mode} ({reg})")

        _run_cmd([
            py, "agents/ppo_continuous_new.py",
            "--stage", "train",
            "--regime", reg,
            "--omega", om_str,
            "--obs-mode", obs_mode,
            "--lr", str(DEFAULT_PPOC_LR),
            "--agent-tag", f"ppo_continuous_{obs_mode}",
            "--num-runs", str(args.num_runs),
            "--max-episodes", str(args.max_episodes),
            "--no-early-stop",
            "--workers", str(args.workers),
            "--results-dir", obs_dir,
            "--no-plots",
        ], f"{sub_name} Train ppo_continuous_{obs_mode} ({reg})")


# ============================================================
# 3. EVALUATION & PAIRED BOOTSTRAP REPORTS FOR PHASE 2
# ============================================================

def _eval_checkpoints_synth(
    ckpts: List[Dict],
    omega: float,
    alpha: float,
    beta: float,
    eval_seeds: List[int],
    obs_mode: str = "current",
) -> Dict[str, np.ndarray]:
    """Roll out K checkpoints on W synthetic waves, returning reward & per-week arrays."""
    K = len(ckpts)
    W = len(eval_seeds)
    T = MAX_WEEKS
    rew = np.zeros((K, W), dtype=np.float64)
    wk_u = np.zeros((K, W, T), dtype=np.float64)
    wk_i = np.zeros((K, W, T), dtype=np.float64)
    wk_r = np.zeros((K, W, T), dtype=np.float64)
    closed = np.zeros((K, W), dtype=np.float64)
    churn = np.zeros((K, W), dtype=np.float64)
    switches = np.zeros((K, W), dtype=np.float64)

    for ki, ck in enumerate(ckpts):
        pfn = ck["policy_fn"]
        for wi, s in enumerate(eval_seeds):
            m = rollout(
                policy_fn=pfn, omega=omega, seed=s, risk_type="sinusoidal",
                alpha=alpha, beta=beta, obs_mode=obs_mode,
            )
            rew[ki, wi] = m["total_reward"]
            wk_u[ki, wi, :] = m["allowed"][:T]
            wk_i[ki, wi, :] = m["infected_true"][:T]
            wk_r[ki, wi, :] = m["rewards"][:T]
            closed[ki, wi] = m["pct_weeks_closed"]
            churn[ki, wi] = m["total_churn"]
            switches[ki, wi] = m["weekly_switches"]

    return {
        "rewards": rew,
        "wk_u": wk_u,
        "wk_i": wk_i,
        "wk_r": wk_r,
        "closed": closed,
        "churn": churn,
        "switches": switches,
    }


def evaluate_phase2(args):
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    b1_dir = os.path.join(args.out_dir, "b1_representation")
    b2_dir = os.path.join(args.out_dir, "b2_obs_time")
    b3_dir = os.path.join(args.out_dir, "b3_obs_lagged")
    obs_eval_dir = os.path.join(args.out_dir, "b2_b3_obs_ablation")
    os.makedirs(b1_dir, exist_ok=True)
    os.makedirs(obs_eval_dir, exist_ok=True)

    hist_windows = load_historical_4windows(HISTORICAL_DATA_FILE, MAX_WEEKS)
    eval_seed_d = int(EVAL_SEEDS_DATA[0])

    rep_cell_set = {(reg, om) for reg, omegas in REP_CELLS for om in omegas}

    b1_all15_rows: List[Dict] = []
    b1_decomp_rows: List[Dict] = []
    obs_summary_rows: List[Dict] = []
    obs_by_week_rows: List[Dict] = []

    print("\n=== Evaluating Phase 2 (B1 Representation + B2/B3 Observation Ablations) ===")

    for reg in REGIME_ORDER:
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)

        for om in omegas:
            print(f"  Evaluating {reg} omega={om:.1f} ...", flush=True)

            # Reference DP & Myopic on the 50 synthetic waves
            W = len(eval_seeds)
            dp3_rew = np.zeros((1, W), dtype=np.float64)
            dpa_rew = np.zeros((1, W), dtype=np.float64)
            m3_rew = np.zeros((1, W), dtype=np.float64)
            ma_rew = np.zeros((1, W), dtype=np.float64)

            m3_fn = make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=False)
            ma_fn = make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=True)
            for wi, s in enumerate(eval_seeds):
                sv3 = build_upper_bound_solver(om, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=False)
                sva = build_upper_bound_solver(om, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=True)
                dp3_rew[0, wi] = rollout(None, om, s, "sinusoidal", upper_bound_solver=sv3, alpha=alpha, beta=beta)["total_reward"]
                dpa_rew[0, wi] = rollout(None, om, s, "sinusoidal", upper_bound_solver=sva, alpha=alpha, beta=beta)["total_reward"]
                m3_rew[0, wi] = rollout(m3_fn, om, s, "sinusoidal", alpha=alpha, beta=beta)["total_reward"]
                ma_rew[0, wi] = rollout(ma_fn, om, s, "sinusoidal", alpha=alpha, beta=beta)["total_reward"]

            dp3_mean = float(dp3_rew.mean())
            dpa_mean = float(dpa_rew.mean())
            delta = float(max(0.02 * abs(dpa_mean), 2.0))

            # Load stationary baselines from results_final/
            ck_ppod = load_multi_checkpoints(reg, "ppo_discrete", om, results_dir=args.baseline_dir)
            ck_ppoc = load_multi_checkpoints(reg, "ppo_continuous", om, results_dir=args.baseline_dir)
            ck_cat101 = load_multi_checkpoints(reg, "ppo_cat101", om, results_dir=b1_dir)

            ev_cache: Dict[str, Dict[str, np.ndarray]] = {}
            if ck_ppod:
                ev_cache["ppo_discrete"] = _eval_checkpoints_synth(ck_ppod, om, alpha, beta, eval_seeds, obs_mode="current")
            if ck_ppoc:
                ev_cache["ppo_continuous"] = _eval_checkpoints_synth(ck_ppoc, om, alpha, beta, eval_seeds, obs_mode="current")
            if ck_cat101:
                ev_cache["ppo_cat101"] = _eval_checkpoints_synth(ck_cat101, om, alpha, beta, eval_seeds, obs_mode="current")

            # --- B1a summary across all 15 cells (synthetic + 4 historical windows) ---
            for tag_name in ("ppo_discrete", "ppo_cat101", "ppo_continuous"):
                if tag_name not in ev_cache:
                    continue
                ev = ev_cache[tag_name]
                ckpt_means = ev["rewards"].mean(axis=1)
                mean_r = float(ckpt_means.mean())
                sd_r = float(ckpt_means.std(ddof=1)) if len(ckpt_means) > 1 else float("nan")

                # Historical 4-window mean if available
                hist_means = []
                src_ckpts = {"ppo_discrete": ck_ppod, "ppo_cat101": ck_cat101, "ppo_continuous": ck_ppoc}[tag_name]
                for win in hist_windows:
                    w_rews = [
                        rollout(ck["policy_fn"], om, eval_seed_d, "data",
                                alpha=alpha, beta=beta, risk_sequence=win["risks"])["total_reward"]
                        for ck in src_ckpts
                    ]
                    hist_means.append(float(np.mean(w_rews)))
                hist_4w_mean = float(np.mean(hist_means)) if hist_means else float("nan")
                hist_w4_mean = hist_means[-1] if hist_means else float("nan")

                b1_all15_rows.append({
                    "regime": reg,
                    "omega": float(om),
                    "agent": tag_name,
                    "n_checkpoints": int(len(ckpt_means)),
                    "synth_mean_reward": round(mean_r, 4),
                    "synth_sd_across_seeds": round(sd_r, 4) if not np.isnan(sd_r) else float("nan"),
                    "pct_of_dp_3": round(100.0 * mean_r / dp3_mean, 2) if abs(dp3_mean) > 1e-9 else float("nan"),
                    "pct_of_dp_any": round(100.0 * mean_r / dpa_mean, 2) if abs(dpa_mean) > 1e-9 else float("nan"),
                    "mean_pct_closed": round(float(ev["closed"].mean()), 2),
                    "mean_total_churn": round(float(ev["churn"].mean()), 2),
                    "mean_switches": round(float(ev["switches"].mean()), 2),
                    "hist_W1_W4_mean": round(hist_4w_mean, 4) if not np.isnan(hist_4w_mean) else float("nan"),
                    "hist_W4_mean": round(hist_w4_mean, 4) if not np.isnan(hist_w4_mean) else float("nan"),
                    "dp_3_mean": round(dp3_mean, 4),
                    "dp_any_mean": round(dpa_mean, 4),
                    "myopic_3_mean": round(float(m3_rew.mean()), 4),
                    "myopic_any_mean": round(float(ma_rew.mean()), 4),
                })

            # --- B1b matched-hyperparam & B2/B3 observation ablations (8 rep cells) ---
            if (reg, om) not in rep_cell_set:
                continue

            # Load B1b matched checkpoints
            b1b_tags = [
                "ppo_cat101_matched_raw",
                "ppo_cat101_matched_scaled",
                "ppo_continuous_matched_lr",
                "ppo_continuous_matched_both",
            ]
            for bt in b1b_tags:
                ck = load_multi_checkpoints(reg, bt, om, results_dir=b1_dir)
                if ck:
                    ev_cache[bt] = _eval_checkpoints_synth(ck, om, alpha, beta, eval_seeds, obs_mode="current")

            b1_contrasts = [
                ("resolution_matched_scaled", "ppo_cat101_matched_scaled", "ppo_discrete"),
                ("resolution_matched_raw", "ppo_cat101_matched_raw", "ppo_discrete"),
                ("resolution_tuned", "ppo_cat101", "ppo_discrete"),
                ("param_matched_lr_scaled", "ppo_cat101_matched_scaled", "ppo_continuous_matched_lr"),
                ("param_matched_both_raw", "ppo_cat101_matched_raw", "ppo_continuous_matched_both"),
                ("param_tuned", "ppo_cat101", "ppo_continuous"),
                ("entropy_cat101_raw_vs_scaled", "ppo_cat101_matched_raw", "ppo_cat101_matched_scaled"),
                ("entropy_ppoc_0.01_vs_0.002", "ppo_continuous_matched_both", "ppo_continuous_matched_lr"),
                ("lr_ppoc_0.01_vs_0.003", "ppo_continuous", "ppo_continuous_matched_lr"),
            ]
            for cid, (cname, ma, mb) in enumerate(b1_contrasts):
                if ma not in ev_cache or mb not in ev_cache:
                    continue
                res = paired_bootstrap_diff_ci(
                    ev_cache[ma]["rewards"], ev_cache[mb]["rewards"],
                    n_boot=args.n_boot, seed=4000 + cid,
                )
                cls = classify_against_delta(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
                b1_decomp_rows.append({
                    "regime": reg,
                    "omega": float(om),
                    "factor": cname,
                    "method_a": ma,
                    "method_b": mb,
                    "delta_tolerance": round(delta, 4),
                    "mean_a": round(res["mean_a"], 4),
                    "mean_b": round(res["mean_b"], 4),
                    "mean_diff": round(res["mean_diff"], 4),
                    "ci95_lo": round(res["ci95_lo"], 4),
                    "ci95_hi": round(res["ci95_hi"], 4),
                    "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
                    "classification": cls,
                })

            # --- B2 (time) & B3 (lagged) evaluation ---
            for obs_mode, obs_root in [("time", b2_dir), ("lagged", b3_dir)]:
                for base_ag, dp_ref in [("ppo_discrete", dp3_mean), ("ppo_continuous", dpa_mean)]:
                    aug_tag = f"{base_ag}_{obs_mode}"
                    ck_aug = load_multi_checkpoints(reg, aug_tag, om, results_dir=obs_root)
                    if not ck_aug or base_ag not in ev_cache:
                        continue
                    ev_aug = _eval_checkpoints_synth(ck_aug, om, alpha, beta, eval_seeds, obs_mode=obs_mode)
                    ev_cur = ev_cache[base_ag]

                    res = paired_bootstrap_diff_ci(
                        ev_aug["rewards"], ev_cur["rewards"],
                        n_boot=args.n_boot, seed=5000,
                    )
                    cls = classify_against_delta(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
                    gap_to_dp = dp_ref - res["mean_b"]
                    frac_dp_closed = (res["mean_diff"] / gap_to_dp) if abs(gap_to_dp) > 1e-9 else float("nan")

                    # Last-2-weeks (Weeks 14-15) admission & reward shift
                    w14_15_du = float(ev_aug["wk_u"][:, :, 13:].mean() - ev_cur["wk_u"][:, :, 13:].mean())
                    w14_15_dr = float(ev_aug["wk_r"][:, :, 13:].sum(axis=2).mean() - ev_cur["wk_r"][:, :, 13:].sum(axis=2).mean())

                    obs_summary_rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "base_agent": base_ag,
                        "obs_mode": obs_mode,
                        "n_checkpoints": int(ev_aug["rewards"].shape[0]),
                        "current_mean_reward": round(res["mean_b"], 4),
                        "augmented_mean_reward": round(res["mean_a"], 4),
                        "mean_diff": round(res["mean_diff"], 4),
                        "ci95_lo": round(res["ci95_lo"], 4),
                        "ci95_hi": round(res["ci95_hi"], 4),
                        "delta_tolerance": round(delta, 4),
                        "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
                        "classification": cls,
                        "dp_ref_mean": round(dp_ref, 4),
                        "frac_dp_gap_closed": round(frac_dp_closed, 4) if not np.isnan(frac_dp_closed) else float("nan"),
                        "weeks14_15_delta_allowed": round(w14_15_du, 4),
                        "weeks14_15_delta_reward": round(w14_15_dr, 4),
                        "current_pct_closed": round(float(ev_cur["closed"].mean()), 2),
                        "augmented_pct_closed": round(float(ev_aug["closed"].mean()), 2),
                        "current_churn": round(float(ev_cur["churn"].mean()), 2),
                        "augmented_churn": round(float(ev_aug["churn"].mean()), 2),
                    })

                    # Week-by-week (Weeks 1..15) deltas
                    for wk_idx in range(MAX_WEEKS):
                        u_cur = float(ev_cur["wk_u"][:, :, wk_idx].mean())
                        u_aug = float(ev_aug["wk_u"][:, :, wk_idx].mean())
                        i_cur = float(ev_cur["wk_i"][:, :, wk_idx].mean())
                        i_aug = float(ev_aug["wk_i"][:, :, wk_idx].mean())
                        r_cur = float(ev_cur["wk_r"][:, :, wk_idx].mean())
                        r_aug = float(ev_aug["wk_r"][:, :, wk_idx].mean())
                        obs_by_week_rows.append({
                            "regime": reg,
                            "omega": float(om),
                            "base_agent": base_ag,
                            "obs_mode": obs_mode,
                            "week": int(wk_idx + 1),
                            "current_allowed": round(u_cur, 4),
                            "augmented_allowed": round(u_aug, 4),
                            "delta_allowed": round(u_aug - u_cur, 4),
                            "current_infected": round(i_cur, 4),
                            "augmented_infected": round(i_aug, 4),
                            "delta_infected": round(i_aug - i_cur, 4),
                            "current_reward": round(r_cur, 4),
                            "augmented_reward": round(r_aug, 4),
                            "delta_reward": round(r_aug - r_cur, 4),
                        })

    if b1_all15_rows:
        p1 = os.path.join(b1_dir, "b1_all15_summary.csv")
        pd.DataFrame(b1_all15_rows).to_csv(p1, index=False)
        print(f"Saved B1 all-15 summary     : {p1}")
    if b1_decomp_rows:
        p2 = os.path.join(b1_dir, "b1_paired_decomposition.csv")
        pd.DataFrame(b1_decomp_rows).to_csv(p2, index=False)
        print(f"Saved B1 paired decomp      : {p2}")
    if obs_summary_rows:
        p3 = os.path.join(obs_eval_dir, "obs_ablation_summary.csv")
        pd.DataFrame(obs_summary_rows).to_csv(p3, index=False)
        print(f"Saved B2/B3 obs summary     : {p3}")
    if obs_by_week_rows:
        df_wk = pd.DataFrame(obs_by_week_rows)
        for omode in ("time", "lagged"):
            sub = df_wk[df_wk["obs_mode"] == omode]
            if not sub.empty:
                pw = os.path.join(obs_eval_dir, f"obs_{omode}_by_week_delta.csv")
                sub.to_csv(pw, index=False)
                print(f"Saved B2/B3 by-week delta   : {pw}")


# ============================================================
# 4. PHASE 3: 2x2 SIMULATOR STRUCTURAL SENSITIVITY (C1)
# ============================================================

C1_CONTRASTS = [
    ("ppo_continuous - ppo_discrete", "ppo_continuous", "ppo_discrete"),
    ("ppo_discrete - Myopic (U_3)", "ppo_discrete", "Myopic (U_3)"),
    ("ppo_continuous - Myopic (U_any)", "ppo_continuous", "Myopic (U_any)"),
    ("ppo_discrete - ddqn_replay", "ppo_discrete", "ddqn_replay"),
    ("ppo_cat101 - ppo_discrete", "ppo_cat101", "ppo_discrete"),
    ("ppo_cat101 - ppo_continuous", "ppo_cat101", "ppo_continuous"),
    ("DP (U_any) - DP (U_3)", "DP (U_any)", "DP (U_3)"),
    ("Rolling_H5 (U_3) - Myopic (U_3)", "Rolling_H5 (U_3)", "Myopic (U_3)"),
    ("Rolling_H5 (U_any) - Myopic (U_any)", "Rolling_H5 (U_any)", "Myopic (U_any)"),
]


def _eval_structural_arm_cell(
    arm_name: str,
    closure_mode: str,
    carryover_rate: float,
    exposure_mode: str,
    eval_protocol: str,
    regime: str,
    omega: float,
    ckpts_by_agent: Dict[str, List[Dict]],
    eval_seeds: List[int],
    n_boot: int = 10_000,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    Evaluate arm-recomputed deterministic baselines + provided learned checkpoints
    on the 50 synthetic test waves under (closure_mode, carryover_rate, exposure_mode).

    Returns (summary_rows, paired_contrast_rows, cell_ranking_info).
    """
    alpha, beta = get_regime_params(regime)
    W = len(eval_seeds)
    T = MAX_WEEKS

    # Recompute DP, Rolling-H5, and Myopic under this arm's exact dynamics
    dp3_solvers = {
        s: build_upper_bound_solver(
            omega, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA,
            use_continuous_actions=False,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )
        for s in eval_seeds
    }
    dpa_solvers = {
        s: build_upper_bound_solver(
            omega, s, "sinusoidal", alpha=alpha, beta=beta, gamma=GAMMA,
            use_continuous_actions=True,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )
        for s in eval_seeds
    }

    det_specs = [
        ("Myopic (U_3)", make_myopic_policy(
            omega, alpha=alpha, beta=beta, use_continuous=False,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        ), None),
        ("Myopic (U_any)", make_myopic_policy(
            omega, alpha=alpha, beta=beta, use_continuous=True,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        ), None),
        ("Critical Capacity", make_cc_policy(alpha=alpha, beta=beta, exposure_mode=exposure_mode), None),
        ("Rolling_H5 (U_3)", make_rolling_horizon_policy(
            5, omega, alpha, beta, gamma=GAMMA, use_continuous=False,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        ), None),
        ("Rolling_H5 (U_any)", make_rolling_horizon_policy(
            5, omega, alpha, beta, gamma=GAMMA, use_continuous=True,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        ), None),
        ("DP (U_3)", None, dp3_solvers),
        ("DP (U_any)", None, dpa_solvers),
    ]

    cell_data: Dict[str, Dict[str, np.ndarray]] = {}
    for mname, fn, sv_map in det_specs:
        rew = np.zeros((1, W), dtype=np.float64)
        I_t = np.zeros((1, W, T), dtype=np.int64)
        U_t = np.zeros((1, W, T), dtype=np.int64)
        pk = np.zeros((1, W), dtype=np.float64)
        cl = np.zeros((1, W), dtype=np.float64)
        ch = np.zeros((1, W), dtype=np.float64)
        for wi, s in enumerate(eval_seeds):
            m = rollout(
                policy_fn=fn, omega=omega, seed=s, risk_type="sinusoidal",
                upper_bound_solver=sv_map[s] if sv_map is not None else None,
                alpha=alpha, beta=beta,
                closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
            )
            rew[0, wi] = m["total_reward"]
            I_t[0, wi, :] = m["infected_true"][:T]
            U_t[0, wi, :] = m["allowed"][:T]
            pk[0, wi] = m["peak_infected"]
            cl[0, wi] = m["pct_weeks_closed"]
            ch[0, wi] = m["total_churn"]
        cell_data[mname] = {"rewards": rew, "I_traj": I_t, "U_traj": U_t, "peak": pk, "closed": cl, "churn": ch}

    for tag, ckpts in ckpts_by_agent.items():
        if not ckpts:
            continue
        K = len(ckpts)
        rew = np.zeros((K, W), dtype=np.float64)
        I_t = np.zeros((K, W, T), dtype=np.int64)
        U_t = np.zeros((K, W, T), dtype=np.int64)
        pk = np.zeros((K, W), dtype=np.float64)
        cl = np.zeros((K, W), dtype=np.float64)
        ch = np.zeros((K, W), dtype=np.float64)
        for ki, ck in enumerate(ckpts):
            pfn = ck["policy_fn"]
            for wi, s in enumerate(eval_seeds):
                m = rollout(
                    policy_fn=pfn, omega=omega, seed=s, risk_type="sinusoidal",
                    alpha=alpha, beta=beta,
                    closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
                )
                rew[ki, wi] = m["total_reward"]
                I_t[ki, wi, :] = m["infected_true"][:T]
                U_t[ki, wi, :] = m["allowed"][:T]
                pk[ki, wi] = m["peak_infected"]
                cl[ki, wi] = m["pct_weeks_closed"]
                ch[ki, wi] = m["total_churn"]
        cell_data[tag] = {"rewards": rew, "I_traj": I_t, "U_traj": U_t, "peak": pk, "closed": cl, "churn": ch}

    dp3_mean = float(cell_data["DP (U_3)"]["rewards"].mean())
    dpa_mean = float(cell_data["DP (U_any)"]["rewards"].mean())
    delta = float(max(0.02 * abs(dpa_mean), 2.0))

    summary_rows: List[Dict] = []
    for mname, dat in cell_data.items():
        rew = dat["rewards"]
        ckpt_means = rew.mean(axis=1)
        mean_r = float(ckpt_means.mean())
        sd_r = float(ckpt_means.std(ddof=1)) if len(ckpt_means) > 1 else float("nan")

        I_t = dat["I_traj"]
        U_t = dat["U_traj"]
        x_s, y_s = optimal_threshold_search(I_t.ravel(), U_t.ravel(), SAFETY_Z)
        f_90 = float(omega * y_s - (1.0 - omega) * x_s)

        wk_ok = (I_t <= x_s) & (U_t >= y_s)
        t_viol = np.any(~wk_ok, axis=2).astype(np.float64)
        t_rate = wk_ok.mean(axis=2)
        jp, jl, jh = trajectory_bootstrap_rate_ci(t_rate, n_boot=min(n_boot, 4000), seed=6001)
        vp, vl, vh = trajectory_bootstrap_rate_ci(t_viol, n_boot=min(n_boot, 4000), seed=6002)

        summary_rows.append({
            "arm": arm_name,
            "closure_mode": closure_mode,
            "carryover_rate": float(carryover_rate),
            "exposure_mode": exposure_mode,
            "protocol": eval_protocol,
            "regime": regime,
            "omega": float(omega),
            "agent": mname,
            "n_checkpoints": int(rew.shape[0]),
            "mean_reward": round(mean_r, 4),
            "sd_across_seeds": round(sd_r, 4) if not np.isnan(sd_r) else float("nan"),
            "pct_of_dp_3": round(100.0 * mean_r / dp3_mean, 2) if abs(dp3_mean) > 1e-9 else float("nan"),
            "pct_of_dp_any": round(100.0 * mean_r / dpa_mean, 2) if abs(dpa_mean) > 1e-9 else float("nan"),
            "mean_attendance": round(float(U_t.mean()), 4),
            "mean_infected": round(float(I_t.mean()), 4),
            "mean_peak_infected": round(float(dat["peak"].mean()), 4),
            "pct_weeks_closed": round(float(dat["closed"].mean()), 2),
            "mean_total_churn": round(float(dat["churn"].mean()), 2),
            "X_star": int(x_s),
            "Y_star": int(y_s),
            "F_90": round(f_90, 4),
            "joint_weekly_compliance_pct": round(100.0 * jp, 2),
            "joint_weekly_ci95_lo_pct": round(100.0 * jl, 2),
            "joint_weekly_ci95_hi_pct": round(100.0 * jh, 2),
            "term_violation_prob_pct": round(100.0 * vp, 2),
            "term_violation_ci95_lo_pct": round(100.0 * vl, 2),
            "term_violation_ci95_hi_pct": round(100.0 * vh, 2),
            "delta_tolerance": round(delta, 4),
        })

    contrast_rows: List[Dict] = []
    ppoc_ppod_cls = "missing"
    ppoc_ppod_diff = float("nan")
    ppoc_ppod_ci = ""
    for cid, (cname, ma, mb) in enumerate(C1_CONTRASTS):
        if ma not in cell_data or mb not in cell_data:
            continue
        res = paired_bootstrap_diff_ci(
            cell_data[ma]["rewards"], cell_data[mb]["rewards"],
            n_boot=n_boot, seed=7000 + cid,
        )
        cls = classify_against_delta(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
        if cname == "ppo_continuous - ppo_discrete":
            ppoc_ppod_cls = cls
            ppoc_ppod_diff = res["mean_diff"]
            ppoc_ppod_ci = f"[{res['ci95_lo']:.2f}, {res['ci95_hi']:.2f}]"
        contrast_rows.append({
            "arm": arm_name,
            "closure_mode": closure_mode,
            "carryover_rate": float(carryover_rate),
            "exposure_mode": exposure_mode,
            "protocol": eval_protocol,
            "regime": regime,
            "omega": float(omega),
            "contrast": cname,
            "method_a": ma,
            "method_b": mb,
            "delta_tolerance": round(delta, 4),
            "mean_a": round(res["mean_a"], 4),
            "mean_b": round(res["mean_b"], 4),
            "mean_diff": round(res["mean_diff"], 4),
            "ci95_lo": round(res["ci95_lo"], 4),
            "ci95_hi": round(res["ci95_hi"], 4),
            "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
            "classification": cls,
        })

    rl_core = [a for a in ("ddqn_replay", "ppo_discrete", "ppo_continuous") if a in cell_data]
    rl_all = [a for a in ("ddqn_replay", "ppo_discrete", "ppo_continuous", "ppo_cat101") if a in cell_data]
    deployable = [k for k in cell_data if not k.startswith("DP")]

    top_rl_core = max(rl_core, key=lambda a: float(cell_data[a]["rewards"].mean())) if rl_core else ""
    top_rl_all = max(rl_all, key=lambda a: float(cell_data[a]["rewards"].mean())) if rl_all else ""
    top_dep = max(deployable, key=lambda a: float(cell_data[a]["rewards"].mean())) if deployable else ""
    best_rl_r = max(float(cell_data[a]["rewards"].mean()) for a in rl_core) if rl_core else -float("inf")
    best_myop_r = max(
        float(cell_data["Myopic (U_3)"]["rewards"].mean()),
        float(cell_data["Myopic (U_any)"]["rewards"].mean()),
    )

    rank_info = {
        "arm": arm_name,
        "protocol": eval_protocol,
        "regime": regime,
        "omega": float(omega),
        "top_rl_3agent": top_rl_core,
        "top_rl_with_cat101": top_rl_all,
        "top_deployable": top_dep,
        "ppoc_minus_ppod_diff": round(ppoc_ppod_diff, 2) if not np.isnan(ppoc_ppod_diff) else float("nan"),
        "ppoc_minus_ppod_ci95": ppoc_ppod_ci,
        "ppoc_vs_ppod_class": ppoc_ppod_cls,
        "myopic_beats_all_core_rl": bool(best_myop_r > best_rl_r),
        "dp_3_mean": round(dp3_mean, 2),
        "dp_any_mean": round(dpa_mean, 2),
    }
    return summary_rows, contrast_rows, rank_info


def run_stage_c1_frozen(args):
    """Stage 1 of Phase 3: Evaluate frozen results_final checkpoints across all 2x2 + extra rho arms."""
    struct_dir = os.path.join(args.out_dir, "structural_2x2")
    os.makedirs(struct_dir, exist_ok=True)
    b1_dir = os.path.join(args.out_dir, "b1_representation")
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)

    arms = list(STRUCTURAL_ARMS_PRIMARY) + list(STRUCTURAL_ARMS_FROZEN_EXTRA)
    all_sum: List[Dict] = []
    all_con: List[Dict] = []
    all_ranks: List[Dict] = []

    print(f"\n=== Phase 3 Stage 1 (Frozen Evaluation across {len(arms)} Structural Arms) ===")
    for reg, omegas in C1_CELLS:
        for om in omegas:
            ckpts = {
                "ddqn_replay": load_multi_checkpoints(reg, "ddqn_replay", om, results_dir=args.baseline_dir),
                "ppo_discrete": load_multi_checkpoints(reg, "ppo_discrete", om, results_dir=args.baseline_dir),
                "ppo_continuous": load_multi_checkpoints(reg, "ppo_continuous", om, results_dir=args.baseline_dir),
            }
            cat101_ck = load_multi_checkpoints(reg, "ppo_cat101", om, results_dir=b1_dir)
            if cat101_ck:
                ckpts["ppo_cat101"] = cat101_ck

            for arm_name, cm, rho, em in arms:
                print(f"  [frozen] arm={arm_name:<22} {reg:<17} w={om:.1f} ...", flush=True)
                s_rows, c_rows, r_info = _eval_structural_arm_cell(
                    arm_name, cm, rho, em, "frozen", reg, om, ckpts, eval_seeds, n_boot=args.n_boot
                )
                all_sum.extend(s_rows)
                all_con.extend(c_rows)
                all_ranks.append(r_info)

    p_sum = os.path.join(struct_dir, "c1_frozen_summary.csv")
    p_con = os.path.join(struct_dir, "c1_frozen_paired_contrasts.csv")
    pd.DataFrame(all_sum).to_csv(p_sum, index=False)
    pd.DataFrame(all_con).to_csv(p_con, index=False)
    print(f"\nSaved Phase 3 frozen summary   : {p_sum}")
    print(f"Saved Phase 3 frozen contrasts : {p_con}")

    _save_ranking_reversals(struct_dir, frozen_ranks=all_ranks, retrained_ranks=None)


def run_stage_c1_retrain(args):
    """Stage 2 of Phase 3: Retrain agents from scratch on the 3 modified primary 2x2 arms."""
    py = sys.executable
    struct_dir = os.path.join(args.out_dir, "structural_2x2")
    os.makedirs(struct_dir, exist_ok=True)

    modified_arms = [a for a in STRUCTURAL_ARMS_PRIMARY if a[0] != "reset_quadratic"]

    # Precompute validation references sequentially BEFORE parallel worker subprocesses
    # so concurrent processes never race writing to results/val_refs.json.
    print("\n=== Precomputing Phase 3 Validation References (Sequential Cache Warmup) ===")
    val_seeds = list(VAL_SEEDS)
    for arm_name, cm, rho, em in modified_arms:
        for reg, omegas in C1_CELLS:
            a, b = get_regime_params(reg)
            for om in omegas:
                compute_validation_references(
                    regime=reg, omega=om, val_seeds=val_seeds, gamma=GAMMA,
                    alpha=a, beta=b, cache_path=VAL_REFS_FILE,
                    closure_mode=cm, carryover_rate=rho, exposure_mode=em,
                )
        print(f"  Cached val_refs for arm={arm_name} ({cm}, rho={rho}, {em})", flush=True)

    k_runs = int(args.num_runs_phase3)
    for arm_name, cm, rho, em in modified_arms:
        arm_dir = os.path.join(struct_dir, arm_name)
        os.makedirs(arm_dir, exist_ok=True)

        for reg, omegas in C1_CELLS:
            om_str = ",".join(str(w) for w in omegas)
            common_flags = [
                "--stage", "train",
                "--regime", reg,
                "--omega", om_str,
                "--closure-mode", cm,
                "--carryover-rate", str(rho),
                "--exposure-mode", em,
                "--num-runs", str(k_runs),
                "--max-episodes", str(args.max_episodes),
                "--no-early-stop",
                "--workers", str(args.workers),
                "--results-dir", arm_dir,
                "--no-plots",
            ]

            _run_cmd(
                [py, "agents/double_dqn.py", "--lr", str(DEFAULT_DDQN_LR)] + common_flags,
                f"C1 Retrain ddqn_replay ({arm_name} | {reg})",
            )
            _run_cmd(
                [py, "agents/ppo_agent.py", "--lr", str(DEFAULT_PPOD_LR)] + common_flags,
                f"C1 Retrain ppo_discrete ({arm_name} | {reg})",
            )
            _run_cmd(
                [py, "agents/ppo_continuous_new.py", "--lr", str(DEFAULT_PPOC_LR)] + common_flags,
                f"C1 Retrain ppo_continuous ({arm_name} | {reg})",
            )
            if not args.skip_cat101_phase3:
                _run_cmd(
                    [
                        py, "agents/ppo_agent.py",
                        "--num-action-levels", "101",
                        "--lr", str(DEFAULT_CAT101_LR),
                        "--entropy-coef", str(ENT_COEF_CAT101_SCALED),
                        "--agent-tag", "ppo_cat101",
                    ] + common_flags,
                    f"C1 Retrain ppo_cat101 ({arm_name} | {reg})",
                )


def evaluate_phase3(args):
    """Evaluate all 4 primary 2x2 arms (reset_quadratic ref + 3 retrained arms) & flag reversals."""
    struct_dir = os.path.join(args.out_dir, "structural_2x2")
    os.makedirs(struct_dir, exist_ok=True)
    b1_dir = os.path.join(args.out_dir, "b1_representation")
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)

    all_sum: List[Dict] = []
    all_con: List[Dict] = []
    all_ranks: List[Dict] = []

    print("\n=== Phase 3 Evaluation (Retrained 2x2 Structural Sensitivity Matrix) ===")
    for arm_name, cm, rho, em in STRUCTURAL_ARMS_PRIMARY:
        src_dir = args.baseline_dir if arm_name == "reset_quadratic" else os.path.join(struct_dir, arm_name)
        cat_dir = b1_dir if arm_name == "reset_quadratic" else src_dir

        for reg, omegas in C1_CELLS:
            for om in omegas:
                ckpts = {
                    "ddqn_replay": load_multi_checkpoints(reg, "ddqn_replay", om, results_dir=src_dir),
                    "ppo_discrete": load_multi_checkpoints(reg, "ppo_discrete", om, results_dir=src_dir),
                    "ppo_continuous": load_multi_checkpoints(reg, "ppo_continuous", om, results_dir=src_dir),
                }
                cat101_ck = load_multi_checkpoints(reg, "ppo_cat101", om, results_dir=cat_dir)
                if cat101_ck:
                    ckpts["ppo_cat101"] = cat101_ck

                print(f"  [retrained] arm={arm_name:<22} {reg:<17} w={om:.1f} ...", flush=True)
                s_rows, c_rows, r_info = _eval_structural_arm_cell(
                    arm_name, cm, rho, em, "retrained", reg, om, ckpts, eval_seeds, n_boot=args.n_boot
                )
                all_sum.extend(s_rows)
                all_con.extend(c_rows)
                all_ranks.append(r_info)

    p_sum = os.path.join(struct_dir, "c1_retrained_summary.csv")
    p_con = os.path.join(struct_dir, "c1_retrained_paired_contrasts.csv")
    pd.DataFrame(all_sum).to_csv(p_sum, index=False)
    pd.DataFrame(all_con).to_csv(p_con, index=False)
    print(f"\nSaved Phase 3 retrained summary   : {p_sum}")
    print(f"Saved Phase 3 retrained contrasts : {p_con}")

    _save_ranking_reversals(struct_dir, frozen_ranks=None, retrained_ranks=all_ranks)


def _save_ranking_reversals(
    struct_dir: str,
    frozen_ranks: List[Dict] = None,
    retrained_ranks: List[Dict] = None,
):
    """Build/update c1_ranking_reversals.csv comparing every modified arm against reset_quadratic."""
    out_path = os.path.join(struct_dir, "c1_ranking_reversals.csv")
    existing = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()

    new_records = []
    if frozen_ranks:
        new_records.extend(frozen_ranks)
    if retrained_ranks:
        new_records.extend(retrained_ranks)
    if not new_records:
        return

    df_new = pd.DataFrame(new_records)
    if not existing.empty:
        keep_cols = ["arm", "protocol", "regime", "omega"]
        # Drop stale rows for the exact (protocol) being refreshed
        refreshed_protocols = set(df_new["protocol"].unique())
        existing = existing[~existing["protocol"].isin(refreshed_protocols)]
        df_all = pd.concat([existing, df_new], ignore_index=True)
    else:
        df_all = df_new

    # Flag reversals relative to reset_quadratic within each protocol
    ref_lookup = {}
    for _, r in df_all[df_all["arm"] == "reset_quadratic"].iterrows():
        ref_lookup[(r["protocol"], r["regime"], float(r["omega"]))] = r

    ref_top_list, rl_changed_list, cls_changed_list = [], [], []
    for _, r in df_all.iterrows():
        ref = ref_lookup.get((r["protocol"], r["regime"], float(r["omega"])))
        if ref is None:
            ref_top_list.append("")
            rl_changed_list.append(False)
            cls_changed_list.append(False)
        else:
            ref_top_list.append(ref["top_rl_3agent"])
            rl_changed_list.append(bool(r["top_rl_3agent"] != ref["top_rl_3agent"]))
            cls_changed_list.append(bool(r["ppoc_vs_ppod_class"] != ref["ppoc_vs_ppod_class"]))

    df_all["ref_top_rl_3agent"] = ref_top_list
    df_all["rl_winner_reversed_vs_ref"] = rl_changed_list
    df_all["ppoc_vs_ppod_class_changed_vs_ref"] = cls_changed_list
    df_all.to_csv(out_path, index=False)
    print(f"Saved Phase 3 ranking reversals   : {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 & Phase 3 Sensitivity Suite Runner (B1-B3 + C1 2x2 Structural Sensitivity)."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "b1", "b2", "b3", "eval-phase2", "phase2",
            "c1-frozen", "c1-retrain", "eval-phase3", "phase3",
        ],
        default="phase2",
        help="Stage to run ('phase2' runs b1->b2->b3->eval-phase2; 'phase3' runs c1-frozen->c1-retrain->eval-phase3).",
    )
    parser.add_argument("--baseline-dir", type=str, default="results_final")
    parser.add_argument("--out-dir", type=str, default="results_final_sensitivity")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--num-runs-phase3", type=int, default=10,
                        help="Number of training seeds per (arm, cell, agent) in Phase 3 retraining (default: 10).")
    parser.add_argument("--skip-cat101-phase3", action="store_true", default=False,
                        help="Skip retraining ppo_cat101 in Phase 3 (keeps ddqn_replay, ppo_discrete, ppo_continuous).")
    parser.add_argument("--num-tune-seeds", type=int, default=10)
    parser.add_argument("--max-episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    t_all = time.time()
    if args.stage in ("b1", "phase2"):
        run_stage_b1(args)
    if args.stage in ("b2", "phase2"):
        run_stage_obs_ablation(args, "time")
    if args.stage in ("b3", "phase2"):
        run_stage_obs_ablation(args, "lagged")
    if args.stage in ("eval-phase2", "phase2"):
        evaluate_phase2(args)

    if args.stage in ("c1-frozen", "phase3"):
        run_stage_c1_frozen(args)
    if args.stage in ("c1-retrain", "phase3"):
        run_stage_c1_retrain(args)
    if args.stage in ("eval-phase3", "phase3"):
        evaluate_phase3(args)

    print(f"\nSensitivity suite stage='{args.stage}' completed in {(time.time() - t_all) / 60.0:.1f} min.")


if __name__ == "__main__":
    main()
