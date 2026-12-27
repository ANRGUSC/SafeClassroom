#!/usr/bin/env python3
"""
controller_comparison.py — Part B: Controller comparisons and the cost of a stationary policy.

Outputs under <results_dir>/controller_comparison/:
  1. controller_paired_contrasts_all15.csv
       Paired 95% two-stage bootstrap contrasts (10,000 resamples) against
       delta = max(0.02 * DP_any, 2.0) across all 15 cases for:
         - ddqn_replay / ppo_discrete vs Rolling_H5 (U_3)
         - ddqn_replay / ppo_discrete / ppo_continuous vs Rolling_H5 (U_any)
         - ddqn_replay / ppo_discrete / ppo_continuous vs Critical Capacity
  2. time_ppo_vs_rolling_h5_8cells.csv
       For the 8 cases with obs_mode="time" checkpoints in
       results_final_sensitivity/b2_obs_time:
         - PPO-D (time) minus Rolling_H5 (U_3)
         - PPO-C (time) minus Rolling_H5 (U_any)
  3. stationary_vs_standard_rolling_h5_synthetic.csv
  4. stationary_vs_standard_rolling_h5_historical.csv
       Standard Rolling_H5 (min(5, T - t)) minus Stationary Rolling_H5 (fixed H = 5)
       for U_3 and U_any over the whole term (Weeks 1-15), Weeks 1-11, and Weeks 12-15.

Usage:
    python3 controller_comparison.py --results-dir results_final --sens-dir results_final_sensitivity
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from config import (
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    HISTORICAL_DATA_FILE,
    MAX_WEEKS,
    OMEGA_VALUES,
    RESULTS_DIR,
    get_regime_params,
)
from experiments.evaluate import load_multi_checkpoints, make_cc_policy, rollout
from experiments.paired_stats_and_compliance import classify_table9_l_vs_m, paired_bootstrap_diff_ci
from policies.rolling_horizon_policy import load_historical_4windows, make_rolling_horizon_policy

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]

TIME_OBS_CELLS: List[Tuple[str, float]] = [
    ("baseline", 0.2),
    ("baseline", 0.4),
    ("baseline", 0.6),
    ("indoor_amplifying", 0.2),
    ("indoor_amplifying", 0.4),
    ("indoor_amplifying", 0.6),
    ("severe", 0.2),
    ("severe", 0.6),
]

PART_B1_CONTRASTS: List[Tuple[str, str]] = [
    ("ddqn_replay", "Rolling_H5 (U_3)"),
    ("ppo_discrete", "Rolling_H5 (U_3)"),
    ("ddqn_replay", "Rolling_H5 (U_any)"),
    ("ppo_discrete", "Rolling_H5 (U_any)"),
    ("ppo_continuous", "Rolling_H5 (U_any)"),
    ("ddqn_replay", "Critical Capacity"),
    ("ppo_discrete", "Critical Capacity"),
    ("ppo_continuous", "Critical Capacity"),
]


def _load_synthetic_matrices(
    results_dir: str,
    rolling_raw: pd.DataFrame,
    regime: str,
    omega: float,
    eval_seeds: List[int],
) -> Dict[str, np.ndarray]:
    """Load exact per-(seed, wave) reward matrices on shared eval_seeds."""
    raw_path = os.path.join(results_dir, regime, "eval_pilot_sinusoidal", "raw_rollouts.csv")
    raw_df = pd.read_csv(raw_path)
    sub = raw_df[np.isclose(raw_df["omega"], omega)]
    w_pos = {w: i for i, w in enumerate(eval_seeds)}
    W = len(eval_seeds)

    mats: Dict[str, np.ndarray] = {}
    for ag in ("ddqn_replay", "ppo_discrete", "ppo_continuous", "Critical Capacity"):
        adf = sub[sub["agent"] == ag]
        if adf.empty:
            continue
        runs = sorted(adf["run_idx"].unique())
        r_pos = {r: i for i, r in enumerate(runs)}
        M = np.zeros((len(runs), W), dtype=np.float64)
        for _, row in adf.iterrows():
            if int(row["eval_seed"]) in w_pos:
                M[r_pos[row["run_idx"]], w_pos[int(row["eval_seed"])]] = float(row["total_reward"])
        mats[ag] = M

    rsub = rolling_raw[
        (rolling_raw["regime"] == regime)
        & (rolling_raw["eval_mode"] == "sinusoidal")
        & (np.isclose(rolling_raw["omega"], omega))
    ]
    for aset, suffix in (("three_level", "U_3"), ("integer", "U_any")):
        for meth in ("Myopic", "Rolling_H5", "DP"):
            msub = rsub[(rsub["action_set"] == aset) & (rsub["method"] == meth)]
            if msub.empty:
                continue
            M = np.zeros((1, W), dtype=np.float64)
            for _, row in msub.iterrows():
                if int(row["eval_seed"]) in w_pos:
                    M[0, w_pos[int(row["eval_seed"])]] = float(row["total_reward"])
            mats[f"{meth} ({suffix})"] = M

    return mats


def run_part_b1(results_dir: str, out_dir: str, n_boot: int = 10_000) -> pd.DataFrame:
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    rolling_raw = pd.read_csv(os.path.join(results_dir, "rolling_horizon", "rolling_raw.csv"))
    rows: List[Dict] = []

    for ri, reg in enumerate(REGIME_ORDER):
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            mats = _load_synthetic_matrices(results_dir, rolling_raw, reg, om, eval_seeds)
            dp_any = float(mats["DP (U_any)"].mean())
            delta = float(max(0.02 * abs(dp_any), 2.0))

            for ci, (ma, mb) in enumerate(PART_B1_CONTRASTS):
                res = paired_bootstrap_diff_ci(
                    mats[ma], mats[mb], n_boot=n_boot, seed=3000 + ri * 100 + oi * 10 + ci
                )
                lbl, pref = classify_table9_l_vs_m(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
                pref_name = ma if pref == "L" else (mb if pref == "M" else "inconclusive")
                rows.append({
                    "regime": reg,
                    "omega": float(om),
                    "method_a": ma,
                    "method_b": mb,
                    "contrast": f"{ma} - {mb}",
                    "dp_any_mean": round(dp_any, 4),
                    "delta_tolerance": round(delta, 4),
                    "mean_a": round(res["mean_a"], 4),
                    "mean_b": round(res["mean_b"], 4),
                    "mean_diff": round(res["mean_diff"], 4),
                    "ci95_lo": round(res["ci95_lo"], 4),
                    "ci95_hi": round(res["ci95_hi"], 4),
                    "ci95": f"[{res['ci95_lo']:.2f}, {res['ci95_hi']:.2f}]",
                    "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
                    "label": lbl,
                    "preferred": pref_name if lbl != "tie" else f"tie ({mb})",
                })

    df = pd.DataFrame(rows)
    out_path = os.path.join(out_dir, "controller_paired_contrasts_all15.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved Part B.1 contrasts : {out_path}")
    return df


def run_part_b2(results_dir: str, sens_dir: str, out_dir: str, n_boot: int = 10_000) -> pd.DataFrame:
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    W = len(eval_seeds)
    rolling_raw = pd.read_csv(os.path.join(results_dir, "rolling_horizon", "rolling_raw.csv"))
    b2_dir = os.path.join(sens_dir, "b2_obs_time")
    rows: List[Dict] = []

    for ci, (reg, om) in enumerate(TIME_OBS_CELLS):
        alpha, beta = get_regime_params(reg)
        mats = _load_synthetic_matrices(results_dir, rolling_raw, reg, om, eval_seeds)
        dp_any = float(mats["DP (U_any)"].mean())
        delta = float(max(0.02 * abs(dp_any), 2.0))

        for ti, (tag, rh_key) in enumerate([
            ("ppo_discrete_time", "Rolling_H5 (U_3)"),
            ("ppo_continuous_time", "Rolling_H5 (U_any)"),
        ]):
            ckpts = load_multi_checkpoints(reg, tag, om, results_dir=b2_dir)
            assert len(ckpts) == 10, f"Expected 10 checkpoints for {reg} w={om} {tag}, got {len(ckpts)}"
            M_time = np.zeros((len(ckpts), W), dtype=np.float64)
            for ki, ck in enumerate(ckpts):
                for wi, s in enumerate(eval_seeds):
                    m = rollout(
                        policy_fn=ck["policy_fn"],
                        omega=om,
                        seed=s,
                        risk_type="sinusoidal",
                        alpha=alpha,
                        beta=beta,
                        obs_mode="time",
                    )
                    M_time[ki, wi] = float(m["total_reward"])

            res = paired_bootstrap_diff_ci(M_time, mats[rh_key], n_boot=n_boot, seed=4000 + ci * 10 + ti)
            lbl, pref = classify_table9_l_vs_m(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
            pref_name = tag if pref == "L" else (rh_key if pref == "M" else "inconclusive")
            rows.append({
                "regime": reg,
                "omega": float(om),
                "method_a": tag,
                "method_b": rh_key,
                "contrast": f"{tag} - {rh_key}",
                "dp_any_mean": round(dp_any, 4),
                "delta_tolerance": round(delta, 4),
                "mean_a": round(res["mean_a"], 4),
                "mean_b": round(res["mean_b"], 4),
                "mean_diff": round(res["mean_diff"], 4),
                "ci95_lo": round(res["ci95_lo"], 4),
                "ci95_hi": round(res["ci95_hi"], 4),
                "ci95": f"[{res['ci95_lo']:.2f}, {res['ci95_hi']:.2f}]",
                "excludes_zero": bool(res["ci95_lo"] > 0.0 or res["ci95_hi"] < 0.0),
                "label": lbl,
                "preferred": pref_name if lbl != "tie" else f"tie ({rh_key})",
            })

    df = pd.DataFrame(rows)
    out_path = os.path.join(out_dir, "time_ppo_vs_rolling_h5_8cells.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved Part B.2 contrasts : {out_path}")
    return df


def run_part_b3(results_dir: str, out_dir: str, n_boot: int = 10_000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate standard Rolling_H5 (min(5, T - t)) vs stationary Rolling_H5 (fixed H = 5)
    for U_3 and U_any across all 15 cases on 50 synthetic sequences and 4 historical windows.
    Report paired difference (Standard - Stationary) over:
      - whole term (Weeks 1-15)
      - Weeks 1-11 (indices 0..10)
      - Weeks 12-15 (indices 11..14)
    """
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    W = len(eval_seeds)
    hist_windows = load_historical_4windows(HISTORICAL_DATA_FILE, MAX_WEEKS)
    rolling_raw = pd.read_csv(os.path.join(results_dir, "rolling_horizon", "rolling_raw.csv"))

    synth_rows: List[Dict] = []
    hist_rows: List[Dict] = []

    for ri, reg in enumerate(REGIME_ORDER):
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        print(f"  Part B.3 stationary vs standard Rolling_H5: {reg} ...")

        for oi, om in enumerate(omegas):
            rsub_dp = rolling_raw[
                (rolling_raw["regime"] == reg)
                & (rolling_raw["eval_mode"] == "sinusoidal")
                & (np.isclose(rolling_raw["omega"], om))
                & (rolling_raw["action_set"] == "integer")
                & (rolling_raw["method"] == "DP")
            ]
            dp_any = float(rsub_dp["total_reward"].mean())
            delta = float(max(0.02 * abs(dp_any), 2.0))

            for ai, (use_cont, aset_label) in enumerate([(False, "U_3"), (True, "U_any")]):
                fn_std = make_rolling_horizon_policy(
                    5, om, alpha, beta, gamma=GAMMA, use_continuous=use_cont, stationary=False
                )
                fn_sta = make_rolling_horizon_policy(
                    5, om, alpha, beta, gamma=GAMMA, use_continuous=use_cont, stationary=True
                )

                # Synthetic 50 waves
                std_all = np.zeros((1, W), dtype=np.float64)
                sta_all = np.zeros((1, W), dtype=np.float64)
                std_w11 = np.zeros((1, W), dtype=np.float64)
                sta_w11 = np.zeros((1, W), dtype=np.float64)
                std_w12 = np.zeros((1, W), dtype=np.float64)
                sta_w12 = np.zeros((1, W), dtype=np.float64)
                std_att_12 = np.zeros(W, dtype=np.float64)
                sta_att_12 = np.zeros(W, dtype=np.float64)

                for wi, s in enumerate(eval_seeds):
                    m_std = rollout(fn_std, om, s, "sinusoidal", alpha=alpha, beta=beta)
                    m_sta = rollout(fn_sta, om, s, "sinusoidal", alpha=alpha, beta=beta)
                    r_std = np.asarray(m_std["rewards"], dtype=np.float64)
                    r_sta = np.asarray(m_sta["rewards"], dtype=np.float64)
                    u_std = np.asarray(m_std["allowed"], dtype=np.float64)
                    u_sta = np.asarray(m_sta["allowed"], dtype=np.float64)

                    std_all[0, wi] = r_std.sum()
                    sta_all[0, wi] = r_sta.sum()
                    std_w11[0, wi] = r_std[:11].sum()
                    sta_w11[0, wi] = r_sta[:11].sum()
                    std_w12[0, wi] = r_std[11:].sum()
                    sta_w12[0, wi] = r_sta[11:].sum()
                    std_att_12[wi] = u_std[11:].mean()
                    sta_att_12[wi] = u_sta[11:].mean()

                for si, (seg_name, A_mat, B_mat) in enumerate([
                    ("weeks_1_15", std_all, sta_all),
                    ("weeks_1_11", std_w11, sta_w11),
                    ("weeks_12_15", std_w12, sta_w12),
                ]):
                    res = paired_bootstrap_diff_ci(
                        A_mat, B_mat, n_boot=n_boot, seed=5000 + ri * 100 + oi * 10 + ai * 3 + si
                    )
                    lbl, pref = classify_table9_l_vs_m(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta)
                    synth_rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "action_set": aset_label,
                        "segment": seg_name,
                        "standard_mean": round(res["mean_a"], 4),
                        "stationary_mean": round(res["mean_b"], 4),
                        "std_minus_sta_mean": round(res["mean_diff"], 4),
                        "ci95_lo": round(res["ci95_lo"], 4),
                        "ci95_hi": round(res["ci95_hi"], 4),
                        "ci95": f"[{res['ci95_lo']:.2f}, {res['ci95_hi']:.2f}]",
                        "delta_tolerance": round(delta, 4),
                        "label_vs_delta": lbl if seg_name == "weeks_1_15" else "",
                        "w12_15_delta_allowed": round(float((std_att_12 - sta_att_12).mean()), 4) if seg_name == "weeks_12_15" else np.nan,
                    })

                # Historical 4 windows
                h_std_all, h_sta_all = [], []
                h_std_11, h_sta_11 = [], []
                h_std_12, h_sta_12 = [], []
                for winfo in hist_windows:
                    m_std = rollout(fn_std, om, 0, "data", alpha=alpha, beta=beta, risk_sequence=winfo["risks"])
                    m_sta = rollout(fn_sta, om, 0, "data", alpha=alpha, beta=beta, risk_sequence=winfo["risks"])
                    r_std = np.asarray(m_std["rewards"], dtype=np.float64)
                    r_sta = np.asarray(m_sta["rewards"], dtype=np.float64)
                    h_std_all.append(float(r_std.sum()))
                    h_sta_all.append(float(r_sta.sum()))
                    h_std_11.append(float(r_std[:11].sum()))
                    h_sta_11.append(float(r_sta[:11].sum()))
                    h_std_12.append(float(r_std[11:].sum()))
                    h_sta_12.append(float(r_sta[11:].sum()))

                    for seg_name, va, vb in [
                        ("weeks_1_15", h_std_all[-1], h_sta_all[-1]),
                        ("weeks_1_11", h_std_11[-1], h_sta_11[-1]),
                        ("weeks_12_15", h_std_12[-1], h_sta_12[-1]),
                    ]:
                        hist_rows.append({
                            "regime": reg,
                            "omega": float(om),
                            "action_set": aset_label,
                            "window_id": winfo["window_id"],
                            "segment": seg_name,
                            "standard_reward": round(va, 4),
                            "stationary_reward": round(vb, 4),
                            "std_minus_sta": round(va - vb, 4),
                        })

                for seg_name, la, lb in [
                    ("weeks_1_15", h_std_all, h_sta_all),
                    ("weeks_1_11", h_std_11, h_sta_11),
                    ("weeks_12_15", h_std_12, h_sta_12),
                ]:
                    va, vb = float(np.mean(la)), float(np.mean(lb))
                    hist_rows.append({
                        "regime": reg,
                        "omega": float(om),
                        "action_set": aset_label,
                        "window_id": "W1_W4_mean",
                        "segment": seg_name,
                        "standard_reward": round(va, 4),
                        "stationary_reward": round(vb, 4),
                        "std_minus_sta": round(va - vb, 4),
                    })

    df_s = pd.DataFrame(synth_rows)
    df_h = pd.DataFrame(hist_rows)
    ps = os.path.join(out_dir, "stationary_vs_standard_rolling_h5_synthetic.csv")
    ph = os.path.join(out_dir, "stationary_vs_standard_rolling_h5_historical.csv")
    df_s.to_csv(ps, index=False)
    df_h.to_csv(ph, index=False)
    print(f"Saved Part B.3 synthetic : {ps}")
    print(f"Saved Part B.3 historical: {ph}")
    return df_s, df_h


def main():
    parser = argparse.ArgumentParser(description="Part B: Controller comparisons & stationary Rolling_H5 cost.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--sens-dir", type=str, default="results_final_sensitivity")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, "controller_comparison")
    os.makedirs(out_dir, exist_ok=True)

    run_part_b1(args.results_dir, out_dir, n_boot=args.n_boot)
    run_part_b2(args.results_dir, args.sens_dir, out_dir, n_boot=args.n_boot)
    run_part_b3(args.results_dir, out_dir, n_boot=args.n_boot)
    print("\nPart B controller comparison complete.")


if __name__ == "__main__":
    main()
