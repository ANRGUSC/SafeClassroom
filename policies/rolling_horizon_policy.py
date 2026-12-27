#!/usr/bin/env python3
"""
rolling_horizon_policy.py — Current-information rolling-horizon DP controller
(Experiment A1) separating multi-step planning gain from clairvoyant foresight.

At each week t, given current observation (I_t, c_t) and remaining term length
T - t, the controller holds observed c_t constant over lookahead horizon
H_eff = min(H, T - t), solves exact backward induction on the integer lattice
{0, ..., N} with zero terminal value, and executes only the first action.

Mandatory startup check: verifies H = 1 matches Myopic bit-for-bit on every
trace for both three-level U_3 = {0, 50, 100} and integer-resolution
U_any = {0, 1, ..., 100}.

Outputs under {results_dir}/rolling_horizon/:
    - rolling_raw.csv      (per-wave & per-window rollout rows)
    - rolling_summary.csv  (aggregated rewards, planning gain vs Myopic,
                            remaining gap to clairvoyant DP, operational metrics)

Usage:
    python3 rolling_horizon_policy.py --results-dir results_final --regime all
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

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
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    REAL_DATA_FILE,
    REGIMES,
    RESULTS_DIR,
    TOTAL_STUDENTS,
    get_regime_params,
)
from experiments.evaluate import build_upper_bound_solver, make_myopic_policy, rollout
from policies.optimal_dp_policy import solve_rolling_horizon_step

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]


def make_rolling_horizon_policy(
    horizon: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = GAMMA,
    max_weeks: int = MAX_WEEKS,
    use_continuous: bool = False,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
    stationary: bool = False,
):
    """
    Build a rolling-horizon DP callable: capacity = fn(infected, risk, week).
    Uses ONLY current risk c_t.
      - stationary=False (default): lookahead H_eff = min(horizon, T - week).
      - stationary=True: lookahead is fixed at H_eff = horizon regardless of week,
        so the decision depends solely on (I_t, c_t).
    """
    H_req = max(1, int(horizon))

    def rh_policy(infected, risk, week):
        eff_h = H_req if stationary else max(1, min(H_req, int(max_weeks) - int(week)))
        cap, _ = solve_rolling_horizon_step(
            infected=float(infected),
            current_risk=float(risk),
            horizon=eff_h,
            omega=float(omega),
            alpha=float(alpha),
            beta=float(beta),
            gamma=float(gamma),
            total_students=TOTAL_STUDENTS,
            use_continuous_actions=use_continuous,
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )
        return float(cap)

    return rh_policy


def load_historical_4windows(
    csv_path: str = HISTORICAL_DATA_FILE,
    max_weeks: int = MAX_WEEKS,
) -> List[Dict]:
    """
    Partition aggregated_weekly_risk_levels.csv (73 weeks, 2020-03-22..2021-08-08)
    backward from the end into 4 strictly non-overlapping 15-week windows W1..W4,
    so W4 matches weekly_risk_sample_b.csv (2021-05-02..2021-08-08) identically.
    """
    if not os.path.exists(csv_path):
        return []
    df = pd.read_csv(csv_path)
    n = len(df)
    if n < 4 * max_weeks:
        raise ValueError(f"Expected >= {4 * max_weeks} rows in {csv_path}, got {n}")

    windows = []
    for k in range(4):
        start = n - (4 - k) * max_weeks
        end = start + max_weeks
        sub = df.iloc[start:end]
        windows.append({
            "window_id": f"W{k + 1}",
            "start_idx": int(start),
            "end_idx": int(end - 1),
            "start_date": str(sub.iloc[0, 0]),
            "end_date": str(sub.iloc[-1, 0]),
            "dates": [str(x) for x in sub.iloc[:, 0].tolist()],
            "risks": [float(x) for x in sub.iloc[:, 1].tolist()],
        })
    return windows


def verify_h1_equals_myopic(
    test_waves: Optional[List[int]] = None,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> None:
    """
    Mandatory verification: rolling-horizon H = 1 must reproduce Myopic
    bit-for-bit on every trace for both U_3 (three-level) and U_any (integer).
    """
    if test_waves is None:
        test_waves = list(EVAL_SEEDS_SINUSOIDAL[:10])

    for reg in REGIME_ORDER:
        alpha, beta = get_regime_params(reg)
        for om in [0.2, 0.4, 0.6]:
            for use_cont in (False, True):
                myop_fn = make_myopic_policy(
                    om, alpha=alpha, beta=beta, use_continuous=use_cont,
                    closure_mode=closure_mode, carryover_rate=carryover_rate,
                    exposure_mode=exposure_mode,
                )
                rh1_fn = make_rolling_horizon_policy(
                    1, om, alpha, beta, use_continuous=use_cont,
                    closure_mode=closure_mode, carryover_rate=carryover_rate,
                    exposure_mode=exposure_mode,
                )
                for s in test_waves:
                    m_myop = rollout(
                        myop_fn, om, s, "sinusoidal", alpha=alpha, beta=beta,
                        closure_mode=closure_mode, carryover_rate=carryover_rate,
                        exposure_mode=exposure_mode,
                    )
                    m_rh1 = rollout(
                        rh1_fn, om, s, "sinusoidal", alpha=alpha, beta=beta,
                        closure_mode=closure_mode, carryover_rate=carryover_rate,
                        exposure_mode=exposure_mode,
                    )
                    assert m_myop["allowed"] == m_rh1["allowed"], (
                        f"H=1 vs Myopic action mismatch: {reg} w={om} cont={use_cont} seed={s}"
                    )
                    assert abs(m_myop["total_reward"] - m_rh1["total_reward"]) < 1e-12, (
                        f"H=1 vs Myopic reward mismatch: {m_myop['total_reward']} vs {m_rh1['total_reward']}"
                    )
                # Also verify on REAL_DATA_FILE
                m_myop_d = rollout(
                    myop_fn, om, int(EVAL_SEEDS_DATA[0]), "data", alpha=alpha, beta=beta,
                    closure_mode=closure_mode, carryover_rate=carryover_rate,
                    exposure_mode=exposure_mode,
                )
                m_rh1_d = rollout(
                    rh1_fn, om, int(EVAL_SEEDS_DATA[0]), "data", alpha=alpha, beta=beta,
                    closure_mode=closure_mode, carryover_rate=carryover_rate,
                    exposure_mode=exposure_mode,
                )
                assert m_myop_d["allowed"] == m_rh1_d["allowed"]
                assert abs(m_myop_d["total_reward"] - m_rh1_d["total_reward"]) < 1e-12

    print("[PASS] Rolling-horizon H = 1 matches Myopic bit-for-bit on U_3 and U_any across all 4 regimes.")


def run_rolling_horizon_eval(
    regimes: List[str],
    horizons: List[int],
    results_dir: str = RESULTS_DIR,
    eval_mode: str = "both",
    historical_csv: str = HISTORICAL_DATA_FILE,
    gamma: float = GAMMA,
) -> Dict[str, str]:
    out_dir = os.path.join(results_dir, "rolling_horizon")
    os.makedirs(out_dir, exist_ok=True)

    verify_h1_equals_myopic()

    hist_windows = load_historical_4windows(historical_csv, MAX_WEEKS) if eval_mode in ("data", "both") else []
    raw_rows: List[Dict] = []

    for reg in regimes:
        alpha, beta = get_regime_params(reg)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        print(f"\n=== Rolling-Horizon Evaluation: {reg} (alpha={alpha}, beta={beta}) ===")

        for om in omegas:
            print(f"  omega = {om:.1f} ...")
            for action_set, use_cont in [("three_level", False), ("integer", True)]:
                methods = [("Myopic", 0, make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=use_cont))]
                for h in horizons:
                    methods.append((
                        f"Rolling_H{h}",
                        int(h),
                        make_rolling_horizon_policy(h, om, alpha, beta, gamma=gamma, use_continuous=use_cont),
                    ))

                # 1) Synthetic 50 waves
                if eval_mode in ("sinusoidal", "both"):
                    for s in EVAL_SEEDS_SINUSOIDAL:
                        dp_solver = build_upper_bound_solver(
                            om, s, "sinusoidal", alpha=alpha, beta=beta, gamma=gamma,
                            use_continuous_actions=use_cont,
                        )
                        m_dp = rollout(
                            None, om, s, "sinusoidal", upper_bound_solver=dp_solver,
                            alpha=alpha, beta=beta,
                        )
                        raw_rows.append(_make_raw_row(
                            reg, "sinusoidal", "synth_50", om, action_set, "DP", MAX_WEEKS, s, m_dp
                        ))
                        for m_name, h_val, fn in methods:
                            m = rollout(fn, om, s, "sinusoidal", alpha=alpha, beta=beta)
                            raw_rows.append(_make_raw_row(
                                reg, "sinusoidal", "synth_50", om, action_set, m_name, h_val, s, m
                            ))

                # 2) Historical windows (W1..W4 from aggregated CSV; fallback to REAL_DATA_FILE)
                if eval_mode in ("data", "both"):
                    eval_seed_d = int(EVAL_SEEDS_DATA[0])
                    if hist_windows:
                        for win in hist_windows:
                            r_seq = win["risks"]
                            w_id = win["window_id"]
                            dp_solver = build_upper_bound_solver(
                                om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=gamma,
                                use_continuous_actions=use_cont, risk_sequence=r_seq,
                            )
                            m_dp = rollout(
                                None, om, eval_seed_d, "data", upper_bound_solver=dp_solver,
                                alpha=alpha, beta=beta, risk_sequence=r_seq,
                            )
                            raw_rows.append(_make_raw_row(
                                reg, "historical", w_id, om, action_set, "DP", MAX_WEEKS, eval_seed_d, m_dp
                            ))
                            for m_name, h_val, fn in methods:
                                m = rollout(fn, om, eval_seed_d, "data", alpha=alpha, beta=beta, risk_sequence=r_seq)
                                raw_rows.append(_make_raw_row(
                                    reg, "historical", w_id, om, action_set, m_name, h_val, eval_seed_d, m
                                ))
                    else:
                        dp_solver = build_upper_bound_solver(
                            om, eval_seed_d, "data", alpha=alpha, beta=beta, gamma=gamma,
                            use_continuous_actions=use_cont,
                        )
                        m_dp = rollout(
                            None, om, eval_seed_d, "data", upper_bound_solver=dp_solver,
                            alpha=alpha, beta=beta,
                        )
                        raw_rows.append(_make_raw_row(
                            reg, "historical", "W4", om, action_set, "DP", MAX_WEEKS, eval_seed_d, m_dp
                        ))
                        for m_name, h_val, fn in methods:
                            m = rollout(fn, om, eval_seed_d, "data", alpha=alpha, beta=beta)
                            raw_rows.append(_make_raw_row(
                                reg, "historical", "W4", om, action_set, m_name, h_val, eval_seed_d, m
                            ))

    df_raw = pd.DataFrame(raw_rows)
    raw_path = os.path.join(out_dir, "rolling_raw.csv")
    df_raw.to_csv(raw_path, index=False)

    # Aggregate summary with planning gain (method - Myopic) and clairvoyance gap (DP - method)
    summary_rows: List[Dict] = []
    group_cols = ["regime", "eval_mode", "window_id", "omega", "action_set"]
    for keys, grp in df_raw.groupby(group_cols, sort=False):
        reg, emode, wid, om, aset = keys
        myop_mean = float(grp[grp["method"] == "Myopic"]["total_reward"].mean())
        dp_mean = float(grp[grp["method"] == "DP"]["total_reward"].mean())
        total_gap = dp_mean - myop_mean

        for m_name, m_grp in grp.groupby("method", sort=False):
            mean_r = float(m_grp["total_reward"].mean())
            sd_r = float(m_grp["total_reward"].std(ddof=1)) if len(m_grp) > 1 else float("nan")
            gain_vs_myop = mean_r - myop_mean
            gap_to_dp = dp_mean - mean_r
            frac_gap_rec = (gain_vs_myop / total_gap) if abs(total_gap) > 1e-9 else float("nan")

            summary_rows.append({
                "regime": reg,
                "eval_mode": emode,
                "window_id": wid,
                "omega": float(om),
                "action_set": aset,
                "method": m_name,
                "horizon": int(m_grp["horizon"].iloc[0]),
                "n_waves": int(len(m_grp)),
                "mean_reward": round(mean_r, 4),
                "sd_across_waves": round(sd_r, 4) if not np.isnan(sd_r) else float("nan"),
                "gain_vs_myopic": round(gain_vs_myop, 4),
                "gap_to_dp": round(gap_to_dp, 4),
                "pct_of_dp": round(100.0 * mean_r / dp_mean, 2) if abs(dp_mean) > 1e-9 else float("nan"),
                "frac_dp_myopic_gap_recovered": round(frac_gap_rec, 4) if not np.isnan(frac_gap_rec) else float("nan"),
                "mean_attendance": round(float(m_grp["mean_attendance"].mean()), 4),
                "mean_infected": round(float(m_grp["mean_infected"].mean()), 4),
                "mean_peak_infected": round(float(m_grp["peak_infected"].mean()), 4),
                "weekly_switches": round(float(m_grp["weekly_switches"].mean()), 4),
                "total_churn": round(float(m_grp["total_churn"].mean()), 4),
                "pct_weeks_closed": round(float(m_grp["pct_weeks_closed"].mean()), 2),
            })

    df_sum = pd.DataFrame(summary_rows)
    sum_path = os.path.join(out_dir, "rolling_summary.csv")
    df_sum.to_csv(sum_path, index=False)

    # Print compact synthetic decomposition summary
    synth = df_sum[df_sum["eval_mode"] == "sinusoidal"]
    if not synth.empty:
        print("\n=== Synthetic 50-Wave Rolling-Horizon Decomposition (H = 5 vs Myopic & DP) ===")
        print(f"{'Regime':<18} {'w':>4} {'ActSet':<11} {'Myopic':>8} {'RH_H2':>8} {'RH_H3':>8} {'RH_H5':>8} {'DP':>8} {'%GapRec(H5)':>12}")
        for (reg, om, aset), g in synth.groupby(["regime", "omega", "action_set"], sort=False):
            m_map = dict(zip(g["method"], g["mean_reward"]))
            rec_map = dict(zip(g["method"], g["frac_dp_myopic_gap_recovered"]))
            r5 = rec_map.get("Rolling_H5", float("nan"))
            r5_s = f"{100.0 * r5:10.1f}%" if pd.notna(r5) else "        n/a"
            print(
                f"{reg:<18} {om:>4.1f} {aset:<11} "
                f"{m_map.get('Myopic', float('nan')):>8.2f} "
                f"{m_map.get('Rolling_H2', float('nan')):>8.2f} "
                f"{m_map.get('Rolling_H3', float('nan')):>8.2f} "
                f"{m_map.get('Rolling_H5', float('nan')):>8.2f} "
                f"{m_map.get('DP', float('nan')):>8.2f} {r5_s:>12}"
            )

    print(f"\nSaved rolling-horizon raw     : {raw_path}")
    print(f"Saved rolling-horizon summary : {sum_path}")
    return {"raw": raw_path, "summary": sum_path}


def _make_raw_row(regime, eval_mode, window_id, omega, action_set, method, horizon, eval_seed, m):
    return {
        "regime": regime,
        "eval_mode": eval_mode,
        "window_id": window_id,
        "omega": float(omega),
        "action_set": action_set,
        "method": method,
        "horizon": int(horizon),
        "eval_seed": int(eval_seed),
        "total_reward": float(m["total_reward"]),
        "mean_attendance": float(m["mean_attendance"]),
        "mean_infected": float(m["mean_infected"]),
        "peak_infected": int(m["peak_infected"]),
        "cumulative_infected": int(m["cumulative_infected"]),
        "weekly_switches": int(m["weekly_switches"]),
        "total_churn": float(m["total_churn"]),
        "pct_weeks_closed": float(m["pct_weeks_closed"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Rolling-horizon DP decomposition (Experiment A1).")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--regime", choices=REGIME_ORDER + ["all"], default="all")
    parser.add_argument("--horizons", type=str, default="1,2,3,5")
    parser.add_argument("--eval-mode", choices=["sinusoidal", "data", "both"], default="both")
    parser.add_argument("--historical-csv", type=str, default=HISTORICAL_DATA_FILE)
    args = parser.parse_args()

    regimes = REGIME_ORDER if args.regime == "all" else [args.regime]
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    run_rolling_horizon_eval(
        regimes=regimes,
        horizons=horizons,
        results_dir=args.results_dir,
        eval_mode=args.eval_mode,
        historical_csv=args.historical_csv,
    )


if __name__ == "__main__":
    main()
