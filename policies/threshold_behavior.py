#!/usr/bin/env python3
"""
threshold_behavior.py — Critical-capacity and unit-amplification threshold data
for classroom occupancy control across all four transmission regimes.

Matches the exact infection dynamics, cap, and rounding rule in
campus_gym/envs/campus_gym_env.py (`estimate_infected_students`) and the
analytical critical-capacity rule (`make_cc_policy`) in evaluate.py:

    I_{t+1} = min(round(alpha * I_t * u_t + beta * c_t * u_t^2), u_t)

Critical capacity u_crit(c) (exact match to evaluate.py's Critical Capacity
baseline, defined at the single-case reference I_t = 1 where
alpha * u + beta * c * u^2 = 1):
    u_crit(c) = clip((-alpha + sqrt(alpha^2 + 4*beta*c)) / (2*beta*c), 0, N)
    (or clip(1 / alpha, 0, N) when beta * c <= 0).

Unit amplification index at fixed state (I_t, c) across u in [0, N]:
    A(u; I_t, c) = min(alpha * I_t * u + beta * c * u^2, u) / I_t
with threshold A = 1.0 separating the contraction ("below threshold", I_{t+1} < I_t)
and expansion ("above threshold", I_{t+1} >= I_t) operating regions.

Outputs:
    results/threshold_curves.npz
        Contains u_crit(c) over c in [0, 1] for all 4 regimes, unit
        amplification index arrays across u in [0, N] at (I_t = 20, c = 0.2),
        15-week implied u_crit(t) on weekly_risk_sample_b.csv for all 4
        regimes, the real 15-week community risk trace, and 4 representative
        synthetic sinusoidal risk traces drawn from EVAL_SEEDS_SINUSOIDAL.

Usage:
    python3 threshold_behavior.py
"""

import argparse
import json
import os
import sys
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from campus_gym.envs.campus_gym_env import (
    ClassroomGymEnv,
    estimate_infected_students,
)
from config import (
    EVAL_SEEDS_SINUSOIDAL,
    MAX_WEEKS,
    REAL_DATA_FILE,
    REGIMES,
    RESULTS_DIR,
    TOTAL_STUDENTS,
    get_regime_params,
)

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
AMP_FIXED_I = 20
AMP_FIXED_C = 0.2
N_RISK_GRID = 401
N_CAP_GRID = TOTAL_STUDENTS + 1  # integer grid 0..100


def critical_capacity(c_risk, alpha, beta, total_students=TOTAL_STUDENTS):
    """
    Analytical critical capacity u_crit(c) matching evaluate.py's make_cc_policy:
    positive root of beta * c * u^2 + alpha * u - 1 = 0, clipped to [0, N].
    When beta * c <= 1e-12, returns clip(1 / alpha, 0, N) (or N if alpha <= 0).
    """
    c_arr = np.asarray(c_risk, dtype=np.float64)
    scalar = c_arr.ndim == 0
    c_1d = np.atleast_1d(c_arr)

    out = np.empty_like(c_1d, dtype=np.float64)
    for idx, ci in enumerate(c_1d):
        bc = beta * float(ci)
        if bc <= 1e-12:
            val = (1.0 / alpha) if alpha > 1e-12 else float(total_students)
        else:
            disc = alpha * alpha + 4.0 * bc
            val = (-alpha + np.sqrt(disc)) / (2.0 * bc)
        out[idx] = float(np.clip(val, 0.0, float(total_students)))

    return float(out[0]) if scalar else out


def unit_amplification_index(u_grid, infected, c_risk, alpha, beta,
                             total_students=TOTAL_STUDENTS):
    """
    Compute both the smooth capped amplification index and exact simulator-rounded
    amplification index I_{t+1} / I_t at fixed (I_t, c) across u_grid in [0, N].

    Threshold = 1.0 separates "below threshold" (I_{t+1} < I_t) from
    "above threshold" (I_{t+1} >= I_t).
    """
    u_arr = np.asarray(u_grid, dtype=np.float64)
    if infected <= 0:
        raise ValueError("infected must be > 0 to define unit amplification index I_{t+1} / I_t.")

    raw = alpha * float(infected) * u_arr + beta * float(c_risk) * (u_arr ** 2)
    cap = np.minimum(u_arr, float(total_students))
    smooth_next = np.clip(raw, 0.0, cap)
    smooth_idx = smooth_next / float(infected)

    exact_next = np.array(
        [
            estimate_infected_students(
                current_infected=infected,
                allowed_students=float(u_val),
                community_risk=float(c_risk),
                total_students=total_students,
                alpha=alpha,
                beta=beta,
            )
            for u_val in u_arr
        ],
        dtype=np.float64,
    )
    exact_idx = exact_next / float(infected)
    return smooth_idx, exact_idx


def load_risk_trace(risk_type, seed, alpha, beta):
    """Extract the exact 15-week community risk trace from ClassroomGymEnv."""
    common = dict(
        total_students=TOTAL_STUDENTS,
        max_weeks=MAX_WEEKS,
        use_discrete_state=False,
        use_continuous_actions=True,
        omega=0.4,
        alpha=alpha,
        beta=beta,
        seed=seed,
        mode="eval",
    )
    if risk_type == "data":
        env = ClassroomGymEnv(community_risk_data_file=REAL_DATA_FILE, **common)
    else:
        env = ClassroomGymEnv(eval_risk_type="sinusoidal", **common)
    env.reset(seed=seed)
    return np.asarray(env.risk_pattern[:MAX_WEEKS], dtype=np.float64)


def select_representative_synth_seeds():
    """Choose 4 evenly spaced seeds from EVAL_SEEDS_SINUSOIDAL."""
    n = len(EVAL_SEEDS_SINUSOIDAL)
    indices = [0, n // 4, n // 2, (3 * n) // 4]
    return [int(EVAL_SEEDS_SINUSOIDAL[i]) for i in indices]


def build_threshold_dataset(output_path=None):
    if output_path is None:
        output_path = os.path.join(RESULTS_DIR, "threshold_curves.npz")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    c_grid = np.linspace(0.0, 1.0, N_RISK_GRID, dtype=np.float64)
    u_grid = np.linspace(0.0, float(TOTAL_STUDENTS), N_CAP_GRID, dtype=np.float64)
    weeks = np.arange(1, MAX_WEEKS + 1, dtype=np.int64)

    base_alpha, base_beta = get_regime_params("baseline")
    real_risk = load_risk_trace("data", int(EVAL_SEEDS_SINUSOIDAL[0]), base_alpha, base_beta)
    synth_seeds = select_representative_synth_seeds()
    synth_risks = np.stack(
        [load_risk_trace("sinusoidal", s, base_alpha, base_beta) for s in synth_seeds],
        axis=0,
    )

    arrays = {
        "c_grid": c_grid,
        "u_grid": u_grid,
        "weeks": weeks,
        "real_risk": real_risk,
        "synth_seeds": np.asarray(synth_seeds, dtype=np.int64),
        "synth_risks": synth_risks,
        "amp_fixed_I": np.int64(AMP_FIXED_I),
        "amp_fixed_c": np.float64(AMP_FIXED_C),
        "amp_threshold": np.float64(1.0),
    }

    regime_meta = {}
    for reg in REGIME_ORDER:
        alpha, beta = get_regime_params(reg)
        u_crit_c = critical_capacity(c_grid, alpha, beta, TOTAL_STUDENTS)
        u_crit_real = critical_capacity(real_risk, alpha, beta, TOTAL_STUDENTS)
        amp_smooth, amp_exact = unit_amplification_index(
            u_grid, AMP_FIXED_I, AMP_FIXED_C, alpha, beta, TOTAL_STUDENTS
        )

        # Threshold crossing u where smooth amplification index hits 1.0 at (I=20, c=0.2)
        above_mask = amp_smooth >= 1.0
        u_amp_cross = float(u_grid[np.argmax(above_mask)]) if np.any(above_mask) else float("nan")

        arrays[f"u_crit_{reg}"] = u_crit_c
        arrays[f"u_crit_real_{reg}"] = u_crit_real
        arrays[f"amp_index_{reg}"] = amp_smooth
        arrays[f"amp_index_exact_{reg}"] = amp_exact

        regime_meta[reg] = {
            "alpha_tilde": float(REGIMES[reg]["alpha_tilde"]),
            "beta_tilde": float(REGIMES[reg]["beta_tilde"]),
            "alpha": float(alpha),
            "beta": float(beta),
            "u_crit_c0": float(u_crit_c[0]),
            "u_crit_c02": float(critical_capacity(0.2, alpha, beta, TOTAL_STUDENTS)),
            "u_crit_c05": float(critical_capacity(0.5, alpha, beta, TOTAL_STUDENTS)),
            "u_crit_c1": float(u_crit_c[-1]),
            "amp_threshold_u_at_I20_c02": u_amp_cross,
        }

    meta = {
        "regimes": REGIME_ORDER,
        "regime_params": regime_meta,
        "total_students": int(TOTAL_STUDENTS),
        "max_weeks": int(MAX_WEEKS),
        "real_data_file": REAL_DATA_FILE,
        "synth_seeds": synth_seeds,
        "u_crit_definition": (
            "Single-case critical capacity matching evaluate.py make_cc_policy: "
            "positive root of alpha * u + beta * c * u^2 = 1 clipped to [0, N] "
            "(evaluated at I_t = 1 reference; independent of I_t)."
        ),
        "amp_index_definition": (
            "Unit amplification index A(u; I_t, c) = min(alpha * I_t * u + beta * c * u^2, u) / I_t "
            "evaluated at fixed I_t = 20, c = 0.2. Threshold A = 1.0 separates "
            "'below threshold' (contraction, I_{t+1} < I_t) from 'above threshold' "
            "(expansion, I_{t+1} >= I_t)."
        ),
        "amp_fixed_I": int(AMP_FIXED_I),
        "amp_fixed_c": float(AMP_FIXED_C),
        "amp_threshold": 1.0,
    }
    arrays["meta_json"] = np.array(json.dumps(meta, indent=2))

    np.savez_compressed(output_path, **arrays)
    return output_path, meta


def main():
    parser = argparse.ArgumentParser(description="Generate threshold & risk trace dataset.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()

    out_path, meta = build_threshold_dataset(os.path.join(args.results_dir, "threshold_curves.npz"))
    print(f"Saved threshold dataset: {out_path}")
    print(f"Horizon: {meta['max_weeks']} weeks | Total students: {meta['total_students']}")
    print(f"Real risk trace: {meta['real_data_file']} | Synthetic seeds: {meta['synth_seeds']}")
    print("\nRegime critical-capacity summary (u_crit(c) clipped to [0, N]):")
    print(f"  {'Regime':<18} {'(a~, b~)':<12} {'c=0.0':>7} {'c=0.2':>7} {'c=0.5':>7} {'c=1.0':>7} {'u(A=1)@I=20,c=0.2':>19}")
    for reg in REGIME_ORDER:
        rp = meta["regime_params"][reg]
        ab = f"({rp['alpha_tilde']:g}, {rp['beta_tilde']:g})"
        uc = rp["amp_threshold_u_at_I20_c02"]
        uc_str = f"{uc:6.1f}" if not np.isnan(uc) else "  none"
        print(
            f"  {reg:<18} {ab:<12} {rp['u_crit_c0']:>7.1f} {rp['u_crit_c02']:>7.1f} "
            f"{rp['u_crit_c05']:>7.1f} {rp['u_crit_c1']:>7.1f} {uc_str:>19}"
        )


if __name__ == "__main__":
    main()
