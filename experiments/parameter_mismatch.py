#!/usr/bin/env python3
"""
parameter_mismatch.py — Part C: Parameter mismatch robustness test.

Evaluates policies designed for nominal (alpha_nom, beta_nom) when the true
classroom environment uses scaled parameters:
  - unchanged:  (1.0 * alpha_nom, 1.0 * beta_nom)
  - alpha_only: multiplier in {0.5, 0.75, 1.25, 1.5} on alpha only
  - beta_only:  multiplier in {0.5, 0.75, 1.25, 1.5} on beta only
  - both:       multiplier in {0.5, 0.75, 1.25, 1.5} on both alpha and beta

Policies designed for nominal parameters (no retraining):
  ddqn_replay, ppo_discrete, ppo_continuous (all 10 seeds),
  Myopic (U_3), Myopic (U_any), Critical Capacity,
  Rolling_H5 (U_3), Rolling_H5 (U_any).

References that know the true parameters:
  True_Rolling_H5 (U_3), True_Rolling_H5 (U_any),
  True_DP (U_3), True_DP (U_any).

Saves results under <results_dir>/parameter_mismatch/:
  - mismatch_summary.csv
  - mismatch_paired_contrasts.csv
  - mismatch_unchanged_check.csv

Usage:
    python3 parameter_mismatch.py --results-dir results_final --workers 8
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

from config import (
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    OMEGA_VALUES,
    RESULTS_DIR,
    get_regime_params,
)
from experiments.evaluate import (
    build_upper_bound_solver,
    load_multi_checkpoints,
    make_cc_policy,
    make_myopic_policy,
    rollout,
)
from experiments.paired_stats_and_compliance import classify_table9_l_vs_m, paired_bootstrap_diff_ci
from policies.rolling_horizon_policy import make_rolling_horizon_policy

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
ACTIVE_AGENTS = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]

MISMATCH_SPECS: List[Tuple[str, float, float, float]] = [
    # (axis_name, label_multiplier, alpha_mult, beta_mult)
    ("unchanged", 1.0, 1.0, 1.0),
    ("alpha_only", 0.5, 0.5, 1.0),
    ("alpha_only", 0.75, 0.75, 1.0),
    ("alpha_only", 1.25, 1.25, 1.0),
    ("alpha_only", 1.5, 1.5, 1.0),
    ("beta_only", 0.5, 1.0, 0.5),
    ("beta_only", 0.75, 1.0, 0.75),
    ("beta_only", 1.25, 1.0, 1.25),
    ("beta_only", 1.5, 1.0, 1.5),
    ("both", 0.5, 0.5, 0.5),
    ("both", 0.75, 0.75, 0.75),
    ("both", 1.25, 1.25, 1.25),
    ("both", 1.5, 1.5, 1.5),
]

CONTRAST_PAIRS: List[Tuple[str, str]] = [
    ("ppo_discrete", "Rolling_H5 (U_3)"),
    ("ppo_continuous", "Rolling_H5 (U_any)"),
    ("ppo_discrete", "Myopic (U_3)"),
    ("ppo_continuous", "Myopic (U_any)"),
]


def _marginal_bootstrap_ci(mat: np.ndarray, n_boot: int = 10_000, seed: int = 123) -> Tuple[float, float]:
    mat = np.atleast_2d(np.asarray(mat, dtype=np.float64))
    K, W = mat.shape
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    pos = 0
    chunk = 2000
    while pos < n_boot:
        c = min(chunk, n_boot - pos)
        w_idx = rng.integers(0, W, size=(c, W))
        if K == 1:
            boots[pos:pos + c] = mat[0, w_idx].mean(axis=1)
        else:
            rw = mat[:, w_idx].mean(axis=2)
            r_idx = rng.integers(0, K, size=(c, K))
            boots[pos:pos + c] = rw[r_idx, np.arange(c)[:, None]].mean(axis=1)
        pos += c
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _eval_single_cell(
    regime: str,
    omega: float,
    results_dir: str,
    n_boot: int,
) -> Tuple[List[Dict], List[Dict]]:
    torch.set_num_threads(1)
    eval_seeds = list(EVAL_SEEDS_SINUSOIDAL)
    W = len(eval_seeds)
    alpha_nom, beta_nom = get_regime_params(regime)

    # Load nominal learned checkpoints once per (regime, omega)
    ckpts_by_agent = {
        tag: load_multi_checkpoints(regime, tag, omega, results_dir=results_dir)
        for tag in ACTIVE_AGENTS
    }

    # Build nominal deterministic controllers once per (regime, omega)
    nom_det_fns = {
        "Myopic (U_3)": make_myopic_policy(omega, alpha=alpha_nom, beta=beta_nom, use_continuous=False),
        "Myopic (U_any)": make_myopic_policy(omega, alpha=alpha_nom, beta=beta_nom, use_continuous=True),
        "Critical Capacity": make_cc_policy(alpha=alpha_nom, beta=beta_nom),
        "Rolling_H5 (U_3)": make_rolling_horizon_policy(5, omega, alpha_nom, beta_nom, gamma=GAMMA, use_continuous=False),
        "Rolling_H5 (U_any)": make_rolling_horizon_policy(5, omega, alpha_nom, beta_nom, gamma=GAMMA, use_continuous=True),
    }

    summary_rows: List[Dict] = []
    contrast_rows: List[Dict] = []

    for mi, (axis_name, mult_lbl, a_mult, b_mult) in enumerate(MISMATCH_SPECS):
        alpha_true = float(alpha_nom * a_mult)
        beta_true = float(beta_nom * b_mult)

        # True-parameter references
        true_rh3 = make_rolling_horizon_policy(5, omega, alpha_true, beta_true, gamma=GAMMA, use_continuous=False)
        true_rha = make_rolling_horizon_policy(5, omega, alpha_true, beta_true, gamma=GAMMA, use_continuous=True)
        true_dp3_solvers = {
            s: build_upper_bound_solver(omega, s, "sinusoidal", alpha=alpha_true, beta=beta_true, gamma=GAMMA, use_continuous_actions=False)
            for s in eval_seeds
        }
        true_dpa_solvers = {
            s: build_upper_bound_solver(omega, s, "sinusoidal", alpha=alpha_true, beta=beta_true, gamma=GAMMA, use_continuous_actions=True)
            for s in eval_seeds
        }

        cell_res: Dict[str, Dict[str, np.ndarray]] = {}

        # 1) Deterministic policies (nominal + true references)
        det_all = [
            ("Myopic (U_3)", "nominal", nom_det_fns["Myopic (U_3)"], None),
            ("Myopic (U_any)", "nominal", nom_det_fns["Myopic (U_any)"], None),
            ("Critical Capacity", "nominal", nom_det_fns["Critical Capacity"], None),
            ("Rolling_H5 (U_3)", "nominal", nom_det_fns["Rolling_H5 (U_3)"], None),
            ("Rolling_H5 (U_any)", "nominal", nom_det_fns["Rolling_H5 (U_any)"], None),
            ("True_Rolling_H5 (U_3)", "true_param", true_rh3, None),
            ("True_Rolling_H5 (U_any)", "true_param", true_rha, None),
            ("True_DP (U_3)", "true_param", None, true_dp3_solvers),
            ("True_DP (U_any)", "true_param", None, true_dpa_solvers),
        ]
        for mname, param_src, fn, sv_map in det_all:
            rew = np.zeros((1, W), dtype=np.float64)
            att = np.zeros((1, W), dtype=np.float64)
            inf = np.zeros((1, W), dtype=np.float64)
            pk = np.zeros((1, W), dtype=np.float64)
            cl = np.zeros((1, W), dtype=np.float64)
            for wi, s in enumerate(eval_seeds):
                m = rollout(
                    policy_fn=fn,
                    omega=omega,
                    seed=s,
                    risk_type="sinusoidal",
                    upper_bound_solver=sv_map[s] if sv_map is not None else None,
                    alpha=alpha_true,
                    beta=beta_true,
                )
                rew[0, wi] = m["total_reward"]
                att[0, wi] = m["mean_attendance"]
                inf[0, wi] = m["mean_infected"]
                pk[0, wi] = m["peak_infected"]
                cl[0, wi] = m["pct_weeks_closed"]
            cell_res[mname] = {
                "param_source": param_src,
                "rewards": rew, "att": att, "inf": inf, "pk": pk, "cl": cl,
            }

        # 2) Learned agents (all 10 seeds trained on nominal parameters)
        for tag in ACTIVE_AGENTS:
            ckpts = ckpts_by_agent[tag]
            K = len(ckpts)
            rew = np.zeros((K, W), dtype=np.float64)
            att = np.zeros((K, W), dtype=np.float64)
            inf = np.zeros((K, W), dtype=np.float64)
            pk = np.zeros((K, W), dtype=np.float64)
            cl = np.zeros((K, W), dtype=np.float64)
            for ki, ck in enumerate(ckpts):
                pfn = ck["policy_fn"]
                for wi, s in enumerate(eval_seeds):
                    m = rollout(
                        policy_fn=pfn,
                        omega=omega,
                        seed=s,
                        risk_type="sinusoidal",
                        alpha=alpha_true,
                        beta=beta_true,
                    )
                    rew[ki, wi] = m["total_reward"]
                    att[ki, wi] = m["mean_attendance"]
                    inf[ki, wi] = m["mean_infected"]
                    pk[ki, wi] = m["peak_infected"]
                    cl[ki, wi] = m["pct_weeks_closed"]
            cell_res[tag] = {
                "param_source": "nominal",
                "rewards": rew, "att": att, "inf": inf, "pk": pk, "cl": cl,
            }

        true_dp_any_mean = float(cell_res["True_DP (U_any)"]["rewards"].mean())
        delta_true = float(max(0.02 * abs(true_dp_any_mean), 2.0))

        # Summary rows
        for ai, (mname, dat) in enumerate(cell_res.items()):
            rew_m = dat["rewards"]
            mean_r = float(rew_m.mean())
            lo_r, hi_r = _marginal_bootstrap_ci(rew_m, n_boot=n_boot, seed=7000 + mi * 30 + ai)
            pct_dp = (100.0 * mean_r / true_dp_any_mean) if abs(true_dp_any_mean) > 1e-9 else float("nan")
            summary_rows.append({
                "regime": regime,
                "omega": float(omega),
                "mismatch_axis": axis_name,
                "multiplier": float(mult_lbl),
                "alpha_mult": float(a_mult),
                "beta_mult": float(b_mult),
                "alpha_nom": alpha_nom,
                "beta_nom": beta_nom,
                "alpha_true": alpha_true,
                "beta_true": beta_true,
                "agent": mname,
                "param_source": dat["param_source"],
                "n_checkpoints": int(rew_m.shape[0]),
                "mean_reward": round(mean_r, 4),
                "ci95_lo": round(lo_r, 4),
                "ci95_hi": round(hi_r, 4),
                "pct_of_true_dp_any": round(pct_dp, 2),
                "mean_attendance": round(float(dat["att"].mean()), 4),
                "mean_infected": round(float(dat["inf"].mean()), 4),
                "mean_peak_infected": round(float(dat["pk"].mean()), 4),
                "pct_weeks_closed": round(float(dat["cl"].mean()), 2),
                "true_dp_any_mean": round(true_dp_any_mean, 4),
                "delta_true": round(delta_true, 4),
            })

        # Paired contrasts (nominal PPO vs nominal Rolling_H5 / nominal Myopic, delta from True_DP_any)
        for ci, (ma, mb) in enumerate(CONTRAST_PAIRS):
            res = paired_bootstrap_diff_ci(
                cell_res[ma]["rewards"], cell_res[mb]["rewards"],
                n_boot=n_boot, seed=9000 + mi * 10 + ci,
            )
            lbl, pref = classify_table9_l_vs_m(res["mean_diff"], res["ci95_lo"], res["ci95_hi"], delta_true)
            pref_name = ma if pref == "L" else (mb if pref == "M" else "inconclusive")
            contrast_rows.append({
                "regime": regime,
                "omega": float(omega),
                "mismatch_axis": axis_name,
                "multiplier": float(mult_lbl),
                "alpha_mult": float(a_mult),
                "beta_mult": float(b_mult),
                "contrast": f"{ma} - {mb}",
                "method_a": ma,
                "method_b": mb,
                "true_dp_any_mean": round(true_dp_any_mean, 4),
                "delta_true": round(delta_true, 4),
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

    return summary_rows, contrast_rows


def verify_unchanged_against_main(df_sum: pd.DataFrame, results_dir: str, out_dir: str) -> None:
    """Verify the unchanged (1.0, 1.0) mismatch configuration reproduces main synthetic rewards."""
    rh_sum = pd.read_csv(os.path.join(results_dir, "rolling_horizon", "rolling_summary.csv"))
    rh_s = rh_sum[rh_sum["eval_mode"] == "sinusoidal"]
    unc = df_sum[df_sum["mismatch_axis"] == "unchanged"]

    check_rows: List[Dict] = []
    max_err = 0.0
    for reg in REGIME_ORDER:
        sp = pd.read_csv(os.path.join(results_dir, reg, "eval_pilot_sinusoidal", "summary_pilot.csv"))
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for om in omegas:
            u_cell = unc[(unc["regime"] == reg) & (np.isclose(unc["omega"], om))].set_index("agent")
            sp_cell = sp[np.isclose(sp["omega"], om)].set_index("agent")
            rh_cell = rh_s[(rh_s["regime"] == reg) & (np.isclose(rh_s["omega"], om))]

            refs = {
                "ddqn_replay": float(sp_cell.loc["ddqn_replay", "mean_reward"]),
                "ppo_discrete": float(sp_cell.loc["ppo_discrete", "mean_reward"]),
                "ppo_continuous": float(sp_cell.loc["ppo_continuous", "mean_reward"]),
                "Critical Capacity": float(sp_cell.loc["Critical Capacity", "mean_reward"]),
                "Myopic (U_3)": float(rh_cell[(rh_cell["action_set"] == "three_level") & (rh_cell["method"] == "Myopic")]["mean_reward"].iloc[0]),
                "Myopic (U_any)": float(rh_cell[(rh_cell["action_set"] == "integer") & (rh_cell["method"] == "Myopic")]["mean_reward"].iloc[0]),
                "Rolling_H5 (U_3)": float(rh_cell[(rh_cell["action_set"] == "three_level") & (rh_cell["method"] == "Rolling_H5")]["mean_reward"].iloc[0]),
                "Rolling_H5 (U_any)": float(rh_cell[(rh_cell["action_set"] == "integer") & (rh_cell["method"] == "Rolling_H5")]["mean_reward"].iloc[0]),
                "True_DP (U_3)": float(rh_cell[(rh_cell["action_set"] == "three_level") & (rh_cell["method"] == "DP")]["mean_reward"].iloc[0]),
                "True_DP (U_any)": float(rh_cell[(rh_cell["action_set"] == "integer") & (rh_cell["method"] == "DP")]["mean_reward"].iloc[0]),
            }
            for ag, ref_v in refs.items():
                got_v = float(u_cell.loc[ag, "mean_reward"])
                err = abs(got_v - ref_v)
                max_err = max(max_err, err)
                check_rows.append({
                    "regime": reg, "omega": om, "agent": ag,
                    "unchanged_mean": round(got_v, 4), "main_mean": round(ref_v, 4),
                    "abs_diff": round(err, 6), "pass": bool(err < 1e-3),
                })

    chk_df = pd.DataFrame(check_rows)
    chk_path = os.path.join(out_dir, "mismatch_unchanged_check.csv")
    chk_df.to_csv(chk_path, index=False)
    print(f"Saved unchanged verification check: {chk_path} (max |diff| = {max_err:.6f})")
    assert max_err < 1e-3, f"Unchanged mismatch check failed! max_err = {max_err}"
    print("[PASS] Unchanged configuration reproduces all main synthetic rewards.")


def main():
    parser = argparse.ArgumentParser(description="Part C: Parameter mismatch test across all 15 cases.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, "parameter_mismatch")
    os.makedirs(out_dir, exist_ok=True)

    cells: List[Tuple[str, float]] = []
    for reg in REGIME_ORDER:
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for om in omegas:
            cells.append((reg, om))

    t0 = time.time()
    all_sum: List[Dict] = []
    all_con: List[Dict] = []

    print(f"Running parameter mismatch across {len(cells)} cells x {len(MISMATCH_SPECS)} configs (workers={args.workers})...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {
            ex.submit(_eval_single_cell, reg, om, args.results_dir, args.n_boot): (reg, om)
            for reg, om in cells
        }
        for fut in as_completed(fut_map):
            reg, om = fut_map[fut]
            s_rows, c_rows = fut.result()
            all_sum.extend(s_rows)
            all_con.extend(c_rows)
            print(f"  Completed {reg:18s} omega={om:.1f} ({time.time() - t0:.1f}s elapsed)")

    # Sort deterministically
    reg_rank = {r: i for i, r in enumerate(REGIME_ORDER)}
    axis_rank = {"unchanged": 0, "alpha_only": 1, "beta_only": 2, "both": 3}

    df_sum = pd.DataFrame(all_sum)
    df_sum["_rr"] = df_sum["regime"].map(reg_rank)
    df_sum["_ar"] = df_sum["mismatch_axis"].map(axis_rank)
    df_sum = df_sum.sort_values(["_rr", "omega", "_ar", "multiplier", "agent"]).drop(columns=["_rr", "_ar"])

    df_con = pd.DataFrame(all_con)
    df_con["_rr"] = df_con["regime"].map(reg_rank)
    df_con["_ar"] = df_con["mismatch_axis"].map(axis_rank)
    df_con = df_con.sort_values(["_rr", "omega", "_ar", "multiplier", "contrast"]).drop(columns=["_rr", "_ar"])

    p_sum = os.path.join(out_dir, "mismatch_summary.csv")
    p_con = os.path.join(out_dir, "mismatch_paired_contrasts.csv")
    df_sum.to_csv(p_sum, index=False)
    df_con.to_csv(p_con, index=False)
    print(f"\nSaved Part C summary   : {p_sum}")
    print(f"Saved Part C contrasts : {p_con}")

    verify_unchanged_against_main(df_sum, args.results_dir, out_dir)
    print(f"Part C parameter mismatch completed in {(time.time() - t0) / 60.0:.2f} min.")


if __name__ == "__main__":
    main()
