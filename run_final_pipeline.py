#!/usr/bin/env python3
"""
run_final_pipeline.py — Single-command entry point to run the agents, tune
hyperparameters, and reproduce all experiments, figures, and LaTeX tables for:

  "Deep Reinforcement Learning for Safe Classroom Occupancy Decisions during Epidemics"
  (E. Ondula and B. Krishnamachari, IEEE Access)

Modes (--mode):
  quick     : Consistency tests + fast 1-seed, 200-episode demo of all 3 DRL agents
              on baseline (omega = 0.4) into results_quick/ (~1-2 min).
  tune      : 10-seed cross-regime learning-rate tuning only (Double DQN, PPO Discrete,
              PPO Continuous, plus optional 101-level PPO).
  main      : Main paper pipeline — consistency tests, 10-seed tuning, 10-seed full
              4,000-episode training across all 4 settings (15 cases), evaluation,
              reporting-error sweep, policy analysis, rolling-horizon controller,
              paired bootstrap & limits, controller comparisons, parameter mismatch,
              and publication figures/tables.
  full      : Complete paper reproduction (default) — runs `main` plus all sensitivity
              and ablation studies (101-level PPO & shared-LR check, weeks-left &
              previous-risk inputs, 2x2 persistence x linear exposure frozen &
              retrained) and exports all figures and LaTeX tables.
  eval-only : Skip tuning and training; regenerate all evaluations, paired statistics,
              figures, and LaTeX tables from existing checkpoints.

All training and tuning stages support safe resume (completed runs are skipped
unless --force-tune or --force-train is passed).

Examples:
    python run_final_pipeline.py --mode quick
    python run_final_pipeline.py --mode full --workers 8
    python run_final_pipeline.py --mode main --workers 8 --skip-tune
    python run_final_pipeline.py --mode eval-only --workers 8
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from typing import List

from config import MAX_EPISODES, VAL_REFS_FILE

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]


def _fmt_elapsed(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _run_cmd(cmd: List[str], label: str, single_thread_blas: bool = True) -> None:
    print("\n" + "=" * 92)
    print(f"[STAGE] {label}")
    print(f"[CMD]   {' '.join(cmd)}")
    print("=" * 92, flush=True)
    env = os.environ.copy()
    if single_thread_blas:
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env)
    print(f"[DONE]  {label} ({_fmt_elapsed(time.time() - t0)})", flush=True)


def run_quick_demo(py: str, quick_dir: str, workers: int) -> None:
    os.makedirs(quick_dir, exist_ok=True)
    _run_cmd([py, "tests/test_env_consistency.py"], "Quick 1/3 — Environment, DP & Tie-Breaking Consistency Tests")
    for ag_name, script, lr in [
        ("ddqn_replay", "agents/double_dqn.py", "0.001"),
        ("ppo_discrete", "agents/ppo_agent.py", "0.003"),
        ("ppo_continuous", "agents/ppo_continuous_new.py", "0.01"),
    ]:
        _run_cmd(
            [
                py, script,
                "--stage", "train",
                "--regime", "baseline",
                "--omega", "0.4",
                "--lr", lr,
                "--num-runs", "1",
                "--max-episodes", "200",
                "--no-early-stop",
                "--workers", str(max(1, min(workers, 2))),
                "--results-dir", quick_dir,
            ],
            f"Quick 2/3 — Demo Training {ag_name} (baseline omega=0.4, 1 seed, 200 episodes)",
        )
    _run_cmd(
        [
            py, "experiments/evaluate.py",
            "--pilot",
            "--regime", "baseline",
            "--omega", "0.4",
            "--eval-mode", "both",
            "--results-dir", quick_dir,
        ],
        "Quick 3/3 — Evaluate Demo Agents on Synthetic & Historical Risk",
    )


def run_tuning(py: str, rdir: str, args) -> None:
    tune_scripts = [
        ("ddqn_replay", "agents/double_dqn.py", None),
        ("ppo_discrete", "agents/ppo_agent.py", None),
        ("ppo_continuous", "agents/ppo_continuous_new.py", "0.0003,0.001,0.003,0.01,0.02"),
    ]
    for ag_name, script, lrs_override in tune_scripts:
        cmd = [
            py, script,
            "--stage", "tune",
            "--num-tune-seeds", str(args.num_tune_seeds),
            "--max-episodes", str(args.max_episodes),
            "--workers", str(args.workers),
            "--results-dir", rdir,
        ]
        if lrs_override:
            cmd.extend(["--lrs", lrs_override])
        if args.force_tune:
            cmd.append("--force-tune")
        _run_cmd(cmd, f"Stage 1 — Tuning {ag_name} ({args.num_tune_seeds} seeds x 9 tuning cases)")


def run_training(py: str, rdir: str, args) -> None:
    train_scripts = [
        ("ddqn_replay", "agents/double_dqn.py"),
        ("ppo_discrete", "agents/ppo_agent.py"),
        ("ppo_continuous", "agents/ppo_continuous_new.py"),
    ]
    for reg in REGIME_ORDER:
        for ag_name, script in train_scripts:
            cmd = [
                py, script,
                "--stage", "train",
                "--regime", reg,
                "--lr-mode", args.lr_mode,
                "--tuning-dir", os.path.join(rdir, "tuning"),
                "--num-runs", str(args.num_train_seeds),
                "--max-episodes", str(args.max_episodes),
                "--no-early-stop",
                "--workers", str(args.workers),
                "--results-dir", rdir,
            ]
            if args.force_train:
                cmd.append("--force-train")
            _run_cmd(
                cmd,
                f"Stage 2 — Training {ag_name} on {reg} "
                f"({args.num_train_seeds} seeds, {args.max_episodes} episodes)",
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-command reproduction pipeline for Safe Classroom Occupancy DRL."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "tune", "main", "full", "eval-only"],
        default="full",
        help="Execution preset: quick | tune | main | full (default) | eval-only.",
    )
    parser.add_argument("--results-dir", type=str, default="results_final",
                        help="Output root for main suite (default: results_final).")
    parser.add_argument("--sens-dir", type=str, default="results_final_sensitivity",
                        help="Output root for ablation & 2x2 sensitivity suite (default: results_final_sensitivity).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel CPU workers for tuning, training & mismatch tests (default: 4).")
    parser.add_argument("--num-tune-seeds", type=int, default=10,
                        help="Tuning seeds per (case, LR) (default: 10).")
    parser.add_argument("--num-train-seeds", type=int, default=10,
                        help="Training seeds per (regime, agent, omega) (default: 10).")
    parser.add_argument("--max-episodes", type=int, default=MAX_EPISODES,
                        help="Training episodes per run (default: 4000 = 60,000 steps).")
    parser.add_argument("--lr-mode", choices=["shared", "per-omega"], default="shared",
                        help="Shared cross-regime LR (default) or per-omega LR.")
    parser.add_argument("--force-tune", action="store_true", default=False)
    parser.add_argument("--force-train", action="store_true", default=False)
    parser.add_argument("--skip-tune", action="store_true", default=False)
    parser.add_argument("--skip-train", action="store_true", default=False)
    parser.add_argument("--skip-mismatch", action="store_true", default=False,
                        help="Skip Part C parameter mismatch sweep.")
    args = parser.parse_args()

    py = sys.executable
    t_all = time.time()

    if args.mode == "quick":
        run_quick_demo(py, "results_quick", args.workers)
        print(f"\nQUICK DEMO COMPLETE in {_fmt_elapsed(time.time() - t_all)} — outputs in results_quick/")
        return

    rdir = args.results_dir
    sdir = args.sens_dir
    os.makedirs(rdir, exist_ok=True)

    print("=" * 92)
    print(f"SAFE CLASSROOM OCCUPANCY DRL PIPELINE  (mode={args.mode})")
    print("=" * 92)
    print(f"  Python          : {py}")
    print(f"  Main results    : {rdir}/")
    print(f"  Sensitivity dir : {sdir}/")
    print(f"  Workers         : {args.workers}")
    print(f"  Seeds (tune/tr) : {args.num_tune_seeds} / {args.num_train_seeds} ({args.max_episodes} episodes)")
    print("=" * 92, flush=True)

    # Stage 0: Consistency checks, validation references, threshold curves
    _run_cmd([py, "tests/test_env_consistency.py"], "Stage 0a — Environment, DP & Tie-Breaking Consistency Tests")
    if not os.path.exists(VAL_REFS_FILE):
        _run_cmd(
            [py, "policies/optimal_dp_policy.py", "--val-refs", "--include-severe"],
            "Stage 0b — Compute Validation Reference Cache (val_refs.json)",
        )
    dst_refs = os.path.join(rdir, "val_refs.json")
    if os.path.exists(VAL_REFS_FILE) and os.path.abspath(VAL_REFS_FILE) != os.path.abspath(dst_refs):
        shutil.copy2(VAL_REFS_FILE, dst_refs)
    _run_cmd(
        [py, "policies/threshold_behavior.py", "--results-dir", rdir],
        "Stage 0c — Critical Capacity Curves & Risk Traces",
    )

    if args.mode == "tune":
        run_tuning(py, rdir, args)
        print(f"\nTUNING COMPLETE in {_fmt_elapsed(time.time() - t_all)} — saved under {rdir}/tuning/")
        return

    # Stage 1 & 2: Tuning & Training (main / full)
    if args.mode in ("main", "full"):
        if not args.skip_tune:
            run_tuning(py, rdir, args)
        if not args.skip_train:
            run_training(py, rdir, args)

    # Stage 3: Main Evaluation, Reporting-Error Sweep & Policy Structure Analysis
    _run_cmd(
        [
            py, "experiments/evaluate.py",
            "--pilot", "--noise-sweep",
            "--regime", "all",
            "--eval-mode", "both",
            "--results-dir", rdir,
        ],
        "Stage 3a — Multi-Checkpoint Evaluation & Reporting-Error Sweep (all 4 settings)",
    )
    _run_cmd(
        [py, "experiments/analyze_policies.py", "--regime", "all", "--results-dir", rdir],
        "Stage 3b — Policy Maps, Spearman Correlations, Constant Slices & Visited-State Audit",
    )

    # Stage 4: Rolling-Horizon Controller, Paired Bootstrap, Limits, I0 & Historical Windows
    _run_cmd(
        [py, "policies/rolling_horizon_policy.py", "--results-dir", rdir, "--regime", "all"],
        "Stage 4a — Rolling-Horizon Controller (H = 1, 2, 3, 5; U_3 & U_any)",
    )
    _run_cmd(
        [py, "experiments/paired_stats_and_compliance.py", "--results-dir", rdir, "--regime", "all"],
        "Stage 4b — Paired Bootstrap CIs, Recommendations, Limits, I0 Sweep & 4 Historical Windows",
    )

    # Stage 5: Sensitivity & Ablation Studies (full or eval-only if sensitivity checkpoints exist)
    if args.mode == "full":
        os.makedirs(sdir, exist_ok=True)
        _run_cmd(
            [
                py, "experiments/run_sensitivity_suite.py",
                "--stage", "phase2",
                "--baseline-dir", rdir,
                "--out-dir", sdir,
                "--workers", str(args.workers),
                "--num-runs", str(args.num_train_seeds),
                "--num-tune-seeds", str(args.num_tune_seeds),
                "--max-episodes", str(args.max_episodes),
            ],
            "Stage 5a — Ablations: 101-Level PPO, Shared-LR Check, Weeks-Left & Previous-Risk Inputs",
        )
        _run_cmd(
            [
                py, "experiments/run_sensitivity_suite.py",
                "--stage", "phase3",
                "--baseline-dir", rdir,
                "--out-dir", sdir,
                "--workers", str(args.workers),
                "--num-runs-phase3", str(args.num_train_seeds),
                "--max-episodes", str(args.max_episodes),
            ],
            "Stage 5b — 2x2 Infection-Model Sensitivity (Persistence x Linear Exposure, Frozen + Retrained)",
        )
    elif args.mode == "eval-only" and os.path.isdir(sdir):
        for stg, lbl in [
            ("eval-phase2", "Stage 5a — Re-evaluate Ablation Checkpoints (101-level, Time, Lagged)"),
            ("c1-frozen", "Stage 5b — Re-evaluate Frozen Policies on 2x2 Infection Models"),
            ("eval-phase3", "Stage 5c — Re-evaluate Retrained Checkpoints on 2x2 Infection Models"),
        ]:
            _run_cmd(
                [py, "experiments/run_sensitivity_suite.py", "--stage", stg, "--baseline-dir", rdir, "--out-dir", sdir],
                lbl,
            )

    # Stage 6: Controller Comparisons (incl. time-aware PPO & stationary controller) & Parameter Mismatch
    if os.path.isdir(os.path.join(sdir, "b2_obs_time")):
        _run_cmd(
            [py, "experiments/controller_comparison.py", "--results-dir", rdir, "--sens-dir", sdir],
            "Stage 6a — Controller Contrasts, Time-Aware PPO vs. Controller & Stationary Cost",
        )
    if not args.skip_mismatch:
        _run_cmd(
            [py, "experiments/parameter_mismatch.py", "--results-dir", rdir, "--workers", str(args.workers)],
            "Stage 6b — Wrong Transmission Parameters Sweep (0.5x to 1.5x)",
        )

    # Stage 7: Publication Figures & Booktabs LaTeX Tables
    _run_cmd(
        [py, "reporting/generate_paper_figures.py", "--results-dir", rdir],
        "Stage 7a — Core Paper Figures (PNG + Vector PDF)",
    )
    _run_cmd(
        [py, "reporting/export_latex_tables.py", "--results-dir", rdir],
        "Stage 7b — Core LaTeX Tables",
    )
    _run_cmd(
        [py, "reporting/export_revision_artifacts.py", "--baseline-dir", rdir, "--sens-dir", sdir],
        "Stage 7c — Extended Figures & LaTeX Tables (Rolling-Horizon, Historical, Ablations, 2x2)",
    )

    print("\n" + "=" * 92)
    print(f"PIPELINE COMPLETE in {_fmt_elapsed(time.time() - t_all)}")
    print(f"  Main outputs      : {rdir}/")
    print(f"  Sensitivity suite : {sdir}/")
    print(f"  Figures & Tables  : {rdir}/paper_figures/, {rdir}/paper_tables/, {rdir}/revision_artifacts/")
    print("=" * 92)


if __name__ == "__main__":
    main()
