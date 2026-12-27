"""
Pilot diagnostic plotting utility for SafeCampus-Multidiscrete.

Reads saved numeric outputs from results/ (no retraining required) and generates
diagnostic PNG figures under results/{regime}/figures/ (and results/tuning/{agent}/figures/):
  1. training_rewards_{agent}.png         — smoothed episode reward (mean +/- SD across seeds)
  2. val_curves_{agent}.png               — held-out validation reward vs steps (+ R_const, R_myopic, R_ub)
  3. val_norm_curves_{agent}.png          — normalized validation score vs steps
  4. convergence_diagnostics_{agent}.png  — TD loss, mean/max Q, and policy flip_rate vs steps
  5. visitation_heatmaps_{agent}.png      — log1p state-visitation heatmaps over (I, r)
  6. policy_strips_comparison.png         — modal policy strips across K seeds vs Myopic & Discrete UB
  7. tuning_overview_{agent}.png          — Gate 3 Option 1 LR tuning heatmap & summary (optional)

Usage:
    python plot_pilot.py --regime baseline --agents ddqn_replay,ppo_discrete,ppo_continuous
    python plot_pilot.py --regime indoor_amplifying --agents ddqn_replay,ppo_discrete,ppo_continuous
    python plot_pilot.py --tuning-only --agents ddqn_replay,ppo_discrete,ppo_continuous
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from config import (
    EXTRA_REGIME_OMEGAS,
    FLIP_RATE_TOL,
    GAMMA,
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    REGIMES,
    RESULTS_DIR,
    TOTAL_STUDENTS,
    get_regime_params,
)
from experiments.evaluate import (
    build_upper_bound_solver,
    load_multi_checkpoints,
    make_myopic_policy,
)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "lines.linewidth": 1.8,
    "figure.dpi": 150,
})


# ============================================================
# HELPERS
# ============================================================

def _smooth(y: np.ndarray, window: int = 50) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.size < 2 or window <= 1:
        return y
    w = min(window, y.size)
    # Growing window at start + centered/trailing moving average
    out = np.empty_like(y)
    csum = np.cumsum(np.insert(y, 0, 0.0))
    for i in range(y.size):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i - lo + 1)
    return out


def _discover_omegas(results_dir: str, regime: str, agent_tag: str) -> List[float]:
    base = os.path.join(results_dir, regime, agent_tag)
    if not os.path.isdir(base):
        return []
    omegas = []
    for entry in os.listdir(base):
        if entry.startswith("omega_") and os.path.isdir(os.path.join(base, entry)):
            try:
                omegas.append(float(entry.replace("omega_", "")))
            except ValueError:
                pass
    return sorted(omegas)


def _load_run_files(ckpt_dir: str) -> List[Dict]:
    meta_files = sorted(
        glob.glob(os.path.join(ckpt_dir, "run*_meta.json")),
        key=lambda p: int(os.path.basename(p).replace("run", "").replace("_meta.json", "")),
    )
    runs = []
    for mp in meta_files:
        idx = int(os.path.basename(mp).replace("run", "").replace("_meta.json", ""))
        with open(mp, "r") as f:
            meta = json.load(f)
        train_csv = os.path.join(ckpt_dir, f"run{idx}_train_rewards.csv")
        val_csv = os.path.join(ckpt_dir, f"run{idx}_val_curve.csv")
        vis_npy = os.path.join(ckpt_dir, f"run{idx}_visitation.npy")
        runs.append({
            "run_idx": idx,
            "meta": meta,
            "train_df": pd.read_csv(train_csv) if os.path.exists(train_csv) else None,
            "val_df": pd.read_csv(val_csv) if os.path.exists(val_csv) else None,
            "vis": np.load(vis_npy) if os.path.exists(vis_npy) else None,
        })
    return runs


def _subplot_grid(n: int, max_cols: int = 3, col_w: float = 5.0, row_h: float = 3.8):
    ncols = min(max_cols, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(col_w * ncols, row_h * nrows), squeeze=False)
    flat = axes.ravel()
    for k in range(n, len(flat)):
        flat[k].set_visible(False)
    return fig, flat


# ============================================================
# 1. TRAINING REWARD CURVES
# ============================================================

def plot_training_rewards(results_dir: str, regime: str, agent_tag: str,
                          omegas: List[float], out_dir: str, window: int = 50):
    fig, axes = _subplot_grid(len(omegas))
    any_data = False

    for i, om in enumerate(omegas):
        ax = axes[i]
        runs = _load_run_files(os.path.join(results_dir, regime, agent_tag, f"omega_{om}"))
        series = [r["train_df"]["total_reward"].to_numpy(dtype=float) for r in runs if r["train_df"] is not None]
        if not series:
            ax.set_visible(False)
            continue
        any_data = True

        max_len = max(len(s) for s in series)
        mat = np.full((len(series), max_len), np.nan, dtype=float)
        for row_i, s in enumerate(series):
            sm = _smooth(s, window=window)
            mat[row_i, :len(sm)] = sm
            ax.plot(np.arange(1, len(sm) + 1), sm, color="#377EB8", alpha=0.25, linewidth=1.0)

        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        ep = np.arange(1, max_len + 1)
        ax.plot(ep, mean, color="#1F4E79", linewidth=2.2, label=f"Mean ({len(series)} runs)")
        ax.fill_between(ep, mean - std, mean + std, color="#377EB8", alpha=0.2)

        vref = runs[0]["meta"].get("val_ref", {})
        is_cont = str(runs[0]["meta"].get("agent_type", "")).startswith("ppo_continuous") or agent_tag.startswith("ppo_continuous")
        if is_cont and "R_ub_continuous" in vref:
            ax.axhline(vref["R_ub_continuous"], color="black", linestyle="--", lw=1.2, label="UB (cont)")
        elif "R_ub_discrete" in vref:
            ax.axhline(vref["R_ub_discrete"], color="black", linestyle="--", lw=1.2, label="UB (disc)")
        if "R_myopic" in vref:
            ax.axhline(vref["R_myopic"], color="#E41A1C", linestyle=":", lw=1.4, label="Myopic")
        if "R_const" in vref:
            ax.axhline(vref["R_const"], color="gray", linestyle="-.", lw=1.1, label="Const")

        ax.set_title(f"ω = {om}")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.grid(True, linestyle="--", alpha=0.35)
        if i == 0:
            ax.legend(loc="lower right", fontsize=8, frameon=True)

    if any_data:
        fig.suptitle(f"Training Reward Curves — {agent_tag} ({regime}, MA={window})",
                     fontweight="bold", fontsize=13)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(out_dir, f"training_rewards_{agent_tag}.png")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


# ============================================================
# 2. HELD-OUT VALIDATION CURVES (RAW + NORMALIZED)
# ============================================================

def plot_validation_curves(results_dir: str, regime: str, agent_tag: str,
                           omegas: List[float], out_dir: str):
    fig_raw, axes_raw = _subplot_grid(len(omegas))
    fig_norm, axes_norm = _subplot_grid(len(omegas))
    any_data = False

    for i, om in enumerate(omegas):
        ax_r = axes_raw[i]
        ax_n = axes_norm[i]
        runs = _load_run_files(os.path.join(results_dir, regime, agent_tag, f"omega_{om}"))
        valid_runs = [r for r in runs if r["val_df"] is not None and not r["val_df"].empty]
        if not valid_runs:
            ax_r.set_visible(False)
            ax_n.set_visible(False)
            continue
        any_data = True

        all_steps = sorted(set(int(s) for r in valid_runs for s in r["val_df"]["step"].tolist()))
        step_to_col = {s: idx for idx, s in enumerate(all_steps)}
        mat_r = np.full((len(valid_runs), len(all_steps)), np.nan)
        mat_n = np.full((len(valid_runs), len(all_steps)), np.nan)

        for row_i, r in enumerate(valid_runs):
            df = r["val_df"]
            xs = df["step"].to_numpy(dtype=float) / 1000.0
            ys_r = df["val_reward_mean"].to_numpy(dtype=float)
            ys_n = df["norm_score"].to_numpy(dtype=float)
            ax_r.plot(xs, ys_r, color="#2CA02C", alpha=0.3, lw=1.1)
            ax_n.plot(xs, ys_n, color="#984EA3", alpha=0.3, lw=1.1)

            # Star marker at best_val_step
            bstep = r["meta"].get("best_val_step", 0)
            breward = r["meta"].get("best_val_reward")
            bnorm = r["meta"].get("best_norm_score")
            if bstep and breward is not None:
                ax_r.scatter([bstep / 1000.0], [breward], color="#1B7837", s=26, zorder=5, alpha=0.7)
            if bstep and bnorm is not None:
                ax_n.scatter([bstep / 1000.0], [bnorm], color="#6A3D9A", s=26, zorder=5, alpha=0.7)

            for st, vr, vn in zip(df["step"], ys_r, ys_n):
                c = step_to_col[int(st)]
                mat_r[row_i, c] = vr
                mat_n[row_i, c] = vn

        steps_k = np.asarray(all_steps, dtype=float) / 1000.0
        mean_r = np.nanmean(mat_r, axis=0)
        std_r = np.nanstd(mat_r, axis=0)
        ax_r.plot(steps_k, mean_r, color="#006D2C", lw=2.2, label="Mean val")
        ax_r.fill_between(steps_k, mean_r - std_r, mean_r + std_r, color="#2CA02C", alpha=0.18)

        vref = valid_runs[0]["meta"].get("val_ref", {})
        is_cont = str(valid_runs[0]["meta"].get("agent_type", "")).startswith("ppo_continuous") or agent_tag.startswith("ppo_continuous")
        ub_key = "R_ub_continuous" if is_cont else "R_ub_discrete"
        ub_lbl = "UB (cont)" if is_cont else "UB (disc)"
        if ub_key in vref:
            ax_r.axhline(vref[ub_key], color="black", linestyle="--", lw=1.3, label=ub_lbl)
        if "R_myopic" in vref:
            ax_r.axhline(vref["R_myopic"], color="#E41A1C", linestyle=":", lw=1.5, label="Myopic")
        if "R_const" in vref:
            ax_r.axhline(vref["R_const"], color="gray", linestyle="-.", lw=1.1, label="Const")

        ax_r.set_title(f"ω = {om} (hit_cap={sum(1 for r in valid_runs if r['meta'].get('hit_cap'))}/{len(valid_runs)})")
        ax_r.set_xlabel("Env Steps (k)")
        ax_r.set_ylabel("Validation Reward (20 waves)")
        ax_r.grid(True, linestyle="--", alpha=0.35)
        if i == 0:
            ax_r.legend(loc="lower right", fontsize=8, frameon=True)

        # Normalized subplot
        if not np.all(np.isnan(mat_n)):
            mean_n = np.nanmean(mat_n, axis=0)
            std_n = np.nanstd(mat_n, axis=0)
            ax_n.plot(steps_k, mean_n, color="#54278F", lw=2.2, label="Mean norm")
            ax_n.fill_between(steps_k, mean_n - std_n, mean_n + std_n, color="#984EA3", alpha=0.18)
            triv_flag = vref.get("near_trivial_continuous", False) if is_cont else vref.get("near_trivial_discrete", False)
            if vref and not triv_flag and ub_key in vref:
                denom = vref[ub_key] - vref["R_const"]
                if denom > 1e-6:
                    myop_n = (vref["R_myopic"] - vref["R_const"]) / denom
                    ax_n.axhline(myop_n, color="#E41A1C", linestyle=":", lw=1.5, label="Myopic")
            ax_n.axhline(1.0, color="black", linestyle="--", lw=1.2, label=f"{ub_lbl} (1.0)")
            ax_n.axhline(0.0, color="gray", linestyle="-.", lw=1.1, label="Const (0.0)")
            ax_n.set_ylim(-0.25, 1.1)
            ax_n.set_title(f"ω = {om}")
        else:
            ax_n.text(0.5, 0.5, "Near-trivial cell\n(UB == Const)",
                      ha="center", va="center", transform=ax_n.transAxes, fontsize=10)
            ax_n.set_title(f"ω = {om} [TRIVIAL]")

        ax_n.set_xlabel("Env Steps (k)")
        ax_n.set_ylabel("Normalized Score s")
        ax_n.grid(True, linestyle="--", alpha=0.35)
        if i == 0:
            ax_n.legend(loc="lower right", fontsize=8, frameon=True)

    if any_data:
        fig_raw.suptitle(f"Held-Out Validation Curves — {agent_tag} ({regime})", fontweight="bold", fontsize=13)
        fig_raw.tight_layout(rect=[0, 0, 1, 0.95])
        p_raw = os.path.join(out_dir, f"val_curves_{agent_tag}.png")
        fig_raw.savefig(p_raw, dpi=220, bbox_inches="tight")
        print(f"Saved: {p_raw}")

        fig_norm.suptitle(f"Normalized Validation Score — {agent_tag} ({regime})", fontweight="bold", fontsize=13)
        fig_norm.tight_layout(rect=[0, 0, 1, 0.95])
        p_norm = os.path.join(out_dir, f"val_norm_curves_{agent_tag}.png")
        fig_norm.savefig(p_norm, dpi=220, bbox_inches="tight")
        print(f"Saved: {p_norm}")

    plt.close(fig_raw)
    plt.close(fig_norm)


# ============================================================
# 3. CONVERGENCE DIAGNOSTICS (TD LOSS, Q VALUES, FLIP RATE)
# ============================================================

def plot_convergence_diagnostics(results_dir: str, regime: str, agent_tag: str,
                                 omegas: List[float], out_dir: str):
    n = len(omegas)
    if n == 0:
        return
    fig, axes = plt.subplots(3, n, figsize=(4.2 * n, 9.5), squeeze=False)
    any_data = False

    for col, om in enumerate(omegas):
        runs = _load_run_files(os.path.join(results_dir, regime, agent_tag, f"omega_{om}"))
        valid_runs = [r for r in runs if r["val_df"] is not None and not r["val_df"].empty]
        if not valid_runs:
            continue
        any_data = True

        ax_loss, ax_q, ax_flip = axes[0, col], axes[1, col], axes[2, col]
        for r in valid_runs:
            df = r["val_df"]
            xs = df["step"].to_numpy(dtype=float) / 1000.0
            ax_loss.plot(xs, df["mean_td_loss"], alpha=0.65, lw=1.3)
            ax_q.plot(xs, df["mean_q"], color="#1F77B4", alpha=0.55, lw=1.3)
            ax_q.plot(xs, df["max_q"], color="#FF7F0E", linestyle="--", alpha=0.45, lw=1.1)
            ax_flip.plot(xs, df["flip_rate"], color="#D62728", alpha=0.65, lw=1.3)

        ax_loss.set_title(f"ω = {om}")
        if col == 0:
            is_ppo = "policy_loss" in valid_runs[0]["val_df"].columns
            is_cont = agent_tag.startswith("ppo_continuous")
            ax_loss.set_ylabel("Value Loss (MSE)" if is_ppo else "Mean TD Loss")
            ax_q.set_ylabel("V (solid=mean, dash=max)" if is_ppo else "Q (solid=mean, dash=max)")
            ax_flip.set_ylabel("Mean |Δu/N| Drift" if is_cont else "Policy Flip Rate")
        ax_flip.axhline(FLIP_RATE_TOL, color="black", linestyle="--", lw=1.0, alpha=0.7)
        ax_flip.set_ylim(-0.02, 1.05)
        ax_flip.set_xlabel("Env Steps (k)")

        for ax in (ax_loss, ax_q, ax_flip):
            ax.grid(True, linestyle="--", alpha=0.35)

    if any_data:
        fig.suptitle(f"Convergence Diagnostics — {agent_tag} ({regime})", fontweight="bold", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(out_dir, f"convergence_diagnostics_{agent_tag}.png")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


# ============================================================
# 4. STATE VISITATION HEATMAPS
# ============================================================

def plot_visitation_heatmaps(results_dir: str, regime: str, agent_tag: str,
                             omegas: List[float], out_dir: str):
    n = len(omegas)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    axes_row = axes[0]
    any_data = False
    last_im = None

    for i, om in enumerate(omegas):
        ax = axes_row[i]
        runs = _load_run_files(os.path.join(results_dir, regime, agent_tag, f"omega_{om}"))
        grids = [r["vis"] for r in runs if r["vis"] is not None]
        if not grids:
            ax.set_visible(False)
            continue
        any_data = True
        total_vis = np.sum(grids, axis=0)
        log_vis = np.log1p(total_vis)
        last_im = ax.imshow(
            log_vis,
            extent=[0, 1, 0, TOTAL_STUDENTS],
            origin="lower",
            aspect="auto",
            cmap="magma",
        )
        cov_pct = 100.0 * float(np.mean(total_vis > 0))
        ax.set_title(f"ω = {om} (cov={cov_pct:.0f}%)")
        ax.set_xlabel("Risk")
        if i == 0:
            ax.set_ylabel("Infected Count")

    if any_data and last_im is not None:
        fig.subplots_adjust(right=0.92)
        cax = fig.add_axes([0.935, 0.16, 0.015, 0.68])
        fig.colorbar(last_im, cax=cax, label="log(1 + visits)")
        fig.suptitle(f"Training State Visitation — {agent_tag} ({regime})", fontweight="bold", fontsize=13, y=1.02)
        path = os.path.join(out_dir, f"visitation_heatmaps_{agent_tag}.png")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


# ============================================================
# 5. POLICY STRIPS COMPARISON (MODAL ACROSS SEEDS vs BASELINES)
# ============================================================

def _eval_grid_discrete(policy_fn, grid_points: int = 50, cap_options=(0, 50, 100)) -> np.ndarray:
    inf_vals = np.linspace(0, TOTAL_STUDENTS, grid_points)
    risk_vals = np.linspace(0, 1.0, grid_points)
    grid = np.zeros((grid_points, grid_points), dtype=int)
    caps = np.asarray(cap_options, dtype=float)
    for ii, inf in enumerate(inf_vals):
        for ri, risk in enumerate(risk_vals):
            c = float(policy_fn(inf, risk, 0))
            grid[ii, ri] = int(np.argmin(np.abs(caps - c)))
    return grid


def _eval_grid_capacity(policy_fn, grid_points: int = 50) -> np.ndarray:
    """Evaluate policy capacity in [0, TOTAL_STUDENTS] over (I, r) grid."""
    inf_vals = np.linspace(0, TOTAL_STUDENTS, grid_points)
    risk_vals = np.linspace(0, 1.0, grid_points)
    grid = np.zeros((grid_points, grid_points), dtype=float)
    for ii, inf in enumerate(inf_vals):
        for ri, risk in enumerate(risk_vals):
            grid[ii, ri] = float(policy_fn(inf, risk, 0))
    return grid


def plot_policy_strips_comparison(results_dir: str, regime: str, agent_tags: List[str],
                                  omegas: List[float], out_dir: str,
                                  alpha: float, beta: float, grid_points: int = 50):
    if not omegas:
        return

    # Filter to agents that actually have checkpoints
    active_tags = [
        tag for tag in agent_tags
        if any(load_multi_checkpoints(regime, tag, om, results_dir=results_dir) for om in omegas)
    ]
    has_continuous = any(tag.startswith("ppo_continuous") for tag in active_tags)
    rows = active_tags + ["Myopic", "Upper Bound (Disc, t=0)"]
    if has_continuous:
        rows.append("Upper Bound (Cont, t=0)")
    nrows, ncols = len(rows), len(omegas)

    cap_options = sorted(set(
        int(c) for c in np.round(np.linspace(0, TOTAL_STUDENTS, NUM_ACTION_LEVELS)).astype(int)
    ))
    colors = ["#D73027", "#FEE08B", "#1A9850"]  # 0=red, 50=yellow, 100=green
    disc_cmap = ListedColormap(colors[:len(cap_options)])
    cont_cmap = plt.get_cmap("RdYlGn")

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.7 * nrows), squeeze=False)

    for col, om in enumerate(omegas):
        myopic_fn = make_myopic_policy(om, alpha=alpha, beta=beta)
        ub_disc_solver = build_upper_bound_solver(
            om, seed=10000, risk_type="sinusoidal",
            alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=False
        )
        ub_disc_fn = lambda inf, r, w, sv=ub_disc_solver: float(sv.get_optimal_capacity(0, inf, r))
        ub_cont_fn = None
        if has_continuous:
            ub_cont_solver = build_upper_bound_solver(
                om, seed=10000, risk_type="sinusoidal",
                alpha=alpha, beta=beta, gamma=GAMMA, use_continuous_actions=True
            )
            ub_cont_fn = lambda inf, r, w, sv=ub_cont_solver: float(sv.get_optimal_capacity(0, inf, r))

        for row_i, label in enumerate(rows):
            ax = axes[row_i, col]
            is_cont_row = label.startswith("ppo_continuous") or label.startswith("Upper Bound (Cont")

            if label in active_tags:
                ckpts = load_multi_checkpoints(regime, label, om, results_dir=results_dir)
                if not ckpts:
                    ax.set_visible(False)
                    continue
                if is_cont_row:
                    cap_grids = np.stack([
                        _eval_grid_capacity(ck["policy_fn"], grid_points=grid_points)
                        for ck in ckpts
                    ], axis=0)
                    grid = np.mean(cap_grids, axis=0)
                    mean_sd = float(np.mean(np.std(cap_grids, axis=0)))
                    subtitle = f"ω={om} (sd={mean_sd:.1f})" if row_i == 0 else f"sd={mean_sd:.1f}"
                else:
                    grids = np.stack([
                        _eval_grid_discrete(ck["policy_fn"], grid_points=grid_points, cap_options=cap_options)
                        for ck in ckpts
                    ], axis=0)
                    counts = np.stack([(grids == a).sum(axis=0) for a in range(len(cap_options))], axis=0)
                    grid = np.argmax(counts, axis=0)
                    agree = 100.0 * float(np.mean(np.max(counts, axis=0) / len(ckpts)))
                    subtitle = f"ω={om} (agree={agree:.0f}%)" if row_i == 0 else f"agree={agree:.0f}%"
            elif label == "Myopic":
                grid = _eval_grid_discrete(myopic_fn, grid_points=grid_points, cap_options=cap_options)
                subtitle = f"ω={om}" if row_i == 0 else ""
            elif label == "Upper Bound (Disc, t=0)":
                grid = _eval_grid_discrete(ub_disc_fn, grid_points=grid_points, cap_options=cap_options)
                subtitle = f"ω={om}" if row_i == 0 else ""
            else:
                grid = _eval_grid_capacity(ub_cont_fn, grid_points=grid_points)
                subtitle = f"ω={om}" if row_i == 0 else ""

            if is_cont_row:
                ax.imshow(
                    grid, extent=[0, 1, 0, TOTAL_STUDENTS], origin="lower",
                    aspect="auto", cmap=cont_cmap, vmin=0, vmax=TOTAL_STUDENTS,
                )
            else:
                ax.imshow(
                    grid, extent=[0, 1, 0, TOTAL_STUDENTS], origin="lower",
                    aspect="auto", cmap=disc_cmap, vmin=0, vmax=len(cap_options) - 1,
                )
            if subtitle:
                ax.set_title(subtitle, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{label}\nInfected", fontsize=9)
            else:
                ax.set_yticklabels([])
            if row_i == nrows - 1:
                ax.set_xlabel("Risk", fontsize=9)
            else:
                ax.set_xticklabels([])

    legend_elems = [
        mpatches.Patch(color=colors[i], label=f"u = {cap_options[i]}")
        for i in range(len(cap_options))
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=len(cap_options), frameon=True, fontsize=10)
    fig.suptitle(f"Policy Strips Comparison — {regime} (α={alpha}, β={beta})",
                 fontweight="bold", fontsize=13, y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    path = os.path.join(out_dir, "policy_strips_comparison.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# ============================================================
# 6. GATE 3 TUNING OVERVIEW PLOT
# ============================================================

def plot_tuning_overview(results_dir: str, agent_tag: str):
    tune_dir = os.path.join(results_dir, "tuning", agent_tag)
    json_path = os.path.join(tune_dir, "tuning_results.json")
    if not os.path.exists(json_path):
        print(f"Skipping tuning plot for {agent_tag} (not found: {json_path})")
        return

    with open(json_path, "r") as f:
        data = json.load(f)
    summary = data["summary"]
    lr_summaries = summary["lr_summaries"]
    lrs = [s["lr"] for s in lr_summaries]
    cells = [f"{c['regime']}:{c['omega']}" for c in summary["cell_diagnostics"]]

    mat = np.zeros((len(cells), len(lrs)), dtype=float)
    for ci, ckey in enumerate(cells):
        for li, s in enumerate(lr_summaries):
            mat[ci, li] = s["cell_norm_means"].get(ckey, np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    im = ax1.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.5, vmax=1.0)
    ax1.set_xticks(range(len(lrs)))
    ax1.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax1.set_yticks(range(len(cells)))
    ax1.set_yticklabels(cells)
    ax1.set_xlabel("Candidate Learning Rate")
    ax1.set_title(f"Option 1 Per-Cell Normalized Score ({agent_tag})")
    for ci in range(len(cells)):
        for li in range(len(lrs)):
            val = mat[ci, li]
            if not np.isnan(val):
                ax1.text(li, ci, f"{val:.2f}", ha="center", va="center",
                         color="black" if -0.1 <= val <= 0.85 else "white", fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, label="Normalized Score (last 3 checks)")

    # Bar chart of mean & median normalized score per LR
    x = np.arange(len(lrs))
    w = 0.36
    means = [s["mean_norm_score"] for s in lr_summaries]
    meds = [s["median_norm_score"] for s in lr_summaries]
    ax2.bar(x - w / 2, means, w, label="Mean Norm", color="#377EB8")
    ax2.bar(x + w / 2, meds, w, label="Median Norm", color="#4DAF4A")
    sel_idx = lrs.index(summary["selected_lr"])
    ax2.axvline(sel_idx, color="black", linestyle="--", lw=1.2, alpha=0.6,
                label=f"Selected: {summary['selected_lr']:g}")
    ax2.axhline(0.0, color="gray", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax2.set_xlabel("Candidate Learning Rate")
    ax2.set_ylabel("Normalized Score")
    ax2.set_title(f"Aggregate Tuning Summary (selected={summary['selected_lr']:g})")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=8.5)

    fig_dir = os.path.join(tune_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, f"tuning_overview_{agent_tag}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


def generate_training_plots(
    results_dir: str,
    regime: str,
    agent_tags: List[str],
    omegas: Optional[List[float]] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    window: int = 50,
    include_all_present_in_strips: bool = True,
):
    """Programmatic entry point called automatically after training runs."""
    if alpha is None or beta is None:
        if regime in REGIMES:
            alpha, beta = get_regime_params(regime)
        else:
            alpha, beta = get_regime_params("baseline")

    out_dir = os.path.join(results_dir, regime, "figures")
    os.makedirs(out_dir, exist_ok=True)

    all_omegas = set()
    for tag in agent_tags:
        tag_omegas = list(omegas) if omegas else _discover_omegas(results_dir, regime, tag)
        if not tag_omegas:
            print(f"No training outputs found for {regime}/{tag} — skipping.")
            continue
        all_omegas.update(tag_omegas)
        plot_training_rewards(results_dir, regime, tag, tag_omegas, out_dir, window=window)
        plot_validation_curves(results_dir, regime, tag, tag_omegas, out_dir)
        plot_convergence_diagnostics(results_dir, regime, tag, tag_omegas, out_dir)
        plot_visitation_heatmaps(results_dir, regime, tag, tag_omegas, out_dir)

    if all_omegas:
        strip_tags = list(agent_tags)
        if include_all_present_in_strips:
            rdir = os.path.join(results_dir, regime)
            preferred = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
            if os.path.isdir(rdir):
                present = [
                    d for d in sorted(os.listdir(rdir))
                    if os.path.isdir(os.path.join(rdir, d))
                    and not d.startswith(("figures", "eval_pilot"))
                ]
                strip_tags = [a for a in preferred if a in present] + [
                    d for d in present if d not in preferred
                ]
        plot_policy_strips_comparison(
            results_dir, regime, strip_tags, sorted(all_omegas), out_dir,
            alpha=alpha, beta=beta,
        )
    print(f"Training diagnostic figures updated under: {out_dir}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Generate pilot training, validation, and policy diagnostic figures.")
    parser.add_argument("--regime", type=str, default="baseline",
                        help="Regime folder under results/ (e.g. baseline, indoor_amplifying, low_community, severe, smoke).")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--agents", type=str, default="auto",
                        help="Comma-separated agent tags to plot, or 'auto'.")
    parser.add_argument("--omega", type=str, default=None,
                        help="Optional comma-separated omega subset.")
    parser.add_argument("--window", type=int, default=50,
                        help="Moving-average smoothing window for training reward curves.")
    parser.add_argument("--include-tuning", action="store_true",
                        help="Also generate Gate 3 Option 1 tuning overview plots.")
    parser.add_argument("--tuning-only", action="store_true",
                        help="Only generate Gate 3 Option 1 tuning overview plots.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.agents.strip().lower() == "auto":
        preferred = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
        rdir = os.path.join(args.results_dir, args.regime)
        if os.path.isdir(rdir):
            present = [
                d for d in sorted(os.listdir(rdir))
                if os.path.isdir(os.path.join(rdir, d))
                and not d.startswith(("figures", "eval_pilot"))
            ]
            agent_tags = [a for a in preferred if a in present] + [d for d in present if d not in preferred]
        else:
            agent_tags = preferred
    else:
        agent_tags = [a.strip() for a in args.agents.split(",") if a.strip()]

    if args.include_tuning or args.tuning_only:
        for tag in agent_tags:
            plot_tuning_overview(args.results_dir, tag)
        if args.tuning_only:
            return

    omegas = [float(x.strip()) for x in args.omega.split(",") if x.strip()] if args.omega else None
    generate_training_plots(
        results_dir=args.results_dir,
        regime=args.regime,
        agent_tags=agent_tags,
        omegas=omegas,
        alpha=args.alpha,
        beta=args.beta,
        window=args.window,
        include_all_present_in_strips=False,
    )


if __name__ == "__main__":
    main()
