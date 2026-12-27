#!/usr/bin/env python3
"""
generate_paper_figures.py — Publication-ready IEEE Access figures (5 main + 8 appendix)
exported to results/paper_figures/ in both 300 dpi .png and vector .pdf (Type 42 fonts).

Active learned agents: DDQN (Replay), PPO (Discrete), PPO (Continuous).
Active baselines:      Myopic, Critical Capacity, UB (Disc), UB (Cont).
Active regimes:        baseline, indoor_amplifying, severe, low_community.

Includes an automated programmatic text audit on every figure verifying zero
banned terms appear in any title, suptitle, axis label, tick label, legend, or annotation.

Usage:
    python3 generate_paper_figures.py
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from config import (
    EXTRA_REGIME_OMEGAS,
    MAX_STEPS,
    MAX_WEEKS,
    OMEGA_VALUES,
    REGIMES,
    RESULTS_DIR,
    SAFETY_PERTURBATION_LEVELS,
    TOTAL_STUDENTS,
)

OUT_DIR = os.path.join(RESULTS_DIR, "paper_figures")
REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
REGIME_LABELS = {
    "baseline": r"Baseline ($\tilde{\alpha}=0.5,\tilde{\beta}=1.0$)",
    "indoor_amplifying": r"Indoor-Amplifying ($\tilde{\alpha}=1.5,\tilde{\beta}=0.2$)",
    "severe": r"Severe ($\tilde{\alpha}=1.5,\tilde{\beta}=1.0$)",
    "low_community": r"Low-Community ($\tilde{\alpha}=0.5,\tilde{\beta}=0.1$)",
}
REGIME_SHORT = {
    "baseline": "Baseline (0.5, 1.0)",
    "indoor_amplifying": "Indoor-Amp. (1.5, 0.2)",
    "severe": "Severe (1.5, 1.0)",
    "low_community": "Low-Comm. (0.5, 0.1)",
}
REGIME_COLORS = {
    "baseline": "#0072B2",
    "indoor_amplifying": "#D55E00",
    "severe": "#CC79A7",
    "low_community": "#009E73",
}
REGIME_STYLES = {
    "baseline": ("-", "o"),
    "indoor_amplifying": ("--", "s"),
    "severe": ("-.", "^"),
    "low_community": (":", "D"),
}

# Colorblind-safe Okabe-Ito + grayscale-safe styles
AGENT_STYLE = {
    "ddqn_replay": {
        "label": "DDQN (Replay)",
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
    },
    "ppo_discrete": {
        "label": "PPO (Discrete)",
        "color": "#D55E00",
        "ls": "-",
        "marker": "s",
    },
    "ppo_continuous": {
        "label": "PPO (Continuous)",
        "color": "#009E73",
        "ls": "-",
        "marker": "^",
    },
    "Myopic": {
        "label": "Myopic",
        "color": "#4D4D4D",
        "ls": "--",
        "marker": "D",
    },
    "Critical Capacity": {
        "label": "Critical Capacity",
        "color": "#CC79A7",
        "ls": "-.",
        "marker": "x",
    },
    "Upper Bound (Discrete)": {
        "label": "UB (Disc)",
        "color": "#000000",
        "ls": ":",
        "marker": "",
    },
    "Upper Bound (Continuous)": {
        "label": "UB (Cont)",
        "color": "#000000",
        "ls": (0, (6, 2)),
        "marker": "",
    },
}

LEARNERS = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]

# IEEE Access double-column typography
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.2,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.color": "#999999",
})

# Programmatic banned-text audit patterns
BANNED_PATTERNS = [
    ("ddqn_online", re.compile(r"ddqn_online", re.IGNORECASE)),
    ("Online", re.compile(r"\bonline\b", re.IGNORECASE)),
    ("Beta", re.compile(r"\bbeta\b")),  # lowercase/title Beta word (excludes LaTeX \beta or \tilde{\beta})
    ("Beta (cap)", re.compile(r"\bBeta\b")),
    ("0.95", re.compile(r"\b0\.95\b")),
    ("SafeCampus", re.compile(r"safecampus", re.IGNORECASE)),
    ("R0", re.compile(r"\bR_?0\b")),
    ("DFE", re.compile(r"\bDFE\b")),
    ("EE", re.compile(r"\bEE\b")),
    ("guarantee", re.compile(r"guarantee", re.IGNORECASE)),
    ("provably safe", re.compile(r"provably\s+safe", re.IGNORECASE)),
]

AUDIT_VIOLATIONS: List[str] = []


def _extract_fig_texts(fig) -> List[str]:
    texts = []
    if getattr(fig, "_suptitle", None) is not None:
        texts.append(fig._suptitle.get_text())
    for t in fig.texts:
        texts.append(t.get_text())
    for leg in fig.legends:
        if leg.get_title() is not None:
            texts.append(leg.get_title().get_text())
        for lt in leg.get_texts():
            texts.append(lt.get_text())
    for ax in fig.axes:
        texts.append(ax.get_title())
        texts.append(ax.get_xlabel())
        texts.append(ax.get_ylabel())
        for t in ax.texts:
            texts.append(t.get_text())
        leg = ax.get_legend()
        if leg is not None:
            if leg.get_title() is not None:
                texts.append(leg.get_title().get_text())
            for lt in leg.get_texts():
                texts.append(lt.get_text())
        for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            texts.append(tl.get_text())
    return [s for s in texts if isinstance(s, str) and s.strip()]


def _save_and_audit(fig, name: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    # Audit all rendered text before saving/closing
    for txt in _extract_fig_texts(fig):
        # Strip LaTeX \beta / \tilde{\beta} so mathematical parameter symbol never triggers Beta check
        cleaned = txt.replace(r"\tilde{\beta}", "").replace(r"\beta", "")
        for label, pat in BANNED_PATTERNS:
            if pat.search(cleaned):
                AUDIT_VIOLATIONS.append(f"{name}: matched '{label}' in text {txt!r}")

    png_path = os.path.join(OUT_DIR, f"{name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path} & .pdf")


def _panel_tag(ax, tag: str, x: float = 0.02, y: float = 0.96, color: str = "black"):
    ax.text(
        x, y, tag, transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", va="top", ha="left", color=color,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.2),
        zorder=20,
    )


def _bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 10000, alpha: float = 0.05) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def _ckpt_stats_from_raw(raw_df: pd.DataFrame, omega: float, agent: str,
                         col: str = "total_reward", scale_denom: float = None) -> Dict[str, float]:
    """Average per checkpoint over waves first, then compute mean, SD, and 95% bootstrap CI across seeds."""
    sub = raw_df[(np.isclose(raw_df["omega"], omega)) & (raw_df["agent"] == agent)]
    if sub.empty:
        return {"mean": float("nan"), "sd": float("nan"), "lo": float("nan"), "hi": float("nan")}
    ckpt_means = sub.groupby("run_idx")[col].mean().to_numpy(dtype=float)
    if scale_denom is not None and abs(scale_denom) > 1e-9:
        ckpt_means = 100.0 * ckpt_means / scale_denom
    mean_v = float(np.mean(ckpt_means))
    sd_v = float(np.std(ckpt_means, ddof=1)) if ckpt_means.size > 1 else float("nan")
    lo, hi = _bootstrap_ci_mean(ckpt_means)
    return {"mean": mean_v, "sd": sd_v, "lo": lo, "hi": hi}


# ============================================================
# MAIN FIGURE 1: Threshold Critical Capacity & Risk Traces
# ============================================================

def make_paper_fig1():
    npz_path = os.path.join(RESULTS_DIR, "threshold_curves.npz")
    if not os.path.exists(npz_path):
        print(f"[SKIP] paper_fig1_threshold_and_risk (missing {npz_path})")
        return
    d = np.load(npz_path, allow_pickle=False)
    c_grid = d["c_grid"]
    weeks = d["weeks"]
    real_risk = d["real_risk"]
    synth_risks = d["synth_risks"]
    synth_seeds = d["synth_seeds"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.16, 2.85))

    # (a) u_crit(c) across all 4 regimes
    for reg in REGIME_ORDER:
        ls, _ = REGIME_STYLES[reg]
        ax0.plot(c_grid, d[f"u_crit_{reg}"], color=REGIME_COLORS[reg], linestyle=ls,
                 lw=1.8, label=REGIME_SHORT[reg])
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(-2, TOTAL_STUDENTS + 4)
    ax0.set_xlabel(r"Community risk $c_t$")
    ax0.set_ylabel(r"Critical capacity $u_{\mathrm{crit}}(c_t)$")
    ax0.set_title(r"Critical Capacity ($I_t = 1$ Reference)")
    ax0.grid(True)
    ax0.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    _panel_tag(ax0, "(a)")

    # (b) Real COVID-19 trace vs 4 synthetic sinusoidal waves
    synth_cols = ["#56B4E9", "#E69F00", "#009E73", "#CC79A7"]
    for i in range(synth_risks.shape[0]):
        lbl = "Synthetic waves (4 samples)" if i == 0 else None
        ax1.plot(weeks, synth_risks[i], color=synth_cols[i % len(synth_cols)],
                 linestyle="--", lw=1.1, alpha=0.8, label=lbl)
    ax1.plot(weeks, real_risk, color="#000000", linestyle="-", marker="o",
             lw=2.1, ms=3.5, label="Real COVID-19 trace", zorder=5)
    ax1.set_xlim(1, MAX_WEEKS)
    ax1.set_xticks(range(1, MAX_WEEKS + 1, 2))
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("Week $t$")
    ax1.set_ylabel(r"Community risk $c_t$")
    ax1.set_title("Real COVID-19 vs. Synthetic Risk Waves")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    _panel_tag(ax1, "(b)")

    fig.tight_layout()
    _save_and_audit(fig, "paper_fig1_threshold_and_risk")


# ============================================================
# MAIN FIGURE 2: Baseline Performance (% UB_cont & Reward - Myopic)
# ============================================================

def make_paper_fig2():
    s_path = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "summary_pilot.csv")
    sr_path = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "raw_rollouts.csv")
    d_path = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_data", "summary_pilot.csv")
    dr_path = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_data", "raw_rollouts.csv")
    if not all(os.path.exists(p) for p in (s_path, sr_path, d_path, dr_path)):
        print("[SKIP] paper_fig2_performance_and_regret (missing baseline eval CSVs)")
        return

    df_s, raw_s = pd.read_csv(s_path), pd.read_csv(sr_path)
    df_d, raw_d = pd.read_csv(d_path), pd.read_csv(dr_path)
    omegas = sorted(df_s["omega"].unique())
    agents_plot = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic", "Critical Capacity", "Upper Bound (Discrete)"]
    jitters = {ag: (i - 2.5) * 0.0045 for i, ag in enumerate(agents_plot)}

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2), sharex=True)
    panel_tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    for row_idx, (df_m, raw_m, mode_lbl, is_synth) in enumerate([
        (df_s, raw_s, "Synthetic (50 waves; 95% boot. CI)", True),
        (df_d, raw_d, r"Real COVID-19 CSV ($\pm 1$ SD, $K=10$ seeds)", False),
    ]):
        ax_pct = axes[row_idx, 0]
        ax_diff = axes[row_idx, 1]

        ub_c_map = df_m[df_m["agent"] == "Upper Bound (Continuous)"].set_index("omega")["mean_reward"].to_dict()

        for ag in agents_plot:
            st = AGENT_STYLE[ag]
            xs, pct_y, pct_lo, pct_hi = [], [], [], []
            df_y, df_lo, df_hi = [], [], []
            for om in omegas:
                sub = df_m[(np.isclose(df_m["omega"], om)) & (df_m["agent"] == ag)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                xs.append(om + jitters[ag])
                ub_c = float(ub_c_map[om])
                if ag in LEARNERS:
                    st_pct = _ckpt_stats_from_raw(raw_m, om, ag, "total_reward", scale_denom=ub_c)
                    st_dif = _ckpt_stats_from_raw(raw_m, om, ag, "diff_vs_myopic")
                    pct_y.append(st_pct["mean"])
                    df_y.append(st_dif["mean"])
                    if is_synth:
                        pct_lo.append(st_pct["mean"] - st_pct["lo"])
                        pct_hi.append(st_pct["hi"] - st_pct["mean"])
                        df_lo.append(st_dif["mean"] - st_dif["lo"])
                        df_hi.append(st_dif["hi"] - st_dif["mean"])
                    else:
                        pct_lo.append(st_pct["sd"])
                        pct_hi.append(st_pct["sd"])
                        df_lo.append(st_dif["sd"])
                        df_hi.append(st_dif["sd"])
                else:
                    pct_y.append(float(r["pct_of_ub_continuous"]))
                    df_y.append(float(r["diff_vs_myopic"]))
                    pct_lo.append(0.0); pct_hi.append(0.0)
                    df_lo.append(0.0); df_hi.append(0.0)

            xs = np.asarray(xs)
            if ag in LEARNERS:
                ax_pct.errorbar(
                    xs, pct_y, yerr=[pct_lo, pct_hi],
                    color=st["color"], linestyle=st["ls"], marker=st["marker"],
                    capsize=2.2, elinewidth=1.0, label=st["label"] if row_idx == 0 else None,
                )
                ax_diff.errorbar(
                    xs, df_y, yerr=[df_lo, df_hi],
                    color=st["color"], linestyle=st["ls"], marker=st["marker"],
                    capsize=2.2, elinewidth=1.0, label=st["label"] if row_idx == 0 else None,
                )
            else:
                ax_pct.plot(
                    xs, pct_y, color=st["color"], linestyle=st["ls"],
                    marker=st["marker"] if st["marker"] else None,
                    label=st["label"] if row_idx == 0 else None,
                )
                if ag != "Myopic":
                    ax_diff.plot(
                        xs, df_y, color=st["color"], linestyle=st["ls"],
                        marker=st["marker"] if st["marker"] else None,
                        label=st["label"] if row_idx == 0 else None,
                    )

        ax_pct.axhline(100.0, color="#000000", linestyle=(0, (6, 2)), lw=1.1,
                       label="UB (Cont) = 100%" if row_idx == 0 else None)
        ax_pct.set_ylabel("% of UB (Cont)")
        ax_pct.set_title(f"{mode_lbl}\n% of Continuous Upper Bound")
        ax_pct.set_ylim(0, 108)
        ax_pct.grid(True)
        _panel_tag(ax_pct, panel_tags[row_idx][0])

        ax_diff.axhline(0.0, color="#4D4D4D", linestyle="--", lw=1.0)
        ax_diff.set_ylabel("Reward − Myopic")
        ax_diff.set_title(f"{mode_lbl}\nPaired Gain Over Myopic")
        # Keep scale focused on learners & UB while transparently noting Critical Capacity drop at high omega
        cc_min = float(df_m[df_m["agent"] == "Critical Capacity"]["diff_vs_myopic"].min())
        ax_diff.set_ylim(-45, 48)
        ax_diff.text(
            0.03, 0.05,
            f"Note: Critical Capacity drops to {cc_min:.1f} at ω=0.6",
            transform=ax_diff.transAxes, fontsize=6.8, color="#666666",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0),
        )
        ax_diff.grid(True)
        _panel_tag(ax_diff, panel_tags[row_idx][1])

    for col in range(2):
        axes[1, col].set_xlabel(r"Attendance weight $\omega$")
        axes[1, col].set_xticks(omegas)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=True, fontsize=7.6)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_and_audit(fig, "paper_fig2_performance_and_regret")


# ============================================================
# MAIN FIGURE 3: Policy Structure, Margins & Representation Similarity
# ============================================================

def make_paper_fig3():
    npz_path = os.path.join(RESULTS_DIR, "baseline", "policy_analysis", "policy_grids.npz")
    rep_path = os.path.join(RESULTS_DIR, "baseline", "policy_analysis", "rep_similarity.csv")
    if not (os.path.exists(npz_path) and os.path.exists(rep_path)):
        print("[SKIP] paper_fig3_policy_structure (missing baseline policy_analysis files)")
        return

    npz = np.load(npz_path, allow_pickle=False)
    rep_df = pd.read_csv(rep_path)

    fig = plt.figure(figsize=(7.16, 6.95))
    outer = gridspec.GridSpec(2, 1, height_ratios=[3.15, 1.55], hspace=0.34, figure=fig)

    # Top 3 x 5 policy heatmaps (rows: omega = 0.2, 0.4, 0.6; cols: 5 policies)
    top_gs = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=outer[0], wspace=0.14, hspace=0.22)
    sel_omegas = [0.2, 0.4, 0.6]
    col_specs = [
        ("DDQN (Replay)", "ddqn_replay_mode_cap"),
        ("PPO (Discrete)", "ppo_discrete_mode_cap"),
        ("UB (Disc)", "ub_disc_cap"),
        ("PPO (Continuous)", "ppo_continuous_mean_cap"),
        ("UB (Cont)", "ub_cont_cap"),
    ]

    last_im = None
    top_axes = []
    for r_idx, om in enumerate(sel_omegas):
        om_key = f"w{om:.1f}".replace(".", "p")
        for c_idx, (col_lbl, key_suffix) in enumerate(col_specs):
            ax = fig.add_subplot(top_gs[r_idx, c_idx])
            top_axes.append(ax)
            grid = npz[f"{om_key}_{key_suffix}"]
            # Axis 0 = I_t, Axis 1 = c_t -> transpose for x=I_t, y=c_t
            last_im = ax.imshow(
                grid.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                aspect="auto", cmap="viridis", vmin=0, vmax=TOTAL_STUDENTS,
            )
            if r_idx == 0:
                ax.set_title(col_lbl, fontsize=8.4)
            if c_idx == 0:
                ax.set_ylabel(f"ω = {om:.1f}\n" + r"Risk $c_t$", fontsize=8.0)
            else:
                ax.set_yticklabels([])
            if r_idx == 2:
                ax.set_xlabel(r"Infected $I_t$", fontsize=8.0)
            else:
                ax.set_xticklabels([])
            ax.set_xticks([0, 50, 100])
            ax.set_yticks([0.0, 0.5, 1.0])
            if r_idx == 0 and c_idx == 0:
                _panel_tag(ax, "(a)", x=0.04, y=0.95)

    # Shared colorbar to the right of top grid
    cbar_ax = fig.add_axes([0.925, 0.415, 0.015, 0.46])
    cb = fig.colorbar(last_im, cax=cbar_ax)
    cb.set_label(r"Admitted $u_t$", fontsize=8.2)

    # Bottom 1 x 4 row (baseline omega = 0.4): Q-margin, p-margin, clip prob, rep similarity
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1],
                                              width_ratios=[1.0, 1.0, 1.0, 1.55], wspace=0.34)
    om4 = "w0p4"

    # (b1) DDQN Q_best - Q_second
    ax_b1 = fig.add_subplot(bot_gs[0, 0])
    q_margin = np.mean(npz[f"{om4}_ddqn_replay_q_margin"], axis=0)
    im1 = ax_b1.imshow(q_margin.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                       aspect="auto", cmap="magma")
    ax_b1.set_title(r"DDQN $Q_1 - Q_2$", fontsize=8.2)
    ax_b1.set_xlabel(r"$I_t$", fontsize=8.0)
    ax_b1.set_ylabel(r"$c_t$", fontsize=8.0)
    ax_b1.set_xticks([0, 50, 100]); ax_b1.set_yticks([0.0, 0.5, 1.0])
    plt.colorbar(im1, ax=ax_b1, fraction=0.046, pad=0.04)
    _panel_tag(ax_b1, "(b1)")

    # (b2) PPO-D prob margin
    ax_b2 = fig.add_subplot(bot_gs[0, 1])
    p_margin = np.mean(npz[f"{om4}_ppo_discrete_prob_margin"], axis=0)
    im2 = ax_b2.imshow(p_margin.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                       aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0)
    ax_b2.set_title(r"PPO-D $p_1 - p_2$", fontsize=8.2)
    ax_b2.set_xlabel(r"$I_t$", fontsize=8.0)
    ax_b2.set_yticklabels([])
    ax_b2.set_xticks([0, 50, 100]); ax_b2.set_yticks([0.0, 0.5, 1.0])
    plt.colorbar(im2, ax=ax_b2, fraction=0.046, pad=0.04)
    _panel_tag(ax_b2, "(b2)")

    # (b3) PPO-C boundary-clipping probability P(a<=0) + P(a>=1)
    ax_b3 = fig.add_subplot(bot_gs[0, 2])
    c_prob = np.mean(npz[f"{om4}_ppo_continuous_clip_prob"], axis=0)
    im3 = ax_b3.imshow(c_prob.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                       aspect="auto", cmap="plasma", vmin=0.0, vmax=1.0)
    ax_b3.set_title(r"PPO-C Clip Prob.", fontsize=8.2)
    ax_b3.set_xlabel(r"$I_t$", fontsize=8.0)
    ax_b3.set_yticklabels([])
    ax_b3.set_xticks([0, 50, 100]); ax_b3.set_yticks([0.0, 0.5, 1.0])
    plt.colorbar(im3, ax=ax_b3, fraction=0.046, pad=0.04)
    _panel_tag(ax_b3, "(b3)")

    # (b4) Penultimate cosine similarity grouped bars
    ax_b4 = fig.add_subplot(bot_gs[0, 3])
    sub_rep = rep_df[np.isclose(rep_df["omega"], 0.4)]
    comp_specs = [
        ("ddqn_replay", "q_network", "DDQN"),
        ("ppo_discrete", "actor", "PPO-D\nActor"),
        ("ppo_discrete", "critic", "PPO-D\nCritic"),
        ("ppo_continuous", "actor", "PPO-C\nActor"),
        ("ppo_continuous", "critic", "PPO-C\nCritic"),
    ]
    bar_metrics = [
        ("cos_same_action", "Same act.", "#0072B2"),
        ("cos_diff_action", "Diff. act.", "#56B4E9"),
        ("cos_same_vband", r"Same $V^*$", "#009E73"),
        ("cos_distant_vband", r"Dist. $V^*$", "#E69F00"),
    ]
    x = np.arange(len(comp_specs))
    w = 0.19
    for m_idx, (m_key, m_lbl, m_col) in enumerate(bar_metrics):
        means, sds = [], []
        for ag, comp, _ in comp_specs:
            r = sub_rep[(sub_rep["agent"] == ag) & (sub_rep["component"] == comp)]
            if r.empty:
                means.append(0.0); sds.append(0.0)
            else:
                means.append(float(r[f"{m_key}_mean"].iloc[0]))
                sds.append(float(r[f"{m_key}_sd"].iloc[0]) if pd.notna(r[f"{m_key}_sd"].iloc[0]) else 0.0)
        offset = (m_idx - 1.5) * w
        ax_b4.bar(x + offset, means, width=w, yerr=sds, color=m_col, capsize=1.6,
                  error_kw=dict(lw=0.7), label=m_lbl)

    ax_b4.set_xticks(x)
    ax_b4.set_xticklabels([c[2] for c in comp_specs], fontsize=6.8)
    ax_b4.set_ylabel("Cosine sim.", fontsize=8.0)
    ax_b4.set_title(r"Penult. Similarity ($\omega=0.4$)", fontsize=8.2)
    ax_b4.set_ylim(-0.35, 1.05)
    ax_b4.axhline(0.0, color="#666666", lw=0.6)
    ax_b4.grid(True, axis="y")
    ax_b4.legend(loc="lower right", ncol=2, fontsize=6.1, frameon=True, framealpha=0.88)
    _panel_tag(ax_b4, "(b4)")

    fig.subplots_adjust(left=0.07, right=0.91, top=0.95, bottom=0.08)
    _save_and_audit(fig, "paper_fig3_policy_structure")


# ============================================================
# MAIN FIGURE 4: Real COVID-19 Weekly Trajectories
# ============================================================

def make_paper_fig4():
    p_base = os.path.join(RESULTS_DIR, "baseline", "real_trajectories_all_seeds.csv")
    p_ind = os.path.join(RESULTS_DIR, "indoor_amplifying", "real_trajectories_all_seeds.csv")
    if not (os.path.exists(p_base) and os.path.exists(p_ind)):
        print("[SKIP] paper_fig4_real_trajectories (missing real_trajectories_all_seeds.csv)")
        return

    df_base = pd.read_csv(p_base)
    df_ind = pd.read_csv(p_ind)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9), sharex=True)
    col_specs = [
        (0, df_base, 0.3, r"Baseline ($\omega = 0.3$)"),
        (1, df_ind, 0.6, r"Indoor-Amplifying ($\omega = 0.6$)"),
    ]
    plot_agents = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic",
                   "Upper Bound (Discrete)", "Upper Bound (Continuous)"]

    for col, df_reg, om, title in col_specs:
        sub = df_reg[np.isclose(df_reg["omega"], om)]
        ax_u = axes[0, col]
        ax_i = axes[1, col]
        ax_r = ax_i.twinx()

        # Community risk trace (shaded on bottom panel right axis)
        ref_risk = sub[sub["agent"] == "Myopic"].sort_values("week")
        wks = ref_risk["week"].to_numpy(dtype=int)
        risk_vals = ref_risk["risk"].to_numpy(dtype=float)
        ax_r.fill_between(wks, 0.0, risk_vals, color="#BBBBBB", alpha=0.22, zorder=0)
        ax_r.plot(wks, risk_vals, color="#888888", linestyle=":", lw=1.0, zorder=1)
        ax_r.set_ylim(0.0, 1.0)
        if col == 1:
            ax_r.set_ylabel(r"Community risk $c_t$", color="#666666", fontsize=8.2)
        else:
            ax_r.set_yticklabels([])

        annot_lines = []
        for ag in plot_agents:
            st = AGENT_STYLE[ag]
            sa = sub[sub["agent"] == ag]
            if sa.empty:
                continue
            grp_u = sa.groupby("week")["allowed"].agg(["mean", "std"]).reindex(wks)
            grp_i = sa.groupby("week")["infected"].agg(["mean", "std"]).reindex(wks)

            ax_u.plot(wks, grp_u["mean"], color=st["color"], linestyle=st["ls"],
                      marker=st["marker"] if st["marker"] else None,
                      label=st["label"] if col == 0 else None, lw=1.5, ms=3.5)
            ax_i.plot(wks, grp_i["mean"], color=st["color"], linestyle=st["ls"],
                      marker=st["marker"] if st["marker"] else None, lw=1.5, ms=3.5)

            if ag in LEARNERS:
                sd_u = grp_u["std"].fillna(0.0).to_numpy()
                sd_i = grp_i["std"].fillna(0.0).to_numpy()
                ax_u.fill_between(wks, np.clip(grp_u["mean"] - sd_u, 0, TOTAL_STUDENTS),
                                  np.clip(grp_u["mean"] + sd_u, 0, TOTAL_STUDENTS),
                                  color=st["color"], alpha=0.14)
                ax_i.fill_between(wks, np.clip(grp_i["mean"] - sd_i, 0, TOTAL_STUDENTS),
                                  np.clip(grp_i["mean"] + sd_i, 0, TOTAL_STUDENTS),
                                  color=st["color"], alpha=0.14)

                # Compute compact summary stats across the K=10 seeds
                seed_rews, seed_cl, seed_ch = [], [], []
                for _, sdf in sa.groupby("run_idx"):
                    sdf = sdf.sort_values("week")
                    u_arr = sdf["allowed"].to_numpy(dtype=float)
                    seed_rews.append(float(sdf["reward"].sum()))
                    seed_cl.append(float(np.sum(u_arr == 0)))
                    seed_ch.append(float(np.sum(np.abs(np.diff(u_arr)))))
                short_n = {"ddqn_replay": "DDQN", "ppo_discrete": "PPO-D", "ppo_continuous": "PPO-C"}[ag]
                annot_lines.append(
                    f"{short_n}: R={np.mean(seed_rews):.0f}, cl={np.mean(seed_cl):.1f}w, ch={np.mean(seed_ch):.0f}"
                )

        ax_u.set_title(title)
        ax_u.set_ylim(-5, TOTAL_STUDENTS + 6)
        ax_u.grid(True)
        if col == 0:
            ax_u.set_ylabel(r"Allowed students $u_t$")
            ax_i.set_ylabel(r"Infected students $I_t$")
        ax_i.set_ylim(-3, TOTAL_STUDENTS + 4)
        ax_i.set_xlabel("Week $t$")
        ax_i.set_xticks(range(1, MAX_WEEKS + 1, 2))
        ax_i.grid(True)

        if annot_lines:
            ax_u.text(
                0.02, 0.04, "\n".join(annot_lines),
                transform=ax_u.transAxes, fontsize=6.5, va="bottom", ha="left",
                bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.88, pad=2.0),
                zorder=15,
            )

        _panel_tag(ax_u, "(a)" if col == 0 else "(b)")
        _panel_tag(ax_i, "(c)" if col == 0 else "(d)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=3, frameon=True, fontsize=7.6)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_and_audit(fig, "paper_fig4_real_trajectories")


# ============================================================
# MAIN FIGURE 5 & APPENDIX FIGURE 8: Sensing-Noise Robustness
# ============================================================

def _make_noise_figure(filename: str, is_synth: bool):
    csv_name = "noise_perturbation_synthetic.csv" if is_synth else "noise_perturbation_data.csv"
    p_base = os.path.join(RESULTS_DIR, "baseline", "noise_sweep", csv_name)
    p_ind = os.path.join(RESULTS_DIR, "indoor_amplifying", "noise_sweep", csv_name)
    if not (os.path.exists(p_base) and os.path.exists(p_ind)):
        print(f"[SKIP] {filename} (missing {csv_name})")
        return

    df_b = pd.read_csv(p_base)
    df_i = pd.read_csv(p_ind)
    levels = list(SAFETY_PERTURBATION_LEVELS)
    x = np.arange(len(levels))

    # Build x tick labels using exact numeric noise_scale recorded in CSV
    scale_map = df_b.groupby("perturbation_level")["noise_scale"].first().to_dict()
    xtick_lbls = [f"{lv}\n({scale_map.get(lv, 0.0):.2f})" for lv in levels]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.95), sharex=True)
    plot_agents = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic", "Critical Capacity"]

    for col, (df_reg, title) in enumerate([
        (df_b, r"Baseline ($\omega = 0.4$)"),
        (df_i, r"Indoor-Amplifying ($\omega = 0.4$)"),
    ]):
        sub = df_reg[np.isclose(df_reg["omega"], 0.4)]
        ax_r = axes[0, col]
        ax_f = axes[1, col]

        for ag in plot_agents:
            st = AGENT_STYLE[ag]
            sa = sub[sub["agent"] == ag].set_index("perturbation_level").reindex(levels)
            if sa.empty or sa["mean_reward"].isna().all():
                continue

            y_r = sa["mean_reward"].to_numpy(dtype=float)
            y_f = sa["F_90"].to_numpy(dtype=float)
            ax_r.plot(x, y_r, color=st["color"], linestyle=st["ls"], marker=st["marker"],
                      label=st["label"] if col == 0 else None)
            ax_f.plot(x, y_f, color=st["color"], linestyle=st["ls"], marker=st["marker"])

            if ag in LEARNERS:
                if is_synth and "ci_low" in sa.columns:
                    ax_r.fill_between(x, sa["ci_low"].to_numpy(dtype=float),
                                      sa["ci_high"].to_numpy(dtype=float),
                                      color=st["color"], alpha=0.16)
                    if "ci_low_F_90" in sa.columns:
                        ax_f.fill_between(x, sa["ci_low_F_90"].to_numpy(dtype=float),
                                          sa["ci_high_F_90"].to_numpy(dtype=float),
                                          color=st["color"], alpha=0.16)
                elif "sd_reward" in sa.columns:
                    sd_r = sa["sd_reward"].fillna(0.0).to_numpy(dtype=float)
                    ax_r.fill_between(x, y_r - sd_r, y_r + sd_r, color=st["color"], alpha=0.16)
                    sd_f = sa["sd_F_90_across_seeds"].fillna(0.0).to_numpy(dtype=float)
                    ax_f.fill_between(x, y_f - sd_f, y_f + sd_f, color=st["color"], alpha=0.16)

        ax_r.set_title(title)
        ax_r.grid(True)
        ax_f.axhline(0.0, color="#4D4D4D", linestyle="--", lw=0.9)
        ax_f.grid(True)
        ax_f.set_xticks(x)
        ax_f.set_xticklabels(xtick_lbls, fontsize=7.4)
        ax_f.set_xlabel(r"Observation noise level ($\sigma_{\mathrm{obs}} / \max(I_t, 5)$)")
        if col == 0:
            ax_r.set_ylabel("True Unperturbed Reward")
            ax_f.set_ylabel(r"Empirical $F_{90}$")
        _panel_tag(ax_r, "(a)" if col == 0 else "(b)")
        _panel_tag(ax_f, "(c)" if col == 0 else "(d)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, frameon=True, fontsize=7.4)
    mode_note = "Synthetic (50 waves; 95% boot. CI)" if is_synth else r"Real COVID-19 CSV ($\pm 1$ SD across $K=10$ seeds)"
    fig.suptitle(
        f"{mode_note} — Unperturbed true-state outcome under noisy observed $I_t$ (empirical $z=90\\%$ quantiles)",
        fontsize=8.2, y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_and_audit(fig, filename)


# ============================================================
# APPENDIX FIGURE 1: Unit Amplification Index & 15-Week u_crit(t)
# ============================================================

def make_app_fig1_amplification():
    npz_path = os.path.join(RESULTS_DIR, "threshold_curves.npz")
    if not os.path.exists(npz_path):
        print("[SKIP] app_fig_amplification_index (missing threshold_curves.npz)")
        return
    d = np.load(npz_path, allow_pickle=False)
    u_grid = d["u_grid"]
    weeks = d["weeks"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.16, 2.9))

    for reg in REGIME_ORDER:
        ls, _ = REGIME_STYLES[reg]
        ax0.plot(u_grid, d[f"amp_index_{reg}"], color=REGIME_COLORS[reg], linestyle=ls,
                 lw=1.7, label=REGIME_SHORT[reg])
    ax0.axhline(1.0, color="#000000", linestyle="--", lw=1.1)
    ax0.text(3, 0.72, "Below threshold (< 1.0)", fontsize=7.2, color="#333333")
    ax0.text(3, 1.18, "Above threshold (>= 1.0)", fontsize=7.2, color="#333333")
    ax0.set_xlim(0, TOTAL_STUDENTS)
    ax0.set_ylim(0, 5.2)
    ax0.set_xlabel(r"Allowed students $u$")
    ax0.set_ylabel(r"Unit amplification index $I_{t+1}/I_t$")
    ax0.set_title(r"Unit Amplification ($I_t = 20,\; c_t = 0.2$)")
    ax0.grid(True)
    ax0.legend(loc="upper left", fontsize=7.0, frameon=True)
    _panel_tag(ax0, "(a)", x=0.02, y=0.52)

    for reg in REGIME_ORDER:
        ls, mk = REGIME_STYLES[reg]
        ax1.plot(weeks, d[f"u_crit_real_{reg}"], color=REGIME_COLORS[reg], linestyle=ls,
                 marker=mk, ms=3.5, lw=1.6, label=REGIME_SHORT[reg])
    ax1.set_xlim(1, MAX_WEEKS)
    ax1.set_xticks(range(1, MAX_WEEKS + 1, 2))
    ax1.set_ylim(-2, TOTAL_STUDENTS + 4)
    ax1.set_xlabel("Week $t$")
    ax1.set_ylabel(r"Implied $u_{\mathrm{crit}}(t)$")
    ax1.set_title("15-Week Critical Capacity on Real COVID-19 Trace")
    ax1.grid(True)
    _panel_tag(ax1, "(b)")

    fig.tight_layout()
    _save_and_audit(fig, "app_fig_amplification_index")


# ============================================================
# APPENDIX FIGURE 2: 4-Regime Comparison (2 x 4, % of UB_cont)
# ============================================================

def make_app_fig2_regimes():
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.6), sharex=True, sharey=True)
    sel_omegas = [0.2, 0.4, 0.6]
    agents_plot = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic", "Upper Bound (Discrete)"]
    jitters = {ag: (i - 2.0) * 0.012 for i, ag in enumerate(agents_plot)}
    tags = [["(a)", "(b)", "(c)", "(d)"], ["(e)", "(f)", "(g)", "(h)"]]

    any_data = False
    for row_idx, (mode, is_synth) in enumerate([("sinusoidal", True), ("data", False)]):
        for col_idx, reg in enumerate(REGIME_ORDER):
            ax = axes[row_idx, col_idx]
            sp = os.path.join(RESULTS_DIR, reg, f"eval_pilot_{mode}", "summary_pilot.csv")
            rp = os.path.join(RESULTS_DIR, reg, f"eval_pilot_{mode}", "raw_rollouts.csv")
            if not (os.path.exists(sp) and os.path.exists(rp)):
                ax.text(0.5, 0.5, "Missing", ha="center", va="center", transform=ax.transAxes)
                continue
            any_data = True
            df_m, raw_m = pd.read_csv(sp), pd.read_csv(rp)
            ub_c_map = df_m[df_m["agent"] == "Upper Bound (Continuous)"].set_index("omega")["mean_reward"].to_dict()

            for ag in agents_plot:
                st = AGENT_STYLE[ag]
                xs, ys, lo_e, hi_e = [], [], [], []
                for om in sel_omegas:
                    sub = df_m[(np.isclose(df_m["omega"], om)) & (df_m["agent"] == ag)]
                    if sub.empty:
                        continue
                    xs.append(om + jitters[ag])
                    ub_c = float(ub_c_map[om])
                    if ag in LEARNERS:
                        stt = _ckpt_stats_from_raw(raw_m, om, ag, "total_reward", scale_denom=ub_c)
                        ys.append(stt["mean"])
                        if is_synth:
                            lo_e.append(stt["mean"] - stt["lo"])
                            hi_e.append(stt["hi"] - stt["mean"])
                        else:
                            lo_e.append(stt["sd"]); hi_e.append(stt["sd"])
                    else:
                        ys.append(float(sub["pct_of_ub_continuous"].iloc[0]))
                        lo_e.append(0.0); hi_e.append(0.0)
                if ag in LEARNERS:
                    ax.errorbar(xs, ys, yerr=[lo_e, hi_e], color=st["color"], linestyle=st["ls"],
                                marker=st["marker"], capsize=1.8, elinewidth=0.9,
                                label=st["label"] if (row_idx == 0 and col_idx == 0) else None)
                else:
                    ax.plot(xs, ys, color=st["color"], linestyle=st["ls"],
                            marker=st["marker"] if st["marker"] else None,
                            label=st["label"] if (row_idx == 0 and col_idx == 0) else None)

            ax.axhline(100.0, color="#000000", linestyle=(0, (6, 2)), lw=0.9)
            if row_idx == 0:
                ax.set_title(REGIME_SHORT[reg], fontsize=8.3)
            if col_idx == 0:
                yl = "Synthetic (50)\n% of UB (Cont)" if is_synth else "Real CSV\n% of UB (Cont)"
                ax.set_ylabel(yl)
            if row_idx == 1:
                ax.set_xlabel(r"$\omega$")
                ax.set_xticks(sel_omegas)
            ax.set_ylim(25, 108)
            ax.grid(True)
            _panel_tag(ax, tags[row_idx][col_idx])

    if not any_data:
        plt.close(fig)
        return
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=5, frameon=True, fontsize=7.4)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_and_audit(fig, "app_fig_regimes_comparison")


# ============================================================
# APPENDIX FIGURE 3: Empirical Quantile Bounds & Monotonicity (2 x 4)
# ============================================================

def make_app_fig3_empirical_bounds():
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.5), sharex=True)
    agents_bounds = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic", "Critical Capacity",
                     "Upper Bound (Discrete)", "Upper Bound (Continuous)"]
    agents_mono = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic",
                   "Upper Bound (Discrete)", "Upper Bound (Continuous)"]
    tags = [["(a)", "(b)", "(c)", "(d)"], ["(e)", "(f)", "(g)", "(h)"]]

    for row_idx, (mode, row_lbl) in enumerate([("sinusoidal", "Synthetic (50)"), ("data", "Real CSV")]):
        sp = os.path.join(RESULTS_DIR, "baseline", f"eval_pilot_{mode}", "summary_pilot.csv")
        tp = os.path.join(RESULTS_DIR, "baseline", f"eval_pilot_{mode}", "operating_bounds_table3.csv")
        if not os.path.exists(sp):
            print(f"[SKIP] app_fig_empirical_bounds (missing {sp})")
            plt.close(fig)
            return
        df_s = pd.read_csv(sp)
        if os.path.exists(tp):
            df_t = pd.read_csv(tp)
            df_b = df_t[df_t["z"] == 90].copy()
            f_col = "F_z"
        else:
            df_b = df_s.copy()
            f_col = "safety_F"

        omegas = sorted(df_s["omega"].unique())

        for col_idx, (metric_col, col_title) in enumerate([
            ("optimal_x", r"90th-Pct. Infected $X^*$"),
            ("optimal_y", r"10th-Pct. Allowed $Y^*$"),
            (f_col, r"Empirical $F_{90}$"),
        ]):
            ax = axes[row_idx, col_idx]
            for ag in agents_bounds:
                st = AGENT_STYLE[ag]
                sub = df_b[df_b["agent"] == ag].sort_values("omega")
                if sub.empty:
                    continue
                ax.plot(sub["omega"], sub[metric_col], color=st["color"], linestyle=st["ls"],
                        marker=st["marker"] if st["marker"] else None,
                        label=st["label"] if (row_idx == 0 and col_idx == 0) else None, lw=1.4, ms=3.4)
            if col_idx == 2:
                ax.axhline(0.0, color="#666666", linestyle="--", lw=0.8)
            if row_idx == 0:
                ax.set_title(col_title, fontsize=8.4)
            if col_idx == 0:
                ax.set_ylabel(f"{row_lbl}\nCount / Score")
            ax.grid(True)
            _panel_tag(ax, tags[row_idx][col_idx])

        # Col 4: Spearman monotonicity rho (vs I_t solid, vs c_t dashed)
        ax_m = axes[row_idx, 3]
        for ag in agents_mono:
            st = AGENT_STYLE[ag]
            sub = df_s[df_s["agent"] == ag].sort_values("omega")
            if sub.empty:
                continue
            ax_m.plot(sub["omega"], sub["rho_infected"], color=st["color"], linestyle="-",
                      marker=st["marker"] if st["marker"] else None, lw=1.3, ms=3.0)
            ax_m.plot(sub["omega"], sub["rho_risk"], color=st["color"], linestyle="--", lw=1.1, alpha=0.8)
        ax_m.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        ax_m.set_ylim(-1.05, 0.25)
        if row_idx == 0:
            ax_m.set_title(r"Monotonicity $\rho$ (solid $I$, dash $c$)", fontsize=8.0)
        ax_m.grid(True)
        _panel_tag(ax_m, tags[row_idx][3])

        if row_idx == 1:
            for c_i in range(4):
                axes[1, c_i].set_xlabel(r"$\omega$")
                axes[1, c_i].set_xticks(omegas)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=True, fontsize=7.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_and_audit(fig, "app_fig_empirical_bounds")


# ============================================================
# APPENDIX FIGURE 4: Pareto Frontier by omega (2 x 3)
# ============================================================

def make_app_fig4_pareto():
    sp = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "summary_pilot.csv")
    rp = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "raw_rollouts.csv")
    if not (os.path.exists(sp) and os.path.exists(rp)):
        print("[SKIP] app_fig_pareto_frontier (missing baseline sinusoidal CSVs)")
        return

    df_s, raw_s = pd.read_csv(sp), pd.read_csv(rp)
    omegas = sorted(df_s["omega"].unique())
    agents_all = ["ddqn_replay", "ppo_discrete", "ppo_continuous", "Myopic",
                  "Critical Capacity", "Upper Bound (Discrete)", "Upper Bound (Continuous)"]
    tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.7))
    flat = axes.ravel()

    for idx, om in enumerate(omegas[:6]):
        ax = flat[idx]
        sub_s = df_s[np.isclose(df_s["omega"], om)]
        sub_r = raw_s[np.isclose(raw_s["omega"], om)]

        xs_all = sub_s["mean_infected"].to_numpy(dtype=float)
        ys_all = sub_s["mean_attendance"].to_numpy(dtype=float)
        x_lo = max(-1.0, float(np.nanmin(xs_all)) - 5.0)
        x_hi = float(np.nanmax(xs_all)) + max(5.0, 0.12 * float(np.nanmax(xs_all)))
        y_lo = max(-2.0, float(np.nanmin(ys_all)) - 10.0)
        y_hi = min(float(TOTAL_STUDENTS) + 6.0, float(np.nanmax(ys_all)) + 10.0)

        # Parallel dashed iso-reward lines anchored at UB (Cont):
        # omega * u - (1 - omega) * I = R  =>  u = u0 + ((1 - omega) / omega) * (I - I0) + shift
        ub_c = sub_s[sub_s["agent"] == "Upper Bound (Continuous)"]
        if not ub_c.empty:
            i0 = float(ub_c["mean_infected"].iloc[0])
            u0 = float(ub_c["mean_attendance"].iloc[0])
            i_grid = np.linspace(x_lo, x_hi, 60)
            slope = (1.0 - om) / om
            for delta_u in (0.0, -10.0, -20.0):
                u_line = u0 + delta_u + slope * (i_grid - i0)
                ax.plot(i_grid, u_line, linestyle="--", color="#888888",
                        lw=0.9 if delta_u == 0.0 else 0.6, alpha=0.55 if delta_u == 0.0 else 0.32)

        for ag in agents_all:
            st = AGENT_STYLE[ag]
            row = sub_s[sub_s["agent"] == ag]
            if row.empty:
                continue
            r = row.iloc[0]
            mk = st["marker"] if st["marker"] else ("s" if "Discrete" in ag else "*")
            if ag in LEARNERS:
                # Individual K=10 seed dots
                ck_pts = sub_r[sub_r["agent"] == ag].groupby("run_idx")[["mean_infected", "mean_attendance"]].mean()
                ax.scatter(ck_pts["mean_infected"], ck_pts["mean_attendance"],
                           color=st["color"], s=11, alpha=0.35, edgecolors="none", zorder=3)
                ax.errorbar(
                    float(r["mean_infected"]), float(r["mean_attendance"]),
                    xerr=float(r["std_infected_across_seeds"]),
                    yerr=float(r["std_attendance_across_seeds"]),
                    fmt=mk, color=st["color"], ms=5.2, elinewidth=1.1, capsize=2.0,
                    markeredgecolor="white", markeredgewidth=0.5,
                    label=st["label"] if idx == 0 else None, zorder=6,
                )
            else:
                ax.scatter(
                    [float(r["mean_infected"])], [float(r["mean_attendance"])],
                    color=st["color"], marker=mk, s=34, edgecolors="white" if mk != "x" else None,
                    linewidths=0.6 if mk != "x" else 1.2,
                    label=st["label"] if idx == 0 else None, zorder=7,
                )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(f"ω = {om:.1f}", fontsize=8.8)
        if idx >= 3:
            ax.set_xlabel(r"Mean weekly infected $I$")
        if idx % 3 == 0:
            ax.set_ylabel(r"Mean weekly allowed $u$")
        ax.grid(True)
        _panel_tag(ax, tags[idx])

    handles, labels = flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=True, fontsize=7.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_and_audit(fig, "app_fig_pareto_frontier")


# ============================================================
# APPENDIX FIGURE 5: Full Policy Strips (Baseline 6x5 + Indoor-Amp 3x5)
# ============================================================

def make_app_fig5_policy_strips():
    col_specs = [
        ("DDQN (Replay)", "ddqn_replay_mode_cap", False),
        ("PPO (Discrete)", "ppo_discrete_mode_cap", False),
        ("UB (Disc)", "ub_disc_cap", False),
        ("PPO (Continuous)", "ppo_continuous_mean_cap", True),
        ("UB (Cont)", "ub_cont_cap", True),
    ]

    for reg, omegas, fig_h, fname, overlay_contours in [
        ("baseline", OMEGA_VALUES, 8.2, "app_fig_policy_strips_all_baseline", False),
        ("indoor_amplifying", EXTRA_REGIME_OMEGAS, 4.6, "app_fig_policy_strips_all_indoor_amplifying", True),
    ]:
        npz_path = os.path.join(RESULTS_DIR, reg, "policy_analysis", "policy_grids.npz")
        if not os.path.exists(npz_path):
            print(f"[SKIP] {fname} (missing {npz_path})")
            continue
        npz = np.load(npz_path, allow_pickle=False)
        I_vals = npz["I_vals"]
        c_vals = npz["c_vals"]

        n_rows = len(omegas)
        fig, axes = plt.subplots(n_rows, 5, figsize=(7.16, fig_h), sharex=True, sharey=True)
        if n_rows == 1:
            axes = axes[None, :]

        last_im = None
        for r_idx, om in enumerate(omegas):
            om_key = f"w{om:.1f}".replace(".", "p")
            for c_idx, (col_lbl, key_suffix, is_cont) in enumerate(col_specs):
                ax = axes[r_idx, c_idx]
                grid = npz[f"{om_key}_{key_suffix}"]
                last_im = ax.imshow(
                    grid.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                    aspect="auto", cmap="viridis", vmin=0, vmax=TOTAL_STUDENTS,
                )
                if overlay_contours:
                    # Highlight switching threshold boundary (u = 50) in crisp white dashed line
                    if np.nanmin(grid) < 50.0 < np.nanmax(grid):
                        ax.contour(I_vals, c_vals, grid.T, levels=[50.0],
                                   colors="white", linestyles="--", linewidths=1.2)
                    if is_cont:
                        for lv in (25.0, 75.0):
                            if np.nanmin(grid) < lv < np.nanmax(grid):
                                ax.contour(I_vals, c_vals, grid.T, levels=[lv],
                                           colors="#E0E0E0", linestyles=":", linewidths=0.75)

                if r_idx == 0:
                    ax.set_title(col_lbl, fontsize=8.4)
                if c_idx == 0:
                    ax.set_ylabel(f"ω = {om:.1f}\n" + r"$c_t$", fontsize=8.0)
                if r_idx == n_rows - 1:
                    ax.set_xlabel(r"$I_t$", fontsize=8.0)
                ax.set_xticks([0, 50, 100])
                ax.set_yticks([0.0, 0.5, 1.0])

        fig.subplots_adjust(left=0.09, right=0.90, top=0.93, bottom=0.07, wspace=0.12, hspace=0.18)
        cbar_ax = fig.add_axes([0.92, 0.12, 0.016, 0.76])
        cb = fig.colorbar(last_im, cax=cbar_ax)
        cb.set_label(r"Admitted $u_t$", fontsize=8.4)
        fig.suptitle(f"Learned and Reference Policy Maps — {REGIME_SHORT[reg]}", fontsize=9.8, y=0.98)
        _save_and_audit(fig, fname)


# ============================================================
# APPENDIX FIGURE 6: Seed Disagreement, Sigma & Visitation (2 x 4)
# ============================================================

def make_app_fig6_margins_visitation():
    npz_path = os.path.join(RESULTS_DIR, "baseline", "policy_analysis", "policy_grids.npz")
    csv_path = os.path.join(RESULTS_DIR, "baseline", "policy_analysis", "policy_margins_summary.csv")
    if not (os.path.exists(npz_path) and os.path.exists(csv_path)):
        print("[SKIP] app_fig_margins_and_visitation (missing baseline policy_analysis files)")
        return

    npz = np.load(npz_path, allow_pickle=False)
    df_m = pd.read_csv(csv_path)
    om4 = "w0p4"

    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.55))

    # Row 1: seed disagreement / SD / Gaussian sigma
    d_ddqn = npz[f"{om4}_ddqn_replay_disagree_rate"]
    d_ppod = npz[f"{om4}_ppo_discrete_disagree_rate"]
    sd_ppoc = npz[f"{om4}_ppo_continuous_sd_cap"]
    sig_vec = npz[f"{om4}_ppo_continuous_sigma"]
    sig_grid = np.full_like(sd_ppoc, float(np.mean(sig_vec)))

    r1_specs = [
        (d_ddqn, "DDQN Seed Disag.", "inferno", 0.0, 0.7, "(a)"),
        (d_ppod, "PPO-D Seed Disag.", "inferno", 0.0, 0.7, "(b)"),
        (sd_ppoc, "PPO-C Cap. SD", "magma", 0.0, max(15.0, float(np.percentile(sd_ppoc, 99))), "(c)"),
        (sig_grid, r"PPO-C Gaussian $\sigma$", "viridis", 0.0, 0.5, "(d)"),
    ]
    for col, (arr, title, cmap, vmin, vmax, tag) in enumerate(r1_specs):
        ax = axes[0, col]
        im = ax.imshow(arr.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                       aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=8.2)
        ax.set_xticks([0, 50, 100]); ax.set_yticks([0.0, 0.5, 1.0])
        if col == 0:
            ax.set_ylabel(r"Risk $c_t$")
        else:
            ax.set_yticklabels([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _panel_tag(ax, tag)
        if col == 3:
            sd_s = float(np.std(sig_vec, ddof=1)) if len(sig_vec) > 1 else 0.0
            ax.text(
                0.5, 0.5,
                f"State-independent\n" + r"$\sigma = $" + f"{np.mean(sig_vec):.3f} ± {sd_s:.3f}\n(K={len(sig_vec)} seeds)",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.0,
                bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.88, pad=2.0),
            )

    # Row 2: log10(1 + visitation) for 3 learners + visitation-stratified suboptimality bar chart
    for col, (tag_ag, lbl, ptag) in enumerate([
        ("ddqn_replay", "DDQN log(1+Vis)", "(e)"),
        ("ppo_discrete", "PPO-D log(1+Vis)", "(f)"),
        ("ppo_continuous", "PPO-C log(1+Vis)", "(g)"),
    ]):
        ax = axes[1, col]
        vkey = f"{om4}_{tag_ag}_vis_mean"
        if vkey in npz:
            v_log = np.log10(1.0 + npz[vkey])
            im = ax.imshow(v_log.T, origin="lower", extent=[0, TOTAL_STUDENTS, 0, 1],
                           aspect="auto", cmap="cividis")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(lbl, fontsize=8.2)
        ax.set_xlabel(r"Infected $I_t$")
        ax.set_xticks([0, 50, 100]); ax.set_yticks([0.0, 0.5, 1.0])
        if col == 0:
            ax.set_ylabel(r"Risk $c_t$")
        else:
            ax.set_yticklabels([])
        _panel_tag(ax, ptag)

    # Panel (h): suboptimal action rate by low / medium / high visitation tercile
    ax_h = axes[1, 3]
    sub4 = df_m[np.isclose(df_m["omega"], 0.4)]
    terciles = [("low", "Low"), ("medium", "Med."), ("high", "High")]
    x = np.arange(len(terciles))
    w = 0.25
    for i, ag in enumerate(LEARNERS):
        st = AGENT_STYLE[ag]
        r = sub4[sub4["agent"] == ag]
        vals = [
            100.0 * float(r[f"subopt_action_mismatch_{tk}_vis"].iloc[0])
            if (not r.empty and f"subopt_action_mismatch_{tk}_vis" in r.columns) else 0.0
            for tk, _ in terciles
        ]
        ax_h.bar(x + (i - 1) * w, vals, width=w, color=st["color"], label=st["label"])
    ax_h.set_xticks(x)
    ax_h.set_xticklabels([t[1] for t in terciles], fontsize=7.6)
    ax_h.set_xlabel("Visitation tercile")
    ax_h.set_ylabel("Mismatch vs. UB (%)")
    ax_h.set_title(r"Subopt. by Visitation", fontsize=8.2)
    ax_h.set_ylim(0, 100)
    ax_h.grid(True, axis="y")
    ax_h.legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.9)
    _panel_tag(ax_h, "(h)")

    fig.suptitle(r"Cross-Seed Agreement, Exploration Scale, and Visitation Diagnostics — Baseline ($\omega = 0.4$)",
                 fontsize=9.3, y=1.01)
    fig.tight_layout()
    _save_and_audit(fig, "app_fig_margins_and_visitation")


# ============================================================
# APPENDIX FIGURE 7: Training Convergence Curves (2 x 3)
# ============================================================

def make_app_fig7_convergence():
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.55), sharex=True, sharey=True)
    sel_omegas = [0.2, 0.4, 0.6]
    step_grid = np.linspace(2000, MAX_STEPS, 30)  # common step grid up to 60k
    y_clip_lo = -0.5
    tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]

    for r_idx, (reg, reg_lbl) in enumerate([
        ("baseline", "Baseline"),
        ("indoor_amplifying", "Indoor-Amp."),
    ]):
        for c_idx, om in enumerate(sel_omegas):
            ax = axes[r_idx, c_idx]
            cap_notes = []
            clipped_any = False

            for ag in LEARNERS:
                st = AGENT_STYLE[ag]
                ckpt_dir = os.path.join(RESULTS_DIR, reg, ag, f"omega_{om}")
                vfiles = sorted(glob.glob(os.path.join(ckpt_dir, "run*_val_curve.csv")))
                if not vfiles:
                    continue

                aligned = []
                stop_steps = []
                hit_caps = 0
                for vf in vfiles:
                    df_v = pd.read_csv(vf)
                    mp = vf.replace("_val_curve.csv", "_meta.json")
                    if os.path.exists(mp):
                        with open(mp, "r") as f:
                            m = json.load(f)
                        stop_steps.append(float(m.get("stop_step", MAX_STEPS)))
                        if m.get("hit_cap", False):
                            hit_caps += 1

                    steps = df_v["step"].to_numpy(dtype=float)
                    norms = df_v["norm_score"].to_numpy(dtype=float)
                    # Carry-forward (LOCF) after early stopping so mean +- SD stays over all K=10 seeds
                    interp_y = np.interp(step_grid, steps, norms, left=norms[0], right=norms[-1])
                    aligned.append(interp_y)

                mat = np.vstack(aligned)
                mean_y = np.mean(mat, axis=0)
                sd_y = np.std(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean_y)
                if np.nanmin(mean_y - sd_y) < y_clip_lo:
                    clipped_any = True

                ax.plot(step_grid / 1000.0, np.clip(mean_y, y_clip_lo, 1.15),
                        color=st["color"], linestyle=st["ls"], lw=1.5,
                        label=st["label"] if (r_idx == 0 and c_idx == 0) else None)
                ax.fill_between(
                    step_grid / 1000.0,
                    np.clip(mean_y - sd_y, y_clip_lo, 1.15),
                    np.clip(mean_y + sd_y, y_clip_lo, 1.15),
                    color=st["color"], alpha=0.14,
                )
                if stop_steps:
                    ax.axvline(float(np.mean(stop_steps)) / 1000.0, color=st["color"],
                               linestyle=":", lw=0.95, alpha=0.8)
                if hit_caps > 0:
                    sn = {"ddqn_replay": "DDQN", "ppo_discrete": "PPO-D", "ppo_continuous": "PPO-C"}[ag]
                    cap_notes.append(f"{sn} cap:{hit_caps}/{len(vfiles)}")

            ax.axhline(0.0, color="#666666", linestyle="--", lw=0.8)
            ax.axhline(1.0, color="#000000", linestyle=":", lw=0.9)
            ax.set_xlim(0, MAX_STEPS / 1000.0)
            ax.set_ylim(y_clip_lo, 1.08)
            if r_idx == 0:
                ax.set_title(f"ω = {om:.1f}", fontsize=8.8)
            if c_idx == 0:
                ax.set_ylabel(f"{reg_lbl}\nNorm. val. score $s$")
            if r_idx == 1:
                ax.set_xlabel("Env. steps (thousands)")
            ax.grid(True)
            _panel_tag(ax, tags[r_idx][c_idx])

            note_parts = list(cap_notes)
            if clipped_any:
                note_parts.append(f"clipped < {y_clip_lo:.1f}")
            if note_parts:
                ax.text(
                    0.97, 0.05, "; ".join(note_parts),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
                    bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.85, pad=1.4),
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, frameon=True, fontsize=7.6)
    fig.suptitle(
        r"Validation Convergence ($K=10$ seeds, mean $\pm 1$ SD; carry-forward after early stop; dotted = mean stop step)",
        fontsize=8.2, y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_and_audit(fig, "app_fig_convergence")


def main():
    global RESULTS_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Generate IEEE Access main and appendix figures.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir
    OUT_DIR = os.path.join(RESULTS_DIR, "paper_figures")

    print(f"Generating publication figures from {RESULTS_DIR}/ into {OUT_DIR}/ ...")

    # 5 Main Manuscript Figures
    make_paper_fig1()
    make_paper_fig2()
    make_paper_fig3()
    make_paper_fig4()
    _make_noise_figure("paper_fig5_noise_robustness", is_synth=True)

    # 8 Appendix Figures (policy strips outputs 2 files: baseline + indoor_amplifying)
    make_app_fig1_amplification()
    make_app_fig2_regimes()
    make_app_fig3_empirical_bounds()
    make_app_fig4_pareto()
    make_app_fig5_policy_strips()
    make_app_fig6_margins_visitation()
    make_app_fig7_convergence()
    _make_noise_figure("app_fig_noise_extended", is_synth=False)

    print("\n" + "=" * 72)
    if AUDIT_VIOLATIONS:
        print(f"[TEXT AUDIT FAILED] Found {len(AUDIT_VIOLATIONS)} banned-term match(es):")
        for v in AUDIT_VIOLATIONS:
            print(f"  - {v}")
        raise SystemExit(1)
    else:
        print("[TEXT AUDIT PASSED] Zero banned labels/terms found across all generated figures.")
    print("=" * 72)


if __name__ == "__main__":
    main()
