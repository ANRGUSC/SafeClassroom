#!/usr/bin/env python3
"""
export_revision_artifacts.py — Phase 4 publication figures and IEEE Access LaTeX tables
for the consolidated manuscript revision (Phases 1–3 outputs).

Reads completed outputs from:
  - --baseline-dir (default: results_final)
  - --sens-dir     (default: results_final_sensitivity)
  - aggregated_weekly_risk_levels.csv

Writes ONLY into <baseline-dir>/revision_artifacts/{figures,tables}/ without modifying
any existing checkpoints or evaluation outputs.

Figures (300 dpi .png + vector .pdf, Type 42 fonts, Okabe-Ito palette):
  1. rev_fig4_rolling_decomposition      — Revised Fig. 4 (Myopic -> Rolling_H5 -> DP + RL)
  2. rev_fig9_historical_and_noise       — Updated Fig. 9 (4 historical windows + fixed Eq. 9 noise)
  3. rev_app_fig12_noise_all             — Updated Appendix Fig. 12 (all 4 regimes x 3 omegas)
  4. rev_app_i0_sweep                    — Appendix: I0 in {0, 1, 10, 20, 32} sweep
  5. rev_app_b1_ppo_cat101               — Appendix: 101-action Categorical & hyperparam decomposition
  6. rev_app_b2_b3_obs_ablation          — Appendix: time & lagged-risk obs ablations + weekly deltas
  7. rev_app_c1_sensitivity_2x2          — Appendix: 2x2 closure x exposure structural sensitivity

LaTeX Tables (booktabs, captions strictly ABOVE tabulars):
  1. table5_updated_and_paired_contrasts.tex
  2. table6_policy_response_updated.tex
  3. table8_joint_compliance.tex
  4. table9_formal_recommendations.tex   (+ table9_corrected.csv)
  5. app_table_b1_ppo_cat101.tex
  6. app_table_b2_b3_obs.tex
  7. app_table_c1_sensitivity_2x2.tex
  8. app_table_c2_historical_provenance.tex

Includes an automated programmatic text audit on every generated figure AND LaTeX file.

Usage:
    python3 export_revision_artifacts.py --baseline-dir results_final --sens-dir results_final_sensitivity
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    EXTRA_REGIME_OMEGAS,
    HISTORICAL_DATA_FILE,
    OMEGA_VALUES,
    SAFETY_PERTURBATION_LEVELS,
    TOTAL_STUDENTS,
)

REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
REGIME_SHORT = {
    "baseline": "Baseline (0.5, 1.0)",
    "indoor_amplifying": "Indoor-Amp. (1.5, 0.2)",
    "severe": "Severe (1.5, 1.0)",
    "low_community": "Low-Comm. (0.5, 0.1)",
}
REGIME_TEX = {
    "baseline": "Baseline",
    "indoor_amplifying": "Indoor ampl.",
    "severe": "Severe",
    "low_community": "Low comm.",
}

# Okabe-Ito colorblind-safe palette
COLORS = {
    "ddqn_replay": "#0072B2",
    "ppo_discrete": "#D55E00",
    "ppo_continuous": "#009E73",
    "ppo_cat101": "#E69F00",
    "Myopic (U_3)": "#4D4D4D",
    "Myopic (U_any)": "#56B4E9",
    "Myopic": "#4D4D4D",
    "Critical Capacity": "#CC79A7",
    "Rolling_H5 (U_3)": "#8C6D31",
    "Rolling_H5 (U_any)": "#393B79",
    "DP (U_3)": "#000000",
    "DP (U_any)": "#000000",
}

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.2,
    "axes.linewidth": 0.75,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.color": "#999999",
})

BANNED_PATTERNS = [
    ("ddqn_online", re.compile(r"ddqn_online", re.IGNORECASE)),
    ("Beta word", re.compile(r"\bBeta\b")),
    ("beta word", re.compile(r"(?<!\\)\bbeta\b")),
    ("gamma=0.95", re.compile(r"(?:gamma|\\gamma)\s*=?\s*0\.95", re.IGNORECASE)),
    ("SafeCampus", re.compile(r"safecampus", re.IGNORECASE)),
    ("R0", re.compile(r"\bR_?0\b")),
    ("DFE", re.compile(r"\bDFE\b")),
    ("EE", re.compile(r"\bEE\b")),
    ("SIS", re.compile(r"\bSIS\b")),
    ("provably safe", re.compile(r"provably\s+safe", re.IGNORECASE)),
    ("guarantee", re.compile(r"guarantee", re.IGNORECASE)),
    ("predeclared", re.compile(r"predeclared", re.IGNORECASE)),
]

AUDIT_VIOLATIONS: List[str] = []


def _audit_text(source_name: str, text: str) -> None:
    cleaned = text.replace(r"\tilde{\beta}", "").replace(r"\beta", "")
    for label, pat in BANNED_PATTERNS:
        if pat.search(cleaned):
            AUDIT_VIOLATIONS.append(f"{source_name}: matched '{label}'")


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


def _save_fig(fig, fig_dir: str, name: str) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    for txt in _extract_fig_texts(fig):
        _audit_text(f"fig:{name}", txt)
    png_path = os.path.join(fig_dir, f"{name}.png")
    pdf_path = os.path.join(fig_dir, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {png_path} & .pdf")


def _write_tex(tab_dir: str, filename: str, content: str) -> None:
    os.makedirs(tab_dir, exist_ok=True)
    _audit_text(f"tex:{filename}", content)
    path = os.path.join(tab_dir, filename)
    with open(path, "w") as f:
        f.write(content.rstrip() + "\n")
    print(f"Saved table:  {path}")


def _panel_tag(ax, tag: str, x: float = 0.02, y: float = 0.96) -> None:
    ax.text(
        x, y, tag, transform=ax.transAxes,
        fontsize=8.6, fontweight="bold", va="top", ha="left",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
        zorder=20,
    )


# ============================================================
# PAIRED BOOTSTRAP HELPERS (EXACT MATCH WITH PHASE 1)
# ============================================================

def paired_two_stage_bootstrap_diff(
    A: np.ndarray, B: np.ndarray, n_boot: int = 10_000, seed: int = 42
) -> Dict[str, float]:
    """
    A: shape (Ka, W), B: shape (Kb, W) on the SAME W synthetic sequences.
    Resamples W sequences jointly and (if Ka>1 or Kb>1) seeds independently.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    Ka, W = A.shape
    Kb, Wb = B.shape
    assert W == Wb
    rng = np.random.default_rng(seed)
    w_idx = rng.integers(0, W, size=(n_boot, W))
    if Ka > 1:
        ka_idx = rng.integers(0, Ka, size=(n_boot, Ka))
        mean_a = A[ka_idx[:, :, None], w_idx[:, None, :]].mean(axis=(1, 2))
    else:
        mean_a = A[0][w_idx].mean(axis=1)
    if Kb > 1:
        kb_idx = rng.integers(0, Kb, size=(n_boot, Kb))
        mean_b = B[kb_idx[:, :, None], w_idx[:, None, :]].mean(axis=(1, 2))
    else:
        mean_b = B[0][w_idx].mean(axis=1)
    diffs = mean_a - mean_b
    return {
        "mean_a": float(A.mean()),
        "mean_b": float(B.mean()),
        "mean_diff": float(A.mean() - B.mean()),
        "ci95_lo": float(np.percentile(diffs, 2.5)),
        "ci95_hi": float(np.percentile(diffs, 97.5)),
    }


def marginal_two_stage_bootstrap_ci(
    A: np.ndarray, n_boot: int = 10_000, seed: int = 77
) -> Tuple[float, float]:
    """Return (mean, half_width_95_ci) over W sequences (and K seeds if K > 1)."""
    A = np.asarray(A, dtype=np.float64)
    K, W = A.shape
    rng = np.random.default_rng(seed)
    w_idx = rng.integers(0, W, size=(n_boot, W))
    if K > 1:
        k_idx = rng.integers(0, K, size=(n_boot, K))
        vals = A[k_idx[:, :, None], w_idx[:, None, :]].mean(axis=(1, 2))
    else:
        vals = A[0][w_idx].mean(axis=1)
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    return float(A.mean()), 0.5 * (hi - lo)


def classify_delta(mean_diff: float, lo: float, hi: float, delta: float) -> str:
    """Four-way classification matching Section 1.3 of revision_results_observations.md."""
    if lo > delta:
        return "A_clear"
    if hi < -delta:
        return "B_clear"
    if lo >= -delta and hi <= delta:
        return "tie"
    if lo > 0.0 and mean_diff > delta:
        return "A_likely"
    if hi < 0.0 and mean_diff < -delta:
        return "B_likely"
    return "inconclusive"


def _load_cell_reward_matrix(
    baseline_dir: str,
    rolling_raw: pd.DataFrame,
    regime: str,
    omega: float,
) -> Dict[str, np.ndarray]:
    """Load exact per-(seed, eval_seed) synthetic reward matrices from disk."""
    raw_path = os.path.join(baseline_dir, regime, "eval_pilot_sinusoidal", "raw_rollouts.csv")
    raw_df = pd.read_csv(raw_path)
    sub = raw_df[np.isclose(raw_df["omega"], omega)]
    waves = sorted(sub["eval_seed"].unique())
    w_pos = {w: i for i, w in enumerate(waves)}
    W = len(waves)

    mats: Dict[str, np.ndarray] = {}
    for ag in ("ddqn_replay", "ppo_discrete", "ppo_continuous", "Critical Capacity"):
        ag_df = sub[sub["agent"] == ag]
        if ag_df.empty:
            continue
        runs = sorted(ag_df["run_idx"].unique())
        r_pos = {r: i for i, r in enumerate(runs)}
        M = np.zeros((len(runs), W), dtype=np.float64)
        for _, row in ag_df.iterrows():
            M[r_pos[row["run_idx"]], w_pos[row["eval_seed"]]] = float(row["total_reward"])
        mats[ag] = M

    # Deterministic baselines & rolling horizon from rolling_raw.csv (guarantees exact shared waves)
    rsub = rolling_raw[
        (rolling_raw["regime"] == regime)
        & (rolling_raw["eval_mode"] == "sinusoidal")
        & (np.isclose(rolling_raw["omega"], omega))
    ]
    for aset, suffix in (("three_level", "U_3"), ("integer", "U_any")):
        for meth in ("Myopic", "Rolling_H2", "Rolling_H3", "Rolling_H5", "DP"):
            msub = rsub[(rsub["action_set"] == aset) & (rsub["method"] == meth)]
            if msub.empty:
                continue
            M = np.zeros((1, W), dtype=np.float64)
            for _, row in msub.iterrows():
                if row["eval_seed"] in w_pos:
                    M[0, w_pos[row["eval_seed"]]] = float(row["total_reward"])
            mats[f"{meth} ({suffix})"] = M

    return mats


# ============================================================
# FIGURE 1: REVISED FIG. 4 — ROLLING-HORIZON DECOMPOSITION
# ============================================================

def make_rev_fig4(baseline_dir: str, fig_dir: str) -> None:
    rh_path = os.path.join(baseline_dir, "rolling_horizon", "rolling_summary.csv")
    if not os.path.exists(rh_path):
        print(f"[SKIP] rev_fig4_rolling_decomposition (missing {rh_path})")
        return
    rh_df = pd.read_csv(rh_path)
    rh_s = rh_df[rh_df["eval_mode"] == "sinusoidal"]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9))
    tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, reg in enumerate(REGIME_ORDER):
        ax = axes[idx // 2, idx % 2]
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        sum_path = os.path.join(baseline_dir, reg, "eval_pilot_sinusoidal", "summary_pilot.csv")
        sp_df = pd.read_csv(sum_path) if os.path.exists(sum_path) else pd.DataFrame()

        x = np.arange(len(omegas), dtype=float)
        bw = 0.34

        for k, om in enumerate(omegas):
            sub_rh = rh_s[(rh_s["regime"] == reg) & (np.isclose(rh_s["omega"], om))]

            def _get(aset: str, meth: str) -> float:
                s = sub_rh[(sub_rh["action_set"] == aset) & (sub_rh["method"] == meth)]
                return float(s["mean_reward"].iloc[0]) if not s.empty else np.nan

            # Three-level stack at x[k] - bw/2 - 0.02
            m3 = _get("three_level", "Myopic")
            r3 = _get("three_level", "Rolling_H5")
            d3 = _get("three_level", "DP")
            x3 = x[k] - bw / 2 - 0.02
            g3_rh = max(0.0, r3 - m3)
            g3_dp = max(0.0, d3 - r3)
            ax.bar(x3, m3, width=bw, color="#C7C7C7", edgecolor="#4D4D4D", linewidth=0.6,
                   label="Myopic base" if (idx == 0 and k == 0) else None)
            ax.bar(x3, g3_rh, bottom=m3, width=bw, color="#56B4E9", edgecolor="#2B5C7A", linewidth=0.6,
                   label=r"Rolling $H=5$ gain (current $c_t$)" if (idx == 0 and k == 0) else None)
            ax.bar(x3, g3_dp, bottom=m3 + g3_rh, width=bw, color="#F0E442", edgecolor="#8C7E1F", linewidth=0.6,
                   label="Remaining clairvoyant DP gap" if (idx == 0 and k == 0) else None)

            # Integer-resolution stack at x[k] + bw/2 + 0.02
            ma = _get("integer", "Myopic")
            ra = _get("integer", "Rolling_H5")
            da = _get("integer", "DP")
            xa = x[k] + bw / 2 + 0.02
            ga_rh = max(0.0, ra - ma)
            ga_dp = max(0.0, da - ra)
            ax.bar(xa, ma, width=bw, color="#E0E0E0", edgecolor="#4D4D4D", linewidth=0.6, hatch="///")
            ax.bar(xa, ga_rh, bottom=ma, width=bw, color="#56B4E9", edgecolor="#2B5C7A", linewidth=0.6, hatch="///")
            ax.bar(xa, ga_dp, bottom=ma + ga_rh, width=bw, color="#F0E442", edgecolor="#8C7E1F", linewidth=0.6, hatch="///")

            # Overlay learned agents
            if not sp_df.empty:
                for ag, xpos, mk, col, lbl in [
                    ("ddqn_replay", x3 - 0.06, "o", COLORS["ddqn_replay"], "DDQN (Replay)"),
                    ("ppo_discrete", x3 + 0.06, "s", COLORS["ppo_discrete"], "PPO (Discrete)"),
                    ("ppo_continuous", xa, "^", COLORS["ppo_continuous"], "PPO (Continuous)"),
                ]:
                    s_ag = sp_df[(np.isclose(sp_df["omega"], om)) & (sp_df["agent"] == ag)]
                    if not s_ag.empty:
                        val = float(s_ag["mean_reward"].iloc[0])
                        ax.scatter(
                            [xpos], [val], marker=mk, color=col, s=26, zorder=10,
                            edgecolor="white", linewidth=0.4,
                            label=lbl if (idx == 0 and k == 0) else None,
                        )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{om:.1f}" for om in omegas])
        ax.set_xlabel(r"Attendance weight $\omega$")
        if idx % 2 == 0:
            ax.set_ylabel("Mean 15-week reward")
        ax.set_title(REGIME_SHORT[reg])
        ax.grid(axis="y")
        _panel_tag(ax, tags[idx])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Add hatch explanation proxy
    from matplotlib.patches import Patch
    handles.append(Patch(facecolor="white", edgecolor="#4D4D4D", hatch="///", label=r"Hatched bar: integer-res. ($\mathcal{U}_{\mathrm{any}}$)"))
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, frameon=True, framealpha=0.92, columnspacing=1.0, handletextpad=0.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, fig_dir, "rev_fig4_rolling_decomposition")


# ============================================================
# FIGURE 2: UPDATED FIG. 9 — 4 HISTORICAL WINDOWS + EQ. 9 NOISE
# ============================================================

def make_rev_fig9(baseline_dir: str, fig_dir: str) -> None:
    agg_csv = HISTORICAL_DATA_FILE
    meta_path = os.path.join(baseline_dir, "paired_stats", "historical_windows_metadata.json")
    h4_path = os.path.join(baseline_dir, "paired_stats", "historical_4windows_summary.csv")
    if not all(os.path.exists(p) for p in (agg_csv, meta_path, h4_path)):
        print("[SKIP] rev_fig9_historical_and_noise (missing historical inputs)")
        return

    agg = pd.read_csv(agg_csv)
    with open(meta_path, "r") as f:
        meta = json.load(f)
    h4 = pd.read_csv(h4_path)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9))

    # (a) 73-week historical series with W1-W4 shaded bands
    ax0 = axes[0, 0]
    wk_idx = np.arange(len(agg))
    ax0.plot(wk_idx, agg["Risk-Level"].to_numpy(), color="#222222", lw=1.4, label="Weekly risk")
    win_cols = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]
    for wi, winfo in enumerate(meta["windows"]):
        s_i, e_i = int(winfo["start_idx"]), int(winfo["end_idx"])
        ax0.axvspan(s_i, e_i, color=win_cols[wi], alpha=0.22, label=f"{winfo['window_id']} ({winfo['start_date'][:7]})")
        ax0.text(0.5 * (s_i + e_i), 0.90, winfo["window_id"], ha="center", va="top",
                 fontsize=7.5, fontweight="bold", color="#222222")
    tick_pos = [0, 13, 28, 43, 58, 72]
    ax0.set_xticks(tick_pos)
    ax0.set_xticklabels([agg["Week"].iloc[i][:7] for i in tick_pos], rotation=28, ha="right", fontsize=6.8)
    ax0.set_ylim(0.0, 0.96)
    ax0.set_ylabel(r"Community risk $c_t$")
    ax0.set_title("Historical COVID-19 Risk (W1–W4)")
    ax0.grid(True)
    _panel_tag(ax0, "(a)")

    # (b) Four-window mean reward (% of DP_any) across key cases
    ax1 = axes[0, 1]
    key_cases = [
        ("baseline", 0.1, "Base 0.1"),
        ("baseline", 0.3, "Base 0.3"),
        ("baseline", 0.6, "Base 0.6"),
        ("indoor_amplifying", 0.2, "Ind 0.2"),
        ("indoor_amplifying", 0.6, "Ind 0.6"),
        ("severe", 0.2, "Sev 0.2"),
        ("severe", 0.6, "Sev 0.6"),
    ]
    agents_h = ["Myopic (U_3)", "Myopic (U_any)", "ppo_discrete", "ppo_continuous"]
    labels_h = {"Myopic (U_3)": r"Myopic ($\mathcal{U}_3$)", "Myopic (U_any)": r"Myopic ($\mathcal{U}_{\mathrm{any}}$)",
                "ppo_discrete": "PPO (Discrete)", "ppo_continuous": "PPO (Continuous)"}
    xc = np.arange(len(key_cases))
    wbar = 0.19
    for ai, ag in enumerate(agents_h):
        vals = []
        for reg, om, _ in key_cases:
            sub = h4[(h4["regime"] == reg) & (np.isclose(h4["omega"], om)) & (h4["agent"] == ag)]
            dp_a = h4[(h4["regime"] == reg) & (np.isclose(h4["omega"], om)) & (h4["agent"] == "DP (U_any)")]
            denom = float(dp_a["mean_reward"].mean()) if not dp_a.empty else np.nan
            num = float(sub["mean_reward"].mean()) if not sub.empty else np.nan
            vals.append(100.0 * num / denom if (denom and denom > 0) else np.nan)
        ax1.bar(xc + (ai - 1.5) * wbar, vals, width=wbar, color=COLORS[ag], label=labels_h[ag])
    ax1.axhline(100.0, color="#000000", ls=":", lw=0.9)
    ax1.set_xticks(xc)
    ax1.set_xticklabels([c[2] for c in key_cases], rotation=28, ha="right", fontsize=7.0)
    ax1.set_ylabel(r"4-window mean (% of DP $\mathcal{U}_{\mathrm{any}}$)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Historical Transfer (Mean over W1–W4)")
    ax1.grid(axis="y")
    ax1.legend(loc="lower right", fontsize=6.5, ncol=2, frameon=True, framealpha=0.9)
    _panel_tag(ax1, "(b)")

    # (c) Eq. (9) observation noise at omega = 0.4 across baseline, indoor_amp, severe
    ax2 = axes[1, 0]
    levels = list(SAFETY_PERTURBATION_LEVELS)
    sigmas = [0.0, 0.25, 0.5, 0.75, 1.0]
    for reg, ls, lbl_r in [
        ("baseline", "-", "Base"),
        ("indoor_amplifying", "--", "Ind-Amp"),
        ("severe", ":", "Severe"),
    ]:
        npath = os.path.join(baseline_dir, reg, "noise_sweep", "noise_perturbation_synthetic.csv")
        if not os.path.exists(npath):
            continue
        ndf = pd.read_csv(npath)
        ndf = ndf[np.isclose(ndf["omega"], 0.4)]
        for ag, mk in [("ppo_discrete", "s"), ("ppo_continuous", "^")]:
            sub = ndf[ndf["agent"] == ag].set_index("perturbation_level")
            base_r = float(sub.loc["none", "mean_reward"])
            rel = [100.0 * (float(sub.loc[lv, "mean_reward"]) - base_r) / abs(base_r) for lv in levels]
            ag_short = "PPO-D" if ag == "ppo_discrete" else "PPO-C"
            ax2.plot(sigmas, rel, linestyle=ls, marker=mk, color=COLORS[ag],
                     label=f"{ag_short} ({lbl_r})")
    ax2.axhline(0.0, color="#666666", lw=0.8)
    ax2.set_xticks(sigmas)
    ax2.set_xlabel(r"Reporting-error scale $\sigma$")
    ax2.set_ylabel("Relative reward change (%)")
    ax2.set_title(r"True-State Noise Sensitivity ($\omega=0.4$)")
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=6.3, ncol=2, frameon=True, framealpha=0.9)
    _panel_tag(ax2, "(c)")

    # (d) Eq. (9) observation noise in indoor_amplifying at omega = 0.2 (worst case) & 0.6
    ax3 = axes[1, 1]
    npath_ia = os.path.join(baseline_dir, "indoor_amplifying", "noise_sweep", "noise_perturbation_synthetic.csv")
    if os.path.exists(npath_ia):
        ndf = pd.read_csv(npath_ia)
        for om, ls in [(0.2, "-"), (0.6, "--")]:
            sub_om = ndf[np.isclose(ndf["omega"], om)]
            for ag, mk, lbl_a in [
                ("ddqn_replay", "o", "DDQN"),
                ("ppo_discrete", "s", "PPO-D"),
                ("ppo_continuous", "^", "PPO-C"),
                ("Critical Capacity", "x", "Crit. Cap."),
            ]:
                if om == 0.6 and ag == "Critical Capacity":
                    continue
                sub = sub_om[sub_om["agent"] == ag].set_index("perturbation_level")
                base_r = float(sub.loc["none", "mean_reward"])
                rel = [100.0 * (float(sub.loc[lv, "mean_reward"]) - base_r) / abs(base_r) for lv in levels]
                lbl = f"{lbl_a} ($\\omega={om:.1f}$)" if ag != "Critical Capacity" else "Crit. Cap. (flat)"
                ax3.plot(sigmas, rel, linestyle=ls, marker=mk, color=COLORS[ag], label=lbl)
    ax3.axhline(0.0, color="#666666", lw=0.8)
    ax3.set_xticks(sigmas)
    ax3.set_xlabel(r"Reporting-error scale $\sigma$")
    ax3.set_ylabel("Relative reward change (%)")
    ax3.set_title(r"Indoor-Amp. Noise ($\omega=0.2$ vs. $0.6$)")
    ax3.grid(True)
    ax3.legend(loc="lower left", fontsize=6.2, ncol=2, frameon=True, framealpha=0.9)
    _panel_tag(ax3, "(d)")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "rev_fig9_historical_and_noise")


# ============================================================
# FIGURE 3: UPDATED APPENDIX FIG. 12 — FULL EQ. (9) NOISE GRID
# ============================================================

def make_rev_app_fig12(baseline_dir: str, fig_dir: str) -> None:
    levels = list(SAFETY_PERTURBATION_LEVELS)
    sigmas = [0.0, 0.25, 0.5, 0.75, 1.0]
    omegas_show = [0.2, 0.4, 0.6]
    agents_plot = [
        ("Myopic", "Myopic ($\\mathcal{U}_3$)", "--", "D"),
        ("Critical Capacity", "Critical Capacity", "-.", "x"),
        ("ddqn_replay", "DDQN (Replay)", "-", "o"),
        ("ppo_discrete", "PPO (Discrete)", "-", "s"),
        ("ppo_continuous", "PPO (Continuous)", "-", "^"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(7.16, 6.3), sharex=True)
    for ri, reg in enumerate(REGIME_ORDER):
        npath = os.path.join(baseline_dir, reg, "noise_sweep", "noise_perturbation_synthetic.csv")
        if not os.path.exists(npath):
            continue
        ndf = pd.read_csv(npath)
        for ci, om in enumerate(omegas_show):
            ax = axes[ri, ci]
            sub_om = ndf[np.isclose(ndf["omega"], om)]
            for ag, lbl, ls, mk in agents_plot:
                sub = sub_om[sub_om["agent"] == ag].set_index("perturbation_level")
                if sub.empty or "none" not in sub.index:
                    continue
                base_r = float(sub.loc["none", "mean_reward"])
                if abs(base_r) < 1e-9:
                    continue
                rel = np.array([100.0 * (float(sub.loc[lv, "mean_reward"]) - base_r) / abs(base_r) for lv in levels])
                ax.plot(sigmas, rel, linestyle=ls, marker=mk, color=COLORS[ag], lw=1.3, ms=3.5,
                        label=lbl if (ri == 0 and ci == 0) else None)
                if "ci_low" in sub.columns and pd.notna(sub.loc["severe", "ci_low"]):
                    lo = np.array([100.0 * (float(sub.loc[lv, "ci_low"]) - base_r) / abs(base_r) for lv in levels])
                    hi = np.array([100.0 * (float(sub.loc[lv, "ci_high"]) - base_r) / abs(base_r) for lv in levels])
                    ax.fill_between(sigmas, lo, hi, color=COLORS[ag], alpha=0.12)
            ax.axhline(0.0, color="#666666", lw=0.7)
            ax.grid(True)
            if ri == 0:
                ax.set_title(rf"$\omega = {om:.1f}$")
            if ci == 0:
                ax.set_ylabel(f"{REGIME_TEX[reg]}\nRel. change (%)")
            if ri == 3:
                ax.set_xlabel(r"Noise scale $\sigma$")
                ax.set_xticks(sigmas)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=5, frameon=True, framealpha=0.92, fontsize=7.2)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "rev_app_fig12_noise_all")


# ============================================================
# FIGURE 4: APPENDIX — INITIAL INFECTION COUNT I0 SWEEP
# ============================================================

def make_rev_app_i0(baseline_dir: str, fig_dir: str) -> None:
    i0_path = os.path.join(baseline_dir, "paired_stats", "initial_condition_sweep.csv")
    if not os.path.exists(i0_path):
        print(f"[SKIP] rev_app_i0_sweep (missing {i0_path})")
        return
    df = pd.read_csv(i0_path)

    panels = [
        ("baseline", 0.2, "Baseline, $\\omega=0.2$"),
        ("baseline", 0.4, "Baseline, $\\omega=0.4$"),
        ("indoor_amplifying", 0.2, "Indoor-Amp., $\\omega=0.2$"),
        ("indoor_amplifying", 0.6, "Indoor-Amp., $\\omega=0.6$"),
        ("severe", 0.2, "Severe, $\\omega=0.2$"),
        ("severe", 0.6, "Severe, $\\omega=0.6$"),
    ]
    agents = [
        ("Myopic (U_3)", r"Myopic ($\mathcal{U}_3$)", "--", "D"),
        ("Myopic (U_any)", r"Myopic ($\mathcal{U}_{\mathrm{any}}$)", "-.", "v"),
        ("ddqn_replay", "DDQN (Replay)", "-", "o"),
        ("ppo_discrete", "PPO (Discrete)", "-", "s"),
        ("ppo_continuous", "PPO (Continuous)", "-", "^"),
        ("DP (U_any)", r"DP ($\mathcal{U}_{\mathrm{any}}$)", ":", ""),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.4), sharex=True)
    tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for idx, (reg, om, title) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        sub = df[(df["regime"] == reg) & (np.isclose(df["omega"], om))]
        ax.axvspan(-1.2, 0.7, color="#E69F00", alpha=0.14, label=r"$I_0=0$ (out of train support)" if idx == 0 else None)
        for ag, lbl, ls, mk in agents:
            s = sub[sub["agent"] == ag].sort_values("I0")
            if s.empty:
                continue
            ax.plot(s["I0"], s["mean_reward"], linestyle=ls, marker=mk if mk else None,
                    color=COLORS[ag], label=lbl if idx == 0 else None)
        ax.set_xticks([0, 1, 10, 20, 32])
        ax.set_title(title)
        ax.grid(True)
        if idx // 3 == 1:
            ax.set_xlabel(r"Initial infected count $I_0$")
        if idx % 3 == 0:
            ax.set_ylabel("Mean 15-week reward")
        _panel_tag(ax, tags[idx])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=True, framealpha=0.92, fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir, "rev_app_i0_sweep")


# ============================================================
# FIGURE 5: APPENDIX — B1 PPO-CAT101 & HYPERPARAM DECOMPOSITION
# ============================================================

def make_rev_app_b1(sens_dir: str, fig_dir: str) -> None:
    b1_sum = os.path.join(sens_dir, "b1_representation", "b1_all15_summary.csv")
    b1_dec = os.path.join(sens_dir, "b1_representation", "b1_paired_decomposition.csv")
    if not all(os.path.exists(p) for p in (b1_sum, b1_dec)):
        print("[SKIP] rev_app_b1_ppo_cat101 (missing B1 CSVs)")
        return

    df_s = pd.read_csv(b1_sum)
    df_d = pd.read_csv(b1_dec)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.16, 4.1))

    # (a) Reward difference vs PPO (Discrete) across key cells
    cells = [
        ("baseline", 0.1, "Base 0.1"),
        ("baseline", 0.2, "Base 0.2"),
        ("baseline", 0.4, "Base 0.4"),
        ("baseline", 0.6, "Base 0.6"),
        ("indoor_amplifying", 0.2, "Ind 0.2"),
        ("indoor_amplifying", 0.4, "Ind 0.4"),
        ("indoor_amplifying", 0.6, "Ind 0.6"),
        ("severe", 0.2, "Sev 0.2"),
        ("severe", 0.4, "Sev 0.4"),
        ("severe", 0.6, "Sev 0.6"),
    ]
    y = np.arange(len(cells))
    h = 0.34
    d_cat, d_cnt = [], []
    for reg, om, _ in cells:
        sub = df_s[(df_s["regime"] == reg) & (np.isclose(df_s["omega"], om))].set_index("agent")
        r_d = float(sub.loc["ppo_discrete", "synth_mean_reward"])
        d_cat.append(float(sub.loc["ppo_cat101", "synth_mean_reward"]) - r_d)
        d_cnt.append(float(sub.loc["ppo_continuous", "synth_mean_reward"]) - r_d)

    ax0.barh(y - h / 2, d_cat, height=h, color=COLORS["ppo_cat101"], label="PPO-Cat101 − PPO-D (resolution)")
    ax0.barh(y + h / 2, d_cnt, height=h, color=COLORS["ppo_continuous"], label="PPO-C − PPO-D (full diff.)")
    ax0.axvline(0.0, color="#222222", lw=0.9)
    ax0.set_yticks(y)
    ax0.set_yticklabels([c[2] for c in cells])
    ax0.invert_yaxis()
    ax0.set_xlabel("Mean reward difference vs. PPO (Discrete)")
    ax0.set_title("101-Action Categorical vs. Continuous PPO")
    ax0.grid(axis="x")
    ax0.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)
    _panel_tag(ax0, "(a)")

    # (b) Matched-hyperparameter decomposition across 6 diagnostic cells
    diag_cells = [
        ("baseline", 0.2, "Base 0.2"),
        ("baseline", 0.4, "Base 0.4"),
        ("indoor_amplifying", 0.4, "Ind 0.4"),
        ("indoor_amplifying", 0.6, "Ind 0.6"),
        ("severe", 0.2, "Sev 0.2"),
        ("severe", 0.6, "Sev 0.6"),
    ]
    factors = [
        ("resolution_matched_scaled", "Resolution (Cat101 − D, same LR)", COLORS["ppo_cat101"], "o", -0.22),
        ("param_tuned", "Param. (Cat101 − C, own LR)", COLORS["ppo_continuous"], "s", 0.0),
        ("lr_ppoc_0.01_vs_0.003", "LR on PPO-C (0.01 − 0.003)", COLORS["ddqn_replay"], "^", 0.22),
    ]
    yd = np.arange(len(diag_cells))
    for fkey, flbl, fcol, fmk, off in factors:
        means, lo_e, hi_e, ys = [], [], [], []
        for ci, (reg, om, _) in enumerate(diag_cells):
            s = df_d[(df_d["regime"] == reg) & (np.isclose(df_d["omega"], om)) & (df_d["factor"] == fkey)]
            if s.empty:
                continue
            r = s.iloc[0]
            m = float(r["mean_diff"])
            means.append(m)
            lo_e.append(m - float(r["ci95_lo"]))
            hi_e.append(float(r["ci95_hi"]) - m)
            ys.append(ci + off)
        ax1.errorbar(means, ys, xerr=[lo_e, hi_e], fmt=fmk, color=fcol, capsize=2.5, lw=1.2, ms=4.2, label=flbl)
    ax1.axvline(0.0, color="#222222", lw=0.9)
    ax1.set_yticks(yd)
    ax1.set_yticklabels([c[2] for c in diag_cells])
    ax1.invert_yaxis()
    ax1.set_xlabel("Paired difference with 95% bootstrap CI")
    ax1.set_title("Factor Decomposition (Matched Settings)")
    ax1.grid(axis="x")
    ax1.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.92)
    _panel_tag(ax1, "(b)")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "rev_app_b1_ppo_cat101")


# ============================================================
# FIGURE 6: APPENDIX — B2 & B3 OBSERVATION AUGMENTATIONS
# ============================================================

def make_rev_app_b2_b3(sens_dir: str, fig_dir: str) -> None:
    obs_path = os.path.join(sens_dir, "b2_b3_obs_ablation", "obs_ablation_summary.csv")
    wk_path = os.path.join(sens_dir, "b2_b3_obs_ablation", "obs_time_by_week_delta.csv")
    if not all(os.path.exists(p) for p in (obs_path, wk_path)):
        print("[SKIP] rev_app_b2_b3_obs_ablation (missing B2/B3 CSVs)")
        return

    df_o = pd.read_csv(obs_path)
    df_w = pd.read_csv(wk_path)

    cells8 = [
        ("baseline", 0.2, "Base 0.2"),
        ("baseline", 0.4, "Base 0.4"),
        ("baseline", 0.6, "Base 0.6"),
        ("indoor_amplifying", 0.2, "Ind 0.2"),
        ("indoor_amplifying", 0.4, "Ind 0.4"),
        ("indoor_amplifying", 0.6, "Ind 0.6"),
        ("severe", 0.2, "Sev 0.2"),
        ("severe", 0.6, "Sev 0.6"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9))
    y = np.arange(len(cells8))

    # (a) Time-remaining augmentation & (b) Lagged-risk augmentation
    for pi, (omode, title, tag) in enumerate([
        ("time", r"Time Remaining $(T-t)/T$: $\Delta$ Reward", "(a)"),
        ("lagged", r"Lagged Risk $c_{t-1}$: $\Delta$ Reward", "(b)"),
    ]):
        ax = axes[0, pi]
        for ag, lbl, off in [("ppo_discrete", "PPO (Discrete)", -0.17), ("ppo_continuous", "PPO (Continuous)", 0.17)]:
            ms, loe, hie, ys = [], [], [], []
            for ci, (reg, om, _) in enumerate(cells8):
                s = df_o[(df_o["regime"] == reg) & (np.isclose(df_o["omega"], om))
                         & (df_o["base_agent"] == ag) & (df_o["obs_mode"] == omode)]
                if s.empty:
                    continue
                r = s.iloc[0]
                m = float(r["mean_diff"])
                ms.append(m)
                loe.append(m - float(r["ci95_lo"]))
                hie.append(float(r["ci95_hi"]) - m)
                ys.append(ci + off)
            ax.errorbar(ms, ys, xerr=[loe, hie], fmt="s" if ag == "ppo_discrete" else "^",
                        color=COLORS[ag], capsize=2.5, lw=1.3, ms=4.2, label=lbl)
        ax.axvline(0.0, color="#222222", lw=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([c[2] for c in cells8])
        ax.invert_yaxis()
        ax.set_xlabel("Paired reward gain (95% bootstrap CI)")
        ax.set_title(title)
        ax.grid(axis="x")
        if pi == 0:
            ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.92)
        _panel_tag(ax, tag)

    # (c) Week-by-week admission shift & (d) Week-by-week reward shift for time-aware PPO-C
    ax2, ax3 = axes[1, 0], axes[1, 1]
    for reg, om, col, ls, mk, lbl in [
        ("indoor_amplifying", 0.6, COLORS["ppo_continuous"], "-", "^", "PPO-C: Ind-Amp. 0.6"),
        ("severe", 0.6, COLORS["ddqn_replay"], "--", "o", "PPO-C: Severe 0.6"),
    ]:
        s = df_w[(df_w["regime"] == reg) & (np.isclose(df_w["omega"], om))
                 & (df_w["base_agent"] == "ppo_continuous")].sort_values("week")
        if s.empty:
            continue
        ax2.plot(s["week"], s["delta_allowed"], color=col, linestyle=ls, marker=mk, label=lbl)
        ax3.plot(s["week"], s["delta_reward"], color=col, linestyle=ls, marker=mk, label=lbl)

    for ax, ylab, title, tag in [
        (ax2, r"Admission shift $\Delta u_t$ (students)", r"Weekly Admission Shift (Time $-$ Current)", "(c)"),
        (ax3, r"Weekly reward gain $\Delta r_t$", r"Weekly Reward Gain (Time $-$ Current)", "(d)"),
    ]:
        ax.axvspan(13.5, 15.4, color="#E69F00", alpha=0.16, label="Weeks 14–15")
        ax.axhline(0.0, color="#444444", lw=0.8)
        ax.set_xticks(range(1, 16, 2))
        ax.set_xlabel("Week of term $t$")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.92)
        _panel_tag(ax, tag)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "rev_app_b2_b3_obs_ablation")


# ============================================================
# FIGURE 7: APPENDIX — 2x2 STRUCTURAL SENSITIVITY
# ============================================================

def make_rev_app_c1(sens_dir: str, fig_dir: str) -> None:
    s_ret = os.path.join(sens_dir, "structural_2x2", "c1_retrained_summary.csv")
    s_frz = os.path.join(sens_dir, "structural_2x2", "c1_frozen_summary.csv")
    c_ret = os.path.join(sens_dir, "structural_2x2", "c1_retrained_paired_contrasts.csv")
    if not all(os.path.exists(p) for p in (s_ret, s_frz, c_ret)):
        print("[SKIP] rev_app_c1_sensitivity_2x2 (missing Phase 3 CSVs)")
        return

    df_r = pd.read_csv(s_ret)
    df_f = pd.read_csv(s_frz)
    df_c = pd.read_csv(c_ret)

    arms = [
        ("reset_quadratic", "Reset + Quad. (Eq. 1)", "#0072B2", "o"),
        ("carryover_quadratic", r"Carryover ($\rho=0.3$) + Quad.", "#E69F00", "s"),
        ("reset_linear", "Reset + Linear", "#009E73", "^"),
        ("carryover_linear", r"Carryover ($\rho=0.3$) + Linear", "#CC79A7", "D"),
    ]
    cells = [
        ("baseline", 0.1, "Base 0.1"),
        ("baseline", 0.3, "Base 0.3"),
        ("baseline", 0.5, "Base 0.5"),
        ("indoor_amplifying", 0.2, "Ind 0.2"),
        ("indoor_amplifying", 0.4, "Ind 0.4"),
        ("indoor_amplifying", 0.6, "Ind 0.6"),
        ("severe", 0.2, "Sev 0.2"),
        ("severe", 0.6, "Sev 0.6"),
    ]
    xc = np.arange(len(cells))

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))

    # (a) Retrained PPO-C - PPO-D across 4 arms
    ax0 = axes[0, 0]
    for ai, (arm, lbl, col, mk) in enumerate(arms):
        off = (ai - 1.5) * 0.17
        ms, loe, hie, xs = [], [], [], []
        for ci, (reg, om, _) in enumerate(cells):
            s = df_c[(df_c["arm"] == arm) & (df_c["regime"] == reg)
                     & (np.isclose(df_c["omega"], om)) & (df_c["contrast"] == "ppo_continuous - ppo_discrete")]
            if s.empty:
                continue
            r = s.iloc[0]
            m = float(r["mean_diff"])
            ms.append(m)
            loe.append(m - float(r["ci95_lo"]))
            hie.append(float(r["ci95_hi"]) - m)
            xs.append(ci + off)
        ax0.errorbar(xs, ms, yerr=[loe, hie], fmt=mk, color=col, capsize=2.0, lw=1.1, ms=3.8, label=lbl)
    ax0.axhline(0.0, color="#222222", lw=0.9)
    ax0.set_xticks(xc)
    ax0.set_xticklabels([c[2] for c in cells], rotation=30, ha="right", fontsize=6.9)
    ax0.set_ylabel("PPO-C − PPO-D (95% CI)")
    ax0.set_title("Action-Resolution Advantage (Retrained)")
    ax0.grid(axis="y")
    _panel_tag(ax0, "(a)")

    # (b) Planning gain over Myopic (U_3): best core RL - Myopic (U_3)
    ax1 = axes[0, 1]
    wbar = 0.19
    for ai, (arm, lbl, col, _) in enumerate(arms):
        vals = []
        for reg, om, _ in cells:
            sub = df_r[(df_r["arm"] == arm) & (df_r["regime"] == reg) & (np.isclose(df_r["omega"], om))]
            m3 = float(sub[sub["agent"] == "Myopic (U_3)"]["mean_reward"].iloc[0])
            rl_sub = sub[sub["agent"].isin(["ddqn_replay", "ppo_discrete", "ppo_continuous"])]
            best_rl = float(rl_sub["mean_reward"].max())
            vals.append(best_rl - m3)
        ax1.bar(xc + (ai - 1.5) * wbar, vals, width=wbar, color=col, label=lbl)
    ax1.axhline(0.0, color="#222222", lw=0.8)
    ax1.set_xticks(xc)
    ax1.set_xticklabels([c[2] for c in cells], rotation=30, ha="right", fontsize=6.9)
    ax1.set_ylabel(r"Best RL $-$ Myopic ($\mathcal{U}_3$)")
    ax1.set_title("Planning Gain Survival Across 2×2 Arms")
    ax1.grid(axis="y")
    _panel_tag(ax1, "(b)")

    # (c) Oracle resolution gap: DP (U_any) - DP (U_3)
    ax2 = axes[1, 0]
    for ai, (arm, lbl, col, _) in enumerate(arms):
        vals = []
        for reg, om, _ in cells:
            sub = df_r[(df_r["arm"] == arm) & (df_r["regime"] == reg) & (np.isclose(df_r["omega"], om))]
            d3 = float(sub[sub["agent"] == "DP (U_3)"]["mean_reward"].iloc[0])
            da = float(sub[sub["agent"] == "DP (U_any)"]["mean_reward"].iloc[0])
            vals.append(da - d3)
        ax2.bar(xc + (ai - 1.5) * wbar, vals, width=wbar, color=col, label=lbl)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[2] for c in cells], rotation=30, ha="right", fontsize=6.9)
    ax2.set_ylabel(r"DP ($\mathcal{U}_{\mathrm{any}}$) $-$ DP ($\mathcal{U}_3$)")
    ax2.set_title("Oracle Flexibility Gap Collapses Under Linear")
    ax2.grid(axis="y")
    _panel_tag(ax2, "(c)")

    # (d) Frozen-to-retrained adaptation gain (PPO-C) on the 3 modified arms
    ax3 = axes[1, 1]
    mod_arms = arms[1:]
    wbar3 = 0.25
    for ai, (arm, lbl, col, _) in enumerate(mod_arms):
        gains = []
        for reg, om, _ in cells:
            sr = df_r[(df_r["arm"] == arm) & (df_r["regime"] == reg)
                      & (np.isclose(df_r["omega"], om)) & (df_r["agent"] == "ppo_continuous")]
            sf = df_f[(df_f["arm"] == arm) & (df_f["regime"] == reg)
                      & (np.isclose(df_f["omega"], om)) & (df_f["agent"] == "ppo_continuous")]
            gains.append(float(sr["mean_reward"].iloc[0]) - float(sf["mean_reward"].iloc[0]))
        ax3.bar(xc + (ai - 1.0) * wbar3, gains, width=wbar3, color=col, label=lbl)
    ax3.axhline(0.0, color="#222222", lw=0.8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([c[2] for c in cells], rotation=30, ha="right", fontsize=6.9)
    ax3.set_ylabel("PPO-C: Retrained − Frozen")
    ax3.set_title("Adaptation Value After Misspecification")
    ax3.grid(axis="y")
    _panel_tag(ax3, "(d)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, fig_dir, "rev_app_c1_sensitivity_2x2")


# ============================================================
# LATEX TABLE 1: UPDATED TABLE 5 + PAIRED BOOTSTRAP CONTRASTS
# ============================================================

def export_table5_and_paired(baseline_dir: str, tab_dir: str) -> pd.DataFrame:
    """
    Exports:
      - table5_updated_and_paired_contrasts.tex
      - Returns corrected Table 9 DataFrame (using exact paired PPO-D - Myopic_any too)
    """
    rh_raw_path = os.path.join(baseline_dir, "rolling_horizon", "rolling_raw.csv")
    pc_path = os.path.join(baseline_dir, "paired_stats", "paired_contrasts_synthetic.csv")
    t9_old_path = os.path.join(baseline_dir, "paired_stats", "table9_formal_recommendations.csv")
    rolling_raw = pd.read_csv(rh_raw_path)
    pc_df = pd.read_csv(pc_path)
    t9_old = pd.read_csv(t9_old_path) if os.path.exists(t9_old_path) else pd.DataFrame()

    rows_t5: List[str] = []
    rows_paired: List[str] = []
    corrected_t9_rows: List[Dict] = []

    for ri, reg in enumerate(REGIME_ORDER):
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            mats = _load_cell_reward_matrix(baseline_dir, rolling_raw, reg, om)

            dp_any_mean = float(mats["DP (U_any)"].mean())
            delta = float(max(0.02 * abs(dp_any_mean), 2.0))

            # Marginal CIs for updated Table 5 (including corrected Critical Capacity + Rolling H=5)
            stats_m = {}
            for key in [
                "Myopic (U_3)", "Rolling_H5 (U_3)", "ddqn_replay", "ppo_discrete", "DP (U_3)",
                "Critical Capacity", "Myopic (U_any)", "Rolling_H5 (U_any)", "ppo_continuous", "DP (U_any)",
            ]:
                if key in mats:
                    m, hw = marginal_two_stage_bootstrap_ci(mats[key], n_boot=10_000, seed=500 + ri * 20 + oi)
                    stats_m[key] = (m, hw)

            # Bold best learned agent in each row
            rl_keys = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
            best_rl_val = max(stats_m[k][0] for k in rl_keys if k in stats_m)

            def _fmt_m(k: str, can_bold: bool = False) -> str:
                m, hw = stats_m[k]
                s = f"{m:.1f} $\\pm$ {hw:.1f}"
                if can_bold and abs(m - best_rl_val) < 0.05:
                    return f"\\textbf{{{m:.1f}}} $\\pm$ {hw:.1f}"
                return s

            reg_cell = REGIME_TEX[reg] if oi == 0 else ""
            rows_t5.append(
                f"{reg_cell} & {om:.1f} & "
                f"{_fmt_m('Myopic (U_3)')} & {_fmt_m('Rolling_H5 (U_3)')} & "
                f"{_fmt_m('ddqn_replay', True)} & {_fmt_m('ppo_discrete', True)} & {_fmt_m('DP (U_3)')} & "
                f"{_fmt_m('Critical Capacity')} & {_fmt_m('Myopic (U_any)')} & {_fmt_m('Rolling_H5 (U_any)')} & "
                f"{_fmt_m('ppo_continuous', True)} & {_fmt_m('DP (U_any)')} \\\\"
            )

            # Exact paired contrasts (all computed on same 50 waves)
            res_c_ma = paired_two_stage_bootstrap_diff(mats["ppo_continuous"], mats["Myopic (U_any)"], seed=1100 + ri * 10 + oi)
            res_d_ma = paired_two_stage_bootstrap_diff(mats["ppo_discrete"], mats["Myopic (U_any)"], seed=1200 + ri * 10 + oi)
            res_c_d = paired_two_stage_bootstrap_diff(mats["ppo_continuous"], mats["ppo_discrete"], seed=1300 + ri * 10 + oi)
            res_ma_m3 = paired_two_stage_bootstrap_diff(mats["Myopic (U_any)"], mats["Myopic (U_3)"], seed=1400 + ri * 10 + oi)
            res_rh3_m3 = paired_two_stage_bootstrap_diff(mats["Rolling_H5 (U_3)"], mats["Myopic (U_3)"], seed=1500 + ri * 10 + oi)

            def _fmt_p(r: Dict[str, float]) -> str:
                return f"${r['mean_diff']:+.1f}$ $[{r['ci95_lo']:+.1f},\\,{r['ci95_hi']:+.1f}]$"

            rows_paired.append(
                f"{reg_cell} & {om:.1f} & {delta:.1f} & "
                f"{_fmt_p(res_c_ma)} & {_fmt_p(res_d_ma)} & {_fmt_p(res_c_d)} & {_fmt_p(res_rh3_m3)} \\\\"
            )

            # Corrected Table 9 rule (Section 1.3 of revision_results_observations.md):
            # 1) Compare best learned agent (higher mean reward between PPO-C and PPO-D) vs Myopic (U_any)
            if stats_m["ppo_continuous"][0] >= stats_m["ppo_discrete"][0]:
                best_vs_ma_res = res_c_ma
                best_rl_name = "PPO-C"
            else:
                best_vs_ma_res = res_d_ma
                best_rl_name = "PPO-D"

            cls_rl_ma = classify_delta(best_vs_ma_res["mean_diff"], best_vs_ma_res["ci95_lo"], best_vs_ma_res["ci95_hi"], delta)
            cls_c_d = classify_delta(res_c_d["mean_diff"], res_c_d["ci95_lo"], res_c_d["ci95_hi"], delta)
            cls_ma_m3 = classify_delta(res_ma_m3["mean_diff"], res_ma_m3["ci95_lo"], res_ma_m3["ci95_hi"], delta)

            if cls_rl_ma == "B_clear":
                rec_lbl = "Flexible Myopic"
            elif cls_rl_ma == "tie":
                if cls_ma_m3 == "tie":
                    rec_lbl = "Three-level Myopic sufficient"
                else:
                    rec_lbl = "Flexible Myopic sufficient"
            elif cls_rl_ma in ("A_clear", "A_likely"):
                if cls_c_d in ("A_clear", "A_likely"):
                    rec_lbl = "RL, integer resolution (PPO-C)"
                elif cls_c_d in ("B_clear", "B_likely"):
                    rec_lbl = "RL, three levels (PPO-D)"
                elif cls_c_d == "tie":
                    rec_lbl = "RL, three levels (PPO-D)"
                else:
                    rec_lbl = "RL (occupancy resolution inconclusive)"
            else:
                rec_lbl = f"Inconclusive (Flexible Myopic vs.\\ {best_rl_name})"

            # Human-readable column text
            rl_ma_txt = {
                "A_clear": "RL clearly better",
                "A_likely": "RL likely better",
                "B_clear": "Myopic clearly better",
                "B_likely": "Myopic likely better",
                "tie": "Tie",
                "inconclusive": "Inconclusive",
            }[cls_rl_ma]
            cd_txt = {
                "A_clear": "PPO-C clearly better",
                "A_likely": "PPO-C likely better",
                "B_clear": "PPO-D clearly better",
                "B_likely": "PPO-D likely better",
                "tie": "Tie",
                "inconclusive": "Inconclusive",
            }[cls_c_d]

            op_note = ""
            if not t9_old.empty:
                m_old = t9_old[(t9_old["regime"] == reg) & (np.isclose(t9_old["omega"], om))]
                if not m_old.empty and pd.notna(m_old["operational_exception"].iloc[0]):
                    op_note = str(m_old["operational_exception"].iloc[0])

            corrected_t9_rows.append({
                "regime": reg,
                "omega": om,
                "delta": round(delta, 2),
                "ppoc_minus_myopic_any": f"{res_c_ma['mean_diff']:+.1f} [{res_c_ma['ci95_lo']:+.1f}, {res_c_ma['ci95_hi']:+.1f}]",
                "ppod_minus_myopic_any": f"{res_d_ma['mean_diff']:+.1f} [{res_d_ma['ci95_lo']:+.1f}, {res_d_ma['ci95_hi']:+.1f}]",
                "ppoc_minus_ppod": f"{res_c_d['mean_diff']:+.1f} [{res_c_d['ci95_lo']:+.1f}, {res_c_d['ci95_hi']:+.1f}]",
                "best_rl_vs_myopic_any_label": rl_ma_txt,
                "ppoc_vs_ppod_label": cd_txt,
                "recommendation": rec_lbl,
                "operational_exception": op_note,
            })

        if ri < len(REGIME_ORDER) - 1:
            rows_t5.append(r"\midrule")
            rows_paired.append(r"\midrule")

    tex_t5 = (
        "% Updated Table 5 (with fixed Critical Capacity at c=0 and Rolling H=5) + Paired Contrasts\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Total Reward Over a 15-Week Term on 50 Synthetic Sequences (Mean $\pm$ Half-Width of 95\% Bootstrap CI). "
        r"Critical Capacity uses the continuous $c_t = 0$ limit $\min(N, 1/\alpha)$. RH ($H=5$) solves a 5-week rolling DP holding current $c_t$ constant. "
        r"DP is clairvoyant. Bold marks the highest-reward learned agent in each row.}" "\n"
        r"\label{tab:synth_rewards_updated}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{3.0pt}" "\n"
        r"\begin{tabular}{lc ccccc ccccc}" "\n"
        r"\toprule" "\n"
        r"& & \multicolumn{5}{c}{Three-level ($\mathcal{U}_3 = \{0, 50, 100\}$)} & \multicolumn{5}{c}{Integer-resolution ($\mathcal{U}_{\mathrm{any}} = \{0, \dots, 100\}$)} \\" "\n"
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-12}" "\n"
        r"Setting & $\omega$ & Myopic & RH ($H{=}5$) & DDQN & PPO-D & DP & Crit.\ Cap. & Myopic & RH ($H{=}5$) & PPO-C & DP \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows_t5) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}" "\n\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Paired Two-Stage Bootstrap Differences (Mean and 95\% CI Over Shared Synthetic Sequences and 10 Training Seeds) "
        r"Compared Against the Practical Tolerance $\delta = \max(0.02 \times \overline{\mathrm{DP}}_{\mathrm{any}}, 2.0)$.}" "\n"
        r"\label{tab:paired_contrasts}" "\n"
        r"\footnotesize" "\n"
        r"\setlength{\tabcolsep}{5.0pt}" "\n"
        r"\begin{tabular}{lcccccc}" "\n"
        r"\toprule" "\n"
        r"Setting & $\omega$ & $\delta$ & PPO-C $-$ Myopic ($\mathcal{U}_{\mathrm{any}}$) & PPO-D $-$ Myopic ($\mathcal{U}_{\mathrm{any}}$) & PPO-C $-$ PPO-D & RH ($H{=}5$) $-$ Myopic ($\mathcal{U}_3$) \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows_paired) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "table5_updated_and_paired_contrasts.tex", tex_t5)

    t9_df = pd.DataFrame(corrected_t9_rows)
    t9_csv = os.path.join(tab_dir, "table9_corrected.csv")
    t9_df.to_csv(t9_csv, index=False)
    print(f"Saved CSV:    {t9_csv}")
    return t9_df


# ============================================================
# LATEX TABLE 2: CORRECTED TABLE 9 RECOMMENDATIONS
# ============================================================

def export_table9(baseline_dir: str, tab_dir: str) -> None:
    t9_path = os.path.join(baseline_dir, "paired_stats", "table9_formal_recommendations.csv")
    if not os.path.exists(t9_path):
        print(f"[SKIP] table9_formal_recommendations.tex (missing {t9_path})")
        return
    t9_df = pd.read_csv(t9_path)
    t9_csv_copy = os.path.join(tab_dir, "table9_corrected.csv")
    t9_df.to_csv(t9_csv_copy, index=False)
    print(f"Saved CSV:    {t9_csv_copy}")

    ag_lbl = {
        "ddqn_replay": "Double DQN",
        "ppo_discrete": "PPO-D",
        "ppo_continuous": "PPO-C",
        "Myopic (U_3)": r"Myopic ($\mathcal{U}_3$)",
        "Myopic (U_any)": r"Myopic ($\mathcal{U}_{\mathrm{any}}$)",
    }

    rows: List[str] = []
    for ri, reg in enumerate(REGIME_ORDER):
        sub = t9_df[t9_df["regime"] == reg]
        for oi, (_, r) in enumerate(sub.iterrows()):
            reg_cell = REGIME_TEX[reg] if oi == 0 else ""
            L_tex = ag_lbl.get(str(r["L"]), str(r["L"]))
            M_tex = ag_lbl.get(str(r["M"]), str(r["M"]))
            ci_tex = f"${r['L_minus_M_mean']:+.1f}$ $[{r['L_minus_M_ci95_lo']:+.1f},\\,{r['L_minus_M_ci95_hi']:+.1f}]$"
            lbl = str(r["label"])
            pref = str(r["preferred"])
            if lbl in ("clear", "likely"):
                rec = f"Prefer {L_tex}" if pref == "L" else f"Prefer {M_tex}"
            elif lbl == "tie":
                rec = f"{M_tex} sufficient"
            else:
                rec = "Inconclusive"
            if pd.notna(r.get("operational_exception")) and str(r["operational_exception"]).strip():
                rec = f"{rec}$^\\dagger$"
            rows.append(
                f"{reg_cell} & {r['omega']:.1f} & {L_tex} & {M_tex} & "
                f"{ci_tex} & {r['delta_tolerance']:.1f} & {lbl} & {rec} \\\\"
            )
        if ri < len(REGIME_ORDER) - 1:
            rows.append(r"\midrule")

    tex = (
        "% Corrected Table 9: L vs M recommendation rule with fixed tie-breaking\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Policy Recommendations Comparing Best Learned Policy $L$ Against Best Myopic Rule $M$ Using Paired 95\% Bootstrap CIs "
        r"and Practical Tolerance $\delta = \max(0.02 \times \overline{\mathrm{DP}}_{\mathrm{any}}, 2.0)$ (Set After Reviewing Mean Rewards; Reward Criterion Only). "
        r"Labels test \emph{clear} (entire CI beyond $\pm\delta$), then \emph{likely} (CI excludes 0 and $|L-M| > \delta$), then \emph{tie} (entire CI within $\pm\delta$, $M$ sufficient), else \emph{inconclusive}. "
        r"$^\dagger$Operational exception: in Severe at $\omega = 0.6$, PPO-C closes more weeks than PPO-D (21.5\% vs.\ 17.3\%).}" "\n"
        r"\label{tab:recommendations_formal}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{4.0pt}" "\n"
        r"\begin{tabular}{lc ll cc ll}" "\n"
        r"\toprule" "\n"
        r"Setting & $\omega$ & Best RL ($L$) & Best Myopic ($M$) & $L - M$ [95\% CI] & $\delta$ & Label & Recommendation \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "table9_formal_recommendations.tex", tex)


# ============================================================
# LATEX TABLE 3: UPDATED TABLE 6 POLICY RESPONSE & VISITED AUDIT
# ============================================================

def export_table6(baseline_dir: str, tab_dir: str) -> None:
    rows: List[str] = []
    for ri, reg in enumerate(REGIME_ORDER):
        pm_path = os.path.join(baseline_dir, reg, "policy_analysis", "policy_margins_summary.csv")
        if not os.path.exists(pm_path):
            continue
        pm = pd.read_csv(pm_path)
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            sub = pm[np.isclose(pm["omega"], om)].set_index("agent")

            def _v(ag: str, col: str) -> float:
                if ag not in sub.index or col not in sub.columns:
                    return np.nan
                return float(sub.loc[ag, col])

            def _f(v: float, bold_pos: bool = False) -> str:
                if np.isnan(v):
                    return "--"
                s = f"{v:+.2f}" if abs(v) >= 0.005 else "0.00"
                return f"\\textbf{{{s}}}" if (bold_pos and v > 0.10) else s

            def _pct(v: float) -> str:
                return "--" if np.isnan(v) else f"{100.0 * v:.0f}\\%"

            reg_cell = REGIME_TEX[reg] if oi == 0 else ""
            rows.append(
                f"{reg_cell} & {om:.1f} & "
                f"{_f(_v('Upper Bound (Discrete)', 'rho_u_vs_c_nonconst_only'), True)} & "
                f"{_f(_v('ddqn_replay', 'rho_u_vs_c_nonconst_only'), True)} & "
                f"{_f(_v('ppo_discrete', 'rho_u_vs_c_nonconst_only'), True)} & "
                f"{_f(_v('ppo_continuous', 'rho_u_vs_c_nonconst_only'), True)} & "
                f"{_pct(_v('ppo_discrete', 'frac_constant_c_slices'))} & "
                f"{_pct(_v('ppo_discrete', 'eval_visited_match_ub_frac'))} & "
                f"{_f(_v('ppo_discrete', 'eval_visited_spearman_u_vs_c'), True)} & "
                f"{_pct(_v('ppo_continuous', 'eval_visited_match_ub_frac'))} & "
                f"{_f(_v('ppo_continuous', 'eval_visited_spearman_u_vs_c'), True)} \\\\"
            )
        if ri < len(REGIME_ORDER) - 1:
            rows.append(r"\midrule")

    tex = (
        "% Updated Table 6: Policy response to community risk with constant-slice fractions and visited-state audit\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Policy Response to Community Risk Across the Full Grid and on Actually Visited Evaluation States. "
        r"Grid correlations $\rho(u, c \mid I)$ average Spearman rank correlations over non-constant fixed-$I$ slices using the constant-risk DP slice at $t=0$ "
        r"(bold marks $> +0.10$; dashes indicate 100\% constant slices, i.e., a constant occupancy map). "
        r"Visited-state columns report exact match with constant-risk DP and unconditioned Spearman $\rho(u, c)$ over the 7,500 evaluation steps (10 seeds $\times$ 50 traces $\times$ 15 weeks).}" "\n"
        r"\label{tab:policy_response_updated}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{3.8pt}" "\n"
        r"\begin{tabular}{lc cccc c cccc}" "\n"
        r"\toprule" "\n"
        r"& & \multicolumn{4}{c}{Non-constant grid $\rho(u, c \mid I)$} & Const.\ $c$-slices & \multicolumn{2}{c}{Visited: PPO-D} & \multicolumn{2}{c}{Visited: PPO-C} \\" "\n"
        r"\cmidrule(lr){3-6} \cmidrule(lr){8-9} \cmidrule(lr){10-11}" "\n"
        r"Setting & $\omega$ & DP ($\mathcal{U}_3$) & DDQN & PPO-D & PPO-C & (PPO-D) & Match DP & $\rho(u,c)$ & Match DP & $\rho(u,c)$ \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "table6_policy_response_updated.tex", tex)


# ============================================================
# LATEX TABLE 4: UPDATED TABLE 8 — JOINT & FIXED-TARGET COMPLIANCE
# ============================================================

def export_table8(baseline_dir: str, tab_dir: str) -> None:
    pol_path = os.path.join(baseline_dir, "paired_stats", "joint_compliance_policy_limits.csv")
    fix_path = os.path.join(baseline_dir, "paired_stats", "joint_compliance_fixed_targets.csv")
    if not all(os.path.exists(p) for p in (pol_path, fix_path)):
        print("[SKIP] table8_joint_compliance.tex (missing compliance CSVs)")
        return
    df_p = pd.read_csv(pol_path)
    df_f = pd.read_csv(fix_path)

    rows: List[str] = []
    for ri, reg in enumerate(REGIME_ORDER):
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            sp = df_p[(df_p["regime"] == reg) & (np.isclose(df_p["omega"], om))].set_index("agent")
            sf20 = df_f[(df_f["regime"] == reg) & (np.isclose(df_f["omega"], om))
                        & (df_f["X_cap"] == 20) & (df_f["Y_floor"] == 0)].set_index("agent")

            def _xy(ag: str) -> str:
                if ag not in sp.index:
                    return "--"
                r = sp.loc[ag]
                return f"{int(r['X_star'])}/{int(r['Y_star'])}"

            def _jci(ag: str) -> str:
                if ag not in sp.index:
                    return "--"
                r = sp.loc[ag]
                return f"{r['joint_weekly_compliance_pct']:.1f}\\% [{r['joint_weekly_ci95_lo_pct']:.1f},\\,{r['joint_weekly_ci95_hi_pct']:.1f}]"

            def _f20(ag: str) -> str:
                if ag not in sf20.index:
                    return "--"
                r = sf20.loc[ag]
                return f"{r['joint_weekly_compliance_pct']:.1f}\\% ({r['term_violation_prob_pct']:.0f}\\%)"

            reg_cell = REGIME_TEX[reg] if oi == 0 else ""
            rows.append(
                f"{reg_cell} & {om:.1f} & "
                f"{_xy('Critical Capacity')} & {_xy('ppo_discrete')} & {_xy('ppo_continuous')} & "
                f"{_jci('ppo_discrete')} & {_jci('ppo_continuous')} & "
                f"{_f20('Critical Capacity')} & {_f20('ppo_discrete')} & {_f20('ppo_continuous')} \\\\"
            )
        if ri < len(REGIME_ORDER) - 1:
            rows.append(r"\midrule")

    tex = (
        "% Updated Table 8: Marginal 90% limits (X*/Y*), joint weekly compliance [95% CI], and fixed target X_cap <= 20\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Empirical $z=90\%$ Operating Limits ($X^*/Y^*$ in Students), Joint Weekly Compliance $\hat{P}(I_{t+1} \le X^* \land u_t \ge Y^*)$ "
        r"with Trajectory-Level 95\% Bootstrap CIs, and Illustrative Fixed-Target Compliance at $X_{\mathrm{cap}} = 20$ (Weekly Rate and Term-Violation Probability in Parentheses) "
        r"on 50 Synthetic Sequences. In Severe at $\omega = 0.6$, all reward-maximizing policies reach $X^* = 100$ (failing any tight infection cap), whereas Critical Capacity holds $X^* = 2$.}" "\n"
        r"\label{tab:joint_compliance}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{3.3pt}" "\n"
        r"\begin{tabular}{lc ccc cc ccc}" "\n"
        r"\toprule" "\n"
        r"& & \multicolumn{3}{c}{Marginal 90\% $X^*/Y^*$} & \multicolumn{2}{c}{Joint weekly at $(X^*, Y^*)$} & \multicolumn{3}{c}{Fixed $I_{t+1} \le 20$: wkly (term viol.)} \\" "\n"
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-7} \cmidrule(lr){8-10}" "\n"
        r"Setting & $\omega$ & Crit.\ Cap. & PPO-D & PPO-C & PPO-D [95\% CI] & PPO-C [95\% CI] & Crit.\ Cap. & PPO-D & PPO-C \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "table8_joint_compliance.tex", tex)


# ============================================================
# LATEX TABLE 5: APPENDIX B1 — PPO-CAT101 & DECOMPOSITION
# ============================================================

def export_app_table_b1(sens_dir: str, tab_dir: str) -> None:
    s_path = os.path.join(sens_dir, "b1_representation", "b1_all15_summary.csv")
    d_path = os.path.join(sens_dir, "b1_representation", "b1_paired_decomposition.csv")
    if not all(os.path.exists(p) for p in (s_path, d_path)):
        print("[SKIP] app_table_b1_ppo_cat101.tex (missing B1 CSVs)")
        return
    df_s = pd.read_csv(s_path)
    df_d = pd.read_csv(d_path)

    rows_all: List[str] = []
    for ri, reg in enumerate(REGIME_ORDER):
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            sub = df_s[(df_s["regime"] == reg) & (np.isclose(df_s["omega"], om))].set_index("agent")
            reg_cell = REGIME_TEX[reg] if oi == 0 else ""

            vals = {a: float(sub.loc[a, "synth_mean_reward"]) for a in ("ppo_discrete", "ppo_cat101", "ppo_continuous")}
            bval = max(vals.values())

            def _fa(a: str) -> str:
                m = float(sub.loc[a, "synth_mean_reward"])
                sd = float(sub.loc[a, "synth_sd_across_seeds"])
                return f"\\textbf{{{m:.1f}}} $\\pm$ {sd:.1f}" if abs(m - bval) < 0.05 else f"{m:.1f} $\\pm$ {sd:.1f}"

            r0 = sub.iloc[0]
            rows_all.append(
                f"{reg_cell} & {om:.1f} & {_fa('ppo_discrete')} & {_fa('ppo_cat101')} & {_fa('ppo_continuous')} & "
                f"{r0['myopic_any_mean']:.1f} & {r0['dp_3_mean']:.1f} & {r0['dp_any_mean']:.1f} & "
                f"{sub.loc['ppo_discrete', 'hist_W1_W4_mean']:.1f} / {sub.loc['ppo_cat101', 'hist_W1_W4_mean']:.1f} / {sub.loc['ppo_continuous', 'hist_W1_W4_mean']:.1f} \\\\"
            )
        if ri < len(REGIME_ORDER) - 1:
            rows_all.append(r"\midrule")

    diag_cells = [
        ("baseline", 0.2), ("baseline", 0.4), ("baseline", 0.6),
        ("indoor_amplifying", 0.2), ("indoor_amplifying", 0.4), ("indoor_amplifying", 0.6),
        ("severe", 0.2), ("severe", 0.6),
    ]
    rows_dec: List[str] = []
    for reg, om in diag_cells:
        sub = df_d[(df_d["regime"] == reg) & (np.isclose(df_d["omega"], om))].set_index("factor")

        def _fd(fk: str) -> str:
            if fk not in sub.index:
                return "--"
            r = sub.loc[fk]
            return f"${r['mean_diff']:+.1f}$ $[{r['ci95_lo']:+.1f},\\,{r['ci95_hi']:+.1f}]$"

        rows_dec.append(
            f"{REGIME_TEX[reg]} & {om:.1f} & "
            f"{_fd('resolution_matched_scaled')} & {_fd('param_tuned')} & "
            f"{_fd('lr_ppoc_0.01_vs_0.003')} & {_fd('entropy_cat101_raw_vs_scaled')} \\\\"
        )

    tex = (
        "% Appendix Table B1: 101-Action Categorical PPO and Matched-Hyperparameter Decomposition\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Controlled Action-Resolution Ablation: Three-Level PPO (PPO-D), 101-Action Categorical PPO (PPO-Cat101, Tuned $\mathrm{lr}=0.003$), "
        r"and Clipped-Normal PPO (PPO-C) Across All 15 Cases (Synthetic Mean $\pm$ Seed SD Over 10 Seeds and 50 Traces, Plus 4-Window Historical Mean).}" "\n"
        r"\label{tab:app_b1_cat101}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{4.0pt}" "\n"
        r"\begin{tabular}{lcccccccc}" "\n"
        r"\toprule" "\n"
        r"Setting & $\omega$ & PPO-D ($\mathcal{U}_3$) & PPO-Cat101 ($\mathcal{U}_{\mathrm{any}}$) & PPO-C ($\mathcal{U}_{\mathrm{any}}$) & Myopic ($\mathcal{U}_{\mathrm{any}}$) & DP ($\mathcal{U}_3$) & DP ($\mathcal{U}_{\mathrm{any}}$) & Hist.\ W1--W4 (D / Cat101 / C) \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows_all) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}" "\n\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Paired Bootstrap Factor Decomposition Separating Action Resolution (Cat101 $-$ PPO-D at Shared $\mathrm{lr}=0.003$), "
        r"Action Parameterization (Cat101 $-$ PPO-C at Own Tuned LRs), Learning Rate on PPO-C ($0.01 - 0.003$), and Entropy Scaling on Cat101 ($0.01 - 0.00238$).}" "\n"
        r"\label{tab:app_b1_decomp}" "\n"
        r"\scriptsize" "\n"
        r"\begin{tabular}{lccccc}" "\n"
        r"\toprule" "\n"
        r"Setting & $\omega$ & Resolution (Cat101 $-$ D) & Param.\ (Cat101 $-$ C) & LR on PPO-C ($0.01{-}0.003$) & Entropy on Cat101 \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows_dec) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "app_table_b1_ppo_cat101.tex", tex)


# ============================================================
# LATEX TABLE 6: APPENDIX B2 & B3 — TIME & LAGGED OBSERVATIONS
# ============================================================

def export_app_table_b2_b3(sens_dir: str, tab_dir: str) -> None:
    obs_path = os.path.join(sens_dir, "b2_b3_obs_ablation", "obs_ablation_summary.csv")
    if not os.path.exists(obs_path):
        print("[SKIP] app_table_b2_b3_obs.tex (missing obs_ablation_summary.csv)")
        return
    df = pd.read_csv(obs_path)
    cells = [
        ("baseline", 0.2), ("baseline", 0.4), ("baseline", 0.6),
        ("indoor_amplifying", 0.2), ("indoor_amplifying", 0.4), ("indoor_amplifying", 0.6),
        ("severe", 0.2), ("severe", 0.6),
    ]
    rows: List[str] = []
    for reg, om in cells:
        sub = df[(df["regime"] == reg) & (np.isclose(df["omega"], om))]

        def _get(ag: str, omode: str) -> Optional[pd.Series]:
            s = sub[(sub["base_agent"] == ag) & (sub["obs_mode"] == omode)]
            return s.iloc[0] if not s.empty else None

        def _fc(r: Optional[pd.Series]) -> str:
            if r is None:
                return "--"
            s = f"${r['mean_diff']:+.1f}$ $[{r['ci95_lo']:+.1f},\\,{r['ci95_hi']:+.1f}]$"
            return f"\\textbf{{{s}}}" if r["classification"] in ("A_better_practical", "A_better_stat_above_d") else s

        rc_t = _get("ppo_continuous", "time")
        gap_pct = f"{100.0 * rc_t['frac_dp_gap_closed']:+.1f}\\%" if rc_t is not None else "--"
        w1415 = f"{rc_t['weeks14_15_delta_allowed']:+.1f} / {rc_t['weeks14_15_delta_reward']:+.1f}" if rc_t is not None else "--"
        rows.append(
            f"{REGIME_TEX[reg]} & {om:.1f} & "
            f"{_fc(_get('ppo_discrete', 'time'))} & {_fc(rc_t)} & {gap_pct} & {w1415} & "
            f"{_fc(_get('ppo_discrete', 'lagged'))} & {_fc(_get('ppo_continuous', 'lagged'))} \\\\"
        )

    tex = (
        "% Appendix Table B2/B3: Observation-Information Ablations (Time Remaining and Lagged Community Risk)\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Observation-Information Ablations: Paired 95\% Bootstrap Reward Gains From Appending Remaining Term Fraction $(T-t)/T$ "
        r"(Time) or Lagged Community Risk $c_{t-1}$ (Lagged) to the Stationary Observation $(I_t/N, c_t)$ Over 10 Seeds and 50 Synthetic Traces. "
        r"Weeks 14--15 columns report mean weekly admission ($\Delta u$) and reward ($\Delta r$) shifts for time-aware PPO-C. Bold marks statistically significant gains exceeding $\delta$.}" "\n"
        r"\label{tab:app_b2_b3_obs}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{3.5pt}" "\n"
        r"\begin{tabular}{lc cccc cc}" "\n"
        r"\toprule" "\n"
        r"& & \multicolumn{4}{c}{Time-remaining augmentation: $(I_t/N, c_t, (T-t)/T)$} & \multicolumn{2}{c}{Lagged risk: $(I_t/N, c_t, c_{t-1})$} \\" "\n"
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-8}" "\n"
        r"Setting & $\omega$ & PPO-D $\Delta R$ [95\% CI] & PPO-C $\Delta R$ [95\% CI] & PPO-C DP gap & W14--15 $\Delta u/\Delta r$ & PPO-D $\Delta R$ [95\% CI] & PPO-C $\Delta R$ [95\% CI] \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "app_table_b2_b3_obs.tex", tex)


# ============================================================
# LATEX TABLE 7: APPENDIX C1 — 2x2 STRUCTURAL SENSITIVITY
# ============================================================

def export_app_table_c1(sens_dir: str, tab_dir: str) -> None:
    r_path = os.path.join(sens_dir, "structural_2x2", "c1_retrained_summary.csv")
    c_path = os.path.join(sens_dir, "structural_2x2", "c1_retrained_paired_contrasts.csv")
    rev_path = os.path.join(sens_dir, "structural_2x2", "c1_ranking_reversals.csv")
    if not all(os.path.exists(p) for p in (r_path, c_path, rev_path)):
        print("[SKIP] app_table_c1_sensitivity_2x2.tex (missing Phase 3 CSVs)")
        return
    df_r = pd.read_csv(r_path)
    df_c = pd.read_csv(c_path)
    df_rev = pd.read_csv(rev_path)

    arm_specs = [
        ("reset_quadratic", "Reset + Quad."),
        ("carryover_quadratic", r"Carry ($\rho{=}0.3$) + Quad."),
        ("reset_linear", "Reset + Lin."),
        ("carryover_linear", r"Carry ($\rho{=}0.3$) + Lin."),
    ]
    cells = [
        ("baseline", 0.1), ("baseline", 0.3), ("baseline", 0.5),
        ("indoor_amplifying", 0.2), ("indoor_amplifying", 0.4), ("indoor_amplifying", 0.6),
        ("severe", 0.2), ("severe", 0.6),
    ]

    rows: List[str] = []
    for ai, (arm, albl) in enumerate(arm_specs):
        for ci, (reg, om) in enumerate(cells):
            sub = df_r[(df_r["arm"] == arm) & (df_r["regime"] == reg) & (np.isclose(df_r["omega"], om))].set_index("agent")
            cs = df_c[(df_c["arm"] == arm) & (df_c["regime"] == reg) & (np.isclose(df_c["omega"], om))
                      & (df_c["contrast"] == "ppo_continuous - ppo_discrete")]
            rv = df_rev[(df_rev["arm"] == arm) & (df_rev["protocol"] == "retrained")
                        & (df_rev["regime"] == reg) & (np.isclose(df_rev["omega"], om))]

            rl_keys = ["ddqn_replay", "ppo_discrete", "ppo_cat101", "ppo_continuous"]
            best_rl = max(float(sub.loc[k, "mean_reward"]) for k in rl_keys)

            def _gv(k: str, can_bold: bool = False) -> str:
                v = float(sub.loc[k, "mean_reward"])
                return f"\\textbf{{{v:.1f}}}" if (can_bold and abs(v - best_rl) < 0.05) else f"{v:.1f}"

            ci_str = "--"
            if not cs.empty:
                r0 = cs.iloc[0]
                ci_str = f"${r0['mean_diff']:+.1f}$ $[{r0['ci95_lo']:+.1f},\\,{r0['ci95_hi']:+.1f}]$"
            rev_flag = "Rev." if (not rv.empty and bool(rv["rl_winner_reversed_vs_ref"].iloc[0])) else "--"
            arm_cell = albl if ci == 0 else ""
            rows.append(
                f"{arm_cell} & {REGIME_TEX[reg]} & {om:.1f} & "
                f"{_gv('Critical Capacity')} & {_gv('Myopic (U_3)')} & {_gv('Myopic (U_any)')} & "
                f"{_gv('ddqn_replay', True)} & {_gv('ppo_discrete', True)} & {_gv('ppo_cat101', True)} & {_gv('ppo_continuous', True)} & "
                f"{_gv('DP (U_3)')} & {_gv('DP (U_any)')} & {ci_str} & {rev_flag} \\\\"
            )
        if ai < len(arm_specs) - 1:
            rows.append(r"\midrule")

    tex = (
        "% Appendix Table C1: 2x2 Structural Sensitivity (Closure Carryover x Exposure Linearity, Retrained K=10)\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Retrained $2 \times 2$ Structural Sensitivity Matrix Crossing Closure Persistence (Reset vs.\ Carryover $\rho_{\mathrm{home}}=0.30$) "
        r"and Community Exposure Scaling (Quadratic $\beta c_t u_t^2$ vs.\ Linear $\beta c_t N u_t$) Across Eight Representative Cases (10 Seeds, 50 Synthetic Sequences). "
        r"Critical Capacity uses the exact arm-specific single-case threshold ($u_{\mathrm{crit}}^{\mathrm{lin}}(c) = \mathrm{clip}(1/(\alpha + \beta c N), 0, N)$ under linear exposure). "
        r"``Rev.'' flags cases where the highest-reward core learned agent reverses relative to the reference Eq.~(1) arm.}" "\n"
        r"\label{tab:app_c1_2x2}" "\n"
        r"\tiny" "\n"
        r"\setlength{\tabcolsep}{2.4pt}" "\n"
        r"\begin{tabular}{llc ccccccccc cc}" "\n"
        r"\toprule" "\n"
        r"Arm & Setting & $\omega$ & Crit.\ Cap. & Myop.\ ($\mathcal{U}_3$) & Myop.\ ($\mathcal{U}_{\mathrm{any}}$) & DDQN & PPO-D & Cat101 & PPO-C & DP ($\mathcal{U}_3$) & DP ($\mathcal{U}_{\mathrm{any}}$) & PPO-C $-$ PPO-D [95\% CI] & Flag \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "app_table_c1_sensitivity_2x2.tex", tex)


# ============================================================
# LATEX TABLE 8: APPENDIX C2 — HISTORICAL PROVENANCE & 4 WINDOWS
# ============================================================

def export_app_table_c2(baseline_dir: str, tab_dir: str) -> None:
    meta_path = os.path.join(baseline_dir, "paired_stats", "historical_windows_metadata.json")
    h4_path = os.path.join(baseline_dir, "paired_stats", "historical_4windows_summary.csv")
    h59_path = os.path.join(baseline_dir, "paired_stats", "historical_59sliding_summary.csv")
    if not all(os.path.exists(p) for p in (meta_path, h4_path, h59_path)):
        print("[SKIP] app_table_c2_historical_provenance.tex (missing historical files)")
        return
    with open(meta_path, "r") as f:
        meta = json.load(f)
    h4 = pd.read_csv(h4_path)
    h59 = pd.read_csv(h59_path)

    # Exact 15 dated values of W4 (weekly_risk_sample_b.csv)
    w4 = [w for w in meta["windows"] if w["window_id"] == "W4"][0]
    w4_rows = []
    for i in range(5):
        cols = []
        for j in (0, 5, 10):
            idx = i + j
            cols.append(f"{idx + 1} & {w4['dates'][idx]} & {w4['risks'][idx]:.4f}")
        w4_rows.append(" & ".join(cols) + r" \\")

    # 4-window summary + 59-sliding beat-Myopic rate across all 15 cells
    h_rows: List[str] = []
    for ri, reg in enumerate(REGIME_ORDER):
        omegas = list(OMEGA_VALUES) if reg == "baseline" else list(EXTRA_REGIME_OMEGAS)
        for oi, om in enumerate(omegas):
            s4 = h4[(h4["regime"] == reg) & (np.isclose(h4["omega"], om))]
            s59 = h59[(h59["regime"] == reg) & (np.isclose(h59["omega"], om))].set_index("agent")

            def _m4(ag: str) -> float:
                return float(s4[s4["agent"] == ag]["mean_reward"].mean())

            def _b59(ag: str) -> str:
                return f"{100.0 * float(s59.loc[ag, 'frac_windows_beating_myopic_u3']):.0f}\\%" if ag in s59.index else "--"

            vals = {a: _m4(a) for a in ("ddqn_replay", "ppo_discrete", "ppo_continuous")}
            bval = max(vals.values())

            def _fb(a: str) -> str:
                v = vals[a]
                return f"\\textbf{{{v:.1f}}}" if abs(v - bval) < 0.05 else f"{v:.1f}"

            reg_cell = REGIME_TEX[reg] if oi == 0 else ""
            h_rows.append(
                f"{reg_cell} & {om:.1f} & "
                f"{_m4('Myopic (U_3)'):.1f} & {_m4('Myopic (U_any)'):.1f} & "
                f"{_fb('ddqn_replay')} & {_fb('ppo_discrete')} & {_fb('ppo_continuous')} & "
                f"{_m4('DP (U_3)'):.1f} & {_m4('DP (U_any)'):.1f} & "
                f"{_b59('ppo_discrete')} / {_b59('ppo_continuous')} \\\\"
            )
        if ri < len(REGIME_ORDER) - 1:
            h_rows.append(r"\midrule")

    tex = (
        "% Appendix Table C2: Historical Trace Provenance (W4 Exact 15 Values) and 4-Window / 59-Sliding Evaluation\n"
        r"\begin{table}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Exact 15 Weekly Community Risk Values in the Primary Historical Window W4 (\texttt{weekly\_risk\_sample\_b.csv}, "
        r"2021-05-02 to 2021-08-08), Extracted as the Final 15 Weeks of the 73-Week Weekly Aggregated Los Angeles County Risk Series "
        r"(2020-03-22 to 2021-08-08) Generated From \texttt{ANRGUSC/covid19\_risk\_estimation}~\cite{kiamari2020covid}.}" "\n"
        r"\label{tab:app_c2_w4_values}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{3.5pt}" "\n"
        r"\begin{tabular}{clc clc clc}" "\n"
        r"\toprule" "\n"
        r"Wk & Date & $c_t$ & Wk & Date & $c_t$ & Wk & Date & $c_t$ \\" "\n"
        r"\midrule" "\n"
        + "\n".join(w4_rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table}" "\n\n"
        r"\begin{table*}[t]" "\n"
        r"\centering" "\n"
        r"\caption{Multi-Window Historical Evaluation Across Four Non-Overlapping 15-Week Windows (W1: 2020-06-21--09-27, $c_t \in [0.35, 0.58]$; "
        r"W2: 2020-10-04--2021-01-10, $[0.39, 0.81]$; W3: 2021-01-17--04-25, $[0.22, 0.75]$; W4: 2021-05-02--08-08, $[0.12, 0.67]$) "
        r"and Share of 59 Overlapping Sliding 15-Week Windows Where PPO-D / PPO-C Beat Three-Level Myopic. "
        r"All windows derive from one regional series and evaluate frozen policies without retraining.}" "\n"
        r"\label{tab:app_c2_4windows}" "\n"
        r"\scriptsize" "\n"
        r"\setlength{\tabcolsep}{4.2pt}" "\n"
        r"\begin{tabular}{lc ccccccc c}" "\n"
        r"\toprule" "\n"
        r"Setting & $\omega$ & Myop.\ ($\mathcal{U}_3$) & Myop.\ ($\mathcal{U}_{\mathrm{any}}$) & DDQN & PPO-D & PPO-C & DP ($\mathcal{U}_3$) & DP ($\mathcal{U}_{\mathrm{any}}$) & 59-win $>$ Myop.\ ($\mathcal{U}_3$) (D / C) \\" "\n"
        r"\midrule" "\n"
        + "\n".join(h_rows) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n"
        r"\end{table*}"
    )
    _write_tex(tab_dir, "app_table_c2_historical_provenance.tex", tex)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Export Phase 4 revision figures and IEEE Access LaTeX tables.")
    parser.add_argument("--baseline-dir", type=str, default="results_final",
                        help="Directory containing frozen baseline K=10 & Phase 1 results.")
    parser.add_argument("--sens-dir", type=str, default="results_final_sensitivity",
                        help="Directory containing Phase 2 & Phase 3 sensitivity results.")
    args = parser.parse_args()

    out_root = os.path.join(args.baseline_dir, "revision_artifacts")
    fig_dir = os.path.join(out_root, "figures")
    tab_dir = os.path.join(out_root, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    print(f"Exporting revision figures -> {fig_dir}")
    make_rev_fig4(args.baseline_dir, fig_dir)
    make_rev_fig9(args.baseline_dir, fig_dir)
    make_rev_app_fig12(args.baseline_dir, fig_dir)
    make_rev_app_i0(args.baseline_dir, fig_dir)
    make_rev_app_b1(args.sens_dir, fig_dir)
    make_rev_app_b2_b3(args.sens_dir, fig_dir)
    make_rev_app_c1(args.sens_dir, fig_dir)

    print(f"\nExporting revision LaTeX tables -> {tab_dir}")
    export_table5_and_paired(args.baseline_dir, tab_dir)
    export_table9(args.baseline_dir, tab_dir)
    export_table6(args.baseline_dir, tab_dir)
    export_table8(args.baseline_dir, tab_dir)
    export_app_table_b1(args.sens_dir, tab_dir)
    export_app_table_b2_b3(args.sens_dir, tab_dir)
    export_app_table_c1(args.sens_dir, tab_dir)
    export_app_table_c2(args.baseline_dir, tab_dir)

    print("\n--- Automated Terminology & Scope Audit ---")
    if AUDIT_VIOLATIONS:
        print(f"[WARNING] Found {len(AUDIT_VIOLATIONS)} audit issue(s):")
        for v in AUDIT_VIOLATIONS:
            print("  -", v)
        raise SystemExit(1)
    else:
        print("PASS: 0 banned-term violations across all generated figures and LaTeX tables.")


if __name__ == "__main__":
    main()
