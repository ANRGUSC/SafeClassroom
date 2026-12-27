#!/usr/bin/env python3
"""
export_latex_tables.py — Export ready-to-paste IEEE Access booktabs LaTeX tables
from frozen K = 10 CSV/JSON artifacts into results/paper_tables/.

All tables place captions strictly ABOVE tabular environments and enforce the
locked scope (no ddqn_online, no activation swap, no gamma=0.95, empirical z=90%
quantile operating bounds rather than formal guarantees).

Outputs (results/paper_tables/):
    - table1_setup.tex
    - table2_baseline_performance.tex
    - table3_operating_bounds.tex
    - table4_regimes.tex
    - app_tables.tex

Usage:
    python3 export_latex_tables.py
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from config import (
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    HIDDEN_DIM,
    MAX_EPISODES,
    MAX_STEPS,
    MAX_WEEKS,
    MIN_DELTA_NORM,
    OMEGA_VALUES,
    PATIENCE,
    REAL_DATA_FILE,
    REGIMES,
    RESULTS_DIR,
    TOTAL_STUDENTS,
    TRAIN_SEEDS,
    TUNE_SEEDS,
    VAL_INTERVAL_STEPS,
    VAL_SEEDS,
    WARMUP_CHECKS_DDQN,
)

OUT_DIR = os.path.join(RESULTS_DIR, "paper_tables")
REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]
REGIME_TEX = {
    "baseline": r"Baseline $(0.5, 1.0)$",
    "indoor_amplifying": r"Indoor-Amp.\ $(1.5, 0.2)$",
    "severe": r"Severe $(1.5, 1.0)$",
    "low_community": r"Low-Comm.\ $(0.5, 0.1)$",
}
LEARNERS = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
AGENT_TEX = {
    "Myopic": "Myopic",
    "Critical Capacity": "Crit.\\ Cap.",
    "ddqn_replay": "DDQN (Replay)",
    "ppo_discrete": "PPO (Discrete)",
    "ppo_continuous": "PPO (Continuous)",
    "Upper Bound (Discrete)": "UB (Disc)",
    "Upper Bound (Continuous)": "UB (Cont)",
}


def _read_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def _fmt_mean_sd(mean_v: float, sd_v: float, bold: bool = False) -> str:
    if np.isnan(mean_v):
        return "--"
    if np.isnan(sd_v):
        s = f"{mean_v:.1f}"
    else:
        s = f"${mean_v:.1f} \\pm {sd_v:.1f}$"
    return f"\\textbf{{{s}}}" if bold else s


def _write_tex(filename: str, content: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w") as f:
        f.write(content.rstrip() + "\n")
    print(f"Saved: {path}")


# ============================================================
# TABLE 1: Architectures, Hyperparameters & Disjoint Seeds
# ============================================================

def export_table1():
    meta_paths = {
        "ddqn_replay": os.path.join(RESULTS_DIR, "baseline", "ddqn_replay", "omega_0.4", "run0_meta.json"),
        "ppo_discrete": os.path.join(RESULTS_DIR, "baseline", "ppo_discrete", "omega_0.4", "run0_meta.json"),
        "ppo_continuous": os.path.join(RESULTS_DIR, "baseline", "ppo_continuous", "omega_0.4", "run0_meta.json"),
    }
    lr_paths = {
        ag: os.path.join(RESULTS_DIR, "tuning", ag, "tuned_lr.json")
        for ag in LEARNERS
    }

    params = {}
    lrs = {}
    for ag in LEARNERS:
        if os.path.exists(meta_paths[ag]):
            params[ag] = int(_read_json(meta_paths[ag]).get("param_count", 0))
        else:
            params[ag] = {"ddqn_replay": 4547, "ppo_discrete": 8964, "ppo_continuous": 8835}[ag]
        if os.path.exists(lr_paths[ag]):
            lrs[ag] = float(_read_json(lr_paths[ag])["lr"])
        else:
            lrs[ag] = {"ddqn_replay": 0.0005, "ppo_discrete": 0.003, "ppo_continuous": 0.01}[ag]

    tune_seeds_used = list(TUNE_SEEDS)
    t_sample = os.path.join(RESULTS_DIR, "tuning", "ddqn_replay", "tuning_results.json")
    if os.path.exists(t_sample):
        tune_seeds_used = _read_json(t_sample).get("tune_seeds", tune_seeds_used)
    early_stop_on = True
    if os.path.exists(meta_paths["ddqn_replay"]):
        early_stop_on = bool(_read_json(meta_paths["ddqn_replay"]).get("early_stop_enabled", True))

    if early_stop_on:
        budget_line1 = (
            f"\\multicolumn{{7}}{{l}}{{\\textbf{{Budget \\& Early Stopping:}} Cap {MAX_EPISODES:,} episodes ({MAX_STEPS:,} steps); "
            f"validation every {VAL_INTERVAL_STEPS:,} steps (DDQN) / 2,400 steps (PPO);}} \\\\"
        )
        budget_line2 = (
            f"\\multicolumn{{7}}{{l}}{{warmup {WARMUP_CHECKS_DDQN} checks / 30k steps (DDQN) and 8 checks / 19.2k steps (PPO); "
            f"patience {PATIENCE} checks ($\\Delta s \\ge {MIN_DELTA_NORM}$); best-checkpoint restore.}} \\\\"
        )
    else:
        budget_line1 = (
            f"\\multicolumn{{7}}{{l}}{{\\textbf{{Budget \\& Checkpointing:}} Full {MAX_EPISODES:,} episodes ({MAX_STEPS:,} steps) per run "
            f"(early stopping disabled); validation every {VAL_INTERVAL_STEPS:,} steps (DDQN) / 2,400 steps (PPO);}} \\\\"
        )
        budget_line2 = (
            "\\multicolumn{7}{l}{best held-out validation checkpoint restored at episode 4,000.} \\\\"
        )

    tune_seeds_tex = f"{tune_seeds_used[0]}--{tune_seeds_used[-1]}" if len(tune_seeds_used) > 3 else str(tune_seeds_used)

    tex = rf"""% Table 1: Experimental setup, architectures, shared tuned LRs, and disjoint seeds
\begin{{table*}}[t]
\centering
\caption{{Agent Architectures, Shared Hyperparameters, Training Protocol, and Disjoint Seed Pools ($N = {TOTAL_STUDENTS}$, $T = {MAX_WEEKS}$ weeks, $\gamma = {GAMMA:.1f}$).}}
\label{{tab:setup}}
\small
\begin{{tabular}}{{lcccccc}}
\toprule
Agent & Policy Head & Hidden Layers & Activation & Params & Shared LR & Key Update Settings \\
\midrule
DDQN (Replay) & 3-action Q-net & $2 \times {HIDDEN_DIM}$ & ReLU & {params['ddqn_replay']:,} & ${lrs['ddqn_replay']:g}$ & Replay $30\text{{k}}$, batch 64, target sync 150 steps \\
PPO (Discrete) & 3-class Softmax & $2 \times {HIDDEN_DIM}$ (A+C) & Tanh & {params['ppo_discrete']:,} & ${lrs['ppo_discrete']:g}$ & 32 eps (480 steps)/upd, $K_{{\mathrm{{ep}}}}=10$, $\lambda=0.95$, $c_H=0.01$ \\
PPO (Continuous) & ClippedNormal & $2 \times {HIDDEN_DIM}$ (A+C) & Tanh & {params['ppo_continuous']:,} & ${lrs['ppo_continuous']:g}$ & 32 eps (480 steps)/upd, $K_{{\mathrm{{ep}}}}=10$, $\lambda=0.95$, $c_H=0.002$ \\
\midrule
{budget_line1}
{budget_line2}
\multicolumn{{7}}{{l}}{{\textbf{{Disjoint Seed Pools:}} Tune = \texttt{{{tune_seeds_tex}}} ({len(tune_seeds_used)}); Val = \texttt{{{VAL_SEEDS[0]}--{VAL_SEEDS[-1]}}} ({len(VAL_SEEDS)}); Train = \texttt{{101--1010}} ($K={len(TRAIN_SEEDS)}$);}} \\
\multicolumn{{7}}{{l}}{{Synthetic Test = \texttt{{{EVAL_SEEDS_SINUSOIDAL[0]}--{EVAL_SEEDS_SINUSOIDAL[-1]}}} ({len(EVAL_SEEDS_SINUSOIDAL)} waves); Real Trace = \texttt{{{REAL_DATA_FILE.replace('_', r'\_')}}} (untouched during tune/train).}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    _write_tex("table1_setup.tex", tex)


# ============================================================
# TABLE 2: Baseline (0.5, 1.0) Synthetic & Real CSV Performance
# ============================================================

def export_table2():
    sp = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "summary_pilot.csv")
    dp = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_data", "summary_pilot.csv")
    if not (os.path.exists(sp) and os.path.exists(dp)):
        print("[SKIP] table2_baseline_performance.tex (missing baseline summary_pilot.csv)")
        return

    df_s, df_d = pd.read_csv(sp), pd.read_csv(dp)
    cols_order = [
        "Myopic", "Critical Capacity", "ddqn_replay", "ppo_discrete", "ppo_continuous",
        "Upper Bound (Discrete)", "Upper Bound (Continuous)",
    ]

    def _build_block(df: pd.DataFrame) -> List[str]:
        block_lines = []
        for om in OMEGA_VALUES:
            sub = df[np.isclose(df["omega"], om)].set_index("agent")
            learner_vals = {ag: round(float(sub.loc[ag, "mean_reward"]), 1) for ag in LEARNERS if ag in sub.index}
            best_l = max(learner_vals.values()) if learner_vals else -1e9
            cells = [f"{om:.1f}"]
            for ag in cols_order:
                if ag not in sub.index:
                    cells.append("--")
                    continue
                m = float(sub.loc[ag, "mean_reward"])
                sd = float(sub.loc[ag, "std_reward_across_seeds"]) if ag in LEARNERS else float("nan")
                is_best = (ag in LEARNERS) and (abs(round(m, 1) - best_l) <= 0.05)
                cells.append(_fmt_mean_sd(m, sd, bold=is_best))
            block_lines.append(" & ".join(cells) + r" \\")
        return block_lines

    synth_lines = "\n".join(_build_block(df_s))
    data_lines = "\n".join(_build_block(df_d))

    tex = rf"""% Table 2: Baseline (0.5, 1.0) Synthetic & Real COVID-19 Performance (K=10)
\begin{{table*}}[t]
\centering
\caption{{Baseline Regime ($\tilde{{\alpha}} = 0.5, \tilde{{\beta}} = 1.0$) Cumulative 15-Week Reward Across Attendance Weights $\omega$. Learned agents report mean $\pm$ SD across $K = 10$ independent training seeds; bold marks the top learned agent per row (at real CSV $\omega = 0.5$, PPO Continuous and PPO Discrete are effectively tied, with lower continuous SD).}}
\label{{tab:baseline_perf}}
\small
\begin{{tabular}}{{crrrrrrr}}
\toprule
$\omega$ & Myopic & Crit.\ Cap. & DDQN (Replay) & PPO (Discrete) & PPO (Continuous) & UB (Disc) & UB (Cont) \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel A: Synthetic Evaluation (50 Held-Out Sinusoidal Waves)}}}} \\
{synth_lines}
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel B: Real COVID-19 Trace (\texttt{{{REAL_DATA_FILE.replace('_', r'\_')}}})}}}} \\
{data_lines}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    _write_tex("table2_baseline_performance.tex", tex)


# ============================================================
# TABLE 3: Empirical z=90% Operating Bounds (incl. Critical Capacity)
# ============================================================

def export_table3():
    sp_t = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "operating_bounds_table3.csv")
    dp_t = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_data", "operating_bounds_table3.csv")
    if not (os.path.exists(sp_t) and os.path.exists(dp_t)):
        print("[SKIP] table3_operating_bounds.tex (missing operating_bounds_table3.csv)")
        return

    df_s = pd.read_csv(sp_t)
    df_d = pd.read_csv(dp_t)
    df_s90 = df_s[df_s["z"] == 90]
    df_d90 = df_d[df_d["z"] == 90]

    agents_t3 = [
        "Myopic", "Critical Capacity", "ddqn_replay", "ppo_discrete", "ppo_continuous",
        "Upper Bound (Discrete)", "Upper Bound (Continuous)",
    ]

    def _rows_for(df_z: pd.DataFrame, omegas_sel: List[float]) -> List[str]:
        out = []
        for om_i, om in enumerate(omegas_sel):
            sub = df_z[np.isclose(df_z["omega"], om)].set_index("agent")
            for a_i, ag in enumerate(agents_t3):
                if ag not in sub.index:
                    continue
                r = sub.loc[ag]
                om_cell = f"{om:.1f}" if a_i == 0 else ""
                out.append(
                    f"{om_cell} & {AGENT_TEX[ag]} & {int(r['optimal_x'])} & {int(r['optimal_y'])} & "
                    f"{float(r['mean_attendance']):.1f} & {float(r['mean_infected']):.1f} & "
                    f"{float(r['pct_weeks_closed']):.1f}\\% & {float(r['F_z']):.1f} \\\\"
                )
            if om_i < len(omegas_sel) - 1:
                out.append(r"\addlinespace[2pt]")
        return out

    synth_rows = "\n".join(_rows_for(df_s90, OMEGA_VALUES))
    data_rows = "\n".join(_rows_for(df_d90, [0.1, 0.3, 0.5, 0.6]))

    tex = rf"""% Table 3: Empirical z=90% Quantile Operating Bounds (Baseline, K=10)
\begin{{table*}}[t]
\centering
\caption{{Empirical $z = 90\%$ Quantile Operating Bounds on Baseline ($\tilde{{\alpha}} = 0.5, \tilde{{\beta}} = 1.0$, $K = 10$ checkpoints), including Critical Capacity. $X^*$ is the empirical 90th-percentile weekly infection ceiling, $Y^*$ is the empirical 10th-percentile weekly admission floor, and $F_{{90}} = \omega Y^* - (1-\omega) X^*$ (empirical operating quantiles, not formal guarantees).}}
\label{{tab:operating_bounds}}
\scriptsize
\begin{{tabular}}{{clrrrrrr}}
\toprule
$\omega$ & Policy & $X^*$ & $Y^*$ & Mean Att. & Mean Inf. & \% Closed & $F_{{90}}$ \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel A: Synthetic Evaluation (50 Held-Out Sinusoidal Waves)}}}} \\
{synth_rows}
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel B: Real COVID-19 Trace (Representative Weights $\omega \in \{{0.1, 0.3, 0.5, 0.6\}}$)}}}} \\
{data_rows}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    _write_tex("table3_operating_bounds.tex", tex)


# ============================================================
# TABLE 4: 4-Regime Sensitivity (omega in {0.2, 0.4, 0.6})
# ============================================================

def export_table4():
    cols_order = [
        "Myopic", "Critical Capacity", "ddqn_replay", "ppo_discrete", "ppo_continuous",
        "Upper Bound (Discrete)", "Upper Bound (Continuous)",
    ]

    def _regime_block(mode: str) -> List[str]:
        out = []
        for r_i, reg in enumerate(REGIME_ORDER):
            p = os.path.join(RESULTS_DIR, reg, f"eval_pilot_{mode}", "summary_pilot.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            for w_i, om in enumerate(EXTRA_REGIME_OMEGAS):
                sub = df[np.isclose(df["omega"], om)].set_index("agent")
                learner_vals = {ag: round(float(sub.loc[ag, "mean_reward"]), 1) for ag in LEARNERS if ag in sub.index}
                best_l = max(learner_vals.values()) if learner_vals else -1e9
                reg_cell = REGIME_TEX[reg] if w_i == 0 else ""
                cells = [reg_cell, f"{om:.1f}"]
                for ag in cols_order:
                    if ag not in sub.index:
                        cells.append("--")
                        continue
                    m = float(sub.loc[ag, "mean_reward"])
                    sd = float(sub.loc[ag, "std_reward_across_seeds"]) if ag in LEARNERS else float("nan")
                    is_best = (ag in LEARNERS) and (abs(round(m, 1) - best_l) <= 0.05)
                    cells.append(_fmt_mean_sd(m, sd, bold=is_best))
                out.append(" & ".join(cells) + r" \\")
            if r_i < len(REGIME_ORDER) - 1:
                out.append(r"\addlinespace[2pt]")
        return out

    synth_block = "\n".join(_regime_block("sinusoidal"))
    data_block = "\n".join(_regime_block("data"))

    tex = rf"""% Table 4: 4-Regime Sensitivity Across Transmission Dynamics (K=10)
\begin{{table*}}[t]
\centering
\caption{{Cross-Regime Sensitivity Analysis Across Four Dimensionless Transmission Regimes $(\tilde{{\alpha}}, \tilde{{\beta}})$ at $\omega \in \{{0.2, 0.4, 0.6\}}$ ($K = 10$ seeds, mean $\pm$ SD). Bold marks the top learned agent per row (ties within 0.1 are both bolded).}}
\label{{tab:regimes}}
\scriptsize
\begin{{tabular}}{{lcrrrrrrr}}
\toprule
Regime $(\tilde{{\alpha}}, \tilde{{\beta}})$ & $\omega$ & Myopic & Crit.\ Cap. & DDQN (Replay) & PPO (Discrete) & PPO (Continuous) & UB (Disc) & UB (Cont) \\
\midrule
\multicolumn{{9}}{{l}}{{\textit{{Panel A: Synthetic Evaluation (50 Held-Out Sinusoidal Waves)}}}} \\
{synth_block}
\midrule
\multicolumn{{9}}{{l}}{{\textit{{Panel B: Real COVID-19 Trace (\texttt{{{REAL_DATA_FILE.replace('_', r'\_')}}})}}}} \\
{data_block}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    _write_tex("table4_regimes.tex", tex)


# ============================================================
# APPENDIX TABLES: Convergence, z=100% Bounds & Option 1 Tuning
# ============================================================

def export_appendix_tables():
    # A1: Convergence summary across K=10 seeds
    conv_lines = []
    for reg in REGIME_ORDER:
        cells = [REGIME_TEX[reg]]
        for ag in LEARNERS:
            metas = sorted(glob.glob(os.path.join(RESULTS_DIR, reg, ag, "omega_*", "run*_meta.json")))
            if not metas:
                cells.append("--")
                continue
            hc, stops, bests = [], [], []
            for mp in metas:
                m = _read_json(mp)
                hc.append(1.0 if m.get("hit_cap", False) else 0.0)
                stops.append(float(m.get("stop_step", 0)) / 1000.0)
                bests.append(float(m.get("best_val_step", 0)) / 1000.0)
            cells.append(f"{100.0*np.mean(hc):.1f}\\% / {np.mean(stops):.1f}k / {np.mean(bests):.1f}k")
        conv_lines.append(" & ".join(cells) + r" \\")

    # A2: Worst-week z=100% bounds on baseline synthetic
    z100_lines = []
    p_t3_s = os.path.join(RESULTS_DIR, "baseline", "eval_pilot_sinusoidal", "operating_bounds_table3.csv")
    if os.path.exists(p_t3_s):
        df_100 = pd.read_csv(p_t3_s)
        df_100 = df_100[df_100["z"] == 100]
        agents_t3 = [
            "Myopic", "Critical Capacity", "ddqn_replay", "ppo_discrete", "ppo_continuous",
            "Upper Bound (Discrete)", "Upper Bound (Continuous)",
        ]
        for om_i, om in enumerate([0.1, 0.3, 0.5, 0.6]):
            sub = df_100[np.isclose(df_100["omega"], om)].set_index("agent")
            for a_i, ag in enumerate(agents_t3):
                if ag not in sub.index:
                    continue
                r = sub.loc[ag]
                om_c = f"{om:.1f}" if a_i == 0 else ""
                z100_lines.append(
                    f"{om_c} & {AGENT_TEX[ag]} & {int(r['optimal_x'])} & {int(r['optimal_y'])} & "
                    f"{float(r['mean_attendance']):.1f} & {float(r['pct_weeks_closed']):.1f}\\% & {float(r['F_z']):.1f} \\\\"
                )
            if om_i < 3:
                z100_lines.append(r"\addlinespace[2pt]")

    # A3: Option 1 Shared-LR Tuning Summary
    tune_lines = []
    n_tune_seeds_obs = len(TUNE_SEEDS)
    for ag in LEARNERS:
        tp = os.path.join(RESULTS_DIR, "tuning", ag, "tuning_results.json")
        if not os.path.exists(tp):
            continue
        td = _read_json(tp)
        n_tune_seeds_obs = len(td.get("tune_seeds", TUNE_SEEDS))
        summ = td["summary"]
        sel = summ["selected_summary"]
        lrs_str = ", ".join(f"{x:g}" for x in td.get("lr_candidates_evaluated", []))
        bflag = "None" if not summ.get("boundary_flag") else "Edge"
        tune_lines.append(
            f"{AGENT_TEX[ag]} & \\texttt{{[{lrs_str}]}} & ${summ['selected_lr']:g}$ & "
            f"{sel['mean_norm_score']:.4f} & {sel['median_norm_score']:.4f} & "
            f"{100.0*sel['frac_beating_const']:.1f}\\% & {sel['mean_last3_flip_rate']:.4f} & {bflag} \\\\"
        )

    # Optional note if a legacy Beta tuning archive exists on disk
    beta_note = ""
    beta_tp = os.path.join(RESULTS_DIR, "tuning", "ppo_continuous_beta", "tuning_results.json")
    if os.path.exists(beta_tp):
        btd = _read_json(beta_tp)
        bsel = btd["summary"]["selected_summary"]
        beta_note = (
            f"\n% Note: archived bounded-sigmoid continuous tuning file present at {beta_tp} "
            f"(mean_norm={bsel['mean_norm_score']:.4f}, beats_const={100.0*bsel['frac_beating_const']:.1f}%).\n"
        )

    runs_per_lr = 9 * n_tune_seeds_obs
    tex = rf"""% Appendix Tables: Convergence (Table A1), Worst-Week z=100% Bounds (Table A2), Option 1 Tuning (Table A3)

\begin{{table*}}[t]
\centering
\caption{{Training Convergence Summary Across $K = 10$ Independent Seeds per Cell (60k Step Budget). Entries report \texttt{{hit\_cap \% / mean stop step / mean best-val step}}.}}
\label{{tab:app_convergence}}
\small
\begin{{tabular}}{{lccc}}
\toprule
Regime $(\tilde{{\alpha}}, \tilde{{\beta}})$ & DDQN (Replay) & PPO (Discrete) & PPO (Continuous) \\
\midrule
{chr(10).join(conv_lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]
\centering
\caption{{Worst-Week ($z = 100\%$) Empirical Operating Bounds on Baseline Synthetic Evaluation (50 Held-Out Waves, $K = 10$ Checkpoints).}}
\label{{tab:app_z100}}
\scriptsize
\begin{{tabular}}{{clrrrrr}}
\toprule
$\omega$ & Policy & $X^*_{{100}}$ & $Y^*_{{100}}$ & Mean Att. & \% Closed & $F_{{100}}$ \\
\midrule
{chr(10).join(z100_lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]
\centering
\caption{{Option 1 Shared Learning-Rate Selection Across the 9-Cell Tuning Panel (6 Baseline + 3 Indoor-Amplifying Cells $\times$ {n_tune_seeds_obs} Tuning Seeds = {runs_per_lr} Runs per Candidate LR; Fixed 60k-Step Budget, Last-3-Check Normalized Score).}}
\label{{tab:app_tuning}}
\scriptsize
\begin{{tabular}}{{llcrrrrl}}
\toprule
Agent & Candidate Grid & Selected LR & Mean Norm & Med.\ Norm & Beats $R_{{\mathrm{{const}}}}$ & Late Flip/Drift & Boundary \\
\midrule
{chr(10).join(tune_lines)}
\bottomrule
\end{{tabular}}
\end{{table*}}
{beta_note}"""
    _write_tex("app_tables.tex", tex)


def main():
    global RESULTS_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Export IEEE Access booktabs LaTeX tables.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir
    OUT_DIR = os.path.join(RESULTS_DIR, "paper_tables")

    print(f"Exporting IEEE Access LaTeX tables from {RESULTS_DIR}/ into {OUT_DIR}/ ...")
    export_table1()
    export_table2()
    export_table3()
    export_table4()
    export_appendix_tables()
    print("Done.")


if __name__ == "__main__":
    main()
