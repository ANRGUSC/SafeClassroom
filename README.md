# Deep Reinforcement Learning for Safe Classroom Occupancy Decisions during Epidemics

Official code repository for:

> **Elizabeth Ondula and Bhaskar Krishnamachari**, *"Deep Reinforcement Learning for Safe Classroom Occupancy Decisions during Epidemics,"* IEEE Access.

This repository implements the classroom infection-control Gymnasium environment, deep reinforcement learning (DRL) agents (Double DQN and discrete/continuous/101-level PPO), non-learning reference policies (Myopic, Critical Capacity, Rolling-Horizon Controller, and Clairvoyant Dynamic Programming), hyperparameter tuning, and a single-command pipeline to reproduce all experiments, figures, and tables in the paper.

---

## 1. Environment Setup (Conda)

Create and activate the Conda environment (installs PyTorch, Gymnasium, NumPy, SciPy, Pandas, Matplotlib, and the local `campus_gym` package):

```bash
conda env create -f environment.yml
conda activate safe-classroom-rl
```

Verify the installation and run the built-in environment, DP, and tie-breaking consistency checks:

```bash
python test_env_consistency.py
```

*(Alternative without Conda: `pip install -r requirements.txt && pip install -e ./campus_gym` using Python 3.10+.)*

---

## 2. Quick Start (Single-Command Pipeline)

All workflows are driven through **`run_final_pipeline.py`**—no multi-step manual command chains are required.

| Goal | Command | What It Runs & Where Outputs Go |
| :--- | :--- | :--- |
| **Fast demo (~1–2 min)** | `python run_final_pipeline.py --mode quick` | Consistency tests + 1-seed, 200-episode demo of Double DQN, Discrete PPO, and Continuous PPO on `baseline` ($\omega = 0.4$) + evaluation (`results_quick/`). |
| **Tune learning rates only** | `python run_final_pipeline.py --mode tune --workers 8` | 10-seed cross-regime learning-rate search across the 9 tuning cases (`baseline` + `indoor_amplifying`) into `results_final/tuning/`. |
| **Reproduce main paper** | `python run_final_pipeline.py --mode main --workers 8` | Full 10-seed tuning + 10-seed training (4,000 episodes, 15 cases) + synthetic/historical evaluation, reporting errors, rolling-horizon controller, paired CIs, limits, parameter mismatch, figures & tables (`results_final/`). |
| **Reproduce entire paper (main + all appendices)** | `python run_final_pipeline.py --mode full --workers 8` | Everything in `main` **plus** 101-level PPO, shared-LR check, weeks-left & previous-risk inputs, and $2 \times 2$ persistence $\times$ linear exposure sensitivity (`results_final/` and `results_final_sensitivity/`). |
| **Regenerate all tables & figures from saved checkpoints** | `python run_final_pipeline.py --mode eval-only --workers 8` | Skips tuning & training; re-runs all evaluations, paired statistics, parameter mismatch, and exports all `.png`/`.pdf` figures and `.tex` tables. |

**Notes:**
- Add `--skip-tune` to `--mode main` or `--mode full` to reuse saved/default tuned learning rates (`0.001` Double DQN, `0.003` Discrete PPO, `0.01` Continuous PPO, `0.003` 101-level PPO).
- Adjust `--workers` to match your CPU core count (all training/evaluation runs on CPU and resumes safely if interrupted).

---

## 3. Running Individual DRL Agents

You can also tune or train any single agent directly:

```bash
# Double DQN (three levels: {0, 50, 100})
python double_dqn.py --stage train --regime indoor_amplifying --omega 0.6 --lr 0.001 --num-runs 10 --no-early-stop --workers 4

# Discrete PPO (three levels: {0, 50, 100})
python ppo_agent.py --stage train --regime indoor_amplifying --omega 0.6 --lr 0.003 --num-runs 10 --no-early-stop --workers 4

# Continuous PPO (clipped normal over [0, 1], rounded to {0, ..., 100})
python ppo_continuous_new.py --stage train --regime baseline --omega 0.3 --lr 0.01 --num-runs 10 --no-early-stop --workers 4

# 101-level Categorical PPO (Appendix F ablation, ln(3)/ln(101)-scaled entropy)
python ppo_agent.py --stage train --regime baseline --omega 0.2 --num-action-levels 101 --lr 0.003 --entropy-coef 0.0023805 --agent-tag ppo_cat101 --num-runs 10 --no-early-stop --workers 4
```

Optional flags shared across trainers for the paper's ablations:
- `--obs-mode {current,time,lagged}` — stationary $(I_t/N, c_t)$, weeks remaining $(T - t)/T$, or previous-week risk $c_{t-1}$.
- `--closure-mode {reset,carryover}` with `--carryover-rate 0.30` — post-closure infection persistence $\rho$.
- `--exposure-mode {quadratic,linear}` — quadratic $\beta c_t u_t^2$ vs. linear $\beta c_t N u_t$ community exposure.
- `--stage tune` — runs the 10-seed cross-regime learning-rate search for that agent.

---

## 4. Model & Experimental Overview

A classroom of $N = 100$ students is managed weekly over an undiscounted $T = 15$-week term (`campus_gym/envs/campus_gym_env.py`, parameters in `config.py`):

$$I_{t+1} = \min\left\{\mathrm{round}\!\left(\alpha I_t u_t + \beta c_t u_t^2\right),\; u_t\right\}, \qquad r_t = \omega u_t - (1 - \omega) I_{t+1}.$$

- **Four transmission settings** $(\tilde{\alpha}, \tilde{\beta}) = (N\alpha, N\beta)$: `baseline` $(0.5, 1.0)$, `indoor_amplifying` $(1.5, 0.2)$, `severe` $(1.5, 1.0)$, and `low_community` $(0.5, 0.1)$, giving 15 experimental cases ($\omega \in \{0.1,\dots,0.6\}$ on `baseline`; $\omega \in \{0.2, 0.4, 0.6\}$ on the other three).
- **Action sets:** Three-level $\mathcal{U}_3 = \{0, 50, 100\}$ and integer $\mathcal{U}_{\mathrm{any}} = \{0, 1, \dots, 100\}$. Equal-reward ties break toward the smallest occupancy (`argmax_smallest_tie` with `np.round(values, 9)`).
- **Reference policies:** Three-level & flexible Myopic, Critical Capacity $u_{\mathrm{crit}}(c_t)$ (extended continuously to $\min(N, 1/\alpha)$ at $c_t = 0$), Rolling-Horizon Controller ($H = 5$ weeks holding current $c_t$ constant, standard and stationary), and Clairvoyant DP (`optimal_dp_policy.py`).
- **Disjoint seeds (`config.py`):** 10 tuning seeds (`11..110`), 20 held-out validation traces (`5000..5019`), 10 training seeds (`101..1010`), and 50 synthetic test traces (`10000..10049`).

### Historical Community Risk Data
`aggregated_weekly_risk_levels.csv` (73 weeks, March 2020–August 2021) and `weekly_risk_sample_b.csv` (final 15 weeks, May–August 2021) are derived by weekly aggregation of Los Angeles County community COVID-19 risk levels from [ANRGUSC/covid19_risk_estimation](https://github.com/ANRGUSC/covid19_risk_estimation) (version `bb07a3e`, Kiamari et al. 2020). Historical data are strictly excluded from tuning and training and are used only for evaluation across four non-overlapping 15-week windows and 59 sliding windows.

---

## 5. Reproducing Paper Figures & Tables

| Paper Elements | Generating Script (Called Automatically by `run_final_pipeline.py`) | Output Location |
| :--- | :--- | :--- |
| **Table 4, Table 5, Fig. 3** (Synthetic rewards, paired CIs, planning & stationary controller decomposition) | `evaluate.py`, `rolling_horizon_policy.py`, `paired_stats_and_compliance.py`, `export_revision_artifacts.py` | `results_final/{rolling_horizon,paired_stats,revision_artifacts}/` |
| **Fig. 4, Tables 15–16** (101-level PPO, shared LR, weeks-left & lagged-risk ablations) | `run_sensitivity_suite.py --stage phase2`, `export_revision_artifacts.py` | `results_final_sensitivity/{b1_representation,b2_b3_obs_ablation}/` |
| **Fig. 5, Table 6, Table 21** (Policy maps, Spearman correlations, constant slices, visited-state audit) | `analyze_policies.py`, `generate_paper_figures.py`, `export_revision_artifacts.py` | `results_final/{regime}/policy_analysis/` |
| **Fig. 6, Table 7, Tables 18–20** (Attendance–infection trade-off, operational metrics, 90% & fixed limits) | `evaluate.py`, `paired_stats_and_compliance.py`, `generate_paper_figures.py` | `results_final/paired_stats/`, `results_final/paper_figures/` |
| **Fig. 7, Fig. 12, Tables 10–11** (Four historical windows & weekly schedules) | `paired_stats_and_compliance.py`, `evaluate.py`, `export_revision_artifacts.py` | `results_final/paired_stats/`, `results_final/revision_artifacts/` |
| **Fig. 8, Tables 13–14** ($2 \times 2$ persistence $\times$ linear exposure sensitivity) | `run_sensitivity_suite.py --stage phase3`, `export_revision_artifacts.py` | `results_final_sensitivity/structural_2x2/` |
| **Figs. 9–10, Table 8** (Learning-rate search & training curves) | `double_dqn.py`, `ppo_agent.py`, `ppo_continuous_new.py`, `generate_paper_figures.py` | `results_final/tuning/`, `results_final/paper_figures/` |
| **Fig. 11, Table 9** (DP lookahead, discount factor, term length & rolling-horizon $H \in \{1,2,3,5\}$) | `rolling_horizon_policy.py`, `optimal_dp_policy.py` | `results_final/rolling_horizon/` |
| **Fig. 13, Table 12** (Reporting-error sweep & initial infection count $I_0 \in \{0,1,10,20,32\}$) | `evaluate.py --noise-sweep`, `paired_stats_and_compliance.py`, `export_revision_artifacts.py` | `results_final/{regime}/noise_sweep/`, `results_final/paired_stats/` |
| **Table 17** (Controller & Critical Capacity paired contrasts, stationary controller cost) | `controller_comparison.py` | `results_final/controller_comparison/` |
| **Fig. 14, Table 22** (Wrong transmission parameters: $0.5\times$ to $1.5\times$) | `parameter_mismatch.py` | `results_final/parameter_mismatch/` |

---

## 6. Repository Structure

```text
.
├── environment.yml                 # Conda environment specification (safe-classroom-rl)
├── requirements.txt                # Pip dependency list
├── config.py                       # Regimes, seeds, horizon, budgets, and shared constants
├── campus_gym/                     # Gymnasium classroom infection environment package
│   └── envs/campus_gym_env.py
├── double_dqn.py                   # Double DQN agent (tuning + training)
├── ppo_agent.py                    # Discrete PPO agent (3-level & 101-level Categorical)
├── ppo_continuous_new.py           # Continuous PPO agent (clipped normal)
├── optimal_dp_policy.py            # Clairvoyant DP, Myopic, rolling-horizon step & tie-break helper
├── rolling_horizon_policy.py       # Rolling-horizon controller (H = 1, 2, 3, 5; standard & stationary)
├── evaluate.py                     # Multi-checkpoint evaluation & reporting-error sweep
├── analyze_policies.py             # Policy maps, correlations, constant slices & visited-state audit
├── paired_stats_and_compliance.py  # Paired bootstrap CIs, limits, I0 sweep & historical windows
├── controller_comparison.py        # RL vs. controller/critical capacity & stationary controller cost
├── parameter_mismatch.py           # Wrong transmission parameters sweep (0.5x to 1.5x)
├── run_sensitivity_suite.py        # 101-level PPO, time/lagged inputs & 2x2 infection-model suite
├── threshold_behavior.py           # Analytical critical capacity curves & risk traces
├── plot_pilot.py                   # Training & validation curve plotting helper
├── generate_paper_figures.py       # Core publication figures (.png + .pdf)
├── export_latex_tables.py          # Core booktabs LaTeX tables
├── export_revision_artifacts.py    # Extended publication figures & booktabs LaTeX tables
├── run_final_pipeline.py           # Single-command pipeline (quick / tune / main / full / eval-only)
├── test_env_consistency.py         # Automated consistency & tie-breaking unit tests
├── aggregated_weekly_risk_levels.csv # 73-week historical LA County weekly risk series
└── weekly_risk_sample_b.csv        # 15-week historical window (May–Aug 2021)
```
