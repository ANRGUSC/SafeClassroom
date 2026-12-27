# Safe Classroom Occupancy Decisions during Epidemics (DRL)

Official code for *"Deep Reinforcement Learning for Safe Classroom Occupancy Decisions during Epidemics"* (E. Ondula and B. Krishnamachari, *IEEE Access*).

This repository implements the classroom occupancy Gymnasium environment (`campus_gym`), three deep reinforcement learning agents (Double DQN, Discrete PPO, Continuous PPO), analytical and planning baselines (Myopic, Critical Capacity, Rolling-Horizon DP, Clairvoyant DP), and a single-command pipeline to tune hyperparameters and reproduce all paper figures and LaTeX tables.

## Setup (Conda)

```bash
git clone https://github.com/ANRGUSC/SafeCampus-Multidiscrete.git
cd SafeCampus-Multidiscrete
conda env create -f environment.yml
conda activate safe-classroom-rl
python tests/test_env_consistency.py
```

## Reproduce Paper Results

All experiments run through `run_final_pipeline.py` (all stages support safe resume; adjust `--workers` to match your CPU cores):

```bash
# 1. Fast sanity demo (~1-2 min, 1 seed, 200 episodes -> results_quick/)
python run_final_pipeline.py --mode quick

# 2. Hyperparameter (learning-rate) tuning only (10 seeds x 9 tuning cases)
python run_final_pipeline.py --mode tune --workers 8

# 3. Main paper suite (tune, train K=10 across all 4 settings, evaluate, figures & tables)
python run_final_pipeline.py --mode main --workers 8

# 4. Full paper reproduction (main suite + 101-level PPO, obs ablations, 2x2 infection models)
python run_final_pipeline.py --mode full --workers 8

# 5. Regenerate evaluations, figures, and LaTeX tables from existing checkpoints
python run_final_pipeline.py --mode eval-only --workers 8
```

Use `--skip-tune` with `--mode main` or `--mode full` to reuse saved tuning results, or `--force-tune` / `--force-train` to overwrite completed runs. Generated figures and LaTeX tables are written to `results_final/paper_figures/`, `results_final/paper_tables/`, and `results_final/revision_artifacts/`.

## Run Individual Agents

Each agent script supports `--stage tune` and `--stage train` (add `--no-early-stop` for the full 4,000-episode / 60,000-step budget used in the paper):

```bash
# Double DQN (three-level: 0, 50, 100)
python agents/double_dqn.py --stage train --regime baseline --omega 0.4 --lr 0.001 --num-runs 10 --no-early-stop --workers 4

# Discrete PPO (three-level: 0, 50, 100)
python agents/ppo_agent.py --stage train --regime baseline --omega 0.4 --lr 0.003 --num-runs 10 --no-early-stop --workers 4

# Continuous PPO (ClippedNormal on [0, 100])
python agents/ppo_continuous_new.py --stage train --regime baseline --omega 0.4 --lr 0.01 --num-runs 10 --no-early-stop --workers 4

# 101-level Discrete PPO (0..100)
python agents/ppo_agent.py --stage train --regime baseline --omega 0.4 --num-action-levels 101 --lr 0.003 --entropy-coef 0.0023805 --agent-tag ppo_cat101 --num-runs 10 --no-early-stop --workers 4
```

Optional environment flags supported by all agents: `--obs-mode {current,time,lagged}`, `--closure-mode {reset,carryover}` (with `--carryover-rate 0.30`), and `--exposure-mode {quadratic,linear}`. Valid `--regime` values are `baseline`, `indoor_amplifying`, `severe`, and `low_community`.

To tune a single agent directly:

```bash
python agents/double_dqn.py --stage tune --num-tune-seeds 10 --workers 8
python agents/ppo_agent.py --stage tune --num-tune-seeds 10 --workers 8
python agents/ppo_continuous_new.py --stage tune --lrs 0.0003,0.001,0.003,0.01,0.02 --num-tune-seeds 10 --workers 8
```

## Repository Structure

```text
.
├── config.py                # Shared constants, transmission settings, and disjoint seed pools
├── run_final_pipeline.py    # Single-command runner for demo, tuning, training, and paper artifacts
├── environment.yml          # Conda environment specification (safe-classroom-rl)
├── campus_gym/              # Classroom occupancy Gymnasium environment package
├── agents/                  # DRL trainers (double_dqn.py, ppo_agent.py, ppo_continuous_new.py)
├── policies/                # DP, rolling-horizon, myopic, and critical-capacity rules
├── experiments/             # Evaluation, policy analysis, paired stats, mismatch, and ablations
├── reporting/               # Publication figures (PNG/PDF) and booktabs LaTeX table exporters
├── data/                    # Historical Los Angeles County weekly COVID-19 risk CSVs
└── tests/                   # Environment, DP, and tie-breaking consistency checks
```

## Historical Risk Data

The historical community-risk series in `data/aggregated_weekly_risk_levels.csv` (73 weekly values, March 2020–August 2021) and its final 15-week window `data/weekly_risk_sample_b.csv` were generated from the Los Angeles County COVID-19 risk aggregation pipeline at https://github.com/ANRGUSC/covid19_risk_estimation (version `bb07a3e`). Historical CSV files are used strictly for evaluation and never during tuning or training.
