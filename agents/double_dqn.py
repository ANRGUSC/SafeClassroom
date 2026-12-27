"""
Refactored Double DQN trainer (with experience replay) for SafeCampus-Multidiscrete.

Agent tag: ddqn_replay (or ddqn_replay_tanh when --activation tanh).

Key guarantees:
  - Strictly leak-free: never reads REAL_DATA_FILE; validation uses VAL_SEEDS only.
  - Non-overlapping seed pools from config.py (TUNE_SEEDS, VAL_SEEDS, TRAIN_SEEDS).
  - Option 1 shared learning-rate search across the 9-cell TUNE_PANEL (6 baseline
    omegas + 3 indoor_amplifying omegas) x 3 TUNE_SEEDS with last-3-check normalized
    scoring and conservative tie-breaking.
  - Decoupled step-based epsilon schedule (EPS_START=1.0 -> EPS_END=0.001 over
    DECAY_STEPS=30,000 steps) independent of max_episodes or early stopping.
  - Multi-checkpoint storage (every training run saved under results/{regime}/{agent_tag}/omega_{w}/).
"""

import argparse
import concurrent.futures
import csv
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from campus_gym.envs.campus_gym_env import ClassroomGymEnv
from config import (
    EXTRA_REGIME_OMEGAS,
    FLIP_RATE_TOL,
    GAMMA,
    HIDDEN_DIM,
    MAX_EPISODES,
    MAX_WEEKS,
    MIN_DELTA_NORM,
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    PATIENCE,
    REGIMES,
    RESULTS_DIR,
    TRAIN_RISK_TYPE,
    TRAIN_SEEDS,
    TUNE_PANEL,
    TUNE_SEEDS,
    VAL_INTERVAL_STEPS,
    VAL_REFS_FILE,
    VAL_SEEDS,
    WARMUP_CHECKS_DDQN,
    get_regime_params,
)
from policies.optimal_dp_policy import compute_validation_references

# ============================================================
# 0. FIXED DDQN HYPERPARAMETERS
# ============================================================

EPS_START = 1.0
EPS_END = 0.001
DECAY_EPISODES = 2000
DECAY_STEPS = DECAY_EPISODES * MAX_WEEKS   # 30,000 env steps
DECAY_POWER = 2.0

UPDATE_EVERY = 4             # Gradient step every N env steps (both replay & online)
TARGET_UPDATE_STEPS = 150    # Sync target_net every 150 env steps (= 10 episodes * 15 weeks)
GRAD_CLIP_NORM = 10.0

# Replay buffer defaults (--replay)
BUFFER_SIZE = 30_000         # Half of 60,000 max steps
BATCH_SIZE = 64
MIN_BUFFER = 1000            # Steps before replay gradient updates start

# Candidate LR grid for Option 1 tuning
DEFAULT_LR_CANDIDATES = [0.0003, 0.0005, 0.001, 0.002]
NEAR_TIE_TOL = 0.01          # Pick smaller LR if within 0.01 normalized score of top mean
FLIP_GRID_POINTS = 40
VISITATION_GRID_BINS = 40


# ============================================================
# 1. REPRODUCIBILITY, NETWORK & REPLAY BUFFER
# ============================================================

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def normalize_state(s, total_students: int = 100) -> np.ndarray:
    """Normalize [infected (0..N), risk (0..1), ...] -> [0..1, 0..1, ...] float32."""
    arr = np.asarray(s, dtype=np.float32).copy()
    arr[0] = arr[0] / float(total_students)
    return arr


def get_epsilon(total_steps: int) -> float:
    """Step-based exploration schedule decoupled from total training horizon."""
    progress = min(1.0, float(total_steps) / float(DECAY_STEPS))
    return float(EPS_END + (EPS_START - EPS_END) * ((1.0 - progress) ** DECAY_POWER))


class QNetwork(nn.Module):
    def __init__(self, input_dim: int = 2, output_dim: int = NUM_ACTION_LEVELS,
                 hidden_dim: int = HIDDEN_DIM, activation: str = "relu"):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.activation_name = activation.lower()
        act_cls = nn.ReLU if self.activation_name == "relu" else nn.Tanh
        if self.activation_name not in ("relu", "tanh"):
            raise ValueError(f"Unsupported activation: {activation!r}")
        self.fc = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            act_cls(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            act_cls(),
            nn.Linear(self.hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class ReplayBuffer:
    """Preallocated NumPy FIFO replay buffer."""

    def __init__(self, capacity: int = BUFFER_SIZE, state_dim: int = 2):
        self.capacity = int(capacity)
        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        self.states[self.ptr] = state
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


# ============================================================
# 2. LEAK-FREE VALIDATION & POLICY GRID HELPERS
# ============================================================

def _build_flip_grid_tensor(grid_points: int = FLIP_GRID_POINTS,
                            device: torch.device = torch.device("cpu"),
                            state_dim: int = 2,
                            obs_mode: str = "current") -> torch.Tensor:
    inf_vals = np.linspace(0.0, 1.0, grid_points, dtype=np.float32)
    risk_vals = np.linspace(0.0, 1.0, grid_points, dtype=np.float32)
    ig, rg = np.meshgrid(inf_vals, risk_vals, indexing="ij")
    if state_dim == 2:
        states = np.stack([ig.ravel(), rg.ravel()], axis=1)
    elif obs_mode == "time":
        t_mid = np.full_like(ig.ravel(), 0.5, dtype=np.float32)
        states = np.stack([ig.ravel(), rg.ravel(), t_mid], axis=1)
    else:
        states = np.stack([ig.ravel(), rg.ravel(), rg.ravel()], axis=1)
    return torch.from_numpy(states).to(device)


def extract_policy_grid(policy_net: nn.Module, grid_tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        actions = policy_net(grid_tensor).argmax(dim=1).cpu().numpy()
    return actions.astype(np.int32)


def evaluate_on_seeds(
    policy_net: nn.Module,
    omega: float,
    alpha: float,
    beta: float,
    val_seeds: List[int],
    device: torch.device,
    obs_mode: str = "current",
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> Tuple[float, float]:
    """Deterministic greedy evaluation strictly on synthetic held-out VAL_SEEDS."""
    state_dim = 2 if obs_mode == "current" else 3
    s_buf = torch.zeros(1, state_dim, dtype=torch.float32, device=device)
    rewards = []
    was_training = policy_net.training
    policy_net.eval()

    for seed in val_seeds:
        env = ClassroomGymEnv(
            total_students=100,
            max_weeks=MAX_WEEKS,
            use_discrete_state=False,
            use_continuous_actions=False,
            num_action_levels=NUM_ACTION_LEVELS,
            omega=omega,
            alpha=alpha,
            beta=beta,
            seed=seed,
            mode="eval",
            eval_risk_type=TRAIN_RISK_TYPE,
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
            obs_mode=obs_mode,
        )
        raw_state, _ = env.reset(seed=seed)
        state = normalize_state(raw_state, env.total_students)
        done = False
        ep_reward = 0.0
        while not done:
            s_buf[0].copy_(torch.from_numpy(state))
            with torch.no_grad():
                action = int(policy_net(s_buf).argmax(dim=1).item())
            next_raw, r, term, trunc, _ = env.step(action)
            done = term or trunc
            ep_reward += float(r)
            state = normalize_state(next_raw, env.total_students)
        rewards.append(ep_reward)

    if was_training:
        policy_net.train()
    mean_r = float(np.mean(rewards))
    std_r = float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0
    return mean_r, std_r


def compute_normalized_score(val_reward: float, r_const: float, r_ub: float) -> float:
    denom = r_ub - r_const
    if denom <= 1e-6:
        return float("nan")
    return float((val_reward - r_const) / denom)


# ============================================================
# 3. CORE TRAINING LOOP (REPLAY-BUFFERED DOUBLE DQN)
# ============================================================

def train_single_run(
    regime: str,
    omega: float,
    alpha: float,
    beta: float,
    run_seed: int,
    lr: float,
    activation: str = "relu",
    gamma: float = GAMMA,
    max_episodes: int = MAX_EPISODES,
    early_stop: bool = True,
    require_flip_tol: bool = False,
    val_seeds: Optional[List[int]] = None,
    val_ref: Optional[Dict] = None,
    device_str: str = "cpu",
    val_interval_steps: int = VAL_INTERVAL_STEPS,
    warmup_checks: int = WARMUP_CHECKS_DDQN,
    patience: int = PATIENCE,
    obs_mode: str = "current",
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
    agent_tag_override: Optional[str] = None,
) -> Dict:
    """
    Train one replay-buffered Double DQN run and return checkpoint + diagnostics.
    """
    t0 = time.time()
    set_seed(run_seed)
    device = torch.device(device_str)
    if val_seeds is None:
        val_seeds = list(VAL_SEEDS)
    if val_ref is None:
        val_ref = compute_validation_references(
            regime=regime, omega=omega, val_seeds=val_seeds, gamma=gamma,
            alpha=alpha, beta=beta, cache_path=VAL_REFS_FILE,
            closure_mode=closure_mode, carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )

    r_const = float(val_ref["R_const"])
    r_ub = float(val_ref["R_ub_discrete"])
    r_myopic = float(val_ref["R_myopic"])
    is_trivial = (r_ub - r_const) <= 1e-6

    env = ClassroomGymEnv(
        total_students=100,
        max_weeks=MAX_WEEKS,
        use_discrete_state=False,
        use_continuous_actions=False,
        num_action_levels=NUM_ACTION_LEVELS,
        omega=omega,
        alpha=alpha,
        beta=beta,
        seed=run_seed,
        mode="train",
        eval_risk_type=TRAIN_RISK_TYPE,
        closure_mode=closure_mode,
        carryover_rate=carryover_rate,
        exposure_mode=exposure_mode,
        obs_mode=obs_mode,
    )

    state_dim = env.observation_space.shape[0]
    num_actions = env.action_space.n

    policy_net = QNetwork(state_dim, num_actions, hidden_dim=HIDDEN_DIM, activation=activation).to(device)
    target_net = QNetwork(state_dim, num_actions, hidden_dim=HIDDEN_DIM, activation=activation).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    replay_buf = ReplayBuffer(capacity=BUFFER_SIZE, state_dim=state_dim)
    sample_rng = np.random.default_rng(run_seed + 777_777)

    # Preallocated single-step tensor for greedy action selection
    s_single = torch.zeros(1, state_dim, dtype=torch.float32, device=device)

    flip_grid_tensor = _build_flip_grid_tensor(
        FLIP_GRID_POINTS, device=device, state_dim=state_dim, obs_mode=obs_mode
    )
    prev_policy_grid: Optional[np.ndarray] = None
    visitation_grid = np.zeros((VISITATION_GRID_BINS, VISITATION_GRID_BINS), dtype=np.int64)

    max_steps = int(max_episodes * MAX_WEEKS)
    total_steps = 0
    episodes_completed = 0
    gradient_updates = 0

    episode_rewards: List[float] = []
    val_curve: List[Dict] = []

    # Interval tracking for TD loss & predicted Q
    interval_losses: List[float] = []
    interval_mean_qs: List[float] = []
    interval_max_qs: List[float] = []

    # Best checkpoint & early-stopping trackers
    best_metric = -float("inf")
    best_metric_patience = -float("inf")
    best_val_reward = -float("inf")
    best_norm_score = float("nan")
    best_val_step = 0
    best_state_dict = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}
    no_improve_count = 0
    check_idx = 0
    stopped_early = False

    def _record_visitation(norm_s: np.ndarray):
        bi = int(np.clip(norm_s[0] * VISITATION_GRID_BINS, 0, VISITATION_GRID_BINS - 1))
        br = int(np.clip(norm_s[1] * VISITATION_GRID_BINS, 0, VISITATION_GRID_BINS - 1))
        visitation_grid[bi, br] += 1

    def _run_validation_check(ep_num: int, eps_now: float) -> bool:
        nonlocal check_idx, prev_policy_grid, best_metric, best_metric_patience
        nonlocal best_val_reward, best_norm_score, best_val_step, best_state_dict
        nonlocal no_improve_count, stopped_early

        check_idx += 1
        val_mean, val_std = evaluate_on_seeds(
            policy_net, omega, alpha, beta, val_seeds, device,
            obs_mode=obs_mode, closure_mode=closure_mode,
            carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )
        norm_s = compute_normalized_score(val_mean, r_const, r_ub)

        curr_grid = extract_policy_grid(policy_net, flip_grid_tensor)
        if prev_policy_grid is None:
            flip_rate = float("nan")
        else:
            flip_rate = float(np.mean(curr_grid != prev_policy_grid))
        prev_policy_grid = curr_grid

        mean_loss = float(np.mean(interval_losses)) if interval_losses else float("nan")
        mean_q = float(np.mean(interval_mean_qs)) if interval_mean_qs else float("nan")
        max_q = float(np.max(interval_max_qs)) if interval_max_qs else float("nan")
        interval_losses.clear()
        interval_mean_qs.clear()
        interval_max_qs.clear()

        val_curve.append({
            "check_idx": check_idx,
            "step": total_steps,
            "episode": ep_num,
            "epsilon": round(eps_now, 6),
            "val_reward_mean": round(val_mean, 6),
            "val_reward_std": round(val_std, 6),
            "norm_score": round(norm_s, 6) if not math.isnan(norm_s) else float("nan"),
            "flip_rate": round(flip_rate, 6) if not math.isnan(flip_rate) else float("nan"),
            "mean_td_loss": round(mean_loss, 6) if not math.isnan(mean_loss) else float("nan"),
            "mean_q": round(mean_q, 6) if not math.isnan(mean_q) else float("nan"),
            "max_q": round(max_q, 6) if not math.isnan(max_q) else float("nan"),
        })

        # Metric for checkpointing & patience (use normalized score unless cell is trivial)
        metric = val_mean if is_trivial else norm_s
        min_delta = 1e-3 if is_trivial else MIN_DELTA_NORM

        if metric > best_metric:
            best_metric = metric
            best_val_reward = val_mean
            best_norm_score = norm_s
            best_val_step = total_steps
            best_state_dict = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

        if metric >= best_metric_patience + min_delta:
            best_metric_patience = metric
            no_improve_count = 0
        elif check_idx >= warmup_checks:
            no_improve_count += 1

        if early_stop and check_idx >= warmup_checks and no_improve_count >= patience:
            if (not require_flip_tol) or (not math.isnan(flip_rate) and flip_rate < FLIP_RATE_TOL):
                stopped_early = True
                return True
        return False

    for ep in range(1, max_episodes + 1):
        raw_state, _ = env.reset()
        state = normalize_state(raw_state, env.total_students)
        done = False
        ep_reward = 0.0

        while not done and total_steps < max_steps:
            _record_visitation(state)
            eps_now = get_epsilon(total_steps)

            if random.random() < eps_now:
                action = random.randint(0, num_actions - 1)
            else:
                s_single[0].copy_(torch.from_numpy(state))
                with torch.no_grad():
                    action = int(policy_net(s_single).argmax(dim=1).item())

            next_raw_state, reward, terminated, truncated, _ = env.step(action)
            next_state = normalize_state(next_raw_state, env.total_students)
            done = bool(terminated or truncated)
            ep_reward += float(reward)
            total_steps += 1

            replay_buf.push(state, action, reward, next_state, done)

            if total_steps % UPDATE_EVERY == 0 and len(replay_buf) >= MIN_BUFFER:
                bs, ba, br, bns, bd = replay_buf.sample(BATCH_SIZE, sample_rng)
                s_t = torch.from_numpy(bs).to(device)
                a_t = torch.from_numpy(ba).unsqueeze(1).to(device)
                r_t = torch.from_numpy(br).to(device)
                ns_t = torch.from_numpy(bns).to(device)
                d_t = torch.from_numpy(bd).to(device)

                all_q = policy_net(s_t)
                q_values = all_q.gather(1, a_t)

                with torch.no_grad():
                    next_actions = policy_net(ns_t).argmax(dim=1, keepdim=True)
                    next_q = target_net(ns_t).gather(1, next_actions).squeeze(1)
                    expected_q = r_t + gamma * next_q * (1.0 - d_t)

                loss = loss_fn(q_values.squeeze(1), expected_q)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
                gradient_updates += 1

                interval_losses.append(float(loss.item()))
                interval_mean_qs.append(float(all_q.detach().mean().item()))
                interval_max_qs.append(float(all_q.detach().max().item()))

            if total_steps % TARGET_UPDATE_STEPS == 0:
                target_net.load_state_dict(policy_net.state_dict())

            state = next_state

            if total_steps % val_interval_steps == 0:
                if _run_validation_check(ep, eps_now):
                    break

        episode_rewards.append(ep_reward)
        episodes_completed = ep

        if stopped_early or total_steps >= max_steps:
            break

    # Ensure at least one validation check ran (important for tiny smoke tests)
    if not val_curve:
        _run_validation_check(episodes_completed, get_epsilon(total_steps))

    # Restore best validation checkpoint before returning
    policy_net.load_state_dict(best_state_dict)
    policy_net.eval()

    # Endpoint smoothing for Option 1 tuning (mean of last 3 validation checks)
    last3 = val_curve[-3:] if len(val_curve) >= 3 else val_curve
    last3_val_reward = float(np.mean([row["val_reward_mean"] for row in last3]))
    last3_norm_score = compute_normalized_score(last3_val_reward, r_const, r_ub)
    valid_flips = [row["flip_rate"] for row in last3 if not math.isnan(row["flip_rate"])]
    last3_flip_rate = float(np.mean(valid_flips)) if valid_flips else float("nan")

    wall_time = time.time() - t0
    resolved_tag = agent_tag_override or (
        "ddqn_replay" if activation.lower() == "relu" else f"ddqn_replay_{activation.lower()}"
    )
    meta = {
        "agent_tag": resolved_tag,
        "agent_type": "dqn",
        "state_dim": int(state_dim),
        "num_action_levels": int(NUM_ACTION_LEVELS),
        "obs_mode": str(obs_mode),
        "closure_mode": str(closure_mode),
        "carryover_rate": float(carryover_rate),
        "exposure_mode": str(exposure_mode),
        "replay": True,
        "regime": regime,
        "alpha": float(alpha),
        "beta": float(beta),
        "omega": float(omega),
        "train_seed": int(run_seed),
        "lr": float(lr),
        "gamma": float(gamma),
        "hidden_dim": int(HIDDEN_DIM),
        "activation": activation.lower(),
        "param_count": int(sum(p.numel() for p in policy_net.parameters())),
        "buffer_size": int(BUFFER_SIZE),
        "batch_size": int(BATCH_SIZE),
        "min_buffer": int(MIN_BUFFER),
        "update_every": int(UPDATE_EVERY),
        "target_update_steps": int(TARGET_UPDATE_STEPS),
        "grad_clip_norm": float(GRAD_CLIP_NORM),
        "decay_steps": int(DECAY_STEPS),
        "max_episodes": int(max_episodes),
        "max_steps": int(max_steps),
        "early_stop_enabled": bool(early_stop),
        "require_flip_tol": bool(require_flip_tol),
        "episodes_completed": int(episodes_completed),
        "stop_step": int(total_steps),
        "gradient_updates": int(gradient_updates),
        "best_val_step": int(best_val_step),
        "best_val_reward": float(best_val_reward),
        "best_norm_score": None if math.isnan(best_norm_score) else float(best_norm_score),
        "last3_val_reward": float(last3_val_reward),
        "last3_norm_score": None if math.isnan(last3_norm_score) else float(last3_norm_score),
        "last3_flip_rate": None if math.isnan(last3_flip_rate) else float(last3_flip_rate),
        "final_flip_rate": (
            None if math.isnan(val_curve[-1]["flip_rate"]) else float(val_curve[-1]["flip_rate"])
        ),
        "stopped_early": bool(stopped_early),
        "hit_cap": bool(not stopped_early and total_steps >= max_steps),
        "val_ref": {
            "R_const": r_const,
            "R_myopic": r_myopic,
            "R_ub_discrete": r_ub,
            "R_ub_continuous": float(val_ref["R_ub_continuous"]),
            "near_trivial_discrete": bool(is_trivial),
        },
        "wall_time_sec": round(wall_time, 3),
    }

    return {
        "state_dict": best_state_dict,
        "meta": meta,
        "episode_rewards": episode_rewards,
        "val_curve": val_curve,
        "visitation_grid": visitation_grid,
    }


# ============================================================
# 4. ARTIFACT SAVING HELPERS
# ============================================================

def save_val_curve_csv(path: str, val_curve: List[Dict]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = [
        "check_idx", "step", "episode", "epsilon",
        "val_reward_mean", "val_reward_std", "norm_score",
        "flip_rate", "mean_td_loss", "mean_q", "max_q",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(val_curve)


def save_run_artifacts(out_dir: str, run_idx: int, run_result: Dict):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(run_result["state_dict"], os.path.join(out_dir, f"run{run_idx}.pth"))

    with open(os.path.join(out_dir, f"run{run_idx}_meta.json"), "w") as f:
        json.dump(run_result["meta"], f, indent=2)

    with open(os.path.join(out_dir, f"run{run_idx}_train_rewards.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "total_reward"])
        for ep_i, r in enumerate(run_result["episode_rewards"], start=1):
            writer.writerow([ep_i, round(float(r), 6)])

    save_val_curve_csv(os.path.join(out_dir, f"run{run_idx}_val_curve.csv"), run_result["val_curve"])
    np.save(os.path.join(out_dir, f"run{run_idx}_visitation.npy"), run_result["visitation_grid"])


# ============================================================
# 5. OPTION 1 TUNING PIPELINE & DIAGNOSTICS
# ============================================================

def _tune_worker(task: Dict) -> Dict:
    torch.set_num_threads(1)
    res = train_single_run(
        regime=task["regime"],
        omega=task["omega"],
        alpha=task["alpha"],
        beta=task["beta"],
        run_seed=task["seed"],
        lr=task["lr"],
        activation=task["activation"],
        gamma=task["gamma"],
        max_episodes=task["max_episodes"],
        early_stop=False,  # Always OFF during Option 1 tuning
        val_seeds=task["val_seeds"],
        val_ref=task["val_ref"],
        device_str=task["device"],
        obs_mode=task.get("obs_mode", "current"),
        closure_mode=task.get("closure_mode", "reset"),
        carryover_rate=task.get("carryover_rate", 0.30),
        exposure_mode=task.get("exposure_mode", "quadratic"),
        agent_tag_override=task.get("agent_tag_override"),
    )
    save_val_curve_csv(task["curve_path"], res["val_curve"])
    meta = res["meta"]
    return {
        "lr": task["lr"],
        "regime": task["regime"],
        "omega": task["omega"],
        "seed": task["seed"],
        "last3_val_reward": meta["last3_val_reward"],
        "last3_norm_score": meta["last3_norm_score"],
        "last3_flip_rate": meta["last3_flip_rate"],
        "best_val_reward": meta["best_val_reward"],
        "best_norm_score": meta["best_norm_score"],
        "best_val_step": meta["best_val_step"],
        "R_const": meta["val_ref"]["R_const"],
        "R_myopic": meta["val_ref"]["R_myopic"],
        "R_ub_discrete": meta["val_ref"]["R_ub_discrete"],
        "near_trivial_discrete": meta["val_ref"]["near_trivial_discrete"],
        "beats_const": bool(meta["last3_val_reward"] > meta["val_ref"]["R_const"]),
        "wall_time_sec": meta["wall_time_sec"],
        "curve_path": task["curve_path"],
    }


def summarize_and_select_option1(trials: List[Dict], lr_candidates: List[float],
                                 panel: List[Tuple[str, float]]) -> Dict:
    """Aggregate Option 1 scores across the 9-cell panel and apply conservative selection."""
    lr_summaries = []
    # Map (lr, regime, omega) -> list of trial dicts
    grouped: Dict[Tuple[float, str, float], List[Dict]] = {}
    for t in trials:
        key = (float(t["lr"]), t["regime"], float(t["omega"]))
        grouped.setdefault(key, []).append(t)

    non_trivial_cells = []
    trivial_cells = []
    for reg, om in panel:
        sample_trials = [t for t in trials if t["regime"] == reg and abs(float(t["omega"]) - om) < 1e-9]
        if sample_trials and sample_trials[0]["near_trivial_discrete"]:
            trivial_cells.append((reg, om))
        else:
            non_trivial_cells.append((reg, om))

    for lr in sorted(set(float(x) for x in lr_candidates)):
        lr_trials_nt = []
        cell_means = {}
        cell_raw_means = {}
        below_const_cells = []

        for reg, om in panel:
            cell_t = grouped.get((lr, reg, om), [])
            if not cell_t:
                continue
            raw_m = float(np.mean([x["last3_val_reward"] for x in cell_t]))
            cell_raw_means[f"{reg}:{om}"] = raw_m
            r_const = float(cell_t[0]["R_const"])
            if raw_m < r_const - 1e-9:
                below_const_cells.append(f"{reg}:{om}")
            if not cell_t[0]["near_trivial_discrete"]:
                scores = [float(x["last3_norm_score"]) for x in cell_t if x["last3_norm_score"] is not None]
                if scores:
                    cell_means[f"{reg}:{om}"] = float(np.mean(scores))
                    lr_trials_nt.extend(cell_t)

        all_scores = [float(x["last3_norm_score"]) for x in lr_trials_nt if x["last3_norm_score"] is not None]
        all_flips = [float(x["last3_flip_rate"]) for x in lr_trials_nt if x["last3_flip_rate"] is not None]
        beats_const_frac = (
            float(np.mean([1.0 if x["beats_const"] else 0.0 for x in lr_trials_nt]))
            if lr_trials_nt else 0.0
        )

        lr_summaries.append({
            "lr": lr,
            "n_runs_included": len(all_scores),
            "mean_norm_score": float(np.mean(all_scores)) if all_scores else float("nan"),
            "median_norm_score": float(np.median(all_scores)) if all_scores else float("nan"),
            "worst_cell_mean": float(min(cell_means.values())) if cell_means else float("nan"),
            "worst_cell": min(cell_means, key=cell_means.get) if cell_means else None,
            "frac_beating_const": beats_const_frac,
            "mean_last3_flip_rate": float(np.mean(all_flips)) if all_flips else float("nan"),
            "below_const_cells": below_const_cells,
            "cell_norm_means": cell_means,
            "cell_raw_means": cell_raw_means,
        })

    # Conservative selection: top mean, then smallest LR within NEAR_TIE_TOL (0.01)
    valid = [s for s in lr_summaries if not math.isnan(s["mean_norm_score"])]
    top_mean = max(s["mean_norm_score"] for s in valid)
    near_winners = [s for s in valid if s["mean_norm_score"] >= top_mean - NEAR_TIE_TOL]
    selected = min(near_winners, key=lambda s: s["lr"])

    sorted_lrs = sorted(s["lr"] for s in valid)
    boundary_flag = None
    if selected["lr"] == sorted_lrs[0]:
        boundary_flag = "LOWER_EDGE (consider adding 0.0001 once across all 9 cells)"
    elif selected["lr"] == sorted_lrs[-1]:
        boundary_flag = "UPPER_EDGE (consider adding 0.003 once across all 9 cells)"

    # Per-cell diagnostic: cell best LR vs shared Option 1 LR
    cell_diagnostics = []
    for reg, om in panel:
        ckey = f"{reg}:{om}"
        is_triv = (reg, om) in trivial_cells
        if is_triv:
            best_s = max(valid, key=lambda s: s["cell_raw_means"].get(ckey, -float("inf")))
            cell_diagnostics.append({
                "regime": reg,
                "omega": om,
                "near_trivial": True,
                "best_lr": best_s["lr"],
                "best_cell_raw": best_s["cell_raw_means"].get(ckey),
                "shared_lr_raw": selected["cell_raw_means"].get(ckey),
                "norm_gap_to_cell_best": 0.0,
            })
        else:
            best_s = max(valid, key=lambda s: s["cell_norm_means"].get(ckey, -float("inf")))
            best_val = best_s["cell_norm_means"][ckey]
            shared_val = selected["cell_norm_means"][ckey]
            cell_diagnostics.append({
                "regime": reg,
                "omega": om,
                "near_trivial": False,
                "best_lr": best_s["lr"],
                "best_cell_norm": round(best_val, 4),
                "shared_lr_norm": round(shared_val, 4),
                "norm_gap_to_cell_best": round(best_val - shared_val, 4),
            })

    max_cell_gap = max(d["norm_gap_to_cell_best"] for d in cell_diagnostics)
    return {
        "selected_lr": selected["lr"],
        "top_mean_norm_score": top_mean,
        "selected_summary": selected,
        "near_winners": [s["lr"] for s in near_winners],
        "boundary_flag": boundary_flag,
        "excluded_trivial_cells": [f"{r}:{w}" for r, w in trivial_cells],
        "max_cell_gap_to_best_lr": round(float(max_cell_gap), 4),
        "option1_holds_within_0.03": bool(max_cell_gap <= 0.03),
        "lr_summaries": lr_summaries,
        "cell_diagnostics": cell_diagnostics,
    }


def run_tuning_stage(args, agent_tag: str):
    tune_dir = os.path.join(args.results_dir, "tuning", agent_tag)
    curves_dir = os.path.join(tune_dir, "curves")
    os.makedirs(curves_dir, exist_ok=True)

    lr_candidates = [float(x) for x in args.lrs.split(",")] if args.lrs else list(DEFAULT_LR_CANDIDATES)
    panel = list(TUNE_PANEL)
    val_seeds = list(VAL_SEEDS)
    if args.num_tune_seeds <= len(TUNE_SEEDS):
        tune_seeds = list(TUNE_SEEDS[:args.num_tune_seeds])
    else:
        tune_seeds = [11 * (i + 1) for i in range(args.num_tune_seeds)]
        assert set(tune_seeds).isdisjoint(VAL_SEEDS), "tune_seeds overlaps VAL_SEEDS"
        assert set(tune_seeds).isdisjoint(TRAIN_SEEDS), "tune_seeds overlaps TRAIN_SEEDS"
        assert set(tune_seeds).isdisjoint(range(10000, 10050)), "tune_seeds overlaps EVAL_SEEDS_SINUSOIDAL"

    # Precompute/load validation references sequentially so cache file isn't raced
    print(f"\n=== Option 1 Tuning: {agent_tag} (activation={args.activation}, gamma={args.gamma}) ===")
    print(f"Panel: {len(panel)} cells x {len(tune_seeds)} seeds = {len(panel) * len(tune_seeds)} runs/LR (seeds={tune_seeds})")
    print(f"Candidate LRs: {lr_candidates}")
    val_refs = {}
    for reg, om in panel:
        a, b = get_regime_params(reg)
        val_refs[(reg, om)] = compute_validation_references(
            regime=reg, omega=om, val_seeds=val_seeds, gamma=args.gamma,
            alpha=a, beta=b, cache_path=VAL_REFS_FILE,
            closure_mode=args.closure_mode, carryover_rate=args.carryover_rate,
            exposure_mode=args.exposure_mode,
        )

    # Load existing trials if resuming or adding boundary LR
    results_json = os.path.join(tune_dir, "tuning_results.json")
    existing_trials: Dict[Tuple[float, str, float, int], Dict] = {}
    if os.path.exists(results_json) and not args.force_tune:
        with open(results_json, "r") as f:
            prev = json.load(f)
        for t in prev.get("trials", []):
            key = (float(t["lr"]), t["regime"], float(t["omega"]), int(t["seed"]))
            existing_trials[key] = t
        print(f"Loaded {len(existing_trials)} existing tuning trials from {results_json}.")

    tasks = []
    for lr in lr_candidates:
        for reg, om in panel:
            a, b = get_regime_params(reg)
            for seed in tune_seeds:
                key = (float(lr), reg, float(om), int(seed))
                if key in existing_trials:
                    continue
                curve_path = os.path.join(
                    curves_dir, f"{reg}_omega_{om}_lr_{lr}_seed_{seed}_val_curve.csv"
                )
                tasks.append({
                    "lr": lr,
                    "regime": reg,
                    "omega": om,
                    "alpha": a,
                    "beta": b,
                    "seed": seed,
                    "activation": args.activation,
                    "gamma": args.gamma,
                    "max_episodes": args.max_episodes,
                    "val_seeds": val_seeds,
                    "val_ref": val_refs[(reg, om)],
                    "device": args.device,
                    "curve_path": curve_path,
                    "obs_mode": args.obs_mode,
                    "closure_mode": args.closure_mode,
                    "carryover_rate": args.carryover_rate,
                    "exposure_mode": args.exposure_mode,
                    "agent_tag_override": args.agent_tag,
                })

    print(f"Pending trials to execute: {len(tasks)} (workers={args.workers})")
    t_start = time.time()

    if tasks:
        if args.workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for idx, res in enumerate(ex.map(_tune_worker, tasks), start=1):
                    key = (float(res["lr"]), res["regime"], float(res["omega"]), int(res["seed"]))
                    existing_trials[key] = res
                    ns = res["last3_norm_score"]
                    ns_str = f"{ns:.3f}" if ns is not None else "TRIV"
                    print(
                        f"  [{idx:3d}/{len(tasks)}] lr={res['lr']:<6g} {res['regime']:<17} "
                        f"w={res['omega']:.1f} seed={res['seed']} | "
                        f"val_last3={res['last3_val_reward']:7.2f} norm={ns_str} ({res['wall_time_sec']:.1f}s)"
                    )
        else:
            for idx, task in enumerate(tasks, start=1):
                res = _tune_worker(task)
                key = (float(res["lr"]), res["regime"], float(res["omega"]), int(res["seed"]))
                existing_trials[key] = res
                ns = res["last3_norm_score"]
                ns_str = f"{ns:.3f}" if ns is not None else "TRIV"
                print(
                    f"  [{idx:3d}/{len(tasks)}] lr={res['lr']:<6g} {res['regime']:<17} "
                    f"w={res['omega']:.1f} seed={res['seed']} | "
                    f"val_last3={res['last3_val_reward']:7.2f} norm={ns_str} ({res['wall_time_sec']:.1f}s)"
                )

    all_trials = list(existing_trials.values())
    all_lrs = sorted(set(float(t["lr"]) for t in all_trials))
    summary = summarize_and_select_option1(all_trials, all_lrs, panel)

    payload = {
        "agent_tag": agent_tag,
        "replay": True,
        "activation": args.activation,
        "gamma": float(args.gamma),
        "max_episodes": int(args.max_episodes),
        "tune_seeds": list(tune_seeds),
        "val_seeds_range": [int(val_seeds[0]), int(val_seeds[-1]), len(val_seeds)],
        "lr_candidates_evaluated": all_lrs,
        "summary": summary,
        "trials": all_trials,
    }
    with open(results_json, "w") as f:
        json.dump(payload, f, indent=2)

    tuned_lr_json = os.path.join(tune_dir, "tuned_lr.json")
    with open(tuned_lr_json, "w") as f:
        json.dump({
            "agent_tag": agent_tag,
            "lr": summary["selected_lr"],
            "hidden_dim": HIDDEN_DIM,
            "activation": args.activation,
            "gamma": float(args.gamma),
            "top_mean_norm_score": summary["top_mean_norm_score"],
            "selected_mean_norm_score": summary["selected_summary"]["mean_norm_score"],
            "boundary_flag": summary["boundary_flag"],
            "option1_holds_within_0.03": summary["option1_holds_within_0.03"],
            "max_cell_gap_to_best_lr": summary["max_cell_gap_to_best_lr"],
        }, f, indent=2)

    # Print Gate 3 summary tables
    print("\n" + "=" * 92)
    print(f"OPTION 1 TUNING SUMMARY — {agent_tag} (elapsed {time.time() - t_start:.1f}s)")
    print("=" * 92)
    print(f"{'LR':<9} {'MeanNorm':>9} {'MedNorm':>9} {'WorstCell':>10} {'BeatConst':>10} {'FlipLast3':>10} {'BelowConst'}")
    print("-" * 92)
    for s in summary["lr_summaries"]:
        mark = " <-- SELECTED" if s["lr"] == summary["selected_lr"] else ""
        print(
            f"{s['lr']:<9g} {s['mean_norm_score']:>9.4f} {s['median_norm_score']:>9.4f} "
            f"{s['worst_cell_mean']:>10.4f} {100*s['frac_beating_const']:>9.1f}% "
            f"{s['mean_last3_flip_rate']:>10.4f} {s['below_const_cells']}{mark}"
        )
    if summary["boundary_flag"]:
        print(f"\n[BOUNDARY WARNING] {summary['boundary_flag']}")

    print("\nPer-Cell Option 1 Spread Diagnostic (shared LR vs cell-best LR):")
    print(f"{'Regime':<18} {'omega':>5} {'CellBestLR':>10} {'CellBestNorm':>13} {'SharedLRNorm':>13} {'Gap':>8}")
    print("-" * 74)
    for d in summary["cell_diagnostics"]:
        if d["near_trivial"]:
            print(f"{d['regime']:<18} {d['omega']:>5.1f} {d['best_lr']:>10g} {'[TRIVIAL]':>13} {'[TRIVIAL]':>13} {0.0:>8.4f}")
        else:
            print(
                f"{d['regime']:<18} {d['omega']:>5.1f} {d['best_lr']:>10g} "
                f"{d['best_cell_norm']:>13.4f} {d['shared_lr_norm']:>13.4f} {d['norm_gap_to_cell_best']:>8.4f}"
            )
    print(f"\nMax gap to per-cell best: {summary['max_cell_gap_to_best_lr']:.4f} "
          f"(Option 1 <=0.03? {summary['option1_holds_within_0.03']})")
    print(f"Saved: {results_json}")
    print(f"Saved: {tuned_lr_json}")
    if not args.no_plots:
        try:
            from reporting.plot_pilot import plot_tuning_overview
            plot_tuning_overview(args.results_dir, agent_tag)
        except Exception as e:
            print(f"Warning: auto-plotting tuning overview failed: {e}")
    return summary["selected_lr"]


# ============================================================
# 6. TRAINING & SMOKE STAGES
# ============================================================

def _resolve_tuning_root(results_dir: str, tuning_dir: Optional[str], agent_tag: str, fname: str) -> str:
    candidates = []
    if tuning_dir:
        candidates.append(os.path.join(tuning_dir, agent_tag, fname))
    candidates.append(os.path.join(results_dir, "tuning", agent_tag, fname))
    candidates.append(os.path.join(RESULTS_DIR, "tuning", agent_tag, fname))
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Tuning file {fname} not found for {agent_tag} (checked: {candidates}). Run --stage tune first or pass --lr."
    )


def _load_tuned_lr(results_dir: str, agent_tag: str, tuning_dir: Optional[str] = None) -> float:
    path = _resolve_tuning_root(results_dir, tuning_dir, agent_tag, "tuned_lr.json")
    with open(path, "r") as f:
        data = json.load(f)
    return float(data["lr"])


def _load_per_omega_lrs(
    results_dir: str,
    agent_tag: str,
    regime: str,
    omegas: List[float],
    tuning_dir: Optional[str] = None,
    tie_tol: float = NEAR_TIE_TOL,
) -> Dict[float, float]:
    """
    Select per-(regime, omega) learning rates from tuning_results.json using the
    same conservative tie-break rule (smallest LR within `tie_tol` of cell best).
    For untuned regimes, transfer from the alpha_tilde-matched tuned regime:
      low_community (0.5) -> baseline; severe (1.5) -> indoor_amplifying.
    """
    path = _resolve_tuning_root(results_dir, tuning_dir, agent_tag, "tuning_results.json")
    with open(path, "r") as f:
        data = json.load(f)
    summ = data["summary"]
    lr_summaries = summ["lr_summaries"]
    fallback_shared = float(summ["selected_lr"])

    source_regime_map = {
        "baseline": "baseline",
        "indoor_amplifying": "indoor_amplifying",
        "low_community": "baseline",
        "severe": "indoor_amplifying",
    }
    src_reg = source_regime_map.get(regime, "baseline")

    resolved = {}
    records = {}
    for om in omegas:
        ckey = f"{src_reg}:{om}"
        scores = {}
        for row in lr_summaries:
            cm = row.get("cell_norm_means", {})
            if ckey in cm:
                scores[float(row["lr"])] = float(cm[ckey])
        if scores:
            top_v = max(scores.values())
            near = [lr for lr, sc in scores.items() if sc >= top_v - tie_tol]
            chosen = min(near)
            resolved[om] = chosen
            records[str(om)] = {
                "lr": chosen,
                "source_cell": ckey,
                "top_norm_score": round(top_v, 4),
                "chosen_norm_score": round(scores[chosen], 4),
                "near_winners": sorted(near),
            }
        else:
            resolved[om] = fallback_shared
            records[str(om)] = {"lr": fallback_shared, "source_cell": "fallback_shared"}

    # Persist manifest into results_dir for full reproducibility
    out_dir = os.path.join(results_dir, "tuning", agent_tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"per_omega_lrs_{regime}.json"), "w") as f:
        json.dump({
            "agent_tag": agent_tag,
            "regime": regime,
            "source_tuning_file": path,
            "tie_tol": tie_tol,
            "per_omega": records,
        }, f, indent=2)
    return resolved


def _resolve_omegas(regime: str, omega_arg: Optional[str]) -> List[float]:
    if omega_arg:
        return [float(x.strip()) for x in omega_arg.split(",") if x.strip()]
    if regime == "baseline":
        return list(OMEGA_VALUES)
    return list(EXTRA_REGIME_OMEGAS)


def _train_worker(task: Dict) -> Dict:
    torch.set_num_threads(1)
    res = train_single_run(
        regime=task["regime"],
        omega=task["omega"],
        alpha=task["alpha"],
        beta=task["beta"],
        run_seed=task["train_seed"],
        lr=task["lr"],
        activation=task["activation"],
        gamma=task["gamma"],
        max_episodes=task["max_episodes"],
        early_stop=task["early_stop"],
        require_flip_tol=task["require_flip_tol"],
        val_seeds=task["val_seeds"],
        val_ref=task["val_ref"],
        device_str=task["device"],
        val_interval_steps=task["val_interval_steps"],
        warmup_checks=task["warmup_checks"],
        obs_mode=task.get("obs_mode", "current"),
        closure_mode=task.get("closure_mode", "reset"),
        carryover_rate=task.get("carryover_rate", 0.30),
        exposure_mode=task.get("exposure_mode", "quadratic"),
        agent_tag_override=task.get("agent_tag_override"),
    )
    save_run_artifacts(task["out_dir"], task["run_idx"], res)
    return {"run_idx": task["run_idx"], "omega": task["omega"], "out_dir": task["out_dir"], "meta": res["meta"]}


def run_training_stage(args, agent_tag: str, smoke: bool = False):
    regime = args.regime
    if args.alpha is not None and args.beta is not None:
        alpha, beta = float(args.alpha), float(args.beta)
    else:
        alpha, beta = get_regime_params(regime)

    omegas = _resolve_omegas(regime, args.omega)
    if args.lr is not None:
        lr_by_omega = {om: float(args.lr) for om in omegas}
    elif smoke:
        lr_by_omega = {om: 0.001 for om in omegas}
    elif args.lr_mode == "per-omega":
        lr_by_omega = _load_per_omega_lrs(
            args.results_dir, agent_tag, regime, omegas, tuning_dir=args.tuning_dir
        )
    else:
        shared_lr = _load_tuned_lr(args.results_dir, agent_tag, tuning_dir=args.tuning_dir)
        lr_by_omega = {om: shared_lr for om in omegas}

    num_runs = args.num_runs
    if num_runs <= len(TRAIN_SEEDS):
        seeds = list(TRAIN_SEEDS[:num_runs])
    else:
        # Extend deterministically for K=10 paper runs (606, 707, 808, ...)
        seeds = [101 * (i + 1) for i in range(num_runs)]
        assert set(seeds).isdisjoint(TUNE_SEEDS)
        assert set(seeds).isdisjoint(VAL_SEEDS)
        assert set(seeds).isdisjoint(range(10000, 10050))

    early_stop = args.early_stop if args.early_stop is not None else True
    val_interval = 500 if smoke and args.max_episodes * MAX_WEEKS < VAL_INTERVAL_STEPS else VAL_INTERVAL_STEPS
    warmup_checks = 2 if smoke and args.max_episodes < 1000 else WARMUP_CHECKS_DDQN

    val_seeds = list(VAL_SEEDS)
    val_refs = {}
    for om in omegas:
        val_refs[om] = compute_validation_references(
            regime=regime, omega=om, val_seeds=val_seeds, gamma=args.gamma,
            alpha=alpha, beta=beta, cache_path=VAL_REFS_FILE,
            closure_mode=args.closure_mode, carryover_rate=args.carryover_rate,
            exposure_mode=args.exposure_mode,
        )

    stage_label = "SMOKE TEST" if smoke else "FINAL TRAINING"
    base_dir = os.path.join(args.results_dir, "smoke" if smoke else regime, agent_tag)
    lr_desc = (
        f"{next(iter(lr_by_omega.values())):g}"
        if len(set(lr_by_omega.values())) == 1
        else {om: lr_by_omega[om] for om in omegas}
    )
    print(f"\n=== {stage_label}: {agent_tag} | regime={regime} (alpha={alpha}, beta={beta}) ===")
    print(f"Omegas={omegas} | lr_mode={args.lr_mode} | lr={lr_desc} | gamma={args.gamma} | activation={args.activation} | "
          f"runs={num_runs} (seeds={seeds}) | max_ep={args.max_episodes} | early_stop={early_stop}")

    tasks = []
    completed = []
    skipped = 0
    for om in omegas:
        lr_om = lr_by_omega[om]
        out_dir = os.path.join(base_dir, f"omega_{om}")
        for run_idx, seed in enumerate(seeds):
            pth_path = os.path.join(out_dir, f"run{run_idx}.pth")
            meta_path = os.path.join(out_dir, f"run{run_idx}_meta.json")
            if (not smoke) and (not args.force_train) and os.path.exists(pth_path) and os.path.exists(meta_path):
                try:
                    with open(meta_path, "r") as f:
                        existing_meta = json.load(f)
                    if (
                        existing_meta.get("agent_tag") == agent_tag
                        and str(existing_meta.get("obs_mode", "current")) == str(args.obs_mode)
                        and str(existing_meta.get("closure_mode", "reset")) == str(args.closure_mode)
                        and str(existing_meta.get("exposure_mode", "quadratic")) == str(args.exposure_mode)
                        and int(existing_meta.get("train_seed", -1)) == int(seed)
                        and abs(float(existing_meta.get("lr", -1.0)) - float(lr_om)) < 1e-12
                        and abs(float(existing_meta.get("gamma", -1.0)) - float(args.gamma)) < 1e-12
                        and str(existing_meta.get("activation", "")).lower() == args.activation.lower()
                        and bool(existing_meta.get("early_stop_enabled", not early_stop)) == bool(early_stop)
                        and int(existing_meta.get("max_episodes", -1)) == int(args.max_episodes)
                    ):
                        completed.append({"run_idx": run_idx, "omega": om, "out_dir": out_dir, "meta": existing_meta})
                        skipped += 1
                        continue
                except Exception:
                    pass
            tasks.append({
                "regime": regime,
                "omega": om,
                "alpha": alpha,
                "beta": beta,
                "run_idx": run_idx,
                "train_seed": seed,
                "lr": lr_om,
                "activation": args.activation,
                "gamma": args.gamma,
                "max_episodes": args.max_episodes,
                "early_stop": early_stop,
                "require_flip_tol": args.require_flip_tol,
                "val_seeds": val_seeds,
                "val_ref": val_refs[om],
                "device": args.device,
                "val_interval_steps": val_interval,
                "warmup_checks": warmup_checks,
                "obs_mode": args.obs_mode,
                "closure_mode": args.closure_mode,
                "carryover_rate": args.carryover_rate,
                "exposure_mode": args.exposure_mode,
                "agent_tag_override": args.agent_tag,
                "out_dir": out_dir,
            })

    if skipped:
        print(f"Resuming: skipping {skipped} existing matching run(s); {len(tasks)} new run(s) to execute.")

    t0 = time.time()
    if args.workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(_train_worker, tasks), start=1):
                completed.append(r)
                m = r["meta"]
                ns = f"{m['best_norm_score']:.3f}" if m["best_norm_score"] is not None else "TRIV"
                print(
                    f"  [{idx:3d}/{len(tasks)}] w={r['omega']:.1f} run{r['run_idx']} (seed={m['train_seed']}) | "
                    f"best_val={m['best_val_reward']:7.2f} (norm={ns} @ step {m['best_val_step']}) | "
                    f"stop={m['stop_step']} hit_cap={m['hit_cap']} ({m['wall_time_sec']:.1f}s)"
                )
    else:
        for idx, task in enumerate(tasks, start=1):
            r = _train_worker(task)
            completed.append(r)
            m = r["meta"]
            ns = f"{m['best_norm_score']:.3f}" if m["best_norm_score"] is not None else "TRIV"
            print(
                f"  [{idx:3d}/{len(tasks)}] w={r['omega']:.1f} run{r['run_idx']} (seed={m['train_seed']}) | "
                f"best_val={m['best_val_reward']:7.2f} (norm={ns} @ step {m['best_val_step']}) | "
                f"stop={m['stop_step']} hit_cap={m['hit_cap']} ({m['wall_time_sec']:.1f}s)"
            )

    hit_cap_rate = 100.0 * float(np.mean([1.0 if r["meta"]["hit_cap"] else 0.0 for r in completed]))
    print(f"\nCompleted {len(completed)} run(s) in {time.time() - t0:.1f}s | hit_cap={hit_cap_rate:.1f}% | out={base_dir}")

    if smoke:
        # Gate 2 explicit diagnostic checks
        m0 = completed[0]["meta"]
        print("\n--- Gate 2 Smoke Diagnostics ---")
        print(f"  param_count           : {m0['param_count']} (expected 4547 for 2->64->64->3)")
        print(f"  gradient_updates      : {m0['gradient_updates']}")
        print(f"  eps(0)={get_epsilon(0):.4f}, eps(15000)={get_epsilon(15000):.4f}, "
              f"eps(30000)={get_epsilon(30000):.4f}, eps(60000)={get_epsilon(60000):.4f}")
        est_4k = m0["wall_time_sec"] * (MAX_EPISODES / max(1, m0["episodes_completed"]))
        print(f"  est. 4,000-ep runtime : ~{est_4k:.1f}s per run (single core)")

    if not args.no_plots:
        try:
            from reporting.plot_pilot import generate_training_plots
            out_regime = "smoke" if smoke else regime
            generate_training_plots(
                results_dir=args.results_dir,
                regime=out_regime,
                agent_tags=[agent_tag],
                omegas=omegas,
                alpha=alpha,
                beta=beta,
            )
        except Exception as e:
            print(f"Warning: auto-plotting training diagnostics failed: {e}")


# ============================================================
# 7. CLI ENTRY POINT
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refactored Double DQN trainer (with experience replay).")
    parser.add_argument("--stage", choices=["smoke", "tune", "train", "all"], default="all")
    parser.add_argument("--replay", action="store_true", default=True,
                        help="Experience replay is always enabled (flag kept for CLI compatibility).")
    parser.add_argument("--activation", choices=["relu", "tanh"], default="relu")
    parser.add_argument("--regime", choices=list(REGIMES.keys()), default="baseline")
    parser.add_argument("--alpha", type=float, default=None, help="Optional raw alpha override.")
    parser.add_argument("--beta", type=float, default=None, help="Optional raw beta override.")
    parser.add_argument("--omega", type=str, default=None,
                        help="Single omega or comma-separated list (e.g. '0.4' or '0.2,0.4,0.6').")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate (skips tuned_lr.json).")
    parser.add_argument("--lr-mode", choices=["shared", "per-omega"], default="shared",
                        help="Select Option 1 shared LR ('shared') or per-(regime, omega) LR ('per-omega').")
    parser.add_argument("--tuning-dir", type=str, default=None,
                        help="Optional tuning root directory (defaults to {results_dir}/tuning, fallback results/tuning).")
    parser.add_argument("--lrs", type=str, default=None,
                        help="Comma-separated candidate LRs for --stage tune (default: 0.0003,0.0005,0.001,0.002).")
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--num-tune-seeds", type=int, default=len(TUNE_SEEDS),
                        help="Number of independent tuning seeds per (cell, LR) during --stage tune.")
    parser.add_argument("--num-runs", type=int, default=len(TRAIN_SEEDS))
    parser.add_argument("--max-episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable early stopping during train/smoke (always OFF during tune).")
    parser.add_argument("--require-flip-tol", action="store_true", default=False,
                        help="Also require flip_rate < FLIP_RATE_TOL for early stopping.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel CPU worker processes for tune/train.")
    parser.add_argument("--force-tune", action="store_true", default=False,
                        help="Re-run all tuning trials instead of resuming existing tuning_results.json.")
    parser.add_argument("--force-train", action="store_true", default=False,
                        help="Re-run all training seeds instead of skipping existing matching checkpoints.")
    parser.add_argument("--no-plots", action="store_true", default=False,
                        help="Skip automatic diagnostic plotting after tune/train.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--obs-mode", choices=["current", "time", "lagged"], default="current")
    parser.add_argument("--closure-mode", choices=["reset", "carryover"], default="reset")
    parser.add_argument("--carryover-rate", type=float, default=0.30)
    parser.add_argument("--exposure-mode", choices=["quadratic", "linear"], default="quadratic")
    parser.add_argument("--agent-tag", type=str, default=None,
                        help="Optional explicit agent folder tag override.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.agent_tag:
        agent_tag = args.agent_tag
    else:
        agent_tag = "ddqn_replay"
        if args.activation != "relu":
            agent_tag = f"{agent_tag}_{args.activation}"

    if args.stage == "smoke":
        run_training_stage(args, agent_tag, smoke=True)
    elif args.stage == "tune":
        run_tuning_stage(args, agent_tag)
    elif args.stage == "train":
        run_training_stage(args, agent_tag, smoke=False)
    elif args.stage == "all":
        run_tuning_stage(args, agent_tag)
        run_training_stage(args, agent_tag, smoke=False)


if __name__ == "__main__":
    main()
