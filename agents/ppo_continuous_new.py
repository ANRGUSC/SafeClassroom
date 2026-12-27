"""
Refactored Continuous Beta-PPO trainer (ppo_continuous) for SafeCampus-Multidiscrete.

Matches the unified pilot workflow established in double_dqn.py & ppo_agent.py:
  - Centralized config.py constants, regimes, and strictly disjoint seed pools.
  - Strictly leak-free: never reads REAL_DATA_FILE; validation uses VAL_SEEDS only.
  - Exact full-episode rollout collection: EPISODES_PER_UPDATE=32 (480 steps) x
    125 updates = 4,000 episodes (60,000 steps) with zero mid-episode truncations.
  - Beta(mu*kappa, (1-mu)*kappa) policy naturally bounded in [0, 1] with exact
    log-probs, undiscounted GAE (gamma=1.0, lambda=0.95), and separate actor/critic
    gradient clipping so large high-omega critic gradients never starve the actor.
  - Option 1 shared learning-rate search normalized against R_ub_continuous.
  - Early stopping with best-checkpoint restoration, multi-checkpoint storage under
    results/{regime}/{agent_tag}/omega_{w}/, and automatic diagnostic plotting.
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
import torch.nn.functional as F
from torch.distributions import Beta, Normal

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
    TOTAL_STUDENTS,
    TRAIN_RISK_TYPE,
    TRAIN_SEEDS,
    TUNE_PANEL,
    TUNE_SEEDS,
    VAL_REFS_FILE,
    VAL_SEEDS,
    get_regime_params,
)
from policies.optimal_dp_policy import compute_validation_references

# ============================================================
# 0. FIXED PPO-CONTINUOUS HYPERPARAMETERS
# ============================================================

EPISODES_PER_UPDATE = 32
ROLLOUT_STEPS = EPISODES_PER_UPDATE * MAX_WEEKS   # 480 steps (125 updates = 60,000 steps)
GAE_LAMBDA = 0.95
K_EPOCHS = 10
EPS_CLIP = 0.2
MAX_GRAD_NORM = 0.5
VALUE_LOSS_COEF = 0.5
ENTROPY_COEF = 0.002                         # Boundary-neutral for ClippedNormal (use 0.001 for Beta)
REWARD_SCALE = 1.0 / float(TOTAL_STUDENTS)   # Internal critic/GAE scaling (0.01); eval rewards untouched

VAL_INTERVAL_UPDATES = 5          # 5 * 480 = 2,400 steps -> 25 checks over 125 updates
WARMUP_CHECKS_PPO = 8             # 8 * 2,400 = 19,200 steps (40 updates)
DEFAULT_LR_CANDIDATES = [0.0003, 0.001, 0.003, 0.01]
NEAR_TIE_TOL = 0.01
FLIP_GRID_POINTS = 40
VISITATION_GRID_BINS = 40


# ============================================================
# 1. REPRODUCIBILITY, NETWORK & ROLLOUT BUFFER
# ============================================================

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def normalize_state(s, total_students: int = TOTAL_STUDENTS) -> np.ndarray:
    arr = np.asarray(s, dtype=np.float32).copy()
    arr[0] = arr[0] / float(total_students)
    return arr


def init_layer(layer: nn.Linear, std: float = float(np.sqrt(2.0)), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """
    PPO continuous actor-critic with unimodal Beta distribution on [0, 1].
    Preserves exact state_dict keys (shared, mean_head, conc_head, critic).
    """

    def __init__(self, state_dim: int = 2, action_dim: int = 1,
                 hidden_dim: int = HIDDEN_DIM, activation: str = "tanh"):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.activation_name = activation.lower()
        if self.activation_name not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation: {activation!r}")
        act_cls = nn.Tanh if self.activation_name == "tanh" else nn.ReLU

        self.shared = nn.Sequential(
            init_layer(nn.Linear(state_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, self.hidden_dim)), act_cls(),
        )
        self.mean_head = init_layer(nn.Linear(self.hidden_dim, action_dim), std=0.01)
        self.conc_head = init_layer(nn.Linear(self.hidden_dim, action_dim), std=0.01)

        self.critic = nn.Sequential(
            init_layer(nn.Linear(state_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, 1), std=1.0),
        )

    def actor_parameters(self):
        return (
            list(self.shared.parameters())
            + list(self.mean_head.parameters())
            + list(self.conc_head.parameters())
        )

    def _distribution(self, state: torch.Tensor) -> Beta:
        h = self.shared(state)
        mu = torch.clamp(torch.sigmoid(self.mean_head(h)), 1e-3, 1.0 - 1e-3)
        kap = F.softplus(self.conc_head(h)) + 1.0
        return Beta(mu * kap, (1.0 - mu) * kap)

    def act(self, state: torch.Tensor):
        dist = self._distribution(state)
        action = torch.clamp(dist.sample(), 1e-6, 1.0 - 1e-6)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action.detach(), log_prob.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        dist = self._distribution(state)
        action = torch.clamp(action, 1e-6, 1.0 - 1e-6)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        return log_prob, state_values, entropy

    @torch.no_grad()
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state)

    def get_mean_action(self, state: torch.Tensor) -> torch.Tensor:
        h = self.shared(state)
        return torch.clamp(torch.sigmoid(self.mean_head(h)), 1e-3, 1.0 - 1e-3)


class ClippedNormalActorCritic(nn.Module):
    """
    PPO continuous actor-critic with unbounded Gaussian mean + learnable log_std
    (CleanRL / SB3 style), clipped to [0, 1] by the environment.

    Eliminates sigmoid gradient vanishing and negative Beta differential-entropy
    boundary repulsion, allowing exact u=0 and u=100 as well as smooth interior
    capacities.
    """

    def __init__(self, state_dim: int = 2, action_dim: int = 1,
                 hidden_dim: int = HIDDEN_DIM, activation: str = "tanh",
                 init_std: float = 0.35):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.activation_name = activation.lower()
        if self.activation_name not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation: {activation!r}")
        act_cls = nn.Tanh if self.activation_name == "tanh" else nn.ReLU

        self.actor = nn.Sequential(
            init_layer(nn.Linear(state_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, action_dim), std=0.01),
        )
        # Center initial mean at 0.5 (mid-room) in [0, 1]
        nn.init.constant_(self.actor[-1].bias, 0.5)
        self.log_std = nn.Parameter(torch.full((1, action_dim), float(np.log(init_std))))

        self.critic = nn.Sequential(
            init_layer(nn.Linear(state_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, self.hidden_dim)), act_cls(),
            init_layer(nn.Linear(self.hidden_dim, 1), std=1.0),
        )

    def actor_parameters(self):
        return list(self.actor.parameters()) + [self.log_std]

    def _distribution(self, state: torch.Tensor) -> Normal:
        mu = self.actor(state)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mu)
        return Normal(mu, std)

    def act(self, state: torch.Tensor):
        dist = self._distribution(state)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action.detach(), log_prob.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        dist = self._distribution(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        return log_prob, state_values, entropy

    @torch.no_grad()
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state)

    def get_mean_action(self, state: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(state), 0.0, 1.0)


def build_actor_critic(dist_name: str, state_dim: int, action_dim: int,
                       hidden_dim: int, activation: str) -> nn.Module:
    if dist_name == "normal":
        return ClippedNormalActorCritic(state_dim, action_dim, hidden_dim, activation)
    elif dist_name == "beta":
        return ActorCritic(state_dim, action_dim, hidden_dim, activation)
    raise ValueError(f"Unsupported distribution: {dist_name!r}")


class RolloutBuffer:
    def __init__(self, max_size: int, state_dim: int = 2, action_dim: int = 1):
        self.max_size = int(max_size)
        self.states = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((self.max_size, action_dim), dtype=np.float32)
        self.logprobs = np.zeros(self.max_size, dtype=np.float32)
        self.rewards = np.zeros(self.max_size, dtype=np.float32)
        self.values = np.zeros(self.max_size, dtype=np.float32)
        self.is_terminals = np.zeros(self.max_size, dtype=np.bool_)
        self.pos = 0

    def add(self, state: np.ndarray, action: np.ndarray, logprob: float,
            reward: float, value: float, is_terminal: bool):
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.logprobs[i] = float(logprob)
        self.rewards[i] = float(reward)
        self.values[i] = float(value)
        self.is_terminals[i] = bool(is_terminal)
        self.pos += 1

    def clear(self):
        self.pos = 0


class PPO:
    def __init__(self, state_dim: int, action_dim: int, lr: float, gamma: float,
                 gae_lambda: float, k_epochs: int, eps_clip: float,
                 hidden_dim: int = HIDDEN_DIM, activation: str = "tanh",
                 dist_name: str = "normal", entropy_coef: float = ENTROPY_COEF,
                 device: torch.device = torch.device("cpu")):
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.eps_clip = float(eps_clip)
        self.k_epochs = int(k_epochs)
        self.dist_name = dist_name
        self.entropy_coef = float(entropy_coef)
        self.device = device

        self.policy = build_actor_critic(dist_name, state_dim, action_dim, hidden_dim, activation).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.policy_old = build_actor_critic(dist_name, state_dim, action_dim, hidden_dim, activation).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.policy_old.eval()
        self.mse_loss = nn.MSELoss()
        self.s_buf = torch.zeros(1, state_dim, dtype=torch.float32, device=device)

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> Tuple[np.ndarray, float, float]:
        self.s_buf[0].copy_(torch.from_numpy(state))
        action, log_prob = self.policy_old.act(self.s_buf)
        value = float(self.policy_old.get_value(self.s_buf).item())
        return action.cpu().numpy().flatten(), float(log_prob.item()), value

    def _compute_gae(self, buffer: RolloutBuffer) -> Tuple[np.ndarray, np.ndarray]:
        n = buffer.pos
        rewards = buffer.rewards[:n]
        values = buffer.values[:n]
        is_terminals = buffer.is_terminals[:n]

        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = 0.0 if is_terminals[t] else (values[t + 1] if t + 1 < n else 0.0)
            delta = rewards[t] + self.gamma * next_val - values[t]
            gae = delta + self.gamma * self.gae_lambda * (0.0 if is_terminals[t] else gae)
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        advantages_np, returns_np = self._compute_gae(buffer)
        n = buffer.pos

        adv_mean = float(advantages_np.mean())
        adv_std = float(advantages_np.std())
        advantages_np = (advantages_np - adv_mean) / (adv_std + 1e-8)

        old_states = torch.from_numpy(buffer.states[:n]).to(self.device)
        old_actions = torch.from_numpy(buffer.actions[:n]).to(self.device)
        old_logprobs = torch.from_numpy(buffer.logprobs[:n]).to(self.device)
        advantages = torch.from_numpy(advantages_np).to(self.device)
        returns = torch.from_numpy(returns_np).to(self.device)

        p_losses, v_losses, entropies, kls, clip_fracs = [], [], [], [], []
        mean_v = float("nan")
        max_v = float("nan")

        for _ in range(self.k_epochs):
            log_probs, state_values, entropy = self.policy.evaluate(old_states, old_actions)
            state_values = state_values.squeeze(-1)

            log_ratio = log_probs - old_logprobs
            ratios = torch.exp(log_ratio)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantages

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = self.mse_loss(state_values, returns)
            entropy_mean = entropy.mean()
            loss = policy_loss + VALUE_LOSS_COEF * value_loss - self.entropy_coef * entropy_mean

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.actor_parameters(), MAX_GRAD_NORM)
            nn.utils.clip_grad_norm_(self.policy.critic.parameters(), MAX_GRAD_NORM)
            self.optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratios - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratios - 1.0).abs() > self.eps_clip).float().mean().item())
                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)
                mean_v = float(state_values.mean().item())
                max_v = float(state_values.max().item())

        self.policy_old.load_state_dict(self.policy.state_dict())
        buffer.clear()

        inv_scale = 1.0 / REWARD_SCALE
        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)) * (inv_scale ** 2),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_frac": float(np.mean(clip_fracs)),
            "mean_v": mean_v * inv_scale,
            "max_v": max_v * inv_scale,
        }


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


def extract_policy_grid(policy: ActorCritic, grid_tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        mu = policy.get_mean_action(grid_tensor).squeeze(-1).cpu().numpy()
    return mu.astype(np.float32)


def evaluate_on_seeds(
    policy: ActorCritic,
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
    """Deterministic mean-action evaluation strictly on synthetic held-out VAL_SEEDS."""
    state_dim = 2 if obs_mode == "current" else 3
    s_buf = torch.zeros(1, state_dim, dtype=torch.float32, device=device)
    rewards = []
    was_training = policy.training
    policy.eval()

    for seed in val_seeds:
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS,
            max_weeks=MAX_WEEKS,
            use_discrete_state=False,
            use_continuous_actions=True,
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
                action = policy.get_mean_action(s_buf).cpu().numpy().flatten()
            next_raw, r, term, trunc, _ = env.step(action)
            done = term or trunc
            ep_reward += float(r)
            state = normalize_state(next_raw, env.total_students)
        rewards.append(ep_reward)

    if was_training:
        policy.train()
    mean_r = float(np.mean(rewards))
    std_r = float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0
    return mean_r, std_r


def compute_normalized_score(val_reward: float, r_const: float, r_ub: float) -> float:
    denom = r_ub - r_const
    if denom <= 1e-6:
        return float("nan")
    return float((val_reward - r_const) / denom)


# ============================================================
# 3. CORE TRAINING LOOP (FULL-EPISODE ROLLOUTS)
# ============================================================

def train_single_run(
    regime: str,
    omega: float,
    alpha: float,
    beta: float,
    run_seed: int,
    lr: float,
    activation: str = "tanh",
    dist_name: str = "normal",
    entropy_coef: Optional[float] = None,
    gamma: float = GAMMA,
    max_episodes: int = MAX_EPISODES,
    episodes_per_update: int = EPISODES_PER_UPDATE,
    early_stop: bool = True,
    require_flip_tol: bool = False,
    val_seeds: Optional[List[int]] = None,
    val_ref: Optional[Dict] = None,
    device_str: str = "cpu",
    val_interval_updates: int = VAL_INTERVAL_UPDATES,
    warmup_checks: int = WARMUP_CHECKS_PPO,
    patience: int = PATIENCE,
    obs_mode: str = "current",
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
    agent_tag_override: Optional[str] = None,
) -> Dict:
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

    # Continuous PPO normalizes against R_ub_continuous
    r_const = float(val_ref["R_const"])
    r_ub = float(val_ref["R_ub_continuous"])
    r_myopic = float(val_ref["R_myopic"])
    is_trivial = (r_ub - r_const) <= 1e-6

    env = ClassroomGymEnv(
        total_students=TOTAL_STUDENTS,
        max_weeks=MAX_WEEKS,
        use_discrete_state=False,
        use_continuous_actions=True,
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
    action_dim = env.action_space.shape[0]

    resolved_ent = entropy_coef if entropy_coef is not None else (ENTROPY_COEF if dist_name == "normal" else 0.001)
    agent = PPO(
        state_dim=state_dim, action_dim=action_dim, lr=lr, gamma=gamma,
        gae_lambda=GAE_LAMBDA, k_epochs=K_EPOCHS, eps_clip=EPS_CLIP,
        hidden_dim=HIDDEN_DIM, activation=activation,
        dist_name=dist_name, entropy_coef=resolved_ent, device=device,
    )
    buffer = RolloutBuffer(
        max_size=episodes_per_update * MAX_WEEKS,
        state_dim=state_dim, action_dim=action_dim,
    )

    flip_grid_tensor = _build_flip_grid_tensor(
        FLIP_GRID_POINTS, device=device, state_dim=state_dim, obs_mode=obs_mode
    )
    prev_policy_grid: Optional[np.ndarray] = None
    visitation_grid = np.zeros((VISITATION_GRID_BINS, VISITATION_GRID_BINS), dtype=np.int64)

    max_steps = int(max_episodes * MAX_WEEKS)
    total_steps = 0
    episodes_completed = 0
    updates_completed = 0
    ep_in_batch = 0

    episode_rewards: List[float] = []
    val_curve: List[Dict] = []

    interval_v_losses, interval_p_losses = [], []
    interval_entropies, interval_kls, interval_clips = [], [], []
    interval_mean_vs, interval_max_vs = [], []

    best_metric = -float("inf")
    best_metric_patience = -float("inf")
    best_val_reward = -float("inf")
    best_norm_score = float("nan")
    best_val_step = 0
    best_state_dict = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}
    no_improve_count = 0
    check_idx = 0
    stopped_early = False

    def _record_visitation(norm_s: np.ndarray):
        bi = int(np.clip(norm_s[0] * VISITATION_GRID_BINS, 0, VISITATION_GRID_BINS - 1))
        br = int(np.clip(norm_s[1] * VISITATION_GRID_BINS, 0, VISITATION_GRID_BINS - 1))
        visitation_grid[bi, br] += 1

    def _run_validation_check(ep_num: int) -> bool:
        nonlocal check_idx, prev_policy_grid, best_metric, best_metric_patience
        nonlocal best_val_reward, best_norm_score, best_val_step, best_state_dict
        nonlocal no_improve_count, stopped_early

        check_idx += 1
        val_mean, val_std = evaluate_on_seeds(
            agent.policy, omega, alpha, beta, val_seeds, device,
            obs_mode=obs_mode, closure_mode=closure_mode,
            carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )
        norm_s = compute_normalized_score(val_mean, r_const, r_ub)

        # For continuous policy, flip_rate logs mean absolute action fraction drift in [0, 1]
        curr_grid = extract_policy_grid(agent.policy, flip_grid_tensor)
        flip_rate = float("nan") if prev_policy_grid is None else float(np.mean(np.abs(curr_grid - prev_policy_grid)))
        prev_policy_grid = curr_grid

        v_loss = float(np.mean(interval_v_losses)) if interval_v_losses else float("nan")
        p_loss = float(np.mean(interval_p_losses)) if interval_p_losses else float("nan")
        ent = float(np.mean(interval_entropies)) if interval_entropies else float("nan")
        kl = float(np.mean(interval_kls)) if interval_kls else float("nan")
        cfrac = float(np.mean(interval_clips)) if interval_clips else float("nan")
        mv = float(np.mean(interval_mean_vs)) if interval_mean_vs else float("nan")
        mxv = float(np.max(interval_max_vs)) if interval_max_vs else float("nan")
        interval_v_losses.clear()
        interval_p_losses.clear()
        interval_entropies.clear()
        interval_kls.clear()
        interval_clips.clear()
        interval_mean_vs.clear()
        interval_max_vs.clear()

        val_curve.append({
            "check_idx": check_idx,
            "step": total_steps,
            "episode": ep_num,
            "epsilon": round(ent, 6) if not math.isnan(ent) else float("nan"),
            "val_reward_mean": round(val_mean, 6),
            "val_reward_std": round(val_std, 6),
            "norm_score": round(norm_s, 6) if not math.isnan(norm_s) else float("nan"),
            "flip_rate": round(flip_rate, 6) if not math.isnan(flip_rate) else float("nan"),
            "mean_td_loss": round(v_loss, 6) if not math.isnan(v_loss) else float("nan"),
            "mean_q": round(mv, 6) if not math.isnan(mv) else float("nan"),
            "max_q": round(mxv, 6) if not math.isnan(mxv) else float("nan"),
            "policy_loss": round(p_loss, 6) if not math.isnan(p_loss) else float("nan"),
            "entropy": round(ent, 6) if not math.isnan(ent) else float("nan"),
            "approx_kl": round(kl, 6) if not math.isnan(kl) else float("nan"),
            "clip_frac": round(cfrac, 6) if not math.isnan(cfrac) else float("nan"),
        })

        metric = val_mean if is_trivial else norm_s
        min_delta = 1e-3 if is_trivial else MIN_DELTA_NORM

        if metric > best_metric:
            best_metric = metric
            best_val_reward = val_mean
            best_norm_score = norm_s
            best_val_step = total_steps
            best_state_dict = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}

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

        while not done:
            _record_visitation(state)
            action, logprob, value = agent.select_action(state)
            next_raw, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            buffer.add(state, action, logprob, reward * REWARD_SCALE, value, done)

            state = normalize_state(next_raw, env.total_students)
            ep_reward += float(reward)
            total_steps += 1

        episode_rewards.append(ep_reward)
        episodes_completed = ep
        ep_in_batch += 1

        if ep_in_batch >= episodes_per_update:
            stats = agent.update(buffer)
            updates_completed += 1
            ep_in_batch = 0

            interval_v_losses.append(stats["value_loss"])
            interval_p_losses.append(stats["policy_loss"])
            interval_entropies.append(stats["entropy"])
            interval_kls.append(stats["approx_kl"])
            interval_clips.append(stats["clip_frac"])
            interval_mean_vs.append(stats["mean_v"])
            interval_max_vs.append(stats["max_v"])

            if updates_completed % val_interval_updates == 0:
                if _run_validation_check(ep):
                    break

        if stopped_early or total_steps >= max_steps:
            break

    if not stopped_early and buffer.pos > 0:
        stats = agent.update(buffer)
        updates_completed += 1
        interval_v_losses.append(stats["value_loss"])
        interval_p_losses.append(stats["policy_loss"])
        interval_entropies.append(stats["entropy"])
        interval_kls.append(stats["approx_kl"])
        interval_clips.append(stats["clip_frac"])
        interval_mean_vs.append(stats["mean_v"])
        interval_max_vs.append(stats["max_v"])
        _run_validation_check(episodes_completed)

    if not val_curve:
        _run_validation_check(episodes_completed)

    agent.policy.load_state_dict(best_state_dict)
    agent.policy.eval()

    last3 = val_curve[-3:] if len(val_curve) >= 3 else val_curve
    last3_val_reward = float(np.mean([row["val_reward_mean"] for row in last3]))
    last3_norm_score = compute_normalized_score(last3_val_reward, r_const, r_ub)
    valid_flips = [row["flip_rate"] for row in last3 if not math.isnan(row["flip_rate"])]
    last3_flip_rate = float(np.mean(valid_flips)) if valid_flips else float("nan")

    wall_time = time.time() - t0
    if agent_tag_override:
        agent_tag = agent_tag_override
    else:
        base_tag = "ppo_continuous" if dist_name == "normal" else "ppo_continuous_beta"
        agent_tag = base_tag if activation.lower() == "tanh" else f"{base_tag}_{activation.lower()}"
    agent_type = "ppo_continuous_clipped_normal" if dist_name == "normal" else "ppo_continuous_beta"
    meta = {
        "agent_tag": agent_tag,
        "agent_type": agent_type,
        "state_dim": int(state_dim),
        "obs_mode": str(obs_mode),
        "closure_mode": str(closure_mode),
        "carryover_rate": float(carryover_rate),
        "exposure_mode": str(exposure_mode),
        "dist": dist_name,
        "entropy_coef": float(resolved_ent),
        "regime": regime,
        "alpha": float(alpha),
        "beta": float(beta),
        "omega": float(omega),
        "train_seed": int(run_seed),
        "lr": float(lr),
        "gamma": float(gamma),
        "gae_lambda": float(GAE_LAMBDA),
        "k_epochs": int(K_EPOCHS),
        "eps_clip": float(EPS_CLIP),
        "reward_scale": float(REWARD_SCALE),
        "episodes_per_update": int(episodes_per_update),
        "rollout_steps": int(episodes_per_update * MAX_WEEKS),
        "hidden_dim": int(HIDDEN_DIM),
        "activation": activation.lower(),
        "param_count": int(sum(p.numel() for p in agent.policy.parameters())),
        "max_episodes": int(max_episodes),
        "max_steps": int(max_steps),
        "early_stop_enabled": bool(early_stop),
        "require_flip_tol": bool(require_flip_tol),
        "episodes_completed": int(episodes_completed),
        "updates_completed": int(updates_completed),
        "stop_step": int(total_steps),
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
            "R_ub_discrete": float(val_ref["R_ub_discrete"]),
            "R_ub_continuous": r_ub,
            "near_trivial_continuous": bool(is_trivial),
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
# 4. ARTIFACT SAVING & OPTION 1 TUNING
# ============================================================

def save_val_curve_csv(path: str, val_curve: List[Dict]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = [
        "check_idx", "step", "episode", "epsilon",
        "val_reward_mean", "val_reward_std", "norm_score",
        "flip_rate", "mean_td_loss", "mean_q", "max_q",
        "policy_loss", "entropy", "approx_kl", "clip_frac",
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
        dist_name=task["dist"],
        entropy_coef=task.get("entropy_coef"),
        gamma=task["gamma"],
        max_episodes=task["max_episodes"],
        early_stop=False,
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
        "R_ub_continuous": meta["val_ref"]["R_ub_continuous"],
        "near_trivial_continuous": meta["val_ref"]["near_trivial_continuous"],
        "beats_const": bool(meta["last3_val_reward"] > meta["val_ref"]["R_const"]),
        "wall_time_sec": meta["wall_time_sec"],
        "curve_path": task["curve_path"],
    }


def summarize_and_select_option1(trials: List[Dict], lr_candidates: List[float],
                                 panel: List[Tuple[str, float]]) -> Dict:
    lr_summaries = []
    grouped: Dict[Tuple[float, str, float], List[Dict]] = {}
    for t in trials:
        grouped.setdefault((float(t["lr"]), t["regime"], float(t["omega"])), []).append(t)

    trivial_cells = []
    for reg, om in panel:
        sample = [t for t in trials if t["regime"] == reg and abs(float(t["omega"]) - om) < 1e-9]
        if sample and sample[0].get("near_trivial_continuous", False):
            trivial_cells.append((reg, om))

    for lr in sorted(set(float(x) for x in lr_candidates)):
        lr_trials_nt = []
        cell_means, cell_raw_means, below_const_cells = {}, {}, []
        for reg, om in panel:
            cell_t = grouped.get((lr, reg, om), [])
            if not cell_t:
                continue
            raw_m = float(np.mean([x["last3_val_reward"] for x in cell_t]))
            cell_raw_means[f"{reg}:{om}"] = raw_m
            if raw_m < float(cell_t[0]["R_const"]) - 1e-9:
                below_const_cells.append(f"{reg}:{om}")
            if not cell_t[0].get("near_trivial_continuous", False):
                scores = [float(x["last3_norm_score"]) for x in cell_t if x["last3_norm_score"] is not None]
                if scores:
                    cell_means[f"{reg}:{om}"] = float(np.mean(scores))
                    lr_trials_nt.extend(cell_t)

        all_scores = [float(x["last3_norm_score"]) for x in lr_trials_nt if x["last3_norm_score"] is not None]
        all_flips = [float(x["last3_flip_rate"]) for x in lr_trials_nt if x["last3_flip_rate"] is not None]
        beats_frac = float(np.mean([1.0 if x["beats_const"] else 0.0 for x in lr_trials_nt])) if lr_trials_nt else 0.0

        lr_summaries.append({
            "lr": lr,
            "n_runs_included": len(all_scores),
            "mean_norm_score": float(np.mean(all_scores)) if all_scores else float("nan"),
            "median_norm_score": float(np.median(all_scores)) if all_scores else float("nan"),
            "worst_cell_mean": float(min(cell_means.values())) if cell_means else float("nan"),
            "worst_cell": min(cell_means, key=cell_means.get) if cell_means else None,
            "frac_beating_const": beats_frac,
            "mean_last3_flip_rate": float(np.mean(all_flips)) if all_flips else float("nan"),
            "below_const_cells": below_const_cells,
            "cell_norm_means": cell_means,
            "cell_raw_means": cell_raw_means,
        })

    valid = [s for s in lr_summaries if not math.isnan(s["mean_norm_score"])]
    top_mean = max(s["mean_norm_score"] for s in valid)
    near_winners = [s for s in valid if s["mean_norm_score"] >= top_mean - NEAR_TIE_TOL]
    selected = min(near_winners, key=lambda s: s["lr"])

    sorted_lrs = sorted(s["lr"] for s in valid)
    boundary_flag = None
    if selected["lr"] == sorted_lrs[0]:
        boundary_flag = f"LOWER_EDGE ({sorted_lrs[0]:g} — consider expanding lower once)"
    elif selected["lr"] == sorted_lrs[-1]:
        boundary_flag = f"UPPER_EDGE ({sorted_lrs[-1]:g} — consider expanding higher once)"

    cell_diagnostics = []
    for reg, om in panel:
        ckey = f"{reg}:{om}"
        if (reg, om) in trivial_cells:
            best_s = max(valid, key=lambda s: s["cell_raw_means"].get(ckey, -float("inf")))
            cell_diagnostics.append({
                "regime": reg, "omega": om, "near_trivial": True,
                "best_lr": best_s["lr"],
                "best_cell_raw": best_s["cell_raw_means"].get(ckey),
                "shared_lr_raw": selected["cell_raw_means"].get(ckey),
                "norm_gap_to_cell_best": 0.0,
            })
        else:
            best_s = max(valid, key=lambda s: s["cell_norm_means"].get(ckey, -float("inf")))
            bv = best_s["cell_norm_means"][ckey]
            sv = selected["cell_norm_means"][ckey]
            cell_diagnostics.append({
                "regime": reg, "omega": om, "near_trivial": False,
                "best_lr": best_s["lr"],
                "best_cell_norm": round(bv, 4),
                "shared_lr_norm": round(sv, 4),
                "norm_gap_to_cell_best": round(bv - sv, 4),
            })

    max_gap = max(d["norm_gap_to_cell_best"] for d in cell_diagnostics)
    return {
        "selected_lr": selected["lr"],
        "top_mean_norm_score": top_mean,
        "selected_summary": selected,
        "near_winners": [s["lr"] for s in near_winners],
        "boundary_flag": boundary_flag,
        "excluded_trivial_cells": [f"{r}:{w}" for r, w in trivial_cells],
        "max_cell_gap_to_best_lr": round(float(max_gap), 4),
        "option1_holds_within_0.03": bool(max_gap <= 0.03),
        "lr_summaries": lr_summaries,
        "cell_diagnostics": cell_diagnostics,
    }


def _auto_plot_tuning(results_dir: str, agent_tag: str):
    try:
        from reporting.plot_pilot import plot_tuning_overview
        plot_tuning_overview(results_dir, agent_tag)
    except Exception as e:
        print(f"Warning: auto-plotting tuning overview failed: {e}")


def _auto_plot_training(results_dir: str, regime: str, agent_tag: str,
                        omegas: List[float], alpha: float, beta: float):
    try:
        from reporting.plot_pilot import generate_training_plots
        generate_training_plots(
            results_dir=results_dir, regime=regime, agent_tags=[agent_tag],
            omegas=omegas, alpha=alpha, beta=beta,
        )
    except Exception as e:
        print(f"Warning: auto-plotting training diagnostics failed: {e}")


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

    print(f"\n=== Option 1 Tuning: {agent_tag} (activation={args.activation}, gamma={args.gamma}) ===")
    print(f"Panel: {len(panel)} cells x {len(tune_seeds)} seeds = {len(panel) * len(tune_seeds)} runs/LR (seeds={tune_seeds})")
    print(f"Rollout: {EPISODES_PER_UPDATE} eps ({ROLLOUT_STEPS} steps) x {args.max_episodes // EPISODES_PER_UPDATE} updates")
    print(f"Candidate LRs: {lr_candidates} (normalized against R_ub_continuous)")

    val_refs = {}
    for reg, om in panel:
        a, b = get_regime_params(reg)
        val_refs[(reg, om)] = compute_validation_references(
            regime=reg, omega=om, val_seeds=val_seeds, gamma=args.gamma,
            alpha=a, beta=b, cache_path=VAL_REFS_FILE,
            closure_mode=args.closure_mode, carryover_rate=args.carryover_rate,
            exposure_mode=args.exposure_mode,
        )

    results_json = os.path.join(tune_dir, "tuning_results.json")
    existing_trials: Dict[Tuple[float, str, float, int], Dict] = {}
    if os.path.exists(results_json) and not args.force_tune:
        with open(results_json, "r") as f:
            prev = json.load(f)
        for t in prev.get("trials", []):
            existing_trials[(float(t["lr"]), t["regime"], float(t["omega"]), int(t["seed"]))] = t
        print(f"Loaded {len(existing_trials)} existing tuning trials from {results_json}.")

    tasks = []
    for lr in lr_candidates:
        for reg, om in panel:
            a, b = get_regime_params(reg)
            for seed in tune_seeds:
                key = (float(lr), reg, float(om), int(seed))
                if key in existing_trials:
                    continue
                curve_path = os.path.join(curves_dir, f"{reg}_omega_{om}_lr_{lr}_seed_{seed}_val_curve.csv")
                tasks.append({
                    "lr": lr, "regime": reg, "omega": om, "alpha": a, "beta": b,
                    "seed": seed, "activation": args.activation, "dist": args.dist,
                    "entropy_coef": args.entropy_coef,
                    "gamma": args.gamma,
                    "max_episodes": args.max_episodes, "val_seeds": val_seeds,
                    "val_ref": val_refs[(reg, om)], "device": args.device,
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
                    existing_trials[(float(res["lr"]), res["regime"], float(res["omega"]), int(res["seed"]))] = res
                    ns = f"{res['last3_norm_score']:.3f}" if res["last3_norm_score"] is not None else "TRIV"
                    print(
                        f"  [{idx:3d}/{len(tasks)}] lr={res['lr']:<6g} {res['regime']:<17} "
                        f"w={res['omega']:.1f} seed={res['seed']} | "
                        f"val_last3={res['last3_val_reward']:7.2f} norm={ns} ({res['wall_time_sec']:.1f}s)"
                    )
        else:
            for idx, task in enumerate(tasks, start=1):
                res = _tune_worker(task)
                existing_trials[(float(res["lr"]), res["regime"], float(res["omega"]), int(res["seed"]))] = res
                ns = f"{res['last3_norm_score']:.3f}" if res["last3_norm_score"] is not None else "TRIV"
                print(
                    f"  [{idx:3d}/{len(tasks)}] lr={res['lr']:<6g} {res['regime']:<17} "
                    f"w={res['omega']:.1f} seed={res['seed']} | "
                    f"val_last3={res['last3_val_reward']:7.2f} norm={ns} ({res['wall_time_sec']:.1f}s)"
                )

    all_trials = list(existing_trials.values())
    all_lrs = sorted(set(float(t["lr"]) for t in all_trials))
    summary = summarize_and_select_option1(all_trials, all_lrs, panel)

    with open(results_json, "w") as f:
        json.dump({
            "agent_tag": agent_tag,
            "agent_type": "ppo_continuous_clipped_normal" if args.dist == "normal" else "ppo_continuous_beta",
            "dist": args.dist,
            "activation": args.activation,
            "gamma": float(args.gamma),
            "episodes_per_update": EPISODES_PER_UPDATE,
            "max_episodes": int(args.max_episodes),
            "tune_seeds": list(tune_seeds),
            "val_seeds_range": [int(val_seeds[0]), int(val_seeds[-1]), len(val_seeds)],
            "lr_candidates_evaluated": all_lrs,
            "summary": summary,
            "trials": all_trials,
        }, f, indent=2)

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

    print("\n" + "=" * 92)
    print(f"OPTION 1 TUNING SUMMARY — {agent_tag} (elapsed {time.time() - t_start:.1f}s)")
    print("=" * 92)
    print(f"{'LR':<9} {'MeanNorm':>9} {'MedNorm':>9} {'WorstCell':>10} {'BeatConst':>10} {'DriftLast3':>10} {'BelowConst'}")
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
        _auto_plot_tuning(args.results_dir, agent_tag)

    return summary["selected_lr"]


# ============================================================
# 5. TRAINING & SMOKE STAGES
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
        return float(json.load(f)["lr"])


def _load_per_omega_lrs(
    results_dir: str,
    agent_tag: str,
    regime: str,
    omegas: List[float],
    tuning_dir: Optional[str] = None,
    tie_tol: float = NEAR_TIE_TOL,
) -> Dict[float, float]:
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
    return list(OMEGA_VALUES) if regime == "baseline" else list(EXTRA_REGIME_OMEGAS)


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
        dist_name=task["dist"],
        entropy_coef=task.get("entropy_coef"),
        gamma=task["gamma"],
        max_episodes=task["max_episodes"],
        early_stop=task["early_stop"],
        require_flip_tol=task["require_flip_tol"],
        val_seeds=task["val_seeds"],
        val_ref=task["val_ref"],
        device_str=task["device"],
        val_interval_updates=task["val_interval_updates"],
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
        seeds = [101 * (i + 1) for i in range(num_runs)]
        assert set(seeds).isdisjoint(TUNE_SEEDS)
        assert set(seeds).isdisjoint(VAL_SEEDS)
        assert set(seeds).isdisjoint(range(10000, 10050))

    early_stop = args.early_stop if args.early_stop is not None else True
    total_updates_est = max(1, args.max_episodes // EPISODES_PER_UPDATE)
    val_interval_updates = 1 if (smoke and total_updates_est < VAL_INTERVAL_UPDATES * 2) else VAL_INTERVAL_UPDATES
    warmup_checks = 2 if (smoke and args.max_episodes < 1000) else WARMUP_CHECKS_PPO

    val_seeds = list(VAL_SEEDS)
    val_refs = {
        om: compute_validation_references(
            regime=regime, omega=om, val_seeds=val_seeds, gamma=args.gamma,
            alpha=alpha, beta=beta, cache_path=VAL_REFS_FILE,
            closure_mode=args.closure_mode, carryover_rate=args.carryover_rate,
            exposure_mode=args.exposure_mode,
        )
        for om in omegas
    }
    resolved_ent = float(
        args.entropy_coef if args.entropy_coef is not None
        else (ENTROPY_COEF if args.dist == "normal" else 0.001)
    )

    stage_label = "SMOKE TEST" if smoke else "FINAL TRAINING"
    out_regime = "smoke" if smoke else regime
    base_dir = os.path.join(args.results_dir, out_regime, agent_tag)
    lr_desc = (
        f"{next(iter(lr_by_omega.values())):g}"
        if len(set(lr_by_omega.values())) == 1
        else {om: lr_by_omega[om] for om in omegas}
    )
    print(f"\n=== {stage_label}: {agent_tag} | regime={regime} (alpha={alpha}, beta={beta}) ===")
    print(f"Omegas={omegas} | lr_mode={args.lr_mode} | lr={lr_desc} | gamma={args.gamma} | activation={args.activation} | "
          f"runs={num_runs} (seeds={seeds}) | max_ep={args.max_episodes} | early_stop={early_stop}")

    expected_agent_type = "ppo_continuous_clipped_normal" if args.dist == "normal" else "ppo_continuous_beta"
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
                        and existing_meta.get("agent_type") == expected_agent_type
                        and str(existing_meta.get("obs_mode", "current")) == str(args.obs_mode)
                        and str(existing_meta.get("closure_mode", "reset")) == str(args.closure_mode)
                        and str(existing_meta.get("exposure_mode", "quadratic")) == str(args.exposure_mode)
                        and abs(float(existing_meta.get("entropy_coef", resolved_ent)) - resolved_ent) < 1e-12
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
                "regime": regime, "omega": om, "alpha": alpha, "beta": beta,
                "run_idx": run_idx, "train_seed": seed, "lr": lr_om,
                "activation": args.activation, "dist": args.dist,
                "entropy_coef": args.entropy_coef, "gamma": args.gamma,
                "max_episodes": args.max_episodes, "early_stop": early_stop,
                "require_flip_tol": args.require_flip_tol, "val_seeds": val_seeds,
                "val_ref": val_refs[om], "device": args.device,
                "val_interval_updates": val_interval_updates, "warmup_checks": warmup_checks,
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
                    f"stop={m['stop_step']} upd={m['updates_completed']} hit_cap={m['hit_cap']} ({m['wall_time_sec']:.1f}s)"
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
                f"stop={m['stop_step']} upd={m['updates_completed']} hit_cap={m['hit_cap']} ({m['wall_time_sec']:.1f}s)"
            )

    hit_cap_rate = 100.0 * float(np.mean([1.0 if r["meta"]["hit_cap"] else 0.0 for r in completed]))
    print(f"\nCompleted {len(completed)} run(s) in {time.time() - t0:.1f}s | hit_cap={hit_cap_rate:.1f}% | out={base_dir}")

    if smoke:
        m0 = completed[0]["meta"]
        est_4k = m0["wall_time_sec"] * (MAX_EPISODES / max(1, m0["episodes_completed"]))
        print("\n--- Smoke Diagnostics ---")
        print(f"  param_count           : {m0['param_count']}")
        print(f"  updates_completed     : {m0['updates_completed']}")
        print(f"  est. 4,000-ep runtime : ~{est_4k:.1f}s per run (single core)")

    if not args.no_plots:
        _auto_plot_training(args.results_dir, out_regime, agent_tag, omegas, alpha, beta)


# ============================================================
# 6. CLI ENTRY POINT
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refactored PPO Continuous trainer (ClippedNormal default; optional Beta).")
    parser.add_argument("--stage", choices=["smoke", "tune", "train", "all"], default="all")
    parser.add_argument("--dist", choices=["normal", "beta"], default="normal",
                        help="Action distribution: 'normal' (ClippedNormal, default) or 'beta' (legacy Beta).")
    parser.add_argument("--activation", choices=["tanh", "relu"], default="tanh")
    parser.add_argument("--regime", choices=list(REGIMES.keys()), default="baseline")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--omega", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-mode", choices=["shared", "per-omega"], default="shared",
                        help="Select Option 1 shared LR ('shared') or per-(regime, omega) LR ('per-omega').")
    parser.add_argument("--tuning-dir", type=str, default=None,
                        help="Optional tuning root directory (defaults to {results_dir}/tuning, fallback results/tuning).")
    parser.add_argument("--lrs", type=str, default=None,
                        help="Comma-separated candidate LRs for --stage tune (default: 0.0003,0.001,0.003,0.01).")
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--num-tune-seeds", type=int, default=len(TUNE_SEEDS),
                        help="Number of independent tuning seeds per (cell, LR) during --stage tune.")
    parser.add_argument("--num-runs", type=int, default=len(TRAIN_SEEDS))
    parser.add_argument("--max-episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--require-flip-tol", action="store_true", default=False)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force-tune", action="store_true", default=False)
    parser.add_argument("--force-train", action="store_true", default=False,
                        help="Re-run all training seeds instead of skipping existing matching checkpoints.")
    parser.add_argument("--no-plots", action="store_true", default=False,
                        help="Skip automatic diagnostic plotting after tune/train.")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--entropy-coef", type=float, default=None,
                        help="Optional entropy coefficient override (default: 0.002 for normal).")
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
        base_tag = "ppo_continuous" if args.dist == "normal" else "ppo_continuous_beta"
        agent_tag = base_tag if args.activation == "tanh" else f"{base_tag}_{args.activation}"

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
