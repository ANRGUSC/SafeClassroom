#!/usr/bin/env python3
"""
analyze_policies.py — RQ2 Beyond-Reward Policy Structure, Margin, Visitation,
and Penultimate Representation Similarity Diagnostics across all K = 10 checkpoints.

Active learned agents: ddqn_replay, ppo_discrete, ppo_continuous (ClippedNormal).
Reference policies:    Myopic, UB (Disc), UB (Cont) under config.GAMMA = 1.0.

Grid indexing convention used everywhere in this script and saved in policy_grids.npz:
    - Axis 0 (rows): infected count I_t in linspace(0, TOTAL_STUDENTS, grid_size)
    - Axis 1 (cols): community risk c_t in linspace(0.0, 1.0, grid_size)
  When plotting with x = I_t and y = c_t, transpose the 2D array (grid.T) with
  origin="lower" and extent=[0, TOTAL_STUDENTS, 0, 1].

Reference DP slice convention (explicitly saved in meta_json):
    - Horizon T = MAX_WEEKS (15), discount config.GAMMA = 1.0.
    - Evaluated at horizon step t = 0 under a stationary constant-risk assumption
      (r_t = c for all t = 0..T-1) at each column c in c_vals. This preserves exact
      (I, c) transition dynamics without tying the 2D policy slice to a single
      arbitrary sinusoidal future wave, and cleanly exposes the multi-step
      reset-dividend boundary in indoor_amplifying.

Outputs per regime under results/{regime}/policy_analysis/:
    - policy_grids.npz             (per-checkpoint action/Q/prob/margin/clip/penult + refs)
    - policy_margins_summary.csv   (disagreement, UB/Myopic similarity, boundary slope,
                                    monotonicity, visitation-stratified suboptimality)
    - rep_similarity.csv           (penultimate cosine similarity by action & V* band)

Usage:
    python3 analyze_policies.py --regime all
    python3 analyze_policies.py --regime baseline
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import ndtr
from scipy.stats import spearmanr

from campus_gym.envs.campus_gym_env import ClassroomGymEnv, estimate_infected_students
from policies.optimal_dp_policy import argmax_smallest_tie
from config import (
    EVAL_SEEDS_SINUSOIDAL,
    EXTRA_REGIME_OMEGAS,
    GAMMA,
    MAX_WEEKS,
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    REGIMES,
    RESULTS_DIR,
    TOTAL_STUDENTS,
    get_regime_params,
)

ACTIVE_AGENTS = ["ddqn_replay", "ppo_discrete", "ppo_continuous"]
REGIME_ORDER = ["baseline", "indoor_amplifying", "severe", "low_community"]


# ============================================================
# 1. NETWORK DEFINITIONS (exact match to saved checkpoints)
# ============================================================

class QNetwork(nn.Module):
    def __init__(self, input_dim=2, output_dim=3, hidden_dim=64, activation="relu"):
        super().__init__()
        act_cls = nn.ReLU if str(activation).lower() == "relu" else nn.Tanh
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward_with_penult(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fc[:4](x)
        q = self.fc[4](h)
        return q, h


class ActorCriticDiscrete(nn.Module):
    def __init__(self, state_dim=2, action_dim=3, hidden_dim=64, activation="tanh"):
        super().__init__()
        act_cls = nn.Tanh if str(activation).lower() == "tanh" else nn.ReLU
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, action_dim), nn.Softmax(dim=-1),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_with_penult(self, x: torch.Tensor):
        h_actor = self.actor[:4](x)
        probs = self.actor[4:](h_actor)
        h_critic = self.critic[:4](x)
        val = self.critic[4](h_critic).squeeze(-1)
        return probs, val, h_actor, h_critic


class ActorCriticContinuousClippedNormal(nn.Module):
    def __init__(self, state_dim=2, action_dim=1, hidden_dim=64, activation="tanh", init_std=0.35):
        super().__init__()
        act_cls = nn.Tanh if str(activation).lower() == "tanh" else nn.ReLU
        self.log_std = nn.Parameter(torch.full((1, action_dim), float(np.log(init_std))))
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, hidden_dim), act_cls(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_with_penult(self, x: torch.Tensor):
        h_actor = self.actor[:4](x)
        mu = self.actor[4](h_actor).squeeze(-1)
        std = float(torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).item())
        h_critic = self.critic[:4](x)
        val = self.critic[4](h_critic).squeeze(-1)
        return mu, std, val, h_actor, h_critic


# ============================================================
# 2. REFERENCE MYOPIC & CONSTANT-RISK DP SOLVER ON (I, c) GRID
# ============================================================

def solve_constant_risk_dp_grid(
    I_vals: np.ndarray,
    c_vals: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = GAMMA,
    horizon: int = MAX_WEEKS,
    use_continuous: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Exact backward induction over horizon T = horizon under constant risk c_t = c
    for every column c in c_vals, using the exact ClassroomGymEnv transition law:
        I_{t+1} = clip(round(alpha * I_t * u + beta * c * u^2), 0, min(round(u), N))
        R(I, c, u) = omega * u - (1 - omega) * I_{t+1}

    Computes V_t on the exact integer infection lattice {0, ..., N} for t = T-1..1
    (zero interpolation error since I_{t+1} is always integer), and evaluates Q_0(I, c, u)
    at every (I_vals[i], c_vals[j]) point on the requested dense grid.

    Returns dict with:
        action_cap: (nI, nC) float32 optimal capacity at t = 0
        V0:         (nI, nC) float32 optimal value at t = 0
        V1_int:     (N+1, nC) float64 value table at t = 1 (for exact Q_0(I, c, u) gap)
    """
    N = int(TOTAL_STUDENTS)
    if use_continuous:
        cs = np.arange(N + 1, dtype=np.float64)
    else:
        cs = np.asarray(
            sorted(set(int(x) for x in np.round(np.linspace(0, N, NUM_ACTION_LEVELS)).astype(int))),
            dtype=np.float64,
        )

    I_int = np.arange(N + 1, dtype=np.float64)  # (N+1,)
    nC = len(c_vals)
    cap_upper = np.minimum(np.round(cs).astype(np.int64), N)  # (nU,)

    # Precompute 1-step transitions on integer lattice: (N+1, nC, nU)
    I_3d = I_int[:, None, None]
    C_3d = c_vals[None, :, None]
    U_3d = cs[None, None, :]
    ni_int = np.clip(
        np.round(alpha * I_3d * U_3d + beta * C_3d * (U_3d ** 2)).astype(np.int64),
        0,
        cap_upper[None, None, :],
    )
    rew_int = omega * U_3d - (1.0 - omega) * ni_int

    V_next = np.zeros((N + 1, nC), dtype=np.float64)
    V1_int = np.zeros((N + 1, nC), dtype=np.float64)
    c_idx_grid = np.broadcast_to(np.arange(nC)[None, :, None], ni_int.shape)

    for t in range(horizon - 1, 0, -1):
        fut = V_next[ni_int, c_idx_grid] if t < horizon - 1 else 0.0
        Q_t = rew_int + gamma * fut
        V_next = np.max(Q_t, axis=2)
        if t == 1:
            V1_int = V_next.copy()

    # Evaluate exact t = 0 optimal action and value on requested I_vals x c_vals
    I_g = I_vals[:, None, None]
    ni_0 = np.clip(
        np.round(alpha * I_g * U_3d + beta * C_3d * (U_3d ** 2)).astype(np.int64),
        0,
        cap_upper[None, None, :],
    )
    rew_0 = omega * U_3d - (1.0 - omega) * ni_0
    c_idx_0 = np.broadcast_to(np.arange(nC)[None, :, None], ni_0.shape)
    fut_0 = V1_int[ni_0, c_idx_0] if horizon > 1 else 0.0
    Q_0 = rew_0 + gamma * fut_0

    best_u_idx = argmax_smallest_tie(Q_0, axis=2)
    action_cap = cs[best_u_idx].astype(np.float32)
    V0 = np.take_along_axis(Q_0, best_u_idx[:, :, None], axis=2)[:, :, 0].astype(np.float32)

    return {
        "action_cap": action_cap,
        "V0": V0,
        "V1_int": V1_int,
    }


def evaluate_dp_q0_for_policy(
    policy_cap: np.ndarray,
    I_vals: np.ndarray,
    c_vals: np.ndarray,
    V1_int: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = GAMMA,
) -> np.ndarray:
    """Compute Q_0^*(I, c, u_policy) on the (nI, nC) grid using the solved V1_int table."""
    N = int(TOTAL_STUDENTS)
    u_int = np.clip(np.round(policy_cap), 0, N).astype(np.float64)
    I_2d = I_vals[:, None]
    C_2d = c_vals[None, :]
    ni = np.clip(
        np.round(alpha * I_2d * u_int + beta * C_2d * (u_int ** 2)).astype(np.int64),
        0,
        np.minimum(u_int.astype(np.int64), N),
    )
    rew = omega * u_int - (1.0 - omega) * ni
    c_idx = np.broadcast_to(np.arange(len(c_vals))[None, :], ni.shape)
    return (rew + gamma * V1_int[ni, c_idx]).astype(np.float32)


def solve_myopic_grid(
    I_vals: np.ndarray,
    c_vals: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Greedy 1-step discrete Myopic capacity grid (nI, nC) aligned with ClassroomGymEnv."""
    N = int(TOTAL_STUDENTS)
    cs = np.asarray(
        sorted(set(int(x) for x in np.round(np.linspace(0, N, NUM_ACTION_LEVELS)).astype(int))),
        dtype=np.float64,
    )
    cap_upper = np.minimum(np.round(cs).astype(np.int64), N)
    I_3d = I_vals[:, None, None]
    C_3d = c_vals[None, :, None]
    U_3d = cs[None, None, :]
    ni = np.clip(
        np.round(alpha * I_3d * U_3d + beta * C_3d * (U_3d ** 2)).astype(np.int64),
        0,
        cap_upper[None, None, :],
    )
    rew = omega * U_3d - (1.0 - omega) * ni
    return cs[argmax_smallest_tie(rew, axis=2)].astype(np.float32)


# ============================================================
# 3. DIAGNOSTIC METRICS HELPERS
# ============================================================

def compute_grid_monotonicity(cap_grid: np.ndarray, I_vals: np.ndarray, c_vals: np.ndarray) -> Dict[str, float]:
    """
    Compute conditional Spearman monotonicity holding the other coordinate fixed,
    explicit constant-slice fractions (so Table 6 distinguishes constant slices
    from non-monotone zero-correlation slices), and the fraction of local adjacent
    grid transitions that violate non-increasing capacity.
    """
    nI, nC = cap_grid.shape
    rhos_I = []
    n_const_I = 0
    for j in range(nC):
        col = cap_grid[:, j]
        if np.std(col) > 1e-9:
            r, _ = spearmanr(I_vals, col)
            if not np.isnan(r):
                rhos_I.append(float(r))
        else:
            n_const_I += 1

    rhos_c = []
    n_const_c = 0
    for i in range(nI):
        row = cap_grid[i, :]
        if np.std(row) > 1e-9:
            r, _ = spearmanr(c_vals, row)
            if not np.isnan(r):
                rhos_c.append(float(r))
        else:
            n_const_c += 1

    tol = 1e-3
    inc_I = float(np.mean(np.diff(cap_grid, axis=0) > tol))
    inc_c = float(np.mean(np.diff(cap_grid, axis=1) > tol))

    frac_const_I = float(n_const_I) / float(nC) if nC > 0 else float("nan")
    frac_const_c = float(n_const_c) / float(nI) if nI > 0 else float("nan")
    rho_I_mean = float(np.mean(rhos_I)) if rhos_I else 0.0
    rho_c_mean = float(np.mean(rhos_c)) if rhos_c else 0.0
    rho_I_nonconst = float(np.mean(rhos_I)) if rhos_I else float("nan")
    rho_c_nonconst = float(np.mean(rhos_c)) if rhos_c else float("nan")

    return {
        "rho_u_vs_I_fixed_c": round(rho_I_mean, 4),
        "rho_u_vs_c_fixed_I": round(rho_c_mean, 4),
        "rho_u_vs_I_nonconst_only": round(rho_I_nonconst, 4) if not np.isnan(rho_I_nonconst) else float("nan"),
        "rho_u_vs_c_nonconst_only": round(rho_c_nonconst, 4) if not np.isnan(rho_c_nonconst) else float("nan"),
        "frac_constant_I_slices": round(frac_const_I, 4),
        "frac_constant_c_slices": round(frac_const_c, 4),
        "non_monotone_I_frac": round(inc_I, 4),
        "non_monotone_c_frac": round(inc_c, 4),
        "non_monotone_local_frac": round(0.5 * (inc_I + inc_c), 4),
    }


def _local_risk_response(cap_grid: np.ndarray) -> np.ndarray:
    """
    Signed local risk-response finite difference along axis 1 (risk c):
    central difference on interior columns, one-sided at boundaries.
    """
    dc = np.zeros_like(cap_grid, dtype=np.float64)
    dc[:, 1:-1] = 0.5 * (cap_grid[:, 2:] - cap_grid[:, :-2])
    dc[:, 0] = cap_grid[:, 1] - cap_grid[:, 0]
    dc[:, -1] = cap_grid[:, -1] - cap_grid[:, -2]
    return dc


def compute_eval_visited_state_audit(
    regime: str,
    omega: float,
    tag: str,
    ckpts: List[Dict],
    consensus_cap: np.ndarray,
    ub_cap: np.ndarray,
    I_vals: np.ndarray,
    c_vals: np.ndarray,
    alpha: float,
    beta: float,
    cap_options: np.ndarray,
) -> Dict[str, float]:
    """
    Roll out all K checkpoints on the 50 EVAL_SEEDS_SINUSOIDAL waves to collect
    the empirical state distribution visited during actual evaluation, then
    measure agreement and risk-response sign reversals vs. UB strictly on
    visited evaluation states (Experiment A5).
    """
    nI, nC = consensus_cap.shape
    is_cont = (tag == "ppo_continuous")
    tol_match = 5.0 if is_cont else 1e-3
    tol_dc = 0.5 if is_cont else 1e-3

    dc_pol = _local_risk_response(consensus_cap)
    dc_ub = _local_risk_response(ub_cap)

    vis_counts = np.zeros((nI, nC), dtype=np.float64)
    vis_I_list, vis_c_list, vis_u_list = [], [], []
    s_buf = torch.zeros(1, 2, dtype=torch.float32)

    with torch.no_grad():
        for ck in ckpts:
            model = ck["model"]
            for seed in EVAL_SEEDS_SINUSOIDAL:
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
                    eval_risk_type="sinusoidal",
                )
                obs, _ = env.reset(seed=seed)
                done = False
                while not done:
                    inf_val = float(obs[0])
                    c_val = float(obs[1])
                    s_buf[0, 0] = inf_val / float(TOTAL_STUDENTS)
                    s_buf[0, 1] = c_val

                    if tag == "ddqn_replay":
                        q_t, _ = model.forward_with_penult(s_buf)
                        cap_val = float(cap_options[int(torch.argmax(q_t, dim=-1).item())])
                    elif tag == "ppo_discrete":
                        p_t, _, _, _ = model.forward_with_penult(s_buf)
                        cap_val = float(cap_options[int(torch.argmax(p_t, dim=-1).item())])
                    else:
                        mu_t, _, _, _, _ = model.forward_with_penult(s_buf)
                        cap_val = float(np.clip(float(mu_t.item()), 0.0, 1.0) * TOTAL_STUDENTS)

                    i_idx = int(np.clip(round(inf_val * (nI - 1) / float(TOTAL_STUDENTS)), 0, nI - 1))
                    c_idx = int(np.clip(round(c_val * (nC - 1)), 0, nC - 1))
                    vis_counts[i_idx, c_idx] += 1.0
                    vis_I_list.append(inf_val)
                    vis_c_list.append(c_val)
                    vis_u_list.append(cap_val)

                    obs, _, term, trunc, _ = env.step(np.array([cap_val / float(TOTAL_STUDENTS)], dtype=np.float32))
                    done = bool(term or trunc)

    total_visits = float(vis_counts.sum())
    if total_visits <= 0.0:
        return {}
    w = vis_counts / total_visits

    match_ub = (np.abs(consensus_cap - ub_cap) <= tol_match).astype(np.float64)
    pol_pos = (dc_pol > tol_dc).astype(np.float64)
    pol_neg = (dc_pol < -tol_dc).astype(np.float64)
    ub_pos = (dc_ub > tol_dc).astype(np.float64)
    ub_neg = (dc_ub < -tol_dc).astype(np.float64)

    sign_rev = ((pol_pos * ub_neg) + (pol_neg * ub_pos))
    both_active = ((pol_pos + pol_neg) * (ub_pos + ub_neg))
    same_sign = ((pol_pos * ub_pos) + (pol_neg * ub_neg))

    active_weight = float(np.sum(w * both_active))
    agree_when_active = float(np.sum(w * same_sign) / active_weight) if active_weight > 1e-12 else float("nan")

    rho_u_c, _ = spearmanr(vis_c_list, vis_u_list) if np.std(vis_u_list) > 1e-9 else (float("nan"), 1.0)
    rho_u_I, _ = spearmanr(vis_I_list, vis_u_list) if np.std(vis_u_list) > 1e-9 else (float("nan"), 1.0)

    return {
        "eval_visited_total_steps": int(total_visits),
        "eval_visited_unique_grid_cells": int(np.sum(vis_counts > 0)),
        "eval_visited_match_ub_frac": round(float(np.sum(w * match_ub)), 4),
        "eval_visited_pos_risk_resp_frac": round(float(np.sum(w * pol_pos)), 4),
        "eval_visited_neg_risk_resp_frac": round(float(np.sum(w * pol_neg)), 4),
        "eval_visited_ub_pos_risk_resp_frac": round(float(np.sum(w * ub_pos)), 4),
        "eval_visited_sign_reversal_frac": round(float(np.sum(w * sign_rev)), 4),
        "eval_visited_both_active_frac": round(active_weight, 4),
        "eval_visited_sign_agree_when_both_active": (
            round(agree_when_active, 4) if not np.isnan(agree_when_active) else float("nan")
        ),
        "eval_visited_spearman_u_vs_c": round(float(rho_u_c), 4) if not np.isnan(rho_u_c) else float("nan"),
        "eval_visited_spearman_u_vs_I": round(float(rho_u_I), 4) if not np.isnan(rho_u_I) else float("nan"),
    }


def analyze_switching_boundary(cap_grid: np.ndarray, I_vals: np.ndarray, c_vals: np.ndarray,
                               cap_threshold: float = 50.0) -> Dict[str, float]:
    """
    Quantify the switching threshold boundary separating high-admission (u >= cap_threshold)
    from restricted/closed admission (u < cap_threshold).

    Computes two complementary views of the boundary:
      1) I*(c): for each risk level c_j, the lowest infected count I where u(I, c_j) < cap_threshold
         (restricted to columns where both u >= threshold and u < threshold occur).
         In indoor_amplifying, the true multi-step reset-dividend boundary has dI*/dc > 0
         (higher c raises the infected threshold before closing, i.e., closes earlier at low c).
      2) c*(I): for each infected level I_i, the lowest risk c where u(I_i, c) < cap_threshold
         (or highest c where u(I_i, c) < cap_threshold when the region is inverted).
         Specifically, we record the midpoint switching risk where |du/dc| is largest among rows
         that switch across cap_threshold, and compute its linear slope dc*/dI and the fraction
         of adjacent valid I steps where c*(I) increases with I.
    """
    nI, nC = cap_grid.shape
    low_mask = cap_grid < cap_threshold

    # View 1: I*(c) as a function of c
    valid_c, I_star = [], []
    for j in range(nC):
        col_low = low_mask[:, j]
        if np.any(col_low) and np.any(~col_low):
            # First infected index transitioning into restricted/closed region
            idx = int(np.argmax(col_low))
            valid_c.append(float(c_vals[j]))
            I_star.append(float(I_vals[idx]))

    if len(valid_c) >= 3:
        vc = np.asarray(valid_c)
        vs = np.asarray(I_star)
        slope_Istar_c = float(np.polyfit(vc, vs, 1)[0])
        frac_c_Istar_inc = float(np.mean(np.diff(vs) > 1e-9))
        rho_Istar_c_val, _ = spearmanr(vc, vs)
        rho_Istar_c = 0.0 if np.isnan(rho_Istar_c_val) else float(rho_Istar_c_val)
    else:
        slope_Istar_c = float("nan")
        frac_c_Istar_inc = float("nan")
        rho_Istar_c = float("nan")

    # View 2: c*(I) as a function of I (switching risk where capacity crosses cap_threshold)
    valid_I, c_star = [], []
    for i in range(nI):
        row = cap_grid[i, :]
        row_low = low_mask[i, :]
        if np.any(row_low) and np.any(~row_low):
            # Locate the transition index with largest |u[j+1] - u[j]| crossing cap_threshold
            crossings = np.where(row_low[:-1] != row_low[1:])[0]
            if crossings.size > 0:
                best_k = crossings[int(np.argmax(np.abs(row[crossings + 1] - row[crossings])))]
                c_mid = 0.5 * (float(c_vals[best_k]) + float(c_vals[best_k + 1]))
                valid_I.append(float(I_vals[i]))
                c_star.append(c_mid)

    if len(valid_I) >= 3:
        vi = np.asarray(valid_I)
        vc_star = np.asarray(c_star)
        slope_cstar_I = float(np.polyfit(vi, vc_star, 1)[0])
        frac_I_cstar_inc = float(np.mean(np.diff(vc_star) > 1e-9))
        rho_cstar_I_val, _ = spearmanr(vi, vc_star)
        rho_cstar_I = 0.0 if np.isnan(rho_cstar_I_val) else float(rho_cstar_I_val)
    else:
        slope_cstar_I = float("nan")
        frac_I_cstar_inc = float("nan")
        rho_cstar_I = float("nan")

    return {
        "boundary_n_valid_c": len(valid_c),
        "boundary_dIstar_dc": round(slope_Istar_c, 4) if not np.isnan(slope_Istar_c) else float("nan"),
        "frac_c_steps_Istar_increasing": round(frac_c_Istar_inc, 4) if not np.isnan(frac_c_Istar_inc) else float("nan"),
        "rho_Istar_vs_c": round(rho_Istar_c, 4) if not np.isnan(rho_Istar_c) else float("nan"),
        "boundary_n_valid_I": len(valid_I),
        "boundary_dcstar_dI": round(slope_cstar_I, 6) if not np.isnan(slope_cstar_I) else float("nan"),
        "frac_I_steps_cstar_increasing": round(frac_I_cstar_inc, 4) if not np.isnan(frac_I_cstar_inc) else float("nan"),
        "rho_cstar_vs_I": round(rho_cstar_I, 4) if not np.isnan(rho_cstar_I) else float("nan"),
    }


def align_visitation_to_grid(vis: np.ndarray, grid_size: int) -> np.ndarray:
    """
    Align native visitation_grid.npy (B_I, B_c) onto (grid_size, grid_size) via exact
    nearest-bin membership (no interpolation blur).
    """
    bI, bC = vis.shape
    i_norm = np.linspace(0.0, 1.0, grid_size)
    c_norm = np.linspace(0.0, 1.0, grid_size)
    bi = np.clip((i_norm * bI).astype(np.int64), 0, bI - 1)
    bc = np.clip((c_norm * bC).astype(np.int64), 0, bC - 1)
    return vis[np.ix_(bi, bc)].astype(np.float64)


def compute_visitation_stratified_suboptimality(
    cap_grid: np.ndarray,
    ub_cap_grid: np.ndarray,
    ub_V0: np.ndarray,
    policy_Q0: np.ndarray,
    vis_aligned: np.ndarray,
    is_continuous: bool,
    vgap_rel_tol: float = 0.05,
    cont_cap_tol: float = 5.0,
) -> Dict[str, float]:
    """
    Stratify action mismatch and DP value-gap suboptimality into low / medium / high
    visitation terciles (rank-based terciles so zero-count ties stay balanced).
    """
    v_gap = np.maximum(0.0, ub_V0.astype(np.float64) - policy_Q0.astype(np.float64))
    v_span = max(1.0, float(np.max(ub_V0) - np.min(ub_V0)))
    vgap_thresh = vgap_rel_tol * v_span
    subopt_vgap = (v_gap > vgap_thresh).ravel()

    if is_continuous:
        mismatch = (np.abs(cap_grid - ub_cap_grid) > cont_cap_tol).ravel()
    else:
        mismatch = (np.abs(cap_grid - ub_cap_grid) > 1e-3).ravel()

    flat_vis = vis_aligned.ravel()
    n = flat_vis.size
    order = np.argsort(flat_vis, kind="mergesort")
    t1, t2 = n // 3, (2 * n) // 3
    terciles = {
        "low": order[:t1],
        "medium": order[t1:t2],
        "high": order[t2:],
    }

    out = {
        "subopt_action_mismatch_overall": float(np.mean(mismatch)),
        "subopt_vgap_rate_overall": float(np.mean(subopt_vgap)),
        "mean_dp_vgap_overall": float(np.mean(v_gap)),
    }
    for name, idx in terciles.items():
        out[f"subopt_action_mismatch_{name}_vis"] = float(np.mean(mismatch[idx]))
        out[f"subopt_vgap_rate_{name}_vis"] = float(np.mean(subopt_vgap[idx]))
        out[f"mean_dp_vgap_{name}_vis"] = float(np.mean(v_gap.ravel()[idx]))
    return out


def compute_rep_similarity_for_checkpoint(
    penult_grid: np.ndarray,
    cap_grid: np.ndarray,
    ub_V0: np.ndarray,
    is_continuous: bool,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    cont_action_tol: float = 5.0,
) -> Dict[str, float]:
    """
    Compute penultimate cosine similarity on fixed state pairs (idx_a, idx_b):
      (a) Same chosen action vs. different chosen action
          (within +-5 students for continuous PPO).
      (b) Same DP V* quartile band vs. distant V* bands (|band_a - band_b| >= 2).
      (c) Spearman correlation between cosine similarity and |V*(s_i) - V*(s_j)|.
    """
    H = penult_grid.reshape(-1, penult_grid.shape[-1]).astype(np.float64)
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    H_unit = H / np.maximum(norms, 1e-12)

    ha = H_unit[idx_a]
    hb = H_unit[idx_b]
    cos_sim = np.sum(ha * hb, axis=1)

    caps = cap_grid.ravel()
    if is_continuous:
        same_act = np.abs(caps[idx_a] - caps[idx_b]) <= cont_action_tol
    else:
        same_act = np.abs(caps[idx_a] - caps[idx_b]) < 1e-3

    v_flat = ub_V0.ravel().astype(np.float64)
    # 4 quartile bands via rank so ties do not collapse bands
    ranks = np.argsort(np.argsort(v_flat, kind="mergesort"))
    bands = np.clip((4 * ranks) // v_flat.size, 0, 3)
    band_diff = np.abs(bands[idx_a] - bands[idx_b])
    same_vband = band_diff == 0
    dist_vband = band_diff >= 2

    v_diff = np.abs(v_flat[idx_a] - v_flat[idx_b])
    rho_val, _ = spearmanr(cos_sim, v_diff)
    rho_val = 0.0 if np.isnan(rho_val) else float(rho_val)

    return {
        "cos_same_action": float(np.mean(cos_sim[same_act])) if np.any(same_act) else float("nan"),
        "cos_diff_action": float(np.mean(cos_sim[~same_act])) if np.any(~same_act) else float("nan"),
        "cos_same_vband": float(np.mean(cos_sim[same_vband])) if np.any(same_vband) else float("nan"),
        "cos_distant_vband": float(np.mean(cos_sim[dist_vband])) if np.any(dist_vband) else float("nan"),
        "spearman_cos_vs_vdiff": rho_val,
        "frac_same_action_pairs": float(np.mean(same_act)),
    }


def discrete_mode_and_disagreement(action_idx_stack: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given (K, nI, nC) integer action indices in {0, 1, 2}, return:
      mode_idx:     (nI, nC) int8 modal action across K seeds
      disagree:     (nI, nC) float32 fraction of seeds != modal action (0 = unanimous)
      any_disagree: (nI, nC) bool whether seeds are non-unanimous at that state
    """
    K, nI, nC = action_idx_stack.shape
    counts = np.stack([(action_idx_stack == a).sum(axis=0) for a in range(NUM_ACTION_LEVELS)], axis=0)
    mode_idx = np.argmax(counts, axis=0).astype(np.int8)
    max_count = np.max(counts, axis=0)
    disagree_frac = (1.0 - max_count.astype(np.float32) / float(K))
    return mode_idx, disagree_frac


# ============================================================
# 4. CHECKPOINT LOADER FOR FULL DIAGNOSTIC FORWARD PASS
# ============================================================

def load_checkpoints_for_analysis(regime: str, agent_tag: str, omega: float,
                                  results_dir: str = RESULTS_DIR) -> List[Dict]:
    ckpt_dir = os.path.join(results_dir, regime, agent_tag, f"omega_{omega}")
    if not os.path.isdir(ckpt_dir):
        return []

    pth_files = sorted(
        glob.glob(os.path.join(ckpt_dir, "run*.pth")),
        key=lambda p: int(os.path.basename(p).replace("run", "").replace(".pth", "")),
    )
    loaded = []
    for pth in pth_files:
        run_idx = int(os.path.basename(pth).replace("run", "").replace(".pth", ""))
        meta_path = os.path.join(ckpt_dir, f"run{run_idx}_meta.json")
        vis_path = os.path.join(ckpt_dir, f"run{run_idx}_visitation.npy")
        with open(meta_path, "r") as f:
            meta = json.load(f)

        hidden_dim = int(meta.get("hidden_dim", 64))
        default_act = "tanh" if agent_tag.startswith("ppo") else "relu"
        activation = str(meta.get("activation", default_act)).lower()

        if agent_tag == "ddqn_replay":
            model = QNetwork(input_dim=2, output_dim=NUM_ACTION_LEVELS,
                             hidden_dim=hidden_dim, activation=activation)
        elif agent_tag == "ppo_discrete":
            model = ActorCriticDiscrete(state_dim=2, action_dim=NUM_ACTION_LEVELS,
                                        hidden_dim=hidden_dim, activation=activation)
        elif agent_tag == "ppo_continuous":
            model = ActorCriticContinuousClippedNormal(
                state_dim=2, action_dim=1, hidden_dim=hidden_dim, activation=activation
            )
        else:
            raise ValueError(f"Unsupported agent_tag: {agent_tag!r}")

        model.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        model.eval()

        vis = np.load(vis_path) if os.path.exists(vis_path) else None
        loaded.append({
            "run_idx": run_idx,
            "train_seed": int(meta.get("train_seed", run_idx)),
            "meta": meta,
            "model": model,
            "visitation": vis,
        })
    return loaded


# ============================================================
# 5. MAIN REGIME ANALYSIS PIPELINE
# ============================================================

def analyze_regime(regime: str, results_dir: str = RESULTS_DIR, grid_size: int = 100,
                   pair_seed: int = 42, n_pairs: int = 10000):
    alpha_reg, beta_reg = get_regime_params(regime)
    omegas = list(OMEGA_VALUES) if regime == "baseline" else list(EXTRA_REGIME_OMEGAS)
    cap_options = np.asarray(
        sorted(set(int(x) for x in np.round(np.linspace(0, TOTAL_STUDENTS, NUM_ACTION_LEVELS)).astype(int))),
        dtype=np.float32,
    )

    out_dir = os.path.join(results_dir, regime, "policy_analysis")
    os.makedirs(out_dir, exist_ok=True)

    I_vals = np.linspace(0.0, float(TOTAL_STUDENTS), grid_size, dtype=np.float64)
    c_vals = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)

    # Dense normalized state tensor (grid_size*grid_size, 2): [I/N, c]
    II, CC = np.meshgrid(I_vals / float(TOTAL_STUDENTS), c_vals, indexing="ij")
    X_np = np.stack([II.ravel(), CC.ravel()], axis=1).astype(np.float32)
    X_tensor = torch.from_numpy(X_np)

    # Fixed random state-pair indices for penultimate cosine similarity
    rng = np.random.default_rng(pair_seed)
    n_states = grid_size * grid_size
    idx_a = rng.integers(0, n_states, size=n_pairs)
    idx_b = rng.integers(0, n_states - 1, size=n_pairs)
    idx_b = np.where(idx_b >= idx_a, idx_b + 1, idx_b)

    npz_payload: Dict[str, np.ndarray] = {
        "I_vals": I_vals.astype(np.float32),
        "c_vals": c_vals.astype(np.float32),
        "omegas": np.asarray(omegas, dtype=np.float32),
        "cap_options": cap_options,
    }

    summary_rows: List[Dict] = []
    rep_rows: List[Dict] = []
    visited_audit_rows: List[Dict] = []

    print(f"\n=== Policy Analysis: {regime} (alpha={alpha_reg}, beta={beta_reg}, grid={grid_size}x{grid_size}) ===")

    for omega in omegas:
        om_key = f"w{omega:.1f}".replace(".", "p")
        print(f"  Analyzing omega = {omega:.1f} ...")

        # 1. Reference grids (Myopic, UB Disc, UB Cont) under constant persistent risk c at t=0
        myopic_cap = solve_myopic_grid(I_vals, c_vals, omega, alpha_reg, beta_reg)
        ub_disc = solve_constant_risk_dp_grid(
            I_vals, c_vals, omega, alpha_reg, beta_reg, gamma=GAMMA, horizon=MAX_WEEKS, use_continuous=False
        )
        ub_cont = solve_constant_risk_dp_grid(
            I_vals, c_vals, omega, alpha_reg, beta_reg, gamma=GAMMA, horizon=MAX_WEEKS, use_continuous=True
        )

        npz_payload[f"{om_key}_myopic_cap"] = myopic_cap
        npz_payload[f"{om_key}_ub_disc_cap"] = ub_disc["action_cap"]
        npz_payload[f"{om_key}_ub_disc_V0"] = ub_disc["V0"]
        npz_payload[f"{om_key}_ub_cont_cap"] = ub_cont["action_cap"]
        npz_payload[f"{om_key}_ub_cont_V0"] = ub_cont["V0"]

        # Record reference boundary & monotonicity rows for Myopic, UB (Disc), UB (Cont)
        for ref_name, ref_cap in [
            ("Myopic", myopic_cap),
            ("Upper Bound (Discrete)", ub_disc["action_cap"]),
            ("Upper Bound (Continuous)", ub_cont["action_cap"]),
        ]:
            mono_ref = compute_grid_monotonicity(ref_cap, I_vals, c_vals)
            bnd_ref = analyze_switching_boundary(ref_cap, I_vals, c_vals, cap_threshold=50.0)
            summary_rows.append({
                "regime": regime,
                "omega": omega,
                "agent": ref_name,
                "n_checkpoints": 1,
                "within_seed_disagreement_frac": 0.0,
                "within_seed_mean_disagree_rate": 0.0,
                "within_seed_cap_sd_mean": 0.0,
                "match_ub_disc_frac": round(float(np.mean(np.abs(ref_cap - ub_disc["action_cap"]) < 1e-3)), 4),
                "match_myopic_frac": round(float(np.mean(np.abs(ref_cap - myopic_cap) < 1e-3)), 4),
                "mae_vs_ub_cont": round(float(np.mean(np.abs(ref_cap - ub_cont["action_cap"]))), 4),
                "mae_vs_myopic": round(float(np.mean(np.abs(ref_cap - myopic_cap))), 4),
                **mono_ref,
                **bnd_ref,
            })

        # Store consensus grids per learner for cross-agent comparison
        learner_consensus_cap: Dict[str, np.ndarray] = {}
        learner_consensus_idx: Dict[str, np.ndarray] = {}

        for tag in ACTIVE_AGENTS:
            ckpts = load_checkpoints_for_analysis(regime, tag, omega, results_dir=results_dir)
            if not ckpts:
                print(f"    [WARN] No checkpoints found for {regime}/{tag}/omega_{omega}")
                continue

            # Verify regime & gamma metadata from first checkpoint
            meta0 = ckpts[0]["meta"]
            ck_alpha = float(meta0.get("alpha", alpha_reg))
            ck_beta = float(meta0.get("beta", beta_reg))
            ck_gamma = float(meta0.get("gamma", GAMMA))

            K = len(ckpts)
            vis_stack = []
            per_seed_subopt = []
            per_seed_mono = []
            per_seed_match_ub_d, per_seed_match_myop = [], []
            per_seed_mae_ub_c, per_seed_mae_myop = [], []

            if tag == "ddqn_replay":
                act_idx_stack = np.zeros((K, grid_size, grid_size), dtype=np.int8)
                cap_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                q_stack = np.zeros((K, grid_size, grid_size, NUM_ACTION_LEVELS), dtype=np.float32)
                margin_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                penult_stack = np.zeros((K, grid_size, grid_size, 64), dtype=np.float16)
                rep_metrics_list = []

                with torch.no_grad():
                    for k, ck in enumerate(ckpts):
                        q_t, h_t = ck["model"].forward_with_penult(X_tensor)
                        q_np = q_t.numpy().reshape(grid_size, grid_size, NUM_ACTION_LEVELS)
                        h_np = h_t.numpy().reshape(grid_size, grid_size, -1)
                        a_idx = np.argmax(q_np, axis=-1).astype(np.int8)
                        cap_g = cap_options[a_idx]
                        q_sorted = np.sort(q_np, axis=-1)
                        margin = (q_sorted[..., -1] - q_sorted[..., -2]).astype(np.float32)

                        act_idx_stack[k] = a_idx
                        cap_stack[k] = cap_g
                        q_stack[k] = q_np
                        margin_stack[k] = margin
                        penult_stack[k] = h_np.astype(np.float16)

                        # Representation similarity in full float32
                        rep_metrics_list.append(
                            compute_rep_similarity_for_checkpoint(
                                h_np, cap_g, ub_disc["V0"], False, idx_a, idx_b
                            )
                        )

                        # Match & monotonicity & visitation-stratified suboptimality
                        per_seed_match_ub_d.append(float(np.mean(np.abs(cap_g - ub_disc["action_cap"]) < 1e-3)))
                        per_seed_match_myop.append(float(np.mean(np.abs(cap_g - myopic_cap) < 1e-3)))
                        per_seed_mae_ub_c.append(float(np.mean(np.abs(cap_g - ub_cont["action_cap"]))))
                        per_seed_mae_myop.append(float(np.mean(np.abs(cap_g - myopic_cap))))
                        per_seed_mono.append(compute_grid_monotonicity(cap_g, I_vals, c_vals))

                        if ck["visitation"] is not None:
                            va = align_visitation_to_grid(ck["visitation"], grid_size)
                            vis_stack.append(va)
                            q0_pol = evaluate_dp_q0_for_policy(
                                cap_g, I_vals, c_vals, ub_disc["V1_int"], omega, ck_alpha, ck_beta, ck_gamma
                            )
                            per_seed_subopt.append(
                                compute_visitation_stratified_suboptimality(
                                    cap_g, ub_disc["action_cap"], ub_disc["V0"], q0_pol, va, is_continuous=False
                                )
                            )

                mode_idx, disagree_rate = discrete_mode_and_disagreement(act_idx_stack)
                mode_cap = cap_options[mode_idx]
                learner_consensus_cap[tag] = mode_cap
                learner_consensus_idx[tag] = mode_idx

                npz_payload[f"{om_key}_ddqn_replay_action_idx"] = act_idx_stack
                npz_payload[f"{om_key}_ddqn_replay_cap"] = cap_stack
                npz_payload[f"{om_key}_ddqn_replay_q_values"] = q_stack
                npz_payload[f"{om_key}_ddqn_replay_q_margin"] = margin_stack
                npz_payload[f"{om_key}_ddqn_replay_penult"] = penult_stack
                npz_payload[f"{om_key}_ddqn_replay_mode_cap"] = mode_cap
                npz_payload[f"{om_key}_ddqn_replay_disagree_rate"] = disagree_rate
                if vis_stack:
                    npz_payload[f"{om_key}_ddqn_replay_vis_mean"] = np.mean(vis_stack, axis=0).astype(np.float32)

                _append_rep_summary_row(rep_rows, regime, omega, "ddqn_replay", "q_network", rep_metrics_list)

                bnd = analyze_switching_boundary(mode_cap, I_vals, c_vals, cap_threshold=50.0)
                vis_audit = compute_eval_visited_state_audit(
                    regime, omega, tag, ckpts, mode_cap, ub_disc["action_cap"],
                    I_vals, c_vals, ck_alpha, ck_beta, cap_options,
                )
                if vis_audit:
                    visited_audit_rows.append({"regime": regime, "omega": omega, "agent": tag, **vis_audit})
                row = _build_learner_summary_row(
                    regime, omega, tag, K,
                    within_disagree_frac=float(np.mean(disagree_rate > 0.0)),
                    within_mean_disagree=float(np.mean(disagree_rate)),
                    within_cap_sd=float(np.mean(np.std(cap_stack, axis=0, ddof=1))) if K > 1 else 0.0,
                    match_ub_d=float(np.mean(per_seed_match_ub_d)),
                    match_myop=float(np.mean(per_seed_match_myop)),
                    mae_ub_c=float(np.mean(per_seed_mae_ub_c)),
                    mae_myop=float(np.mean(per_seed_mae_myop)),
                    mono_list=per_seed_mono,
                    bnd=bnd,
                    subopt_list=per_seed_subopt,
                    extra={
                        "mean_q_margin": round(float(np.mean(margin_stack)), 4),
                        **vis_audit,
                    },
                )
                summary_rows.append(row)

            elif tag == "ppo_discrete":
                act_idx_stack = np.zeros((K, grid_size, grid_size), dtype=np.int8)
                cap_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                probs_stack = np.zeros((K, grid_size, grid_size, NUM_ACTION_LEVELS), dtype=np.float32)
                pmargin_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                ent_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                penult_a_stack = np.zeros((K, grid_size, grid_size, 64), dtype=np.float16)
                penult_c_stack = np.zeros((K, grid_size, grid_size, 64), dtype=np.float16)
                rep_actor_list, rep_critic_list = [], []

                with torch.no_grad():
                    for k, ck in enumerate(ckpts):
                        p_t, _, ha_t, hc_t = ck["model"].forward_with_penult(X_tensor)
                        p_np = p_t.numpy().reshape(grid_size, grid_size, NUM_ACTION_LEVELS)
                        ha_np = ha_t.numpy().reshape(grid_size, grid_size, -1)
                        hc_np = hc_t.numpy().reshape(grid_size, grid_size, -1)

                        a_idx = np.argmax(p_np, axis=-1).astype(np.int8)
                        cap_g = cap_options[a_idx]
                        p_sorted = np.sort(p_np, axis=-1)
                        pmargin = (p_sorted[..., -1] - p_sorted[..., -2]).astype(np.float32)
                        p_safe = np.clip(p_np, 1e-12, 1.0)
                        entropy = (-np.sum(p_safe * np.log(p_safe), axis=-1)).astype(np.float32)

                        act_idx_stack[k] = a_idx
                        cap_stack[k] = cap_g
                        probs_stack[k] = p_np
                        pmargin_stack[k] = pmargin
                        ent_stack[k] = entropy
                        penult_a_stack[k] = ha_np.astype(np.float16)
                        penult_c_stack[k] = hc_np.astype(np.float16)

                        rep_actor_list.append(
                            compute_rep_similarity_for_checkpoint(
                                ha_np, cap_g, ub_disc["V0"], False, idx_a, idx_b
                            )
                        )
                        rep_critic_list.append(
                            compute_rep_similarity_for_checkpoint(
                                hc_np, cap_g, ub_disc["V0"], False, idx_a, idx_b
                            )
                        )

                        per_seed_match_ub_d.append(float(np.mean(np.abs(cap_g - ub_disc["action_cap"]) < 1e-3)))
                        per_seed_match_myop.append(float(np.mean(np.abs(cap_g - myopic_cap) < 1e-3)))
                        per_seed_mae_ub_c.append(float(np.mean(np.abs(cap_g - ub_cont["action_cap"]))))
                        per_seed_mae_myop.append(float(np.mean(np.abs(cap_g - myopic_cap))))
                        per_seed_mono.append(compute_grid_monotonicity(cap_g, I_vals, c_vals))

                        if ck["visitation"] is not None:
                            va = align_visitation_to_grid(ck["visitation"], grid_size)
                            vis_stack.append(va)
                            q0_pol = evaluate_dp_q0_for_policy(
                                cap_g, I_vals, c_vals, ub_disc["V1_int"], omega, ck_alpha, ck_beta, ck_gamma
                            )
                            per_seed_subopt.append(
                                compute_visitation_stratified_suboptimality(
                                    cap_g, ub_disc["action_cap"], ub_disc["V0"], q0_pol, va, is_continuous=False
                                )
                            )

                mode_idx, disagree_rate = discrete_mode_and_disagreement(act_idx_stack)
                mode_cap = cap_options[mode_idx]
                learner_consensus_cap[tag] = mode_cap
                learner_consensus_idx[tag] = mode_idx

                npz_payload[f"{om_key}_ppo_discrete_action_idx"] = act_idx_stack
                npz_payload[f"{om_key}_ppo_discrete_cap"] = cap_stack
                npz_payload[f"{om_key}_ppo_discrete_probs"] = probs_stack
                npz_payload[f"{om_key}_ppo_discrete_prob_margin"] = pmargin_stack
                npz_payload[f"{om_key}_ppo_discrete_entropy"] = ent_stack
                npz_payload[f"{om_key}_ppo_discrete_penult_actor"] = penult_a_stack
                npz_payload[f"{om_key}_ppo_discrete_penult_critic"] = penult_c_stack
                npz_payload[f"{om_key}_ppo_discrete_mode_cap"] = mode_cap
                npz_payload[f"{om_key}_ppo_discrete_disagree_rate"] = disagree_rate
                if vis_stack:
                    npz_payload[f"{om_key}_ppo_discrete_vis_mean"] = np.mean(vis_stack, axis=0).astype(np.float32)

                _append_rep_summary_row(rep_rows, regime, omega, "ppo_discrete", "actor", rep_actor_list)
                _append_rep_summary_row(rep_rows, regime, omega, "ppo_discrete", "critic", rep_critic_list)

                bnd = analyze_switching_boundary(mode_cap, I_vals, c_vals, cap_threshold=50.0)
                vis_audit = compute_eval_visited_state_audit(
                    regime, omega, tag, ckpts, mode_cap, ub_disc["action_cap"],
                    I_vals, c_vals, ck_alpha, ck_beta, cap_options,
                )
                if vis_audit:
                    visited_audit_rows.append({"regime": regime, "omega": omega, "agent": tag, **vis_audit})
                row = _build_learner_summary_row(
                    regime, omega, tag, K,
                    within_disagree_frac=float(np.mean(disagree_rate > 0.0)),
                    within_mean_disagree=float(np.mean(disagree_rate)),
                    within_cap_sd=float(np.mean(np.std(cap_stack, axis=0, ddof=1))) if K > 1 else 0.0,
                    match_ub_d=float(np.mean(per_seed_match_ub_d)),
                    match_myop=float(np.mean(per_seed_match_myop)),
                    mae_ub_c=float(np.mean(per_seed_mae_ub_c)),
                    mae_myop=float(np.mean(per_seed_mae_myop)),
                    mono_list=per_seed_mono,
                    bnd=bnd,
                    subopt_list=per_seed_subopt,
                    extra={
                        "mean_prob_margin": round(float(np.mean(pmargin_stack)), 4),
                        "mean_shannon_entropy": round(float(np.mean(ent_stack)), 4),
                        **vis_audit,
                    },
                )
                summary_rows.append(row)

            elif tag == "ppo_continuous":
                cap_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                mu_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                sigma_vec = np.zeros((K,), dtype=np.float32)
                clip_prob_stack = np.zeros((K, grid_size, grid_size), dtype=np.float32)
                penult_a_stack = np.zeros((K, grid_size, grid_size, 64), dtype=np.float16)
                penult_c_stack = np.zeros((K, grid_size, grid_size, 64), dtype=np.float16)
                rep_actor_list, rep_critic_list = [], []

                with torch.no_grad():
                    for k, ck in enumerate(ckpts):
                        mu_t, std_val, _, ha_t, hc_t = ck["model"].forward_with_penult(X_tensor)
                        mu_np = mu_t.numpy().reshape(grid_size, grid_size)
                        ha_np = ha_t.numpy().reshape(grid_size, grid_size, -1)
                        hc_np = hc_t.numpy().reshape(grid_size, grid_size, -1)

                        cap_g = (np.clip(mu_np, 0.0, 1.0) * float(TOTAL_STUDENTS)).astype(np.float32)
                        # Analytical boundary-clipping probability under Normal(mu, sigma):
                        # P(a <= 0) + P(a >= 1) = Phi((0 - mu)/sigma) + (1 - Phi((1 - mu)/sigma))
                        p_le_0 = ndtr((0.0 - mu_np) / max(std_val, 1e-8))
                        p_ge_1 = 1.0 - ndtr((1.0 - mu_np) / max(std_val, 1e-8))
                        clip_prob = np.clip(p_le_0 + p_ge_1, 0.0, 1.0).astype(np.float32)

                        cap_stack[k] = cap_g
                        mu_stack[k] = mu_np.astype(np.float32)
                        sigma_vec[k] = float(std_val)
                        clip_prob_stack[k] = clip_prob
                        penult_a_stack[k] = ha_np.astype(np.float16)
                        penult_c_stack[k] = hc_np.astype(np.float16)

                        rep_actor_list.append(
                            compute_rep_similarity_for_checkpoint(
                                ha_np, cap_g, ub_cont["V0"], True, idx_a, idx_b
                            )
                        )
                        rep_critic_list.append(
                            compute_rep_similarity_for_checkpoint(
                                hc_np, cap_g, ub_cont["V0"], True, idx_a, idx_b
                            )
                        )

                        per_seed_match_ub_d.append(float(np.mean(np.abs(cap_g - ub_disc["action_cap"]) <= 5.0)))
                        per_seed_match_myop.append(float(np.mean(np.abs(cap_g - myopic_cap) <= 5.0)))
                        per_seed_mae_ub_c.append(float(np.mean(np.abs(cap_g - ub_cont["action_cap"]))))
                        per_seed_mae_myop.append(float(np.mean(np.abs(cap_g - myopic_cap))))
                        per_seed_mono.append(compute_grid_monotonicity(cap_g, I_vals, c_vals))

                        if ck["visitation"] is not None:
                            va = align_visitation_to_grid(ck["visitation"], grid_size)
                            vis_stack.append(va)
                            q0_pol = evaluate_dp_q0_for_policy(
                                cap_g, I_vals, c_vals, ub_cont["V1_int"], omega, ck_alpha, ck_beta, ck_gamma
                            )
                            per_seed_subopt.append(
                                compute_visitation_stratified_suboptimality(
                                    cap_g, ub_cont["action_cap"], ub_cont["V0"], q0_pol, va, is_continuous=True
                                )
                            )

                mean_cap = np.mean(cap_stack, axis=0).astype(np.float32)
                sd_cap = np.std(cap_stack, axis=0, ddof=1).astype(np.float32) if K > 1 else np.zeros_like(mean_cap)
                learner_consensus_cap[tag] = mean_cap

                npz_payload[f"{om_key}_ppo_continuous_cap"] = cap_stack
                npz_payload[f"{om_key}_ppo_continuous_mu"] = mu_stack
                npz_payload[f"{om_key}_ppo_continuous_sigma"] = sigma_vec
                npz_payload[f"{om_key}_ppo_continuous_clip_prob"] = clip_prob_stack
                npz_payload[f"{om_key}_ppo_continuous_penult_actor"] = penult_a_stack
                npz_payload[f"{om_key}_ppo_continuous_penult_critic"] = penult_c_stack
                npz_payload[f"{om_key}_ppo_continuous_mean_cap"] = mean_cap
                npz_payload[f"{om_key}_ppo_continuous_sd_cap"] = sd_cap
                if vis_stack:
                    npz_payload[f"{om_key}_ppo_continuous_vis_mean"] = np.mean(vis_stack, axis=0).astype(np.float32)

                _append_rep_summary_row(rep_rows, regime, omega, "ppo_continuous", "actor", rep_actor_list)
                _append_rep_summary_row(rep_rows, regime, omega, "ppo_continuous", "critic", rep_critic_list)

                bnd = analyze_switching_boundary(mean_cap, I_vals, c_vals, cap_threshold=50.0)
                vis_audit = compute_eval_visited_state_audit(
                    regime, omega, tag, ckpts, mean_cap, ub_cont["action_cap"],
                    I_vals, c_vals, ck_alpha, ck_beta, cap_options,
                )
                if vis_audit:
                    visited_audit_rows.append({"regime": regime, "omega": omega, "agent": tag, **vis_audit})
                row = _build_learner_summary_row(
                    regime, omega, tag, K,
                    within_disagree_frac=float("nan"),
                    within_mean_disagree=float("nan"),
                    within_cap_sd=float(np.mean(sd_cap)),
                    match_ub_d=float(np.mean(per_seed_match_ub_d)),
                    match_myop=float(np.mean(per_seed_match_myop)),
                    mae_ub_c=float(np.mean(per_seed_mae_ub_c)),
                    mae_myop=float(np.mean(per_seed_mae_myop)),
                    mono_list=per_seed_mono,
                    bnd=bnd,
                    subopt_list=per_seed_subopt,
                    extra={
                        "mean_sigma": round(float(np.mean(sigma_vec)), 4),
                        "sd_sigma": round(float(np.std(sigma_vec, ddof=1)), 4) if K > 1 else 0.0,
                        "mean_clip_prob": round(float(np.mean(clip_prob_stack)), 4),
                        **vis_audit,
                    },
                )
                summary_rows.append(row)

        # Cross-agent between-policy agreement metrics attached to learner rows for this omega
        ddqn_c = learner_consensus_cap.get("ddqn_replay")
        ppod_c = learner_consensus_cap.get("ppo_discrete")
        ppoc_c = learner_consensus_cap.get("ppo_continuous")
        ddqn_ppod_mismatch = (
            round(float(np.mean(np.abs(ddqn_c - ppod_c) > 1e-3)), 4)
            if (ddqn_c is not None and ppod_c is not None) else float("nan")
        )
        ddqn_ppoc_mae = (
            round(float(np.mean(np.abs(ddqn_c - ppoc_c))), 4)
            if (ddqn_c is not None and ppoc_c is not None) else float("nan")
        )
        ppod_ppoc_mae = (
            round(float(np.mean(np.abs(ppod_c - ppoc_c))), 4)
            if (ppod_c is not None and ppoc_c is not None) else float("nan")
        )
        for r in summary_rows:
            if r["regime"] == regime and r["omega"] == omega:
                r["between_ddqn_vs_ppod_mismatch"] = ddqn_ppod_mismatch
                r["between_ddqn_vs_ppoc_mae"] = ddqn_ppoc_mae
                r["between_ppod_vs_ppoc_mae"] = ppod_ppoc_mae

    meta_info = {
        "regime": regime,
        "alpha": float(alpha_reg),
        "beta": float(beta_reg),
        "gamma": float(GAMMA),
        "horizon": int(MAX_WEEKS),
        "grid_size": int(grid_size),
        "grid_axes": "axis 0 = infected I in [0, TOTAL_STUDENTS], axis 1 = community risk c in [0, 1]",
        "dp_slice_t": 0,
        "dp_risk_assumption": "constant persistent risk c_t = c over MAX_WEEKS=15 weeks under gamma=1.0",
        "active_agents": ACTIVE_AGENTS,
        "omegas": omegas,
        "pair_seed": int(pair_seed),
        "n_pairs": int(n_pairs),
        "penult_dtype": "float16 (representation similarity computed in float32 before storage)",
    }
    npz_payload["meta_json"] = np.array(json.dumps(meta_info, indent=2))

    # Save uncompressed .npz so downstream plotting can lazy-load small 2D slices instantly
    npz_path = os.path.join(out_dir, "policy_grids.npz")
    np.savez(npz_path, **npz_payload)

    summary_csv = os.path.join(out_dir, "policy_margins_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    rep_csv = os.path.join(out_dir, "rep_similarity.csv")
    pd.DataFrame(rep_rows).to_csv(rep_csv, index=False)

    vis_audit_csv = os.path.join(out_dir, "visited_state_audit.csv")
    pd.DataFrame(visited_audit_rows).to_csv(vis_audit_csv, index=False)

    print(f"  Saved: {npz_path}")
    print(f"  Saved: {summary_csv}")
    print(f"  Saved: {rep_csv}")
    print(f"  Saved: {vis_audit_csv}")


def _build_learner_summary_row(
    regime, omega, tag, K,
    within_disagree_frac, within_mean_disagree, within_cap_sd,
    match_ub_d, match_myop, mae_ub_c, mae_myop,
    mono_list, bnd, subopt_list, extra=None,
) -> Dict:
    nc_I = [m["rho_u_vs_I_nonconst_only"] for m in mono_list if not np.isnan(m["rho_u_vs_I_nonconst_only"])]
    nc_c = [m["rho_u_vs_c_nonconst_only"] for m in mono_list if not np.isnan(m["rho_u_vs_c_nonconst_only"])]
    row = {
        "regime": regime,
        "omega": omega,
        "agent": tag,
        "n_checkpoints": K,
        "within_seed_disagreement_frac": round(within_disagree_frac, 4) if not np.isnan(within_disagree_frac) else float("nan"),
        "within_seed_mean_disagree_rate": round(within_mean_disagree, 4) if not np.isnan(within_mean_disagree) else float("nan"),
        "within_seed_cap_sd_mean": round(within_cap_sd, 4),
        "match_ub_disc_frac": round(match_ub_d, 4),
        "match_myopic_frac": round(match_myop, 4),
        "mae_vs_ub_cont": round(mae_ub_c, 4),
        "mae_vs_myopic": round(mae_myop, 4),
        "rho_u_vs_I_fixed_c": round(float(np.mean([m["rho_u_vs_I_fixed_c"] for m in mono_list])), 4),
        "rho_u_vs_c_fixed_I": round(float(np.mean([m["rho_u_vs_c_fixed_I"] for m in mono_list])), 4),
        "rho_u_vs_I_nonconst_only": round(float(np.mean(nc_I)), 4) if nc_I else float("nan"),
        "rho_u_vs_c_nonconst_only": round(float(np.mean(nc_c)), 4) if nc_c else float("nan"),
        "frac_constant_I_slices": round(float(np.mean([m["frac_constant_I_slices"] for m in mono_list])), 4),
        "frac_constant_c_slices": round(float(np.mean([m["frac_constant_c_slices"] for m in mono_list])), 4),
        "non_monotone_I_frac": round(float(np.mean([m["non_monotone_I_frac"] for m in mono_list])), 4),
        "non_monotone_c_frac": round(float(np.mean([m["non_monotone_c_frac"] for m in mono_list])), 4),
        "non_monotone_local_frac": round(float(np.mean([m["non_monotone_local_frac"] for m in mono_list])), 4),
        **bnd,
    }
    if subopt_list:
        for k_name in subopt_list[0].keys():
            row[k_name] = round(float(np.mean([s[k_name] for s in subopt_list])), 4)
    if extra:
        row.update(extra)
    return row


def _append_rep_summary_row(rep_rows: List[Dict], regime: str, omega: float,
                            agent: str, component: str, metrics_list: List[Dict]):
    if not metrics_list:
        return
    row = {
        "regime": regime,
        "omega": omega,
        "agent": agent,
        "component": component,
        "n_checkpoints": len(metrics_list),
    }
    keys = [
        "cos_same_action", "cos_diff_action",
        "cos_same_vband", "cos_distant_vband",
        "spearman_cos_vs_vdiff", "frac_same_action_pairs",
    ]
    for k in keys:
        vals = [m[k] for m in metrics_list if not np.isnan(m[k])]
        row[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
        row[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else float("nan")
    rep_rows.append(row)


def main():
    parser = argparse.ArgumentParser(
        description="RQ2 policy structure, margin, visitation, and representation similarity diagnostics."
    )
    parser.add_argument(
        "--regime",
        choices=REGIME_ORDER + ["all"],
        default="all",
        help="Regime to analyze, or 'all' for all 4 regimes.",
    )
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--pair-seed", type=int, default=42)
    parser.add_argument("--n-pairs", type=int, default=10000)
    args = parser.parse_args()

    regimes = REGIME_ORDER if args.regime == "all" else [args.regime]
    for reg in regimes:
        analyze_regime(
            regime=reg,
            results_dir=args.results_dir,
            grid_size=args.grid_size,
            pair_seed=args.pair_seed,
            n_pairs=args.n_pairs,
        )
    print("\nPolicy analysis complete.")


if __name__ == "__main__":
    main()
