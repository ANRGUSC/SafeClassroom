"""
Upper Bound Policy Solver using (i, r, t) State Space

Computes the clairvoyant optimal policy pi*(i, r, t) for a known risk trajectory
via backward induction:
    V_t(i, r) = max_u { R(i, r, u) + gamma * V_{t+1}(i', r_{t+1}) }

Uses the exact same single-step infection transition and cap rule
(min(round(alpha*I*u + beta*r*u^2), u)) as ClassroomGymEnv.

Also provides `compute_validation_references(...)` to compute and cache
(in results/val_refs.json) the held-out validation reference scores:
  - R_const: best fixed discrete rule (u in {0, 50, 100})
  - R_myopic: aligned discrete Myopic heuristic
  - R_ub_discrete / R_ub_continuous: clairvoyant DP ceilings
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from campus_gym.envs.campus_gym_env import ClassroomGymEnv, estimate_infected_students
from config import (
    GAMMA,
    MAX_WEEKS,
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    REGIMES,
    TOTAL_STUDENTS,
    TUNE_PANEL,
    VAL_REFS_FILE,
    VAL_SEEDS,
    get_regime_params,
)


def _vectorized_next_infected(
    I_arr: np.ndarray,
    risk_arr: np.ndarray,
    C_arr: np.ndarray,
    total_students: int,
    alpha: float,
    beta: float,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> np.ndarray:
    """
    Vectorized transition matching ClassroomGymEnv.estimate_infected_students bit-for-bit.
    Uses NumPy round-half-to-even (`np.round`), matching Python `int(round(...))`.
    """
    if exposure_mode == "quadratic":
        comm_term = beta * risk_arr * (C_arr ** 2)
    elif exposure_mode == "linear":
        comm_term = beta * risk_arr * float(total_students) * C_arr
    else:
        raise ValueError(f"Unknown exposure_mode: {exposure_mode!r}")

    val = alpha * I_arr * C_arr + comm_term
    cap_u = np.minimum(np.round(C_arr).astype(np.int64), int(total_students))
    attendee_inf = np.clip(np.round(val).astype(np.int64), 0, cap_u)

    if closure_mode == "reset":
        return attendee_inf
    elif closure_mode == "carryover":
        off_frac = np.maximum(0.0, 1.0 - C_arr / float(total_students))
        carryover_inf = np.maximum(0, np.round(float(carryover_rate) * I_arr * off_frac).astype(np.int64))
        return np.clip(attendee_inf + carryover_inf, 0, int(total_students))
    else:
        raise ValueError(f"Unknown closure_mode: {closure_mode!r}")


def argmax_smallest_tie(values: np.ndarray, axis: int = -1, decimals: int = 9):
    """
    Return the first index of the maximum of np.round(values, decimals) along
    `axis`. With candidate occupancies in strictly ascending order, exact
    equal-reward ties (up to floating-point rounding noise) deterministically
    select the smallest occupancy. Unrounded `values` should still be used for
    value backups.
    """
    return np.argmax(np.round(np.asarray(values, dtype=np.float64), decimals), axis=axis)


# =============================================================================
# UPPER BOUND SOLVER (i, r, t)
# =============================================================================

class UpperBoundSolver:
    """
    Compute optimal policy pi*(i, r, t) for a known risk trajectory.

    Uses backward induction over the full (i, r, t) state space:
        V_t(i, r) = max_c { R(i, r, c) + gamma * V_{t+1}(i', r_{t+1}) }

    Tie-breaking rule: candidate capacities are ordered strictly ascending
    ([0, 50, 100] or [0, 1, ..., N]); `np.argmax` deterministically selects the
    smallest capacity on exact equal-reward ties (matching Myopic).
    """

    def __init__(
        self,
        env: ClassroomGymEnv,
        n_infected_bins: int = 101,
        n_risk_bins: int = 101,
        gamma: float = GAMMA,
    ):
        """Initialize solver from environment."""
        self.env = env

        # Extract parameters
        self.total_students = int(env.total_students)
        self.omega = float(env.omega)
        self.horizon = int(env.max_weeks)
        self.alpha = float(env.current_alpha)
        self.beta = float(env.current_beta)
        self.gamma = float(gamma)
        self.risk_pattern = list(env.risk_pattern)
        self.closure_mode = str(getattr(env, "closure_mode", "reset"))
        self.carryover_rate = float(getattr(env, "carryover_rate", 0.30))
        self.exposure_mode = str(getattr(env, "exposure_mode", "quadratic"))

        # Action space
        self.use_continuous_actions = bool(env.use_continuous_actions)
        if self.use_continuous_actions:
            self.max_capacity = float(env.total_students)
        else:
            self.capacity_options = list(env.capacity_options)

        # Discretization (defaults 101x101 match evaluate.py)
        self.n_infected_bins = int(n_infected_bins)
        self.n_risk_bins = int(n_risk_bins)
        self.infected_vals = np.linspace(0, self.total_students, self.n_infected_bins)
        self.risk_vals = np.linspace(0, 1, self.n_risk_bins)

        # Results: V[t, i_idx, r_idx] and policy[t, i_idx, r_idx] for (I, r) grids,
        # plus exact unquantized-risk trajectory tables V_traj[t, i_idx], policy_traj[t, i_idx].
        self.V = None
        self.policy = None
        self.V_traj = None
        self.policy_traj = None

    def _get_infected_index(self, infected: float) -> int:
        idx = int(round(infected * (self.n_infected_bins - 1) / self.total_students))
        return int(np.clip(idx, 0, self.n_infected_bins - 1))

    def _get_risk_index(self, risk: float) -> int:
        idx = int(round(risk * (self.n_risk_bins - 1)))
        return int(np.clip(idx, 0, self.n_risk_bins - 1))

    def _interpolate_value(self, t: int, infected: float, r_idx: int) -> float:
        """Interpolate V for continuous infected value."""
        idx_float = infected * (self.n_infected_bins - 1) / self.total_students
        idx_float = np.clip(idx_float, 0, self.n_infected_bins - 1)

        idx_low = int(np.floor(idx_float))
        idx_high = min(idx_low + 1, self.n_infected_bins - 1)

        if idx_low == idx_high:
            return float(self.V[t, idx_low, r_idx])

        frac = idx_float - idx_low
        return float((1.0 - frac) * self.V[t, idx_low, r_idx] + frac * self.V[t, idx_high, r_idx])

    def _simulate_step(self, infected: float, risk: float, capacity: float) -> Tuple[float, float]:
        """Simulate one step using the exact same transition & cap rule as ClassroomGymEnv."""
        cap_int = int(round(capacity))
        next_infected = estimate_infected_students(
            infected, cap_int, risk, self.total_students, self.alpha, self.beta,
            closure_mode=self.closure_mode,
            carryover_rate=self.carryover_rate,
            exposure_mode=self.exposure_mode,
        )
        reward = float(self.omega * cap_int - (1.0 - self.omega) * next_infected)
        return float(next_infected), reward

    def _compute_q_value(self, t: int, infected: float, r_idx: int, capacity: float) -> float:
        """Compute Q_t(i, r, c) = R(i, r, c) + gamma * V_{t+1}(i', r_{t+1})."""
        risk = float(self.risk_vals[r_idx])
        next_infected, reward = self._simulate_step(infected, risk, capacity)

        if t + 1 >= self.horizon:
            return reward

        next_risk = self.risk_pattern[t + 1]
        next_r_idx = self._get_risk_index(next_risk)
        future_value = self._interpolate_value(t + 1, next_infected, next_r_idx)
        return float(reward + self.gamma * future_value)

    def _optimize_capacity(self, t: int, infected: float, r_idx: int) -> Tuple[float, float]:
        """
        Find optimal capacity via vectorized grid search using the exact
        env transition rule (supporting closure_mode and exposure_mode).
        Ties break toward the smallest capacity (`np.argmax` over ascending cs).
        """
        if self.use_continuous_actions:
            cs = np.arange(int(self.max_capacity) + 1, dtype=np.float64)
        else:
            cs = np.asarray(self.capacity_options, dtype=np.float64)

        risk = float(self.risk_vals[r_idx])
        next_inf = _vectorized_next_infected(
            float(infected), risk, cs, self.total_students, self.alpha, self.beta,
            closure_mode=self.closure_mode,
            carryover_rate=self.carryover_rate,
            exposure_mode=self.exposure_mode,
        )
        rewards = self.omega * cs - (1.0 - self.omega) * next_inf

        if t + 1 >= self.horizon:
            qs = rewards
        else:
            if self.V_traj is not None:
                V_col = self.V_traj[t + 1]
            else:
                next_risk = self.risk_pattern[t + 1]
                next_r_idx = self._get_risk_index(next_risk)
                V_col = self.V[t + 1, :, next_r_idx]

            idx_float = next_inf.astype(np.float64) * (self.n_infected_bins - 1) / self.total_students
            idx_float = np.clip(idx_float, 0, self.n_infected_bins - 1)
            idx_low = np.floor(idx_float).astype(np.int64)
            idx_high = np.minimum(idx_low + 1, self.n_infected_bins - 1)
            frac = idx_float - idx_low
            future_vals = (1.0 - frac) * V_col[idx_low] + frac * V_col[idx_high]
            qs = rewards + self.gamma * future_vals

        best = int(argmax_smallest_tie(qs, axis=0))
        return float(cs[best]), float(qs[best])

    def solve(self, verbose: bool = True) -> Dict:
        """Solve via backward induction over (i, r, t)."""
        T = self.horizon
        n_inf = self.n_infected_bins
        n_risk = self.n_risk_bins

        if verbose:
            print("=" * 65)
            print("UPPER BOUND SOLVER (i, r, t)")
            print("=" * 65)
            print(f"Environment: total_students={self.total_students}, T={T}, gamma={self.gamma}")
            print(f"Parameters: alpha={self.alpha}, beta={self.beta}, omega={self.omega}")
            print(f"Modes: closure={self.closure_mode} (rho={self.carryover_rate}), exposure={self.exposure_mode}")
            print(f"Actions: {'integer [0..N]' if self.use_continuous_actions else self.capacity_options}")
            print(f"State space: {n_inf} infected x {n_risk} risk x {T} time")
            print()

        self.V = np.zeros((T + 1, n_inf, n_risk))
        self.policy = np.zeros((T, n_inf, n_risk))
        self.V_traj = np.zeros((T + 1, n_inf))
        self.policy_traj = np.zeros((T, n_inf))

        start_time = time.time()

        # Vectorized precomputation of transitions & rewards across (n_inf, n_risk, n_cap)
        if self.use_continuous_actions:
            cs = np.arange(int(self.max_capacity) + 1, dtype=np.float64)
        else:
            cs = np.asarray(self.capacity_options, dtype=np.float64)

        I_grid = self.infected_vals[:, None, None]
        R_grid = self.risk_vals[None, :, None]
        C_grid = cs[None, None, :]

        next_inf = _vectorized_next_infected(
            I_grid, R_grid, C_grid, self.total_students, self.alpha, self.beta,
            closure_mode=self.closure_mode,
            carryover_rate=self.carryover_rate,
            exposure_mode=self.exposure_mode,
        )
        rewards = self.omega * C_grid - (1.0 - self.omega) * next_inf

        idx_float = np.clip(
            next_inf.astype(np.float64) * (n_inf - 1) / self.total_students,
            0.0, n_inf - 1,
        )
        idx_low = np.floor(idx_float).astype(np.int64)
        idx_high = np.minimum(idx_low + 1, n_inf - 1)
        frac = idx_float - idx_low

        # Exact 1D trajectory backward induction using unquantized risk_pattern[t]
        I_vec = self.infected_vals[:, None]       # (n_inf, 1)
        C_vec = cs[None, :]                       # (1, n_cap)

        for t in range(T - 1, -1, -1):
            current_risk = float(self.risk_pattern[t])

            # 1) Exact trajectory solve at unquantized r_t (zero risk-bin snap error)
            ni_1d = _vectorized_next_infected(
                I_vec, current_risk, C_vec, self.total_students, self.alpha, self.beta,
                closure_mode=self.closure_mode,
                carryover_rate=self.carryover_rate,
                exposure_mode=self.exposure_mode,
            )
            rew_1d = self.omega * C_vec - (1.0 - self.omega) * ni_1d
            if t + 1 >= T:
                qs_1d = rew_1d
            else:
                idxf_1d = np.clip(ni_1d.astype(np.float64) * (n_inf - 1) / self.total_students, 0.0, n_inf - 1)
                il_1d = np.floor(idxf_1d).astype(np.int64)
                ih_1d = np.minimum(il_1d + 1, n_inf - 1)
                fr_1d = idxf_1d - il_1d
                V_next_1d = self.V_traj[t + 1]
                fut_1d = (1.0 - fr_1d) * V_next_1d[il_1d] + fr_1d * V_next_1d[ih_1d]
                qs_1d = rew_1d + self.gamma * fut_1d
            best_1d = argmax_smallest_tie(qs_1d, axis=1)
            self.V_traj[t] = qs_1d[np.arange(n_inf), best_1d]
            self.policy_traj[t] = cs[best_1d]

            # 2) Full (I, r) grid solve for policy heatmaps & monotonicity
            if t + 1 >= T:
                qs = rewards
            else:
                V_col = self.V_traj[t + 1]
                future_vals = (1.0 - frac) * V_col[idx_low] + frac * V_col[idx_high]
                qs = rewards + self.gamma * future_vals

            best_idx = argmax_smallest_tie(qs, axis=2)
            self.V[t] = np.take_along_axis(qs, best_idx[:, :, None], axis=2)[:, :, 0]
            self.policy[t] = cs[best_idx]

            if verbose:
                avg_v = self.V_traj[t].mean()
                print(f"  t={t}: r_t={current_risk:.3f}, avg V_traj(., t)={avg_v:.2f}")

        elapsed = time.time() - start_time

        if verbose:
            print(f"\nSolve time: {elapsed:.2f}s")
            i20_idx = self._get_infected_index(20)
            r0_idx = self._get_risk_index(self.risk_pattern[0])
            print(f"Optimal V*(i=20, r=r_0, t=0) = {self.V[0, i20_idx, r0_idx]:.2f}")

        return {"policy": self.policy, "V": self.V, "time": elapsed}

    def get_optimal_capacity(self, t: int, infected: float, risk: float) -> float:
        """Get optimal capacity for state (i, r, t). Uses exact unquantized-risk
        trajectory policy when queried on the trajectory's actual risk r_t."""
        i_idx = self._get_infected_index(infected)
        if (
            self.policy_traj is not None
            and 0 <= t < len(self.risk_pattern)
            and abs(float(risk) - float(self.risk_pattern[t])) < 1e-6
        ):
            return float(self.policy_traj[t, i_idx])
        r_idx = self._get_risk_index(risk)
        return float(self.policy[t, i_idx, r_idx])

    def simulate_with_env(self, seed: int = None, initial_infected: Optional[int] = None) -> Dict:
        """Simulate using the environment with optimal policy."""
        obs, _ = self.env.reset(seed=seed, initial_infected=initial_infected)

        weeks, risks, infected_list, capacities, rewards = [], [], [], [], []
        terminated = False

        while not terminated:
            t = self.env.current_week
            infected = float(self.env.current_infected)
            risk = self.env._get_risk()
            capacity = self.get_optimal_capacity(t, infected, risk)

            weeks.append(t)
            risks.append(risk)
            infected_list.append(infected)
            capacities.append(capacity)

            if self.use_continuous_actions:
                action = np.array([capacity / self.total_students], dtype=np.float32)
            else:
                action = int(np.argmin([abs(c - capacity) for c in self.capacity_options]))

            obs, reward, terminated, _, info = self.env.step(action)
            rewards.append(reward)

        return {
            "weeks": weeks,
            "risks": risks,
            "infected": infected_list,
            "capacities": capacities,
            "rewards": rewards,
            "total_reward": float(sum(rewards)),
        }

    def get_policy_at_time(self, t: int) -> np.ndarray:
        return self.policy[t, :, :]

    def get_aggregated_policy(self, method: str = "mean") -> np.ndarray:
        if method == "mean":
            return self.policy.mean(axis=0)
        elif method == "first":
            return self.policy[0, :, :]
        elif method == "last":
            return self.policy[-1, :, :]
        elif method == "trajectory":
            weighted = np.zeros((self.n_infected_bins, self.n_risk_bins))
            counts = np.zeros(self.n_risk_bins)
            for t in range(self.horizon):
                r_idx = self._get_risk_index(self.risk_pattern[t])
                weighted[:, r_idx] += self.policy[t, :, r_idx]
                counts[r_idx] += 1
            for r_idx in range(self.n_risk_bins):
                if counts[r_idx] > 0:
                    weighted[:, r_idx] /= counts[r_idx]
                else:
                    visited = np.where(counts > 0)[0]
                    if len(visited) > 0:
                        nearest = visited[np.argmin(np.abs(visited - r_idx))]
                        weighted[:, r_idx] = weighted[:, nearest]
            return weighted
        else:
            raise ValueError(f"Unknown method: {method}")


# =============================================================================
# ALIGNED MYOPIC & ROLLING-HORIZON DP HELPERS
# =============================================================================

def myopic_select_discrete_action(infected: float, risk: float, omega: float,
                                  alpha: float, beta: float,
                                  capacity_options: List[int],
                                  total_students: int = TOTAL_STUDENTS,
                                  closure_mode: str = "reset",
                                  carryover_rate: float = 0.30,
                                  exposure_mode: str = "quadratic") -> int:
    """
    Greedy one-step myopic policy aligned with ClassroomGymEnv transition & cap.
    Ties break strictly toward the smaller capacity (ascending capacity_options).
    """
    vals = np.array([
        omega * cap - (1.0 - omega) * estimate_infected_students(
            infected, cap, risk, total_students, alpha, beta,
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )
        for cap in capacity_options
    ], dtype=np.float64)
    return int(argmax_smallest_tie(vals, axis=0))


def myopic_select_capacity(
    infected: float,
    risk: float,
    omega: float,
    alpha: float,
    beta: float,
    total_students: int = TOTAL_STUDENTS,
    use_continuous_actions: bool = False,
    capacity_options: Optional[List[int]] = None,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> float:
    """
    Greedy one-step myopic capacity selection for either three-level U_3 or
    integer-resolution U_any = {0, ..., N}. Ties break toward the smallest capacity.
    """
    if use_continuous_actions:
        cs = np.arange(int(total_students) + 1, dtype=np.float64)
    else:
        if capacity_options is None:
            capacity_options = sorted(set(
                int(c) for c in np.round(np.linspace(0, total_students, NUM_ACTION_LEVELS)).astype(int)
            ))
        cs = np.asarray(capacity_options, dtype=np.float64)

    next_inf = _vectorized_next_infected(
        float(infected), float(risk), cs, int(total_students), float(alpha), float(beta),
        closure_mode=closure_mode,
        carryover_rate=carryover_rate,
        exposure_mode=exposure_mode,
    )
    rewards = float(omega) * cs - (1.0 - float(omega)) * next_inf
    return float(cs[int(argmax_smallest_tie(rewards, axis=0))])


def solve_rolling_horizon_step(
    infected: float,
    current_risk: float,
    horizon: int,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = GAMMA,
    total_students: int = TOTAL_STUDENTS,
    use_continuous_actions: bool = False,
    capacity_options: Optional[List[int]] = None,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> Tuple[float, float]:
    """
    Current-information rolling-horizon DP step with lookahead H = max(1, int(horizon)).

    Holds observed ``current_risk`` constant over the next H weeks with zero
    terminal value (V_H = 0), solves exact backward induction on the integer
    infection lattice {0, ..., N}, and returns (optimal_first_capacity, Q_0*).

    When horizon == 1, future value is identically zero, so this reduces
    bit-for-bit to ``myopic_select_capacity`` under the same ascending-capacity
    tie-break rule.
    """
    H = max(1, int(horizon))
    N = int(total_students)
    if use_continuous_actions:
        cs = np.arange(N + 1, dtype=np.float64)
    else:
        if capacity_options is None:
            capacity_options = sorted(set(
                int(c) for c in np.round(np.linspace(0, N, NUM_ACTION_LEVELS)).astype(int)
            ))
        cs = np.asarray(capacity_options, dtype=np.float64)

    r_const = float(current_risk)
    om = float(omega)
    gam = float(gamma)

    if H == 1:
        ni_0 = _vectorized_next_infected(
            float(infected), r_const, cs, N, float(alpha), float(beta),
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )
        qs_0 = om * cs - (1.0 - om) * ni_0
        best = int(argmax_smallest_tie(qs_0, axis=0))
        return float(cs[best]), float(qs_0[best])

    # Precompute 1-step transition table on integer lattice {0, ..., N} x cs once
    I_vec = np.arange(N + 1, dtype=np.float64)[:, None]  # (N+1, 1)
    C_vec = cs[None, :]                                   # (1, n_cap)
    ni_table = _vectorized_next_infected(
        I_vec, r_const, C_vec, N, float(alpha), float(beta),
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )
    rew_table = om * C_vec - (1.0 - om) * ni_table

    # Backward induction for steps H-1 down to 1 (zero terminal value at step H)
    V_next = np.zeros(N + 1, dtype=np.float64)
    for step_idx in range(H - 1, 0, -1):
        qs = rew_table if step_idx == H - 1 else (rew_table + gam * V_next[ni_table])
        V_next = np.max(qs, axis=1)

    # First step at actual current infected count
    ni_0 = _vectorized_next_infected(
        float(infected), r_const, cs, N, float(alpha), float(beta),
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )
    rew_0 = om * cs - (1.0 - om) * ni_0
    qs_0 = rew_0 + gam * V_next[ni_0]
    best = int(argmax_smallest_tie(qs_0, axis=0))
    return float(cs[best]), float(qs_0[best])


def _rollout_constant(omega: float, alpha: float, beta: float, action_idx: int,
                      seeds: List[int], closure_mode: str = "reset",
                      carryover_rate: float = 0.30, exposure_mode: str = "quadratic") -> float:
    rewards = []
    for seed in seeds:
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS,
            max_weeks=MAX_WEEKS,
            use_discrete_state=False,
            use_continuous_actions=False,
            num_action_levels=NUM_ACTION_LEVELS,
            omega=omega,
            alpha=alpha,
            beta=beta,
            seed=seed,
            mode="eval",
            eval_risk_type="sinusoidal",
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )
        env.reset(seed=seed)
        done = False
        ep_r = 0.0
        while not done:
            _, r, term, trunc, _ = env.step(action_idx)
            done = term or trunc
            ep_r += r
        rewards.append(ep_r)
    return float(np.mean(rewards))


def _rollout_myopic_discrete(omega: float, alpha: float, beta: float,
                             seeds: List[int], closure_mode: str = "reset",
                             carryover_rate: float = 0.30, exposure_mode: str = "quadratic") -> float:
    rewards = []
    for seed in seeds:
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS,
            max_weeks=MAX_WEEKS,
            use_discrete_state=False,
            use_continuous_actions=False,
            num_action_levels=NUM_ACTION_LEVELS,
            omega=omega,
            alpha=alpha,
            beta=beta,
            seed=seed,
            mode="eval",
            eval_risk_type="sinusoidal",
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )
        obs, _ = env.reset(seed=seed)
        done = False
        ep_r = 0.0
        while not done:
            a = myopic_select_discrete_action(
                float(obs[0]), float(obs[1]), omega, alpha, beta,
                env.capacity_options, env.total_students,
                closure_mode=closure_mode, carryover_rate=carryover_rate,
                exposure_mode=exposure_mode,
            )
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            ep_r += r
        rewards.append(ep_r)
    return float(np.mean(rewards))


def _rollout_ub(omega: float, alpha: float, beta: float, seeds: List[int],
                gamma: float, use_continuous_actions: bool,
                n_infected_bins: int = 101, n_risk_bins: int = 101,
                closure_mode: str = "reset", carryover_rate: float = 0.30,
                exposure_mode: str = "quadratic") -> float:
    rewards = []
    for seed in seeds:
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS,
            max_weeks=MAX_WEEKS,
            use_discrete_state=False,
            use_continuous_actions=use_continuous_actions,
            num_action_levels=NUM_ACTION_LEVELS,
            omega=omega,
            alpha=alpha,
            beta=beta,
            seed=seed,
            mode="eval",
            eval_risk_type="sinusoidal",
            closure_mode=closure_mode,
            carryover_rate=carryover_rate,
            exposure_mode=exposure_mode,
        )
        env.reset(seed=seed)
        solver = UpperBoundSolver(
            env,
            n_infected_bins=n_infected_bins,
            n_risk_bins=n_risk_bins,
            gamma=gamma,
        )
        solver.solve(verbose=False)
        traj = solver.simulate_with_env(seed=seed)
        rewards.append(traj["total_reward"])
    return float(np.mean(rewards))


def _val_ref_key(regime: str, omega: float, gamma: float, val_seeds: List[int],
                 closure_mode: str = "reset", carryover_rate: float = 0.30,
                 exposure_mode: str = "quadratic") -> str:
    base = f"{regime}|omega={omega:.3f}|gamma={gamma:.3f}|seeds={val_seeds[0]}..{val_seeds[-1]}({len(val_seeds)})"
    if closure_mode == "reset" and exposure_mode == "quadratic":
        return base
    return f"{base}|cm={closure_mode}({carryover_rate:.2f})|em={exposure_mode}"


def compute_validation_references(
    regime: str,
    omega: float,
    val_seeds: Optional[List[int]] = None,
    gamma: float = GAMMA,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    cache_path: str = VAL_REFS_FILE,
    force_recompute: bool = False,
    n_infected_bins: int = 101,
    n_risk_bins: int = 101,
    closure_mode: str = "reset",
    carryover_rate: float = 0.30,
    exposure_mode: str = "quadratic",
) -> Dict:
    """
    Compute and cache held-out validation reference scores on VAL_SEEDS:
      - R_const: best mean validation reward among fixed discrete rules (u in {0, 50, 100})
      - R_myopic: mean validation reward of aligned discrete Myopic
      - R_ub_discrete: mean validation reward of discrete DP UpperBoundSolver
      - R_ub_continuous: mean validation reward of continuous DP UpperBoundSolver
      - R_ub: alias for R_ub_discrete (primary denominator for discrete agents)
    """
    if val_seeds is None:
        val_seeds = list(VAL_SEEDS)
    if alpha is None or beta is None:
        alpha, beta = get_regime_params(regime, TOTAL_STUDENTS)

    key = _val_ref_key(
        regime, omega, gamma, val_seeds,
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )

    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    if not force_recompute and key in cache:
        return cache[key]

    # Constant discrete policies
    cap_options = sorted(set(
        int(c) for c in np.round(np.linspace(0, TOTAL_STUDENTS, NUM_ACTION_LEVELS)).astype(int)
    ))
    const_rewards = {}
    for idx, cap in enumerate(cap_options):
        const_rewards[str(cap)] = _rollout_constant(
            omega, alpha, beta, idx, val_seeds,
            closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
        )

    best_const_cap = max(const_rewards, key=lambda k: const_rewards[k])
    r_const = float(const_rewards[best_const_cap])

    r_myopic = _rollout_myopic_discrete(
        omega, alpha, beta, val_seeds,
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )
    r_ub_discrete = _rollout_ub(
        omega, alpha, beta, val_seeds, gamma=gamma, use_continuous_actions=False,
        n_infected_bins=n_infected_bins, n_risk_bins=n_risk_bins,
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )
    r_ub_continuous = _rollout_ub(
        omega, alpha, beta, val_seeds, gamma=gamma, use_continuous_actions=True,
        n_infected_bins=n_infected_bins, n_risk_bins=n_risk_bins,
        closure_mode=closure_mode, carryover_rate=carryover_rate, exposure_mode=exposure_mode,
    )

    entry = {
        "regime": regime,
        "omega": float(omega),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "n_val_seeds": len(val_seeds),
        "val_seeds_first": int(val_seeds[0]),
        "val_seeds_last": int(val_seeds[-1]),
        "const_rewards": const_rewards,
        "best_const_capacity": int(best_const_cap),
        "R_const": r_const,
        "R_myopic": r_myopic,
        "R_ub_discrete": r_ub_discrete,
        "R_ub_continuous": r_ub_continuous,
        "R_ub": r_ub_discrete,
        "margin_discrete": float(r_ub_discrete - r_const),
        "margin_continuous": float(r_ub_continuous - r_const),
        "near_trivial_discrete": bool((r_ub_discrete - r_const) <= 1e-6),
    }

    cache[key] = entry
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)

    return entry


def compute_all_validation_references(
    cells: Optional[List[Tuple[str, float]]] = None,
    val_seeds: Optional[List[int]] = None,
    gamma: float = GAMMA,
    cache_path: str = VAL_REFS_FILE,
    force_recompute: bool = False,
    verbose: bool = True,
) -> Dict[Tuple[str, float], Dict]:
    """Compute/load validation references for a list of (regime, omega) cells."""
    if cells is None:
        cells = list(TUNE_PANEL) + [("low_community", w) for w in [0.2, 0.4, 0.6]]
    if val_seeds is None:
        val_seeds = list(VAL_SEEDS)

    results = {}
    if verbose:
        print(f"Computing/loading validation references ({len(cells)} cells, {len(val_seeds)} VAL_SEEDS, gamma={gamma})...")
        print(f"{'Regime':<18} {'omega':>5} {'R_const':>10} {'best_u':>6} {'R_myopic':>10} {'R_ub_disc':>10} {'R_ub_cont':>10} {'UB_d-Const':>11}")
        print("-" * 88)

    for regime, omega in cells:
        ref = compute_validation_references(
            regime=regime,
            omega=omega,
            val_seeds=val_seeds,
            gamma=gamma,
            cache_path=cache_path,
            force_recompute=force_recompute,
        )
        results[(regime, omega)] = ref
        if verbose:
            flag = " [TRIVIAL]" if ref["near_trivial_discrete"] else ""
            print(
                f"{regime:<18} {omega:>5.1f} {ref['R_const']:>10.2f} {ref['best_const_capacity']:>6d} "
                f"{ref['R_myopic']:>10.2f} {ref['R_ub_discrete']:>10.2f} {ref['R_ub_continuous']:>10.2f} "
                f"{ref['margin_discrete']:>11.2f}{flag}"
            )
    return results


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_policy_at_times(solver: UpperBoundSolver, times: List[int], omega: float,
                         output_dir: str = "upper_bound_results"):
    import matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)
    n_times = len(times)
    fig, axes = plt.subplots(1, n_times, figsize=(5 * n_times, 5))
    if n_times == 1:
        axes = [axes]

    for idx, t in enumerate(times):
        ax = axes[idx]
        policy_ir = solver.get_policy_at_time(t)
        im = ax.imshow(policy_ir, extent=[0, 1, 0, solver.total_students],
                       origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100)
        current_risk = solver.risk_pattern[t]
        ax.axvline(x=current_risk, color="red", linestyle="--", lw=2, label=f"r_{t}={current_risk:.2f}")
        ax.set_xlabel("Risk (r)", fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Infected (i)", fontweight="bold")
        ax.set_title(f"t={t}, r_t={current_risk:.2f}", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        plt.colorbar(im, ax=ax, label="Capacity c*")

    plt.suptitle(f"Policy pi*(i, r, t) at Different Time Steps (omega={omega})", fontweight="bold", y=1.02)
    plt.tight_layout()
    filepath = os.path.join(output_dir, f"policy_at_times_omega_{omega}.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filepath}")


def plot_all_omega(omega_values: List[float], output_dir: str = "upper_bound_results",
                   seed: int = 10000):
    import matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)
    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 10))
    axes1 = axes1.flatten()
    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))
    axes2 = axes2.flatten()

    results = {}
    for idx, omega in enumerate(omega_values):
        print(f"\nSolving for omega = {omega}...")
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS, max_weeks=MAX_WEEKS,
            use_discrete_state=False, use_continuous_actions=True,
            omega=omega, mode="eval", seed=seed
        )
        env.reset(seed=seed)
        solver = UpperBoundSolver(env, n_infected_bins=101, n_risk_bins=101, gamma=GAMMA)
        solver.solve(verbose=False)
        traj = solver.simulate_with_env(seed=seed)
        results[omega] = {"solver": solver, "traj": traj}

        ax1 = axes1[idx]
        policy_agg = solver.get_aggregated_policy(method="trajectory")
        im1 = ax1.imshow(policy_agg, extent=[0, 1, 0, 100],
                         origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=100)
        X, Y = np.meshgrid(np.linspace(0, 1, solver.n_risk_bins),
                           np.linspace(0, 100, solver.n_infected_bins))
        ax1.contour(X, Y, policy_agg, levels=[25, 50, 75], colors="white", linewidths=1)
        for t in range(solver.horizon):
            ax1.axvline(x=solver.risk_pattern[t], color="red", alpha=0.3, lw=1)
        ax1.set_title(f"omega={omega}, R={traj['total_reward']:.1f}", fontweight="bold")
        ax1.set_xlabel("Risk")
        if idx % 3 == 0:
            ax1.set_ylabel("Infected")

        ax2 = axes2[idx]
        weeks = np.array(traj["weeks"])
        width = 0.35
        ax2.bar(weeks - width / 2, traj["infected"], width, label="Infected", color="#e74c3c", alpha=0.8)
        ax2.bar(weeks + width / 2, traj["capacities"], width, label="Capacity", color="#3498db", alpha=0.8)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(weeks, traj["risks"], "g-o", lw=2, ms=5, label="Risk")
        ax2_twin.fill_between(weeks, 0, traj["risks"], alpha=0.15, color="green")
        ax2_twin.set_ylim(0, 1.15)
        ax2_twin.set_ylabel("Risk", color="green")
        ax2.set_xlabel("Week")
        ax2.set_ylabel("Count")
        ax2.set_title(f"omega={omega}, R={traj['total_reward']:.1f}", fontweight="bold")
        ax2.set_ylim(0, 110)
        ax2.set_xticks(weeks)
        if idx == 0:
            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    fig1.subplots_adjust(right=0.9)
    cbar1 = fig1.colorbar(im1, cax=fig1.add_axes([0.92, 0.15, 0.02, 0.7]))
    cbar1.set_label("Capacity c*")
    fig1.suptitle("Upper Bound Policy pi*(i, r) - Aggregated over Time", fontweight="bold", y=1.02)
    fig1.savefig(os.path.join(output_dir, "upper_bound_policies_ir.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    fig2.suptitle("Trajectories under Upper Bound Policy (Perfect Foresight)", fontweight="bold", y=1.02)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, "upper_bound_trajectories.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)
    return results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upper Bound DP solver & validation reference cache.")
    parser.add_argument("--val-refs", action="store_true",
                        help="Compute and cache results/val_refs.json for tuning panel + low_community.")
    parser.add_argument("--include-severe", action="store_true",
                        help="Also include severe regime in --val-refs.")
    parser.add_argument("--force", action="store_true",
                        help="Force recomputation of cached validation references.")
    args = parser.parse_args()

    if args.val_refs:
        cells = list(TUNE_PANEL) + [("low_community", w) for w in [0.2, 0.4, 0.6]]
        if args.include_severe:
            cells += [("severe", w) for w in [0.2, 0.4, 0.6]]
        compute_all_validation_references(cells=cells, force_recompute=args.force)
    else:
        env = ClassroomGymEnv(
            total_students=TOTAL_STUDENTS, max_weeks=MAX_WEEKS,
            use_discrete_state=False, use_continuous_actions=True,
            omega=0.4, mode="eval", seed=10000
        )
        env.reset(seed=10000)
        solver = UpperBoundSolver(env, n_infected_bins=101, n_risk_bins=101, gamma=GAMMA)
        solver.solve(verbose=True)
        traj = solver.simulate_with_env(seed=10000)
        print(f"\nTrajectory total reward: {traj['total_reward']:.2f}")
