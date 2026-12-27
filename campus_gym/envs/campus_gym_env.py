import os
import logging
import gymnasium as gym
from gymnasium.spaces import Discrete, MultiDiscrete, Box
import numpy as np

try:
    from config import (
        TOTAL_STUDENTS as DEFAULT_TOTAL_STUDENTS,
        MAX_WEEKS as DEFAULT_MAX_WEEKS,
        NUM_ACTION_LEVELS as DEFAULT_NUM_ACTION_LEVELS,
        FIXED_ALPHA as DEFAULT_FIXED_ALPHA,
        FIXED_BETA as DEFAULT_FIXED_BETA,
    )
except ImportError:
    DEFAULT_TOTAL_STUDENTS = 100
    DEFAULT_MAX_WEEKS = 15
    DEFAULT_NUM_ACTION_LEVELS = 3
    DEFAULT_FIXED_ALPHA = 0.005
    DEFAULT_FIXED_BETA = 0.01

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def get_discrete_value(x, max_val, num_levels):
    """Stable discretization without float jitter."""
    if max_val <= 0 or num_levels <= 1:
        return 0
    x = np.clip(float(x), 0, max_val)
    level = int(np.floor((x / max_val) * (num_levels - 1)))
    return np.clip(level, 0, num_levels - 1)


def estimate_infected_students(current_infected, allowed_students, community_risk,
                               total_students, alpha, beta,
                               closure_mode="reset", carryover_rate=0.30,
                               exposure_mode="quadratic"):
    """
    Calculate the number of infected students for the coming week.

    Rounding convention: Python ``int(round(...))`` (round-half-to-even), matching
    NumPy ``np.round(...)`` used in vectorized dynamic programming.

    Parameters
    ----------
    closure_mode : {"reset", "carryover"}, default "reset"
        - "reset" (Eq. 1): full weekly reset of non-attending cases;
          I_{t+1} = min(round(alpha * I_t * u_t + comm_term), u_t).
        - "carryover": enrolled cohort retains off-campus persistence at rate
          ``carryover_rate`` among the non-attending fraction (1 - u_t / N),
          so closing (u_t = 0) yields round(carryover_rate * I_t) instead of 0,
          while full attendance (u_t = N) matches "reset" identically.
    carryover_rate : float, default 0.30
        Fraction of off-campus infected students remaining infectious into week t+1
        when closure_mode == "carryover".
    exposure_mode : {"quadratic", "linear"}, default "quadratic"
        - "quadratic" (Eq. 1): comm_term = beta * r_t * u_t^2.
        - "linear": comm_term = beta * r_t * N * u_t (matches quadratic at u_t = N,
          doubles community exposure at u_t = N/2).
    """
    if exposure_mode == "quadratic":
        comm_term = beta * community_risk * (allowed_students ** 2)
    elif exposure_mode == "linear":
        comm_term = beta * community_risk * total_students * allowed_students
    else:
        raise ValueError(f"Unknown exposure_mode: {exposure_mode!r}. Use 'quadratic' or 'linear'.")

    val = (alpha * current_infected * allowed_students) + comm_term
    cap_u = min(int(round(allowed_students)), int(total_students))
    attendee_inf = int(max(0, min(int(round(val)), cap_u)))

    if closure_mode == "reset":
        return attendee_inf
    elif closure_mode == "carryover":
        off_campus_frac = max(0.0, 1.0 - float(allowed_students) / float(total_students))
        carryover_inf = int(max(0, int(round(float(carryover_rate) * float(current_infected) * off_campus_frac))))
        return int(max(0, min(attendee_inf + carryover_inf, int(total_students))))
    else:
        raise ValueError(f"Unknown closure_mode: {closure_mode!r}. Use 'reset' or 'carryover'.")


# --------------------------------------------------
# Classroom Environment
# --------------------------------------------------

class ClassroomGymEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    # Perturbation level presets: maps level name to noise std dev (fraction of infected count)
    PERTURBATION_PRESETS = {
        "none": 0.0,      # No noise
        "low": 0.25,      # 25% noise std dev
        "moderate": 0.5,  # 50% noise std dev
        "high": 0.75,     # 75% noise std dev
        "severe": 1.0,    # 100% noise std dev
    }

    def __init__(
            self,
            total_students=DEFAULT_TOTAL_STUDENTS,
            max_weeks=DEFAULT_MAX_WEEKS,
            use_discrete_state=True,
            use_continuous_actions=False,
            num_action_levels=DEFAULT_NUM_ACTION_LEVELS,
            num_discrete_levels=10,
            omega=0.4,
            # Explicit scenario parameters (take precedence over fixed_alpha/fixed_beta)
            alpha=None,
            beta=None,
            # Legacy parameter names (default to config.FIXED_ALPHA / FIXED_BETA)
            fixed_alpha=None,
            fixed_beta=None,
            # Legacy unused randomization ranges kept for API compatibility
            alpha_range=(0.002, 0.008),
            beta_range=(0.005, 0.015),
            seed=123,
            community_risk_data_file=None,
            risk_sequence=None,
            mode="train",
            perturbation_level="low",
            eval_risk_type="sinusoidal",  # "sinusoidal", "random" (i.i.d. uniform), or "constant"
            constant_risk_value=0.5,
            closure_mode="reset",         # "reset" (Eq. 1) or "carryover"
            carryover_rate=0.30,          # persistence rate when closure_mode == "carryover"
            exposure_mode="quadratic",    # "quadratic" (Eq. 1) or "linear"
            obs_mode="current",           # "current" [I, c_t], "time" [I, c_t, (T-t)/T], "lagged" [I, c_t, c_{t-1}]
    ):
        # Basic settings
        self.total_students = int(total_students)
        self.max_weeks = int(max_weeks)
        self.num_action_levels = int(num_action_levels)
        self.num_discrete_levels = int(num_discrete_levels)
        self.use_discrete_state = use_discrete_state
        self.use_continuous_actions = use_continuous_actions
        self.omega = float(omega)
        self.mode = mode
        self.seed_value = seed

        if closure_mode not in ("reset", "carryover"):
            raise ValueError(f"Unknown closure_mode: {closure_mode!r}")
        if exposure_mode not in ("quadratic", "linear"):
            raise ValueError(f"Unknown exposure_mode: {exposure_mode!r}")
        if obs_mode not in ("current", "time", "lagged"):
            raise ValueError(f"Unknown obs_mode: {obs_mode!r}")
        self.closure_mode = str(closure_mode)
        self.carryover_rate = float(carryover_rate)
        self.exposure_mode = str(exposure_mode)
        self.obs_mode = str(obs_mode)

        # Risk type: "sinusoidal", "random" (i.i.d. uniform), or "constant"
        self.eval_risk_type = eval_risk_type
        self.constant_risk_value = float(np.clip(constant_risk_value, 0.0, 1.0))

        # Perturbation settings for eval-perturbed mode
        if isinstance(perturbation_level, str):
            self.perturbation_std = self.PERTURBATION_PRESETS.get(perturbation_level, 0.1)
        else:
            self.perturbation_std = float(perturbation_level)

        # Infection Dynamics Parameters (explicit alpha/beta > fixed_alpha/fixed_beta > config defaults)
        resolved_alpha = (
            alpha if alpha is not None
            else (fixed_alpha if fixed_alpha is not None else DEFAULT_FIXED_ALPHA)
        )
        resolved_beta = (
            beta if beta is not None
            else (fixed_beta if fixed_beta is not None else DEFAULT_FIXED_BETA)
        )
        self.fixed_alpha = float(resolved_alpha)
        self.fixed_beta = float(resolved_beta)
        self.alpha_range = alpha_range
        self.beta_range = beta_range

        # Current Episode Dynamics
        self.current_alpha = self.fixed_alpha
        self.current_beta = self.fixed_beta

        # Per-environment local RNGs only (never mutate global np.random or random).
        # self.rng governs episode/wave sampling; self.noise_rng governs eval-perturbed observation noise.
        self.rng = np.random.default_rng(seed)
        self.noise_rng = np.random.default_rng(seed)

        # Episode index for deterministic-but-varied training episodes
        self.episode_index = 0
        self.prev_risk = 0.0

        # --- Action Space (zero-drift derivation from TOTAL_STUDENTS & NUM_ACTION_LEVELS) ---
        discrete_caps = np.round(
            np.linspace(0, self.total_students, self.num_action_levels)
        ).astype(int)
        self.capacity_options = sorted(set(int(c) for c in discrete_caps))

        if self.use_continuous_actions:
            # Continuous Action: Normalized [0.0, 1.0] representing fraction of total capacity
            self.action_space = Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        else:
            self.action_space = Discrete(len(self.capacity_options))

        # --- Observation Space ---
        if use_discrete_state:
            # [Infected Level, Risk Level]
            self.observation_space = MultiDiscrete([self.num_discrete_levels, self.num_discrete_levels])
        else:
            if self.obs_mode == "current":
                # [Infected Count, Risk Value]
                self.observation_space = Box(
                    low=np.array([0.0, 0.0], dtype=np.float32),
                    high=np.array([float(self.total_students), 1.0], dtype=np.float32),
                    dtype=np.float32,
                )
            else:
                # "time":   [Infected Count, Risk Value, (T - t) / T]
                # "lagged": [Infected Count, Risk Value, c_{t-1}]
                self.observation_space = Box(
                    low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                    high=np.array([float(self.total_students), 1.0, 1.0], dtype=np.float32),
                    dtype=np.float32,
                )

        # --- Load Explicit or CSV Risk Sequence (Eval Mode) ---
        self.csv_risk_data = None
        if risk_sequence is not None:
            raw_seq = np.atleast_1d(np.asarray(risk_sequence, dtype=np.float64))
            if len(raw_seq) >= self.max_weeks:
                self.csv_risk_data = raw_seq[:self.max_weeks]
            else:
                self.csv_risk_data = raw_seq
                self.max_weeks = len(self.csv_risk_data)
        elif community_risk_data_file and os.path.exists(community_risk_data_file):
            try:
                raw_csv = np.genfromtxt(
                    community_risk_data_file, delimiter=",", skip_header=1, usecols=1
                )
                raw_csv = np.atleast_1d(np.asarray(raw_csv, dtype=np.float64))
                if len(raw_csv) >= self.max_weeks:
                    # Slice cleanly to configured horizon if CSV has extra rows
                    self.csv_risk_data = raw_csv[:self.max_weeks]
                else:
                    self.csv_risk_data = raw_csv
                    self.max_weeks = len(self.csv_risk_data)
            except Exception as e:
                logging.error(f"Error reading CSV: {e}")

        # Initialize first episode
        self.reset()

    # --------------------------------------------------
    # Single consistent transition & reward rule
    # --------------------------------------------------
    def _transition(self, infected, risk, capacity):
        """
        Compute one-step dynamics and clean reward.

        Reward uses next-week infections I_{t+1}:
            R_t = omega * u_t - (1 - omega) * I_{t+1}
        """
        next_infected = estimate_infected_students(
            infected,
            capacity,
            risk,
            self.total_students,
            self.current_alpha,
            self.current_beta,
            closure_mode=self.closure_mode,
            carryover_rate=self.carryover_rate,
            exposure_mode=self.exposure_mode,
        )
        reward = float(self.omega * capacity - (1.0 - self.omega) * next_infected)
        return next_infected, reward

    # --------------------------------------------------
    # Risk pattern generators (strictly local RNG)
    # --------------------------------------------------
    def _generate_risk_pattern(self, episode_seed):
        rng = np.random.default_rng(episode_seed)

        t = np.linspace(0, 2 * np.pi, self.max_weeks)
        risk = np.zeros(self.max_weeks)

        num_components = rng.integers(1, 4)
        for _ in range(num_components):
            amp = rng.uniform(0.2, 0.4)
            freq = rng.uniform(0.5, 2.0)
            phase = rng.uniform(0, 2 * np.pi)
            risk += amp * np.sin(freq * t + phase)

        # normalize to exactly [0.0, 1.0]
        r_min, r_max = risk.min(), risk.max()
        if r_max - r_min > 1e-6:
            risk = (risk - r_min) / (r_max - r_min)
        else:
            risk = np.zeros_like(risk)

        return risk.tolist()

    def _generate_random_risk_pattern(self, episode_seed):
        """Generate i.i.d. uniform random risk values -- no temporal correlation."""
        rng = np.random.default_rng(episode_seed)
        return [float(rng.uniform(0.0, 1.0)) for _ in range(self.max_weeks)]

    def _generate_constant_risk_pattern(self):
        """Generate a flat risk pattern at constant_risk_value for every week."""
        return [self.constant_risk_value] * self.max_weeks

    # --------------------------------------------------
    # Perturbation & observation builders
    # --------------------------------------------------
    def _apply_perturbation(self, infected_count):
        """
        Apply pure observation Gaussian noise to the reported infection count
        for eval-perturbed mode (Eq. 9). Does NOT mutate true underlying state.
        Noise std dev is proportional to the infected count (with minimum baseline 5).
        """
        baseline = max(float(infected_count), 5.0)
        noise_std = self.perturbation_std * baseline
        noise = self.noise_rng.normal(0.0, noise_std)
        perturbed = float(infected_count) + noise
        return int(round(np.clip(perturbed, 0.0, float(self.total_students))))

    def _build_obs(self, obs_infected, risk):
        if self.use_discrete_state:
            return np.array([
                get_discrete_value(obs_infected, self.total_students, self.num_discrete_levels),
                get_discrete_value(risk, 1.0, self.num_discrete_levels),
            ], dtype=np.int32)
        if self.obs_mode == "current":
            return np.array([float(obs_infected), float(risk)], dtype=np.float32)
        elif self.obs_mode == "time":
            rem_frac = max(0.0, float(self.max_weeks - self.current_week) / float(max(1, self.max_weeks)))
            return np.array([float(obs_infected), float(risk), rem_frac], dtype=np.float32)
        elif self.obs_mode == "lagged":
            return np.array([float(obs_infected), float(risk), float(self.prev_risk)], dtype=np.float32)
        else:
            raise ValueError(f"Unknown obs_mode: {self.obs_mode!r}")

    # --------------------------------------------------
    # Reset
    # --------------------------------------------------
    def reset(self, seed=None, options=None, initial_infected=None, noise_seed=None):
        if seed is not None:
            self.seed_value = seed
            self.rng = np.random.default_rng(seed)
            self.episode_index = 0
            if noise_seed is None:
                self.noise_rng = np.random.default_rng(seed)

        if noise_seed is not None:
            self.noise_rng = np.random.default_rng(noise_seed)

        if initial_infected is None and isinstance(options, dict):
            initial_infected = options.get("initial_infected")

        self.current_week = 0
        self.episode_index += 1

        # Fixed infection dynamics for the configured regime
        self.current_alpha = self.fixed_alpha
        self.current_beta = self.fixed_beta

        if self.mode == "train":
            if initial_infected is not None:
                self.current_infected = int(np.clip(int(round(initial_infected)), 0, self.total_students))
            else:
                self.current_infected = int(self.rng.integers(1, max(2, self.total_students // 3)))

            base_seed = self.seed_value if self.seed_value is not None else 0
            episode_seed = base_seed + self.episode_index
            if self.eval_risk_type == "random":
                self.risk_pattern = self._generate_random_risk_pattern(episode_seed)
            elif self.eval_risk_type == "constant":
                self.risk_pattern = self._generate_constant_risk_pattern()
            else:  # "sinusoidal"
                self.risk_pattern = self._generate_risk_pattern(episode_seed)

        elif self.mode in ("eval", "eval-perturbed"):
            if initial_infected is not None:
                self.current_infected = int(np.clip(int(round(initial_infected)), 0, self.total_students))
            else:
                self.current_infected = 20

            if self.csv_risk_data is not None:
                self.risk_pattern = self.csv_risk_data.tolist()
            else:
                eval_seed = self.seed_value if self.seed_value is not None else 999
                if self.eval_risk_type == "random":
                    self.risk_pattern = self._generate_random_risk_pattern(eval_seed)
                elif self.eval_risk_type == "constant":
                    self.risk_pattern = self._generate_constant_risk_pattern()
                else:  # "sinusoidal"
                    self.risk_pattern = self._generate_risk_pattern(eval_seed)
        else:
            raise ValueError(f"Unknown mode: {self.mode!r}")

        risk = self._get_risk()
        self.prev_risk = float(risk)  # c_{-1} := c_0

        if self.mode == "eval-perturbed" and self.perturbation_std > 0.0:
            obs_infected = self._apply_perturbation(self.current_infected)
        else:
            obs_infected = self.current_infected

        obs = self._build_obs(obs_infected, risk)

        info = {
            "week": self.current_week,
            "infected_students": int(self.current_infected),
            "observed_infected": int(obs_infected),
            "unperturbed_infected": int(self.current_infected),
            "community_risk": float(risk),
            "current_alpha": float(self.current_alpha),
            "current_beta": float(self.current_beta),
        }
        if self.mode == "eval-perturbed":
            info["perturbation_std"] = float(self.perturbation_std)
        return obs, info

    # --------------------------------------------------
    # Risk lookup
    # --------------------------------------------------
    def _get_risk(self):
        idx = min(self.current_week, self.max_weeks - 1)
        if idx < len(self.risk_pattern):
            return float(self.risk_pattern[idx])
        return float(self.risk_pattern[-1])

    # --------------------------------------------------
    # Step
    # --------------------------------------------------
    def step(self, action):
        if self.use_continuous_actions:
            val = np.clip(action, 0.0, 1.0)
            if isinstance(val, np.ndarray):
                val = float(val.item())
            allowed = int(round(val * self.total_students))
        else:
            allowed = int(self.capacity_options[int(action)])

        step_week = int(self.current_week)
        risk = self._get_risk()

        # True underlying epidemic transition & reward (never corrupted by observation noise)
        infected_estimate, clean_reward = self._transition(self.current_infected, risk, allowed)
        self.current_infected = int(infected_estimate)
        reward = float(clean_reward)

        # Update lagged risk and advance time
        self.prev_risk = float(risk)
        self.current_week += 1
        terminated = self.current_week >= self.max_weeks

        next_risk = self._get_risk()

        # Pure observation noise (Eq. 9): perturb only the reported observation obs[0]
        if self.mode == "eval-perturbed" and self.perturbation_std > 0.0:
            obs_infected = self._apply_perturbation(self.current_infected)
        else:
            obs_infected = self.current_infected

        obs = self._build_obs(obs_infected, next_risk)

        info = {
            "week": step_week,
            "allowed_students": int(allowed),
            "infected_students": int(self.current_infected),
            "observed_infected": int(obs_infected),
            "unperturbed_infected": int(self.current_infected),
            "community_risk": float(next_risk),
            "current_alpha": float(self.current_alpha),
            "current_beta": float(self.current_beta),
        }

        if self.mode == "eval-perturbed":
            info["perturbation_std"] = float(self.perturbation_std)

        return obs, reward, terminated, False, info

    def render(self):
        print(
            f"Week {self.current_week}: I={self.current_infected} | "
            f"Risk={self._get_risk():.2f} | α={self.current_alpha:.4f}, β={self.current_beta:.4f}"
        )
