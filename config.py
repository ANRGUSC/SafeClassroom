# config.py
# Shared configuration for all SafeCampus-Multidiscrete agents and evaluation.
# Single source of truth for environment constants, regimes, non-overlapping
# seed pools, training/stopping defaults, and tuning panels.

# ── Core Environment Constants ────────────────────────────────
TOTAL_STUDENTS    = 100
MAX_WEEKS         = 15          # episode length (weeks per semester block)
NUM_ACTION_LEVELS = 3           # {0%, 50%, 100%} occupancy -> {0, 50, 100}
OMEGA_VALUES      = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
EXTRA_REGIME_OMEGAS = [0.2, 0.4, 0.6]

TRAIN_RISK_TYPE      = "sinusoidal"
REAL_DATA_FILE       = "data/weekly_risk_sample_b.csv"         # strictly final evaluation only
HISTORICAL_DATA_FILE = "data/aggregated_weekly_risk_levels.csv" # 73-week historical LA County risk series

# ── Dimensionless Regimes (alpha_tilde, beta_tilde) ───────────
# Raw parameters are derived as alpha = alpha_tilde / TOTAL_STUDENTS,
# beta = beta_tilde / TOTAL_STUDENTS.
_REGIME_TILDE = {
    "baseline":          (0.5, 1.0),   # -> (0.005, 0.01)  at N=100
    "low_community":     (0.5, 0.1),   # -> (0.005, 0.001) at N=100
    "indoor_amplifying": (1.5, 0.2),   # -> (0.015, 0.002) at N=100
    "severe":            (1.5, 1.0),   # -> (0.015, 0.01)  at N=100
}

REGIMES = {
    name: {
        "alpha_tilde": at,
        "beta_tilde":  bt,
        "alpha":       at / TOTAL_STUDENTS,
        "beta":        bt / TOTAL_STUDENTS,
    }
    for name, (at, bt) in _REGIME_TILDE.items()
}


def get_regime_params(regime: str = "baseline", total_students: int = TOTAL_STUDENTS):
    """Return raw (alpha, beta) for a named regime at the given classroom size."""
    if regime not in _REGIME_TILDE:
        raise ValueError(f"Unknown regime {regime!r}. Valid regimes: {list(_REGIME_TILDE)}")
    at, bt = _REGIME_TILDE[regime]
    return at / total_students, bt / total_students


# Baseline raw parameters (kept for backward compatibility across scripts)
FIXED_ALPHA = REGIMES["baseline"]["alpha"]   # 0.005
FIXED_BETA  = REGIMES["baseline"]["beta"]    # 0.01

# ── Non-Overlapping Seed Pools ────────────────────────────────
# Tuning training seeds, held-out validation waves, final training seeds,
# and final evaluation test waves are strictly disjoint.
TUNE_SEEDS  = [11, 22, 33]                          # 3 training seeds for LR tuning
VAL_SEEDS   = list(range(5000, 5020))               # 20 held-out synthetic waves (tuning + early stopping)
TRAIN_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]  # final K=10 independent training seeds
EVAL_SEEDS_SINUSOIDAL = list(range(10000, 10050))   # 50 fresh test waves (>=46 for 95%/90% Wilks intervals)
EVAL_SEEDS_DATA       = [10000]                     # single deterministic trajectory on REAL_DATA_FILE

# Sanity check: enforce zero overlap across all four pools
assert set(TUNE_SEEDS).isdisjoint(VAL_SEEDS),             "TUNE_SEEDS overlaps VAL_SEEDS"
assert set(TUNE_SEEDS).isdisjoint(TRAIN_SEEDS),           "TUNE_SEEDS overlaps TRAIN_SEEDS"
assert set(TUNE_SEEDS).isdisjoint(EVAL_SEEDS_SINUSOIDAL), "TUNE_SEEDS overlaps EVAL_SEEDS_SINUSOIDAL"
assert set(VAL_SEEDS).isdisjoint(TRAIN_SEEDS),            "VAL_SEEDS overlaps TRAIN_SEEDS"
assert set(VAL_SEEDS).isdisjoint(EVAL_SEEDS_SINUSOIDAL),  "VAL_SEEDS overlaps EVAL_SEEDS_SINUSOIDAL"
assert set(TRAIN_SEEDS).isdisjoint(EVAL_SEEDS_SINUSOIDAL),"TRAIN_SEEDS overlaps EVAL_SEEDS_SINUSOIDAL"

# Legacy aliases kept so untouched scripts (PPO, tabular Q, etc.) still import cleanly
GLOBAL_SEED     = 42
TUNE_EVAL_SEEDS = VAL_SEEDS[:3]
NUM_RUNS        = len(TRAIN_SEEDS)

# ── Shared Training & Early-Stopping Defaults ─────────────────
GAMMA              = 1.0
HIDDEN_DIM         = 64
MAX_EPISODES       = 4000
MAX_STEPS          = MAX_EPISODES * MAX_WEEKS   # 60,000 env steps
VAL_INTERVAL_STEPS = 2000                       # 30 validation checks max
PATIENCE           = 5                          # 5 checks = 10,000 steps
MIN_DELTA_NORM     = 0.005
FLIP_RATE_TOL      = 0.02
WARMUP_CHECKS_DDQN = 15                         # 15 checks = 30,000 steps (post-epsilon decay)

# ── Option 1 Tuning Panel (9 cells) ───────────────────────────
TUNE_PANEL = (
    [("baseline", w) for w in OMEGA_VALUES]
    + [("indoor_amplifying", w) for w in EXTRA_REGIME_OMEGAS]
)

# ── Output Paths ──────────────────────────────────────────────
RESULTS_DIR   = "results"
VAL_REFS_FILE = "results/val_refs.json"

# ── Safety Evaluation ─────────────────────────────────────────
SAFETY_Z = 90   # % of weeks each safety constraint must hold (probabilistic bound)
SAFETY_PERTURBATION_LEVELS = ["none", "low", "moderate", "high", "severe"]
