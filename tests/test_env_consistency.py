"""
Gate 1 consistency verification for config.py, ClassroomGymEnv,
UpperBoundSolver, and aligned Myopic dynamics.

Run:
    python test_env_consistency.py
"""

import os
import random
import sys
import tempfile
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from config import (
    TOTAL_STUDENTS,
    MAX_WEEKS,
    NUM_ACTION_LEVELS,
    OMEGA_VALUES,
    REGIMES,
    TUNE_SEEDS,
    VAL_SEEDS,
    TRAIN_SEEDS,
    EVAL_SEEDS_SINUSOIDAL,
    REAL_DATA_FILE,
    GAMMA,
    get_regime_params,
)
from campus_gym.envs.campus_gym_env import ClassroomGymEnv, estimate_infected_students
from policies.optimal_dp_policy import (
    UpperBoundSolver,
    argmax_smallest_tie,
    myopic_select_capacity,
    myopic_select_discrete_action,
    solve_rolling_horizon_step,
)
from experiments.evaluate import make_cc_policy, make_myopic_policy
from policies.threshold_behavior import critical_capacity


def test_seed_pool_disjointness():
    pools = {
        "TUNE_SEEDS": set(TUNE_SEEDS),
        "VAL_SEEDS": set(VAL_SEEDS),
        "TRAIN_SEEDS": set(TRAIN_SEEDS),
        "EVAL_SEEDS_SINUSOIDAL": set(EVAL_SEEDS_SINUSOIDAL),
    }
    names = list(pools.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = pools[names[i]] & pools[names[j]]
            assert not overlap, f"{names[i]} and {names[j]} overlap: {overlap}"
    assert len(EVAL_SEEDS_SINUSOIDAL) >= 46, "Need >=46 test waves for 95%/90% Wilks intervals"
    print("[PASS] Seed pools are strictly disjoint and EVAL_SEEDS_SINUSOIDAL >= 46.")


def test_single_step_bounds_and_exact_agreement():
    rng = np.random.default_rng(12345)
    for regime_name in REGIMES:
        alpha, beta = get_regime_params(regime_name, TOTAL_STUDENTS)
        for omega in [0.1, 0.4, 0.6]:
            env_disc = ClassroomGymEnv(
                total_students=TOTAL_STUDENTS,
                max_weeks=MAX_WEEKS,
                use_discrete_state=False,
                use_continuous_actions=False,
                num_action_levels=NUM_ACTION_LEVELS,
                omega=omega,
                alpha=alpha,
                beta=beta,
                seed=5000,
                mode="eval",
            )
            env_cont = ClassroomGymEnv(
                total_students=TOTAL_STUDENTS,
                max_weeks=MAX_WEEKS,
                use_discrete_state=False,
                use_continuous_actions=True,
                num_action_levels=NUM_ACTION_LEVELS,
                omega=omega,
                alpha=alpha,
                beta=beta,
                seed=5000,
                mode="eval",
            )
            solver_disc = UpperBoundSolver(env_disc, n_infected_bins=101, n_risk_bins=101, gamma=GAMMA)
            solver_cont = UpperBoundSolver(env_cont, n_infected_bins=101, n_risk_bins=101, gamma=GAMMA)

            assert env_disc.current_alpha == alpha and env_disc.current_beta == beta
            assert env_disc.capacity_options == [0, 50, 100]

            for _ in range(100):
                inf = int(rng.integers(0, TOTAL_STUDENTS + 1))
                risk = float(rng.uniform(0.0, 1.0))

                # Check discrete actions
                for a_idx, cap in enumerate(env_disc.capacity_options):
                    env_disc.current_infected = inf
                    env_disc.current_week = 0
                    env_disc.risk_pattern = [risk] * MAX_WEEKS

                    obs, r_env, _, _, info = env_disc.step(a_idx)
                    ni_env = info["infected_students"]
                    assert 0 <= ni_env <= cap <= TOTAL_STUDENTS, (
                        f"Cap violation: inf={inf}, risk={risk}, cap={cap}, next={ni_env}"
                    )
                    assert info["unperturbed_infected"] == ni_env
                    assert info["week"] == 0

                    ni_dp, r_dp = solver_disc._simulate_step(inf, risk, cap)
                    assert ni_dp == float(ni_env), f"DP/Env infected mismatch: {ni_dp} vs {ni_env}"
                    assert abs(r_dp - r_env) < 1e-12, f"DP/Env reward mismatch: {r_dp} vs {r_env}"

                    ni_helper = estimate_infected_students(inf, cap, risk, TOTAL_STUDENTS, alpha, beta)
                    assert ni_helper == ni_env

                # Verify Myopic matches best one-step env reward
                best_myopic_idx = myopic_select_discrete_action(
                    inf, risk, omega, alpha, beta, env_disc.capacity_options, TOTAL_STUDENTS
                )
                step_rewards = []
                for a_idx in range(len(env_disc.capacity_options)):
                    env_disc.current_infected = inf
                    env_disc.current_week = 0
                    env_disc.risk_pattern = [risk] * MAX_WEEKS
                    _, r_a, _, _, _ = env_disc.step(a_idx)
                    step_rewards.append(r_a)
                assert abs(step_rewards[best_myopic_idx] - max(step_rewards)) < 1e-12

                # Check continuous random capacity
                cap_c = int(rng.integers(0, TOTAL_STUDENTS + 1))
                env_cont.current_infected = inf
                env_cont.current_week = 0
                env_cont.risk_pattern = [risk] * MAX_WEEKS
                _, r_c, _, _, info_c = env_cont.step(np.array([cap_c / TOTAL_STUDENTS], dtype=np.float32))
                ni_c = info_c["infected_students"]
                assert 0 <= ni_c <= cap_c <= TOTAL_STUDENTS
                ni_dp_c, r_dp_c = solver_cont._simulate_step(inf, risk, cap_c)
                assert ni_dp_c == float(ni_c)
                assert abs(r_dp_c - r_c) < 1e-12

            # Verify vectorized _optimize_capacity matches _simulate_step at terminal t = T - 1
            solver_disc.V = np.zeros((MAX_WEEKS + 1, 101, 101))
            for inf_idx in [0, 20, 55, 100]:
                for r_idx in [0, 25, 50, 100]:
                    opt_c, opt_q = solver_disc._optimize_capacity(MAX_WEEKS - 1, float(inf_idx), r_idx)
                    manual_qs = [
                        solver_disc._simulate_step(float(inf_idx), solver_disc.risk_vals[r_idx], c)[1]
                        for c in env_disc.capacity_options
                    ]
                    assert abs(opt_q - max(manual_qs)) < 1e-12

    print("[PASS] Single-step bounds, env/DP/myopic transitions, and rewards agree to machine precision.")


def test_deterministic_seeding_and_global_rng_isolation():
    np.random.seed(9999)
    random.seed(9999)
    expected_np = np.random.random()
    expected_py = random.random()

    np.random.seed(9999)
    random.seed(9999)

    for mode in ("eval", "train"):
        for seed in (0, 5000, 10000):
            env = ClassroomGymEnv(
                use_discrete_state=False, mode=mode, seed=seed, omega=0.4
            )
            obs1, info1 = env.reset(seed=seed)
            rp1 = list(env.risk_pattern)
            obs2, info2 = env.reset(seed=seed)
            rp2 = list(env.risk_pattern)
            assert np.allclose(obs1, obs2), f"Reset mismatch for mode={mode}, seed={seed}"
            assert rp1 == rp2, f"Risk pattern mismatch for mode={mode}, seed={seed}"

    # Verify global RNG streams were completely untouched by ClassroomGymEnv
    actual_np = np.random.random()
    actual_py = random.random()
    assert actual_np == expected_np, "ClassroomGymEnv mutated global np.random!"
    assert actual_py == expected_py, "ClassroomGymEnv mutated global random!"

    # Verify explicit initial_infected override works
    env = ClassroomGymEnv(use_discrete_state=False, mode="eval", seed=5000, omega=0.4)
    obs, info = env.reset(seed=5000, initial_infected=37)
    assert int(obs[0]) == 37 and info["infected_students"] == 37
    print("[PASS] Deterministic seeding (including seed=0) and global RNG isolation verified.")


def test_regime_alpha_beta_effect():
    a_base, b_base = get_regime_params("baseline")
    a_ind, b_ind = get_regime_params("indoor_amplifying")
    env_base = ClassroomGymEnv(use_discrete_state=False, mode="eval", alpha=a_base, beta=b_base, seed=5000)
    env_ind = ClassroomGymEnv(use_discrete_state=False, mode="eval", alpha=a_ind, beta=b_ind, seed=5000)

    env_base.reset(seed=5000, initial_infected=30)
    env_ind.reset(seed=5000, initial_infected=30)
    env_base.risk_pattern = [0.2] * MAX_WEEKS
    env_ind.risk_pattern = [0.2] * MAX_WEEKS

    _, _, _, _, info_b = env_base.step(1)  # u=50
    _, _, _, _, info_i = env_ind.step(1)   # u=50
    assert info_b["infected_students"] != info_i["infected_students"], (
        "Changing (alpha, beta) did not change next-week infections!"
    )
    assert env_base.current_alpha == a_base and env_ind.current_alpha == a_ind
    print(f"[PASS] Regime parameter sensitivity verified (baseline I'={info_b['infected_students']} vs indoor_amp I'={info_i['infected_students']}).")


def test_real_data_csv_and_slicing():
    assert os.path.exists(REAL_DATA_FILE), f"Missing {REAL_DATA_FILE}"
    raw = np.genfromtxt(REAL_DATA_FILE, delimiter=",", skip_header=1, usecols=1)
    assert len(raw) >= MAX_WEEKS, f"Expected >= {MAX_WEEKS} rows in {REAL_DATA_FILE}, got {len(raw)}"
    assert np.all(np.isfinite(raw)), "Non-finite values in REAL_DATA_FILE"
    assert np.all((raw >= 0.0) & (raw <= 1.0)), "Values outside [0, 1] in REAL_DATA_FILE"

    env_csv = ClassroomGymEnv(
        use_discrete_state=False, mode="eval", max_weeks=MAX_WEEKS,
        community_risk_data_file=REAL_DATA_FILE, seed=10000
    )
    assert env_csv.max_weeks == MAX_WEEKS
    assert len(env_csv.risk_pattern) == MAX_WEEKS

    # Verify slicing when CSV exceeds MAX_WEEKS
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        tf.write("Week,Risk-Level\n")
        for i in range(MAX_WEEKS + 10):
            tf.write(f"2021-01-{i+1:02d},{min(1.0, i / 30.0):.4f}\n")
        tmp_path = tf.name
    try:
        env_long = ClassroomGymEnv(
            use_discrete_state=False, mode="eval", max_weeks=MAX_WEEKS,
            community_risk_data_file=tmp_path, seed=10000
        )
        assert env_long.max_weeks == MAX_WEEKS
        assert len(env_long.risk_pattern) == MAX_WEEKS
    finally:
        os.remove(tmp_path)

    print(f"[PASS] {REAL_DATA_FILE} validated ({len(raw)} rows in [{raw.min():.3f}, {raw.max():.3f}]) and CSV slicing works.")


def test_gamma_support_in_dp():
    env = ClassroomGymEnv(use_discrete_state=False, use_continuous_actions=False, mode="eval", omega=0.4, seed=5000)
    env.reset(seed=5000)
    s1 = UpperBoundSolver(env, n_infected_bins=101, n_risk_bins=101, gamma=1.0)
    s1.solve(verbose=False)
    s0 = UpperBoundSolver(env, n_infected_bins=101, n_risk_bins=101, gamma=0.0)
    s0.solve(verbose=False)
    # With gamma=0.0, DP reduces to one-step myopic at every state
    i20 = s0._get_infected_index(20)
    r0 = s0._get_risk_index(env.risk_pattern[0])
    myopic_idx = myopic_select_discrete_action(
        20, env.risk_pattern[0], 0.4, env.current_alpha, env.current_beta, env.capacity_options
    )
    assert s0.policy[0, i20, r0] == env.capacity_options[myopic_idx]
    assert s1.V[0, i20, r0] >= s0.V[0, i20, r0] - 1e-9
    # Verify vectorized solve() matches scalar _optimize_capacity() at multiple (t, i, r)
    for t in [0, 7, MAX_WEEKS - 1]:
        for i_idx in [0, 20, 65, 100]:
            for r_idx in [0, 33, 77, 100]:
                c_scalar, v_scalar = s1._optimize_capacity(t, float(s1.infected_vals[i_idx]), r_idx)
                assert abs(v_scalar - s1.V[t, i_idx, r_idx]) < 1e-10
                assert c_scalar == s1.policy[t, i_idx, r_idx]

    # Verify exact-trajectory DP beats/matches Myopic on baseline/data/w=0.1 (no risk-bin snap)
    env_csv = ClassroomGymEnv(
        use_discrete_state=False, use_continuous_actions=False,
        mode="eval", omega=0.1, seed=10000, community_risk_data_file=REAL_DATA_FILE,
    )
    env_csv.reset(seed=10000)
    sv_csv = UpperBoundSolver(env_csv, n_infected_bins=101, n_risk_bins=101, gamma=1.0)
    sv_csv.solve(verbose=False)
    ub_r = sv_csv.simulate_with_env(seed=10000)["total_reward"]
    obs, _ = env_csv.reset(seed=10000)
    myop_r = 0.0
    done = False
    while not done:
        a = myopic_select_discrete_action(float(obs[0]), float(obs[1]), 0.1, env_csv.current_alpha, env_csv.current_beta, env_csv.capacity_options)
        obs, r, term, trunc, _ = env_csv.step(a)
        done = term or trunc
        myop_r += r
    assert ub_r >= myop_r - 1e-9, f"Exact DP ({ub_r}) < Myopic ({myop_r}) on REAL_DATA_FILE!"
    print(f"[PASS] UpperBoundSolver gamma support, vectorized DP, & exact-trajectory (UB={ub_r:.2f} >= Myopic={myop_r:.2f}) verified.")


def test_critical_capacity_zero_risk_limit():
    """Verify Eq. (3) continuous limit at c = 0: min(N, 1/alpha) (or N if alpha == 0)."""
    for reg in REGIMES:
        alpha, beta = get_regime_params(reg, TOTAL_STUDENTS)
        cc_fn = make_cc_policy(alpha=alpha, beta=beta, total_students=TOTAL_STUDENTS)
        expected_c0 = min(float(TOTAL_STUDENTS), 1.0 / alpha)
        got_c0 = cc_fn(20.0, 0.0, 0)
        thr_c0 = critical_capacity(0.0, alpha, beta, TOTAL_STUDENTS)
        assert abs(got_c0 - expected_c0) < 1e-9, f"{reg}: cc(0)={got_c0}, expected {expected_c0}"
        assert abs(got_c0 - thr_c0) < 1e-9, f"{reg}: evaluate vs threshold_behavior mismatch at c=0"
        # Continuity from c -> 0+
        got_tiny = cc_fn(20.0, 1e-8, 0)
        assert abs(got_tiny - expected_c0) < 1e-2, f"{reg}: discontinuity near c=0: {got_tiny} vs {expected_c0}"
        for c in (0.05, 0.2, 0.5, 1.0):
            assert abs(cc_fn(20.0, c, 0) - critical_capacity(c, alpha, beta, TOTAL_STUDENTS)) < 1e-9
    # alpha = 0 limit -> N
    cc_zero_a = make_cc_policy(alpha=0.0, beta=0.01, total_students=TOTAL_STUDENTS)
    assert abs(cc_zero_a(20.0, 0.0, 0) - float(TOTAL_STUDENTS)) < 1e-9

    # Linear exposure critical capacity: u_crit(c) = clip(1 / (alpha + beta * c * N), 0, N)
    for reg in REGIMES:
        alpha, beta = get_regime_params(reg, TOTAL_STUDENTS)
        cc_lin = make_cc_policy(alpha=alpha, beta=beta, total_students=TOTAL_STUDENTS, exposure_mode="linear")
        assert abs(cc_lin(20.0, 0.0, 0) - min(float(TOTAL_STUDENTS), 1.0 / alpha)) < 1e-9
        for c in (0.05, 0.2, 0.5, 1.0):
            expected_lin = min(float(TOTAL_STUDENTS), 1.0 / (alpha + beta * c * float(TOTAL_STUDENTS)))
            assert abs(cc_lin(20.0, c, 0) - expected_lin) < 1e-9
    print("[PASS] Critical capacity (quadratic & linear) c = 0 limit min(N, 1/alpha) and continuity verified.")


def test_half_integer_rounding_and_tie_breaking():
    """Verify round-half-to-even agreement and ascending-capacity tie-breaking."""
    # Half-integer cases: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4
    # With alpha=0.01, beta=0, I=1: u=50 -> 0.5 -> round=0; u=150 impossible; use I=3, u=50 -> 1.5 -> 2
    assert estimate_infected_students(1, 50, 0.0, 100, 0.01, 0.0) == 0
    assert estimate_infected_students(3, 50, 0.0, 100, 0.01, 0.0) == 2
    assert estimate_infected_students(5, 50, 0.0, 100, 0.01, 0.0) == 2
    assert estimate_infected_students(7, 50, 0.0, 100, 0.01, 0.0) == 4

    # Exact equal-reward tie: omega = 0.5, I = 100, alpha = 0.02, beta = 0 ->
    # u=0 -> I'=0, R=0; u=50 -> I'=50 (cap), R=0.5*50 - 0.5*50 = 0; u=100 -> I'=100, R=0.
    # Ascending tie-break must select u = 0 across Myopic, Rolling H=1, and DP.
    myop_d = make_myopic_policy(0.5, alpha=0.02, beta=0.0, use_continuous=False)
    myop_c = make_myopic_policy(0.5, alpha=0.02, beta=0.0, use_continuous=True)
    assert myop_d(100, 0.0, 0) == 0.0
    assert myop_c(100, 0.0, 0) == 0.0
    assert myopic_select_capacity(100, 0.0, 0.5, 0.02, 0.0, use_continuous_actions=False) == 0.0
    assert myopic_select_capacity(100, 0.0, 0.5, 0.02, 0.0, use_continuous_actions=True) == 0.0
    rh_d, _ = solve_rolling_horizon_step(100, 0.0, 1, 0.5, 0.02, 0.0, use_continuous_actions=False)
    rh_c, _ = solve_rolling_horizon_step(100, 0.0, 1, 0.5, 0.02, 0.0, use_continuous_actions=True)
    assert rh_d == 0.0 and rh_c == 0.0

    # Floating-point rounding-noise exact tie test:
    # At omega = 0.2, 0.2*10 - 0.8*2 == 0.4 and 0.2*14 - 0.8*3 == 0.4 mathematically,
    # yet IEEE-754 float64 evaluates 0.2*14 - 0.8*3 slightly larger (~2e-16) than 0.2*10 - 0.8*2.
    raw_vals = np.array([0.2 * 10 - 0.8 * 2, 0.2 * 14 - 0.8 * 3], dtype=np.float64)
    assert abs(raw_vals[0] - raw_vals[1]) < 1e-12
    assert int(argmax_smallest_tie(raw_vals, axis=0)) == 0, (
        f"argmax_smallest_tie failed on IEEE-754 exact tie: {raw_vals}"
    )

    # Real ClassroomGymEnv state with IEEE-754 exact tie across U_any:
    # baseline (alpha=0.005, beta=0.01), omega=0.2, I=20, c=0.5:
    # u=10 -> alpha*20*10 + 0.01*0.5*100 = 1.5 -> round-half-to-even = 2 -> R = 0.2*10 - 0.8*2 = 0.4
    # u=14 -> alpha*20*14 + 0.01*0.5*196 = 2.38 -> round = 2 -> R = 0.2*14 - 0.8*2 = 1.2 (beats)
    # Test explicit multi-capacity float tie at omega = 0.2, alpha = 0.0, beta = 0.01, c = 1.0:
    # Check ascending exact tie across Myopic, Rolling H=1, and DP (gamma=0):
    a_b, b_b = get_regime_params("baseline")
    # Find a genuine exact mathematical tie in baseline omega=0.2 on U_any
    found_fp_tie = False
    for r_test in np.linspace(0.0, 1.0, 51):
        caps = np.arange(101, dtype=np.float64)
        infs = np.array([estimate_infected_students(20, int(u), float(r_test), 100, a_b, b_b) for u in caps])
        # Exact rational comparison using integer arithmetic: 2*u - 8*inf == 10*R
        exact_10r = 2 * caps.astype(np.int64) - 8 * infs.astype(np.int64)
        max_exact = exact_10r.max()
        tied_caps = caps[exact_10r == max_exact]
        if len(tied_caps) >= 2:
            found_fp_tie = True
            expected_smallest = float(tied_caps[0])
            myop_u = make_myopic_policy(0.2, alpha=a_b, beta=b_b, use_continuous=True)(20, float(r_test), 0)
            sel_u = myopic_select_capacity(20, float(r_test), 0.2, a_b, b_b, use_continuous_actions=True)
            rh1_u, _ = solve_rolling_horizon_step(20, float(r_test), 1, 0.2, a_b, b_b, use_continuous_actions=True)
            assert myop_u == expected_smallest and sel_u == expected_smallest and rh1_u == expected_smallest, (
                f"Exact tie broken wrongly at r={r_test}: expected {expected_smallest}, got "
                f"myop={myop_u}, sel={sel_u}, rh1={rh1_u} (tied={tied_caps})"
            )
    assert found_fp_tie, "Expected at least one exact rational tie across U_any in baseline omega=0.2"
    print("[PASS] Half-integer rounding and conservative (smallest-capacity) tie-breaking verified.")


def test_eval_perturbed_observation_only_invariance():
    """Verify mode='eval-perturbed' matches Eq. (9): pure observation noise only."""
    alpha, beta = get_regime_params("baseline")
    env_clean = ClassroomGymEnv(
        use_discrete_state=False, use_continuous_actions=False,
        omega=0.4, alpha=alpha, beta=beta, seed=10000, mode="eval",
    )
    env_noisy1 = ClassroomGymEnv(
        use_discrete_state=False, use_continuous_actions=False,
        omega=0.4, alpha=alpha, beta=beta, seed=10000, mode="eval-perturbed",
        perturbation_level="severe",
    )
    env_noisy2 = ClassroomGymEnv(
        use_discrete_state=False, use_continuous_actions=False,
        omega=0.4, alpha=alpha, beta=beta, seed=10000, mode="eval-perturbed",
        perturbation_level="severe",
    )

    obs_c, info_c = env_clean.reset(seed=10000)
    obs_n1, info_n1 = env_noisy1.reset(seed=10000, noise_seed=111)
    obs_n2, info_n2 = env_noisy2.reset(seed=10000, noise_seed=222)

    # Week 0: true state invariant, observed state perturbed with independent noise seeds
    assert env_clean.current_infected == env_noisy1.current_infected == env_noisy2.current_infected == 20
    assert info_n1["unperturbed_infected"] == 20 and info_n2["unperturbed_infected"] == 20
    assert int(obs_n1[0]) == info_n1["observed_infected"]
    assert int(obs_n2[0]) == info_n2["observed_infected"]

    actions = [2, 1, 2, 0, 2, 1, 1, 2, 0, 2, 2, 1, 2, 1, 2]
    any_obs_diff = (obs_n1[0] != obs_c[0]) or (obs_n2[0] != obs_c[0])
    for a in actions:
        oc, rc, tc, _, ic = env_clean.step(a)
        on1, rn1, tn1, _, in1 = env_noisy1.step(a)
        on2, rn2, tn2, _, in2 = env_noisy2.step(a)

        assert abs(rc - rn1) < 1e-12 and abs(rc - rn2) < 1e-12, "Reward corrupted by observation noise!"
        assert env_clean.current_infected == env_noisy1.current_infected == env_noisy2.current_infected, (
            "True infected state corrupted by observation noise!"
        )
        assert ic["infected_students"] == in1["infected_students"] == in1["unperturbed_infected"]
        assert ic["infected_students"] == in2["infected_students"] == in2["unperturbed_infected"]
        assert tc == tn1 == tn2
        if on1[0] != oc[0] or on2[0] != oc[0]:
            any_obs_diff = True
    assert any_obs_diff, "Perturbation had no effect on obs[0] under severe noise!"
    print("[PASS] eval-perturbed pure observation-only noise invariance (Eq. 9) verified.")


def test_rolling_horizon_h1_equals_myopic():
    """Verify rolling-horizon H = 1 matches Myopic bit-for-bit on U_3 and U_any."""
    for reg in REGIMES:
        alpha, beta = get_regime_params(reg)
        for om in (0.1, 0.4, 0.6):
            for use_cont in (False, True):
                myop_fn = make_myopic_policy(om, alpha=alpha, beta=beta, use_continuous=use_cont)
                for inf in (0, 5, 20, 45, 80):
                    for risk in (0.0, 0.25, 0.6, 1.0):
                        u_myop = myop_fn(inf, risk, 0)
                        u_rh1, _ = solve_rolling_horizon_step(
                            inf, risk, 1, om, alpha, beta, gamma=GAMMA, use_continuous_actions=use_cont
                        )
                        assert u_myop == u_rh1, (
                            f"H=1 mismatch: {reg} w={om} cont={use_cont} I={inf} r={risk}: {u_rh1} vs {u_myop}"
                        )
    print("[PASS] Rolling-horizon H = 1 equals Myopic bit-for-bit on U_3 and U_any.")


def test_sensitivity_modes_carryover_linear_obs():
    """Verify carryover, linear exposure, DP alignment, and time/lagged obs_mode."""
    alpha, beta = get_regime_params("indoor_amplifying")
    # 1) Carryover at u = 0 retains round(rho * I_t) > 0; at u = N matches reset identically
    ni_c0 = estimate_infected_students(20, 0, 0.5, 100, alpha, beta, closure_mode="carryover", carryover_rate=0.30)
    assert ni_c0 == 6, f"Expected carryover at u=0, I=20, rho=0.30 to be 6, got {ni_c0}"
    ni_reset_N = estimate_infected_students(20, 100, 0.5, 100, alpha, beta, closure_mode="reset")
    ni_carry_N = estimate_infected_students(20, 100, 0.5, 100, alpha, beta, closure_mode="carryover", carryover_rate=0.30)
    assert ni_reset_N == ni_carry_N

    # 2) Linear exposure matches quadratic at u = N and doubles community exposure at u = N/2 (when I = 0)
    a_b, b_b = get_regime_params("baseline")
    ni_quad_N = estimate_infected_students(10, 100, 0.4, 100, a_b, b_b, exposure_mode="quadratic")
    ni_lin_N = estimate_infected_students(10, 100, 0.4, 100, a_b, b_b, exposure_mode="linear")
    assert ni_quad_N == ni_lin_N
    ni_quad_50 = estimate_infected_students(0, 50, 0.4, 100, a_b, b_b, exposure_mode="quadratic")
    ni_lin_50 = estimate_infected_students(0, 50, 0.4, 100, a_b, b_b, exposure_mode="linear")
    assert ni_quad_50 == 10 and ni_lin_50 == 20, f"Expected (10, 20), got ({ni_quad_50}, {ni_lin_50})"

    # 3) UpperBoundSolver agrees with ClassroomGymEnv under all 4 (closure x exposure) arms
    for cm in ("reset", "carryover"):
        for em in ("quadratic", "linear"):
            env = ClassroomGymEnv(
                use_discrete_state=False, use_continuous_actions=False,
                omega=0.4, alpha=alpha, beta=beta, seed=10000, mode="eval",
                closure_mode=cm, carryover_rate=0.30, exposure_mode=em,
            )
            env.reset(seed=10000)
            sv = UpperBoundSolver(env, n_infected_bins=101, n_risk_bins=101, gamma=GAMMA)
            sv.solve(verbose=False)
            traj = sv.simulate_with_env(seed=10000)
            assert abs(traj["total_reward"] - sv.V_traj[0, 20]) < 1e-9, (
                f"DP value vs rollout mismatch for ({cm}, {em}): {traj['total_reward']} vs {sv.V_traj[0, 20]}"
            )

    # 4) obs_mode = 'time' and 'lagged'
    env_t = ClassroomGymEnv(use_discrete_state=False, mode="eval", seed=10000, obs_mode="time")
    obs0, _ = env_t.reset(seed=10000)
    assert obs0.shape == (3,) and abs(obs0[2] - 1.0) < 1e-6
    obs1, _, _, _, _ = env_t.step(0)
    assert abs(obs1[2] - (MAX_WEEKS - 1) / MAX_WEEKS) < 1e-6

    env_l = ClassroomGymEnv(use_discrete_state=False, mode="eval", seed=10000, obs_mode="lagged")
    obsl0, _ = env_l.reset(seed=10000)
    assert obsl0.shape == (3,) and abs(obsl0[2] - obsl0[1]) < 1e-6  # c_{-1} == c_0
    r0 = float(obsl0[1])
    obsl1, _, _, _, _ = env_l.step(0)
    assert abs(obsl1[2] - r0) < 1e-6
    print("[PASS] Carryover, linear exposure, DP alignment, and time/lagged obs_mode verified.")


if __name__ == "__main__":
    test_seed_pool_disjointness()
    test_single_step_bounds_and_exact_agreement()
    test_deterministic_seeding_and_global_rng_isolation()
    test_regime_alpha_beta_effect()
    test_real_data_csv_and_slicing()
    test_gamma_support_in_dp()
    test_critical_capacity_zero_risk_limit()
    test_half_integer_rounding_and_tie_breaking()
    test_eval_perturbed_observation_only_invariance()
    test_rolling_horizon_h1_equals_myopic()
    test_sensitivity_modes_carryover_linear_obs()
    print("\nALL PHASE 1 CONSISTENCY CHECKS PASSED.")
