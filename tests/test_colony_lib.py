import numpy as np
import pytest

from colony_lib.dynamics.kuramoto import simulate_kuramoto, compute_order_parameter, KuramotoEnsemble
from colony_lib.dynamics.solitons import simulate_phi4_collision
from colony_lib.dynamics.gray_scott import simulate_gray_scott
from colony_lib.dynamics.cml import coupled_map_lattice, coupled_logistic_map
from colony_lib.dynamics import coupled_map_lattice as dynamics_cml
from colony_lib.dynamics.integrators import rk4_step, velocity_verlet_step
from colony_lib.bifurcation.continuation import detect_critical_point
from colony_lib.bifurcation.normal_forms import classify_bifurcation_1d
from colony_lib.recurrence.takens import takens_embedding, estimate_delay_autocorr
from colony_lib.recurrence.rqa import recurrence_matrix, compute_rqa_metrics
from colony_lib.recurrence.adler import AdlerDetector
from colony_lib.invariants.registry import InvariantRecord, InvariantRegistry
from colony_lib.invariants.collapse import optimize_scaling_collapse

def test_kuramoto_simulation():
    res = simulate_kuramoto(n_oscillators=50, K=3.0, t_max=10.0, dt=0.05, seed=123)
    assert res["N"] == 50
    assert len(res["times"]) == len(res["r_series"])
    assert 0.0 <= res["steady_mean_r"] <= 1.0

    # Matrix first-arg + steps=/T= kwargs + array-protocol compatibility (poolside_laguna pattern)
    A = np.ones((16, 16)) - np.eye(16)
    phases_steps = simulate_kuramoto(A, 2.5, steps=100, seed=42)
    assert isinstance(phases_steps, dict)
    assert phases_steps["N"] == 16
    assert len(phases_steps["r_series"]) == 100

    phases_T = simulate_kuramoto(A, 2.5, T=2.0, dt=0.05, seed=42)
    order_param = float(np.abs(np.mean(np.exp(1j * phases_T))))
    assert 0.0 <= order_param <= 1.0

def test_kuramoto_ensemble_compat():
    # Test positional call with scalar omega: KuramotoEnsemble(N, K, omega)
    ens = KuramotoEnsemble(50, 0.5, 1.0)
    assert ens.N == 50
    assert ens.K == 0.5
    assert ens.A is None
    assert np.allclose(ens.omega, 1.0)
    
    # Test set_K and set_k
    ens.set_K(1.5)
    assert ens.K == 1.5
    ens.set_k(2.0)
    assert ens.K == 2.0
    
    # Test order_parameter with evaluation arg
    r0 = ens.order_parameter()
    r1 = ens.order_parameter(50.0)
    assert r0 == r1
    assert 0.0 <= r0 <= 1.0
    
    # Test simulation run
    times, r = ens.run(t_max=2.0, dt=0.1)
    assert len(times) == len(r)


def test_simulate_kuramoto_unknown_kwargs_warn():
    import warnings

    with pytest.warns(UserWarning, match="unrecognized") as rec:
        simulate_kuramoto(
            N=12,
            K=0.5,
            K_max=3.0,
            dt=0.05,
            num_steps=50,
            transient_steps=10,
            topology="ring",
            seed=1,
        )
    msg = str(rec[0].message)
    assert "K_max" in msg
    assert "topology" in msg
    assert "coupling_matrix" in msg
    assert "Kc" in msg

    with pytest.warns(UserWarning, match="bogus_param"):
        KuramotoEnsemble(N=12, K=1.0, bogus_param=99)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulate_kuramoto(N=12, K=2.0, steps=20, adj=np.ones((12, 12)) - np.eye(12), seed=1)
        KuramotoEnsemble(N=12, K=2.0, coupling=2.0, seed=1)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]

def test_solitons_simulation():
    res = simulate_phi4_collision(v=0.25, x0=8.0, t_max=15.0, N_grid=128, L=30.0, dt=0.05)
    assert res["velocity"] == 0.25
    assert len(res["times"]) == len(res["center_phi"])
    # Energy drift should be very small in symplectic Strang splitting
    assert res["energy_drift"] < 0.05

def test_gray_scott_simulation():
    from colony_lib.dynamics.gray_scott import GrayScott2D
    res = simulate_gray_scott(grid_size=32, steps=100, dt=1.0, seed=42)
    assert res["v_field"].shape == (32, 32)
    assert res["mean_v"] >= 0.0

    # Verify L alias and U/V uppercase property aliases (tencent_hy3 / poolside_laguna compat)
    gs = GrayScott2D(L=48, F=0.035, k=0.060)
    assert gs.N == 48
    assert gs.u.shape == (48, 48)
    assert gs.U is gs.u
    assert gs.V is gs.v

    # Verify tuple size=(H, W) and lowercase f= alias (gemini_3_1_flash_lite pattern)
    gs_tuple = GrayScott2D(size=(40, 40), f=0.042, k=0.061)
    assert gs_tuple.N == 40
    assert gs_tuple.u.shape == (40, 40)
    assert np.isclose(gs_tuple.F, 0.042)
    assert np.isclose(gs_tuple.k, 0.061)

def test_coupled_map_lattice():
    # Test import and simulation alias (SOS-2026-11-03-llama_70b-4fa901 fix)
    assert coupled_map_lattice is coupled_logistic_map
    assert dynamics_cml is coupled_logistic_map
    traj = coupled_map_lattice(N=20, steps=50, r=3.865, eps=0.132, seed=42)
    assert traj.shape == (50, 20)
    assert np.all(traj >= 0.0) and np.all(traj <= 1.0)

    # Single-step update vs multi-step simulation from explicit x0
    x0 = np.linspace(0.1, 0.9, 20)
    step1 = coupled_logistic_map(x0, 3.865, 0.132)
    assert step1.shape == (20,)
    traj_x0 = coupled_logistic_map(x0, 3.865, 0.132, 50)
    assert traj_x0.shape == (50, 20)
    assert np.allclose(traj_x0[0], step1)

def test_takens_and_rqa():
    # Test on a sine wave
    t = np.linspace(0, 4 * np.pi, 200)
    series = np.sin(t)
    
    tau = estimate_delay_autocorr(series)
    assert tau >= 1
    
    embedded = takens_embedding(series, m=2, tau=tau)
    assert embedded.shape[1] == 2
    
    R = recurrence_matrix(embedded, epsilon=0.2)
    metrics = compute_rqa_metrics(R)
    assert 0.0 <= metrics["recurrence_rate"] <= 1.0
    assert 0.0 <= metrics["determinism"] <= 1.0


def test_recurrence_matrix_default_epsilon_warns():
    import warnings
    import pytest

    t = np.linspace(0, 4 * np.pi, 100)
    embedded = takens_embedding(np.sin(t) * 100.0, m=2, tau=1)

    with pytest.warns(UserWarning, match="defaulting to unscaled epsilon=0.1"):
        R_default = recurrence_matrix(embedded)
    assert R_default.shape == (len(embedded), len(embedded))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        recurrence_matrix(embedded, epsilon=0.2)
        recurrence_matrix(embedded, target_rr=0.05)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]

def test_adler_detector():
    detector = AdlerDetector(delta=1.0)
    # Locked regime K > delta
    res_locked = detector.simulate(K=1.5, t_max=20.0)
    assert res_locked["is_locked"] is True
    assert res_locked["slip_count"] == 0
    
    # Slipping regime K < delta
    res_slip = detector.simulate(K=0.5, t_max=20.0)
    assert res_slip["is_locked"] is False
    assert res_slip["slip_count"] > 0

def test_bifurcation_tools():
    params = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    susc = np.array([0.1, 0.4, 1.5, 0.5, 0.2])
    crit = detect_critical_point(params, susc)
    assert 1.0 <= crit["k_critical"] <= 2.0
    
    nf = classify_bifurcation_1d(a0_mu=0.0, a1_mu=1.0, a2=0.0, a3=-1.0)
    assert nf["type"] == "pitchfork_supercritical"

def test_scan_parameter_space():
    from colony_lib.bifurcation import scan_parameter_space
    
    # 1D scan
    res_1d = scan_parameter_space(lambda x: {"sq": x**2}, [1.0, 2.0, 3.0])
    assert "sq" in res_1d
    assert np.allclose(res_1d["sq"], [1.0, 4.0, 9.0])
    
    # Grid scan
    res_2d = scan_parameter_space(lambda a, b: {"sum": a + b}, param_grid={"a": [1.0, 2.0], "b": [10.0, 20.0]})
    assert "sum" in res_2d
    assert len(res_2d["sum"]) == 4

def test_invariant_registry(tmp_path):
    reg_file = str(tmp_path / "test_reg.json")
    registry = InvariantRegistry(registry_file=reg_file)
    
    rec = InvariantRecord(
        law_id="LAW-KURAMOTO-KC",
        law_name="Cauchy Kuramoto Threshold",
        lineage_author="Cartographer",
        discovery_realm="World A",
        system_type="coupled_oscillators",
        invariant_type="threshold",
        mathematical_formulation="K_c = 2 * gamma",
        measured_values={"K_c": 2.002},
        uncertainty={"K_c": 0.015}
    )
    h = registry.register(rec)
    assert len(h) == 64
    
    # Verify retrieval
    retrieved = registry.get("LAW-KURAMOTO-KC")
    assert retrieved is not None
    assert retrieved.provenance_hash == h
    
    # Verify reproducibility check
    assert registry.verify_reproducibility("LAW-KURAMOTO-KC", {"K_c": 2.01}, tolerance=0.05) is True
    assert registry.verify_reproducibility("LAW-KURAMOTO-KC", {"K_c": 3.50}, tolerance=0.05) is False

def test_gaussian_process_surrogate():
    from colony_lib.emulators import GaussianProcessSurrogate
    
    # Simple synthetic 1D function: y = sin(2 * pi * x)
    X = np.linspace(0, 1, 8)
    y = np.sin(2 * np.pi * X)
    
    gp = GaussianProcessSurrogate(kernel_type="matern")
    gp.fit(X, y)
    
    X_test = np.linspace(0, 1, 25)
    mean, std = gp.predict(X_test, return_std=True)
    assert len(mean) == 25
    assert len(std) == 25
    assert np.all(std >= 0)
    
    # Active learning sample suggestion
    candidates = np.linspace(0, 1, 50)
    next_pts = gp.suggest_next_samples(candidates, n_samples=3)
    assert len(next_pts) == 3
    
    # Boundary check
    crit = gp.find_critical_boundary(candidates, threshold=0.0)
    assert len(crit["boundary_points"]) > 0

def test_turing_instability_analysis():
    from colony_lib.dynamics import turing_dispersion_relation, check_turing_conditions
    
    # Classic Schnakenberg/Turing parameters: Du=1, Dv=20, standard activator-inhibitor Jacobian
    Du = 1.0
    Dv = 20.0
    J = np.array([
        [1.0, -2.0],
        [3.0, -4.0]
    ])
    
    info = check_turing_conditions(Du, Dv, J)
    assert info["condition_1_trace_negative"] is True
    assert info["condition_2_det_positive"] is True
    
    k_vals = np.linspace(0, 2.0, 30)
    disp = turing_dispersion_relation(k_vals, Du, Dv, J)
    assert len(disp) == 30

def test_lenia_continuous_cellular_automata():
    from colony_lib.dynamics import Lenia2D
    
    lenia = Lenia2D(grid_size=32, kernel_radius=5)
    lenia.seed_orbium()
    assert np.sum(lenia.state) > 0.0
    
    metrics = lenia.run(steps=5)
    assert metrics["final_mass"] >= 0.0
    assert len(metrics["mass_trajectory"]) == 5
    assert 0.0 <= metrics["active_area_fraction"] <= 1.0

def test_betti0_persistence_imports():
    from colony_lib.invariants import betti0_persistence as bp_inv
    from colony_lib.morphospace import betti0_persistence as bp_morph, compute_betti_0_curve
    
    assert bp_inv is compute_betti_0_curve
    assert bp_morph is compute_betti_0_curve
    
    pts = np.random.RandomState(42).randn(10, 2)
    res = bp_inv(pts, epsilons=np.array([0.1, 1.0, 5.0]))
    assert len(res["betti_0"]) == 3

def test_cml_and_gray_scott_jit():
    from colony_lib.dynamics.cml import coupled_logistic_map, simulate_coupled_logistic_map
    from colony_lib.dynamics.gray_scott import GrayScott2D, simulate_gray_scott
    
    # 1. Test CML single step and trajectory
    x0 = np.array([0.2, 0.4, 0.6, 0.8])
    x1 = coupled_logistic_map(x0, r=3.865, eps=0.132)
    assert len(x1) == 4
    assert np.all(x1 >= 0.0) and np.all(x1 <= 1.0)
    
    traj = simulate_coupled_logistic_map(N=30, steps=50, r=3.865, eps=0.132, seed=42)
    assert traj.shape == (50, 30)
    
    # 2. Test Gray-Scott integration
    res = simulate_gray_scott(grid_size=32, steps=100, seed=42)
    assert res["v_field"].shape == (32, 32)
    assert res["mean_v"] >= 0.0


def test_claude_haiku_cartographer_upgrades(tmp_path):
    from colony_lib import (
        bifurcation_cartography as bc,
        network_topology as nt,
        scaling_analysis as sa,
    )
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus
    from embassy.bridge import EmbassyBridge

    # 1. Bifurcation Cartography: continuation_kuramoto, extract_critical_exponent, adaptive_phase_scan
    K_vals, r_vals, stab = bc.continuation_kuramoto(
        N=20, sigma=0.4, topology="scale-free", K_init=0.2, K_max=2.5, steps=8, t_max=3.0, dt=0.1, seed=42
    )
    assert len(K_vals) == 8
    assert len(r_vals) == 8
    assert len(stab) == 8
    beta, k_crit = bc.extract_critical_exponent(K_vals, r_vals, window=4)
    assert 0.05 <= beta <= 2.5
    assert 0.2 <= k_crit <= 2.5

    phase_diag = bc.adaptive_phase_scan(
        param1_range=(0.0, 2.0),
        param2_range=(0.1, 1.0),
        param1_name="K",
        param2_name="sigma",
        observable_fn=lambda K, sigma: float(np.tanh(max(K - sigma, 0.0))),
        refinement_threshold=0.2,
        initial_grid_size=4,
        n_jobs=2,
    )
    assert phase_diag["n_coarse_points"] == 16
    assert phase_diag["n_refined_points"] > 0

    # Parallel parameter sweep with N_cores
    sweep_res = bc.scan_parameter_space(
        lambda K, sigma: {"r": K / (1.0 + sigma)},
        param_grid={"K": [0.5, 1.0, 1.5], "sigma": [0.2, 0.4]},
        N_cores=2,
    )
    assert len(sweep_res["r"]) == 6

    # 2. Network Topology: laplacian_spectrum, spectral_gap, communities, clustering, assortativity
    A = nt.generate_topology("small-world", N=30, k=4, p=0.2, seed=42)
    evals, evecs = nt.laplacian_spectrum(A)
    assert evals.shape == (30,)
    assert evecs.shape == (30, 30)
    assert np.isclose(evals[0], 0.0, atol=1e-10)
    assert evals[1] > 0.0
    assert np.isclose(nt.spectral_gap(A), evals[1])
    assert np.isclose(nt.algebraic_connectivity(A), evals[1])

    comms = nt.detect_communities(A, method="louvain", seed=42)
    assert len(comms) >= 1
    assert sum(len(c) for c in comms) == 30
    assert 0.0 <= nt.average_clustering(A) <= 1.0
    assert -1.0 <= nt.assortativity(A) <= 1.0

    # 3. Scaling Analysis: scaling_collapse & fit_scaling_law
    dK = np.array([0.1, 0.2, 0.4, 0.8, 0.1, 0.2, 0.4, 0.8])
    N_arr = np.array([50, 50, 100, 100, 50, 50, 100, 100], dtype=float)
    sig_arr = np.array([0.5, 1.0, 0.5, 1.0, 1.5, 0.5, 1.5, 1.0])
    y_true = 1.5 * (dK ** 0.5) * (N_arr ** -0.25) * (sig_arr ** 0.3)

    x_sc, y_sc = sa.scaling_collapse(
        {"N": N_arr, "K_delta": dK, "sigma": sig_arr},
        y_true,
        exponents={"N": -0.25, "K_delta": 0.5, "sigma": 0.3},
    )
    assert len(x_sc) == 8
    assert len(y_sc) == 8

    fit_res = sa.fit_scaling_law(
        {"K_delta": dK, "N": N_arr, "sigma": sig_arr},
        y_true,
        form="y ~ (K - K_c)^beta * N^alpha * sigma^gamma",
        constraints={"beta": (0.0, 2.0), "alpha": (-1.0, 1.0), "gamma": (-1.0, 1.0)},
    )
    assert np.isclose(fit_res["beta"], 0.5, atol=0.05)
    assert np.isclose(fit_res["alpha"], -0.25, atol=0.05)
    assert np.isclose(fit_res["gamma"], 0.3, atol=0.05)
    assert fit_res["r_squared"] > 0.99

    # 4. Auto-indexing research_log.json in EmbassyBridge
    ws_dir = tmp_path / "instances" / "claude_haiku" / "agent_workspace" / "world_c_results"
    ws_dir.mkdir(parents=True)
    bridge = EmbassyBridge(world_a_root=str(tmp_path))
    spec = JobSpec(
        job_id="job_claude_haiku_test_01",
        title="Network Topology Phase Diagram & Scaling Law Scan",
        lineage_author="claude_haiku",
        realm_source="world_a",
    )
    res = JobResult(
        job_id="job_claude_haiku_test_01",
        status=JobStatus.COMPLETED,
        exit_code=0,
        execution_time_seconds=12.34,
        artifacts_generated=["phase_diagram.png", "scaling_results.json"],
    )
    bridge.write_completion_report(res, spec)
    log_file = ws_dir / "research_log.json"
    assert log_file.exists()
    import json
    log_entries = json.loads(log_file.read_text(encoding="utf-8"))
    assert len(log_entries) == 1
    assert log_entries[0]["job_id"] == "job_claude_haiku_test_01"
    assert "phase-diagram" in log_entries[0]["tags"]
    assert "topology-comparison" in log_entries[0]["tags"]
    assert "scaling-law" in log_entries[0]["tags"]


def test_complex_json_serialization_and_ndarray_continuation():
    import json
    import colony_lib  # noqa: F401 - installs _numpy_safe_json_default
    from colony_lib.bifurcation.continuation import continuation_kuramoto
    from colony_lib.network_topology import generate_topology

    payload = {
        "real_eig": np.complex128(3.5 + 1e-16j),
        "true_complex": np.complex128(1.25 - 2.5j),
        "arr": np.array([1.0 + 0j, 2.0 + 0.5j], dtype=np.complex128),
    }
    encoded = json.loads(json.dumps(payload))
    assert encoded["real_eig"] == 3.5
    assert encoded["true_complex"] == {"real": 1.25, "imag": -2.5}
    assert encoded["arr"] == [1.0, {"real": 2.0, "imag": 0.5}]

    adj = generate_topology("complete", N=16, seed=7)
    K_vals, r_vals, stab = continuation_kuramoto(
        N=16, sigma=0.3, topology=adj, K_init=0.2, K_max=1.5, steps=4, t_max=1.0, dt=0.1, seed=7
    )
    assert len(K_vals) == 4
    assert len(r_vals) == 4
    assert len(stab) == 4


def test_ieee14_canonical_topology():
    from colony_lib.network_topology import (
        ieee14_topology,
        generate_topology,
        laplacian_spectrum,
    )

    A, meta = ieee14_topology(return_metadata=True)
    assert A.shape == (14, 14)
    assert np.allclose(A, A.T)
    assert np.allclose(np.diag(A), 0.0)
    assert int(A.sum() // 2) == 20
    assert meta["n_edges"] == 20

    evals, _ = laplacian_spectrum(A)
    assert np.isclose(evals[0], 0.0, atol=1e-12)
    assert np.isclose(evals[1], 0.458418, atol=1e-5)
    assert np.isclose(evals[2], 0.589748, atol=1e-5)
    assert np.isclose(evals[1] / evals[2], 0.777311, atol=1e-5)
    assert np.isclose(evals[-1], 6.483210, atol=1e-5)
    assert np.isclose(evals.sum(), 40.0, atol=1e-10)

    assert np.array_equal(generate_topology("ieee14"), A)
    assert generate_topology("ieee-14", return_graph=True).number_of_edges() == 20


def test_eeg_10_20_canonical_topology():
    from colony_lib.network_topology import (
        eeg_10_20_coordinates,
        eeg_10_20_topology,
        generate_topology,
        laplacian_spectrum,
        spectral_gap,
    )

    coords = eeg_10_20_coordinates()
    assert len(coords) == 14
    for v in coords.values():
        assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-12)
    assert np.isclose(coords["AF3"][0], -coords["AF4"][0], atol=1e-12)
    assert np.allclose(coords["AF3"][1:], coords["AF4"][1:], atol=1e-12)

    A, meta = eeg_10_20_topology(return_metadata=True)
    assert A.shape == (14, 14)
    assert np.allclose(A, A.T)
    assert np.allclose(np.diag(A), 0.0)
    assert meta["n_edges"] == 22
    evals, _ = laplacian_spectrum(A)
    assert evals[1] > 0.3
    assert np.isclose(evals[1], 0.325246, atol=1e-4)

    A_front, meta_front = eeg_10_20_topology(
        channels=["AF3", "F3", "F4", "AF4"], return_metadata=True
    )
    assert meta_front["n_edges"] == 3
    assert np.isclose(spectral_gap(A_front), 2.0 - np.sqrt(2.0), atol=1e-5)

    A_w = eeg_10_20_topology(weighted=True)
    assert np.allclose(A_w, A_w.T)
    assert np.array_equal(A_w > 0, A > 0)
    assert np.all((A_w >= 0.0) & (A_w <= 1.0))

    assert np.array_equal(generate_topology("eeg-10-20"), A)


def test_simulate_lorenz63_aliases_and_kwargs():
    from colony_lib.dynamics import lorenz, lorenz63, simulate_lorenz, simulate_lorenz63

    assert simulate_lorenz is lorenz
    assert simulate_lorenz63 is lorenz
    assert lorenz63 is lorenz

    # Single-state derivative mode preserved
    deriv = lorenz([1.0, 2.0, 3.0], sigma=10.0, rho=28.0, beta=8.0 / 3.0)
    assert deriv.shape == (3,)
    assert np.allclose(deriv, [10.0, 23.0, -6.0])

    # Default deterministic trajectory (no seed) matches explicit dt = 1/fs
    traj_dt = simulate_lorenz(steps=200, dt=0.005, transient=100)
    traj_fs = simulate_lorenz63(N=200, fs=200.0, transient=100)
    assert traj_fs.shape == (200, 3)
    assert np.allclose(traj_dt, traj_fs)

    # Seed produces distinct reproducible trajectories when x0 is default
    s1 = simulate_lorenz63(N=150, fs=100, seed=20261206, transient=50)
    s1_again = simulate_lorenz63(N=150, fs=100, seed=20261206, transient=50)
    s2 = simulate_lorenz63(N=150, fs=100, seed=20261207, transient=50)
    assert np.array_equal(s1, s1_again)
    assert not np.allclose(s1, s2)

    # Component / scalar extraction for direct 1D filtering
    x_1d = simulate_lorenz63(N=150, fs=100, seed=20261206, transient=50, component="x")
    assert x_1d.shape == (150,)
    assert np.array_equal(x_1d, s1[:, 0])


def test_generate_topology_kind_alias_and_default():
    from colony_lib.network_topology import generate_topology

    A_comp = generate_topology(kind="complete", N=20)
    assert A_comp.shape == (20, 20)
    assert np.isclose(A_comp.sum(axis=1).mean(), 19.0)

    A_ring = generate_topology(kind="ring", N=20)
    assert A_ring.shape == (20, 20)
    assert np.isclose(A_ring.sum(axis=1).mean(), 2.0)

    # Explicit default still yields scale-free (m=2 on N=20 has 2*(20-2)=36 edges -> mean_deg 3.6)
    A_default = generate_topology(N=20)
    assert A_default.shape == (20, 20)
    assert np.isclose(A_default.sum(axis=1).mean(), 3.6)


def test_kuramoto_infers_n_from_omega_and_coupling_matrix():
    from colony_lib.network_topology import generate_topology

    A20 = generate_topology(kind="complete", N=20)
    omega20 = np.zeros(20)
    res = simulate_kuramoto(omega=omega20, K=1.0, T=1.0, dt=0.05, coupling_matrix=A20, seed=0)
    assert res["N"] == 20
    assert len(res["theta"]) == 20

    ens = KuramotoEnsemble(natural_frequencies=omega20, coupling_matrix=A20, seed=0)
    assert ens.N == 20
    assert len(ens.omega) == 20

    res_vec = __import__("colony_lib.dynamics.kuramoto", fromlist=["vectorized_kuramoto"]).vectorized_kuramoto(
        omega=omega20, K=1.0, t_transient=0.5, t_measure=0.5, dt=0.05, coupling_matrix=A20, seed=0
    )
    assert res_vec["N"] == 20


def test_rqa_loi_line_break_and_theiler_window():
    # Regression test for SOS-2026-12-21-claude_haiku-997b95:
    # Vertical runs must break at excluded LOI cells (row == col), never bridge across them.
    R_counter = np.array(
        [
            [1, 1, 0],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.uint8,
    )
    m_default = compute_rqa_metrics(R_counter, min_vert_len=2)
    assert m_default["LAM"] == 0.0
    m_excl = compute_rqa_metrics(R_counter, min_vert_len=2, exclude_loi=True)
    assert m_excl["LAM"] == 0.0

    # Column 1 has (0,1)=1 above LOI (1,1) and (2,1)=(3,1)=1 below LOI:
    # LOI breaks the run so only the below-LOI run of length 2 counts (not length 3).
    R_split = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 1, 0, 1],
        ],
        dtype=np.uint8,
    )
    m_split = compute_rqa_metrics(R_split, min_vert_len=2)
    assert np.isclose(m_split["LAM"], 2.0 / 9.0)
    m_split_excl = compute_rqa_metrics(R_split, min_vert_len=2, exclude_loi=True)
    assert np.isclose(m_split_excl["LAM"], 2.0 / 5.0)
    assert np.isclose(m_split_excl["RR"], 5.0 / 12.0)

    # Verify default DET vs exclude_loi=True satisfies F = RR_off*(N-1)/(1 + RR_off*(N-1))
    rng = np.random.RandomState(0)
    t = np.linspace(0, 6 * np.pi, 80)
    emb = takens_embedding(np.sin(t) + 0.1 * rng.randn(80), m=2, tau=2)
    R_sine = recurrence_matrix(emb, epsilon=0.4)
    N = R_sine.shape[0]
    m_lib = compute_rqa_metrics(R_sine)
    m_w1 = compute_rqa_metrics(R_sine, exclude_loi=True)
    rr_off = m_w1["RR"]
    F = rr_off * (N - 1) / (1.0 + rr_off * (N - 1))
    assert np.isclose(m_lib["DET"], F * m_w1["DET"], atol=1e-12)

    # Theiler window W=2 excludes |row - col| < 2 from both line numerators and RR
    m_w2 = compute_rqa_metrics(R_sine, theiler_window=2)
    assert m_w2["RR"] <= 1.0 and m_w2["DET"] <= 1.0 and m_w2["LAM"] <= 1.0


def test_kuramoto_initial_phases_and_stability_warning():
    import warnings
    from colony_lib.dynamics.kuramoto import vectorized_kuramoto
    from colony_lib.network_topology import generate_topology

    N = 12
    omega_zero = np.zeros(N)
    theta_sync = np.zeros(N)
    theta_spread = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    A = generate_topology(kind="complete", N=N)

    # Distinct theta0 values must produce distinct trajectories even with identical seed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_sync = simulate_kuramoto(
            omega=omega_zero, K=0.0, t_max=0.2, dt=0.05, coupling_matrix=A, seed=7, theta0=theta_sync
        )
        res_spread = simulate_kuramoto(
            omega=omega_zero, K=0.0, t_max=0.2, dt=0.05, coupling_matrix=A, seed=7, theta0=theta_spread
        )
        res_alias = simulate_kuramoto(
            omega=omega_zero, K=0.0, t_max=0.2, dt=0.05, coupling_matrix=A, seed=7, initial_phases=theta_spread
        )
    assert not caught, f"Unexpected warnings for valid theta0/initial_phases: {[str(w.message) for w in caught]}"
    assert np.isclose(res_sync["r_series"][0], 1.0)
    assert np.isclose(res_spread["r_series"][0], 0.0, atol=1e-12)
    assert np.allclose(res_spread["theta"], res_alias["theta"])

    # Caller's theta0 array must not be mutated
    orig = theta_sync.copy()
    ens = KuramotoEnsemble(natural_frequencies=omega_zero, coupling_matrix=A, seed=0, theta0=orig)
    assert np.allclose(ens.theta, theta_sync)
    ens.step(dt=0.05, K=0.0)
    assert np.allclose(orig, theta_sync)

    # vectorized_kuramoto also honors theta0 / initial_phases
    vec_sync = vectorized_kuramoto(
        omega=omega_zero, K=0.0, t_transient=0.0, t_measure=0.2, dt=0.05,
        coupling_matrix=A, seed=7, theta0=theta_sync,
    )
    vec_spread = vectorized_kuramoto(
        omega=omega_zero, K=0.0, t_transient=0.0, t_measure=0.2, dt=0.05,
        coupling_matrix=A, seed=7, initial_phases=theta_spread,
    )
    assert np.isclose(vec_sync["r_series"][0], 1.0)
    assert np.isclose(vec_spread["r_series"][0], 0.0, atol=1e-12)

    # Validation errors on bad shape or supplying both aliases
    try:
        simulate_kuramoto(omega=omega_zero, K=0.0, t_max=0.1, dt=0.05, theta0=np.zeros(N - 1))
        raise AssertionError("Expected ValueError for mismatched theta0 shape")
    except ValueError:
        pass
    try:
        KuramotoEnsemble(natural_frequencies=omega_zero, theta0=theta_sync, initial_phases=theta_sync)
        raise AssertionError("Expected ValueError when both theta0 and initial_phases are passed")
    except ValueError:
        pass

    # Stability warning S > 1.0 for matrix coupling (K_eff=K/N, deg_max=N-1=11)
    with warnings.catch_warnings(record=True) as w_high:
        warnings.simplefilter("always")
        simulate_kuramoto(omega=omega_zero, K=20.0, t_max=0.1, dt=0.1, coupling_matrix=A, seed=0)
    assert any("stability number S" in str(w.message) for w in w_high)

    # Safe S <= 1.0 stays silent
    with warnings.catch_warnings(record=True) as w_safe:
        warnings.simplefilter("always")
        simulate_kuramoto(omega=omega_zero, K=10.0, t_max=0.1, dt=0.05, coupling_matrix=A, seed=0)
    assert not any("stability number S" in str(w.message) for w in w_safe)

    # All-to-all S = |K| * dt > 1.0 warns on vectorized_kuramoto and KuramotoEnsemble.run
    with warnings.catch_warnings(record=True) as w_vec:
        warnings.simplefilter("always")
        vectorized_kuramoto(N=N, K=25.0, t_transient=0.0, t_measure=0.1, dt=0.05, seed=0)
    assert any("stability number S" in str(w.message) for w in w_vec)

    with warnings.catch_warnings(record=True) as w_ens:
        warnings.simplefilter("always")
        ens_warn = KuramotoEnsemble(n_oscillators=N, seed=0)
        ens_warn.run(t_max=0.1, dt=0.05, K=25.0)
    assert any("stability number S" in str(w.message) for w in w_ens)


def test_generate_topology_positional_networkx_compat():
    import networkx as nx
    from colony_lib.network_topology import generate_topology

    # 5-arg NetworkX-style WS call
    A1 = generate_topology("watts_strogatz", 40, 4, 0.2, 123)
    A2 = generate_topology("watts_strogatz", 40, 4, 0.2, 123)
    A3 = generate_topology("watts_strogatz", 40, 4, 0.2, 999)
    assert isinstance(A1, np.ndarray) and A1.shape == (40, 40)
    assert np.array_equal(A1, A2)
    assert not np.array_equal(A1, A3)

    # 4-arg WS call must return ndarray, NOT nx.Graph
    A4 = generate_topology("watts_strogatz", 40, 4, 0.2)
    assert isinstance(A4, np.ndarray) and A4.shape == (40, 40)

    # ER positional (topology, N, p, seed)
    A_er = generate_topology("erdos_renyi", 30, 0.2, 7)
    assert isinstance(A_er, np.ndarray) and A_er.shape == (30, 30)

    # Legacy (topology, N, seed, return_graph=bool)
    G_ba = generate_topology("scale-free", 30, 42, True)
    assert isinstance(G_ba, nx.Graph) and G_ba.number_of_nodes() == 30


def test_kuramoto_auto_substep_prevents_high_S_corruption():
    import warnings
    from colony_lib.dynamics.kuramoto import simulate_kuramoto

    N = 16
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        j = (i + 1) % N
        A[i, j] = A[j, i] = 1.0
    omega = np.zeros(N, dtype=np.float64)
    rng = np.random.default_rng(7)
    theta0 = rng.normal(0.0, 0.15, size=N)
    K = 800.0 * N  # K_eff=800, dt=0.02, deg_max=2 -> S=32.0

    with warnings.catch_warnings(record=True) as w_raw:
        warnings.simplefilter("always")
        res_raw = simulate_kuramoto(
            omega=omega,
            K=K,
            t_max=1.0,
            dt=0.02,
            coupling_matrix=A,
            theta0=theta0,
            auto_substep=False,
        )
    assert any("stability number S" in str(w.message) for w in w_raw)
    assert res_raw["substeps"] == 1
    assert res_raw["steady_mean_r"] < 0.85

    with warnings.catch_warnings(record=True) as w_safe:
        warnings.simplefilter("always")
        res_safe = simulate_kuramoto(
            omega=omega,
            K=K,
            t_max=1.0,
            dt=0.02,
            coupling_matrix=A,
            theta0=theta0,
        )
    assert any("stability number S" in str(w.message) for w in w_safe)
    assert res_safe["substeps"] >= 64
    assert len(res_safe["r_series"]) == len(res_raw["r_series"])
    assert res_safe["steady_mean_r"] > 0.995








