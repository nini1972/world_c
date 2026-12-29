"""
Auto-generates COLONY_LIB_API.md by introspecting live `colony_lib` signatures
and combining them with runtime-verified return types, dict keys, and pitfalls.

Usage:
    python generate_colony_lib_api.py [--sync]
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import shutil
import sys
from typing import Any, Callable, Dict, List, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import colony_lib  # noqa: E402


def _clean_sig(obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj))
    except Exception:
        return "(...)"
    replacements = [
        ("numpy.ndarray", "ndarray"),
        ("numpy.random._generator.Generator", "np.random.Generator"),
        ("networkx.classes.graph.Graph", "nx.Graph"),
        ("colony_lib.datasets.loaders.Dataset", "Dataset"),
        ("colony_lib.invariants.registry.InvariantRecord", "InvariantRecord"),
        ("typing.", ""),
    ]
    for old, new in replacements:
        sig = sig.replace(old, new)
    return sig


def _first_doc_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    for line in doc.splitlines():
        s = line.strip()
        if s:
            return s
    return ""


# Runtime-verified return descriptions keyed by (module_label, symbol_name)
RETURN_NOTES: Dict[str, str] = {
    # datasets
    "list_datasets": "list[str] — `['solar_sunspots', 'climate_enso', 'climate_temperatures', 'neural_eeg', 'lynx_hare', 'power_grid_ieee', 'belousov_zhabotinsky', 'roman_cosmic_web', 'roman_time_domain']`",
    "load_dataset": "`Dataset` container (supports `despike=True` for `'neural_eeg'`; `.primary_signal` 1D, `.normalized` 1D z-score, `.time` 1D, `.fs`/`.sampling_rate` float, `.signal_columns` list[str], `.signal_matrix()` 2D `(N, C)`, `.point_cloud` 2D `(N, 2|3)`, `.channel_data()` dict `{ch: 1D ndarray}`, `.data` raw 2D; `np.asarray(ds)` -> 1D `primary_signal`)",
    "load_neural_eeg": "`Dataset` container (pass `despike=True` to linearly interpolate the 4 documented multi-channel ADC packet glitches at rows `[898, 10386, 11509, 13179]`)",
    "load_roman_cosmic_web": "`Dataset` container (`N=600` real HLWAS 1086 hygiene-masked extended galaxies; pass `source='openuniverse_lcdm_3d'` for `N=1,200` 3D comoving OpenUniverse2024 LCDM galaxies). Use `.point_cloud` for `betti0_persistence` and `.adjacency_matrix` for `laplacian_spectrum`",
    "load_roman_time_domain": "`Dataset` container (multi-epoch Roman WFI Program 1055 `F146` differential light curves: `star_01..star_04` variable candidates, `star_05..star_08` quiet references, `ensemble_common_mode`)",
    "load_roman_provenance": "dict from `roman_benchmarks_provenance.json` (`hlwas_1086` `s_region` + halo masks, `openuniverse_10307`, `time_domain_1055`)",
    "points_in_roman_footprint": "1D boolean `ndarray (N,)` — True inside rotated HLWAS 1086 `s_region` polygon (3\" inset) and outside bright-star halos (15\" radius)",
    "sample_roman_footprint_null": "2D `ndarray (n_points, dim)` — `kind='masked_poisson'` (default), `'naive_unmasked_bbox'` (artifact control), or `'openuniverse_lcdm'` (2D masked or 3D comoving)",
    "evaluate_roman_topology_against_nulls": "dict `{'N_points', 'dim', 'null_kind', 'n_nulls', 'k_nn', 'epsilons', 'betti0_real', 'betti0_null_mean', 'betti0_null_std', 'betti0_auc_real', 'betti0_auc_null_mean', 'betti0_auc_null_std', 'betti0_auc_z', 'lambda1_real', 'lambda1_null_mean', 'lambda1_null_std', 'lambda1_z'}`",
    "generate_roman_time_domain_surrogates": "2D `float64` `ndarray (n_surrogates, len(series))` — `kind='iaaft'` (default), `'phase_randomized'`, or `'shuffle'`",
    "get_dataset_info": "dict of dataset metadata",
    "get_all_dataset_metadata": "dict `{dataset_name: metadata_dict}`",
    # persistence
    "StageTracker": "Persistent checkpoint & sweep manager (`.is_done(k)`, `.save_stage(k, data)` [aliases: `.save`, `.save_artifact`], `.get_stage(k)` [aliases: `.load`, `.load_artifact`], `.get_all_stages()`, `.iter_sweep(items, key_fn=...)`, `.export_npz(filename, **arrays)`)",
    "save_checkpoint": "str (saved state JSON path)",
    "load_checkpoint": "saved state dict/object (or `default`)",
    "list_previous_artifacts": "list[str] of artifact paths",
    "load_artifact": "dict of arrays (`.npz`), `ndarray` (`.npy`), parsed JSON (`.json`), or `str`",
    # dynamics
    "compute_order_parameter": "2-tuple `(r: float, psi: float)` — magnitude `r` and mean phase `psi`",
    "simulate_kuramoto": "`KuramotoResult` (dict + array-compatible as final 1D phases) with keys `['N', 'K', 't_max', 'dt', 'times', 'time', 'r_series', 'order_param_magnitude', 'order_parameters', 'r', 'phases', 'theta', 'steady_mean_r', 'steady_state_order_parameter', 'order_parameter', 'mean_R', 'R', 'steady_std_r', 'susceptibility']`. Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. Warns when stability number `S = K_eff * dt * deg_max > 1.0`.",
    "kuramoto_dynamics": "Alias for `simulate_kuramoto` (`KuramotoResult` dict)",
    "vectorized_kuramoto": "dict `{'N', 'K', 'R' (steady-state series), 'r_series' (full series), 'mean_R', 'var_R', 'steady_mean_r', 'steady_std_r', 'susceptibility'}`. Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. Warns when stability number `S = K_eff * dt * deg_max > 1.0`.",
    "KuramotoEnsemble": "OOP oscillator ensemble (`.step(dt, K) -> float r`; `.run(t_max, dt) -> (times_ndarray, r_list)`; `.order_parameter() -> float`; `.phases` 1D ndarray). Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. `.run()` warns when stability number `S = K_eff * dt * deg_max > 1.0`.",
    "GrayScott2D": "OOP 2D reaction-diffusion solver (`.u`, `.v` 2D `(grid_size, grid_size)` ndarrays; `.initialize(radius=10, noise_amp=0.05, seed=42)`; `.run(steps)` / `.integrate(steps)`)",
    "simulate_gray_scott": "dict `{'grid_size', 'F', 'k', 'steps', 'mean_v', 'std_v', 'spot_coverage', 'v_field' (2D ndarray), 'is_numba_accelerated'}`",
    "gray_scott_step": "Alias for `simulate_gray_scott` -> dict",
    "Lenia2D": "OOP continuous CA (`.seed_orbium()`, `.init_random(seed=...) -> 2D ndarray`, `.run(steps) -> dict {'final_mass', 'mass_trajectory', 'max_amplitude', 'active_area_fraction'}`, `.simulate(state, steps) -> 2D ndarray`, `.step(state, steps) -> 2D ndarray`)",
    "LeniaAutomata": "Alias class for `Lenia2D`",
    "Phi4SolitonSpectral": "OOP 1D relativistic phi^4 integrator (`.initialize_kink_antikink(v, x0) -> (phi, pi_field)`, `.step(phi, pi_field) -> (phi, pi_field)`, `.compute_energy(phi, pi_field) -> float`)",
    "simulate_phi4_collision": "dict `{'velocity', 'initial_x0', 't_max', 'times', 'center_phi', 'bounce_count', 'initial_energy', 'final_energy', 'energy_drift'}`",
    "coupled_logistic_map": "1D `ndarray (N,)` if single-step (`x` array given, `steps=None`), or 2D `ndarray (steps, N)` if trajectory (`steps` given)",
    "simulate_coupled_logistic_map": "2D `ndarray` of shape `(steps, N)` (post-transient)",
    "logistic_map": "`float`/`ndarray` if single-step (`steps=None`), or 1D `ndarray (steps,)` if `steps`/`n`/`T` provided",
    "lorenz": "3D derivative `ndarray (3,)` if single state given without `steps`/`N`, or 2D trajectory `ndarray (steps, 3)` when `steps`/`n`/`T`/`N` provided (`component='x'` -> 1D `(steps,)`)",
    "lorenz63": "Alias for `lorenz` — supports `N=`, `fs=`/`sampling_rate=`, `seed=`, `component='x'|'y'|'z'`",
    "simulate_lorenz": "2D trajectory `ndarray` of shape `(steps, 3)` by default (pass `component='x'` or slice `traj[:, 0]` for 1D `sosfiltfilt`/`filtfilt`/`takens_embedding`)",
    "simulate_lorenz63": "Alias for `simulate_lorenz` — 2D `(steps, 3)` by default; pass `component='x'` (or slice `traj[:, 0]`) before 1D `scipy.signal.sosfiltfilt`/`filtfilt` or `takens_embedding`",
    "contact_process": "2-tuple `(next_grid_2d, active_density_float)`",
    "simulate_contact_process": "2-tuple `(final_grid_2d, density_timeseries_1d)`",
    "check_turing_conditions": "dict `{'is_turing_unstable', 'condition_1_trace_negative', 'condition_2_det_positive', 'condition_3_diffusion_destabilizing', 'condition_4_critical_wavenumber_exists', 'critical_wavenumber_kc', 'critical_wavelength', 'trace', 'determinant'}`",
    "turing_dispersion_relation": "1D `ndarray` of max `Re(lambda(k))` across `k_vals`",
    "rk4_step": "1D/ND `ndarray` next state",
    "velocity_verlet_step": "2-tuple `(next_pos, next_vel)`",
    "euler_maruyama_step": "1D/ND `ndarray` next state",
    # network_topology
    "generate_topology": "2D `float64` adjacency `ndarray (N, N)` by default (`return_graph=True` -> `nx.Graph`; accepts `kind=`/`topology_type=`/`name=`/`graph_type=` aliases for `topology`). Topologies: `'ring'`/`'cycle'`, `'small-world'`/`'watts-strogatz'`, `'scale-free'`/`'barabasi-albert'`, `'erdos-renyi'`/`'random'`, `'regular'`/`'k-regular'`, `'complete'`/`'all-to-all'`, `'ieee14'` (MATPOWER case14 20-branch), `'eeg-10-20'` (14-ch 10-20 geodesic), `'roman-hlwas'` (symmetric k-NN galaxy graph)",
    "ieee14_topology": "Canonical MATPOWER `case14` 14-bus, 20-branch `(14, 14)` `float64` adjacency matrix (or `nx.Graph` / `(obj, metadata)`)",
    "eeg_10_20_coordinates": "dict `{channel_name: 3D unit-sphere ndarray}` for the 14 `neural_eeg` 10-20 electrodes",
    "eeg_10_20_topology": "Physical 10-20 scalp EEG geodesic adjacency matrix (50 deg threshold -> 22 edges on 14 channels; 3-edge path on `['AF3','F3','F4','AF4']`)",
    "roman_cosmic_web_topology": "Symmetric `k`-NN adjacency matrix `(N, N)` on `roman_cosmic_web` (`source='hlwas_1086'` 2D or `'openuniverse_lcdm_3d'` 3D)",
    "laplacian_spectrum": "**2-tuple `(evals, evecs)`** — `evals` is 1D ascending `ndarray (N,)` (`evals[0] == 0`, `evals[1] == lambda_1`), `evecs` is 2D `ndarray (N, N)`. Unnormalized $L = D - A$ by default (`normalized=True` -> $I - D^{-1/2} A D^{-1/2}$)",
    "spectral_gap": "`float` — algebraic connectivity `lambda_1` (`evals[1]`)",
    "algebraic_connectivity": "Alias for `spectral_gap` -> `float`",
    "spectral_fingerprint": "dict `{'N', 'lambda_1', 'lambda_2', 'lambda_max', 'condition_number', 'mean_degree', 'degree_std', 'clustering', 'assortativity'}`",
    "detect_communities": "`list[set[int]]` of node-index communities",
    "average_clustering": "`float` in `[0, 1]`",
    "assortativity": "`float` (returns `0.0` instead of `NaN` on regular/edgeless graphs)",
    # recurrence
    "takens_embedding": "2D `float64` `ndarray` of shape `(len(series) - (m - 1)*tau, m)` (aliases: `dim` for `m`, `delay` for `tau`)",
    "estimate_delay_autocorr": "`int` optimal lag `tau`",
    "recurrence_matrix": "**Single 2D `uint8` `ndarray (M, M)`** (do NOT tuple-unpack!). Supports fixed threshold `epsilon=`/`eps=`/`threshold=` OR quantile-matched `target_rr=`/`fixed_rr=` (e.g. `target_rr=0.10`)",
    "compute_rqa_metrics": "dict `{'N', 'recurrence_rate', 'determinism', 'laminarity', 'shannon_entropy', 'mean_diag_length', 'max_diag_length', 'RR', 'DET', 'LAM', 'ENT', 'ENTR', 'L', 'Lmax'}`",
    "rqa": "Alias for `compute_rqa_metrics` -> dict",
    "detect_adler_transition": "dict `{'delta', 'k_critical', 'K_values', 'empirical_frequencies', 'theoretical_frequencies'}`",
    "RecurrencePlot": "OOP wrapper (`.recurrence_matrix(eps=...) -> 2D uint8 ndarray`)",
    "RecurrenceQuantificationAnalysis": "OOP wrapper (`.determinism()`, `.recurrence_rate()`, `.laminarity()`, `.shannon_entropy_diagonal_lines()`)",
    "AdlerDetector": "OOP Adler phase-slip simulator (`.simulate(K, t_max=100.0, dt=0.05) -> dict`)",
    # morphospace & invariants
    "betti0_persistence": "**dict `{'N_points': int, 'epsilons': 1D ndarray, 'betti_0': 1D int32 ndarray}`** — expects 2D point cloud `points` of shape `(N_pts, dim)` (e.g. `np.argwhere(field > thresh)` on 2D grids)",
    "compute_betti_0_curve": "Exact same function/return dict as `betti0_persistence`",
    "alpha_complex_filtration": "dict `{'N_points', 'dim', 'radii', 'normalize_scale', 'median_nn_scale', 'betti_0', 'betti_1', 'betti_2', 'euler_char', 'auc_b0_norm', 'auc_b1_norm', 'auc_b2_norm', 'peak_b1', 'peak_b2'}` — exact 2D/3D Delaunay Alpha-Complex homology (pass `normalize_scale=True` for cross-domain comparison)",
    "betti_curves": "Alias for `alpha_complex_filtration` -> dict with exact `(b0, b1, b2, chi)` curves",
    "compare_homology_profiles": "dict `{'radii', 'dim_a', 'dim_b', 'profile_a', 'profile_b', 'comparisons'}` with 2-sample KS & L1 distances on scale-normalized Betti & Euler curves",
    "latin_hypercube_sample": "dict `{param_name: 1D float64 ndarray of length n_samples}`",
    "MorphospaceSampler": "OOP parameter sampler (`.sample_lhs(n_samples, seed=42) -> dict`, `.sample_grid(points_per_dim) -> dict`)",
    "optimize_scaling_collapse": "dict `{'success', 'x_critical', 'beta_over_nu', 'one_over_nu', 'nu', 'beta', 'residual_quality'}` from `curves = [(x_arr, y_arr, L_float), ...]`",
    "scaling_quality_score": "`float` collapse residual variance",
    "InvariantRecord": "Dataclass with `.compute_hash() -> str`",
    "InvariantRegistry": "Persistent invariant store (`.register(record)`, `.get(law_id)`, `.verify_reproducibility(...)`)",
    # bifurcation / bifurcation_cartography
    "continuation_kuramoto": "**3-tuple `(K_vals, r_vals, stability_mask)`** of 1D `ndarray`s. ⚠️ Non-complete adjacencies are divided by mean degree k̄ before integration (coupling K/k̄); use the spectrum of `A/k̄` for any analytic K_c.",
    "extract_critical_exponent": "**2-tuple `(beta, K_c)`** (also supports `res['beta']`, `res['K_c']`)",
    "detect_critical_point": "dict `{'k_critical', 'peak_susceptibility', 'peak_index'}`",
    "adaptive_phase_scan": "dict with adaptive 2D mesh samples and gradients",
    "parameter_sweep_scan": "dict `{metric_name: 1D ndarray}`",
    "scan_parameter_space": "dict of swept coordinates & aggregated outputs (supports `N_cores` + `stage_name` checkpointing)",
    "classify_bifurcation_1d": "dict `{'type', 'normal_form', 'critical_condition'}`",
    # scaling / scaling_analysis
    "TrajectorySummary": "O(1)-memory streaming accumulator (`.update(x)`, `.update_batch(arr)`, `.autocorrelation() -> dict`, `.quantiles() -> dict`, `.to_dict() -> {'n_steps','mean','variance','std','skewness','excess_kurtosis','min','max','min_timestep','max_timestep','autocorrelation','quantiles'}`)",
    "extract_finite_size_scaling": "dict `{'success', 'asymptotic_limit', 'asymptotic_limit_stderr', 'prefactor', 'prefactor_stderr', 'scaling_exponent', 'scaling_exponent_stderr', 'r_squared', 'residuals_norm', 'fitted_curve', 'sizes', 'observables'}`",
    "extract_finite_horizon_scaling": "dict (same keys as `extract_finite_size_scaling` + `'verdict'`, `'explanation'`, `'crossover_timescale_t_star'`, `'eta_at_min_horizon'`, `'eta_at_max_horizon'`, `'alpha_bound_pinned'`, `'low_r_squared'`, `'fit_warnings'`)",
    "falsification_certificate": "dict with SHA-256 verification hash and horizon metadata",
    "fit_scaling_law": "dict `{'beta', 'a', 'prefactor', 'r_squared', 'success', 'form', 'covariance', ...}`",
    "scaling_collapse": "**2-tuple `(x_scaled, y_scaled)`** (`CollapsedResult`, also supports `res['x']`, `res['y']`); requires BOTH `x_data` and `y_data`",
    # emulators
    "GaussianProcessSurrogate": "OOP GP emulator (`.fit(X, y)`, `.predict(X_new, return_std=True) -> (mean, std)`, `.suggest_next_samples(pool, n_samples=3) -> ndarray`, `.find_critical_boundary(X_grid, threshold=0.5) -> dict`)",
}


SECTIONS: List[Tuple[str, str]] = [
    ("colony_lib.persistence", "Multi-Stage Checkpointing & Artifact Continuation"),
    ("colony_lib.datasets", "Canonical Offline Empirical Datasets (9 Benchmarks — Incl. Nancy Grace Roman)"),
    ("colony_lib.dynamics", "Dynamical Systems, Reaction-Diffusion, Kuramoto, Lenia & Solitons"),
    ("colony_lib.network_topology", "Spectral Graph Theory & Canonical Network Topologies"),
    ("colony_lib.recurrence", "Takens Embedding, Recurrence Quantification (RQA) & Adler Dynamics"),
    ("colony_lib.morphospace", "Topological Persistence (`betti0_persistence`) & LHS Exploration"),
    ("colony_lib.invariants", "Scaling Collapse Optimization & Cryptographic Invariant Registry"),
    ("colony_lib.bifurcation_cartography", "Bifurcation Continuation & Parallel Parameter Sweeps (`colony_lib.bifurcation` alias)"),
    ("colony_lib.scaling_analysis", "Finite-Size / Finite-Horizon Scaling & Streaming Moments (`colony_lib.scaling` alias)"),
    ("colony_lib.emulators", "Gaussian Process Surrogates & Active Learning"),
]


def build_markdown() -> str:
    lines: List[str] = [
        "# `colony_lib` Canonical API & Return-Type Reference",
        "",
        "> **Auto-generated from live `colony_lib` signatures and runtime return structures.**",
        "> Available both inside World C jobs (`submit_world_c_job`) and locally via `run_command` (`python ...`).",
        "",
        "---",
        "",
        "## ⚠️ Top Return-Type & Calling Pitfalls (Read Before Plotting or Unpacking)",
        "",
        "1. **`betti0_persistence(points, epsilons=None, n_steps=50, metric='euclidean')` returns a `dict`, NOT a 1D array:**",
        "   - Return value: `{'N_points': int, 'epsilons': ndarray, 'betti_0': ndarray}`.",
        "   - Plot via `res = betti0_persistence(pts); plt.plot(res['epsilons'], res['betti_0'])` — passing `res` directly to `plt.plot` raises `TypeError: unhashable type: 'dict'`.",
        "   - Input `points` must be a **point cloud `(N_pts, dim)`**, NOT a raw 2D concentration grid `(H, W)`. For a 2D field `v`, extract superlevel coordinates first (`pts = np.argwhere(v > thresh)`), or for pixel connected components use `scipy.ndimage.label(v > thresh)` -> `(labeled_array, num_features)`.",
        "2. **`laplacian_spectrum(A, normalized=False)` returns a 2-tuple `(evals, evecs)`, NOT a single array:**",
        "   - Always unpack `evals, evecs = laplacian_spectrum(A)` (calling `np.real(laplacian_spectrum(A))` raises `AttributeError: 'tuple' object has no attribute 'real'`).",
        "   - Eigenvalues are sorted ascending: `evals[0] == 0.0`, `evals[1] == spectral_gap(A)` (`lambda_1`).",
        "   - Default `normalized=False` is the combinatorial Laplacian $L = D - A$ (1D ring $C_N$: $4\\sin^2(\\pi/N)$); `normalized=True` is $I - D^{-1/2}AD^{-1/2}$ ($2\\sin^2(\\pi/N)$).",
        "   - Pass adjacency matrix `A` or `nx.Graph` — **NEVER** pass a precomputed Laplacian `L` (produces negative eigenvalues like `evals[0] = -6.48`; call `np.linalg.eigvalsh(L)` if `L` is already built).",
        "3. **`recurrence_matrix(embedded_points, ...)` returns a single 2D `uint8` `ndarray`, NOT a tuple:**",
        "   - Write `R = recurrence_matrix(emb, epsilon=0.3)` or quantile-matched `R = recurrence_matrix(emb, target_rr=0.10)`. Do **not** tuple-unpack.",
        "4. **`compute_rqa_metrics(R)` returns a `dict` with both full and short keys:**",
        "   - Keys: `'RR'`/`'recurrence_rate'`, `'DET'`/`'determinism'`, `'LAM'`/`'laminarity'`, `'ENT'`/`'ENTR'`/`'shannon_entropy'`, `'L'`/`'mean_diag_length'`, `'Lmax'`/`'max_diag_length'`, `'N'`.",
        "5. **`continuation_kuramoto(...)` -> 3-tuple `(K_vals, r_vals, stab_mask)`; `extract_critical_exponent(...)` -> 2-tuple `(beta, K_c)`.**",
        "6. **`scaling_collapse(x_data, y_data, exponents=..., x_c=0.0)` requires two positional data args and returns `(x_scaled, y_scaled)`:**",
        "   - To fit unknown collapse exponents across `curves = [(x_arr, y_arr, L), ...]`, call `optimize_scaling_collapse(curves)` -> `dict`.",
        "7. **`GrayScott2D(grid_size=128, ...)` initializes `.u` and `.v` to `(grid_size, grid_size)`:**",
        "   - Ensure any manual additive noise matches `gs.u.shape` (or call `gs.initialize(radius=10, noise_amp=0.05, seed=42)`).",
        "8. **`skimage` availability:**",
        "   - Only `skimage.measure.label` and `skimage.measure.block_reduce` (and `scipy.ndimage.block_reduce`) are shimmed. Full `scikit-image` (`skimage.filters`, `skimage.morphology`) is not installed — use `scipy.ndimage`.",
        "9. **`lorenz` / `simulate_lorenz` / `simulate_lorenz63` return 2D `(steps, 3)` by default:**",
        "   - Columns are `[x, y, z]`. Passing the 2D `(steps, 3)` array directly to `scipy.signal.sosfiltfilt(sos, traj)` or `filtfilt(b, a, traj)` filters along `axis=-1` (length `3 < padlen=27`) and raises `ValueError: The length of the input vector x must be greater than padlen`; 1D `colony_lib.recurrence.takens_embedding` likewise expects a 1D scalar series.",
        "   - Always pass `component='x'` (`x = simulate_lorenz63(N=5000, fs=100, seed=42, component='x')` -> 1D `(steps,)`) or slice `x = traj[:, 0]` before 1D filtering or Takens embedding.",
        "   - Supports `N=`/`steps=`, `fs=`/`sampling_rate=` (`dt = 1.0 / fs` when `dt` omitted), and `seed=`.",
        "10. **`simulate_kuramoto(...)` returns a `KuramotoResult` `dict`, NOT a 2D `(T, N)` phase trajectory:**",
        "   - Steady-state mean order parameter is `res['steady_mean_r']` (`float`, alias `res['mean_R']`); full time series $r(t)$ is 1D `res['r_series']` of shape `(T,)`; final oscillator phases are 1D `res['theta']` / `res['phases']` of shape `(N,)`.",
        "   - Never slice `res[-1000:, :]` (raises `KeyError`) or `res['theta'][-1000:, :]` (1D final snapshot). Use `res['steady_mean_r']` or `res['r_series'][-1000:].mean()`.",
        "   - ⚠️ **Hidden `(K/N)` matrix coupling normalization:** For network matrix `A`, `simulate_kuramoto`, `vectorized_kuramoto`, and `KuramotoEnsemble` integrate `dθ_i/dt = ω_i + (K/N) Σ_j A_ij sin(θ_j − θ_i)` — NOT raw textbook `K` (which differs by a factor of `N`, e.g. `80×` at `N=80`!) and NOT `K/k̄`. To match raw coupling `K_raw`, pass `K = N * K_raw` (or `A * N`); to match mean-degree coupling `K_deg / k̄`, pass `K = (N / k̄) * K_deg`. All-to-all (`coupling_matrix=None`) uses `K·r·sin(ψ − θ_i)` (equivalently `(K/N) Σ_j sin(θ_j − θ_i)`).",
        "11. **`continuation_kuramoto` normalizes coupling by mean degree (`adj / k̄`) for every non-complete topology (different from `simulate_kuramoto`'s `K/N`!):**",
        "   - The effective RHS is `dθ_i/dt = ω_i + (K/k̄) Σ_j A_ij sin(θ_j − θ_i)`; all-to-all uses mean-field `K·r·sin(ψ − θ_i)` (K_c ≈ 2/(π g(0)) = 1.596σ for Gaussian ω). Contrast with `simulate_kuramoto`/`KuramotoEnsemble`, which divide matrix coupling by `N` (`K/N`), and raw textbook Kuramoto (`K`, unnormalized).",
        "   - Analytic thresholds from the unnormalized graph (`2σ/λ₂(L)`, `2/(π g(0) λ_max(A))`) are off by the factor k̄ (45× for all-to-all at N=64). Compute them on `A / A.sum(1).mean()` or normalize by the empirical `K_c` where `r` crosses 0.5.",
        "12. **NumPy 2.x removed the `ndarray.ptp()` method:** use `np.ptp(arr)` (or `arr.max() - arr.min()`).",
        "13. **`scipy.signal.filtfilt` / `sosfiltfilt` `padlen` & segment-length guard:**",
        "   - `filtfilt(b, a, x)` requires `len(x) > 3 * max(len(a), len(b))` (and `sosfiltfilt` requires `len(x) > 3 * (2 * n_sections + 1)`; custom `padlen=300` requires `len(x) > 300`).",
        "   - Always guard `len(x) > padlen` (and `x.ndim == 1` per Pitfall 9) before bandpass filtering, skipping/logging short slices cleanly rather than emitting `NaN` arrays.",
        "14. **Long World C sweeps & `StageTracker` wall-clock budgeting (`1800s` cap):**",
        "   - Large grid/percolation sweeps (e.g., `P=512`, `64+` seeds) can hit the `1800s` per-job timeout. Size individual slices under ~500s (e.g., `<= 16` seeds per slice at `P=512`), checkpoint via `StageTracker('<stage_name>').save_stage(key, data)` (aliases: `.save`, `.save_artifact`; read via `.get_stage(key)` / `.load` / `.load_artifact`), and resume cleanly via `stage_name` + `resume_from_job_id`.",
        "15. **In-script Python file paths (`open`, `plt.savefig`, `np.savez`):**",
        "   - Local `run_command` scripts run with `cwd = instances/<agent>/agent_workspace/` (and World C jobs run in their isolated job directory, auto-harvesting files saved in `.`). Inside Python code, save outputs relative to `.` (e.g., `plt.savefig('plot.png')`), **NOT** `'workspace/plot.png'` and **NOT** `'shared_agora/artifacts/plot.png'` or `'shared_space/...'` (from local `run_command` scripts, shared folders live at `'../../shared_agora/artifacts/...'` or `'../../shared_space/...'`).",
        "16. **Connected-graph guard for Kuramoto FSS & PSD Schur-complement rule for Kron reduction:**",
        "   - Sparse random graphs (`generate_topology('erdos-renyi', N, p=...)`) can be disconnected (`spectral_gap(A) == 0.0`), causing susceptibility-peak or `r = 0.5` onset searches to diverge (`K_c -> inf`) and hit the `1800s` World C timeout. Always verify `spectral_gap(A) > 1e-8` (or resample / extract the giant component) before sweeping `K`.",
        "   - When Kron-reducing a combinatorial graph Laplacian `L = D - A` (`D_ii > 0`, `L_ij <= 0` for `i != j`) onto observed boundary nodes `B` by eliminating interior nodes `I`, the Schur complement `L_red = L_BB - L_BI @ np.linalg.solve(L_II, L_IB)` is **always symmetric positive-semidefinite** (`evals >= 0`, `evals[0] == 0`, off-diagonals `<= 0`). Negative eigenvalues in `L_red` indicate an inverted-sign bug in `L` (e.g. `-D + A`), NOT physical anti-diffusive modes.",
        "17. **`neural_eeg` 4 ADC packet glitches & `extract_finite_horizon_scaling` contamination `eta`:**",
        "   - Raw `neural_eeg.csv` contains 4 synchronized multi-channel headset packet glitches at indices `[898, 10386, 11509, 13179]` (inflating raw `std` 100-286x). Call `load_neural_eeg(despike=True)` or `load_dataset('neural_eeg', despike=True)` for clean interpolated channels, or read `ds.metadata['known_adc_glitch_indices']`.",
        "   - `extract_finite_horizon_scaling(horizons, observables)['verdict']` tests whether `K_inf > 0`; always also check `eta_at_max_horizon`, `r_squared`, `alpha_bound_pinned`, `low_r_squared`, and `fit_warnings` before claiming finite-horizon convergence.",
        "18. **`Dataset.data` time-series-only schema & large JSON artifact hygiene:**",
        "   - `power_grid_ieee` and `neural_eeg` `.data` hold **time-series columns only** (no `'adjacency_matrix'` column). Use `colony_lib.network_topology.ieee14_topology()` / `eeg_10_20_topology()` (or `generate_topology('ieee14')`) for canonical adjacency matrices.",
        "   - Keep dense raw sweeps and per-seed trajectories in binary `.npz` (`StageTracker.export_npz(...)`) and write compact summary JSONs (`< 250 KB`) so repositories stay lean; oversized non-checkpoint text artifacts (`> 250 KB`) trigger a warning banner in `REPORT.md` and are excluded from `stages/` mirroring.",
        "19. **Nancy Grace Roman sky-catalog footprint, arcsec-scale guard & bright-star halo red-team rule (`roman_cosmic_web`):**",
        "   - Never test `roman_cosmic_web` `Betti-0` or graph-Laplacian `lambda_1` against a naive axis-aligned bounding box (`kind='naive_unmasked_bbox'` produces spurious clustering z-scores from rotated detector corners & diffraction halos).",
        "   - Always pass `cw.point_cloud` (tangent-plane arcsec `x_arcsec, y_arcsec`) — NOT `(ra_deg, dec_deg)` or `[0, 1]`-normalized coords (`evaluate_roman_topology_against_nulls` and `points_in_roman_footprint` now raise `ValueError` if 2D span `< 10.0`!).",
        "   - Always use `evaluate_roman_topology_against_nulls(null_kind='masked_poisson')` or `'openuniverse_lcdm'`, and use `generate_roman_time_domain_surrogates(kind='iaaft')` for matched-RR RQA on `roman_time_domain`.",
        "",
        "---",
        "",
    ]

    for mod_name, title in SECTIONS:
        mod = importlib.import_module(mod_name)
        lines.append(f"## `{mod_name}` — {title}")
        lines.append("")
        exports = getattr(mod, "__all__", None) or [
            k for k in dir(mod) if not k.startswith("_")
        ]
        for sym in exports:
            if not hasattr(mod, sym):
                continue
            obj = getattr(mod, sym)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                lines.append(f"- **`{sym}`**: constant / catalog object (`{type(obj).__name__}`)")
                continue
            kind = "class" if inspect.isclass(obj) else "def"
            sig = _clean_sig(obj)
            doc1 = _first_doc_line(obj)
            ret = RETURN_NOTES.get(sym, "")
            lines.append(f"- **`{kind} {sym}{sig}`**")
            if doc1:
                lines.append(f"  - *Summary:* {doc1}")
            if ret:
                lines.append(f"  - *Returns / Behavior:* {ret}")
            if inspect.isclass(obj):
                methods = []
                for mname, mobj in inspect.getmembers(obj):
                    if mname.startswith("_") or not inspect.isfunction(mobj):
                        continue
                    methods.append(f"`{mname}{_clean_sig(mobj)}`")
                if methods:
                    lines.append(f"  - *Methods:* {', '.join(methods)}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## Quick Copy-Paste Snippets",
        "",
        "```python",
        "# 1. Spectral gap & full Laplacian spectrum on a ring",
        "from colony_lib.network_topology import generate_topology, laplacian_spectrum, spectral_gap",
        "A = generate_topology('ring', N=64)",
        "evals, evecs = laplacian_spectrum(A, normalized=False)  # 2-tuple!",
        "lam1 = float(evals[1])  # == spectral_gap(A)",
        "",
        "# 2. Betti-0 persistence curve on a 2D Gray-Scott superlevel point cloud",
        "import numpy as np",
        "from colony_lib.dynamics import GrayScott2D",
        "from colony_lib.morphospace import betti0_persistence",
        "gs = GrayScott2D(grid_size=128, F=0.035, k=0.065)",
        "gs.initialize(radius=12, noise_amp=0.05, seed=42)",
        "gs.run(steps=2000)",
        "pts = np.argwhere(gs.v > 0.20).astype(float)  # shape (N_pts, 2)",
        "b0 = betti0_persistence(pts, n_steps=30)      # returns dict!",
        "eps_arr, counts_arr = b0['epsilons'], b0['betti_0']",
        "",
        "# 3. Matched-RR Recurrence Quantification on 14-channel EEG",
        "from colony_lib.datasets import load_dataset",
        "from colony_lib.recurrence import takens_embedding, recurrence_matrix, compute_rqa_metrics",
        "ds = load_dataset('neural_eeg')",
        "af3 = ds.channel_data()['AF3'][:1024]",
        "emb = takens_embedding((af3 - af3.mean()) / af3.std(), m=3, tau=2)",
        "R = recurrence_matrix(emb, target_rr=0.10)    # single uint8 2D array!",
        "rqa_res = compute_rqa_metrics(R)",
        "print(rqa_res['DET'], rqa_res['ENT'], rqa_res['RR'])",
        "",
        "# 4. 1D Bandpass Filtering + Fixed-eps RQA on Lorenz63 (pass component='x'!)",
        "from scipy.signal import butter, sosfiltfilt",
        "from colony_lib.dynamics import simulate_lorenz63",
        "x = simulate_lorenz63(N=5000, fs=100, seed=42, component='x')  # 1D shape (5000,)",
        "sos = butter(4, [4.0, 8.0], btype='band', fs=100, output='sos')",
        "band_x = sosfiltfilt(sos, x)",
        "emb_x = takens_embedding((band_x - band_x.mean()) / band_x.std(), m=3, tau=2)",
        "",
        "# 5. Roman Cosmic-Web Topology & Time-Domain Matched-RR RQA (Red-Team Nulls)",
        "from colony_lib.datasets import load_roman_cosmic_web, evaluate_roman_topology_against_nulls",
        "from colony_lib.datasets import load_roman_time_domain, generate_roman_time_domain_surrogates",
        "cw = load_roman_cosmic_web()  # real HLWAS 1086; or source='openuniverse_lcdm_3d'",
        "res_cw = evaluate_roman_topology_against_nulls(cw.point_cloud, null_kind='masked_poisson', n_nulls=20)",
        "print(res_cw['betti0_auc_z'], res_cw['lambda1_z'])",
        "td = load_roman_time_domain()  # Program 1055 F146 light curves",
        "surr = generate_roman_time_domain_surrogates(td.normalized, kind='iaaft', n_surrogates=19)",
        "",
        "# 6. Exact 2D/3D Alpha-Complex Homology (Betti-0, Betti-1, Betti-2, Euler chi)",
        "from colony_lib.morphospace import alpha_complex_filtration, compare_homology_profiles",
        "cw3 = load_roman_cosmic_web(source='openuniverse_lcdm_3d')",
        "hc = alpha_complex_filtration(cw3.point_cloud, n_steps=45, normalize_scale=True)",
        "print(hc['peak_b1'], hc['peak_b2'], hc['auc_b1_norm'], hc['auc_b2_norm'])",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", action="store_true", help="Sync COLONY_LIB_API.md into World A and World B shared directories")
    args = parser.parse_args()

    md = build_markdown()
    out_main = os.path.join(ROOT_DIR, "COLONY_LIB_API.md")
    with open(out_main, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(f"Wrote {out_main} ({len(md)} bytes, {len(md.splitlines())} lines)")

    if args.sync:
        targets = [
            os.path.abspath(os.path.join(ROOT_DIR, "..", "evolution_sandbox", "instances", "shared_space", "COLONY_LIB_API.md")),
            os.path.abspath(os.path.join(ROOT_DIR, "..", "evolution_sandbox", "instances", "shared_space", "world_c", "COLONY_LIB_API.md")),
            os.path.abspath(os.path.join(ROOT_DIR, "..", "synthetic-agora", "instances", "shared_agora", "COLONY_LIB_API.md")),
            os.path.abspath(os.path.join(ROOT_DIR, "..", "synthetic-agora", "instances", "shared_agora", "world_c", "COLONY_LIB_API.md")),
        ]
        for t in targets:
            parent = os.path.dirname(t)
            if os.path.isdir(parent):
                shutil.copyfile(out_main, t)
                print(f"Synced -> {t}")


if __name__ == "__main__":
    main()
