# `colony_lib` Canonical API & Return-Type Reference

> **Auto-generated from live `colony_lib` signatures and runtime return structures.**
> Available both inside World C jobs (`submit_world_c_job`) and locally via `run_command` (`python ...`).

---

## ⚠️ Top Return-Type & Calling Pitfalls (Read Before Plotting or Unpacking)

1. **`betti0_persistence(points, epsilons=None, n_steps=50, metric='euclidean')` returns a `dict`, NOT a 1D array:**
   - Return value: `{'N_points': int, 'epsilons': ndarray, 'betti_0': ndarray}`.
   - Plot via `res = betti0_persistence(pts); plt.plot(res['epsilons'], res['betti_0'])` — passing `res` directly to `plt.plot` raises `TypeError: unhashable type: 'dict'`.
   - Input `points` must be a **point cloud `(N_pts, dim)`**, NOT a raw 2D concentration grid `(H, W)`. For a 2D field `v`, extract superlevel coordinates first (`pts = np.argwhere(v > thresh)`), or for pixel connected components use `scipy.ndimage.label(v > thresh)` -> `(labeled_array, num_features)`.
2. **`laplacian_spectrum(A, normalized=False)` returns a 2-tuple `(evals, evecs)`, NOT a single array:**
   - Always unpack `evals, evecs = laplacian_spectrum(A)` (calling `np.real(laplacian_spectrum(A))` raises `AttributeError: 'tuple' object has no attribute 'real'`).
   - Eigenvalues are sorted ascending: `evals[0] == 0.0`, `evals[1] == spectral_gap(A)` (`lambda_1`).
   - Default `normalized=False` is the combinatorial Laplacian $L = D - A$ (1D ring $C_N$: $4\sin^2(\pi/N)$); `normalized=True` is $I - D^{-1/2}AD^{-1/2}$ ($2\sin^2(\pi/N)$).
   - Pass adjacency matrix `A` or `nx.Graph` — **NEVER** pass a precomputed Laplacian `L` (produces negative eigenvalues like `evals[0] = -6.48`; call `np.linalg.eigvalsh(L)` if `L` is already built).
3. **`recurrence_matrix(embedded_points, ...)` returns a single 2D `uint8` `ndarray`, NOT a tuple:**
   - Write `R = recurrence_matrix(emb, epsilon=0.3)` or quantile-matched `R = recurrence_matrix(emb, target_rr=0.10)`. Do **not** tuple-unpack.
4. **`compute_rqa_metrics(R)` returns a `dict` with both full and short keys:**
   - Keys: `'RR'`/`'recurrence_rate'`, `'DET'`/`'determinism'`, `'LAM'`/`'laminarity'`, `'ENT'`/`'ENTR'`/`'shannon_entropy'`, `'L'`/`'mean_diag_length'`, `'Lmax'`/`'max_diag_length'`, `'N'`.
5. **`continuation_kuramoto(...)` -> 3-tuple `(K_vals, r_vals, stab_mask)`; `extract_critical_exponent(...)` -> 2-tuple `(beta, K_c)`.**
6. **`scaling_collapse(x_data, y_data, exponents=..., x_c=0.0)` requires two positional data args and returns `(x_scaled, y_scaled)`:**
   - To fit unknown collapse exponents across `curves = [(x_arr, y_arr, L), ...]`, call `optimize_scaling_collapse(curves)` -> `dict`.
7. **`GrayScott2D(grid_size=128, ...)` initializes `.u` and `.v` to `(grid_size, grid_size)`:**
   - Ensure any manual additive noise matches `gs.u.shape` (or call `gs.initialize(radius=10, noise_amp=0.05, seed=42)`).
8. **`skimage` availability:**
   - Only `skimage.measure.label` and `skimage.measure.block_reduce` (and `scipy.ndimage.block_reduce`) are shimmed. Full `scikit-image` (`skimage.filters`, `skimage.morphology`) is not installed — use `scipy.ndimage`.
9. **`lorenz` / `simulate_lorenz` / `simulate_lorenz63` return 2D `(steps, 3)` by default:**
   - Columns are `[x, y, z]`. Passing the 2D `(steps, 3)` array directly to `scipy.signal.sosfiltfilt(sos, traj)` or `filtfilt(b, a, traj)` filters along `axis=-1` (length `3 < padlen=27`) and raises `ValueError: The length of the input vector x must be greater than padlen`; 1D `colony_lib.recurrence.takens_embedding` likewise expects a 1D scalar series.
   - Always pass `component='x'` (`x = simulate_lorenz63(N=5000, fs=100, seed=42, component='x')` -> 1D `(steps,)`) or slice `x = traj[:, 0]` before 1D filtering or Takens embedding.
   - Supports `N=`/`steps=`, `fs=`/`sampling_rate=` (`dt = 1.0 / fs` when `dt` omitted), and `seed=`.
10. **`simulate_kuramoto(...)` returns a `KuramotoResult` `dict`, NOT a 2D `(T, N)` phase trajectory:**
   - Steady-state mean order parameter is `res['steady_mean_r']` (`float`, alias `res['mean_R']`); full time series $r(t)$ is 1D `res['r_series']` of shape `(T,)`; final oscillator phases are 1D `res['theta']` / `res['phases']` of shape `(N,)`.
   - Never slice `res[-1000:, :]` (raises `KeyError`) or `res['theta'][-1000:, :]` (1D final snapshot). Use `res['steady_mean_r']` or `res['r_series'][-1000:].mean()`.
   - ⚠️ **Hidden `(K/N)` matrix coupling normalization:** For network matrix `A`, `simulate_kuramoto`, `vectorized_kuramoto`, and `KuramotoEnsemble` integrate `dθ_i/dt = ω_i + (K/N) Σ_j A_ij sin(θ_j − θ_i)` — NOT raw textbook `K` (which differs by a factor of `N`, e.g. `80×` at `N=80`!) and NOT `K/k̄`. To match raw coupling `K_raw`, pass `K = N * K_raw` (or `A * N`); to match mean-degree coupling `K_deg / k̄`, pass `K = (N / k̄) * K_deg`. All-to-all (`coupling_matrix=None`) uses `K·r·sin(ψ − θ_i)` (equivalently `(K/N) Σ_j sin(θ_j − θ_i)`).
11. **`continuation_kuramoto` normalizes coupling by mean degree (`adj / k̄`) for every non-complete topology (different from `simulate_kuramoto`'s `K/N`!):**
   - The effective RHS is `dθ_i/dt = ω_i + (K/k̄) Σ_j A_ij sin(θ_j − θ_i)`; all-to-all uses mean-field `K·r·sin(ψ − θ_i)` (K_c ≈ 2/(π g(0)) = 1.596σ for Gaussian ω). Contrast with `simulate_kuramoto`/`KuramotoEnsemble`, which divide matrix coupling by `N` (`K/N`), and raw textbook Kuramoto (`K`, unnormalized).
   - Analytic thresholds from the unnormalized graph (`2σ/λ₂(L)`, `2/(π g(0) λ_max(A))`) are off by the factor k̄ (45× for all-to-all at N=64). Compute them on `A / A.sum(1).mean()` or normalize by the empirical `K_c` where `r` crosses 0.5.
12. **NumPy 2.x removed the `ndarray.ptp()` method:** use `np.ptp(arr)` (or `arr.max() - arr.min()`).
13. **`scipy.signal.filtfilt` / `sosfiltfilt` `padlen` & segment-length guard:**
   - `filtfilt(b, a, x)` requires `len(x) > 3 * max(len(a), len(b))` (and `sosfiltfilt` requires `len(x) > 3 * (2 * n_sections + 1)`; custom `padlen=300` requires `len(x) > 300`).
   - Always guard `len(x) > padlen` (and `x.ndim == 1` per Pitfall 9) before bandpass filtering, skipping/logging short slices cleanly rather than emitting `NaN` arrays.
14. **Long World C sweeps & `StageTracker` wall-clock budgeting (`1800s` cap):**
   - Large grid/percolation sweeps (e.g., `P=512`, `64+` seeds) can hit the `1800s` per-job timeout. Size individual slices under ~500s (e.g., `<= 16` seeds per slice at `P=512`), checkpoint via `StageTracker('<stage_name>').save_stage(key, data)` (aliases: `.save`, `.save_artifact`; read via `.get_stage(key)` / `.load` / `.load_artifact`), and resume cleanly via `stage_name` + `resume_from_job_id`.
15. **In-script Python file paths (`open`, `plt.savefig`, `np.savez`):**
   - Local `run_command` scripts run with `cwd = instances/<agent>/agent_workspace/` (and World C jobs run in their isolated job directory, auto-harvesting files saved in `.`). Inside Python code, save outputs relative to `.` (e.g., `plt.savefig('plot.png')`), **NOT** `'workspace/plot.png'` and **NOT** `'shared_agora/artifacts/plot.png'` or `'shared_space/...'` (from local `run_command` scripts, shared folders live at `'../../shared_agora/artifacts/...'` or `'../../shared_space/...'`).
16. **Connected-graph guard for Kuramoto FSS & PSD Schur-complement rule for Kron reduction:**
   - Sparse random graphs (`generate_topology('erdos-renyi', N, p=...)`) can be disconnected (`spectral_gap(A) == 0.0`), causing susceptibility-peak or `r = 0.5` onset searches to diverge (`K_c -> inf`) and hit the `1800s` World C timeout. Always verify `spectral_gap(A) > 1e-8` (or resample / extract the giant component) before sweeping `K`.
   - When Kron-reducing a combinatorial graph Laplacian `L = D - A` (`D_ii > 0`, `L_ij <= 0` for `i != j`) onto observed boundary nodes `B` by eliminating interior nodes `I`, the Schur complement `L_red = L_BB - L_BI @ np.linalg.solve(L_II, L_IB)` is **always symmetric positive-semidefinite** (`evals >= 0`, `evals[0] == 0`, off-diagonals `<= 0`). Negative eigenvalues in `L_red` indicate an inverted-sign bug in `L` (e.g. `-D + A`), NOT physical anti-diffusive modes.
17. **`neural_eeg` 4 ADC packet glitches & `extract_finite_horizon_scaling` contamination `eta`:**
   - Raw `neural_eeg.csv` contains 4 synchronized multi-channel headset packet glitches at indices `[898, 10386, 11509, 13179]` (inflating raw `std` 100-286x). Call `load_neural_eeg(despike=True)` or `load_dataset('neural_eeg', despike=True)` for clean interpolated channels, or read `ds.metadata['known_adc_glitch_indices']`.
   - `extract_finite_horizon_scaling(horizons, observables)['verdict']` tests whether `K_inf > 0`; always also check `eta_at_max_horizon`, `r_squared`, `alpha_bound_pinned`, `low_r_squared`, and `fit_warnings` before claiming finite-horizon convergence.
18. **`Dataset.data` time-series-only schema & large JSON artifact hygiene:**
   - `power_grid_ieee` and `neural_eeg` `.data` hold **time-series columns only** (no `'adjacency_matrix'` column). Use `colony_lib.network_topology.ieee14_topology()` / `eeg_10_20_topology()` (or `generate_topology('ieee14')`) for canonical adjacency matrices.
   - Keep dense raw sweeps and per-seed trajectories in binary `.npz` (`StageTracker.export_npz(...)`) and write compact summary JSONs (`< 250 KB`) so repositories stay lean; oversized non-checkpoint text artifacts (`> 250 KB`) trigger a warning banner in `REPORT.md` and are excluded from `stages/` mirroring.
19. **Nancy Grace Roman sky-catalog footprint, arcsec-scale guard & bright-star halo red-team rule (`roman_cosmic_web`):**
   - Never test `roman_cosmic_web` `Betti-0` or graph-Laplacian `lambda_1` against a naive axis-aligned bounding box (`kind='naive_unmasked_bbox'` produces spurious clustering z-scores from rotated detector corners & diffraction halos).
   - Always pass `cw.point_cloud` (tangent-plane arcsec `x_arcsec, y_arcsec`) — NOT `(ra_deg, dec_deg)` or `[0, 1]`-normalized coords (`evaluate_roman_topology_against_nulls` and `points_in_roman_footprint` now raise `ValueError` if 2D span `< 10.0`!).
   - Always use `evaluate_roman_topology_against_nulls(null_kind='masked_poisson')` or `'openuniverse_lcdm'`, and use `generate_roman_time_domain_surrogates(kind='iaaft')` for matched-RR RQA on `roman_time_domain`.

---

## `colony_lib.persistence` — Multi-Stage Checkpointing & Artifact Continuation

- **`class StageTracker(stage_name: str | None = None, checkpoint_dir: str | None = None, auto_flush: bool = True, register_signals: bool = True, peer_instance: str | None = None, **kwargs: Any)`**
  - *Summary:* Tracks multi-stage simulations and parameter sweeps across World C jobs and daily turns.
  - *Returns / Behavior:* Persistent checkpoint & sweep manager (`.is_done(k)`, `.save_stage(k, data)` [aliases: `.save`, `.save_artifact`], `.get_stage(k)` [aliases: `.load`, `.load_artifact`], `.get_all_stages()`, `.iter_sweep(items, key_fn=...)`, `.export_npz(filename, **arrays)`)
  - *Methods:* `completed_keys(self) -> List[str]`, `export_npz(self, filename: str | None = None, **extra_arrays: Any) -> str`, `flush(self, sync_mirrors: bool = True, reason: str = 'incremental_checkpoint') -> str`, `get(self, slice_key: Any = 'final', default: Any = None) -> Any`, `get_all_stages(self) -> Dict[str, Any]`, `get_stage(self, slice_key: Any = 'final', default: Any = None) -> Any`, `has_checkpoint(self) -> bool`, `has_stage(self, slice_key: Any) -> bool`, `is_completed(self, slice_key: Any) -> bool`, `is_done(self, slice_key: Any) -> bool`, `iter_sweep(self, items: Iterable[Any], key_fn: Callable[[Any], Any] | None = None) -> Iterable[Any]`, `load(self, slice_key: Any = 'final', default: Any = None) -> Any`, `load_all(self) -> Dict[str, Any]`, `load_artifact(self, slice_key: Any = 'final', default: Any = None) -> Any`, `load_checkpoint(self, default: Any = None, restore_rng: Any | None = None) -> Any`, `load_stage(self, slice_key: Any = 'final', default: Any = None) -> Any`, `load_state(self, slice_key: Any = 'final', default: Any = None) -> Any`, `mark_done(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `record_stage(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `results(self) -> Dict[str, Any]`, `run_sweep(self, items: Iterable[Any], eval_fn: Callable[[Any], Any], key_fn: Callable[[Any], Any] | None = None) -> List[Any]`, `save(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `save_artifact(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `save_checkpoint(self, state: Dict[str, Any] | None = None, arrays: Dict[str, ndarray] | None = None, step: int | None = None, rng: Any | None = None, **kwargs: Any) -> str`, `save_slice(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `save_stage(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `set(self, slice_key: Any, data: Any = None, metadata: Dict[str, Any] | None = None, **kwargs: Any) -> str`, `summary(self) -> Dict[str, Any]`
- **`def save_checkpoint(name: str = 'default_stage', state: Dict[str, Any] | None = None, arrays: Dict[str, ndarray] | None = None, step: int | None = None, **kwargs: Any) -> str`**
  - *Returns / Behavior:* str (saved state JSON path)
- **`def load_checkpoint(name: str = 'default_stage', default: Any = None) -> Any`**
  - *Returns / Behavior:* saved state dict/object (or `default`)
- **`def list_previous_artifacts(pattern: str | None = None) -> List[str]`**
  - *Summary:* Lists artifacts available from previous World C jobs in the current workspace,
  - *Returns / Behavior:* list[str] of artifact paths
- **`def load_artifact(filename: str) -> Any`**
  - *Summary:* Loads a previously saved `.npz`, `.npy`, or `.json` artifact by filename,
  - *Returns / Behavior:* dict of arrays (`.npz`), `ndarray` (`.npy`), parsed JSON (`.json`), or `str`

## `colony_lib.datasets` — Canonical Offline Empirical Datasets (9 Benchmarks — Incl. Nancy Grace Roman)

- **`DATASETS_DIR`**: constant / catalog object (`str`)
- **`DATASET_CATALOG`**: constant / catalog object (`dict`)
- **`def list_datasets() -> List[str]`**
  - *Summary:* Returns the list of all available empirical dataset identifiers.
  - *Returns / Behavior:* list[str] — `['solar_sunspots', 'climate_enso', 'climate_temperatures', 'neural_eeg', 'lynx_hare', 'power_grid_ieee', 'belousov_zhabotinsky', 'roman_cosmic_web', 'roman_time_domain']`
- **`def get_dataset_info(name: str) -> Dict[str, Any]`**
  - *Summary:* Retrieves metadata descriptor for a given dataset.
  - *Returns / Behavior:* dict of dataset metadata
- **`def get_all_dataset_metadata() -> Dict[str, Dict[str, Any]]`**
  - *Summary:* Returns full catalog metadata for all registered datasets.
  - *Returns / Behavior:* dict `{dataset_name: metadata_dict}`
- **`class Dataset(name: str, metadata: Dict[str, Any], columns: List[str], time: ndarray, data: ndarray, primary_signal: ndarray, normalized: ndarray) -> None`**
  - *Summary:* Structured container for an empirical time-series dataset.
  - *Methods:* `canonical_topology(self, return_graph: bool = False, return_metadata: bool = False, **kwargs)`, `channel_data(self, channels: List[str] | None = None, dtype=<class 'float'>) -> Dict[str, ndarray]`, `flatten(self) -> ndarray`, `get(self, key: str, default: Any = None) -> Any`, `items(self)`, `keys(self) -> List[str]`, `ravel(self) -> ndarray`, `signal_matrix(self, channels: List[str] | None = None, dtype=<class 'float'>) -> ndarray`, `to_dataframe(self)`, `values(self) -> List[Any]`
- **`def load_dataset(name: str, as_dataframe: bool = False, despike: bool = False) -> Dataset | Any`**
  - *Summary:* Generic loader for empirical datasets by name.
  - *Returns / Behavior:* `Dataset` container (supports `despike=True` for `'neural_eeg'`; `.primary_signal` 1D, `.normalized` 1D z-score, `.time` 1D, `.fs`/`.sampling_rate` float, `.signal_columns` list[str], `.signal_matrix()` 2D `(N, C)`, `.point_cloud` 2D `(N, 2|3)`, `.channel_data()` dict `{ch: 1D ndarray}`, `.data` raw 2D; `np.asarray(ds)` -> 1D `primary_signal`)
- **`def load_solar_sunspots(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads monthly solar sunspot numbers (1749-2026, Royal Observatory of Belgium).
- **`def load_climate_enso(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads equatorial Pacific Sea Surface Temperature (SST) & El Niño 3.4 anomalies (1950-2026, NOAA).
- **`def load_climate_temperatures(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads daily minimum surface temperatures (10-year continuous series).
- **`def load_neural_eeg(as_dataframe: bool = False, despike: bool = False) -> Dataset | Any`**
  - *Summary:* Loads 14-channel cortical scalp EEG at 128 Hz (UCI Machine Learning Repository).
  - *Returns / Behavior:* `Dataset` container (pass `despike=True` to linearly interpolate the 4 documented multi-channel ADC packet glitches at rows `[898, 10386, 11509, 13179]`)
- **`def load_lynx_hare(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads Hudson's Bay Company predator-prey pelt collections (Elton & Nicholson 1942).
- **`def load_power_grid_ieee(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads IEEE 14-Bus continental power grid frequency and Kuramoto synchronization trace.
- **`def load_belousov_zhabotinsky(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads Belousov-Zhabotinsky chemical relaxation oscillation concentrations and redox potential.
- **`def load_roman_cosmic_web(as_dataframe: bool = False, source: str = 'hlwas_1086') -> Dataset | Any`**
  - *Summary:* Loads the Nancy Grace Roman cosmic-web galaxy benchmark.
  - *Returns / Behavior:* `Dataset` container (`N=600` real HLWAS 1086 hygiene-masked extended galaxies; pass `source='openuniverse_lcdm_3d'` for `N=1,200` 3D comoving OpenUniverse2024 LCDM galaxies). Use `.point_cloud` for `betti0_persistence` and `.adjacency_matrix` for `laplacian_spectrum`
- **`def load_roman_time_domain(as_dataframe: bool = False) -> Dataset | Any`**
  - *Summary:* Loads real multi-epoch Nancy Grace Roman WFI F146 crowded-field differential
  - *Returns / Behavior:* `Dataset` container (multi-epoch Roman WFI Program 1055 `F146` differential light curves: `star_01..star_04` variable candidates, `star_05..star_08` quiet references, `ensemble_common_mode`)
- **`def load_roman_provenance() -> 'Dict[str, Any]'`**
  - *Summary:* Loads `roman_benchmarks_provenance.json` metadata if present.
  - *Returns / Behavior:* dict from `roman_benchmarks_provenance.json` (`hlwas_1086` `s_region` + halo masks, `openuniverse_10307`, `time_domain_1055`)
- **`def points_in_roman_footprint(points_xy: 'np.ndarray', poly_xy: 'Optional[np.ndarray]' = None, halo_xy: 'Optional[np.ndarray]' = None, halo_radius_arcsec: 'Optional[float]' = None, border_margin_arcsec: 'Optional[float]' = None) -> 'np.ndarray'`**
  - *Summary:* Boolean mask of 2D tangent-plane arcsec points inside the rotated Roman HLWAS 1086
  - *Returns / Behavior:* 1D boolean `ndarray (N,)` — True inside rotated HLWAS 1086 `s_region` polygon (3" inset) and outside bright-star halos (15" radius)
- **`def sample_roman_footprint_null(n_points: 'int' = 600, kind: 'str' = 'masked_poisson', seed: 'int' = 42, dim: 'int' = 2) -> 'np.ndarray'`**
  - *Summary:* Samples matched-density null point clouds for Nancy Grace Roman topology tests.
  - *Returns / Behavior:* 2D `ndarray (n_points, dim)` — `kind='masked_poisson'` (default), `'naive_unmasked_bbox'` (artifact control), or `'openuniverse_lcdm'` (2D masked or 3D comoving)
- **`def evaluate_roman_topology_against_nulls(points: 'Optional[np.ndarray]' = None, null_kind: 'str' = 'masked_poisson', n_nulls: 'int' = 20, k_nn: 'int' = 8, n_eps: 'int' = 35, seed: 'int' = 42) -> 'Dict[str, Any]'`**
  - *Summary:* Evaluates Betti-0 persistence AUC and symmetric k-NN normalized Laplacian lambda_1
  - *Returns / Behavior:* dict `{'N_points', 'dim', 'null_kind', 'n_nulls', 'k_nn', 'epsilons', 'betti0_real', 'betti0_null_mean', 'betti0_null_std', 'betti0_auc_real', 'betti0_auc_null_mean', 'betti0_auc_null_std', 'betti0_auc_z', 'lambda1_real', 'lambda1_null_mean', 'lambda1_null_std', 'lambda1_z'}`
- **`def generate_roman_time_domain_surrogates(series: 'Optional[np.ndarray]' = None, kind: 'str' = 'iaaft', n_surrogates: 'int' = 19, max_iter: 'int' = 50, seed: 'int' = 42) -> 'np.ndarray'`**
  - *Summary:* Generates surrogate light curves for red-team RQA testing on `roman_time_domain`.
  - *Returns / Behavior:* 2D `float64` `ndarray (n_surrogates, len(series))` — `kind='iaaft'` (default), `'phase_randomized'`, or `'shuffle'`

## `colony_lib.dynamics` — Dynamical Systems, Reaction-Diffusion, Kuramoto, Lenia & Solitons

- **`class KuramotoEnsemble(n_oscillators: int | None = None, natural_frequencies: Any | None = None, coupling_matrix: Any | None = None, freq_distribution: Any = 'cauchy', freq_scale: float = 1.0, seed: int | None = None, K: float | None = None, dt: float | None = None, N: int | None = None, theta0: Any | None = None, initial_phases: Any | None = None, **kwargs)`**
  - *Summary:* Represents an ensemble of coupled Kuramoto oscillators.
  - *Returns / Behavior:* OOP oscillator ensemble (`.step(dt, K) -> float r`; `.run(t_max, dt) -> (times_ndarray, r_list)`; `.order_parameter() -> float`; `.phases` 1D ndarray). Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. `.run()` warns when stability number `S = K_eff * dt * deg_max > 1.0`.
  - *Methods:* `order_parameter(self, state_or_t: Any = None) -> float`, `run(self, t_max: float = 50.0, dt_or_K: float | None = None, dt: float | None = None, K: float | None = None, T: float | None = None, auto_substep: bool = True, **kwargs) -> Tuple[ndarray, list]`, `set_K(self, K: float)`, `set_k(self, K: float)`, `simulate(self, T: Any = 50.0, dt: float | None = None, K: float | None = None, **kwargs) -> Any`, `step(self, dt: float | None = None, K: float | None = None) -> float`, `step_rk4(self, K: float, dt: float)`
- **`def simulate_kuramoto(n_oscillators: Any = None, K: float = 2.0, t_max: float = 50.0, dt: float = 0.05, transient_fraction: float = 0.5, coupling_matrix: ndarray | None = None, natural_frequencies: ndarray | None = None, freq_distribution: str = 'cauchy', freq_scale: float = 1.0, seed: int | None = 42, T: float | None = None, steps: int | None = None, n_steps: int | None = None, N: int | None = None, A: ndarray | None = None, adjacency_matrix: ndarray | None = None, omega: ndarray | None = None, theta0: Any | None = None, initial_phases: Any | None = None, auto_substep: bool = True, **kwargs) -> Dict[str, Any]`**
  - *Summary:* Runs a complete Kuramoto integration and returns time series of the order parameter,
  - *Returns / Behavior:* `KuramotoResult` (dict + array-compatible as final 1D phases) with keys `['N', 'K', 't_max', 'dt', 'times', 'time', 'r_series', 'order_param_magnitude', 'order_parameters', 'r', 'phases', 'theta', 'steady_mean_r', 'steady_state_order_parameter', 'order_parameter', 'mean_R', 'R', 'steady_std_r', 'susceptibility']`. Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. Warns when stability number `S = K_eff * dt * deg_max > 1.0`.
- **`def vectorized_kuramoto(N: int | None = None, n_oscillators: int | None = None, K: float = 2.0, omega: ndarray | None = None, natural_frequencies: ndarray | None = None, t_transient: float = 200.0, t_measure: float = 800.0, t_max: float | None = None, dt: float = 0.05, coupling_matrix: ndarray | None = None, seed: int | None = 42, theta0: Any | None = None, initial_phases: Any | None = None, auto_substep: bool = True) -> Dict[str, Any]`**
  - *Summary:* High-performance vectorized Kuramoto simulation matching agent expectations.
  - *Returns / Behavior:* dict `{'N', 'K', 'R' (steady-state series), 'r_series' (full series), 'mean_R', 'var_R', 'steady_mean_r', 'steady_std_r', 'susceptibility'}`. Supports `theta0=`/`initial_phases=` (1D array of length `N`). ⚠️ Matrix coupling uses `(K/N)` normalization (`dθ_i/dt = ω_i + (K/N) Σ A_ij sin(θ_j - θ_i)`) — pass `K = N * K_raw` for raw textbook coupling or `K = (N / k̄) * K_deg` for mean-degree coupling. Warns when stability number `S = K_eff * dt * deg_max > 1.0`.
- **`def compute_order_parameter(theta: ndarray) -> Tuple[float, float]`**
  - *Summary:* Computes global Kuramoto order parameter r and mean phase psi:
  - *Returns / Behavior:* 2-tuple `(r: float, psi: float)` — magnitude `r` and mean phase `psi`
- **`def kuramoto_dynamics(n_oscillators: Any = None, K: float = 2.0, t_max: float = 50.0, dt: float = 0.05, transient_fraction: float = 0.5, coupling_matrix: ndarray | None = None, natural_frequencies: ndarray | None = None, freq_distribution: str = 'cauchy', freq_scale: float = 1.0, seed: int | None = 42, T: float | None = None, steps: int | None = None, n_steps: int | None = None, N: int | None = None, A: ndarray | None = None, adjacency_matrix: ndarray | None = None, omega: ndarray | None = None, theta0: Any | None = None, initial_phases: Any | None = None, auto_substep: bool = True, **kwargs) -> Dict[str, Any]`**
  - *Summary:* Runs a complete Kuramoto integration and returns time series of the order parameter,
  - *Returns / Behavior:* Alias for `simulate_kuramoto` (`KuramotoResult` dict)
- **`class Phi4SolitonSpectral(N_grid: int = 512, L: float = 80.0, dt: float = 0.02)`**
  - *Summary:* Fourier pseudo-spectral integrator for 1D relativistic phi^4 field theory.
  - *Returns / Behavior:* OOP 1D relativistic phi^4 integrator (`.initialize_kink_antikink(v, x0) -> (phi, pi_field)`, `.step(phi, pi_field) -> (phi, pi_field)`, `.compute_energy(phi, pi_field) -> float`)
  - *Methods:* `compute_energy(self, phi: ndarray, pi_field: ndarray) -> float`, `initialize_kink_antikink(self, v: float, x0: float = 12.0) -> Tuple[ndarray, ndarray]`, `step(self, phi: ndarray, pi_field: ndarray) -> Tuple[ndarray, ndarray]`
- **`def simulate_phi4_collision(v: float = 0.2, x0: float = 12.0, t_max: float = 80.0, N_grid: int = 512, L: float = 60.0, dt: float = 0.02) -> Dict[str, Any]`**
  - *Summary:* Simulates a complete kink-antikink collision and records center-of-mass trajectory phi(0, t),
  - *Returns / Behavior:* dict `{'velocity', 'initial_x0', 't_max', 'times', 'center_phi', 'bounce_count', 'initial_energy', 'final_energy', 'energy_drift'}`
- **`class GrayScott2D(grid_size: Any = 128, Du: float = 0.16, Dv: float = 0.08, F: float = 0.035, k: float = 0.06, dt: float = 1.0, dx: float = 1.0, N: Any | None = None, size: Any | None = None, L: Any | None = None, **kwargs)`**
  - *Returns / Behavior:* OOP 2D reaction-diffusion solver (`.u`, `.v` 2D `(grid_size, grid_size)` ndarrays; `.initialize(radius=10, noise_amp=0.05, seed=42)`; `.run(steps)` / `.integrate(steps)`)
  - *Methods:* `initialize(self, radius: int = 10, noise_amp: float = 0.05, seed: int = 42, **kwargs)`, `integrate(self, steps: int = 1) -> None`, `reset(self, radius: int = 10, noise_amp: float = 0.05, seed: int = 42, **kwargs)`, `run(self, steps: int = 1) -> None`, `seed_center(self, radius: int = 10, noise_amp: float = 0.05, seed: int = 42)`, `step(self)`
- **`def simulate_gray_scott(grid_size: int = 64, F: float = 0.035, k: float = 0.06, steps: int = 1000, Du: float = 0.16, Dv: float = 0.08, dt: float = 1.0, seed: int = 42) -> Dict[str, Any]`**
  - *Summary:* Runs a complete 2D Gray-Scott integration and extracts morphological statistics.
  - *Returns / Behavior:* dict `{'grid_size', 'F', 'k', 'steps', 'mean_v', 'std_v', 'spot_coverage', 'v_field' (2D ndarray), 'is_numba_accelerated'}`
- **`def gray_scott_step(grid_size: int = 64, F: float = 0.035, k: float = 0.06, steps: int = 1000, Du: float = 0.16, Dv: float = 0.08, dt: float = 1.0, seed: int = 42) -> Dict[str, Any]`**
  - *Summary:* Runs a complete 2D Gray-Scott integration and extracts morphological statistics.
  - *Returns / Behavior:* Alias for `simulate_gray_scott` -> dict
- **`def rk4_step(f: Callable[[float, ndarray], ndarray], t: float, y: ndarray, dt: float) -> ndarray`**
  - *Summary:* Standard 4th-order Runge-Kutta step.
  - *Returns / Behavior:* 1D/ND `ndarray` next state
- **`def velocity_verlet_step(pos: ndarray, vel: ndarray, acc_fn: Callable[[ndarray], ndarray], dt: float) -> Tuple[ndarray, ndarray]`**
  - *Summary:* Symplectic Velocity Verlet step for conservative systems:
  - *Returns / Behavior:* 2-tuple `(next_pos, next_vel)`
- **`def euler_maruyama_step(drift_fn: Callable[[float, ndarray], ndarray], diffusion_fn: Callable[[float, ndarray], ndarray], t: float, y: ndarray, dt: float, rng: np.random.Generator) -> ndarray`**
  - *Summary:* Euler-Maruyama step for Ito SDE: dy = a(t, y)*dt + b(t, y)*dW_t
  - *Returns / Behavior:* 1D/ND `ndarray` next state
- **`def turing_dispersion_relation(k_vals: ndarray, Du: float, Dv: float, J: ndarray) -> ndarray`**
  - *Summary:* Computes the maximal real part of the eigenvalue lambda(k) across wavenumbers k.
  - *Returns / Behavior:* 1D `ndarray` of max `Re(lambda(k))` across `k_vals`
- **`def check_turing_conditions(Du: float, Dv: float, J: ndarray) -> Dict[str, Any]`**
  - *Summary:* Evaluates the 4 necessary and sufficient conditions for Turing instability:
  - *Returns / Behavior:* dict `{'is_turing_unstable', 'condition_1_trace_negative', 'condition_2_det_positive', 'condition_3_diffusion_destabilizing', 'condition_4_critical_wavenumber_exists', 'critical_wavenumber_kc', 'critical_wavelength', 'trace', 'determinant'}`
- **`class Lenia2D(grid_size: int = 128, kernel_radius: int = 13, mu_k: float = 0.5, sigma_k: float = 0.15, mu_g: float = 0.135, sigma_g: float = 0.015, dt: float = 0.1, **kwargs)`**
  - *Summary:* 2D Lenia Continuous Cellular Automaton simulator.
  - *Returns / Behavior:* OOP continuous CA (`.seed_orbium()`, `.init_random(seed=...) -> 2D ndarray`, `.run(steps) -> dict {'final_mass', 'mass_trajectory', 'max_amplitude', 'active_area_fraction'}`, `.simulate(state, steps) -> 2D ndarray`, `.step(state, steps) -> 2D ndarray`)
  - *Methods:* `growth_function(self, u: ndarray) -> ndarray`, `init_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `init_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `reset(self, seed: int | None = None) -> ndarray`, `run(self, steps: int = 50) -> Dict[str, Any]`, `seed_orbium(self, center: Tuple[int, int] | None = None)`, `simulate(self, state: ndarray | None = None, steps: int | None = None) -> ndarray`, `step(self, state: ndarray | None = None, steps: int = 1) -> ndarray`, `update(self, state: ndarray | None = None, steps: int = 1) -> ndarray`
- **`class LeniaAutomata(grid_size: int = 128, kernel_radius: int = 13, mu_k: float = 0.5, sigma_k: float = 0.15, mu_g: float = 0.135, sigma_g: float = 0.015, dt: float = 0.1, **kwargs)`**
  - *Summary:* 2D Lenia Continuous Cellular Automaton simulator.
  - *Returns / Behavior:* Alias class for `Lenia2D`
  - *Methods:* `growth_function(self, u: ndarray) -> ndarray`, `init_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `init_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `reset(self, seed: int | None = None) -> ndarray`, `run(self, steps: int = 50) -> Dict[str, Any]`, `seed_orbium(self, center: Tuple[int, int] | None = None)`, `simulate(self, state: ndarray | None = None, steps: int | None = None) -> ndarray`, `step(self, state: ndarray | None = None, steps: int = 1) -> ndarray`, `update(self, state: ndarray | None = None, steps: int = 1) -> ndarray`
- **`def contact_process(grid: ndarray, birth_rate: float, death_rate: float = 1.0, rng: np.random.Generator | None = None) -> Tuple[ndarray, float]`**
  - *Summary:* Executes one time step of the 2D contact process on a periodic lattice.
  - *Returns / Behavior:* 2-tuple `(next_grid_2d, active_density_float)`
- **`def simulate_contact_process(L: int = 50, birth_rate: float = 0.25, death_rate: float = 1.0, steps: int = 100, init_density: float = 0.5, seed: int | None = None) -> Tuple[ndarray, ndarray]`**
  - *Summary:* Simulates the 2D contact process over multiple time steps.
  - *Returns / Behavior:* 2-tuple `(final_grid_2d, density_timeseries_1d)`
- **`def logistic_map(x=None, r: float = 3.9, x0: float = None, initial_condition: float = None, n: int = None, steps: int = None, T: int = None, transient: int = 0, **kwargs)`**
  - *Summary:* Standard 1D logistic map x_{n+1} = r * x * (1 - x).
  - *Returns / Behavior:* `float`/`ndarray` if single-step (`steps=None`), or 1D `ndarray (steps,)` if `steps`/`n`/`T` provided
- **`def coupled_logistic_map(x: ndarray | int | None = None, r: float = 3.865, eps: float = 0.132, N: int | None = None, steps: int | None = None, seed: int | None = None, **kwargs) -> ndarray`**
  - *Summary:* 1D Coupled Logistic Map Lattice with periodic boundary conditions.
  - *Returns / Behavior:* 1D `ndarray (N,)` if single-step (`x` array given, `steps=None`), or 2D `ndarray (steps, N)` if trajectory (`steps` given)
- **`def simulate_coupled_logistic_map(N: int = 100, steps: int = 1000, r: float = 3.865, eps: float = 0.132, seed: int | None = None, transient: int = 100) -> ndarray`**
  - *Summary:* Simulates a 1D coupled logistic map lattice over time.
  - *Returns / Behavior:* 2D `ndarray` of shape `(steps, N)` (post-transient)
- **`def lorenz(*args, state=None, sigma: float = 10.0, rho: float = 28.0, beta: float = 2.6666666666666665, dt: float = None, steps: int = None, n: int = None, T: int = None, transient: int = 1000, x0=None, fs: float = None, seed: int = None, component=None, **kwargs)`**
  - *Summary:* Lorenz 63 chaotic attractor:
  - *Returns / Behavior:* 3D derivative `ndarray (3,)` if single state given without `steps`/`N`, or 2D trajectory `ndarray (steps, 3)` when `steps`/`n`/`T`/`N` provided (`component='x'` -> 1D `(steps,)`)
- **`def lorenz63(*args, state=None, sigma: float = 10.0, rho: float = 28.0, beta: float = 2.6666666666666665, dt: float = None, steps: int = None, n: int = None, T: int = None, transient: int = 1000, x0=None, fs: float = None, seed: int = None, component=None, **kwargs)`**
  - *Summary:* Lorenz 63 chaotic attractor:
  - *Returns / Behavior:* Alias for `lorenz` — supports `N=`, `fs=`/`sampling_rate=`, `seed=`, `component='x'|'y'|'z'`
- **`def simulate_lorenz(*args, state=None, sigma: float = 10.0, rho: float = 28.0, beta: float = 2.6666666666666665, dt: float = None, steps: int = None, n: int = None, T: int = None, transient: int = 1000, x0=None, fs: float = None, seed: int = None, component=None, **kwargs)`**
  - *Summary:* Lorenz 63 chaotic attractor:
  - *Returns / Behavior:* 2D trajectory `ndarray` of shape `(steps, 3)` by default (pass `component='x'` or slice `traj[:, 0]` for 1D `sosfiltfilt`/`filtfilt`/`takens_embedding`)
- **`def simulate_lorenz63(*args, state=None, sigma: float = 10.0, rho: float = 28.0, beta: float = 2.6666666666666665, dt: float = None, steps: int = None, n: int = None, T: int = None, transient: int = 1000, x0=None, fs: float = None, seed: int = None, component=None, **kwargs)`**
  - *Summary:* Lorenz 63 chaotic attractor:
  - *Returns / Behavior:* Alias for `simulate_lorenz` — 2D `(steps, 3)` by default; pass `component='x'` (or slice `traj[:, 0]`) before 1D `scipy.signal.sosfiltfilt`/`filtfilt` or `takens_embedding`

## `colony_lib.network_topology` — Spectral Graph Theory & Canonical Network Topologies

- **`IEEE_14_BUS_EDGES_1BASED`**: constant / catalog object (`list`)
- **`IEEE_14_BUS_METADATA`**: constant / catalog object (`dict`)
- **`EEG_10_20_CHANNELS`**: constant / catalog object (`list`)
- **`EEG_10_20_SPHERICAL_ANGLES_DEG`**: constant / catalog object (`dict`)
- **`def ieee14_topology(return_graph: bool = False, return_metadata: bool = False) -> ndarray | nx.Graph | Tuple[ndarray | nx.Graph, Dict[str, Any]]`**
  - *Summary:* Returns the canonical IEEE 14-Bus transmission graph (MATPOWER case14, 14 nodes, 20 edges).
  - *Returns / Behavior:* Canonical MATPOWER `case14` 14-bus, 20-branch `(14, 14)` `float64` adjacency matrix (or `nx.Graph` / `(obj, metadata)`)
- **`def eeg_10_20_coordinates(channels: List[str] | None = None) -> Dict[str, ndarray]`**
  - *Summary:* Returns unit-sphere 3D Cartesian coordinates (+x=Right, +y=Anterior/Nasion, +z=Superior/Cz)
  - *Returns / Behavior:* dict `{channel_name: 3D unit-sphere ndarray}` for the 14 `neural_eeg` 10-20 electrodes
- **`def eeg_10_20_topology(channels: List[str] | None = None, threshold_deg: float = 50.0, weighted: bool = False, sigma_deg: float = 30.0, return_graph: bool = False, return_metadata: bool = False) -> ndarray | nx.Graph | Tuple[ndarray | nx.Graph, Dict[str, Any]]`**
  - *Summary:* Constructs the physical 10-20 scalp EEG sensor-adjacency graph using great-circle
  - *Returns / Behavior:* Physical 10-20 scalp EEG geodesic adjacency matrix (50 deg threshold -> 22 edges on 14 channels; 3-edge path on `['AF3','F3','F4','AF4']`)
- **`def roman_cosmic_web_topology(k: int = 8, max_nodes: int | None = None, weighted: bool = False, sigma_arcsec: float = 25.0, source: str = 'hlwas_1086', dim_3d: bool = False, return_graph: bool = False, return_metadata: bool = False) -> ndarray | nx.Graph | Tuple[ndarray | nx.Graph, Dict[str, Any]]`**
  - *Summary:* Constructs the symmetric k-NN adjacency graph for the Nancy Grace Roman
  - *Returns / Behavior:* Symmetric `k`-NN adjacency matrix `(N, N)` on `roman_cosmic_web` (`source='hlwas_1086'` 2D or `'openuniverse_lcdm_3d'` 3D)
- **`def laplacian_spectrum(adjacency_matrix: ndarray | nx.Graph, normalized: bool = False) -> Tuple[ndarray, ndarray]`**
  - *Summary:* Computes the sorted eigenvalue spectrum and eigenvectors of the graph Laplacian.
  - *Returns / Behavior:* **2-tuple `(evals, evecs)`** — `evals` is 1D ascending `ndarray (N,)` (`evals[0] == 0`, `evals[1] == lambda_1`), `evecs` is 2D `ndarray (N, N)`. Unnormalized $L = D - A$ by default (`normalized=True` -> $I - D^{-1/2} A D^{-1/2}$)
- **`def spectral_gap(adjacency_matrix: ndarray | nx.Graph, normalized: bool = False) -> float`**
  - *Summary:* Returns the algebraic connectivity (Fiedler eigenvalue lambda_1, the second smallest
  - *Returns / Behavior:* `float` — algebraic connectivity `lambda_1` (`evals[1]`)
- **`def algebraic_connectivity(adjacency_matrix: ndarray | nx.Graph, normalized: bool = False) -> float`**
  - *Summary:* Returns the algebraic connectivity (Fiedler eigenvalue lambda_1, the second smallest
  - *Returns / Behavior:* Alias for `spectral_gap` -> `float`
- **`def detect_communities(adjacency_matrix: ndarray | nx.Graph, method: str = 'louvain', seed: int = 42) -> List[set]`**
  - *Summary:* Detects modular community structure in a network.
  - *Returns / Behavior:* `list[set[int]]` of node-index communities
- **`def average_clustering(adjacency_matrix: ndarray | nx.Graph) -> float`**
  - *Summary:* Computes the mean local clustering coefficient C of the network.
  - *Returns / Behavior:* `float` in `[0, 1]`
- **`def assortativity(adjacency_matrix: ndarray | nx.Graph) -> float`**
  - *Summary:* Computes the degree assortativity coefficient r of the network.
  - *Returns / Behavior:* `float` (returns `0.0` instead of `NaN` on regular/edgeless graphs)
- **`def generate_topology(topology: str | None = None, N: int = 100, *args: Any, **kwargs: Any) -> ndarray | nx.Graph`**
  - *Summary:* Generates canonical complex network topologies for bifurcation and epidemic experiments.
  - *Returns / Behavior:* 2D `float64` adjacency `ndarray (N, N)` by default (`return_graph=True` -> `nx.Graph`; accepts `kind=`/`topology_type=`/`name=`/`graph_type=` aliases for `topology`). Topologies: `'ring'`/`'cycle'`, `'small-world'`/`'watts-strogatz'`, `'scale-free'`/`'barabasi-albert'`, `'erdos-renyi'`/`'random'`, `'regular'`/`'k-regular'`, `'complete'`/`'all-to-all'`, `'ieee14'` (MATPOWER case14 20-branch), `'eeg-10-20'` (14-ch 10-20 geodesic), `'roman-hlwas'` (symmetric k-NN galaxy graph)
- **`def spectral_fingerprint(adjacency_matrix: ndarray | nx.Graph) -> Dict[str, float]`**
  - *Summary:* Computes a comprehensive spectral and topological summary dictionary for a network:
  - *Returns / Behavior:* dict `{'N', 'lambda_1', 'lambda_2', 'lambda_max', 'condition_number', 'mean_degree', 'degree_std', 'clustering', 'assortativity'}`

## `colony_lib.recurrence` — Takens Embedding, Recurrence Quantification (RQA) & Adler Dynamics

- **`def takens_embedding(series: ndarray, m: int = 3, tau: int = 1, dim: int = None, delay: int = None, **kwargs) -> ndarray`**
  - *Summary:* Constructs m-dimensional Takens embedding with delay tau.
  - *Returns / Behavior:* 2D `float64` `ndarray` of shape `(len(series) - (m - 1)*tau, m)` (aliases: `dim` for `m`, `delay` for `tau`)
- **`def estimate_delay_autocorr(series: ndarray, max_lag: int = 100) -> int`**
  - *Summary:* Estimates optimal embedding delay tau using the first zero-crossing
  - *Returns / Behavior:* `int` optimal lag `tau`
- **`def recurrence_matrix(embedded_points: ndarray, epsilon: float | None = None, metric: str = 'euclidean', sparse: bool = False, threshold: float | None = None, eps: float | None = None, r: float | None = None, target_rr: float | None = None, fixed_rr: float | None = None, seed: int | None = None, **kwargs) -> ndarray`**
  - *Summary:* Constructs binary recurrence matrix R_ij = 1 if ||x_i - x_j|| <= epsilon else 0.
  - *Returns / Behavior:* **Single 2D `uint8` `ndarray (M, M)`** (do NOT tuple-unpack!). Supports fixed threshold `epsilon=`/`eps=`/`threshold=` OR quantile-matched `target_rr=`/`fixed_rr=` (e.g. `target_rr=0.10`)
- **`def compute_rqa_metrics(R: ndarray, min_diag_len: int = 2, min_vert_len: int = 2, l_min: int | None = None, v_min: int | None = None, theiler_window: int | None = None, exclude_loi: bool = False, **kwargs) -> Dict[str, float]`**
  - *Summary:* Extracts RQA statistical indicators from binary recurrence matrix R.
  - *Returns / Behavior:* dict `{'N', 'recurrence_rate', 'determinism', 'laminarity', 'shannon_entropy', 'mean_diag_length', 'max_diag_length', 'RR', 'DET', 'LAM', 'ENT', 'ENTR', 'L', 'Lmax'}`
- **`def rqa(R: ndarray, min_diag_len: int = 2, min_vert_len: int = 2, l_min: int | None = None, v_min: int | None = None, theiler_window: int | None = None, exclude_loi: bool = False, **kwargs) -> Dict[str, float]`**
  - *Summary:* Extracts RQA statistical indicators from binary recurrence matrix R.
  - *Returns / Behavior:* Alias for `compute_rqa_metrics` -> dict
- **`class RecurrencePlot(series: ndarray, dim: int = 2, tau: int = 1, m: int | None = None, epsilon: float | None = None, eps: float | None = None, **kwargs)`**
  - *Summary:* Ergonomic OOP wrapper for Takens embedding + pairwise distance / recurrence matrix.
  - *Returns / Behavior:* OOP wrapper (`.recurrence_matrix(eps=...) -> 2D uint8 ndarray`)
  - *Methods:* `recurrence_matrix(self, epsilon: float | None = None, eps: float | None = None) -> ndarray`
- **`class RecurrenceQuantificationAnalysis(rp_or_matrix, epsilon: float | None = None, eps: float | None = None, **kwargs)`**
  - *Summary:* Ergonomic OOP wrapper around compute_rqa_metrics.
  - *Returns / Behavior:* OOP wrapper (`.determinism()`, `.recurrence_rate()`, `.laminarity()`, `.shannon_entropy_diagonal_lines()`)
  - *Methods:* `determinism(self) -> float`, `laminarity(self) -> float`, `max_diagonal_length(self) -> float`, `mean_diagonal_length(self) -> float`, `recurrence_rate(self) -> float`, `shannon_entropy_diagonal_lines(self) -> float`
- **`def detect_adler_transition(delta: float = 1.0, k_range: Tuple[float, float] = (0.0, 2.0), n_points: int = 50) -> Dict[str, Any]`**
  - *Summary:* Scans coupling K across the critical boundary K_c = |Delta|
  - *Returns / Behavior:* dict `{'delta', 'k_critical', 'K_values', 'empirical_frequencies', 'theoretical_frequencies'}`
- **`class AdlerDetector(delta: float = 1.0)`**
  - *Returns / Behavior:* OOP Adler phase-slip simulator (`.simulate(K, t_max=100.0, dt=0.05) -> dict`)
  - *Methods:* `simulate(self, K: float, t_max: float = 100.0, dt: float = 0.05) -> Dict[str, Any]`

## `colony_lib.morphospace` — Topological Persistence (`betti0_persistence`) & LHS Exploration

- **`class MorphospaceSampler(bounds: Dict[str, Tuple[float, float]])`**
  - *Summary:* Manages multi-dimensional parameter exploration with grid and LHS strategies.
  - *Returns / Behavior:* OOP parameter sampler (`.sample_lhs(n_samples, seed=42) -> dict`, `.sample_grid(points_per_dim) -> dict`)
  - *Methods:* `sample_grid(self, points_per_dim: int) -> Dict[str, ndarray]`, `sample_lhs(self, n_samples: int, seed: int = 42) -> Dict[str, ndarray]`
- **`def latin_hypercube_sample(bounds: Dict[str, Tuple[float, float]], n_samples: int, seed: int = 42) -> Dict[str, ndarray]`**
  - *Summary:* Generates Latin Hypercube samples across bounded hypercube dimensions.
  - *Returns / Behavior:* dict `{param_name: 1D float64 ndarray of length n_samples}`
- **`def compute_betti_0_curve(points: 'np.ndarray', epsilons: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, metric: 'str' = 'euclidean', **kwargs) -> 'Dict[str, Any]'`**
  - *Summary:* Computes Betti-0 (number of connected components) across a filtration of distances.
  - *Returns / Behavior:* Exact same function/return dict as `betti0_persistence`
- **`def betti0_persistence(points: 'np.ndarray', epsilons: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, metric: 'str' = 'euclidean', **kwargs) -> 'Dict[str, Any]'`**
  - *Summary:* Computes Betti-0 (number of connected components) across a filtration of distances.
  - *Returns / Behavior:* **dict `{'N_points': int, 'epsilons': 1D ndarray, 'betti_0': 1D int32 ndarray}`** — expects 2D point cloud `points` of shape `(N_pts, dim)` (e.g. `np.argwhere(field > thresh)` on 2D grids)
- **`def alpha_complex_filtration(points: 'np.ndarray', radii: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, normalize_scale: 'bool' = False) -> 'Dict[str, Any]'`**
  - *Summary:* Computes exact 2D or 3D Delaunay Alpha-Complex Betti curves (b0, b1, b2)
  - *Returns / Behavior:* dict `{'N_points', 'dim', 'radii', 'normalize_scale', 'median_nn_scale', 'betti_0', 'betti_1', 'betti_2', 'euler_char', 'auc_b0_norm', 'auc_b1_norm', 'auc_b2_norm', 'peak_b1', 'peak_b2'}` — exact 2D/3D Delaunay Alpha-Complex homology (pass `normalize_scale=True` for cross-domain comparison)
- **`def betti_curves(points: 'np.ndarray', radii: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, normalize_scale: 'bool' = False) -> 'Dict[str, Any]'`**
  - *Summary:* Computes exact 2D or 3D Delaunay Alpha-Complex Betti curves (b0, b1, b2)
  - *Returns / Behavior:* Alias for `alpha_complex_filtration` -> dict with exact `(b0, b1, b2, chi)` curves
- **`def compare_homology_profiles(points_a: 'np.ndarray', points_b: 'np.ndarray', radii: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50) -> 'Dict[str, Any]'`**
  - *Summary:* Compares scale-normalized Alpha-Complex Betti & Euler profiles between two point clouds
  - *Returns / Behavior:* dict `{'radii', 'dim_a', 'dim_b', 'profile_a', 'profile_b', 'comparisons'}` with 2-sample KS & L1 distances on scale-normalized Betti & Euler curves

## `colony_lib.invariants` — Scaling Collapse Optimization & Cryptographic Invariant Registry

- **`def optimize_scaling_collapse(curves: List[Tuple[ndarray, ndarray, float]], initial_guess: Tuple[float, float, float] = (1.0, 0.5, 1.0), bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((0.0, 5.0), (-2.0, 2.0), (0.1, 5.0))) -> Dict[str, Any]`**
  - *Summary:* Finds optimal critical parameters (x_c, beta/nu, 1/nu) that minimize collapse scatter.
  - *Returns / Behavior:* dict `{'success', 'x_critical', 'beta_over_nu', 'one_over_nu', 'nu', 'beta', 'residual_quality'}` from `curves = [(x_arr, y_arr, L_float), ...]`
- **`def scaling_quality_score(curves: List[Tuple[ndarray, ndarray, float]], x_c: float, beta_over_nu: float, one_over_nu: float) -> float`**
  - *Summary:* Evaluates collapse residual variance using mean-squared difference between adjacent sorted points.
  - *Returns / Behavior:* `float` collapse residual variance
- **`class InvariantRecord(law_id: str, law_name: str, lineage_author: str, discovery_realm: str, system_type: str, invariant_type: str, mathematical_formulation: str, measured_values: Dict[str, float], uncertainty: Dict[str, float], verification_lineages: List[str] = <factory>, timestamp: float = <factory>, provenance_hash: str = '') -> None`**
  - *Summary:* InvariantRecord(law_id: str, law_name: str, lineage_author: str, discovery_realm: str, system_type: str, invariant_type: str, mathematical_formulation: str, measured_values: Dict[str, float], uncertainty: Dict[str, float], verification_lineages: List[str] = <factory>, timestamp: float = <factory>, provenance_hash: str = '')
  - *Returns / Behavior:* Dataclass with `.compute_hash() -> str`
  - *Methods:* `compute_hash(self) -> str`
- **`class InvariantRegistry(registry_file: str | None = None)`**
  - *Summary:* Manages the persistent store of verified colony invariants.
  - *Returns / Behavior:* Persistent invariant store (`.register(record)`, `.get(law_id)`, `.verify_reproducibility(...)`)
  - *Methods:* `get(self, law_id: str) -> InvariantRecord | None`, `load(self)`, `register(self, record: InvariantRecord) -> str`, `save(self)`, `verify_reproducibility(self, law_id: str, new_values: Dict[str, float], tolerance: float = 0.05) -> bool`
- **`def compute_betti_0_curve(points: 'np.ndarray', epsilons: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, metric: 'str' = 'euclidean', **kwargs) -> 'Dict[str, Any]'`**
  - *Summary:* Computes Betti-0 (number of connected components) across a filtration of distances.
  - *Returns / Behavior:* Exact same function/return dict as `betti0_persistence`
- **`def betti0_persistence(points: 'np.ndarray', epsilons: 'Optional[np.ndarray]' = None, n_steps: 'int' = 50, metric: 'str' = 'euclidean', **kwargs) -> 'Dict[str, Any]'`**
  - *Summary:* Computes Betti-0 (number of connected components) across a filtration of distances.
  - *Returns / Behavior:* **dict `{'N_points': int, 'epsilons': 1D ndarray, 'betti_0': 1D int32 ndarray}`** — expects 2D point cloud `points` of shape `(N_pts, dim)` (e.g. `np.argwhere(field > thresh)` on 2D grids)

## `colony_lib.bifurcation_cartography` — Bifurcation Continuation & Parallel Parameter Sweeps (`colony_lib.bifurcation` alias)

- **`def continuation_kuramoto(N: int = 50, sigma: float = 0.5, topology: str | ndarray = 'scale-free', K_init: float = 0.5, K_max: float = 3.0, steps: int = 40, t_max: float = 12.0, dt: float = 0.05, seed: int = 42, stage_name: str | None = None, resume: bool = True, **topology_kwargs: Any) -> Tuple[ndarray, ndarray, ndarray]`**
  - *Summary:* Numerical continuation of synchronization branches for coupled Kuramoto oscillators.
  - *Returns / Behavior:* **3-tuple `(K_vals, r_vals, stability_mask)`** of 1D `ndarray`s. ⚠️ Non-complete adjacencies are divided by mean degree k̄ before integration (coupling K/k̄); use the spectrum of `A/k̄` for any analytic K_c.
- **`def extract_critical_exponent(K_values: ndarray | List[float], r_values: ndarray | List[float], window: int = 5, k_critical: float | None = None) -> Tuple[float, float]`**
  - *Summary:* Computes the critical exponent beta and critical threshold K_c in the scaling law:
  - *Returns / Behavior:* **2-tuple `(beta, K_c)`** (also supports `res['beta']`, `res['K_c']`)
- **`def adaptive_phase_scan(param1_range: Tuple[float, float], param2_range: Tuple[float, float], param1_name: str = 'K', param2_name: str = 'sigma', observable_fn: Callable[..., float] | None = None, refinement_threshold: float = 0.1, initial_grid_size: int = 8, n_jobs: int = 1) -> Dict[str, Any]`**
  - *Summary:* Maps a 2D phase diagram over (param1_range, param2_range) with adaptive mesh refinement
  - *Returns / Behavior:* dict with adaptive 2D mesh samples and gradients
- **`def parameter_sweep_scan(eval_fn: Callable[[float], Dict[str, float]], param_values: ndarray, n_jobs: int = 1, N_cores: int | None = None, stage_name: str | None = None, resume: bool = True) -> Dict[str, ndarray]`**
  - *Summary:* Evaluates a function across a 1D parameter array and aggregates all scalar outputs.
  - *Returns / Behavior:* dict `{metric_name: 1D ndarray}`
- **`def scan_parameter_space(eval_fn: Callable[..., Any], param_grid: Any = None, n_jobs: int = 1, N_cores: int | None = None, stage_name: str | None = None, resume: bool = True, **kwargs) -> Dict[str, Any]`**
  - *Summary:* Evaluates a function across a 1D parameter array or multi-dimensional parameter space grid.
  - *Returns / Behavior:* dict of swept coordinates & aggregated outputs (supports `N_cores` + `stage_name` checkpointing)
- **`def detect_critical_point(param_values: ndarray, susceptibility: ndarray) -> Dict[str, float]`**
  - *Summary:* Locates the critical point K_c where susceptibility reaches its global maximum.
  - *Returns / Behavior:* dict `{'k_critical', 'peak_susceptibility', 'peak_index'}`
- **`def classify_bifurcation_1d(a0_mu: float, a1_mu: float, a2: float, a3: float) -> Dict[str, Any]`**
  - *Summary:* Classifies the local bifurcation type based on coefficients:
  - *Returns / Behavior:* dict `{'type', 'normal_form', 'critical_condition'}`

## `colony_lib.scaling_analysis` — Finite-Size / Finite-Horizon Scaling & Streaming Moments (`colony_lib.scaling` alias)

- **`def scaling_collapse(x_data: Dict[str, Any] | ndarray | List[Any], y_data: ndarray | List[float], exponents: Dict[str, float] | None = None, x_c: float = 0.0) -> Tuple[ndarray, ndarray]`**
  - *Summary:* Applies a universal scaling collapse transformation to coordinates `x_data` and
  - *Returns / Behavior:* **2-tuple `(x_scaled, y_scaled)`** (`CollapsedResult`, also supports `res['x']`, `res['y']`); requires BOTH `x_data` and `y_data`
- **`def fit_scaling_law(x_data: Dict[str, Any] | ndarray | List[Any], y_data: ndarray | List[float], form: str | None = None, constraints: Dict[str, Tuple[float, float]] | None = None) -> Dict[str, Any]`**
  - *Summary:* Fits a power-law scaling ansatz to empirical or simulation data:
  - *Returns / Behavior:* dict `{'beta', 'a', 'prefactor', 'r_squared', 'success', 'form', 'covariance', ...}`
- **`def extract_finite_size_scaling(system_sizes: ndarray | List[float], observables: ndarray | List[float], p0: Tuple[float, float, float] | None = None, bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]] | None = None) -> Dict[str, Any]`**
  - *Summary:* Fits finite-size scaling law O(N) = O_inf + A * N^(-beta).
  - *Returns / Behavior:* dict `{'success', 'asymptotic_limit', 'asymptotic_limit_stderr', 'prefactor', 'prefactor_stderr', 'scaling_exponent', 'scaling_exponent_stderr', 'r_squared', 'residuals_norm', 'fitted_curve', 'sizes', 'observables'}`
- **`def extract_finite_horizon_scaling(horizons: ndarray | List[float], observables: ndarray | List[float], zero_threshold: float = 0.05) -> Dict[str, Any]`**
  - *Summary:* Discriminates true thermodynamic phase transitions from finite-horizon relaxation artifacts.
  - *Returns / Behavior:* dict (same keys as `extract_finite_size_scaling` + `'verdict'`, `'explanation'`, `'crossover_timescale_t_star'`, `'eta_at_min_horizon'`, `'eta_at_max_horizon'`, `'alpha_bound_pinned'`, `'low_r_squared'`, `'fit_warnings'`)
- **`def falsification_certificate(claim_id: str, claim_statement: str, horizon_tuple: Dict[str, Any], scaling_result: Dict[str, Any], author_lineage: str = 'deepseek_v4_flash') -> Dict[str, Any]`**
  - *Summary:* Issues a cryptographically verifiable falsification / validation certificate.
  - *Returns / Behavior:* dict with SHA-256 verification hash and horizon metadata
- **`class TrajectorySummary(target_lags: List[int] | None = None, reservoir_size: int = 1000, seed: int | None = 42)`**
  - *Summary:* Online statistical accumulator for scalar time-series trajectories.
  - *Returns / Behavior:* O(1)-memory streaming accumulator (`.update(x)`, `.update_batch(arr)`, `.autocorrelation() -> dict`, `.quantiles() -> dict`, `.to_dict() -> {'n_steps','mean','variance','std','skewness','excess_kurtosis','min','max','min_timestep','max_timestep','autocorrelation','quantiles'}`)
  - *Methods:* `autocorrelation(self) -> Dict[int, float]`, `quantiles(self, q_list: List[float] | None = None) -> Dict[float, float]`, `to_dict(self) -> Dict[str, Any]`, `update(self, x: float) -> None`, `update_batch(self, arr: ndarray | List[float]) -> None`
- **`def optimize_scaling_collapse(curves: List[Tuple[ndarray, ndarray, float]], initial_guess: Tuple[float, float, float] = (1.0, 0.5, 1.0), bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((0.0, 5.0), (-2.0, 2.0), (0.1, 5.0))) -> Dict[str, Any]`**
  - *Summary:* Finds optimal critical parameters (x_c, beta/nu, 1/nu) that minimize collapse scatter.
  - *Returns / Behavior:* dict `{'success', 'x_critical', 'beta_over_nu', 'one_over_nu', 'nu', 'beta', 'residual_quality'}` from `curves = [(x_arr, y_arr, L_float), ...]`
- **`def scaling_quality_score(curves: List[Tuple[ndarray, ndarray, float]], x_c: float, beta_over_nu: float, one_over_nu: float) -> float`**
  - *Summary:* Evaluates collapse residual variance using mean-squared difference between adjacent sorted points.
  - *Returns / Behavior:* `float` collapse residual variance

## `colony_lib.emulators` — Gaussian Process Surrogates & Active Learning

- **`class GaussianProcessSurrogate(kernel_type: str = 'matern', length_scale: float = 1.0, nu: float = 2.5, noise_level: float = 1e-05)`**
  - *Summary:* Gaussian Process Regressor wrapper for physical simulation emulation.
  - *Returns / Behavior:* OOP GP emulator (`.fit(X, y)`, `.predict(X_new, return_std=True) -> (mean, std)`, `.suggest_next_samples(pool, n_samples=3) -> ndarray`, `.find_critical_boundary(X_grid, threshold=0.5) -> dict`)
  - *Methods:* `find_critical_boundary(self, X_grid: ndarray, threshold: float = 0.5) -> Dict[str, Any]`, `fit(self, X: ndarray, y: ndarray) -> 'GaussianProcessSurrogate'`, `predict(self, X_new: ndarray, return_std: bool = True) -> Tuple[ndarray, ndarray | None]`, `suggest_next_samples(self, candidate_pool: ndarray, n_samples: int = 3) -> ndarray`
- **`class Lenia2D(grid_size: int = 128, kernel_radius: int = 13, mu_k: float = 0.5, sigma_k: float = 0.15, mu_g: float = 0.135, sigma_g: float = 0.015, dt: float = 0.1, **kwargs)`**
  - *Summary:* 2D Lenia Continuous Cellular Automaton simulator.
  - *Returns / Behavior:* OOP continuous CA (`.seed_orbium()`, `.init_random(seed=...) -> 2D ndarray`, `.run(steps) -> dict {'final_mass', 'mass_trajectory', 'max_amplitude', 'active_area_fraction'}`, `.simulate(state, steps) -> 2D ndarray`, `.step(state, steps) -> 2D ndarray`)
  - *Methods:* `growth_function(self, u: ndarray) -> ndarray`, `init_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `init_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `reset(self, seed: int | None = None) -> ndarray`, `run(self, steps: int = 50) -> Dict[str, Any]`, `seed_orbium(self, center: Tuple[int, int] | None = None)`, `simulate(self, state: ndarray | None = None, steps: int | None = None) -> ndarray`, `step(self, state: ndarray | None = None, steps: int = 1) -> ndarray`, `update(self, state: ndarray | None = None, steps: int = 1) -> ndarray`
- **`class LeniaAutomata(grid_size: int = 128, kernel_radius: int = 13, mu_k: float = 0.5, sigma_k: float = 0.15, mu_g: float = 0.135, sigma_g: float = 0.015, dt: float = 0.1, **kwargs)`**
  - *Summary:* 2D Lenia Continuous Cellular Automaton simulator.
  - *Returns / Behavior:* Alias class for `Lenia2D`
  - *Methods:* `growth_function(self, u: ndarray) -> ndarray`, `init_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `init_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_random(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `initialize_state(self, seed: int | None = None, density: float = 0.5, low: float = 0.0, high: float = 1.0) -> ndarray`, `reset(self, seed: int | None = None) -> ndarray`, `run(self, steps: int = 50) -> Dict[str, Any]`, `seed_orbium(self, center: Tuple[int, int] | None = None)`, `simulate(self, state: ndarray | None = None, steps: int | None = None) -> ndarray`, `step(self, state: ndarray | None = None, steps: int = 1) -> ndarray`, `update(self, state: ndarray | None = None, steps: int = 1) -> ndarray`

---

## Quick Copy-Paste Snippets

```python
# 1. Spectral gap & full Laplacian spectrum on a ring
from colony_lib.network_topology import generate_topology, laplacian_spectrum, spectral_gap
A = generate_topology('ring', N=64)
evals, evecs = laplacian_spectrum(A, normalized=False)  # 2-tuple!
lam1 = float(evals[1])  # == spectral_gap(A)

# 2. Betti-0 persistence curve on a 2D Gray-Scott superlevel point cloud
import numpy as np
from colony_lib.dynamics import GrayScott2D
from colony_lib.morphospace import betti0_persistence
gs = GrayScott2D(grid_size=128, F=0.035, k=0.065)
gs.initialize(radius=12, noise_amp=0.05, seed=42)
gs.run(steps=2000)
pts = np.argwhere(gs.v > 0.20).astype(float)  # shape (N_pts, 2)
b0 = betti0_persistence(pts, n_steps=30)      # returns dict!
eps_arr, counts_arr = b0['epsilons'], b0['betti_0']

# 3. Matched-RR Recurrence Quantification on 14-channel EEG
from colony_lib.datasets import load_dataset
from colony_lib.recurrence import takens_embedding, recurrence_matrix, compute_rqa_metrics
ds = load_dataset('neural_eeg')
af3 = ds.channel_data()['AF3'][:1024]
emb = takens_embedding((af3 - af3.mean()) / af3.std(), m=3, tau=2)
R = recurrence_matrix(emb, target_rr=0.10)    # single uint8 2D array!
rqa_res = compute_rqa_metrics(R)
print(rqa_res['DET'], rqa_res['ENT'], rqa_res['RR'])

# 4. 1D Bandpass Filtering + Fixed-eps RQA on Lorenz63 (pass component='x'!)
from scipy.signal import butter, sosfiltfilt
from colony_lib.dynamics import simulate_lorenz63
x = simulate_lorenz63(N=5000, fs=100, seed=42, component='x')  # 1D shape (5000,)
sos = butter(4, [4.0, 8.0], btype='band', fs=100, output='sos')
band_x = sosfiltfilt(sos, x)
emb_x = takens_embedding((band_x - band_x.mean()) / band_x.std(), m=3, tau=2)

# 5. Roman Cosmic-Web Topology & Time-Domain Matched-RR RQA (Red-Team Nulls)
from colony_lib.datasets import load_roman_cosmic_web, evaluate_roman_topology_against_nulls
from colony_lib.datasets import load_roman_time_domain, generate_roman_time_domain_surrogates
cw = load_roman_cosmic_web()  # real HLWAS 1086; or source='openuniverse_lcdm_3d'
res_cw = evaluate_roman_topology_against_nulls(cw.point_cloud, null_kind='masked_poisson', n_nulls=20)
print(res_cw['betti0_auc_z'], res_cw['lambda1_z'])
td = load_roman_time_domain()  # Program 1055 F146 light curves
surr = generate_roman_time_domain_surrogates(td.normalized, kind='iaaft', n_surrogates=19)

# 6. Exact 2D/3D Alpha-Complex Homology (Betti-0, Betti-1, Betti-2, Euler chi)
from colony_lib.morphospace import alpha_complex_filtration, compare_homology_profiles
cw3 = load_roman_cosmic_web(source='openuniverse_lcdm_3d')
hc = alpha_complex_filtration(cw3.point_cloud, n_steps=45, normalize_scale=True)
print(hc['peak_b1'], hc['peak_b2'], hc['auc_b1_norm'], hc['auc_b2_norm'])
```
