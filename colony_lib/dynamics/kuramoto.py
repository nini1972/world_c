"""
High-Performance Vectorized Kuramoto Oscillator Simulation
Supports all-to-all and complex network topologies, order parameter dynamics, and susceptibility scaling.
"""

import math
import warnings
import numpy as np
from typing import Optional, Tuple, Dict, Any

_KNOWN_ENSEMBLE_KWARGS = frozenset(
    {"adjacency", "adj", "W", "network", "N", "coupling", "coupling_strength", "k", "dt", "seed", "auto_substep"}
)
_KNOWN_SIMULATE_KWARGS = frozenset({"adj", "auto_substep"})
_SWEEP_HINT_KWARGS = frozenset({"K_max", "K_min", "K_grid", "k_max", "k_min"})
_STEP_HINT_KWARGS = frozenset({"num_steps", "transient_steps"})


def _normalize_initial_phases(
    theta0: Optional[Any],
    initial_phases: Optional[Any],
    n_oscillators: int,
) -> Optional[np.ndarray]:
    """Validate and copy an optional 1D initial phase vector of length N."""
    if theta0 is not None and initial_phases is not None:
        raise ValueError("Pass only one of 'theta0' or 'initial_phases', not both.")
    raw = initial_phases if initial_phases is not None else theta0
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n_oscillators:
        raise ValueError(
            f"Initial phases must be a 1D array of length N={n_oscillators}, got shape {arr.shape}."
        )
    return arr.copy()


def _compute_kuramoto_stability_number(
    K: float,
    dt: float,
    A: Optional[np.ndarray],
    N: int,
) -> float:
    """Compute the explicit RK4 step-size stability number S."""
    dt_abs = abs(float(dt))
    k_abs = abs(float(K))
    if A is not None and N > 0:
        deg_max = float(np.max(np.sum(np.abs(A), axis=1))) if A.size > 0 else 0.0
        return (k_abs / float(N)) * dt_abs * deg_max
    return k_abs * dt_abs


def _warn_kuramoto_stability(
    func_name: str,
    K: float,
    dt: float,
    A: Optional[np.ndarray],
    N: int,
    auto_substep: bool = True,
) -> int:
    """Warn when the explicit RK4 step-size stability number S exceeds 1.0 and return substep count."""
    dt_abs = abs(float(dt))
    k_abs = abs(float(K))
    S = _compute_kuramoto_stability_number(K, dt, A, N)
    if not math.isfinite(S) or S <= 1.0:
        return 1

    substeps = min(4096, max(2, int(math.ceil(S / 0.5)))) if auto_substep else 1
    if auto_substep:
        action_msg = (
            f"auto-substepping RK4 with {substeps} substeps "
            f"(dt_eff={dt_abs / substeps:.3g})."
        )
    else:
        action_msg = (
            "Fixed-step RK4 can silently corrupt order parameter r without raising NaN; "
            "reduce dt so S <= 1.0."
        )

    if A is not None and N > 0:
        deg_max = float(np.max(np.sum(np.abs(A), axis=1))) if A.size > 0 else 0.0
        k_eff = k_abs / float(N)
        warnings.warn(
            f"{func_name}: stability number S = K_eff * dt * deg_max = {S:.3g} > 1.0 "
            f"(K_eff=K/N={k_eff:.3g}, dt={dt_abs:.3g}, deg_max={deg_max:.3g}). "
            + action_msg,
            UserWarning,
            stacklevel=3,
        )
    else:
        warnings.warn(
            f"{func_name}: stability number S = |K| * dt = {S:.3g} > 1.0 "
            f"(K={k_abs:.3g}, dt={dt_abs:.3g}). "
            + action_msg,
            UserWarning,
            stacklevel=3,
        )
    return substeps


def _warn_unrecognized_kuramoto_kwargs(func_name: str, unknown: Dict[str, Any]) -> None:
    """Emit an actionable UserWarning when callers pass unrecognized kwargs."""
    if not unknown:
        return
    keys = sorted(unknown.keys())
    hints = []
    if _SWEEP_HINT_KWARGS.intersection(keys):
        hints.append(
            "simulate_kuramoto runs a single coupling K and does not return 'Kc' "
            "(sweep K explicitly or use colony_lib.bifurcation_cartography.continuation_kuramoto)."
        )
    if "topology" in keys:
        hints.append(
            "pass a 2D adjacency matrix via coupling_matrix= "
            "(e.g. from colony_lib.network_topology.generate_topology); "
            "topology= is ignored and defaults to all-to-all."
        )
    if _STEP_HINT_KWARGS.intersection(keys):
        hints.append(
            "use steps=/n_steps= and transient_fraction= instead of num_steps=/transient_steps=."
        )
    msg = f"{func_name} received unrecognized keyword argument(s) that were ignored: {keys}."
    if hints:
        msg += " " + " ".join(hints)
    warnings.warn(msg, UserWarning, stacklevel=3)

# Optional Numba JIT acceleration
try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(f):
            return f
        return decorator

@njit(fastmath=True)
def _kuramoto_rhs_all_to_all(theta: np.ndarray, omega: np.ndarray, K: float, N: int) -> np.ndarray:
    """Computes d(theta)/dt using mean-field order parameter representation in O(N)."""
    # r * e^(i psi) = (1/N) * sum_j e^(i theta_j)
    cos_sum = np.sum(np.cos(theta))
    sin_sum = np.sum(np.sin(theta))
    r = np.sqrt(cos_sum * cos_sum + sin_sum * sin_sum) / N
    psi = np.arctan2(sin_sum, cos_sum)
    return omega + K * r * np.sin(psi - theta)

@njit(fastmath=True)
def _kuramoto_rhs_matrix(theta: np.ndarray, omega: np.ndarray, A: np.ndarray, K: float, N: int) -> np.ndarray:
    """Computes d(theta)/dt for general network topology matrix A in O(N^2).

    Coupling normalization: d(theta_i)/dt = omega_i + (K / N) * sum_j A[i, j] * sin(theta_j - theta_i).
    Note the 1/N factor (NOT raw K and NOT K/k_bar, unlike continuation_kuramoto).
    """
    dtheta = np.copy(omega)
    for i in range(N):
        s = 0.0
        for j in range(N):
            s += A[i, j] * np.sin(theta[j] - theta[i])
        dtheta[i] += (K / N) * s
    return dtheta

@njit(fastmath=True)
def _simulate_kuramoto_all_to_all_jit(
    theta_init: np.ndarray,
    omega: np.ndarray,
    K: float,
    dt: float,
    steps: int,
    substeps: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Compiled multi-step RK4 integration for all-to-all Kuramoto ensemble."""
    N = len(theta_init)
    r_series = np.empty(steps, dtype=np.float64)
    th = np.copy(theta_init)
    dt_sub = dt / substeps
    
    for s in range(steps):
        cos_sum = np.sum(np.cos(th))
        sin_sum = np.sum(np.sin(th))
        r = np.sqrt(cos_sum * cos_sum + sin_sum * sin_sum) / N
        r_series[s] = r
        
        for _ in range(substeps):
            k1 = _kuramoto_rhs_all_to_all(th, omega, K, N)
            k2 = _kuramoto_rhs_all_to_all(th + 0.5 * dt_sub * k1, omega, K, N)
            k3 = _kuramoto_rhs_all_to_all(th + 0.5 * dt_sub * k2, omega, K, N)
            k4 = _kuramoto_rhs_all_to_all(th + dt_sub * k3, omega, K, N)
            th = (th + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        
    return th, r_series

@njit(fastmath=True)
def _simulate_kuramoto_matrix_jit(
    theta_init: np.ndarray,
    omega: np.ndarray,
    A: np.ndarray,
    K: float,
    dt: float,
    steps: int,
    substeps: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Compiled multi-step RK4 integration for arbitrary topology network matrix."""
    N = len(theta_init)
    r_series = np.empty(steps, dtype=np.float64)
    th = np.copy(theta_init)
    dt_sub = dt / substeps
    
    for s in range(steps):
        cos_sum = np.sum(np.cos(th))
        sin_sum = np.sum(np.sin(th))
        r = np.sqrt(cos_sum * cos_sum + sin_sum * sin_sum) / N
        r_series[s] = r
        
        for _ in range(substeps):
            k1 = _kuramoto_rhs_matrix(th, omega, A, K, N)
            k2 = _kuramoto_rhs_matrix(th + 0.5 * dt_sub * k1, omega, A, K, N)
            k3 = _kuramoto_rhs_matrix(th + 0.5 * dt_sub * k2, omega, A, K, N)
            k4 = _kuramoto_rhs_matrix(th + dt_sub * k3, omega, A, K, N)
            th = (th + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        
    return th, r_series

def compute_order_parameter(theta: np.ndarray) -> Tuple[float, float]:
    """
    Computes global Kuramoto order parameter r and mean phase psi:
    r * e^(i psi) = (1/N) * sum_{j=1}^N e^(i theta_j)
    """
    z = np.mean(np.exp(1j * theta))
    r = float(np.abs(z))
    psi = float(np.angle(z))
    return r, psi

def _infer_n_oscillators(
    coupling_matrix: Any = None,
    natural_frequencies: Any = None,
) -> Optional[int]:
    """Infers oscillator count N from a coupling matrix/graph or 1D natural_frequencies array."""
    if coupling_matrix is not None:
        if hasattr(coupling_matrix, "number_of_nodes") and hasattr(coupling_matrix, "nodes"):
            return int(coupling_matrix.number_of_nodes())
        shape = getattr(coupling_matrix, "shape", None)
        if shape is not None and len(shape) == 2 and shape[0] > 0:
            return int(shape[0])
        if isinstance(coupling_matrix, (list, tuple)) and coupling_matrix and isinstance(coupling_matrix[0], (list, tuple)):
            return len(coupling_matrix)
    if natural_frequencies is not None and np.ndim(natural_frequencies) == 1:
        omega_len = len(np.asarray(natural_frequencies))
        if omega_len > 0:
            return int(omega_len)
    return None


class KuramotoEnsemble:
    """
    Represents an ensemble of coupled Kuramoto oscillators.
    Supports both keyword initialization:
        KuramotoEnsemble(n_oscillators=200, natural_frequencies=omega, coupling_matrix=A)
    and legacy positional initialization:
        KuramotoEnsemble(N, K, natural_frequencies, dt)

    Coupling normalization:
        - All-to-all (coupling_matrix=None): dtheta_i/dt = omega_i + (K/N) * sum_j sin(theta_j - theta_i)
          = omega_i + K * r * sin(psi - theta_i).
        - Network matrix (coupling_matrix=A): dtheta_i/dt = omega_i + (K/N) * sum_j A_ij * sin(theta_j - theta_i).
          Normalized by 1/N, NOT raw K and NOT K/k_bar (unlike continuation_kuramoto, which divides
          non-complete graphs by mean degree k_bar). To match raw coupling K_raw * sum_j A_ij sin(...),
          pass K = N * K_raw (or coupling_matrix = N * A); to match mean-degree coupling
          (K_deg / k_bar) * sum_j A_ij sin(...), pass K = (N / k_bar) * K_deg.
    """
    def __init__(
        self,
        n_oscillators: Optional[int] = None,
        natural_frequencies: Optional[Any] = None,
        coupling_matrix: Optional[Any] = None,
        freq_distribution: Any = "cauchy",
        freq_scale: float = 1.0,
        seed: Optional[int] = None,
        K: Optional[float] = None,
        dt: Optional[float] = None,
        N: Optional[int] = None,
        theta0: Optional[Any] = None,
        initial_phases: Optional[Any] = None,
        **kwargs
    ):
        # Detect legacy positional call: KuramotoEnsemble(N, K, natural_frequencies, dt)
        _warn_unrecognized_kuramoto_kwargs(
            "KuramotoEnsemble",
            {k: v for k, v in kwargs.items() if k not in _KNOWN_ENSEMBLE_KWARGS},
        )
        if natural_frequencies is not None and np.ndim(natural_frequencies) == 0:
            K = float(natural_frequencies)
            if coupling_matrix is not None:
                c_mat = np.asarray(coupling_matrix)
                if c_mat.ndim in (0, 1):
                    natural_frequencies = coupling_matrix
                    coupling_matrix = None
            else:
                natural_frequencies = None
            if isinstance(freq_distribution, (int, float, np.floating, np.integer)):
                dt = float(freq_distribution)
                freq_distribution = "cauchy"

        if coupling_matrix is None:
            coupling_matrix = kwargs.get("adjacency", kwargs.get("adj", kwargs.get("W", kwargs.get("network", None))))

        if natural_frequencies is not None and np.ndim(natural_frequencies) == 2:
            if coupling_matrix is None:
                coupling_matrix = natural_frequencies
            natural_frequencies = None

        if n_oscillators is None:
            if N is not None:
                n_oscillators = N
            elif "N" in kwargs:
                n_oscillators = kwargs["N"]
            else:
                inferred = _infer_n_oscillators(coupling_matrix, natural_frequencies)
                n_oscillators = inferred if inferred is not None else 100
        self.N = int(n_oscillators)
        k_init = K if K is not None else kwargs.get("coupling", kwargs.get("coupling_strength", kwargs.get("k", 1.0)))
        self.K = float(k_init)
        self.coupling = self.K
        self.dt = float(dt if dt is not None else kwargs.get("dt", 0.05))
        rng_seed = seed if seed is not None else kwargs.get("seed", None)
        self.rng = np.random.default_rng(rng_seed)

        if natural_frequencies is not None:
            omega_arr = np.asarray(natural_frequencies, dtype=np.float64)
            if omega_arr.ndim == 0:
                self.omega = np.full(self.N, float(omega_arr), dtype=np.float64)
            else:
                omega_1d = omega_arr.ravel()
                if len(omega_1d) != self.N:
                    raise ValueError(f"Frequencies length ({len(omega_1d)}) != N ({self.N})")
                self.omega = omega_1d
        else:
            if freq_distribution == "cauchy":
                # Standard Cauchy distribution with scale gamma
                u = self.rng.uniform(0.01, 0.99, size=self.N)
                self.omega = freq_scale * np.tan(np.pi * (u - 0.5))
            elif freq_distribution == "gaussian":
                self.omega = self.rng.normal(0.0, freq_scale, size=self.N)
            elif freq_distribution == "uniform":
                self.omega = self.rng.uniform(-freq_scale, freq_scale, size=self.N)
            else:
                raise ValueError(f"Unknown frequency distribution: {freq_distribution}")
                
        if coupling_matrix is not None:
            from scipy import sparse as _sp
            if hasattr(coupling_matrix, "nodes"):
                import networkx as nx
                c_arr = nx.to_numpy_array(coupling_matrix, dtype=np.float64)
            elif _sp.issparse(coupling_matrix):
                c_arr = np.asarray(coupling_matrix.toarray(), dtype=np.float64)
            else:
                c_arr = np.asarray(coupling_matrix, dtype=np.float64)
            self.A = c_arr if c_arr.ndim == 2 else None
        else:
            self.A = None
        init_theta = _normalize_initial_phases(theta0, initial_phases, self.N)
        if init_theta is not None:
            self.theta = init_theta
        else:
            self.theta = self.rng.uniform(-np.pi, np.pi, size=self.N).astype(np.float64)
        self.phases: np.ndarray = np.empty((0, self.N), dtype=np.float64)
        self.r_series: np.ndarray = np.empty(0, dtype=np.float64)

    def run(
        self,
        t_max: float = 50.0,
        dt_or_K: Optional[float] = None,
        dt: Optional[float] = None,
        K: Optional[float] = None,
        T: Optional[float] = None,
        auto_substep: bool = True,
        **kwargs
    ) -> Tuple[np.ndarray, list]:
        """
        Integrates the ensemble up to t_max, recording phase history in `self.phases`
        (shape: (n_steps, N)) and order parameter history in `self.r_series`.
        Returns `(times, order_parameters)` tuple so `times, r = ensemble.run(T, dt)` unpacks cleanly.
        """
        total_t = float(T) if T is not None else float(t_max)
        # Disambiguate 2nd positional arg: if dt is None and dt_or_K is small (<= 1.0), treat as dt
        if dt is not None:
            dt_val = float(dt)
            k_val = float(K) if K is not None else (float(dt_or_K) if dt_or_K is not None else self.K)
        elif dt_or_K is not None:
            if K is None and float(dt_or_K) <= 1.0:
                dt_val = float(dt_or_K)
                k_val = float(self.K)
            else:
                k_val = float(dt_or_K)
                dt_val = float(self.dt)
        else:
            dt_val = float(self.dt)
            k_val = float(K) if K is not None else float(self.K)

        # If caller initialized `ensemble.phases = rng.uniform(0, 2*pi, N)` as 1D initial state, adopt it
        if isinstance(self.phases, np.ndarray) and self.phases.ndim == 1 and len(self.phases) == self.N:
            self.theta = np.asarray(self.phases, dtype=np.float64).copy()
        elif len(self.theta) != self.N:
            self.theta = self.rng.uniform(-np.pi, np.pi, size=self.N).astype(np.float64)

        if len(self.omega) != self.N:
            self.omega = self.rng.normal(0.0, 1.0, size=self.N).astype(np.float64)

        substeps = _warn_kuramoto_stability(
            "KuramotoEnsemble.run", k_val, dt_val, self.A, self.N, auto_substep=auto_substep
        )
        dt_sub = dt_val / substeps

        n_steps = max(1, int(round(total_t / dt_val)))
        times = np.linspace(0.0, total_t, n_steps, endpoint=False)
        phases = np.empty((n_steps, self.N), dtype=np.float64)
        r_series = np.empty(n_steps, dtype=np.float64)
        for s in range(n_steps):
            phases[s] = self.theta
            r, _ = compute_order_parameter(self.theta)
            r_series[s] = r
            for _ in range(substeps):
                self.step_rk4(k_val, dt_sub)
        self.phases = phases
        self.r_series = r_series
        self.times = times
        return times, r_series.tolist()

    def simulate(self, T: Any = 50.0, dt: Optional[float] = None, K: Optional[float] = None, **kwargs) -> Any:
        """Alias for run(T, dt) returning (times, order_parameters), or 2D phase trajectory
        `self.phases` (shape: (n_steps, N)) when a 1D initial phase vector `theta0` is passed
        as the first positional argument `ensemble.simulate(theta0, T, dt)`."""
        if isinstance(T, (np.ndarray, list, tuple)):
            self.theta = np.asarray(T, dtype=np.float64).copy()
            if "t_max" in kwargs or "T" in kwargs:
                t_max_val = float(kwargs.pop("t_max", kwargs.pop("T", 50.0)))
                dt_val = float(dt) if dt is not None else float(kwargs.pop("dt", self.dt))
                k_val = float(K) if K is not None else None
            elif dt is not None and float(dt) > 1.0:
                t_max_val = float(dt)
                dt_val = float(K) if (K is not None and float(K) <= 1.0) else float(kwargs.pop("dt", self.dt))
                k_val = float(K) if (K is not None and float(K) > 1.0) else None
            else:
                t_max_val = 50.0
                dt_val = float(dt) if dt is not None else float(self.dt)
                k_val = float(K) if K is not None else None
            self.run(t_max=t_max_val, dt=dt_val, K=k_val, **kwargs)
            return self.phases
        if "t_max" in kwargs:
            T = kwargs.pop("t_max")
        return self.run(t_max=T, dt=dt, K=K, **kwargs)

    def step(self, dt: Optional[float] = None, K: Optional[float] = None) -> float:
        """Advances oscillator phases by one step and returns current order parameter r."""
        dt_val = float(dt) if dt is not None else float(self.dt)
        k_val = float(K) if K is not None else float(self.K)
        if isinstance(self.phases, np.ndarray) and self.phases.ndim == 1 and len(self.phases) == self.N:
            self.theta = np.asarray(self.phases, dtype=np.float64).copy()
            self.phases = np.empty((0, self.N), dtype=np.float64)
        self.step_rk4(k_val, dt_val)
        r, _ = compute_order_parameter(self.theta)
        return float(r)

    def set_K(self, K: float):
        """Updates coupling strength K."""
        self.K = float(K)
        self.coupling = float(K)

    def set_k(self, K: float):
        """Alias for set_K."""
        self.set_K(K)

    def order_parameter(self, state_or_t: Any = None) -> float:
        """Returns current scalar Kuramoto order parameter r. Optionally accepts a phase array or evaluation timestamp."""
        if state_or_t is not None and isinstance(state_or_t, (np.ndarray, list, tuple)) and len(state_or_t) == self.N:
            th = np.asarray(state_or_t, dtype=np.float64)
        else:
            th = self.phases if (isinstance(self.phases, np.ndarray) and self.phases.ndim == 1 and len(self.phases) == self.N) else self.theta
        r, _ = compute_order_parameter(th)
        return float(r)
        
    def step_rk4(self, K: float, dt: float):
        """Advances oscillator phases by dt using 4th-order Runge-Kutta."""
        N = self.N
        omega = self.omega
        A = self.A
        th = self.theta
        
        if A is None:
            # O(N) mean-field step
            k1 = _kuramoto_rhs_all_to_all(th, omega, K, N)
            k2 = _kuramoto_rhs_all_to_all(th + 0.5 * dt * k1, omega, K, N)
            k3 = _kuramoto_rhs_all_to_all(th + 0.5 * dt * k2, omega, K, N)
            k4 = _kuramoto_rhs_all_to_all(th + dt * k3, omega, K, N)
        else:
            # O(N^2) network step
            k1 = _kuramoto_rhs_matrix(th, omega, A, K, N)
            k2 = _kuramoto_rhs_matrix(th + 0.5 * dt * k1, omega, A, K, N)
            k3 = _kuramoto_rhs_matrix(th + 0.5 * dt * k2, omega, A, K, N)
            k4 = _kuramoto_rhs_matrix(th + dt * k3, omega, A, K, N)
            
        self.theta = (th + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)) % (2 * np.pi)

class KuramotoResult(dict):
    """Dictionary returned by simulate_kuramoto that also acts as the final 1D phases array
    in NumPy expressions (e.g. `np.exp(1j * phases)` or `np.asarray(phases)`)."""

    def __array__(self, dtype=None, copy=None):
        arr = np.asarray(self["phases"], dtype=dtype)
        if copy:
            return arr.copy()
        return arr

    def __mul__(self, other):
        return np.asarray(self["phases"]) * other

    def __rmul__(self, other):
        return other * np.asarray(self["phases"])

    def __add__(self, other):
        return np.asarray(self["phases"]) + other

    def __radd__(self, other):
        return other + np.asarray(self["phases"])

    def __sub__(self, other):
        return np.asarray(self["phases"]) - other

    def __rsub__(self, other):
        return other - np.asarray(self["phases"])


def simulate_kuramoto(
    n_oscillators: Any = None,
    K: float = 2.0,
    t_max: float = 50.0,
    dt: float = 0.05,
    transient_fraction: float = 0.5,
    coupling_matrix: Optional[np.ndarray] = None,
    natural_frequencies: Optional[np.ndarray] = None,
    freq_distribution: str = "cauchy",
    freq_scale: float = 1.0,
    seed: Optional[int] = 42,
    T: Optional[float] = None,
    steps: Optional[int] = None,
    n_steps: Optional[int] = None,
    N: Optional[int] = None,
    A: Optional[np.ndarray] = None,
    adjacency_matrix: Optional[np.ndarray] = None,
    omega: Optional[np.ndarray] = None,
    theta0: Optional[Any] = None,
    initial_phases: Optional[Any] = None,
    auto_substep: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Runs a complete Kuramoto integration and returns time series of the order parameter,
    steady-state order parameter, and susceptibility.
    Supports passing an adjacency matrix or NetworkX graph as the first positional arg,
    `T=` or `steps=` aliases, and array-protocol conversion on the returned KuramotoResult.

    Coupling normalization:
        - All-to-all (coupling_matrix=None): dtheta_i/dt = omega_i + (K/N) * sum_j sin(theta_j - theta_i)
          = omega_i + K * r * sin(psi - theta_i).
        - Network matrix (coupling_matrix=A): dtheta_i/dt = omega_i + (K/N) * sum_j A_ij * sin(theta_j - theta_i).
          Normalized by 1/N, NOT raw K and NOT K/k_bar (unlike continuation_kuramoto, which normalizes
          non-complete graphs by mean degree k_bar). To match raw unnormalized coupling
          K_raw * sum_j A_ij sin(...), pass K = N * K_raw (or coupling_matrix = N * A); to match
          mean-degree coupling (K_deg / k_bar) * sum_j A_ij sin(...), pass K = (N / k_bar) * K_deg.
    """
    from scipy import sparse as _sp
    if hasattr(n_oscillators, "nodes"):
        import networkx as nx
        A_mat = nx.to_numpy_array(n_oscillators, dtype=np.float64)
        if coupling_matrix is None:
            coupling_matrix = A_mat
        n_oscillators = int(A_mat.shape[0])
    elif _sp.issparse(n_oscillators):
        A_mat = np.asarray(n_oscillators.toarray(), dtype=np.float64)
        if coupling_matrix is None:
            coupling_matrix = A_mat
        n_oscillators = int(A_mat.shape[0])
    elif isinstance(n_oscillators, (np.ndarray, list, tuple)) and np.ndim(n_oscillators) == 2:
        A_mat = np.asarray(n_oscillators, dtype=np.float64)
        if coupling_matrix is None:
            coupling_matrix = A_mat
        n_oscillators = int(A_mat.shape[0])

    if coupling_matrix is None:
        if A is not None:
            coupling_matrix = A
        elif adjacency_matrix is not None:
            coupling_matrix = adjacency_matrix
        elif "adj" in kwargs and kwargs["adj"] is not None:
            coupling_matrix = kwargs["adj"]
    _warn_unrecognized_kuramoto_kwargs(
        "simulate_kuramoto",
        {k: v for k, v in kwargs.items() if k not in _KNOWN_SIMULATE_KWARGS},
    )
    if natural_frequencies is None and omega is not None:
        natural_frequencies = omega

    if N is not None:
        n_oscillators = int(N)
    elif n_oscillators is None:
        inferred = _infer_n_oscillators(coupling_matrix, natural_frequencies)
        n_oscillators = inferred if inferred is not None else 200

    if T is not None:
        t_max = float(T)
        total_steps = max(1, int(round(t_max / dt)))
    elif steps is not None or n_steps is not None:
        total_steps = max(1, int(steps if steps is not None else n_steps))
        t_max = float(total_steps * dt)
    else:
        total_steps = max(1, int(t_max / dt))

    ensemble = KuramotoEnsemble(
        n_oscillators=int(n_oscillators),
        natural_frequencies=natural_frequencies,
        coupling_matrix=coupling_matrix,
        freq_distribution=freq_distribution,
        freq_scale=freq_scale,
        seed=seed,
        K=K,
        dt=dt,
        theta0=theta0,
        initial_phases=initial_phases,
    )

    substeps = _warn_kuramoto_stability(
        "simulate_kuramoto", K, dt, ensemble.A, ensemble.N, auto_substep=auto_substep
    )
    dt_sub = dt / substeps

    n_steps = total_steps
    n_transient = int(n_steps * transient_fraction)
    
    times = np.linspace(0, t_max, n_steps)
    
    if _HAS_NUMBA:
        if ensemble.A is None:
            ensemble.theta, r_series = _simulate_kuramoto_all_to_all_jit(
                ensemble.theta, ensemble.omega, K, dt, n_steps, substeps
            )
        else:
            ensemble.theta, r_series = _simulate_kuramoto_matrix_jit(
                ensemble.theta, ensemble.omega, ensemble.A, K, dt, n_steps, substeps
            )
    else:
        r_series = np.zeros(n_steps, dtype=np.float64)
        for step in range(n_steps):
            r, _ = compute_order_parameter(ensemble.theta)
            r_series[step] = r
            for _ in range(substeps):
                ensemble.step_rk4(K, dt_sub)
        
    steady_r = r_series[n_transient:]
    mean_r = float(np.mean(steady_r))
    std_r = float(np.std(steady_r))
    susceptibility = float(int(n_oscillators) * (std_r ** 2))
    
    return KuramotoResult({
        "N": int(n_oscillators),
        "K": K,
        "t_max": t_max,
        "dt": dt,
        "times": times,
        "time": times,
        "r_series": r_series,
        "order_param_magnitude": r_series,
        "order_parameters": r_series,
        "r": r_series,
        "phases": ensemble.theta,
        "theta": ensemble.theta,
        "steady_mean_r": mean_r,
        "steady_state_order_parameter": mean_r,
        "order_parameter": mean_r,
        "mean_R": mean_r,
        "R": steady_r,
        "steady_std_r": std_r,
        "susceptibility": susceptibility,
        "substeps": int(substeps)
    })

def vectorized_kuramoto(
    N: Optional[int] = None,
    n_oscillators: Optional[int] = None,
    K: float = 2.0,
    omega: Optional[np.ndarray] = None,
    natural_frequencies: Optional[np.ndarray] = None,
    t_transient: float = 200.0,
    t_measure: float = 800.0,
    t_max: Optional[float] = None,
    dt: float = 0.05,
    coupling_matrix: Optional[np.ndarray] = None,
    seed: Optional[int] = 42,
    theta0: Optional[Any] = None,
    initial_phases: Optional[Any] = None,
    auto_substep: bool = True,
) -> Dict[str, Any]:
    """
    High-performance vectorized Kuramoto simulation matching agent expectations.
    Returns dictionary with 'R' (steady-state time series), 'r_series' (full series),
    'mean_R', and 'var_R'.

    Coupling normalization (via KuramotoEnsemble):
        - All-to-all (coupling_matrix=None): dtheta_i/dt = omega_i + (K/N) * sum_j sin(theta_j - theta_i)
          = omega_i + K * r * sin(psi - theta_i).
        - Network matrix (coupling_matrix=A): dtheta_i/dt = omega_i + (K/N) * sum_j A_ij * sin(theta_j - theta_i).
          Normalized by 1/N, NOT raw K and NOT K/k_bar (unlike continuation_kuramoto). To match raw
          coupling K_raw * sum_j A_ij sin(...), pass K = N * K_raw (or coupling_matrix = N * A); to match
          mean-degree coupling (K_deg / k_bar) * sum_j A_ij sin(...), pass K = (N / k_bar) * K_deg.
    """
    freqs = omega if omega is not None else natural_frequencies
    if N is not None:
        n = int(N)
    elif n_oscillators is not None:
        n = int(n_oscillators)
    else:
        inferred = _infer_n_oscillators(coupling_matrix, freqs)
        n = inferred if inferred is not None else 100
    total_time = t_max if t_max is not None else (t_transient + t_measure)
    
    ensemble = KuramotoEnsemble(
        n_oscillators=n,
        natural_frequencies=freqs,
        coupling_matrix=coupling_matrix,
        seed=seed,
        theta0=theta0,
        initial_phases=initial_phases,
    )

    substeps = _warn_kuramoto_stability(
        "vectorized_kuramoto", K, dt, ensemble.A, ensemble.N, auto_substep=auto_substep
    )
    dt_sub = dt / substeps

    n_steps = max(1, int(total_time / dt))
    n_trans = int(t_transient / dt)
    r_series = np.zeros(n_steps, dtype=np.float64)
    
    for step in range(n_steps):
        r, _ = compute_order_parameter(ensemble.theta)
        r_series[step] = r
        for _ in range(substeps):
            ensemble.step_rk4(K, dt_sub)
        
    steady_r = r_series[n_trans:] if n_trans < n_steps else r_series
    mean_r = float(np.mean(steady_r)) if len(steady_r) > 0 else 0.0
    var_r = float(np.var(steady_r)) if len(steady_r) > 0 else 0.0
    std_r = float(np.std(steady_r)) if len(steady_r) > 0 else 0.0
    susceptibility = float(n * var_r)
    
    return {
        "N": n,
        "K": K,
        "R": steady_r,
        "r_series": r_series,
        "mean_R": mean_r,
        "var_R": var_r,
        "steady_mean_r": mean_r,
        "steady_std_r": std_r,
        "susceptibility": susceptibility,
        "substeps": int(substeps)
    }

