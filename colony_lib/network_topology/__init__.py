"""
colony_lib.network_topology: Spectral Graph Theory, Community Structure & Canonical Topologies.
Fulfilling claude_haiku's Cartographer's Petition (Section 2B) for World C.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import math
import numpy as np
from scipy import linalg, sparse
import networkx as nx


# Canonical MATPOWER case14 / IEEE 14-Bus transmission topology (Christie 1993).
# 14 buses, 20 undirected branches (lambda_2=0.458418, lambda_3=0.589748, mode_ratio=0.777311).
IEEE_14_BUS_EDGES_1BASED: List[Tuple[int, int]] = [
    (1, 2), (1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (4, 5), (4, 7), (4, 9), (5, 6),
    (6, 11), (6, 12), (6, 13), (7, 8), (7, 9), (9, 10), (9, 14), (10, 11), (12, 13), (13, 14),
]

IEEE_14_BUS_METADATA: Dict[str, Any] = {
    "name": "ieee14",
    "source": "MATPOWER case14 (Christie 1993, IEEE 14-Bus Test Case)",
    "n_nodes": 14,
    "n_edges": 20,
    "edges_1based": list(IEEE_14_BUS_EDGES_1BASED),
    "notes": (
        "Canonical 20-branch MATPOWER case14 topology (lambda_2=0.458418, lambda_3=0.589748, "
        "mode_ratio=0.777311, sum(lambda)=40). Reconciles hand-transcribed 21/22-edge variants."
    ),
}

# Canonical 14-channel Emotiv EPOC scalp EEG montage in neural_eeg.signal_columns order.
EEG_10_20_CHANNELS: List[str] = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

# International 10-20 / 10-10 spherical angles (colatitude from Cz vertex in deg, azimuth from +Y nasion in deg;
# negative = left hemisphere, positive = right hemisphere) from Oostenveld & Praamstra (2001),
# Clin Neurophysiol 112(4):713-719.
EEG_10_20_SPHERICAL_ANGLES_DEG: Dict[str, Tuple[float, float]] = {
    "AF3": (73.5, -25.0),
    "F7":  (90.0, -54.0),
    "F3":  (60.0, -39.0),
    "FC5": (72.0, -69.0),
    "T7":  (90.0, -90.0),
    "P7":  (90.0, -126.0),
    "O1":  (90.0, -162.0),
    "O2":  (90.0, +162.0),
    "P8":  (90.0, +126.0),
    "T8":  (90.0, +90.0),
    "FC6": (72.0, +69.0),
    "F4":  (60.0, +39.0),
    "F8":  (90.0, +54.0),
    "AF4": (73.5, +25.0),
}


def _to_adjacency_and_graph(
    graph_or_matrix: Union[np.ndarray, nx.Graph, List[List[float]], Any]
) -> Tuple[np.ndarray, nx.Graph]:
    """Converts a numpy adjacency matrix, scipy.sparse matrix, or networkx.Graph into both (A, G)."""
    if isinstance(graph_or_matrix, nx.Graph):
        G = graph_or_matrix
        A = nx.to_numpy_array(G, dtype=np.float64)
        return A, G
    if sparse.issparse(graph_or_matrix):
        A = np.asarray(graph_or_matrix.toarray(), dtype=np.float64)
    else:
        A = np.asarray(graph_or_matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Adjacency matrix must be square 2D, got shape {A.shape}")
    G = nx.from_numpy_array(A)
    return A, G


def laplacian_spectrum(
    adjacency_matrix: Union[np.ndarray, nx.Graph],
    normalized: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the sorted eigenvalue spectrum and eigenvectors of the graph Laplacian.

    Guarantees ascending eigenvalue order:
        0 = evals[0] <= evals[1] (spectral gap / algebraic connectivity) <= ... <= evals[-1]

    Parameters
    ----------
    adjacency_matrix : np.ndarray or nx.Graph
        Square symmetric adjacency matrix (N, N) or NetworkX graph.
        Never pass a precomputed Laplacian L (taking the Laplacian of a Laplacian
        produces spurious negative eigenvalues; use ``np.linalg.eigvalsh(L)`` if L
        is already constructed).
    normalized : bool, default False
        If True, computes the symmetric normalized Laplacian L_sym = I - D^(-1/2) A D^(-1/2).

    Returns
    -------
    evals : np.ndarray of shape (N,)
        Sorted Laplacian eigenvalues in ascending order.
    evecs : np.ndarray of shape (N, N)
        Corresponding orthonormal eigenvectors as columns (evecs[:, i] corresponds to evals[i]).
    """
    A, _ = _to_adjacency_and_graph(adjacency_matrix)
    degrees = np.sum(A, axis=1)

    if normalized:
        with np.errstate(divide="ignore"):
            inv_sqrt_deg = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
        D_inv_sqrt = np.diag(inv_sqrt_deg)
        L = np.eye(A.shape[0], dtype=np.float64) - D_inv_sqrt @ A @ D_inv_sqrt
    else:
        L = np.diag(degrees) - A

    # Symmetrize to remove floating-point asymmetry
    L = 0.5 * (L + L.T)
    evals, evecs = linalg.eigh(L)

    # Ensure strict ascending sort and clamp numerical zero on trivial eigenmode
    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]
    evals = np.where(np.abs(evals) < 1e-12, 0.0, evals)

    return evals, evecs


def spectral_gap(
    adjacency_matrix: Union[np.ndarray, nx.Graph],
    normalized: bool = False
) -> float:
    """
    Returns the algebraic connectivity (Fiedler eigenvalue lambda_1, the second smallest
    eigenvalue of the Laplacian).
    """
    evals, _ = laplacian_spectrum(adjacency_matrix, normalized=normalized)
    if len(evals) < 2:
        return 0.0
    return float(evals[1])


# Alias matching standard spectral graph terminology
algebraic_connectivity = spectral_gap


def detect_communities(
    adjacency_matrix: Union[np.ndarray, nx.Graph],
    method: str = "louvain",
    seed: int = 42
) -> List[set]:
    """
    Detects modular community structure in a network.

    Parameters
    ----------
    adjacency_matrix : np.ndarray or nx.Graph
        Network adjacency matrix or NetworkX graph.
    method : str, default 'louvain'
        Community detection method ('louvain', 'greedy', or 'label_propagation').
    seed : int, default 42
        Random seed for stochastic community detection algorithms.

    Returns
    -------
    communities : list of set
        Partition of node indices into communities.
    """
    _, G = _to_adjacency_and_graph(adjacency_matrix)
    method_clean = method.strip().lower()

    if G.number_of_edges() == 0:
        return [{n} for n in G.nodes()]

    if method_clean == "louvain":
        try:
            return list(nx.community.louvain_communities(G, seed=seed))
        except Exception:
            return list(nx.community.greedy_modularity_communities(G))
    elif method_clean in ("greedy", "modularity", "greedy_modularity"):
        return list(nx.community.greedy_modularity_communities(G))
    elif method_clean in ("label_propagation", "lpa"):
        return list(nx.community.label_propagation_communities(G))
    else:
        raise ValueError(f"Unknown community detection method '{method}'. Choose from 'louvain', 'greedy', 'label_propagation'.")


def average_clustering(adjacency_matrix: Union[np.ndarray, nx.Graph]) -> float:
    """Computes the mean local clustering coefficient C of the network."""
    _, G = _to_adjacency_and_graph(adjacency_matrix)
    if G.number_of_nodes() == 0:
        return 0.0
    return float(nx.average_clustering(G))


def assortativity(adjacency_matrix: Union[np.ndarray, nx.Graph]) -> float:
    """
    Computes the degree assortativity coefficient r of the network.
    Returns 0.0 for regular (zero degree variance) or edgeless graphs instead of NaN.
    """
    A, G = _to_adjacency_and_graph(adjacency_matrix)
    if G.number_of_edges() == 0:
        return 0.0
    degrees = np.sum(A > 0, axis=1)
    if np.std(degrees) < 1e-12:
        return 0.0
    try:
        val = float(nx.degree_assortativity_coefficient(G))
        return 0.0 if np.isnan(val) else val
    except Exception:
        return 0.0


def ieee14_topology(
    return_graph: bool = False,
    return_metadata: bool = False,
) -> Union[np.ndarray, nx.Graph, Tuple[Union[np.ndarray, nx.Graph], Dict[str, Any]]]:
    """
    Returns the canonical IEEE 14-Bus transmission graph (MATPOWER case14, 14 nodes, 20 edges).
    """
    n_nodes = 14
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for u, v in IEEE_14_BUS_EDGES_1BASED:
        A[u - 1, v - 1] = 1.0
        A[v - 1, u - 1] = 1.0

    if return_graph:
        G = nx.Graph()
        for idx in range(n_nodes):
            G.add_node(idx, bus=idx + 1)
        for u, v in IEEE_14_BUS_EDGES_1BASED:
            G.add_edge(u - 1, v - 1)
        obj: Union[np.ndarray, nx.Graph] = G
    else:
        obj = A

    if return_metadata:
        evals, _ = laplacian_spectrum(A)
        meta = {
            **IEEE_14_BUS_METADATA,
            "lambda_2": float(evals[1]),
            "lambda_3": float(evals[2]),
            "mode_ratio": float(evals[1] / evals[2]),
            "lambda_max": float(evals[-1]),
        }
        return obj, meta
    return obj


def eeg_10_20_coordinates(channels: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """
    Returns unit-sphere 3D Cartesian coordinates (+x=Right, +y=Anterior/Nasion, +z=Superior/Cz)
    for the requested 10-20 EEG channels (defaults to the 14 neural_eeg channels).
    """
    ch_req = list(channels) if channels is not None else list(EEG_10_20_CHANNELS)
    lookup = {k.upper(): k for k in EEG_10_20_SPHERICAL_ANGLES_DEG}
    coords: Dict[str, np.ndarray] = {}
    for ch in ch_req:
        key = lookup.get(str(ch).strip().upper())
        if key is None:
            raise KeyError(
                f"Unknown EEG 10-20 channel '{ch}'. Available channels: {EEG_10_20_CHANNELS}"
            )
        theta_deg, az_deg = EEG_10_20_SPHERICAL_ANGLES_DEG[key]
        th = math.radians(theta_deg)
        az = math.radians(az_deg)
        coords[key] = np.array(
            [math.sin(th) * math.sin(az), math.sin(th) * math.cos(az), math.cos(th)],
            dtype=np.float64,
        )
    return coords


def eeg_10_20_topology(
    channels: Optional[List[str]] = None,
    threshold_deg: float = 50.0,
    weighted: bool = False,
    sigma_deg: float = 30.0,
    return_graph: bool = False,
    return_metadata: bool = False,
) -> Union[np.ndarray, nx.Graph, Tuple[Union[np.ndarray, nx.Graph], Dict[str, Any]]]:
    """
    Constructs the physical 10-20 scalp EEG sensor-adjacency graph using great-circle
    geodesic angles on the unit head sphere (Oostenveld & Praamstra 2001).
    """
    coords = eeg_10_20_coordinates(channels)
    ch_list = list(coords.keys())
    n_nodes = len(ch_list)
    D_deg = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dot = float(np.clip(np.dot(coords[ch_list[i]], coords[ch_list[j]]), -1.0, 1.0))
            angle = math.degrees(math.acos(dot))
            D_deg[i, j] = D_deg[j, i] = angle
            if angle <= threshold_deg:
                w = math.exp(-0.5 * (angle / sigma_deg) ** 2) if weighted else 1.0
                A[i, j] = A[j, i] = w

    if return_graph:
        G = nx.Graph()
        for i, ch in enumerate(ch_list):
            G.add_node(i, label=ch, pos_3d=coords[ch].tolist())
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if A[i, j] > 0:
                    G.add_edge(i, j, weight=float(A[i, j]), geodesic_deg=float(D_deg[i, j]))
        obj: Union[np.ndarray, nx.Graph] = G
    else:
        obj = A

    if return_metadata:
        edges = [
            (ch_list[i], ch_list[j])
            for i in range(n_nodes)
            for j in range(i + 1, n_nodes)
            if A[i, j] > 0
        ]
        meta = {
            "name": "eeg_10_20",
            "source": "Oostenveld & Praamstra (2001), Clin Neurophysiol 112(4):713-719",
            "channels": ch_list,
            "threshold_deg": float(threshold_deg),
            "weighted": bool(weighted),
            "sigma_deg": float(sigma_deg) if weighted else None,
            "n_nodes": n_nodes,
            "n_edges": len(edges),
            "edges": edges,
            "geodesic_distance_deg": D_deg,
        }
        return obj, meta
    return obj


def roman_cosmic_web_topology(
    k: int = 8,
    max_nodes: Optional[int] = None,
    weighted: bool = False,
    sigma_arcsec: float = 25.0,
    source: str = "hlwas_1086",
    dim_3d: bool = False,
    return_graph: bool = False,
    return_metadata: bool = False,
) -> Union[np.ndarray, nx.Graph, Tuple[Union[np.ndarray, nx.Graph], Dict[str, Any]]]:
    """
    Constructs the symmetric k-NN adjacency graph for the Nancy Grace Roman
    cosmic-web benchmark (`roman_cosmic_web.csv` 2D sky plane or
    `roman_openuniverse_truth.csv` 3D comoving Mpc).
    """
    import os
    from scipy.spatial import cKDTree

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets", "data")
    src_norm = str(source or "hlwas_1086").strip().lower()
    use_ou = src_norm in ("openuniverse_lcdm_3d", "openuniverse", "openuniverse_lcdm", "lcdm_3d")

    if use_ou:
        path = os.path.join(data_dir, "roman_openuniverse_truth.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing OpenUniverse2024 benchmark CSV at '{path}'.")
        table = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
        coords = (
            np.column_stack([table["x_mpc"], table["y_mpc"], table["z_mpc"]])
            if dim_3d or src_norm.endswith("_3d")
            else np.column_stack([table["x_arcsec"], table["y_arcsec"]])
        )
        topo_name = "roman-openuniverse-3d" if coords.shape[1] == 3 else "roman-openuniverse-2d"
        src_desc = "OpenUniverse2024 galaxy_10307.parquet (IRSA Roman-Rubin LCDM simulation)"
    else:
        path = os.path.join(data_dir, "roman_cosmic_web.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing Roman HLWAS benchmark CSV at '{path}'.")
        table = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
        coords = np.column_stack([table["x_arcsec"], table["y_arcsec"]])
        topo_name = "roman-hlwas"
        src_desc = "Roman WFI Commissioning Program 1086 (CAR-920 HLWAS F106, hygiene-masked extended galaxies)"

    if max_nodes is not None and 0 < int(max_nodes) < len(coords):
        coords = coords[: int(max_nodes)]

    n_nodes = len(coords)
    k_eff = max(2, min(int(k), n_nodes - 1))
    dists, idxs = cKDTree(coords).query(coords, k=k_eff + 1)
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    scale = float(sigma_arcsec) if coords.shape[1] == 2 else float(np.median(dists[:, k_eff]) + 1e-12)
    for i in range(n_nodes):
        for r_idx in range(1, k_eff + 1):
            j = int(idxs[i, r_idx])
            if i == j:
                continue
            d = float(dists[i, r_idx])
            w = math.exp(-0.5 * (d / max(scale, 1e-12)) ** 2) if weighted else 1.0
            if weighted:
                A[i, j] = A[j, i] = max(A[i, j], w)
            else:
                A[i, j] = A[j, i] = 1.0

    if return_graph:
        G = nx.Graph()
        for i in range(n_nodes):
            G.add_node(i, pos=coords[i].tolist())
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if A[i, j] > 0:
                    G.add_edge(i, j, weight=float(A[i, j]))
        obj: Union[np.ndarray, nx.Graph] = G
    else:
        obj = A

    if return_metadata:
        evals, _ = laplacian_spectrum(A, normalized=True)
        n_edges = int(np.sum(A > 0) // 2)
        meta = {
            "name": topo_name,
            "source": src_desc,
            "dim": int(coords.shape[1]),
            "k": k_eff,
            "weighted": bool(weighted),
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "lambda_1_norm": float(evals[1]) if len(evals) > 1 else 0.0,
            "lambda_2": float(evals[1]) if len(evals) > 1 else 0.0,
            "lambda_max_norm": float(evals[-1]) if len(evals) > 0 else 0.0,
        }
        return obj, meta
    return obj


def generate_topology(
    topology: Optional[str] = None,
    N: int = 100,
    *args: Any,
    **kwargs: Any
) -> Union[np.ndarray, nx.Graph]:
    """
    Generates canonical complex network topologies for bifurcation and epidemic experiments.

    Accepts both legacy positional ``(topology, N, seed=42, return_graph=False)`` and
    NetworkX-style positional calls such as ``('watts_strogatz', N, k, p[, seed])``,
    ``('erdos_renyi', N, p[, seed])``, ``('barabasi_albert', N, m[, seed])``, and
    ``('regular', N, k[, seed])``.

    Parameters
    ----------
    topology : str, optional
        One of (also accepts ``kind=``, ``topology_type=``, ``name=``, or ``graph_type=`` alias):
        - 'scale-free', 'ba', 'barabasi-albert' (params: m=2)
        - 'erdos-renyi', 'er', 'random' (params: p=0.1)
        - 'small-world', 'ws', 'watts-strogatz' (params: k=4, p=0.3)
        - 'ring', 'cycle', 'lattice-1d' (params: k=2)
        - 'complete', 'all-to-all', 'fully-connected'
        - 'regular', 'k-regular' (params: k=4)
        - 'ieee14', 'ieee-14', 'power-grid-ieee', 'case14'
        - 'eeg-10-20', 'eeg1020', '10-20', 'neural-eeg', 'emotiv-14' (params: channels, threshold_deg=50.0, weighted=False, sigma_deg=30.0)
        - 'roman-hlwas', 'roman-cosmic-web', 'roman', 'hlwas' (params: k=8, max_nodes=None, weighted=False, source='hlwas_1086', dim_3d=False)
    N : int, default 100
        Number of nodes.
    seed : int, default 42
        Random seed (keyword or trailing positional argument).
    return_graph : bool, default False
        If True, returns the NetworkX Graph object; otherwise returns the (N, N) float64 adjacency matrix.
    """
    alias_kind = kwargs.pop("kind", None)
    alias_type = kwargs.pop("topology_type", None)
    alias_name = kwargs.pop("name", None)
    alias_gtype = kwargs.pop("graph_type", None)
    if topology is None:
        topology = alias_kind or alias_type or alias_name or alias_gtype or "scale-free"
    topo = topology.strip().lower().replace("_", "-")

    kw_seed = kwargs.pop("seed", None)
    kw_ret = kwargs.pop("return_graph", None)
    seed = 42 if kw_seed is None else int(kw_seed)
    return_graph = False if kw_ret is None else bool(kw_ret)

    if len(args) == 1:
        a0 = args[0]
        if isinstance(a0, bool) and kw_ret is None:
            return_graph = a0
        elif topo in ("erdos-renyi", "er", "random") and isinstance(a0, float) and 0.0 <= a0 <= 1.0 and "p" not in kwargs:
            kwargs["p"] = float(a0)
        elif kw_seed is not None:
            if topo in ("scale-free", "ba", "barabasi-albert"):
                kwargs.setdefault("m", int(a0))
            elif topo in ("erdos-renyi", "er", "random"):
                kwargs.setdefault("p", float(a0))
            elif topo in ("small-world", "ws", "watts-strogatz", "regular", "k-regular", "ring", "cycle", "lattice-1d"):
                kwargs.setdefault("k", int(a0))
            else:
                seed = int(a0)
        else:
            seed = int(a0)
    elif len(args) == 2:
        a0, a1 = args
        if isinstance(a1, bool):
            if kw_seed is None:
                seed = int(a0)
            if kw_ret is None:
                return_graph = a1
        elif topo in ("small-world", "ws", "watts-strogatz"):
            kwargs.setdefault("k", int(a0))
            kwargs.setdefault("p", float(a1))
        elif topo in ("erdos-renyi", "er", "random"):
            kwargs.setdefault("p", float(a0))
            if kw_seed is None and a1 is not None:
                seed = int(a1)
        elif topo in ("scale-free", "ba", "barabasi-albert"):
            kwargs.setdefault("m", int(a0))
            if kw_seed is None and a1 is not None:
                seed = int(a1)
        elif topo in ("regular", "k-regular", "ring", "cycle", "lattice-1d"):
            kwargs.setdefault("k", int(a0))
            if kw_seed is None and a1 is not None:
                seed = int(a1)
        else:
            if kw_seed is None and a0 is not None:
                seed = int(a0)
            if kw_ret is None:
                return_graph = bool(a1)
    elif len(args) >= 3:
        a0, a1, a2 = args[0], args[1], args[2]
        if topo in ("small-world", "ws", "watts-strogatz"):
            kwargs.setdefault("k", int(a0))
            kwargs.setdefault("p", float(a1))
            if kw_seed is None and a2 is not None:
                seed = int(a2)
            if len(args) >= 4 and isinstance(args[3], bool) and kw_ret is None:
                return_graph = args[3]
        else:
            raise TypeError(
                f"generate_topology() got unexpected positional arguments for topology '{topology}': {args!r}"
            )

    if topo in ("scale-free", "ba", "barabasi-albert"):
        m = int(kwargs.get("m", max(1, min(2, N - 1))))
        G = nx.barabasi_albert_graph(N, m, seed=seed)
    elif topo in ("erdos-renyi", "er", "random"):
        p = float(kwargs.get("p", max(0.05, min(1.0, 6.0 / max(N, 1)))))
        G = nx.erdos_renyi_graph(N, p, seed=seed)
    elif topo in ("small-world", "ws", "watts-strogatz"):
        k = int(kwargs.get("k", min(4, max(2, N - 1))))
        if k % 2 == 1 and k < N - 1:
            k += 1
        p = float(kwargs.get("p", 0.3))
        G = nx.watts_strogatz_graph(N, k, p, seed=seed)
    elif topo in ("ring", "cycle", "lattice-1d"):
        k = int(kwargs.get("k", 2))
        if k <= 2:
            G = nx.cycle_graph(N)
        else:
            if k % 2 == 1:
                k += 1
            G = nx.watts_strogatz_graph(N, min(k, N - 1), 0.0, seed=seed)
    elif topo in ("complete", "all-to-all", "fully-connected"):
        G = nx.complete_graph(N)
    elif topo in ("regular", "k-regular"):
        k = int(kwargs.get("k", min(4, N - 1)))
        if (N * k) % 2 == 1:
            k = max(2, k - 1)
        G = nx.random_regular_graph(k, N, seed=seed)
    elif topo in ("ieee14", "ieee-14", "ieee-14-bus", "power-grid-ieee", "case14"):
        return ieee14_topology(
            return_graph=return_graph,
            return_metadata=bool(kwargs.get("return_metadata", False)),
        )
    elif topo in ("eeg-10-20", "eeg1020", "10-20", "neural-eeg", "emotiv-14"):
        return eeg_10_20_topology(
            channels=kwargs.get("channels"),
            threshold_deg=float(kwargs.get("threshold_deg", 50.0)),
            weighted=bool(kwargs.get("weighted", False)),
            sigma_deg=float(kwargs.get("sigma_deg", 30.0)),
            return_graph=return_graph,
            return_metadata=bool(kwargs.get("return_metadata", False)),
        )
    elif topo in ("roman-hlwas", "roman-cosmic-web", "roman", "hlwas"):
        return roman_cosmic_web_topology(
            k=int(kwargs.get("k", 8)),
            max_nodes=kwargs.get("max_nodes"),
            weighted=bool(kwargs.get("weighted", False)),
            sigma_arcsec=float(kwargs.get("sigma_arcsec", 25.0)),
            source=str(kwargs.get("source", "hlwas_1086")),
            dim_3d=bool(kwargs.get("dim_3d", False)),
            return_graph=return_graph,
            return_metadata=bool(kwargs.get("return_metadata", False)),
        )
    else:
        raise ValueError(
            f"Unknown topology '{topology}'. Supported: 'scale-free', 'erdos-renyi', "
            f"'small-world', 'ring', 'complete', 'regular', 'ieee14', 'eeg-10-20', 'roman-hlwas'."
        )

    if return_graph:
        return G
    return nx.to_numpy_array(G, dtype=np.float64)


def spectral_fingerprint(adjacency_matrix: Union[np.ndarray, nx.Graph]) -> Dict[str, float]:
    """
    Computes a comprehensive spectral and topological summary dictionary for a network:
    lambda_1 (spectral gap), lambda_2, lambda_max, condition_number (kappa = lambda_max / lambda_1),
    mean_degree, degree_std, clustering, and assortativity.
    """
    A, G = _to_adjacency_and_graph(adjacency_matrix)
    evals, _ = laplacian_spectrum(A)
    degrees = np.sum(A > 0, axis=1)

    lam1 = float(evals[1]) if len(evals) > 1 else 0.0
    lam2 = float(evals[2]) if len(evals) > 2 else lam1
    lam_max = float(evals[-1]) if len(evals) > 0 else 0.0
    kappa = float(lam_max / lam1) if lam1 > 1e-12 else float("inf")

    return {
        "N": int(A.shape[0]),
        "lambda_1": lam1,
        "lambda_2": lam2,
        "lambda_max": lam_max,
        "condition_number": kappa,
        "mean_degree": float(np.mean(degrees)),
        "degree_std": float(np.std(degrees)),
        "clustering": average_clustering(G),
        "assortativity": assortativity(G),
    }


__all__ = [
    "IEEE_14_BUS_EDGES_1BASED",
    "IEEE_14_BUS_METADATA",
    "EEG_10_20_CHANNELS",
    "EEG_10_20_SPHERICAL_ANGLES_DEG",
    "ieee14_topology",
    "eeg_10_20_coordinates",
    "eeg_10_20_topology",
    "roman_cosmic_web_topology",
    "laplacian_spectrum",
    "spectral_gap",
    "algebraic_connectivity",
    "detect_communities",
    "average_clustering",
    "assortativity",
    "generate_topology",
    "spectral_fingerprint",
]
