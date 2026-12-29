"""
Topological Morphospace Profiling
Computes connected components (Betti-0) via Vietoris-Rips distance filtration
and exact 2D/3D Delaunay Alpha-Complex persistent homology (Betti-0, Betti-1,
Betti-2, and Euler characteristic chi = b0 - b1 + b2).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import ks_2samp


def compute_betti_0_curve(
    points: np.ndarray,
    epsilons: Optional[np.ndarray] = None,
    n_steps: int = 50,
    metric: str = "euclidean",
    **kwargs
) -> Dict[str, Any]:
    """
    Computes Betti-0 (number of connected components) across a filtration of distances.
    At eps -> 0, Betti_0 = N.
    At eps -> max_dist, Betti_0 = 1.
    The decay rate characterizes point cloud clustering and fractal geometry.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    N = len(pts)
    dists = squareform(pdist(pts, metric=metric))

    if epsilons is None:
        max_d = float(np.max(dists)) if dists.size > 0 else 1.0
        epsilons = np.linspace(0.0, max_d if max_d > 0 else 1.0, int(n_steps))
    else:
        epsilons = np.asarray(epsilons, dtype=float)

    betti_0_vals = []
    for eps in epsilons:
        adj = (dists <= eps).astype(np.int32)
        n_components, _ = connected_components(adj, directed=False)
        betti_0_vals.append(int(n_components))

    return {
        "N_points": N,
        "epsilons": epsilons,
        "betti_0": np.array(betti_0_vals, dtype=np.int32),
    }


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _edge_alpha_radii(
    pts: np.ndarray,
    edges_arr: np.ndarray,
    coface_min: np.ndarray,
    tree: cKDTree,
) -> np.ndarray:
    """Computes Gabriel-filtered Alpha-Complex filtration radii for 1-edges."""
    p0 = pts[edges_arr[:, 0]]
    p1 = pts[edges_arr[:, 1]]
    mids = 0.5 * (p0 + p1)
    half_len = 0.5 * np.linalg.norm(p1 - p0, axis=1)
    dists, _ = tree.query(mids, k=min(3, len(pts)))
    if dists.ndim == 1:
        dists = dists[:, None]
    min_d = dists[:, 0]
    is_gabriel = min_d >= (half_len - 1e-11)
    return np.where(is_gabriel, np.minimum(half_len, coface_min), coface_min)


def _alpha_complex_2d(pts: np.ndarray, radii: np.ndarray) -> Dict[str, np.ndarray]:
    n = len(pts)
    try:
        tri = Delaunay(pts)
    except QhullError:
        tri = Delaunay(pts, qhull_options="QJ")
    simplices = tri.simplices  # (M, 3)

    p0 = pts[simplices[:, 0]]
    p1 = pts[simplices[:, 1]]
    p2 = pts[simplices[:, 2]]
    a = np.linalg.norm(p1 - p0, axis=1)
    b = np.linalg.norm(p2 - p1, axis=1)
    c = np.linalg.norm(p0 - p2, axis=1)
    area2 = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    r_tri = np.where(area2 > 1e-14, (a * b * c) / (2.0 * np.maximum(area2, 1e-14)), np.inf)

    # Extract unique undirected edges and min coface triangle radius
    edge_min: Dict[Tuple[int, int], float] = {}
    for t_idx in range(len(simplices)):
        i, j, k = int(simplices[t_idx, 0]), int(simplices[t_idx, 1]), int(simplices[t_idx, 2])
        rt = float(r_tri[t_idx])
        for u, v in ((i, j), (j, k), (i, k)):
            key = (u, v) if u < v else (v, u)
            prev = edge_min.get(key)
            if prev is None or rt < prev:
                edge_min[key] = rt

    edges_arr = np.array(list(edge_min.keys()), dtype=np.int32)
    coface_e = np.array(list(edge_min.values()), dtype=np.float64)
    tree = cKDTree(pts)
    r_edge = _edge_alpha_radii(pts, edges_arr, coface_e, tree)

    # Forward Union-Find sweep for exact Betti-0(r)
    order_e = np.argsort(r_edge, kind="mergesort")
    r_edge_sorted = r_edge[order_e]
    edges_sorted = edges_arr[order_e]
    r_tri_sorted = np.sort(r_tri)

    uf = _UnionFind(n)
    n_comp = n
    e_ptr = 0
    n_edges = len(r_edge_sorted)
    b0 = np.empty(len(radii), dtype=np.int32)
    e_counts = np.searchsorted(r_edge_sorted, radii, side="right").astype(np.int32)
    f_counts = np.searchsorted(r_tri_sorted, radii, side="right").astype(np.int32)

    for idx, r in enumerate(radii):
        while e_ptr < n_edges and r_edge_sorted[e_ptr] <= r:
            if uf.union(int(edges_sorted[e_ptr, 0]), int(edges_sorted[e_ptr, 1])):
                n_comp -= 1
            e_ptr += 1
        b0[idx] = n_comp

    euler = n - e_counts + f_counts
    b2 = np.zeros_like(b0)
    b1 = np.maximum(b0 - euler, 0).astype(np.int32)
    return {
        "betti_0": b0,
        "betti_1": b1,
        "betti_2": b2,
        "euler_char": euler.astype(np.int32),
    }


def _alpha_complex_3d(pts: np.ndarray, radii: np.ndarray) -> Dict[str, np.ndarray]:
    n = len(pts)
    try:
        tri = Delaunay(pts)
    except QhullError:
        tri = Delaunay(pts, qhull_options="QJ")
    tets = tri.simplices  # (M, 4)
    neighbors = tri.neighbors  # (M, 4)
    m_tets = len(tets)
    ext_node = m_tets

    # Vectorized 3D tetrahedron circumradius: solve 2 * [u, v, w]^T * delta = [|u|^2, |v|^2, |w|^2]^T
    p0 = pts[tets[:, 0]]
    u = pts[tets[:, 1]] - p0
    v = pts[tets[:, 2]] - p0
    w = pts[tets[:, 3]] - p0
    mat = 2.0 * np.stack([u, v, w], axis=1)  # (M, 3, 3)
    rhs = np.stack([np.sum(u * u, axis=1), np.sum(v * v, axis=1), np.sum(w * w, axis=1)], axis=1)
    dets = np.linalg.det(mat)
    r_tet = np.full(m_tets, np.inf, dtype=np.float64)
    good = np.abs(dets) > 1e-14
    if np.any(good):
        deltas = np.linalg.solve(mat[good], rhs[good, :, None])[..., 0]
        r_tet[good] = np.linalg.norm(deltas, axis=1)

    # Extract unique 2-faces and their two dual tetrahedron/exterior nodes
    face_map: Dict[Tuple[int, int, int], list] = {}
    for t_idx in range(m_tets):
        verts = (int(tets[t_idx, 0]), int(tets[t_idx, 1]), int(tets[t_idx, 2]), int(tets[t_idx, 3]))
        rt = float(r_tet[t_idx])
        for opp_local in range(4):
            f_verts = tuple(sorted(verts[k] for k in range(4) if k != opp_local))
            nb = int(neighbors[t_idx, opp_local])
            dual_other = nb if nb >= 0 else ext_node
            entry = face_map.get(f_verts)
            if entry is None:
                face_map[f_verts] = [t_idx, dual_other, rt]
            elif rt < entry[2]:
                entry[2] = rt

    faces_arr = np.array(list(face_map.keys()), dtype=np.int32)  # (F, 3)
    face_vals = list(face_map.values())
    dual_u = np.array([v[0] for v in face_vals], dtype=np.int32)
    dual_v = np.array([v[1] for v in face_vals], dtype=np.int32)
    coface_f = np.array([v[2] for v in face_vals], dtype=np.float64)

    # 3D triangle circumcenter, circumradius, and acuteness check for Gabriel faces
    fi = pts[faces_arr[:, 0]]
    fj = pts[faces_arr[:, 1]]
    fk = pts[faces_arr[:, 2]]
    a = fj - fi
    b = fk - fi
    c = fk - fj
    la2 = np.sum(a * a, axis=1)
    lb2 = np.sum(b * b, axis=1)
    axb = np.cross(a, b)
    axb2 = np.sum(axb * axb, axis=1)
    valid_f = axb2 > 1e-24

    r_face = coface_f.copy()
    if np.any(valid_f):
        sel = np.flatnonzero(valid_f)
        av = a[sel]
        bv = b[sel]
        axbv = axb[sel]
        denom = 2.0 * axb2[sel][:, None]
        num = la2[sel][:, None] * np.cross(bv, axbv) + lb2[sel][:, None] * np.cross(av, -axbv)
        delta_f = num / denom
        cf = fi[sel] + delta_f
        rf_circ = np.linalg.norm(delta_f, axis=1)
        tree = cKDTree(pts)
        dists, _ = tree.query(cf, k=min(4, n))
        if dists.ndim == 1:
            dists = dists[:, None]
        is_gabriel = dists[:, 0] >= (rf_circ - 1e-11)
        r_face[sel] = np.where(is_gabriel, np.minimum(rf_circ, coface_f[sel]), coface_f[sel])
    else:
        tree = cKDTree(pts)

    # Extract unique 1-edges from 2-faces with minimum coface face alpha radius
    edge_min: Dict[Tuple[int, int], float] = {}
    for idx in range(len(faces_arr)):
        i, j, k = int(faces_arr[idx, 0]), int(faces_arr[idx, 1]), int(faces_arr[idx, 2])
        rf = float(r_face[idx])
        for u_v, v_v in ((i, j), (j, k), (i, k)):
            key = (u_v, v_v) if u_v < v_v else (v_v, u_v)
            prev = edge_min.get(key)
            if prev is None or rf < prev:
                edge_min[key] = rf

    edges_arr = np.array(list(edge_min.keys()), dtype=np.int32)
    coface_e = np.array(list(edge_min.values()), dtype=np.float64)
    r_edge = _edge_alpha_radii(pts, edges_arr, coface_e, tree)

    # Forward Union-Find for exact Betti-0(r)
    order_e = np.argsort(r_edge, kind="mergesort")
    r_edge_sorted = r_edge[order_e]
    edges_sorted = edges_arr[order_e]

    uf0 = _UnionFind(n)
    n_comp = n
    e_ptr = 0
    b0 = np.empty(len(radii), dtype=np.int32)
    for idx, r in enumerate(radii):
        while e_ptr < len(r_edge_sorted) and r_edge_sorted[e_ptr] <= r:
            if uf0.union(int(edges_sorted[e_ptr, 0]), int(edges_sorted[e_ptr, 1])):
                n_comp -= 1
            e_ptr += 1
        b0[idx] = n_comp

    # Backward Alexander-duality Union-Find on dual graph (0..M-1 + exterior node M) for exact Betti-2(r)
    order_t_desc = np.argsort(-r_tet, kind="mergesort")
    order_f_desc = np.argsort(-r_face, kind="mergesort")
    r_tet_desc = r_tet[order_t_desc]
    r_face_desc = r_face[order_f_desc]
    du_desc = dual_u[order_f_desc]
    dv_desc = dual_v[order_f_desc]

    uf2 = _UnionFind(m_tets + 1)
    is_ext = [False] * (m_tets + 1)
    is_ext[ext_node] = True
    active = [False] * (m_tets + 1)
    active[ext_node] = True
    void_count = 0
    t_ptr = 0
    f_ptr = 0

    b2 = np.empty(len(radii), dtype=np.int32)
    for idx in range(len(radii) - 1, -1, -1):
        r = radii[idx]
        while t_ptr < m_tets and r_tet_desc[t_ptr] > r:
            tn = int(order_t_desc[t_ptr])
            active[tn] = True
            void_count += 1
            t_ptr += 1
        while f_ptr < len(r_face_desc) and r_face_desc[f_ptr] > r:
            a_n = int(du_desc[f_ptr])
            b_n = int(dv_desc[f_ptr])
            if active[a_n] and active[b_n]:
                ra = uf2.find(a_n)
                rb = uf2.find(b_n)
                if ra != rb:
                    ext_a, ext_b = is_ext[ra], is_ext[rb]
                    uf2.union(ra, rb)
                    new_r = uf2.find(ra)
                    if ext_a or ext_b:
                        is_ext[new_r] = True
                    # Either merging two enclosed voids or connecting one enclosed void to exterior
                    if not (ext_a and ext_b):
                        void_count -= 1
            f_ptr += 1
        b2[idx] = max(void_count, 0)

    e_counts = np.searchsorted(r_edge_sorted, radii, side="right").astype(np.int32)
    f_counts = np.searchsorted(np.sort(r_face), radii, side="right").astype(np.int32)
    t_counts = np.searchsorted(np.sort(r_tet), radii, side="right").astype(np.int32)
    euler = (n - e_counts + f_counts - t_counts).astype(np.int32)
    b1 = np.maximum(b0 + b2 - euler, 0).astype(np.int32)
    return {
        "betti_0": b0,
        "betti_1": b1,
        "betti_2": b2,
        "euler_char": euler,
    }


def alpha_complex_filtration(
    points: np.ndarray,
    radii: Optional[np.ndarray] = None,
    n_steps: int = 50,
    normalize_scale: bool = False,
) -> Dict[str, Any]:
    """Computes exact 2D or 3D Delaunay Alpha-Complex Betti curves (b0, b1, b2)
    and Euler characteristic chi = b0 - b1 + b2 across alpha-ball radii.

    When `normalize_scale=True`, coordinates are divided by the median nearest-neighbor
    distance so filtration radii are dimensionless (suitable for cross-domain cosmic-web
    vs. neural connectome comparison).
    """
    raw = points.point_cloud if hasattr(points, "point_cloud") else points
    pts = np.asarray(raw, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"alpha_complex_filtration requires shape (N, 2) or (N, 3), got {pts.shape}")
    n, dim = pts.shape
    if n < dim + 1:
        raise ValueError(f"Need at least {dim + 1} points for {dim}D Alpha-Complex, got {n}")

    nn_dists, _ = cKDTree(pts).query(pts, k=2)
    median_nn = float(np.median(nn_dists[:, 1]))
    scale = max(median_nn, 1e-12) if normalize_scale else 1.0
    pts_work = pts / scale

    if radii is None:
        if normalize_scale:
            rad_arr = np.linspace(0.0, 3.5, int(n_steps))
        else:
            r_max = float(np.percentile(nn_dists[:, 1], 95) * 4.0)
            rad_arr = np.linspace(0.0, max(r_max, 1e-6), int(n_steps))
    else:
        rad_arr = np.sort(np.asarray(radii, dtype=np.float64))

    res = _alpha_complex_2d(pts_work, rad_arr) if dim == 2 else _alpha_complex_3d(pts_work, rad_arr)
    b0 = res["betti_0"]
    b1 = res["betti_1"]
    b2 = res["betti_2"]
    euler = res["euler_char"]

    return {
        "N_points": int(n),
        "dim": int(dim),
        "radii": rad_arr,
        "normalize_scale": bool(normalize_scale),
        "median_nn_scale": float(median_nn),
        "betti_0": b0,
        "betti_1": b1,
        "betti_2": b2,
        "euler_char": euler,
        "auc_b0_norm": float(np.trapezoid(b0 / n, rad_arr)),
        "auc_b1_norm": float(np.trapezoid(b1 / n, rad_arr)),
        "auc_b2_norm": float(np.trapezoid(b2 / n, rad_arr)),
        "peak_b1": int(np.max(b1)),
        "peak_b2": int(np.max(b2)),
    }


betti_curves = alpha_complex_filtration


def compare_homology_profiles(
    points_a: np.ndarray,
    points_b: np.ndarray,
    radii: Optional[np.ndarray] = None,
    n_steps: int = 50,
) -> Dict[str, Any]:
    """Compares scale-normalized Alpha-Complex Betti & Euler profiles between two point clouds
    using two-sample KS statistics and L1 curve distances.
    """
    rad = np.linspace(0.0, 3.5, int(n_steps)) if radii is None else np.sort(np.asarray(radii, dtype=np.float64))
    fa = alpha_complex_filtration(points_a, radii=rad, normalize_scale=True)
    fb = alpha_complex_filtration(points_b, radii=rad, normalize_scale=True)

    metrics: Dict[str, Any] = {}
    for key in ("betti_0", "betti_1", "betti_2", "euler_char"):
        ca = fa[key].astype(np.float64) / fa["N_points"]
        cb = fb[key].astype(np.float64) / fb["N_points"]
        ks = ks_2samp(ca, cb)
        l1 = float(np.trapezoid(np.abs(ca - cb), rad))
        metrics[key] = {
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "l1_curve_distance": l1,
            "auc_a": float(np.trapezoid(ca, rad)),
            "auc_b": float(np.trapezoid(cb, rad)),
        }
    return {
        "radii": rad,
        "dim_a": fa["dim"],
        "dim_b": fb["dim"],
        "profile_a": fa,
        "profile_b": fb,
        "comparisons": metrics,
    }

