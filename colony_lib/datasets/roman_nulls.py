"""
Red-team null generators, rotated detector footprint masks, and IAAFT surrogates
for Nancy Grace Roman Space Telescope benchmarks in `colony_lib.datasets`.

Ensures topological invariants (Betti-0 persistence, normalized graph-Laplacian
spectral gap lambda_1) and time-domain RQA metrics are tested against geometry-
and halo-matched null ensembles rather than naive axis-aligned boxes or unscaled
fixed-epsilon surrogates.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .registry import DATASETS_DIR

PROVENANCE_FILENAME = "roman_benchmarks_provenance.json"
OPENUNIVERSE_TRUTH_FILENAME = "roman_openuniverse_truth.csv"


def load_roman_provenance() -> Dict[str, Any]:
    """Loads `roman_benchmarks_provenance.json` metadata if present."""
    path = os.path.join(DATASETS_DIR, PROVENANCE_FILENAME)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _default_hlwas_geometry() -> Tuple[np.ndarray, np.ndarray, float, float]:
    prov = load_roman_provenance().get("hlwas_1086", {})
    poly = np.asarray(prov.get("s_region_poly_arcsec", []), dtype=np.float64)
    if poly.ndim != 2 or len(poly) < 3:
        poly = np.array(
            [[-220.0, -220.0], [220.0, -220.0], [220.0, 220.0], [-220.0, 220.0]],
            dtype=np.float64,
        )
    halos = np.asarray(prov.get("halo_centers_arcsec", []), dtype=np.float64)
    if halos.ndim != 2 or halos.shape[1] != 2:
        halos = np.empty((0, 2), dtype=np.float64)
    halo_r = float(prov.get("halo_radius_arcsec", 15.0))
    border_m = float(prov.get("border_margin_arcsec", 3.0))
    return poly, halos, halo_r, border_m


def _points_in_ccw_convex_polygon(points_xy: np.ndarray, poly_xy: np.ndarray, margin_arcsec: float = 0.0) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64)
    poly = np.asarray(poly_xy, dtype=np.float64)
    if pts.size == 0:
        return np.zeros(0, dtype=bool)
    if len(poly) < 3:
        return np.ones(len(pts), dtype=bool)
    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    keep_e = lengths > 1e-12
    edges = edges[keep_e]
    lengths = lengths[keep_e]
    verts = poly[keep_e]
    normals = np.column_stack([-edges[:, 1] / lengths, edges[:, 0] / lengths])
    offsets = np.sum(verts * normals, axis=1)
    signed = pts @ normals.T - offsets[None, :]
    return np.all(signed >= float(margin_arcsec), axis=1)


def _unwrap_and_validate_roman_points(points: Any, allow_dim3: bool = False) -> np.ndarray:
    """Unwraps `Dataset.point_cloud` when passed directly and guards against degree- or
    unit-normalized 2D coordinates being silently compared against arcsecond Roman nulls.
    """
    raw = points.point_cloud if hasattr(points, "point_cloud") else points
    pts = np.asarray(raw, dtype=np.float64)
    allowed_dims = (2, 3) if allow_dim3 else (2,)
    if pts.ndim != 2 or pts.shape[1] not in allowed_dims:
        expected = "(N, 2) or (N, 3)" if allow_dim3 else "(N, 2)"
        raise ValueError(f"points must have shape {expected}, got {pts.shape}")
    if pts.shape[1] == 2 and len(pts) >= 10:
        span = np.ptp(pts, axis=0)
        if float(np.max(span)) < 10.0:
            raise ValueError(
                f"2D Roman point cloud span is only {float(np.max(span)):.4g} (max axis ptp < 10.0). "
                "Roman footprint masks and null ensembles expect tangent-plane arcseconds "
                "(e.g. `load_roman_cosmic_web().point_cloud` -> x_arcsec, y_arcsec spanning hundreds of arcsec), "
                "NOT celestial degrees (ra_deg, dec_deg) or unit-normalized [0, 1] coordinates."
            )
    return pts


def points_in_roman_footprint(
    points_xy: np.ndarray,
    poly_xy: Optional[np.ndarray] = None,
    halo_xy: Optional[np.ndarray] = None,
    halo_radius_arcsec: Optional[float] = None,
    border_margin_arcsec: Optional[float] = None,
) -> np.ndarray:
    """Boolean mask of 2D tangent-plane arcsec points inside the rotated Roman HLWAS 1086
    `s_region` polygon and outside all bright-star halo exclusion disks.
    """
    def_poly, def_halos, def_hr, def_bm = _default_hlwas_geometry()
    poly = np.asarray(poly_xy, dtype=np.float64) if poly_xy is not None else def_poly
    halos = np.asarray(halo_xy, dtype=np.float64) if halo_xy is not None else def_halos
    hr = float(halo_radius_arcsec) if halo_radius_arcsec is not None else def_hr
    bm = float(border_margin_arcsec) if border_margin_arcsec is not None else def_bm

    pts = _unwrap_and_validate_roman_points(points_xy, allow_dim3=False)
    inside = _points_in_ccw_convex_polygon(pts, poly, margin_arcsec=bm)
    if len(halos) > 0 and hr > 0.0 and np.any(inside):
        dists, _ = cKDTree(halos).query(pts[inside], k=1)
        idx = np.flatnonzero(inside)
        inside[idx] = dists > hr
    return inside


def _load_openuniverse_coords(dim: int = 2) -> np.ndarray:
    path = os.path.join(DATASETS_DIR, OPENUNIVERSE_TRUTH_FILENAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing OpenUniverse2024 truth catalog at '{path}'. "
            "Run scripts/harvest_roman_benchmarks.py to populate it."
        )
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    if dim == 3:
        return np.column_stack([data["x_mpc"], data["y_mpc"], data["z_mpc"]])
    return np.column_stack([data["x_arcsec"], data["y_arcsec"]])


def sample_roman_footprint_null(
    n_points: int = 600,
    kind: str = "masked_poisson",
    seed: int = 42,
    dim: int = 2,
) -> np.ndarray:
    """Samples matched-density null point clouds for Nancy Grace Roman topology tests.

    Parameters
    ----------
    n_points : int, default 600
        Number of galaxies/points to generate.
    kind : {'masked_poisson', 'naive_unmasked_bbox', 'openuniverse_lcdm'}, default 'masked_poisson'
        - ``'masked_poisson'``: Uniform Poisson rejection-sampled strictly inside the
          rotated ``HLWAS 1086`` ``s_region`` polygon (3" border inset) and outside all
          bright-star halo masks (15" radius). For ``dim=3``, samples uniformly inside
          the OpenUniverse2024 comoving box.
        - ``'naive_unmasked_bbox'``: Axis-aligned bounding box with NO halo mask
          (red-team control reproducing corner/deblending bias).
        - ``'openuniverse_lcdm'``: Bootstrapped/rotated sample drawn from the official
          ``OpenUniverse2024`` Roman-Rubin LCDM truth catalog (masked onto the exact
          ``HLWAS 1086`` footprint when ``dim=2``).
    seed : int, default 42
        RNG seed.
    dim : {2, 3}, default 2
        Spatial dimensionality: 2 for tangent-plane arcsec, 3 for comoving Mpc.

    Returns
    -------
    points : ndarray of shape (n_points, dim)
    """
    n_pts = int(n_points)
    if n_pts <= 0:
        raise ValueError(f"n_points must be positive, got {n_pts}")
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    rng = np.random.default_rng(seed)
    mode = str(kind).strip().lower()

    if dim == 3:
        ou3 = _load_openuniverse_coords(dim=3)
        if mode in ("masked_poisson", "naive_unmasked_bbox"):
            lo = ou3.min(axis=0)
            hi = ou3.max(axis=0)
            return rng.uniform(lo, hi, size=(n_pts, 3))
        if mode == "openuniverse_lcdm":
            idx = rng.choice(len(ou3), size=n_pts, replace=(n_pts > len(ou3)))
            pts = ou3[idx].copy()
            # Apply random azimuthal rotation in (x, y) around patch centroid
            ang = rng.uniform(0.0, 2.0 * np.pi)
            c, s = np.cos(ang), np.sin(ang)
            rx = pts[:, 0] * c - pts[:, 1] * s
            ry = pts[:, 0] * s + pts[:, 1] * c
            pts[:, 0], pts[:, 1] = rx, ry
            return pts
        raise ValueError(f"Unknown null kind '{kind}'. Choose 'masked_poisson', 'naive_unmasked_bbox', or 'openuniverse_lcdm'.")

    poly, halos, hr, bm = _default_hlwas_geometry()
    lo = poly.min(axis=0)
    hi = poly.max(axis=0)

    if mode == "naive_unmasked_bbox":
        return np.column_stack([rng.uniform(lo[0], hi[0], size=n_pts), rng.uniform(lo[1], hi[1], size=n_pts)])

    if mode == "masked_poisson":
        tree = cKDTree(halos) if len(halos) > 0 and hr > 0.0 else None
        chunks = []
        batch = max(4096, 4 * n_pts)
        for _ in range(60):
            cand = np.column_stack([
                rng.uniform(lo[0], hi[0], size=batch),
                rng.uniform(lo[1], hi[1], size=batch),
            ])
            ok = _points_in_ccw_convex_polygon(cand, poly, margin_arcsec=bm)
            if tree is not None and np.any(ok):
                dists, _ = tree.query(cand[ok], k=1)
                idx = np.flatnonzero(ok)
                ok[idx] = dists > hr
            if np.any(ok):
                chunks.append(cand[ok])
                if sum(len(c) for c in chunks) >= n_pts:
                    break
        if not chunks:
            raise RuntimeError("Failed to draw any points inside the masked Roman footprint.")
        return np.vstack(chunks)[:n_pts]

    if mode == "openuniverse_lcdm":
        ou2 = _load_openuniverse_coords(dim=2)
        chunks = []
        for _ in range(40):
            ang = rng.uniform(0.0, 2.0 * np.pi)
            c, s = np.cos(ang), np.sin(ang)
            rot = np.column_stack([ou2[:, 0] * c - ou2[:, 1] * s, ou2[:, 0] * s + ou2[:, 1] * c])
            shift = rng.uniform(-30.0, 30.0, size=2)
            shifted = rot + shift
            ok = points_in_roman_footprint(shifted, poly_xy=poly, halo_xy=halos, halo_radius_arcsec=hr, border_margin_arcsec=bm)
            if np.any(ok):
                chunks.append(shifted[ok])
                if sum(len(ch) for ch in chunks) >= n_pts:
                    break
        if not chunks:
            raise RuntimeError("OpenUniverse2024 patch produced zero points inside the masked Roman footprint.")
        pool = np.vstack(chunks)
        sel = rng.choice(len(pool), size=n_pts, replace=(n_pts > len(pool)))
        return pool[sel]

    raise ValueError(f"Unknown null kind '{kind}'. Choose 'masked_poisson', 'naive_unmasked_bbox', or 'openuniverse_lcdm'.")


def _knn_normalized_lambda1(points: np.ndarray, k: int = 8) -> float:
    from ..network_topology import laplacian_spectrum

    n = len(points)
    k_eff = max(2, min(int(k), n - 2))
    _, idxs = cKDTree(points).query(points, k=k_eff + 1)
    rows = np.repeat(np.arange(n), k_eff)
    cols = idxs[:, 1:].ravel()
    A = csr_matrix((np.ones_like(rows, dtype=np.float64), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    n_comp, labels = connected_components(A, directed=False)
    if n_comp > 1:
        giant = int(np.argmax(np.bincount(labels)))
        keep = np.where(labels == giant)[0]
        A = A[keep][:, keep]
    evals, _ = laplacian_spectrum(A.toarray(), normalized=True)
    return float(evals[1]) if len(evals) > 1 else float("nan")


def evaluate_roman_topology_against_nulls(
    points: Optional[np.ndarray] = None,
    null_kind: str = "masked_poisson",
    n_nulls: int = 20,
    k_nn: int = 8,
    n_eps: int = 35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates Betti-0 persistence AUC and symmetric k-NN normalized Laplacian lambda_1
    against matched Roman footprint / OpenUniverse2024 null ensembles.
    """
    from ..morphospace import betti0_persistence

    if points is None:
        from .loaders import load_roman_cosmic_web
        pts = _unwrap_and_validate_roman_points(load_roman_cosmic_web().point_cloud, allow_dim3=True)
    else:
        pts = _unwrap_and_validate_roman_points(points, allow_dim3=True)
    n_pts, dim = pts.shape
    eps_max = 45.0 if dim == 2 else float(np.percentile(np.linalg.norm(pts - pts.mean(axis=0), axis=1), 65))
    epsilons = np.linspace(0.5 if dim == 2 else eps_max * 0.02, eps_max, int(n_eps))

    b0_real = betti0_persistence(pts, epsilons=epsilons)["betti_0"].astype(np.float64) / n_pts
    lam1_real = _knn_normalized_lambda1(pts, k=k_nn)

    b0_nulls = np.empty((int(n_nulls), len(epsilons)), dtype=np.float64)
    lam1_nulls = np.empty(int(n_nulls), dtype=np.float64)
    for j in range(int(n_nulls)):
        null_pts = sample_roman_footprint_null(n_points=n_pts, kind=null_kind, seed=seed + j, dim=dim)
        b0_nulls[j] = betti0_persistence(null_pts, epsilons=epsilons)["betti_0"].astype(np.float64) / n_pts
        lam1_nulls[j] = _knn_normalized_lambda1(null_pts, k=k_nn)

    b0_null_mean = b0_nulls.mean(axis=0)
    b0_null_std = b0_nulls.std(axis=0, ddof=1) if n_nulls > 1 else np.zeros_like(b0_null_mean)

    auc_real = float(np.trapezoid(b0_real, epsilons))
    auc_nulls = np.array([np.trapezoid(row, epsilons) for row in b0_nulls])
    auc_mean = float(auc_nulls.mean())
    auc_std = float(auc_nulls.std(ddof=1)) if n_nulls > 1 else 0.0
    auc_z = float((auc_real - auc_mean) / max(auc_std, 1e-12))

    lam1_mean = float(np.nanmean(lam1_nulls))
    lam1_std = float(np.nanstd(lam1_nulls, ddof=1)) if n_nulls > 1 else 0.0
    lam1_z = float((lam1_real - lam1_mean) / max(lam1_std, 1e-12))

    return {
        "N_points": int(n_pts),
        "dim": int(dim),
        "null_kind": str(null_kind),
        "n_nulls": int(n_nulls),
        "k_nn": int(k_nn),
        "epsilons": epsilons,
        "betti0_real": b0_real,
        "betti0_null_mean": b0_null_mean,
        "betti0_null_std": b0_null_std,
        "betti0_auc_real": auc_real,
        "betti0_auc_null_mean": auc_mean,
        "betti0_auc_null_std": auc_std,
        "betti0_auc_z": auc_z,
        "lambda1_real": lam1_real,
        "lambda1_null_mean": lam1_mean,
        "lambda1_null_std": lam1_std,
        "lambda1_z": lam1_z,
    }


def _iaaft_single(x: np.ndarray, rng: np.random.Generator, max_iter: int = 50) -> np.ndarray:
    """Iterative Amplitude-Adjusted Fourier Transform surrogate preserving power spectrum & amplitude distribution."""
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    prev_ranks = None
    for _ in range(max_iter):
        yf = np.fft.rfft(y)
        phases = np.where(np.abs(yf) > 0, yf / np.abs(yf), 1.0 + 0.0j)
        s = np.fft.irfft(target_amp * phases, n=len(x))
        ranks = np.argsort(np.argsort(s))
        y = sorted_x[ranks]
        if prev_ranks is not None and np.array_equal(ranks, prev_ranks):
            break
        prev_ranks = ranks
    return y


def generate_roman_time_domain_surrogates(
    series: Optional[np.ndarray] = None,
    kind: str = "iaaft",
    n_surrogates: int = 19,
    max_iter: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Generates surrogate light curves for red-team RQA testing on `roman_time_domain`.

    Parameters
    ----------
    series : 1D ndarray, optional
        Input light curve (defaults to ``load_roman_time_domain().normalized``).
    kind : {'iaaft', 'phase_randomized', 'shuffle'}, default 'iaaft'
        - ``'iaaft'``: Preserves both exact empirical amplitude distribution and power spectrum.
        - ``'phase_randomized'``: Randomizes Fourier phases while keeping power spectrum.
        - ``'shuffle'``: Random temporal permutation (i.i.d. white-noise null).
    n_surrogates : int, default 19
        Number of surrogate series to generate.
    max_iter : int, default 50
        Maximum IAAFT iterations per surrogate.
    seed : int, default 42
        RNG seed.

    Returns
    -------
    surrogates : ndarray of shape (n_surrogates, len(series))
    """
    if series is None:
        from .loaders import load_roman_time_domain
        x = np.asarray(load_roman_time_domain().normalized, dtype=np.float64)
    else:
        x = np.asarray(series, dtype=np.float64).ravel()
    if x.size < 8:
        raise ValueError(f"series too short for surrogate generation: len={x.size}")

    rng = np.random.default_rng(seed)
    mode = str(kind).strip().lower()
    out = np.empty((int(n_surrogates), len(x)), dtype=np.float64)

    if mode == "iaaft":
        for i in range(int(n_surrogates)):
            out[i] = _iaaft_single(x, rng=rng, max_iter=max_iter)
        return out

    if mode == "phase_randomized":
        fft_x = np.fft.rfft(x)
        amp = np.abs(fft_x)
        for i in range(int(n_surrogates)):
            ph = rng.uniform(0.0, 2.0 * np.pi, size=len(amp))
            ph[0] = np.angle(fft_x[0])
            if len(x) % 2 == 0:
                ph[-1] = np.angle(fft_x[-1])
            out[i] = np.fft.irfft(amp * np.exp(1j * ph), n=len(x))
        return out

    if mode == "shuffle":
        for i in range(int(n_surrogates)):
            out[i] = rng.permutation(x)
        return out

    raise ValueError(f"Unknown surrogate kind '{kind}'. Choose 'iaaft', 'phase_randomized', or 'shuffle'.")


__all__ = [
    "load_roman_provenance",
    "points_in_roman_footprint",
    "sample_roman_footprint_null",
    "evaluate_roman_topology_against_nulls",
    "generate_roman_time_domain_surrogates",
]
