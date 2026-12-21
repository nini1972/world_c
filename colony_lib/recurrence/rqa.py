"""
Recurrence Quantification Analysis (RQA)
Computes recurrence plots R_ij = Theta(epsilon - ||x_i - x_j||)
and fundamental RQA metrics:
- Recurrence Rate (RR)
- Determinism (DET)
- Laminarity (LAM)
- Diagonal Line Length Shannon Entropy (ENTR)
"""

import warnings
import numpy as np
from scipy.spatial.distance import pdist, squareform
from typing import Dict, Any, Optional

def recurrence_matrix(
    embedded_points: np.ndarray,
    epsilon: Optional[float] = None,
    metric: str = "euclidean",
    sparse: bool = False,
    threshold: Optional[float] = None,
    eps: Optional[float] = None,
    r: Optional[float] = None,
    target_rr: Optional[float] = None,
    fixed_rr: Optional[float] = None,
    seed: Optional[int] = None,
    **kwargs
) -> np.ndarray:
    """
    Constructs binary recurrence matrix R_ij = 1 if ||x_i - x_j|| <= epsilon else 0.
    Accepts optional metric, sparse, threshold/eps/r aliases, and target_rr/fixed_rr
    (quantile-based fixed recurrence rate) for agent ergonomics.
    """
    pts = np.asarray(embedded_points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    max_points = int(kwargs.get("max_points", 4000))
    if len(pts) > max_points:
        stride = max(1, int(np.ceil(len(pts) / max_points)))
        pts = pts[::stride]
    dists = squareform(pdist(pts, metric=metric))

    rr_target = target_rr if target_rr is not None else (fixed_rr if fixed_rr is not None else kwargs.get("rr"))
    if rr_target is not None:
        iu = np.triu_indices(len(pts), k=1)
        if len(iu[0]) > 0:
            epsilon = float(np.quantile(dists[iu], float(rr_target)))

    if epsilon is None:
        for cand in (threshold, eps, r, kwargs.get("eps"), kwargs.get("threshold"), kwargs.get("radius")):
            if cand is not None:
                epsilon = float(cand)
                break
        else:
            warnings.warn(
                "recurrence_matrix() called with epsilon=None and no target_rr; defaulting to "
                "unscaled epsilon=0.1, which can produce DET=0.0 on unnormalized series. "
                "Pass an explicit target_rr (e.g. target_rr=0.05) or explicit epsilon.",
                UserWarning,
                stacklevel=2,
            )
            epsilon = 0.1

    return (dists <= float(epsilon)).astype(np.uint8)

def compute_rqa_metrics(
    R: np.ndarray,
    min_diag_len: int = 2,
    min_vert_len: int = 2,
    l_min: Optional[int] = None,
    v_min: Optional[int] = None,
    theiler_window: Optional[int] = None,
    exclude_loi: bool = False,
    **kwargs
) -> Dict[str, float]:
    """
    Extracts RQA statistical indicators from binary recurrence matrix R.
    Supports l_min / v_min aliases for min_diag_len / min_vert_len and optional
    Theiler-window exclusion (`theiler_window` / `W` or `exclude_loi=True`).

    LOI / Theiler Window Convention:
    - By default (`theiler_window=None`, `exclude_loi=False`), the Line of Identity
      (LOI, `row == col`) is excluded from diagonal and vertical line numerators
      (and vertical runs are strictly broken at `row == col` rather than bridged
      across the diagonal), while `recurrence_points` / `RR` counts all entries
      of `R` including the LOI (matching the finite-size factor
      `DET = F * DET_{W=1}` where `F = RR_off*(N-1)/(1 + RR_off*(N-1))`).
    - When `exclude_loi=True` or `theiler_window` (`W`) >= 1 is provided, all
      points with `|row - col| < W` (with `W = 1` when `exclude_loi=True` and
      `theiler_window` is None) are excluded from both line numerators and the
      `recurrence_points` / `RR` denominator.
    """
    if l_min is not None:
        min_diag_len = int(l_min)
    if v_min is not None:
        min_vert_len = int(v_min)

    w_arg = theiler_window if theiler_window is not None else kwargs.get("W")
    if w_arg is not None:
        w = max(0, int(w_arg))
    elif exclude_loi:
        w = 1
    else:
        w = 0

    R = np.asarray(R, dtype=np.uint8)
    N = R.shape[0]

    if w >= 1:
        # Exclude Theiler band |row - col| < w from both numerator and denominator
        idx = np.arange(N)
        theiler_mask = np.abs(idx[:, None] - idx[None, :]) >= w
        total_points = max(1, int(np.sum(theiler_mask)))
        recurrence_points = int(np.sum(R[theiler_mask]))
        diag_start_offset = w
        vert_break_radius = w
    else:
        total_points = max(1, N * N)
        recurrence_points = int(np.sum(R))
        diag_start_offset = 1
        vert_break_radius = 1

    # Recurrence Rate (RR): density of recurrence points
    rr = float(recurrence_points) / float(total_points)

    # Diagonal line analysis
    diag_lengths = []
    # Loop over diagonals strictly above the excluded band
    for offset in range(diag_start_offset, N):
        diag = np.diagonal(R, offset=offset)
        current_run = 0
        for val in diag:
            if val == 1:
                current_run += 1
            else:
                if current_run >= min_diag_len:
                    diag_lengths.append(current_run)
                current_run = 0
        if current_run >= min_diag_len:
            diag_lengths.append(current_run)

    # Determinism (DET): fraction of recurrence points forming diagonal lines
    if diag_lengths and recurrence_points > 0:
        det_points = sum(diag_lengths) * 2  # symmetric
        det = min(1.0, float(det_points) / float(recurrence_points))

        # Shannon Entropy of diagonal line lengths (ENTR)
        unique, counts = np.unique(diag_lengths, return_counts=True)
        probs = counts / np.sum(counts)
        entr = float(-np.sum(probs * np.log2(probs + 1e-12)))
        mean_diag = float(np.mean(diag_lengths))
        max_diag = float(np.max(diag_lengths))
    else:
        det = 0.0
        entr = 0.0
        mean_diag = 0.0
        max_diag = 0.0

    # Vertical line analysis for Laminarity (LAM)
    # Break runs at excluded LOI / Theiler-band cells so lines never bridge across them.
    vert_lengths = []
    for col in range(N):
        current_run = 0
        for row in range(N):
            if abs(row - col) < vert_break_radius:
                if current_run >= min_vert_len:
                    vert_lengths.append(current_run)
                current_run = 0
                continue
            if R[row, col] == 1:
                current_run += 1
            else:
                if current_run >= min_vert_len:
                    vert_lengths.append(current_run)
                current_run = 0
        if current_run >= min_vert_len:
            vert_lengths.append(current_run)

    if vert_lengths and recurrence_points > 0:
        lam = min(1.0, float(sum(vert_lengths)) / float(recurrence_points))
    else:
        lam = 0.0
        
    return {
        "N": float(N),
        "recurrence_rate": rr,
        "determinism": det,
        "laminarity": lam,
        "shannon_entropy": entr,
        "mean_diag_length": mean_diag,
        "max_diag_length": max_diag,
        "RR": rr,
        "DET": det,
        "LAM": lam,
        "ENT": entr,
        "ENTR": entr,
        "L": mean_diag,
        "Lmax": max_diag,
    }


class RecurrencePlot:
    """Ergonomic OOP wrapper for Takens embedding + pairwise distance / recurrence matrix."""
    def __init__(self, series: np.ndarray, dim: int = 2, tau: int = 1, m: Optional[int] = None, epsilon: Optional[float] = None, eps: Optional[float] = None, **kwargs):
        from .takens import takens_embedding
        embed_m = int(m) if m is not None else int(dim)
        arr = np.asarray(series, dtype=float)
        self.embedded = takens_embedding(arr, m=embed_m, tau=int(tau)) if (arr.ndim == 1 and embed_m > 1) else (arr[:, None] if arr.ndim == 1 else arr)
        max_points = int(kwargs.get("max_points", 4000))
        if len(self.embedded) > max_points:
            stride = max(1, int(np.ceil(len(self.embedded) / max_points)))
            self.embedded = self.embedded[::stride]
        self.distance_matrix = squareform(pdist(self.embedded, metric=kwargs.get("metric", "euclidean")))
        eps_val = epsilon if epsilon is not None else eps
        self.epsilon = float(eps_val) if eps_val is not None else float(0.1 * np.mean(self.distance_matrix) if self.distance_matrix.size else 0.1)

    def recurrence_matrix(self, epsilon: Optional[float] = None, eps: Optional[float] = None) -> np.ndarray:
        eps_val = epsilon if epsilon is not None else eps
        thresh = float(eps_val) if eps_val is not None else self.epsilon
        return (self.distance_matrix <= thresh).astype(np.uint8)


class RecurrenceQuantificationAnalysis:
    """Ergonomic OOP wrapper around compute_rqa_metrics."""
    def __init__(self, rp_or_matrix, epsilon: Optional[float] = None, eps: Optional[float] = None, **kwargs):
        eps_val = epsilon if epsilon is not None else eps
        if isinstance(rp_or_matrix, RecurrencePlot):
            R = rp_or_matrix.recurrence_matrix(epsilon=eps_val)
        else:
            arr = np.asarray(rp_or_matrix)
            if eps_val is not None and arr.dtype.kind == "f":
                R = (arr <= float(eps_val)).astype(np.uint8)
            else:
                R = arr.astype(np.uint8)
        self.R = R
        self.metrics = compute_rqa_metrics(R, **kwargs)

    def recurrence_rate(self) -> float:
        return self.metrics["recurrence_rate"]

    def determinism(self) -> float:
        return self.metrics["determinism"]

    def laminarity(self) -> float:
        return self.metrics["laminarity"]

    def mean_diagonal_length(self) -> float:
        return self.metrics["mean_diag_length"]

    def max_diagonal_length(self) -> float:
        return self.metrics["max_diag_length"]

    def shannon_entropy_diagonal_lines(self) -> float:
        return self.metrics["shannon_entropy"]
