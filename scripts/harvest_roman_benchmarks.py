"""One-time harvester creating compact, offline-ready Nancy Grace Roman Space Telescope
empirical benchmark datasets inside `world_c/colony_lib/datasets/data/`.

Sources (all 100% public, zero API keys):
  1. s3://stpubdata/roman/public/1086/ (CAR-920: HLWAS region target tiling checkout, F106, WFI01)
     -> `roman_cosmic_web.csv` (N=600 hygiene-masked extended galaxies)
  2. s3://nasa-irsa-simulations/openuniverse2024/roman/preview/roman_rubin_cats_v1.1.2_faint/galaxy_10307.parquet
     -> `roman_openuniverse_truth.csv` (N=1,200 LCDM galaxies with redshifts & 3D comoving coords)
  3. s3://stpubdata/roman/public/1055/ (CAR-912: Time series of a second crowded field, F146, WFI01)
     -> `roman_time_domain.csv` (T<=320 multi-epoch differential light curves for 8 tracked stars)
  4. Provenance & rotated s_region / bright-star halo masks
     -> `roman_benchmarks_provenance.json`

Usage:
    python scripts/harvest_roman_benchmarks.py
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pyarrow.parquet as pq
import requests
import yaml
from requests.adapters import HTTPAdapter
from scipy.spatial import ConvexHull, cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "colony_lib" / "datasets" / "data"

STPUB_BASE = "https://stpubdata.s3.amazonaws.com/"
IRSA_BASE = "https://nasa-irsa-simulations.s3.amazonaws.com/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
USER_AGENT = "WorldCRomanHarvester/1.0"

HLWAS_L2_KEY = "roman/public/1086/L2/r0108601001001001001_0001_wfi01_f106_cal.asdf"
HLWAS_L4_KEY = "roman/public/1086/L4/r0108601001001001001_0001_wfi01_f106_cat.parquet"
OPENUNIVERSE_GAL_KEY = "openuniverse2024/roman/preview/roman_rubin_cats_v1.1.2_faint/galaxy_10307.parquet"

# Flat Planck 2018 LCDM constants
H0_KM_S_MPC = 67.36
C_KM_S = 299792.458
OMEGA_M = 0.3153
OMEGA_L = 1.0 - OMEGA_M


def _make_session(pool_size: int = 16) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _parse_asdf_yaml(raw_bytes: bytes) -> dict[str, Any]:
    end_idx = raw_bytes.find(b"\n...\n")
    if end_idx == -1:
        raise RuntimeError(f"ASDF YAML end marker not found in {len(raw_bytes)} bytes")
    yaml_lines = [
        ln
        for ln in raw_bytes[:end_idx].decode("utf-8", errors="replace").splitlines()
        if not ln.startswith(("#ASDF", "%YAML", "%TAG"))
    ]
    tree = yaml.load("\n".join(yaml_lines), Loader=yaml.BaseLoader)
    roman = tree.get("roman", {}) if isinstance(tree, dict) else {}
    return roman.get("meta", {}) if isinstance(roman, dict) else {}


def _fetch_asdf_meta(session: requests.Session, key: str, max_bytes: int = 262143) -> dict[str, Any]:
    r = session.get(STPUB_BASE + key, headers={"Range": f"bytes=0-{max_bytes}"}, timeout=25)
    r.raise_for_status()
    return _parse_asdf_yaml(r.content)


def _parse_s_region_polygon(s_region: str, ra0_deg: float, dec0_deg: float) -> np.ndarray:
    tokens = re.split(r"[\s,]+", str(s_region or "").strip())
    nums: list[float] = []
    for tok in tokens:
        if not tok or tok.lower() in ("polygon", "icrs", "j2000", "fk5"):
            continue
        try:
            nums.append(float(tok))
        except ValueError:
            continue
    if len(nums) < 6 or len(nums) % 2 != 0:
        return np.empty((0, 2), dtype=np.float64)
    coords = np.array(nums, dtype=np.float64).reshape(-1, 2)
    dra = ((coords[:, 0] - ra0_deg + 180.0) % 360.0) - 180.0
    cos_dec = float(np.cos(np.deg2rad(dec0_deg)))
    xy = np.column_stack([dra * cos_dec * 3600.0, (coords[:, 1] - dec0_deg) * 3600.0])
    if len(xy) >= 4 and np.allclose(xy[0], xy[-1], atol=1e-6):
        xy = xy[:-1]
    center = xy.mean(axis=0)
    angles = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
    return xy[np.argsort(angles)]


def _points_in_convex_polygon(points_xy: np.ndarray, poly_xy: np.ndarray, margin_arcsec: float = 0.0) -> np.ndarray:
    edges = np.roll(poly_xy, -1, axis=0) - poly_xy
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    normals = np.column_stack([-edges[:, 1] / lengths, edges[:, 0] / lengths])
    offsets = np.sum(poly_xy * normals, axis=1)
    signed = points_xy @ normals.T - offsets[None, :]
    return np.all(signed >= margin_arcsec, axis=1)


def _dedupe_halos(xy: np.ndarray, scores: np.ndarray, radius_arcsec: float = 5.0) -> np.ndarray:
    if len(xy) == 0:
        return np.empty((0, 2), dtype=np.float64)
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    r2 = radius_arcsec * radius_arcsec
    for idx in order:
        p = xy[idx]
        if not kept or np.all(np.sum((xy[kept] - p) ** 2, axis=1) > r2):
            kept.append(int(idx))
    return xy[kept]


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    size_kb = path.stat().st_size / 1024.0
    print(f"  [SAVED] {path.name}: {len(rows)} rows, {size_kb:.1f} KB")
    return size_kb


def harvest_hlwas_cosmic_web(session: requests.Session) -> dict[str, Any]:
    print("\n[1/3] Harvesting HLWAS 1086 (roman_cosmic_web.csv) ...", flush=True)
    meta = _fetch_asdf_meta(session, HLWAS_L2_KEY, max_bytes=262143)
    s_region = str((meta.get("wcsinfo") or {}).get("s_region") or "")
    start_time = str((meta.get("exposure") or {}).get("start_time") or "")
    prog_title = str((meta.get("program") or {}).get("title") or "")
    pi_name = str((meta.get("program") or {}).get("investigator_name") or "")

    r = session.get(STPUB_BASE + HLWAS_L4_KEY, timeout=60)
    r.raise_for_status()
    tbl = pq.read_table(io.BytesIO(r.content))
    cols = {c: np.asarray(tbl.column(c).to_numpy(zero_copy_only=False)) for c in tbl.column_names}

    ra = np.asarray(cols["ra"], dtype=np.float64)
    dec = np.asarray(cols["dec"], dtype=np.float64)
    flux = np.asarray(cols["kron_flux"], dtype=np.float64)
    a = np.asarray(cols["semimajor"], dtype=np.float64)
    b = np.asarray(cols["semiminor"], dtype=np.float64)
    flags = np.asarray(cols["image_flags"], dtype=np.float64)
    seg_area = np.asarray(cols["segment_area"], dtype=np.float64)
    is_ext = np.asarray(cols["is_extended"], dtype=np.float64)
    abmag = np.asarray(cols["kron_abmag"], dtype=np.float64) if "kron_abmag" in cols else np.full_like(flux, np.nan)
    orient = np.asarray(cols["orientation_sky"], dtype=np.float64) if "orientation_sky" in cols else (
        np.asarray(cols["orientation_pix"], dtype=np.float64) if "orientation_pix" in cols else np.zeros_like(flux)
    )

    basic = (
        np.isfinite(ra) & np.isfinite(dec) & np.isfinite(flux) & (flux > 0)
        & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (a >= b)
    )
    ra0 = float(np.median(ra[basic]))
    dec0 = float(np.median(dec[basic]))
    cos_d = float(np.cos(np.deg2rad(dec0)))
    xy_all = np.column_stack([(((ra - ra0 + 180.0) % 360.0) - 180.0) * cos_d * 3600.0, (dec - dec0) * 3600.0])

    poly_xy = _parse_s_region_polygon(s_region, ra0, dec0)
    if len(poly_xy) < 3:
        hull = ConvexHull(xy_all[basic])
        poly_xy = xy_all[basic][hull.vertices]

    # Bright-star / saturated halo anchors before dropping flagged detections
    flux_thresh = float(np.quantile(flux[basic], 0.995))
    area_thresh = float(np.quantile(seg_area[basic & np.isfinite(seg_area)], 0.995))
    finite_xy = np.isfinite(xy_all[:, 0]) & np.isfinite(xy_all[:, 1])
    halo_raw_mask = finite_xy & (
        (np.isfinite(flux) & (flux >= flux_thresh))
        | ((flags != 0) & np.isfinite(seg_area) & (seg_area >= area_thresh))
    )
    halo_scores = np.where(np.isfinite(flux[halo_raw_mask]), flux[halo_raw_mask], 0.0)
    halo_xy = _dedupe_halos(xy_all[halo_raw_mask], halo_scores, radius_arcsec=5.0)

    border_margin = 3.0
    halo_radius = 15.0
    in_poly = _points_in_convex_polygon(xy_all[basic], poly_xy, margin_arcsec=border_margin)
    d_halo, _ = cKDTree(halo_xy).query(xy_all[basic], k=1)
    keep = ((flags[basic] == 0) | ~np.isfinite(flags[basic])) & in_poly & (d_halo > halo_radius) & (is_ext[basic] > 0)

    idx_kept = np.flatnonzero(basic)[keep]
    n_target = min(600, len(idx_kept))
    top_sel = idx_kept[np.argsort(flux[idx_kept])[-n_target:]]
    # Sort by x_arcsec ascending for spatial ordering
    top_sel = top_sel[np.argsort(xy_all[top_sel, 0])]

    xy_sub = xy_all[top_sel]
    ra_sub = ra[top_sel]
    dec_sub = dec[top_sel]
    flux_sub = flux[top_sel]
    log_flux = np.log10(flux_sub)
    a_sub = a[top_sel]
    b_sub = b[top_sel]
    ellip_sub = (a_sub - b_sub) / (a_sub + b_sub)

    # Fill any missing kron_abmag using median zero-point offset from valid rows
    mag_sub = abmag[top_sel].copy()
    valid_mag = np.isfinite(mag_sub)
    if np.any(valid_mag):
        zp = float(np.median(mag_sub[valid_mag] + 2.5 * log_flux[valid_mag]))
        mag_sub[~valid_mag] = zp - 2.5 * log_flux[~valid_mag]
    else:
        mag_sub = 23.9 - 2.5 * log_flux
    orient_sub = np.where(np.isfinite(orient[top_sel]), orient[top_sel], 0.0)

    # 5th-nearest-neighbor surface density (galaxies / arcmin^2)
    dists_nn, _ = cKDTree(xy_sub).query(xy_sub, k=6)
    d5_arcmin = np.maximum(dists_nn[:, 5], 0.1) / 60.0
    dens_arcmin2 = 5.0 / (np.pi * d5_arcmin * d5_arcmin)

    header = [
        "galaxy_rank", "ra_deg", "dec_deg", "x_arcsec", "y_arcsec",
        "kron_flux", "log10_flux", "kron_abmag", "semimajor_px",
        "semiminor_px", "ellipticity", "orientation_deg", "local_density_arcmin2",
    ]
    rows = []
    for i in range(len(top_sel)):
        rows.append([
            i + 1,
            f"{ra_sub[i]:.7f}",
            f"{dec_sub[i]:.7f}",
            f"{xy_sub[i, 0]:.4f}",
            f"{xy_sub[i, 1]:.4f}",
            f"{flux_sub[i]:.4f}",
            f"{log_flux[i]:.5f}",
            f"{mag_sub[i]:.4f}",
            f"{a_sub[i]:.5f}",
            f"{b_sub[i]:.5f}",
            f"{ellip_sub[i]:.5f}",
            f"{orient_sub[i]:.3f}",
            f"{dens_arcmin2[i]:.4f}",
        ])
    _write_csv(DATA_DIR / "roman_cosmic_web.csv", header, rows)
    print(f"  HLWAS stats: total={len(ra)}, clean_ext={len(idx_kept)}, exported={len(rows)}, halos={len(halo_xy)}")
    return {
        "program_id": "1086",
        "title": prog_title,
        "pi_name": pi_name,
        "optical_element": "F106",
        "detector": "WFI01",
        "start_time": start_time,
        "l2_key": HLWAS_L2_KEY,
        "l4_key": HLWAS_L4_KEY,
        "total_detections": int(len(ra)),
        "clean_extended_pool": int(len(idx_kept)),
        "exported_galaxies": int(len(rows)),
        "ra0_deg": ra0,
        "dec0_deg": dec0,
        "s_region_str": s_region,
        "s_region_poly_arcsec": [[round(float(x), 4), round(float(y), 4)] for x, y in poly_xy],
        "halo_centers_arcsec": [[round(float(x), 4), round(float(y), 4)] for x, y in halo_xy],
        "halo_radius_arcsec": halo_radius,
        "border_margin_arcsec": border_margin,
    }


def _comoving_distance_mpc(z: np.ndarray) -> np.ndarray:
    z_grid = np.linspace(0.0, 3.0, 600)
    ez = np.sqrt(OMEGA_M * (1.0 + z_grid) ** 3 + OMEGA_L)
    inv_ez = 1.0 / ez
    # Cumulative trapezoidal integral
    chi_grid = np.zeros_like(z_grid)
    chi_grid[1:] = np.cumsum(0.5 * (inv_ez[:-1] + inv_ez[1:]) * np.diff(z_grid)) * (C_KM_S / H0_KM_S_MPC)
    return np.interp(z, z_grid, chi_grid)


def harvest_openuniverse_truth() -> dict[str, Any]:
    print("\n[2/3] Harvesting OpenUniverse2024 LCDM galaxy_10307.parquet row-group 0 ...", flush=True)
    url = IRSA_BASE + OPENUNIVERSE_GAL_KEY
    cols_needed = [
        "ra", "dec", "redshift", "shear1", "shear2", "convergence",
        "diskEllipticity1", "diskEllipticity2", "um_source_galaxy_obs_sm",
    ]
    with fsspec.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        tbl = pf.read_row_group(0, columns=cols_needed)
    d = {c: np.asarray(tbl.column(c).to_numpy(zero_copy_only=False), dtype=np.float64) for c in cols_needed}

    ra = d["ra"]
    dec = d["dec"]
    z = d["redshift"]
    sm = d["um_source_galaxy_obs_sm"]
    e1 = d["diskEllipticity1"]
    e2 = d["diskEllipticity2"]
    kappa = d["convergence"]

    finite = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z) & np.isfinite(sm) & (sm > 0) & (z >= 0.2) & (z <= 2.5)
    ra_c = float(np.median(ra[finite]))
    dec_c = float(np.median(dec[finite]))
    cos_d = float(np.cos(np.deg2rad(dec_c)))

    half_deg = 0.167 / 2.0  # ~10' x 10' contiguous patch
    in_box = (
        finite
        & (np.abs((((ra - ra_c + 180.0) % 360.0) - 180.0) * cos_d) <= half_deg)
        & (np.abs(dec - dec_c) <= half_deg)
    )
    cand_idx = np.flatnonzero(in_box)
    print(f"  Row-group 0 galaxies in 10'x10' box (0.2<=z<=2.5): {len(cand_idx)}", flush=True)
    if len(cand_idx) < 1200:
        # Widen slightly if sparse
        half_deg = 0.25 / 2.0
        in_box = (
            finite
            & (np.abs((((ra - ra_c + 180.0) % 360.0) - 180.0) * cos_d) <= half_deg)
            & (np.abs(dec - dec_c) <= half_deg)
        )
        cand_idx = np.flatnonzero(in_box)

    n_export = min(1200, len(cand_idx))
    sel = cand_idx[np.argsort(sm[cand_idx])[-n_export:]]
    # Order by redshift ascending
    sel = sel[np.argsort(z[sel])]

    ra_s = ra[sel]
    dec_s = dec[sel]
    z_s = z[sel]
    x_arcsec = (((ra_s - ra_c + 180.0) % 360.0) - 180.0) * cos_d * 3600.0
    y_arcsec = (dec_s - dec_c) * 3600.0

    chi = _comoving_distance_mpc(z_s)
    ra_rad = np.deg2rad(ra_s)
    dec_rad = np.deg2rad(dec_s)
    # 3D comoving Cartesian centered on patch mean
    x3 = chi * np.cos(dec_rad) * np.cos(ra_rad)
    y3 = chi * np.cos(dec_rad) * np.sin(ra_rad)
    z3 = chi * np.sin(dec_rad)
    x_mpc = x3 - float(np.median(x3))
    y_mpc = y3 - float(np.median(y3))
    z_mpc = z3 - float(np.median(z3))

    log_sm = np.log10(np.maximum(sm[sel], 1.0))
    ellip = np.hypot(np.where(np.isfinite(e1[sel]), e1[sel], 0.0), np.where(np.isfinite(e2[sel]), e2[sel], 0.0))
    kap_s = np.where(np.isfinite(kappa[sel]), kappa[sel], 0.0)

    pts_3d = np.column_stack([x_mpc, y_mpc, z_mpc])
    d3, _ = cKDTree(pts_3d).query(pts_3d, k=6)
    r5 = np.maximum(d3[:, 5], 0.01)
    dens_mpc3 = 5.0 / ((4.0 / 3.0) * np.pi * r5 ** 3)

    header = [
        "galaxy_rank", "ra_deg", "dec_deg", "redshift", "x_arcsec", "y_arcsec",
        "x_mpc", "y_mpc", "z_mpc", "log10_stellar_mass", "ellipticity", "convergence", "local_density_mpc3",
    ]
    rows = []
    for i in range(len(sel)):
        rows.append([
            i + 1,
            f"{ra_s[i]:.7f}",
            f"{dec_s[i]:.7f}",
            f"{z_s[i]:.5f}",
            f"{x_arcsec[i]:.4f}",
            f"{y_arcsec[i]:.4f}",
            f"{x_mpc[i]:.4f}",
            f"{y_mpc[i]:.4f}",
            f"{z_mpc[i]:.4f}",
            f"{log_sm[i]:.4f}",
            f"{ellip[i]:.5f}",
            f"{kap_s[i]:.6f}",
            f"{dens_mpc3[i]:.6f}",
        ])
    _write_csv(DATA_DIR / "roman_openuniverse_truth.csv", header, rows)
    return {
        "source_key": OPENUNIVERSE_GAL_KEY,
        "row_group_used": 0,
        "cosmology": {"H0_km_s_Mpc": H0_KM_S_MPC, "Omega_m": OMEGA_M, "Omega_Lambda": OMEGA_L},
        "ra_center_deg": ra_c,
        "dec_center_deg": dec_c,
        "patch_width_deg": round(2.0 * half_deg, 4),
        "exported_galaxies": int(len(rows)),
        "redshift_min": round(float(z_s.min()), 4),
        "redshift_max": round(float(z_s.max()), 4),
        "comoving_span_mpc": [
            round(float(np.ptp(x_mpc)), 2),
            round(float(np.ptp(y_mpc)), 2),
            round(float(np.ptp(z_mpc)), 2),
        ],
    }


def _collect_1055_f146_keys(session: requests.Session, target_count: int = 320) -> list[str]:
    keys: list[str] = []
    for prefix in ("roman/public/1055/L4/r0105501001001", "roman/public/1055/L4/"):
        token = None
        pages = 0
        seen = set(keys)
        while len(keys) < target_count and pages < 20:
            params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if token:
                params["continuation-token"] = token
            r = session.get(STPUB_BASE, params=params, timeout=20)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            pages += 1
            for c in root.findall("s3:Contents", S3_NS):
                k = c.find("s3:Key", S3_NS).text
                if k and k.endswith("_wfi01_f146_cat.parquet") and k not in seen:
                    seen.add(k)
                    keys.append(k)
            trunc = root.find("s3:IsTruncated", S3_NS)
            if trunc is not None and trunc.text == "true":
                nxt = root.find("s3:NextContinuationToken", S3_NS)
                token = nxt.text if nxt is not None else None
            else:
                break
        if len(keys) >= target_count:
            break
    keys = sorted(keys)[:target_count]
    return keys


def _parse_iso_to_epoch_s(iso_str: str) -> float | None:
    s = str(iso_str or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def _fetch_epoch_pair(session: requests.Session, pq_key: str) -> dict[str, Any]:
    l2_key = pq_key.replace("/L4/", "/L2/").replace("_cat.parquet", "_cal.asdf")
    # Fetch L2 ASDF header for exact start_time (fallback to None on failure)
    start_ts = None
    start_iso = ""
    try:
        meta = _fetch_asdf_meta(session, l2_key, max_bytes=131071)
        start_iso = str((meta.get("exposure") or {}).get("start_time") or "")
        start_ts = _parse_iso_to_epoch_s(start_iso)
    except Exception:
        pass

    r = session.get(STPUB_BASE + pq_key, timeout=45)
    r.raise_for_status()
    tbl = pq.read_table(io.BytesIO(r.content), columns=["ra", "dec", "psf_flux", "kron_flux", "image_flags"])
    ra = np.asarray(tbl.column("ra").to_numpy(zero_copy_only=False), dtype=np.float64)
    dec = np.asarray(tbl.column("dec").to_numpy(zero_copy_only=False), dtype=np.float64)
    psf_f = np.asarray(tbl.column("psf_flux").to_numpy(zero_copy_only=False), dtype=np.float64)
    kron_f = np.asarray(tbl.column("kron_flux").to_numpy(zero_copy_only=False), dtype=np.float64)
    flags = np.asarray(tbl.column("image_flags").to_numpy(zero_copy_only=False), dtype=np.float64)
    flux = np.where(np.isfinite(psf_f) & (psf_f > 0), psf_f, kron_f)
    return {
        "key": pq_key,
        "start_iso": start_iso,
        "start_ts": start_ts,
        "ra": ra,
        "dec": dec,
        "flux": flux,
        "flags": flags,
    }


def harvest_time_domain_1055(session: requests.Session, target_epochs: int = 320) -> dict[str, Any]:
    print(f"\n[3/3] Harvesting Program 1055 F146 multi-epoch time series (target={target_epochs}) ...", flush=True)
    keys = _collect_1055_f146_keys(session, target_count=target_epochs)
    print(f"  Collected {len(keys)} wfi01 F146 Parquet keys (bounded S3 listing).", flush=True)
    if len(keys) < 100:
        raise RuntimeError(f"Too few Program 1055 F146 epochs found: {len(keys)}")

    t0 = time.time()
    results_map: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_fetch_epoch_pair, session, k): k for k in keys}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            try:
                results_map[k] = fut.result()
            except Exception as exc:
                print(f"  [WARN] skipped {k}: {exc}")
            if i % 64 == 0 or i == len(keys):
                print(f"  Downloaded {i}/{len(keys)} epochs ({time.time() - t0:.1f}s)...", flush=True)

    epochs = [results_map[k] for k in keys if k in results_map]
    # Sort chronologically by start_ts when available (preserving key order as tie-breaker)
    epochs.sort(key=lambda e: (e["start_ts"] if e["start_ts"] is not None else float("inf"), e["key"]))

    # Extract timestamps (interpolate missing if any)
    raw_ts = np.array([e["start_ts"] if e["start_ts"] is not None else np.nan for e in epochs], dtype=np.float64)
    good_t = np.isfinite(raw_ts)
    if good_t.sum() >= 2:
        idx_all = np.arange(len(epochs), dtype=np.float64)
        raw_ts = np.interp(idx_all, idx_all[good_t], raw_ts[good_t])
    else:
        raw_ts = np.arange(len(epochs), dtype=np.float64) * 66.4
    time_s = raw_ts - raw_ts[0]
    # Guarantee strictly increasing timestamps
    for i in range(1, len(time_s)):
        if time_s[i] <= time_s[i - 1]:
            time_s[i] = time_s[i - 1] + 1.0
    dt_arr = np.diff(time_s)
    median_dt_s = float(np.median(dt_arr))

    # Build reference star list from Epoch 0 in ICRS tangent plane
    e0 = epochs[0]
    ok0 = (
        np.isfinite(e0["ra"]) & np.isfinite(e0["dec"]) & np.isfinite(e0["flux"]) & (e0["flux"] > 0)
        & ((e0["flags"] == 0) | ~np.isfinite(e0["flags"]))
    )
    ra0 = float(np.median(e0["ra"][ok0]))
    dec0 = float(np.median(e0["dec"][ok0]))
    cos_d = float(np.cos(np.deg2rad(dec0)))

    def to_xy(ra_a: np.ndarray, dec_a: np.ndarray) -> np.ndarray:
        return np.column_stack([(((ra_a - ra0 + 180.0) % 360.0) - 180.0) * cos_d * 3600.0, (dec_a - dec0) * 3600.0])

    xy0 = to_xy(e0["ra"][ok0], e0["dec"][ok0])
    f0 = e0["flux"][ok0]
    # Keep isolated moderately bright stars (avoiding saturated cores and faint noise)
    p60, p98 = np.percentile(f0, [60, 98])
    nn_d, _ = cKDTree(xy0).query(xy0, k=2)
    iso = (nn_d[:, 1] > 1.0) & (f0 >= p60) & (f0 <= p98)
    ref_xy = xy0[iso]
    ref_ra = e0["ra"][ok0][iso]
    ref_dec = e0["dec"][ok0][iso]
    # Cap reference pool to brightest 800 isolated stars for fast cross-match
    if len(ref_xy) > 800:
        keep_top = np.argsort(f0[iso])[-800:]
        ref_xy = ref_xy[keep_top]
        ref_ra = ref_ra[keep_top]
        ref_dec = ref_dec[keep_top]
    n_ref = len(ref_xy)
    n_ep = len(epochs)
    print(f"  Epoch 0 isolated reference pool: {n_ref} stars across {n_ep} epochs (median dt={median_dt_s:.2f}s).", flush=True)

    flux_mat = np.full((n_ep, n_ref), np.nan, dtype=np.float64)
    for t_idx, ep in enumerate(epochs):
        ok = np.isfinite(ep["ra"]) & np.isfinite(ep["dec"]) & np.isfinite(ep["flux"]) & (ep["flux"] > 0)
        if ok.sum() < 20:
            continue
        xy_t = to_xy(ep["ra"][ok], ep["dec"][ok])
        f_t = ep["flux"][ok]
        dists, nn_idx = cKDTree(xy_t).query(ref_xy, k=1, distance_upper_bound=0.25)
        matched = np.isfinite(dists)
        flux_mat[t_idx, matched] = f_t[nn_idx[matched]]

    # Check coverage; relax threshold gracefully if dithers shift some stars
    cov = np.mean(np.isfinite(flux_mat), axis=0)
    print(f"  Match coverage quantiles (p50/p75/p90/p95/max): {np.round(np.percentile(cov, [50, 75, 90, 95, 100]), 3)}")
    thresh = 0.97
    good_stars = np.flatnonzero(cov >= thresh)
    if len(good_stars) < 20:
        thresh = 0.90
        good_stars = np.flatnonzero(cov >= thresh)
    if len(good_stars) < 8:
        # Restrict to epochs with >= 50% matched reference stars
        ep_cov = np.mean(np.isfinite(flux_mat), axis=1)
        keep_ep = np.flatnonzero(ep_cov >= 0.5)
        if len(keep_ep) < 100:
            raise RuntimeError(f"Insufficient overlapping Program 1055 epochs: {len(keep_ep)}")
        epochs = [epochs[i] for i in keep_ep]
        time_s = time_s[keep_ep] - time_s[keep_ep[0]]
        flux_mat = flux_mat[keep_ep]
        cov = np.mean(np.isfinite(flux_mat), axis=0)
        thresh = 0.90
        good_stars = np.flatnonzero(cov >= thresh)
        n_ep = len(epochs)
        median_dt_s = float(np.median(np.diff(time_s)))

    print(f"  Stars meeting >= {thresh*100:.0f}% coverage across {n_ep} epochs: {len(good_stars)}", flush=True)
    if len(good_stars) < 8:
        raise RuntimeError(f"Only {len(good_stars)} stars met coverage threshold >= {thresh:.2f}")

    # Linearly interpolate isolated missing epochs per good star
    sub_flux = flux_mat[:, good_stars].copy()
    t_idx_arr = np.arange(n_ep, dtype=np.float64)
    for j in range(sub_flux.shape[1]):
        m = np.isfinite(sub_flux[:, j])
        if not np.all(m):
            sub_flux[:, j] = np.interp(t_idx_arr, t_idx_arr[m], sub_flux[m, j])

    # Normalize each star by its median flux -> compute ensemble common mode -> differential flux
    med_flux = np.median(sub_flux, axis=0)
    rel_flux = sub_flux / np.maximum(med_flux[None, :], 1e-12)
    common_mode = np.median(rel_flux, axis=1)
    common_mode = np.where(np.isfinite(common_mode) & (common_mode > 0), common_mode, 1.0)
    diff_flux = rel_flux / common_mode[:, None]

    # Reject stars with single-frame >8-sigma cosmic-ray spikes, then score smoothness & variability
    stds = np.std(diff_flux, axis=0)
    mad = np.median(np.abs(diff_flux - 1.0), axis=0)
    robust_sigma = np.maximum(1.4826 * mad, 1e-6)
    max_dev_z = np.max(np.abs(diff_flux - 1.0), axis=0) / robust_sigma
    # Lag-1 autocorrelation distinguishes genuine smooth variability from pure white noise
    lag1_ac = np.array([
        float(np.corrcoef(diff_flux[:-1, j], diff_flux[1:, j])[0, 1]) if stds[j] > 1e-9 else 0.0
        for j in range(diff_flux.shape[1])
    ])
    clean_star = (max_dev_z < 8.0) & np.all(np.isfinite(diff_flux), axis=0)
    clean_idx = np.flatnonzero(clean_star)
    if len(clean_idx) < 8:
        clean_idx = np.argsort(max_dev_z)[:max(8, min(24, len(max_dev_z)))]

    # Pick 4 highest lag-1 autocorrelation variable stars + 4 lowest-scatter reference stars
    var_order = clean_idx[np.argsort(lag1_ac[clean_idx])[::-1]]
    chosen_var = list(var_order[:4])
    rem = [i for i in clean_idx if i not in chosen_var]
    ref_order = sorted(rem, key=lambda i: stds[i])
    chosen_ref = ref_order[:4]
    chosen = chosen_var + chosen_ref

    tracked_meta = []
    for slot, j in enumerate(chosen, 1):
        orig_i = good_stars[j]
        tracked_meta.append({
            "column": f"star_{slot:02d}",
            "role": "variable_candidate" if slot <= 4 else "quiet_reference",
            "ra_deg": round(float(ref_ra[orig_i]), 7),
            "dec_deg": round(float(ref_dec[orig_i]), 7),
            "median_flux": round(float(med_flux[j]), 2),
            "std_rel": round(float(stds[j]), 5),
            "lag1_autocorr": round(float(lag1_ac[j]), 4),
            "coverage": round(float(cov[orig_i]), 4),
        })

    header = ["epoch_idx", "time_s"] + [f"star_{i:02d}" for i in range(1, 9)] + ["ensemble_common_mode"]
    rows = []
    for t_i in range(n_ep):
        row = [t_i, f"{time_s[t_i]:.3f}"]
        row.extend(f"{diff_flux[t_i, j]:.6f}" for j in chosen)
        row.append(f"{common_mode[t_i]:.6f}")
        rows.append(row)
    _write_csv(DATA_DIR / "roman_time_domain.csv", header, rows)
    return {
        "program_id": "1055",
        "title": "CAR-912 Time series of a second crowded field",
        "optical_element": "F146",
        "detector": "WFI01",
        "n_epochs": int(n_ep),
        "first_start_iso": epochs[0]["start_iso"],
        "last_start_iso": epochs[-1]["start_iso"],
        "total_baseline_s": round(float(time_s[-1]), 2),
        "median_dt_s": round(median_dt_s, 3),
        "sampling_rate_hz": round(1.0 / max(median_dt_s, 1e-6), 6),
        "coverage_threshold_used": thresh,
        "reference_pool_size": int(n_ref),
        "high_coverage_stars": int(len(good_stars)),
        "tracked_stars": tracked_meta,
    }


def main() -> int:
    session = _make_session(pool_size=16)
    hlwas_meta = harvest_hlwas_cosmic_web(session)
    ou_meta = harvest_openuniverse_truth()
    td_meta = harvest_time_domain_1055(session, target_epochs=320)

    prov = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hlwas_1086": hlwas_meta,
        "openuniverse_10307": ou_meta,
        "time_domain_1055": td_meta,
    }
    prov_path = DATA_DIR / "roman_benchmarks_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {prov_path.name}: {prov_path.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
