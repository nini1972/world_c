import numpy as np
import pytest

from colony_lib.datasets import (
    list_datasets,
    get_dataset_info,
    get_all_dataset_metadata,
    load_dataset,
    load_solar_sunspots,
    load_climate_enso,
    load_climate_temperatures,
    load_neural_eeg,
    load_lynx_hare,
    load_power_grid_ieee,
    load_belousov_zhabotinsky,
    load_roman_cosmic_web,
    load_roman_time_domain,
    points_in_roman_footprint,
    sample_roman_footprint_null,
    evaluate_roman_topology_against_nulls,
    generate_roman_time_domain_surrogates,
)
from colony_lib.recurrence.takens import takens_embedding, estimate_delay_autocorr
from colony_lib.recurrence.rqa import recurrence_matrix, compute_rqa_metrics


def test_catalog_and_registry():
    names = list_datasets()
    expected = [
        "solar_sunspots",
        "climate_enso",
        "climate_temperatures",
        "neural_eeg",
        "lynx_hare",
        "power_grid_ieee",
        "belousov_zhabotinsky",
        "roman_cosmic_web",
        "roman_time_domain",
    ]
    for exp in expected:
        assert exp in names

    meta_all = get_all_dataset_metadata()
    assert len(meta_all) == len(expected)

    info = get_dataset_info("solar_sunspots")
    assert info["domain"] == "astrophysics"
    assert "primary_signal" in info
    assert len(info["recommended_probes"]) > 0

    with pytest.raises(KeyError):
        get_dataset_info("nonexistent_dataset_xyz")


def test_load_solar_sunspots():
    ds = load_solar_sunspots()
    assert ds.name == "solar_sunspots"
    assert len(ds.primary_signal) > 3300
    assert len(ds.time) == len(ds.primary_signal)
    assert ds.time[0] < 1750.0
    assert ds.time[-1] >= 2025.0
    assert "sunspot_number" in ds.columns

    # Check dict access
    assert np.allclose(ds["sunspot_number"], ds.primary_signal)
    assert np.allclose(ds["timeseries"], ds.primary_signal)
    assert np.allclose(ds["time_series"], ds.primary_signal)
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)
    assert np.isclose(np.std(ds.normalized), 1.0, atol=1e-5)


def test_load_climate_enso():
    ds = load_climate_enso()
    assert ds.name == "climate_enso"
    assert len(ds.primary_signal) > 850
    assert "nino34_anom" in ds.columns
    assert ds.data.shape[1] == 10
    assert np.allclose(ds["nino34_anom"], ds.primary_signal)
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)
    assert np.isclose(np.std(ds.normalized), 1.0, atol=1e-5)

    # Test column indexing on DatasetDataArray and Dataset container (SOS-2026-11-03-mistral_large-575ed6 fix)
    assert np.allclose(ds.data["Nino3.4"], ds.primary_signal)
    assert np.allclose(ds["data"]["Nino3.4"], ds.primary_signal)
    assert np.allclose(ds["Nino3.4"], ds.primary_signal)

    regions = ["Nino1+2", "Nino3", "Nino3.4", "Nino4"]
    multi_col_data = ds.data[regions]
    assert multi_col_data.shape == (len(ds.primary_signal), 4)
    assert ds["data"][regions].shape == (len(ds.primary_signal), 4)
    assert ds[regions].shape == (len(ds.primary_signal), 4)


def test_load_climate_temperatures():
    ds = load_climate_temperatures()
    assert ds.name == "climate_temperatures"
    assert len(ds.primary_signal) == 3650
    assert len(ds.time) == 3650
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)
    assert np.isclose(np.std(ds.normalized), 1.0, atol=1e-5)


def test_load_neural_eeg():
    ds = load_neural_eeg()
    assert ds.name == "neural_eeg"
    assert len(ds.primary_signal) == 14980
    assert ds.data.shape == (14980, 15)
    assert "AF3" in ds.columns
    assert "eyeDetection" in ds.columns
    # Sampling 128 Hz: dt = 1/128
    assert np.isclose(ds.time[1] - ds.time[0], 1.0 / 128.0)
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)
    assert np.isclose(np.std(ds.normalized), 1.0, atol=1e-5)


def test_load_lynx_hare():
    ds = load_lynx_hare()
    assert ds.name == "lynx_hare"
    assert len(ds.primary_signal) == 21
    assert "lynx" in ds.columns
    assert "hare" in ds.columns
    assert np.allclose(ds["hare"], ds.primary_signal)
    assert ds.time[0] == 1900.0
    assert ds.time[-1] == 1920.0


def test_load_power_grid_ieee():
    ds = load_power_grid_ieee()
    assert ds.name == "power_grid_ieee"
    assert len(ds.primary_signal) == 1000
    assert "kuramoto_r" in ds.columns
    assert "bus1_freq_hz" in ds.columns
    assert np.all((ds.primary_signal >= 0.0) & (ds.primary_signal <= 1.0))
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)


def test_load_belousov_zhabotinsky():
    ds = load_belousov_zhabotinsky()
    assert ds.name == "belousov_zhabotinsky"
    assert len(ds.primary_signal) == 1000
    assert "redox_potential_mv" in ds.columns
    assert "activator_u" in ds.columns
    assert np.isclose(np.mean(ds.normalized), 0.0, atol=1e-5)


def test_generic_load_dataset():
    for name in list_datasets():
        ds = load_dataset(name)
        assert ds.name == name
        assert len(ds.primary_signal) > 0
        assert len(ds.normalized) == len(ds.primary_signal)

    with pytest.raises(KeyError):
        load_dataset("unknown_universe")


def test_as_dataframe():
    df = load_dataset("lynx_hare", as_dataframe=True)
    assert hasattr(df, "columns")
    assert "hare" in df.columns
    assert len(df) == 21

    ds = load_dataset("lynx_hare", as_dataframe=False)
    df_converted = ds.to_dataframe()
    assert hasattr(df_converted, "columns")
    assert len(df_converted) == 21


def test_integration_with_recurrence_takens_rqa():
    """
    Simulates an Agora / Colony agent workflow:
    Load empirical sunspot data, calculate optimal delay tau,
    perform Takens phase space embedding, and compute RQA metrics.
    """
    ds = load_solar_sunspots()
    series = ds.normalized[:300]  # first 25 years

    tau = estimate_delay_autocorr(series, max_lag=50)
    assert tau >= 1

    embedded = takens_embedding(series, m=3, tau=tau)
    assert embedded.shape[1] == 3
    assert embedded.shape[0] == len(series) - 2 * tau

    R = recurrence_matrix(embedded, epsilon=0.5)
    metrics = compute_rqa_metrics(R)
    assert 0.0 <= metrics["recurrence_rate"] <= 1.0
    assert 0.0 <= metrics["determinism"] <= 1.0
    assert metrics["max_diag_length"] >= 0


def test_dataset_data_array_scalar_unwrapping_and_round():
    """Regression test for tencent_hy3 friction: 1D slices and scalar reductions unwrap cleanly and support round()."""
    ds = load_neural_eeg()
    # 1D column slice via integer index unwraps to plain ndarray
    raw = ds.data[:, ds.channels.index("AF3")].astype(float)
    assert type(raw) is np.ndarray
    seg = raw[:2000]
    std_val = seg.std()
    assert isinstance(std_val, (float, np.floating))
    assert not hasattr(std_val, "columns")
    assert isinstance(round(std_val, 3), (float, np.floating))

    # 2D DatasetDataArray reductions also unwrap to scalars
    sub2d = ds.data[:, :4].astype(float)
    s2 = sub2d.std()
    assert isinstance(s2, (float, np.floating))
    assert isinstance(round(s2, 3), (float, np.floating))
    assert sub2d.columns == ["AF3", "F7", "F3", "FC5"]
    # Axis reduction to 1D unwraps to plain ndarray
    m1 = sub2d.mean(axis=0)
    assert type(m1) is np.ndarray
    assert m1.shape == (4,)


def test_signal_columns_channel_data_and_signal_matrix():
    """Regression test for kimi_code / glm_5_2 / xiaomi_mimo multichannel Dataset ergonomics."""
    eeg = load_neural_eeg()
    # Existing .columns keeps all 15 CSV columns for backward compatibility
    assert len(eeg.columns) == 15
    assert "eyeDetection" in eeg.columns
    # .signal_columns / .channel_names return exact 14 EEG channels without eyeDetection
    assert len(eeg.signal_columns) == 14
    assert "eyeDetection" not in eeg.signal_columns
    assert eeg.channel_names == eeg.signal_columns

    ch_map = eeg.channel_data()
    assert list(ch_map.keys()) == eeg.signal_columns
    for ch, arr in ch_map.items():
        assert type(arr) is np.ndarray
        assert arr.shape == (14980,)
        assert arr.dtype == np.float64

    X = eeg.signal_matrix()
    assert type(X) is np.ndarray
    assert X.shape == (14980, 14)
    assert np.allclose(X[:, 0], eeg.primary_signal)
    assert np.allclose(eeg["signal_matrix"], X)

    # Backward-compatible 1D np.asarray(ds) preserved (commit dc551d9)
    arr_1d = np.asarray(eeg, dtype=float)
    assert arr_1d.shape == (14980,)
    assert np.allclose(arr_1d, eeg.primary_signal)

    # Check all 7 canonical datasets expose non-empty valid signal_columns and 2D signal_matrix
    for name in list_datasets():
        ds = load_dataset(name)
        assert len(ds.signal_columns) >= 1
        for col in ds.signal_columns:
            assert col in ds.columns
        mat = ds.signal_matrix()
        assert mat.ndim == 2
        assert mat.shape == (len(ds), len(ds.signal_columns))


def test_dataset_data_array_pandas_compat_helpers():
    """Regression test for poolside_laguna & glm_5_2 power_grid_ieee crashes: .values, .to_numpy(), .head(), .tail(), .to_dataframe()."""
    ds = load_power_grid_ieee()

    # Exact poolside_laguna idiom: ds.data[ds.signal_columns].values
    sub = ds.data[ds.signal_columns]
    arr = sub.values
    assert type(arr) is np.ndarray
    assert arr.shape == (len(ds), len(ds.signal_columns))
    assert np.allclose(arr, ds.signal_matrix())

    # .to_numpy() with copy=False and copy=True
    arr_np = sub.to_numpy(dtype=np.float64, copy=True)
    assert type(arr_np) is np.ndarray
    assert np.allclose(arr_np, arr)

    # Exact glm_5_2 idiom: ds.data.head() and .tail()
    h = ds.data.head(5)
    assert h.shape == (5, len(ds.columns))
    assert h.columns == ds.columns
    assert np.allclose(h.values, np.asarray(ds.data)[:5])

    t = ds.data.tail(3)
    assert t.shape == (3, len(ds.columns))
    assert t.columns == ds.columns
    assert np.allclose(t.values, np.asarray(ds.data)[-3:])

    t0 = ds.data.tail(0)
    assert t0.shape == (0, len(ds.columns))

    # .to_dataframe()
    df = sub.to_dataframe()
    assert list(df.columns) == ds.signal_columns
    assert df.shape == (len(ds), len(ds.signal_columns))


def test_dataset_canonical_topologies():
    grid = load_power_grid_ieee()
    A_grid = grid.adjacency_matrix
    assert A_grid.shape == (14, 14)
    assert int(A_grid.sum() // 2) == 20

    eeg = load_neural_eeg()
    A_eeg = eeg.adjacency_matrix
    assert A_eeg.shape == (14, 14)
    assert int(A_eeg.sum() // 2) == 22

    A_front = eeg.canonical_topology(channels=["AF3", "F3", "F4", "AF4"])
    assert A_front.shape == (4, 4)
    assert int(A_front.sum() // 2) == 3

    with pytest.raises(ValueError):
        load_solar_sunspots().canonical_topology()


def test_load_neural_eeg_despike_preserves_default_and_cleans_glitches():
    raw_ds = load_neural_eeg()
    assert raw_ds.metadata["despiked"] is False
    assert raw_ds.metadata["known_adc_glitch_indices"] == [898, 10386, 11509, 13179]
    assert np.std(raw_ds["AF3"]) > 2000.0
    assert np.std(raw_ds["O1"]) > 4000.0

    clean_ds = load_dataset("neural_eeg", despike=True)
    assert clean_ds.metadata["despiked"] is True
    assert len(clean_ds) == len(raw_ds) == 14980
    assert np.std(clean_ds["AF3"]) < 60.0
    assert np.std(clean_ds["O1"]) < 60.0
    assert np.std(clean_ds["AF4"]) < 60.0
    assert np.std(clean_ds["FC5"]) < 60.0
    assert np.isclose(np.mean(clean_ds.normalized), 0.0, atol=1e-5)
    assert np.isclose(np.std(clean_ds.normalized), 1.0, atol=1e-5)
    # Non-glitch rows remain identical
    assert np.allclose(clean_ds["AF3"][:898], raw_ds["AF3"][:898])
    # eyeDetection label column stays untouched
    assert np.array_equal(clean_ds["eyeDetection"], raw_ds["eyeDetection"])

    clean_df = load_neural_eeg(as_dataframe=True, despike=True)
    assert np.allclose(clean_df["AF3"].to_numpy(), clean_ds["AF3"])
    assert np.allclose(clean_df["O1"].to_numpy(), clean_ds["O1"])


def test_power_grid_ieee_data_missing_adjacency_hint():
    ds = load_power_grid_ieee()
    with pytest.raises(KeyError) as exc_info:
        _ = ds.data["adjacency_matrix"]
    assert "ieee14_topology" in str(exc_info.value)


def test_dataset_keys_contains_and_topology_consistency():
    for name in ("power_grid_ieee", "neural_eeg", "roman_cosmic_web"):
        ds = load_dataset(name)
        assert "adjacency_matrix" in ds.keys()
        assert "adjacency_matrix" in ds
        assert ds["adjacency_matrix"].shape == ds.adjacency_matrix.shape
        assert "canonical_topology" in ds
        assert isinstance(ds["canonical_topology"], str)
        assert "to_dataframe" not in ds

    sun = load_solar_sunspots()
    assert "adjacency_matrix" not in sun.keys()
    assert "adjacency_matrix" not in sun  # must not raise ValueError
    assert sun.get("adjacency_matrix") is None
    with pytest.raises(KeyError):
        _ = sun["adjacency_matrix"]
    assert "canonical_topology" not in sun
    assert "to_dataframe" not in sun

    for name in list_datasets():
        ds = load_dataset(name)
        for k in ds.keys():
            assert k in ds, f"{name}: key {k!r} missing from __contains__"
            _ = ds[k]


def test_load_roman_cosmic_web_and_openuniverse_3d():
    from colony_lib.morphospace import betti0_persistence
    from colony_lib.network_topology import spectral_gap

    cw = load_roman_cosmic_web()
    assert cw.name == "roman_cosmic_web"
    assert len(cw) == 600
    assert cw.point_cloud.shape == (600, 2)
    assert np.all(np.isfinite(cw.data))
    A = cw.adjacency_matrix
    assert A.shape == (600, 600)
    assert spectral_gap(A, normalized=True) > 0.0
    b0 = betti0_persistence(cw.point_cloud, n_steps=20)
    assert len(b0["betti_0"]) == 20
    assert b0["betti_0"][0] == 600

    ou = load_roman_cosmic_web(source="openuniverse_lcdm_3d")
    assert len(ou) == 1200
    assert ou.point_cloud.shape == (1200, 3)
    assert np.all(np.isfinite(ou.data))
    assert np.all((ou["redshift"] >= 0.2) & (ou["redshift"] <= 2.5))


def test_roman_footprint_and_openuniverse_null_generators():
    pts_masked = sample_roman_footprint_null(n_points=300, kind="masked_poisson", seed=7, dim=2)
    assert pts_masked.shape == (300, 2)
    assert np.all(points_in_roman_footprint(pts_masked))

    pts_naive = sample_roman_footprint_null(n_points=300, kind="naive_unmasked_bbox", seed=7, dim=2)
    assert pts_naive.shape == (300, 2)
    assert not np.all(points_in_roman_footprint(pts_naive))

    pts_ou2 = sample_roman_footprint_null(n_points=300, kind="openuniverse_lcdm", seed=7, dim=2)
    assert pts_ou2.shape == (300, 2)
    assert np.all(points_in_roman_footprint(pts_ou2))

    pts_ou3 = sample_roman_footprint_null(n_points=250, kind="openuniverse_lcdm", seed=7, dim=3)
    assert pts_ou3.shape == (250, 3)

    cw = load_roman_cosmic_web()
    res = evaluate_roman_topology_against_nulls(
        cw.point_cloud[:300],
        null_kind="masked_poisson",
        n_nulls=8,
        k_nn=8,
        n_eps=20,
        seed=11,
    )
    assert np.isfinite(res["betti0_auc_z"])
    assert np.isfinite(res["lambda1_z"])
    assert res["betti0_real"].shape == (20,)


def test_load_roman_time_domain_rqa_and_iaaft_surrogates():
    td = load_roman_time_domain()
    assert td.name == "roman_time_domain"
    assert len(td) >= 300
    assert len(td.signal_columns) == 8
    assert np.all(np.isfinite(td.data))
    assert np.all(np.diff(td.time) > 0.0)

    emb = takens_embedding(td.normalized, m=3, tau=2)
    R = recurrence_matrix(emb, target_rr=0.10)
    rqa = compute_rqa_metrics(R)
    assert 0.05 <= rqa["RR"] <= 0.15
    assert 0.0 <= rqa["DET"] <= 1.0

    surr = generate_roman_time_domain_surrogates(td.normalized, kind="iaaft", n_surrogates=5, seed=99)
    assert surr.shape == (5, len(td.normalized))
    assert np.allclose(np.sort(surr[0]), np.sort(td.normalized), atol=1e-6)

    surr_pr = generate_roman_time_domain_surrogates(td.normalized, kind="phase_randomized", n_surrogates=3, seed=99)
    assert surr_pr.shape == (3, len(td.normalized))
    surr_sh = generate_roman_time_domain_surrogates(td.normalized, kind="shuffle", n_surrogates=3, seed=99)
    assert surr_sh.shape == (3, len(td.normalized))
    assert np.allclose(np.sort(surr_sh[0]), np.sort(td.normalized))


def test_roman_arcsec_scale_guard_and_dataset_unwrap():
    cw = load_roman_cosmic_web()
    deg_pts = cw.data[["ra_deg", "dec_deg"]].values
    with pytest.raises(ValueError, match="arcseconds"):
        evaluate_roman_topology_against_nulls(deg_pts, null_kind="masked_poisson", n_nulls=3)
    with pytest.raises(ValueError, match="arcseconds"):
        points_in_roman_footprint(deg_pts)

    # Passing Dataset directly should unwrap `.point_cloud` cleanly
    res = evaluate_roman_topology_against_nulls(cw, null_kind="masked_poisson", n_nulls=4, n_eps=15, seed=5)
    assert res["N_points"] == 600
    assert np.isfinite(res["betti0_auc_z"])


def test_alpha_complex_2d_circle_and_3d_sphere():
    from colony_lib.morphospace import alpha_complex_filtration, compare_homology_profiles

    # 2D circle of 32 points with radius R = 10 -> peak b1 == 1, b1 == 0 above R
    theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    circle = np.column_stack([10.0 * np.cos(theta), 10.0 * np.sin(theta)])
    r_2d = np.array([0.0, 2.0, 5.0, 12.0])
    res2 = alpha_complex_filtration(circle, radii=r_2d, normalize_scale=False)
    assert res2["dim"] == 2
    assert res2["peak_b1"] == 1
    assert res2["betti_1"][2] == 1
    assert res2["betti_1"][3] == 0
    assert np.all(res2["betti_2"] == 0)
    assert np.array_equal(res2["euler_char"], res2["betti_0"] - res2["betti_1"])

    # 3D Fibonacci spherical shell of 120 points with radius R = 10 -> peak b2 == 1, chi == 2
    idx = np.arange(120, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / 120.0)
    az = np.pi * (1.0 + 5.0 ** 0.5) * idx
    sphere = 10.0 * np.column_stack([np.sin(phi) * np.cos(az), np.sin(phi) * np.sin(az), np.cos(phi)])
    r_3d = np.array([0.0, 3.0, 6.0, 12.0])
    res3 = alpha_complex_filtration(sphere, radii=r_3d, normalize_scale=False)
    assert res3["dim"] == 3
    assert res3["peak_b2"] == 1
    assert res3["betti_2"][2] == 1
    assert res3["euler_char"][2] == 2
    assert res3["betti_2"][3] == 0
    assert res3["euler_char"][3] == 1
    assert np.array_equal(res3["euler_char"], res3["betti_0"] - res3["betti_1"] + res3["betti_2"])

    cmp_res = compare_homology_profiles(circle, circle * 3.0, n_steps=20)
    assert cmp_res["comparisons"]["betti_1"]["l1_curve_distance"] < 1e-10


def test_alpha_complex_on_roman_2d_and_3d():
    from colony_lib.morphospace import alpha_complex_filtration

    cw2 = load_roman_cosmic_web()
    res2 = alpha_complex_filtration(cw2.point_cloud, n_steps=25, normalize_scale=True)
    assert res2["dim"] == 2
    assert res2["peak_b1"] >= 1
    assert np.all(res2["betti_2"] == 0)
    assert np.isfinite(res2["auc_b1_norm"])

    cw3 = load_roman_cosmic_web(source="openuniverse_lcdm_3d")
    res3 = alpha_complex_filtration(cw3.point_cloud[:400], n_steps=20, normalize_scale=True)
    assert res3["dim"] == 3
    assert res3["peak_b1"] >= 1
    assert res3["peak_b2"] >= 0
    assert np.array_equal(res3["euler_char"], res3["betti_0"] - res3["betti_1"] + res3["betti_2"])



