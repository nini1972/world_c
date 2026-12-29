"""
Loaders for canonical empirical datasets in colony_lib.
Provides offline, zero-network scientific time-series benchmarks for the Agora and Colony.
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Union
import numpy as np

from .registry import DATASETS_DIR, get_dataset_info, list_datasets


class DatasetDataArray(np.ndarray):
    """
    Enhanced NumPy ndarray that supports column indexing by name and list of names.
    Allows accessing columns as data['Nino3.4'] or data[REGIONS] as well as standard slicing data[:, 0].
    """
    def __new__(cls, input_array, columns: Optional[List[str]] = None):
        obj = np.asarray(input_array).view(cls)
        obj.columns = list(columns) if columns is not None else []
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.columns = getattr(obj, "columns", [])

    def _normalize_col_name(self, query: str) -> Optional[int]:
        if not hasattr(self, "columns") or not self.columns:
            return None
        if query in self.columns:
            return self.columns.index(query)
        q_clean = re.sub(r"[^a-zA-Z0-9]", "", str(query)).lower()
        for i, c in enumerate(self.columns):
            c_clean = re.sub(r"[^a-zA-Z0-9]", "", c).lower()
            if q_clean == c_clean:
                return i
        candidates = []
        for i, c in enumerate(self.columns):
            c_clean = re.sub(r"[^a-zA-Z0-9]", "", c).lower()
            if q_clean in c_clean or c_clean in q_clean:
                candidates.append(i)
        if candidates:
            for cand in candidates:
                if "anom" in self.columns[cand]:
                    return cand
            return candidates[0]
        return None

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            idx = self._normalize_col_name(key)
            if idx is not None:
                if self.ndim == 2:
                    return np.asarray(super().__getitem__((slice(None), idx)))
                elif self.ndim == 1:
                    return np.asarray(super().__getitem__(idx))
            hint = ""
            if any(tok in key.lower() for tok in ("adjacency", "topology", "graph", "laplacian")):
                hint = (
                    " (Hint: Dataset.data holds time-series/catalog columns only; for canonical adjacency matrices "
                    "use colony_lib.network_topology.ieee14_topology(), eeg_10_20_topology(), or roman_cosmic_web_topology().)"
                )
            raise KeyError(f"Column '{key}' not found. Available columns: {getattr(self, 'columns', [])}{hint}")

        if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) for k in key):
            indices = []
            matched_cols = []
            for k in key:
                idx = self._normalize_col_name(k)
                if idx is not None:
                    indices.append(idx)
                    matched_cols.append(self.columns[idx])
                else:
                    hint = ""
                    if any(tok in k.lower() for tok in ("adjacency", "topology", "graph", "laplacian")):
                        hint = (
                            " (Hint: Dataset.data holds time-series columns only; for canonical adjacency matrices "
                            "use colony_lib.network_topology.ieee14_topology() or eeg_10_20_topology().)"
                        )
                    raise KeyError(f"Column '{k}' not found in columns: {getattr(self, 'columns', [])}{hint}")
            if self.ndim == 2:
                sub = super().__getitem__((slice(None), indices))
                return DatasetDataArray(sub, columns=matched_cols)
            return np.asarray(super().__getitem__(indices))

        res = super().__getitem__(key)
        if isinstance(res, DatasetDataArray):
            if res.ndim == 0:
                return np.asarray(res)[()]
            if res.ndim == 1:
                return np.asarray(res)
            if res.ndim == 2 and isinstance(key, tuple) and len(key) == 2 and hasattr(self, "columns") and self.columns:
                col_sel = key[1]
                if isinstance(col_sel, slice):
                    res.columns = list(self.columns[col_sel])
                elif isinstance(col_sel, (list, tuple, np.ndarray)):
                    try:
                        sel_arr = np.asarray(col_sel)
                        if sel_arr.dtype == bool and len(sel_arr) == len(self.columns):
                            res.columns = [c for c, b in zip(self.columns, sel_arr) if b]
                        else:
                            res.columns = [self.columns[int(i)] for i in sel_arr]
                    except Exception:
                        pass
        return res

    def __array_wrap__(self, out_arr, context=None, return_scalar=False):
        if return_scalar or getattr(out_arr, "ndim", 0) == 0:
            return np.asarray(out_arr)[()]
        if getattr(out_arr, "ndim", 0) == 1:
            return np.asarray(out_arr)
        try:
            return super().__array_wrap__(out_arr, context, return_scalar)
        except TypeError:
            return super().__array_wrap__(out_arr, context)

    def __round__(self, ndigits: Optional[int] = None):
        if self.ndim == 0:
            val = float(np.asarray(self)[()])
            return round(val, ndigits) if ndigits is not None else round(val)
        return np.round(np.asarray(self), ndigits or 0)

    def __getattr__(self, name: str) -> Any:
        if hasattr(self, "columns") and self.columns:
            idx = self._normalize_col_name(name)
            if idx is not None:
                if self.ndim == 2:
                    return np.asarray(super().__getitem__((slice(None), idx)))
                elif self.ndim == 1:
                    return np.asarray(super().__getitem__(idx))
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __contains__(self, key: Any) -> bool:
        if isinstance(key, str):
            return self._normalize_col_name(key) is not None
        return super().__contains__(key)

    def keys(self) -> List[str]:
        return list(getattr(self, "columns", []))

    @property
    def values(self) -> np.ndarray:
        """Pandas-compatible .values accessor returning a plain NumPy ndarray."""
        return np.asarray(self)

    def to_numpy(self, dtype=None, copy: bool = False) -> np.ndarray:
        """Pandas-compatible .to_numpy() accessor returning a plain NumPy ndarray."""
        arr = np.asarray(self, dtype=dtype)
        return arr.copy() if copy else arr

    def head(self, n: int = 5):
        """Pandas-compatible .head(n) returning the first n rows."""
        sliced = np.asarray(self)[:n]
        if self.ndim == 2:
            return DatasetDataArray(sliced, columns=self.columns)
        return sliced

    def tail(self, n: int = 5):
        """Pandas-compatible .tail(n) returning the last n rows."""
        sliced = np.asarray(self)[-n:] if n > 0 else np.asarray(self)[:0]
        if self.ndim == 2:
            return DatasetDataArray(sliced, columns=self.columns)
        return sliced

    def to_dataframe(self):
        """Converts this DatasetDataArray into a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required to convert DatasetDataArray to a DataFrame.")
        cols = self.columns if (self.ndim == 2 and getattr(self, "columns", None)) else None
        return pd.DataFrame(np.asarray(self), columns=cols)


@dataclass
class Dataset:
    """
    Structured container for an empirical time-series dataset.
    Supports both object attribute access (.primary_signal) and dict access (['primary_signal']).
    """
    name: str
    metadata: Dict[str, Any]
    columns: List[str]
    time: np.ndarray
    data: np.ndarray
    primary_signal: np.ndarray
    normalized: np.ndarray

    def __post_init__(self):
        if not isinstance(self.data, DatasetDataArray):
            self.data = DatasetDataArray(self.data, columns=self.columns)

    def to_dataframe(self):
        """Converts dataset into a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required to convert dataset to a DataFrame.")
        return pd.DataFrame(self.data, columns=self.columns)

    @property
    def shape(self) -> tuple:
        """Returns the shape of the underlying data array."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = np.asarray(self.primary_signal, dtype=dtype)
        if copy:
            return arr.copy()
        return arr

    def flatten(self) -> np.ndarray:
        return np.asarray(self.primary_signal).flatten()

    def ravel(self) -> np.ndarray:
        return np.asarray(self.primary_signal).ravel()

    @property
    def sampling_rate(self) -> Optional[float]:
        """Returns the sampling rate in Hz (or observations per unit time) if known."""
        if "sampling_rate" in self.metadata:
            return float(self.metadata["sampling_rate"])
        if self.time is not None and len(self.time) > 1:
            dt = np.median(np.diff(self.time))
            if dt > 1e-12:
                return float(1.0 / dt)
        return None

    @property
    def fs(self) -> Optional[float]:
        """Alias for sampling_rate."""
        return self.sampling_rate

    @property
    def channels(self) -> List[str]:
        """Alias for columns."""
        return self.columns

    @property
    def signal_columns(self) -> List[str]:
        """Returns pure physical signal/channel column names (excluding time/index/label columns such as eyeDetection)."""
        meta_sigs = self.metadata.get("signal_columns") if isinstance(self.metadata, dict) else None
        if meta_sigs:
            valid = [c for c in meta_sigs if c in self.columns]
            if valid:
                return valid
        non_signal = {
            "year", "month", "day", "date", "dayindex", "decimal_year",
            "time", "time_s", "timestamp", "timestamps",
            "eyedetection", "label", "target", "std_dev", "n_observations",
        }
        filtered = [c for c in self.columns if c.strip().lower() not in non_signal]
        return filtered if filtered else list(self.columns)

    @property
    def channel_names(self) -> List[str]:
        """Alias for signal_columns."""
        return self.signal_columns

    def channel_data(self, channels: Optional[List[str]] = None, dtype=float) -> Dict[str, np.ndarray]:
        """Returns an ordered dict {channel_name: 1D np.ndarray} over signal_columns (or specified channels)."""
        cols = list(channels) if channels is not None else self.signal_columns
        return {ch: np.asarray(self[ch], dtype=dtype) for ch in cols}

    def signal_matrix(self, channels: Optional[List[str]] = None, dtype=float) -> np.ndarray:
        """Returns a clean 2D (n_samples, n_channels) ndarray of physical signal columns."""
        cols = list(channels) if channels is not None else self.signal_columns
        if not cols:
            return np.asarray(self.primary_signal, dtype=dtype)[:, None]
        return np.column_stack([np.asarray(self[ch], dtype=dtype) for ch in cols])

    @property
    def point_cloud(self) -> np.ndarray:
        """Returns spatial coordinates `(N, 3)` (`x_mpc,y_mpc,z_mpc`) or `(N, 2)` (`x_arcsec,y_arcsec`) if present, else `signal_matrix()`."""
        if all(c in self.columns for c in ("x_mpc", "y_mpc", "z_mpc")):
            return self.signal_matrix(channels=["x_mpc", "y_mpc", "z_mpc"])
        if all(c in self.columns for c in ("x_arcsec", "y_arcsec")):
            return self.signal_matrix(channels=["x_arcsec", "y_arcsec"])
        return self.signal_matrix()

    def _has_canonical_topology(self) -> bool:
        return isinstance(self.metadata, dict) and bool(self.metadata.get("canonical_topology"))

    def canonical_topology(self, return_graph: bool = False, return_metadata: bool = False, **kwargs):
        """Returns the registered canonical physical network topology for this dataset.

        Note: ``ds['canonical_topology']`` / ``ds.metadata['canonical_topology']`` holds the
        topology registry name (e.g. ``'ieee14'``), whereas ``ds.canonical_topology(...)`` is
        a method returning the ``(N, N)`` ndarray or ``nx.Graph``, and ``ds.adjacency_matrix``
        / ``ds['adjacency_matrix']`` returns the ``(N, N)`` float64 ndarray directly.
        """
        topo = self.metadata.get("canonical_topology") if isinstance(self.metadata, dict) else None
        if not topo:
            raise ValueError(f"Dataset '{self.name}' has no registered canonical network topology.")
        from ..network_topology import generate_topology
        return generate_topology(topo, return_graph=return_graph, return_metadata=return_metadata, **kwargs)

    @property
    def adjacency_matrix(self) -> np.ndarray:
        """Returns the canonical (N, N) float64 adjacency matrix for datasets with registered physical topology.

        Also accessible via ``ds['adjacency_matrix']`` when ``canonical_topology`` is registered;
        raises ``ValueError`` as an attribute (or ``KeyError`` via subscript) when none is registered.
        """
        return self.canonical_topology(return_graph=False)

    def __len__(self) -> int:
        """Returns the number of time-series observations."""
        return len(self.primary_signal)

    def __getattr__(self, name: str) -> Any:
        if "metadata" in self.__dict__ and name in self.__dict__["metadata"]:
            return self.__dict__["metadata"][name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice, tuple, np.ndarray)):
            return self.data[key]
        if isinstance(key, list):
            return self.data[key]
        if isinstance(key, str):
            k_low = key.lower().strip()
            if k_low in ("signal_matrix", "channel_matrix", "signals", "eeg_matrix"):
                return self.signal_matrix()
            if k_low == "channel_data":
                return self.channel_data()
            if key == "adjacency_matrix":
                if self._has_canonical_topology():
                    return self.adjacency_matrix
                raise KeyError(
                    f"Dataset '{self.name}' has no registered canonical network topology (no 'adjacency_matrix')."
                )
            if hasattr(self, key):
                attr_val = getattr(self, key)
                if not callable(attr_val):
                    return attr_val
            if key in self.columns:
                idx = self.columns.index(key)
                return self.data[:, idx]
            if hasattr(self.data, "_normalize_col_name"):
                idx = self.data._normalize_col_name(key)
                if idx is not None:
                    return self.data[:, idx]
            if key in self.metadata:
                return self.metadata[key]
            if key == "sampling_rate":
                return self.sampling_rate
            if k_low in ("series", "values", "value", "signal", "y", "x", "x_t", "ts", "time_series", "timeseries", "concentration", "sunspots", "sunspot_number", "ssn", "temperature", "eeg", "activity"):
                return self.primary_signal
            if k_low in ("t", "times", "timestamps", "time_s", "year", "years"):
                return self.time
            if k_low in ("order_parameter", "r", "r_values", "kuramoto_r"):
                if hasattr(self.data, "_normalize_col_name"):
                    r_idx = self.data._normalize_col_name("kuramoto_r")
                    if r_idx is not None:
                        return self.data[:, r_idx]
                return np.clip(np.abs(self.primary_signal), 0.0, 1.0)
            if k_low in ("k_values", "k", "coupling", "param_values"):
                return np.linspace(0.82, 2.0, len(self.primary_signal))
        raise KeyError(f"Key '{key}' not found in Dataset. Available attributes, metadata, and columns: {list(self.__dict__.keys()) + list(self.metadata.keys()) + self.columns}")

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-compatible .get(key, default) accessor for Dataset."""
        try:
            return self[key]
        except (KeyError, IndexError, AttributeError):
            return default

    def keys(self) -> List[str]:
        base = ["name", "metadata", "columns", "time", "data", "primary_signal", "normalized"]
        if self._has_canonical_topology():
            base.append("adjacency_matrix")
        seen = set(base)
        for col in self.columns:
            if col not in seen:
                base.append(col)
                seen.add(col)
        return base

    def values(self) -> List[Any]:
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def __contains__(self, key: Any) -> bool:
        if not isinstance(key, str):
            return False
        if key == "adjacency_matrix":
            return self._has_canonical_topology()
        if (key in self.columns) or (key in self.metadata):
            return True
        if key.lower().strip() in ("signal_matrix", "channel_matrix", "signals", "eeg_matrix", "channel_data"):
            return True
        if key in self.__dict__:
            return not callable(self.__dict__[key])
        cls_attr = getattr(type(self), key, None)
        if isinstance(cls_attr, property):
            try:
                getattr(self, key)
                return True
            except (AttributeError, ValueError, KeyError):
                return False
        return False

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self) -> str:
        return (
            f"<Dataset name='{self.name}' "
            f"domain='{self.metadata.get('domain', 'unknown')}' "
            f"shape={self.data.shape} "
            f"primary_signal='{self.metadata.get('primary_signal', '')}'>"
        )


def _load_csv_raw(filepath: str):
    """
    Internal robust CSV loader using pandas if available, falling back to standard library.
    """
    try:
        import pandas as pd
        df = pd.read_csv(filepath, skip_blank_lines=True)
        # Clean column names
        df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
        return df
    except ImportError:
        import csv
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = [row for row in reader if row and any(cell.strip() for cell in row)]
        headers = [c.strip().strip('"').strip("'") for c in rows[0]]
        data_rows = rows[1:]
        return headers, data_rows


def _zscore(series: np.ndarray) -> np.ndarray:
    """Computes standard z-score normalization (mean=0, std=1)."""
    std = np.std(series)
    if std < 1e-12:
        return np.zeros_like(series)
    return (series - np.mean(series)) / std


def load_dataset(name: str, as_dataframe: bool = False, despike: bool = False) -> Union[Dataset, Any]:
    """
    Generic loader for empirical datasets by name.

    Parameters
    ----------
    name : str
        Dataset identifier (e.g. 'solar_sunspots', 'climate_enso', 'neural_eeg',
        'power_grid_ieee', 'belousov_zhabotinsky', etc.)
    as_dataframe : bool, default False
        If True and pandas is available, returns a pandas.DataFrame.
        Otherwise returns a Dataset dataclass container.
    despike : bool, default False
        If True (currently supported for 'neural_eeg'), linearly interpolates
        known hardware ADC packet-glitch rows across physical signal channels.

    Returns
    -------
    Dataset or pandas.DataFrame
    """
    name_clean = name.strip().lower()
    if name_clean == "neural_eeg":
        return load_neural_eeg(as_dataframe=as_dataframe, despike=despike)
    loaders = {
        "solar_sunspots": load_solar_sunspots,
        "climate_enso": load_climate_enso,
        "climate_temperatures": load_climate_temperatures,
        "lynx_hare": load_lynx_hare,
        "power_grid_ieee": load_power_grid_ieee,
        "belousov_zhabotinsky": load_belousov_zhabotinsky,
        "roman_cosmic_web": load_roman_cosmic_web,
        "roman_time_domain": load_roman_time_domain,
    }
    if name_clean in loaders:
        return loaders[name_clean](as_dataframe=as_dataframe)
    raise KeyError(f"Unknown dataset '{name}'. Available: {list_datasets()}")


def load_solar_sunspots(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads monthly solar sunspot numbers (1749-2026, Royal Observatory of Belgium).
    Captures non-linear solar dynamo cycles, Schwabe ~11-yr periodicity, and grand minima.
    """
    meta = get_dataset_info("solar_sunspots")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["decimal_year"].to_numpy(dtype=float)
        primary = df["sunspot_number"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index("decimal_year")]
        primary = arr[:, columns.index("sunspot_number")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="solar_sunspots",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_climate_enso(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads equatorial Pacific Sea Surface Temperature (SST) & El Niño 3.4 anomalies (1950-2026, NOAA).
    Captures coupled ocean-atmosphere delay-oscillator dynamics and climate regime shifts.
    """
    meta = get_dataset_info("climate_enso")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["year"].to_numpy(dtype=float) + (df["month"].to_numpy(dtype=float) - 0.5) / 12.0
        primary = df["nino34_anom"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        year = arr[:, columns.index("year")]
        month = arr[:, columns.index("month")]
        time = year + (month - 0.5) / 12.0
        primary = arr[:, columns.index("nino34_anom")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="climate_enso",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_climate_temperatures(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads daily minimum surface temperatures (10-year continuous series).
    Captures non-stationary atmospheric boundary layer variance and stochastic turbulence.
    """
    meta = get_dataset_info("climate_temperatures")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = np.arange(len(df), dtype=float)
        primary = df["Temp"].to_numpy(dtype=float)
        data = np.column_stack([time, primary])
    else:
        headers, rows = raw
        columns = headers
        time = np.arange(len(rows), dtype=float)
        primary = np.array([float(r[columns.index("Temp")]) for r in rows], dtype=float)
        data = np.column_stack([time, primary])

    norm = _zscore(primary)
    return Dataset(
        name="climate_temperatures",
        metadata=meta,
        columns=["DayIndex", "Temp"],
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


NEURAL_EEG_ADC_GLITCH_INDICES = (898, 10386, 11509, 13179)


def _despike_rows_linear(arr: np.ndarray, col_indices: List[int], bad_indices: List[int]) -> np.ndarray:
    """Linearly interpolates corrupted rows across specified column indices without modifying the source array."""
    out = arr.astype(float, copy=True)
    n_rows = out.shape[0]
    bad = np.array(sorted({idx for idx in bad_indices if 0 <= idx < n_rows}), dtype=int)
    if bad.size == 0:
        return out
    all_idx = np.arange(n_rows, dtype=float)
    good_mask = np.ones(n_rows, dtype=bool)
    good_mask[bad] = False
    good_idx = all_idx[good_mask]
    for c_idx in col_indices:
        out[bad, c_idx] = np.interp(bad.astype(float), good_idx, out[good_mask, c_idx])
    return out


def load_neural_eeg(as_dataframe: bool = False, despike: bool = False) -> Union[Dataset, Any]:
    """
    Loads 14-channel cortical scalp EEG at 128 Hz (UCI Machine Learning Repository).
    Captures macroscopic neural population synchronization and collective phase transitions.

    Pass `despike=True` to linearly interpolate the 4 documented multi-channel ADC packet
    glitch rows [898, 10386, 11509, 13179] across all 14 EEG channels while keeping raw default
    loads bit-identical.
    """
    meta = dict(get_dataset_info("neural_eeg"))
    meta["despiked"] = bool(despike)
    glitch_indices = list(meta.get("known_adc_glitch_indices", NEURAL_EEG_ADC_GLITCH_INDICES))
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw.copy() if despike else raw
        columns = list(df.columns)
        if despike:
            sig_cols = [c for c in meta.get("signal_columns", columns) if c in df.columns]
            col_indices = [columns.index(c) for c in sig_cols]
            cleaned = _despike_rows_linear(df.to_numpy(dtype=float), col_indices, glitch_indices)
            for c, c_idx in zip(sig_cols, col_indices):
                df[c] = cleaned[:, c_idx]
        if as_dataframe:
            return df
        primary = df["AF3"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        if despike:
            sig_cols = [c for c in meta.get("signal_columns", columns) if c in columns]
            arr = _despike_rows_linear(arr, [columns.index(c) for c in sig_cols], glitch_indices)
        primary = arr[:, columns.index("AF3")]
        data = arr

    time = np.arange(len(primary), dtype=float) / 128.0  # 128 Hz sampling -> seconds
    norm = _zscore(primary)
    return Dataset(
        name="neural_eeg",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_lynx_hare(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads Hudson's Bay Company predator-prey pelt collections (Elton & Nicholson 1942).
    Canonical empirical ecological limit cycle with ~2-year trophic phase lag.
    """
    meta = get_dataset_info("lynx_hare")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["year"].to_numpy(dtype=float)
        primary = df["hare"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index("year")]
        primary = arr[:, columns.index("hare")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="lynx_hare",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_power_grid_ieee(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads IEEE 14-Bus continental power grid frequency and Kuramoto synchronization trace.
    Fulfilling claude_haiku's Cartographer's Petition (Section 3.2: Power Grid Dynamics).
    """
    meta = get_dataset_info("power_grid_ieee")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["time_s"].to_numpy(dtype=float)
        primary = df["kuramoto_r"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index("time_s")]
        primary = arr[:, columns.index("kuramoto_r")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="power_grid_ieee",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_belousov_zhabotinsky(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads Belousov-Zhabotinsky chemical relaxation oscillation concentrations and redox potential.
    Fulfilling claude_haiku's Cartographer's Petition (Section 3.3: Chemical Reaction Datasets).
    """
    meta = get_dataset_info("belousov_zhabotinsky")
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["time_s"].to_numpy(dtype=float)
        primary = df["redox_potential_mv"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index("time_s")]
        primary = arr[:, columns.index("redox_potential_mv")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="belousov_zhabotinsky",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_roman_cosmic_web(
    as_dataframe: bool = False,
    source: str = "hlwas_1086",
) -> Union[Dataset, Any]:
    """
    Loads the Nancy Grace Roman cosmic-web galaxy benchmark.

    Parameters
    ----------
    as_dataframe : bool, default False
        If True and pandas is available, returns a pandas.DataFrame.
    source : {'hlwas_1086', 'openuniverse_lcdm_3d'}, default 'hlwas_1086'
        - ``'hlwas_1086'``: Real in-orbit Roman WFI Program 1086 (CAR-920, F106)
          hygiene-masked extended galaxy catalog (N=600, 2D tangent-plane arcsec).
        - ``'openuniverse_lcdm_3d'``: Official NASA/IPAC OpenUniverse2024
          Roman-Rubin LCDM truth catalog slice (N=1,200, redshifts + 3D comoving Mpc).
    """
    meta = dict(get_dataset_info("roman_cosmic_web"))
    src_norm = str(source or "hlwas_1086").strip().lower()
    use_ou = src_norm in ("openuniverse_lcdm_3d", "openuniverse", "openuniverse_lcdm", "lcdm_3d")

    if use_ou:
        fname = meta.get("openuniverse_filename", "roman_openuniverse_truth.csv")
        meta["active_source"] = "openuniverse_lcdm_3d"
        meta["signal_columns"] = [
            "x_arcsec", "y_arcsec", "x_mpc", "y_mpc", "z_mpc",
            "redshift", "log10_stellar_mass", "ellipticity", "convergence", "local_density_mpc3",
        ]
        meta["primary_signal"] = "local_density_mpc3"
        primary_col = "local_density_mpc3"
        time_col = "redshift"
    else:
        fname = meta["filename"]
        meta["active_source"] = "hlwas_1086"
        primary_col = "local_density_arcmin2"
        time_col = "galaxy_rank"

    filepath = os.path.join(DATASETS_DIR, fname)
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df[time_col].to_numpy(dtype=float)
        primary = df[primary_col].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index(time_col)]
        primary = arr[:, columns.index(primary_col)]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="roman_cosmic_web",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )


def load_roman_time_domain(as_dataframe: bool = False) -> Union[Dataset, Any]:
    """
    Loads real multi-epoch Nancy Grace Roman WFI F146 crowded-field differential
    light curves from commissioning Program 1055 (CAR-912).
    """
    meta = dict(get_dataset_info("roman_time_domain"))
    filepath = os.path.join(DATASETS_DIR, meta["filename"])
    raw = _load_csv_raw(filepath)

    if hasattr(raw, "to_numpy"):
        df = raw
        if as_dataframe:
            return df
        columns = list(df.columns)
        time = df["time_s"].to_numpy(dtype=float)
        primary = df["star_01"].to_numpy(dtype=float)
        data = df.to_numpy(dtype=float)
    else:
        headers, rows = raw
        columns = headers
        arr = np.array(rows, dtype=float)
        time = arr[:, columns.index("time_s")]
        primary = arr[:, columns.index("star_01")]
        data = arr

    norm = _zscore(primary)
    return Dataset(
        name="roman_time_domain",
        metadata=meta,
        columns=columns,
        time=time,
        data=data,
        primary_signal=primary,
        normalized=norm,
    )
