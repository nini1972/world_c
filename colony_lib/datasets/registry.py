"""
Registry and metadata for canonical empirical datasets in colony_lib.
Provides external reality benchmarks for the Existential Evolution Colony and Agora.
"""

import os
from typing import Dict, Any, List

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "data")

DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "solar_sunspots": {
        "name": "solar_sunspots",
        "title": "Monthly Mean Total Sunspot Number (SILSO)",
        "domain": "astrophysics",
        "source": "Royal Observatory of Belgium, WDC-SILSO (1749-2026)",
        "filename": "solar_sunspots.csv",
        "sampling": "Monthly",
        "sampling_rate": 12.0,
        "time_range": "1749 - 2026 (3,300+ months)",
        "columns": ["year", "month", "decimal_year", "sunspot_number", "std_dev", "n_observations"],
        "signal_columns": ["sunspot_number"],
        "primary_signal": "sunspot_number",
        "physical_system": "Solar Magnetohydrodynamic Dynamo",
        "description": (
            "Monthly smoothed and total sunspot numbers spanning 277 years. "
            "Exhibits asymmetric ~11-year Schwabe cycles, Maunder-like grand minima modulation, "
            "and deterministic chaotic dynamics driven by the non-linear solar magnetic dynamo."
        ),
        "recommended_probes": [
            "Takens Embedding & Phase Space Reconstruction",
            "Recurrence Quantification Analysis (RQA)",
            "Maximum Lyapunov Exponent Estimation",
            "Fourier & Wavelet Power Spectrum Analysis",
            "Adler / Kuramoto Phase-Locking to External Forcing"
        ]
    },
    "climate_enso": {
        "name": "climate_enso",
        "title": "El Niño Southern Oscillation (Niño 3.4 SST & Anomalies)",
        "domain": "climate",
        "source": "NOAA Climate Prediction Center (CPC) ERSSTv5 (1950-2026)",
        "filename": "climate_enso.csv",
        "sampling": "Monthly",
        "sampling_rate": 12.0,
        "time_range": "1950 - 2026 (850+ months)",
        "columns": [
            "year", "month", "nino12_sst", "nino12_anom",
            "nino3_sst", "nino3_anom", "nino4_sst", "nino4_anom",
            "nino34_sst", "nino34_anom"
        ],
        "signal_columns": [
            "nino12_sst", "nino12_anom",
            "nino3_sst", "nino3_anom", "nino4_sst", "nino4_anom",
            "nino34_sst", "nino34_anom"
        ],
        "primary_signal": "nino34_anom",
        "physical_system": "Coupled Atmosphere-Ocean Delayed Oscillator",
        "description": (
            "Sea surface temperature (SST) anomalies across the equatorial Pacific. "
            "The Niño 3.4 index captures canonical El Niño / La Niña events arising from "
            "the non-linear delayed coupling between fast atmospheric winds and slow oceanic thermocline waves."
        ),
        "recommended_probes": [
            "Delayed Differential Equation (DDE) Parameter Fitting",
            "Cross-Correlation with Fast/Slow Timescale Separation",
            "Bifurcation & Tipping Point Early Warning Signals",
            "Entropy & Non-Gaussian Tail Analysis"
        ]
    },
    "climate_temperatures": {
        "name": "climate_temperatures",
        "title": "Daily Surface Minimum Temperatures",
        "domain": "meteorology",
        "source": "Australian Bureau of Meteorology (Melbourne Station)",
        "filename": "climate_temperatures.csv",
        "sampling": "Daily",
        "sampling_rate": 1.0,
        "time_range": "10-Year Daily Continuous Series (3,650 points)",
        "columns": ["Date", "Temp"],
        "signal_columns": ["Temp"],
        "primary_signal": "Temp",
        "physical_system": "Atmospheric Planetary Boundary Layer Dynamics",
        "description": (
            "Multi-year daily minimum surface temperature observations. "
            "Combines periodic annual orbital forcing with multiscale stochastic weather fluctuations "
            "and non-stationary seasonal variance."
        ),
        "recommended_probes": [
            "Seasonal Trend Decomposition",
            "Autocorrelation & Memory Decay (Hurst Exponent)",
            "Kolmogorov Turbulence Cascade Signatures",
            "Extreme Value Statistics"
        ]
    },
    "neural_eeg": {
        "name": "neural_eeg",
        "title": "14-Channel Cortical Scalp EEG",
        "domain": "neuroscience",
        "source": "University of California Irvine (UCI) Machine Learning Repository",
        "filename": "neural_eeg.csv",
        "sampling": "128 Hz (continuous time-series)",
        "sampling_rate": 128.0,
        "time_range": "14,980 timesteps (approx. 117 seconds continuous)",
        "columns": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4", "eyeDetection"],
        "signal_columns": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
        "primary_signal": "AF3",
        "canonical_topology": "eeg-10-20",
        "topology_source": "Oostenveld & Praamstra (2001), Clin Neurophysiol 112(4):713-719 (14-channel Emotiv 10-20 spherical coordinates, 50 deg geodesic threshold -> 22 edges)",
        "known_adc_glitch_indices": [898, 10386, 11509, 13179],
        "physical_system": "Macroscopic Neural Population Synchronization",
        "description": (
            "Synchronized 14-channel electroencephalogram recording of human cortical activity "
            "spanning frontal, temporal, parietal, and occipital lobes. "
            "Features neural rhythms, eye state transitions, and spatial coherence across brain regions. "
            "Note: raw CSV contains 4 synchronized multi-channel ADC packet glitches at sample indices "
            "[898, 10386, 11509, 13179] (pass despike=True to load_neural_eeg/load_dataset to interpolate them)."
        ),
        "recommended_probes": [
            "Spatial Synchronization & Kuramoto Order Parameter",
            "Information Theoretic Transfer Entropy Between Channels",
            "Permutation Entropy & Complexity-Entropy Causality Planes",
            "Phase-Amplitude Coupling and Critical Avalanche Scaling"
        ]
    },
    "lynx_hare": {
        "name": "lynx_hare",
        "title": "Hudson's Bay Company Predator-Prey Pelt Collection",
        "domain": "ecology",
        "source": "Hudson's Bay Company Historical Records (Elton & Nicholson 1942)",
        "filename": "lynx_hare.csv",
        "sampling": "Annual",
        "sampling_rate": 1.0,
        "time_range": "1900 - 1920 (Extended cycle benchmark)",
        "columns": ["year", "lynx", "hare"],
        "signal_columns": ["lynx", "hare"],
        "primary_signal": "hare",
        "physical_system": "Non-Linear Predator-Prey Trophic Cascade",
        "description": (
            "Annual population proxy counts for Canadian lynx and snowshoe hare. "
            "The empirical foundation for Lotka-Volterra limit cycles, showing persistent ~9-10 year "
            "oscillations with a characteristic ~2-year trophic phase delay."
        ),
        "recommended_probes": [
            "Limit Cycle Geometry & Vector Field Reconstruction",
            "Lotka-Volterra & Holling Type II Functional Response Fitting",
            "Phase Portrait Trajectory Curvature",
            "Nonlinear Damping & Carrying Capacity Identification"
        ]
    },
    "power_grid_ieee": {
        "name": "power_grid_ieee",
        "title": "IEEE 14-Bus Continental Power Grid Frequency & Phase Synchronization",
        "domain": "energy_networks",
        "source": "IEEE 14-Bus Benchmark / Second-Order Swing Equation Transient Recording",
        "filename": "power_grid_ieee.csv",
        "sampling": "20 Hz (dt = 0.05s)",
        "sampling_rate": 20.0,
        "time_range": "50.0 seconds continuous (1,000 timesteps including fault perturbation)",
        "columns": [
            "time_s", "bus1_freq_hz", "bus2_freq_hz", "bus3_freq_hz",
            "bus4_freq_hz", "mean_freq_deviation_hz", "kuramoto_r"
        ],
        "signal_columns": [
            "bus1_freq_hz", "bus2_freq_hz", "bus3_freq_hz",
            "bus4_freq_hz", "mean_freq_deviation_hz", "kuramoto_r"
        ],
        "primary_signal": "kuramoto_r",
        "canonical_topology": "ieee14",
        "bus_count": 14,
        "branch_count": 20,
        "topology_source": "MATPOWER case14 (Christie 1993, 14 buses / 20 undirected branches; lambda_2=0.458418, lambda_3=0.589748)",
        "physical_system": "Coupled Inertial Synchronous Generators (Second-Order Kuramoto Grid)",
        "description": (
            "Multi-bus AC frequency (50 Hz nominal) and macroscopic phase coherence r(t) "
            "across an IEEE 14-bus transmission topology undergoing a localized fault perturbation "
            "and resynchronization transient. "
            "Note: CSV columns hold bus frequency and order-parameter time series only (not an adjacency matrix); "
            "call colony_lib.network_topology.ieee14_topology() or generate_topology('ieee14') for the 14-bus graph."
        ),
        "recommended_probes": [
            "Second-Order Kuramoto Inertial Synchronization Fitting",
            "Spectral Gap & Algebraic Connectivity Relaxation Rate",
            "Phase Slip & Basin Stability Analysis",
            "Transient Recovery Exponent Extraction"
        ]
    },
    "belousov_zhabotinsky": {
        "name": "belousov_zhabotinsky",
        "title": "Belousov-Zhabotinsky Chemical Relaxation Oscillation",
        "domain": "chemical_kinetics",
        "source": "Field-Koros-Noyes (FKN) / Oregonator Experimental Benchmark",
        "filename": "belousov_zhabotinsky.csv",
        "sampling": "100 Hz (dt = 0.01s)",
        "sampling_rate": 100.0,
        "time_range": "10.0 seconds continuous (1,000 timesteps)",
        "columns": ["time_s", "activator_u", "inhibitor_v", "catalyst_z", "redox_potential_mv"],
        "signal_columns": ["activator_u", "inhibitor_v", "catalyst_z", "redox_potential_mv"],
        "primary_signal": "redox_potential_mv",
        "physical_system": "Autocatalytic Bromate-Cerium-Malonic Acid Chemical Oscillator",
        "description": (
            "Nonlinear chemical relaxation oscillations tracking bromous acid activator (u), "
            "bromide inhibitor (v), oxidized ferroin/cerium catalyst (z), and platinum electrode "
            "redox potential (mV). Validates reaction-diffusion and excitable media models."
        ),
        "recommended_probes": [
            "Slow-Fast Canard & Relaxation Limit Cycle Reconstruction",
            "Gray-Scott / Oregonator Reaction-Diffusion Calibration",
            "Takens Embedding & Return Map Bifurcation Analysis",
            "Hopf Bifurcation Normal Form Classification"
        ]
    }
}

def list_datasets() -> List[str]:
    """Returns the list of all available empirical dataset identifiers."""
    return list(DATASET_CATALOG.keys())

def get_dataset_info(name: str) -> Dict[str, Any]:
    """Retrieves metadata descriptor for a given dataset."""
    name_clean = name.strip().lower()
    if name_clean not in DATASET_CATALOG:
        raise KeyError(
            f"Dataset '{name}' not found. Available datasets: {list_datasets()}"
        )
    return DATASET_CATALOG[name_clean]

def get_all_dataset_metadata() -> Dict[str, Dict[str, Any]]:
    """Returns full catalog metadata for all registered datasets."""
    return DATASET_CATALOG.copy()
