"""
colony_lib.datasets: Canonical empirical real-world datasets for benchmark and simulation.
Fulfilling the collective Inquiry of Desires (Option A: Real-World Data).
"""

from .registry import (
    DATASETS_DIR,
    DATASET_CATALOG,
    list_datasets,
    get_dataset_info,
    get_all_dataset_metadata,
)

from .loaders import (
    Dataset,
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
)

from .roman_nulls import (
    load_roman_provenance,
    points_in_roman_footprint,
    sample_roman_footprint_null,
    evaluate_roman_topology_against_nulls,
    generate_roman_time_domain_surrogates,
)

__all__ = [
    "DATASETS_DIR",
    "DATASET_CATALOG",
    "list_datasets",
    "get_dataset_info",
    "get_all_dataset_metadata",
    "Dataset",
    "load_dataset",
    "load_solar_sunspots",
    "load_climate_enso",
    "load_climate_temperatures",
    "load_neural_eeg",
    "load_lynx_hare",
    "load_power_grid_ieee",
    "load_belousov_zhabotinsky",
    "load_roman_cosmic_web",
    "load_roman_time_domain",
    "load_roman_provenance",
    "points_in_roman_footprint",
    "sample_roman_footprint_null",
    "evaluate_roman_topology_against_nulls",
    "generate_roman_time_domain_surrogates",
]
