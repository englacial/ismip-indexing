"""
ISMIP6 Helper Package

A utility package for working with ISMIP6 (Ice Sheet Model Intercomparison Project for CMIP6) data.

This package provides:
- Grid utilities for correcting ISMIP6 grid coordinates
- File indexing and caching for ISMIP6 datasets
- Time encoding fixes for CF-compliance

Main modules:
- grid_utils: Functions for handling ISMIP6 grid coordinates and projections
- index: Functions for indexing and caching ISMIP6 file metadata
- time_utils: Functions for fixing time encoding issues in ISMIP6 files
- dataset_attrs: Combining the global attributes of a group's source files
"""

# Source data location (public, anonymous read)
SOURCE_DATA_URL = "s3://us-west-2.opendata.source.coop/englacial/ismip6"

from .grid_utils import (
    correct_grid_coordinates,
    ensure_grid_mapping,
    gets_grid_mapping,
    region_of_crs,
    detect_grid_resolution,
    create_coordinates,
    verify_latlon_consistency,
    GRID_BOUNDS,
    STANDARD_RESOLUTIONS,
)

from .index import (
    get_file_index,
    parse_ismip6_path,
    build_file_index,
)

from .time_utils import (
    fix_time_encoding,
    normalize_time_encoding,
    open_ismip6_dataset,
    STANDARD_TIME_UNITS,
    STANDARD_TIME_CALENDAR,
)

from .rechunk_virtual import (
    rechunk_contiguous_time_axis,
)

from .merge_virtual import (
    bin_time_to_year,
    merge_virtual_datasets,
)

from .variable_classification import (
    get_state_variables,
    get_flux_variables,
    get_temporal_type,
)

from .ignore_value import (
    detect_ignore_value,
    compute_valid_range,
    annotate_store_group,
)

from .dataset_attrs import (
    combine_source_attrs,
)

__version__ = "0.1.0"

__all__ = [
    # Source data location
    "SOURCE_DATA_URL",
    # Grid utils
    "correct_grid_coordinates",
    "ensure_grid_mapping",
    "gets_grid_mapping",
    "region_of_crs",
    "detect_grid_resolution",
    "create_coordinates",
    "verify_latlon_consistency",
    "GRID_BOUNDS",
    "STANDARD_RESOLUTIONS",
    # Index utils
    "get_file_index",
    "parse_ismip6_path",
    "build_file_index",
    # Time utils
    "fix_time_encoding",
    "normalize_time_encoding",
    "open_ismip6_dataset",
    "STANDARD_TIME_UNITS",
    "STANDARD_TIME_CALENDAR",
    # Rechunking
    "rechunk_contiguous_time_axis",
    # Merge virtual
    "bin_time_to_year",
    "merge_virtual_datasets",
    # Variable classification
    "get_state_variables",
    "get_flux_variables",
    "get_temporal_type",
    # Ignore value detection
    "detect_ignore_value",
    "compute_valid_range",
    "annotate_store_group",
    # Source-file attributes
    "combine_source_attrs",
]
