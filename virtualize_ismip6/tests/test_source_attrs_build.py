"""The build passes the source files' global attributes through to the group.

Runs offline on synthetic NetCDF files (HDF5 and NetCDF3), see ``conftest.py``.
"""

import json
import pickle

import icechunk
import numpy as np
import pandas as pd
import pytest
import zarr

from virtualize_ismip6 import virtualize_with_lithops_combine_variables as virt

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

TEMPLATE = {
    "Conventions": "CF-1.6",
    "title": "ISMIP6 Projections Greenland model output",
    "institution": "Institute of Low Temperature Science",
    "contact": "someone@example.org",
    "references": "https://example.org/ismip6",
    "resolution_km": np.int32(8),
    "levels": np.array([0.5, 1.5]),
}
GROUP = ("ILTS_PIK", "SICOPOLIS1", "exp05")
TITLE = "ISMIP6 Antarctic ice sheet projections: ILTS_PIK SICOPOLIS1 exp05"


def _group_urls(source_files):
    """One simulation: two HDF5 files and two NetCDF3 files, with a per-file ``Variable``."""
    return [
        source_files.write(*GROUP, "lithk", dict(TEMPLATE, Variable="lithk")),
        source_files.write(*GROUP, "orog", dict(TEMPLATE, Variable="orog"), netcdf3=True),
        source_files.write(*GROUP, "acabf", dict(TEMPLATE, Variable="acabf")),
        source_files.write(*GROUP, "dlithkdt", dict(TEMPLATE, Variable="dlithkdt"), netcdf3=True),
    ]


def test_merged_dataset_carries_the_source_attributes(source_files):
    urls = _group_urls(source_files)
    vds, nc3_fallbacks = virt.virtualize_and_combine_batch(urls, source_files.registry)
    assert len(nc3_fallbacks) == 2  # both readers took part
    assert set(vds.data_vars) == {"lithk", "orog", "acabf", "dlithkdt"}
    assert dict(vds.attrs) == {
        "grid_mapping": "crs",
        "title": TITLE,
        "Conventions": "CF-1.6",
        "contact": "someone@example.org",
        "institution": "Institute of Low Temperature Science",
        "levels": [0.5, 1.5],
        "references": "https://example.org/ismip6",
        "resolution_km": 8,
        "source_title": "ISMIP6 Projections Greenland model output",
    }  # no ``Variable``: the files disagree
    json.dumps(vds.attrs)


def test_netcdf3_only_group(source_files):
    urls = [source_files.write(*GROUP, "lithk", dict(TEMPLATE), netcdf3=True)]
    vds, nc3_fallbacks = virt.virtualize_and_combine_batch(urls, source_files.registry)
    assert len(nc3_fallbacks) == 1
    assert vds.attrs["title"] == TITLE
    assert vds.attrs["institution"] == TEMPLATE["institution"]
    assert vds.attrs["resolution_km"] == 8 and vds.attrs["levels"] == [0.5, 1.5]


def test_pipeline_attributes_are_not_overwritten(source_files):
    """A file's own ``grid_mapping`` or ``omitted_variables`` global never replaces the pipeline's."""
    attrs = dict(TEMPLATE, grid_mapping="from_the_file", omitted_variables="from_the_file", coordinates="lat lon")
    urls = [source_files.write(*GROUP, "lithk", attrs), source_files.write(*GROUP, "acabf", attrs)]
    vds, _ = virt.virtualize_and_combine_batch(urls, source_files.registry)
    assert vds.attrs["grid_mapping"] == "crs"
    assert "omitted_variables" not in vds.attrs
    assert "coordinates" not in vds.attrs


def test_attributes_survive_the_pickle_round_trip(source_files):
    """Lithops returns the virtual dataset from the worker by pickle."""
    vds, _ = virt.virtualize_and_combine_batch(_group_urls(source_files), source_files.registry)
    assert dict(pickle.loads(pickle.dumps(vds)).attrs) == dict(vds.attrs)


def test_attributes_reach_the_icechunk_group(source_files):
    vds, _ = virt.virtualize_and_combine_batch(_group_urls(source_files), source_files.registry)
    prefix = source_files.bucket + "/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(prefix, store=icechunk.local_filesystem_store(str(source_files.root)))
    )
    repo = icechunk.Repository.create(
        storage=icechunk.in_memory_storage(),
        config=config,
        authorize_virtual_chunk_access=icechunk.containers_credentials({prefix: None}),
    )
    path = "combined/ILTS_PIK_SICOPOLIS1/exp05"
    result = virt.batch_write_func({"path": path}, vds, repo)
    assert result["success"], result.get("error")

    group = zarr.open_group(repo.readonly_session("main").store, mode="r")[path]
    stored = dict(group.attrs)
    assert stored.pop("coordinates")  # written by xarray's encoding
    assert stored == dict(vds.attrs)
    assert stored["title"] == TITLE and stored["levels"] == [0.5, 1.5]


def test_title_takes_institution_and_model_from_the_path():
    url = f"{virt.SOURCE_BUCKET}/Projection-AIS/ILTS_PIK/SICOPOLIS1/exp05/lithk_AIS_ILTS_PIK_SICOPOLIS_exp05.nc"
    assert virt._group_source_attrs([url], [{}]) == {"title": TITLE}
    with pytest.raises(ValueError):
        virt._group_source_attrs(["s3://bucket/not/an/ismip6/path.nc"], [{}])


def test_filter_files_for_store_type():
    df = pd.DataFrame({"variable": ["lithk", "acabf", "orog", "not_a_variable"]})
    assert list(virt.filter_files_for_store_type(df, "combined")["variable"]) == list(df["variable"])
    assert list(virt.filter_files_for_store_type(df, "state")["variable"]) == ["lithk", "orog"]
    assert list(virt.filter_files_for_store_type(df, "flux")["variable"]) == ["acabf"]
