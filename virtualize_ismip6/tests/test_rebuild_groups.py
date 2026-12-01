"""A group that exists but lacks variables is rebuilt whole, never written into.

Runs offline: synthetic virtual datasets and an in-memory Icechunk repository.
"""

import os
import sys

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from virtualizarr.manifests import ChunkManifest, ManifestArray
from virtualizarr.manifests.utils import create_v3_array_metadata

import ismip6_helper
from ismip6_helper.time_utils import STANDARD_TIME_CALENDAR, STANDARD_TIME_UNITS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import virtualize_with_lithops_combine_variables as virt

SRC = virt.SOURCE_BUCKET
PATH = "combined/I_M/e"


def _url(name, institution="I", model="M", experiment="e"):
    return f"{SRC}/Projection-AIS/{institution}/{model}/{experiment}/{name}_AIS_{institution}_{model}_{experiment}.nc"


def _dataset(name, n, normalized=True):
    """One file's virtual dataset: a (time, y, x) field of n steps."""
    shape = (n, 1, 1)
    paths = np.empty(shape, dtype=np.dtypes.StringDType())
    offsets = np.empty(shape, dtype="uint64")
    lengths = np.empty(shape, dtype="uint64")
    for t in range(n):
        paths[t, 0, 0] = _url(name)
        offsets[t, 0, 0] = 1000 + t * 72
        lengths[t, 0, 0] = 72
    manifest = ChunkManifest.from_arrays(paths=paths, offsets=offsets, lengths=lengths, validate_paths=False)
    metadata = create_v3_array_metadata(shape=(n, 3, 3), data_type=np.dtype("float64"), chunk_shape=(1, 3, 3))
    time_attrs = {"units": STANDARD_TIME_UNITS, "calendar": STANDARD_TIME_CALENDAR} if normalized else {"units": "garbage"}
    return xr.Dataset(
        {name: xr.Variable(("time", "y", "x"), ManifestArray(metadata=metadata, chunkmanifest=manifest))},
        coords={
            "time": xr.Variable("time", np.arange(n, dtype="f8") * 365, time_attrs),
            "x": np.arange(3.0),
            "y": np.arange(3.0),
        },
    )


def _merged(files):
    """What ``virtualize_and_combine_batch`` returns for (name, steps, normalized) files."""
    vds = ismip6_helper.merge_virtual_datasets([_dataset(*f) for f in files])
    vds = ismip6_helper.ensure_grid_mapping(vds, region="AIS")
    omitted = virt._omitted_variables([_url(f[0]) for f in files], vds.variables)
    if omitted:
        vds.attrs[virt.OMITTED_VARIABLES_ATTR] = " ".join(omitted)
    return vds


@pytest.fixture
def repo():
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(SRC + "/", store=icechunk.s3_store(region="us-west-2", anonymous=True))
    )
    repo = icechunk.Repository.create(
        storage=icechunk.in_memory_storage(),
        config=config,
        authorize_virtual_chunk_access=icechunk.containers_credentials({SRC + "/": icechunk.s3_anonymous_credentials()}),
    )
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="a").require_group("combined/I_M")
    session.commit("model group")
    return repo


def _group(repo):
    return zarr.open_group(repo.readonly_session("main").store, mode="r")[PATH]


# ---------------------------------------------------------------------------
# which variables count as omitted, and which as missing
# ---------------------------------------------------------------------------

def test_omitted_is_what_the_merge_left_out():
    urls = [_url("acabf"), _url("lithk"), _url("hfgeoubed")]
    assert virt._omitted_variables(urls, ["acabf", "lithk", "time", "x", "y"]) == ["hfgeoubed"]
    assert virt._omitted_variables(urls, ["acabf", "lithk", "hfgeoubed"]) == []


def test_omitted_uses_the_index_name_for_ucijpl():
    """UCIJPL/ISSM files prepend the experiment to the variable; the group holds ``acabf``."""
    url = _url("exp13acabf", institution="UCIJPL", model="ISSM", experiment="exp13")
    assert virt._index_variable_from_url(url) == "acabf"
    assert virt._omitted_variables([url], ["acabf"]) == []
    assert virt._omitted_variables([url], ["lithk"]) == ["acabf"]


def test_missing_ignores_recorded_omissions_and_skip_listed_files():
    records = [(_url("acabf"), "acabf"), (_url("lithk"), "lithk"), (_url("lim"), "lim"), (_url("hfgeoubed"), "hfgeoubed")]
    attrs = {virt.OMITTED_VARIABLES_ATTR: "hfgeoubed"}
    skip = {"/e/lim_AIS_"}
    assert virt._missing_variables(["acabf", "lithk", "time"], attrs, records, skip) == set()
    # each one alone would be reported
    assert virt._missing_variables(["acabf", "lithk"], {}, records, skip) == {"hfgeoubed"}
    assert virt._missing_variables(["acabf", "lithk"], attrs, records, set()) == {"lim"}
    # a file that is really new is still found
    assert virt._missing_variables(["acabf"], attrs, records, skip) == {"lithk"}


def test_merge_records_a_variable_with_an_unusable_time_axis():
    vds = _merged([("acabf", 5, True), ("lithk", 5, True), ("hfgeoubed", 4, False)])
    assert "hfgeoubed" not in vds.variables
    assert vds.attrs[virt.OMITTED_VARIABLES_ATTR] == "hfgeoubed"


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def test_omitted_attribute_reaches_the_group_and_stops_a_rebuild(repo):
    vds = _merged([("acabf", 5, True), ("lithk", 5, True), ("hfgeoubed", 4, False)])
    assert virt.batch_write_func({"path": PATH}, vds, repo)["success"]
    group = _group(repo)
    assert group.attrs[virt.OMITTED_VARIABLES_ATTR] == "hfgeoubed"
    records = [(_url(v), v) for v in ("acabf", "lithk", "hfgeoubed")]
    assert virt._missing_variables(group.keys(), group.attrs, records, set()) == set()


def test_rewrite_replaces_the_whole_group_in_one_commit(repo):
    old = _merged([("acabf", 5, True), ("hfgeoubed", 4, False)])
    assert virt.batch_write_func({"path": PATH}, old, repo)["success"]
    commits_before = len(list(repo.ancestry(branch="main")))

    new = _merged([("acabf", 7, True), ("lithk", 7, True)])
    result = virt.batch_write_func({"path": PATH, "rewrite": True}, new, repo)
    assert result["success"], result.get("error")

    group = _group(repo)
    assert group["time"].shape == (7,)
    assert group["acabf"].shape == (7, 3, 3)
    assert "lithk" in group
    assert virt.OMITTED_VARIABLES_ATTR not in group.attrs  # nothing left over from the old group
    assert len(list(repo.ancestry(branch="main"))) == commits_before + 1


def test_a_failed_rewrite_leaves_the_old_group_in_place(repo, monkeypatch):
    old = _merged([("acabf", 5, True)])
    assert virt.batch_write_func({"path": PATH}, old, repo)["success"]

    import virtualizarr.writers.icechunk as writer

    def boom(**kwargs):
        raise ValueError("write failed")

    monkeypatch.setattr(writer, "write_virtual_dataset_to_icechunk_group", boom)
    new = _merged([("acabf", 7, True), ("lithk", 7, True)])
    result = virt.batch_write_func({"path": PATH, "rewrite": True}, new, repo)
    assert not result["success"]

    group = _group(repo)
    assert group["time"].shape == (5,)
    assert "lithk" not in group
