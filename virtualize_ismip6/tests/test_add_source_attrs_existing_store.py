"""The source-attribute retrofit on a local repository shaped like the public ISMIP6 store.

Runs offline: synthetic source files (``conftest.py``) and a local Icechunk repository
whose groups have only the attributes the pipeline wrote before the change.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
import zarr
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import HDFParser

import ismip6_helper
from ismip6_helper.dataset_attrs import plain_attrs
from virtualize_ismip6 import add_source_attrs_existing_store as retrofit

virt = retrofit.virt

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

TEMPLATE = {
    "Conventions": "CF-1.6",
    "title": "ISMIP6 Projections Greenland model output",
    "institution": "Institute of Low Temperature Science",
    "contact": "someone@example.org",
    "resolution_km": np.int32(8),
    "levels": np.array([0.5, 1.5]),
}
SICOPOLIS = ("ILTS_PIK", "SICOPOLIS1", "exp05")
BISICLES = ("CPOM", "BISICLES", "expT71_08")
G1 = "ILTS_PIK_SICOPOLIS1/exp05"
G2 = "CPOM_BISICLES/expT71_08"
STORE_TYPES = ("combined", "state", "flux")
# what a group of the store has before the retrofit
OLD_ATTRS = {"grid_mapping": "crs", "coordinates": "time x y crs", "_annotation_complete": True}
SKIP = {"SICOPOLIS1/exp05/xvelmean_"}
BRANCH = "retrofit-source-attrs"


@pytest.fixture
def sources(source_files):
    """Two simulations. SICOPOLIS: the ISMIP6 template in HDF5 and NetCDF3 files, with a
    ``kind`` that state files and flux files each agree on. BISICLES: no template."""
    w = source_files.write
    w(*SICOPOLIS, "lithk", dict(TEMPLATE, kind="state"))
    w(*SICOPOLIS, "orog", dict(TEMPLATE, kind="state"), netcdf3=True)
    w(*SICOPOLIS, "acabf", dict(TEMPLATE, kind="flux"))
    w(*SICOPOLIS, "dlithkdt", dict(TEMPLATE, kind="flux"), netcdf3=True)
    w(*BISICLES, "lithk", {"info": "BISICLES", "history": "made on Monday"})
    w(*BISICLES, "acabf", {"info": "BISICLES", "history": "made on Tuesday"})
    # on the skip list: the build never opens it, so the retrofit must not either
    skipped = source_files.root / "Projection-AIS" / "/".join(SICOPOLIS) / "xvelmean_AIS_ILTS_PIK_SICOPOLIS1_exp05.nc"
    skipped.write_bytes(b"")
    source_files.urls.append(f"file://{skipped}")
    return source_files


@pytest.fixture
def repo(tmp_path):
    import icechunk

    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="w")
    for store_type in STORE_TYPES:
        for name in (G1, G2):
            g = root.create_group(f"{store_type}/{name}")
            a = g.create_array("lithk", shape=(2, 4, 4), dtype="f4", chunks=(1, 4, 4), dimension_names=("time", "y", "x"))
            a[...] = 1.0
            a.attrs["units"] = "m"
            g.attrs.update(OLD_ATTRS)
    session.commit("ismip6-like")
    return repo


def _run(repo, sources, **kwargs):
    kwargs.setdefault("skip_list", SKIP)
    return retrofit.run(repo, sources.files_df(), **kwargs)


def _attrs(repo, path, branch="main"):
    return dict(zarr.open_group(repo.readonly_session(branch).store, mode="r")[path].attrs)


def _commits(repo, branch="main"):
    return list(repo.ancestry(branch=branch))


# ---------------------------------------------------------------------------
# reading the source files
# ---------------------------------------------------------------------------

def test_reader_gives_what_the_build_reads(sources):
    """Header-only reading decodes HDF5 and NetCDF3 attributes exactly as the build's readers do."""
    s3_store = virt.obstore.store.from_url(virt.SOURCE_BUCKET)
    checked = set()
    for url in sources.urls:
        if "xvelmean" in url:
            continue
        try:
            vds = open_virtual_dataset(url=url, parser=HDFParser(), registry=sources.registry, decode_times=False)
            checked.add("hdf5")
        except Exception:
            vds = virt._open_netcdf3_via_download(url, s3_store, sources.registry, ["time", "x", "y"])
            checked.add("netcdf3")
        from_header = retrofit.read_global_attrs(url)
        assert from_header == plain_attrs(vds.attrs)
        assert json.loads(json.dumps(from_header)) == from_header
    assert checked == {"hdf5", "netcdf3"}


def test_netcdf3_header_values_match_scipy(tmp_path):
    """Every NetCDF classic attribute type, in both header versions, with dimensions before the attributes."""
    attrs = {
        "text": "héllo wörld",
        "empty": "",
        "a_byte": np.int8(-3),
        "a_short": np.int16(300),
        "an_int": np.int32(70000),
        "a_float": np.float32(0.1),
        "a_double": np.float64(0.1),
        "ints": np.array([1, 2, 3], dtype="i4"),
        "doubles": np.array([1.5, np.nan]),
        "odd_length_name_": "x",
    }
    ds = xr.Dataset({"v": (("time", "x"), np.zeros((2, 3), dtype="f4"))}, coords={"time": [0.0, 1.0]}, attrs=attrs)
    for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT"):
        path = tmp_path / f"{fmt}.nc"
        ds.to_netcdf(path, engine="scipy", format=fmt, unlimited_dims=["time"])
        with xr.open_dataset(path, engine="scipy", decode_times=False) as real:
            expected = plain_attrs(real.attrs)
        got = retrofit.read_global_attrs(str(path))
        assert json.dumps(got) == json.dumps(expected)  # NaN-safe, order included
        assert got["text"] == "héllo wörld" and got["an_int"] == 70000 and got["ints"] == [1, 2, 3]


def test_reader_rejects_a_file_that_is_neither(tmp_path):
    path = tmp_path / "junk.nc"
    path.write_bytes(b"not a netcdf file at all")
    with pytest.raises(Exception):
        retrofit.read_global_attrs(str(path))


def test_files_are_read_once_and_cached(sources, tmp_path):
    cache = str(tmp_path / "cache" / "attrs.json")
    urls = [u for u in sources.urls if "xvelmean" not in u]
    calls = []

    def reader(url):
        calls.append(url)
        return retrofit.read_global_attrs(url)

    first, errors, stats = retrofit.read_all_attrs(urls + urls, cache, reader=reader)
    assert sorted(calls) == sorted(urls) and not errors
    assert stats["read"] == len(urls) and stats["from_cache"] == 0

    second, errors, stats = retrofit.read_all_attrs(urls, cache, reader=reader)
    assert len(calls) == len(urls)  # nothing read again
    assert stats["read"] == 0 and stats["from_cache"] == len(urls)
    assert json.dumps(second, sort_keys=True) == json.dumps(first, sort_keys=True)


def test_unreadable_files_are_reported_and_not_cached(sources, tmp_path):
    cache = str(tmp_path / "attrs.json")
    bad = next(u for u in sources.urls if "xvelmean" in u)
    attrs, errors, stats = retrofit.read_all_attrs(sources.urls, cache)
    assert list(errors) == [bad] and bad not in attrs
    assert stats["failed"] == 1
    assert bad not in retrofit.load_attrs_cache(cache)


# ---------------------------------------------------------------------------
# which files belong to a group
# ---------------------------------------------------------------------------

def test_group_files_follow_the_builds_selection(sources):
    df = sources.files_df()
    names = lambda urls: sorted(u.split("/")[-1].split("_")[0] for u in urls)  # noqa: E731
    combined = retrofit.group_files(df, "combined", SKIP)
    assert set(combined) == {f"combined/{G1}", f"combined/{G2}"}  # ILTS_PIK keeps its underscore
    assert names(combined[f"combined/{G1}"]) == ["acabf", "dlithkdt", "lithk", "orog"]
    assert names(retrofit.group_files(df, "state", SKIP)[f"state/{G1}"]) == ["lithk", "orog"]
    assert names(retrofit.group_files(df, "flux", SKIP)[f"flux/{G1}"]) == ["acabf", "dlithkdt"]
    # without the skip list the empty file would be in the group
    assert "xvelmean" in names(retrofit.group_files(df, "combined", set())[f"combined/{G1}"])


# ---------------------------------------------------------------------------
# dry run, apply, promote
# ---------------------------------------------------------------------------

def test_dry_run_reports_without_changing(repo, sources):
    before = repo.lookup_branch("main")
    plan = _run(repo, sources, apply=False)
    assert plan["groups_to_change"] == 6
    assert plan["files"]["needed"] == 6 and plan["files"]["failed"] == 0
    for store_type in STORE_TYPES:
        summary = plan["store_types"][store_type]
        assert summary["groups"] == 2 and summary["groups_to_change"] == 2
        assert summary["groups_without_institution_or_contact"] == {f"{store_type}/{G2}": ["institution", "contact"]}
    assert plan["store_types"]["combined"]["keys_dropped_for_conflict"] == {"history": 1, "kind": 1}
    assert plan["store_types"]["state"]["keys_dropped_for_conflict"] == {}
    assert plan["store_types"]["flux"]["keys_dropped_for_conflict"] == {}  # one BISICLES file each
    assert plan["keys_dropped_for_conflict"] == {"history": 1, "kind": 1}
    assert plan["groups"][f"state/{G1}"]["add"]["kind"] == "state"
    assert "snapshot" not in plan
    assert "combined: 2 of 2 groups" in retrofit.format_report(plan)
    json.dumps(plan)
    # nothing written
    assert repo.lookup_branch("main") == before
    assert repo.list_branches() == {"main"}
    assert _attrs(repo, f"combined/{G1}") == OLD_ATTRS


def test_apply_commits_once_on_the_branch_and_leaves_main_alone(repo, sources):
    before = repo.lookup_branch("main")
    commits_before = len(_commits(repo))
    plan = _run(repo, sources, apply=True, branch=BRANCH)

    assert repo.lookup_branch("main") == before
    assert _attrs(repo, f"combined/{G1}") == OLD_ATTRS
    branch_commits = _commits(repo, BRANCH)
    assert len(branch_commits) == commits_before + 1
    tip = branch_commits[0]
    assert tip.id == plan["snapshot"] == repo.lookup_branch(BRANCH)
    assert tip.parent_id == before
    assert tip.message == "Add source-file global attributes to all groups"
    assert tip.metadata["script"] == "virtualize_ismip6/add_source_attrs_existing_store.py"
    assert tip.metadata["groups_changed"] == 6
    assert tip.metadata["ismip_indexing_git_sha"] and tip.metadata["date"]

    got = _attrs(repo, f"combined/{G1}", BRANCH)
    assert got == dict(
        OLD_ATTRS,
        title="ISMIP6 Antarctic ice sheet projections: ILTS_PIK SICOPOLIS1 exp05",
        source_title="ISMIP6 Projections Greenland model output",
        Conventions="CF-1.6",
        institution="Institute of Low Temperature Science",
        contact="someone@example.org",
        resolution_km=8,
        levels=[0.5, 1.5],
    )
    assert _attrs(repo, f"flux/{G1}", BRANCH)["kind"] == "flux"
    assert _attrs(repo, f"state/{G2}", BRANCH) == dict(
        OLD_ATTRS, title="ISMIP6 Antarctic ice sheet projections: CPOM BISICLES expT71_08", info="BISICLES",
        history="made on Monday",  # the group's only state file
    )
    assert "history" not in _attrs(repo, f"combined/{G2}", BRANCH)
    # arrays are untouched
    array = zarr.open_group(repo.readonly_session(BRANCH).store, mode="r")[f"combined/{G1}/lithk"]
    assert dict(array.attrs) == {"units": "m"} and float(array[0, 0, 0]) == 1.0


def test_existing_attributes_are_preserved(repo, sources):
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="r+")[f"combined/{G1}"].attrs.update(
        {"institution": "set by hand", "omitted_variables": "hfgeoubed"}
    )
    session.commit("hand edit")

    plan = _run(repo, sources, apply=True, branch=BRANCH)
    entry = plan["groups"][f"combined/{G1}"]
    assert "institution" not in entry["add"] and entry["kept_existing"] == ["institution"]
    got = _attrs(repo, f"combined/{G1}", BRANCH)
    assert got["institution"] == "set by hand"
    assert got["omitted_variables"] == "hfgeoubed"
    assert got["contact"] == "someone@example.org"
    for key, value in OLD_ATTRS.items():
        assert got[key] == value


def test_second_run_is_a_no_op(repo, sources):
    first = _run(repo, sources, apply=True, branch=BRANCH)
    tip = repo.lookup_branch(BRANCH)
    for apply in (False, True):
        again = _run(repo, sources, apply=apply, branch=BRANCH)
        assert again["groups_to_change"] == 0 and "snapshot" not in again
        assert again["read_branch"] == BRANCH
    assert repo.lookup_branch(BRANCH) == tip == first["snapshot"]


def test_apply_with_nothing_to_add_creates_no_branch(repo, sources):
    _run(repo, sources, apply=True, branch=BRANCH)
    retrofit.promote(repo, BRANCH)
    plan = _run(repo, sources, apply=True, branch="another")
    assert plan["groups_to_change"] == 0
    assert repo.list_branches() == {"main"}


def test_apply_refuses_main(repo, sources):
    for branch in ("main", None):
        with pytest.raises(ValueError):
            _run(repo, sources, apply=True, branch=branch)
    assert _attrs(repo, f"combined/{G1}") == OLD_ATTRS


def test_apply_refuses_when_a_file_cannot_be_read(repo, sources):
    """Without the skip list the empty file belongs to the group and cannot be read."""
    plan = _run(repo, sources, apply=False, skip_list=set())
    assert plan["files"]["failed"] == 1
    assert plan["store_types"]["combined"]["groups_with_unreadable_files"] == [f"combined/{G1}"]
    assert f"combined/{G1}" not in plan["groups"]
    assert "UNREADABLE" in retrofit.format_report(plan)

    with pytest.raises(RuntimeError, match="could not be read"):
        _run(repo, sources, apply=True, branch=BRANCH, skip_list=set())
    assert repo.list_branches() == {"main"}


def test_groups_the_index_does_not_know_are_left_alone(repo, sources):
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="r+").create_group("combined/OLD_MODEL/exp01").attrs.update(OLD_ATTRS)
    session.commit("a group without source files")
    plan = _run(repo, sources, apply=True, branch=BRANCH)
    assert plan["store_types"]["combined"]["groups_without_source_files"] == ["combined/OLD_MODEL/exp01"]
    assert _attrs(repo, "combined/OLD_MODEL/exp01", BRANCH) == OLD_ATTRS


def test_promote_moves_main_and_deletes_the_branch(repo, sources):
    before = repo.lookup_branch("main")
    plan = _run(repo, sources, apply=True, branch=BRANCH)
    result = retrofit.promote(repo, BRANCH)
    assert result == {
        "main_before": before, "branch": BRANCH, "branch_tip": plan["snapshot"],
        "promoted": True, "main_after": plan["snapshot"], "commits_promoted": 1,
    }
    assert repo.lookup_branch("main") == plan["snapshot"]
    assert repo.list_branches() == {"main"}
    assert _attrs(repo, f"combined/{G1}")["contact"] == "someone@example.org"
    # and the store is now complete
    assert _run(repo, sources, apply=False)["groups_to_change"] == 0


def test_promote_refuses_when_main_has_moved(repo, sources):
    plan = _run(repo, sources, apply=True, branch=BRANCH)
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="r+").attrs["note"] = "someone else's commit"
    moved = session.commit("main moves on")

    with pytest.raises(RuntimeError, match="main has moved"):
        retrofit.promote(repo, BRANCH)
    assert repo.lookup_branch("main") == moved
    assert repo.lookup_branch(BRANCH) == plan["snapshot"]  # branch kept


def test_promote_refuses_a_main_that_was_moved_back(repo, sources):
    """main reset to an older snapshot is not the snapshot the branch was created from."""
    first = repo.lookup_branch("main")
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="r+").attrs["note"] = "a later build commit"
    session.commit("later commit")
    _run(repo, sources, apply=True, branch=BRANCH)
    repo.reset_branch("main", first)

    with pytest.raises(RuntimeError, match="main has moved"):
        retrofit.promote(repo, BRANCH)
    assert repo.lookup_branch("main") == first and BRANCH in repo.list_branches()


def test_promote_refuses_main_and_unknown_branches(repo):
    with pytest.raises(ValueError):
        retrofit.promote(repo, "main")
    with pytest.raises(KeyError):
        retrofit.promote(repo, "no-such-branch")


# ---------------------------------------------------------------------------
# parity with the build
# ---------------------------------------------------------------------------

def test_retrofit_gives_a_group_what_a_fresh_build_gives_it(repo, sources):
    """For the same files, the attributes the retrofit adds are the ones the build writes."""
    _run(repo, sources, apply=True, branch=BRANCH)
    own = set(OLD_ATTRS)  # written by the pipeline in both cases
    for store_type in STORE_TYPES:
        files = retrofit.group_files(sources.files_df(), store_type, SKIP)
        assert len(files) == 2
        for path, urls in files.items():
            built, _ = virt.virtualize_and_combine_batch(
                urls, sources.registry, bin_time=virt.STORE_TYPE_CONFIG[store_type]["bin_time"]
            )
            from_build = {k: v for k, v in built.attrs.items() if k not in own}
            from_retrofit = {k: v for k, v in _attrs(repo, path, BRANCH).items() if k not in own}
            assert from_build and from_retrofit == from_build


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def test_command_line_on_a_local_repository(repo, sources, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ismip6_helper, "build_file_index", lambda: sources.files_df())
    monkeypatch.setattr(virt, "load_skip_list", lambda: SKIP)
    local = ["--local-storage", str(tmp_path / "repo"), "--attrs-cache", str(tmp_path / "attrs.json")]
    report = tmp_path / "report.json"
    before = repo.lookup_branch("main")

    assert retrofit.main(["--dry-run", "--report", str(report), *local]) == 0
    assert "Total: 6 groups" in capsys.readouterr().out
    assert json.loads(report.read_text())["groups_to_change"] == 6
    assert repo.lookup_branch("main") == before

    assert retrofit.main(["--apply", "--branch", BRANCH, *local]) == 0
    assert "Committed on retrofit-source-attrs" in capsys.readouterr().out
    assert retrofit.main(["--apply", "--branch", BRANCH, *local]) == 0
    assert "no commit was made" in capsys.readouterr().out
    assert repo.lookup_branch("main") == before

    assert retrofit.main(["--promote", "--branch", BRANCH, *local]) == 0
    assert "main moved from" in capsys.readouterr().out
    assert _attrs(repo, f"flux/{G2}")["info"] == "BISICLES"


@pytest.mark.parametrize("argv", [
    ["--apply"],
    ["--apply", "--branch", "main", "--write-creds", "sc_creds.json"],
    ["--promote", "--branch", "main", "--write-creds", "sc_creds.json"],
    ["--apply", "--branch", "side"],  # no credentials and not local
    ["--dry-run", "--apply"],
    [],
])
def test_command_line_refuses(argv):
    with pytest.raises(SystemExit):
        retrofit.main(argv)


# ---------------------------------------------------------------------------
# opening the repository
# ---------------------------------------------------------------------------

def test_open_repo_storage_for_each_kind_of_access(monkeypatch, tmp_path):
    """Anonymous for a dry run; the build's storage (``get_repo_kwargs``) with write keys."""
    import icechunk

    opened = []
    monkeypatch.setattr(icechunk.Repository, "open", staticmethod(lambda storage: opened.append(storage) or "repo"))
    s3_calls = []
    monkeypatch.setattr(icechunk, "s3_storage", lambda **kwargs: s3_calls.append(kwargs) or "anonymous storage")
    build_calls = []
    monkeypatch.setattr(
        virt, "get_repo_kwargs", lambda **kwargs: build_calls.append(kwargs) or {"storage": "write storage"}
    )

    assert retrofit.open_repo() == "repo"
    assert s3_calls == [{
        "bucket": "us-west-2.opendata.source.coop", "prefix": "englacial/ismip6/icechunk-ais-v2",
        "region": "us-west-2", "anonymous": True,
    }]
    retrofit.open_repo("englacial/ismip6/other", write_creds="sc_creds.json")
    assert build_calls == [{"cloud_backend": "aws", "write_creds": "sc_creds.json", "store_prefix": "englacial/ismip6/other"}]
    assert opened == ["anonymous storage", "write storage"]
