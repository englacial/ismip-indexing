"""Add the source files' global attributes to the groups of an ISMIP6 Icechunk store that is already built.

Every group of the store is built from the NetCDF files of one simulation. Those files
carry global attributes (``title``, ``institution``, ``contact``, ``references``, ...)
that the build used to drop when it merged the files, so a group had only the
attributes the pipeline writes itself (``grid_mapping``, ``coordinates``, ...). A fresh
build now passes them through (``virtualize_and_combine_batch``); this script gives the
same attributes to a store built before that.

For each group under ``combined/``, ``state/`` and ``flux/`` it takes the files the
build would open (file index, skip list, state/flux variable filter), reads their global
attributes, reduces them with ``ismip6_helper.combine_source_attrs`` and adds the
result to the group. Attributes a group already has are never changed, and array
metadata and chunk references are not touched. A second run finds nothing to add and
makes no commit.

The change goes to a side branch first and ``main`` moves only on ``--promote``::

    # 1. read-only report (anonymous access)
    python -m virtualize_ismip6.add_source_attrs_existing_store --dry-run

    # 2. one commit on a side branch, created from main if it does not exist
    python -m virtualize_ismip6.add_source_attrs_existing_store --apply \\
        --branch retrofit-source-attrs --write-creds sc_creds.json

    # 3. after checking the branch: move main to it and delete the branch
    python -m virtualize_ismip6.add_source_attrs_existing_store --promote \\
        --branch retrofit-source-attrs --write-creds sc_creds.json

``--promote`` only moves ``main`` forward over commits this script made, and only if
``main`` has not moved since the branch was made. ``sc_creds.json`` is the source.coop
write-key file the build uses (see README.md). The per-file attributes are cached in
``--attrs-cache``, so the dry run pays for the reading and ``--apply`` reuses it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import fsspec
import numpy as np
import zarr

import ismip6_helper
from ismip6_helper.dataset_attrs import conflicting_source_keys, plain_attrs

try:
    from virtualize_ismip6 import virtualize_with_lithops_combine_variables as virt
except ImportError:  # run as a file from inside virtualize_ismip6/
    import virtualize_with_lithops_combine_variables as virt

BUCKET = "us-west-2.opendata.source.coop"
DEFAULT_STORE_PREFIX = "englacial/ismip6/icechunk-ais-v2"
DEFAULT_ATTRS_CACHE = ".cache/ismip6_source_attrs.json"

SCRIPT_NAME = "virtualize_ismip6/add_source_attrs_existing_store.py"
COMMIT_MESSAGE = "Add source-file global attributes to all groups"

# A group should end up with these; the report lists the groups that do not.
EXPECTED_KEYS = ("institution", "contact")

# A remote call that has not returned after this long is taken to be hung.
STORE_TIMEOUT_S = 900
# Per request when reading a source file's header from S3.
READ_TIMEOUT_S = 60
READ_RETRIES = 3


def _with_timeout(what: str, fn: Callable[[], Any], timeout: float = STORE_TIMEOUT_S) -> Any:
    """Run ``fn`` in a disposable thread and give up after ``timeout`` seconds.

    The icechunk runtime can hang on a bad connection without raising (see
    ``batch_write_func`` in the build script); a hung thread cannot be killed, but the
    caller gets an error instead of waiting forever.
    """
    result: dict[str, Any] = {}

    def target():
        try:
            result["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
            result["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"{what} did not finish within {timeout:.0f}s")
    if "error" in result:
        raise result["error"]
    return result["value"]


# ---------------------------------------------------------------------------
# the repository
# ---------------------------------------------------------------------------

def open_repo(store_prefix: str = DEFAULT_STORE_PREFIX, write_creds: str | None = None,
              local_storage: str | None = None) -> Any:
    """Open the repository: a local one, the public one anonymously, or the public one
    with the source.coop write keys the build uses (``get_repo_kwargs``)."""
    import icechunk

    if local_storage:
        storage = icechunk.local_filesystem_storage(local_storage)
    elif write_creds:
        storage = virt.get_repo_kwargs(cloud_backend="aws", write_creds=write_creds,
                                       store_prefix=store_prefix)["storage"]
    else:
        storage = icechunk.s3_storage(bucket=BUCKET, prefix=store_prefix, region="us-west-2", anonymous=True)
    return icechunk.Repository.open(storage=storage)


def list_store_groups(root: zarr.Group) -> dict[str, dict[str, dict]]:
    """{store type: {group path: group attributes}} for the experiment groups of a store."""
    found: dict[str, dict[str, dict]] = {}
    for store_type, config in virt.STORE_TYPE_CONFIG.items():
        prefix = config["group_prefix"]
        groups: dict[str, dict] = {}
        try:
            top = root[prefix]
        except KeyError:
            found[store_type] = groups
            continue
        # depth 0 is the model groups, depth 1 the experiment groups
        for rel_path, member in top.members(max_depth=1):
            if isinstance(member, zarr.Group) and rel_path.count("/") == 1:
                groups[f"{prefix}/{rel_path}"] = dict(member.attrs)
        found[store_type] = dict(sorted(groups.items()))
    return found


# ---------------------------------------------------------------------------
# which files a group is built from
# ---------------------------------------------------------------------------

def group_files(files_df, store_type: str, skip_list: set) -> dict[str, list[str]]:
    """{group path: source URLs} as the build selects them for one store type."""
    prefix = virt.STORE_TYPE_CONFIG[store_type]["group_prefix"]
    selected = virt.filter_files_for_store_type(files_df, store_type)
    groups: dict[str, list[str]] = {}
    for (institution, model, experiment), rows in selected.groupby(["institution", "model_name", "experiment"]):
        urls, _skipped = virt.filter_urls_by_skip_list(list(rows["url"]), skip_list)
        if urls:
            groups[f"{prefix}/{institution}_{model}/{experiment}"] = urls
    return groups


# ---------------------------------------------------------------------------
# reading a file's global attributes
# ---------------------------------------------------------------------------

_NC3_DIMENSION, _NC3_ATTRIBUTE = 10, 12
# NetCDF classic external types: (struct/numpy code, size in bytes)
_NC3_TYPES = {1: ("b", 1), 2: ("c", 1), 3: ("h", 2), 4: ("i", 4), 5: ("f", 4), 6: ("d", 8)}


def _read_netcdf3_global_attrs(f) -> dict[str, Any]:
    """The global attributes in the header of a NetCDF classic (CDF-1/CDF-2) file.

    Reads the header up to the end of the attribute list and nothing else. Values are
    decoded as ``xarray.open_dataset(engine="scipy")`` gives them, which is what the
    build takes for a NetCDF3 file: text as str, a single number as a numpy scalar,
    several as an array.
    """
    def read(n: int) -> bytes:
        data = f.read(n)
        if len(data) != n:
            raise ValueError("NetCDF3 header ends early")
        return data

    def read_int() -> int:
        return struct.unpack(">i", read(4))[0]

    def read_name() -> str:
        n = read_int()
        name = read(n)
        read(-n % 4)
        return name.decode("latin1")

    magic = read(4)
    if magic[:3] != b"CDF" or magic[3] not in (1, 2):
        raise ValueError(f"not a NetCDF classic file (starts with {magic!r})")
    read(4)  # number of records

    tag, count = read_int(), read_int()
    if tag not in (0, _NC3_DIMENSION):
        raise ValueError("unexpected NetCDF3 header (dimension list)")
    for _ in range(count):
        read_name()
        read(4)

    tag, count = read_int(), read_int()
    if tag not in (0, _NC3_ATTRIBUTE):
        raise ValueError("unexpected NetCDF3 header (attribute list)")
    attrs: dict[str, Any] = {}
    for _ in range(count):
        name = read_name()
        code, size = _NC3_TYPES[read_int()]
        n = read_int() * size
        raw = read(n)
        read(-n % 4)
        if code == "c":
            attrs[name] = raw.rstrip(b"\x00").decode("utf-8", "replace")
        else:
            values = np.frombuffer(raw, dtype=f">{code}")
            attrs[name] = values[0] if values.shape == (1,) else values
    return attrs


def _read_hdf5_global_attrs(f) -> dict[str, Any]:
    """The root group's attributes of a NetCDF4/HDF5 file, decoded by the function the
    build's ``HDFParser`` uses (a private one: the parity test guards an upgrade)."""
    import h5py
    from virtualizarr.parsers.hdf.hdf import _extract_attrs

    with h5py.File(f, "r") as h5:
        return _extract_attrs(h5)


def read_global_attrs(url: str) -> dict[str, Any]:
    """The global attributes of one source file as plain Python, read from its header.

    Gives what ``combine_source_attrs`` sees in the build for the same file, without
    opening the variables. S3 URLs are read anonymously with range requests.
    """
    options: dict[str, Any] = {}
    if url.startswith("s3://"):
        options = {"anon": True, "config_kwargs": {
            "connect_timeout": READ_TIMEOUT_S, "read_timeout": READ_TIMEOUT_S,
            "retries": {"max_attempts": READ_RETRIES},
        }}
    fs, path = fsspec.core.url_to_fs(url, **options)
    with fs.open(path, "rb", block_size=64 * 1024, cache_type="blockcache") as f:
        magic = f.read(4)
        f.seek(0)
        attrs = _read_netcdf3_global_attrs(f) if magic[:3] == b"CDF" else _read_hdf5_global_attrs(f)
    return plain_attrs(attrs)


def load_attrs_cache(path: str | None) -> dict[str, dict]:
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)["files"]


def save_attrs_cache(path: str | None, attrs_by_url: dict[str, dict]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump({"files": dict(sorted(attrs_by_url.items()))}, f)
    os.replace(tmp, path)


def read_all_attrs(urls, cache_path: str | None = None, threads: int = 12,
                   reader: Callable[[str], dict] = read_global_attrs) -> tuple[dict[str, dict], dict[str, str], dict]:
    """Read each file's global attributes once.

    Returns ``(attributes by URL, error by URL, stats)``. Files in the cache are not
    read again; files that fail are not cached.
    """
    urls = sorted(set(urls))
    cached = load_attrs_cache(cache_path)
    attrs_by_url = {u: cached[u] for u in urls if u in cached}
    todo = [u for u in urls if u not in attrs_by_url]
    errors: dict[str, str] = {}
    start = time.time()
    try:
        if todo:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                futures = {pool.submit(reader, u): u for u in todo}
                for i, future in enumerate(as_completed(futures), 1):
                    url = futures[future]
                    try:
                        attrs_by_url[url] = cached[url] = future.result()
                    except Exception as e:  # noqa: BLE001 - reported per file
                        errors[url] = f"{type(e).__name__}: {e}"
                    if i % 500 == 0 or i == len(todo):
                        print(f"  read {i}/{len(todo)} files ({time.time() - start:.0f}s)", file=sys.stderr)
    finally:
        if todo:
            save_attrs_cache(cache_path, cached)
    stats = {
        "needed": len(urls),
        "from_cache": len(urls) - len(todo),
        "read": len(todo) - len(errors),
        "failed": len(errors),
        "seconds": round(time.time() - start, 1),
    }
    return attrs_by_url, errors, stats


# ---------------------------------------------------------------------------
# planning and applying
# ---------------------------------------------------------------------------

def build_plan(store_groups: dict[str, dict[str, dict]], files_df, skip_list: set,
               cache_path: str | None = None, threads: int = 12,
               reader: Callable[[str], dict] = read_global_attrs) -> dict[str, Any]:
    """What to add to each group, and the report that goes with it. Reads the source
    files but not the store (``store_groups`` comes from :func:`list_store_groups`)."""
    files_by_type = {st: group_files(files_df, st, skip_list) for st in store_groups}
    needed = {
        url
        for st, groups in store_groups.items()
        for path in groups
        for url in files_by_type[st].get(path, ())
    }
    attrs_by_url, errors, read_stats = read_all_attrs(needed, cache_path, threads, reader)

    plan: dict[str, Any] = {"groups": {}, "store_types": {}, "files": dict(read_stats, errors=errors)}
    all_conflicts: Counter = Counter()
    for st, groups in store_groups.items():
        conflicts: Counter = Counter()
        summary = {
            "groups": len(groups),
            "groups_to_change": 0,
            "groups_without_source_files": [],
            "groups_with_unreadable_files": [],
            "groups_in_index_not_in_store": sorted(set(files_by_type[st]) - set(groups)),
            "groups_without_institution_or_contact": {},
        }
        for path, existing in groups.items():
            urls = files_by_type[st].get(path)
            if not urls:
                summary["groups_without_source_files"].append(path)
                continue
            if any(u in errors for u in urls):
                summary["groups_with_unreadable_files"].append(path)
                continue
            per_file = [attrs_by_url[u] for u in urls]
            # the function the build calls, so a rebuilt group gets the same attributes
            combined = virt._group_source_attrs(urls, per_file)
            add = {k: v for k, v in combined.items() if k not in existing}
            dropped = conflicting_source_keys(per_file)
            conflicts.update(dropped)
            entry = {
                "files": len(urls),
                "add": add,
                # already on the group with another value: left as it is
                "kept_existing": sorted(k for k, v in combined.items() if k in existing and existing[k] != v),
                "dropped_for_conflict": dropped,
            }
            plan["groups"][path] = entry
            summary["groups_to_change"] += bool(add)
            missing = [k for k in EXPECTED_KEYS if k not in existing and k not in add]
            if missing:
                summary["groups_without_institution_or_contact"][path] = missing
        summary["keys_dropped_for_conflict"] = dict(sorted(conflicts.items()))
        all_conflicts.update(conflicts)
        plan["store_types"][st] = summary
    plan["keys_dropped_for_conflict"] = dict(sorted(all_conflicts.items()))
    plan["groups_to_change"] = sum(s["groups_to_change"] for s in plan["store_types"].values())
    return plan


def apply_plan(root: zarr.Group, plan: dict[str, Any]) -> int:
    """Add the planned attributes; existing ones are left alone. Returns the groups changed."""
    changed = 0
    for path, entry in plan["groups"].items():
        if entry["add"]:
            root[path].attrs.update(entry["add"])
            changed += 1
    return changed


def git_sha() -> str:
    """The commit of this checkout, with ``-dirty`` if it has uncommitted changes."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _branch_tip(repo: Any, branch: str) -> str | None:
    try:
        return repo.lookup_branch(branch)
    except KeyError:  # icechunk.RefNotFoundError
        return None


def run(repo: Any, files_df, *, apply: bool, branch: str | None = None, skip_list: set | None = None,
        cache_path: str | None = None, threads: int = 12,
        reader: Callable[[str], dict] = read_global_attrs) -> dict[str, Any]:
    """Plan the change and, with ``apply``, commit it once on ``branch``.

    A dry run reads ``branch`` if it exists, else ``main``. ``apply`` needs a branch
    other than ``main``; it is created from the current ``main`` if absent. Nothing is
    committed (and no branch created) when there is nothing to add.
    """
    if apply and (not branch or branch == "main"):
        raise ValueError("--apply writes to a side branch: give --branch NAME, not main")
    if skip_list is None:
        skip_list = virt.load_skip_list()

    main_snapshot = repo.lookup_branch("main")
    branch_tip = _branch_tip(repo, branch) if branch else None
    read_branch = branch if branch_tip else "main"
    session = repo.readonly_session(branch=read_branch)
    store_groups = _with_timeout(
        "listing the store's groups",
        lambda: list_store_groups(zarr.open_group(session.store, mode="r")),
    )
    plan = build_plan(store_groups, files_df, skip_list, cache_path, threads, reader)
    plan["main_snapshot"] = main_snapshot
    plan["read_branch"] = read_branch
    plan["read_snapshot"] = branch_tip or main_snapshot

    if not apply:
        return plan
    errors = plan["files"]["errors"]
    if errors:
        raise RuntimeError(
            f"{len(errors)} source files could not be read (first: {sorted(errors)[0]}: "
            f"{errors[sorted(errors)[0]]}); nothing was written. Run again: files already read are cached."
        )
    if not plan["groups_to_change"]:
        return plan

    if branch_tip is None:
        repo.create_branch(branch, main_snapshot)

    def write() -> str:
        session = repo.writable_session(branch)
        changed = apply_plan(zarr.open_group(session.store, mode="r+"), plan)
        return session.commit(COMMIT_MESSAGE, metadata={
            "script": SCRIPT_NAME,
            "ismip_indexing_git_sha": git_sha(),
            "groups_changed": changed,
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        })

    plan["branch"] = branch
    plan["snapshot"] = _with_timeout(f"writing and committing on {branch}", write)
    return plan


def promote(repo: Any, branch: str) -> dict[str, Any]:
    """Move ``main`` to the tip of ``branch`` and delete ``branch``.

    Refuses unless every commit ``branch`` has ahead of ``main`` was made by this
    script, i.e. ``main`` is still at the snapshot the branch was created from. The move
    itself is conditional on ``main`` still being at that snapshot.
    """
    if not branch or branch == "main":
        raise ValueError("--promote needs --branch NAME, not main")
    main_snapshot = repo.lookup_branch("main")
    tip = repo.lookup_branch(branch)
    result = {"main_before": main_snapshot, "branch": branch, "branch_tip": tip, "promoted": False}

    ahead = 0
    for snapshot in repo.ancestry(branch=branch):
        if snapshot.id == main_snapshot:
            break
        if (snapshot.metadata or {}).get("script") != SCRIPT_NAME:
            raise RuntimeError(
                f"main ({main_snapshot}) is not the snapshot {branch} was created from: "
                f"walking back from {branch} reached {snapshot.id} ({snapshot.message!r}), which this "
                "script did not write, before reaching main. main has moved; nothing was changed."
            )
        ahead += 1
    else:
        raise RuntimeError(f"main ({main_snapshot}) is not an ancestor of {branch}; nothing was changed.")

    if ahead:
        # compare-and-set: fails if main moved since it was looked up above
        repo.reset_branch("main", tip, from_snapshot_id=main_snapshot)
        result["promoted"] = True
    repo.delete_branch(branch)
    result["main_after"] = repo.lookup_branch("main")
    result["commits_promoted"] = ahead
    return result


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def format_report(plan: dict[str, Any]) -> str:
    lines = [f"Read {plan['read_branch']} at {plan['read_snapshot']} (main at {plan['main_snapshot']})"]
    files = plan["files"]
    lines.append(
        f"Source files: {files['needed']} needed, {files['from_cache']} from the cache, "
        f"{files['read']} read in {files['seconds']}s, {files['failed']} could not be read"
    )
    for url, error in sorted(files["errors"].items()):
        lines.append(f"  UNREADABLE {url}: {error}")
    for st, s in plan["store_types"].items():
        lines.append(f"\n{st}: {s['groups_to_change']} of {s['groups']} groups get new attributes")
        for key, label in (
            ("groups_without_source_files", "groups with no source files in the index (left alone)"),
            ("groups_with_unreadable_files", "groups with unreadable files (left alone)"),
        ):
            if s[key]:
                lines.append(f"  {label}: {len(s[key])}")
                lines.extend(f"    {p}" for p in s[key])
        if s["groups_in_index_not_in_store"]:
            lines.append(f"  groups in the file index that the store lacks: {len(s['groups_in_index_not_in_store'])}")
        without = s["groups_without_institution_or_contact"]
        lines.append(f"  groups left without institution or contact: {len(without)}")
        lines.extend(f"    {p} (no {', '.join(missing)})" for p, missing in without.items())
        dropped = s["keys_dropped_for_conflict"]
        lines.append("  keys dropped because the files disagree (groups): "
                     + (", ".join(f"{k} ({n})" for k, n in dropped.items()) or "none"))
    kept = sum(bool(e["kept_existing"]) for e in plan["groups"].values())
    if kept:
        lines.append(f"\n{kept} groups already have an attribute with another value; those were left as they are")
    lines.append(f"\nTotal: {plan['groups_to_change']} groups get new attributes")
    if "snapshot" in plan:
        lines.append(f"Committed on {plan['branch']}: {plan['snapshot']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="read-only report; anonymous access")
    mode.add_argument("--apply", action="store_true",
                      help="write the attributes in one commit on --branch (created from main if absent)")
    mode.add_argument("--promote", action="store_true",
                      help="move main to the tip of --branch if main has not moved since, then delete the branch")
    ap.add_argument("--branch", help="side branch for --apply and --promote (never main); "
                                     "with --dry-run, report against this branch if it exists")
    ap.add_argument("--write-creds", help="source.coop sc_creds.json (with --apply and --promote)")
    ap.add_argument("--store-prefix", default=DEFAULT_STORE_PREFIX,
                    help=f"bucket prefix of the Icechunk repository (default {DEFAULT_STORE_PREFIX})")
    ap.add_argument("--local-storage", metavar="PATH",
                    help="run against a local Icechunk repository instead (tests, trial runs)")
    ap.add_argument("--attrs-cache", metavar="FILE", default=DEFAULT_ATTRS_CACHE,
                    help=f"JSON cache of the per-file global attributes (default {DEFAULT_ATTRS_CACHE})")
    ap.add_argument("--report", metavar="FILE", help="also write the full report (every group) as JSON")
    ap.add_argument("--threads", type=int, default=12, help="files read at once (default 12)")
    args = ap.parse_args(argv)

    writing = args.apply or args.promote
    if writing:
        if not args.branch or args.branch == "main":
            ap.error("--apply and --promote need --branch NAME (not main)")
        if not args.write_creds and not args.local_storage:
            ap.error("--apply and --promote need --write-creds (or --local-storage)")

    repo = _with_timeout("opening the repository", lambda: open_repo(
        args.store_prefix, args.write_creds if writing else None, args.local_storage))

    if args.promote:
        result = _with_timeout(f"promoting {args.branch}", lambda: promote(repo, args.branch))
        if result["promoted"]:
            print(f"main moved from {result['main_before']} to {result['main_after']} "
                  f"({result['commits_promoted']} commit); branch {args.branch} deleted.")
            print(f"To undo: reset main to {result['main_before']}.")
        else:
            print(f"{args.branch} had nothing ahead of main ({result['main_before']}); branch deleted, main unchanged.")
        return 0

    files_df = ismip6_helper.build_file_index()
    plan = run(repo, files_df, apply=args.apply, branch=args.branch,
               cache_path=args.attrs_cache, threads=args.threads)
    print(format_report(plan))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(plan, f, indent=1)
    if args.apply and "snapshot" not in plan:
        print("Nothing to add; no commit was made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
