"""
Group attributes taken from the global attributes of the source NetCDF files.

A group of the virtual store is built from about twenty source files, one per variable.
Each file carries global attributes (``title``, ``institution``, ``contact``,
``references``, ...) that say who produced the simulation. Merging the files into one
dataset drops them, so :func:`combine_source_attrs` reduces the per-file attributes to
the set the group can state as a whole.

Only the standard library and numpy are used, so the module imports in the Lambda image.
"""

import json
from typing import Any, Iterable, Mapping

import numpy as np

# Group attributes the pipeline writes itself. They are never taken from a source file.
PROTECTED_KEYS = frozenset({'grid_mapping', 'coordinates', 'omitted_variables', '_annotation_complete'})

# Where a source file's own ``title`` goes: ``title`` itself is replaced, see
# :func:`combine_source_attrs`.
SOURCE_TITLE_KEY = 'source_title'

# Ice sheet name used in the title, by the region codes of ``grid_utils``.
REGION_NAMES = {'AIS': 'Antarctic', 'GrIS': 'Greenland'}


def plain_attr_value(value: Any) -> Any:
    """Convert an attribute value to plain Python (str, int, float, bool, None, list, dict).

    numpy scalars and arrays become Python scalars and lists, bytes become str. The
    result is JSON-serializable, and converting it again returns it unchanged.
    """
    if isinstance(value, np.ndarray):
        return plain_attr_value(value.tolist())
    if isinstance(value, np.generic):
        return plain_attr_value(value.item())
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode('utf-8', 'replace')
    if isinstance(value, (list, tuple)):
        return [plain_attr_value(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): plain_attr_value(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def plain_attrs(attrs: Mapping) -> dict:
    """The attributes of one file as plain Python, keys as str."""
    return {str(k): plain_attr_value(v) for k, v in attrs.items()}


def _fingerprint(value: Any) -> str:
    """A string equal for equal plain values (NaN equals NaN, 1 differs from 1.0)."""
    return json.dumps(value, sort_keys=True)


def _values_by_key(per_file_attrs: Iterable[Mapping]) -> dict:
    """{key: {fingerprint: plain value}} over all files, without excluded keys."""
    values: dict = {}
    for attrs in per_file_attrs:
        for key, value in plain_attrs(attrs).items():
            if key.startswith('_') or key in PROTECTED_KEYS:
                continue
            values.setdefault(key, {})[_fingerprint(value)] = value
    return values


def conflicting_source_keys(per_file_attrs: Iterable[Mapping]) -> list:
    """Sorted keys whose values differ between the files that carry them.

    These are the keys :func:`combine_source_attrs` drops.
    """
    return sorted(key for key, found in _values_by_key(per_file_attrs).items() if len(found) > 1)


def combine_source_attrs(per_file_attrs: Iterable[Mapping], *, region: str, institution: str,
                         model: str, experiment: str) -> dict:
    """Reduce the global attributes of a group's source files to the group's attributes.

    - A key is kept when every file that carries it has the same value, and dropped
      when the values conflict. A key present in only some files is kept if those agree.
    - Keys starting with ``_`` (``_NCProperties``, ``_nc3_strict``) are left out.
    - The keys in :data:`PROTECTED_KEYS` are never returned: the pipeline writes them.
    - Values are converted to plain Python, so the result is JSON-serializable.
    - ``title`` is always written by this function, e.g.
      ``"ISMIP6 Antarctic ice sheet projections: JPL1 ISSM exp05"``. The ISMIP6 template
      title is wrong for the Antarctic files (it names Greenland), so a source title
      that the files agree on is kept under ``source_title`` instead.

    The result does not depend on the order of the files: ``title`` comes first, the
    other keys follow in sorted order.

    Parameters
    ----------
    per_file_attrs : iterable of mappings
        The global attributes of each source file of the group.
    region : str
        'AIS' or 'GrIS'.
    institution, model, experiment : str
        As in the file index (``parse_ismip6_path``), used for the title.
    """
    if region not in REGION_NAMES:
        raise ValueError(f"region must be one of {sorted(REGION_NAMES)}, got {region!r}")

    agreed = {
        key: next(iter(found.values()))
        for key, found in _values_by_key(per_file_attrs).items()
        if len(found) == 1
    }
    # a file's own ``source_title`` would collide with the moved title; the moved one wins
    source_title = agreed.pop('title', None)
    if source_title is not None:
        agreed[SOURCE_TITLE_KEY] = source_title

    combined = {
        'title': f"ISMIP6 {REGION_NAMES[region]} ice sheet projections: {institution} {model} {experiment}"
    }
    for key in sorted(agreed):
        combined[key] = agreed[key]
    return combined
