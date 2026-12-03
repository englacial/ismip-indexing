"""Reducing the global attributes of a group's source files to the group's attributes."""

import itertools
import json

import numpy as np
import pytest

import ismip6_helper
from ismip6_helper.dataset_attrs import (
    PROTECTED_KEYS,
    combine_source_attrs,
    conflicting_source_keys,
    plain_attr_value,
    plain_attrs,
)

WHO = dict(region="AIS", institution="JPL1", model="ISSM", experiment="exp05")
TITLE = "ISMIP6 Antarctic ice sheet projections: JPL1 ISSM exp05"

TEMPLATE = {
    "Conventions": "CF-1.6",
    "title": "ISMIP6 Projections Greenland model output",
    "institution": "Jet Propulsion Laboratory",
    "source": "ISSM",
    "references": "https://www.climate-cryosphere.org/wiki/index.php?title=ISMIP6",
    "contact": "someone@example.org",
    "comment": "none",
}


def test_exported_from_the_package():
    assert ismip6_helper.combine_source_attrs is combine_source_attrs


def test_keys_all_files_agree_on_are_kept():
    out = combine_source_attrs([dict(TEMPLATE), dict(TEMPLATE), dict(TEMPLATE)], **WHO)
    for key in ("Conventions", "institution", "source", "references", "contact", "comment"):
        assert out[key] == TEMPLATE[key]


def test_conflicting_keys_are_dropped():
    files = [
        {"institution": "JPL", "Variable": "lithk", "Date": "01-Jan-2020"},
        {"institution": "JPL", "Variable": "acabf", "Date": "02-Jan-2020"},
    ]
    out = combine_source_attrs(files, **WHO)
    assert out == {"title": TITLE, "institution": "JPL"}
    assert conflicting_source_keys(files) == ["Date", "Variable"]


def test_key_in_only_some_files_is_kept_if_those_agree():
    files = [{"institution": "JPL", "author": "A"}, {"institution": "JPL"}, {"institution": "JPL", "author": "A"}]
    assert combine_source_attrs(files, **WHO)["author"] == "A"
    files[2]["author"] = "B"
    assert "author" not in combine_source_attrs(files, **WHO)


def test_underscore_keys_are_left_out():
    out = combine_source_attrs([{"_NCProperties": "version=2", "_nc3_strict": 1, "contact": "c"}], **WHO)
    assert out == {"title": TITLE, "contact": "c"}


def test_protected_keys_are_never_returned():
    files = [dict({key: "from the file" for key in PROTECTED_KEYS}, contact="c")]
    out = combine_source_attrs(files, **WHO)
    assert not PROTECTED_KEYS & set(out)
    assert PROTECTED_KEYS == {"grid_mapping", "coordinates", "omitted_variables", "_annotation_complete"}
    assert conflicting_source_keys([{"grid_mapping": "a"}, {"grid_mapping": "b"}]) == []


def test_numpy_and_bytes_become_plain_python():
    files = [{
        "i": np.int32(3),
        "f": np.float64(1.5),
        "b": np.bool_(True),
        "arr": np.array([1.0, 2.0], dtype="f4"),
        "ints": np.array([1, 2], dtype="i2"),
        "raw": b"text",
        "npbytes": np.bytes_(b"more"),
        "strs": np.array(["a", "b"]),
        "nested": (np.int8(1), [np.float32(0.5)]),
    }]
    out = combine_source_attrs(files, **WHO)
    assert out["i"] == 3 and type(out["i"]) is int
    assert out["f"] == 1.5 and type(out["f"]) is float
    assert out["b"] is True
    assert out["arr"] == [1.0, 2.0] and all(type(v) is float for v in out["arr"])
    assert out["ints"] == [1, 2] and all(type(v) is int for v in out["ints"])
    assert out["raw"] == "text" and out["npbytes"] == "more"
    assert out["strs"] == ["a", "b"]
    assert out["nested"] == [1, [0.5]]
    json.dumps(out)  # serializable


def test_plain_conversion_is_idempotent_and_survives_json():
    attrs = {"a": np.array([np.nan, 1.0]), "b": np.float32(0.1), "c": b"x", 5: "non-str key"}
    once = plain_attrs(attrs)
    assert json.dumps(plain_attrs(once)) == json.dumps(once)
    assert json.dumps(plain_attrs(json.loads(json.dumps(once)))) == json.dumps(once)
    assert "5" in once
    assert plain_attr_value(object) == str(object)


def test_equal_values_of_different_numpy_types_agree():
    files = [{"n": np.int32(3), "nan": np.float64("nan")}, {"n": 3, "nan": float("nan")}]
    out = combine_source_attrs(files, **WHO)
    assert out["n"] == 3
    assert np.isnan(out["nan"])


def test_title_is_synthesized_and_the_source_title_kept_aside():
    out = combine_source_attrs([dict(TEMPLATE)], **WHO)
    assert out["title"] == TITLE
    assert out["source_title"] == "ISMIP6 Projections Greenland model output"


def test_title_without_a_source_title():
    out = combine_source_attrs([{"info": "BISICLES"}], **WHO)
    assert out == {"title": TITLE, "info": "BISICLES"}
    assert combine_source_attrs([], **WHO) == {"title": TITLE}


def test_conflicting_source_titles_leave_no_source_title():
    out = combine_source_attrs([{"title": "a"}, {"title": "b"}], **WHO)
    assert out == {"title": TITLE}


def test_moved_title_wins_over_a_source_title_in_the_file():
    out = combine_source_attrs([{"title": "the title", "source_title": "other"}], **WHO)
    assert out["source_title"] == "the title"


def test_title_names_the_ice_sheet_and_keeps_underscores():
    out = combine_source_attrs([], region="GrIS", institution="ILTS_PIK", model="SICOPOLIS1", experiment="ctrl_proj_std")
    assert out["title"] == "ISMIP6 Greenland ice sheet projections: ILTS_PIK SICOPOLIS1 ctrl_proj_std"
    with pytest.raises(ValueError):
        combine_source_attrs([], region="GIS", institution="A", model="B", experiment="c")


def test_result_does_not_depend_on_file_order():
    files = [
        {"b": 1, "a": "x", "title": "t", "only_here": np.int64(2)},
        {"a": "x", "b": 1, "title": "t", "z": "conflict 1"},
        {"z": "conflict 2", "a": "x"},
    ]
    results = [combine_source_attrs(list(p), **WHO) for p in itertools.permutations(files)]
    first = results[0]
    assert list(first) == ["title", "a", "b", "only_here", "source_title"]
    for other in results[1:]:
        assert list(other.items()) == list(first.items())


def test_input_is_not_modified():
    files = [{"title": "t", "arr": np.array([1, 2])}]
    combine_source_attrs(files, **WHO)
    assert list(files[0]) == ["title", "arr"] and isinstance(files[0]["arr"], np.ndarray)
