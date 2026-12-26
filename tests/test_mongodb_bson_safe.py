# Ported from edde-api tests/test_mongodb_bson_safe.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Regression tests for MongoDBManager._to_bson_safe.

Guards the fix for final_output insertion failing with
'Invalid document: cannot encode object: np.int64(...)'. numpy/pandas scalars
from a DataFrame (row values, and _calculate_column_statistics' raw .sum()/
.nunique()) must be converted to native Python before insert.

No MongoDB required — _to_bson_safe is a pure staticmethod.
"""
from datetime import datetime

import bson
import numpy as np
import pandas as pd

from mongodb_utils import MongoDBManager

safe = MongoDBManager._to_bson_safe


def test_numpy_integer_becomes_python_int():
    out = safe(np.int64(0))
    assert out == 0 and type(out) is int


def test_numpy_float_becomes_python_float():
    out = safe(np.float64(1.5))
    assert out == 1.5 and type(out) is float


def test_numpy_nan_becomes_none():
    assert safe(np.float64("nan")) is None


def test_python_nan_becomes_none():
    assert safe(float("nan")) is None


def test_numpy_bool_becomes_python_bool():
    out = safe(np.bool_(True))
    assert out is True and type(out) is bool


def test_numpy_array_becomes_list():
    assert safe(np.array([1, 2, 3])) == [1, 2, 3]


def test_datetime_is_preserved():
    dt = datetime(2026, 7, 14, 5, 0, 0)
    assert safe(dt) is dt


def test_pandas_timestamp_becomes_datetime():
    out = safe(pd.Timestamp("2026-07-14T05:00:00"))
    assert isinstance(out, datetime) and not isinstance(out, pd.Timestamp)


def test_pandas_nat_becomes_none():
    assert safe(pd.NaT) is None


def test_nested_containers_are_converted():
    doc = {
        "final_data": [{"revision": np.int64(3), "conf": np.float64("nan")}],
        "stats": {"null_count": np.int64(0), "vals": np.array([1, 2])},
    }
    out = safe(doc)
    assert type(out["final_data"][0]["revision"]) is int
    assert out["final_data"][0]["revision"] == 3
    assert out["final_data"][0]["conf"] is None
    assert out["stats"]["null_count"] == 0
    assert out["stats"]["vals"] == [1, 2]


def test_full_document_is_bson_encodable():
    # Mirrors insert_batch_final_output's numpy-laden document structure.
    doc = {
        "_id": "abc",
        "processing_timestamp": datetime(2026, 7, 14, 5, 0, 0),
        "final_data": [{"revision": np.int64(0), "conf": np.float64("nan"), "date": pd.NaT}],
        "debug_info": {
            "null_counts": {"revision": np.int64(0)},
            "column_statistics": {
                "revision": {"null_count": np.int64(0), "unique_count": np.int64(2)}
            },
        },
    }
    bson.encode(safe(doc))  # must not raise
