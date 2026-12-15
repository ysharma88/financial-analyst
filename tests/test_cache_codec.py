"""Offline tests for cache.py: type-tagged JSON codec and storage (no network).

Uses a throwaway database so the real cache is never touched. Covers round-trips
for the payload types the app caches, refusal of non-project classes, refusal of
hostile payloads (without importing anything), and old-format rows reading as a miss.
Run: .venv/bin/python tests/test_cache_codec.py
"""
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cache as C  # noqa: E402
from dcf_model import DCFResult  # noqa: E402  (a project dataclass)

C._DB_PATH = os.path.join(tempfile.mkdtemp(prefix="cache_codec_"), "t.db")


def _rt(value):
    return C._loads(C._dumps(value))


def _raw_daily(ticker, data_type, blob):
    con = C._conn()
    con.execute("INSERT OR REPLACE INTO cache (ticker, data_type, date_str, payload) "
                "VALUES (?, ?, ?, ?)", (ticker, data_type, date.today().isoformat(), blob))
    con.commit()
    con.close()


def test_frame_with_datetime_columns_and_nan_roundtrips():
    df = pd.DataFrame({"2025-01-01": [1.0, np.nan], "2024-01-01": [3.0, 4.0]},
                      index=["Total Revenue", "Interest Expense"])
    df.columns = pd.to_datetime(df.columns)
    pd.testing.assert_frame_equal(_rt(df), df)
    print("ok  test_frame_with_datetime_columns_and_nan_roundtrips")


def test_series_with_datetime_index_roundtrips():
    s = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2025-01-01", "2025-01-02"]), name="Close")
    pd.testing.assert_series_equal(_rt(s), s)
    print("ok  test_series_with_datetime_index_roundtrips")


def test_scalars_arrays_and_containers_roundtrip():
    assert _rt(np.float64(1.5)) == 1.5
    assert isinstance(_rt(np.int64(3)), int)
    np.testing.assert_array_equal(_rt(np.array([1.0, 2.0])), np.array([1.0, 2.0]))
    assert _rt({(0.1, 0.02): 5.0, "k": [1, None]}) == {(0.1, 0.02): 5.0, "k": [1, None]}
    assert _rt({1, 2}) == {1, 2}
    assert _rt(frozenset({"a"})) == frozenset({"a"})
    assert _rt(b"raw") == b"raw"
    assert _rt(1 + 2j) == 1 + 2j
    assert _rt(date(2025, 1, 1)) == date(2025, 1, 1)
    assert _rt(datetime(2025, 1, 1, 9, 30)) == datetime(2025, 1, 1, 9, 30)
    assert math.isnan(_rt(float("nan")))
    assert _rt(float("inf")) == float("inf")
    print("ok  test_scalars_arrays_and_containers_roundtrip")


def test_tz_aware_timestamp_keeps_the_instant():
    ts = pd.Timestamp("2025-01-01T12:00", tz="America/New_York")
    assert _rt(ts) == ts
    print("ok  test_tz_aware_timestamp_keeps_the_instant")


def test_project_dataclass_roundtrips_with_tuple_keys():
    res = DCFResult(intrinsic_value=10.0, sensitivity={(0.1, 0.02): 5.0})
    out = _rt(res)
    assert isinstance(out, DCFResult)
    assert out == res
    print("ok  test_project_dataclass_roundtrips_with_tuple_keys")


def test_non_project_classes_are_refused_not_cached():
    class Foo:
        pass

    @dataclass
    class Local:          # defined in this test module, not a project module
        x: int = 1

    for bad in (Foo(), Local()):
        try:
            C._dumps(bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f"{type(bad).__name__} should not encode")
    C.set("TSTX", "foo", Foo())
    assert C.get("TSTX", "foo") is None
    print("ok  test_non_project_classes_are_refused_not_cached")


def test_daily_and_ttl_storage_roundtrip():
    res = DCFResult(intrinsic_value=12.5, sensitivity={(0.09, 0.02): 7.0})
    C.set("tst", "dcf", res)
    assert C.get("TST", "dcf") == res
    C.set_ttl("tst", "dcf_ttl", res)
    assert C.get_ttl("TST", "dcf_ttl", 3600) == res
    assert C.get_age_seconds("TST", "dcf_ttl") is not None
    print("ok  test_daily_and_ttl_storage_roundtrip")


def test_history_frame_across_dst_keeps_index_zone_and_int_dtypes():
    # Shaped like yfinance history(): a tz-aware index spanning a DST change
    # (2025-03-09), an int Volume column and float price columns.
    raw = pd.date_range("2025-03-07", "2025-03-12", freq="D", tz="America/New_York")
    idx = pd.DatetimeIndex(list(raw), name="Date")
    df = pd.DataFrame({
        "Open": np.arange(len(idx)) * 1.0 + 100.0,
        "Volume": np.arange(len(idx), dtype="int64") * 1000,
        "Dividends": 0.0, "Stock Splits": 0.0,
    }, index=idx)
    out = _rt(df)
    pd.testing.assert_frame_equal(out, df)
    assert out["Volume"].dtype == df["Volume"].dtype, out["Volume"].dtype
    assert str(out.index.tz) == "America/New_York"
    print("ok  test_history_frame_across_dst_keeps_index_zone_and_int_dtypes")


def test_hostile_payloads_are_refused_without_importing_anything():
    hostile = {
        "os_system": {"__t": "dc", "cls": "os:system", "fields": {}},
        "unloaded": {"__t": "dc", "cls": "zz_not_loaded_module:Thing", "fields": {}},
        "function": {"__t": "dc", "cls": "cache:get", "fields": {}},
        "extra_field": {"__t": "dc", "cls": "dcf_model:DCFResult",
                        "fields": {"evil": 1}},
        "unknown_tag": {"__t": "exec", "v": "x"},
    }
    for key, payload in hostile.items():
        _raw_daily("HOSTILE", key, json.dumps(payload).encode("utf-8"))
        assert C.get("HOSTILE", key) is None, key
    assert "zz_not_loaded_module" not in sys.modules
    print("ok  test_hostile_payloads_are_refused_without_importing_anything")


def test_old_binary_format_row_reads_as_a_miss():
    _raw_daily("LEGACY", "info", b"\x80\x05K\x01.")   # not valid UTF-8 JSON
    assert C.get("LEGACY", "info") is None
    # and is replaced cleanly on the next write
    C.set("LEGACY", "info", {"ok": True})
    assert C.get("LEGACY", "info") == {"ok": True}
    print("ok  test_old_binary_format_row_reads_as_a_miss")


if __name__ == "__main__":
    test_frame_with_datetime_columns_and_nan_roundtrips()
    test_series_with_datetime_index_roundtrips()
    test_scalars_arrays_and_containers_roundtrip()
    test_tz_aware_timestamp_keeps_the_instant()
    test_history_frame_across_dst_keeps_index_zone_and_int_dtypes()
    test_project_dataclass_roundtrips_with_tuple_keys()
    test_non_project_classes_are_refused_not_cached()
    test_daily_and_ttl_storage_roundtrip()
    test_hostile_payloads_are_refused_without_importing_anything()
    test_old_binary_format_row_reads_as_a_miss()
    print("all cache codec tests passed")
