"""Offline tests for the fallback price providers (no network)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

import providers


class TestPeriodStart:

    def test_one_year(self):
        assert providers.period_start("1y", today=date(2024, 6, 15)) == date(2023, 6, 16)

    def test_six_months(self):
        assert providers.period_start("6mo", today=date(2024, 6, 15)) == date(2024, 6, 15) - timedelta(days=182)

    def test_ytd(self):
        assert providers.period_start("ytd", today=date(2024, 6, 15)) == date(2024, 1, 1)

    def test_max_is_none(self):
        assert providers.period_start("max") is None

    def test_unknown_is_none(self):
        assert providers.period_start("banana") is None


class TestSymbolMapping:

    def test_us_equity_gets_suffix(self):
        assert providers.stooq_symbol("AAPL") == "aapl.us"

    def test_index_remapped(self):
        assert providers.stooq_symbol("^GSPC") == "^spx"

    def test_unknown_index_lowercased(self):
        assert providers.stooq_symbol("^ABC") == "^abc"

    def test_already_suffixed_untouched(self):
        assert providers.stooq_symbol("BMW.DE") == "bmw.de"


class TestIntervalMapping:

    def test_daily(self):
        assert providers.stooq_interval("1d") == "d"

    def test_weekly(self):
        assert providers.stooq_interval("1wk") == "w"

    def test_intraday_unsupported(self):
        assert providers.stooq_interval("1h") is None

    def test_default_when_missing(self):
        assert providers.stooq_interval("") == "d"


class TestParseCsv:

    SAMPLE = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,10.0,11.0,9.5,10.5,1000\n"
        "2024-01-03,10.5,12.0,10.2,11.8,1500\n"
        "2024-01-04,11.8,12.5,11.0,12.1,1300\n"
    )

    def test_parses_ohlcv(self):
        df = providers.parse_stooq_csv(self.SAMPLE)
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(df) == 3
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df["Close"].iloc[-1] == pytest.approx(12.1)

    def test_start_filter(self):
        df = providers.parse_stooq_csv(self.SAMPLE, start=date(2024, 1, 3))
        assert len(df) == 2
        assert df.index[0] == pd.Timestamp("2024-01-03")

    def test_index_is_sorted(self):
        shuffled = (
            "Date,Open,High,Low,Close,Volume\n"
            "2024-01-04,11.8,12.5,11.0,12.1,1300\n"
            "2024-01-02,10.0,11.0,9.5,10.5,1000\n"
        )
        df = providers.parse_stooq_csv(shuffled)
        assert df.index.is_monotonic_increasing

    def test_na_body_returns_empty(self):
        # Stooq returns 'N/A' for unknown symbols
        assert providers.parse_stooq_csv("N/A\n").empty

    def test_empty_string_returns_empty(self):
        assert providers.parse_stooq_csv("").empty

    def test_matches_yfinance_column_shape(self):
        """Downstream analyzers index df['Close'] etc. — columns must line up."""
        df = providers.parse_stooq_csv(self.SAMPLE)
        for col in ("Open", "High", "Low", "Close", "Volume"):
            assert col in df.columns

    def test_js_challenge_html_returns_empty(self):
        html = ('<!DOCTYPE html><html><head></head><body><noscript>This site '
                'requires JavaScript to verify your browser.</noscript></body></html>')
        assert providers.parse_stooq_csv(html).empty


class TestFallbackChain:

    def _frame(self):
        return providers.parse_stooq_csv(TestParseCsv.SAMPLE)

    def test_returns_first_non_empty(self):
        class Empty:
            name = "empty"
            def get_history(self, *a):
                return pd.DataFrame()

        good_frame = self._frame()

        class Good:
            name = "good"
            def get_history(self, *a):
                return good_frame

        out = providers.fallback_history("X", chain=[Empty(), Good()])
        assert len(out) == 3

    def test_skips_raising_provider(self):
        class Boom:
            name = "boom"
            def get_history(self, *a):
                raise RuntimeError("down")

        good_frame = self._frame()

        class Good:
            name = "good"
            def get_history(self, *a):
                return good_frame

        out = providers.fallback_history("X", chain=[Boom(), Good()])
        assert len(out) == 3

    def test_all_empty_returns_empty(self):
        class Empty:
            name = "e"
            def get_history(self, *a):
                return pd.DataFrame()

        assert providers.fallback_history("X", chain=[Empty()]).empty
