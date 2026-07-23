"""Offline tests for the backtesting harness and recommendations store.

No network: price history is synthesised, and the recommendations store is
pointed at a temporary DB via the RECOMMENDATIONS_DB env var.
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pandas as pd
import pytest

import backtest as bt


# ---------------------------------------------------------------------------
# Pure metric functions
# ---------------------------------------------------------------------------

class TestMetrics:

    def test_total_return_compounds(self):
        assert bt.total_return([0.1, 0.1]) == pytest.approx(0.21)

    def test_total_return_empty(self):
        assert bt.total_return([]) == 0.0

    def test_cagr_one_year_of_monthly(self):
        # 12 periods of +0% → 0 CAGR
        assert bt.cagr([0.0] * 12, periods_per_year=12) == pytest.approx(0.0)

    def test_cagr_doubling_in_one_year(self):
        # one period return of +100% over a 1-period-per-year cadence → 100% CAGR
        assert bt.cagr([1.0], periods_per_year=1) == pytest.approx(1.0)

    def test_sharpe_zero_variance(self):
        assert bt.sharpe_ratio([0.01, 0.01, 0.01], periods_per_year=252) == 0.0

    def test_sharpe_positive(self):
        rng = np.random.default_rng(0)
        rets = list(rng.normal(0.001, 0.01, size=500))
        s = bt.sharpe_ratio(rets, periods_per_year=252)
        assert s > 0  # positive drift → positive Sharpe

    def test_sharpe_sign_matches_drift(self):
        pos = bt.sharpe_ratio([0.02, 0.01, 0.015, 0.02], periods_per_year=252)
        neg = bt.sharpe_ratio([-0.02, -0.01, -0.015, -0.02], periods_per_year=252)
        assert pos > 0 > neg

    def test_max_drawdown_known(self):
        # +10%, then -50% → equity 1.1 then 0.55; peak 1.1 → dd = 0.55/1.1 - 1 = -0.5
        assert bt.max_drawdown([0.1, -0.5]) == pytest.approx(-0.5)

    def test_max_drawdown_monotonic_up_is_zero(self):
        assert bt.max_drawdown([0.01, 0.02, 0.03]) == pytest.approx(0.0)

    def test_hit_rate_all_correct(self):
        assert bt.hit_rate([1, 1, -1], [0.02, 0.01, -0.03]) == pytest.approx(1.0)

    def test_hit_rate_excludes_flat(self):
        # middle position is flat → excluded from denominator
        assert bt.hit_rate([1, 0, 1], [0.02, -0.5, 0.03]) == pytest.approx(1.0)

    def test_hit_rate_none_when_all_flat(self):
        assert bt.hit_rate([0, 0], [0.1, -0.1]) is None

    def test_hit_rate_half(self):
        assert bt.hit_rate([1, 1], [0.02, -0.02]) == pytest.approx(0.5)

    def test_ic_perfect_positive(self):
        scores = [0.1, 0.2, 0.3, 0.4]
        fwd = [0.01, 0.02, 0.03, 0.04]
        assert bt.information_coefficient(scores, fwd) == pytest.approx(1.0)

    def test_ic_perfect_negative(self):
        scores = [0.1, 0.2, 0.3, 0.4]
        fwd = [0.04, 0.03, 0.02, 0.01]
        assert bt.information_coefficient(scores, fwd) == pytest.approx(-1.0)

    def test_ic_too_few_samples(self):
        assert bt.information_coefficient([0.1, 0.2], [0.01, 0.02]) is None


# ---------------------------------------------------------------------------
# Position mapping
# ---------------------------------------------------------------------------

class TestPositionMapping:

    def _cfg(self, **kw):
        base = dict(ticker="TEST", start="2020-01-01", end="2021-01-01")
        base.update(kw)
        return bt.BacktestConfig(**base)

    def test_binary_long(self):
        assert bt._position_from_score(0.5, self._cfg()) == 1.0

    def test_binary_flat_when_below_threshold(self):
        assert bt._position_from_score(0.1, self._cfg()) == 0.0

    def test_no_short_by_default(self):
        assert bt._position_from_score(-0.9, self._cfg()) == 0.0

    def test_short_when_allowed(self):
        assert bt._position_from_score(-0.9, self._cfg(allow_short=True)) == -1.0

    def test_scaled_clips_to_unit(self):
        assert bt._position_from_score(2.0, self._cfg(scaled=True)) == 1.0

    def test_scaled_long_only_floors_at_zero(self):
        assert bt._position_from_score(-0.5, self._cfg(scaled=True)) == 0.0


# ---------------------------------------------------------------------------
# End-to-end walk-forward on synthetic data
# ---------------------------------------------------------------------------

def _synthetic_history(n: int = 600, seed: int = 1) -> pd.DataFrame:
    """A trending series with noise so the technical analyzer has signal."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    drift = np.linspace(0, 0.6, n)
    noise = np.cumsum(rng.normal(0, 0.01, size=n))
    close = 100 * np.exp(drift + noise)
    high = close * (1 + rng.uniform(0, 0.01, size=n))
    low = close * (1 - rng.uniform(0, 0.01, size=n))
    vol = rng.integers(1_000_000, 5_000_000, size=n)
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


class TestWalkForward:

    def test_runs_and_is_pit_clean(self):
        hist = _synthetic_history()
        cfg = bt.BacktestConfig(
            ticker="SYN",
            start="2020-01-01",
            end="2021-06-01",
            rebalance_days=21,
        )
        res = bt.run_backtest(cfg, history=hist)
        assert res.error == ""
        assert res.n_periods > 0
        # every sample has a score and a realised forward return
        for s in res.samples:
            assert "score" in s and "forward_return" in s
        # benchmark total return is finite and plausible
        assert math.isfinite(res.benchmark_total_return)

    def test_insufficient_lookback_errors(self):
        # start immediately → not enough warmup rows for SMA_200
        hist = _synthetic_history(n=300)
        cfg = bt.BacktestConfig(ticker="SYN", start="2019-01-02", end="2019-06-01")
        res = bt.run_backtest(cfg, history=hist)
        assert res.error != ""

    def test_no_lookahead_score_uses_only_past(self):
        """Truncating future data must not change a past decision's score."""
        hist = _synthetic_history()
        cfg = bt.BacktestConfig(ticker="SYN", start="2020-01-01", end="2020-02-01")
        full = bt.run_backtest(cfg, history=hist)
        truncated = bt.run_backtest(cfg, history=hist.loc[:"2020-03-01"])
        assert full.samples[0]["score"] == truncated.samples[0]["score"]


# ---------------------------------------------------------------------------
# Recommendations store (temp DB)
# ---------------------------------------------------------------------------

@pytest.fixture()
def store(tmp_path, monkeypatch):
    db = tmp_path / "reco_test.db"
    monkeypatch.setenv("RECOMMENDATIONS_DB", str(db))
    import recommendations_store as s
    importlib.reload(s)  # ensure it reads the patched env var
    return s


class TestRecommendationsStore:

    def test_record_and_read_roundtrip(self, store):
        rid = store.record("aapl", "BUY", composite_score=0.35, price_at_reco=100.0,
                           as_of_date="2024-01-02")
        assert rid > 0
        rows = store.all_recommendations()
        assert len(rows) == 1
        assert rows[0]["ticker"] == "AAPL"
        assert rows[0]["action"] == "BUY"

    def test_record_is_idempotent(self, store):
        store.record("MSFT", "BUY", 0.3, as_of_date="2024-01-02")
        store.record("MSFT", "SELL", -0.3, as_of_date="2024-01-02")  # same key
        rows = store.all_recommendations()
        assert len(rows) == 1
        assert rows[0]["action"] == "SELL"  # overwritten

    def test_resolve_and_report_hit_rate(self, store):
        # Two BUYs; one goes up (correct), one goes down (wrong) at 30d.
        prices = {
            ("AAA", "2024-01-01"): 100.0, ("AAA", "2024-01-31"): 110.0,
            ("BBB", "2024-01-01"): 100.0, ("BBB", "2024-01-31"): 90.0,
        }

        def lookup(ticker, iso):
            return prices.get((ticker, iso))

        store.record("AAA", "BUY", 0.4, price_at_reco=100.0, as_of_date="2024-01-01")
        store.record("BBB", "BUY", 0.4, price_at_reco=100.0, as_of_date="2024-01-01")

        from datetime import date as _date
        written = store.resolve_outcomes(price_lookup=lookup, horizons_days=(30,),
                                         today=_date(2024, 3, 1))
        assert written == 2

        report = store.performance_report(horizons_days=(30,))
        buy = next(r for r in report if r.action == "BUY" and r.horizon_days == 30)
        assert buy.n == 2
        assert buy.hit_rate == pytest.approx(0.5)  # one right, one wrong

    def test_unmatured_horizon_not_resolved(self, store):
        def lookup(ticker, iso):
            return 100.0

        store.record("CCC", "BUY", 0.4, price_at_reco=100.0, as_of_date="2024-01-01")
        from datetime import date as _date
        # 'today' is only 5 days later → 30d horizon has not elapsed
        written = store.resolve_outcomes(price_lookup=lookup, horizons_days=(30,),
                                         today=_date(2024, 1, 6))
        assert written == 0


class TestBackendSelection:

    def test_sqlite_by_default(self, store, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        assert store.is_postgres() is False
        con, ph, dialect = store._connect()
        try:
            assert dialect == "sqlite" and ph == "?"
        finally:
            con.close()

    def test_postgres_detected_from_url(self, store, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgres://user:pw@host:5432/db")
        assert store.is_postgres() is True

    def test_postgresql_scheme_detected(self, store, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://user@host/db")
        assert store.is_postgres() is True

    def test_non_pg_url_stays_sqlite(self, store, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "mysql://x")
        assert store.is_postgres() is False


class TestMaintenance:

    def test_delete_source_removes_rows_and_outcomes(self, store):
        def lookup(t, iso):
            return 110.0 if iso != "2024-01-01" else 100.0

        store.record("DDD", "BUY", 0.4, price_at_reco=100.0,
                     as_of_date="2024-01-01", source="tmp")
        from datetime import date as _date
        store.resolve_outcomes(price_lookup=lookup, horizons_days=(30,),
                               today=_date(2024, 3, 1))
        removed = store.delete_source("tmp")
        assert removed == 1
        assert store.all_recommendations(source="tmp") == []

    def test_smoke_test_passes_on_sqlite(self, store):
        assert store.smoke_test() is True
        # smoke cleans up after itself
        assert store.all_recommendations(source="__smoke__") == []


# ---------------------------------------------------------------------------
# Spearman helper
# ---------------------------------------------------------------------------

class TestSpearman:

    def test_handles_ties(self):
        import recommendations_store as s
        # tied ranks should not blow up
        val = s._spearman([1, 1, 2, 3], [1, 2, 2, 3])
        assert val is not None and -1.0 <= val <= 1.0
