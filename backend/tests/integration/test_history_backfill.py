"""History backfill (execution rules rules_v2 / history_backfill source_backfill_v1, engine 0.9.0; decision
2026-10-16, redesigned after audit rt5): a listing whose PRIMARY provider cannot serve the start of the window
(coverage limit, Alpaca iex style) takes the bars before the primary's first bar from its ``backfill`` source (Yahoo
style) ONLY on a verdict prepared once per listing (``data.backfill.prepare_backfill``); runs read the verdict and the
stored bars, never download or decide. The rt5 attack tests are kept here with their assertions INVERTED
(A..G). SYNTHETIC data only (the deterministic walks of test_late_entry)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select, update

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError, ValidationError
from lmf_quant.data import backfill as bfm
from lmf_quant.data.providers.base import ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataIngestion, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import add_backfill_source, yahoo_us_symbol
from tests.integration import test_late_entry as tle
from tests.integration.test_late_entry import (  # noqa: F401  (world fixture)
    COVERAGE,
    END,
    START,
    CoverageProvider,
    LateProvider,
    _cfg,
    _codes,
    _identity,
    _run,
    world,
)

pytestmark = pytest.mark.integration


class FakeYahoo(LateProvider):
    """Yahoo style backfill: the same listing's walk (split-adjusted, with corporate actions), volume of another basis.
    Subclasses distort it (audit rt5 attacks); ``calls`` counts downloads."""

    code = "yahoo"
    name = "Yahoo (synthetic)"

    def __init__(self, scale: float = 1.0):
        self.scale, self.calls = scale, 0

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        self.calls += 1
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * self.scale
        df["volume"] = 7e5                                           # consolidated-style volume: another basis
        return df


def _setup(w, prov=None, symbol="COV"):
    s = w.s
    if s.scalar(select(ProviderRow.id).where(ProviderRow.code == "yahoo")) is None:
        s.add(ProviderRow(code="yahoo", name="yahoo"))
        s.flush()
    prov = prov or FakeYahoo()
    reg = ProviderRegistry([*[p for p in w.svc.registry.all() if p.code != "yahoo"], prov])
    w.svc = MarketDataService(s, reg, today=date(2025, 1, 1))
    a = s.query(Asset).filter_by(symbol=symbol).one()
    src, created = add_backfill_source(s, a, "yahoo", symbol, reg)
    assert src.role == "backfill" and src.alias == f"{symbol}.YH"
    return a, prov


def _prepared(w, prov=None, symbol="COV"):
    a, prov = _setup(w, prov, symbol)
    return a, prov, bfm.prepare_backfill(w.svc, a)


def _rec(out, sym):
    return next((x for x in out.backtest.data_snapshot["assets"] if x["symbol"] == sym), None)


def _yahoo_ingestions(s):
    return s.scalar(select(func.count()).select_from(DataIngestion).where(DataIngestion.provider_code == "yahoo"))


# --- the prepared verdict --------------------------------------------------------------------------------------------

def test_prepared_splice_supplies_the_history_and_only_reads_at_run_time(world):  # noqa: F811
    cov, prov, v = _prepared(world)
    assert v["status"] == bfm.SPLICE and v["boundary"] == "2024-03-01" and v["coverage_start"] == "2024-03-01"
    assert v["window"][0] == "2024-03-01" and v["check"]["overlap"] == bfm.OVERLAP_BARS
    assert abs(v["boundary_return"]["diff"]) < 1e-12 and v["source_sha256"] and v["primary_sha256"]
    calls = prov.calls
    out = _run(world, _cfg(["EARLY", "COV"]))                     # new runs: rules_v4 (= rules_v2 + suspension + closures)
    assert prov.calls == calls                                    # the run downloads nothing from the backfill source
    assert out.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V12      # new runs: rules_v12 (engine 0.18.0); rules_v11 (engine 0.17.0); rules_v10 (engine 0.16.0); rules_v9 (engine 0.15.2)
    (bf,) = _rec(out, "COV")["backfill"]
    assert bf["spliced"] and bf["status"] == bfm.SPLICE and bf["from"] == "2024-01-02" and bf["to"] < "2024-03-01"
    assert "DATA NOT AVAILABLE" in bf["volume"]
    assert _rec(out, "COV")["first_bar"][:10] == "2024-01-02"
    codes = _codes(out)
    assert {"source_backfill", "source_backfill_survivorship"} <= codes and "late_data_start" not in codes
    w = next(x["message"] for x in out.warnings if x["code"] == "source_backfill")
    assert "NOT verified by an independent source" in w and "VOLUME before 2024-03-01 is DATA NOT AVAILABLE" in w
    tier = out.backtest.data_snapshot["data_tier"]
    assert tier["tier"] == "exploratory" and "yahoo" in tier["exploratory_providers"]
    assert repo.load_bars(world.s, cov.id, "1d").index[0] >= pd.Timestamp(COVERAGE, tz="UTC")   # primary untouched
    _identity(out)


def test_splice_is_at_the_boundary_never_interleaved_and_volume_is_not_spliced(world):  # noqa: F811
    cov, _, _ = _prepared(world)
    svc = world.svc
    primary = svc.get_bars(cov, Frequency.D1, COVERAGE, END)
    hole = primary.index[70]                                       # a session missing at the primary, after the window
    primary = primary.drop(hole)
    bars, info = svc.apply_backfill(cov, Frequency.D1, START, END, primary, svc.backfill_verdict(cov))
    assert info["spliced"] and hole not in bars.index
    pd.testing.assert_frame_equal(bars[bars.index >= primary.index[0]], primary)
    before = bars[bars.index < primary.index[0]]
    assert len(before) > 30 and before["volume"].isna().all() and before["adj_close"].isna().all()


def test_A_a_run_ending_before_the_boundary_uses_the_backfill(world):  # noqa: F811
    _prepared(world)
    out = _run(world, _cfg(["EARLY", "COV"], end=date(2024, 2, 27)))
    rec = _rec(out, "COV")
    assert rec is not None and rec["backfill"][0]["spliced"] and rec["last_bar"][:10] <= "2024-02-27"


def test_B_the_past_does_not_depend_on_the_run_end(world):  # noqa: F811
    _prepared(world)
    short = _run(world, _cfg(["EARLY", "COV"], end=date(2024, 3, 14)))
    long_ = _run(world, _cfg(["EARLY", "COV"], end=END))
    assert _rec(short, "COV")["first_bar"][:10] == _rec(long_, "COV")["first_bar"][:10] == "2024-01-02"
    d = pd.Timestamp("2024-02-15", tz="UTC")
    assert np.isclose(short.engine.timeseries["equity"].asof(d), long_.engine.timeseries["equity"].asof(d))


class LateStartCov(CoverageProvider):
    code = "covlim2"

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        return df[df.index >= pd.Timestamp("2024-05-15", tz="UTC")]


def test_C_a_listing_starting_after_the_coverage_is_never_backfilled(world, monkeypatch):  # noqa: F811
    s = world.s
    monkeypatch.setitem(tle.SPECS, "VT", ("2023-06-01", None, 40.0))
    s.add(ProviderRow(code="covlim2", name="covlim2"))
    s.flush()
    pid = s.scalar(select(ProviderRow.id).where(ProviderRow.code == "covlim2"))
    s.add(Asset(symbol="VT", asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="XNYS", provider_id=pid,
                provider_symbol="VT", metadata_={}))
    s.flush()
    world.svc = MarketDataService(s, ProviderRegistry([*world.svc.registry.all(), LateStartCov()]),
                                  today=date(2025, 1, 1))
    _, _, v = _prepared(world, symbol="VT")
    assert v["status"] == bfm.REFUSED and v["reason_code"] == "late_listing"
    a = _run(world, _cfg(["EARLY", "VT"], start=START))
    b = _run(world, _cfg(["EARLY", "VT"], start=date(2024, 3, 4)))
    assert _rec(a, "VT")["first_bar"][:10] == _rec(b, "VT")["first_bar"][:10] == "2024-05-15"
    assert "source_backfill" not in _codes(a) and "backfill" not in _rec(a, "VT")


class Shifted(FakeYahoo):
    """Before the boundary the series is 3x the primary's level (another instrument / basis): the overlap window is
    fine, the jump at the boundary is not."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        pre = df.index < pd.Timestamp(COVERAGE, tz="UTC")
        for c in ("open", "high", "low", "close"):
            df.loc[pre, c] = df.loc[pre, c] * 3.0
        return df


def test_D_a_discontinuity_at_the_boundary_is_refused(world):  # noqa: F811
    _, _, v = _prepared(world, Shifted())
    assert v["status"] == bfm.REFUSED and v["reason_code"] == "continuity"
    out = _run(world, _cfg(["EARLY", "COV"]))
    assert "source_backfill_refused" in _codes(out) and "source_backfill" not in _codes(out)
    assert _rec(out, "COV")["first_bar"][:10] >= COVERAGE.isoformat()


def test_E_a_rebased_primary_makes_the_verdict_stale_and_is_reprepared(world):  # noqa: F811
    cov, prov, v = _prepared(world)
    s = world.s
    assert _rec(_run(world, _cfg(["EARLY", "COV"])), "COV")["backfill"][0]["spliced"]
    s.execute(update(PriceBar).where(PriceBar.asset_id == cov.id).values(
        open=PriceBar.open / 4, high=PriceBar.high / 4, low=PriceBar.low / 4, close=PriceBar.close / 4))
    s.flush()
    s.expire_all()
    out = _run(world, _cfg(["EARLY", "COV"]))
    bf = _rec(out, "COV")["backfill"][0]
    assert not bf["spliced"] and bf["status"] == bfm.STALE and "source_backfill_stale" in _codes(out)
    # an ingestion refresh marks it STALE; the next preparation downloads the source again (and re-checks)
    assert bfm.mark_stale(world.svc, cov, "test: primary refreshed")      # the checked bars did change
    n0, calls = _yahoo_ingestions(s), prov.calls
    v2 = bfm.prepare_backfill(world.svc, cov)
    assert prov.calls > calls and _yahoo_ingestions(s) >= 1 and n0 >= 1
    assert v2["status"] == bfm.REFUSED                             # the /4 primary no longer matches the source


class Flaky(FakeYahoo):
    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        return df.iloc[0:0] if self.calls == 1 else df


def test_F_an_empty_answer_is_not_recorded_as_coverage_and_is_retried(world):  # noqa: F811
    cov, prov, v = _prepared(world, Flaky())
    assert v["status"] == bfm.UNAVAILABLE and "retryable" in v["reason"]
    assert _yahoo_ingestions(world.s) == 0                         # nothing recorded as covered
    assert cov.id in bfm.pending(world.s)
    v2 = bfm.prepare_backfill(world.svc, cov)
    assert v2["status"] == bfm.SPLICE and prov.calls == 2 and cov.id not in bfm.pending(world.s)


class Down(FakeYahoo):
    def fetch_bars(self, *a, **k):
        self.calls += 1
        raise ProviderError("Yahoo Finance rate limit reached; try again in a few minutes.")


def test_G_a_backfill_source_failure_never_fails_a_run(world):  # noqa: F811
    _, prov, v = _prepared(world, Down())
    assert v["status"] == bfm.UNAVAILABLE and "rate limit" in v["reason"]
    calls = prov.calls
    out = _run(world, _cfg(["EARLY", "COV"]))                      # no exception
    assert prov.calls == calls and "source_backfill_unavailable" in _codes(out)
    assert _rec(out, "COV")["first_bar"][:10] >= COVERAGE.isoformat()


def test_without_a_prepared_verdict_nothing_is_backfilled_or_downloaded(world):  # noqa: F811
    _, prov = _setup(world)
    out = _run(world, _cfg(["EARLY", "COV"]))
    assert prov.calls == 0 and "source_backfill_unavailable" in _codes(out)
    assert _rec(out, "COV")["backfill"][0]["status"] == "NOT_PREPARED"


# --- identity heuristics (H3) -----------------------------------------------------------------------------------------

class Exchanged(FakeYahoo):
    """A non-simple 'split' before the boundary (DELL / DVMT 1806:1000 style): an exchange of instruments."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        d = df.index[(df.index >= pd.Timestamp("2024-01-10", tz="UTC"))][0]
        df.loc[d, "split_ratio"] = 1.806
        return df


class Stale(FakeYahoo):
    """OTC-like stale quotes before the boundary: repeated closes and zero volume."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        pre = df.index[df.index < pd.Timestamp("2024-01-20", tz="UTC")]
        df.loc[pre, "volume"] = 0.0
        return df


@pytest.mark.parametrize("prov,needle", [(Exchanged(), "non-simple ratio"), (Stale(), "zero volume")])
def test_identity_heuristics_refuse_suspicious_history(world, prov, needle):  # noqa: F811
    _, _, v = _prepared(world, prov)
    assert v["status"] == bfm.REFUSED and v["reason_code"] == "identity" and needle in v["reason"]


def test_simple_split_ratios():
    assert all(bfm.simple_ratio(r) for r in (2.0, 1.5, 0.1, 4.0, 1 / 3, 20.0, 1.25))
    assert not any(bfm.simple_ratio(r) for r in (1.806, 1.0427, 0.0, float("nan")))


# --- versioning and replay -------------------------------------------------------------------------

def test_rules_v1_runs_never_backfill(world):  # noqa: F811
    _prepared(world)
    cfg = _cfg(["EARLY", "COV"])
    old, new = _run(world, cfg, xr.RULES_V1), _run(world, cfg)
    rec = _rec(old, "COV")
    assert "backfill" not in rec and "late_data_start" in _codes(old) and "source_backfill" not in _codes(old)
    assert not np.isclose(old.engine.timeseries["equity"].iloc[-1], new.engine.timeseries["equity"].iloc[-1])


def test_snapshot_replay_reproduces_the_backfilled_run_bit_for_bit(world, tmp_path):  # noqa: F811
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    _prepared(world)
    for end in (END, date(2024, 2, 27)):                           # also a window that ends before the boundary
        cfg = _cfg(["EARLY", "COV"], end=end)
        rec = RecordingMarketData(world.s, world.svc.registry, today=date(2025, 1, 1))
        orig = BacktestRunner(world.s, rec).run(cfg, persist=False)
        assert "source_backfill" in _codes(orig)
        sid, _, _ = write_snapshot(rec.recording, tmp_path / str(end))
        replay = BacktestRunner(world.s, SnapshotMarketData(SnapshotData(tmp_path / str(end), sid))).run(
            cfg, persist=False)
        pd.testing.assert_frame_equal(orig.engine.timeseries, replay.engine.timeseries, check_exact=True)
        assert _codes(replay) == _codes(orig)


def test_snapshot_replay_of_a_refused_verdict_reports_the_same(world, tmp_path):  # noqa: F811
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    _prepared(world, Shifted())
    cfg = _cfg(["EARLY", "COV"])
    rec = RecordingMarketData(world.s, world.svc.registry, today=date(2025, 1, 1))
    orig = BacktestRunner(world.s, rec).run(cfg, persist=False)
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay = BacktestRunner(world.s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(cfg, persist=False)
    assert "source_backfill_refused" in _codes(replay) and _codes(replay) == _codes(orig)


# --- registration --------------------------------------------------------------------------------

def test_backfill_source_registration_is_idempotent_and_guarded(world):  # noqa: F811
    cov, _ = _setup(world)
    reg = world.svc.registry
    src, created = add_backfill_source(world.s, cov, "yahoo", "COV", reg)
    assert not created and src.alias == "COV.YH" and src.metadata_["backfill"]["verdict"] is None
    assert [r.role for r in repo.asset_sources(world.s, cov)] == ["primary", "backfill"]     # H3: primary kept
    early = world.s.query(Asset).filter_by(symbol="EARLY").one()
    with pytest.raises(ValidationError, match="already used"):
        add_backfill_source(world.s, early, "yahoo", "EARLY", reg, alias="COV.YH")
    with pytest.raises(ValidationError, match="primary source"):
        add_backfill_source(world.s, early, "late", "EARLY", reg)
    assert yahoo_us_symbol("brk.b") == "BRK-B" and yahoo_us_symbol("NVDA") == "NVDA"


# --- audit rt6 (redesign re-check): attack tests kept with INVERTED assertions ---------------------------------------

def _frame(w, cfg):
    return tle._prep(w, cfg).frames["COV"]


def test_rt6_1_the_spliced_series_is_invariant_to_the_window(world):  # noqa: F811
    _prepared(world)
    ref = _frame(world, _cfg(["EARLY", "COV"]))
    for st, en in [(START, date(2024, 2, 20)), (date(2024, 2, 1), END), (date(2024, 2, 1), date(2024, 2, 28)),
                   (date(2024, 2, 28), date(2024, 3, 20))]:
        f = _frame(world, _cfg(["EARLY", "COV"], start=st, end=en))
        common = f.index.intersection(ref.index)
        assert len(common) == len(f)
        pd.testing.assert_frame_equal(f.loc[common], ref.loc[common])


class SplitCov(CoverageProvider):
    """The primary splits 2:1 on 2025-01-02 (after the preparation): a download that reaches it re-bases the history."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        if provider_symbol != "COV" or pd.Timestamp(end) < pd.Timestamp("2025-01-02"):
            return df
        last = super().fetch_bars(provider_symbol, frequency, date(2024, 12, 1), date(2024, 12, 31)).iloc[-1]
        nb = last.copy()
        nb["close"] = nb["open"] = last["close"] / 2
        nb["high"], nb["low"], nb["split_ratio"] = nb["close"] * 1.01, nb["close"] * 0.99, 2.0
        new = pd.DataFrame([nb], index=pd.DatetimeIndex([pd.Timestamp("2025-01-02", tz="UTC")], name="ts"))
        old = df.copy()
        for c in ("open", "high", "low", "close"):
            old[c] = old[c] / 2          # provider-adjusted: history re-based on the split
        out = pd.concat([old, new])
        return out[(out.index >= pd.Timestamp(start, tz="UTC")) & (out.index <= pd.Timestamp(end, tz="UTC"))]


class SplitYahoo(FakeYahoo):
    """Yahoo after the same 2:1 split: its split-adjusted history is re-based too."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / 2
        return df


def _split_registry(w, yahoo=None):
    return ProviderRegistry([*[p for p in w.svc.registry.all() if p.code not in ("covlim", "yahoo")], SplitCov(),
                             yahoo or FakeYahoo()])


def test_rt6_2_a_split_during_a_recorded_run_neither_breaks_it_nor_changes_its_read(world):  # noqa: F811
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.snapshots import RecordingMarketData

    cov, _, v = _prepared(world)
    assert v["status"] == bfm.SPLICE
    reg = _split_registry(world)
    rec = RecordingMarketData(world.s, reg, today=date(2025, 2, 15))
    out = BacktestRunner(world.s, rec).run(_cfg(["EARLY", "COV"], end=date(2025, 1, 31)), persist=False)  # no error
    bf = _rec(out, "COV")["backfill"][0]
    assert bf["status"] == bfm.STALE and not bf["spliced"] and "source_backfill_stale" in _codes(out)
    world.s.expire_all()
    assert MarketDataService(world.s, reg).backfill_verdict(cov)["verdict"]["status"] == bfm.STALE   # marked in the DB


def test_rt6_8_reprepare_after_a_split_downloads_the_source_again(world):  # noqa: F811
    cov, prov, _ = _prepared(world)
    yahoo = SplitYahoo()
    svc = MarketDataService(world.s, _split_registry(world, yahoo), today=date(2025, 2, 15))
    v2 = bfm.prepare_backfill(svc, cov)
    assert yahoo.calls >= 1 and v2.get("refreshed")                # never a permanent REFUSED from a stale basis
    assert v2["status"] == bfm.SPLICE and cov.id not in bfm.pending(world.s)


def test_rt6_3_a_benchmark_reads_the_same_backfilled_past(world):  # noqa: F811
    _prepared(world)
    out = _run(world, _cfg(["EARLY"], benchmark="COV"))
    assert any(w["code"] == "source_backfill" and w["message"].startswith("benchmark:COV") for w in out.warnings)
    bench = out.backtest.data_snapshot["benchmark"]
    assert bench["backfill"][0]["spliced"]
    assert "yahoo" in out.backtest.data_snapshot["data_tier"]["exploratory_providers"]
    with pytest.raises(DataUnavailableError, match="no history before"):     # rules_v1 unchanged: no backfill,
        _run(world, _cfg(["EARLY"], benchmark="COV"), xr.RULES_V1)        # the benchmark's coverage limit as before


def test_rt6_5_real_split_ratios_are_simple():
    for r in (0.01, 1 / 60, 1 / 75, 1 / 80, 100.0, 0.0125, 2.0, 1.5):
        assert bfm.simple_ratio(r), r
    assert not bfm.simple_ratio(1.0427) and not bfm.simple_ratio(1.806)


def test_rt6_6_factor_study_illiquidity_warns_about_the_backfilled_volume(world):  # noqa: F811
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.factors.config import ScoreConfig
    from lmf_quant.research.factor_study import FactorStudy, run_factor_study

    _prepared(world)
    study = FactorStudy(score=ScoreConfig.model_validate({"factors": [{"name": "illiquidity", "window": 20}]}),
                        quantiles=2)
    res = run_factor_study(BacktestRunner(world.s, world.svc), _cfg(["EARLY", "EARLY2", "COV", "LATE"]), study)
    assert "backfill_volume_unavailable" in {w["code"] for w in res["warnings"]}


def test_rt6_7_non_daily_frequencies_are_never_spliced(world):  # noqa: F811
    cov, _, _ = _prepared(world)
    svc = world.svc
    primary = svc.get_bars(cov, Frequency.D1, COVERAGE, END)
    bars, info = svc.apply_backfill(cov, Frequency.W1, START, END, primary, svc.backfill_verdict(cov))
    assert not info["spliced"] and "daily bars only" in info["reason"] and bars is primary


class WhenIssued(FakeYahoo):
    """A when-issued start (CARR 2020-03 style): the first 12 bars trade a tiny volume, then regular way."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end).copy()
        df.loc[df.index[:12], "volume"] = 3e3
        return df


def test_rt6_m4_a_when_issued_start_is_cut(world):  # noqa: F811
    _, _, v = _prepared(world, WhenIssued())
    assert v["status"] == bfm.SPLICE and v["trimmed_start"]["bars_dropped"] == 12
    assert v["from"] > v["trimmed_start"]["original_from"]


def test_rt6_m4_a_normal_series_is_not_cut_and_the_verdict_is_versioned(world):  # noqa: F811
    _, _, v = _prepared(world)
    assert v["status"] == bfm.SPLICE and "trimmed_start" not in v
    assert v["algorithm"] == bfm.ALGORITHM and v["thresholds"]["OVERLAP_BARS"] == bfm.OVERLAP_BARS


class Partial(FakeYahoo):
    """A partial answer: the source stops a few sessions after the boundary (does not reach the overlap window)."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        return df[df.index <= pd.Timestamp("2024-04-10", tz="UTC")]


def test_rt6_l9_a_partial_answer_is_retryable_not_a_verdict(world):  # noqa: F811
    cov, _, v = _prepared(world, Partial())
    assert v["status"] == bfm.UNAVAILABLE and "partial answer" in v["reason"]
    assert _yahoo_ingestions(world.s) == 0 and cov.id in bfm.pending(world.s)


def test_rt6_l7_unavailable_is_warned_only_when_the_run_reaches_before_the_boundary(world):  # noqa: F811
    _setup(world)                                                  # no verdict
    after = _run(world, _cfg(["EARLY", "COV"], start=date(2024, 3, 4)))
    assert "source_backfill_unavailable" not in _codes(after)
    before = _run(world, _cfg(["EARLY", "COV"]))
    assert "source_backfill_unavailable" in _codes(before)


def test_rt6_l8_metadata_note_and_pending_by_algorithm(world):  # noqa: F811
    cov, _ = _setup(world)
    assert bfm.fix_metadata(world.s) == 1 and bfm.fix_metadata(world.s) == 0
    src = next(r for r in repo.asset_sources(world.s, cov) if r.role == "backfill")
    assert "NOT verified by an independent source" in src.metadata_["backfill"]["identity"]
    bfm.prepare_backfill(world.svc, cov)
    assert cov.id not in bfm.pending(world.s)
    meta = dict(src.metadata_)
    meta["backfill"] = {**meta["backfill"], "verdict": {**meta["backfill"]["verdict"], "algorithm": "old"}}
    src.metadata_ = meta
    world.s.flush()
    assert cov.id in bfm.pending(world.s)                          # another algorithm version: prepared again
