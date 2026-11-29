"""Stablecoin FX (F8): USDT/USDC vs BRL from Binance closes, crosses with the PTAX only on co-published dates, never
USD, no look-ahead. Existing fiat routes are unchanged. SYNTHETIC values (fake series / fake archive)."""

import hashlib
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.fx import STABLECOIN_NOTE, STABLECOIN_PAIR_NOTE, STABLECOIN_PTAX_NOTE, FXService
from lmf_quant.data.providers.binance_fx import CATALOG, BinanceStablecoinFXProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataIngestion, DataSeries
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from tests.integration.test_series import FakeSeriesProvider, add_series
from tests.unit.test_binance_public import FakeArchive, _publish

pytestmark = pytest.mark.integration
DAYS = pd.date_range("2024-01-01", "2024-03-31", freq="D")          # 24/7 closes
BDAYS = pd.bdate_range("2024-01-01", "2024-03-31")                   # PTAX business days


@pytest.fixture
def env(db_session):
    fake = FakeSeriesProvider()
    fake.data["USDTBRL"] = pd.Series(np.linspace(4.90, 5.10, len(DAYS)), index=DAYS)
    fake.data["USDCBRL"] = pd.Series(np.linspace(4.91, 5.11, len(DAYS)), index=DAYS)
    fake.data["21619"] = pd.Series(np.linspace(5.30, 5.50, len(BDAYS)), index=BDAYS)    # EUR/BRL PTAX
    fake.data["1"] = pd.Series(np.linspace(4.95, 5.05, len(BDAYS)), index=BDAYS)        # USD/BRL PTAX
    add_series(db_session, "BINANCE:USDTBRL", "USDTBRL", "brl_per_unit", "D")
    add_series(db_session, "BINANCE:USDCBRL", "USDCBRL", "brl_per_unit", "D")
    add_series(db_session, "EURBRL_PTAX", "21619", "brl_per_unit", "D")
    add_series(db_session, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    return FXService(MarketDataService(db_session, ProviderRegistry([fake]), today=date(2024, 6, 1))), fake


def test_direct_inverse_and_lineage(env):
    fx, fake = env
    r = fx.rate("USDT", "BRL", date(2024, 1, 1), date(2024, 3, 31))
    assert r.transformation == "BINANCE:USDTBRL" and len(r.series) == len(DAYS)
    assert STABLECOIN_NOTE in r.notes and "not an official fixing" in STABLECOIN_NOTE
    assert STABLECOIN_PTAX_NOTE not in r.notes and "PTAX" not in " ".join(r.notes)   # no PTAX leg, no PTAX note
    assert r.fixing_time == pd.Timedelta(0) and r.lineage()["fixing_time_utc"] == "00:00"
    inv = fx.rate("BRL", "USDC", date(2024, 1, 1), date(2024, 3, 31))
    assert inv.transformation == "1/BINANCE:USDCBRL"
    assert inv.series.iloc[0] == pytest.approx(1 / fake.data["USDCBRL"].iloc[0])


def test_cross_with_ptax_only_on_co_published_dates(env):
    fx, fake = env
    r = fx.rate("USDT", "EUR", date(2024, 1, 1), date(2024, 3, 31))
    assert r.transformation == "BINANCE:USDTBRL x 1/EURBRL_PTAX"
    assert list(r.series.index) == list(BDAYS)                       # weekends of the 24/7 leg are not used
    d = BDAYS[10]
    assert r.series.loc[d] == pytest.approx(fake.data["USDTBRL"].loc[d] / fake.data["21619"].loc[d])
    assert STABLECOIN_NOTE in r.notes and STABLECOIN_PTAX_NOTE in r.notes and "PTAX" in STABLECOIN_PTAX_NOTE
    assert r.fixing_time == pd.Timedelta(hours=17)                    # a cross is known at its latest leg
    assert [leg["fixing_time_utc"] for leg in r.lineage()["legs"]] == ["00:00", "17:00"]
    both = fx.rate("USDT", "USDC", date(2024, 1, 1), date(2024, 3, 31))
    assert both.transformation == "BINANCE:USDTBRL x 1/BINANCE:USDCBRL" and len(both.series) == len(DAYS)
    # LOW-3: the USDT/USDC route via BRL has no PTAX leg; its note says so instead of "crossed with BCB PTAX"
    assert STABLECOIN_PAIR_NOTE in both.notes and STABLECOIN_PTAX_NOTE not in both.notes
    assert "no PTAX" in STABLECOIN_PAIR_NOTE and both.fixing_time == pd.Timedelta(0)


@pytest.mark.parametrize("base, quote, match", [
    ("USDT", "USD", "USDT is a crypto monetary asset distinct from USD"),
    ("USD", "USDC", "USDC is a crypto monetary asset distinct from USD"),
    ("DAI", "BRL", "no DAI/USD rate series is registered"),
    ("EURC", "EUR", "no EURC/EUR rate series is registered"),
    ("USDT", "KRW", "no FX route"),
])
def test_never_usd_and_out_of_scope_coins(env, base, quote, match):
    fx, _ = env
    with pytest.raises(DataUnavailableError, match=match):
        fx.rate(base, quote, date(2024, 1, 1), date(2024, 3, 31))


def test_usd_message_names_the_rejected_sources(env):
    fx, _ = env
    with pytest.raises(DataUnavailableError) as exc:
        fx.rate("USDT", "USD", date(2024, 1, 1), date(2024, 3, 31))
    assert "never derived through BRL" in str(exc.value) and "Coinbase" in str(exc.value)


def test_fiat_routes_are_unchanged(env):
    fx, fake = env
    r = fx.rate("BRL", "USD", date(2024, 1, 1), date(2024, 3, 31))
    assert r.transformation == "1/USDBRL_PTAX" and STABLECOIN_NOTE not in r.notes and not r.notes
    assert r.series.iloc[0] == pytest.approx(1 / fake.data["1"].iloc[0])


def test_truncation_invariance_of_stablecoin_rates(env):
    """Causality: the rate known on a date does not change when later data are removed."""
    fx, _ = env
    full = fx.rate("USDT", "EUR", date(2024, 1, 1), date(2024, 3, 31)).series
    cut = fx.rate("USDT", "EUR", date(2024, 1, 1), date(2024, 2, 15)).series
    pd.testing.assert_series_equal(full.loc[:"2024-02-15"], cut, check_names=False)


# --- end to end: a USDT-quoted listing in a BRL account (was DATA NOT AVAILABLE) -----------------------------

def _rows(pairs):
    out = []
    for d, p in pairs:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{p},{p * 1.01},{p * 0.99},{p},100,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


def test_brl_account_converts_a_usdt_listing_with_the_previous_close(db_session, tmp_path):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "binance_fx")}
    s.add_all(rows.values())
    s.flush()
    files = {}
    days = [d.date() for d in pd.date_range("2024-05-01", "2024-09-30", freq="D")]
    rng = np.random.default_rng(7)
    btc = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))
    usdt = 5.0 + np.arange(len(days)) * 0.001                            # strictly increasing: tells days apart
    for m in range(5, 10):
        sel = [i for i, d in enumerate(days) if d.month == m]
        _publish(files, "monthly", "BTCUSDT", f"2024-{m:02d}", _rows([(days[i], btc[i]) for i in sel]))
        _publish(files, "monthly", "USDTBRL", f"2024-{m:02d}", _rows([(days[i], usdt[i]) for i in sel]))
    archive = FakeArchive(tmp_path, files)
    registry = ProviderRegistry([archive, BinanceStablecoinFXProvider(archive=archive)])
    info = next(i for i in CATALOG if i.source_id == "USDTBRL")
    s.add(DataSeries(code=info.code, provider_code=info.provider, source_id=info.source_id, name=info.name,
                     unit=info.unit, frequency=info.frequency.value, category=info.category, metadata_=info.extra))
    ins.create_listing(s, ticker="BTCUSDT", venue="BINANCE", currency="USDT",
                       instrument_type=InstrumentType.CRYPTO_SPOT, instrument_type_source="test",
                       provider_id=rows["binance_public"].id, provider_symbol="BTCUSDT")
    s.flush()
    svc = MarketDataService(s, registry, today=date(2024, 10, 15))
    cfg = BacktestConfig(assets=["BTCUSDT"], strategy="BUY_AND_HOLD", start_date=date(2024, 6, 1),
                         end_date=date(2024, 9, 30), initial_capital=10_000, commission=0.001, slippage=0.0,
                         currency="BRL", risk_free=0.0, fractional_shares=True)
    out = BacktestRunner(s, svc).run(cfg, persist=False)
    assert any(w["code"] == "fx_cross" and "not an official fixing" in w["message"] for w in out.warnings)
    lineage = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSDT"]
    assert lineage["transformation"] == "BINANCE:USDTBRL"
    # the series is dated by the close instant: the fixing dated D is the close of UTC day D-1
    fx = FXService(svc).rate("USDT", "BRL", date(2024, 5, 15), date(2024, 9, 30))
    i = days.index(date(2024, 7, 10))
    assert fx.series.loc["2024-07-10"] == pytest.approx(usdt[i - 1])
    # 24/7 listing (MEDIUM-1, alignment by instant): the bar of D closes at 00:00 UTC D+1, together with the USDT/BRL
    # close of D, so valuation uses the close of D and fills at the open (00:00 UTC D) the close of D-1
    assert "by fixing instant" in lineage["rule"] and lineage["fixing_time_utc"] == "00:00"
    eng = out.engine
    first = eng.orders.iloc[0]
    k = days.index(first["exec_ts"].date())
    assert first["fill_price"] == pytest.approx(btc[k] * usdt[k - 1], rel=1e-12)   # open = close in the archive rows
    qty = eng.quantities["BTCUSDT"].iloc[-1]
    final = qty * btc[days.index(date(2024, 9, 30))] * usdt[days.index(date(2024, 9, 30))]   # close of the LAST day
    assert eng.timeseries["equity"].iloc[-1] == pytest.approx(final + eng.timeseries["cash"].iloc[-1], rel=1e-12)


def test_series_ingestion_persists_archive_hashes_drops_and_gaps(db_session, tmp_path):
    """MEDIUM-2/LOW-1/LOW-2: ingesting BINANCE:USDTBRL writes the archive files and their SHA-256, the dropped
    non-positive closes and the fixings without a kline in DataIngestion.transformation. SYNTHETIC klines."""
    s = db_session
    closes = [(date(2024, 3, d), 0.0 if d == 10 else 5.0 + d / 100) for d in range(1, 32) if d != 15]
    files = {}
    url = _publish(files, "monthly", "USDTBRL", "2024-03", _rows(closes))
    sha = hashlib.sha256(files[url]).hexdigest()
    info = next(i for i in CATALOG if i.source_id == "USDTBRL")
    row = DataSeries(code=info.code, provider_code=info.provider, source_id=info.source_id, name=info.name,
                     unit=info.unit, frequency=info.frequency.value, category=info.category, metadata_=info.extra)
    s.add(row)
    s.flush()
    svc = MarketDataService(s, ProviderRegistry([BinanceStablecoinFXProvider(archive=FakeArchive(tmp_path, files))]),
                            today=date(2024, 6, 1))
    svc.ensure_series(info.code, date(2024, 3, 2), date(2024, 3, 31))
    t = s.scalars(select(DataIngestion.transformation).where(DataIngestion.data_series_id == row.id)).one()
    assert "binance public archive USDTBRL 1d" in t and f"monthly 2024-03 sha256={sha[:12]}" in t
    assert "not an official fixing" in t and "D+1" in t
    assert "non-positive closes dropped (DATA NOT AVAILABLE, not filled): 1 fixings [2024-03-11]" in t
    assert "fixings without a kline (not filled): 1 [2024-03-16]" in t
    stored = svc.load_series(info.code, date(2024, 3, 2), date(2024, 3, 31), ensure=False)
    assert len(stored) == 28 and not ({"2024-03-11", "2024-03-16"} & set(stored.index.strftime("%Y-%m-%d")))
