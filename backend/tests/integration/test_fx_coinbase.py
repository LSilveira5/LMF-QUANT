"""Stablecoin/USD FX from Coinbase closes (decision 2026-10-15, accepted risk): USDT/USD direct, USDC/USD as the
explicit cross USDT-USD / USDT-USDC, coin/KRW via USD, no look-ahead under instant_v1, EVERY route that existed before
unchanged, the tier of a converted run exploratory, and a Coinbase listing registered without colliding with Yahoo's
BTC-USD. SYNTHETIC values (fake series / fake archive / mock transport)."""

from datetime import UTC, date, datetime

import httpx
import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import availability as av
from lmf_quant.data.data_tier import data_tier_of_backtest
from lmf_quant.data.fx import (
    COINBASE_FIAT_NOTE,
    COINBASE_NOTE,
    COINBASE_USDC_NOTE,
    STABLECOIN_PAIR_NOTE,
    FXService,
)
from lmf_quant.data.providers.binance_fx import CATALOG as BINANCE_FX
from lmf_quant.data.providers.binance_fx import BinanceStablecoinFXProvider
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.coinbase_public import CATALOG, CoinbasePublicProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, DataSeries
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from lmf_quant.services.assets import register_asset
from tests.integration.test_series import FakeSeriesProvider, add_series
from tests.unit.test_binance_public import FakeArchive, _publish
from tests.unit.test_coinbase_public import FakeClock, server, synthetic_candles

pytestmark = pytest.mark.integration
DAYS = pd.date_range("2024-01-01", "2024-03-31", freq="D")          # 24/7 closes (fixing dates)
BDAYS = pd.bdate_range("2024-01-01", "2024-03-31")                   # PTAX / FRED business days
START, END = date(2024, 1, 1), date(2024, 3, 31)


def _env(db_session, coinbase=True):
    fake = FakeSeriesProvider()
    fake.data["USDTBRL"] = pd.Series(np.linspace(4.90, 5.10, len(DAYS)), index=DAYS)
    fake.data["USDCBRL"] = pd.Series(np.linspace(4.91, 5.11, len(DAYS)), index=DAYS)
    fake.data["21619"] = pd.Series(np.linspace(5.30, 5.50, len(BDAYS)), index=BDAYS)    # EUR/BRL PTAX
    fake.data["1"] = pd.Series(np.linspace(4.95, 5.05, len(BDAYS)), index=BDAYS)        # USD/BRL PTAX
    fake.data["DEXKOUS"] = pd.Series(np.linspace(1300, 1350, len(BDAYS)), index=BDAYS)  # USD/KRW FRED
    fake.data["USDT-USD"] = pd.Series(np.linspace(0.998, 1.002, len(DAYS)), index=DAYS)
    fake.data["USDT-USDC"] = pd.Series(np.linspace(1.001, 0.999, len(DAYS)), index=DAYS)
    for code, sid in (("BINANCE:USDTBRL", "USDTBRL"), ("BINANCE:USDCBRL", "USDCBRL"), ("EURBRL_PTAX", "21619"),
                      ("USDBRL_PTAX", "1"), ("FRED:DEXKOUS", "DEXKOUS")):
        add_series(db_session, code, sid, "rate", "D")
    if coinbase:
        add_series(db_session, "COINBASE:USDT-USD", "USDT-USD", "usd_per_unit", "D")
        add_series(db_session, "COINBASE:USDT-USDC", "USDT-USDC", "usdc_per_unit", "D")
    return FXService(MarketDataService(db_session, ProviderRegistry([fake]), today=date(2024, 6, 1))), fake


@pytest.fixture
def env(db_session):
    return _env(db_session)


def test_usdt_usd_is_the_coinbase_close_and_its_inverse(env):
    fx, fake = env
    r = fx.rate("USDT", "USD", START, END)
    assert r.transformation == "COINBASE:USDT-USD" and len(r.series) == len(DAYS)
    assert r.series.iloc[5] == pytest.approx(fake.data["USDT-USD"].iloc[5])
    assert COINBASE_NOTE in r.notes and "EXPLORATORY" in COINBASE_NOTE and "2026-10-15" in COINBASE_NOTE
    assert r.fixing_time == pd.Timedelta(0) and r.equality_causal
    assert "BRL" not in r.transformation                                      # never derived through BRL
    inv = fx.rate("USD", "USDT", START, END)
    assert inv.transformation == "1/COINBASE:USDT-USD"


def test_usdc_usd_is_the_explicit_cross_of_two_coinbase_closes(env):
    fx, fake = env
    r = fx.rate("USDC", "USD", START, END)
    assert r.transformation == "COINBASE:USDT-USD x 1/COINBASE:USDT-USDC"
    d = DAYS[30]
    assert r.series.loc[d] == pytest.approx(fake.data["USDT-USD"].loc[d] / fake.data["USDT-USDC"].loc[d])
    assert r.series.loc[d] != 1.0                                             # never assumed to be 1
    assert COINBASE_USDC_NOTE in r.notes and r.equality_causal and r.fixing_time == pd.Timedelta(0)
    inv = fx.rate("USD", "USDC", START, END)
    assert inv.transformation == "1/COINBASE:USDT-USD x COINBASE:USDT-USDC"
    assert inv.series.loc[d] == pytest.approx(1 / r.series.loc[d])


def test_coin_krw_crosses_via_usd_only_on_co_published_dates(env):
    fx, fake = env
    r = fx.rate("USDT", "KRW", START, END)
    assert r.transformation == "COINBASE:USDT-USD x FRED:DEXKOUS"
    assert list(r.series.index) == list(BDAYS)
    assert COINBASE_FIAT_NOTE in r.notes and r.fixing_time == pd.Timedelta(hours=17) and not r.equality_causal


def test_routes_that_existed_before_are_unchanged_with_coinbase_registered(db_session):
    with_cb, _ = _env(db_session, coinbase=True)
    for base, quote, expected in [("USDT", "BRL", "BINANCE:USDTBRL"), ("BRL", "USDC", "1/BINANCE:USDCBRL"),
                                  ("USDT", "EUR", "BINANCE:USDTBRL x 1/EURBRL_PTAX"),
                                  ("USDT", "USDC", "BINANCE:USDTBRL x 1/BINANCE:USDCBRL"),
                                  ("USDC", "USDT", "BINANCE:USDCBRL x 1/BINANCE:USDTBRL"),
                                  ("BRL", "USD", "1/USDBRL_PTAX"), ("KRW", "BRL", "1/FRED:DEXKOUS x USDBRL_PTAX")]:
        r = with_cb.rate(base, quote, START, END)
        assert r.transformation == expected, (base, quote)
        assert COINBASE_NOTE not in r.notes
    assert STABLECOIN_PAIR_NOTE in with_cb.rate("USDT", "USDC", START, END).notes


def test_without_the_coinbase_series_stablecoin_usd_stays_data_not_available(db_session):
    fx, _ = _env(db_session, coinbase=False)
    with pytest.raises(DataUnavailableError, match="USDT is a crypto monetary asset distinct from USD") as exc:
        fx.rate("USDT", "USD", START, END)
    assert "never derived through BRL" in str(exc.value) and "COINBASE:USDT-USD" in str(exc.value)
    with pytest.raises(DataUnavailableError, match="no FX route"):
        fx.rate("USDC", "KRW", START, END)


def test_truncation_invariance_and_instant_v1_alignment(env):
    fx, _ = env
    full = fx.rate("USDC", "USD", START, END).series
    cut = fx.rate("USDC", "USD", START, date(2024, 2, 15)).series
    pd.testing.assert_series_equal(full.loc[:"2024-02-15"], cut, check_names=False)
    r = fx.rate("USDT", "USD", START, END)
    bars = pd.date_range("2024-02-01", "2024-02-10", freq="D", tz="UTC")
    inst = av.bar_instants(bars, "24/7", "1d")
    close, _ = r.as_of(bars, rule=av.INSTANT_V1, at=inst.close)
    opn, _ = r.as_of(bars, True, rule=av.INSTANT_V1, at=inst.open)
    for i, b in enumerate(bars):
        d = b.tz_convert(None).normalize()
        # bar of D closes at 00:00 UTC D+1 = the instant of the fixing dated D+1 (close of D): equality is causal
        assert close.iloc[i] == pytest.approx(r.series.loc[d + pd.Timedelta(days=1)])
        assert opn.iloc[i] == pytest.approx(r.series.loc[d])                 # open (00:00 D): close of D-1


# --- end to end ---------------------------------------------------------------------------------------------------

def _rows(pairs):
    out = []
    for d, p in pairs:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{p},{p * 1.01},{p * 0.99},{p},100,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


def test_usd_account_converts_a_usdt_listing_with_coinbase_and_the_run_is_exploratory(db_session, tmp_path):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "binance_fx", "coinbase_public")}
    s.add_all(rows.values())
    s.flush()
    files = {}
    days = [d.date() for d in pd.date_range("2024-05-01", "2024-09-30", freq="D")]
    rng = np.random.default_rng(11)
    btc = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))
    for m in range(5, 10):
        sel = [i for i, d in enumerate(days) if d.month == m]
        _publish(files, "monthly", "BTCUSDT", f"2024-{m:02d}", _rows([(days[i], btc[i]) for i in sel]))
    archive = FakeArchive(tmp_path, files)
    usdt = synthetic_candles(days, price=lambda i: 0.99 + i * 1e-4)          # strictly increasing: tells days apart
    clock = FakeClock()
    cb = CoinbasePublicProvider(throttle=SerialThrottle(1.0, clock.clock, clock.sleep),
                                transport=httpx.MockTransport(server(usdt, [], product="USDT-USD")),
                                now=lambda: datetime(2024, 10, 15, 3, tzinfo=UTC))
    registry = ProviderRegistry([archive, BinanceStablecoinFXProvider(archive=archive), cb])
    for info in [i for i in CATALOG if i.source_id == "USDT-USD"] + [i for i in BINANCE_FX
                                                                      if i.source_id == "USDTBRL"]:
        s.add(DataSeries(code=info.code, provider_code=info.provider, source_id=info.source_id, name=info.name,
                         unit=info.unit, frequency=info.frequency.value, category=info.category,
                         metadata_=info.extra))
    ins.create_listing(s, ticker="BTCUSDT", venue="BINANCE", currency="USDT",
                       instrument_type=InstrumentType.CRYPTO_SPOT, instrument_type_source="test",
                       provider_id=rows["binance_public"].id, provider_symbol="BTCUSDT")
    s.flush()
    svc = MarketDataService(s, registry, today=date(2024, 10, 15))
    cfg = BacktestConfig(assets=["BTCUSDT"], strategy="BUY_AND_HOLD", start_date=date(2024, 6, 1),
                         end_date=date(2024, 9, 30), initial_capital=10_000, commission=0.001, slippage=0.0,
                         currency="USD", risk_free=0.0, fractional_shares=True)
    out = BacktestRunner(s, svc).run(cfg, persist=False)
    assert any(w["code"] == "fx_cross" and "Coinbase" in w["message"] for w in out.warnings)
    snap = out.backtest.data_snapshot
    lineage = snap["currency"]["conversions"]["BTCUSDT"]
    assert lineage["transformation"] == "COINBASE:USDT-USD"
    assert lineage["legs"][0]["provider"] == "coinbase_public"
    # the fixing dated D is the close of the Coinbase candle of UTC day D-1
    fx = FXService(svc).rate("USDT", "USD", date(2024, 5, 15), date(2024, 9, 30))
    i = days.index(date(2024, 7, 10))
    assert fx.series.loc["2024-07-10"] == pytest.approx(0.99 + (i - 1) * 1e-4)
    eng = out.engine
    qty = eng.quantities["BTCUSDT"].iloc[-1]
    k = days.index(date(2024, 9, 30))
    final = qty * btc[k] * (0.99 + k * 1e-4)                                 # bar of D valued with the close of D
    assert eng.timeseries["equity"].iloc[-1] == pytest.approx(final + eng.timeseries["cash"].iloc[-1], rel=1e-12)
    tier = data_tier_of_backtest(out.backtest.config, snap)
    assert tier["tier"] == "exploratory" and "coinbase_public" in tier["exploratory_providers"]
    assert "fx:USDT/USD" in tier["exploratory_symbols"]


def test_coinbase_listing_does_not_collide_with_yahoo_btc_usd(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "coinbase_public")}
    s.add_all(rows.values())
    s.flush()
    s.add(Asset(symbol="BTC-USD", name="Bitcoin USD (Yahoo composite)", asset_class="crypto", currency="USD",
                exchange="CCC", timezone="UTC", provider_id=rows["yahoo"].id, provider_symbol="BTC-USD"))
    s.flush()
    clock = FakeClock()
    cb = CoinbasePublicProvider(throttle=SerialThrottle(1.0, clock.clock, clock.sleep),
                                transport=httpx.MockTransport(server({}, [], product="BTC-USD")))
    asset, merged = register_asset(s, AssetCreate(symbol="BTC-USD", provider="coinbase_public"),
                                   ProviderRegistry([cb]))
    assert not merged and asset.symbol == "BTCUSD" and asset.provider_symbol == "BTC-USD"
    assert asset.exchange == "COINBASE" and asset.currency == "USD" and asset.calendar == "24/7"
    yahoo = s.query(Asset).filter(Asset.symbol == "BTC-USD").one()           # still the only BTC-USD listing
    assert yahoo.exchange == "CCC" and yahoo.id != asset.id
    from lmf_quant.database import repositories as repo
    assert repo.resolve_symbol(s, "BTC-USD", period=(date(2024, 1, 1), date(2024, 12, 31)))[0].id == yahoo.id
