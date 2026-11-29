"""Synthetic multi-asset world shared by the block-14 (reproduction) and block-15 (compatibility) tests:
a B3 stock (COTAHIST-like, BRL, with dividends), a US stock and a crypto pair imported as structured CSVs
(USD), a quarterly futures chain (USD, multiplier 1000, open interest), CDI and USD/BRL PTAX.

All prices and rates are SYNTHETIC (seeded random walks); nothing here is market data.
"""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from lmf_quant.core.enums import InstrumentType
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.csv_structured import CsvSpec
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion, DataProvider, DataSeries, SeriesObservation
from lmf_quant.services import instruments
from lmf_quant.services.csv_import import import_structured_csv
from lmf_quant.services.futures import register_contract

DATA_START, DATA_END = date(2022, 1, 3), date(2024, 12, 31)
DELIVERIES = [date(y, m, 1) for y in (2022, 2023, 2024) for m in (3, 6, 9, 12)]
SPEC_CF = {"underlying": "TCL", "venue": "XNYM", "roll_rule": "open_interest", "roll_days": 5,
           "price_adjustment": "back_adjusted"}


def sessions(cal: str) -> pd.DatetimeIndex:
    return expected_sessions(cal, DATA_START, DATA_END)[0]


def walk(n: int, seed: int, vol: float, start: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0004, vol, n)))


def csv_bytes(idx: pd.DatetimeIndex, close: np.ndarray, oi: np.ndarray | None = None) -> bytes:
    head = "Date,Open,High,Low,Close,Volume" + (",Open Interest" if oi is not None else "")
    rows = [head]
    for k, (d, c) in enumerate(zip(idx, close, strict=True)):
        row = f"{d.date()},{c * 0.998:.6f},{c * 1.01:.6f},{c * 0.99:.6f},{c:.6f},{10000 + k}"
        rows.append(row + (f",{oi[k]:.0f}" if oi is not None else ""))
    return ("\n".join(rows) + "\n").encode()


def last_trade(delivery: date, cme: pd.DatetimeIndex) -> date:
    ref = pd.Timestamp(delivery.replace(day=20) - pd.DateOffset(months=1), tz="UTC")
    return cme[cme <= ref][-1].date()


def build_world(s, data_dir) -> None:
    """Listings, bars, contracts and series of the world (coverage recorded: nothing is downloaded)."""
    provs = {c: DataProvider(code=c, name=c) for c in ("csv", "b3_cotahist")}
    s.add_all(provs.values())
    s.flush()
    now = datetime.now(UTC)

    # B3 stock, as ingested from COTAHIST (coverage recorded: nothing is downloaded)
    b3 = instruments.create_listing(s, ticker="TSTB3", venue="BVMF", currency="BRL",
                                    instrument_type=InstrumentType.STOCK, instrument_type_source="test",
                                    provider_id=provs["b3_cotahist"].id, provider_symbol="TSTB3@BRTSTBACNOR0")
    bv = sessions("BVMF")
    c = walk(len(bv), 1, 0.018, 30.0)
    div = np.zeros(len(bv))
    div[[200, 450]] = c[[200, 450]] * 0.03
    repo.upsert_bars(s, b3.id, "1d", provs["b3_cotahist"].id, pd.DataFrame(
        {"open": c * 0.998, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 2e5,
         "dividends": div, "split_ratio": 1.0}, index=bv))
    s.add(DataIngestion(asset_id=b3.id, provider_code="b3_cotahist", source_id="TSTB3@BRTSTBACNOR0", frequency="1d",
                        requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(bv),
                        status="success", finished_at=now))

    # US stock and a crypto pair: structured CSV imports (formal sources with SHA-256)
    ny = sessions("XNYS")
    import_structured_csv(s, csv_bytes(ny, walk(len(ny), 2, 0.012, 150.0)), "tstus.csv", CsvSpec(), ticker="TSTUS",
                          venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                          source="synthetic test file", data_dir=str(data_dir))
    cc = sessions("24/7")
    import_structured_csv(s, csv_bytes(cc, walk(len(cc), 3, 0.03, 20000.0)), "btcusd.csv", CsvSpec(),
                          ticker="BTCUSD", venue="COINBASE", currency="USD", instrument_type=InstrumentType.CRYPTO_SPOT,
                          source="synthetic test file", data_dir=str(data_dir))

    # futures chain: quarterly contracts, contango of 0.5 per month, open interest migrating before expiry
    cme = sessions("CMES")
    spot = pd.Series(walk(len(cme), 4, 0.02, 80.0), index=cme)
    oi_spec = CsvSpec(columns={"open_interest": "Open Interest"})
    for dlv in DELIVERIES:
        ltd = last_trade(dlv, cme)
        idx = cme[(cme.date <= ltd) & (cme >= pd.Timestamp(ltd, tz="UTC") - pd.Timedelta(days=400))]
        months = np.array([(dlv.year - d.year) * 12 + dlv.month - d.month for d in idx])
        dtl = np.array([(ltd - d.date()).days for d in idx])
        oi = np.where(dtl > 120, 40000.0, 50000.0 * np.minimum(1.0, dtl / 60.0))
        code = f"TCL{'HMUZ'[dlv.month // 3 - 1]}{dlv.year}"
        register_contract(s, underlying="TCL", contract_code=code, venue="XNYM", currency="USD", contract_month=dlv,
                          last_trade_date=ltd, expiration=ltd, multiplier=1000, multiplier_unit="bbl",
                          quote_unit="bbl", source="synthetic contract specs for tests", today=date(2026, 9, 24))
        import_structured_csv(s, csv_bytes(idx, spot.loc[idx].to_numpy() + 0.5 * months, oi), f"{code}.csv",
                              oi_spec, ticker=code, venue="XNYM", currency="USD",
                              instrument_type=InstrumentType.COMMODITY_FUTURE, source="synthetic settlement prices",
                              data_dir=str(data_dir))

    # CDI and PTAX with full coverage
    days = pd.bdate_range(DATA_START, DATA_END)
    ptax = 5 + np.linspace(0, 0.6, len(days)) + 0.08 * np.sin(np.arange(len(days)) / 6)     # moves both ways
    for code, sid, unit, values in (("CDI", "12", "percent_per_business_day", np.full(len(days), 0.045)),
                                    ("USDBRL_PTAX", "1", "brl_per_unit", ptax)):
        row = DataSeries(code=code, provider_code="bcb", source_id=sid, name=code, unit=unit, frequency="D",
                         category="rates", metadata_={})
        s.add(row)
        s.flush()
        s.add_all([SeriesObservation(series_id=row.id, date=d.date(), value=float(v), retrieved_at=now)
                   for d, v in zip(days, values, strict=True)])
        s.add(DataIngestion(data_series_id=row.id, provider_code="bcb", source_id=sid, frequency="D",
                            requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(days),
                            status="success", finished_at=now))
    s.flush()
