"""Tesouro Direto - official price and rate history of Brazilian government bonds.

Source: Tesouro Transparente (CKAN), dataset "Taxas dos Títulos Ofertados pelo Tesouro Direto",
licence ODbL. One CSV with every bond and date since 2004 (~14.5 MB, 176k rows, updated on
business days). Columns: product, maturity, base date, buy/sell rate (% a.a.), buy/sell/base
unit price (PU, R$).

Mapping to bars (one morning quote per day; there is no intraday OHLC):
* open = high = low = close = PU Venda (the price the Treasury pays a seller that day) -
  conservative mark, consistent with the day's rate. NOT "PU Base": verified on the full
  history, PU Base equals the PREVIOUS business day's PU Venda until September 2021 and equals
  the same day's PU Venda from 2022 on; using it would lag the whole pre-2021 history by a day.
  Rows without a PU Venda are skipped (no mark is fabricated).
* bid = PU Venda (holder sells), ask = PU Compra (investor buys; NaN when not offered)
* dividends = coupon cash per bond on its ex-date. The ex-date is determined from the official
  prices (see ``_add_coupons``: cum/ex repricing at the official rate); only when the prices
  cannot decide, the rule "first base date whose settlement is on or after the coupon date"
  is the fallback. Every choice is logged in ``ex_date_log``
    NTN-F: R$1000 x ((1.10)^0.5 - 1)
    NTN-B: implied VNA x ((1.06)^0.5 - 1), implied VNA = PU / (cotação/100) from the official
           rate of the same bond on the ex-date (transformation recorded in the ingestion)
* a final bar on the maturity date with the redemption value: R$1000 (LTN, NTN-F; NTN-F adds
  its last coupon as a dividend) or the family's implied VNA on that date (NTN-B, NTN-B
  Principal, LFT). If no bond of the family is quoted that day the redemption bar is omitted
  (DATA NOT AVAILABLE) rather than estimated.
"""

from __future__ import annotations

import io
import logging
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities, RateLimiter
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars
from lmf_quant.fixed_income.calendar import BrazilCalendar, tesouro_settlement
from lmf_quant.fixed_income.instruments import TESOURO_TYPES, FixedIncomeInstrument, tesouro_instrument
from lmf_quant.fixed_income.pricing import FlowSet, price

log = logging.getLogger(__name__)

PACKAGE_URL = ("https://www.tesourotransparente.gov.br/ckan/api/3/action/package_show"
               "?id=taxas-dos-titulos-ofertados-pelo-tesouro-direto")
FALLBACK_CSV = ("https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3/"
                "resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/precotaxatesourodireto.csv")
SHORT_TO_PRODUCT = {short: product for product, (_, short, _) in TESOURO_TYPES.items()}
FAMILY = {"IPCA": ("Tesouro IPCA+", "Tesouro IPCA+ com Juros Semestrais"), "SELIC": ("Tesouro Selic",)}


def parse_symbol(symbol: str) -> tuple[str, date]:
    try:
        short, ymd = symbol.upper().split("-")
        return SHORT_TO_PRODUCT[short], datetime.strptime(ymd, "%Y%m%d").date()
    except (ValueError, KeyError):
        raise DataUnavailableError(f"'{symbol}' is not a Tesouro Direto symbol (e.g. NTNB-20350515).") from None


@lru_cache(maxsize=20000)
def _settle(d: date) -> date:
    return tesouro_settlement(d)


class TesouroDiretoProvider(DataProvider):
    code = "tesouro_direto"
    name = "Tesouro Direto (Tesouro Transparente, ODbL)"

    def __init__(self, cache_dir: Path | None = None, timeout: float = 180.0):
        self.cache_dir = Path(cache_dir or get_settings().data_dir) / "tesouro"
        self._timeout = timeout
        self._limiter = RateLimiter(10)
        self._df: pd.DataFrame | None = None
        self._df_mtime: float | None = None
        self.ex_date_log: list[dict] = []  # how each coupon ex-date was determined (lineage)
        self._caps = ProviderCapabilities(
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.FIXED_INCOME,), rate_limit_per_minute=10,
            supplies_adjusted_close=False, supplies_corporate_actions=True,
            notes="Official daily PU and rates of every Tesouro Direto bond since 2004 (morning quote). "
                  "Coupons derived from contractual terms; redemption at maturity. Licence ODbL.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    # --- dataset ---------------------------------------------------------------------------

    def _csv_path(self) -> Path:
        return self.cache_dir / "precotaxatesourodireto.csv"

    def _download(self) -> Path:
        path = self._csv_path()
        if path.exists() and datetime.now(UTC) - datetime.fromtimestamp(path.stat().st_mtime, UTC) < timedelta(hours=12):
            return path
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._limiter.acquire()
        url = FALLBACK_CSV
        try:
            meta = httpx.get(PACKAGE_URL, timeout=60)
            if meta.status_code == 200:
                csvs = [r for r in meta.json()["result"]["resources"] if r.get("format", "").upper() == "CSV"]
                if csvs:
                    url = csvs[0]["url"]
            log.info("tesouro direto download", extra={"url": url})
            resp = httpx.get(url, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            if path.exists():
                log.warning("tesouro direto refresh failed; using cached file", extra={"error": str(exc)})
                return path
            raise ProviderError(f"Tesouro Direto download failed: {exc}") from exc
        if resp.status_code != 200 or not resp.content.startswith(b"Tipo Titulo"):
            if path.exists():
                return path
            raise ProviderError(f"Tesouro Direto returned HTTP {resp.status_code}.")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.replace(path)
        return path

    def dataset(self) -> pd.DataFrame:
        path = self._download()
        mtime = path.stat().st_mtime
        if self._df is None or self._df_mtime != mtime:
            raw = pd.read_csv(path, sep=";", decimal=",", encoding="latin-1")
            self._df = pd.DataFrame({
                "product": raw["Tipo Titulo"], "maturity": pd.to_datetime(raw["Data Vencimento"], format="%d/%m/%Y").dt.date,
                "base": pd.to_datetime(raw["Data Base"], format="%d/%m/%Y").dt.date,
                "ask_rate": raw["Taxa Compra Manha"], "bid_rate": raw["Taxa Venda Manha"],
                "ask_price": raw["PU Compra Manha"], "bid_price": raw["PU Venda Manha"], "ref_price": raw["PU Base Manha"],
            }).drop_duplicates(["product", "maturity", "base"], keep="last").sort_values(["product", "maturity", "base"])
            self._df_mtime = mtime
        return self._df

    def instruments(self) -> list[FixedIncomeInstrument]:
        pairs = self.dataset()[["product", "maturity"]].drop_duplicates()
        return [tesouro_instrument(p, m) for p, m in pairs.itertuples(index=False) if p in TESOURO_TYPES]

    # --- implied VNA -----------------------------------------------------------------------

    def implied_vna(self, product: str, maturity: date, base: date, rate_pct: float, pu: float) -> float | None:
        inst = tesouro_instrument(product, maturity)
        s = _settle(base)
        if not inst.pricing_supported or s >= inst.maturity or not np.isfinite(rate_pct) or not np.isfinite(pu):
            return None
        fs, _ = inst.flow_set(s, calendar_as_of=base)
        quote = price(fs, rate_pct / 100.0)
        return pu / (quote / 100.0)

    def family_vna(self, indexer: str, day: date) -> float | None:
        """Median implied VNA across all bonds of the family quoted on ``day``."""
        df = self.dataset()
        rows = df[(df["base"] == day) & df["product"].isin(FAMILY[indexer])]
        vals = [v for r in rows.itertuples() if (v := self.implied_vna(r.product, r.maturity, r.base, r.bid_rate, r.bid_price))]
        return float(np.median(vals)) if vals else None

    # --- DataProvider ----------------------------------------------------------------------

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        if frequency != Frequency.D1:
            raise ProviderError("Tesouro Direto provides daily quotes only.")
        product, maturity = parse_symbol(provider_symbol)
        inst = tesouro_instrument(product, maturity)
        df = self.dataset()
        rows = df[(df["product"] == product) & (df["maturity"] == maturity) & df["bid_price"].notna()]
        if rows.empty:
            return empty_bars()
        idx = pd.DatetimeIndex(pd.to_datetime(rows["base"])).tz_localize("UTC").rename("ts")
        ref = rows["bid_price"].to_numpy(dtype=float)
        bars = pd.DataFrame({"open": ref, "high": ref, "low": ref, "close": ref, "adj_close": np.nan, "volume": np.nan,
                             "dividends": 0.0, "split_ratio": 1.0, "bid": rows["bid_price"].to_numpy(dtype=float),
                             "ask": rows["ask_price"].to_numpy(dtype=float)}, index=idx)
        bars = self._add_coupons(bars, rows, inst)
        bars = self._add_redemption(bars, inst)
        mask = (bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index <= pd.Timestamp(end, tz="UTC"))
        return bars[mask][BAR_COLUMNS + ["bid", "ask"]]

    def _add_coupons(self, bars: pd.DataFrame, rows: pd.DataFrame, inst: FixedIncomeInstrument) -> pd.DataFrame:
        """Coupon cash on its ex-date, where the ex-date is DETERMINED FROM THE OFFICIAL PRICES:
        for each quote near a coupon, the official rate is used to price the bond both with and
        without that coupon, and the hypothesis matching the official PU (NTN-F) or the
        coupon-free NTN-B Principal VNA of the same day (NTN-B) wins. The Tesouro cut-off
        convention changed over time (sometimes one business day before the payment date), so a
        fixed rule is only the fallback, and every choice is recorded in ``self.ex_date_log``."""
        if not inst.coupon_frequency or not inst.pricing_supported:
            return bars
        bases = list(rows["base"])
        settles = [_settle(b) for b in bases]
        for c in inst.coupon_dates():
            if c >= inst.maturity:
                continue  # the last coupon is paid with the redemption
            near = [i for i, st in enumerate(settles) if c - timedelta(days=10) <= st <= c + timedelta(days=6)]
            if not near:
                continue  # coupon outside the data range
            ex_i, method = None, "official prices"
            for i in near:
                verdict = self._is_ex(inst, rows.iloc[i], c)
                if verdict is None:
                    ex_i, method = None, None
                    break
                if verdict:
                    ex_i = i
                    break
            if method is None:  # undecidable from prices: rule = first quote settling on/after c
                ex_i = next((i for i in near if settles[i] >= c), None)
                method = "rule: settlement >= coupon date"
            if ex_i is None:
                continue
            amount = inst.coupon_amount()
            if inst.quote_basis == "percent_of_vna":
                r = rows.iloc[ex_i]
                vna = self._vna_reference(r["base"]) or self.implied_vna(r["product"], r["maturity"], r["base"],
                                                                          r["bid_rate"], r["bid_price"])
                if vna is None:
                    continue
                amount = vna * amount / 100.0
            bars.iloc[ex_i, bars.columns.get_loc("dividends")] += amount
            self.ex_date_log.append({"symbol": inst.symbol, "coupon_date": c.isoformat(),
                                     "ex_date": bases[ex_i].isoformat(), "method": method})
        return bars

    def _cum_ex_quotes(self, inst: FixedIncomeInstrument, base: date, rate_pct: float, c: date) -> tuple[float, float]:
        """Quote (PU or % of VNA) at the official rate with the coupon ``c`` included / excluded."""
        s = _settle(base)
        cal = BrazilCalendar(base)
        flows = [f for f in inst.schedule() if f.date >= c]
        t = np.array([max(cal.business_days(s, f.date), 0) / 252.0 for f in flows])
        amounts = np.array([f.amount for f in flows])
        y = rate_pct / 100.0
        cum = price(FlowSet(t, amounts), y)
        ex = price(FlowSet(t[1:], amounts[1:]), y) if len(flows) > 1 else 0.0
        return cum, ex

    def _is_ex(self, inst: FixedIncomeInstrument, row, c: date) -> bool | None:
        if not np.isfinite(row["bid_rate"]) or not np.isfinite(row["bid_price"]):
            return None
        cum, ex = self._cum_ex_quotes(inst, row["base"], row["bid_rate"], c)
        if inst.quote_basis == "pu":
            return abs(ex - row["bid_price"]) < abs(cum - row["bid_price"])
        ref = self._vna_reference(row["base"])
        if ref is None:
            return None
        vna_cum, vna_ex = row["bid_price"] / (cum / 100.0), row["bid_price"] / (ex / 100.0)
        return abs(vna_ex - ref) < abs(vna_cum - ref)

    def _vna_reference(self, day: date) -> float | None:
        """IPCA VNA from the zero-coupon NTN-B Principal quoted on ``day`` (no coupon ambiguity)."""
        df = self.dataset()
        rows = df[(df["base"] == day) & (df["product"] == "Tesouro IPCA+")]
        vals = [v for r in rows.itertuples() if (v := self.implied_vna(r.product, r.maturity, r.base, r.bid_rate, r.bid_price))]
        return float(np.median(vals)) if vals else None

    def _add_redemption(self, bars: pd.DataFrame, inst: FixedIncomeInstrument) -> pd.DataFrame:
        ts = pd.Timestamp(inst.maturity, tz="UTC")
        if ts in bars.index or ts > pd.Timestamp.now(tz="UTC"):
            return bars
        if inst.quote_basis == "pu":
            value, final_coupon = inst.face_value, (inst.coupon_amount() if inst.coupon_frequency else 0.0)
        else:
            if not inst.pricing_supported:
                return bars
            vna = self.family_vna(inst.indexer, inst.maturity)
            if vna is None:
                log.warning("redemption value not available", extra={"symbol": inst.symbol})
                return bars
            value = vna
            final_coupon = vna * inst.coupon_amount() / 100.0 if inst.coupon_frequency else 0.0
        row = pd.DataFrame({"open": value, "high": value, "low": value, "close": value, "adj_close": np.nan,
                            "volume": np.nan, "dividends": final_coupon, "split_ratio": 1.0, "bid": value, "ask": np.nan},
                           index=pd.DatetimeIndex([ts], name="ts"))
        return pd.concat([bars, row])

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        product, maturity = parse_symbol(provider_symbol)
        df = self.dataset()
        rows = df[(df["product"] == product) & (df["maturity"] == maturity)]
        if rows.empty:
            return None
        return AssetInfo(provider_symbol=provider_symbol.upper(), name=f"{product} {maturity:%d/%m/%Y}", currency="BRL",
                         exchange="TESOURO_DIRETO", timezone="America/Sao_Paulo", asset_class=AssetClass.FIXED_INCOME,
                         first_trade_date=rows["base"].min())

    def quotes(self, provider_symbol: str) -> pd.DataFrame:
        product, maturity = parse_symbol(provider_symbol)
        df = self.dataset()
        return df[(df["product"] == product) & (df["maturity"] == maturity)]


def read_csv_bytes(content: bytes) -> pd.DataFrame:  # pragma: no cover - used by tests/tools
    return pd.read_csv(io.BytesIO(content), sep=";", decimal=",", encoding="latin-1")
