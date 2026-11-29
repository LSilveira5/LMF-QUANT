"""Yahoo Finance via the ``yfinance`` library.

Limitations (documented for users)
----------------------------------
* Unofficial: Yahoo has no public API contract. It can change or rate-limit without notice,
  and Yahoo's terms restrict usage to personal / non-commercial purposes.
* ``Close`` is split-adjusted retroactively but not dividend-adjusted; ``Adj Close`` is
  dividend- and split-adjusted as of the download date.
* Delisted securities are generally unavailable -> survivorship bias for universe studies.
* Intraday history is limited: 1m ~30 days, 5m/15m/30m ~60 days, 1h ~730 days.
* B3 tickers use the ``.SA`` suffix (PETR4 -> PETR4.SA); indices use ``^`` (^BVSP).
* China / Hong Kong (B3.5.4): ``.SS`` Shanghai, ``.SZ`` Shenzhen, ``.HK`` Hong Kong (4 digits, 0700.HK). No
  mainland delisted symbols; an HK code returns only its CURRENT occupant (codes are reused: 0013.HK starts
  2021-06-30); HK history from ~2000; bonus/capitalisation issues appear as splits; Beijing (.BJ) not served.
  Price limits, mainland T+1 and board lots are not modelled by the engine.
* Korea (B3.5.5): ``.KS`` KOSPI (exchange KSC -> XKRX), ``.KQ`` KOSDAQ (KOE -> XKOS); codes are 6 characters, kept
  as text (005930, alphanumeric ETF codes such as 0091P0). History from 2000-01-04 at most (^KS11 from 1996-12-11;
  preferred shares from 2005-09-29); no delisted names (091990.KQ, merged 2023, is empty); zero-volume filler bars on
  XKRX holidays 2000-2015 (withheld by the platform); wrong-suffix phantom listings (005930.KQ, MUTUALFUND) are
  refused at registration; a KOSDAQ -> KOSPI transfer shows the whole history under the CURRENT suffix (068270.KS
  from 2005). Whether volume after 2025-03-04 includes Nextrade is NOT VERIFIED. KONEX is not established.
* Taiwan (B3.5.6): ``.TW`` TWSE (exchange TAI -> XTAI), ``.TWO`` TPEx (TWO -> ROCO); codes are 4-6 alphanumeric
  characters kept as text (2330, 00400A); the suffix is never stripped and a swapped suffix answers EMPTY (2330.TWO,
  6488.TW: DATA NOT AVAILABLE, never a fallback to the other suffix). History from 2000-01-04 at most (2317.TW from
  1993, 8299.TWO from 2007-12-31); no delisted names (2475.TW is empty; 2867.TW returns one stale bar); Close is split-
  adjusted retroactively WITHOUT a split event in the data (0050 1:4 in 2025: Yahoo 45.33 vs official 181.30 on
  2025-06-04; the platform re-checks the last 5 stored closes on every incremental download and re-downloads the
  history on a ratio beyond 0.5% - audit rt7 H2); zero-volume filler bars on library NON-sessions (holidays, typhoon
  days: withheld on the XTAI calendar) and flat zero-volume SUSPENSION bars on real sessions (0050.TW 2025-06-11..17,
  3711.TW 2018-04-20..27: also withheld, rt7 M5); a series that splices a predecessor's history under the current code
  (3711.TW = ASE 2311 before 2018-04-30) is cut at the OFFICIAL listing date (rt7 M6); sessions without a bar (typhoon
  days the library misses, or Yahoo gaps such as 2025-08-01).
* India (B3.5.7): ``.NS`` NSE (exchange NSI -> XNSE) and ``.BO`` BSE (BSE -> XBOM); the suffix is never stripped and a
  code is NSE's symbol text (``M&M.NS``, ``BAJAJ-AUTO.NS``). ``.NS`` history from 1996 at most (the first bar can be an
  anchor on a holiday); ``.BO`` is BROKEN for most equities (RELIANCE.BO, HDFCBANK.BO, INFY.BO, LT.BO answer ONE bar
  with a recent firstTradeDate; BSE numeric scrip codes such as 500325.BO answer EMPTY; TCS.BO has full history from
  2002): a ``.BO`` registration needs a real history or it is refused (DATA NOT AVAILABLE, never a fallback to ``.NS``);
  no delisted or merged names (HDFC.NS, MINDTREE.NS, DHFL.NS are empty; ZOMATO.NS is empty, ETERNAL.NS starts
  2021-07-23); ghost listings (JETAIRWAYS.NS: flat close 34.16 and zero volume for the last 250 sessions: suspension
  fillers, withheld); bonus issues appear as SPLITS (RELIANCE.NS 2017-09-07 and 2024-10-28, factor 2.0 = 1:1 bonus);
  Close is split/bonus-adjusted retroactively, Adj Close is dividend-adjusted too; Muhurat and special-Saturday sessions
  are inconsistently present (Muhurat bars exist, special Saturdays/Sunday do not) and Yahoo carries filler bars on
  closed days (2026-01-15); the instrument type is not reliable (NIFTYBEES.NS is typed EQUITY: an ETF). Yahoo has no ISIN:
  the NSE and BSE listings of one company are never linked by it.
* Europe (B3.5.2, 2026-10-17; the LICENSED source gate stays BLOCKED): sixteen venues, suffix ``.L .PA .AS .BR .LS .IR .DE .F
  .SW .MI .MC .ST .HE .CO .OL .VI`` (exchange LSE PAR AMS BRU LIS ISE GER FRA EBS MIL MCE STO HEL CPH OSL VIE). The suffix is NEVER
  stripped: SHEL.L (London, GBp) and SHELL.AS (Amsterdam, EUR) are two listings of one company, SAN.PA (Sanofi) and SAN.MC
  (Santander) two companies - Yahoo has no ISIN, so no European listings are linked by it. LONDON quotes in PENCE (currency
  ``GBp`` -> GBP x 0.01 through ``assets.price_scale``: prices and dividends are scaled when bars are loaded, volume never), but
  some London lines are labelled GBP (VUKE.L, VUSA.L) or USD (IWDA.L, CSPX.L) by Yahoo - the label is taken from the
  provider, NOT verified: every download of a listing with a price_scale or a European venue is compared with the registered
  currency / scale (the provider's ``currency`` label is in ``bars.attrs["provider_currency"]``) and with the stored closes (a x100
  or x0.01 move of the overlap is a UNIT CHANGE, never a silent re-base), and a mismatch stops the ingestion; ULVR.L up to
  1997-08-26 ALTERNATES between two price levels (83 breaks of a ratio of ~52, not a power of ten: another series spliced under
  the code, 1989-1997) - the grave-data gate ``spliced_series`` stops a new run across it. No delisted names (CRH.IR answers 404,
  cause NOT VERIFIED; ROG.SW answers 404 after Roche's ticker change - the audit names ROP.SW - not a delisting), no
  wrong-suffix phantom was found in the probe (SAP.PA, NESN.DE, SHEL.PA ... answer 404 / empty), but the guard stays. Close is
  split-adjusted retroactively; early histories (1990-2001) of NESN.SW, GSK.L, HSBA.L, VOD.L, AZN.L and G.MI are CLOSE-ONLY (open
  = high = low = close, volume 0 = NOT AVAILABLE, the close moving): under rules_v6 their open / high / low are NaN, their volume
  is unknown and ``next_open`` runs across them are stopped; zero-volume filler bars sit on Christmas, New Year and Easter
  days (withheld under rules_v6); a ``.F`` symbol on Yahoo's FKA is Fukuoka (8354.F), not Frankfurt; implausible dividends exist (UCG.MI 2000-05-22 and 2001-05-21: 6,666.6 against a close of
  about 128; ABI.BR 2008-11-25: 13.04 against 10.3), which the grave-data gate (implausible_dividend) stops. The segment
  (Euronext Growth, AIM, First North) is not visible. Regional German exchanges, IOB and the FTSE / STOXX index families have
  unmapped exchange codes (unknown venue).
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.calendars import EUROPE_EXCHANGE_MIC
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities, RateLimiter
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars, to_session_dates

log = logging.getLogger(__name__)

# Make yfinance raise instead of printing and returning an empty frame: an empty frame after
# a network failure would otherwise be cached as "no data for this period".
yf.config.debug.hide_exceptions = False

_INTERVAL = {
    Frequency.M1: "1m",
    Frequency.M5: "5m",
    Frequency.M15: "15m",
    Frequency.M30: "30m",
    Frequency.H1: "1h",
    Frequency.D1: "1d",
}

# Yahoo exchange codes -> ISO 10383 MIC
YAHOO_EXCHANGE_TO_MIC = {
    "SAO": "BVMF",
    "NYQ": "XNYS",
    "NMS": "XNAS",
    "NGM": "XNAS",
    "NCM": "XNAS",
    "NAS": "XNAS",
    "PCX": "ARCX",
    "ASE": "XASE",
    "BTS": "BATS",
    "SNP": "XNYS",  # S&P indices
    "NIM": "XNAS",  # Nasdaq indices
    "CCC": "CCC",   # CoinMarketCap composite quotes: not a trading venue (calendar 24/7)
    "CCY": "FX",
    # Policy 2026-10-09 (Yahoo = exploratory source outside the licensed base): Asian exchange codes mapped to venues
    # that have a platform calendar or a known zone. Codes observed in yfinance history_metadata (exchangeName /
    # fullExchangeName / exchangeTimezoneName) on 2026-10-09. Indices take the venue MIC, as SNP / NIM do.
    # The listing keeps the exploratory warnings (data_tier.py); a mapped venue never makes Yahoo a licensed source.
    "SHH": "XSHG",  # "Shanghai", Asia/Shanghai: 600519.SS, 000001.SS (SSE Composite index) - B3.5.4
    "SHZ": "XSHE",  # "Shenzhen", Asia/Shanghai: 000001.SZ - B3.5.4 (XSHE: known venue, no calendar yet)
    "HKG": "XHKG",  # "HKSE", Asia/Hong_Kong: 0700.HK, 80700.HK (RMB counter, CNY), ^HSI - B3.5.4
    "JPX": "XTKS",  # "Tokyo", Asia/Tokyo: 7203.T, 6758.T, 1321.T (ETF) - B3.5.3 calendar venue
    # B3.5.5 Korea (decision D-KR1 A, 2026-10-14): yfinance 1.7.0 probes 2026-10-14/15, Asia/Seoul, KRW.
    "KSC": "XKRX",  # "KSE": .KS - 005930.KS, 005935.KS (preferred), 069500.KS / 0091P0.KS (ETFs), ^KS11 (KOSPI)
    "KOE": "XKOS",  # "KOSDAQ": .KQ - 247540.KQ, 086520.KQ, ^KQ11 (KOSDAQ index)
    # B3.5.6 Taiwan (decisions D-TW1 / D-TW2, 2026-10-16): yfinance 1.7.0 probes, Asia/Taipei, TWD.
    "TAI": "XTAI",  # "Taiwan": .TW - 2330.TW, 2317.TW, 0050.TW / 00400A.TW (ETFs), ^TWII (TAIEX index)
    "TWO": "ROCO",  # "Taipei Exchange": .TWO - 6488.TWO, 3105.TWO, 8299.TWO (TPEx, OTC)
    # B3.5.7 India (decision D-IN1, 2026-10-16): yfinance 1.7.0 probes 2026-10-16, Asia/Kolkata, INR. "NSI" is Yahoo's
    # exchangeName for NSE (fullExchangeName "NSE"): .NS equities and ETFs, ^NSEI (NIFTY 50); "BSE" for .BO and ^BSESN.
    "NSI": "XNSE",
    "BSE": "XBOM",
    # B3.5.2 Europe (decision of the user 2026-10-17; the LICENSED source gate stays BLOCKED): yfinance 1.7.0 probes 2026-10-17,
    # history_metadata exchangeName / fullExchangeName / exchangeTimezoneName / currency observed per code. Each code maps ONLY
    # with probe evidence (>= 2 symbols; see the "Europe (B3.5.2)" paragraph of the module docstring). MICs: ISO 10383 file.
    # derived from the ONE European table (calendars.EUROPE_YAHOO; audit rt9 L12). Probe evidence per code (yfinance 1.7.0,
    # 2026-10-17, history_metadata): LSE "LSE" Europe/London GBp (SHEL.L, HSBA.L, AZN.L, ULVR.L, BP.L, GSK.L, VOD.L; GBP / USD ETF
    # lines too); PAR "Paris" (MC.PA, TTE.PA, AIR.PA, OR.PA, SAN.PA, BNP.PA, ^FCHI, ^N100); AMS "Amsterdam" (ASML.AS, INGA.AS,
    # SHELL.AS, UNA.AS, HEIA.AS, PHIA.AS, ^AEX); BRU "Brussels" (ABI.BR, UCB.BR, KBC.BR, ^BFX); LIS "Lisbon" (EDP.LS, GALP.LS, JMT.LS);
    # ISE "Irish" (RYA.IR, BIRG.IR, ^ISEQ); GER fullExchangeName "XETRA" (SAP.DE, SIE.DE, ALV.DE, BAS.DE, DTE.DE, BMW.DE, AIR.DE, ADS.DE,
    # ^GDAXI, ^MDAXI); FRA "Frankfurt" (SAP.F, SIE.F, AIR.F - a SEPARATE venue from Xetra); EBS "Swiss" CHF (NESN.SW, NOVN.SW, UBSG.SW,
    # ZURN.SW, ABBN.SW, ^SSMI); MIL "Milan" (ENI.MI, ISP.MI, UCG.MI, ENEL.MI, RACE.MI, G.MI); MCE (SAN.MC, ITX.MC, BBVA.MC, IBE.MC, TEF.MC,
    # REP.MC, ^IBEX: Bolsa de Madrid, XMAD); STO "Stockholm" SEK (VOLV-B.ST, ERIC-B.ST, ATCO-A.ST); HEL "Helsinki" (NOKIA.HE, SAMPO.HE,
    # KNEBV.HE); CPH "Copenhagen" DKK (NOVO-B.CO, MAERSK-B.CO, DSV.CO); OSL "Oslo" NOK (EQNR.OL, DNB.OL, TEL.OL); VIE "Vienna" (OMV.VI,
    # EBS.VI, VOE.VI, ^ATX; Yahoo's zone for it is Europe/Amsterdam - the venue table says Europe/Vienna).
    **EUROPE_EXCHANGE_MIC,
    # NOT mapped (fail closed, unknown venues; calendars.EUROPE_UNMAPPED_EXCHANGES): "FGI" / "FSI" (FTSE index families: ^FTSE, ^FTMC, ^FTLC, ^FTAS - an index
    # provider, not a venue: declare exchange=XLON at registration, recorded as a user-declared venue), "ZRH" (^STOXX50E,
    # ^STOXX - STOXX Ltd's location, not a trading venue; no currency reported for ^STOXX50E), "STU" / "MUN" / "DUS" / "HAM" /
    # "HAN" / "BER" (regional German exchanges, SAP.SG / .MU / .DU / .HM / .HA), "IOB". "NIM" stays XNAS above: the Nasdaq
    # Nordic indices (^OMXS30, ^OMXC25: NIM / "Nasdaq GIDS", SEK / DKK) would get the US calendar -
    # services/assets.eu_yahoo_guard refuses them unless the user declares the exchange.
    # A Yahoo suffix is NOT evidence of the market: wrong-suffix PHANTOMS exist (005930.KQ -> KOE / MUTUALFUND,
    # 247540.KS -> KOE / MUTUALFUND); services/assets.kr_yahoo_guard refuses them. KONEX (XKON): no Yahoo exchange
    # code observed - NOT mapped.
    # NOT mapped: "OSA" (Osaka; ^N225), "FKA" (Fukuoka; 8354.F) - distinct venues without a platform entry. Beijing (.BJ) is
    # not served by Yahoo.
}

_INSTRUMENT_TO_CLASS = {
    "EQUITY": AssetClass.EQUITY,
    "ETF": AssetClass.ETF,
    "INDEX": AssetClass.INDEX,
    "CURRENCY": AssetClass.FX,
    "CRYPTOCURRENCY": AssetClass.CRYPTO,
    "FUTURE": AssetClass.FUTURE,
    "MUTUALFUND": AssetClass.OTHER,
}


# Yahoo reports many B3 ETFs as instrumentType EQUITY; their official names identify them.
_ETF_NAME = re.compile(r"\b(ETF|FUNDO DE [IÍ]NDICE|CLASSE DE [IÍ]NDICE|ISHARES|INDEX FUND)\b", re.IGNORECASE)


def classify(instrument_type: str | None, name: str | None) -> AssetClass | None:
    cls = _INSTRUMENT_TO_CLASS.get(instrument_type or "", None)
    if cls == AssetClass.EQUITY and name and _ETF_NAME.search(name):
        return AssetClass.ETF
    return cls


def classification_source(instrument_type: str | None, name: str | None) -> str:
    """Provenance of ``classify``: the provider field, or the name pattern when that decided."""
    src = f"yahoo: instrumentType={instrument_type or 'n/a'}"
    if _INSTRUMENT_TO_CLASS.get(instrument_type or "") == AssetClass.EQUITY and name and _ETF_NAME.search(name):
        src += "; ETF by official-name pattern (heuristic, not verified by a classification source)"
    return src


class YahooFinanceProvider(DataProvider):
    code = "yahoo"
    name = "Yahoo Finance"
    # Close is split-adjusted RETROACTIVELY as of the download, and some splits (0050.TW 1:4 in 2025) carry NO split
    # event: every incremental download re-requests the last stored bars and compares closes (service.ensure_bars,
    # audit rt7 H2); a ratio beyond the tolerance re-downloads the history in full.
    rebase_overlap_bars = 5
    rebase_tolerance = 0.005
    # B3.6.1: the dividends / splits embedded in the bars are served as corporate-action records (origin embedded_bars,
    # ``DataProvider.fetch_corporate_actions``); Yahoo publishes NO corporate-actions dataset (no record / payment /
    # announcement dates, amounts split-adjusted as of the download)
    embedded_corporate_actions = True

    def __init__(self, rate_limit_per_minute: int = 60):
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            native_frequencies={
                Frequency.M1: 29,
                Frequency.M5: 59,
                Frequency.M15: 59,
                Frequency.M30: 59,
                Frequency.H1: 729,
                Frequency.D1: None,
            },
            derived_frequencies={
                Frequency.H4: Frequency.H1,
                Frequency.W1: Frequency.D1,
                Frequency.MO1: Frequency.D1,
            },
            asset_classes=(
                AssetClass.EQUITY,
                AssetClass.ETF,
                AssetClass.INDEX,
                AssetClass.FX,
                AssetClass.CRYPTO,
                AssetClass.FUTURE,
            ),
            rate_limit_per_minute=rate_limit_per_minute,
            supplies_adjusted_close=True,
            supplies_corporate_actions=True,
            notes=__doc__.split("Limitations (documented for users)")[1].strip("-\n "),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def fetch_bars(
        self, provider_symbol: str, frequency: Frequency, start: date, end: date
    ) -> pd.DataFrame:
        interval = _INTERVAL[frequency]
        self._limiter.acquire()
        log.info(
            "yahoo fetch", extra={"symbol": provider_symbol, "interval": interval,
                                  "start": str(start), "end": str(end)}
        )
        ticker = yf.Ticker(provider_symbol)
        try:
            raw = ticker.history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),  # Yahoo end is exclusive
                interval=interval,
                auto_adjust=False,
                actions=True,
            )
        except YFPricesMissingError:
            # The ticker exists but has no prices in this range (e.g. before its listing date):
            # a legitimate "no data", safe to record as covered.
            return empty_bars()
        except YFRateLimitError as exc:
            raise ProviderError("Yahoo Finance rate limit reached; try again in a few minutes.") from exc
        except Exception as exc:  # yfinance raises a variety of exception types
            msg = str(exc)
            if "no data" in msg.lower() or "possibly delisted" in msg.lower():
                return empty_bars()
            raise ProviderError(f"Yahoo Finance request failed for {provider_symbol}: {msg}") from exc
        out = self._to_canonical(raw, frequency)
        try:                       # the provider's own unit label, for the ingestion's unit check (rt9 L9); never required
            label = (ticker.history_metadata or {}).get("currency")
        except Exception:  # noqa: BLE001 - metadata is a bonus here, the bars are what was asked for
            label = None
        out.attrs["provider_currency"] = label
        return out

    @staticmethod
    def _to_canonical(raw: pd.DataFrame, frequency: Frequency) -> pd.DataFrame:
        if raw is None or raw.empty:
            return empty_bars()
        df = raw.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
                "Dividends": "dividends",
                "Stock Splits": "split_ratio",
            }
        )
        for col in BAR_COLUMNS:
            if col not in df:
                df[col] = float("nan")
        df = df[BAR_COLUMNS].astype("float64")
        df["dividends"] = df["dividends"].fillna(0.0)
        # Yahoo reports 0 on non-split days; canonical is a multiplicative factor.
        df["split_ratio"] = df["split_ratio"].where(df["split_ratio"] > 0, 1.0)
        if frequency.is_intraday:
            df.index = df.index.tz_convert("UTC").rename("ts")
        else:
            df.index = to_session_dates(df.index)
        return df

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        self._limiter.acquire()
        try:
            t = yf.Ticker(provider_symbol)
            t.history(period="5d", interval="1d")  # populates history_metadata
            meta = t.history_metadata or {}
        except YFRateLimitError as exc:
            raise ProviderError("Yahoo Finance rate limit reached; try again in a few minutes.") from exc
        except Exception as exc:
            msg = str(exc).lower()
            if "no data found" in msg or "possibly delisted" in msg or "http error 404" in msg:
                # Yahoo serves no such symbol (e.g. a delisted / merged name, 091990.KQ; or a retired one answering HTTP 404:
                # ROG.SW, CRH.IR on 2026-10-17): NOT FOUND - DATA NOT AVAILABLE - never an upstream failure, never a guessed
                # instrument (same rule as fetch_bars)
                return None
            raise ProviderError(f"Yahoo Finance metadata failed for {provider_symbol}: {exc}") from exc
        if not meta:
            return None
        first = meta.get("firstTradeDate")
        first_date = pd.Timestamp(first).date() if first is not None else None
        ex = meta.get("exchangeName")
        name = meta.get("longName") or meta.get("shortName")
        return AssetInfo(
            provider_symbol=provider_symbol,
            name=name,
            currency=meta.get("currency"),
            exchange=YAHOO_EXCHANGE_TO_MIC.get(ex, ex),
            timezone=meta.get("exchangeTimezoneName"),
            asset_class=classify(meta.get("instrumentType"), name),
            first_trade_date=first_date,
            classification_source=classification_source(meta.get("instrumentType"), name),
            instrument_type=meta.get("instrumentType"),
        )
