"""Academic factor-return libraries (daily factor returns as time series).

NEFIN - Center for Research in Financial Economics, University of São Paulo (Brazil)
    https://nefin.com.br/nefindata/risk-factors/nefin_factors.csv  (public, no key)
    Verified 2026-09-24: one CSV, daily from 2001-01-02, columns Date, Rm_minus_Rf, SMB, HML,
    WML, IML, Risk_Free; returns in DECIMAL (0.0066 = 0.66%). Fama-French methodology adapted
    to the Brazilian market (methodology PDF on the site). Updated roughly monthly (the file
    ended 2026-07-03 when verified). Cite: NEFIN (year). Risk Factors. NEFIN-USP.

Kenneth R. French Data Library (US, CRSP based)
    https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/<file>_CSV.zip  (public)
    Verified 2026-09-24: zip with one CSV; text header, a line starting with ',' holding the
    column names, rows 'YYYYMMDD, v1, v2...', a blank line and a copyright line. Returns in
    PERCENT; -99.99 / -999 mean missing (dropped, never filled). Files used here:
      F-F_Research_Data_Factors_daily         Mkt-RF, SMB, HML, RF   (from 1926-07-01)
      F-F_Research_Data_5_Factors_2x3_daily   Mkt-RF, SMB, HML, RMW, CMA, RF (from 1963-07-01)
      F-F_Momentum_Factor_daily               Mom (from 1926-11-03)
    Copyright Eugene F. Fama and Kenneth R. French; cite the library.

Units: ``return_decimal`` / ``return_percent`` = the return of the factor portfolio ON the
observation date (known at that day's close). Market factors are already excess returns
(Rm-Rf / Mkt-RF) and SMB/HML/... are long-short: none of them should have the risk-free rate
subtracted again.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

NEFIN_URL = "https://nefin.com.br/nefindata/risk-factors/nefin_factors.csv"
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{file}_CSV.zip"
CACHE_SECONDS = 12 * 3600   # the files are revised/extended periodically: re-read after this

_NEFIN_COLUMNS = {
    "MKT": ("Rm_minus_Rf", "Market excess return (Rm - Rf)"),
    "SMB": ("SMB", "Size (small minus big)"),
    "HML": ("HML", "Value (high minus low book-to-market)"),
    "WML": ("WML", "Momentum (winners minus losers)"),
    "IML": ("IML", "Illiquidity (illiquid minus liquid)"),
    "RF": ("Risk_Free", "Risk-free rate (daily return)"),
}
_FRENCH = {
    "FF3": ("F-F_Research_Data_Factors_daily", ("Mkt-RF", "SMB", "HML", "RF")),
    "FF5": ("F-F_Research_Data_5_Factors_2x3_daily", ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")),
    "MOM": ("F-F_Momentum_Factor_daily", ("Mom",)),
}
_FRENCH_NAMES = {"Mkt-RF": "Market excess return (Mkt - RF)", "SMB": "Size (small minus big)",
                 "HML": "Value (high minus low)", "RMW": "Profitability (robust minus weak)",
                 "CMA": "Investment (conservative minus aggressive)", "RF": "Risk-free rate (daily return)",
                 "Mom": "Momentum (high minus low prior return)"}


class _Http:
    def __init__(self, timeout: float):
        self._timeout = timeout
        self._limiter = RateLimiter(30)

    def get(self, url: str) -> bytes:
        self._limiter.acquire()
        try:
            resp = httpx.get(url, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Download failed ({url}): {exc}") from exc
        if resp.status_code == 404:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {url} returned HTTP 404.")
        if resp.status_code != 200:
            raise ProviderError(f"{url} returned HTTP {resp.status_code}.")
        return resp.content


def parse_nefin(content: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content))
    missing = ({c for c, _ in _NEFIN_COLUMNS.values()} | {"Date"}) - set(df.columns)
    if missing:
        raise ProviderError(f"NEFIN file layout changed: missing columns {sorted(missing)}.")
    df.index = pd.DatetimeIndex(pd.to_datetime(df["Date"]), name="date")
    return df[[c for c, _ in _NEFIN_COLUMNS.values()]].apply(pd.to_numeric, errors="coerce")


def parse_french(content: bytes) -> pd.DataFrame:
    """First table of a French daily CSV zip (header line starts with ',')."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    try:
        head = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    except StopIteration:
        raise ProviderError("Kenneth French file layout changed: no header line starting with ','.") from None
    cols = [c.strip() for c in lines[head].split(",")[1:]]
    rows = []
    for ln in lines[head + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != len(cols) + 1 or not parts[0].isdigit() or len(parts[0]) != 8:
            break                                                     # end of the daily table
        rows.append(parts)
    if not rows:
        raise ProviderError("Kenneth French file has no daily rows.")
    df = pd.DataFrame([r[1:] for r in rows], columns=cols, index=pd.DatetimeIndex(
        pd.to_datetime([r[0] for r in rows], format="%Y%m%d"), name="date")).apply(pd.to_numeric, errors="coerce")
    return df.mask(df <= -99.99)                                     # documented missing-value codes


class NEFINProvider(DataProvider):
    code = "nefin"
    name = "NEFIN-USP risk factors (Brazil)"
    supports_series = True

    def __init__(self, timeout: float = 120.0):
        self._http = _Http(timeout)
        self._frame: tuple[float, pd.DataFrame] | None = None
        self._caps = ProviderCapabilities(series=SeriesCapability(supported=True), native_frequencies={},
                                          rate_limit_per_minute=30,
                                          notes="Public CSV, daily factor returns (decimal). Cite NEFIN-USP.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return [SeriesInfo(provider=self.code, source_id=k, code=f"NEFIN:{k}", name=f"NEFIN {name}",
                           unit="return_decimal", frequency=F.DAILY, currency="BRL", country="BR", category="factors",
                           description=f"NEFIN daily {name}, column {col} of nefin_factors.csv.",
                           notes="Long-short / excess return: do not subtract the risk-free rate."
                                 if k != "RF" else "Daily risk-free return used by NEFIN.")
                for k, (col, name) in _NEFIN_COLUMNS.items()]

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if source_id not in _NEFIN_COLUMNS:
            raise DataUnavailableError(f"NEFIN has no factor '{source_id}' (known: {sorted(_NEFIN_COLUMNS)}).")
        if self._frame is None or time.monotonic() - self._frame[0] > CACHE_SECONDS:
            log.info("nefin download")
            self._frame = (time.monotonic(), parse_nefin(self._http.get(NEFIN_URL)))
        s = self._frame[1][_NEFIN_COLUMNS[source_id][0]].dropna()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        return s.to_frame("value")


class KenFrenchProvider(DataProvider):
    code = "french"
    name = "Kenneth R. French Data Library (US factors)"
    supports_series = True

    def __init__(self, timeout: float = 120.0):
        self._http = _Http(timeout)
        self._frames: dict[str, tuple[float, pd.DataFrame]] = {}
        self._caps = ProviderCapabilities(series=SeriesCapability(supported=True), native_frequencies={},
                                          rate_limit_per_minute=30,
                                          notes="Public CSV zips, daily factor returns (percent). Cite Fama/French.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        out = []
        for key, (file, cols) in _FRENCH.items():
            for c in cols:
                out.append(SeriesInfo(
                    provider=self.code, source_id=f"{key}:{c}", code=f"FF:{key}:{c}".upper(),
                    name=f"Fama-French {key} {_FRENCH_NAMES[c]}", unit="return_percent", frequency=F.DAILY,
                    currency="USD", country="US", category="factors",
                    description=f"Kenneth French Data Library, {file}.csv, column {c}.",
                    notes="Long-short / excess return: do not subtract the risk-free rate." if c != "RF"
                          else "Daily T-bill return used by the library."))
        return out

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        key, _, col = source_id.partition(":")
        if key not in _FRENCH or col not in _FRENCH[key][1]:
            raise DataUnavailableError(f"Kenneth French library: unknown series '{source_id}'.")
        if key not in self._frames or time.monotonic() - self._frames[key][0] > CACHE_SECONDS:
            log.info("french download", extra={"file": _FRENCH[key][0]})
            raw = self._http.get(FRENCH_URL.format(file=_FRENCH[key][0]))
            self._frames[key] = (time.monotonic(), parse_french(raw))
        df = self._frames[key][1]
        if col not in df.columns:
            raise ProviderError(f"Kenneth French file {_FRENCH[key][0]} has no column {col} anymore.")
        s = df[col].dropna()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        return s.to_frame("value")
