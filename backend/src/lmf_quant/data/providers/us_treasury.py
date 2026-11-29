"""US Department of the Treasury - Daily Treasury Par Yield Curve Rates.

Official CSV (no key), one request per calendar year:
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/<YEAR>/all?type=daily_treasury_yield_curve&field_tdr_date_value=<YEAR>&page&_format=csv

Values are par yields in percent (bond-equivalent, semiannual compounding) on the CMT curve.
Tenor columns change over time (e.g. '1.5 Month' and '4 Mo' were added later); a tenor that
is absent on a date is simply missing - nothing is interpolated here.
"""

from __future__ import annotations

import io
import logging
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability

log = logging.getLogger(__name__)

URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
       "{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv")

# column label -> (tenor label, tenor in years)
TENORS = {
    "1 Mo": ("1M", 1 / 12), "1.5 Month": ("6W", 1.5 / 12), "2 Mo": ("2M", 2 / 12), "3 Mo": ("3M", 0.25),
    "4 Mo": ("4M", 4 / 12), "6 Mo": ("6M", 0.5), "1 Yr": ("1Y", 1.0), "2 Yr": ("2Y", 2.0), "3 Yr": ("3Y", 3.0),
    "5 Yr": ("5Y", 5.0), "7 Yr": ("7Y", 7.0), "10 Yr": ("10Y", 10.0), "20 Yr": ("20Y", 20.0), "30 Yr": ("30Y", 30.0),
}


class USTreasuryProvider(DataProvider):
    code = "us_treasury"
    name = "US Treasury - Daily Par Yield Curve"
    supports_curves = True

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 30):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            native_frequencies={}, rate_limit_per_minute=rate_limit_per_minute,
            notes="Official par yield curve (CMT), percent, semiannual bond-equivalent. One CSV per year.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def fetch_curve(self, start: date, end: date) -> pd.DataFrame:
        """Long format: date, tenor, tenor_years, value (percent)."""
        frames = []
        for year in range(start.year, end.year + 1):
            self._limiter.acquire()
            log.info("us treasury curve fetch", extra={"year": year})
            try:
                resp = httpx.get(URL.format(year=year), timeout=self._timeout, follow_redirects=True)
            except httpx.HTTPError as exc:
                raise ProviderError(f"US Treasury request failed: {exc}") from exc
            if resp.status_code != 200 or not resp.text.startswith("Date"):
                raise ProviderError(f"US Treasury returned HTTP {resp.status_code}: {resp.text[:120]}")
            raw = pd.read_csv(io.StringIO(resp.text))
            raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y")
            long = raw.melt(id_vars="Date", var_name="column", value_name="value").dropna(subset=["value"])
            long = long[long["column"].isin(TENORS)]
            long["tenor"] = long["column"].map(lambda c: TENORS[c][0])
            long["tenor_years"] = long["column"].map(lambda c: TENORS[c][1])
            frames.append(long.rename(columns={"Date": "date"})[["date", "tenor", "tenor_years", "value"]])
        if not frames:
            return pd.DataFrame(columns=["date", "tenor", "tenor_years", "value"])
        df = pd.concat(frames)
        mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
        out = df[mask].sort_values(["date", "tenor_years"]).reset_index(drop=True)
        if out.duplicated(["date", "tenor"]).any():
            raise ProviderError("US Treasury returned duplicate date/tenor observations.")
        out.attrs.update({"provider": self.code, "source": "US Treasury CMT",
                          "frequency": "daily", "unit": "percent", "calendar": "US business days"})
        return out

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        tenor = source_id.upper()
        curve = self.fetch_curve(start, end)
        rows = curve[curve["tenor"] == tenor][["date", "value"]].copy()
        if rows.empty:
            raise ProviderError(f"DATA NOT AVAILABLE: Treasury tenor '{source_id}' is unavailable.")
        out = rows.set_index("date").rename_axis("date")
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": "percent",
                          "frequency": "daily", "calendar": "US business days"})
        return out
