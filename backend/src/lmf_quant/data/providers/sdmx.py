"""Generic SDMX 2.1 RESTful *data* client (one series per request, CSV representation).

Shared by every statistical-agency provider that speaks SDMX REST: ECB Data Portal (``csvdata`` with a KEY column)
and Eurostat (standard SDMX-CSV 1.0: DATAFLOW + dimension columns; options ``csv_format``, ``no_data``,
``whole_years``). BIS is NOT implemented (API terms unread); OECD (terms unreadable) and IMF (automated bulk
download prohibited without permission) were skipped in F6. It is a transport + parser, not a provider: the
provider owns its catalogue, licence and originator policy.

Request shape (SDMX 2.1 REST): ``<entry_point>/data/<FLOW>/<KEY>?startPeriod=..&endPeriod=..&format=csvdata``.
Only a single, fully specified series key is accepted: wildcards (an empty dimension, ``D..EUR``) and the OR
operator (``USD+JPY``) would return several series in one frame, so they are rejected up front.

HTTP status semantics (ECB "Status codes" page, read 2026-10-07):

* 200 with rows               -> observations;
* 200 with an EMPTY body      -> the series has no observation in the window (observed on the ECB API for a
                                 holiday-only window and for a window before the series' first observation);
* 404 "No results found"      -> DATA NOT AVAILABLE (``DataUnavailableError``: unknown flow / key);
* 304, 400, 406, 500, 501, 503 and anything else -> ``ProviderError`` (never an empty frame).

CSV layout (``format=csvdata``, observed on the ECB API 2026-10-07): one row per observation, a ``KEY`` column with
``<FLOW>.<KEY>``, the dimension columns, ``TIME_PERIOD``, ``OBS_VALUE``, observation attributes (``OBS_STATUS``,
...) and series attributes repeated on every row (``UNIT``, ``UNIT_MULT``, ``DECIMALS``, ``TITLE``, ...; which ones
exist depends on the dataflow's DSD). Values are kept exactly as published: ``UNIT_MULT`` is recorded, never
applied; missing observations (empty / ``NaN`` ``OBS_VALUE``) are dropped, never filled.

Vintages: SDMX ``includeHistory=true`` returns previous versions only in the SDMX-ML messages (one data set per
version, ``validFromDate``); the CSV representation carries no version column, so this client does NOT expose
vintages. Revisions are detected downstream by ``series_revisions`` (value changes between downloads).
"""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import RateLimiter

log = logging.getLogger(__name__)

_ID = r"[A-Za-z0-9_@$\-]+"
_FLOW_RE = re.compile(rf"^{_ID}$")
_KEY_RE = re.compile(rf"^{_ID}(\.{_ID})*$")      # every dimension given: no empty part, no '+'
_REQUIRED = ("TIME_PERIOD", "OBS_VALUE")
_MISSING_TOKENS = {"", "NaN", "nan", "NA"}


def split_source_id(source_id: str) -> tuple[str, str]:
    """``'EXR/D.USD.EUR.SP00.A'`` -> ``('EXR', 'D.USD.EUR.SP00.A')``; anything else is not a single series id."""
    if not isinstance(source_id, str) or source_id.strip() != source_id or source_id.count("/") != 1:
        raise DataUnavailableError(f"SDMX series id '{source_id}' must be '<FLOW>/<KEY>' (one fully specified series).")
    flow, key = source_id.split("/")
    if not _FLOW_RE.match(flow) or not _KEY_RE.match(key):
        raise DataUnavailableError(
            f"SDMX series id '{source_id}' is not a single fully specified series (wildcards, empty dimensions and "
            "the '+' operator are not accepted).")
    return flow, key


def _period(token: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """SDMX reporting period -> (observation date = period start, period end or None for a day)."""
    t = token.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return pd.Timestamp(t), None
    if m := re.fullmatch(r"(\d{4})-(\d{2})", t):
        p = pd.Period(year=int(m[1]), month=int(m[2]), freq="M")
    elif m := re.fullmatch(r"(\d{4})-Q([1-4])", t):
        p = pd.Period(year=int(m[1]), quarter=int(m[2]), freq="Q")
    elif m := re.fullmatch(r"(\d{4})-S([12])", t):
        start = pd.Timestamp(year=int(m[1]), month=1 if m[2] == "1" else 7, day=1)
        return start, (start + pd.DateOffset(months=6) - pd.Timedelta(days=1)).normalize()
    elif re.fullmatch(r"\d{4}", t):
        p = pd.Period(year=int(t), freq="Y")
    else:
        raise ProviderError(f"SDMX: unsupported TIME_PERIOD '{token}' (weekly and other periods are not handled).")
    return p.start_time.normalize(), p.end_time.normalize()


@dataclass(frozen=True)
class SdmxSeries:
    """Observations of one series plus the series attributes as published (first row; checked constant)."""

    observations: pd.DataFrame            # index date (naive), column value (+ period_end for non-daily periods)
    attributes: dict[str, str] = field(default_factory=dict)
    obs_status_counts: dict[str, int] = field(default_factory=dict)
    dropped_missing: int = 0


_NON_DIMENSION_COLUMNS = {"LAST UPDATE"}     # Eurostat SDMX-CSV: a column between DATAFLOW and the dimensions


def _check_identity(raw: pd.DataFrame, flow: str, key: str, label: str) -> None:
    """Every row must belong to the requested series.

    * ECB ``csvdata``: a ``KEY`` column equal to ``<FLOW>.<KEY>``;
    * standard SDMX-CSV 1.0 (Eurostat): a ``DATAFLOW`` column (``AGENCY:FLOW(version)``) followed by the dimension
      columns in DSD order (plus known non-dimension columns, e.g. ``LAST UPDATE``) up to ``TIME_PERIOD``; the
      dimension values joined by '.' must equal the requested key.
    """
    expected = f"{flow}.{key}"
    if "KEY" in raw.columns:
        keys = set(raw["KEY"])
        if keys != {expected}:
            raise ProviderError(f"{label}: response holds series {sorted(keys)[:5]}, expected only '{expected}'.")
        return
    if "DATAFLOW" not in raw.columns:
        raise ProviderError(f"{label}: CSV has neither KEY nor DATAFLOW column; the series identity of the rows "
                            "cannot be verified.")
    flows = set(raw["DATAFLOW"])
    pattern = re.compile(rf"^(?:[A-Za-z0-9_.@-]+:)?{re.escape(flow)}(?:\([^)]*\))?$", re.IGNORECASE)
    if not all(pattern.match(f) for f in flows):
        raise ProviderError(f"{label}: response dataflow {sorted(flows)[:3]} is not '{flow}'.")
    cols = list(raw.columns)
    dims = [c for c in cols[cols.index("DATAFLOW") + 1:cols.index("TIME_PERIOD")] if c not in _NON_DIMENSION_COLUMNS]
    parts = key.split(".")
    if len(dims) != len(parts):
        raise ProviderError(f"{label}: {len(dims)} dimension columns {dims} for a {len(parts)}-part key '{key}'.")
    got = set(raw[dims].astype(str).agg(".".join, axis=1).str.upper())
    if got != {key.upper()}:
        raise ProviderError(f"{label}: response holds series {sorted(got)[:5]}, expected only '{key}'.")


def parse_sdmx_csv(text: str, flow: str, key: str, *, label: str = "SDMX",
                   series_attributes: tuple[str, ...] = ("UNIT", "UNIT_MULT", "DECIMALS", "TITLE", "TITLE_COMPL",
                                                         "SOURCE_AGENCY", "COMPILING_ORG", "PROVIDER_FM",
                                                         "UNIT_MEASURE", "COLLECTION", "TIME_FORMAT",
                                                         "LAST UPDATE")) -> SdmxSeries:
    """Parse a one-series CSV body (ECB ``csvdata`` or standard SDMX-CSV 1.0). An empty body is "no observation in
    the window"; any layout surprise (missing columns, another series, duplicated or unparseable periods,
    non-numeric values) is a ProviderError."""
    if not text.strip():
        return SdmxSeries(pd.DataFrame({"value": pd.Series(dtype="float64")},
                                       index=pd.DatetimeIndex([], name="date")))
    if text.lstrip().startswith("<"):
        raise ProviderError(f"{label}: expected CSV, got markup: {text.strip()[:120]!r}")
    try:
        raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ProviderError(f"{label}: unreadable CSV: {exc}") from exc
    missing = [c for c in _REQUIRED if c not in raw.columns]
    if missing:
        raise ProviderError(f"{label}: CSV layout changed, missing columns {missing}: {list(raw.columns)[:12]}")
    expected = f"{flow}.{key}"
    _check_identity(raw, flow, key, label)
    attrs: dict[str, str] = {}
    for col in series_attributes:
        if col in raw.columns:
            vals = set(raw[col])
            if len(vals) != 1:
                raise ProviderError(f"{label}: series attribute {col} varies inside one series: {sorted(vals)[:5]}")
            attrs[col] = vals.pop()
    is_missing = raw["OBS_VALUE"].str.strip().isin(_MISSING_TOKENS)
    values = pd.to_numeric(raw["OBS_VALUE"].where(~is_missing), errors="coerce")
    bad = values.isna() & ~is_missing
    if bad.any():
        sample = raw.loc[bad, "OBS_VALUE"].head(3).tolist()
        raise ProviderError(f"{label}: non-numeric OBS_VALUE {sample} in '{expected}'.")
    periods = [_period(t) for t in raw["TIME_PERIOD"]]
    index = pd.DatetimeIndex([p[0] for p in periods], name="date")
    out = pd.DataFrame({"value": values.to_numpy(dtype="float64")}, index=index)
    if any(p[1] is not None for p in periods):
        out["period_end"] = [p[1] for p in periods]
    if out.index.duplicated().any():
        raise ProviderError(f"{label}: duplicated TIME_PERIOD in '{expected}'.")
    flag = next((c for c in ("OBS_STATUS", "OBS_FLAG") if c in raw.columns), None)
    status = raw[flag].value_counts().to_dict() if flag else {}
    dropped = int(is_missing.sum())
    out = out[~is_missing.to_numpy()].sort_index()
    return SdmxSeries(out, attrs, {str(k): int(v) for k, v in status.items()}, dropped)


class SdmxRestClient:
    """Transport for one SDMX REST entry point (rate limited, explicit errors)."""

    def __init__(self, entry_point: str, label: str, timeout: float = 60.0, rate_limit_per_minute: int | None = 30,
                 csv_format: str = "csvdata", no_data: Callable[[httpx.Response], bool] | None = None,
                 whole_years: bool = False):
        """``csv_format``: value of the ``format`` parameter (ECB ``csvdata``; Eurostat ``SDMX-CSV``).
        ``no_data``: recognizes an agency-specific "no observation in the window" answer that is not an empty
        200 (Eurostat answers HTTP 400 naming TIME_PERIOD) - such an answer becomes an empty frame.
        ``whole_years``: request whole calendar years and keep the observations dated inside [start, end]. Needed
        where the agency returns only periods ENTIRELY inside the window (Eurostat: 2024-01-15..2024-03-10 returns
        February only), which would otherwise leave permanent holes in the coverage of monthly/quarterly series
        (observation date = period start)."""
        self.entry_point = entry_point.rstrip("/")
        self.label = label
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._format = csv_format
        self._no_data = no_data
        self._whole_years = whole_years

    def data_url(self, flow: str, key: str) -> str:
        return f"{self.entry_point}/data/{flow}/{key}"

    def _get(self, url: str, params: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.get(url, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.label} request failed: {exc}") from exc

    def fetch_series(self, flow: str, key: str, start: date, end: date) -> SdmxSeries:
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        url = self.data_url(flow, key)
        log.info("sdmx fetch", extra={"source": self.label, "flow": flow, "key": key, "start": str(start),
                                      "end": str(end)})
        q_start, q_end = (date(start.year, 1, 1), date(end.year, 12, 31)) if self._whole_years else (start, end)
        resp = self._get(url, {"startPeriod": q_start.isoformat(), "endPeriod": q_end.isoformat(),
                               "format": self._format})
        if self._no_data is not None and self._no_data(resp):
            return parse_sdmx_csv("", flow, key, label=self.label)
        if resp.status_code == 404:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {self.label} has no series '{flow}/{key}' "
                                       f"(HTTP 404: {resp.text[:160]}).")
        if resp.status_code != 200:
            raise ProviderError(f"{self.label} returned HTTP {resp.status_code} for '{flow}/{key}': {resp.text[:160]}")
        ctype = resp.headers.get("content-type", "")
        if resp.text.strip() and "csv" not in ctype.lower():
            raise ProviderError(f"{self.label}: unexpected content type '{ctype}' for '{flow}/{key}'.")
        res = parse_sdmx_csv(resp.text, flow, key, label=self.label)
        if self._whole_years:
            obs = res.observations
            keep = (obs.index >= pd.Timestamp(start)) & (obs.index <= pd.Timestamp(end))
            res = SdmxSeries(obs[keep], res.attributes, res.obs_status_counts, res.dropped_missing)
        return res
