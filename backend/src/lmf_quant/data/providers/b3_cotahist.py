"""B3 COTAHIST - official historical quotes of the B3 cash equity market.

Source: https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A<YEAR>.ZIP (public, no key).
One fixed-width file per year (~90 MB zipped, ~700 MB unzipped, ~2.9M records in 2026).

What it provides (verified 2026-09-23)
* Daily open / high / low / average / close, best bid/ask at close, trades, shares and
  financial volume for every instrument traded on the cash market (TPMERC 010), INCLUDING
  instruments that were later delisted - useful against survivorship bias.
* Reference data per record: ISIN, short name, specification (ON, PN, CI, DRN...), BDI code.
* Cross-check vs Yahoo (PETR4, 21 sessions Aug-Sep 2026): open and close identical to the cent.

What it does NOT provide
* Corporate actions (events with amount / factor): prices are RAW - not adjusted for splits, bonus shares or dividends.
  Returns across a corporate event are wrong unless adjusted from another source. Assets
  sourced here are flagged ``price_basis = raw_unadjusted`` and backtests warn about it.
  The ESPECI ex-MARKERS (marker-only records) are an INTERNAL API (``marker_batch``, ``held_year_frame``,
  ``marker_on_bar``), not part of the DataProvider contract: ``CorporateActionsCapability`` stays undeclared and
  ``fetch_corporate_actions`` raises ``DataUnavailableError`` (B3.7 closure C6).

Record layout (record type 01, 1-based positions): DATA 3-10, CODBDI 11-12, CODNEG 13-24,
TPMERC 25-27, NOMRES 28-39, ESPECI 40-49, PREABE 57-69, PREMAX 70-82, PREMIN 83-95,
PREMED 96-108, PREULT 109-121, PREOFC 122-134, PREOFV 135-147, TOTNEG 148-152, QUATOT
153-170, VOLTOT 171-188, FATCOT 211-217, CODISI 231-242. Prices have 2 implied decimals and
are divided by the quotation factor FATCOT. Positions were validated on the 2026 file
(VOLTOT / QUATOT equals PREMED; prices equal Yahoo's unadjusted open/close).

BDI codes observed in the 2026 file: 02 standard-lot shares, 12 real-estate funds (FII),
14 investment-fund quotas incl. ETFs (BOVA11, IVVB11) but also FIAGRO/FIP/FIDC, 34 BDRs.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities, RateLimiter
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

log = logging.getLogger(__name__)

URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A{year}.ZIP"
FIRST_YEAR = 1986
CASH_MARKET = b"010"
# BDI 14 mixes ETFs with FIAGRO, FIP, FIDC and infrastructure funds (all ISINs "..CTF..", measured on
# 2024-2026 files): the BDI code alone does not identify an ETF, so it maps to FUND; see classify_fund.
# BDI 13 was observed to carry FIAGRO quotas only.
BDI_CLASS = {"02": AssetClass.EQUITY, "12": AssetClass.FUND, "13": AssetClass.FUND, "14": AssetClass.FUND,
             "34": AssetClass.EQUITY}
BDI_TYPE = {"02": InstrumentType.STOCK, "12": InstrumentType.FUND, "13": InstrumentType.FUND,
            "14": InstrumentType.FUND, "34": InstrumentType.BDR}
BDI_LABEL = {"02": "shares (standard lot)", "12": "real-estate fund (FII)", "13": "fund quota (observed: FIAGRO)",
             "14": "investment fund quota (ETF, FIAGRO, FIP, FIDC...)", "34": "BDR"}
FUND_BDIS = ("12", "13", "14")

# PROVISIONAL fund-kind rule (v1, 2026-09-24) on the COTAHIST short name (NOMRES, 12 characters) and
# specification (ESPECI). Measured on the 289 BDI-14 tickers of 2024-2026. A quota is a provisional ETF
# only when it is BDI 14 AND its name carries none of the tokens of other fund kinds. It is a heuristic:
# the definitive classification comes from the CVM fund registry (Phase B). Some names stay uncertain
# (e.g. "ISENTO JUL28", "TREND INFRA").
CLASSIFICATION_RULE = "cotahist-fund-kind-v1"
_KIND_RULES = [
    ("FIAGRO", re.compile(r"\bFIAGRO\b|\bFI AGRO\b")),
    ("FIP", re.compile(r"\bFIP\b")),
    ("FIDC", re.compile(r"\bFIDC\b|\bFDC\b")),
    ("FII", re.compile(r"\bFII\b")),
    ("FI-INFRA", re.compile(r"INFRA|INFR\b")),
    ("FUND", re.compile(r"\bFIC\b|\bFIM\b|\bFIRF\b|\bFISET\b|^FI\b|^(FINAM|FINOR|FUNDES)$")),
]
_KIND_ESPECI = [("FIDC", re.compile(r"^(FIDC|FID)\b")), ("FUND", re.compile(r"^TPR\b"))]


def classify_fund(name: str, especi: str, bdi: str) -> tuple[str, str]:
    """(kind, reason) of a B3 fund quota under the provisional rule: ETF / FIAGRO / FIP / FIDC / FII /
    FI-INFRA / FUND. Only BDI 14 can be a provisional ETF."""
    n, e = " ".join((name or "").upper().split()), " ".join((especi or "").upper().split())
    for kind, rx in _KIND_ESPECI:
        if rx.search(e):
            return kind, f"specification '{e}'"
    for kind, rx in _KIND_RULES:
        if rx.search(n):
            return kind, f"name '{n}' matches {kind}"
    if bdi == "14":
        return "ETF", f"BDI 14 and name '{n}' carries no other fund-kind token"
    if bdi == "12":
        return "FII", "BDI 12 (real-estate fund)"
    return "FUND", f"BDI {bdi}, no fund-kind token"


def split_provider_symbol(provider_symbol: str) -> tuple[str, str | None]:
    """'BOVA11@BRBOVACTF003' -> ('BOVA11', 'BRBOVACTF003'); 'BOVA11' -> ('BOVA11', None).
    With an ISIN, only the records of that instrument are read (a ticker can be re-used)."""
    code, _, isin = provider_symbol.strip().upper().partition("@")
    return code, (isin or None)

_SLICES = {  # 0-based python slices of the 245-byte record
    "date": (2, 10), "codbdi": (10, 12), "codneg": (12, 24), "nomres": (27, 39), "especi": (39, 49),
    "open": (56, 69), "high": (69, 82), "low": (82, 95), "avg": (95, 108), "close": (108, 121),
    "best_bid": (121, 134), "best_ask": (134, 147), "trades": (147, 152), "shares": (152, 170),
    "fin_volume": (170, 188), "fatcot": (210, 217), "isin": (230, 242),
}


def bdi_source(bdi: str) -> str:
    note = "; fund kind not confirmed by a classification source" if bdi in ("12", "14") else ""
    return f"b3_cotahist: BDI {bdi} ({BDI_LABEL.get(bdi, 'other')}){note}"


class B3CotahistProvider(DataProvider):
    code = "b3_cotahist"
    name = "B3 - COTAHIST (official historical quotes)"

    def __init__(self, cache_dir: Path | None = None, timeout: float = 600.0):
        self.cache_dir = Path(cache_dir or get_settings().data_dir) / "b3"
        self._timeout = timeout
        self._limiter = RateLimiter(10)
        self._frames: dict[int, pd.DataFrame] = {}
        self._archive_hashes: dict[tuple[int, int, int], str] = {}
        self._lenient: dict[int, pd.DataFrame] = {}    # held archives read leniently (markers only; never bars)
        self._caps = ProviderCapabilities(
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.EQUITY, AssetClass.ETF, AssetClass.FUND),
            rate_limit_per_minute=10, supplies_adjusted_close=False, supplies_corporate_actions=False,
            notes="Raw (unadjusted) official B3 prices incl. delisted instruments; ~90 MB download per year, "
                  "cached. No corporate actions: not adjusted for splits or dividends.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    # --- files -----------------------------------------------------------------------------

    def _zip_path(self, year: int) -> Path:
        return self.cache_dir / f"COTAHIST_A{year}.ZIP"

    def _parsed_path(self, year: int) -> Path:
        return self.cache_dir / f"cash_{year}.pkl.gz"

    def _stale(self, path: Path, year: int) -> bool:
        if not path.exists():
            return True
        if year < datetime.now(UTC).year:
            return False  # past years are final
        age = datetime.now(UTC) - datetime.fromtimestamp(path.stat().st_mtime, UTC)
        return age > timedelta(hours=12)

    def _download(self, year: int) -> Path:
        path = self._zip_path(year)
        if not self._stale(path, year):
            return path

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._limiter.acquire()
        log.info("b3 cotahist download", extra={"year": year})
        tmp = path.with_suffix(".part")
        try:
            with httpx.stream("GET", URL.format(year=year), timeout=self._timeout) as resp:
                if resp.status_code == 404:
                    raise ProviderError(f"B3 COTAHIST file for {year} is not available (HTTP 404).")
                if resp.status_code != 200:
                    raise ProviderError(f"B3 COTAHIST returned HTTP {resp.status_code} for {year}.")
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            raise ProviderError(f"B3 COTAHIST download failed for {year}: {exc}") from exc
        if not zipfile.is_zipfile(tmp):
            tmp.unlink(missing_ok=True)
            raise ProviderError(f"B3 COTAHIST {year}: downloaded file is not a zip archive.")
        tmp.replace(path)
        self._parsed_path(year).unlink(missing_ok=True)
        return path

    def _archive_sha256(self, year: int, path: Path) -> str:
        """Content hash used in ingestion lineage (the archive is the source of truth)."""
        stat = path.stat()
        key = (year, stat.st_size, stat.st_mtime_ns)
        if key not in self._archive_hashes:
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            self._archive_hashes[key] = digest.hexdigest()
        return self._archive_hashes[key]

    def held_years(self) -> list[int]:
        """Years whose archive is ALREADY in the cache directory (never downloads)."""
        return sorted(int(p.stem[-4:]) for p in self.cache_dir.glob("COTAHIST_A*.ZIP") if p.stem[-4:].isdigit())

    def held_year_frame(self, year: int) -> pd.DataFrame | None:
        """The records of a HELD year (``held_years``), parsed from the cached pickle or the archive - never a download
        (no staleness check: B3.6.6 phase 0 reads what is held). None when the archive is not held."""
        if year in self._frames:
            return self._frames[year]
        zpath = self._zip_path(year)
        if not zpath.exists():
            return None
        ppath = self._parsed_path(year)
        df = None
        if ppath.exists() and ppath.stat().st_mtime >= zpath.stat().st_mtime:
            try:
                df = pd.read_pickle(ppath)
            except (EOFError, OSError, ValueError, pickle.UnpicklingError):
                df = None
        if df is None:
            if year in self._lenient:
                return self._lenient[year]
            try:
                df = parse_cotahist(zpath)
            except ProviderError as exc:
                if "invalid OHLCV quality" not in str(exc):
                    raise
                # B3.6.6 phase 1: an old archive with inconsistent OHLC records is READ for its markers, the records
                # kept and flagged (``parse_cotahist(strict=False)``); bars still refuse it (``year_frame``)
                df = parse_cotahist(zpath, strict=False)
                df.attrs["source_archive"] = zpath.name
                df.attrs["source_sha256"] = self._archive_sha256(year, zpath)
                self._lenient[year] = df
                return df
        df.attrs["source_archive"] = zpath.name
        df.attrs["source_sha256"] = self._archive_sha256(year, zpath)
        return df

    def instrument_rows(self, provider_symbol: str, years: list[int], frame=None) -> pd.DataFrame:
        """The records of one instrument (``TICKER`` or ``TICKER@ISIN``) in ``years`` (``frame(year)`` reads a year;
        default ``held_year_frame``). A ticker that carried several ISINs without ``@ISIN`` raises (as
        ``fetch_bars``)."""
        code, isin = split_provider_symbol(provider_symbol)
        read = frame or self.held_year_frame
        parts = []
        for y in years:
            f = read(y)
            if f is not None and len(f):
                parts.append(f[(f["codneg"] == code) & ((f["isin"] == isin) if isin else True)])
        rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "especi", "isin"])
        if isin is None and len(rows["isin"].unique()) > 1:
            raise ProviderError(f"B3 COTAHIST: DATA NOT AVAILABLE for ambiguous ticker {code} (several ISINs): use "
                                "TICKER@ISIN.")
        return rows

    def marker_batch(self, provider_symbol: str, start: date | None, end: date | None, years: list[int] | None = None,
                     frame=None):
        """B3.6.6 phase 0: the ESPECI ex-markers of an instrument as marker-only ledger records
        (``corporate_actions.especi_onsets`` / ``marker_records``), dated inside [start, end]. The context is the
        held years (``years``, default every held one); a marker on the first bar of a year whose previous year is
        not held cannot be dated (onset possibly earlier): listed in the lineage, never recorded."""
        from lmf_quant.data.corporate_actions import CorporateActionBatch, especi_onsets, marker_records

        held = years if years is not None else self.held_years()
        rows = self.instrument_rows(provider_symbol, held, frame)
        onsets, undated = [], []
        # contiguous runs of held years: the first year of each run has an undatable start
        runs: list[list[int]] = []
        for y in sorted(held):
            if runs and y == runs[-1][-1] + 1:
                runs[-1].append(y)
            else:
                runs.append([y])
        for run in runs:
            part = rows[(rows["date"] >= pd.Timestamp(run[0], 1, 1)) & (rows["date"] <= pd.Timestamp(run[-1], 12, 31))]
            o, u = especi_onsets(part, coverage_start=date(run[0], 1, 1))
            onsets += o
            undated += u
        onsets = [o for o in onsets
                  if (start is None or o["ex_date"] >= start) and (end is None or o["ex_date"] <= end)]
        lineage = {"provider": self.code, "field": "ESPECI (positions 40-49)", "held_years": sorted(held),
                   "undated_at_coverage_start": undated[:20]}
        return CorporateActionBatch(provider=self.code, provider_symbol=provider_symbol, origin="marker",
                                    window=(start, end), records=marker_records(onsets, provider_symbol),
                                    lineage=lineage)

    def marker_on_bar(self, provider_symbol: str, day: date) -> dict:
        """The ESPECI ex-marker ON one bar of an instrument, from the HELD archives (no download): {"bar": the instrument
        has a bar that day, "held": the year's archive is held, "code": the marker code or None, "especi": the raw value}.
        The comparison rule for any reconciliation of events with COTAHIST (B3.6.6 phase 1, audit 2026-10-19 MEDIUM-2):
        an event is CONFIRMED when its ex-date bar carries a marker of its kind; the ABSENCE of an onset in the ledger is
        never evidence that no event happened (a second event of a kind already open - e.g. a monthly JCP - shows no
        onset). No bar or no held archive = no evidence either way."""
        from lmf_quant.data.corporate_actions import especi_marker

        frame = self.held_year_frame(day.year)
        if frame is None:
            return {"bar": False, "held": False, "code": None, "especi": None}
        rows = self.instrument_rows(provider_symbol, [day.year], lambda y: frame)
        hit = rows[rows["date"] == pd.Timestamp(day)]
        if hit.empty:
            return {"bar": False, "held": True, "code": None, "especi": None}
        especi = " ".join(str(hit["especi"].iloc[0]).split())
        return {"bar": True, "held": True, "code": especi_marker(especi), "especi": especi}

    def year_frame(self, year: int) -> pd.DataFrame:
        """All cash-market records of a year (parsed once, cached on disk)."""
        if year in self._frames and not self._stale(self._zip_path(year), year):
            return self._frames[year]
        zpath = self._download(year)
        ppath = self._parsed_path(year)
        df = None
        if ppath.exists() and ppath.stat().st_mtime >= zpath.stat().st_mtime:
            try:
                df = pd.read_pickle(ppath)
            except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
                # a write cut short (process killed mid-save) leaves a truncated file; the zip is the
                # source of truth, so the cache is rebuilt from it instead of failing every run
                log.warning("b3 cotahist cache unreadable, re-parsing", extra={"year": year, "error": repr(exc)})
        if df is None:
            df = parse_cotahist(zpath)
            tmp = ppath.with_name(ppath.name + ".part")
            df.to_pickle(tmp, compression="gzip")
            tmp.replace(ppath)                   # atomic: readers see the old file or the complete new one
        # Keep provenance with the frame; pandas preserves attrs through the provider/cache boundary.
        df.attrs["source_archive"] = zpath.name
        df.attrs["source_sha256"] = self._archive_sha256(year, zpath)
        self._frames[year] = df
        return df

    # --- DataProvider ----------------------------------------------------------------------

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        """Raw daily bars of a ticker (``TICKER``) or one instrument (``TICKER@ISIN``).
        A ticker carried by multiple ISINs is ambiguous: it is rejected rather than concatenated."""
        if frequency != Frequency.D1:
            raise ProviderError("B3 COTAHIST provides daily bars only.")
        code, isin = split_provider_symbol(provider_symbol)
        parts = []
        for year in range(max(start.year, FIRST_YEAR), end.year + 1):
            y = self.year_frame(year)
            parts.append(y[(y["codneg"] == code) & ((y["isin"] == isin) if isin else True)])
        rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if rows.empty:
            return empty_bars()
        rows = rows[(rows["date"] >= pd.Timestamp(start)) & (rows["date"] <= pd.Timestamp(end))]
        if isin is None and len(rows["isin"].unique()) > 1:
            isins = sorted(rows["isin"].unique().tolist())
            log.warning("cotahist ticker with several ISINs", extra={"ticker": code, "isins": isins})
            raise ProviderError(f"B3 COTAHIST: DATA NOT AVAILABLE for ambiguous ticker {code}; it carried "
                                f"{len(isins)} ISINs in [{start}, {end}] ({', '.join(isins)}). "
                                "Request TICKER@ISIN to avoid concatenating different instruments.")
        out = pd.DataFrame({
            "open": rows["open"].to_numpy(), "high": rows["high"].to_numpy(), "low": rows["low"].to_numpy(),
            "close": rows["close"].to_numpy(), "adj_close": np.nan, "volume": rows["shares"].to_numpy(),
            "dividends": 0.0, "split_ratio": 1.0,
        }, index=pd.DatetimeIndex(rows["date"]).tz_localize("UTC").rename("ts"))
        out = out[BAR_COLUMNS].sort_index()
        out.attrs["provider_lineage"] = {
            "provider": self.code, "archives": [
                {"name": p.attrs.get("source_archive"), "sha256": p.attrs.get("source_sha256")}
                for p in parts if p.attrs.get("source_sha256")
            ]}
        # B3.6.6 phase 0: the ESPECI ex-markers of the download, for the ledger (marker-only; the bars stay RAW). The
        # context reaches back into the previous year when its archive is held (an onset on 2 January is datable);
        # never a download for it. A window WITHOUT bars (a weekend, a holiday) carries no marker and returns the empty
        # frame exactly as before phase 0 (audit 2026-10-19 HIGH-1: no ISIN to take from an empty selection)
        if rows.empty:
            return out
        years = list(range(max(start.year, FIRST_YEAR), end.year + 1))
        loaded = dict(zip(years, parts, strict=False))
        if self._zip_path(start.year - 1).exists():
            years = [start.year - 1, *years]
        inst = f"{code}@{isin or rows['isin'].iloc[0]}"
        out.attrs["corporate_action_batches"] = [self.marker_batch(
            inst, start, end, years=years, frame=lambda y: loaded.get(y) if y in loaded else self.held_year_frame(y))]
        return out

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        code, isin = split_provider_symbol(provider_symbol)
        year = datetime.now(UTC).year
        for y in (year, year - 1):
            try:
                df = self.year_frame(y)
            except ProviderError:
                continue
            hit = df[(df["codneg"] == code) & ((df["isin"] == isin) if isin else True)]
            if len(hit):
                last = hit.sort_values("date").iloc[-1]
                return AssetInfo(provider_symbol=provider_symbol.upper(),
                                 name=f"{last['nomres']} {last['especi']}".strip(),
                                 currency="BRL", exchange="BVMF", timezone="America/Sao_Paulo",
                                 asset_class=BDI_CLASS.get(last["codbdi"], AssetClass.OTHER),
                                 first_trade_date=None, classification_source=bdi_source(last["codbdi"]))
        return None

    def instrument_reference(self, provider_symbol: str, years: list[int]) -> dict:
        """Reference data for a ticker across the given years (ISIN, spec, BDI, first/last date)."""
        code, isin = split_provider_symbol(provider_symbol)
        hits = pd.concat([self.year_frame(y)[lambda d: (d["codneg"] == code) & ((d["isin"] == isin) if isin else True)]
                          for y in years])
        if hits.empty:
            return {}
        hits = hits.sort_values(["isin", "date"])
        # A specification change is meaningful only within one instrument.  Comparing adjacent
        # rows of a ticker-wide frame falsely reports a change at every ISIN hand-over.
        changes = []
        for instrument, group in hits.groupby("isin", sort=True):
            group = group.sort_values("date")
            changes.extend({"date": d.date().isoformat(), "isin": instrument, "specification": e}
                            for d, e in group.loc[group["especi"].ne(group["especi"].shift()),
                                                   ["date", "especi"]].itertuples(index=False))
        return {"ticker": code, "isin": sorted(hits["isin"].unique().tolist()),
                "name": hits["nomres"].iloc[-1], "specification": sorted(hits["especi"].unique().tolist()),
                "bdi": sorted(hits["codbdi"].unique().tolist()),
                "bdi_label": [BDI_LABEL.get(b, "other") for b in sorted(hits["codbdi"].unique())],
                "first_date": hits["date"].iloc[0].date().isoformat(),
                "last_date": hits["date"].iloc[-1].date().isoformat(),
                # specification changes (e.g. "CI" -> "CI ER"): the file flags these windows but gives no
                # event amounts; kept as reference, not interpreted
                "specification_changes": sorted(changes, key=lambda x: (x["date"], x["isin"]))[:200]}

    def list_instruments(self, year: int, query: str | None = None) -> pd.DataFrame:
        """Instruments traded in a year: one row per (ticker, ISIN), optionally filtered by text."""
        df = self.year_frame(year)
        g = df.groupby(["codneg", "isin"]).agg(name=("nomres", "last"), specification=("especi", "last"),
                                               bdi=("codbdi", "last"), first_date=("date", "min"),
                                               last_date=("date", "max"), sessions=("date", "count"),
                                               fatcot=("fatcot", "max")).reset_index()
        if query:
            q = query.upper()
            g = g[g["codneg"].str.contains(q, regex=False) | g["name"].str.upper().str.contains(q, regex=False)
                  | (g["isin"] == q)]
        return g


def parse_cotahist(zip_path: Path, strict: bool = True) -> pd.DataFrame:
    """Parse the cash-market (TPMERC 010) records of a COTAHIST zip into a DataFrame. ``strict`` (the bars path):
    any record whose OHLC is inconsistent refuses the whole file. ``strict=False`` (B3.6.6 phase 1, the held-archive
    READER of markers / reconciliation only - never bars): such records are KEPT as published and flagged in the column
    ``ohlc_inconsistent`` (count in ``attrs["inconsistent_records"]``); their prices must not be used as evidence. The
    old archives (2005: 347 of 59 737 records, mostly odd-lot "...B" codes) carry such records."""
    recs: dict[str, list] = {k: [] for k in _SLICES}
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as fh:
        for raw in fh:
            if raw[:2] != b"01" or raw[24:27] != CASH_MARKET:
                continue
            if len(raw.rstrip(b"\r\n")) < 245:
                raise ProviderError("B3 COTAHIST: truncated type-01 record.")
            for k, (a, b) in _SLICES.items():
                recs[k].append(raw[a:b])
    if not recs["date"]:
        return pd.DataFrame(columns=list(_SLICES))
    dec = lambda col: [x.decode("latin-1").strip() for x in recs[col]]  # noqa: E731
    fat = np.array([int(x) for x in recs["fatcot"]], dtype=float)
    fat[fat <= 0] = 1.0
    def price(col):
        # B3 uses an all-zero price field when no quote was published.  Keeping
        # that sentinel as 0.0 would turn missing observations into invalid
        # prices downstream (and, worse, make them look like real OHLC data).
        values = np.array([int(x) for x in recs[col]], dtype=float)
        values[values == 0] = np.nan
        return values / 100.0 / fat
    df = pd.DataFrame({
        "date": pd.to_datetime(dec("date"), format="%Y%m%d"), "codbdi": dec("codbdi"), "codneg": dec("codneg"),
        "nomres": dec("nomres"), "especi": [" ".join(s.split()) for s in dec("especi")],
        "open": price("open"), "high": price("high"), "low": price("low"), "avg": price("avg"),
        "close": price("close"), "best_bid": price("best_bid"), "best_ask": price("best_ask"),
        "trades": np.array([int(x) for x in recs["trades"]]),
        "shares": np.array([int(x) for x in recs["shares"]], dtype=float),
        "fin_volume": np.array([int(x) for x in recs["fin_volume"]], dtype=float) / 100.0,
        "isin": dec("isin"), "fatcot": fat,
    })
    quoted = df[["open", "high", "low", "close"]].notna().all(axis=1)
    inconsistent = quoted & (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df["low"])
    )
    if strict and (inconsistent.any() or (df["shares"] < 0).any()):
        raise ProviderError("B3 COTAHIST: invalid OHLCV quality in record "
                            f"{df.index[inconsistent | (df['shares'] < 0)].tolist()[0]}.")
    if not strict:
        df["ohlc_inconsistent"] = (inconsistent | (df["shares"] < 0)).to_numpy()
    key = ["codneg", "isin", "date"]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        duplicate_rows = df.loc[dup].sort_values(key)
        comparable = [c for c in df.columns if c not in key]
        conflicting = duplicate_rows.groupby(key, sort=False)[comparable].nunique(dropna=False).max(axis=1).gt(1)
        if conflicting.any():
            raise ProviderError("B3 COTAHIST: conflicting duplicate records for "
                                + ", ".join(map(str, conflicting[conflicting].index[0])))
        df = df.drop_duplicates(key, keep="first")
    out = df.sort_values(["codneg", "isin", "date"]).reset_index(drop=True)
    if not strict:
        out.attrs["inconsistent_records"] = int(out["ohlc_inconsistent"].sum())
        out.attrs["parse"] = "lenient"
    return out
