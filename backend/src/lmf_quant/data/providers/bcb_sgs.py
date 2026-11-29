"""Banco Central do Brasil: SGS time series and PTAX exchange rates.

Official, free, no API key.

SGS   https://api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados?formato=json&dataInicial=..&dataFinal=..
      Daily series accept at most a 10-year window per request (HTTP 406 beyond), and large
      windows time out intermittently: requests are split into 2-year chunks and timeouts /
      5xx are retried with exponential backoff.
PTAX  https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/CotacaoMoedaPeriodo(...)
      Several bulletins per day; only the closing bulletin (tipoBoletim = 'Fechamento') is used.
      KRW is not quoted in PTAX (verified 2026-09-23).

Source ids: SGS series use the numeric SGS code ("433"); PTAX uses "PTAX:<ISO>" ("PTAX:JPY").

Caveats handled here (verified against the live API on 2026-09-23)
* Series 432 (Selic target) is published ahead until the next Copom meeting, i.e. it contains
  FUTURE dates. The service drops observations after the retrieval date and records how many.
* Series 226 (TR) values refer to a period [data, dataFim]; ``period_end`` is kept.
* BRL exchange rates before 1994-07-01 are in previous currencies (Cruzeiro, Cruzeiro Real);
  FX series are cut at the introduction of the Real.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from urllib.parse import quote

import httpx
import pandas as pd

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
PTAX_URL = ("https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/CotacaoMoedaPeriodo("
            "moeda=@moeda,dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)")
MAX_WINDOW_DAYS = 365 * 2
MAX_ATTEMPTS = 4
REAL_INTRODUCED = date(1994, 7, 1)
ODATA_SAFE = "'@,$"  # characters OData expects unescaped in parameter values

_P = "bcb"


def _sgs(code, sid, name, unit, freq, category, description="", **kw) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=str(sid), code=code, name=name, unit=unit, frequency=freq,
                      currency="BRL", country="BR", category=category, description=description, **kw)


CATALOG: list[SeriesInfo] = [
    _sgs("CDI", 12, "CDI - taxa diária", "percent_per_business_day", F.DAILY, "rates",
         "Taxa DI (CDI) over, % ao dia útil."),
    _sgs("SELIC", 11, "Selic - taxa diária", "percent_per_business_day", F.DAILY, "rates",
         "Taxa Selic efetiva, % ao dia útil."),
    _sgs("SELIC_META", 432, "Selic - meta Copom", "percent_per_year", F.DAILY, "rates",
         "Meta da taxa Selic definida pelo Copom, % a.a.",
         notes="Published ahead until the next Copom meeting: future dates are dropped on ingestion."),
    _sgs("CDI_ANUAL", 4389, "CDI anualizado (base 252)", "percent_per_year", F.DAILY, "rates",
         "Taxa DI anualizada base 252, % a.a."),
    _sgs("IPCA", 433, "IPCA - variação mensal", "percent_change", F.MONTHLY, "inflation",
         "Índice de preços ao consumidor amplo (IBGE), variação % no mês.",
         publication_lag_days=45,
         notes="Observation date = first day of the reference month; IBGE publishes around the 10th "
               "of the following month (lag is an approximation)."),
    _sgs("IGPM", 189, "IGP-M - variação mensal", "percent_change", F.MONTHLY, "inflation",
         "Índice geral de preços do mercado (FGV), variação % no mês.", publication_lag_days=31,
         notes="FGV publishes near the end of the reference month (lag is an approximation)."),
    _sgs("TR", 226, "Taxa Referencial (TR)", "percent_per_period", F.DAILY, "rates",
         "TR, % no período [data, dataFim].", period_based=True),
    _sgs("USDBRL_PTAX", 1, "Dólar - PTAX venda", "brl_per_unit", F.DAILY, "fx",
         "Taxa de câmbio R$/US$ PTAX, venda.", extra={"base": "USD", "quote": "BRL"}),
    _sgs("EURBRL_PTAX", 21619, "Euro - PTAX venda", "brl_per_unit", F.DAILY, "fx",
         "Taxa de câmbio R$/EUR PTAX, venda.", extra={"base": "EUR", "quote": "BRL"}),
] + [
    SeriesInfo(provider=_P, source_id=f"PTAX:{ccy}", code=f"{ccy}BRL_PTAX", name=f"{name} - PTAX venda (fechamento)",
               unit="brl_per_unit", frequency=F.DAILY, currency="BRL", country="BR", category="fx",
               description=f"Cotação de venda R$/{ccy}, boletim de fechamento PTAX.", extra={"base": ccy, "quote": "BRL"})
    for ccy, name in [("JPY", "Iene"), ("GBP", "Libra esterlina"), ("CHF", "Franco suíço")]
]


class BCBProvider(DataProvider):
    code = _P
    name = "Banco Central do Brasil (SGS + PTAX)"
    supports_series = True

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 30):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            native_frequencies={}, rate_limit_per_minute=rate_limit_per_minute,
            notes="SGS: 10-year window per daily request (chunked); PTAX: closing bulletin only; "
                  "BRL FX cut at 1994-07-01; Selic target contains future dates (dropped).",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    # --- HTTP ------------------------------------------------------------------------------

    def _get(self, url: str, params: dict | None = None) -> httpx.Response:
        self._limiter.acquire()
        reason = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = httpx.get(url, params=params, timeout=self._timeout)
                html = resp.status_code == 200 and "html" in resp.headers.get("content-type", "")
                if resp.status_code < 500 and not html:
                    return resp
                # both APIs answer JSON; an HTML page with 200 is the BCB front end while the
                # service is unavailable (observed 2026-09-27 for ~25 min): transient, retried
                reason = "HTML page instead of JSON (BCB unavailable)" if html else f"HTTP {resp.status_code}"
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                reason = str(exc) or type(exc).__name__
            if attempt < MAX_ATTEMPTS:
                wait = 2 ** attempt
                log.warning("bcb retry", extra={"attempt": attempt, "wait_s": wait, "reason": reason})
                time.sleep(wait)
        raise ProviderError(f"BCB request failed after {MAX_ATTEMPTS} attempts: {reason}")

    # --- series ----------------------------------------------------------------------------

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        info = self.series_info(source_id)
        if info is not None and info.category == "fx":
            start = max(start, REAL_INTRODUCED)
            if end < start:
                return _empty()
        if str(source_id).startswith("PTAX:"):
            return self._fetch_ptax(str(source_id).split(":", 1)[1], start, end)
        chunks = []
        cursor = start
        while cursor <= end:
            chunk_end = min(end, cursor + timedelta(days=MAX_WINDOW_DAYS))
            chunks.append(self._fetch_sgs_window(str(source_id), cursor, chunk_end))
            cursor = chunk_end + timedelta(days=1)
        chunks = [c for c in chunks if not c.empty]
        if not chunks:
            return _empty()
        df = pd.concat(chunks)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def _fetch_sgs_window(self, sgs_id: str, start: date, end: date) -> pd.DataFrame:
        params = {"formato": "json", "dataInicial": start.strftime("%d/%m/%Y"), "dataFinal": end.strftime("%d/%m/%Y")}
        log.info("bcb sgs fetch", extra={"series": sgs_id, "start": str(start), "end": str(end)})
        resp = self._get(SGS_URL.format(code=sgs_id), params)
        if resp.status_code == 404:
            return _empty()
        if resp.status_code != 200:
            raise ProviderError(f"BCB SGS returned HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        if payload == [] or payload is None and not resp.text.strip():
            return _empty()
        if (not isinstance(payload, list)
                or not all(isinstance(r, dict) and {"data", "valor"} <= r.keys() for r in payload)):
            # the SGS sometimes answers 200 with an error/throttling body instead of the observations
            raise ProviderError(f"BCB SGS {sgs_id} ({start} - {end}) returned an unexpected response instead of "
                                f"observations; try again later. Response: {resp.text[:200]}")
        raw = pd.DataFrame(payload)
        out = pd.DataFrame({"value": pd.to_numeric(raw["valor"], errors="coerce").to_numpy()},
                           index=pd.DatetimeIndex(pd.to_datetime(raw["data"], format="%d/%m/%Y"), name="date"))
        if "dataFim" in raw:
            out["period_end"] = pd.to_datetime(raw["dataFim"], format="%d/%m/%Y").to_numpy()
        return out.dropna(subset=["value"])

    def _fetch_ptax(self, ccy: str, start: date, end: date) -> pd.DataFrame:
        frames = []
        cursor = start
        while cursor <= end:  # yearly windows keep responses small
            chunk_end = min(end, date(cursor.year, 12, 31))
            # OData needs spaces as %20 (httpx would send '+', which the service misparses)
            params = {"@moeda": f"'{ccy}'", "@dataInicial": f"'{cursor:%m-%d-%Y}'",
                      "@dataFinalCotacao": f"'{chunk_end:%m-%d-%Y}'", "$format": "json",
                      "$filter": "tipoBoletim eq 'Fechamento'", "$select": "cotacaoVenda,dataHoraCotacao"}
            query = "&".join(f"{k}={quote(v, safe=ODATA_SAFE)}" for k, v in params.items())
            log.info("bcb ptax fetch", extra={"currency": ccy, "start": str(cursor), "end": str(chunk_end)})
            resp = self._get(f"{PTAX_URL}?{query}")
            if resp.status_code != 200:
                raise ProviderError(f"BCB PTAX returned HTTP {resp.status_code}: {resp.text[:200]}")
            rows = resp.json().get("value", [])
            if rows:
                raw = pd.DataFrame(rows)
                idx = pd.to_datetime(raw["dataHoraCotacao"]).dt.normalize()
                frames.append(pd.DataFrame({"value": raw["cotacaoVenda"].astype(float).to_numpy()},
                                           index=pd.DatetimeIndex(idx, name="date")))
            cursor = chunk_end + timedelta(days=1)
        if not frames:
            return _empty()
        df = pd.concat(frames)
        return df[~df.index.duplicated(keep="last")].sort_index()

    # --- backwards compatibility (risk-free / benchmark code paths) --------------------------

    def fetch_series_values(self, sgs_id: int, start: date, end: date) -> pd.Series:
        return self.fetch_series(str(sgs_id), start, end)["value"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"value": pd.Series(dtype="float64")}, index=pd.DatetimeIndex([], name="date"))


# Kept for modules that import the old names.
BCBSGSProvider = BCBProvider
KNOWN_SERIES = {s.code: s for s in CATALOG if s.unit == "percent_per_business_day"}
