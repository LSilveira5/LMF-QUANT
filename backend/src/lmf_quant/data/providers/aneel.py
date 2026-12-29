"""ANEEL (Agência Nacional de Energia Elétrica) open data: monthly tariff flag and residential tariff by distributor.

Read on 2026-12-28 (dadosabertos.aneel.gov.br, CKAN ``package_show`` / ``datastore_search``):
* Licence of both datasets (``bandeiras-tarifarias``, ``tarifas-distribuidoras-energia-eletrica``): Open Database
  License (ODbL) - attribution; a redistributed derived database stays under ODbL. No key.
* Values are text with a decimal comma and may start at the comma (",00").
* Flag: one row per month since 2015-01, name and surcharge in R$/MWh (the "Escassez Hídrica" level, 142.00, was in
  force from 2021-09 to 2022-04). Announced before the month starts.
* Tariff: subgroup B1, class and subclass "Residencial", modality "Convencional", base "Tarifa de Aplicação", detail
  "Não se aplica" (the "SCEE" rows are the compensation of distributed generation). Value = TUSD + TE in R$/MWh,
  BEFORE taxes (ICMS, PIS/Cofins) and the flag.
* A distributor is identified by its CNPJ: its name in the dataset changes over time.

Point in time: 103 of the 2,129 residential tariffs read were approved AFTER the date they took effect (up to 635 days,
e.g. Eletropaulo 2011-07-04, approved on 2012-07-02). Each tariff is therefore dated at the LATER of the start of
validity and the date of its resolution (written in its title); a tariff whose title has no date is dropped and counted.

The server drops connections at times (2026-12-29: every TLS handshake refused for hours). The residential tariffs of
ALL distributors come in one answer (about 2,100 rows), so they are downloaded once and kept on disk for the 34 series.
When the server does not answer, a copy up to ``STALE_MAX`` old is used and said so in the lineage: that is the lag the
series already declares, and coverage is only recorded up to the last observation, so the update is asked again later.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

API_URL = "https://dadosabertos.aneel.gov.br/api/3/action/datastore_search"
FLAG_RESOURCE = "0591b8f6-fe54-437b-b72b-1aa2efd46e42"
TARIFF_RESOURCE = "fcf2906c-7c32-4b9b-a637-054e7a5234f4"
PAGE = 5000
FRESH = timedelta(hours=24)
STALE_MAX = timedelta(days=7)
PAUSE_AFTER_FAILURE = 60.0      # seconds without a new request after a refused one (the screen retries by itself)
B1_FILTER = {"DscSubGrupo": "B1", "DscBaseTarifaria": "Tarifa de Aplicação", "DscModalidadeTarifaria": "Convencional",
             "DscClasse": "Residencial", "DscSubClasse": "Residencial", "DscDetalhe": "Não se aplica"}

# distributors of the main groups (code, CNPJ, name shown)
DISTRIBUTORS: list[tuple[str, str, str]] = [
    ("CEMIG", "06981180000116", "Cemig (MG)"),
    ("COPEL", "04368898000106", "Copel (PR)"),
    ("CELESC", "08336783000190", "Celesc (SC)"),
    ("LIGHT", "60444437000146", "Light (RJ)"),
    ("CPFL_PAULISTA", "33050196000188", "CPFL Paulista (SP)"),
    ("CPFL_PIRATININGA", "04172213000151", "CPFL Piratininga (SP)"),
    ("CPFL_SANTA_CRUZ", "53859112000169", "CPFL Santa Cruz (SP)"),
    ("RGE", "02016440000162", "RGE, grupo CPFL (RS)"),
    ("ENEL_SP", "61695227000193", "Enel São Paulo"),
    ("ENEL_RJ", "33050071000158", "Enel Rio de Janeiro"),
    ("ENEL_CE", "07047251000170", "Enel Ceará"),
    ("EDP_SP", "02302100000106", "EDP São Paulo"),
    ("EDP_ES", "28152650000171", "EDP Espírito Santo"),
    ("NEOENERGIA_BA", "15139629000194", "Neoenergia Coelba (BA)"),
    ("NEOENERGIA_PE", "10835932000108", "Neoenergia Pernambuco"),
    ("NEOENERGIA_RN", "08324196000181", "Neoenergia Cosern (RN)"),
    ("NEOENERGIA_ELEKTRO", "02328280000197", "Neoenergia Elektro (SP/MS)"),
    ("NEOENERGIA_DF", "07522669000192", "Neoenergia Brasília"),
    ("EQUATORIAL_MA", "06272793000184", "Equatorial Maranhão"),
    ("EQUATORIAL_PA", "04895728000180", "Equatorial Pará"),
    ("EQUATORIAL_PI", "06840748000189", "Equatorial Piauí"),
    ("EQUATORIAL_AL", "12272084000100", "Equatorial Alagoas"),
    ("EQUATORIAL_GO", "01543032000104", "Equatorial Goiás"),
    ("EQUATORIAL_RS", "08467115000100", "Equatorial CEEE-D (RS)"),
    ("EQUATORIAL_AP", "05965546000109", "Equatorial CEA (AP)"),
    ("ENERGISA_MT", "03467321000199", "Energisa Mato Grosso"),
    ("ENERGISA_MS", "15413826000150", "Energisa Mato Grosso do Sul"),
    ("ENERGISA_MG", "19527639000158", "Energisa Minas Rio"),
    ("ENERGISA_SS", "07282377000120", "Energisa Sul-Sudeste"),
    ("ENERGISA_PB", "09095183000140", "Energisa Paraíba"),
    ("ENERGISA_SE", "13017462000163", "Energisa Sergipe"),
    ("ENERGISA_TO", "25086034000171", "Energisa Tocantins"),
    ("ENERGISA_RO", "05914650000166", "Energisa Rondônia"),
    ("ENERGISA_AC", "04065033000170", "Energisa Acre"),
]

# what a reader of one series must know (read in the data on 2026-12-28)
_DISTRIBUTOR_NOTES = {
    "CPFL_SANTA_CRUZ": " Até março/2018 os valores são os da antiga CPFL Jaguari (mesmo CNPJ).",
    "RGE": " Até junho/2019 os valores são os da antiga RGE Sul (CNPJ que ficou após a fusão).",
    "EQUATORIAL_AP": " A ANEEL publicou a tarifa em vigor desde 13/04/2026 sem informar a resolução; como não dá para "
                     "saber quando ela ficou conhecida, esse valor não entra na série.",
}
_ATTR = "Fonte: ANEEL, Dados Abertos (ODbL)"
CATALOG: list[SeriesInfo] = [
    SeriesInfo(provider="aneel", source_id="BANDEIRA", code="ANEEL:BANDEIRA",
               name="Bandeira tarifária - adicional na conta", unit="brl_per_mwh", frequency=F.MONTHLY,
               currency="BRL", country="BR", category="energy",
               description="Adicional da bandeira do mês, R$/MWh, sem impostos (0 = bandeira verde).",
               notes="O valor de cada cor muda quando a ANEEL o reajusta: compare os níveis dentro da mesma época.",
               publication_lag_days=1, extra={"attribution": _ATTR}),
] + [
    SeriesInfo(provider="aneel", source_id=f"B1:{cnpj}", code=f"ANEEL:B1:{code}",
               name=f"Tarifa residencial - {label}", unit="brl_per_mwh", frequency=F.ANNUAL,
               currency="BRL", country="BR", category="energy",
               description="Tarifa residencial convencional (B1), TUSD + TE, R$/MWh, sem impostos e sem bandeira.",
               notes="Um valor por reajuste, na data em que passou a valer ou foi homologado, o que veio depois."
                     + _DISTRIBUTOR_NOTES.get(code, ""),
               publication_lag_days=7, extra={"cnpj": cnpj, "attribution": _ATTR})
    for code, cnpj, label in DISTRIBUTORS
]

_MONTHS = {m: i for i, m in enumerate(("JANEIRO", "FEVEREIRO", "MARÇO", "ABRIL", "MAIO", "JUNHO", "JULHO", "AGOSTO",
                                       "SETEMBRO", "OUTUBRO", "NOVEMBRO", "DEZEMBRO"), start=1)}
_TITLE_DATE = re.compile(r"\bDE\s+(\d{1,2})[º°]?\s+DE\s+(\w+)\s+DE\s+(\d{4})")


def number(text: str) -> float:
    """'1.234,56' / ',00' -> float."""
    try:
        return float(str(text).strip().replace(".", "").replace(",", "."))
    except ValueError as exc:
        raise ProviderError(f"aneel: unreadable number {text!r}.") from exc


def resolution_date(title: str | None) -> date | None:
    m = _TITLE_DATE.search((title or "").upper())
    if m is None or m[2] not in _MONTHS:
        return None
    try:
        return date(int(m[3]), _MONTHS[m[2]], int(m[1]))
    except ValueError:
        return None


def flag_values(records: list[dict]) -> dict[date, float]:
    out: dict[date, float] = {}
    for r in records:
        day, value = date.fromisoformat(r["DatCompetencia"][:10]), number(r["VlrAdicionalBandeira"])
        if out.get(day, value) != value:
            raise ProviderError(f"aneel: two different flags for {day}.")
        out[day] = value
    return out


def tariff_values(records: list[dict]) -> tuple[dict[date, float], int]:
    """(known-and-in-force date -> TUSD + TE, rows dropped for having no resolution date)."""
    rows, undated = [], 0
    for r in records:
        approved = resolution_date(r["DscREH"])
        if approved is None:
            undated += 1
            continue
        start = date.fromisoformat(r["DatInicioVigencia"][:10])
        rows.append((max(start, approved), start, approved, round(number(r["VlrTUSD"]) + number(r["VlrTE"]), 4)))
    out: dict[date, float] = {}
    seen: dict[tuple, float] = {}
    newest = date.min
    for known, start, approved, value in sorted(rows):
        if seen.setdefault((known, start, approved), value) != value:
            raise ProviderError(f"aneel: two different tariffs valid from {start} approved on {approved}.")
        if start >= newest:          # an old period approved late never replaces the tariff already in force
            out[known], newest = value, start
    return out, undated


class ANEELProvider(DataProvider):
    code = "aneel"
    name = "ANEEL - Dados Abertos (tarifas)"

    def __init__(self, timeout: float = 90.0, rate_limit_per_minute: int = 30, *, cache_dir: Path | None = None,
                 transport=None, now=None):
        self.cache_dir = Path(cache_dir or get_settings().data_dir) / "aneel"
        self._timeout, self._transport = httpx.Timeout(timeout, connect=15.0), transport
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._failed: tuple[float, ProviderError] | None = None
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), native_frequencies={}, rate_limit_per_minute=rate_limit_per_minute,
            notes="Brazilian tariff flag (monthly) and residential B1 tariff by distributor, before taxes. ODbL.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _tariffs(self) -> tuple[list[dict], str | None]:
        """(rows of every distributor, note when they come from a copy because the server did not answer)."""
        held = self.cache_dir / "tarifas_b1.json"
        with self._lock:             # series asked together share one download
            copy = json.loads(held.read_text(encoding="utf-8")) if held.exists() else None
            age = self._now() - datetime.fromisoformat(copy["fetched_at"]) if copy else None
            if copy and age < FRESH:
                return copy["records"], None
            try:
                if self._failed and time.monotonic() - self._failed[0] < PAUSE_AFTER_FAILURE:
                    raise ProviderError(str(self._failed[1]))
                try:
                    rows = self._records(TARIFF_RESOURCE, B1_FILTER)
                    if not rows:
                        raise ProviderError("aneel: the tariff dataset came back empty.")
                except ProviderError as exc:
                    self._failed = (time.monotonic(), exc)
                    raise
            except ProviderError:
                if copy and age <= STALE_MAX:
                    return copy["records"], f"ANEEL did not answer; copy downloaded on {copy['fetched_at'][:10]} used"
                raise
            self._failed = None
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = held.with_suffix(".part")
            tmp.write_text(json.dumps({"fetched_at": self._now().isoformat(), "records": rows}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(held)
            return rows, None

    def _records(self, resource: str, filters: dict | None = None) -> list[dict]:
        rows: list[dict] = []
        while True:
            params = {"resource_id": resource, "limit": PAGE, "offset": len(rows), "sort": "_id"}
            if filters:
                params["filters"] = json.dumps(filters, ensure_ascii=False)
            self._limiter.acquire()
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as c:
                    resp = c.get(API_URL, params=params)
                body = resp.json() if resp.status_code == 200 else None
            except (httpx.HTTPError, ValueError) as exc:
                raise ProviderError(f"aneel: request failed ({type(exc).__name__}: {exc}).") from exc
            if not isinstance(body, dict) or not body.get("success"):
                raise ProviderError(f"aneel: HTTP {resp.status_code} or an error answer for resource {resource}.")
            page, total = body["result"]["records"], int(body["result"]["total"])
            rows += page
            if len(rows) >= total:
                return rows
            if not page:
                raise ProviderError(f"aneel: incomplete answer ({len(rows)} of {total} rows).")

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        undated, notes = 0, []
        try:
            if source_id == "BANDEIRA":
                values = flag_values(self._records(FLAG_RESOURCE))
            elif re.fullmatch(r"B1:\d{14}", source_id):
                records, stale = self._tariffs()
                notes += [stale] if stale else []
                values, undated = tariff_values([r for r in records if r["NumCNPJDistribuidora"] == source_id[3:]])
            else:
                raise DataUnavailableError(f"aneel: unknown series '{source_id}'.")
        except KeyError as exc:
            raise ProviderError(f"aneel: unknown layout, missing column {exc}.") from exc
        days = sorted(d for d in values if start <= d <= end)
        df = pd.DataFrame({"value": pd.Series([values[d] for d in days], dtype="float64").to_numpy()},
                          index=pd.DatetimeIndex(days, name="date"))
        if undated:
            notes.append(f"tariffs without a resolution date dropped: {undated}")
        if notes:
            df.attrs["provider_note"] = "; ".join(notes)
        return df
