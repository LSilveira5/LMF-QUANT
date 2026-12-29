"""ONS (Operador Nacional do Sistema Elétrico) open data: storage, inflow, load and marginal cost by subsystem.

Read on 2026-12-28 (dados.ons.org.br, CKAN ``package_show`` and the files themselves):
* Licence of the four datasets used: Creative Commons Attribution (``cc-by``). No key, no registration.
* One CSV per year, UTF-8, ``;``, decimal point, one row per subsystem and date:
  ``ear_subsistema_di/EAR_DIARIO_SUBSISTEMA_{y}.csv``  since 2000 (stored energy, % of the maximum)
  ``ena_subsistema_di/ENA_DIARIO_SUBSISTEMA_{y}.csv``  since 2000 (gross natural inflow energy, % of the long-term mean)
  ``carga_energia_di/CARGA_ENERGIA_{y}.csv``           since 2000 (load, average MW)
  ``cmo_se/CMO_SEMANAL_{y}.csv``                       since 2005 (weekly average marginal operating cost, R$/MWh)
* The subsystem code comes padded ("N ", "S "); days without a value come empty and are dropped, never filled.
* ONS states that the data go through recurrent consistency checks and may change after publication: history read today
  carries the revisions made so far (``series_revisions`` records only the changes seen between two downloads here).
* The load series changes definition over time (dataset page): dispatched plants only until Feb 2021, then with
  forecast of the non-dispatched plants, then with micro and mini distributed generation from Apr/May 2023.
* Lags are what the files showed on 2026-12-28: storage and inflow up to the day before, load up to two days before,
  CMO with the reference date 2026-12-25 already present. The catalog uses a longer, typical lag.

The CMO is a model cost (DECOMP), NOT the settlement price (PLD), which is published by CCEE.
``source_id`` = ``<measure>:<subsystem>``, e.g. ``EAR_PCT:SE``.
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

BASE_URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
AGE_CURRENT = timedelta(hours=6)     # file of the current year (regenerated daily)
AGE_PAST = timedelta(days=30)        # past years are still revised from time to time


@dataclass(frozen=True)
class Measure:
    path: str
    date_column: str
    value_column: str
    first_year: int
    name: str
    unit: str
    frequency: F
    lag_days: int
    description: str
    notes: str = ""


_REVISED = "O ONS revisa valores já publicados: o histórico traz as revisões feitas até o dia da consulta."
MEASURES: dict[str, Measure] = {
    "EAR_PCT": Measure("ear_subsistema_di/EAR_DIARIO_SUBSISTEMA_{y}.csv", "ear_data", "ear_verif_subsistema_percentual",
                       2000, "Nível dos reservatórios (EAR)", "percent", F.DAILY, 2,
                       "Energia armazenada verificada, % da capacidade máxima do subsistema.", _REVISED),
    "ENA_PCT": Measure("ena_subsistema_di/ENA_DIARIO_SUBSISTEMA_{y}.csv", "ena_data", "ena_bruta_regiao_percentualmlt",
                       2000, "Afluência aos reservatórios (ENA)", "percent", F.DAILY, 2,
                       "Energia natural afluente bruta, % da média de longo termo (100 = média histórica).", _REVISED),
    "CARGA": Measure("carga_energia_di/CARGA_ENERGIA_{y}.csv", "din_instante", "val_cargaenergiamwmed",
                     2000, "Carga de energia", "MWmed", F.DAILY, 3, "Carga diária de energia, em MW médios.",
                     "A definição da carga mudou em março/2021 e em 2023 (geração não despachada e micro e "
                     "minigeração): os níveis antes e depois não são diretamente comparáveis. " + _REVISED),
    "CMO": Measure("cmo_se/CMO_SEMANAL_{y}.csv", "din_instante", "val_cmomediasemanal",
                   2005, "Custo marginal de operação (CMO)", "brl_per_mwh", F.WEEKLY, 7,
                   "Custo marginal de operação, média semanal, R$/MWh (modelo Decomp).",
                   "É um custo de modelo, não o preço de liquidação (PLD, da CCEE). " + _REVISED),
}
SUBSYSTEMS = {"SE": "Sudeste/Centro-Oeste", "S": "Sul", "NE": "Nordeste", "N": "Norte"}

CATALOG: list[SeriesInfo] = [
    SeriesInfo(provider="ons", source_id=f"{key}:{sub}", code=f"ONS:{key}:{sub}",
               name=f"{m.name} - {label}", unit=m.unit, frequency=m.frequency,
               currency="BRL" if key == "CMO" else None, country="BR", category="energy",
               description=m.description, notes=m.notes, publication_lag_days=m.lag_days,
               extra={"subsystem": sub, "attribution": "Fonte: ONS, Dados Abertos (CC-BY)"})
    for key, m in MEASURES.items() for sub, label in SUBSYSTEMS.items()
]


def parse(content: bytes, measure: Measure, subsystem: str) -> pd.Series:
    """Values of one subsystem in one yearly file; columns are located by name, never by position."""
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")), delimiter=";")
    header = reader.fieldnames or []
    missing = {"id_subsistema", measure.date_column, measure.value_column} - set(header)
    if missing:
        raise ProviderError(f"ons: unknown layout, missing column(s) {sorted(missing)} (header {header}).")
    out: dict[pd.Timestamp, float] = {}
    for row in reader:
        text = (row[measure.value_column] or "").strip()
        if (row["id_subsistema"] or "").strip() != subsystem or not text:
            continue
        try:
            day, value = pd.Timestamp(row[measure.date_column][:10]), float(text)
        except ValueError as exc:
            raise ProviderError(f"ons: unreadable row {row}.") from exc
        if out.get(day, value) != value:
            raise ProviderError(f"ons: two different values for {subsystem} on {day.date()}.")
        out[day] = value
    return pd.Series(out, dtype="float64")


class ONSProvider(DataProvider):
    code = "ons"
    name = "ONS - Dados Abertos (setor elétrico)"

    def __init__(self, cache_dir: Path | None = None, timeout: float = 60.0, rate_limit_per_minute: int = 60, *,
                 transport=None, today=None):
        self.cache_dir = Path(cache_dir or get_settings().data_dir) / "ons"
        self._timeout, self._transport = timeout, transport
        self._today = today or (lambda: datetime.now(UTC).date())
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), native_frequencies={}, rate_limit_per_minute=rate_limit_per_minute,
            notes="Brazilian power system by subsystem: reservoir storage, inflow, load, weekly marginal cost. "
                  "CC-BY; values may be revised after publication.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _file(self, path: str, year: int) -> bytes | None:
        """One yearly file, kept on disk (the four subsystems share it). None: the current year has no file yet."""
        rel = path.format(y=year)
        held = self.cache_dir / rel.rsplit("/", 1)[1]
        today = self._today()
        age = AGE_CURRENT if year >= today.year - 1 else AGE_PAST
        if held.exists() and datetime.now(UTC) - datetime.fromtimestamp(held.stat().st_mtime, UTC) < age:
            return held.read_bytes()
        self._limiter.acquire()
        url = f"{BASE_URL}/{rel}"
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as c:
                resp = c.get(url)
        except httpx.HTTPError as exc:
            raise ProviderError(f"ons: request failed ({type(exc).__name__}: {exc}) for {url}.") from exc
        if resp.status_code in (403, 404) and year == today.year and today.month == 1:
            return None              # first days of January: the file of the new year is not there yet
        if resp.status_code != 200:
            raise ProviderError(f"ons: HTTP {resp.status_code} for {url}.")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = held.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.replace(held)
        return resp.content

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        key, _, sub = str(source_id).partition(":")
        m = MEASURES.get(key)
        if m is None or sub not in SUBSYSTEMS:
            raise DataUnavailableError(f"ons: unknown series '{source_id}'.")
        parts = []
        for year in range(max(start.year, m.first_year), min(end.year, self._today().year) + 1):
            content = self._file(m.path, year)
            if content is not None:
                parts.append(parse(content, m, sub))
        parts = [p for p in parts if len(p)]
        s = pd.concat(parts).sort_index() if parts else pd.Series(dtype="float64")
        s.index = pd.DatetimeIndex(s.index, name="date")
        s = s[~s.index.duplicated(keep="last")]
        return s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))].to_frame("value")
