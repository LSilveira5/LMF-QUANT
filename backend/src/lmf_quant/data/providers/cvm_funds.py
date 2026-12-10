"""CVM fund daily reports - official daily quota (cota) of Brazilian investment funds that are NOT exchange-listed.

Source: CVM open-data portal, dataset "Fundos de Investimento: Documentos: Informe Diário"
(https://dados.cvm.gov.br/dataset/fi-doc-inf_diario), licence ODbL (``DATASET_LICENSES[("cvm_funds", ...)]``, read
2026-12-10). The registry comes from "Fundos de Investimento: Informação Cadastral"
(https://dados.cvm.gov.br/dataset/fi-cad, ``registro_fundo_classe.zip``: funds, classes and subclasses, CVM Resolution
175).

Files (static, no API, no key):
* ``DADOS/inf_diario_fi_YYYYMM.zip``: one CSV per month, from 2021-01. The CVM REGENERATES them with resubmissions:
  months M and M-1 daily, M-2..M-11 weekly; older months are final. The cache follows the same schedule.
* ``DADOS/HIST/inf_diario_fi_YYYY.zip``: one zip per year 2000..2020 holding twelve monthly CSVs; final.

Three layouts, told apart by the header (never by position):
* 2000..2020   ``CNPJ_FUNDO;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST``
* 2021..       ``TP_FUNDO;CNPJ_FUNDO;DT_COMPTC;...``
* RCVM 175     ``TP_FUNDO_CLASSE;CNPJ_FUNDO_CLASSE;ID_SUBCLASSE;DT_COMPTC;...``

Symbol: the 14 digits of the CNPJ of the fund / class (``12345678000190``; the punctuated form is accepted), or
``<CNPJ>-<ID_SUBCLASSE>`` for one subclass. A class that reports ONLY by subclass has no series of its own: the bare
CNPJ is then ambiguous and is refused with the list of subclasses (nothing is picked "by luck"). Rows of a subclass
never extend the series of the class and vice versa.

Mapping to bars (one value per day; there is no OHLC and no traded volume):
* open = high = low = close = ``VL_QUOTA``; volume, bid, ask = NaN; dividends = 0, split_ratio = 1.
* a row whose quota is missing or not positive is skipped and counted (no value is fabricated).

What the quota is and is NOT (say it wherever a fund result is shown):
* it is NET of the fund's own costs (management and performance fees, custody) - no fee is charged again;
* it does NOT include the investor's taxes: the half-yearly "come-cotas" reduces the NUMBER of quotas of each investor,
  not the quota, and income tax / IOF on redemption are the investor's. Returns are before investor taxes;
* cash paid out to investors (amortization, distributed income - common in closed-end funds) lowers the quota and is
  NOT in this dataset: the series of such a fund understates its return. Nothing is estimated;
* the quota of day D is delivered to the CVM by the next business day and published the morning after. The platform
  trades at the next bar (T+1); real subscription / redemption terms of each fund (D+0 .. D+30 and more) are not
  modelled.
"""

from __future__ import annotations

import io
import logging
import re
import threading
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities

log = logging.getLogger(__name__)

BASE_URL = "https://dados.cvm.gov.br/dados/FI"
DAILY_URL = BASE_URL + "/DOC/INF_DIARIO/DADOS/inf_diario_fi_{ym}.zip"
HIST_URL = BASE_URL + "/DOC/INF_DIARIO/DADOS/HIST/inf_diario_fi_{year}.zip"
REGISTRY_URL = BASE_URL + "/CAD/DADOS/registro_fundo_classe.zip"
FIRST_YEAR = 2000
FIRST_MONTHLY = (2021, 1)            # monthly zips start here; earlier months live in the yearly HIST zips
EXCHANGE = "CVM_FUNDOS"
TIMEZONE = "America/Sao_Paulo"
SYMBOL_RE = re.compile(r"^(\d{14})(?:-([A-Z0-9]{1,15}))?$")

# cache ages that follow the CVM regeneration schedule (module notes)
AGE_RECENT = timedelta(hours=20)     # months M and M-1 (regenerated daily)
AGE_WEEKLY = timedelta(days=7)       # months M-2 .. M-11 (regenerated weekly)
AGE_REGISTRY = timedelta(hours=20)


def normalize_symbol(symbol: str) -> tuple[str, str | None]:
    """(14 CNPJ digits, subclass id or None). Accepts ``12.345.678/0001-90`` and ``12345678000190[-SUBCLASS]``."""
    s = (symbol or "").strip().upper()
    m = re.fullmatch(r"(\d{2})\.?(\d{3})\.?(\d{3})/?(\d{4})-?(\d{2})(?:-([A-Z0-9]+))?", s)
    out = ("".join(m.groups()[:5]) + (f"-{m.group(6)}" if m.group(6) else "")) if m else s
    m = SYMBOL_RE.match(out)
    if not m:
        raise DataUnavailableError(
            f"'{symbol}' is not a CVM fund symbol: use the 14 digits of the CNPJ of the fund / class "
            "(e.g. 12345678000190), optionally followed by -<ID_SUBCLASSE>.")
    return m.group(1), m.group(2)


def format_cnpj(digits: str) -> str:
    return f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}/{digits[8:12]}-{digits[12:]}"


def months_between(start: date, end: date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def max_age(year: int, month: int, today: date) -> timedelta | None:
    """Oldest acceptable cached copy of a monthly file (None = final, never refreshed)."""
    back = (today.year - year) * 12 + (today.month - month)
    if back <= 1:
        return AGE_RECENT
    if back <= 11:
        return AGE_WEEKLY
    return None


def scan_csv(content: bytes, cnpj: str) -> tuple[list[tuple[str, str, str, str, str, str, str, str]], dict]:
    """Rows of ONE fund / class in one monthly CSV, located by the header's column names.

    Returns ``(rows, report)``; a row is ``(subclass, date, quota, net_assets, portfolio_value, inflow, outflow,
    holders)`` as the file's own text (no numeric conversion here). The search is a byte scan for the punctuated CNPJ
    followed by an exact comparison of the CNPJ COLUMN, so a CNPJ that merely appears elsewhere never matches."""
    nl = content.find(b"\n")
    header = content[:nl if nl >= 0 else len(content)].decode("latin-1").strip().lstrip("﻿").split(";")
    col = {name: i for i, name in enumerate(header)}
    key = next((c for c in ("CNPJ_FUNDO_CLASSE", "CNPJ_FUNDO") if c in col), None)
    needed = ("DT_COMPTC", "VL_QUOTA", "VL_PATRIM_LIQ")
    if key is None or any(c not in col for c in needed):
        raise ProviderError(f"cvm_funds: unknown layout of the daily report (header {header}). Stopped: the columns "
                            "are never guessed by position.")
    i_key, i_sub = col[key], col.get("ID_SUBCLASSE")
    pick = [col.get(c) for c in ("DT_COMPTC", "VL_QUOTA", "VL_PATRIM_LIQ", "VL_TOTAL", "CAPTC_DIA", "RESG_DIA",
                                 "NR_COTST")]
    needle = format_cnpj(cnpj).encode("ascii")
    rows, pos, n = [], 0, len(header)
    while True:
        hit = content.find(needle, pos)
        if hit < 0:
            break
        a = content.rfind(b"\n", 0, hit) + 1
        b = content.find(b"\n", hit)
        b = len(content) if b < 0 else b
        pos = b
        parts = content[a:b].decode("latin-1").rstrip("\r").split(";")
        if len(parts) != n or parts[i_key] != needle.decode("ascii"):
            continue
        sub = parts[i_sub].strip().upper() if i_sub is not None else ""
        rows.append((sub, *[(parts[i] if i is not None else "") for i in pick]))
    return rows, {"layout": key + ("+ID_SUBCLASSE" if i_sub is not None else ""), "rows": len(rows)}


class CVMFundsProvider(DataProvider):
    code = "cvm_funds"
    name = "CVM fundos (Informe Diário, ODbL)"

    def __init__(self, cache_dir: Path | None = None, timeout: float = 300.0, *, transport=None, clock=time.monotonic,
                 sleep=time.sleep, today=None):
        s = get_settings()
        self.cache_dir = Path(cache_dir or s.data_dir) / "cvm_funds"
        self.user_agent = (s.cvm_ipe_user_agent or "").strip()
        self.min_interval = float(s.cvm_ipe_min_interval_seconds)     # same portal, same access rule (>= 4 s, serial)
        self._timeout, self._transport, self._clock, self._sleep = timeout, transport, clock, sleep
        self._today = today or (lambda: datetime.now(UTC).date())
        self._lock = threading.Lock()
        self._last: float | None = None
        self._registry: dict | None = None
        self._registry_mtime: float | None = None
        self._caps = ProviderCapabilities(
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.FUND,), rate_limit_per_minute=15,
            supplies_adjusted_close=False, supplies_corporate_actions=False,
            notes="Official daily quota (cota) of Brazilian funds that are not exchange-listed, CVM Informe Diário "
                  "since 2000 (ODbL). The quota is net of the fund's fees and BEFORE the investor's taxes (come-cotas, "
                  "income tax); cash paid out to investors (amortization) is not in the data. Symbol = CNPJ of the "
                  "fund / class (14 digits), or CNPJ-SUBCLASS.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    # --- files -----------------------------------------------------------------------------------

    def _get(self, url: str) -> bytes:
        import httpx

        if not self.user_agent:
            raise ProviderError("cvm_funds: an honest User-Agent is required (cvm_ipe_user_agent is empty).")
        with self._lock:
            if self._last is not None:
                wait = self.min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=False) as c:
                    resp = c.get(url, headers={"User-Agent": self.user_agent})
            except httpx.HTTPError as exc:
                raise ProviderError(f"cvm_funds: request failed ({type(exc).__name__}: {exc}) for {url}.") from exc
            finally:
                self._last = self._clock()
        if resp.status_code == 404:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {url} returned HTTP 404.")
        if resp.status_code != 200:
            raise ProviderError(f"cvm_funds: HTTP {resp.status_code} for {url}. Stopped - not retried.")
        if resp.content[:4] != b"PK\x03\x04":
            raise ProviderError(f"cvm_funds: the answer for {url} is not a zip archive ({len(resp.content)} bytes).")
        return resp.content

    def _held(self, name: str, url: str, age: timedelta | None) -> Path:
        """Path of the cached file, downloaded when absent or older than ``age`` (None = final). A refresh that fails
        keeps the copy already held (logged); with no copy, the error is the answer."""
        path = self.cache_dir / name
        if path.exists():
            if age is None:
                return path
            if datetime.now(UTC) - datetime.fromtimestamp(path.stat().st_mtime, UTC) < age:
                return path
        try:
            body = self._get(url)
        except (ProviderError, DataUnavailableError) as exc:
            if path.exists():
                log.warning("cvm_funds refresh failed; using the held copy", extra={"file": name, "error": str(exc)})
                return path
            raise
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        return path

    def month_csv(self, year: int, month: int) -> bytes | None:
        """Content of the monthly CSV, or None when the CVM does not publish that month (HTTP 404 / absent member)."""
        ym = f"{year}{month:02d}"
        try:
            if (year, month) >= FIRST_MONTHLY:
                path = self._held(f"inf_diario_fi_{ym}.zip", DAILY_URL.format(ym=ym),
                                  max_age(year, month, self._today()))
            else:
                path = self._held(f"inf_diario_fi_{year}.zip", HIST_URL.format(year=year), None)
        except DataUnavailableError:
            return None
        with zipfile.ZipFile(path) as z:
            member = next((n for n in z.namelist() if n.lower().endswith(f"inf_diario_fi_{ym}.csv")), None)
            return z.read(member) if member else None

    # --- registry --------------------------------------------------------------------------------

    def registry(self) -> dict:
        """``{"class": {cnpj: {...}}, "fund": {cnpj: {...}}, "subclass": {id: {...}}}`` from the CVM registry (current
        snapshot of the last business day; it carries cancelled funds too)."""
        import pandas as pd

        path = self._held("registro_fundo_classe.zip", REGISTRY_URL, AGE_REGISTRY)
        mtime = path.stat().st_mtime
        if self._registry is not None and self._registry_mtime == mtime:
            return self._registry

        def read(z: zipfile.ZipFile, member: str) -> pd.DataFrame:
            return pd.read_csv(io.BytesIO(z.read(member)), sep=";", dtype=str, encoding="latin-1",
                               keep_default_na=False, quoting=3)

        def name(v: str) -> str:
            return " ".join(v.replace("\xa0", " ").split())

        def day(v: str) -> date | None:
            try:
                return date.fromisoformat(v[:10]) if v else None
            except ValueError:
                return None

        with zipfile.ZipFile(path) as z:
            funds, classes, subs = (read(z, f"registro_{k}.csv") for k in ("fundo", "classe", "subclasse"))
        fund_cnpj = dict(zip(funds["ID_Registro_Fundo"], funds["CNPJ_Fundo"], strict=True))
        out: dict = {"class": {}, "fund": {}, "subclass": {}}
        for r in funds.to_dict("records"):
            out["fund"][r["CNPJ_Fundo"].zfill(14)] = {
                "name": name(r["Denominacao_Social"]), "type": r["Tipo_Fundo"], "status": r["Situacao"],
                "start": day(r["Data_Constituicao"]) or day(r["Data_Registro"]), "manager": r.get("Gestor") or None,
                "administrator": r.get("Administrador") or None,
                "adapted_rcvm175": day(r.get("Data_Adaptacao_RCVM175", ""))}
        class_cnpj: dict[str, str] = {}
        for r in classes.to_dict("records"):
            cnpj = r["CNPJ_Classe"].zfill(14)
            class_cnpj[r["ID_Registro_Classe"]] = cnpj
            parent = fund_cnpj.get(r["ID_Registro_Fundo"], "")
            out["class"][cnpj] = {
                "name": name(r["Denominacao_Social"]), "type": r["Tipo_Classe"], "status": r["Situacao"],
                "start": day(r["Data_Inicio"]) or day(r["Data_Constituicao"]) or day(r["Data_Registro"]),
                "category": r.get("Classificacao") or None, "anbima": r.get("Classificacao_Anbima") or None,
                "benchmark": r.get("Indicador_Desempenho") or None, "audience": r.get("Publico_Alvo") or None,
                "open_ended": r.get("Forma_Condominio") or None, "fund_cnpj": parent.zfill(14) if parent else None}
        for r in subs.to_dict("records"):
            out["subclass"][r["ID_Subclasse"].strip().upper()] = {
                "name": name(r["Denominacao_Social"]), "status": r["Situacao"],
                "start": day(r["Data_Inicio"]) or day(r["Data_Constituicao"]),
                "class_cnpj": class_cnpj.get(r["ID_Registro_Classe"]), "audience": r.get("Publico_Alvo") or None}
        # a class registered under CVM Resolution 175 keeps the CNPJ (and the quota history) of the fund it came from:
        # its own "Data_Inicio" is the ADAPTATION date, so the history starts at the earliest of the three records
        for cnpj, rec in out["class"].items():
            parents = (out["fund"].get(cnpj), out["fund"].get(rec.get("fund_cnpj") or ""))
            starts = [d for d in (rec["start"], *[(f or {}).get("start") for f in parents]) if d]
            rec["start"] = min(starts) if starts else None
        self._registry, self._registry_mtime = out, mtime
        return out

    def describe(self, provider_symbol: str) -> dict | None:
        """Registry record of the symbol (class first, then the fund of the same CNPJ), or None when unknown."""
        cnpj, sub = normalize_symbol(provider_symbol)
        reg = self.registry()
        base = reg["class"].get(cnpj) or reg["fund"].get(cnpj)
        if base is None:
            return None
        if sub is None:
            return {**base, "cnpj": cnpj, "subclass": None,
                    "subclasses": sorted(k for k, v in reg["subclass"].items() if v["class_cnpj"] == cnpj)}
        rec = reg["subclass"].get(sub)
        if rec is None or rec["class_cnpj"] != cnpj:
            return None
        return {**base, **{k: v for k, v in rec.items() if v is not None}, "cnpj": cnpj, "subclass": sub,
                "class_name": base["name"], "subclasses": []}

    def search(self, query: str, limit: int = 50) -> list[dict]:
        """Funds / classes of the CVM registry whose name contains every word of ``query`` (or whose CNPJ starts with
        its digits). Running funds first. Nothing is returned that the registry does not carry."""
        words = [w for w in _fold(query).split() if w]
        digits = re.sub(r"\D", "", query)
        if not words:
            return []
        reg = self.registry()
        hits: dict[str, dict] = {}
        for kind in ("class", "fund"):
            for cnpj, r in reg[kind].items():
                if cnpj in hits:
                    continue
                name = _fold(r["name"])
                if all(w in name for w in words) or (len(digits) >= 8 and cnpj.startswith(digits)):
                    hits[cnpj] = {"provider_symbol": cnpj, "cnpj": format_cnpj(cnpj), "name": r["name"],
                                  "type": r["type"], "status": r["status"], "start": r["start"],
                                  "category": r.get("category"),
                                  "anbima": r.get("anbima"), "audience": r.get("audience")}
        running = lambda h: not h["status"].lower().startswith("em funcionamento")  # noqa: E731
        return sorted(hits.values(), key=lambda h: (running(h), h["name"]))[:limit]

    # --- DataProvider ----------------------------------------------------------------------------

    def rows(self, provider_symbol: str, start: date, end: date) -> tuple[list[tuple], dict]:
        """Daily rows ``(date, quota, net_assets, portfolio_value, inflow, outflow, holders)`` of the symbol in
        [start, end] and the report of what was read, skipped and not published."""
        cnpj, sub = normalize_symbol(provider_symbol)
        today = self._today()
        start, end = max(start, date(FIRST_YEAR, 1, 1)), min(end, today)
        report = {"months_missing": [], "skipped_non_positive_quota": 0, "duplicates_dropped": 0,
                  "other_subclasses": set()}
        by_day: dict[date, tuple] = {}
        for y, m in months_between(start, end) if start <= end else []:
            content = self.month_csv(y, m)
            if content is None:
                report["months_missing"].append(f"{y}-{m:02d}")
                continue
            found, _ = scan_csv(content, cnpj)
            for s, d, quota, pl, total, inflow, outflow, holders in found:
                if s != (sub or ""):
                    report["other_subclasses"].add(s or "(class)")
                    continue
                try:
                    day, q = date.fromisoformat(d), float(quota)
                except ValueError:
                    report["skipped_non_positive_quota"] += 1
                    continue
                if not (start <= day <= end):
                    continue
                if not q > 0:
                    report["skipped_non_positive_quota"] += 1
                    continue
                if day in by_day:
                    report["duplicates_dropped"] += 1
                by_day[day] = (day, q, _num(pl), _num(total), _num(inflow), _num(outflow), _num(holders))
        report["other_subclasses"] = sorted(report["other_subclasses"])
        if not by_day and sub is None and any(s != "(class)" for s in report["other_subclasses"]):
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: {format_cnpj(cnpj)} reports its quota only by subclass "
                f"({', '.join(report['other_subclasses'])}); the bare CNPJ is ambiguous.",
                suggestion=f"Use {cnpj}-<ID_SUBCLASSE>, e.g. {cnpj}-{report['other_subclasses'][0]}.")
        return [by_day[d] for d in sorted(by_day)], report

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date):
        import numpy as np
        import pandas as pd

        from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

        if frequency != Frequency.D1:
            raise ProviderError("CVM fund reports provide one quota per day only.")
        info = self.describe(provider_symbol)
        if info and info.get("start"):
            start = max(start, info["start"] - timedelta(days=31))      # no request for months before the fund existed
        rows, report = self.rows(provider_symbol, start, end)
        self.last_report = report
        if not rows:
            return empty_bars()
        idx = pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows])).tz_localize("UTC").rename("ts")
        q = np.array([r[1] for r in rows], dtype=float)
        bars = pd.DataFrame({"open": q, "high": q, "low": q, "close": q, "adj_close": np.nan, "volume": np.nan,
                             "dividends": 0.0, "split_ratio": 1.0}, index=idx)
        return bars[BAR_COLUMNS]

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        cnpj, sub = normalize_symbol(provider_symbol)
        info = self.describe(provider_symbol)
        if info is None:
            return None
        return AssetInfo(provider_symbol=f"{cnpj}-{sub}" if sub else cnpj, name=info["name"][:200], currency="BRL",
                         exchange=EXCHANGE, timezone=TIMEZONE, asset_class=AssetClass.FUND,
                         first_trade_date=info.get("start"),
                         classification_source="CVM registry (registro_fundo_classe)", instrument_type=info.get("type"))


def _fold(text: str) -> str:
    """Lower case without accents: 'AÇÕES' and 'acoes' are the same word in a search."""
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def _num(v: str) -> float | None:
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None
