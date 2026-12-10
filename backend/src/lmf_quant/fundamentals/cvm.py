"""CVM open data (dados.cvm.gov.br): company register, DFP (annual) and ITR (quarterly) filings.

Verified on 2026-09-25 against the portal and its data dictionaries (``META``), and on the real
files ``cad_cia_aberta.csv``, ``dfp_cia_aberta_2025.zip`` and ``itr_cia_aberta_2025.zip``:

* Licence: Open Database License (ODbL), stated on each dataset page. Attribution; derived databases
  that are redistributed must stay under ODbL (the LMF use is internal and academic).
* Files are ';'-separated, Latin-1, one header row.
* Register (``CAD/DADOS/cad_cia_aberta.csv``): a CURRENT snapshot, one row per registration (CD_CVM),
  with CNPJ_CIA, DENOM_SOCIAL, DENOM_COMERC, DT_REG, SIT + DT_INI_SIT, DT_CANCEL + MOTIVO_CANCEL,
  CATEG_REG + DT_INI_CATEG, SIT_EMISSOR + DT_INI_SIT_EMISSOR, SETOR_ATIV, TP_MERC, CONTROLE_ACIONARIO.
  One CNPJ can have several codes (a cancelled registration and a later one). A code can appear on
  several rows that differ only in TP_MERC (BOLSA and BALCAO ORGANIZADO): merged, both kept.
* DFP / ITR (``DOC/{DFP,ITR}/DADOS/{dfp,itr}_cia_aberta_<year>.zip``):
  - the document index ``<form>_cia_aberta_<year>.csv`` lists EVERY version of every document:
    CNPJ_CIA, DT_REFER, VERSAO, DENOM_CIA, CD_CVM, CATEG_DOC, ID_DOC, DT_RECEB (receipt date, no time
    of day), LINK_DOC;
  - the statements ``<form>_cia_aberta_<ST>_<con|ind>_<year>.csv`` (ST = BPA, BPP, DRE, DFC_MD,
    DFC_MI, ...) carry CNPJ_CIA, DT_REFER, VERSAO, GRUPO_DFP, MOEDA, ESCALA_MOEDA, ORDEM_EXERC
    (ULTIMO = the document's period, PENULTIMO = prior-period comparative), DT_INI_EXERC (not in
    BPA/BPP: balance sheets are positions at DT_FIM_EXERC), DT_FIM_EXERC, CD_CONTA, DS_CONTA, VL_CONTA,
    ST_CONTA_FIXA. They have NO receipt date: the filing date of a value is the DT_RECEB of the index
    row with the same (CNPJ_CIA, DT_REFER, VERSAO);
  - the statements contain ONLY the LATEST version of each document ("updated weekly with the
    restatements"): values of an earlier version are no longer published. They are never
    reconstructed; a version whose values are absent is stored with ``values_published = False``;
  - ITR income statements have both the quarter (3 months) and the year-to-date rows, told apart by
    DT_INI_EXERC; cash-flow statements are year-to-date;
  - ESCALA_MOEDA is MIL or UNIDADE (values in thousands or units); MOEDA is REAL.
  - ``<form>_cia_aberta_composicao_capital_<year>.csv`` (phase C): share counts of each document version at
    its reference date - QT_ACAO_ORDIN_CAP_INTEGR, QT_ACAO_PREF_CAP_INTEGR, QT_ACAO_TOTAL_CAP_INTEGR (paid-in
    shares: common, preferred, total) and QT_ACAO_ORDIN_TESOURO, QT_ACAO_PREF_TESOURO, QT_ACAO_TOTAL_TESOURO
    (treasury). Stored as facts of statement ``CAPITAL`` (unit ``shares``, position at DT_REFER) under their
    original column names; like the statements, only the latest version of each document is published.
* FCA - Formulário Cadastral (``DOC/FCA/DADOS/fca_cia_aberta_<year>.zip``), verified on 2026-10-06 against the
  dataset page (licence ODbL, weekly update, history since 2010), the dictionary ``DOC/FCA/META/fca_cia_aberta.zip``
  and the real ``fca_cia_aberta_2025.zip`` (';', Latin-1, CRLF):
  - the document index ``fca_cia_aberta_<year>.csv`` has EXACTLY the DFP/ITR index layout (CATEG_DOC = FCA) and
    lists every version; DT_REFER is the 1st of January of the year;
  - ``fca_cia_aberta_valor_mobiliario_<year>.csv`` (section 2 of Annex 22 of ICVM 480) - one row per security and
    trading segment: CNPJ_Companhia, Data_Referencia, Versao, ID_Documento, Nome_Empresarial, Valor_Mobiliario,
    Sigla_Classe_Acao_Preferencial, Classe_Acao_Preferencial, Codigo_Negociacao, Composicao_BDR_Unit, Mercado,
    Sigla_Entidade_Administradora, Entidade_Administradora, Data_Inicio_Negociacao, Data_Fim_Negociacao,
    Segmento, Data_Inicio_Listagem, Data_Fim_Listagem. No ISIN and no receipt date (DT_RECEB comes from the index
    row with the same ID_Documento). Like DFP/ITR, it contains ONLY the latest version of each document;
  - Codigo_Negociacao is FREE TEXT typed by the filer: in the 2025 file 508 of 995 rows hold a B3-shaped code,
    441 are empty (debentures, commercial notes...) and 46 are not a ticker ('N/A', 'NÃO HÁ', '000000', '468-5',
    a bare root such as 'SEIVA', or a lower-case code 'tgma3'). Only ``TICKER_RE`` codes are kept (upper-cased,
    counted); nothing else is guessed. One ticker may appear on several rows (one per segment history, e.g.
    Básico until 2021-05-07 then Novo Mercado): its trading periods are kept, never merged with another ticker.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import httpx
import numpy as np
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.fundamentals.base import DocumentRef, FilingRecord, ParsedFinancials, RawFile, RegistrationRecord

BASE_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA"
REGISTER_URL = f"{BASE_URL}/CAD/DADOS/cad_cia_aberta.csv"
FORMS = ("DFP", "ITR")
STATEMENTS = ("BPA", "BPP", "DRE", "DFC_MD", "DFC_MI")      # balance sheet, income, cash flow
SCOPES = ("con", "ind")
SCALES = {"MIL": 1000.0, "UNIDADE": 1.0}
CURRENCIES = {"REAL": "BRL"}
ORDER = {"ÚLTIMO": False, "PENÚLTIMO": True}
ENCODING = "latin-1"
CAPITAL_COLUMNS = {
    "QT_ACAO_ORDIN_CAP_INTEGR": "Ações ordinárias integralizadas", "QT_ACAO_PREF_CAP_INTEGR": "Ações preferenciais "
    "integralizadas", "QT_ACAO_TOTAL_CAP_INTEGR": "Total de ações integralizadas",
    "QT_ACAO_ORDIN_TESOURO": "Ações ordinárias em tesouraria", "QT_ACAO_PREF_TESOURO": "Ações preferenciais em "
    "tesouraria", "QT_ACAO_TOTAL_TESOURO": "Total de ações em tesouraria"}
LICENSE = "ODbL (Open Database License), CVM open data portal - attribution; share-alike for redistributed databases"


FCA_FORM = "FCA"
FCA_DATASET = "fca_cia_aberta_valor_mobiliario"
FCA_COLUMNS = ("CNPJ_Companhia", "Data_Referencia", "Versao", "ID_Documento", "Nome_Empresarial", "Valor_Mobiliario",
               "Sigla_Classe_Acao_Preferencial", "Classe_Acao_Preferencial", "Codigo_Negociacao",
               "Composicao_BDR_Unit", "Mercado", "Sigla_Entidade_Administradora", "Entidade_Administradora",
               "Data_Inicio_Negociacao", "Data_Fim_Negociacao", "Segmento", "Data_Inicio_Listagem",
               "Data_Fim_Listagem")
# B3 trading code: 4-character root (letter first; e.g. B3SA) + 1-2 digits + optional suffix letter (SPRT3B)
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9]{3}\d{1,2}[A-Z]?$")


def financials_url(form: str, year: int) -> str:
    return f"{BASE_URL}/DOC/{form}/DADOS/{form.lower()}_cia_aberta_{year}.zip"


def fca_url(year: int) -> str:
    return f"{BASE_URL}/DOC/FCA/DADOS/fca_cia_aberta_{year}.zip"


@dataclass
class TradedSecurityRecord:
    """One row of ``fca_cia_aberta_valor_mobiliario``: a security the company declares, with its trading code and
    the trading/listing period of one segment. Dates are as filed (None when blank); ``ticker`` is None when
    ``raw_ticker`` is not a B3-shaped code."""

    tax_id: str
    document_id: str
    version: int
    reference_date: date
    company_name: str
    security_type: str | None           # Valor_Mobiliario (Ações Ordinárias, Ações Preferenciais, Units, ...)
    preferred_class: str | None         # Sigla_Classe_Acao_Preferencial (PNA, PNB, ...)
    raw_ticker: str | None
    ticker: str | None
    market: str | None                  # Bolsa | Balcão Organizado | Balcão Não-Organizado
    administrator: str | None           # Sigla_Entidade_Administradora (B3)
    segment: str | None                 # Novo Mercado, Nível 1, Básico, ...
    trading_start: date | None
    trading_end: date | None
    listing_start: date | None
    listing_end: date | None
    bdr_unit_composition: str | None


@dataclass
class ParsedFCA:
    filings: list[FilingRecord]
    securities: list[TradedSecurityRecord]
    report: dict = field(default_factory=dict)


def cnpj_digits(v: str) -> str:
    d = re.sub(r"\D", "", v or "")
    if len(d) != 14:
        raise ValidationError(f"Invalid CNPJ {v!r}: 14 digits expected.")
    return d


def cvm_code(v: str) -> str:
    v = (v or "").strip()
    if not v.isdigit():
        raise ValidationError(f"Invalid CVM code {v!r}.")
    return str(int(v))


def _date(v) -> date | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    return date.fromisoformat(str(v).strip())


def _text(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    v = str(v).strip()
    return v or None


def _csv(buf: bytes | io.IOBase) -> pd.DataFrame:
    src = io.BytesIO(buf) if isinstance(buf, bytes) else buf
    return pd.read_csv(src, sep=";", encoding=ENCODING, dtype=str, keep_default_na=False, na_values=[""])


class CVMOpenDataProvider:
    """Implements RegulatoryDataProvider, FundamentalDataProvider and DocumentProvider for the CVM."""

    code = "cvm"
    regulator = "CVM"
    forms = FORMS

    def __init__(self, timeout: float = 120.0):
        self._timeout = timeout

    # --- download (the portal's static files; no API) -------------------------------------------
    def _get(self, url: str) -> RawFile:
        try:
            r = httpx.get(url, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise DataUnavailableError(f"CVM open data unreachable ({url}): {exc}") from exc
        if r.status_code != 200:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {url} returned HTTP {r.status_code}.")
        return RawFile(url.rsplit("/", 1)[-1], r.content, url, datetime.now(UTC))

    def fetch_register(self) -> RawFile:
        return self._get(REGISTER_URL)

    def fetch_financials(self, form: str, year: int) -> RawFile:
        if form not in FORMS:
            raise ValidationError(f"form must be one of {FORMS}")
        return self._get(financials_url(form, year))

    # --- register ---------------------------------------------------------------------------------
    def parse_register(self, raw: RawFile) -> tuple[list[RegistrationRecord], dict]:
        df = _csv(raw.content)
        missing = {"CNPJ_CIA", "DENOM_SOCIAL", "CD_CVM", "DT_REG", "SIT"} - set(df.columns)
        if missing:
            raise ValidationError(f"Not a CVM company register (missing columns {sorted(missing)}).")
        report = {"rows": len(df), "rejected": [], "merged_market_types": 0}
        out: list[RegistrationRecord] = []
        for code, g in df.groupby("CD_CVM", sort=True):
            try:
                c = cvm_code(code)
                first = g.iloc[0]
                others = g.drop(columns=["TP_MERC"], errors="ignore").drop_duplicates()
                if len(others) > 1:
                    report["rejected"].append({"code": code, "reason": "rows differ beyond TP_MERC"})
                    continue
                markets = sorted({m for m in g.get("TP_MERC", pd.Series(dtype=str)).dropna()})
                report["merged_market_types"] += int(len(markets) > 1)
                out.append(RegistrationRecord(
                    tax_id=cnpj_digits(first["CNPJ_CIA"]), legal_name=_text(first["DENOM_SOCIAL"]) or "",
                    trade_name=_text(first.get("DENOM_COMERC")), code=c, registration_date=_date(first["DT_REG"]),
                    status=_text(first["SIT"]), status_since=_date(first.get("DT_INI_SIT")),
                    cancel_date=_date(first.get("DT_CANCEL")), cancel_reason=_text(first.get("MOTIVO_CANCEL")),
                    category=_text(first.get("CATEG_REG")), category_since=_date(first.get("DT_INI_CATEG")),
                    issuer_status=_text(first.get("SIT_EMISSOR")),
                    issuer_status_since=_date(first.get("DT_INI_SIT_EMISSOR")),
                    sector=_text(first.get("SETOR_ATIV")), market_type="; ".join(markets) or None,
                    control=_text(first.get("CONTROLE_ACIONARIO"))))
            except (ValidationError, ValueError) as exc:
                report["rejected"].append({"code": code, "reason": str(exc)[:200]})
        report["registrations"] = len(out)
        return out, report

    # --- DFP / ITR -------------------------------------------------------------------------------
    def parse_financials(self, raw: RawFile, form: str) -> ParsedFinancials:
        if form not in FORMS:
            raise ValidationError(f"form must be one of {FORMS}")
        try:
            z = zipfile.ZipFile(io.BytesIO(raw.content))
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"{raw.filename}: not a ZIP file.") from exc
        names = z.namelist()
        pat = re.compile(rf"^{form.lower()}_cia_aberta_(\d{{4}})\.csv$")
        idx_names = [n for n in names if pat.match(n)]
        if len(idx_names) != 1:
            raise ValidationError(f"{raw.filename}: expected one document index {form.lower()}_cia_aberta_<year>.csv")
        year = pat.match(idx_names[0]).group(1)
        report: dict = {"form": form, "year": int(year), "statements": {}, "rejected": {}}

        idx = _csv(z.read(idx_names[0]))
        filings, doc_of, bad_idx = self._index(idx, form)
        report["index_rows"], report["index_rejected"] = len(idx), bad_idx

        frames = []
        for st in STATEMENTS:
            for sc in SCOPES:
                name = f"{form.lower()}_cia_aberta_{st}_{sc}_{year}.csv"
                if name not in names:
                    report["statements"][f"{st}_{sc}"] = "file absent"
                    continue
                df = _csv(z.read(name))
                frames.append(self._facts(df, st, sc, doc_of, report))
        cap = f"{form.lower()}_cia_aberta_composicao_capital_{year}.csv"
        if cap in names:
            frames.append(self._capital(_csv(z.read(cap)), doc_of, report))
        else:
            report["statements"]["CAPITAL"] = "file absent"
        facts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return ParsedFinancials(filings, facts, report)

    @staticmethod
    def _index(idx: pd.DataFrame, form: str) -> tuple[list[FilingRecord], dict[tuple[str, str, str], str], int]:
        """Document index rows (same layout for DFP, ITR and FCA) -> filings, (CNPJ, DT_REFER, VERSAO) -> ID_DOC,
        and the number of rejected rows."""
        filings: list[FilingRecord] = []
        doc_of: dict[tuple[str, str, str], str] = {}
        bad = 0
        for r in idx.itertuples(index=False):
            try:
                rec = FilingRecord(tax_id=cnpj_digits(r.CNPJ_CIA), filer_code=cvm_code(r.CD_CVM),
                                   filer_name=_text(r.DENOM_CIA) or "", form_type=form,
                                   document_id=str(r.ID_DOC).strip(),
                                   version=int(r.VERSAO), reference_date=_date(r.DT_REFER),
                                   filing_date=_date(r.DT_RECEB), link=_text(r.LINK_DOC))
                if rec.reference_date is None or rec.filing_date is None or not rec.document_id:
                    raise ValueError("missing DT_REFER, DT_RECEB or ID_DOC")
            except (ValidationError, ValueError, TypeError):
                bad += 1
                continue
            filings.append(rec)
            doc_of[(rec.tax_id, rec.reference_date.isoformat(), str(rec.version))] = rec.document_id
        return filings, doc_of, bad

    # --- FCA (Formulário Cadastral): securities and trading codes declared by the company ----------------
    def fetch_fca(self, year: int) -> RawFile:
        return self._get(fca_url(int(year)))

    def parse_fca(self, raw: RawFile) -> ParsedFCA:
        """Document index (every version, with DT_RECEB) + ``valor_mobiliario`` rows (latest version only).
        Rows are kept as filed; a code that is not B3-shaped gets ``ticker=None`` (counted, never repaired beyond
        upper-casing). A row whose document is not in the index, or whose dates are unreadable, is rejected."""
        try:
            z = zipfile.ZipFile(io.BytesIO(raw.content))
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"{raw.filename}: not a ZIP file.") from exc
        names = z.namelist()
        pat = re.compile(r"^fca_cia_aberta_(\d{4})\.csv$")
        idx_names = [n for n in names if pat.match(n)]
        if len(idx_names) != 1:
            raise ValidationError(f"{raw.filename}: expected one document index fca_cia_aberta_<year>.csv")
        year = pat.match(idx_names[0]).group(1)
        vm_name = f"{FCA_DATASET}_{year}.csv"
        if vm_name not in names:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {raw.filename} has no {vm_name}.")
        idx = _csv(z.read(idx_names[0]))
        filings, doc_of, bad_idx = self._index(idx, FCA_FORM)
        latest: dict[tuple[str, str], int] = {}
        for f in filings:
            k = (f.tax_id, f.reference_date.isoformat())
            latest[k] = max(latest.get(k, 0), f.version)
        df = _csv(z.read(vm_name))
        missing = set(FCA_COLUMNS) - set(df.columns)
        if missing:
            raise ValidationError(f"{vm_name}: missing columns {sorted(missing)} (layout changed?).")
        report: dict = {"form": FCA_FORM, "dataset": FCA_DATASET, "year": int(year), "index_rows": len(idx),
                        "index_rejected": bad_idx, "rows": len(df), "rejected": {}, "tickers_valid": 0,
                        "tickers_blank": 0, "tickers_not_b3_shaped": 0, "tickers_upper_cased": 0,
                        "not_b3_shaped_samples": [], "rows_not_latest_version": 0}
        rej = report["rejected"]
        out: list[TradedSecurityRecord] = []
        for r in df.itertuples(index=False):
            try:
                tax_id = cnpj_digits(r.CNPJ_Companhia)
                ref, ver = _date(r.Data_Referencia), int(r.Versao)
                doc = doc_of.get((tax_id, ref.isoformat() if ref else "", str(ver)))
                if doc is None or doc != str(r.ID_Documento).strip():
                    rej["no index row for (CNPJ, DT_REFER, VERSAO, ID_DOC)"] = rej.get(
                        "no index row for (CNPJ, DT_REFER, VERSAO, ID_DOC)", 0) + 1
                    continue
                dates = [_date(getattr(r, c)) for c in ("Data_Inicio_Negociacao", "Data_Fim_Negociacao",
                                                         "Data_Inicio_Listagem", "Data_Fim_Listagem")]
            except (ValidationError, ValueError, TypeError):
                rej["unreadable CNPJ, version or date"] = rej.get("unreadable CNPJ, version or date", 0) + 1
                continue
            if ver != latest[(tax_id, ref.isoformat())]:
                report["rows_not_latest_version"] += 1
            raw_ticker = _text(r.Codigo_Negociacao)
            ticker = None
            if raw_ticker is None:
                report["tickers_blank"] += 1
            elif TICKER_RE.match(raw_ticker.upper()):
                ticker = raw_ticker.upper()
                report["tickers_valid"] += 1
                report["tickers_upper_cased"] += int(ticker != raw_ticker)
            else:
                report["tickers_not_b3_shaped"] += 1
                if len(report["not_b3_shaped_samples"]) < 20 and raw_ticker not in report["not_b3_shaped_samples"]:
                    report["not_b3_shaped_samples"].append(raw_ticker)
            out.append(TradedSecurityRecord(
                tax_id=tax_id, document_id=doc, version=ver, reference_date=ref,
                company_name=_text(r.Nome_Empresarial) or "", security_type=_text(r.Valor_Mobiliario),
                preferred_class=_text(r.Sigla_Classe_Acao_Preferencial), raw_ticker=raw_ticker, ticker=ticker,
                market=_text(r.Mercado), administrator=_text(r.Sigla_Entidade_Administradora),
                segment=_text(r.Segmento), trading_start=dates[0], trading_end=dates[1], listing_start=dates[2],
                listing_end=dates[3], bdr_unit_composition=_text(r.Composicao_BDR_Unit)))
        report["securities"] = len(out)
        return ParsedFCA(filings, out, report)

    @staticmethod
    def _facts(df: pd.DataFrame, statement: str, scope: str, doc_of: dict, report: dict) -> pd.DataFrame:
        key = f"{statement}_{scope}"
        rej: dict[str, int] = {}

        def drop(mask, reason):
            n = int(mask.sum())
            if n:
                rej[reason] = rej.get(reason, 0) + n
            return df[~mask]

        n0 = len(df)
        df = df.copy()
        df["tax_id"] = df["CNPJ_CIA"].str.replace(r"\D", "", regex=True)
        df["document_id"] = [doc_of.get((t, d, v)) for t, d, v in zip(df["tax_id"], df["DT_REFER"], df["VERSAO"],
                                                                       strict=True)]
        df = drop(df["document_id"].isna(), "no index row for (CNPJ, DT_REFER, VERSAO)")
        df = drop(~df["MOEDA"].isin(CURRENCIES), "currency other than REAL")
        df = drop(~df["ESCALA_MOEDA"].isin(SCALES), "unknown ESCALA_MOEDA")
        df = drop(~df["ORDEM_EXERC"].isin(ORDER), "unknown ORDEM_EXERC")
        value = pd.to_numeric(df["VL_CONTA"], errors="coerce")
        df = drop(value.isna(), "VL_CONTA not numeric")
        value = pd.to_numeric(df["VL_CONTA"], errors="coerce")
        out = pd.DataFrame({
            "document_id": df["document_id"], "statement": statement, "scope": scope,
            "account_code": df["CD_CONTA"].str.strip(), "account_name": df["DS_CONTA"].fillna("").str.strip(),
            "fixed_account": df["ST_CONTA_FIXA"].map({"S": True, "N": False}),
            "period_start": pd.to_datetime(df["DT_INI_EXERC"]).dt.date if "DT_INI_EXERC" in df else None,
            "period_end": pd.to_datetime(df["DT_FIM_EXERC"]).dt.date,
            "comparative": df["ORDEM_EXERC"].map(ORDER).astype(bool),
            "value": value * df["ESCALA_MOEDA"].map(SCALES),
            "currency": df["MOEDA"].map(CURRENCIES), "reported_scale": df["ESCALA_MOEDA"],
        })
        k = ["document_id", "account_code", "period_start", "period_end"]
        dup = out.duplicated(k, keep=False)
        if dup.any():
            conflicting = out[dup].groupby(k, dropna=False)["value"].transform("nunique") > 1
            bad = out[dup][conflicting].index
            if len(bad):
                rej["duplicate key with different values (both rejected)"] = len(bad)
            out = out.drop(index=bad)
            before = len(out)
            out = out.drop_duplicates(k)
            if before - len(out):
                report.setdefault("identical_duplicates_dropped", 0)
                report["identical_duplicates_dropped"] += before - len(out)
        report["statements"][key] = {"rows": n0, "facts": len(out)}
        if rej:
            report["rejected"][key] = rej
        return out

    @staticmethod
    def _capital(df: pd.DataFrame, doc_of: dict, report: dict) -> pd.DataFrame:
        """Share counts (composicao_capital) as position facts at the document's reference date.

        The CVM file sometimes repeats the row of a document version (seen in the 2025 DFP). Identical repeats are
        read once; repeats that DISAGREE on a share count are rejected for that document (never one picked silently).
        Both cases are counted in the report."""
        rows, rej = [], {}

        def count(why: str) -> None:
            rej[why] = rej.get(why, 0) + 1

        seen: dict[str, dict] = {}
        conflicting: set[str] = set()
        for r in df.itertuples(index=False):
            doc = doc_of.get((re.sub(r"\D", "", r.CNPJ_CIA), r.DT_REFER, str(r.VERSAO)))
            if doc is None:
                count("no index row for (CNPJ, DT_REFER, VERSAO)")
                continue
            values = {col: pd.to_numeric(getattr(r, col, None), errors="coerce") for col in CAPITAL_COLUMNS}
            key = {col: None if pd.isna(v) else float(v) for col, v in values.items()}
            if doc in seen:
                if seen[doc]["key"] == key and seen[doc]["refer"] == r.DT_REFER:
                    count("repeated row of a document (identical, read once)")
                else:
                    conflicting.add(doc)
                continue
            seen[doc] = {"key": key, "refer": r.DT_REFER}
        for doc in conflicting:
            count("repeated rows of a document with different share counts (document rejected)")
            del seen[doc]
        for doc, item in seen.items():
            for col, label in CAPITAL_COLUMNS.items():
                v = item["key"][col]
                if v is None:
                    count(f"{col} not numeric")
                    continue
                rows.append({"document_id": doc, "statement": "CAPITAL", "scope": "con", "account_code": col,
                             "account_name": label, "fixed_account": True, "period_start": None,
                             "period_end": date.fromisoformat(item["refer"]), "comparative": False, "value": v,
                             "currency": "shares", "reported_scale": "UNIDADE"})
        report["statements"]["CAPITAL"] = {"rows": len(df), "facts": len(rows)}
        if rej:
            report["rejected"]["CAPITAL"] = rej
        return pd.DataFrame(rows)

    # --- documents -------------------------------------------------------------------------------
    def document_ref(self, filing) -> DocumentRef:
        return DocumentRef(link=filing.link, format="Empresas.NET package (CVM RAD)",
                           note="original filing on the CVM RAD system; opening it needs the Empresas.NET program")
