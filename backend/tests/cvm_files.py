"""Synthetic files in the EXACT layout of the CVM open data (columns, ';', Latin-1), verified against
the real ``cad_cia_aberta.csv`` and ``dfp/itr_cia_aberta_2025.zip`` on 2026-09-25. Values are SYNTHETIC."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime

from lmf_quant.fundamentals.base import RawFile

INDEX_COLS = ["CNPJ_CIA", "DT_REFER", "VERSAO", "DENOM_CIA", "CD_CVM", "CATEG_DOC", "ID_DOC", "DT_RECEB", "LINK_DOC"]
FLOW_COLS = ["CNPJ_CIA", "DT_REFER", "VERSAO", "DENOM_CIA", "CD_CVM", "GRUPO_DFP", "MOEDA", "ESCALA_MOEDA",
             "ORDEM_EXERC", "DT_INI_EXERC", "DT_FIM_EXERC", "CD_CONTA", "DS_CONTA", "VL_CONTA", "ST_CONTA_FIXA"]
STOCK_COLS = [c for c in FLOW_COLS if c != "DT_INI_EXERC"]
CAD_COLS = ["CNPJ_CIA", "DENOM_SOCIAL", "DENOM_COMERC", "DT_REG", "DT_CONST", "DT_CANCEL", "MOTIVO_CANCEL", "SIT",
            "DT_INI_SIT", "CD_CVM", "SETOR_ATIV", "TP_MERC", "CATEG_REG", "DT_INI_CATEG", "SIT_EMISSOR",
            "DT_INI_SIT_EMISSOR", "CONTROLE_ACIONARIO"]

CNPJ = "12.345.678/0001-95"
NAME = "EMPRESA TESTE S.A."
CODE = "099999"


def _csv(cols: list[str], rows: list[dict]) -> bytes:
    lines = [";".join(cols)] + [";".join(str(r.get(c, "")) for c in cols) for r in rows]
    return ("\n".join(lines) + "\n").encode("latin-1")


def filing(doc_id, version, dt_refer, dt_receb, cnpj=CNPJ, name=NAME, code=CODE, form="DFP"):
    return {"CNPJ_CIA": cnpj, "DT_REFER": dt_refer, "VERSAO": version, "DENOM_CIA": name, "CD_CVM": code,
            "CATEG_DOC": form, "ID_DOC": doc_id, "DT_RECEB": dt_receb,
            "LINK_DOC": f"http://www.rad.cvm.gov.br/ENETCONSULTA/frmDownloadDocumento.aspx?CodigoInstituicao=1&"
                        f"NumeroSequencialDocumento={doc_id}"}


def line(dt_refer, version, account, desc, value, end, start=None, comparative=False, scale="MIL", cnpj=CNPJ,
         group="DF Consolidado - Demonstração do Resultado"):
    r = {"CNPJ_CIA": cnpj, "DT_REFER": dt_refer, "VERSAO": version, "DENOM_CIA": NAME, "CD_CVM": CODE,
         "GRUPO_DFP": group, "MOEDA": "REAL", "ESCALA_MOEDA": scale,
         "ORDEM_EXERC": "PENÚLTIMO" if comparative else "ÚLTIMO", "DT_FIM_EXERC": end, "CD_CONTA": account,
         "DS_CONTA": desc, "VL_CONTA": f"{value:.10f}", "ST_CONTA_FIXA": "S"}
    if start is not None:
        r["DT_INI_EXERC"] = start
    return r


def financials_zip(year: int, index: list[dict], dre_con: list[dict] = (), bpa_con: list[dict] = (),
                   form: str = "DFP", more: dict | None = None) -> RawFile:
    """``more``: {"BPP_con": rows, "DFC_MI_con": rows, ...} for other statement files."""
    f = form.lower()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{f}_cia_aberta_{year}.csv", _csv(INDEX_COLS, index))
        z.writestr(f"{f}_cia_aberta_DRE_con_{year}.csv", _csv(FLOW_COLS, list(dre_con)))
        z.writestr(f"{f}_cia_aberta_BPA_con_{year}.csv", _csv(STOCK_COLS, list(bpa_con)))
        for key, rows in (more or {}).items():
            cols = (CAPITAL_COLS if key == "composicao_capital" else STOCK_COLS if key.startswith(("BPA", "BPP"))
                    else FLOW_COLS)
            z.writestr(f"{f}_cia_aberta_{key}_{year}.csv", _csv(cols, list(rows)))
    return RawFile(f"{f}_cia_aberta_{year}.zip", buf.getvalue(), None, datetime(2026, 9, 25, tzinfo=UTC))


CAPITAL_COLS = ["CNPJ_CIA", "DT_REFER", "VERSAO", "DENOM_CIA", "QT_ACAO_ORDIN_CAP_INTEGR", "QT_ACAO_PREF_CAP_INTEGR",
                "QT_ACAO_TOTAL_CAP_INTEGR", "QT_ACAO_ORDIN_TESOURO", "QT_ACAO_PREF_TESOURO", "QT_ACAO_TOTAL_TESOURO"]


def capital(dt_refer, version, on, pn, on_treasury=0, pn_treasury=0, cnpj=CNPJ):
    """A row of <form>_cia_aberta_composicao_capital_<year>.csv (share counts)."""
    return {"CNPJ_CIA": cnpj, "DT_REFER": dt_refer, "VERSAO": version, "DENOM_CIA": NAME,
            "QT_ACAO_ORDIN_CAP_INTEGR": on, "QT_ACAO_PREF_CAP_INTEGR": pn, "QT_ACAO_TOTAL_CAP_INTEGR": on + pn,
            "QT_ACAO_ORDIN_TESOURO": on_treasury, "QT_ACAO_PREF_TESOURO": pn_treasury,
            "QT_ACAO_TOTAL_TESOURO": on_treasury + pn_treasury}


def register(rows: list[dict]) -> RawFile:
    return RawFile("cad_cia_aberta.csv", _csv(CAD_COLS, rows), None, datetime(2026, 9, 25, tzinfo=UTC))


# --- FCA (Formulário Cadastral): header of fca_cia_aberta_valor_mobiliario_<year>.csv as in the real
# fca_cia_aberta_2025.zip downloaded 2026-10-06 (the index has the DFP/ITR layout, CATEG_DOC = FCA). Values SYNTHETIC.
FCA_VM_COLS = ["CNPJ_Companhia", "Data_Referencia", "Versao", "ID_Documento", "Nome_Empresarial", "Valor_Mobiliario",
               "Sigla_Classe_Acao_Preferencial", "Classe_Acao_Preferencial", "Codigo_Negociacao", "Composicao_BDR_Unit",
               "Mercado", "Sigla_Entidade_Administradora", "Entidade_Administradora", "Data_Inicio_Negociacao",
               "Data_Fim_Negociacao", "Segmento", "Data_Inicio_Listagem", "Data_Fim_Listagem"]


def fca_security(doc_id, version, ticker, start="2010-01-04", end="", dt_refer="2025-01-01", cnpj=CNPJ, name=NAME,
                 kind="Ações Ordinárias", market="Bolsa", admin="B3", segment="Novo Mercado"):
    return {"CNPJ_Companhia": cnpj, "Data_Referencia": dt_refer, "Versao": version, "ID_Documento": doc_id,
            "Nome_Empresarial": name, "Valor_Mobiliario": kind, "Codigo_Negociacao": ticker, "Mercado": market,
            "Sigla_Entidade_Administradora": admin,
            "Entidade_Administradora": "B3 S.A. - Brasil, Bolsa, Balcão." if admin == "B3" else "",
            "Data_Inicio_Negociacao": start, "Data_Fim_Negociacao": end, "Segmento": segment,
            "Data_Inicio_Listagem": start, "Data_Fim_Listagem": end}


def fca_zip(year: int, index: list[dict], securities: list[dict]) -> RawFile:
    """``index``: rows of ``filing(..., form="FCA")``; ``securities``: rows of ``fca_security``. CRLF like the
    real file."""
    def crlf(b: bytes) -> bytes:
        return b.replace(b"\n", b"\r\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"fca_cia_aberta_{year}.csv", crlf(_csv(INDEX_COLS, index)))
        z.writestr(f"fca_cia_aberta_valor_mobiliario_{year}.csv", crlf(_csv(FCA_VM_COLS, securities)))
    return RawFile(f"fca_cia_aberta_{year}.zip", buf.getvalue(), None, datetime(2026, 9, 25, tzinfo=UTC))
