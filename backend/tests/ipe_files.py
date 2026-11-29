"""Synthetic CVM IPE index files in the EXACT layout of the real ``ipe_cia_aberta_<year>.zip`` (13 columns, ';',
cp1252, CRLF, ``numProtocolo`` in ``Link_Download``; verified on the real 2003..2026 files, gate section 12).

The golden rows reproduce the dates of real filings documented in the gate (section 12.5 / 12.11: PETR 2026-08-06,
ITUB 2026-05-28, BBAS 2024 split and 2026 remuneration, ITUB 2018 split); subjects are shortened and every protocol
number is SYNTHETIC. The edge rows are synthetic: the shared foreign CNPJ, a weekend delivery, a future
``Data_Referencia``, re-filings, a fractions / auction notice, a duplicate row."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime

from lmf_quant.fundamentals.base import RawFile

COLS = ("CNPJ_Companhia", "Nome_Companhia", "Codigo_CVM", "Data_Referencia", "Categoria", "Tipo", "Especie",
        "Assunto", "Data_Entrega", "Tipo_Apresentacao", "Protocolo_Entrega", "Versao", "Link_Download")
BBAS = ("00.000.000/0001-91", "BANCO DO BRASIL S.A.", "1023")
PETR = ("33.000.167/0001-01", "PETRÓLEO BRASILEIRO S.A. - PETROBRAS", "9512")
ITUB = ("60.872.504/0001-23", "ITAÚ UNIBANCO HOLDING S.A.", "19348")
FOREIGN = ("00.000.000/0000-00", "FOREIGN ISSUER DESIGNATED ACTIVITY COMPANY", "900003")
TEST = ("12.345.678/0001-95", "EMPRESA TESTE S.A.", "99001")
AP, RE = "AP - Apresentação", "RE - Reapresentação Espontânea"


def link(num: int) -> str:
    return ("https://www.rad.cvm.gov.br/ENET/frmDownloadDocumento.aspx?Tela=ext&descTipo=IPE&CodigoInstituicao=1&"
            f"numProtocolo={num}&numSequencia=0&numVersao=1")


def row(issuer, delivered, category, subject="", *, num, tipo="", especie="", ref=None, pres=AP, version="1",
        protocol="") -> dict:
    cnpj, name, code = issuer
    return {"CNPJ_Companhia": cnpj, "Nome_Companhia": name, "Codigo_CVM": code, "Data_Referencia": ref or delivered,
            "Categoria": category, "Tipo": tipo, "Especie": especie, "Assunto": subject, "Data_Entrega": delivered,
            "Tipo_Apresentacao": pres, "Protocolo_Entrega": protocol, "Versao": version, "Link_Download": link(num)}


FR, AVISO, COM, RP = "Fato Relevante", "Aviso aos Acionistas", "Comunicado ao Mercado", "Relatório Proventos"
RCA = dict(tipo="Conselho de Administração", especie="Ata")


def rows_2024() -> list[dict]:
    return [
        # BBAS3 desdobramento 2:1, ex 2024-04-16: convocation + proposal a month before the AGE (proposal stage),
        # the decision filed the next business day after the AGE, the record-date notice (date notice)
        row(BBAS, "2024-01-03", "Assembleia", "Desdobramento de ações representativas do capital social do Banco",
            num=9_100_001, tipo="AGE", especie="Edital de Convocação", ref="2024-02-02"),
        row(BBAS, "2024-01-03", "Assembleia", "Desdobramento de ações representativas do capital social do Banco",
            num=9_100_002, tipo="AGE", especie="Proposta da Administração", ref="2024-02-02"),
        row(BBAS, "2024-02-05", FR, "Split de ações - Decisão AGE e aprovação do estatuto pelo Bacen", num=9_100_010),
        row(BBAS, "2024-04-05", COM, "Data base para o desdobramento das ações do BB", num=9_100_020,
            tipo="Outros Comunicados Não Considerados Fatos Relevantes"),
        # managers' remuneration: never a cash topic
        row(BBAS, "2024-03-25", "Reunião da Administração", "MONTANTE GLOBAL DA REMUNERAÇÃO DE ADMINISTRADORES",
            num=9_100_030, **RCA),
    ]


def rows_2026() -> list[dict]:
    return [
        # PETR4 dividend + JCP: decision (FR) 2026-08-06, RP 08-11 and its re-filing, data-com 08-21 -> ex 08-24
        row(PETR, "2026-08-06", FR, "Petrobras informa sobre remuneração aos acionistas", num=9_200_001),
        row(PETR, "2026-08-11", RP, num=9_200_002),
        row(PETR, "2026-08-14", RP, num=9_200_003, version="2"),
        # ITUB4 JCP 2Q26: FR + board minutes 2026-05-28, data-com 06-18 -> ex 06-19
        row(ITUB, "2026-05-28", FR, "Pagamento de Juros sobre o Capital Próprio", num=9_200_010),
        row(ITUB, "2026-05-28", "Reunião da Administração", "Pagamento de JCP", num=9_200_011, **RCA),
        # ITUB fractions / auction notice: second-order, never an event
        row(ITUB, "2026-06-10", AVISO, "Bonificação - leilão das frações de ações", num=9_200_012,
            tipo="Outros avisos"),
        # BBAS3: two remuneration announcements 8 days apart (4Q25 complement, ex 02-24; JCP advance, ex 03-03)
        row(BBAS, "2026-02-11", FR, "Remuneração Complementar aos Acionistas 4T25", num=9_200_020),
        row(BBAS, "2026-02-12", RP, num=9_200_021),
        row(BBAS, "2026-02-19", FR, "Remuneração aos Acionistas JCP Antecipação 1T26", num=9_200_022),
        row(BBAS, "2026-02-20", RP, num=9_200_023, version="2"),
        row(BBAS, "2026-02-24", RP, num=9_200_024),
        # the foreign issuers' shared CNPJ, CVM code 900003: never matched to BBAS (00.000.000/0001-91)
        row(FOREIGN, "2026-02-13", FR, "Pagamento de dividendos", num=9_200_030),
        row(FOREIGN, "2026-02-13", FR, "Pagamento de dividendos", num=9_200_030),        # duplicate row of the file
        # synthetic issuer: a decision delivered on a SATURDAY with a dirty future Data_Referencia
        row(TEST, "2026-09-12", AVISO, "Dividendos/Juros sobre Capital Próprio", num=9_200_040,
            tipo="Outros avisos", ref="3036-03-20"),
        # synthetic issuer: an AGO proposal on dividends before the board decision (proposal stage)
        row(TEST, "2026-03-02", "Assembleia", "Proposta de destinação do lucro líquido e de dividendos",
            num=9_200_041, tipo="AGO", especie="Proposta da Administração"),
        row(TEST, "2026-03-30", "Assembleia", "Destinação do lucro líquido e distribuição de dividendos",
            num=9_200_042, tipo="AGO", especie="Ata"),
        # a results release (category not classified)
        row(TEST, "2026-03-31", "Dados Econômico-Financeiros", "Release de resultados com dividendos", num=9_200_043,
            tipo="Press-release"),
    ]


def rows_2018() -> list[dict]:
    return [
        # ITUB4 desdobramento 50%, ex 2018-11-21: AGE minutes 08-06, the regulator's ratification and the
        # "prazos e orientacoes" notice 11-01 (text-only era: no Relatorio Proventos before 2022-10-07)
        row(ITUB, "2018-08-06", "Assembleia", "1. Desdobramento em 50% as ações escriturais||2. Aumento do capital",
            num=7_100_001, tipo="AGE", especie="Ata"),
        row(ITUB, "2018-11-01", AVISO, "Desdobramento de Ações em 50%: Prazos e Orientações", num=7_100_002,
            tipo="Outros avisos"),
        row(ITUB, "2018-11-01", "Ato Homologatório emitido por órgão regulador (BACEN, SUSEP, CVM)",
            "1. Desdobramento em 50% as ações escriturais", num=7_100_003),
        # an older-file row: empty Versao, presentation RE (re-filing), board minutes approving a proposal
        row(ITUB, "2018-10-15", "Reunião da Administração",
            "Aprovar proposta da Diretoria para pagamento de juros sobre o capital próprio", num=7_100_004,
            pres=RE, version="", **RCA),
    ]


CSAN = ("50.746.577/0001-15", "COSAN S.A.", "19836")


def rows_2021_csan() -> list[dict]:
    """Audit 2026-10-21 H1 (live CSAN3, desdobramento + dividend ex 2021-05-06): the board minutes of 03-31 are the
    board CALLING the AGO/E (the call is delivered the same day); the AGE decision Fato Relevante (v3, RE) and the
    dividend notice (v2, RE) are the ONLY rows of their documents in the index (earlier versions absent before 2021)."""
    sub = ("(i) aprovação: contas dos administradores, relatório da administração e demonstrações financeiras||"
           "(ii) destinação do lucro líquido e distribuição de dividendos||(iii) desdobramento de ações")
    return [
        row(CSAN, "2021-03-31", "Assembleia", sub, num=8_300_001, tipo="AGO/E", especie="Edital de Convocação",
            ref="2021-04-30"),
        row(CSAN, "2021-03-31", "Reunião da Administração", sub, num=8_300_002, **RCA),
        row(CSAN, "2021-04-28", "Assembleia", sub, num=8_300_003, tipo="AGO/E", especie="Proposta da Administração",
            ref="2021-04-30", pres=RE, version="5"),
        row(CSAN, "2021-04-30", AVISO, "Dividendos/Juros sobre Capital Próprio", num=8_300_004, tipo="Outros avisos",
            pres=RE, version="2"),
        row(CSAN, "2021-04-30", FR, "Desdobramento de ações", num=8_300_005, pres=RE, version="3"),
        row(CSAN, "2021-04-30", "Assembleia", "Ata da Assembleia Geral Ordinária e Extraordinária de 30/04/2021",
            num=8_300_006, tipo="AGO/E", especie="Ata", pres=RE, version="3"),
    ]


def rows_2024_bbas_feb() -> list[dict]:
    """Audit H2 (live BBAS3, JCP 1T24 ex 2024-03-12): the 4T23 complement FR 02-08, its RP, the minutes of the
    02-07 board delivered 02-20, and the event's own FR 02-23 (three days later)."""
    return [
        row(BBAS, "2024-02-08", FR, "Remuneração Complementar aos Acionistas 4T23", num=9_100_040),
        row(BBAS, "2024-02-15", RP, num=9_100_041, ref="2024-02-08"),
        row(BBAS, "2024-02-20", "Reunião da Administração",
            "DEMONSTRAÇÕES CONTÁBEIS INDIVIDUAIS E CONSOLIDADAS 2023 (BACEN/COSIF)||DISTRIBUIÇÃO DO RESULTADO BB",
            num=9_100_042, ref="2024-02-07", **RCA),
        row(BBAS, "2024-02-21", COM, "Remuneração aos acionistas 4T23, atualizado até a data-base", num=9_100_043,
            tipo="Outros Comunicados Não Considerados Fatos Relevantes"),
        row(BBAS, "2024-02-23", FR, "Remuneração aos Acionistas 1T24", num=9_100_044),
        row(BBAS, "2024-02-26", RP, num=9_100_045, ref="2024-02-23"),
    ]


M1_SUBJECTS = ("Conselho aprova proposta de grupamento", "Estudo de desdobramento", "Recomendação de dividendos",
               "Política de remuneração aos acionistas", "Não distribuição de dividendos",
               "Informe de rendimentos JCP", "Grupamento - cancelamento", "Subscrição de debêntures")


def csv_bytes(rows: list[dict]) -> bytes:
    lines = [";".join(COLS)] + [";".join(r[c] for c in COLS) for r in rows]
    return ("\r\n".join(lines) + "\r\n").encode("cp1252")


def ipe_zip(year: int, rows: list[dict], retrieved: datetime | None = None) -> RawFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        # fixed member timestamp: writestr(name, ...) stamps the wall clock (2 s resolution), which made the same
        # rows give different zip bytes (and a different SHA-256) when two calls straddled a tick
        info = zipfile.ZipInfo(f"ipe_cia_aberta_{year}.csv", date_time=(2026, 10, 20, 12, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, csv_bytes(rows))
    return RawFile(f"ipe_cia_aberta_{year}.zip", buf.getvalue(),
                   f"https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{year}.zip",
                   retrieved or datetime(2026, 10, 20, 12, tzinfo=UTC))
