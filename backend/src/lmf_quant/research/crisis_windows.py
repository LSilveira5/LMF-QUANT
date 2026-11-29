"""Named crisis windows (B4.3, R1) - a VERSIONED list: a version is never edited in place; a correction or a new window is a
new version (a new constant and ``CATALOG`` entry), so a result always names the list it used.

Every start and end date comes from a cited, readable source (checked on 2026-11-27 by reading the page named in
``sources``); a window is the inclusive calendar interval [start, end]. Windows are defined by documented events or by
official business-cycle datings - never by peaks / troughs picked from price data.
"""

from __future__ import annotations

from datetime import date

VERSION = "crisis_windows_v1"

_NBER = {"title": "US Business Cycle Expansions and Contractions", "publisher": "National Bureau of Economic Research (NBER)",
         "url": "https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions", "date": None}

CRISIS_WINDOWS_V1: tuple[dict, ...] = (
    {"key": "gfc_2008", "region": "global", "start": "2008-09-15", "end": "2009-06-30",
     "label": "Crise financeira global (quebra do Lehman → fim da recessão NBER)",
     "definition": "Início: pedido de falência do Lehman Brothers em 15/09/2008. Fim: último dia de junho de 2009, mês do vale "
                   "do ciclo americano segundo o NBER (pico dez/2007, vale jun/2009).",
     "sources": ({"title": "Lehman Brothers Collapse: Bankruptcy", "publisher": "Harvard Business School, Baker Library",
                  "url": "https://www.library.hbs.edu/hc/lehman/Exhibition/Bankruptcy", "date": None}, _NBER)},
    {"key": "taper_2013", "region": "global", "start": "2013-05-22", "end": "2013-09-18",
     "label": "Taper tantrum (2013)",
     "definition": "Início: depoimento de Ben Bernanke ao Joint Economic Committee em 22/05/2013. Fim: reunião do FOMC de "
                   "18/09/2013, que manteve o ritmo das compras de ativos.",
     "sources": ({"title": "Testimony: The Economic Outlook (Chairman Ben S. Bernanke, Joint Economic Committee)",
                  "publisher": "Board of Governors of the Federal Reserve System",
                  "url": "https://www.federalreserve.gov/newsevents/testimony/bernanke20130522a.htm", "date": "2013-05-22"},
                 {"title": "Federal Reserve issues FOMC statement", "publisher": "Board of Governors of the Federal Reserve System",
                  "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20130918a.htm", "date": "2013-09-18"})},
    {"key": "br_recession_2014_2016", "region": "BR", "start": "2014-04-01", "end": "2016-12-31",
     "label": "Recessão brasileira 2014–2016 (CODACE)",
     "definition": "Datação do Comitê de Datação de Ciclos Econômicos (CODACE/FGV IBRE): recessão do 2º trimestre de 2014 ao "
                   "4º trimestre de 2016; a janela vai do primeiro dia do 2º tri/2014 ao último dia do 4º tri/2016.",
     "sources": ({"title": "Chegou ao fim a quarta pior recessão brasileira dos últimos 150 anos", "publisher": "Blog do IBRE (FGV)",
                  "url": "https://blogdoibre.fgv.br/posts/chegou-ao-fim-quarta-pior-recessao-brasileira-dos-ultimos-150-anos",
                  "date": "2017-10-31"},)},
    {"key": "joesley_2017", "region": "BR", "start": "2017-05-18", "end": "2017-05-18",
     "label": "Joesley Day (circuit breaker na B3)",
     "definition": "O pregão de 18/05/2017, dia seguinte à divulgação da gravação de Joesley Batista, em que a Bovespa acionou o "
                   "circuit breaker (operações suspensas por meia hora). Janela de um pregão.",
     "sources": ({"title": "Denúncias afetam mercado e provocam suspensão do pregão da Bovespa", "publisher": "Agência Brasil (EBC)",
                  "url": "https://agenciabrasil.ebc.com.br/economia/noticia/2017-05/denuncias-afetam-mercado-e-provocam-suspensao-do-pregao-da-bovespa",
                  "date": "2017-05-18"},)},
    {"key": "covid_2020", "region": "global", "start": "2020-02-01", "end": "2020-04-30",
     "label": "Covid-19 (pico fev/2020 → vale abr/2020, NBER)",
     "definition": "Do primeiro dia do mês do pico (fevereiro de 2020) ao último dia do mês do vale (abril de 2020) do ciclo "
                   "americano segundo o NBER.",
     "sources": (_NBER,)},
    {"key": "fed_hikes_2022", "region": "global", "start": "2022-03-16", "end": "2023-07-26",
     "label": "Ciclo de alta de juros do Fed (2022–2023)",
     "definition": "Da primeira alta do ciclo (FOMC de 16/03/2022, para 1/4–1/2%) à última (FOMC de 26/07/2023, para "
                   "5-1/4–5-1/2%).",
     "sources": ({"title": "Federal Reserve issues FOMC statement", "publisher": "Board of Governors of the Federal Reserve System",
                  "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20220316a.htm", "date": "2022-03-16"},
                 {"title": "Federal Reserve issues FOMC statement", "publisher": "Board of Governors of the Federal Reserve System",
                  "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20230726a.htm", "date": "2023-07-26"})},
)

CATALOG: dict[str, tuple[dict, ...]] = {VERSION: CRISIS_WINDOWS_V1}

NOTE = ("Janelas fixas, com fonte citada para o início e o fim; a lista é versionada (uma correção é uma nova versão, nunca "
        "uma edição). O resultado em cada janela vem só da curva de patrimônio gravada do backtest.")


def windows(version: str = VERSION) -> list[dict]:
    """The windows of ``version`` as JSON-ready dicts (sources as lists)."""
    return [{**w, "sources": [dict(s) for s in w["sources"]]} for w in CATALOG[version]]


def catalog(version: str = VERSION) -> dict:
    return {"version": version, "windows": windows(version), "note": NOTE}


def _check(ws: tuple[dict, ...]) -> None:
    for w in ws:
        if date.fromisoformat(w["start"]) > date.fromisoformat(w["end"]) or not w["sources"]:
            raise ValueError(f"crisis window {w['key']}: start after end or no source")


_check(CRISIS_WINDOWS_V1)
