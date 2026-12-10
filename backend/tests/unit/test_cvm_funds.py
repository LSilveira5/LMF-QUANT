# ruff: noqa: E501
"""CVM fund daily reports (``cvm_funds``): symbol, the three file layouts, subclasses, cache schedule, bars.
Offline: every download goes through an ``httpx.MockTransport`` serving synthetic zips."""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta

import httpx
import numpy as np
import pytest

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.cvm_funds import (
    AGE_RECENT,
    AGE_WEEKLY,
    CVMFundsProvider,
    format_cnpj,
    max_age,
    months_between,
    normalize_symbol,
    scan_csv,
)

A, B, C = "11111111000111", "22222222000122", "33333333000133"      # plain fund, class with subclasses, subclass-only
TODAY = date(2026, 12, 10)

H_OLD = "CNPJ_FUNDO;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST"
H_MID = "TP_FUNDO;CNPJ_FUNDO;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST"
H_NEW = ("TP_FUNDO_CLASSE;CNPJ_FUNDO_CLASSE;ID_SUBCLASSE;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;"
         "NR_COTST")


def _zip(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in members.items():
            z.writestr(name, text.encode("latin-1"))
    return buf.getvalue()


def _old(cnpj, d, q):
    return f"{format_cnpj(cnpj)};{d};1000.00;{q};990.00;1.00;2.00;7"


def _mid(cnpj, d, q):
    return f"FI;{format_cnpj(cnpj)};{d};1000.00;{q};990.00;1.00;2.00;7"


def _new(cnpj, sub, d, q):
    return f"CLASSES - FIF;{format_cnpj(cnpj)};{sub};{d};1000.00;{q};990.00;1.00;2.00;7"


REGISTRY = _zip({
    "registro_fundo.csv": "\n".join([
        "ID_Registro_Fundo;CNPJ_Fundo;Codigo_CVM;Data_Registro;Data_Constituicao;Tipo_Fundo;Denominacao_Social;"
        "Data_Cancelamento;Situacao;Data_Inicio_Situacao;Data_Adaptacao_RCVM175;Administrador;Gestor",
        f"1;{A};10;2020-11-10;2020-11-10;FIF;FUNDO ALFA  AÇÕES;;Em Funcionamento Normal;2019-01-02;2025-01-02;ADM;GESTORA X",
        f"2;{B};20;2018-01-02;2018-01-02;FIF;FUNDO BETA;;Em Funcionamento Normal;2018-01-02;2025-01-02;ADM;GESTORA Y",
        "3;44444444000144;30;2001-01-02;2001-01-02;FI;FUNDO ANTIGO ALFA;2010-01-04;Cancelado;2010-01-04;;ADM;",
    ]),
    "registro_classe.csv": "\n".join([
        "ID_Registro_Fundo;ID_Registro_Classe;CNPJ_Classe;Codigo_CVM;Data_Registro;Data_Constituicao;Data_Inicio;"
        "Tipo_Classe;Denominacao_Social;Situacao;Data_Inicio_Situacao;Classificacao;Indicador_Desempenho;"
        "Classificacao_Anbima;Forma_Condominio;Publico_Alvo",
        f"1;100;{A};11;2025-01-02;2025-01-02;2025-01-02;Classes de Cotas de Fundos FIF;CLASSE ALFA\xa0 AÇÕES;"
        "Em Funcionamento Normal;2025-01-02;Ações;IBOVESPA;Ações Livre;Aberto;Público Geral",
        f"2;200;{B};21;2025-01-02;2025-01-02;2020-12-01;Classes de Cotas de Fundos FIF;CLASSE BETA RENDA FIXA;"
        "Em Funcionamento Normal;2025-01-02;Renda Fixa;CDI;;Aberto;Público Geral",
        f"2;300;{C};31;2026-01-02;2026-01-02;2026-11-02;Classes de Cotas de Fundos FIF;CLASSE GAMA;"
        "Em Funcionamento Normal;2026-01-02;Multimercado;;;Aberto;Público Geral",
    ]),
    "registro_subclasse.csv": "\n".join([
        "ID_Registro_Classe;ID_Subclasse;Codigo_CVM;Data_Constituicao;Data_Inicio;Denominacao_Social;Situacao;"
        "Data_Inicio_Situacao;Forma_Condominio;Exclusivo;Publico_Alvo",
        "200;SUBB1;501;2026-11-16;2026-11-16;SUBCLASSE I BETA;Em Funcionamento Normal;2026-11-16;Aberto;N;Público Geral",
        "300;SUBC1;502;2026-11-02;2026-11-02;SUBCLASSE I GAMA;Em Funcionamento Normal;2026-11-02;Aberto;N;Público Geral",
        "300;SUBC2;503;2026-11-02;2026-11-02;SUBCLASSE II GAMA;Em Funcionamento Normal;2026-11-02;Aberto;N;Público Geral",
    ]),
})

FILES = {
    "HIST/inf_diario_fi_2020.zip": _zip({
        "inf_diario_fi_202011.csv": "\n".join([H_OLD, _old("99999999000199", "2020-11-30", "1.0")]),
        "inf_diario_fi_202012.csv": "\n".join([H_OLD, _old(A, "2020-12-30", "10.000000000000"),
                                               _old(A, "2020-12-31", "10.100000000000"),
                                               _old(B, "2020-12-31", "50.0")])}),
    "inf_diario_fi_202101.zip": _zip({"inf_diario_fi_202101.csv": "\n".join([
        H_MID, _mid(A, "2021-01-04", "10.200000000000"), _mid(A, "2021-01-05", "0.000000000000"),
        _mid(A, "2021-01-06", "10.300000000000"), _mid(B, "2021-01-04", "51.0")])}),
    "inf_diario_fi_202611.zip": _zip({"inf_diario_fi_202611.csv": "\n".join([
        H_NEW, _new(A, "", "2026-11-03", "20.000000000000"), _new(B, "", "2026-11-03", "60.0"),
        _new(B, "SUBB1", "2026-11-19", "61.0"), _new(B, "", "2026-11-19", "61.5"),
        _new(C, "SUBC1", "2026-11-03", "1.0"), _new(C, "SUBC2", "2026-11-03", "2.0"),
        # the CNPJ of A inside another fund's row (wrong column) must never match
        f"CLASSES - FIF;98.765.432/0001-10;{format_cnpj(A)};2026-11-04;1.00;999.0;1.00;0.00;0.00;1"])}),
}


class World:
    def __init__(self, tmp_path, files=None):
        self.files = dict(FILES if files is None else files)
        self.files["registro_fundo_classe.zip"] = REGISTRY
        self.calls: list[str] = []
        self.now = 0.0
        self.slept: list[float] = []
        self.provider = CVMFundsProvider(cache_dir=tmp_path, transport=httpx.MockTransport(self._handle),
                                         clock=lambda: self.now, sleep=self._sleep, today=lambda: TODAY)

    def _sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def _handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["user-agent"]
        url = str(request.url)
        self.calls.append(url)
        for name, body in self.files.items():
            if url.endswith("/" + name):
                return httpx.Response(200, content=body)
        return httpx.Response(404)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# --- symbol -------------------------------------------------------------------------------------

def test_symbol_normalization_accepts_both_spellings_and_refuses_anything_else():
    assert normalize_symbol("11.111.111/0001-11") == (A, None)
    assert normalize_symbol(A) == (A, None)
    assert normalize_symbol(f"{B}-subb1") == (B, "SUBB1")
    assert normalize_symbol(f"{format_cnpj(B)}-SUBB1") == (B, "SUBB1")
    for bad in ("PETR4", "123", A[:-1], "", f"{A}-", f"{A}-A B"):
        with pytest.raises(DataUnavailableError, match="not a CVM fund symbol"):
            normalize_symbol(bad)


# --- layouts ------------------------------------------------------------------------------------

@pytest.mark.parametrize("header, line, layout", [
    (H_OLD, _old(A, "2005-01-03", "1.5"), "CNPJ_FUNDO"),
    (H_MID, _mid(A, "2021-01-04", "1.5"), "CNPJ_FUNDO"),
    (H_NEW, _new(A, "", "2026-11-03", "1.5"), "CNPJ_FUNDO_CLASSE+ID_SUBCLASSE"),
])
def test_the_three_layouts_are_read_by_header_name(header, line, layout):
    rows, report = scan_csv((header + "\n" + line + "\n").encode("latin-1"), A)
    assert report == {"layout": layout, "rows": 1}
    sub, day, quota, net_assets, total, inflow, outflow, holders = rows[0]
    assert (sub, quota, net_assets, total, inflow, outflow, holders) == ("", "1.5", "990.00", "1000.00", "1.00", "2.00", "7")


def test_unknown_layout_stops_instead_of_guessing_columns():
    with pytest.raises(ProviderError, match="unknown layout"):
        scan_csv(b"A;B;C\n1;2;3\n", A)


def test_cnpj_in_another_column_or_as_a_prefix_never_matches():
    text = "\n".join([H_NEW, f"X;98.765.432/0001-10;{format_cnpj(A)};2026-11-04;1;9;1;0;0;1",
                      _new(A, "", "2026-11-05", "2.0")])
    rows, _ = scan_csv(text.encode("latin-1"), A)
    assert [(r[1], r[2]) for r in rows] == [("2026-11-05", "2.0")]


def test_last_line_without_newline_and_crlf_are_read():
    text = H_MID + "\r\n" + _mid(A, "2021-01-04", "1.5") + "\r\n" + _mid(A, "2021-01-05", "1.6")
    rows, _ = scan_csv(text.encode("latin-1"), A)
    assert [r[1] for r in rows] == ["2021-01-04", "2021-01-05"] and rows[-1][-1] == "7"


# --- cache schedule -----------------------------------------------------------------------------

def test_cache_age_follows_the_cvm_regeneration_schedule():
    assert max_age(2026, 12, TODAY) == AGE_RECENT and max_age(2026, 11, TODAY) == AGE_RECENT       # M, M-1: daily
    assert max_age(2026, 10, TODAY) == AGE_WEEKLY and max_age(2026, 1, TODAY) == AGE_WEEKLY       # M-2..M-11: weekly
    assert max_age(2025, 12, TODAY) is None and max_age(2021, 1, TODAY) is None                   # final
    assert months_between(date(2020, 11, 5), date(2021, 2, 1)) == [(2020, 11), (2020, 12), (2021, 1), (2021, 2)]


def test_final_files_are_downloaded_once_and_requests_are_spaced(world):
    p = world.provider
    first = p.rows(A, date(2020, 12, 1), date(2021, 1, 31))[0]
    n = len(world.calls)
    assert n == 2 and world.calls[0].endswith("HIST/inf_diario_fi_2020.zip")
    assert world.slept == [p.min_interval] and p.min_interval >= 4
    assert p.rows(A, date(2020, 12, 1), date(2021, 1, 31))[0] == first
    assert len(world.calls) == n                                                  # held copies, no new request


def test_refresh_failure_keeps_the_held_copy_and_no_copy_is_an_error(world, tmp_path):
    import os

    p = world.provider
    rows = p.rows(A, date(2026, 11, 1), date(2026, 11, 30))[0]
    held = tmp_path / "cvm_funds" / "inf_diario_fi_202611.zip"
    old = held.stat().st_mtime - 3 * 86400
    os.utime(held, (old, old))                                                    # older than the daily schedule
    del world.files["inf_diario_fi_202611.zip"]
    world.files["inf_diario_fi_202611.zip"] = b"<html>maintenance</html>"         # not a zip
    assert p.rows(A, date(2026, 11, 1), date(2026, 11, 30))[0] == rows
    fresh = World(tmp_path / "other", files={"inf_diario_fi_202611.zip": b"<html>maintenance</html>"})
    with pytest.raises(ProviderError, match="not a zip archive"):
        fresh.provider.rows(A, date(2026, 11, 1), date(2026, 11, 30))


# --- rows, subclasses ---------------------------------------------------------------------------

def test_rows_span_the_layouts_skip_non_positive_quotas_and_report_missing_months(world):
    rows, report = world.provider.rows(A, date(2020, 12, 1), date(2021, 2, 28))
    assert [(r[0], r[1]) for r in rows] == [(date(2020, 12, 30), 10.0), (date(2020, 12, 31), 10.1),
                                            (date(2021, 1, 4), 10.2), (date(2021, 1, 6), 10.3)]
    assert rows[0][2:] == (990.0, 1000.0, 1.0, 2.0, 7.0)
    assert report["skipped_non_positive_quota"] == 1 and report["months_missing"] == ["2021-02"]


def test_class_and_subclass_series_never_mix(world):
    p = world.provider
    cls, report = p.rows(B, date(2026, 11, 1), date(2026, 11, 30))
    assert [(r[0], r[1]) for r in cls] == [(date(2026, 11, 3), 60.0), (date(2026, 11, 19), 61.5)]
    assert report["other_subclasses"] == ["SUBB1"]
    sub, report = p.rows(f"{B}-SUBB1", date(2026, 11, 1), date(2026, 11, 30))
    assert [(r[0], r[1]) for r in sub] == [(date(2026, 11, 19), 61.0)]
    assert report["other_subclasses"] == ["(class)"]


def test_class_that_reports_only_by_subclass_is_ambiguous_without_one(world):
    with pytest.raises(DataUnavailableError, match="only by subclass") as ei:
        world.provider.rows(C, date(2026, 11, 1), date(2026, 11, 30))
    assert "SUBC1" in str(ei.value) and "SUBC2" in str(ei.value) and f"{C}-SUBC1" in ei.value.suggestion
    rows, _ = world.provider.rows(f"{C}-SUBC2", date(2026, 11, 1), date(2026, 11, 30))
    assert [r[1] for r in rows] == [2.0]


# --- bars, registry -----------------------------------------------------------------------------

def test_bars_are_the_quota_with_no_volume_and_no_events(world):
    p = world.provider
    bars = p.fetch_bars(A, Frequency.D1, date(2000, 1, 1), date(2021, 1, 31))
    assert [ts.date() for ts in bars.index] == [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 6)]
    assert str(bars.index.tz) == "UTC"
    for col in ("open", "high", "low", "close"):
        assert bars[col].tolist() == [10.0, 10.1, 10.2, 10.3]
    assert bars["volume"].isna().all() and bars["adj_close"].isna().all()
    assert (bars["dividends"] == 0).all() and (bars["split_ratio"] == 1).all()
    # the request starts at the fund's registered start (2020-11-10 minus a month), never in 2000: no HIST 2000..2019
    assert not any("inf_diario_fi_2019" in u or "inf_diario_fi_2000" in u for u in world.calls)
    assert p.last_report["skipped_non_positive_quota"] == 1


def test_bars_refuse_other_frequencies_and_unknown_funds_are_empty(world):
    with pytest.raises(ProviderError, match="one quota per day"):
        world.provider.fetch_bars(A, Frequency.H1, date(2021, 1, 1), date(2021, 1, 31))
    assert world.provider.fetch_bars("55555555000155", Frequency.D1, date(2021, 1, 1), date(2021, 1, 31)).empty
    assert world.provider.fetch_asset_info("55555555000155") is None


def test_asset_info_comes_from_the_registry(world):
    info = world.provider.fetch_asset_info(format_cnpj(A))
    assert (info.provider_symbol, info.name, info.currency, info.exchange) == (A, "CLASSE ALFA AÇÕES", "BRL", "CVM_FUNDOS")
    # the class was registered in 2025 (RCVM 175 adaptation) but keeps the CNPJ and the history of the 2020 fund
    assert info.asset_class == AssetClass.FUND and info.first_trade_date == date(2020, 11, 10)
    assert info.timezone == "America/Sao_Paulo" and "CVM registry" in info.classification_source
    sub = world.provider.fetch_asset_info(f"{B}-subb1")
    assert (sub.provider_symbol, sub.name, sub.first_trade_date) == (f"{B}-SUBB1", "SUBCLASSE I BETA", date(2026, 11, 16))
    assert world.provider.fetch_asset_info(f"{A}-SUBB1") is None          # a subclass of ANOTHER class
    old = world.provider.fetch_asset_info("44444444000144")              # cancelled fund without a class: still known
    assert old.name == "FUNDO ANTIGO ALFA"


def test_search_matches_every_word_running_funds_first_and_cnpj_prefix(world):
    hits = world.provider.search("alfa")
    assert [h["name"] for h in hits] == ["CLASSE ALFA AÇÕES", "FUNDO ANTIGO ALFA"]        # running first
    assert hits[0]["provider_symbol"] == A and hits[0]["cnpj"] == format_cnpj(A) and hits[0]["anbima"] == "Ações Livre"
    assert [h["name"] for h in world.provider.search("beta renda")] == ["CLASSE BETA RENDA FIXA"]
    assert [h["provider_symbol"] for h in world.provider.search("22.222.222")] == [B]
    assert world.provider.search("zzz") == [] and world.provider.search("   ") == []
    # accents and case never matter: the registry writes AÇÕES, people type acoes
    assert [h["provider_symbol"] for h in world.provider.search("ACOES alfa")] == [A]


def test_registry_is_parsed_once_per_file(world):
    world.provider.search("alfa")
    world.provider.search("beta")
    world.provider.fetch_asset_info(A)
    assert sum(u.endswith("registro_fundo_classe.zip") for u in world.calls) == 1


def test_no_value_is_invented_between_reported_days(world):
    bars = world.provider.fetch_bars(A, Frequency.D1, date(2021, 1, 1), date(2021, 1, 31))
    assert date(2021, 1, 5) not in [ts.date() for ts in bars.index]      # quota 0 that day: skipped, never filled
    assert np.isfinite(bars["close"]).all() and len(bars) == 2
    assert bars.index[1] - bars.index[0] == timedelta(days=2)
