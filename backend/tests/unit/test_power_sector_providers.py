"""ONS and ANEEL series providers, offline: every answer is built here in the layout read on 2026-12-28."""

import json
from datetime import UTC, date, datetime, timedelta

import httpx
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.availability import publication_of
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers import aneel, ons

EAR = ("id_subsistema;nom_subsistema;ear_data;ear_max_subsistema;ear_verif_subsistema_mwmes;"
       "ear_verif_subsistema_percentual\n")


def ear_file(year, n="60.5"):
    return (EAR + f"N ;NORTE;{year}-01-01;100;60;{n}\nSE;SUDESTE;{year}-01-01;100;42;42.0\n"
            f"N ;NORTE;{year}-01-02;100;;\nN ;NORTE;{year}-01-03;100;61;61.5\n").encode()


def ons_provider(tmp_path, handler, today=date(2026, 12, 28)):
    return ons.ONSProvider(cache_dir=tmp_path, rate_limit_per_minute=0, transport=httpx.MockTransport(handler),
                           today=lambda: today)


def test_ons_reads_one_subsystem_drops_empty_days_and_shares_the_file(tmp_path):
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return httpx.Response(200, content=ear_file(req.url.path[-8:-4]))

    p = ons_provider(tmp_path, handler)
    df = p.fetch_series("EAR_PCT:N", date(2025, 1, 2), date(2026, 1, 3))
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2025-01-03", "2026-01-01", "2026-01-03"]
    assert df["value"].tolist() == [61.5, 60.5, 61.5]
    assert p.fetch_series("EAR_PCT:SE", date(2025, 1, 1), date(2026, 12, 31))["value"].tolist() == [42.0, 42.0]
    assert len(calls) == 2                                   # one file per year for every subsystem


def test_ons_refuses_unknown_layout_conflicts_and_errors(tmp_path):
    m = ons.MEASURES["EAR_PCT"]
    with pytest.raises(ProviderError, match="unknown layout"):
        ons.parse(b"id_subsistema;ear_data;other\nN;2026-01-01;1\n", m, "N")
    with pytest.raises(ProviderError, match="two different values"):
        ons.parse(ear_file(2026) + b"N;NORTE;2026-01-01;1;1;99\n", m, "N")
    p = ons_provider(tmp_path, lambda r: httpx.Response(404))
    with pytest.raises(ProviderError, match="404"):
        p.fetch_series("EAR_PCT:N", date(2026, 1, 1), date(2026, 12, 1))
    with pytest.raises(DataUnavailableError):
        p.fetch_series("EAR_PCT:XX", date(2026, 1, 1), date(2026, 12, 1))
    january = ons_provider(tmp_path, lambda r: httpx.Response(404), today=date(2026, 1, 2))
    assert january.fetch_series("EAR_PCT:N", date(2026, 1, 1), date(2026, 1, 1)).empty


def tariff(start, title, tusd="100,00", te="50,50", cnpj="06981180000116"):
    return {"NumCNPJDistribuidora": cnpj, "DatInicioVigencia": start, "DscREH": title, "VlrTUSD": tusd, "VlrTE": te}


def test_tariff_is_dated_when_known_never_before_its_resolution():
    values, undated = aneel.tariff_values([
        tariff("2010-07-04", "RESOLUÇÃO HOMOLOGATÓRIA Nº 1, DE 29 DE JUNHO DE 2010"),
        tariff("2011-07-04", "RESOLUÇÃO HOMOLOGATÓRIA Nº 1.317, DE 2 DE JULHO DE 2012", "110,00"),
        tariff("2012-07-04", "RESOLUÇÃO HOMOLOGATÓRIA Nº 2, DE 3 DE JULHO DE 2012", "1.120,00", ",00"),
        tariff("2013-07-04", None),
    ])
    assert values == {date(2010, 7, 4): 150.5, date(2012, 7, 2): 160.5, date(2012, 7, 4): 1120.0}
    assert undated == 1


def test_late_old_tariff_does_not_replace_the_current_one_and_rectification_does():
    values, _ = aneel.tariff_values([
        tariff("2013-04-15", "DE 1 DE ABRIL DE 2013", "200,00", "0"),
        tariff("2012-04-15", "DE 17 DE DEZEMBRO DE 2013", "1,00", "0"),
        tariff("2021-11-30", "DE 23 DE NOVEMBRO DE 2021", "432,18", "108,61"),
        tariff("2021-11-30", "DE 13 DE DEZEMBRO DE 2021", "362,45", "142,80"),
    ])
    assert values == {date(2013, 4, 15): 200.0, date(2021, 11, 30): 540.79, date(2021, 12, 13): 505.25}
    with pytest.raises(ProviderError, match="two different tariffs"):
        aneel.tariff_values([tariff("2020-01-01", "DE 1 DE JANEIRO DE 2020", t) for t in ("1,00", "2,00")])


def test_aneel_pages_filters_by_cnpj_and_flags(monkeypatch, tmp_path):
    monkeypatch.setattr(aneel, "PAGE", 1)
    seen = []
    flags = [{"DatCompetencia": "2026-01-01", "VlrAdicionalBandeira": ",00"},
             {"DatCompetencia": "2026-02-01", "VlrAdicionalBandeira": "18,85"}]

    def handler(req):
        q = dict(req.url.params)
        seen.append(q)
        rows = flags if q["resource_id"] == aneel.FLAG_RESOURCE else [
            tariff("2026-05-28", "DE 26 DE MAIO DE 2026"),
            tariff("2026-06-19", "DE 16 DE JUNHO DE 2026", "1,00", cnpj="02016440000162")]
        off = int(q["offset"])
        return httpx.Response(200, json={"success": True, "result": {"total": len(rows), "records": rows[off:off + 1]}})

    p = aneel.ANEELProvider(rate_limit_per_minute=0, cache_dir=tmp_path, transport=httpx.MockTransport(handler))
    df = p.fetch_series("BANDEIRA", date(2026, 1, 1), date(2026, 12, 31))
    assert df["value"].tolist() == [0.0, 18.85] and df.index[1] == pd.Timestamp("2026-02-01")
    assert p.fetch_series("B1:06981180000116", date(2026, 1, 1), date(2026, 12, 31))["value"].tolist() == [150.5]
    assert json.loads(seen[-1]["filters"]) == aneel.B1_FILTER
    asked = len(seen)                # another distributor: same download, no new request
    assert p.fetch_series("B1:02016440000162", date(2026, 1, 1), date(2026, 12, 31))["value"].tolist() == [51.5]
    assert len(seen) == asked
    with pytest.raises(DataUnavailableError):
        p.fetch_series("B1:x", date(2026, 1, 1), date(2026, 12, 31))
    bad = aneel.ANEELProvider(rate_limit_per_minute=0, transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(ProviderError, match="403"):
        bad.fetch_series("BANDEIRA", date(2026, 1, 1), date(2026, 12, 31))


def test_catalogs_have_unique_codes_a_documented_lag_and_a_licence():
    catalog = ons.CATALOG + aneel.CATALOG
    assert len({s.code for s in catalog}) == len(catalog) == 16 + 1 + len(aneel.DISTRIBUTORS)
    assert len({c for _, c, _ in aneel.DISTRIBUTORS}) == len(aneel.DISTRIBUTORS)
    assert all(s.category == "energy" for s in catalog)
    assert all(publication_of(s).lag_days >= 1 and not publication_of(s).assumed for s in catalog)
    assert license_info("ons")["status"] == license_info("aneel")["status"] == "permitted"


def test_aneel_tariffs_survive_a_server_that_does_not_answer(tmp_path):
    clock, up, calls = [datetime(2026, 12, 28, 12, tzinfo=UTC)], [True], []

    def handler(req):
        calls.append(req)
        if not up[0]:
            raise httpx.ConnectError("EOF occurred in violation of protocol")
        rows = [tariff("2026-05-28", "DE 26 DE MAIO DE 2026")]
        return httpx.Response(200, json={"success": True, "result": {"total": 1, "records": rows}})

    def provider():
        return aneel.ANEELProvider(rate_limit_per_minute=0, cache_dir=tmp_path, now=lambda: clock[0],
                                   transport=httpx.MockTransport(handler))

    def ask(p):
        return p.fetch_series("B1:06981180000116", date(2026, 1, 1), date(2026, 12, 31))

    up[0] = False                    # nothing on disk: an error, and no new request right after it
    p = provider()
    for _ in range(3):
        with pytest.raises(ProviderError, match="EOF"):
            ask(p)
    assert len(calls) == 1
    up[0] = True
    assert "provider_note" not in ask(provider()).attrs
    up[0] = False
    clock[0] += timedelta(days=3)    # refused: the copy is used and the lineage says so
    df = ask(provider())
    assert df["value"].tolist() == [150.5] and "copy downloaded on 2026-12-28" in df.attrs["provider_note"]
    clock[0] += timedelta(days=5)    # older than the declared lag: never served as current
    with pytest.raises(ProviderError):
        ask(provider())
