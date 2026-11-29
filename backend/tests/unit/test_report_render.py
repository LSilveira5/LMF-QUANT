"""B4.4 U2 - the HTML report renderers, DB-free: hand-computed formatting and chart coordinates, determinism (same input -> same
bytes; the stamp lives after the marker, outside the hashed body), self-containment (no script / link / image / external
reference, only #anchors), escaping of EVERY user-controlled string (an injection payload in each place a user string can reach),
"não gravado" instead of invented values, and the layout of every study kind. Synthetic data only."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmf_quant.reporting import REPORT_VERSION, backtest_report, study_report, svg
from lmf_quant.reporting import htmlkit as h
from tests.report_audit import P, assert_safe, audit, frontend_refusals

pytestmark = pytest.mark.strategy_research

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "robustness"
def ts_frame(n: int = 400, bench: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    eq = 100_000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    df = pd.DataFrame({"equity": eq, "drawdown": eq / np.maximum.accumulate(eq) - 1.0, "cash": 0.0, "gross_exposure": 1.0,
                       "net_exposure": 1.0, "leverage": 1.0, "turnover": 0.0, "risk_free": 0.0}, index=idx)
    if bench:
        df["benchmark_equity"] = 100_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    return df


def metrics_block(**over) -> dict:
    m = {"final_equity": 123456.789, "total_return": 0.2345678, "cagr": 0.11, "sharpe": 0.9, "max_drawdown": -0.2, "number_of_trades": 12,
         "win_rate": 0.55, "total_commission": 321.5}
    return {"strategy": {"full": {**m, **over}, "in_sample": {**m, "sharpe": 1.1}},
            "benchmark": {"full": {"total_return": 0.1, "cagr": 0.05}}, "relative": {"full": {"beta": 0.8, "alpha": 0.01}}}


def robustness_payload() -> dict:
    return json.loads((FIXTURES / "robustness_full.json").read_text(encoding="utf-8"))


def bt_inp(**over) -> dict:
    inp = {"id": "0a1b2c3d-0000-4000-8000-0000000000aa", "name": "meu run", "config": {
        "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10}, "assets": ["AAA", "BBB"], "start_date": "2020-01-02",
        "end_date": "2021-06-30", "frequency": "1d", "initial_capital": 100000.0, "commission": 0.001, "slippage": 0.0005,
        "fixed_fee": 0.0, "currency": "BRL", "benchmark": "IDX", "execution": "next_open", "price_adjustment": "adjusted"},
        "config_hash": "c" * 64, "dataset_hash": "d" * 64, "engine_version": "0.17.0", "app_version": "0.1.0",
        "execution_model": "next_open", "data_snapshot": {"strategy": {"version": 1, "implementation_hash": "i" * 64},
                                                           "execution_rules": {"version": "rules_v11"}, "availability_rule": "instant_v1",
                                                           "execution_description": "Signals use data up to the close of bar T."},
        "warnings": [{"level": "warning", "code": "late_data_start", "message": "AAA starts late."}],
        "created_at": "2026-11-01T12:00:00+00:00", "random_seed": None, "metrics": metrics_block(), "ts": ts_frame(), "ppy": 252.0,
        "data_tier": {"tier": "A", "providers": ["csv"], "exploratory_providers": [], "exploratory_symbols": [], "reasons": [],
                      "unreviewed_providers": []},
        "source_licenses": [{"provider": "csv", "status": "permitted", "confidence": None, "checked": "2026-01-01", "terms": "own data"}],
        "robustness": robustness_payload(), "robustness_note": None}
    inp.update(over)
    return inp


# --- formatting and chart, by hand -----------------------------------------------------------------------------------------

def test_pt_br_formatting_by_hand():
    assert h.num(1234.5) == "1.234,50" and h.num(-0.5, 3) == "-0,500" and h.pct(0.12345) == "12,35%" and h.pct(-0.2, 0) == "-20%"
    assert h.integer(1234567) == "1.234.567" and h.months(3.26) == "3,3 meses"
    for bad in (None, float("nan"), float("inf")):
        assert h.num(bad) == h.pct(bad) == h.integer(bad) == h.NR
    assert h.fmt(1.5, "money", "BRL") == "1,50 BRL" and h.fmt(0.1, "pct") == "10,00%" and h.fmt(None, "pct") == h.NR
    assert h.fmt(0.12345, "probability") == "0,123" and h.day("2020-03-31T00:00:00+00:00") == "2020-03-31" and h.day(None) == h.NR


def test_chart_coordinates_by_hand():
    """Two points 1.0 -> 2.0: y range padded by 5% of the span -> [0.95, 2.05]; x from 58 to 746; y from 250 (bottom) to 12 (top):
    Y(1) = 250 - 238 * 0.05 / 1.1 = 239.18 ; Y(2) = 250 - 238 * 1.05 / 1.1 = 22.82."""
    idx = pd.bdate_range("2020-01-01", periods=2, tz="UTC")
    out = svg.line_chart("u", "t", "d", idx, [("a", np.array([1.0, 2.0]))], lambda v: f"{v:.2f}")
    assert 'd="M58.0,239.2L746.0,22.8"' in out and out.startswith('<svg class="chart"')
    assert ">2020-01-01</text>" in out and ">2020-01-02</text>" in out          # a short series is labelled by day
    assert out == svg.line_chart("u", "t", "d", idx, [("a", np.array([1.0, 2.0]))], lambda v: f"{v:.2f}")


def test_chart_stride_keeps_first_and_last_and_breaks_on_gaps():
    n = 1000
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    pts = svg.stride_index(n)
    assert len(pts) <= svg.MAX_POINTS and pts[0] == 0 and pts[-1] == n - 1 and list(pts) == sorted(set(pts))
    assert list(svg.stride_index(5)) == [0, 1, 2, 3, 4]
    v = np.linspace(1, 2, n)
    v[400:600] = np.nan
    out = svg.line_chart("g", "t", "d", idx, [("a", v)], str)
    d = re.search(r' d="([^"]+)"', out).group(1)
    assert d.count("M") == 2 and d.count("M") + d.count("L") <= svg.MAX_POINTS
    assert ">2015-01</text>" in out and ">2015-01-01</text>" not in out          # a long one by month
    assert "sem pontos finitos" in svg.line_chart("e", "t", "d", idx, [("a", np.full(n, np.nan))], str)


# --- determinism, self-containment, escaping -------------------------------------------------------------------------------

def test_backtest_report_is_deterministic_and_the_stamp_lives_after_the_marker():
    a, b = backtest_report.render(bt_inp()), backtest_report.render(bt_inp())
    assert a == b and h.body_sha256(a) == h.body_sha256(b) and a.endswith(h.MARKER) and a.count(h.MARKER) == 1
    plain, stamped = h.finish(a, None), h.finish(a, "2026-11-27T10:00:00Z")
    assert plain.startswith(a) and stamped.startswith(a) and "gerado-em" in stamped and "gerado-em" not in plain
    assert stamped[len(a):].startswith('<footer class="stamp"') and plain != stamped
    assert h.body_sha256(plain[:plain.index(h.MARKER) + len(h.MARKER)]) == h.body_sha256(a)
    assert "2026-11-27T10" not in a                                            # no clock inside the body
    assert re.search(r"Gerado em", a) is None


def test_the_report_depends_on_nothing_but_its_input():
    base = backtest_report.render(bt_inp())
    assert backtest_report.render(bt_inp(name="outro")) != base
    assert backtest_report.render(bt_inp(created_at="2026-11-02T12:00:00+00:00")) != base      # the stored time is printed as stored
    shuffled = bt_inp()
    shuffled["config"] = dict(reversed(list(shuffled["config"].items())))                         # dict insertion order is irrelevant
    assert backtest_report.render(shuffled) == base


def test_backtest_report_is_self_contained_and_has_every_section():
    doc = backtest_report.render(bt_inp())
    assert_safe(doc)
    for sid in ("identificacao", "configuracao", "resultados", "graficos", "avisos", "dados", "robustez", "metodologia", "determinismo"):
        assert f'<section id="{sid}">' in doc, sid
    assert doc.count("<svg ") == 2 and "@page" in doc and "@media print" in doc and "Salvar como PDF" in doc
    assert "c" * 64 in doc and "d" * 64 in doc and "rules_v11" in doc and REPORT_VERSION in doc
    assert "23,46%" in doc and "123.456,79 BRL" in doc                                          # stored metrics, pt-BR, by hand
    assert "Painel de critérios" in doc and "sem nota geral" in doc


def test_every_user_controlled_string_is_escaped():
    inp = bt_inp(name=P)
    inp["config"] = {**inp["config"], "parameters": {"fast": P}, "benchmark": P, "assets": [P, "BBB"], "extra": {P: P}}
    inp["data_snapshot"] = {**inp["data_snapshot"], "execution_description": P, "availability_rule": P,
                            "strategy": {"version": P, "implementation_hash": P}}
    inp["warnings"] = [{"level": P, "code": P, "message": P, "rows": [1], "context": {"a": P}}]
    inp["data_tier"] = {"tier": P, "providers": [P], "exploratory_providers": [P], "exploratory_symbols": [P],
                        "unreviewed_providers": [{"provider": P, "status": P}], "reasons": [{"code": P, "provider": P, "message": P}]}
    inp["source_licenses"] = [{"provider": P, "status": P, "confidence": P, "checked": P, "terms": P}]
    rob = robustness_payload()
    rob["criteria"][0].update(label=P, reason=P, threshold=P, source=P)
    rob["crisis_windows"]["items"][0].update(label=P, coverage_note=P, definition=P)
    inp["robustness"] = rob
    inp["engine_version"] = P
    doc = backtest_report.render(inp)
    assert_safe(doc)
    assert P not in doc and "<script>" not in doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
    text = " ".join(audit(doc).text)
    assert P in text                                       # the browser shows the payload as TEXT: it was escaped, not dropped
    assert "<script" not in doc.lower() and "<img" not in doc.lower()
    # the document title (inside <title>) and an SVG label are escaped too
    assert re.search(r"<title>Relatório de backtest - &lt;script&gt;", doc)


def test_missing_data_is_said_not_recorded_never_invented():
    inp = bt_inp(metrics={}, ts=None, data_tier=None, source_licenses=None, robustness=None, robustness_note="sem série",
                 warnings=[], data_snapshot={}, dataset_hash=None)
    doc = backtest_report.render(inp)
    assert_safe(doc)
    assert doc.count("<svg") == 0
    for needle in ("o backtest não tem métricas gravadas", "o backtest não tem série temporal gravada", "Nenhum aviso gravado",
                   "Camada de dados: não gravado", "não gravado: sem série", "por convenção da plataforma segue rules_v0"):
        assert needle in doc, needle
    empty_ts = backtest_report.render(bt_inp(ts=ts_frame(1)))
    assert "o backtest não tem série temporal gravada" in empty_ts


def test_warning_list_is_capped_and_says_so():
    ws = [{"level": "info", "code": f"c{i}", "message": f"m{i}"} for i in range(backtest_report.MAX_WARNINGS + 7)]
    doc = backtest_report.render(bt_inp(warnings=ws))
    assert "207 aviso(s) gravado(s)" in doc and "7 aviso(s) a mais não exibidos" in doc and "m199" in doc and "m200" not in doc


def test_benchmark_free_report_has_no_benchmark_series():
    doc = backtest_report.render(bt_inp(ts=ts_frame(bench=False), metrics={"strategy": {"full": {"sharpe": 1.0}}}))
    assert_safe(doc)
    assert "Benchmark: não gravado" in doc and doc.count("<path") == 2          # one path per chart, strategy only


# --- studies ---------------------------------------------------------------------------------------------------------------

def cell(i, params, **m):
    return {"index": i, "fold": None, "params": params, "valid": True, "error": None, "config_hash": f"{i:064x}",
            "dataset_hash": "d" * 64, "metrics": {"sharpe": 0.5 + i, "cagr": 0.1, "total_return": 0.2, "max_drawdown": -0.1, **m}}


def study(kind, result, cells=(), **over):
    return {"id": "1a1b2c3d-0000-4000-8000-0000000000bb", "kind": kind, "name": "estudo", "created_at": "2026-11-01T12:00:00+00:00",
            "engine_version": "0.17.0", "app_version": "0.1.0", "random_seed": 7, "duration_ms": 1234, "base_config": {
                "strategy": "SMA_CROSSOVER", "assets": ["AAA"]}, "study_params": {"metric": "sharpe"}, "result": result,
            "cells": list(cells), "source_licenses": [], "robustness": None, "robustness_note": None, **over}


def test_every_study_kind_renders_safely_and_deterministically():
    tier = {"tier": "A", "providers": ["csv"], "exploratory_providers": [], "exploratory_symbols": [], "reasons": [],
            "unreviewed_providers": []}
    dates = [d.date().isoformat() for d in pd.bdate_range("2021-01-04", periods=30)]
    cases = {
        "sensitivity": study("sensitivity", {"params": ["fast_period"], "values": {"fast_period": [5, 10]}, "metric": "sharpe",
                                             "diagnostics": {"cells": 2, "best": 1.0, "overfitting": {"dsr": 0.9, "pbo": 0.2}},
                                             "warnings": [{"level": "warning", "code": "x", "message": "m"}], "data_tier": tier},
                             [cell(0, {"fast_period": 5}), cell(1, {"fast_period": 10})]),
        "walk_forward": study("walk_forward", {"settings": {"grid": {"fast_period": [5]}, "metric": "sharpe", "train_months": 12,
                                                            "test_months": 6, "mode": "rolling"},
                                               "folds": [{"fold": 1, "train_start": "2020-01-02", "train_end": "2020-12-31",
                                                          "test_start": "2021-01-04", "test_end": "2021-06-30",
                                                          "chosen_params": {"fast_period": 5}, "in_sample": {"sharpe": 1.0},
                                                          "out_of_sample": {"sharpe": 0.4, "total_return": 0.05}}],
                                               "oos": {"sharpe": 0.4}, "oos_static": {"sharpe": 0.3}, "efficiency": {"folds": 1},
                                               "equity": {"dates": dates, "walk_forward": list(np.linspace(100, 110, 30)),
                                                          "static": list(np.linspace(100, 105, 30))}, "data_tier": tier},
                              [{**cell(0, {"fast_period": 5}), "fold": 1}],
                              robustness={"status": "ok", "reason": None, "oos": {"observations": 30, "psr": 0.9},
                                          "dsr": {"value": None, "reason": "N = 1", "n_trials": 1}, "definition": "def"}),
        "monte_carlo": study("monte_carlo", {"settings": {"seed": 7, "n_sims": 100}, "stats": {"final": {"p5": 1.0, "mean": 2.0}},
                                             "fan": [[1.0] * 50], "histograms": {"x": list(range(40))}}),
        "factor": study("factor", {"ic": {"mean": 0.02}, "quantiles": [1, 2, 3]}),
        "strategy_comparison": study("strategy_comparison", {"comparability": {"verdict": "comparable", "reasons": []},
                                                             "common_config": {"commission": 0.001}, "knowledge_as_of": "2026-11-01",
                                                             "cells": [{**cell(0, {}), "label": "a", "strategy": "BUY_AND_HOLD",
                                                                        "backtest_id": "b1"}], "data_tier": tier}),
        "allocator_comparison": study("allocator_comparison", {"comparability": {"verdict": "comparable"}, "cells": [
            {**cell(0, {}), "method": "equal_weight", "portfolio": {"method": "equal_weight", "rebalance": "M"}, "label": None,
             "strategy": "BUY_AND_HOLD", "backtest_id": "b"}]}),
        "delay_sensitivity": study("delay_sensitivity", {
            "delays": [1, 3, 5], "metric": "excess_return", "values": [0.08, 0.02, None],
            "break_even": {"metric": "excess_return", "label": "interpolado", "definition": "def", "status": "crossed", "delay": 3.5,
                           "between": [3, 5]},
            "cells": [{"index": i, "delay": d, "strategy": "SMA_CROSSOVER", "backtest_id": f"b{i}", "metrics": {"sharpe": 1.0 - i}}
                      for i, d in enumerate((1, 3, 5))]}),
        "cost_sensitivity": study("cost_sensitivity", {"metric": "sharpe", "commissions": [0.0, 0.01], "slippages": [0.0005],
                                                       "matrix": {"rows": "slippage", "columns": "commission", "values": [[1.0, None]]},
                                                       "break_even": {"label": "interpolado", "definition": "d",
                                                                      "along_commission": [{"slippage": 0.0005, "status": "crossed",
                                                                                            "value": 0.004}],
                                                                      "along_slippage": []},
                                                       "cells": [{"index": 0, "commission": 0.0, "slippage": 0.0005,
                                                                  "metrics": {"sharpe": 1.0}, "backtest_id": "b"}]}),
    }
    for kind, inp in cases.items():
        doc = study_report.render(inp)
        assert doc == study_report.render(copy.deepcopy(inp)) and doc.endswith(h.MARKER), kind
        assert_safe(doc)
        for sid in ("identificacao", "configuracao", "resultado", "avisos", "dados", "metodologia", "determinismo"):
            assert f'<section id="{sid}">' in doc, (kind, sid)
        assert study_report.KIND_LABELS[kind] in doc
        # injection into every user string of the study
        evil = copy.deepcopy(inp)
        evil["name"], evil["base_config"], evil["study_params"] = P, {P: P, "strategy": P}, {P: P}
        evil["result"] = json.loads(json.dumps(evil["result"]).replace('"a"', json.dumps(P)))
        evil["cells"] = [{**c, "params": {P: P}, "error": P} for c in evil["cells"]]
        evil_doc = study_report.render(evil)
        assert_safe(evil_doc)
        assert P not in evil_doc and "&lt;script&gt;" in evil_doc, kind
    assert "<th>Rótulo</th><td>interpolado</td>" in study_report.render(cases["cost_sensitivity"])      # the break-even is labelled
    dl = study_report.render(cases["delay_sensitivity"])
    assert "<th>Rótulo</th><td>interpolado</td>" in dl and "<th>Atraso de equilíbrio (interpolado)</th><td>3,50</td>" in dl
    assert "<th>Entre os atrasos</th><td>3 e 5</td>" in dl and '<td class="n">3</td><td class="n">0,020</td>' in dl and '<td class="n">5</td><td class="n">não gravado</td>' in dl
    assert "Atraso (barras)" in dl and "Sensibilidade ao atraso de execução" in dl and "cruza zero entre dois atrasos calculados" in dl
    assert "<svg" in study_report.render(cases["walk_forward"])
    alloc = study_report.render(cases["allocator_comparison"])
    assert "equal_weight: {&quot;method&quot;: &quot;equal_weight&quot;, &quot;rebalance&quot;: &quot;M&quot;}" in alloc    # the method, not the (empty) strategy params
    mc = study_report.render(cases["monte_carlo"])
    assert "stats.final.p5" in mc and "lista de 1 itens não exibida" in mc and "settings.seed" in mc      # path-labelled, long series named
    wf = study_report.render(cases["walk_forward"])
    assert "PSR e DSR da trilha fora da amostra" in wf and "N = 1" in wf


def test_growth_series_is_rebased_on_the_first_usable_bar_by_hand():
    g = backtest_report._growth(pd.Series([2.0, 3.0, 1.0]))
    assert list(g) == [1.0, 1.5, 0.5]
    g2 = backtest_report._growth(pd.Series([np.nan, 4.0, 5.0]))               # a series that starts late is rebased where it starts
    assert np.isnan(g2[0]) and list(g2[1:]) == [1.0, 1.25]
    assert np.isnan(backtest_report._growth(pd.Series([np.nan, -1.0, 0.0]))).all()


def test_dsr_block_names_delay_studies_only_when_the_trial_count_has_them():
    rob = robustness_payload()
    t = rob["sharpe"]["dsr"]["trials"]
    inp = bt_inp()
    inp["robustness"] = {**rob, "sharpe": {**rob["sharpe"], "dsr": {**rob["sharpe"]["dsr"], "trials": {**t, "delay_studies": 2}}}}
    assert "<th>N: estudos de atraso de execução</th><td>2</td>" in backtest_report.render(inp)
    t.pop("delay_studies", None)
    inp["robustness"]["sharpe"]["dsr"]["trials"] = t
    assert "N: estudos de atraso de execução" not in backtest_report.render(inp)


def test_backtest_report_states_the_execution_delay_when_set():
    base = backtest_report.render(bt_inp())
    assert "Atraso de execução (barras)" not in base and "T+1" in base
    inp = bt_inp()
    inp["config"] = {**inp["config"], "execution_delay": 3}
    inp["data_snapshot"] = {**inp["data_snapshot"], "execution_delay": {"bars": 3, "rule": "decision_bar_v1", "orders_superseded": 2,
                                                                       "orders_not_executed": 1}}
    doc = backtest_report.render(inp)
    assert "<th>Atraso de execução (barras)</th><td>3</td>" in doc and "3 barras depois (T+3)" in doc
    assert "decision_bar_v1" in doc and "orders_superseded" in doc
    assert "<th>Atraso de execução (barras)</th><td>3</td>" in doc.split('<section id="configuracao">')[1]      # also in the configuration
    inp["data_snapshot"] = {k: v for k, v in inp["data_snapshot"].items() if k != "execution_delay"}
    assert "Atraso gravado no run</th><td>não gravado" in backtest_report.render(inp)


def test_no_report_contains_what_the_frontend_refuses():
    """The frontend refuses documents with script / frames / forms / links / images / event handlers / http-equiv meta; every report
    kind (and a hostile one) must open. The same list is applied by ``assert_safe`` to every real report."""
    assert frontend_refusals('<p>ok</p><a href="#x">a</a>') == []
    assert sorted(frontend_refusals('<script></script><iframe src="x"></iframe><form action="y"><img src="z"></form>'
                                    '<meta http-equiv="refresh" content="0"><link rel="stylesheet" href="u"><a href="http://e" onclick="f()">')) == [
        "<form>", "<iframe>", "<img>", "<link>", "<meta http-equiv>", "<script>", "a[href='http://e']", "a[onclick]", "form[action]",
        "iframe[src]", "img[src]", "link[href='u']", "meta[http-equiv]"]
    docs = [h.finish(backtest_report.render(bt_inp()), None), h.finish(backtest_report.render(bt_inp(name=P, metrics={}, ts=None)), "2026-01-01T00:00:00Z")]
    for kind in ("sensitivity", "walk_forward", "monte_carlo", "factor", "strategy_comparison", "allocator_comparison",
                 "cost_sensitivity", "delay_sensitivity"):
        docs.append(h.finish(study_report.render(study(kind, {"comparability": {}, "cells": [], "warnings": [{"message": P}]},
                                                       name=P)), None))
    for d in docs:
        assert frontend_refusals(d) == []


def test_flatten_scalars_by_hand():
    out = dict(study_report.flatten_scalars({"b": 1, "a": {"x": [1, 2], "y": list(range(11)), "z": None}}))
    assert out == {"a.x": "[1, 2]", "a.y": "(lista de 11 itens não exibida)", "a.z": None, "b": 1}
    deep = {"a": {"b": {"c": {"d": {"e": 1}}}}}
    assert dict(study_report.flatten_scalars(deep)) == {"a.b.c.d": "(bloco com 1 campos não exibido)"}
