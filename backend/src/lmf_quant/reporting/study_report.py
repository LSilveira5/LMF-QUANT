"""The HTML report of ONE stored study (B4.4 U2): sensitivity, walk-forward, Monte Carlo, factor, strategy comparison, allocator
comparison, cost x slippage - pure: ``render(inp)`` -> the deterministic body.

Only what the study stored is shown: ``inp`` holds the ``research_runs`` row (base config, params, result) and its
``research_cells``. For a kind whose result has no dedicated layout (Monte Carlo, factor), EVERY recorded scalar of the result is
listed with its path (long series are named and not printed): nothing is added, nothing is interpreted. No score, no ranking."""

from __future__ import annotations

from typing import Any

import pandas as pd

from lmf_quant.reporting import REPORT_VERSION
from lmf_quant.reporting import htmlkit as h
from lmf_quant.reporting import svg
from lmf_quant.reporting.backtest_report import (
    _growth,
    _tier_and_licenses,
    _warnings,
    determinism_section,
)
from lmf_quant.reporting.htmlkit import NR, Safe, esc

KIND_LABELS = {
    "sensitivity": "Sensibilidade de parâmetros", "walk_forward": "Walk-forward", "monte_carlo": "Monte Carlo",
    "factor": "Estudo de fatores", "strategy_comparison": "Comparação de estratégias",
    "allocator_comparison": "Comparação de alocadores", "cost_sensitivity": "Sensibilidade a custo e slippage",
    "delay_sensitivity": "Sensibilidade ao atraso de execução"}
KIND_METHOD = {
    "sensitivity": "O mesmo backtest é executado sobre uma grade de parâmetros (1 ou 2 dimensões) para mostrar a ESTABILIDADE do "
                   "resultado, não para escolher o melhor parâmetro. Diagnósticos: dispersão da métrica na grade, razão de platô, "
                   "correlação de postos dentro / fora da amostra, DSR e PBO (CSCV) da melhor célula. Os limiares estão em "
                   "docs/BACKTEST_METHODOLOGY.md e docs/ROBUSTNESS.md.",
    "walk_forward": "Em cada dobra os parâmetros são otimizados na janela de treino e testados na janela seguinte, ainda não vista; "
                    "as janelas de teste são encadeadas. Cada janela de teste começa do caixa e paga os custos de entrada. "
                    "Eficiência walk-forward = Sharpe fora da amostra / Sharpe médio dentro da amostra dos parâmetros escolhidos.",
    "monte_carlo": "Reamostragem dos retornos (ou dos trades) de um backtest gravado, com a semente sempre registrada; mostra a "
                   "distribuição de resultados plausíveis sob a hipótese da reamostragem, não uma previsão.",
    "factor": "Coeficiente de informação (IC), retornos por quantil, fator long-short e Fama-MacBeth de um escore multifator sobre "
              "os candidatos, bruto de custos.",
    "strategy_comparison": "N estratégias sobre a MESMA configuração (janela, ativos, custos, moeda, base de preço, frequência, "
                           "execução, capital, benchmark, taxa livre de risco): cada célula é um backtest comum e persistido. "
                           "Valores lado a lado; nenhum ranking ou nota.",
    "allocator_comparison": "N métodos de alocação sobre a MESMA configuração: cada célula é um backtest comum e persistido. "
                            "Valores lado a lado; nenhum ranking ou nota.",
    "cost_sensitivity": "O mesmo backtest sobre uma grade de comissão x slippage (cada célula é um backtest comum). O ponto de "
                        "equilíbrio é obtido apenas por interpolação entre células calculadas e é rotulado como interpolado.",
    "delay_sensitivity": "O mesmo backtest com atraso de execução de 1 a N barras (cada célula é um backtest comum: a ordem decidida "
                         "no fechamento de t é executada em t + atraso; 1 = próxima barra). O atraso de equilíbrio é obtido apenas "
                         "por interpolação entre células calculadas e é rotulado como interpolado."}
CELL_METRICS = (("total_return", "Retorno total", "pct"), ("cagr", "CAGR", "pct"), ("annualized_volatility", "Volatilidade", "pct"),
                ("sharpe", "Sharpe", "ratio"), ("max_drawdown", "Drawdown máx.", "pct"), ("number_of_trades", "Trades", "int"),
                ("annual_turnover", "Giro anual", "ratio"))
MAX_ROWS = 400
MAX_SCALARS = 200


def flatten_scalars(v: Any, prefix: str = "", depth: int = 4) -> list[tuple[str, Any]]:
    """Every recorded scalar of a nested value as (dotted path, value), keys sorted. Lists of up to 10 scalars are one row (JSON);
    longer lists and dicts deeper than ``depth`` are one row naming their size (never printed)."""
    if isinstance(v, dict):
        if depth <= 0:
            return [(prefix, f"(bloco com {len(v)} campos não exibido)")]
        out: list[tuple[str, Any]] = []
        for k in sorted(v, key=str):
            out += flatten_scalars(v[k], f"{prefix}.{k}" if prefix else str(k), depth - 1)
        return out
    if isinstance(v, list):
        if all(x is None or isinstance(x, str | int | float | bool) for x in v) and len(v) <= 10:
            return [(prefix, h.json_compact(v, 200))]
        return [(prefix, f"(lista de {len(v)} itens não exibida)")]
    return [(prefix, v)]


def _scalar_rows(v: Any, skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    rows = [(p, h.value_text(x)) for p, x in flatten_scalars(v) if p.split(".")[0] not in skip and p]
    return rows[:MAX_SCALARS]


def _identification(inp: dict) -> Safe:
    rows = [("Relatório", f"{REPORT_VERSION} - estudo"), ("Estudo (id)", h.code(inp["id"])),
            ("Tipo", f"{KIND_LABELS.get(inp['kind'], inp['kind'])} ({inp['kind']})"), ("Nome", inp.get("name") or NR),
            ("Criado em (gravado)", inp.get("created_at") or NR), ("Versão do motor", inp.get("engine_version") or NR),
            ("Versão do aplicativo", inp.get("app_version") or NR),
            ("Semente aleatória", h.value_text(inp["random_seed"]) if inp.get("random_seed") is not None else "não usada / não gravada"),
            ("Duração gravada (ms)", h.integer(inp.get("duration_ms")))]
    hashes = sorted({c.get("dataset_hash") for c in inp.get("cells") or [] if c.get("dataset_hash")})
    hashes = hashes or sorted((inp.get("result") or {}).get("dataset_hashes") or [])
    rows.append(("dataset_hash das células", h.items([h.code(x) for x in hashes[:20]]) if hashes else NR))
    if len(hashes) > 20:
        rows.append(("", f"+ {len(hashes) - 20} outros"))
    cfgh = sorted({c.get("config_hash") for c in inp.get("cells") or [] if c.get("config_hash")})
    rows.append(("config_hash das células", f"{h.integer(len(cfgh))} distintos (cada um na tabela de células, quando houver)"))
    return h.section("identificacao", "Identificação e reprodução", h.kv(rows))


def _config(inp: dict) -> Safe:
    base = inp.get("base_config") or {}
    cfg_rows = [(k, h.value_text(base[k])) for k in sorted(base)]
    parts: list[Any] = [h.para("Configuração base do estudo, como gravada."), h.kv(cfg_rows) if cfg_rows else h.para(NR)]
    sp = inp.get("study_params") or {}
    if sp:
        parts += [Safe("<h3>Parâmetros do estudo</h3>"), h.kv([(k, h.value_text(sp[k])) for k in sorted(sp)])]
    return h.section("configuracao", "Configuração", *parts)


def _cells_table(cells: list[dict], with_fold: bool) -> Safe:
    head = ["#", *(["Dobra"] if with_fold else []), "Parâmetros", "Válida", *[lab for _, lab, _ in CELL_METRICS], "config_hash"]
    rows = []
    for c in cells[:MAX_ROWS]:
        m = c.get("metrics") or {}
        rows.append([c["index"], *([c.get("fold") if c.get("fold") is not None else "-"] if with_fold else []),
                     h.json_compact(c.get("params"), 120), "sim" if c.get("valid") else f"não: {c.get('error') or NR}",
                     *[h.fmt(m.get(k), u) for k, _, u in CELL_METRICS], h.code((c.get("config_hash") or "")[:16] or NR)])
    n0 = 3 + (1 if with_fold else 0)
    t = h.table(head, rows, caption=f"Células do estudo ({h.integer(len(cells))})", num_cols=range(n0, n0 + len(CELL_METRICS)))
    if len(cells) > MAX_ROWS:
        return Safe(t + h.para(f"{h.integer(len(cells) - MAX_ROWS)} célula(s) a mais não exibidas (limite de {MAX_ROWS}).", "note"))
    return t


def _sensitivity(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    parts: list[Any] = [h.kv([("Parâmetros da grade", ", ".join(map(str, r.get("params") or [])) or NR),
                              ("Valores", h.json_compact(r.get("values"))), ("Métrica de referência", r.get("metric") or NR)])]
    diag = r.get("diagnostics") or {}
    main = {k: v for k, v in diag.items() if k != "overfitting"}
    parts += [Safe("<h3>Diagnósticos</h3>"), h.kv(_scalar_rows(main)),
              Safe("<h3>Sobreajuste (DSR e PBO da melhor célula)</h3>"), h.kv(_scalar_rows(diag.get("overfitting") or {}))]
    parts.append(_cells_table(inp.get("cells") or [], False))
    return parts


def _wf_chart(eq: dict) -> list[Any]:
    dates, a, b = eq.get("dates") or [], eq.get("walk_forward") or [], eq.get("static") or []
    if len(dates) < 2 or len(a) != len(dates):
        return [h.para(f"Curva fora da amostra: {NR}.")]
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    series = [("Walk-forward (fora da amostra, encadeado)", _growth(pd.Series(a, dtype=float)))]
    if len(b) == len(a):
        series.append(("Parâmetros estáticos (mesmas janelas)", _growth(pd.Series(b, dtype=float))))
    fig = Safe("<figure>" + svg.line_chart("wf", "Curva fora da amostra", "Crescimento de 1 da trilha fora da amostra costurada "
               "e dos parâmetros estáticos", idx, series, lambda v: h.num(v, 2)) + "<figcaption>Crescimento de 1 (rebaseado na "
               f"primeira barra). {esc(svg.legend([s for s, _ in series]))}</figcaption></figure>")
    return [fig]


def _walk_forward(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    st = r.get("settings") or {}
    parts: list[Any] = [h.kv([("Grade", h.json_compact(st.get("grid"))), ("Métrica", st.get("metric") or NR),
                              ("Treino (meses)", h.value_text(st.get("train_months"))), ("Teste (meses)", h.value_text(st.get("test_months"))),
                              ("Modo", st.get("mode") or NR)])]
    folds = r.get("folds") or []
    rows = []
    for f in folds:
        oos = f.get("out_of_sample") or {}
        rows.append([f.get("fold"), f"{f.get('train_start')} a {f.get('train_end')}", f"{f.get('test_start')} a {f.get('test_end')}",
                     h.json_compact(f.get("chosen_params"), 100) if f.get("chosen_params") else NR,
                     h.num((f.get("in_sample") or {}).get("sharpe"), 2), h.num(oos.get("sharpe"), 2), h.pct(oos.get("total_return")),
                     f.get("error") or ""])
    parts.append(h.table(["Dobra", "Treino", "Teste", "Parâmetros escolhidos", "Sharpe no treino", "Sharpe no teste",
                          "Retorno no teste", "Erro"], rows, caption=f"Dobras ({h.integer(len(folds))})", num_cols=(4, 5, 6)))
    parts += [Safe("<h3>Fora da amostra, costurado</h3>"), h.kv(_scalar_rows(r.get("oos") or {})),
              Safe("<h3>Parâmetros estáticos nas mesmas janelas</h3>"), h.kv(_scalar_rows(r.get("oos_static") or {})),
              Safe("<h3>Eficiência</h3>"), h.kv(_scalar_rows(r.get("efficiency") or {})), *_wf_chart(r.get("equity") or {})]
    rob = inp.get("robustness")
    parts.append(_wf_robustness(rob, inp.get("robustness_note")))
    parts.append(_cells_table(inp.get("cells") or [], True))
    return parts


def _wf_robustness(rob: dict | None, note: str | None) -> Safe:
    if rob is None:
        return Safe(h.para(f"PSR / DSR da trilha fora da amostra: {NR} ({note or 'indisponível'})"))
    oos, dsr = rob.get("oos") or {}, rob.get("dsr") or {}
    rows = [("Situação", rob.get("status")), ("Motivo", rob.get("reason") or "-"),
            ("Observações", h.integer(oos.get("observations"))), ("Sharpe por barra", h.num(oos.get("sharpe_per_period"), 6)),
            ("PSR", h.num(oos.get("psr"), 4)),
            ("DSR", h.num(dsr.get("value"), 4) if dsr.get("value") is not None else f"{NR}: {dsr.get('reason')}"),
            ("Tentativas N (estudos walk-forward da mesma chave)", h.integer(dsr.get("n_trials")) if dsr.get("n_trials") else NR)]
    note_txt = ("O DSR depende do número de estudos walk-forward gravados para a mesma estratégia, ativos e frequência; o instante da "
                "contagem não é impresso.")
    return Safe("<h3>PSR e DSR da trilha fora da amostra</h3>" + h.kv(rows) + h.para(rob.get("definition"), "note")
                + h.para(note_txt, "note"))


def _comparison(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    comp = r.get("comparability") or {}
    parts: list[Any] = [h.kv([("Veredito de comparabilidade (gravado)", comp.get("verdict") or NR),
                              ("Motivos", "; ".join(map(str, comp.get("reasons") or [])) or "-"),
                              ("Instante de conhecimento lido por todas as células", r.get("knowledge_as_of") or NR)]),
                        Safe("<h3>Configuração comum</h3>"), h.kv(_scalar_rows(r.get("common_config") or {}))]
    rows = []
    for c in r.get("cells") or []:
        m = c.get("metrics") or {}
        what = (f"{c.get('method')}: {h.json_compact(c.get('portfolio'), 120)}" if "method" in c
                else h.json_compact(c.get("params"), 120))             # allocator study: the method; strategy study: the parameters
        rows.append([c.get("index"), c.get("label") or c.get("method") or "-", c.get("strategy"), what,
                     *[h.fmt(m.get(k), u) for k, _, u in CELL_METRICS], h.code(str(c.get("backtest_id") or NR))])
    parts.append(h.table(["#", "Rótulo", "Estratégia", "Parâmetros / alocação", *[lab for _, lab, _ in CELL_METRICS], "Backtest"],
                         rows, caption="Células (valores lado a lado, sem ranking)", num_cols=range(4, 4 + len(CELL_METRICS))))
    return parts


def _cost(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    mx = r.get("matrix") or {}
    commissions, slippages = r.get("commissions") or [], r.get("slippages") or []
    vals = mx.get("values") or []
    rows = [[h.pct(s, 3), *[h.num(v, 3) if v is not None else NR for v in (vals[i] if i < len(vals) else [])]]
            for i, s in enumerate(slippages)]
    parts: list[Any] = [h.kv([("Métrica da matriz", r.get("metric") or NR), ("Linhas", "slippage"), ("Colunas", "comissão")]),
                        h.table(["Slippage \\ Comissão", *[h.pct(c, 3) for c in commissions]], rows, caption="Matriz de resultados",
                                num_cols=range(1, len(commissions) + 1))]
    be = r.get("break_even") or {}
    parts.append(h.kv([("Rótulo", be.get("label") or NR), ("Definição", be.get("definition") or NR)]))
    for axis, key in (("ao longo da comissão (slippage fixo)", "along_commission"), ("ao longo do slippage (comissão fixa)", "along_slippage")):
        rows = [[h.json_compact({k: v for k, v in e.items()}, 200)] for e in be.get(key) or []]
        parts.append(h.table([f"Ponto de equilíbrio {axis}"], rows))
    parts.append(_cells_cost(r.get("cells") or []))
    return parts


def _cells_cost(cells: list[dict]) -> Safe:
    rows = [[c.get("index"), h.pct(c.get("commission"), 3), h.pct(c.get("slippage"), 3),
             *[h.fmt((c.get("metrics") or {}).get(k), u) for k, _, u in CELL_METRICS], h.code(str(c.get("backtest_id") or NR))]
            for c in cells[:MAX_ROWS]]
    return h.table(["#", "Comissão", "Slippage", *[lab for _, lab, _ in CELL_METRICS], "Backtest"], rows, caption="Células",
                   num_cols=range(1, 3 + len(CELL_METRICS)))


def _cells_delay(cells: list[dict]) -> Safe:
    rows = [[c.get("index"), h.integer(c.get("delay")), *[h.fmt((c.get("metrics") or {}).get(k), u) for k, _, u in CELL_METRICS],
             h.code(str(c.get("backtest_id") or NR))] for c in cells[:MAX_ROWS]]
    return h.table(["#", "Atraso (barras)", *[lab for _, lab, _ in CELL_METRICS], "Backtest"], rows, caption="Células", num_cols=range(1, 2 + len(CELL_METRICS)))


def _delay(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    delays, values = r.get("delays") or [], r.get("values") or []
    rows = [[h.integer(d), h.num(values[i], 3) if i < len(values) and values[i] is not None else NR] for i, d in enumerate(delays)]
    be = r.get("break_even") or {}
    status = {"crossed": "cruza zero entre dois atrasos calculados", "always_positive": "sempre positivo nos atrasos testados",
              "always_non_positive": "nunca positivo nos atrasos testados", "not_computable": "não calculável"}
    parts: list[Any] = [h.kv([("Métrica", r.get("metric") or NR), ("Atrasos testados (barras)", ", ".join(h.integer(d) for d in delays) or NR)]),
                        h.table(["Atraso (barras)", f"Métrica ({r.get('metric') or NR})"], rows, caption="Métrica por atraso", num_cols=(0, 1)),
                        h.kv([("Rótulo", be.get("label") or NR), ("Definição", be.get("definition") or NR),
                              ("Situação", status.get(be.get("status"), be.get("status") or NR)),
                              ("Atraso de equilíbrio (interpolado)", h.num(be.get("delay"), 2) if be.get("delay") is not None else NR),
                              ("Entre os atrasos", " e ".join(h.integer(x) for x in be.get("between") or []) or NR)])]
    parts.append(_cells_delay(r.get("cells") or []))
    return parts


def _generic(inp: dict) -> list[Any]:
    r = inp.get("result") or {}
    rows = _scalar_rows(r, skip=("warnings", "data_tier"))
    parts: list[Any] = [h.para("Campos escalares gravados no resultado do estudo, com o caminho de cada um; as séries longas "
                               "(leques, histogramas) existem no JSON do estudo e não são impressas aqui."),
                        h.kv(rows) if rows else h.para(NR)]
    if len(flatten_scalars(r)) > MAX_SCALARS:
        parts.append(h.para(f"Limite de {MAX_SCALARS} campos exibidos.", "note"))
    return parts


def _result(inp: dict) -> Safe:
    kind = inp["kind"]
    body = {"sensitivity": _sensitivity, "walk_forward": _walk_forward, "strategy_comparison": _comparison,
            "allocator_comparison": _comparison, "cost_sensitivity": _cost,
            "delay_sensitivity": _delay}.get(kind, _generic)(inp)
    return h.section("resultado", f"Resultado - {KIND_LABELS.get(kind, kind)}", *body)


def _data(inp: dict) -> Safe:
    tier = (inp.get("result") or {}).get("data_tier")
    return h.section("dados", "Dados, camadas e licenças", *_tier_and_licenses(tier, inp.get("source_licenses")))


def _methodology(inp: dict) -> Safe:
    kind = inp["kind"]
    return h.section("metodologia", "Metodologia", h.para(KIND_METHOD.get(kind, NR)),
                     h.para("Cada célula usa os mesmos dados e regras de execução do backtest comum (sinal com dados até o "
                            "fechamento de T, ordem em T+1). Este relatório descreve resultados ex post; não é recomendação de "
                            "investimento e não calcula nota geral nem ranking."),
                     h.para("Documentação: docs/BACKTEST_METHODOLOGY.md, docs/ROBUSTNESS.md.", "note"))


TOC = (("identificacao", "Identificação"), ("configuracao", "Configuração"), ("resultado", "Resultado"), ("avisos", "Avisos"),
       ("dados", "Dados e licenças"), ("metodologia", "Metodologia"), ("determinismo", "Determinismo e reprodução"))


def render(inp: dict) -> str:
    kind = inp["kind"]
    name = inp.get("name") or KIND_LABELS.get(kind, kind)
    warn_inp = {"warnings": (inp.get("result") or {}).get("warnings") or []}
    sections = [_identification(inp), _config(inp), _result(inp), _warnings(warn_inp, "Avisos do estudo"), _data(inp), _methodology(inp),
                determinism_section("study", "Um estudo é reproduzido pelo fluxo de experimentos (reprodução do experimento "
                                    "ligado), que compara os resultados com os gravados.")]
    return h.document(f"Relatório de estudo - {name}", f"{KIND_LABELS.get(kind, kind)} · {REPORT_VERSION}", sections, TOC)

