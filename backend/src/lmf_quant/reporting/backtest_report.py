"""The HTML report of ONE stored backtest (B4.4 U2) - pure: ``render(inp)`` -> the deterministic body (``htmlkit.document``).

``inp`` is built by ``services.reports.backtest_input`` from stored data only (the backtest row, its metrics, timeseries, warnings,
data snapshot, the recorded / derived data tier and the robustness payload). Nothing is computed here that the platform does not
already compute: metrics are the stored ones, the drawdown line is the stored column, the robustness panel is
``services.robustness.robustness``. A value that was not recorded is printed as ``não gravado`` with its reason. No score, no
ranking, no verdict colour.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from lmf_quant.reporting import REPORT_VERSION
from lmf_quant.reporting import htmlkit as h
from lmf_quant.reporting import svg
from lmf_quant.reporting.htmlkit import NR, Safe, esc

MAX_WARNINGS = 200
TOC = (("identificacao", "Identificação"), ("configuracao", "Configuração"), ("resultados", "Resultados"),
       ("graficos", "Gráficos"), ("avisos", "Avisos"), ("dados", "Dados e licenças"), ("robustez", "Robustez"),
       ("metodologia", "Metodologia"), ("determinismo", "Determinismo e reprodução"))

CONFIG_LABELS = {
    "strategy": "Estratégia", "parameters": "Parâmetros", "portfolio": "Alocação", "assets": "Ativos", "universe": "Universo",
    "start_date": "Início", "end_date": "Fim", "frequency": "Frequência", "execution": "Execução",
    "initial_capital": "Capital inicial", "commission": "Comissão (fração do valor negociado)",
    "slippage": "Slippage (fração, adverso)", "fixed_fee": "Taxa fixa por ordem", "currency": "Moeda",
    "price_adjustment": "Base de preço", "benchmark": "Benchmark", "extra_benchmarks": "Benchmarks extras",
    "risk_free": "Taxa livre de risco", "fractional_shares": "Ações fracionárias", "max_leverage": "Alavancagem máxima",
    "out_of_sample_start": "Início fora da amostra", "interest_on_cash": "Juros sobre o caixa",
    "execution_delay": "Atraso de execução (barras)", "rebalance_threshold": "Banda de rebalanceamento",
    "delisting_value": "Valor na saída da listagem",
}

# (key, label, unit): the stored metrics shown, in this order; a metric the run did not record shows "não gravado"
STRATEGY_ROWS = (
    ("final_equity", "Patrimônio final", "money"), ("total_return", "Retorno total", "pct"), ("cagr", "CAGR", "pct"),
    ("annualized_return", "Retorno anualizado", "pct"), ("annualized_volatility", "Volatilidade anualizada", "pct"),
    ("sharpe", "Sharpe", "ratio"), ("sortino", "Sortino", "ratio"), ("calmar", "Calmar", "ratio"),
    ("max_drawdown", "Drawdown máximo", "pct"), ("var_95", "VaR 95% (histórico, por barra)", "pct"),
    ("cvar_95", "CVaR 95% (por barra)", "pct"), ("best_period", "Melhor barra", "pct"), ("worst_period", "Pior barra", "pct"),
    ("positive_periods", "Barras positivas", "pct"), ("number_of_trades", "Trades fechados", "int"),
    ("win_rate", "Taxa de acerto", "pct"), ("profit_factor", "Fator de lucro", "ratio"),
    ("expectancy", "Expectativa por trade", "money"), ("average_holding_bars", "Duração média (barras)", "ratio"),
    ("annual_turnover", "Giro anual (valor negociado / patrimônio)", "ratio"), ("average_exposure", "Exposição média", "pct"),
    ("time_in_market", "Tempo no mercado", "pct"), ("number_of_orders", "Ordens", "int"),
    ("total_commission", "Comissão total", "money"), ("total_slippage", "Slippage total", "money"),
)
BENCH_ROWS = (("total_return", "Retorno total", "pct"), ("cagr", "CAGR", "pct"),
              ("annualized_volatility", "Volatilidade anualizada", "pct"), ("sharpe", "Sharpe", "ratio"),
              ("max_drawdown", "Drawdown máximo", "pct"))
RELATIVE_ROWS = (("beta", "Beta", "ratio"), ("alpha", "Alpha (Jensen, anualizado)", "pct"), ("correlation", "Correlação", "ratio"),
                 ("tracking_error", "Tracking error", "pct"), ("information_ratio", "Information ratio", "ratio"),
                 ("active_return", "Retorno ativo", "pct"), ("strategy_return", "Retorno da estratégia", "pct"),
                 ("benchmark_return", "Retorno do benchmark", "pct"))
SAMPLES = (("full", "Completa"), ("in_sample", "Dentro da amostra"), ("out_of_sample", "Fora da amostra"))
STATUS_TEXT = {"ok": "ok", "attention": "atenção", "not_available": "não disponível", "info": "informativo"}
COVERAGE_TEXT = {"full": "completa", "partial": "parcial", "none": "nenhuma"}


# --- sections --------------------------------------------------------------------------------------------------------------

def _identification(inp: dict) -> Safe:
    cfg, snap = inp["config"], inp.get("data_snapshot") or {}
    strat = snap.get("strategy") if isinstance(snap.get("strategy"), dict) else {}
    rules = (snap.get("execution_rules") or {}).get("version")
    know = (snap.get("event_knowledge") or {}).get("as_of")
    rows = [
        ("Relatório", f"{REPORT_VERSION} - backtest"),
        ("Backtest (id)", h.code(inp["id"])),
        ("Nome", inp.get("name") or NR),
        ("Estratégia", f"{cfg.get('strategy')} - parâmetros {h.json_compact(cfg.get('parameters'))}"),
        ("Versão da estratégia", strat.get("version") or f"{NR} (run anterior ao registro de identidade)"),
        ("Hash de implementação da estratégia", h.code(strat["implementation_hash"]) if strat.get("implementation_hash") else NR),
        ("Período configurado", f"{h.day(cfg.get('start_date'))} a {h.day(cfg.get('end_date'))}"),
        ("Ativos", ", ".join(map(str, cfg.get("assets") or [])) or f"universo: {h.json_compact(cfg.get('universe'))}"),
        ("Criado em (gravado)", inp.get("created_at") or NR),
        ("config_hash", h.code(inp["config_hash"])),
        ("dataset_hash", h.code(inp["dataset_hash"]) if inp.get("dataset_hash") else NR),
        ("Versão do motor", inp.get("engine_version") or NR),
        ("Versão do aplicativo", inp.get("app_version") or NR),
        ("Regras de execução", rules or f"{NR}: run anterior ao registro; por convenção da plataforma segue rules_v0"),
        ("Regra de disponibilidade dos dados", snap.get("availability_rule") or f"{NR}: por convenção by_date_v0"),
        ("Instante de conhecimento de eventos", know or NR),
        ("Modelo de execução", inp.get("execution_model") or NR),
        ("Semente aleatória", h.value_text(inp.get("random_seed")) if inp.get("random_seed") is not None else "não usada / não gravada"),
    ]
    return h.section("identificacao", "Identificação e reprodução", h.kv(rows))


def _config(inp: dict) -> Safe:
    cfg = inp["config"]
    rows = [(CONFIG_LABELS.get(k, k), h.value_text(cfg[k])) for k in sorted(cfg)]
    return h.section("configuracao", "Configuração gravada", h.para("A configuração completa e canônica do run, como gravada "
                     "(valores aninhados em JSON compacto)."), h.kv(rows))


def _metrics_table(title: str, rows: tuple, columns: list[tuple[str, dict | None]], ccy: str | None) -> Safe:
    body = [[label, *[h.fmt((m or {}).get(key), unit, ccy) if m is not None else NR for _, m in columns]]
            for key, label, unit in rows]
    return h.table(["Métrica", *[c for c, _ in columns]], body, caption=title, num_cols=range(1, len(columns) + 1))


def _results(inp: dict) -> Safe:
    metrics = inp.get("metrics") or {}
    ccy = inp["config"].get("currency")
    strat = metrics.get("strategy") or {}
    if not strat:
        return h.section("resultados", "Resultados", h.para(f"{NR}: o backtest não tem métricas gravadas."))
    cols = [(label, strat.get(s)) for s, label in SAMPLES if s in strat]
    parts: list[Any] = [h.para("Métricas como gravadas pelo motor; nada é recalculado neste relatório. Descrição ex post."),
                        _metrics_table("Estratégia", STRATEGY_ROWS, cols, ccy)]
    bench = metrics.get("benchmark") or {}
    if bench:
        parts.append(_metrics_table(f"Benchmark ({inp['config'].get('benchmark')})", BENCH_ROWS,
                                    [(label, bench.get(s)) for s, label in SAMPLES if s in bench], ccy))
        rel = metrics.get("relative") or {}
        if rel:
            parts.append(_metrics_table("Estratégia relativa ao benchmark", RELATIVE_ROWS,
                                        [(label, rel.get(s)) for s, label in SAMPLES if s in rel], ccy))
    else:
        parts.append(h.para(f"Benchmark: {NR} (o backtest não gravou um benchmark)."))
    return h.section("resultados", "Resultados", *parts)


def _growth(s: pd.Series) -> np.ndarray:
    v = s.to_numpy(dtype=float)
    ok = np.isfinite(v) & (v > 0)
    if not ok.any():
        return np.full(len(v), np.nan)
    return v / v[np.argmax(ok)]


def _charts(inp: dict) -> Safe:
    ts: pd.DataFrame = inp["ts"]
    if ts is None or len(ts) < 2:
        return h.section("graficos", "Gráficos", h.para(f"{NR}: o backtest não tem série temporal gravada."))
    from lmf_quant.risk.drawdown import drawdown_series

    idx = ts.index
    has_b = "benchmark_equity" in ts and ts["benchmark_equity"].notna().any()
    eq = [("Estratégia", _growth(ts["equity"]))] + ([("Benchmark", _growth(ts["benchmark_equity"]))] if has_b else [])
    dd = [("Estratégia", ts["drawdown"].to_numpy(dtype=float))]
    if has_b:
        b = ts["benchmark_equity"].dropna()
        b = b[b > 0]
        dd.append(("Benchmark", drawdown_series(b).reindex(idx).to_numpy(dtype=float) if len(b) >= 2 else np.full(len(idx), np.nan)))
    labels = [lab for lab, _ in eq]
    f1 = Safe("<figure>" + svg.line_chart("eq", "Crescimento de 1", "Patrimônio da estratégia e do benchmark, cada série "
              "rebaseada em 1 na sua primeira barra gravada", idx, eq, lambda v: h.num(v, 2)) + "<figcaption>Crescimento de 1 "
              f"(cada série rebaseada na sua primeira barra). {esc(svg.legend(labels))}</figcaption></figure>")
    f2 = Safe("<figure>" + svg.line_chart("dd", "Drawdown", "Queda desde o pico anterior, em percentual", idx, dd,
              lambda v: h.pct(v, 0)) + f"<figcaption>Drawdown (queda desde o pico anterior). {esc(svg.legend([lab for lab, _ in dd]))}"
              f"</figcaption></figure>")
    n = len(idx)
    note = h.para(f"Séries de {h.integer(n)} barras gravadas, de {h.day(idx[0].isoformat())} a {h.day(idx[-1].isoformat())}; "
                  f"no máximo {svg.MAX_POINTS} pontos desenhados por série (espaçamento fixo; a última barra é sempre "
                  "desenhada). Gráficos estáticos, sem interação.", "note")
    return h.section("graficos", "Gráficos", f1, f2, note)


def _warnings(inp: dict, title: str = "Avisos do run") -> Safe:
    ws = inp.get("warnings") or []
    if not ws:
        return h.section("avisos", title, h.para("Nenhum aviso gravado."))
    rows = []
    for w in ws[:MAX_WARNINGS]:
        extra = [f"{len(w['rows'])} linhas" if isinstance(w.get("rows"), list) else None,
                 "com contexto" if w.get("context") else None]
        rows.append([w.get("level"), h.code(w.get("code")), w.get("message"), "; ".join(e for e in extra if e)])
    cut = len(ws) - MAX_WARNINGS
    parts = [h.para(f"{h.integer(len(ws))} aviso(s) gravado(s). O texto é o gravado pelo motor; as linhas e o contexto "
                    "completos estão no JSON do backtest."),
             h.table(["Nível", "Código", "Mensagem", "Anexos"], rows)]
    if cut > 0:
        parts.append(h.para(f"{h.integer(cut)} aviso(s) a mais não exibidos neste relatório (limite de {MAX_WARNINGS}).", "note"))
    return h.section("avisos", title, *parts)


def _tier_and_licenses(tier: dict | None, licenses: list[dict] | None) -> list[Any]:
    if not tier:
        return [h.para(f"Camada de dados: {NR} (o backtest não tem snapshot de dados e a camada não pôde ser derivada).")]
    parts: list[Any] = [h.kv([
        ("Camada de dados", tier.get("tier") + (" (derivada de um snapshot antigo)" if tier.get("derived") else " (gravada)")),
        ("Fontes", ", ".join(map(str, tier.get("providers") or [])) or "-"),
        ("Fontes exploratórias", ", ".join(map(str, tier.get("exploratory_providers") or [])) or "-"),
        ("Símbolos exploratórios", ", ".join(map(str, tier.get("exploratory_symbols") or [])) or "-"),
        ("Fontes com termos não revisados", ", ".join(f"{u.get('provider')} ({u.get('status')})"
                                                      for u in tier.get("unreviewed_providers") or []) or "-")])]
    reasons = tier.get("reasons") or []
    if reasons:
        parts.append(h.table(["Código", "Fonte", "Motivo"], [[h.code(r.get("code")), r.get("provider") or "-", r.get("message")]
                                                              for r in reasons], caption="Motivos da camada"))
    if licenses:
        parts.append(h.table(["Fonte", "Situação (como gravada)", "Confiança", "Revisada em", "Termos (resumo)"],
                             [[x.get("provider"), x.get("status"), x.get("confidence") or "-", x.get("checked") or "-",
                               x.get("terms") or "-"] for x in licenses], caption="Licenças das fontes"))
        parts.append(h.para("A situação de cada licença é exibida exatamente como registrada em data/licensing; 'permitted' "
                            "significa que os termos revisados permitem o uso; as demais situações são pressupostos ou riscos "
                            "aceitos, nunca uma aprovação.", "note"))
    else:
        parts.append(h.para(f"Licenças das fontes: {NR}."))
    return parts


def _data(inp: dict) -> Safe:
    return h.section("dados", "Dados, camadas e licenças", *_tier_and_licenses(inp.get("data_tier"), inp.get("source_licenses")))


def criteria_table(rows: list[dict]) -> Safe:
    body = []
    for r in rows:
        status = STATUS_TEXT.get(r.get("status"), r.get("status"))
        body.append([r.get("label"), h.fmt(r.get("value"), r.get("unit")) if r.get("value") is not None else NR,
                     Safe(f'<span class="st-{esc(r.get("status"))}">{esc(status)}</span>'), r.get("reason"),
                     r.get("threshold"), r.get("source")])
    return h.table(["Critério", "Valor", "Situação", "Motivo", "Regra", "Fonte"], body, caption="Painel de critérios",
                   num_cols=(1,))


def _sharpe_block(s: dict) -> list[Any]:
    d = s.get("dsr") or {}
    rows = [("Observações (retornos excedentes)", h.integer(s.get("observations"))),
            ("Sharpe por barra", h.num(s.get("sharpe_per_period"), 6)), ("Sharpe anualizado", h.num(s.get("sharpe_annualized"), 4)),
            ("Sharpe gravado", h.num(s.get("stored_sharpe"), 4)), ("Assimetria", h.num(s.get("skewness"), 4)),
            ("Curtose (Pearson)", h.num(s.get("kurtosis"), 4)), ("PSR (Sharpe verdadeiro > 0)", h.num(s.get("psr"), 4)),
            ("DSR", h.num(d.get("value"), 4) if d.get("value") is not None else f"{NR}: {d.get('reason')}"),
            ("Tentativas N do DSR", h.integer(d.get("n_trials")) if d.get("n_trials") is not None else NR)]
    t = d.get("trials") or {}
    if t:
        rows += [("N: backtests distintos", h.integer(t.get("backtests"))), ("N: estudos de custo", h.integer(t.get("cost_studies"))),
                 *([("N: estudos de atraso de execução", h.integer(t.get("delay_studies")))] if "delay_studies" in t else []),
                 ("N: células de estudos", h.integer(t.get("study_cells"))),
                 ("Sharpes comparáveis (V)", h.integer(t.get("with_sharpe"))), ("Regra de contagem", t.get("rule"))]
    return [h.kv(rows), h.para(s.get("definition"), "note")]


def _windows_table(items: list[dict]) -> Safe:
    rows = [[w.get("label"), f"{w.get('start')} a {w.get('end')}", COVERAGE_TEXT.get(w.get("coverage"), w.get("coverage")),
             h.pct(w.get("return")), h.pct(w.get("benchmark_return")), h.pct(w.get("excess_return")), h.pct(w.get("max_drawdown")),
             w.get("coverage_note") or ""] for w in items]
    return h.table(["Janela", "Período", "Cobertura", "Retorno", "Benchmark", "Excesso", "Drawdown", "Nota"], rows,
                   caption="Janelas de crise nomeadas", num_cols=(3, 4, 5, 6))


def _regimes(reg: dict) -> list[Any]:
    if reg.get("status") != "ok":
        return [h.para(f"Regimes: não disponível - {reg.get('reason')}")]
    rows = [[r.get("label"), h.integer(r.get("bars")), h.pct(r.get("share"), 1), h.pct(r.get("annualized_return")),
             h.pct(r.get("annualized_volatility")), h.num(r.get("sharpe"), 2), h.pct(r.get("total_return")),
             "sim" if r.get("enough_bars") else "não (poucas barras)"] for r in reg.get("regimes") or []]
    return [h.table(["Regime", "Barras", "Parcela", "Retorno anualizado", "Volatilidade", "Sharpe", "Retorno total", "Amostra suficiente"],
                    rows, caption="Métricas por regime causal", num_cols=(1, 2, 3, 4, 5, 6)),
            h.para((reg.get("rule") or {}).get("description"), "note")]


def _sources(items: list[dict]) -> Safe:
    lis = []
    for w in items:
        src = "; ".join(f"{s.get('title')} ({s.get('publisher')}{', ' + s['date'] if s.get('date') else ''}) {s.get('url')}"
                        for s in w.get("sources") or [])
        lis.append(f"{w.get('label')}: {w.get('definition')} Fontes: {src}")
    return h.items(lis)


def robustness_section(rob: dict | None, note: str | None, sid: str = "robustez", with_windows: bool = True) -> Safe:
    dependency = ("Dependência de outros registros: o DSR depende do número N de tentativas gravadas para a mesma estratégia, ativos "
                  "e frequência; o PBO, do estudo de sensibilidade mais recente da mesma chave; o ponto de equilíbrio de custo, do "
                  "estudo de custos ligado a este run. O instante da contagem não é impresso. Mesmo run + mesmo conteúdo gravado "
                  "no banco = mesmos bytes.")
    if rob is None:
        return h.section(sid, "Robustez", h.para(f"{NR}: {note or 'painel de robustez indisponível'}"))
    parts: list[Any] = [h.para("Painel de critérios lado a lado, sem nota geral, ranking ou cor de vencedor. Limiares documentados "
                               "em docs/ROBUSTNESS.md, com a fonte de cada um."), h.para(dependency, "note")]
    if rob.get("status") != "ok":
        parts.append(h.para(f"Situação: {rob.get('status')} - {rob.get('reason')}", "warn"))
    parts.append(criteria_table(rob.get("criteria") or []))
    parts += _sharpe_block(rob.get("sharpe") or {})
    dd = rob.get("drawdown") or {}
    if dd.get("status") == "ok":
        parts.append(h.kv([("Drawdown máximo", h.pct(dd.get("max_drawdown"))), ("Pico", h.day(dd.get("peak"))),
                           ("Fundo", h.day(dd.get("trough"))), ("Recuperação", h.day(dd.get("recovery")) if dd.get("recovered") else "não recuperado"),
                           ("Ulcer index", h.pct(dd.get("ulcer_index"))), ("Meses do pico ao fundo", h.num(dd.get("months_peak_to_trough"), 1)),
                           ("Meses do fundo à recuperação", h.num(dd.get("months_to_recovery"), 1))]))
        parts.append(h.para(dd.get("definition"), "note"))
    if with_windows:
        cw = rob.get("crisis_windows") or {}
        parts.append(_windows_table(cw.get("items") or []))
        parts.append(h.para(f"Lista de janelas: {cw.get('version')}. {cw.get('note') or ''}", "note"))
        parts.append(_sources(cw.get("items") or []))
        parts += _regimes(rob.get("regimes") or {})
    return h.section(sid, "Robustez", *parts)


def _methodology(inp: dict) -> Safe:
    cfg, snap = inp["config"], inp.get("data_snapshot") or {}
    when = {"next_open": "na abertura da barra seguinte (T+1)", "next_close": "no fechamento da barra seguinte (T+1)"}.get(
        str(cfg.get("execution")), str(cfg.get("execution")))
    ppy = inp.get("ppy")
    delay = cfg.get("execution_delay")
    if h.finite(delay) and delay > 1:      # rules_v12 opt-in: the order decided at the close of T is executed at bar T + delay
        when = when.replace("seguinte (T+1)", f"{int(delay)} barras depois (T+{int(delay)})")
    rec = snap.get("execution_delay") if isinstance(snap.get("execution_delay"), dict) else None
    delay_rows = ([("Atraso de execução (barras)", h.integer(delay)),
                   ("Atraso gravado no run", h.json_compact(rec) if rec else NR)] if h.finite(delay) and delay > 1 else [])
    parts = [
        h.para("Cada sinal usa apenas dados até o fechamento da barra T; as ordens são executadas " + when + ". Os testes de "
               "invariância por truncamento da plataforma verificam que a decisão em T não muda quando os dados posteriores a T "
               "são removidos."),
        h.kv([("Execução configurada", str(cfg.get("execution"))), *delay_rows,
              ("Comissão", f"{h.pct(cfg.get('commission'), 4)} do valor negociado"),
              ("Slippage", f"{h.pct(cfg.get('slippage'), 4)} adverso"),
              ("Taxa fixa por ordem", h.num(cfg.get("fixed_fee"), 2)),
              ("Descrição gravada da execução", snap.get("execution_description") or NR),
              ("Barras por ano usadas (anualização)", h.num(ppy, 0) if ppy else NR),
              ("Base de preço", str(cfg.get("price_adjustment"))), ("Moeda", str(cfg.get("currency")))]),
        h.para("Retornos simples por barra r_t = V_t / V_(t-1) - 1; desvios amostrais; Sharpe = média(r - rf) / desvio(r - rf) "
               "x raiz(barras por ano), com a taxa livre de risco gravada; CAGR = (V_T / V_0)^(365,25 / dias corridos) - 1; "
               "drawdown = V_t / máx(V_s, s <= t) - 1. Resultados indefinidos (amostra curta, variância zero) aparecem como "
               "não gravado, nunca como zero."),
        h.para("Este relatório descreve o passado do backtest (ex post). Não é recomendação de investimento, não calcula "
               "nota geral nem ranking, e os resultados dependem dos dados, das fontes e das camadas indicadas acima."),
        h.para("Documentação: docs/BACKTEST_METHODOLOGY.md (execução, custos, métricas, anualização) e docs/ROBUSTNESS.md "
               "(PSR, DSR, PBO, Ulcer index, janelas de crise, regimes).", "note")]
    return h.section("metodologia", "Metodologia", *parts)


def determinism_section(kind: str, rerun_hint: str | None) -> Safe:
    parts: list[Any] = [
        h.para("O corpo deste relatório é uma função pura do que está gravado (configuração, snapshot, métricas, série, avisos, "
               "hashes e versões) e do código do relatório (" + REPORT_VERSION + "): sem relógio, sem aleatoriedade, sem "
               "configuração regional; números com precisão fixa; nenhuma iteração depende da ordem de inserção."),
        h.para("Os critérios que dependem de outros registros (DSR, PBO, ponto de equilíbrio de custo) estão indicados na seção de "
               "robustez. O único valor de relógio possível é o instante de geração, que fica FORA do corpo determinístico: "
               "aparece só quando solicitado (parâmetro stamp), depois da linha <!-- fim-do-corpo-deterministico -->, e o "
               "cabeçalho X-Report-Sha256 da resposta é o hash do corpo até essa linha."),
        h.para("Autossuficiente: um único arquivo, folha de estilo e gráficos embutidos, nenhum recurso externo."),
    ]
    if rerun_hint:
        parts.append(h.para(rerun_hint))
    return h.section("determinismo", "Determinismo e reprodução", *parts)


def render(inp: dict) -> str:
    name = inp.get("name") or inp["config"].get("strategy") or "backtest"
    sections = [_identification(inp), _config(inp), _results(inp), _charts(inp), _warnings(inp), _data(inp),
                robustness_section(inp.get("robustness"), inp.get("robustness_note")), _methodology(inp),
                determinism_section("backtest", "Para reproduzir o run: POST /backtests/" + str(inp["id"]) + "/rerun (executa de "
                                    "novo a partir da configuração gravada e informa se os resultados coincidem).")]
    return h.document(f"Relatório de backtest - {name}",
                      f"{inp['config'].get('strategy')} · {h.day(inp['config'].get('start_date'))} a "
                      f"{h.day(inp['config'].get('end_date'))} · {REPORT_VERSION}", sections, TOC)
