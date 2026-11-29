#!/usr/bin/env python3
"""Demonstração de ponta a ponta com os dados SINTÉTICOS de examples/demo/data (só biblioteca padrão, Python 3.10+).

Fala com a API da plataforma (docker compose --profile full up -d --build) e faz, nesta ordem:

1. importa os cinco CSVs (DEMOA, DEMOB, DEMOC, DEMOD e o benchmark DEMOIDX) como um usuário faria, por
   ``POST /data/import/structured`` (bolsa fictícia XDEM, fuso UTC declarado, moeda USD, tipo STOCK, origem declarada);
   importar de novo os mesmos arquivos não grava nada (idempotente);
2. cria dois backtests por ``POST /backtests`` (síncrono), sobre os quatro ativos fictícios, contra DEMOIDX:
   - SMA_CROSSOVER, média rápida 20 / lenta 50, só comprado;
   - BUY_AND_HOLD (pesos iguais), para comparação;
   ambos com capital de 100.000 USD, execução no abertura de T+1 (``next_open``), comissão de 0,10% do valor
   negociado, slippage de 0,05% por execução, ações inteiras, sem alavancagem; período 2023-01-02 a 2024-12-31;
3. lê de volta o que a plataforma gravou (``GET /backtests/{id}``) e o relatório HTML (``GET /backtests/{id}/report``);
4. escreve, na pasta de saída (padrão: a raiz deste repositório): ``docs/demo_results.json`` (configuração, hashes,
   versões e métricas exatamente como a API devolve), ``docs/demo_results.md`` (tabela) e ``docs/img/*.svg``
   (curva de patrimônio e drawdown de cada backtest, extraídos do relatório do servidor e tornados autossuficientes).

OS NÚMEROS SÃO DE DEMONSTRAÇÃO, SOBRE DADOS SINTÉTICOS: não dizem nada sobre nenhum mercado nem sobre a estratégia.

Uso:
    python examples/demo/run_demo.py                          # API em http://127.0.0.1:8000 (ou LMF_API_URL)
    python examples/demo/run_demo.py --api http://127.0.0.1:18000
    python examples/demo/run_demo.py --out /tmp/saida         # grava docs/ em outra raiz

Cada execução cria dois backtests novos na plataforma (a importação não duplica). O JSON de saída não traz ``id`` nem
instantes de criação: duas execuções a partir de um banco limpo produzem o mesmo ``docs/demo_results.json`` byte a byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"

DEFAULT_API = "http://127.0.0.1:8000"
VENUE, CURRENCY, INSTRUMENT_TYPE = "XDEM", "USD", "STOCK"       # bolsa FICTÍCIA: sem calendário, fuso declarado abaixo
TIMEZONE = "UTC"
SOURCE = "dados sintéticos de examples/demo (generate_demo_data.py, semente 20240101)"
ASSETS = ["DEMOA", "DEMOB", "DEMOC", "DEMOD"]
BENCHMARK = "DEMOIDX"
START, END = "2023-01-02", "2024-12-31"
DISCLAIMER = ("Números de DEMONSTRAÇÃO sobre dados SINTÉTICOS (examples/demo/data, gerados com semente fixa). "
              "Não descrevem nenhum mercado real nem o desempenho esperado de qualquer estratégia.")

COMMON = {
    "assets": ASSETS, "start_date": START, "end_date": END, "frequency": "1d", "initial_capital": 100000,
    "currency": CURRENCY, "commission": 0.001, "slippage": 0.0005, "fixed_fee": 0, "execution": "next_open",
    "fractional_shares": False, "max_leverage": 1, "benchmark": BENCHMARK,
}
BACKTESTS = [
    {"key": "sma_crossover", "short": "SMA 20/50", "label": "SMA_CROSSOVER 20/50",
     "config": {**COMMON, "name": "DEMO (dados sintéticos): SMA_CROSSOVER 20/50 contra DEMOIDX",
                "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 20, "slow_period": 50}}},
    {"key": "buy_and_hold", "short": "Buy and hold", "label": "BUY_AND_HOLD",
     "config": {**COMMON, "name": "DEMO (dados sintéticos): BUY_AND_HOLD contra DEMOIDX",
                "strategy": "BUY_AND_HOLD", "parameters": {}}},
]


# ----------------------------------------------------------------------------------------------------------- HTTP
class ApiError(RuntimeError):
    pass


def call(api: str, method: str, path: str, body: bytes | None = None, content_type: str | None = None):
    req = urllib.request.Request(api.rstrip("/") + path, data=body, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        raise ApiError(f"{method} {path} -> HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:800]}") from None
    except urllib.error.URLError as exc:
        raise ApiError(f"{method} {path}: sem resposta de {api} ({exc.reason}). A pilha está de pé? "
                       f"(docker compose --profile full up -d --build)") from None


def get_json(api: str, path: str):
    return json.loads(call(api, "GET", path)[1])


def multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = "----lmfdemo" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").encode()
        out += value.encode("utf-8") + b"\r\n"
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
            "Content-Type: text/csv\r\n\r\n").encode()
    out += content + b"\r\n" + f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


# ----------------------------------------------------------------------------------------------------- import step
def import_csvs(api: str) -> list[dict]:
    rows = []
    for ticker in [*ASSETS, BENCHMARK]:
        path = DATA / f"{ticker}.csv"
        content = path.read_bytes()
        body, ctype = multipart({"ticker": ticker, "venue": VENUE, "currency": CURRENCY,
                                 "instrument_type": INSTRUMENT_TYPE, "source": SOURCE,
                                 "spec": json.dumps({"timezone": TIMEZONE})}, "file", path.name, content)
        status, raw = call(api, "POST", "/data/import/structured", body, ctype)
        res = json.loads(raw)
        lines = content.decode("utf-8").splitlines()[1:]                # facts of the file itself (same on a re-run)
        rows.append({"listing": res["listing"], "sha256": res["sha256"], "rows_written": res["rows_written"],
                     "already_imported": bool(res.get("already_imported")),
                     "first": lines[0].split(",")[0], "last": lines[-1].split(",")[0], "rows_in_file": len(lines)})
        state = "já importado (nada gravado)" if res.get("already_imported") else f"{res['rows_written']} barras gravadas"
        print(f"  {res['listing']:<14} {state}  sha256={res['sha256'][:12]}...")
    return rows


# ------------------------------------------------------------------------------------------------ SVG extraction
_SVG = re.compile(r"<svg\b[^>]*>.*?</svg>", re.S)
_STYLE = re.compile(r"<style>(.*?)</style>", re.S)


def chart_style(report_html: str) -> str:
    """The report's own svg.chart rules (colours, grid, axis), without the page-layout rule (width/max-width)."""
    css = _STYLE.search(report_html).group(1)
    rules = [r.strip() + "}" for r in css.split("}") if "svg.chart" in r and "max-width" not in r]
    return "\n".join(rules)


def standalone_svgs(report_html: str, title: str, bench_label: str) -> dict[str, str]:
    """{'equity': svg, 'drawdown': svg}: the report's two charts as standalone SVG files (own <style>, white background,
    legend and title inside the image, since the report keeps the legend in the page's figcaption)."""
    style = chart_style(report_html)
    charts = _SVG.findall(report_html)
    if len(charts) < 2:
        raise ApiError(f"o relatório trouxe {len(charts)} gráfico(s) SVG; esperados 2 (patrimônio e drawdown)")
    out = {}
    for kind, svg in zip(("equity", "drawdown"), charts[:2]):
        head = re.match(r"<svg\b([^>]*)>", svg).group(1)
        labelled = re.search(r'aria-labelledby="([^"]+)"', head).group(1)
        inner = svg[svg.index(">") + 1: svg.rindex("</svg>")]
        meta = "".join(re.findall(r"<title\b.*?</title>|<desc\b.*?</desc>", inner, re.S))
        body = re.sub(r"<title\b.*?</title>|<desc\b.*?</desc>", "", inner, flags=re.S)
        what = "Crescimento de 1 (patrimônio)" if kind == "equity" else "Drawdown (queda desde o pico)"
        legend = (
            f'<line class="s0" x1="58" y1="38" x2="82" y2="38" stroke-width="2"/>'
            f'<text x="88" y="42">Estratégia</text>'
            f'<line class="s1" x1="160" y1="38" x2="184" y2="38" stroke-width="2"/>'
            f'<text x="190" y="42">Benchmark ({bench_label})</text>'
            f'<text x="746" y="42" text-anchor="end">dados sintéticos: só demonstração</text>')
        out[kind] = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" class="chart" viewBox="0 0 760 322" width="760" height="322" '
            f'role="img" aria-labelledby="{labelled}">{meta}\n<style>\n{style}\n</style>\n'
            '<rect width="760" height="322" fill="#ffffff"/>\n'
            f'<text x="58" y="18" style="font:600 13px system-ui,Arial,sans-serif;fill:#111">{_esc(title)}: {what}</text>\n'
            f'{legend}\n<g transform="translate(0,42)">{body}</g>\n</svg>\n')
    return out


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ----------------------------------------------------------------------------------------------------- outputs
def snapshot(bt: dict) -> dict:
    """The stored record, without the instance-specific fields (id, created_at, duration_ms)."""
    keep = {
        "name": bt["name"], "config": bt["config"], "config_hash": bt["config_hash"], "dataset_hash": bt["dataset_hash"],
        "engine_version": bt["engine_version"], "app_version": bt["app_version"],
        "execution_rules_version": (bt["data_snapshot"].get("execution_rules") or {}).get("version"),
        "strategy": {k: bt["data_snapshot"]["strategy"].get(k) for k in ("code", "version", "implementation_hash")},
        "execution_model": bt["execution_model"], "headline": bt["headline"], "metrics": bt["metrics"],
        "warnings": [{"level": w["level"], "code": w["code"], "message": w["message"]} for w in bt["warnings"]],
        "data_tier": bt["data_tier"],
    }
    return keep


def _pct(x, d=2):
    return "—" if x is None else f"{x * 100:.{d}f}".replace(".", ",") + "%"


def _num(x, d=2):
    return "—" if x is None else f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _int(x):
    return "—" if x is None else f"{x:,.0f}".replace(",", ".")


def results_markdown(health: dict, records: list[dict]) -> str:
    sma, bh = records
    ms, mb = sma["metrics"]["strategy"]["full"], bh["metrics"]["strategy"]["full"]
    bench = sma["metrics"]["benchmark"]["full"]
    rs, rb = sma["metrics"]["relative"]["full"], bh["metrics"]["relative"]["full"]
    cfg = sma["config"]
    rows = [
        ("Período", f"{cfg['start_date']} a {cfg['end_date']}", None, None),
        ("Anos / observações", f"{_num(ms['years'], 2)} / {ms['observations']}", f"{_num(mb['years'], 2)} / {mb['observations']}",
         f"{_num(bench['years'], 2)} / {bench['observations']}"),
        ("Patrimônio final (USD)", _num(ms["final_equity"]), _num(mb["final_equity"]), _num(bench["final_equity"])),
        ("Retorno total", _pct(ms["total_return"]), _pct(mb["total_return"]), _pct(bench["total_return"])),
        ("CAGR", _pct(ms["cagr"]), _pct(mb["cagr"]), _pct(bench["cagr"])),
        ("Volatilidade anualizada", _pct(ms["annualized_volatility"]), _pct(mb["annualized_volatility"]),
         _pct(bench.get("annualized_volatility"))),
        ("Sharpe (taxa livre de risco 0)", _num(ms["sharpe"]), _num(mb["sharpe"]), _num(bench["sharpe"])),
        ("Sortino", _num(ms["sortino"]), _num(mb["sortino"]), _num(bench["sortino"])),
        ("Drawdown máximo", _pct(ms["max_drawdown"]), _pct(mb["max_drawdown"]), _pct(bench["max_drawdown"])),
        ("Calmar", _num(ms["calmar"]), _num(mb["calmar"]), _num(bench["calmar"])),
        ("Giro anualizado (x o patrimônio)", _num(ms["annual_turnover"]), _num(mb["annual_turnover"]), "—"),
        ("Operações (trades fechados)", _int(ms["number_of_trades"]), _int(mb["number_of_trades"]), "—"),
        ("Ordens executadas", _int(ms["number_of_orders"]), _int(mb["number_of_orders"]), "—"),
        ("Comissão total (USD)", _num(ms["total_commission"]), _num(mb["total_commission"]), "—"),
        ("Slippage total (USD)", _num(ms["total_slippage"]), _num(mb["total_slippage"]), "—"),
        ("Tempo no mercado", _pct(ms["time_in_market"]), _pct(mb["time_in_market"]), "—"),
        ("Beta contra DEMOIDX", _num(rs["beta"]), _num(rb["beta"]), "—"),
        ("Alfa anualizado contra DEMOIDX", _pct(rs["alpha"]), _pct(rb["alpha"]), "—"),
        ("Tracking error", _pct(rs["tracking_error"]), _pct(rb["tracking_error"]), "—"),
        ("Information ratio", _num(rs["information_ratio"]), _num(rb["information_ratio"]), "—"),
    ]
    lines = [
        "# Resultado do backtest de demonstração", "",
        "> **Números de demonstração sobre dados sintéticos.** Os ativos (`DEMOA`..`DEMOD`) e o benchmark (`DEMOIDX`) são "
        "fictícios, gerados com semente fixa (`examples/demo/generate_demo_data.py`). Nada abaixo descreve um mercado real "
        "nem o desempenho esperado de uma estratégia: o objetivo é mostrar o fluxo (importar, rodar, reproduzir) e o formato "
        "dos resultados.", "",
        "Gerado por `examples/demo/run_demo.py` contra a API da plataforma "
        f"(app {health['app_version']}, motor {health['engine_version']}). Os valores exatos, como a API os devolve, estão em "
        "`docs/demo_results.json`; a tabela abaixo é arredondada. Executar o script de novo a partir de um banco limpo "
        "reproduz o mesmo `config_hash`, o mesmo `dataset_hash` e as mesmas métricas.", "",
        "## Configuração", "",
        f"- Ativos: {', '.join(cfg['assets'])} (pesos iguais); benchmark: {cfg['benchmark']}; moeda {cfg['currency']}; "
        f"capital inicial {_int(cfg['initial_capital'])}.",
        f"- Período: {cfg['start_date']} a {cfg['end_date']}, barras diárias (dias úteis, sem calendário de feriados).",
        f"- Execução: `{cfg['execution']}` (sinal no fechamento de T, ordem no abertura de T+1); ações inteiras; "
        f"alavancagem máxima {cfg['max_leverage']}; só comprado.",
        f"- Custos: comissão {_pct(cfg['commission'])} do valor negociado, slippage {_pct(cfg['slippage'])} por execução, "
        f"taxa fixa {cfg['fixed_fee']}.",
        "- Estratégia 1: `SMA_CROSSOVER` com `fast_period=20`, `slow_period=50` (comprado quando a média de 20 dias está "
        "acima da de 50; zerado quando abaixo; sem sinal nas 50 primeiras barras). Estratégia 2: `BUY_AND_HOLD` "
        "(comprado e parado desde a primeira barra negociável).",
        "- Taxa livre de risco: 0 (nenhuma série de juros foi configurada); a plataforma avisa isso no backtest "
        "(`risk_free_zero`).", "",
        "## Métricas (amostra completa)", "",
        f"| Métrica | {BACKTESTS[0]['short']} | {BACKTESTS[1]['short']} | Benchmark {BENCHMARK} |",
        "|---|---:|---:|---:|",
    ]
    for name, a, b, c in rows:
        if b is None:
            lines.append(f"| {name} | {a} | {a} | {a} |")
        else:
            lines.append(f"| {name} | {a} | {b} | {c} |")
    lines += ["", "O benchmark é a série do índice fictício, sem custos nem rebalanceamento. \"Operações\" conta só trades "
                  "FECHADOS: no buy and hold as quatro posições seguem abertas no fim do período, por isso 0.", "",
              "## Reprodução", "",
              "| | SMA 20/50 | Buy and hold |", "|---|---|---|",
              f"| `config_hash` | `{sma['config_hash']}` | `{bh['config_hash']}` |",
              f"| `dataset_hash` | `{sma['dataset_hash']}` | `{bh['dataset_hash']}` |",
              f"| motor / regras de execução | {sma['engine_version']} / {sma['execution_rules_version']} | "
              f"{bh['engine_version']} / {bh['execution_rules_version']} |",
              f"| estratégia (versão) | {sma['strategy']['code']} {sma['strategy']['version']} | "
              f"{bh['strategy']['code']} {bh['strategy']['version']} |", "",
              "## Gráficos", "",
              "Extraídos do relatório HTML do servidor (`GET /backtests/{id}/report`) e tornados autossuficientes.", "",
              "![SMA 20/50: patrimônio](img/demo_sma_crossover_equity.svg)", "",
              "![SMA 20/50: drawdown](img/demo_sma_crossover_drawdown.svg)", "",
              "![Buy and hold: patrimônio](img/demo_buy_and_hold_equity.svg)", "",
              "![Buy and hold: drawdown](img/demo_buy_and_hold_drawdown.svg)", ""]
    return "\n".join(lines)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))        # LF, UTF-8, regardless of the platform


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--api", default=os.environ.get("LMF_API_URL", DEFAULT_API),
                    help=f"URL base da API (padrão: $LMF_API_URL ou {DEFAULT_API})")
    ap.add_argument("--out", type=Path, default=REPO, help="raiz onde docs/ é escrita (padrão: raiz do repositório)")
    args = ap.parse_args()
    api = args.api

    health = get_json(api, "/health")
    print(f"API {api}: app {health['app_version']}, motor {health['engine_version']}")
    print("Aviso: números de demonstração sobre dados SINTÉTICOS; não dizem nada sobre mercados reais.\n")

    print("1) Importando os CSVs sintéticos (POST /data/import/structured)")
    imports = import_csvs(api)

    records, charts = [], {}
    print("\n2) Rodando os backtests (POST /backtests)")
    for spec in BACKTESTS:
        status, raw = call(api, "POST", "/backtests", json.dumps(spec["config"]).encode("utf-8"), "application/json")
        bt_id = json.loads(raw)["id"]
        bt = get_json(api, f"/backtests/{bt_id}")                 # what was stored
        rec = snapshot(bt)
        records.append(rec)
        report = call(api, "GET", f"/backtests/{bt_id}/report")[1].decode("utf-8")
        for kind, svg in standalone_svgs(report, spec["label"], BENCHMARK).items():
            charts[f"img/demo_{spec['key']}_{kind}.svg"] = svg
        h = bt["headline"]
        print(f"  {spec['label']:<22} id={bt_id}\n    config_hash={bt['config_hash']}\n    "
              f"retorno total {_pct(h['total_return'])}, CAGR {_pct(h['cagr'])}, vol {_pct(h['annualized_volatility'])}, "
              f"Sharpe {_num(h['sharpe'])}, drawdown máx. {_pct(h['max_drawdown'])}, trades {h['number_of_trades']}")

    print("\n3) Escrevendo os resultados")
    results = {"aviso": DISCLAIMER, "gerado_por": "examples/demo/run_demo.py",
               "api": {"app_version": health["app_version"], "engine_version": health["engine_version"]},
               "importacao": {"venue_ficticia": VENUE, "fuso": TIMEZONE, "origem": SOURCE, "arquivos": [
                   {k: r[k] for k in ("listing", "sha256", "rows_in_file", "first", "last")} for r in imports]},
               "backtests": records}
    docs = args.out / "docs"
    json_text = json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    write(docs / "demo_results.json", json_text)
    write(docs / "demo_results.md", results_markdown(health, records))
    for rel, svg in charts.items():
        write(docs / rel, svg)
    for rel in ["demo_results.json", "demo_results.md", *sorted(charts)]:
        print(f"  docs/{rel}")
    print(f"\nsha256 de docs/demo_results.json: {hashlib.sha256(json_text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ApiError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        sys.exit(1)
