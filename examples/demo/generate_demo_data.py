"""Gera os CSVs SINTÉTICOS do exemplo de demonstração (examples/demo/data/).

Nada aqui vem de mercado: os preços são simulados com uma semente fixa, e os tickers são fictícios.
Só a biblioteca padrão do Python (3.10+) é usada; rodar de novo produz exatamente os mesmos arquivos.

Modelo (por dia útil, segunda a sexta, sem calendário de feriados):

* fator de mercado: retorno log r_m ~ Normal(MU_M, SIGMA_M);
* cada ativo i: r_i = ALPHA_i + BETA_i * r_m + e_i, com e_i ~ Normal(0, SIGMA_I);
* benchmark DEMOIDX: segue só o fator de mercado (r = r_m);
* fechamento C_t = C_{t-1} * exp(r_t); abertura O_t = C_{t-1} * exp(g_t), g_t ~ Normal(0, 0,3 * sigma do ativo);
* máxima/mínima: max/min(O_t, C_t) multiplicado por exp(|Normal(0, 0,5 * sigma)|) para cima / para baixo;
* volume: lognormal em torno de VOLUME_BASE do ativo; preços com 2 casas decimais.

Uso:  python generate_demo_data.py [--out DIRETORIO]   (padrão: ./data ao lado deste arquivo)
"""

from __future__ import annotations

import argparse
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20240101
START = date(2023, 1, 2)
END = date(2024, 12, 31)
MU_M, SIGMA_M = 0.0003, 0.011

# ticker fictício -> (preço inicial, alpha diário, beta, sigma idiossincrático diário, volume base)
ASSETS = {
    "DEMOA": (25.00, 0.00010, 1.10, 0.012, 1_500_000),
    "DEMOB": (48.00, 0.00000, 0.80, 0.010, 900_000),
    "DEMOC": (12.50, -0.00005, 1.40, 0.018, 3_000_000),
    "DEMOD": (90.00, 0.00015, 0.60, 0.008, 400_000),
}
BENCHMARK = ("DEMOIDX", 100.00, 5_000_000)   # (ticker fictício, preço inicial, volume base): um "fundo de índice" fictício


def weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def bars(rng: random.Random, closes_r: list[float], first: float, sigma: float, volume_base: int) -> list[tuple]:
    rows, prev = [], first
    for r in closes_r:
        close = prev * math.exp(r)
        open_ = prev * math.exp(rng.gauss(0.0, 0.3 * sigma))
        high = max(open_, close) * math.exp(abs(rng.gauss(0.0, 0.5 * sigma)))
        low = min(open_, close) * math.exp(-abs(rng.gauss(0.0, 0.5 * sigma)))
        volume = int(volume_base * math.exp(rng.gauss(0.0, 0.35))) if volume_base else 0
        o, h, lo, c = (round(x, 2) for x in (open_, high, low, close))
        rows.append((o, max(h, o, c), min(lo, o, c), c, volume))
        prev = close
    return rows


def write_csv(path: Path, days: list[date], rows: list[tuple]) -> None:
    lines = ["Date,Open,High,Low,Close,Volume"]
    lines += [f"{d.isoformat()},{o:.2f},{h:.2f},{lo:.2f},{c:.2f},{v}" for d, (o, h, lo, c, v) in zip(days, rows)]
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def generate(out: Path) -> list[Path]:
    rng = random.Random(SEED)
    days = weekdays(START, END)
    market = [rng.gauss(MU_M, SIGMA_M) for _ in days]
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for ticker, (first, alpha, beta, sigma, vol) in ASSETS.items():
        rets = [alpha + beta * m + rng.gauss(0.0, sigma) for m in market]
        total_sigma = math.sqrt((beta * SIGMA_M) ** 2 + sigma ** 2)
        path = out / f"{ticker}.csv"
        write_csv(path, days, bars(rng, rets, first, total_sigma, vol))
        written.append(path)
    ticker, first, vol = BENCHMARK
    path = out / f"{ticker}.csv"
    write_csv(path, days, bars(rng, market, first, SIGMA_M, vol))
    written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    args = ap.parse_args()
    for p in generate(args.out):
        print(p)


if __name__ == "__main__":
    main()
