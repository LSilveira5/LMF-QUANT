# Resultado do backtest de demonstração

> **Números de demonstração sobre dados sintéticos.** Os ativos (`DEMOA`..`DEMOD`) e o benchmark (`DEMOIDX`) são fictícios, gerados com semente fixa (`examples/demo/generate_demo_data.py`). Nada abaixo descreve um mercado real nem o desempenho esperado de uma estratégia: o objetivo é mostrar o fluxo (importar, rodar, reproduzir) e o formato dos resultados.

Gerado por `examples/demo/run_demo.py` contra a API da plataforma (app 0.1.0, motor 0.18.0). Os valores exatos, como a API os devolve, estão em `docs/demo_results.json`; a tabela abaixo é arredondada. Executar o script de novo a partir de um banco limpo reproduz o mesmo `config_hash`, o mesmo `dataset_hash` e as mesmas métricas.

## Configuração

- Ativos: DEMOA, DEMOB, DEMOC, DEMOD (pesos iguais); benchmark: DEMOIDX; moeda USD; capital inicial 100.000.
- Período: 2023-01-02 a 2024-12-31, barras diárias (dias úteis, sem calendário de feriados).
- Execução: `next_open` (sinal no fechamento de T, ordem no abertura de T+1); ações inteiras; alavancagem máxima 1.0; só comprado.
- Custos: comissão 0,10% do valor negociado, slippage 0,05% por execução, taxa fixa 0.0.
- Estratégia 1: `SMA_CROSSOVER` com `fast_period=20`, `slow_period=50` (comprado quando a média de 20 dias está acima da de 50; zerado quando abaixo; sem sinal nas 50 primeiras barras). Estratégia 2: `BUY_AND_HOLD` (comprado e parado desde a primeira barra negociável).
- Taxa livre de risco: 0 (nenhuma série de juros foi configurada); a plataforma avisa isso no backtest (`risk_free_zero`).

## Métricas (amostra completa)

| Métrica | SMA 20/50 | Buy and hold | Benchmark DEMOIDX |
|---|---:|---:|---:|
| Período | 2023-01-02 a 2024-12-31 | 2023-01-02 a 2024-12-31 | 2023-01-02 a 2024-12-31 |
| Anos / observações | 2,00 / 521 | 2,00 / 521 | 2,00 / 521 |
| Patrimônio final (USD) | 108.485,86 | 118.632,63 | 110.167,48 |
| Retorno total | 8,49% | 18,63% | 10,17% |
| CAGR | 4,17% | 8,94% | 4,97% |
| Volatilidade anualizada | 13,10% | 19,59% | 18,11% |
| Sharpe (taxa livre de risco 0) | 0,37 | 0,52 | 0,35 |
| Sortino | 0,56 | 0,75 | 0,51 |
| Drawdown máximo | -14,47% | -24,48% | -20,12% |
| Calmar | 0,29 | 0,37 | 0,25 |
| Giro anualizado (x o patrimônio) | 5,66 | 0,50 | — |
| Operações (trades fechados) | 21 | 0 | — |
| Ordens executadas | 92 | 4 | — |
| Comissão total (USD) | 1.070,78 | 99,81 | — |
| Slippage total (USD) | 535,38 | 49,88 | — |
| Tempo no mercado | 72,03% | 99,81% | — |
| Beta contra DEMOIDX | 0,48 | 0,96 | — |
| Alfa anualizado contra DEMOIDX | 1,73% | 4,14% | — |
| Tracking error | 13,47% | 9,19% | — |
| Information ratio | -0,11 | 0,42 | — |

O benchmark é a série do índice fictício, sem custos nem rebalanceamento. "Operações" conta só trades FECHADOS: no buy and hold as quatro posições seguem abertas no fim do período, por isso 0.

## Reprodução

| | SMA 20/50 | Buy and hold |
|---|---|---|
| `config_hash` | `237fbe3e05a0f186a7e60bd0743022399908aa37ef6db4bbc65d194b4005a599` | `68fc23307d91e66361ffc97a6be6696e60ff2633b731790401d1164265d7867c` |
| `dataset_hash` | `9af9b37416d866344667d37e3561a0c2c054519aa4427c45a892392f2a563e12` | `9af9b37416d866344667d37e3561a0c2c054519aa4427c45a892392f2a563e12` |
| motor / regras de execução | 0.18.0 / rules_v12 | 0.18.0 / rules_v12 |
| estratégia (versão) | SMA_CROSSOVER 1.0.0 | BUY_AND_HOLD 1.0.0 |

## Gráficos

Extraídos do relatório HTML do servidor (`GET /backtests/{id}/report`) e tornados autossuficientes.

![SMA 20/50: patrimônio](img/demo_sma_crossover_equity.svg)

![SMA 20/50: drawdown](img/demo_sma_crossover_drawdown.svg)

![Buy and hold: patrimônio](img/demo_buy_and_hold_equity.svg)

![Buy and hold: drawdown](img/demo_buy_and_hold_drawdown.svg)
