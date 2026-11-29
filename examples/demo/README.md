# Dados de demonstração (sintéticos)

Os arquivos em `data/` são **sintéticos**: foram gerados por `generate_demo_data.py`, com semente fixa, e não vêm de
nenhuma fonte de mercado. Os tickers (`DEMOA`, `DEMOB`, `DEMOC`, `DEMOD` e o benchmark `DEMOIDX`) são fictícios e não
correspondem a nenhum ativo real. Não use estes números como informação sobre qualquer mercado.

## Como foram gerados

```
python generate_demo_data.py            # reescreve data/*.csv (só biblioteca padrão, Python 3.10+)
python generate_demo_data.py --out /tmp/demo
```

- semente: `SEED = 20240101` (`random.Random`, biblioteca padrão); rodar de novo produz os mesmos bytes;
- período: 2023-01-02 a 2024-12-31, todos os dias de segunda a sexta (522 pregões), **sem calendário de feriados**;
- modelo: um fator de mercado com retorno log diário Normal(0,03%; 1,1%). Cada ativo tem
  `r = alpha + beta * r_mercado + ruído Normal(0, sigma)` com parâmetros próprios (ver `ASSETS` no script);
  `DEMOIDX` segue só o fator de mercado. Abertura, máxima e mínima são perturbações do fechamento; o volume é
  lognormal em torno de um valor base;
- preços com 2 casas decimais, separador `,`, ponto decimal.

## Formato

O formato aceito pela importação de CSV da plataforma (`POST /data/import`, tela **Market Data → Importar CSV**):

```
Date,Open,High,Low,Close,Volume
2023-01-02,25.10,25.71,25.05,25.39,2148648
```

Ao importar, a plataforma pede bolsa (MIC), moeda, tipo e a **origem do arquivo**; para estes arquivos a origem é
"dados sintéticos de examples/demo (generate_demo_data.py, semente 20240101)". Como as datas seguem só os dias de
segunda a sexta, uma bolsa com calendário de feriados vai apontar as datas de feriado no relatório de qualidade.

## Rodar a demonstração

`run_demo.py` (só biblioteca padrão) faz o fluxo inteiro contra uma plataforma já de pé
(`docker compose --profile full up -d --build`): importa os cinco CSVs por `POST /data/import/structured` (bolsa fictícia
`XDEM`, fuso UTC declarado, USD, tipo `STOCK`; importar de novo não grava nada), roda dois backtests por `POST /backtests`
sobre `DEMOA`..`DEMOD` contra `DEMOIDX` e escreve os resultados em `docs/`.

```
python examples/demo/run_demo.py --api http://127.0.0.1:8000      # ou defina LMF_API_URL
```

- `SMA_CROSSOVER` 20/50 (só comprado) e `BUY_AND_HOLD`, pesos iguais, capital 100.000 USD, execução no abertura de T+1,
  comissão 0,10%, slippage 0,05%, ações inteiras, 2023-01-02 a 2024-12-31;
- saída: `docs/demo_results.json` (configuração, hashes, versões e métricas como a API devolve), `docs/demo_results.md`
  (tabela), `docs/img/*.svg` (patrimônio e drawdown, extraídos de `GET /backtests/{id}/report`) e, como exemplo do que o
  script imprime, `docs/demo_example_output.txt`;
- a pasta de saída é a raiz do repositório (`--out` muda); a cada execução a plataforma ganha dois backtests novos;
- a partir de um banco limpo, execuções repetidas produzem o mesmo `config_hash`, o mesmo `dataset_hash` e o mesmo
  `docs/demo_results.json` byte a byte.

**São números de demonstração sobre dados sintéticos**: não descrevem nenhum mercado real nem o desempenho esperado de
qualquer estratégia.
