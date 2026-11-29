# API REST

Documentação interativa gerada automaticamente: **http://localhost:8000/docs** (Swagger) e
`/redoc`. Pelo frontend, a mesma API fica em `/api/*`.

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | status + versões de app e engine |
| GET | `/dashboard` | backtests e experimentos recentes, contas paper, tarefas ativas/falhas, frescor dos dados (ativos e séries atrasados) |
| GET | `/metrics/definitions` | fórmula, unidade, anualização e notas de cada métrica + `ppy` por frequência |
| GET | `/providers` | providers cadastrados, capacidades e limitações |
| GET | `/providers/{code}/capabilities` | frequências e histórico máximo |
| GET | `/benchmarks` | ativos e séries de taxa utilizáveis como benchmark |
| GET | `/assets` · `/assets/{symbol}` | ativos (B4.2b: `synthetic` = `{kind, indexer, rate_label, issue_date, maturity}` num instrumento sintético, `null` nos demais) |
| POST | `/assets` | cadastra ativo; metadados vêm do provider, que precisa confirmar o ticker. Instrumento já cadastrado → vira fonte do existente (200, `merged: true`) |
| POST | `/securities` | `{isin?, name?, domicile_country?, fund_currency?, classification?, classification_source?, source}` → cria ou devolve a security do ISIN (nunca duplica) |
| GET | `/securities/{id}` · `/securities/by-isin/{isin}?as_of=` | security, termos de fundo (atuais e histórico), outras classes do mesmo fundo, listings |
| POST | `/securities/{id}/fund-terms` | `{valid_from, source, fund_group?, issuer?, fund_manager?, benchmark?, ucits?, distribution_policy? (ACC/DIST), distribution_frequency?, replication_method? (PHYSICAL_FULL/PHYSICAL_SAMPLING/SYNTHETIC/OTHER), expense_ratio? (fração a.a.)}` |
| GET | `/commodities` | commodities spot disponíveis (fonte, unidade, licença) e as DATA NOT AVAILABLE, com o motivo |
| POST | `/commodities/{code}/listing?provider=` | cria a listing spot (venue OTCSPOT, barras só de fechamento); código sem fonte → 422 DATA NOT AVAILABLE |
| POST | `/futures/contracts` | `{underlying, contract_code, venue, currency, contract_month, last_trade_date, expiration, first_notice_date?, multiplier, multiplier_unit, quote_unit, settlement_type?, instrument_type, source}` |
| GET | `/futures/{underlying}?venue=` | cadeia de contratos com os termos |
| POST | `/futures/continuous/preview` | `{spec: {underlying, venue, roll_rule, roll_days, roll_reference, price_adjustment}, start_date, end_date}` → rolagens e série (contrato mantido, fechamento real e ajustado) |
| POST | `/listings` | `{ticker, venue (MIC), currency, instrument_type, security_id? \| isin?, name?, source}` → listing sem preços (preços via `/data/import/structured`) |
| GET | `/assets/{symbol}/identity?as_of=` | identidade da listing: security (ISIN, domicílio, moeda do fundo, classificação + fonte), venue, calendário, moeda de negociação, `price_scale`, histórico de identificadores, outras listings da security, símbolos de provider. `symbol` aceita TICKER, TICKER:MIC ou ticker antigo; ticker ambíguo → 422 |
| GET | `/assets/{symbol}/crosscheck?start_date=&end_date=` | dupla checagem entre a fonte primária e as secundárias (baixa o que faltar) |
| PATCH | `/assets/{symbol}` | corrige metadados (nome, classe, mercado, listagem/deslistagem, benchmark) |
| POST | `/data/ingest` | baixa o período faltante + relatório de qualidade |
| POST | `/data/import` | multipart: CSV `Date,Open,High,Low,Close,Volume` → ativo `csv` (grava o SHA-256 e a cópia do arquivo) |
| POST | `/data/import/structured` | multipart: `file`, `ticker`, `venue` (MIC), `currency`, `instrument_type`, `source` (origem, obrigatória), `spec` (JSON: mapeamento de colunas, `date_format`, `timezone`, `delimiter`, `decimal`, `prices_split_adjusted`) → listing `TICKER:VENUE` com linhagem por SHA-256; sobreposição divergente → 422 |
| GET | `/data/prices/{symbol}` | barras armazenadas (+ `tr_close`, série de retorno total) |
| GET | `/data/quality/{symbol}` | relatório de qualidade; inclui `profile` (equity, crypto, future, generic), `checks`, `negative_volume`, `gaps`/`longest_gap`, `missing_weekend_days` (cripto), `bars_after_last_trade`/`last_trade_date`/`multiplier` (futuro) |
| GET | `/strategies` · `/strategies/{code}` | estratégias com JSON Schema dos parâmetros (`RULE_BUILDER`: só as 8 chaves da árvore, ver *Estratégia RULE_BUILDER*) |
| POST | `/strategies/rules/validate` | corpo = uma árvore de regras (gramática v1) → `{ok, interpreter, errors, warnings, warmup, warmup_max, definition_hash, canonical, free_parameters, indicator_calls}`; somente leitura, sem banco (ver *Estratégia RULE_BUILDER*) |
| GET | `/indicators` | catálogo da biblioteca de indicadores (somente leitura, sem banco): fórmula, JSON Schema dos parâmetros, entradas, saídas com classe de invariância, comportamento aditivo e aquecimento (ver *Catálogo de indicadores*) |
| GET | `/strategy-definitions?include_archived=false` | biblioteca de estratégias salvas do construtor (B4.1.3b): uma linha por estratégia (a versão mais recente), mais nova primeiro (ver *Biblioteca de estratégias*) |
| GET | `/strategy-definitions/{key}` · `/{key}/versions/{version}` · `/by-hash/{definition_hash}` | histórico de versões; uma versão com a árvore canônica; estratégias salvas cuja árvore tem aquele `definition_hash` |
| POST | `/strategy-definitions` · `/strategy-definitions/{key}/versions` | cria a estratégia (versão 1, 201) / nova versão (201; 200 sem gravar nada se a árvore, o nome e a descrição são os da última) |
| POST | `/strategy-definitions/{key}/archive` · `/unarchive` | arquiva / desarquiva todas as versões da estratégia (200, resumo). Não há DELETE nem edição de versão gravada |
| POST | `/backtests` | executa e persiste (corpo = configuração completa). **Síncrono** (201): para scripts e outros consumidores; a interface usa `POST /jobs` com `kind: "backtest"` (ver *Backtest como job*) |
| GET | `/backtests` | lista com métricas principais |
| GET | `/backtests/{id}` | config, dados usados, avisos, métricas |
| GET | `/backtests/{id}/performance` | métricas + séries para gráficos (patrimônio, drawdown, mensal, móveis, histograma) |
| GET | `/backtests/{id}/risk` | métricas de risco, drawdowns, relativas (beta, TE, IR) e `risk_report` (atribuição ex-post, ex-ante, fatores; engine ≥ 0.5.0) |
| GET | `/backtests/{id}/fixed-income-risk?on=` | duration, convexidade, DV01, key rates e exposição à curva das posições em renda fixa na data (padrão: última barra) |
| POST | `/risk/fixed-income` | `{holdings: {símbolo: valor de mercado}, valuation_date}` → o mesmo, sem backtest |
| GET | `/backtests/{id}/timeseries` · `/trades` · `/orders` | dados brutos |
| GET | `/backtests/{id}/exposure?by=` | B4.2a: exposição bruta / líquida (comprada / vendida) por barra por classe, moeda, país da listagem e — só com dado ponto-no-tempo — setor; a soma dos grupos é a exposição gravada do backtest; caixa à parte (ver *Pesquisa de carteira*) |
| GET | `/backtests/{id}/costs` | B4.2a: comissão, slippage e rolagem por data de rebalanceamento e no total, giro, nº de ordens, carrego e imposto gravados, cost drag (definição e limites no payload), conciliados com os totais gravados |
| GET | `/backtests/{id}/orders/page?offset=&limit=&sort=&order=&symbol=` | B4.2a: ordens gravadas paginadas no servidor, ordenáveis e filtráveis por símbolo (`/orders` inalterado) |
| POST | `/backtests/{id}/rerun` | reexecuta e compara config/dados/métricas; `engine_version` {original, rerun} e `engine_version_identical`; erros graves de dado só avisam |
| POST | `/backtests/compare` | `{ids, sample}` → métricas lado a lado (sem ranking); `comparability` (B4.1.5, aditivo): o mesmo veredito de `/backtests/comparison` |
| POST | `/backtests/comparison` | `{ids}` (2 a 10, distintos) → comparabilidade dimensão a dimensão (estratégia / dado / execução), séries na janela comum, métricas, operações e estabilidade por subperíodo. Somente leitura, sem ranking (ver *Comparação de backtests*) |
| POST | `/comparison/unified` | B4.4 U1: `{items: [{kind: "backtest", id} \| {kind: "study_cell", study_id, index}]}` (2 a 10) → comparabilidade (as mesmas classes), diff de configuração valor a valor, métricas gravadas e séries; somente leitura, sem ranking (ver *Comparação unificada e relatório HTML*) |
| GET | `/backtests/{id}/export?format=json\|csv\|xlsx` | exportação |
| DELETE | `/backtests/{id}` | apaga |
| GET | `/search?q=` | busca unificada: ativos, títulos, séries (incl. catálogos dos providers), curvas; aliases (US10Y → FRED:DGS10) |
| GET | `/data-sources` | providers (chave, configurado) + datasets com cobertura, última coleta e qualidade |
| GET · POST | `/series` | catálogo (`?search=`, `?category=`) · registrar série de um provider |
| GET | `/series/{code}` · `/series/{code}/observations` | metadados + linhagem · observações + qualidade |
| GET · POST | `/fixed-income` | títulos (`?indexer=&active=&search=&synthetic=`; cada linha traz `rate_label`, `synthetic`, `price_kind` = market_quotes \| model \| synthetic_accrual \| none) · cadastrar título pelos termos: `indexer` = `PRE` (prefixado; `issue_yield_pct` liga a marcação pela curva) \| `CDI` (`cdi_mode` = `percent` + `cdi_pct` → "110% do CDI", ou `spread` + `spread_pct` → "CDI + 1,50% a.a.") \| `IPCA` (`spread_pct` = juro real → "IPCA + 6,00% a.a."). CDI/IPCA: título **sintético** bullet (tipos `CDB_CDI`, `LCI_CDI`, `LCA_CDI`, `DEBENTURE_CDI`, `*_IPCA` ou `CORPORATE_BOND`), exige `issue_date`, vencimento em dia útil, BRL, sem cupom e sem `issue_yield_pct` (422 caso contrário); a resposta traz `marking` (barras, `matured`, projeção máxima, `stopped`). B4.2b: tipos de **índice de taxa** `SYNTHETIC_CDI` \| `SYNTHETIC_IPCA` \| `SYNTHETIC_PRE` com `category: "synthetic"` (obrigatória com eles, recusada nos demais); `SYNTHETIC_PRE` = prefixado acumulado por contrato, taxa em `issue_yield_pct` (-20, 100) → "12,00% a.a.", `marking.index = null` (ver "Ativos sintéticos e emenda de histórico") |
| POST | `/fixed-income/{symbol}/mark` | recalcula a série de modelo: curva + Z-spread fixo (PRE) ou acúmulo point-in-time do índice publicado (sintéticos CDI/IPCA; baixa a parte não coberta da série do BCB) |
| POST | `/fixed-income/tesouro/sync` | baixa o histórico oficial do Tesouro Direto |
| GET | `/fixed-income/{symbol}` · `/quotes` · `/schedule` | termos, fluxos e analytics na última taxa · cotações · cronograma |
| POST | `/fixed-income/{symbol}/price` | calculadora taxa ↔ preço (duration, convexidade, DV01, cenários) |
| GET | `/yield-curves` · `/yield-curves/{code}?on=` · `/{code}/history` | curvas, pontos, vértices padrão, forwards, histórico de vértice |
| POST | `/yield-curves/sync` | reconstrói curvas BR e baixa a curva par dos EUA |
| GET | `/fx?base=&quote=&start_date=&end_date=` · `/fx/routes` | câmbio com linhagem · rotas diretas (com `fixing_time_utc`) e rotas de stablecoin (`stablecoin_direct`) |
| POST | `/experiments` | `{name, notes?, spec: {universe?, config, study}, run}` → cria e enfileira; `study.type` ∈ backtest, sensitivity, walk_forward, monte_carlo |
| GET | `/experiments` · `/experiments/{id}` | lista · especificação, resultados, valores resolvidos, snapshot, job, veredito de reprodução |
| POST | `/experiments/{id}/run` | reexecuta um experimento em rascunho, falho ou cancelado |
| POST | `/experiments/{id}/reproduce` | `{mode: snapshot\|live}` → novo experimento com o veredito ao terminar |
| POST | `/experiments/compare` | `{ids}` → configuração, metodologia, dados, métricas e robustez lado a lado (sem ranking) |
| GET | `/dataset-snapshots/{id}` | manifesto completo do snapshot e `methodology` (calendário e fuso original por listing; metodologia e rolagens dos futuros contínuos) |
| POST · GET | `/paper/accounts` | `{name, config}` (config de backtest com `price_adjustment = cash_income`) → conta paper · lista |
| GET · PATCH · DELETE | `/paper/accounts/{id}` | conta com posições e ordens pendentes · `{status: active\|paused\|closed}` · apaga |
| POST | `/paper/accounts/{id}/advance` | `{until?}` → processa os pregões completos desde o último (também job `paper_advance`) |
| POST | `/paper/accounts/{id}/orders` · `/orders/{oid}/cancel` | ordem manual `{symbol, quantity (±), limit?, tif: DAY\|GTC}` · cancela pendente |
| GET | `/paper/accounts/{id}/orders` · `/fills` · `/events?type=` · `/nav` | projeções e log de eventos |
| POST | `/paper/accounts/{id}/reconcile` | log × estado, identidade do NAV, paper × backtest, preços × dados atuais |
| — | paper multiativo (P7, aditivo) | `POST /paper/accounts` aceita renda fixa (Tesouro Direto, modelo, sintético), contratos futuros e ativos em outra moeda (modelo `multi_asset_v1`, gravado no `account_created`); 422 para futuros contínuos e para bandas de desvio com ativo resgatado dentro da conta · contas: `paper_model` (`equity_v0` \| `multi_asset_v1`) · detalhe: `instruments` `{símbolo: {kind, unit, currency, multiplier, margined, executable_quotes, maturity, last_trade_date, label, name}}`; posição + `kind, unit, currency, multiplier, margined, market_value, notional` (`value` = exposição, nocional em futuros) · eventos novos `coupon`, `variation_margin`, `redemption`, `halted`; `fill` + `multiplier, margined, forced` (docs/PAPER_TRADING.md) |
| POST | `/jobs` | `{kind, name?, request_id?, params}` (+ cabeçalho opcional `Idempotency-Key`) → 202 (`deduplicated`: true quando devolve o job de uma chave repetida; 409 se a chave já foi usada com outros parâmetros); `kind` ∈ sensitivity, walk_forward, backtest, tesouro_sync, curves_sync, twse_archive, crosscheck, b3_register (`{start_year, end_year, bdi: ["02"], min_sessions}`), strategy_comparison (`{name?, config, strategies}`, ver *Estudo N estratégias*), allocator_comparison (`{name?, config, methods}`, ver *Estudo N métodos de alocação*), cost_sensitivity (`{name?, config, commissions, slippages, metric?}`, ver *Robustez*), delay_sensitivity (V12: `{name?, config, delays, metric?}`, ver *Estudo atraso de execução*) |
| POST | `/universes/attributes` | multipart CSV `symbol,attribute,valid_from,value[,source,valid_to,available_at,availability_evidence,source_kind,note,value_type]` + `source` → atributos ponto-no-tempo (tudo ou nada) |
| GET | `/universes/attributes[?symbol=]` | resumo por atributo (com `pit_status` `pit`/`partial`/`not_pit` e `availability` por status, rules_v10) · valores de um ativo |
| GET | `/universes/attributes/history?symbol=[&attribute=]` | todas as versões: disponibilidade, procedência e correções |
| POST | `/universes/memberships/{code}` | multipart CSV `symbol,start_date,end_date[,source]` → substitui o conjunto |
| GET | `/universes/memberships` · `/universes/memberships/{code}` | conjuntos · linhas |
| GET | `/jobs` · `/jobs/{id}` | status (`queued`, `running`, `succeeded`, `failed`, `cancelled`), progresso, mensagem, resultado (ids criados), erro (texto) e `error_detail` (falha estruturada, ver Erros) |
| GET | `/jobs/schedule` | agenda diária do worker: por tarefa horário (UTC), `next_run`, `last_run` (job, status, erro); jobs agendados têm `origin: "schedule"`. B4.4, modo `jwt`: jobs agendados não têm dono, então `last_run` só aparece para `LMF_AUTH_LEGACY_ACCOUNT`; as demais contas veem a agenda e `next_run`, com `last_run` vazio (como se nunca tivesse rodado) |
| POST | `/jobs/{id}/cancel` | cancela: um job na fila é cancelado na hora; um em execução para na próxima verificação (backtest: antes de cada carga de ativo e após o motor, antes do commit; nunca grava backtest parcial) |
| POST | `/research/sensitivity` | `{config, grid: {param: [valores]}, metric}` → grade + diagnósticos (estudo salvo). Síncrono: até `LMF_RESEARCH_SYNC_MAX_CELLS` (400) combinações e `LMF_RESEARCH_SYNC_MAX_SECONDS` (240 s; acima disso 504 e nada é salvo); estudos maiores: `POST /jobs` |
| POST | `/research/factor` | `{name?, config, study: {score: {factors, winsorize, standardize, neutralize_groups, neutralize_against, missing, min_assets}, quantiles, rebalance}}` → IC, quantis, long-short, Fama-MacBeth (estudo salvo, kind `factor`) |
| POST | `/research/walk-forward` | `{config, grid, metric, train_months, test_months, mode}` → janelas + série OOS encadeada. Mesmos limites síncronos |
| POST | `/research/monte-carlo` | `{backtest_id, method, n_sims, block_size, seed, dd_thresholds}` → distribuições |
| GET | `/research` · `/research/{id}` | estudos salvos (`?kind=sensitivity|walk_forward|monte_carlo|strategy_comparison|allocator_comparison`) |
| GET | `/research/{id}/comparison` | estudo `strategy_comparison` ou (B4.2a) `allocator_comparison`: o payload de `POST /backtests/comparison` dos seus backtests, na ordem dos candidatos (+ `research_run_id`, `name`, `missing_backtest_ids`, `missing_note`); outro tipo → 422; menos de 2 backtests restantes → 409 |
| DELETE | `/research/{id}` | apaga estudo |
| GET | `/research/{id}/robustness` | B4.3: PSR / DSR da trilha fora da amostra de um estudo `walk_forward` (outro tipo → 422); ver *Robustez* |
| GET | `/research/{id}/cells` | B4.4 U1: células do estudo (`sensitivity`, `walk_forward`, comparações, custo) com o `index` usado em `POST /comparison/unified`; outro tipo → 422 |
| GET | `/backtests/{id}/report` · `/research/{id}/report` | B4.4 U2: relatório HTML autossuficiente e determinístico, gerado só de dados gravados (`?stamp=true` acrescenta o instante de geração fora do corpo com hash); PDF = Imprimir → Salvar como PDF; ver *Comparação unificada e relatório HTML* |
| GET | `/backtests/{id}/robustness` · `/backtests/{id}/robustness/shock` · `/robustness/crisis-windows` | B4.3: painel de robustez de um backtest gravado, choque linear, lista versionada de janelas de crise; ver *Robustez* |

## Objeto de configuração (`POST /backtests`)

```json
{
  "name": "PETR4 SMA 20/50",
  "assets": ["PETR4"],
  "strategy": "SMA_CROSSOVER",
  "parameters": {"fast_period": 20, "slow_period": 50},
  "start_date": "2015-01-01",
  "end_date": "2025-12-31",
  "frequency": "1d",
  "initial_capital": 100000,
  "currency": "BRL",
  "commission": 0.0005,
  "slippage": 0.0005,
  "fixed_fee": 0,
  "execution": "next_open",
  "price_adjustment": "total_return",
  "fractional_shares": false,
  "max_leverage": 1,
  "rebalance_threshold": null,
  "interest_on_cash": true,
  "financing_spread": 0.0,
  "short_borrow_rate": 0.0,
  "short_rebate": 0.0,
  "maintenance_margin": null,
  "benchmark": "IBOV",
  "extra_benchmarks": ["SP500", "CDI"],
  "risk_free": null,
  "out_of_sample_start": null,
  "random_seed": null,
  "full_rebalance_on_change": true,
  "portfolio": null,
  "tax_model": null,
  "universe": {"type": "dynamic", "rebalance": "M",
               "filters": [{"criterion": "adv", "op": ">=", "value": 5000000, "window": 63},
                           {"criterion": "price", "op": ">=", "value": 2}],
               "ranking": {"criterion": "momentum", "window": 252, "skip": 21, "select": "quantile",
                           "quantiles": 5, "quantile": 1}},
  "risk": {"lookback": 252, "confidence": 0.95, "covariance": {"method": "sample"},
           "factors": ["IBOV", "SP500"], "drawdowns": 3}
}
```

`portfolio` (opcional) — alocação entre ativos, ver BACKTEST_METHODOLOGY §4b:

```json
{"method": "risk_parity", "rebalance": "M", "lookback": 63}
{"method": "fixed_weight", "rebalance": "Q", "weights": {"BOVA11": 0.4, "IVVB11": 0.3, "IMAB11": 0.2}}
{"method": "vol_target", "rebalance": "M", "lookback": 63, "target_vol": 0.08}
{"method": "hrp", "rebalance": "M", "lookback": 126, "covariance": {"method": "ledoit_wolf"}}
{"method": "max_sharpe", "rebalance": "M", "lookback": 126,
 "covariance": {"method": "ewma", "halflife": 42}, "expected_returns": "historical_mean",
 "constraints": {"long_only": true, "max_weight": 0.4, "invested": 1.0, "max_turnover": 0.5,
                 "asset_bounds": {"IVVB11": [0.1, 0.3]},
                 "groups": [{"name": "Commodities", "assets": ["PETR4", "VALE3"], "max": 0.5}]}}
```

Otimizadores (`min_variance`, `max_sharpe`, `max_diversification`, `hrp`): `covariance`
(`sample` | `ledoit_wolf` | `ewma` + `halflife`) é resolvida para `sample` quando omitida;
`constraints` só nos três primeiros (em `hrp`/`risk_parity`/... é erro 422). Diagnósticos por
rebalanceamento em `data_snapshot.portfolio_optimizer` (ver BACKTEST_METHODOLOGY §4b).

B4.2b P5 (opt-in; uma configuração sem os valores novos tem o mesmo `config_hash` e os mesmos números, bit a bit):
- `rebalance` do alocador: `D | W | M | Q | S | A` (`S` = semestral: primeira barra de jan-jun / jul-dez; `A` = anual: primeira
  barra do ano civil; mesma regra das demais — a data no relógio do próprio índice, como D/W/M/Q —: primeira barra do período no
  índice do run — união das barras de todas as
  listagens —, decisão no fechamento, execução na barra seguinte). Só o calendário do ALOCADOR: `rebalance` de parâmetros de
  estratégia, do RULE_BUILDER, do universo e do estudo de fatores seguem D/W/M/Q (código congelado / pinado).
- `drift_band` (opcional; ausente = como antes): `{"relative": 0.2 | null, "groups": {"<nome de constraints.groups>": 0.1} | null}`
  (bandas em (0, 1], ao menos uma). No fechamento de cada barra, com os pesos conhecidos ali: um ativo sai da banda quando
  |peso − alvo| > relative × |alvo|; um grupo quando |Σ pesos − Σ alvos dos membros| > banda × |Σ alvos|. Qualquer quebra
  rebalanceia a carteira inteira de volta aos alvos (execução T+1; a mesma tolerância mínima de ordem de 0,1% do patrimônio de um
  rebalanceamento de calendário). Só conta um ativo cuja PRÓPRIA ordem corretiva existiria (diferença ≥ 0,1% do patrimônio e
  quantidade não nula com o dimensionamento do run: ações inteiras etc.; um grupo, se algum membro tem essa ordem): alvo
  inalcançável nunca dispara a banda. `band_rebalances` conta só barras com ordem; acima de 50% das barras de decisão, aviso
  `drift_band_frequent`. Com banda o calendário só recalcula os alvos e deixa de forçar rebalanceamentos; alvo novo
  (sinal, orçamento, universo) é executado como sempre. Exige método de alocação (não `strategy`); `groups` só com
  `constraints.groups` (otimizadores) e nomes únicos. 422: `loc ["body","portfolio"]` (método strategy, grupo desconhecido, nomes
  repetidos), `["body","portfolio","drift_band"]` (banda vazia) ou `[..., "drift_band","relative"]` (fora de (0, 1]). Sem banda a
  chave é **ausente** em todo dump (config, `data_snapshot.portfolio`, comparações). Run com banda: `data_snapshot.drift_band =
  {band_rebalances, decision_dates}`. Paper: mesma regra (`portfolio.bands`, uma função chamada pelo motor e pelo broker); o evento
  `decision` da quebra traz `"band_breach": true`. O `rebalance_threshold` absoluto (por ativo, de nível superior) não muda.
- `constraints.asset_bounds` / `constraints.groups` (existentes; semântica verificada em
  `tests/unit/test_portfolio_constraints_semantics.py`): só `min_variance`, `max_sharpe`, `max_diversification`; símbolos em
  maiúsculas; `asset_bounds` substitui `min_weight`/`max_weight` do ativo; símbolo fora do run não tem efeito; grupo = Σ dos
  orçamentos dos membros que participam daquele rebalanceamento ∈ [min, max] (membro sem janela completa fica de fora; grupo sem
  membro é ignorado); limites inviáveis, ou limite inferior > 0 num ativo sem janela completa, mantêm os orçamentos anteriores com o
  aviso `optimizer_failed`.

B4.2c P4 (`rules_v11`, engine 0.17.0; opt-in, ausente de todo dump e do `config_hash` / `spec_hash` enquanto não definido):
- `liquidity`: `{"max_participation": 0.1, "adv_lookback": 20}` — `max_participation` obrigatório em (0, 1], `adv_lookback` inteiro
  5..252 (padrão 20, gravado explicitamente quando `liquidity` existe); chave extra ou booleano = 422. O valor de cada ordem executada em t+1 fica
  ≤ `max_participation` × ADV(t) (média do volume financeiro dos últimos `adv_lookback` pregões do ativo até a barra de decisão);
  a sobra é descartada e reportada (`GET /backtests/{id}/capacity`); o aquecimento NÃO é estendido; com `liquidity`, os fatos de
  elegibilidade do cadastro entram nos dados do run (`period_data.inputs["liquidity:eligibility"]`, `dataset_hash`). Aceito nos estudos
  backtest, sensibilidade, walk-forward, Monte Carlo, comparação de estratégias e de alocadores (cada célula com o limite). Rerun de um
  registro de regras de outro significado: 422. 422: frequência ≠ `1d`; estudo `factor` / `fundamentals`;
  conta de paper (`POST /paper/accounts`); run resolvido para regras anteriores a `rules_v11` (erro de validação). Ativos sem volume
  utilizável (futuros, renda fixa, sintéticos, câmbio, cripto, índices, fonte sem volume) ficam isentos com o aviso
  `participation_cap_exempt`. Detalhes: BACKTEST_METHODOLOGY §2.
- `data_snapshot.execution_rules` de um run `rules_v11` = o registro de `rules_v10` com `version: "rules_v11"` + `slippage_side:
  "sized_side_v1"` + `participation_cap: "adv_participation_v1"`; `data_snapshot.capacity` (só `rules_v11`) — ver
  `GET /backtests/{id}/capacity`. Aviso `capacity_exceeded`: run `rules_v11` sem limite cuja maior participação passe de 10% do ADV.

V12 (`rules_v12`, engine 0.18.0; opt-in, ausente de todo dump e do `config_hash` / `spec_hash` enquanto não definido):
- `execution_delay`: inteiro 1..10 (barras entre a decisão no fechamento de t e a execução em t + k); `1` = ausente (mesmo
  `config_hash`); booleano / fração = 422. 422: conta de paper (`paper_execution_delay: ...`), estudo `factor` / `fundamentals`;
  run resolvido para regras anteriores a `rules_v12` (erro de validação). `data_snapshot.execution_delay` (só quando definido) =
  `{bars, rule: "decision_bar_v1", orders_superseded, orders_not_executed}`; aviso `execution_model` diz T+k. Detalhes:
  BACKTEST_METHODOLOGY §2 "Ciclo de vida dos instrumentos e atraso de execução".
- `data_snapshot.execution_rules` de um run `rules_v12` = o registro de `rules_v11` com `version: "rules_v12"` + `futures_settlement:
  "last_trade_date_v1"` + `maturity_redemption: "next_bar_v1"` + `roll_deadline: "exchange_calendar_v1"` + `execution_delay:
  "decision_bar_v1"`; rerun / replay de um registro `rules_v12` de outro significado: 422. `data_snapshot.redemptions[SYM]` de um
  contrato futuro: `{last_trade_date, bar, value: final_settlement|last_close, stale_price, timing: after_close|start_of_bar, rule}`
  (after_close: liquidado no fechamento da última barra do último dia de negociação, depois da execução dela); de um título resgatado na barra
  seguinte ao vencimento: `{maturity, bar, value: contractual, amount_per_unit, basis, rule}` (`value: own_close` quando há barra no
  vencimento). Avisos novos: `futures_settled` (info), `maturity_next_bar` (info), `continuous_roll_pending` (só na borda dos
  dados da cadeia; lacuna = DATA NOT AVAILABLE), `orders_not_executed_delay` (runs com atraso). `sharpe.dsr.trials.delay_studies`:
  estudos de atraso contados como uma tentativa cada (como os de custo).

Regras de execução versionadas (engine 0.8.0, aditivo; BACKTEST_METHODOLOGY §4i):
- `GET /backtests/{id}`: `data_snapshot.execution_rules` = `{version: "rules_v1"|"rules_v0", late_entry:
  "renormalize_v1"|"cash_v0", whole_shares: "base_price_v1"|"local_price_v0"}` (ausente em runs anteriores =
  `rules_v0`); `data_snapshot.late_entry` (só `rules_v1`) = `{rule, need_bars, prior_pad_days, prior_bars, late_assets: {SYM:
  {first_bar, investable_from, listed_at, provider_coverage?, reason}}, excluded_assets?: {SYM: motivo}}`. Avisos
  estáveis: `late_data_start`, `asset_no_data_in_period`, `legacy_whole_share_rounding` (rerun de run antigo com o
  defeito de ações inteiras), `late_entry_in_study` (sensibilidade / walk-forward).
- `POST /backtests` com um ativo cujos dados começam depois do início (ou com limite de cobertura do provedor, ex.
  Alpaca iex antes de 2020-07-27) não falha mais; só falha (`DataUnavailableError`, HTTP 404/422 como antes) quando
  **nenhum** ativo tem dado no período.
- `POST /backtests/{id}/rerun` usa as regras do original (ausentes → `rules_v0`).
- `GET /experiments/{id}`: experimentos Monte Carlo trazem o leque em `results.display.monte_carlo_fan`
  (`{x, unit, p5, p25, p50, p75, p95}`), **fora** do registro comparado pelo veredito de reprodução.

Nível do dado (política de 2026-10-09):
- `GET /backtests/{id}` (e `POST /backtests`) traz `data_tier`: `tier` (`exploratory` | `standard`),
  `providers`, `exploratory_providers`, `exploratory_symbols`, `reasons[{code, provider, message}]`,
  `crosschecked`, `unreviewed_providers[{provider, status}]`, `policy` e `derived`.
- `GET /backtests` traz `data_tier_level`.
- Exportação: `format=csv` inclui `data_tier.json` no zip; `format=xlsx` traz linhas "data tier..." na aba
  `summary` e a aba `data_tier` (motivos).
- `POST /research/sensitivity`, `/factor`, `/walk-forward`, `/monte-carlo`: `result.data_tier` (mesmo
  contrato); `GET /research` traz `data_tier_level`. Na sensibilidade, `result.warnings` inclui os avisos
  de dados das células, sem duplicatas.
- Paper: `GET /paper/accounts/{id}` traz `data_tier`; `GET /paper/accounts` e as demais respostas de conta
  trazem `data_tier_level`; `POST .../advance` traz `data_tier`; o log ganha eventos `data_tier`.
- Ver BACKTEST_METHODOLOGY §9b-1.
- Em `POST /assets`, `provider` omitido ou `null` = automático: a plataforma prefere a fonte licenciada que
  cobre o ativo (cripto → `binance_public`; inacessível ou sem o par → `yahoo`, motivo em
  `provider_choice`); se não houver, usa `yahoo`. No automático, uma listing existente nunca troca de
  primário: o provider entra no máximo como fonte secundária.

`data_quality_override` (bool, opcional, padrão ausente/false): roda mesmo com **erros graves de dado**
no período (BACKTEST_METHODOLOGY §9b) - sem ele o run novo para com 422 `DataQualityError`; com ele
roda sobre o dado como servido e emite o aviso `data_quality_grave`. Não entra no `config_hash`.
Reruns e replays nunca são bloqueados (só avisam).

`price_adjustment`: `total_return`, `split_only` ou `cash_income`. `tax_model`: ver FIXED_INCOME.md.
`commission` e `slippage` são **obrigatórios**. `risk_free`: `"CDI"`, `"SELIC"`, um número
(taxa anual) ou `null` (CDI para BRL, 0 para as demais). Frequências: `1m 5m 15m 30m 1h 4h 1d 1w 1mo`
(mês é `1mo` para não confundir com minuto).

### Ativos sintéticos e emenda de histórico (B4.2b SY)

Contrato completo e fixtures reais: `backend/tests/fixtures/synthetic/` (= `frontend/src/lib/__fixtures__/synthetic/`);
método: FIXED_INCOME.md ("Ativos sintéticos taxa + spread...").

* Sintético como ativo / benchmark: `assets`, `benchmark` e `extra_benchmarks` aceitam o símbolo de um sintético
  (`POST /fixed-income`). O run grava, só quando presentes: `data_snapshot.assets[i].synthetic`,
  `data_snapshot.benchmark.synthetic` / `extra_benchmarks[CODE].synthetic` (= o objeto de `GET /assets`), o aviso
  `synthetic_benchmark` por benchmark sintético (não mantido pelas células de estudos) e `data_tier.synthetic_symbols` (`["IPCA5", "benchmark:CDI3"]`). O objeto do benchmark não traz `maturity` (nada novo é lido para ele).
  `history_splices` recusa (422 no run) proxy ou ativo com base de preço bruta (`raw_unadjusted`).
* `history_splices` (opcional; fora da config gravada e de todo hash enquanto ausente):
  `{"FUND11": {"proxy": "IBOV", "cut_date": "2021-03-01", "annual_drag": 0.005}}` - chave em `assets`, proxy = outra
  listing (um sintético serve), `cut_date` obrigatório, `annual_drag` fração anual opcional em [-0,1; 0,1] (ausente = não
  modelado). Antes da primeira barra do ativo em/após `cut_date`, os retornos do proxy (menos o drag, ACT/365),
  contínuos em nível no corte. 422 na validação: chave fora de `assets`, proxy = chave, proxy emendado, com `universe`,
  com `continuous_futures` na chave, `cut_date` > `end_date`, frequência ≠ `1d`, drag fora da faixa; 422 no run: moeda ou
  calendário do proxy diferentes (exceto proxy sintético), ativo sem barra em/após o corte, proxy sem âncora. Paper: 422.
  Registro: `data_snapshot.history_splices[SYM]` = `data_snapshot.assets[i].history_splice` = `{symbol, proxy,
  proxy_listing_id, proxy_provider, proxy_currency, cut_date, cut_bar, anchor_bar, level_ratio, proxy_bars_used,
  first_proxy_bar, last_proxy_bar, annual_drag, drag_modelled, drag_convention, asset_dividend_at_cut_dropped,
  calendar {asset, proxy}, method[, note]}`; aviso estruturado `history_splice` `{level, code, message, symbol, proxy,
  cut_date, cut_bar, annual_drag}` em todo run; `data_tier.spliced_symbols`. Comparação: quando algum run emenda, a
  dimensão extra `history_splice` (classe `data`, efeito `caveat`, valores `{SYM: {proxy, cut_date, annual_drag}}` ou
  `null` por run) e `"history_splice"` em `caveats`; emendas diferentes também diferem em `other_config` (bloqueante).

## Erros

| HTTP | Quando | Corpo |
|---|---|---|
| 422 | validação, parâmetros inválidos, ativo não cadastrado, dado indisponível | `{error, detail, suggestion?}` |
| 422 | árvore de regras inválida (`RULE_BUILDER`) em `POST /backtests`, `POST /jobs` (backtest, sensitivity, walk_forward, strategy_comparison), `POST /experiments`, `POST /research/*` | `{error: "RuleValidationError", detail, rule_errors: [{path, code, message}], location}` (ver *Estratégia RULE_BUILDER*) |
| 422 | run novo cruza erro grave de dado sem `data_quality_override` | `{error: "DataQualityError", detail, data_quality_errors: {SÍMBOLO: [{type, date, detail}]}, override_field: "data_quality_override"}` |
| 404 | entidade inexistente | `{error, detail}` |
| 502 | falha do provider externo (rede, rate limit, ticker inexistente no provider) | `{error, detail}` |
| 413 | upload ou corpo acima do limite (`LMF_UPLOAD_MAX_BYTES`, `LMF_UPLOAD_MAX_ARCHIVE_BYTES`, `LMF_REQUEST_MAX_BYTES`) | `{error: "PayloadTooLargeError", detail}` |
| 409 | `POST /jobs`: `Idempotency-Key`/`request_id` já usado com outros parâmetros | `{error: "IdempotencyKeyConflict", detail, job_id}` |
| 429 | fila de jobs cheia (`LMF_JOB_QUEUE_MAX_PENDING`); cabeçalho `Retry-After` | `{error: "QueueFullError", detail}` |
| 504 | estudo síncrono `/research/*` acima de `LMF_RESEARCH_SYNC_MAX_SECONDS` (nada é salvo; use `POST /jobs`) | `{error: "OperationTimeoutError", detail}` |
| 503 | timeout de lock/statement do PostgreSQL na API (`LMF_DB_API_*_TIMEOUT_MS`); `Retry-After: 30` | `{error: "DatabaseTimeout", detail}` |

Tarefa em segundo plano (job: backtest, walk-forward, avanço de paper, experimento) parada pelo mesmo bloqueio
grava a mesma estrutura: `job.error_detail` = `{error_type: "DataQualityError", data_quality_errors: {...},
override_field}` (lista completa; o texto em `error` lista no máximo 10 por ativo e é mantido como antes).
`GET /experiments/{id}` expõe a da tarefa do experimento em `error_detail`. Ausente/null nas demais falhas e em
tarefas gravadas antes do campo (o cliente então lê o texto). Na sensibilidade, hoje cada célula da grade absorve o
bloqueio como célula inválida (a tarefa conclui).

### Backtest como job (`POST /jobs`, `kind: "backtest"`)

A interface executa o backtest como job (sem o limite de 300 s do nginx, com progresso, cancelamento e retomada após
recarregar a página: `GET /jobs?kind=backtest&status=running`). `POST /backtests` continua síncrono (201, mesmos formatos)
para scripts e outros consumidores. Mesma engine e mesmo resultado para o mesmo estado de dados e o mesmo instante de
conhecimento (testado: `config_hash`, `dataset_hash`, série temporal bit a bit, ordens/trades/posições, métricas e avisos).

* `params` = a configuração do backtest, ou `{"config": {...}}` (equivalentes). No envio o backend valida com os mesmos
  erros do endpoint síncrono (config inválida: 422 no formato do FastAPI; versão de estratégia: 422 `StrategyVersionError`) e
  registra o instante do envio como **instante de conhecimento preferido**. O job usa esse instante, a menos que o próprio
  run (ou outra escrita depois do envio) tenha gravado ou retirado eventos das suas listagens depois dele; nesse caso o
  instante passa a ser o relógio do banco depois dos downloads, como numa execução síncrona, para que o run enxergue o que
  baixou. O instante efetivo fica gravado no resultado (`knowledge_as_of`) e uma reprodução usa esse valor.
* Idempotência: um `Idempotency-Key` (ou `request_id`) por ação do usuário; reenviar o mesmo envio (retry de rede) devolve o
  job existente, sem duplicar. A chave vale enquanto o job existir; para tentar de novo após falha/cancelamento use outra chave.
* Estágios: `GET /jobs` e `GET /jobs/{id}` trazem `stage` (só `kind: "backtest"`; `null` nos demais): `{stage, label, current,
  total, determinate}`, com `stage` em `queued` (Aguardando) → `planning` (Planejando) → `fetching` (Obtendo dados) →
  `persisting` (Persistindo dados) → `running` (Executando backtest) → `succeeded` / `failed` / `cancelled`. `label` = símbolo
  ou série em andamento. `determinate` é `true` só quando `current`/`total` são uma contagem real (listagem k de N, universo
  explícito); caso contrário o cliente mostra um indicador indeterminado e `progress` não recebe fração inventada (um estágio
  de extensão desconhecida mantém a última fração gravada). Sem migração: o estágio é derivado de `status` + o prefixo
  estável de `message` (`validating` | `planning|fetching|persisting: bars|series SÍMBOLO` | `loading data: SÍMBOLO (k of N)`
  | `running the engine` | `Completed.`), gravado pelo `stage_hook` do serviço de dados (mudança de estágio força a escrita;
  repetição idêntica é ignorada). Resultado: `{backtest_id, config_hash, dataset_hash, knowledge_as_of}`.
  Depois de iniciado o motor, um download de taxa livre de risco/benchmark mostra planning/fetching/persisting e, ao
  terminar, o estágio volta a `running` (o serviço de dados não tem evento "concluído": o `JobMarketData` detecta o retorno
  da chamada). Com `universe` (N desconhecido) o motor é declarado em execução na primeira chamada exclusiva do motor
  (`rate_growth`/`benchmark_growth`, depois de carregar as listagens); até lá o estágio fica em "Obtendo dados". Fração fina
  do motor continua adiada (o `runner.run()` é fixado e não tem ponto de progresso).
* Falha: `error_detail` = `{error, error_type, detail, http_status, suggestion?}` com o mesmo `error`/`detail` que o endpoint
  síncrono devolveria (e, para bloqueio de qualidade de dado, `data_quality_errors`/`override_field(s)`: reenviar a mesma
  configuração com o campo = `true`, com nova chave). Erro inesperado: texto genérico, sem stack trace. Limite de tempo:
  `error_type: "JobTimeout"` (504). Worker que morreu (sem heartbeat): falha com `error` textual e `error_detail` nulo.
* Cancelar nunca deixa backtest parcial: o runner não faz commit (o job faz, só após a última verificação de cancelamento).

Exemplo de dado indisponível:

```json
{"error": "DataUnavailableError",
 "detail": "Yahoo Finance only keeps 1m bars for the last 29 days (earliest 2026-08-24); requested start 2018-12-29.",
 "suggestion": "Use a start date on/after 2026-08-24 or one of: 1d, 1w, 1mo."}
```

(A data solicitada já inclui o recuo do histórico de aquecimento da estratégia.)

## Fundamentos e companhias (Fase B)

`as_of` é obrigatório em toda leitura de fundamentos: a resposta é o que era público naquela data.
Detalhes em FUNDAMENTALS.md.

| Método | Rota | Descrição |
|---|---|---|
| GET | `/companies?q=` | busca por razão social, nome comercial ou CNPJ |
| GET | `/companies/{cnpj}` | companhia, registros na CVM e securities ligados |
| POST | `/companies/{cnpj}/securities` | liga um security (por id ou ISIN) ao emissor; `source` obrigatório |
| GET | `/companies/{cnpj}/filings` | versões de DFP/ITR com data de recebimento, disponibilidade e se os valores estão publicados |
| GET | `/fundamentals/{cnpj}/facts?as_of=` | valores conhecidos em `as_of` (filtros: `account_code`, `statement`, `scope`, `period_end`) |
| GET | `/fundamentals/{cnpj}/fact?as_of=&account_code=&period_start=&period_end=` | uma conta num período; `status` `available` ou `unavailable` |
| POST | `/fundamentals/cvm/import` | upload de `cad_cia_aberta.csv` ou `{dfp,itr}_cia_aberta_<ano>.zip` (`dataset` = register, DFP ou ITR) |
| POST | `/fundamentals/cvm/fetch` | baixa do portal da CVM e faz a ingestão (`{dataset, year}`) |
| GET | `/fundamentals/{id}/normalized?metric=&as_of=&basis=&id_type=` | métrica normalizada (`lmf-norm-1`) com os fatos de origem em `components`; `id_type` = CNPJ, EIN ou CIK |
| POST | `/fundamentals/sec/fetch` | `{cik}`: busca submissions e companyfacts na SEC e faz a ingestão (exige `LMF_SEC_USER_AGENT`; até 8 req/s) |
| GET | `/valuation/{listing}?metric=&as_of=&basis=` | múltiplo de valuation de uma listing (`market_cap`, `enterprise_value`, `ev_ebitda`, `dividend_yield`): preço do dia × fundamentos disponíveis, com os componentes |
| GET | `/fundamentals/sources` | licenças (CVM, SEC), versão das regras de normalização, regra de disponibilidade e arquivos ingeridos |

As rotas de companhia, filings e fatos aceitam `id_type` (CNPJ, EIN ou CIK). No experimento, o estudo
`{"type": "fundamentals", "metrics": [...], "as_of_dates": [...], "basis": "ttm"}` extrai métricas
normalizadas point-in-time e fica congelado no snapshot.

## Catálogo de indicadores (`GET /indicators`, B4.1.1)

Somente leitura, sem banco: descreve cada indicador de `strategies.indicators.registry.INDICATORS` (dicionário estático), na ordem
do registro. Não calcula nada; alimenta o futuro editor de condições. Fórmulas e convenções em `docs/INDICATORS.md`.

```json
[{"code": "MACD", "name": "Moving Average Convergence/Divergence", "description": "...",
  "param_schema": {"properties": {"fast": {...}, "slow": {...}, "signal": {...}}, ...},
  "constraints": [{"kind": "less_than", "left": "fast", "right": "slow", "message": "fast must be smaller than slow"}],
  "inputs": ["close"],
  "outputs": [{"name": "line", "invariance": "price", "additive": "invariant", "additive_safe": true,
               "history_dependent": false, "warmup": 25},
              {"name": "signal", "invariance": "price", "additive": "invariant", "additive_safe": true,
               "history_dependent": false, "warmup": 33},
              {"name": "hist", "invariance": "price", "additive": "invariant", "additive_safe": true,
               "history_dependent": false, "warmup": 33}],
  "warmup": 33, "missing_data": "...", "reference": "..."}]
```

| Campo | Significado |
|---|---|
| `param_schema` | JSON Schema do modelo pydantic dos parâmetros (fechado: campo desconhecido é erro; estrito: sem conversão de tipo). Um campo opcional aparece como `anyOf` (ex.: `VOLATILITY.periods_per_year`: número ou `null`) |
| `constraints` | regras entre campos que o JSON Schema não expressa, validadas pelo backend: `less_than` = `params[left] < params[right]` (ex.: MACD `fast < slow`). Lista vazia quando não há. Testes provam cada regra contra o validador do modelo e exigem uma entrada para todo modelo com validador entre campos |
| `inputs` | subconjunto de `open`, `high`, `low`, `close`, `volume` |
| `outputs[].invariance` | `price` (escala com a unidade de preço), `ratio` (adimensional), `volume` (escala com o volume em ações), `price_volume` (volume financeiro) |
| `outputs[].additive` / `additive_safe` | sob ajuste aditivo de futuros contínuos: `shift` (move junto com o preço), `invariant` (não muda), `unsafe` (muda de significado; `additive_safe` = false) |
| `outputs[].history_dependent` | o NÍVEL da saída depende de quanto histórico foi carregado antes da barra (soma acumulada desde a primeira barra, reiniciada após barra ausente): hoje só `OBV.value`. A gramática de regras emite o aviso `history_dependent` onde essa saída é comparada (B4.1.2) |
| `outputs[].warmup` / `warmup` | barras antes do primeiro valor com os parâmetros padrão, numa série sem barra faltante (por saída / a maior delas) |

Um único serializador produz este formato (`api/routers/indicators.describe`).

## Painéis crus no backtest (B4.1.1)

Os indicadores leem painéis crus (`RawPanels`, nada preenchido). No backtest, só uma estratégia que herda de
`strategies.indicators.raw_strategy.RawPanelStrategy` os recebe (`RawMarketData.raw`); as estratégias existentes continuam
recebendo o `MarketData` preenchido de sempre, inalterado. Regras (detalhe no módulo `raw_strategy`):

- **Base e moeda:** as mesmas do `MarketData` (ajuste de preço do run, conversão para a moeda base, base bruta do rules_v8); só o
  preenchimento difere. Máxima e mínima de uma listagem em outra moeda são um **envelope de câmbio**: sob `instant_v1` a máxima é
  multiplicada pelo maior e a mínima pelo menor dos fixings da abertura e do fechamento, logo TRUE_RANGE, ATR, STOCHASTIC e
  DONCHIAN incluem o movimento do câmbio entre os dois fixings.
- **`present`:** a linha é uma barra servida da própria listagem. Um rótulo que só existe porque outra listagem negociou (fim de
  semana de uma ação ao lado de cripto, feriado de um só mercado) é `present` falso e NaN; a janela conta só as barras da própria
  listagem.
- **Sessão não servida:** um pregão sem linha na série (omitido pelo provedor ou não servido pela camada de dados) é **pulado**: a
  janela passa por cima dele, o indicador **não reinicia**. Só uma linha servida com entrada NaN reinicia. Motivo: o rótulo dessa
  sessão só existe no índice do run se outra listagem negociou nele, então marcá-lo como faltante faria o indicador de um ativo
  depender dos outros ativos da carteira; inserir todas as sessões do calendário mudaria o relógio do motor e todo run existente.
- **Volume não registrado:** o volume que a camada de dados marca como não registrado (o 0 servido num trecho só-fechamento, um
  trecho de backfill) chega como NaN, exatamente nas barras que `universe_inputs` trata como volume desconhecido; os indicadores
  de volume reiniciam depois dele em vez de ler zero. O `MarketData` mantém o 0 servido. Qualquer outro 0 servido é zero real.

## Comparação de backtests (`POST /backtests/comparison`, B4.1.5 S5a)

Somente leitura: tudo vem do que o backtest gravou (`config`, `data_snapshot`, `dataset_hash`, `engine_version`, série temporal e
métricas armazenadas). Nenhuma métrica nova: janela e subperíodos usam `analytics.performance.performance_metrics`, drawdown usa
`risk.drawdown.drawdown_series` (módulo `analytics/comparison.py`). Sem ranking nem pontuação.

Requisição: `{"ids": ["<uuid>", "<uuid>", ...]}` — 2 a 10 ids distintos (422 se 1, mais de 10 ou repetidos; 404 se algum não
existe). O primeiro é a referência dos textos de `reasons`; toda lista da resposta segue a ordem de `ids`.

```json
{
  "ids": ["a1...", "b2..."],
  "backtests": [
    {"id": "a1...", "name": "SMA 10/50", "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50},
     "created_at": "2026-11-18T12:00:00+00:00", "config_hash": "…", "dataset_hash": "…", "engine_version": "0.16.2",
     "periods_per_year": 252.0,
     "window": {"start_date": "2020-01-02", "end_date": "2022-12-29", "first_bar": "2020-01-02T00:00:00+00:00",
                "last_bar": "2022-12-29T00:00:00+00:00", "bars": 780}},
    {"id": "b2...", "name": null, "strategy": "BUY_AND_HOLD", "parameters": {}, "...": "..."}
  ],
  "comparability": {
    "ids": ["a1...", "b2..."], "reference": "a1...",
    "comparable": true, "verdict": "comparable",
    "blocking": [], "caveats": [],
    "differences": {"strategy": ["strategy", "strategy_implementation", "warmup"], "data": ["warmup_history", "dataset"],
                    "execution": []},
    "reasons": ["strategy differs (parameters, strategy)", "strategy_implementation differs (code, implementation_hash)",
                "warmup differs", "warmup_history differs; follows from warmup",
                "dataset differs; follows from warmup, warmup_history"],
    "dimensions": [
      {"key": "window_requested", "class": "execution", "effect": "blocking", "status": "equal",
       "values": [{"start_date": "2020-01-02", "end_date": "2022-12-29"}, {"start_date": "2020-01-02", "end_date": "2022-12-29"}],
       "differing_fields": [], "missing": [], "explained_by": [], "unattributed": [], "reason": null},
      {"key": "period_data", "class": "data", "effect": "blocking", "status": "equal",
       "values": [{"inputs": 2, "digest": "1f…"}, {"inputs": 2, "digest": "1f…"}],
       "differing_fields": [], "missing": [], "explained_by": [], "unattributed": [], "reason": null},
      {"key": "dataset", "class": "data", "effect": "blocking", "status": "different", "values": ["9f…", "3c…"],
       "differing_fields": [], "missing": [], "explained_by": ["warmup", "warmup_history"], "unattributed": [],
       "reason": "dataset differs; follows from warmup, warmup_history"}
    ]
  },
  "common_window": {"start": "2020-01-02T00:00:00+00:00", "end": "2022-12-29T00:00:00+00:00", "bars": [780, 780]},
  "series": {
    "dates": ["2020-01-02T00:00:00+00:00", "2020-01-03T00:00:00+00:00", "..."],
    "equity": [[1.0, 1.0012, "..."], [1.0, 0.9987, "..."]],
    "drawdown": [[0.0, 0.0, "..."], [0.0, -0.0013, "..."]],
    "net_exposure": [[0.0, 0.98, "..."], [0.0, 1.0, "..."]],
    "gross_exposure": [["..."], ["..."]],
    "turnover": [["..."], ["..."]]
  },
  "metrics": {
    "full": [{"total_return": 0.21, "cagr": 0.066, "annualized_volatility": 0.17, "sharpe": 0.45, "sortino": 0.62,
              "max_drawdown": -0.19, "calmar": 0.35, "annual_turnover": 4.1, "average_exposure": 0.71, "time_in_market": 0.74},
             {"...": "..."}],
    "common_window": [{"total_return": 0.21, "cagr": 0.066, "annualized_volatility": 0.17, "sharpe": 0.45, "sortino": 0.62,
                       "max_drawdown": -0.19, "calmar": 0.35, "observations": 779, "annual_turnover": 4.1,
                       "average_exposure": 0.71, "time_in_market": 0.74}, {"...": "..."}],
    "samples": {"status": "ok", "out_of_sample_start": "2022-01-03",
                "full": [{"sharpe": 0.45, "...": "..."}, {"...": "..."}],
                "in_sample": [{"sharpe": 0.61, "...": "..."}, {"...": "..."}],
                "out_of_sample": [{"sharpe": 0.12, "...": "..."}, {"...": "..."}]},
    "relative": {"status": "ok", "benchmark": "IBOV",
                 "stored": {"full": [{"beta": 0.8, "alpha": 0.02, "correlation": 0.7, "tracking_error": 0.1,
                                      "information_ratio": 0.3, "active_return": 0.04, "strategy_return": 0.21,
                                      "benchmark_return": 0.17}, {"...": "..."}],
                            "in_sample": ["..."], "out_of_sample": ["..."]},
                 "common_window": [{"benchmark": {"total_return": 0.17, "...": "..."}, "relative": {"beta": 0.8, "...": "..."}},
                                   {"...": "..."}]}
  },
  "trades": [{"number_of_trades": 14, "win_rate": 0.57, "profit_factor": 1.8, "expectancy": 1520.3, "average_holding_bars": 31.0,
              "open_trades": 1, "number_of_orders": 30, "total_commission": 612.0, "total_slippage": 610.4,
              "annual_turnover": 4.1}, {"...": "..."}],
  "stability": {
    "yearly": [{"label": "2020", "start": "2020-01-02T00:00:00+00:00", "end": "2020-12-31T23:59:59.999999999+00:00",
                "values": [{"total_return": 0.08, "annualized_volatility": 0.22, "sharpe": 0.41, "max_drawdown": -0.19,
                            "observations": 252, "first_bar": "2020-01-02T00:00:00+00:00",
                            "last_bar": "2020-12-30T00:00:00+00:00"}, {"...": "..."}]},
               {"label": "2021", "...": "..."}, {"label": "2022", "...": "..."}],
    "halves": [{"label": "H1", "start": "…", "end": "…", "values": ["..."]}, {"label": "H2", "...": "..."}]
  },
  "note": "Values side by side; no ranking or score is computed."
}
```

Números ausentes ou não finitos são `null` (nunca 0). Inteiros (`number_of_trades`, `observations`, `bars`) são inteiros.

### `comparability`

| Campo | Significado |
|---|---|
| `comparable` | `true` quando nenhuma dimensão de efeito `blocking` difere sem explicação |
| `verdict` | `not_comparable` (há `blocking`) · `comparable_with_caveats` (há `caveats`) · `comparable` |
| `blocking` / `caveats` | chaves das dimensões que tornam não comparável / que exigem aviso. Uma dimensão `blocking` não gravada por um backtest antigo (`status: unknown`) é aviso, nunca "igual" |
| `differences` | por classe, as dimensões que diferem (inclusive as explicadas). **A interface deve apresentar cada diferença na sua classe**: diferença de `data` ou `execution` nunca é diferença de estratégia |
| `reasons` | textos em inglês, estáveis (para log e testes); a interface monta o texto pt-BR a partir de `key`, `values` e `differing_fields` |
| `dimensions[]` | todas as dimensões, sempre na mesma ordem (tabela abaixo) |
| `dimensions[].class` | `strategy` (regras de decisão) · `data` (o que o run leu) · `execution` (condições de execução e configuração) · `allocation` (B4.2a, aditivo: método de alocação e seus parâmetros — o que o estudo *N métodos de alocação* compara; `info`, nunca bloqueia; `differences` ganha a chave `allocation`) |
| `dimensions[].effect` | efeito de uma diferença: `blocking` · `caveat` · `info` (toda dimensão `strategy` é `info`: diferença de estratégia é o objeto da comparação) |
| `dimensions[].status` | `equal` · `different` · `unknown` (valor não gravado por algum backtest; `missing` = índices) |
| `dimensions[].values` | o valor de cada backtest (ordem de `ids`); `null` quando não gravado. `data_evidence` traz `{assets, digest}` e `period_data` `{inputs, digest}` por backtest; `warmup` = barras de aquecimento declaradas (número); `warmup_history` = barras carregadas antes do início (número) |
| `dimensions[].differing_fields` | subcampos que diferem (ex.: `commission`); em `data_evidence`, os ativos cujo registro difere; em `period_data`, as entradas cujo conteúdo no período difere, e `"<entrada> (not read by every backtest)"` para uma lida só por alguns (até 50) |
| `dimensions[].explained_by` | dimensões que explicam a diferença (ela decorre delas). Só uma dimensão que **difere** explica (uma `unknown` nunca explica). Diferença explicada não bloqueia nem gera aviso por si: a causa já é mostrada. Mostrar como "consequência de …" |
| `dimensions[].unattributed` | diferença não explicada que poderia decorrer de dimensões **não gravadas** por algum backtest: vira **aviso** (`caveats`), nunca "explicada" nem silenciosa. Texto pt-BR sugerido para `dataset` com `unattributed: ["period_data"]`: "igualdade dos dados no período não comprovada" |
| `dimensions[].reason` | texto estável da diferença, `null` quando igual |

Dimensões (ordem fixa):

| key | class | effect | compara | explicada por |
|---|---|---|---|---|
| `strategy` | strategy | info | `config.strategy`, `config.parameters` | |
| `strategy_implementation` | strategy | info | `data_snapshot.strategy` (código, versão, hash de implementação) | |
| `portfolio` | strategy | info | `config.portfolio` (a alocação faz parte das regras de decisão) | allocator (B4.2a) |
| `warmup` | strategy | info | aquecimento que a estratégia **declara** precisar (`data_snapshot.strategy.warmup_bars`) | |
| `warmup_history` | data | blocking | barras que **existiam** antes do início e foram carregadas (`data_snapshot.warmup_bars_loaded`): um backfill muda isso com a mesma estratégia | warmup, window_requested, assets, frequency; allocator (B4.2a, auditoria M1) **só quando** as necessidades de histórico dos alocadores diferem, o requisito de aquecimento derivado das configurações (max(aquecimento da estratégia gravado, `lookback + 1` do alocador que precisa de histórico, maior janela do universo + 1) — a regra de `BacktestRunner.warmup_bars`) difere **e** cada run carregou pelo menos o próprio requisito; senão a diferença continua de dado, não explicada (bloqueante) |
| `window_requested` | execution | blocking | `start_date`, `end_date` | |
| `window_actual` | data | blocking | primeira e última barra e número de barras da série gravada | window_requested, assets, frequency |
| `assets` | execution | blocking | `assets` (lista, na ordem) e `universe`; a mesma lista em outra ordem é dita como tal e continua bloqueante (conservador: a ordem dos ativos muda a ordem das somas do motor; não foi provado que o resultado é independente da ordem) | |
| `costs` | execution | blocking | `commission`, `slippage`, `fixed_fee` | |
| `financing` | execution | blocking | `interest_on_cash`, `financing_spread`, `short_borrow_rate`, `short_rebate`, `maintenance_margin` | |
| `tax_model` | execution | caveat | `tax_model` (estimativa ao lado do resultado bruto; não muda o patrimônio) | |
| `currency` | execution | blocking | moeda da carteira | |
| `price_basis` | execution | blocking | `price_adjustment` | |
| `frequency` | execution | blocking | frequência das barras | |
| `annualization` | data | blocking | fator de anualização gravado (calendário das listagens: 252 bolsa, 365 cripto/misto) | assets, frequency |
| `execution_timing` | execution | blocking | `execution` (next_open / next_close) | |
| `trading_rules` | execution | blocking | `fractional_shares`, `max_leverage`, `rebalance_threshold`, `full_rebalance_on_change`, `delisting_value` | |
| `execution_rules` | execution | blocking | registro completo de `data_snapshot.execution_rules` (ausente = o registro **completo** de `rules_v0`, igual ao de um rerun rules_v0) | |
| `availability_rule` | execution | blocking | regra de disponibilidade PIT (ausente = `by_date_v0`) | |
| `initial_capital` | execution | blocking | capital inicial | |
| `benchmark` | execution | caveat | `benchmark`, `extra_benchmarks` (só métricas relativas) | |
| `risk_free` | execution | blocking | `config.risk_free` | |
| `period_data` | data | blocking | **hash exato do conteúdo no período, por entrada** (`data_snapshot.period_data`, runs novos): barras de cada listagem, benchmarks, fatores, séries, câmbio, taxa livre de risco. Ausente num backtest antigo → `unknown` → aviso | conteúdo diferente numa entrada lida por todos: window_requested, frequency, price_basis, currency, execution_rules, availability_rule; entrada lida só por alguns: assets, benchmark, risk_free, currency, window_requested, frequency |
| `dataset` | data | blocking | `dataset_hash` (cobre também as barras de aquecimento, benchmark, taxa e câmbio) | period_data, window_requested, assets, frequency, price_basis, currency, benchmark, risk_free, execution_rules, availability_rule; **warmup / warmup_history só quando `period_data` é `equal`** |
| `data_evidence` | data | info | apoio (não decide nada): por ativo, dentro do período: fonte, moeda, listagem, primeira/última barra, barras, sessões faltantes, proventos, decomposição do retorno | window_requested, assets, frequency, price_basis, execution_rules |
| `knowledge` | data | blocking | estado de conhecimento de eventos lido (regra, revisão, bases aceitas, uso por listagem) e `event_knowledge_bases` | |
| `knowledge_instant` | data | info | instante de conhecimento (`as_of`); o conteúdo lido é comparado em `knowledge` | |
| `engine_version` | execution | blocking | versão do motor | |
| `samples` | execution | caveat | `out_of_sample_start` (só as amostras das métricas) | |
| `risk_report` | execution | info | `config.risk` (só o relatório de risco) | |
| `other_config` | execution | blocking | qualquer outro campo da configuração (ex.: `random_seed`, `continuous_futures`, campo novo): nada é ignorado em silêncio | |
| `allocator` | allocation | info | B4.2a (última, aditiva): `config.portfolio` — método de alocação e parâmetros (`null` = dimensionamento da própria estratégia). O `portfolio` acima carrega o mesmo valor e fica `explained_by: ["allocator"]` quando difere (mostrar como consequência) | |

Não comparados: `name` (rótulo) e as permissões de execução fora do `config_hash` (`data_quality_override`,
`attributes_pit_override`). As configurações são normalizadas pelo `BacktestConfig` (padrões de campos novos preenchidos); se uma
delas não valida mais (legado), todas são comparadas como gravadas.

**Dados no período (`period_data`, B4.1.5 auditoria H1):** todo run novo grava em `data_snapshot.period_data` (aditivo, fora de
qualquer hash, nenhum número muda) `{version: 1, rule, start, end, inputs: {<entrada>: {hash, rows}}}` — por entrada que o run leu
(a chave do `dataset_hash`: o símbolo de cada listagem, `benchmark:CÓDIGO`, `factor:CÓDIGO`, `series:CÓDIGO`, `fx:PAR`,
`rate:CÓDIGO`), o `dataset_hash` daquele único quadro recortado às linhas de `[start_date, end_date]` (para um nível de série
as-of — coluna única `value` —, mais a última observação antes de `start_date`, a vigente no início). Barras de listagem e câmbio
não levam linha anterior: elas são carregadas a partir do início do aquecimento, que depende da estratégia.
**Limite conhecido (aceito pelo lead):** o valor anterior à janela de barras de listagem e de câmbio (por exemplo o fechamento
anterior ou o fixing de câmbio vigente na primeira barra) não entra em `period_data`; esse histórico é coberto apenas por
`warmup`, `warmup_history` e `dataset`.

**Por que `dataset` pode diferir entre estratégias com os mesmos dados:** o `dataset_hash` cobre as barras de aquecimento, e cada
estratégia carrega o seu aquecimento. A diferença só é atribuída ao aquecimento (`explained_by: ["warmup", ...]`) quando
`period_data` **prova** que as entradas no período são iguais. Com `period_data` ausente (backtest antigo) e aquecimentos
diferentes, a diferença fica `unattributed: ["period_data"]` → aviso ("igualdade dos dados no período não comprovada"), e o
veredito nunca é `comparable` puro. Com o mesmo aquecimento, uma diferença de `dataset` sem outra causa bloqueia.

### Séries, métricas e estabilidade

* **Janela comum** `[max(primeira barra), min(última barra)]`; `null` (e `series`, `metrics.common_window`, `stability` = `null`)
  quando não há sobreposição. `common_window.bars` = barras de cada backtest dentro dela.
* `series.dates` = **união** dos instantes de barra dos backtests dentro da janela comum (instantes UTC como gravados). Um backtest
  sem barra num instante (outro calendário: fim de semana, feriado) tem `null` ali: **nada é preenchido** (o gráfico liga ou
  quebra a linha, sem inventar valor). `series.<campo>[i][k]` = backtest `ids[i]` em `dates[k]`.
* `equity` = patrimônio ÷ patrimônio na primeira barra do backtest dentro da janela comum (crescimento de 1).
* `drawdown` = drawdown do patrimônio restrito à janela comum (pico reiniciado no início comum; igual ao drawdown gravado quando
  as janelas são idênticas). `net_exposure`, `gross_exposure`, `turnover` = colunas gravadas, sem transformação.
* `metrics.full` = métricas gravadas de cada backtest (a sua própria janela). `metrics.common_window` = as mesmas métricas na
  janela comum, cada backtest com o seu próprio fator de anualização gravado; com janelas idênticas são iguais às gravadas.
  `trades` = estatísticas de operações gravadas (janela própria).
* `metrics.samples` (auditoria M2) = todas as métricas escalares **gravadas** por amostra: `{status: "ok", out_of_sample_start,
  full: [...], in_sample: [...] | null, out_of_sample: [...] | null}` (in/out `null` sem corte) — só quando a dimensão `samples`
  é igual; senão `{status: "not_comparable", reason, out_of_sample_start: [valor por backtest]}`.
* `metrics.relative` (auditoria M2) = métricas relativas ao benchmark — só quando a dimensão `benchmark` é igual:
  `{status: "ok", benchmark, stored: {full: [...], in_sample?: [...], out_of_sample?: [...]}, common_window: [{benchmark,
  relative} | null] | null}`; `stored` = blocos `relative` gravados (in/out só com `samples.status` ok e corte); `common_window` =
  `analytics.performance._versus` (o cálculo do `build_report`) sobre o `benchmark_equity` gravado, na janela comum (`null` por
  backtest sem benchmark na janela; o todo `null` sem janela comum). Benchmarks diferentes: `{status: "not_comparable", reason}`;
  sem benchmark: `{status: "no_benchmark"}`.
* `stability.yearly` = anos civis (UTC) da janela comum; `stability.halves` = metades `H1 = [início, meio)` e `H2 = [meio, fim]`,
  com `meio` = ponto médio do calendário da janela comum. Cada subperíodo é medido a partir da última barra **anterior** a ele
  dentro da janela comum (a convenção do corte dentro/fora da amostra), então subperíodos consecutivos encadeiam sem lacuna;
  `max_drawdown` é medido dentro do subperíodo. Por backtest: `total_return`, `annualized_volatility`, `sharpe`, `max_drawdown`,
  `observations` (retornos), `first_bar`, `last_bar` (barra-âncora incluída). Os números de um subperíodo não dependem de barras
  posteriores a ele (testado por truncamento).

## Estudo N estratégias com a mesma configuração (`POST /jobs`, `kind: "strategy_comparison"`, B4.1.5 S5b)

Roda N candidatos (estratégia + parâmetros) sobre **uma** configuração comum. A configuração comum é enviada uma vez, **sem**
`strategy`, `parameters` e `name`; a configuração de cada célula é exatamente esse dicionário mais a estratégia, os parâmetros e o
rótulo do candidato. Janela, ativos, custos, moeda, base de preço, frequência, execução, capital, benchmark e taxa livre de risco
são idênticos **por construção**.

```json
POST /jobs
{"kind": "strategy_comparison", "name": "três estratégias",
 "params": {
   "name": "três estratégias",
   "config": {"assets": ["PETR4", "VALE3"], "start_date": "2020-01-02", "end_date": "2022-12-29", "initial_capital": 100000,
              "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0},
   "strategies": [
     {"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50}, "label": "SMA 10/50"},
     {"strategy": "MOMENTUM", "parameters": {"lookback": 120, "skip": 5}},
     {"strategy": "BUY_AND_HOLD", "parameters": {}, "label": "B&H"}]}}
```

* `params.config`: todo campo de `BacktestConfig` (ver *Objeto de configuração*) exceto `strategy`, `parameters`, `name`.
* `params.strategies`: 2 a 10 candidatos distintos (`{strategy, parameters = {}, label?}`); `label` vira o `name` do backtest da
  célula (entra no `config_hash`, como o nome de qualquer backtest).
* **Envio** (422 antes de enfileirar, nada é criado), nos formatos de `POST /backtests`:
  * erro de campo → corpo do FastAPI `{"detail": [{type, loc, msg, input, ...}]}` com `loc` = `["body", "config", <campo>]` para a
    configuração comum (validada **uma vez**, nunca atribuída ao candidato 0; inclui `strategy`/`parameters`/`name` enviados nela)
    ou `["body", "strategies", i, <campo>]` para um candidato (`label` no lugar de `name`); menos de 2 ou mais de 10 candidatos:
    `["body", "strategies"]`;
  * estratégia desconhecida, parâmetros inválidos e candidato repetido → erro de domínio `{"error": "ValidationError", "detail":
    "strategies[i] (CÓDIGO): <o mesmo texto de POST /backtests>"}` / `"strategies[i] repeats strategies[j] (same strategy and resolved
    parameters)"`. Repetido = mesma estratégia e mesmos parâmetros **resolvidos** (`{}` e os padrões explícitos são o mesmo);
  * trava de versão de **cada** estratégia (`StrategyVersionError`).
  O instante do envio é registrado como instante de conhecimento preferido (como no job `backtest`).
* **Execução (auditoria H3), em três passos:** (1) **passada de download**: cada candidato roda uma vez **sem persistir**, cada um
  numa transação que não segura nada (rollback antes e depois), então todo download que ele precisa — o próprio histórico de
  aquecimento, benchmarks, câmbio, taxa livre de risco, séries — passa pela ingestão isolada da B4.1.0b, antes da primeira gravação
  do estudo; (2) **um único instante de conhecimento**, fixado depois de todos os downloads como no job `backtest`: o instante do
  envio, salvo se uma linha do livro de eventos das listagens do estudo foi vista depois dele (então o relógio do banco, depois dos
  downloads); (3) **passada persistida**: cada célula é um backtest comum e persistido com esse instante — bit a bit o backtest
  avulso da mesma configuração e do mesmo instante (testado; com dados já armazenados e sem eventos novos, igual a `POST /backtests`).
  O custo é ~2× o de N backtests (decisão do lead: correção primeiro). As células rodam uma após a outra. Nada é gravado até a última célula terminar: falha ou
  cancelamento não deixa backtest nem estudo parcial. O cancelamento é verificado antes de cada execução, pelo serviço de dados entre
  chamadas ao provedor e antes do commit. Progresso: `message` = `downloading data k of N: RÓTULO` e depois `backtest k of N:
  RÓTULO` (rótulo = `label` ou código); `stage` = `null` (só o job `backtest` tem estágios).
* **Falha:** `error` = `"strategies[i] (RÓTULO): <erro>"` e `error_detail` no formato do job `backtest` (`{error, error_type,
  detail, http_status, suggestion?, ...}`, com `data_quality_errors` num bloqueio de qualidade) mais `candidate: {index, strategy,
  label}`. Erro inesperado: texto genérico, sem candidato.
* **Resultado do job:** `{research_run_id, backtest_ids, comparable, verdict, knowledge_as_of}` (o instante lido por todas as
  células, ISO-8601 UTC).
* **Estudo salvo:** `GET /research/{research_run_id}` → `kind: "strategy_comparison"`, `strategy: null`, `base_config` =
  configuração comum, `study_params = {strategies}`, `result = {backtest_ids, strategies, common_config, cells: [{index, strategy,
  params, label, backtest_id, config_hash, dataset_hash, valid, error, metrics, in_sample, out_of_sample}], knowledge_as_of,
  comparability, data_tier, engine_version, duration_ms, note}`. Uma linha `research_cells` por candidato.
* **Comparação completa:** `GET /research/{research_run_id}/comparison` (ou `POST /backtests/comparison` com `backtest_ids`):
  o payload de `POST /backtests/comparison` + `research_run_id`, `name`, `missing_backtest_ids` (backtests do estudo apagados
  depois, na ordem dos candidatos; `[]` quando nenhum) e `missing_note` (texto, `null` quando nenhum). Com menos de 2 backtests
  restantes: **409** `{"error": "StudyBacktestsDeleted", "research_run_id", "missing_backtest_ids", "detail"}` (as métricas por
  célula continuam em `GET /research/{id}`). Apagar o estudo não apaga os backtests.
* **Contagem de tentativas (`prior_trials`, Deflated Sharpe cumulativo):** conta só estudos `sensitivity` e `walk_forward`. As N
  células contam exatamente como N backtests avulsos (não entram), então o contador não é inflado nem zerado pelo estudo.
* Sem migração e sem mudança em `ResearchSpec` / tipos de estudo: nenhum `spec_hash` muda.

## Estudo N métodos de alocação na mesma configuração (`POST /jobs`, `kind: "allocator_comparison"`, B4.2a P3)

O mesmo padrão do estudo *N estratégias*, variando o **método de alocação**: a configuração comum (com `strategy` e `parameters`)
é enviada uma vez **sem** `portfolio` e `name`; a célula i é esse dicionário mais `methods[i].portfolio` (um `PortfolioConfig`
completo: `method` + parâmetros, inclusive `"strategy"`) e o rótulo (`name`).

```json
POST /jobs
{"kind": "allocator_comparison", "name": "três alocações",
 "params": {"name": "três alocações",
   "config": {"assets": ["PETR4", "VALE3", "ITUB4"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": "2020-07-01",
              "end_date": "2022-12-29", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0},
   "methods": [{"portfolio": {"method": "equal_weight", "rebalance": "M"}, "label": "Pesos iguais"},
               {"portfolio": {"method": "inverse_vol", "lookback": 63}},
               {"portfolio": {"method": "min_variance", "rebalance": "Q", "constraints": {"max_weight": 0.6}}}]}}
```

* 2 a 10 métodos distintos. **Repetido** (auditoria LOW-6) = produziria o mesmo backtest: mesmo `method` e mesmos campos que **o
  método usa**, com os padrões preenchidos (restrições padrão explícitas = omitidas; um campo não usado é ignorado) →
  `"methods[1] repeats methods[0] (same method and the same parameters it uses, after defaults)"`. Campos usados por método
  (`research.allocator_comparison.USED_FIELDS`): `strategy` nenhum (não há alocador); `equal_weight` rebalance; `fixed_weight`
  rebalance, weights; `inverse_vol` / `risk_parity` / `momentum` rebalance, lookback; `vol_target` rebalance, lookback,
  target_vol; `min_variance` / `max_diversification` rebalance, lookback, covariance, constraints; `max_sharpe` os mesmos +
  expected_returns; `hrp` rebalance, lookback, covariance.
* **Envio** (422, nada enfileirado): `portfolio`/`name` na configuração comum → `loc = ["body", "config", "portfolio"]`; erro de
  campo da configuração comum → `["body", "config", ...]` (validada uma vez); de um método → `["body", "methods", i, "portfolio",
  ...]` (`label`: `["body", "methods", i, "label"]`); parâmetros inválidos da estratégia → `"config (CÓDIGO): ..."`;
  **RULE_BUILDER é recusado** (`ValidationError`: ele dimensiona as próprias posições e o `BacktestConfig` recusa com ele qualquer
  método que não seja `strategy`; um estudo de ≥ 2 métodos distintos sempre tem um); trava de versão da estratégia.
* **Execução:** a do estudo *N estratégias* (passada de download, **um** instante de conhecimento, passada persistida de backtests
  comuns — bit a bit o backtest avulso da mesma configuração e instante, testado), um único commit: falha ou cancelamento não deixa
  nada. Falha: `error` = `"methods[k] (RÓTULO ou método): ..."`, `error_detail.candidate = {index, method, label}`.
* **Resultado do job:** `{research_run_id, backtest_ids, comparable, verdict, knowledge_as_of}`. **Estudo salvo** (`kind:
  "allocator_comparison"`): `study_params = {methods}`, `result = {backtest_ids, methods, common_config, cells: [{index, method,
  portfolio, label, strategy, params, backtest_id, config_hash, dataset_hash, valid, error, metrics, in_sample, out_of_sample}],
  knowledge_as_of, comparability, data_tier, engine_version, duration_ms, note}`; `research_cells.params = {portfolio}`.
* **Comparação:** `GET /research/{id}/comparison` — o MESMO payload e a mesma tela do estudo de estratégias (sem ranking, sem cor de
  vencedor). Na comparabilidade a diferença é da classe `allocation` (dimensão `allocator`); `portfolio` (classe strategy) a segue
  (`explained_by: ["allocator"]`); `warmup_history` só a segue quando o requisito de aquecimento difere e cada run o cumpriu (ver a
  tabela de dimensões). Vereditos de comparações existentes inalterados (as fixtures de comparação ganharam só a chave
  `differences.allocation: []` e a dimensão `allocator` no fim).
* **`prior_trials`:** as N células contam zero (como no estudo de estratégias); revisto na B4.3.

## Pesquisa de carteira de um backtest gravado (B4.2a P1 / P2)

Somente leitura sobre o que o run gravou (nenhum número gravado muda); runs antigos são servidos e dizem o que não gravaram.
Pesos = exposição com sinal ÷ patrimônio da barra (`backtest_positions.weight`; futuro pelo nocional contratos × preço ×
multiplicador).

### `GET /backtests/{id}/exposure?by=asset_class&by=currency&by=country&by=sector`

`{backtest_id, status: ok|not_recorded, reason, currency, dates, total: {long, short, net, gross}, recorded: {gross, net}, cash,
receivable, dimensions: {<dim>: {status: "ok", groups: [{key, long, short, net, gross, symbols}], unknown_reasons, rule} |
{status: "absent", reason}}, reconciliation: {tolerance, bars, bars_compared, max_abs_diff_gross, max_abs_diff_net, ok,
dimensions: {<dim>: {bars_compared, max_abs_diff_gross, max_abs_diff_net, ok}}}, classification: {knowledge_instant,
knowledge_instant_source, knowledge_instant_fallback, knowledge_instant_note, visibility}, note}`.

* `reconciliation`: os piores desvios entre as dimensões e `ok` = E lógico de todas (auditoria LOW-1); `ok: null` (nada provado)
  quando nenhuma barra pôde ser comparada (LOW-2). Barras com patrimônio ≤ 0 (o run não grava exposição ali) são **lacunas**:
  `null` em `total` e nos grupos, nunca 0% (LOW-5). Nenhum `-0.0` é servido (LOW-3).
* `knowledge_instant_fallback: true` (+ `knowledge_instant_note` em pt-BR) quando o run não gravou `event_knowledge.as_of` nem
  `universe.attributes_pit.as_of` — vale para **qualquer** run sem conhecimento de eventos corporativos e sem critério de atributo
  no universo, não só para runs antigos; então K = `created_at` (limite superior) (LOW-4).

* Por grupo e barra: `long` = soma dos pesos positivos, `short` = **módulo** da soma dos negativos, `net = long - short`,
  `gross = long + short`. Os grupos particionam a carteira; listagem sem classificação vai para o grupo `unknown` (conta na soma,
  nunca adivinhada). **Aceite:** em toda barra Σ gross dos grupos = `gross_exposure` gravado e Σ net = `net_exposure`
  (tolerância 1e-9, `reconciliation`); barras com exposição gravada nula (patrimônio ≤ 0) ficam fora da comparação. `cash` =
  caixa ÷ patrimônio (nocional de futuro não é caixa: com futuros, caixa + pesos à vista + recebível = 1); `receivable` só em runs
  rules_v7+ (`null` = não gravado).
* **Regra de classificação (ponto no tempo):** instante de conhecimento K do run = `data_snapshot.event_knowledge.as_of`, senão
  `data_snapshot.universe.attributes_pit.as_of` (o que um rerun lê), senão `created_at` (limite superior); versões do livro de
  atributos importadas depois de K nunca são lidas. Uma versão vale na barra t se é válida na data de t **e** conhecida no
  timestamp gravado da barra (`available_at` de uma linha evidenciada, `imported_at` das demais; a última `valid_from` na maior
  versão visível; nada depois de `valid_to`). O timestamp de uma barra diária é 00:00 UTC da sessão, antes do fechamento: nunca
  olha para frente (no pior caso a classe aparece uma barra depois). Linhas que o run leu sob `attributes_pit_override` são lidas
  estritamente aqui.
  * `asset_class`: `future` para listagem que o run margeou como futuro (`data_snapshot.futures`); senão só as linhas
    `asset_class` do livro — o cadastro (`assets.asset_class`) não tem histórico e nunca é lido (política rules_v10).
  * `currency`: moeda de negociação gravada pelo run por listagem (`data_snapshot.assets[].currency`) — exatamente a usada.
    Limite: agrupamento pela moeda de cotação, não decomposição de risco cambial (par de câmbio: exposição econômica à moeda base;
    futuro em outra moeda: risco cambial só no P&L diário).
  * `country`: país da **listagem**, só linhas `listing_country` do livro (nunca `assets.market`, nada derivado da bolsa).
  * `sector`: linhas `sector` do livro; a dimensão vem `absent` (com o motivo) se nenhuma listagem mantida tem linha visível em
    alguma barra.
* Runs antigos: listagem sem `listing_id` gravado → `unknown` (classe/país) com o motivo; moeda não gravada → `unknown`; sem
  posições gravadas → `status: not_recorded`.

### `GET /backtests/{id}/costs`

`{backtest_id, currency, initial_capital, status, reason, totals: {commission, slippage, roll, trading_costs, orders, rebalances,
turnover, annual_turnover}, effective: {slippage, trading_costs, orders_filled_better_than_reference, note}, recorded:
{total_commission, total_slippage, number_of_orders, annual_turnover}, reconciliation:
{tolerance, commission, slippage, orders: {detailed, recorded, difference, status: ok|different|not_recorded}, ok}, carry: {status, interest, financing, borrow_fee,
note}, tax: {status: estimate|none|not_recorded, tax_on_gains, tax_on_income, note}, fx: {status: "not_modelled", note},
cost_drag: {value, annualized, years, of_initial_capital, bars_excluded, definition, limits, cross_check: {risk_report,
difference}}, rebalances: [{date, signal_dates, orders, buys, sells, rolls, commission, slippage, roll, total,
slippage_effective, total_effective, turnover, equity_before, cost_fraction}]}`.

* **Slippage registrado × efetivo:** o efetivo = quantidade com sinal × (preço executado − referência) × multiplicador (de
  `data_snapshot.futures`, 1 para à vista) é o que reduziu o patrimônio; por barra, comissão + slippage efetivo + rolagem = custo de
  negociação do motor, exatamente. O registrado (`slippage_cost` = |quantidade| × referência × taxa) é igual exceto numa ordem
  executada do lado favorável da referência: o motor escolhe o lado do slippage pelo preço de referência e a quantidade pelo preço
  com slippage; quando os sinais divergem (ordem minúscula perto do alvo, visto no run real alavancado com vendas a descoberto) o
  patrimônio ganha o slippage e o registro o conta como pago (`effective.orders_filled_better_than_reference`). Nenhum número
  gravado muda; os dois são servidos. Só em runs `rules_v0..v10`: em `rules_v11` (engine 0.17.0) essa ordem não é enviada, então
  registrado = efetivo e `orders_filled_better_than_reference` = 0.

### `GET /backtests/{id}/capacity` (B4.2c, `rules_v11`)

`{backtest_id, status: "recorded"|"not_recorded", reason_code: null|"rules_before_v11"|"not_daily", reason, execution_rules,
engine_version, capacity, warnings}` — `capacity` = `data_snapshot.capacity` do run (só runs `rules_v11` em barras diárias; em outra
frequência `reason_code: "not_daily"`): `{rule: "adv_participation_v1", slippage_side: "sized_side_v1", adv_lookback,
adv_definition, max_participation (null = sem limite), warning_threshold (0.10), orders_measured, orders_unmeasured,
orders_unmeasured_zero_volume, orders_exempt,
orders_capped, orders_dropped_by_cap, notional_intended, notional_not_executed, share_not_executed, max_participation_observed:
{value, symbol, decision_date, execution_date} | null, orders_side_undefined, assets: [{symbol, status: measured|exempt, reason:
null|futures|asset_class, reason_text, orders_measured, orders_unmeasured, orders_unmeasured_zero_volume, orders_exempt, orders_capped,
notional_intended, notional_not_executed, max_participation}]}` (uma entrada por ativo com ordem, sem truncamento; do pior para o
melhor: valor não executado, maior participação, símbolo; uma compra zerada pelo corte de caixa não é ordem e não conta);
`warnings` = avisos do run com os códigos `capacity_exceeded`, `participation_capped`, `participation_cap_exempt`. Participação de
uma ordem = valor executado / ADV conhecido na decisão (definição em BACKTEST_METHODOLOGY §2, "Liquidez e capacidade"). Runs
anteriores (`rules_v0..v10`): `status: "not_recorded"`, `capacity: null`, com o motivo — nunca reconstruído com o volume armazenado
hoje. 404 para id desconhecido.

* Tipos de custo = o que o motor grava por ordem: `commission` (ordens de negociação), `slippage` (`slippage_cost` de todas),
  `roll` (as duas pernas de uma rolagem de futuro carregam juntas comissão + slippage da rolagem como `commission`; não são
  separadas de novo com parâmetros de hoje). Carrego (juros, financiamento, aluguel) só em totais (`data_snapshot.carry`); imposto
  é estimativa ao lado da curva antes de impostos; nenhum custo de câmbio é modelado.
* **Aceite / conciliação:** `commission + roll` = `total_commission` gravado, `slippage` = `total_slippage`, nº de ordens =
  `number_of_orders`, com |diferença| ≤ 1e-9 × max(1, |gravado|) (as partes são somadas separadamente); por rebalanceamento,
  `total_effective` = custo de negociação da barra no motor e `turnover` = giro gravado da barra. Um total não gravado é
  `status: "not_recorded"` para aquele tipo, nunca uma falha (auditoria LOW-7); `ok` = E lógico dos tipos gravados, `null` quando o
  run não gravou nenhum (nenhuma ordem). Ver *Limitações conhecidas* em `docs/BACKTEST_METHODOLOGY.md` para o slippage do lado
  favorável.
* **Cost drag** = Σ_t custos de negociação efetivos_t ÷ patrimônio_{t-1} (patrimônio inicial antes da primeira barra): a perda de retorno
  aritmético atribuída aos custos; = − contribuição `trading_costs` do relatório de risco gravado (`cross_check`). **Limite:**
  decomposição contábil dos custos registrados, NÃO um backtest refeito sem custos (sem custos o caixa e o tamanho das ordens
  seguintes seriam outros; não há contrafactual exato barato). `annualized` = valor ÷ anos do run.

### `GET /backtests/{id}/orders/page`

`offset` (≥ 0, padrão 0), `limit` (1..500, padrão 50), `sort` ∈ `seq | exec_ts | signal_ts | symbol | side | quantity |
fill_price | commission | slippage_cost | cost` (padrão `exec_ts`), `order` = `asc | desc`, `symbol` (exato, sem diferenciar
maiúsculas). Empate sempre desfeito por `seq`. → `{backtest_id, total, offset, limit, sort, order, symbol, symbol_requested,
symbols, items: [{seq, exec_ts, signal_ts, symbol, side: buy|sell, reason: rebalance|roll_out|roll_in, status: "filled", quantity,
ref_price, fill_price, commission, slippage_cost, cost}]}`. `symbol` = o símbolo gravado que casou (`null` se nenhum casou: `total`
0), `symbol_requested` = o texto enviado. `seq` = posição 1-based na lista de ordens do motor (posto do id da linha dentro do run,
não é id de banco). Só ordens executadas são gravadas (as não executadas aparecem apenas nos avisos do run). Custo por requisição:
duas consultas — contagem por símbolo do run (dá `symbols`, o símbolo casado e `total`) e a página (janela `row_number` sobre as
ordens do run).

### `GET /backtests/{id}/risk/ex-ante?lookback=&confidence=` (B4.2b P6)

Risco previsto em cada rebalanceamento executado × risco realizado até o seguinte. `lookback` 20..5000 e `confidence`
0.8..0.999 opcionais (padrão: `risk` do run, senão 252 / 0.95; `settings.source` = `run` | `query`); estimador de covariância =
`risk.covariance` do run. → `{backtest_id, status: ok|not_recorded, reason, settings, estimator, price_source, benchmark: {code,
status: ok|absent, reason}, points: [{date, status: ok|"DATA NOT AVAILABLE"|"no positions", reason, window_bars, predicted:
null|{volatility, var_parametric, var_historical, es_historical, beta, tracking_error, benchmark_reason, cash_weight, assets:
[{symbol, weight, volatility, ctr, risk_share}]}, realized: {start, end, bars, volatility, tracking_error, return}}],
excluded_assets: [{symbol, reason}], note}`.
* Datas de previsão = barras em que o run EXECUTOU ordem que não seja rolagem; a previsão em t usa só os pesos gravados no fechamento
  de t e retornos de barras ≤ t (não muda quando qualquer linha posterior muda: testado com truncamento e corrupção, no banco).
* Retornos = retorno total por unidade da posição carregada de t−1: preço gravado (valor de mercado ÷ quantidade) × fator da
  quantidade que mudou sem ordem (bonificação), só onde o ativo estava em carteira nas duas barras e só dentro do run (o aquecimento
  não é gravado) → ativo sem `lookback` retornos em t = `DATA NOT AVAILABLE` com os ativos nomeados. Na barra de rolagem de um
  futuro, o retorno é o do contrato antigo (referência do roll_out). Ponto não ok com o motivo (pt-BR): segura um futuro em outra
  moeda (`excluded_assets`, pelo registro do run) ou a janela tem barra com fluxo que o run não grava por barra (proventos em
  caixa, cupom, resgate, fração em dinheiro) num ativo mantido — detectada só com as linhas até aquela barra (identidade do
  patrimônio com o carrego reconstruído do caixa e do CDI gravados).
* Estimador = o do relatório de risco (`risk.attribution.ex_ante`: σ_p, MCTR/CTR, VaR paramétrico e histórico, ES); beta =
  w'Σ_ab/σ_b² e TE = √(v'Σv) × √ppy, v = [w, −1], com UMA Σ estimada conjuntamente em [ativos | benchmark] (curva gravada), mesmo
  estimador e janela; volatilidade/CTR/VaR da Σ só dos ativos (com `ledoit_wolf` os dois blocos de ativos diferem levemente). Nenhum estimador novo. Realizado: desvio-padrão anualizado (ddof 1) dos retornos da carteira em (t, próxima
  data] e da diferença para o benchmark; `null` com menos de 2 retornos.

### `GET /backtests/{id}/attribution?by=asset_class|currency|country|sector&period=M|Q|A` (B4.2b P6)

Contribuição de cada grupo para o retorno, por período e encadeada no tempo. → `{backtest_id, status, reason, dimension, period,
dimension_status: ok|absent, dimension_reason, partial, non_separable: [{symbol, reason}], linking: {method: "carino",
definition}, total: {start, end, portfolio_return, sum_of_returns, groups: [{key, linked, arithmetic, symbols}], costs: {linked,
arithmetic}, other: {linked, arithmetic, includes_non_separable}, check:
{sum_linked, difference, sum_arithmetic, linking_reason}}, periods: [{label, start, end, portfolio_return, groups: {key: linked},
costs, other}], unknown_reasons, reconciliation: {tolerance, assets: {SYM: {reconstructed, stored, difference, status}}, other,
costs, ok, notes}, classification: {..., rule}, brinson: {status: "not_available", reason}, note}`.
* Contribuição de barra do ativo j: (VM_t − VM_{t−1} − fluxo_t) ÷ patrimônio_{t−1}, VM = valor de mercado gravado, fluxo = quantidade
  com sinal × referência × multiplicador das ordens gravadas (pernas de rolagem incluídas) — o P&L por ativo do motor a preços de
  referência para os ativos SEPARÁVEIS (sem entrada que o run não grava por barra); custos = −(comissão + slippage com sinal) ÷
  patrimônio_{t−1} (o custo de negociação do motor). Não separáveis (fora dos grupos, `non_separable` com motivo pt-BR, `partial:
  true`): futuro em outra moeda, e ativo cuja soma reconstruída difere do total por ativo gravado no relatório de risco (proventos em
  caixa, cupons, resgate, fração em dinheiro; sem relatório gravado: todos, se o run registrou essas entradas). `other` = r_t − Σ
  separáveis − custos = carrego + P&L dos não separáveis + o que não é gravado por barra. A soma é r_t exatamente, toda barra
  (barras 1..T−1, os períodos dos retornos do run).
* Grupo do ativo na barra t = rótulo ponto no tempo em t (mesma regra e blocos de `/exposure`; `unknown` é um grupo de verdade).
* Encadeamento de Carino: k_t = ln(1+r_t)/r_t (1 se r_t = 0), k = ln(1+R)/R; encadeado = Σ_t c_t k_t / k. Σ dos componentes
  encadeados = retorno composto R (no período: o retorno composto do período), exatamente; `arithmetic` = Σ_t c_t (soma = soma dos
  retornos). Indefinido com retorno de barra ≤ −100% (`linking_reason`).
* `reconciliation`: separável: Σ reconstruído × total por ativo gravado (ex-post), |dif| ≤ 1e-9 × max(1, |gravado|); não separável:
  `status: "not_separable"`, `reconstructed: null` (nenhum número errado), `stored` mostrado; `other` × carrego gravado + totais
  gravados dos não separáveis; `notes` em pt-BR. Barra de ruína: valores nulos e `check.linking_reason` (pt-BR), nunca NaN.
* Brinson (alocação / seleção / interação, Brinson-Fachler encadeado por Carino; implementado em
  `analytics/attribution_groups.brinson_*`) exige benchmark com constituintes e pesos conhecidos. Nenhum run pode ter um hoje (o
  benchmark é uma série única: índice, ativo ou taxa) → sempre `{status: "not_available", reason}` ("este backtest não tem
  benchmark" / "o benchmark X é uma série única ...: o run não registra constituintes nem pesos por grupo, e eles não são
  inventados").

## Robustez (B4.3)

Somente leitura sobre o que a execução gravou (ou um estudo que só orquestra backtests avulsos). Definições, citações, limiares e
decisões em `docs/ROBUSTNESS.md`; formas exatas e fixtures reais em `backend/tests/fixtures/robustness/`. Sem nota geral, ranking
ou cor de vencedor.

### `GET /robustness/crisis-windows`
`{version: "crisis_windows_v1", windows: [{key, label, region: "global"|"BR", start, end, definition, sources: [{title,
publisher, url, date}]}], note}` — lista versionada; cada data com fonte.

### `GET /backtests/{id}/robustness`
Um único payload para a aba "Robustez": `status` (`ok` | `not_recorded` sem série gravada), `periods_per_year` (fator gravado),
`has_benchmark`, e os blocos (cada um com `status` `ok` | `not_available` + `reason`):
* `sharpe`: `observations`, `sharpe_per_period`, `sharpe_annualized`, `stored_sharpe`, `skewness`, `kurtosis` (Pearson), `psr`
  (SR* = 0), `dsr` {`value`, `n_trials`, `sharpe_variance_per_period`, `expected_max_sharpe_per_period`, `trials`: {`n_trials`,
  `backtests`, `cost_studies`, `study_cells`, `with_sharpe`, `comparable` {start, end, backtests, study_cells}, `counted_at`,
  `rule`}}, `threshold` 0.95, `definition`, `citation`. N = tentativas distintas entre os runs e estudos gravados em `counted_at`
  (pode DIMINUIR se runs / estudos forem apagados: o DSR de um run gravado não é fixo); V só de Sharpes da mesma amostra (mesmas
  datas); regra completa em `trials.rule` e docs/ROBUSTNESS.md. Ruína (patrimônio <= 0) → PSR / DSR `not_available`.
* `drawdown`: `max_drawdown`, `peak` / `trough` / `recovery`, `recovered`, `months_peak_to_trough`, `months_to_recovery`,
  `months_underwater`, `ulcer_index`, `ruin_date`, `ruin_note`, `benchmark` {`max_drawdown`, `ulcer_index`, `bars`, `first`,
  `last`, `strategy_max_drawdown`, `strategy_ulcer_index`, `note`} | null (estratégia e benchmark nas MESMAS barras).
* `crisis_windows`: `{version, items: [janela + coverage full|partial|none, coverage_note, effective_start, effective_end, bars,
  return, max_drawdown, benchmark_return, benchmark_max_drawdown, excess_return], note}`.
* `regimes`: `rule` {key `benchmark_vol_terciles_v1`, lookback 63, min_history 252, description}, `regimes` [{key low|mid|high,
  label, bars, share, annualized_return, annualized_volatility, annualized_excess_return, sharpe, total_return,
  benchmark_annualized_return, enough_bars}], `unclassified_bars`, `uninformative_bars`, `ruin_note`, `dates`. `not_available`
  quando o benchmark gravado é série de taxa / índice ou instrumento sintético, ou quando nenhuma janela de volatilidade é
  informativa (acúmulo de taxa, série em degraus ou parada).
* `heatmap`: `basis` real|nominal (+ `basis_note`), `start_years`, `horizons`, `nominal` / `real` (matrizes [ano][horizonte],
  null fora do run; `real` null quando nominal), `periods`, `deflator` {series IPCA, status, months, note}, `definition`,
  `ruin_note`.
* `criteria`: 10 linhas na ordem psr, dsr, pbo, max_drawdown, ulcer_index, recovery, worst_window, cost_break_even,
  regime_dispersion, delay_break_even (V12; unidade `bars`; só para célula de um estudo `delay_sensitivity`, senão not_available):
  {key, label, value, unit (probability|fraction|months|cost_fraction|sharpe|bars), status
  ok|attention|info|not_available, reason, threshold, source, study_id}. `not_available` ⇒ `value` nulo; `info` = há valor mas
  a regra não tem referência (ex. sem benchmark; motivo "sem referência ...").

### `GET /backtests/{id}/robustness/shock?move=-0.2&date=YYYY-MM-DD&override=SIMB:-0.3`
Choque instantâneo LINEAR nas posições gravadas na última barra ≤ `date` (padrão: última barra): `ΔV/V = Σ peso × choque`. Não é
uma nova simulação. `move` ∈ [−1, 1] obrigatório; `override` repetível. Resposta: `date`, `equity`, `pnl`, `pnl_fraction`,
`equity_after`, `ruin` (patrimônio após o choque <= 0) + `ruin_note`, `gross_exposure`, `net_exposure`, `cash_weight`,
`positions` [{symbol, weight, move, pnl, pnl_fraction}] (|pnl| desc), `method` (o choque é um retorno de PREÇO de cada posição,
inclusive renda fixa e nocional de futuros, não um choque de taxa); `status: not_available` sem posições ou data anterior à
primeira barra. 422: faixa / formato / símbolo nunca
mantido pelo run.

### `GET /research/{id}/robustness`
Só estudos `walk_forward` (outro tipo → 422): `oos` {observations, sharpe_per_period, sharpe_annualized: null, stored_oos_sharpe,
skewness, kurtosis, psr, risk_free_note}, `dsr` (N = estudos walk-forward da mesma estratégia, ativos e frequência gravados em
`counted_at`; V só das trilhas com as mesmas datas; `trials` {n_trials, walk_forward_studies, with_sharpe, counted_at, rule}).

### Estudo custo × slippage (`POST /jobs`, `kind: "cost_sensitivity"`)
`params`: `{name?, config: <BacktestConfig sem commission / slippage / name>, commissions: [1..6 valores distintos em [0, 0.1]],
slippages: [idem], metric?: excess_return (padrão) | cagr | total_return | sharpe}`; 2 a 25 células. 422 antes de qualquer job:
estrutura (`body.config.<campo>`), `commission` / `slippage` / `name` no `config`, duplicados, faixa, número de células,
parâmetros da estratégia. Cada célula = o backtest avulso da configuração com aquela comissão e slippage e `name` nulo (mesmo
`config_hash`), um instante de conhecimento, um commit; falha ou cancelamento não deixa nada; falha nomeia a célula
(`error_detail.candidate = {index, commission, slippage}`). Resultado do job: `{research_run_id, backtest_ids, knowledge_as_of}`.
Estudo (`GET /research/{id}`, kind `cost_sensitivity`): `backtest_ids` (slippage externo, comissão interno), `commissions`,
`slippages`, `metric`, `common_config`, `cells` [{index, commission, slippage, strategy, backtest_id, config_hash, dataset_hash,
metrics}], `matrix` {rows: slippage, columns: commission, values}, `break_even` {metric, label: "interpolado", definition,
along_commission [{slippage, status crossed (só o padrão + … + − … − sem lacuna)|always_positive|always_non_positive|
not_computable, commission, between}],
along_slippage [...]}, `knowledge_as_of`, `data_tier`, `engine_version`, `duration_ms`, `note`. O atraso de execução é um estudo
separado (abaixo).

### Estudo atraso de execução (`POST /jobs`, `kind: "delay_sensitivity"`; V12, `rules_v12`)
`params`: `{name?, config: <BacktestConfig sem execution_delay / name>, delays: [2..6 inteiros distintos em 1..10], metric?:
excess_return (padrão) | cagr | total_return | sharpe}`. 422 antes de qualquer job: estrutura (`body.config.<campo>`),
`execution_delay` / `name` no `config`, duplicados, faixa, número de atrasos, parâmetros da estratégia. Cada célula = o backtest
avulso da configuração com aquele `execution_delay` (1 = ausente) e `name` nulo (mesmo `config_hash`), um instante de conhecimento,
um commit; falha ou cancelamento não deixa nada; falha nomeia a célula (`error_detail.candidate = {index, delay}`). Resultado do job:
`{research_run_id, backtest_ids, knowledge_as_of}`. Estudo (`GET /research/{id}`, kind `delay_sensitivity`): `backtest_ids` (na
ordem dos atrasos), `delays`, `metric`, `common_config`, `cells` [{index, delay, strategy, backtest_id, config_hash, dataset_hash,
metrics}], `values` (a métrica por atraso), `break_even` {metric, label: "interpolado", definition, status
crossed|always_positive|always_non_positive|not_computable, delay, between}, `knowledge_as_of`, `data_tier`, `engine_version`,
`duration_ms`, `note`. As células não contam como tentativas no DSR.

## Comparação unificada e relatório HTML (B4.4 U1 / U2)

Somente leitura, aditivo: nenhum número, hash ou versão gravado muda; os endpoints de comparação existentes
(`/backtests/comparison`, `/backtests/compare`, `/research/{id}/comparison`) mantêm o contrato. Ownership (modo `jwt`): os quatro
caminhos novos estão declarados em `api/policy.py` (`/research/{id}/cells` e os dois relatórios por `owned`, `POST /comparison/unified`
por `OWNER_SCOPED`); objeto de outra conta → 404 igual ao inexistente.

### `GET /research/{id}/cells`
Células do estudo na ordem de gravação, com o `index` (0-based) a que a comparação se refere:
`{research_run_id, kind, name, count, cells: [{index, fold, strategy, params, valid, error, config_hash, dataset_hash, metrics,
backtest_id, comparable, comparable_reason}]}`. Tipos com células: `sensitivity`, `walk_forward`, `strategy_comparison`,
`allocator_comparison`, `cost_sensitivity` (outro tipo → 422; id desconhecido → 404). `backtest_id`: o backtest persistido da célula
(estudos de comparação e de custo; `null` em sensibilidade / walk-forward). `comparable: false` + motivo em pt-BR para célula inválida
(sem `config_hash`) e para célula cujo backtest foi apagado.

### `POST /comparison/unified`
Corpo `{items: [ref, ...]}`, 2 a 10 itens, estrito (`extra` proibido); `ref` = `{kind: "backtest", id}` ou
`{kind: "study_cell", study_id, index}`. O primeiro item é a referência de todas as diferenças.

* Célula de estudo com backtest persistido (`strategy_comparison`, `allocator_comparison`, `cost_sensitivity`): o item É esse backtest
  (config, snapshot, série, métricas) e guarda a procedência em `study` (verificado contra o `config_hash` da célula, senão 422;
  backtest apagado → 404).
* Célula de `sensitivity` / `walk_forward` (nunca foi um backtest gravado): a configuração é RECONSTRUÍDA pela regra do próprio estudo
  (config base com `parameters = cell_parameters(...)`, `name = null`; walk-forward: janela de TREINO da dobra e sem
  `out_of_sample_start`) e VERIFICADA: o `config_hash()` reconstruído tem de ser igual ao gravado na célula; senão, ou se a célula é
  inválida, 422 — a configuração nunca é adivinhada (`config_origin: "reconstructed_verified"`). Snapshot de dados, regras de execução,
  camada de dados, hash de implementação da estratégia, barras reais, anualização e série NÃO foram gravados pela célula: aparecem como
  `not_recorded` (com o motivo), as dimensões correspondentes da comparabilidade ficam `unknown` (nunca `rules_v0` por convenção).
* Mesma execução por dois caminhos (o backtest e a célula que é ele; a mesma célula duas vezes) → 422.

Resposta (`schema: "unified_comparison_v1"`): `items` (por item: `index`, `ref`, `kind`, `label`, `backtest_id`, `has_series`, `study`,
`config_origin`, `config_hash`, `dataset_hash`, `engine_version`, `created_at`, `strategy {code, parameters, version,
implementation_hash}`, `rules_version`, `data_tier`, `window`, `not_recorded [{field, reason}]`), `comparability` (o payload de
`analytics.comparison.comparability`: as MESMAS classes `strategy` / `data` / `execution` / `allocation`, efeitos `blocking` / `caveat` /
`info`, `explained_by`, `verdict`; igual ao de `POST /backtests/comparison` para os mesmos backtests), `config_diff`, `metrics`, `series`,
`series_note`, `note`.

`config_diff`: `{reference: 0, equal, entries, by_class, note}`; `equal` = nenhuma entrada com `status: "different"`. Cada entrada:
`{path, source, dimension, class, effect, status, values, absent_in, missing_items, explained_by, list_diff?}`.

* `source: "config"`: folha da configuração normalizada (`parameters.fast_period`, `commission`, `portfolio.method`,
  `liquidity.max_participation`); listas (ativos) são folhas, com `list_diff {item: {added, removed, order_only}}` em relação ao item 0;
  chave ausente de um item → `null` + `absent_in`. A dimensão vem de uma tabela fixa chave → dimensão (`KEY_DIMENSION`; um teste falha
  se a comparabilidade cobrir uma chave sem mapeamento); `class` / `effect` / `explained_by` são os da MESMA chamada de comparabilidade
  (nenhuma segunda classificação).
* `source: "recorded"`: dimensão gravada que não vem da configuração (`execution_rules.version`, `strategy_implementation.*`,
  `warmup`, `window_actual.*`, `dataset`, `engine_version`, `period_data` / `data_evidence` com os insumos que diferem...) quando
  `different`; quando algum item não a gravou, `status: "not_recorded"` com `missing_items` e o que os outros gravaram em `values`.
* `source: "derived"`: `data_tier.tier` / `.providers` / `.exploratory_providers` (informativo, classe `data`, efeito `info`).
* Ordem estável: classe (strategy, allocation, execution, data), fonte (config, recorded, derived), caminho. Sem ranking, nota ou
  direção (melhor / pior).

`metrics`: `{keys, basis, values, common_window, note}` — métricas gravadas (backtest: amostra `full`; célula: as da célula; chave não
gravada → `null`); `common_window`: recálculo sobre a série gravada na janela comum, só para itens com série. `series`: `null` ou
`{items, common_window, dates, equity (crescimento de 1), drawdown, net_exposure, gross_exposure, turnover}` para os itens com série
(≥ 2); `series_note` diz quais itens ficaram de fora e por quê.

### `GET /backtests/{id}/report` · `GET /research/{id}/report`
Relatório HTML autossuficiente, gerado no servidor só com o que está gravado (`text/html; charset=utf-8`). Parâmetro `stamp` (padrão
`false`). Cabeçalhos: `X-Report-Version: report_v1`, `X-Report-Sha256` (hash do corpo determinístico), `Cache-Control: no-store`,
`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; ...`, `Content-Disposition: inline; filename="relatorio_<tipo>_<id8>.html"`.
404 para id desconhecido.

* Backtest: identificação e reprodução (hashes, versões do motor / regras, estratégia), configuração gravada, métricas gravadas
  (estratégia por amostra, benchmark, relativas), gráficos SVG estáticos (crescimento de 1 e drawdown, ≤ 300 pontos por série), avisos
  (até 200), camada de dados e licenças como gravadas, painel de robustez (critérios, PSR / DSR com N, janelas de crise, regimes),
  metodologia, determinismo. Valor não gravado: `não gravado` + motivo.
* Estudo: identificação, configuração, resultado por tipo (sensibilidade: grade, diagnósticos, sobreajuste, células; walk-forward:
  dobras, fora da amostra, curva, PSR / DSR; comparações: veredito gravado e células; custo × slippage: matriz e ponto de equilíbrio
  `interpolado`; Monte Carlo / fatores: todo escalar gravado com o seu caminho), avisos, camada e licenças, metodologia, determinismo.
* Determinismo: o corpo é função pura do run / estudo gravado e do código do relatório; mesmo run + mesmo conteúdo gravado → mesmos
  bytes. O DSR (N de tentativas), o PBO (estudo de sensibilidade mais recente da mesma chave) e o ponto de equilíbrio de custo dependem
  de OUTROS registros e estão rotulados assim no relatório; o instante da contagem não é impresso. O único valor de relógio é o
  instante de geração: só com `?stamp=true`, depois da linha `<!-- fim-do-corpo-deterministico -->` (o `X-Report-Sha256` cobre tudo
  até essa linha nos dois modos).
* Autossuficiente e seguro: um arquivo, `<style>` e SVG embutidos, nenhum `<script>`, `<link>`, `<img>`, `src=` ou recurso externo
  (só âncoras `#`); todo texto dinâmico (nomes, parâmetros, avisos, rótulos) é escapado.
* PDF: nenhuma biblioteca foi adicionada; o arquivo tem CSS de impressão (`@page` A4, `@media print`): Imprimir → Salvar como PDF.

## Estratégia RULE_BUILDER (B4.1.3a)

A 10ª estratégia registrada interpreta uma **árvore de regras** (gramática v1, `docs/STRATEGY_RULES.md`): `strategy:
"RULE_BUILDER"` e `parameters` = a árvore inteira. Tudo depois dos pesos (execução T+1, custos, eventos, contabilidade, métricas,
snapshots, estudos, jobs, comparação, paper) é o caminho de qualquer estratégia; não há campo novo em `BacktestConfig`,
`ResearchSpec` ou nos tipos de estudo.

* **Forma canônica:** a árvore é validada e gravada em `config.parameters` na forma canônica CONGELADA da sua `grammar_version`
  (chaves ordenadas, `2.0` de posição real escrito `2`, nada injetado). Duas grafias da mesma árvore têm o mesmo `config_hash` (e o
  mesmo `spec_hash`); a resposta de `POST /backtests` devolve a forma canônica. Só para `RULE_BUILDER`: os parâmetros das demais
  estratégias continuam exatamente como enviados.
* **`definition_hash`** (SHA-256 do texto canônico) é gravado em `data_snapshot.strategy.definition_hash` do backtest: informação,
  fora de todo hash (a árvore já está no `config_hash`).
* **Recusas (422, antes de qualquer download ou linha de job/experimento):** árvore inválida → `RuleValidationError` com
  `rule_errors` (caminho DENTRO da árvore, código estável, mensagem) e `location` (onde a árvore está: `parameters` na
  configuração, `strategies[i].parameters` num candidato do estudo de comparação, cujo `detail` começa com `strategies[i]
  (RULE_BUILDER):`); um bloco `exits` inválido (fora da ordem, tipo repetido, campo fora do intervalo) recusa-se como qualquer nó (a versão 1.0.0 recusava todo bloco não vazio com `exit_not_evaluated`; a 1.1.0, B4.1.4, executa as saídas);
  `portfolio` com método diferente de `strategy` ou `universe` → 422 de validação da configuração (a árvore dimensiona as próprias
  posições; universo fica para depois, revisão H9).

```json
{"error": "RuleValidationError", "location": "parameters",
 "detail": "Invalid rule tree: entry.left.code: unknown indicator 'NOPE'; available: ATR, BOLLINGER, ...",
 "rule_errors": [{"path": "entry.left.code", "code": "unknown_indicator", "message": "unknown indicator 'NOPE'; ..."}]}
```

* **Grades de sensibilidade / walk-forward:** a chave de um parâmetro livre é `"$nome"` (`{"grid": {"$fast": [5, 10, 20]}}`);
  valores do tipo declarado (`int` → inteiro; `float` → número) dentro de `[min, max]`, sem repetição; a árvore de CADA célula é
  validada. Cada célula é a árvore base com o `default` daquele parâmetro trocado pelo valor: uma configuração completa, com seu
  próprio `config_hash`, que reproduz como backtest avulso. `cells[].params` = `{"$fast": 10}`. Grade inválida de `RULE_BUILDER` →
  422 já na submissão (`POST /jobs`, `POST /experiments`, `POST /research/*`), no mesmo formato: `{error: "RuleValidationError",
  location: "grid", rule_errors: [{path: "grid[\"$fast\"][2]", code: "grid_bounds", message}]}` (códigos `grid_key`,
  `grid_undeclared`, `grid_empty`, `grid_type`, `grid_bounds`, `grid_duplicate` — valores comparados como números —, `grid_cell`).
  As grades das demais estratégias não mudam (texto `ValidationError`, como antes).
* **Job que falha com árvore/grade inválida** (por exemplo uma linha de job escrita sem passar pela submissão):
  `error_detail` traz `{error_type: "RuleValidationError", rule_errors, location}` (no job `backtest`, junto de `error`,
  `detail`, `http_status: 422`); `error` (texto) não muda, e as formas já gravadas (DataQualityError, demais erros) também não.
  `prior_trials` continua com a chave (estratégia, ativos, frequência): toda árvore do `RULE_BUILDER` sobre os mesmos ativos e
  frequência soma no mesmo contador (revisão H10).
* **`POST /strategies/rules/validate`:** corpo = a árvore. Nunca 422 por árvore inválida (só um corpo ausente): `ok` falso e a
  lista `errors`. `interpreter` = `{code: "RULE_BUILDER", version}`; `warnings` = avisos estruturados (`scale_dependent_constant`,
  `additive_unsafe`, ...); `warmup` / `warmup_max` = barras de aquecimento com os parâmetros livres no padrão / no limite
  superior; `definition_hash` e `canonical` (o que será gravado em `config.parameters`) só para árvore válida; `free_parameters` =
  `[{name, grid_key: "$nome", type, default, min, max}]`; `indicator_calls` = chamadas distintas de indicador.

```json
{"ok": true, "interpreter": {"code": "RULE_BUILDER", "version": "1.1.0"}, "errors": [],
 "warnings": [{"path": "exit.conditions[1]", "code": "scale_dependent_constant", "message": "close (price) compared with a constant: ..."}],
 "warmup": 40, "warmup_max": 40, "definition_hash": "1d71...", "canonical": {"grammar_version": 1, "...": "..."},
 "free_parameters": [{"name": "fast", "grid_key": "$fast", "type": "int", "default": 10, "min": 3, "max": 30}],
 "indicator_calls": 2}
```

* **Avisos no backtest:** os avisos da árvore entram em `warnings` do backtest como `rule_tree_<código>` (`additive_*` só quando o
  run negocia futuros contínuos), mais `rule_tree_volatility_mixed_calendars` quando uma árvore `volatility_scaled` roda com
  listagens 24/7 e de bolsa juntas: a volatilidade de cada listagem (nas suas barras) é anualizada pelo fator único do run (365),
  então uma listagem de bolsa recebe √(365/252) ≈ 1,20 × de volatilidade anualizada (peso ≈ 17 % menor). `POST
  /strategies/rules/validate` não conhece os ativos: esse aviso só aparece no run.
* **Saídas automáticas (B4.1.4, `RULE_BUILDER` 1.1.0):** o bloco `exits` (stop loss, ATR stop, trailing stop, take profit,
  time stop, reversal) é decidido no fechamento e executado em T+1 (semântica e prioridade: `docs/STRATEGY_RULES.md`, *Saídas
  automáticas*). O backtest grava, fora de todo hash e sem coluna nova, `data_snapshot.strategy.exit_reasons` =
  `{counts: {stop_loss, atr_stop, trailing_stop, take_profit, time_stop, reversal, condition, volatility_undefined, absent: n},
  by_symbol: {símbolo: {motivo: n}}, on_last_bar: n, basis}` — as saídas DECIDIDAS pelas regras nos fechamentos das barras do
  período, sem a 1ª barra (o motor começa zerado), por motivo (o JSONB não guarda a ordem das chaves; a ordem de prioridade é a
  da lista acima). Uma decisão pode não ter negociação (dados encerrados, deslistagem, entrada tardia, última barra) — o `basis`
  diz isso. **Recusa (auditoria M1):** um run com um futuro contínuo de ajuste aditivo (`continuous_futures[*].price_adjustment`
  `back_adjusted`, o padrão) e uma saída por fração (`stop_loss`, `trailing_stop`, `take_profit`) → 422 `RuleValidationError`,
  `location: "parameters"`, código `exit_additive_adjustment` em `exits[i]`, antes de qualquer download ou linha (o nível
  ajustado muda a cada rolagem posterior); `atr_stop`, `time_stop`, `reversal` e séries `ratio_adjusted` / `unadjusted`
  passam. Avisos: `additive_exit_fraction` em `exits[i]` só no validate (diz essa consequência; um run não o repete) e, no run,
  `rule_tree_exit_price_only_basis` (saída de preço com `price_adjustment` `split_only` / `cash_income` — a queda da data-ex
  pode disparar um stop — e/ou com listagens de fonte bruta — um desdobramento dispara o stop). O aquecimento (`warmup`)
  inclui o ATR de um `atr_stop`. Parâmetros livres usados nas saídas (`"$stop"`)
  entram em grades como qualquer outro. Rerun de um run gravado pela 1.0.0: não é recusado; roda a 1.1.0 (mesmos pesos para
  toda árvore da 1.0.0, que tem bloco vazio), `strategy_implementation.identical: false` e aviso
  `strategy_implementation_diverged`.
* **Ausência:** uma listagem sem barra própria por 21 linhas seguidas do índice do run (dados encerrados, suspensão longa)
  sai da posição, libera a vaga e só volta por uma entrada numa barra própria (`docs/STRATEGY_RULES.md`).
* **`GET /strategies`:** o `param_schema` do `RULE_BUILDER` lista só as 8 chaves de topo da árvore (sem tipos) com
  `x-lmf-rule-tree`; não é um formulário simples e a interface o esconde dos seletores até o editor (B4.1.3b).
* **Trava de versão:** um código novo não precisa de linha prévia no registro: o primeiro run novo de `RULE_BUILDER` (1.0.0 na B4.1.3a, 1.1.0 na B4.1.4) cria a
  linha de `strategies` com o hash de implementação (`identity.anchor_identity`); daí em diante qualquer mudança no interpretador,
  na gramática ou em um indicador exige subir a versão.

## Biblioteca de estratégias (`/strategy-definitions`, B4.1.3b)

Estratégias do construtor salvas e versionadas. **Conveniência:** um run sempre leva a árvore inteira em `config.parameters` e continua
reproduzível com a biblioteca vazia; nada da biblioteca entra em hash algum (`config_hash`, `spec_hash`, `definition_hash`) nem no
snapshot. Tabela `strategy_definitions` (migração aditiva `c4f1a8d62e07`, sobre `f2b7d4a9c615`): **só acrescenta linhas**. Uma versão
gravada nunca muda e nunca é apagada (um gatilho do banco recusa `DELETE` e qualquer `UPDATE` de coluna que não seja `archived_at`);
`archived_at` é a única coluna mutável e é marcada/limpa em todas as linhas da mesma `key`. Não há `DELETE` nem `PUT`/`PATCH` na API.
Sem login (`LMF_AUTH_MODE=off`) a biblioteca é única para a instalação; com `LMF_AUTH_MODE=jwt` cada conta vê só as suas definições (`owner_id`, B4.4).

* **`key`:** identificador estável de uma estratégia, gerado pelo servidor (32 caracteres hexadecimais minúsculos); **`version`:**
  inteiro ≥ 1, único por `key`; cada salvamento que muda algo é a versão seguinte (última + 1). `definition_hash` = SHA-256 do texto
  canônico da árvore, **o mesmo** valor que um run grava em `data_snapshot.strategy.definition_hash`.
* **Validação = a de um run:** a árvore tem de ser válida para o `RULE_BUILDER` (avisos são permitidos; desde a 1.1.0 o bloco `exits`
  é aceito, como em `POST /backtests`) e é gravada na forma canônica congelada (a mesma de `config.parameters`: duas
  grafias da mesma árvore têm o mesmo hash). Inválida → **422** `{error: "RuleValidationError", detail, rule_errors: [{path, code,
  message}], location: "tree"}` (caminhos DENTRO da árvore, os mesmos de `POST /strategies/rules/validate`). `name`: 1 a 120
  caracteres (só o espaço comum é aparado nas pontas), uma linha, sem caracteres de controle, controles bidirecionais, caracteres de
  formato invisíveis (ZWSP, ZWNJ, ZWJ, BOM, hífen suave...), espaços que parecem vazios (NBSP e demais espaços Unicode) nem os separadores
  U+2028 / U+2029; `description`: no máximo 2000 caracteres, sem NUL e sem esses mesmos caracteres invisíveis / separadores (quebras
  de linha, `\n`, `\r` e tabulação são permitidas); violações → **422** `{error: "ValidationError", detail}`. Corpo malformado (campo ausente, tipo errado, campo
  desconhecido) → o 422 do FastAPI (`{detail: [...]}`).
* **404:** `{error: "NotFoundError", detail}` para `key` desconhecida (ou que não tem a forma de uma `key`) e para versão inexistente
  (inclusive `0`, negativa ou grande demais). Num `POST .../versions`, 404 vem antes de 422.

| Rota | Resposta |
|---|---|
| `GET /strategy-definitions?include_archived=false` | `[{key, version, versions, name, description, definition_hash, created_at, archived, free_parameters: [{name, type, default}], warnings_count}]`, uma por estratégia: `version` / `name` / `description` / `definition_hash` / `created_at` são os da **última** versão, `versions` = quantas existem, `free_parameters` (ordem alfabética) e `warnings_count` (avisos da árvore, como em `/strategies/rules/validate`) saem da árvore da última. Mais nova primeiro (`created_at` da última, empate: a mais recente gravada). Arquivadas só com `include_archived=true`. Sem paginação |
| `GET /strategy-definitions/{key}` | `{key, archived, versions: [{version, name, description, definition_hash, created_at, parent_version}]}`, **da mais recente para a mais antiga** (`parent_version` = a versão de que esta foi editada; `null` na 1ª) |
| `GET /strategy-definitions/{key}/versions/{version}` | `{key, version, name, description, definition_hash, grammar_version, created_at, parent_version, archived, tree}` (`tree` = a forma canônica gravada) |
| `GET /strategy-definitions/by-hash/{definition_hash}` | `[{key, version, name}]` das versões (arquivadas incluídas) cuja árvore tem esse hash, **da mais antiga para a mais nova** (a estratégia original dá nome ao run; uma cópia posterior da mesma árvore não o renomeia); `[]` se nenhuma ou se o texto não é um hash (64 hex minúsculos). É o que a página de um run usa para dar nome a um run `RULE_BUILDER` |
| `POST /strategy-definitions` `{name, description?, tree}` | **201**, o objeto de versão da versão 1 (uma `key` nova, mesmo que a árvore já exista em outra estratégia) |
| `POST /strategy-definitions/{key}/versions` `{name?, description?, tree, parent_version?}` | **201** com a nova versão (última + 1), ou **200** com a última versão, sem gravar nada, quando o hash da árvore, o nome e a descrição são iguais aos da última. `name` / `description` omitidos = os da última; `parent_version` omitido = a última (a versão de que o salvamento partiu), e precisa ser uma versão desta `key` (senão 422 `ValidationError`). Salvar uma árvore igual à de uma versão MAIS ANTIGA é uma versão nova. Uma nova versão de estratégia arquivada continua arquivada |
| `POST /strategy-definitions/{key}/archive` · `/unarchive` | **200**, o resumo (formato de uma linha da lista). Idempotentes: arquivar de novo não muda o `archived_at` |

* **Concorrência:** toda escrita de uma `key` (nova versão, arquivar, desarquivar) toma antes um lock consultivo da transação para
  aquela `key`: dois salvamentos simultâneos nunca leem a mesma "última versão" e nunca criam duas linhas com o mesmo `(key,
  version)` (a restrição única do banco continua como garantia final). Dois salvamentos simultâneos do MESMO conteúdo criam uma
  versão só (o segundo recebe 200). Quem espera o lock além do limite do banco da API recebe o 503 `DatabaseTimeout` de sempre.
* **Limite da garantia append-only:** o gatilho do banco protege contra bugs da aplicação (e contra um `UPDATE` / `DELETE` feito por
  engano), **não** contra o dono da tabela: quem é dono pode desabilitá-lo (`ALTER TABLE ... DISABLE TRIGGER`) e `TRUNCATE` não dispara
  gatilho de linha. Na hospedagem, rodar a API com um papel que não seja dono da tabela (só `SELECT`, `INSERT` e `UPDATE (archived_at)`),
  ou acrescentar um gatilho `BEFORE TRUNCATE` de comando, e manter as migrações num papel separado.
* **Hospedagem (contas):** desde a B4.4 a tabela tem `owner_id` (gravado na inserção, fora da tupla do gatilho e de todo hash); no
  modo `LMF_AUTH_MODE=jwt` toda leitura e escrita é filtrada pela conta, inclusive o `by-hash` (ver *Organização da pesquisa e contas*).
  A `key` continua global (aleatória, gerada pelo servidor).

## Organização da pesquisa (`/org`, B4.4 U3) e contas (B4.4 U6)

Projetos, etiquetas (tags), notas (incluindo notas de **decisão**, `kind: "decision"`) e favoritos sobre backtests
(`backtest`), estudos (`research_run`, `experiment`) e estratégias salvas (`strategy_definition`, pela `key`). Nada disso entra em
hash, snapshot ou reprodução; o resultado de um backtest é o mesmo byte a byte com ou sem anotações (teste
`test_annotations_are_outside_every_hash`). Fixtures reais em
`backend/tests/fixtures/org/` (= `frontend/src/lib/__fixtures__/org/`).

| Método | Rota | Descrição |
|---|---|---|
| GET · POST | `/org/projects` | lista (mais novo primeiro, `item_count`) · cria `{name, description?}` (nome único por conta, sem diferenciar maiúsculas → 422) |
| GET · PATCH · DELETE | `/org/projects/{id}` | detalhe com `items` · renomeia / descreve · apaga (os objetos ficam) |
| PUT · DELETE | `/org/projects/{id}/items/{object_type}/{object_id}` | inclui / tira um objeto (idempotente) |
| GET | `/org/tags` | `[{tag, count}]` das etiquetas da conta (só objetos existentes) |
| GET | `/org/objects/{object_type}?ids=..` | resumo por objeto para listas: `{id: {tags, favorite, note_count, decision_count, project_ids}}` (até 500 ids; ids inexistentes omitidos) |
| GET | `/org/objects/{object_type}/{object_id}` | `{tags, favorite, notes, projects}` |
| PUT | `/org/objects/{object_type}/{object_id}/tags` | `{tags: [...]}` substitui o conjunto (minúsculas, espaços colapsados, 1..40 caracteres, até 20) |
| PUT · DELETE | `/org/objects/{object_type}/{object_id}/favorite` | marca / desmarca (idempotente) |
| POST | `/org/objects/{object_type}/{object_id}/notes` | `{body, kind?: "note" \| "decision"}` → 201 |
| PATCH · DELETE | `/org/notes/{id}` | edita `{body}` · apaga |

Filtros ADITIVOS nas listas `GET /backtests`, `GET /research`, `GET /experiments`, `GET /strategy-definitions`: `tag`,
`project_id`, `favorite` (`true` / `false`), combinados com E e aplicados antes do `limit`; sem eles a resposta é a de antes.

**Contas (`LMF_AUTH_MODE`):** `off` (padrão) = uso local de um só usuário, sem token, exatamente como antes. `jwt` = toda
requisição (menos `GET /health`) precisa de `Authorization: Bearer <JWT>` emitido pelo site; cada conta só vê e altera o que é
seu (backtests, estudos, experimentos, jobs, contas paper, estratégias salvas, projetos / tags / notas / favoritos); dados de
mercado, instrumentos, curvas, séries e fundamentos são compartilhados só para leitura, e escrever neles exige a claim de
administrador. Variáveis: `.env.example` (seção de autenticação). Respostas próprias do modo `jwt`:

| HTTP | Quando | Corpo |
|---|---|---|
| 401 | sem token, token inválido, expirado, de outro emissor / audiência / chave, `alg` fora da lista; cabeçalho `WWW-Authenticate: Bearer` | `{error: "Unauthorized", detail}` |
| 403 | conta sem a claim de administrador escrevendo dado compartilhado (importações, cadastros, sincronizações, jobs de dados; `GET /assets/{symbol}/crosscheck` sem `download=false`, que baixa e grava as fontes) | `{error: "Forbidden", detail}` |
| 404 | id de objeto de OUTRA conta - o mesmo corpo de um id inexistente | `{error: "NotFoundError", detail}` |
| 413 | corpo acima de `LMF_ACCOUNT_REQUEST_MAX_BYTES` (conta sem claim de administrador) | `{error: "PayloadTooLargeError", detail}` |
| 429 | mais de `LMF_ACCOUNT_JOB_QUEUE_MAX_PENDING` jobs na fila da conta; `Retry-After: 60` | `{error: "QueueFullError", detail}` |

No modo `jwt`, `GET /dataset-snapshots/{id}` devolve `storage_path: null` a contas sem a claim de administrador (o caminho no disco do servidor não sai para fora); no modo `off` a resposta é a de antes.
