# Arquitetura

## Visão geral

```text
Yahoo / BCB SGS / CSV          (data/providers)     DataProvider + capacidades + rate limit
        ↓
Ingestão + cache incremental   (data/service)       baixa só o período faltante
        ↓
Validação / normalização       (data/normalization, data/quality)
        ↓
PostgreSQL                     (database)           price_bars, rate_observations, ...
        ↓
Ajuste de preços               (data/adjustments)   retorno total exato / só preço
        ↓
Estratégia                     (strategies)         sinais (se / em que direção)
        ↓
Portfólio                      (portfolio)          orçamento por ativo (quanto) → pesos-alvo
        ↓
Engine                         (backtest/engine)    T+1, custos, caixa, ordens, trades
        ↓
Analytics / risco              (analytics, risk)    métricas, drawdowns, VaR, relativo
        ↓
Diagnósticos                   (diagnostics)        avisos de viés/custos/amostra
        ↓
Persistência + API REST        (backtest/runner, api)
        ↓
Dashboard React                (frontend)
```

## Tarefas em segundo plano (jobs)

Pesquisas (sensibilidade, walk-forward), backtests e sincronizações longas (Tesouro, curvas,
dupla checagem de fontes) rodam como **jobs**, fora da requisição HTTP:

```
Frontend ──POST /jobs──▶ API ──INSERT jobs (queued)──▶ PostgreSQL ◀──claim (FOR UPDATE SKIP LOCKED)── worker(s)
   ▲                                                         │                                  │
   └──────────── GET /jobs/{id} (status, progresso) ◀────────┘      handler ── pool de processos (células)
```

- **Fila no PostgreSQL** (`jobs/queue.py`), sem Redis: um worker reivindica o job mais antigo com
  `SKIP LOCKED`, então vários workers nunca pegam o mesmo job (`docker compose up --scale worker=N`).
- **Progresso, heartbeat e cancelamento** são gravados por uma sessão separada, com commit imediato.
  Uma thread mantém o heartbeat durante passos longos. Um job sem heartbeat por
  `LMF_JOB_STALE_SECONDS` (180 s) é marcado como falho: o worker morreu e o usuário reenvia.
  O cancelamento é verificado entre unidades de trabalho.
- **Paralelismo** (`research/parallel.py`): as células de uma grade rodam num pool de *processos*
  (`LMF_RESEARCH_WORKERS`, padrão 0 = automático, teto `LMF_RESEARCH_MAX_WORKERS`). A primeira célula roda no processo do job e é
  commitada (baixa dados, cria registros); os filhos só leem. Os resultados são idênticos aos
  seriais (teste `test_parallel_cells_equal_serial_cells`).
- **Resultados indexados:** cada combinação avaliada vira uma linha de `research_cells`
  (estratégia, parâmetros, `config_hash`, `dataset_hash`, métricas IS/OOS), consultável entre
  estudos; o estudo continua em `research_runs`.
- **Sem worker:** `LMF_INLINE_JOBS=true` executa o job numa thread da própria API.
  É útil em desenvolvimento, sem paralelismo entre jobs.

## Decisão: snapshots interceptam as leituras do banco (B1)

- **Decisão.** O `MarketDataService` lê dados armazenados apenas por métodos nomeados:
  - `resolve_asset`, `fixed_income_terms`, `find_series`, `_asset_sources`;
  - `_stored_bars`, `_stored_source_bars`, `_split_events`, `_stored_series`;
  - `_native_frequency`.

  Toda transformação é calculada a partir deles. `RecordingMarketData` grava o histórico
  completo de cada chave lida; `SnapshotMarketData` devolve essas linhas e nunca baixa nada.
  O runner passou a usar esses métodos, em vez da `session`, para ativos, termos e séries.
- **Motivo.** Reproduzir é rodar **o mesmo código** sobre **as mesmas linhas brutas**. Assim o
  resultado é idêntico bit a bit, e não "próximo". Gravar históricos completos torna o snapshot
  válido para qualquer janela pedida depois: células com aquecimentos diferentes e processos
  paralelos.
- **Alternativas consideradas.**
  - Congelar os resultados intermediários (séries já transformadas). Rejeitada: a acumulação
    do CDI normaliza pela janela pedida, e recortar geraria diferenças de último bit.
  - Congelar só os preços. Rejeitada: taxa livre de risco, câmbio e referências também mudam o
    resultado.
  - Copiar o banco inteiro. Rejeitada: grande demais e não endereçável por conteúdo.
- **Limitações.**
  - Código embutido (calendários de bolsa, feriados, versões de bibliotecas) não é congelado;
    as versões ficam no manifesto, e uma mudança aparece como "mesmo snapshot, resultados
    diferentes".
  - O número de tentativas anteriores (DSR) e a semente do Monte Carlo são congelados como
    valores resolvidos, não como dados.
  - O disco cresce com o uso: não há coleta de snapshots sem referência nesta fase.
- **Extensão B3.2 (formato 4).** O snapshot também congela a identidade: como cada símbolo foi
  resolvido (`resolution:*`) e o manifesto de identidade de cada listing (`identity:<id>`,
  `data/identity.py`), no mesmo manifesto JSONB, sem tabela nova. Ver BACKTEST_METHODOLOGY §9.

## Decisão: otimização de portfólio em NumPy puro (B5)

**Decisão.** Um único solver de QP convexo (ADMM estilo OSQP + polimento KKT com passo de conjunto
ativo) em `portfolio/qp.py`; todos os otimizadores com restrições reduzem-se a ele. Razões (max
Sharpe, max diversificação) via homogeneização de Charnes–Cooper; turnover e exposição bruta via
variáveis auxiliares adicionadas só quando violadas. Estimadores de covariância em
`portfolio/covariance.py`, reutilizáveis pelo motor de risco (B4). Núcleo sem pandas/banco/API.

**Motivo.** `scipy.optimize` pode ser bloqueado por políticas de controle de aplicativos do Windows (DLL do SLSQP);
cvxpy/OSQP trariam dependências nativas com o mesmo risco. Um QP bem-posto com N ≤ ~100 é
resolvido em milissegundos em NumPy, e o polimento dá soluções que satisfazem KKT exatamente
(verificável de forma independente nos testes).

**Alternativas.** SLSQP (bloqueado; minimização local sem certificado), gradiente projetado
(restrições gerais exigem projeções caras), método de conjunto ativo puro (frágil com
degenerescência), pontos interiores (mais código para o mesmo resultado nesta escala).

**Limitações.** Problemas grandes (N ≫ 200) ficam lentos (inversa densa); só restrições lineares;
`max_iter` sem certificado é reportado como falha "did not converge", não como inviável.

## Decisão: risco atribuído a partir da engine (B4)

**Decisão.** A engine registra o P&L de cada ativo por barra (engine 0.5.0), com identidade
contábil exata; o relatório de risco (`risk/`) é calculado no próprio run a partir disso e das
séries que o runner já carregou, e é gravado como `metrics.risk.full`. O risco de renda fixa é
calculado sob demanda (`risk/fixed_income.py`) a partir das posições gravadas.

**Motivo.** Contribuições derivadas só de pesos × retornos não fecham com o patrimônio (custos,
caixa, fills intradiários, proventos); a partir do P&L da engine as somas são exatas e testáveis.
Calcular no run mantém o relatório dentro do snapshot do experimento (reprodução exata).

**Alternativas.** Recalcular o risco sob demanda lendo dados vivos (não reprodutível); reconstruir
o P&L a partir de ordens e posições gravadas (duplica a contabilidade da engine).

**Limitações.** O risco de renda fixa usa cotações/curvas vivas na data (não o snapshot) e informa
as datas usadas; backtests anteriores à engine 0.5.0 não têm relatório (precisam ser reexecutados).

## Decisão: universo como máscara ponto-no-tempo sobre os candidatos (B2)

**Decisão.** O universo é uma máscara T × N (−1/0/1) calculada por um módulo puro
(`universe/engine.py`) a partir de painéis causais; o runner carrega os candidatos como ativos
normais e a máscara restringe o alocador e multiplica os alvos. Dados que não vêm de preço
(atributos, composições) ficam em tabelas próprias com `valid_from`/intervalos e são lidos por
métodos nomeados do serviço de dados (logo, entram no snapshot).

**Motivo.** Reaproveita a engine, os alocadores, a auditoria de look-ahead e a reprodução exata
sem caminhos paralelos; a seleção fica testável isoladamente (truncamento ⇒ mesmas escolhas).

**Alternativas.** Carregar só os membros de cada data (mais leve, mas exigiria recarregar dados
dentro do run e quebraria a reprodução por snapshot); universo como estratégia (misturaria "o
que pode ser comprado" com "o que comprar").

**Limitações.** Todos os candidatos são carregados (≈60 s para 173 ações × 14 meses); sem fonte
automática de setor/market cap/composição de índices; COTAHIST é bruto.

## Decisão: fatores por característica reaproveitam os painéis do universo (B3)

**Decisão.** Fatores são critérios causais dos mesmos painéis do motor de universo; o score é uma
transformação cross-section por data (`factors/scoring.py`); o estudo usa exatamente o carregamento
de dados do backtest (`BacktestRunner.load_assets` / `universe_inputs`) e a versão investível é um
backtest com ranking por score. Retornos de fatores publicados (NEFIN, French) são séries comuns do
serviço de dados, com unidade própria.

**Motivo.** Um único caminho de dados e de causalidade (auditado no B2) para filtro, ranking, estudo
e backtest; resultados reproduzíveis por snapshot; nenhuma fonte fictícia (as duas externas foram
verificadas).

**Alternativas.** Um motor de fatores separado com seu próprio carregamento (duplicaria ajustes,
câmbio e checagens); calcular fatores de fundamentos a partir de fontes não verificadas (proibido).

**Limitações.** Sem fonte automática de fundamentos (só importação); estudo com pesos iguais por
quantil e t clássicos.

## Decisão: paper trading orientado a eventos, com as regras da engine (B6)

**Decisão.** Um broker incremental puro (`paper/broker.py`) que aplica, pregão a pregão, as mesmas
regras da engine em lote, sobre ações reais (splits na quantidade, proventos em caixa). Os alvos vêm do
mesmo pipeline do backtest (`BacktestRunner.prepare`). Cada mudança é um evento num log append-only;
ordens, fills e NAV são projeções.

**Motivo.** Duas implementações independentes das mesmas regras se verificam mutuamente: a
reconciliação exige paper = backtest (diferença de 1e-16 em dados reais) e aponta a causa quando não
é (ordem manual, revisão de dados). O log permite auditar e reconstruir o estado.

**Alternativas.** Reexecutar a engine em lote a cada dia (não é paper: reescreveria decisões passadas
com dados revisados); um broker com regras próprias (paper e backtest divergiriam sem explicação).

**Limitações.** Ver PAPER_TRADING.md.

## Decisão: navegação por hash e definições de métricas no backend (B7)

**Decisão.** Seis seções com sub-páginas, roteadas por hash (`lib/router.ts`, ~60 linhas, sem nova
dependência); um cliente HTTP único com erros estruturados e tradução amigável; definições das
métricas servidas pelo backend e testadas contra o que a engine reporta.

**Motivo.** Links e voltar funcionando sem servidor de SPA nem biblioteca de rotas; uma só origem de
verdade para fórmulas (o texto que o usuário lê é o que o código calcula, e o teste impede que se
desalinhem); erros compreensíveis sem esconder o detalhe.

**Alternativas.** react-router (dependência a mais para 25 rotas estáticas); definições no frontend
(duplicariam a metodologia e se desatualizariam).

**Limitações.** Ver UX.md.

## Decisão: `assets` passa a ser a tabela de listings, com securities à parte (multi-asset B2)

**Decisão.** A tabela `assets` continua com esse nome e passa a significar explicitamente
**listing**: uma linha negociável num venue e numa moeda, com `id` = listing_id. O instrumento
econômico fica numa tabela nova, `securities` (ISIN, domicílio, moeda do fundo, classificação com
fonte). Os identificadores com validade ficam em `asset_identifiers`. O ticker é resolvido na data e
a ambiguidade é erro, com `TICKER:MIC` como forma explícita. Calendário, país e fuso vêm do venue. A
subunidade de preço vira `price_scale`, aplicada num só ponto (`MarketDataService.get_bars`).

**Motivo.** Todas as tabelas de barras, fontes, posições, universos, paper e snapshots já apontam para
`assets.id`. Renomear ou criar uma tabela `listings` paralela duplicaria o modelo ou exigiria migrar
todas as chaves estrangeiras sem ganho. Separar a security permite N listings do mesmo fundo (ETF
irlandês em XLON/XAMS) sem tratá-las como fundos diferentes.

**Alternativas.**
- Tabela `instruments` nova ao lado de `assets`: dois cadastros para a mesma coisa.
- ISIN como chave da listing: um ISIN tem várias listings, e muitos instrumentos (cripto, índices)
  não têm ISIN.
- Manter o ticker como chave com desempate pelo menor id: escolha silenciosa.

**Limitações.**
- As listings do Yahoo não têm security até existir uma fonte de ISIN.
- O COTAHIST ainda busca por ticker (pendente para o bloco B3 ETFs).
- O universo usa o símbolo atual como chave.
- Ver DATA_MODEL.md, "Identidade".

## Decisão: look-ahead transversal (preços × fundamentos), Fase C

Um backtest que usa fundamentos cruza dois domínios com relógios diferentes. Os **preços** valem a
partir do fechamento da sessão. Os **fundamentos** valem a partir do momento em que o documento se torna
público, e isso não coincide com o período a que se referem. A arquitetura impede que um domínio
"adiante" o outro com cinco camadas, todas testadas.

1. **Duas datas por fato** (`fundamental_facts`):
   - `period_start`/`period_end` dizem a que período o valor se refere;
   - `filing_date` é o recebimento pelo regulador;
   - `availability_date` é o primeiro pregão em que o valor pode ser usado.
     - CVM: o pregão B3 seguinte ao recebimento, porque `DT_RECEB` não tem horário.
     - SEC: o mesmo pregão NYSE se aceito até 15:30 ET; senão, o seguinte.
   - Reapresentações e comparativos são **filings novos**, com datas próprias. Nada é sobrescrito.
2. **Um único caminho de leitura point-in-time**:
   - `fundamentals.pit.select_as_of`, sobre o quadro da companhia (serviço de dados ou snapshot), e o
     equivalente em SQL;
   - `as_of` é obrigatório e é uma data. Só entram fatos com `availability_date <= as_of`;
   - o valor vigente é o do filing disponível mais recente.
3. **Serviço de dados como fronteira** (`company_of`, `company_facts`):
   - a estratégia não acessa o banco; recebe `MarketData.fundamentals` (`fundamentals/view.py`);
   - toda chamada exige `as_of`;
   - `as_of` posterior à última barra entregue é recusado (`Look-ahead refused`), e `MarketData.truncate`
     rebaixa esse limite em cada dobra do walk-forward;
   - os múltiplos (`fundamentals/valuation.py`) usam o **fechamento do dia** e os **fundamentos
     disponíveis no dia**;
   - quando a fonte de preço não informa splits, a contagem de ações não é projetada para a data do
     preço: é DATA NOT AVAILABLE.
4. **Execução em T+1** só na engine. O sinal da barra t usa `as_of` = data de t.
5. **Snapshot único**:
   - o snapshot congela barras, cadeia de futuros e rolagens, emissores, o histórico completo de fatos
     como estava gravado, e a "fotografia" de cada valor fundamental que a estratégia usou
     (`fundamentals_used`);
   - na reprodução, filings ingeridos depois do snapshot não existem, mesmo com data anterior ao `as_of`;
   - se a normalização ou a avaliação mudarem de código, os valores divergem da fotografia e a
     reprodução dá erro.

Testes:
- `test_lookahead_audit.py`: todas as estratégias × alocadores × execuções. O filtro fundamentalista
  roda com emissores reais, e `test_future_filings_do_not_change_the_past` cobre um 10-K/A aceito depois
  do corte;
- `test_strategies.py`: invariância por truncamento, também com fundamentos;
- `test_quality_factor.py`: fator de qualidade em experimento, snapshot único, amendment ignorado na
  reprodução;
- `test_fundamentals_snapshot.py`, `test_fundamentals_pit.py`, `test_valuation.py`.

## Camada de aplicação

`services/` contém regras de negócio chamáveis sem HTTP. A unificação de ativos e as fontes estão
em `services/assets.py`, e os routers só traduzem o resultado. `research/`, `fixed_income/` e
`jobs/handlers.py` seguem o mesmo princípio. Pendências da auditoria (A1): consultas SQL ainda
feitas diretamente em `meta.py`, `search.py` e `curves.py`.

## Decisões técnicas

| Decisão | Motivo |
|---|---|
| **Engine própria** (não vectorbt/Backtrader) | controle total sobre regra de execução, custos e contabilidade; código pequeno e testado com cenários calculados à mão. vectorbt esconde regras de preenchimento e tem licença com Commons Clause; Backtrader está sem manutenção. |
| Sinais vetorizados + contabilidade em loop NumPy | sinais/indicadores são vetorizáveis; caixa com custos e ações inteiras depende da trajetória. O loop é O(T×N) e roda em milissegundos (11 anos diários: ~0,3 s incluindo métricas). Pode ser compilado com Numba se necessário. |
| Engine pura (sem I/O) | testável com arrays sintéticos; o `runner` faz a orquestração com banco e rede. |
| Métricas próprias (não QuantStats) | convenções explícitas e documentadas (CDI como rf, 252 d.u., null em vez de 0). |
| PostgreSQL para tudo no MVP | volumes pequenos (≈ 2.700 barras/ativo/11 anos). O acesso fica em `database/repositories.py`, então preços podem migrar para TimescaleDB/Parquet+DuckDB sem mudar serviços. |
| Execução síncrona na requisição | backtests diários levam < 1 s (primeiro download: alguns segundos). O `BacktestRunner` é independente da API e pode ir para uma fila (Arq/Celery + Redis) sem mudança de interface. |
| Frontend Vite + React + ECharts | SPA interna, sem SSR; ECharts cobre linha, heatmap, histograma e dispersão numa biblioteca. |
| Timestamps diários = data da sessão 00:00 UTC | alinha mercados diferentes na mesma data de calendário; intraday usa o instante UTC de abertura da barra. |

## Estrutura de diretórios

```text
backend/
  alembic/                  migrações
  src/lmf_quant/
    config/                 settings (.env, prefixo LMF_), logging texto/JSON
    core/                   enums (Frequency, AssetClass, ...), erros, versões
    data/
      providers/            base (DataProvider, capacidades, RateLimiter), yahoo, bcb_sgs, csv
      normalization.py      formato canônico, duplicatas, ordenação
      adjustments.py        fator de retorno total, splits
      quality.py            relatório de qualidade (calendário de bolsa, outliers, ...)
      calendars.py          exchange_calendars (B3 = BVMF, NYSE = XNYS)
      resample.py           1d → 1w/1mo, 1h → 4h
      coverage.py, service.py  cache incremental
    database/               modelos ORM, sessão, repositórios, seed
    strategies/             base (Strategy), registry (auto-descoberta), estratégias
    portfolio/              alocadores (equal, fixed, inverse vol, risk parity, momentum, vol target)
    backtest/               config (objeto único), engine, runner
    analytics/              metrics, relative, trades, performance, charts
    risk/                   drawdown, var
    diagnostics/            checks (avisos)
    research/               sensibilidade, walk-forward, Monte Carlo, cache de dados para estudos
    api/                    FastAPI (main, schemas, routers)
  tests/unit, tests/integration
frontend/src/
  api/                      cliente e tipos
  components/               ConfigPanel, Results, charts/
  views/                    Histórico, Comparar, Ativos
docs/
docker-compose.yml
```

## Pontos de extensão

| Para adicionar | Onde |
|---|---|
| Nova estratégia | novo módulo em `strategies/` com `@register` (auto-descoberta; aparece na API e na UI) |
| Novo provider | subclasse de `DataProvider` em `data/providers/`, registrar em `data/registry.py`; chave de API via `Settings` |
| Nova classe de ativo | valor em `AssetClass`; sem mudança de schema |
| Novo benchmark | cadastrar o ativo (ou série de taxa) — nada é fixo na interface |
| Novo alocador | subclasse de `Allocator` em `portfolio/allocators.py` + entrada em `ALLOCATORS` e no `Literal` `Method` |
| Novo estudo de robustez | módulo em `research/` que orquestra `BacktestRunner.run(cfg, persist=False)` sobre `CachedMarketData`; salvar em `research_runs` com `kind` novo |
| Paper/live trading | a engine separa decisão (pesos-alvo) de execução; um `ExecutionModel` de broker substituiria o passo 2 |
| Execução assíncrona | enfileirar `BacktestRunner.run`; status já existe em `backtests.status` |
