# Modelo de dados

Migrações em `backend/alembic/versions`. Modelos em `backend/src/lmf_quant/database/models.py`.

## Formato canônico de barras

| Coluna | Significado |
|---|---|
| `ts` | diário e maiores: data da sessão às 00:00 UTC; intraday: instante UTC de abertura |
| `open, high, low, close` | como entregues pelo provider (Yahoo: ajustados por split, **não** por proventos) |
| `adj_close` | fechamento ajustado do provider — referência/validação apenas |
| `volume` | volume do provider |
| `dividends` | provento por ação na data-ex (mesma unidade de `close`) |
| `split_ratio` | fator de split na data efetiva (2.0 = desdobramento 2:1); 1.0 nos demais dias |
| `bid`, `ask` | opcionais: cotações de compra/venda (Tesouro: PU venda/compra; COTAHIST: melhores ofertas no fechamento) |

Datas: observação (`date`) ≠ publicação — a defasagem de publicação fica na série
(`publication_lag_days`, aproximada e documentada); observações com data futura são descartadas
e registradas; frequências nunca são fabricadas (mensal não vira diário).

Normalização: índice UTC ordenado, duplicatas removidas (mantém a última, reportado), linhas
sem nenhum preço removidas (reportado). **Nada é interpolado.**

## Tabelas

### Referência e dados de mercado

| Tabela | Chave | Conteúdo |
|---|---|---|
| `data_providers` | `id`, `code` único | nome, exige chave?, capacidades (frequências × histórico), rate limit, notas/limitações |
| `securities` | `id`; `isin` único quando presente | instrumento **econômico**: ISIN atual, nome, domicílio, moeda do fundo, classificação + fonte da classificação |
| `assets` (= **listings**) | `id` = listing_id; único (`symbol`, `exchange`) **entre as ativas** | uma linha negociável: `security_id`, ticker atual (`symbol`), venue (`exchange`, MIC), moeda de negociação (`currency`), `settlement_currency`, `price_scale`, `calendar`, `listing_country`, `instrument_type` + fonte, classe (legado), fuso, provider + símbolo, listagem/deslistagem (active_from/active_to), `metadata` |
| `fund_terms` | (`security_id`, `valid_from`) | metadados de fundo da security (classe de cotas), ponto no tempo: `fund_group`, emissor, gestor, benchmark, `ucits`, `distribution_policy` (ACC/DIST), frequência de distribuição, `replication_method`, `expense_ratio` (fração a.a.), `source` obrigatória; todos os campos opcionais |
| `asset_identifiers` | `id` | identificador com validade [`valid_from`, `valid_to`]: TICKER/FIGI/SEDOL da listing ou ISIN da security (exatamente um dono), `source` |
| `price_bars` | (`asset_id`, `frequency`, `ts`) | OHLCV + adj_close + proventos + split, provider, `ingested_at` — **fonte primária** do ativo |
| `asset_sources` | `id`; único (`asset_id`, `provider_id`); `alias` único | providers de um ativo: `role` primary/secondary, símbolo no provider, base de preço (`provider` / `raw_unadjusted`), apelido (ex.: PETR4.B3) |
| `source_bars` | (`asset_id`, `provider_id`, `frequency`, `ts`) | barras das **fontes secundárias**, como entregues pelo provider |
| `corporate_actions` | `id`; único parcial (`asset_id`, `provider_id`, `event_key`) `WHERE superseded_at IS NULL` | **ledger append-only** de eventos corporativos por **listing** (B3.6): uma linha = uma versão de um evento de um provider; tipo/subtipo, status (`announced`/`implemented`/`cancelled`), datas econômicas (ex/registro/pagamento/vigência), anúncio + `knowledge_basis`, termos por ação (`cash_amount` + moeda + `tax_basis`, `ratio_new/old`, direitos) e o valor **como entregue** (`delivered_amount` + base), `field_status` (informado/ausente/desconhecido/não aplicável/derivado), `unsupported_reason`, `quality_flags`, payload bruto, `record_hash`, `ingestion_id` (SET NULL), `lineage`, `first_seen_at` / `superseded_at` / `superseded_by`. **Não é entrada do motor** (ver migração `c3a9e7d1f402`) |
| `regulatory_filing_index` | `id`; único (`source`, `cvm_code`, `num_protocolo`, `row_hash`) | índice de documentos de regulador como entregue (CVM IPE, B3.6.4a), **append-only**: código CVM, `numProtocolo`, CNPJ, categoria/tipo/espécie/assunto, `delivered_on` (sem hora), apresentação, versão, link (nunca seguido), `file_year`, `ingestion_id` -> `fundamental_ingestions`, `first_seen_at`. Linha alterada num arquivo reconstruído = outra linha; nada é apagado |
| `regulatory_filing_classes` | `id`; único (`filing_id`, `rule_version`) | classificação VERSIONADA de um filing (`data/ipe.py`; `ipe_class_v1` / `v2` antigas, `ipe_class_v3` corrente desde 2026-10-22): tópico/estágio primários, `topics` {tópico: estágio}, `excluded` {tópico: motivo} (avisos de frações/leilão) |
| `corporate_action_knowledge` | `id`; único parcial (`asset_id`, `provider_id`, `event_key`) `WHERE superseded_at IS NULL` | **tempo de conhecimento** de cada evento corrente do ledger (B3.6.4a), versões append-only: `corporate_action_id` (versão do ledger), `knowledge_basis` (`cvm_ipe_decision_filing`, `cvm_ipe_text_match`, `b3_approved_on`*, `max_of_ipe_and_b3`*, `provider_announcement`, `ex_bar_open`; *reservados), `knowledge_date`, `knowledge_at`, `usable_from` + `usable_at`, `ex_bar_open_at`, `announcement_bound`, `decision_filing_id`, `match_confidence`, `ambiguous`, `flags`, `matches`, `detail` (`rule_revision`, `classifier`, `issuer`, `prior_ex`, ...), `record_hash`; `knowledge_at` = 24:00 LOCAL do dia (BVMF: America/Sao_Paulo). Leitura reprodutível: `event_knowledge.knowledge_frame(..., as_of=T)`. **Fora do ledger** (ledger e snapshots byte a byte iguais); não é entrada do motor antes da B3.6.5 |
| `corporate_action_reconciliation` | `id`; único parcial (`asset_id`, `provider_id`, `event_key`) `WHERE superseded_at IS NULL` | **reconciliação** (B3.6.6 fase 1, `data/br_event_reconciliation.py`, regra `br_reconcile_v1`) de cada evento Yahoo `.SA` de uma listing BVMF com o marcador ESPECI da barra COTAHIST da ex-date, e dos onsets de marcador sem evento Yahoo; versões append-only: `corporate_action_id` (nulo para evento fora do ledger), `reconciliation_class` (`confirmed`, `date_only`, `date_shift`, `not_covered`, `unconfirmed`, `marker_without_yahoo`), `evidence`, `marker_date`/`marker_code`/`marker_especi`, `event_kind`, `provider_amount` (Yahoo, ações de hoje), `derived_cash_amount` (por ação detida na ex-date, `field_status` `derived`, fórmula em `detail`), `derived_ratio`, `flags` (`value_disputed`, `split_without_price_evidence`, ...), `record_hash`. **Fora do ledger**; só avisos de run leem (snapshot formato 9); nunca entrada do motor |
| `data_series` | `id`, `code` único; único (`provider_code`, `source_id`) | catálogo de séries: nome, descrição, unidade, frequência, moeda, país, categoria, defasagem de publicação, por período?, notas, primeira/última observação, última coleta |
| `series_observations` | (`series_id`, `date`) | valor, `period_end` (séries por período), `retrieved_at`, `ingestion_id` |
| `series_revisions` | `id` | valor antigo → novo quando o provider revisa uma observação já baixada |
| `rate_series` / `rate_observations` | — | legado (fase 1); dados copiados para `data_series` pela migração `9dcc667a45c2` e mantidos |
| `data_ingestions` | `id` | intervalo requisitado e coberto, linhas, status, `data_series_id`, `source_id`, `transformation` — base do cache incremental e da linhagem |
| `fixed_income_instruments` | `asset_id` | termos contratuais (ver FIXED_INCOME.md) |
| `cash_flows` | `id` | cronograma gerado dos termos |
| `fixed_income_quotes` | (`asset_id`, `date`) | taxas e preços bid/ask/referência publicados, provider, `retrieved_at` |
| `curve_definitions` | `code` | curva: país, moeda, tipo, capitalização, base de prazo, provider, método de construção |
| `yield_curves` | (`curve_code`, `date`, `tenor_days`) | vértice: rótulo, anos, taxa %, vencimento, ativo de origem, `retrieved_at` |
| `data_quality_reports` | `id` | score + relatório JSONB por ativo/período |

### Estratégias e backtests

| Tabela | Chave | Conteúdo |
|---|---|---|
| `strategies` | único (`code`, `version`) | nome, descrição, JSON Schema dos parâmetros, hash do código-fonte |
| `backtests` | `id` UUID | config JSONB + `config_hash`, `dataset_hash`, versões, `data_snapshot` (dados usados), seed, modelo de execução, avisos, duração |
| `backtest_metrics` | (`backtest_id`, `scope`, `sample`) | `scope` ∈ strategy/benchmark/relative/benchmarks (este último: {código: {benchmark, relative}} dos `extra_benchmarks`); `sample` ∈ full/in_sample/out_of_sample |
| `backtest_timeseries` | (`backtest_id`, `ts`) | patrimônio, caixa, exposição bruta/líquida, alavancagem, drawdown, benchmark, `extra_benchmarks` (JSONB {código: patrimônio}, nulo sem benchmarks adicionais), turnover, rf |
| `backtest_positions` | (`backtest_id`, `ts`, `symbol`) | quantidade, peso, valor |
| `backtest_orders` | `id` | sinal em, executada em, lado, quantidade, preço ref/execução, comissão, slippage |
| `backtest_trades` | `id` | round-trips: entrada/saída, preços médios, P&L, retorno, custos, barras, aberto? |
| `research_runs` | `id` UUID | estudos de robustez: `kind` (sensitivity, walk_forward, monte_carlo), config base, parâmetros do estudo, resultado JSONB, versões, semente |

Apagar um backtest remove em cascata métricas, séries, posições, ordens e trades.

## Experimentos e snapshots

| Tabela | Chave | Conteúdo |
|---|---|---|
| `experiments` | `id` UUID | nome, notas, `spec` (ResearchSpec) + `spec_hash`, estudo, status, `data_mode` (live/snapshot), job, `dataset_snapshot_id`, backtest/estudo gerado, `resolved` (semente MC, tentativas anteriores), `results` (determinísticos: sem ids nem durações), `reproduction_of` + `reproduction` (veredito), versões |
| `dataset_snapshots` | `id` = hash do conteúdo | caminho no disco (`data/snapshots/<hash[:24]>`), nº de itens, bytes, manifesto completo, `methodology` (formato 3: calendário e fuso original do provider por listing; metodologia e rolagens de cada futuro contínuo). Formato 4 (B3.2), sem coluna nova: o manifesto JSONB ganha os itens `identity:<listing_id>` (listing, security, histórico completo de `asset_identifiers`, mapeamentos de provider, linhagem por registro) e `resolution:*` (como cada símbolo/identificador foi resolvido), a seção `identity` (`identity_hash`, chaves, data de leitura) e, só quando o run leu dividendos/splits, a seção `corporate_actions` (`dataset: null`). Snapshots anteriores: `identity` ausente = null (ver BACKTEST_METHODOLOGY §9). Formato 7 (B3.6.3), sem coluna nova: itens `corporate_actions:<listing_id>` (o ledger inteiro da listing, todas as versões) só quando o run leu um ledger não vazio, e a seção `corporate_actions` ganha `dataset: "corporate_actions"` + contagens por listing; os demais runs continuam formato 6 com o mesmo id |
| `jobs` | `id` UUID | fila de tarefas: tipo, parâmetros, status, progresso, heartbeat, cancelamento, resultado |
| `research_cells` | `id` | cada combinação avaliada por um estudo: parâmetros, `config_hash`, `dataset_hash`, métricas IS/OOS |

A ligação é num só sentido (experimento → backtest/estudo); `backtests` e `research_runs`
continuam iguais. Os arquivos ficam no volume de dados; os nomes usam os primeiros 96 bits dos
hashes (limite de 260 caracteres de caminho do Windows), e cada arquivo é verificado pelo hash
completo.

## Um ativo, várias fontes

Cada instrumento é **um** ativo. Cadastrar o mesmo instrumento por outro provider (mesmo ticker
sem sufixo `.SA`/`.B3`, mesma bolsa e moeda) adiciona uma **fonte** a ele em vez de criar
duplicata (`POST /assets` responde 200 com `merged: true`).

- **Fonte primária:** a que traz proventos e splits (Yahoo). Se o ativo nasceu de uma fonte
  bruta (COTAHIST) e depois ganha o Yahoo, o Yahoo é promovido. As barras antigas vão para
  `source_bars`; nada é apagado.
- **Dupla checagem:** `GET /assets/{symbol}/crosscheck`. As fontes são comparadas na base da primária
  (bruto ÷ splits futuros da primária). O resultado traz os pregões comuns, os que existem só numa fonte,
  a diferença mediana e máxima e as divergências acima de 0,5%. Nos backtests, divergências nas fontes
  armazenadas viram aviso.
- **Complementação:** pregões ausentes na primária, **dentro** do intervalo dela, são preenchidos pela
  secundária convertida. Só acontece se as fontes concordam: mediana ≤ 0,2% em ≥ 20 pregões comuns.
  Os dias preenchidos não têm proventos, e a complementação é sempre avisada no backtest e registrada
  no snapshot (`complemented`).
- **Apelido:** `PETR4.B3` em um backtest lê **somente** a fonte B3.
- **Migração `b7a1c2d3e4f5`:** unificou os duplicados existentes (PETR4 + PETR4.B3), movendo as barras
  para `source_bars` e re-apontando as ingestões. O backtest antigo com PETR4.B3 reexecuta com dados e
  métricas idênticos.

## Identidade: security, listing e identificadores (multi-asset B2)

- **Security** (`securities`) é o instrumento econômico: a ação de uma companhia, um fundo, um
  criptoativo, um título. **Listing** (`assets`, nome mantido por compatibilidade) é uma linha
  negociável dessa security num venue, numa moeda. O `assets.id` é o **listing_id**, e
  `security_id` liga a listing à security.
  - Um ETF domiciliado na Irlanda: uma security com `domicile_country = IE`, `fund_currency = USD`
    e ISIN IE…, que tem N listings (XLON em USD, XLON em GBp, XAMS em EUR…). A bolsa de listagem
    **não** é o domicílio.
- **Ticker não é identidade.** `assets.symbol` é o ticker **atual**, e o histórico fica em
  `asset_identifiers`. A resolução (`repositories.resolve_symbol`, bloco B3.2.1) depende da operação:
  - **histórica** (`as_of` ou `period=(início, fim)` — todo backtest, pesquisa e universo): a listing que
    carregou o ticker na data / em algum momento do período, **sem fallback** para quem o carregou em outra
    época. Status (`core.enums.ResolutionStatus`): `TEMPORAL_MATCH`, `UNBOUNDED` (só casou por validade de
    início desconhecido, ou por alias de fonte), `AMBIGUOUS` (erro) e `UNRESOLVED` (`DATA NOT AVAILABLE`,
    citando as listings que carregaram o ticker fora do período, sem usá-las);
  - **atual** (sem data — rotas que consultam/editam um ativo cadastrado, cadastro, imports): o ticker hoje
    e, se ninguém o carrega hoje, a única listing que já o carregou (`EVER_CARRIED`). Nunca usada por backtest;
  - **mais de uma** candidata é erro (`AmbiguousSymbolError`, HTTP 422), com as opções;
  - `TICKER:MIC` (ex.: `CSPX:XLON`) restringe a um venue e é determinístico (e respeita o período).
  Detalhes e efeitos em `BACKTEST_METHODOLOGY.md`, "Resolução histórica de instrumentos".
  - No backtest, a chave pedida (`CSPX:XLON`, ou um ticker antigo) nomeia a posição, então duas
    listings com o mesmo ticker não colidem.
- **Mudanças de identidade** (`services/instruments.py`):
  - **troca de ticker** (`change_ticker`): mesma listing, e o ticker antigo vale até a véspera;
  - **troca de ISIN da mesma security** (`change_isin`): mesma security, com histórico dos dois ISINs;
  - **substituição** (`replace_listing`): outro instrumento reutiliza o ticker (por exemplo, direitos
    de subscrição na B3, com um ISIN novo a cada emissão). A listing antiga é fechada na véspera e
    uma nova security e uma nova listing são criadas.
- **Uma listing ativa** por (ticker, venue). Listings encerradas podem repetir o par.
- **Identificadores:**
  - TICKER, FIGI, SEDOL e CUSIP pertencem à listing; ISIN pertence à security.
  - Símbolos de provider continuam em `asset_sources` (não são duplicados).
  - `GET /assets/{symbol}/identity?as_of=` mostra tudo: security, listings irmãs, histórico e
    símbolos de provider.
- **Venue e calendário:** o calendário é da listing, definido pelo venue (`data/calendars.py:
  VENUES`, MIC → país ISO 10383, calendário `exchange_calendars`, fuso).
  - Cripto não é uma pseudo-bolsa: cada venue tem código próprio (`BINANCE`, `COINBASE`, `KRAKEN`)
    com calendário `24/7`. `CCC` é o composto do Yahoo/CoinMarketCap, que não é um venue.
  - A barra diária de cripto é o dia UTC (00:00–24:00 UTC).
- **Moeda e unidade:**
  - `currency` é a moeda de negociação (ISO 4217); a moeda do fundo fica na security;
    `settlement_currency`, quando difere, fica na listing.
  - Subunidades: uma linha cotada em pence (`GBp`/`GBX`) tem `currency = GBP` e `price_scale = 0.01`.
    `MarketDataService.get_bars` converte os preços (volume não), o backtest avisa (`price_scale`)
    e o snapshot registra.
  - Stablecoins (USDT, USDC…) são moedas próprias e **nunca** são tratadas como USD
    (`core/currencies.py`; o câmbio responde DATA NOT AVAILABLE).
- **Tipo de instrumento** (`InstrumentType`, na listing):
  - valores: STOCK, BDR, ETF, FUND, INDEX, CRYPTO_SPOT, CRYPTO_PERPETUAL, CRYPTO_FUTURE, COMMODITY_SPOT,
    COMMODITY_FUTURE, BOND, CASH, FX, RATE, OTHER;
  - spot, perpétuo e futuro com vencimento nunca se misturam;
  - `instrument_type_source` diz de onde veio;
  - **ETF só por fonte de classificação.** O código BDI 14 do COTAHIST mistura ETF, FIAGRO, FIP e FIDC,
    então vira `FUND`. A classificação do Yahoo por nome é marcada como heurística na fonte.
  - A classificação do fundo (ETF, FII, FIAGRO…) fica na security, sempre com
    `classification_source`.
- **Classe (`asset_class`)**, mantida por compatibilidade: exposição econômica
  (`equity, etf, fund, index, fx, commodity, crypto, fixed_income, future, rate, cash, other`).
  - Futuros com vencimento são `future`; o perpétuo de cripto é `crypto`.
  - Correspondência com a lista pedida: BOND = `fixed_income`.

### ETFs dos EUA e ETFs domiciliados na Irlanda (blocos 5 e 6)

- **Onde fica cada atributo:**

  | Atributo | Nível | Onde |
  |---|---|---|
  | domicílio, moeda do fundo (base), ISIN | instrumento econômico (classe de cotas) | `securities` |
  | emissor, gestor, benchmark, UCITS, política e frequência de distribuição, replicação, taxa | classe de cotas, com histórico | `fund_terms` |
  | bolsa, ticker, moeda de negociação, `price_scale`, calendário | linha negociável | `assets` (listings) |

- **Moedas:** a moeda de negociação (`assets.currency`, exposta como `trading_currency`) nunca é
  assumida igual à moeda do fundo (`securities.fund_currency`).
- **ETF irlandês:** `securities.domicile_country = IE`. Não existe "bolsa irlandesa" no modelo: as
  listings ficam nas bolsas onde a classe é negociada (XLON, XAMS, XETR…).
- **Política de distribuição** (acumulação ou distribuição) é da **classe de cotas**, que tem ISIN
  próprio, e não da listing.
  - Exemplo, com dados lidos no justETF em 2026-09-24: o Vanguard FTSE All-World UCITS ETF tem a
    classe acumuladora IE00BK5BQT80 (listings VWRA em Londres/USD, VWRP em Londres/GBp e VWCE em
    Amsterdã/EUR) e a distribuidora IE00B3RBWM25 (VWRL em Amsterdã/EUR, entre outras).
  - São duas securities ligadas pelo mesmo `fund_group`. `GET /securities/{id}` mostra
    `share_classes_of_same_fund`.
- **Nenhum desses campos é obrigatório** para importar preços. A estrutura só os recebe quando há
  fonte; `fund_terms` exige `source` e aceita várias linhas no tempo (ex.: mudança de taxa).
- **Cadastro:**
  - `POST /securities`, `POST /securities/{id}/fund-terms` e `POST /listings` (listing sem preços);
  - os preços chegam por `POST /data/import/structured`, que aceita `isin` e adota o CSV como fonte
    de uma listing criada sem preços.

### Futuros e commodities (blocos 8 e 9)

- **`future_contracts`** (1:1 com a listing do contrato):
  - campos: `underlying` (raiz, ex.: CL), `venue`, `contract_code` (ex.: CLZ2025; ano com 4 dígitos
    recomendado, porque CLZ5 se repete a cada década), `contract_month` (1º dia do mês de entrega),
    `last_trade_date`, `expiration`, `first_notice_date`, `multiplier` com `multiplier_unit`
    (ex.: 1000 bbl), `settlement_type`, `source` (especificação usada);
  - chave única (underlying, venue, contract_month);
  - `CHECK multiplier > 0` (validado no cadastro e imposto pelo banco);
  - a listing do contrato tem tipo COMMODITY_FUTURE ou CRYPTO_FUTURE e fica encerrada após o último
    dia de negociação.
- **`assets.quote_unit`:** unidade a que o preço se refere (USD **por** bbl, MMBtu, gal, t…).
- **`price_bars.open_interest`:** contratos em aberto no fechamento, vindos do CSV.
  - A coluna só aparece nas barras que a têm, então as barras e os hashes dos ativos existentes não
    mudam.
  - O fechamento do CSV de futuros deve ser o **preço de ajuste (settlement)**.
- **Venues de futuros:** XNYM (NYMEX), XCEC (COMEX), XCME, XCBT, com calendário `CMES`
  (exchange_calendars) e fuso America/Chicago.
- **Commodity spot:** venue `OTCSPOT` (avaliação de preço, não bolsa). A localidade e a licença da
  série ficam em `metadata.spot`.

### Migração `c3a9e7d1f402` (B3.6.1, ledger de eventos corporativos)

Aditiva: só cria `corporate_actions` (nada existente muda; `price_bars`/`source_bars` continuam com
`dividends`/`split_ratio` embutidos como **única** entrada numérica do motor até uma `rules_v7` explícita).

- **Granularidade:** listing (`asset_id`); `security_id` copiado quando a listing tem um. Eventos nunca são
  propagados entre listings da mesma security (ADR/dupla listagem; decisão de 2026-10-17).
- **Append-only:** conteúdo nunca é alterado; uma revisão (hash dos campos econômicos mudou) gera linha nova e
  fecha a anterior (`superseded_at`, `superseded_by`); um evento que some de uma janela autoritativa é fechado sem
  sucessor; cancelamento é uma versão com `status = cancelled`. "O que o banco sabia em T":
  `first_seen_at <= T AND (superseded_at IS NULL OR superseded_at > T)`.
- **Origens:** `dataset` (API de eventos: Alpaca, Sina), `embedded_bars` (extraído das colunas das barras: Yahoo e,
  como registro, Alpaca/Tencent), `derived` (passos do fator de referência da Sina aplicados pela Tencent),
  `user_csv` (reservado).
- **Valores:** `cash_amount` é por ação detida no evento, sem ajuste de split, na moeda `cash_currency` (escala
  de sub-unidade aplicada: pence → GBP); `delivered_amount`/`delivered_basis` guardam o valor como o provider
  entregou. Evento *marker-only* (tipo conhecido, sem valor/fator — ex.: futuros marcadores ESPECI do COTAHIST,
  gate B3.6.6) é aceito com `unsupported_reason` e flag `marker_only`.
- **Refresh total** das barras apaga `data_ingestions` da listing: `ingestion_id` vira NULL (FK `SET NULL`), o
  `lineage` da linha mantém a identidade do download; nenhuma linha do ledger é apagada.
- **Constraints:** tipos/origens/status/knowledge_basis/tax_basis/delivered_basis em listas fechadas, valor ≥ 0,
  fatores e preço de direitos > 0, `superseded_by` só em linha fechada, `superseded_at ≥ first_seen_at`.
- Testada em instalação nova (vazio → head) e em banco existente (head anterior com dados → head → downgrade →
  head), `tests/integration/test_corporate_actions_ledger.py`; aplicada a uma cópia do banco live antes do live.

### Migração `f2b8d4a6c1e9` (endurecimento do ledger, revisão do agente database 2026-10-17)

Aditiva/apertos, nenhuma linha alterada (`c3a9e7d1f402` não foi editada): índice parcial em `superseded_by`
(`WHERE superseded_by IS NOT NULL`); índice parcial `(asset_id, ex_date) WHERE superseded_at IS NULL` (ledger
corrente); remove `ix_corporate_actions_provider_id` (todas as consultas entram por `asset_id`; o índice único
`(asset_id, provider_id, event_key)` cobre o filtro por provider); CHECK `length(record_hash) = 64`; FK `asset_id`
`CASCADE → RESTRICT` (ledger append-only: apagar uma listing não pode apagar seus eventos em silêncio). Nenhum caminho
do código apaga listings (verificado: só fixtures de teste, sem linhas de ledger); uma listing termina com
`delisted_at`/`is_active`; um delete deliberado precisa apagar — e justificar — as linhas do ledger antes. Testada em
banco novo e existente (upgrade/downgrade), numa cópia do live com 42 371 linhas e aplicada ao live.

### Papel de fonte `events` (B3.6.6, decisão do usuário 2026-10-24 B; sem migração)

`asset_sources.role` (texto livre, `String(10)`, sem CHECK) ganha o valor `events`: o provider serve só os EVENTOS da
listing (ledger), nunca barras (`data/events_only.py`). Fora da lista de fontes do serviço de dados, dos snapshots, da
identidade, da resolução por símbolo de provider e da API; `source_bars` não é escrito. A guarda existente "um papel por
provider por listing" continua valendo.

### Migração `e5a8c3f1b726` (B3.6.6 fase 1, reconciliação Yahoo `.SA` x ESPECI)

Aditiva: cria só `corporate_action_reconciliation` (FKs RESTRICT para `assets` e `corporate_actions`; nenhuma tabela ou
linha existente muda; ledger md5 igual antes e depois). Downgrade remove a tabela (perde os `first_seen_at`; as linhas
são recomputáveis do ledger e dos arquivos COTAHIST guardados). Testada: `tests/integration/test_br_reconciliation_db.py`
(modelo = tabela), `test_corporate_actions_ledger.py` (instalação nova até o head); aplicada ao live em 2026-10-22.

### Migração `b9e4c2a7d815` (B3.6.4a, índice CVM IPE e camada de conhecimento)

Aditiva: cria `regulatory_filing_index`, `regulatory_filing_classes` e `corporate_action_knowledge` (nenhuma tabela ou
linha existente muda; FKs RESTRICT para `assets`, `corporate_actions` e o índice; `fundamental_ingestions` guarda a
linhagem dos zips). Desenho fora do ledger para não mudar `corporate_actions.record_hash`, os itens de snapshot formato
7 nem o `dataset_hash` de reruns. Downgrade remove as três tabelas (perde os instantes `first_seen_at`; os zips
guardados permitem reconstruir o índice). Testada: `tests/integration/test_event_knowledge.py` (upgrade do head
anterior, modelo = migração, downgrade, upgrade); aplicada ao live em 2026-10-20.

### Migração `a4c7e1d9b352` (B3.6.6 fase 0)

Só alarga o CHECK `ck_corporate_actions_origin` com `marker`: ex-marcador de uma fonte que dá data e tipo, sem valor
nem fator (ESPECI do COTAHIST; linhas *marker-only*, flag `marker_only`, `unsupported_reason` obrigatório). O
downgrade falha de propósito enquanto houver linhas `marker` (nada é apagado).

Linhas de auditoria do ledger em `data_ingestions`: `frequency = 'ca'`, `status = 'ledger_audit'`, `asset_id` NULL,
`source_id = corporate_actions:listing=<id>:<origem>`, `transformation = corporate_actions_ledger=<relatório JSON>`
(rejeições, marcações, alertas de guarda). Nunca são cobertura (`status` ≠ success) e não são apagadas por refresh de
barras (sem `asset_id`). Desde 2026-10-18 são idempotentes: um lote que só revê as rejeições/alertas da última
linha da mesma listing/provider/origem e não grava versão marcada nova não grava outra linha.

Sem migração (2026-10-18, revisão de duplicatas Alpaca e alias COTAHIST):
- `corporate_actions.quality_flags` ganha os códigos `reviewed_duplicate` (cópia revisada como duplicata: não
  aplicada pelas barras da base `alpaca feed=iex actions=v2`), `reviewed_kept` (a gêmea aplicada) e
  `reviewed_legitimate` (duas distribuições reais), com `review`, `review_table`, `verdict`, `pattern`, `decided_by`,
  `decided_on`, `of` e a evidência; gravados como NOVA versão (append-only) quando a listing é baixada de novo;
- `asset_sources.alias = <SYM>.B3` nas fontes COTAHIST secundárias (live: VALE3, BBAS3, WEGE3, BOVA11, DIVO11,
  IVVB11; PETR4.B3 já existia) - escolhe as barras cruas num run; a primária não muda;
- `corporate_actions` (2026-10-19): uma linha re-derivada por regra nova e que deixou de existir é RETIRADA por
  nova versão (`status = cancelled`, flag `withdrawn_by_rule` com motivo e `previous_version`; `lineage.withdrawn`);
  nada é apagado (onset ESPECI v2: 449 linhas);
- `asset_sources.metadata.alias_assigned` (`alias`, `at`, `by`, `decision`; `at_precision` quando o instante foi
  registrado depois): a data do alias, distinta de `added_at` (data da fonte); usada na linhagem de identidade;
- `data_ingestions.transformation` de um refresh por mudança de base: `basis_refresh_diff=<JSON>` (desde 2026-10-19);
- `asset_sources.metadata.dataset_basis` / `data_ingestions.transformation` das listings Alpaca:
  `alpaca feed=iex actions=v2`.

### Migração `f1c7a3e5b820` (Fase B, blocos 10B, 10C e 10E)

- `filings.accepted_at`: `acceptanceDateTime` da SEC, em UTC.
- `filings.availability_basis`: a regra que definiu `availability_date`. É preenchida também nos
  filings CVM existentes.
- `fundamental_facts.currency`: vai para 20 caracteres, para caber as unidades XBRL.
- `fundamental_facts.account_code`: vai para 255 caracteres, porque há tags US-GAAP com mais de 40.
- `companies.country`: passa a aceitar NULL (o país de um filer SEC nem sempre é informado).

### Migração `e4b8c1d2a9f3` (Fase B, blocos 10A e 10D)

Cria as tabelas de fundamentos e dados regulatórios (detalhes em FUNDAMENTALS.md):

- `companies`: entidade legal por CNPJ;
- `company_registrations`: registro na CVM, com situação e datas;
- `fundamental_ingestions`: linhagem dos arquivos, com SHA-256;
- `filings`: cada versão de DFP/ITR, com `filing_date` e `availability_date`;
- `fundamental_facts`: período financeiro + datas de publicação e disponibilidade. A chave única trata
  `period_start` NULL como igual (`NULLS NOT DISTINCT`, PostgreSQL ≥ 15).

Adiciona `securities.company_id` e `company_link_source` (emissor, ligado explicitamente). Nenhum dado
existente muda.

### Migração `d7a3b9e2f615` (blocos 12 a 15)

- `dataset_snapshots.methodology` (JSONB, NULL nos snapshots anteriores);
- `CHECK multiplier > 0` em `future_contracts`;
- `backtest_orders.side` de VARCHAR(4) para VARCHAR(20). As ordens de rolagem são gravadas como
  "sell (roll_out)" / "buy (roll_in)", o que não cabia: um backtest **persistido** com futuro
  contínuo falhava (encontrado pelo teste do bloco 14).

Nenhum dado existente muda.

### Migração `c5e1a9d7b204`

Adiciona `assets.quote_unit`, `price_bars.open_interest` e `future_contracts`. Nenhum dado existente
muda.

### Migração `b8d4f2a6c913`

Cria `fund_terms`. Nenhum dado existente muda.

### Migração `a7c3e9f10b24`

- Cria `securities` e `asset_identifiers`, adiciona as colunas de listing e restringe a unicidade às
  listings ativas.
- Preenche por regras documentadas:
  - tipo pelo BDI gravado no cadastro COTAHIST (02 → STOCK, 34 → BDR, 12/14 → FUND); para os demais,
    tipo pela classe, com a fonte dizendo isso;
  - calendário e país pelo venue;
  - uma security por ISIN já registrado.
- Na base de desenvolvimento: 417 securities com ISIN do COTAHIST. Nenhum ETF foi criado pelo BDI.
  As listings do Yahoo ficam sem security, porque não há ISIN registrado (DATA NOT AVAILABLE até
  haver fonte).
- Um hook (`models._listing_defaults`) completa tipo, calendário e país em caminhos antigos de
  criação (CSV, seed, sync de títulos). A fonte registrada é "default of asset_class".

### Limitações conhecidas (pendentes para os blocos de dados)

- **Ticker com mais de um ISIN no COTAHIST:** resolvido no bloco B3 ETFs.
  - O símbolo `TICKER@ISIN` lê um único instrumento, e o registro em massa cria uma listing por ISIN.
  - Tickers simples antigos continuam como antes, com nota na linhagem quando misturam ISINs. Nenhum
    dos 421 atuais mistura.
- **Universo ponto-no-tempo:** as chaves ainda são os símbolos atuais. Duas listings encerradas com o
  mesmo ticker e venue no mesmo universo são rejeitadas como ambíguas, em vez de somadas.
- **Anualização:** resolvida no bloco 7 (cripto). Ver BACKTEST_METHODOLOGY.md, "Anualização por
  calendário".

## Dados de universo (B2)

| Tabela | Chave | Conteúdo |
|---|---|---|
| `asset_attribute_versions` | id; único (asset_id, attribute, valid_from, version) | livro append-only e bitemporal de atributos, lido por `rules_v10`: `valid_from`/`valid_to`, `available_at`, `availability_status`, `availability_evidence`, `imported_at`, `source`, `source_kind`, `file_sha256`, `note` |
| `strategy_definitions` | id; único (key, version); índice em `definition_hash` | biblioteca do construtor (B4.1.3b, migração `c4f1a8d62e07`): uma linha por VERSÃO salva de uma árvore `RULE_BUILDER`; `key` (id estável, gerado pela API), `version`, `name`, `description`, `grammar_version`, `tree` (JSONB, forma canônica congelada), `definition_hash`, `parent_id` (versão de origem), `created_at` (relógio do banco), `archived_at` (única coluna mutável, igual em todas as linhas da `key`). Append-only por gatilho (recusa `DELETE` e `UPDATE` de qualquer outra coluna). O gatilho protege contra bugs da aplicação, não contra o dono da tabela (que pode desabilitá-lo ou usar `TRUNCATE`): na hospedagem, a API deve rodar com papel não dono (ou ganhar um gatilho `BEFORE TRUNCATE`). Conveniência: nada entra em hash e um run não depende dela; sem coluna de dono (`docs/API.md`, *Biblioteca de estratégias*) |
| `asset_attributes` | (asset_id, attribute, valid_from) | valor numérico (`value_num`) ou texto (`value_text`), `source`; válido de `valid_from` até a próxima linha do mesmo atributo |
| `universe_memberships` | (set_code, asset_id, start_date) | `end_date` (nulo = ainda membro, inclusivo), `source` |

Ambas só recebem dados importados pelo usuário (CSV, tudo ou nada); nada é preenchido pela
plataforma.
