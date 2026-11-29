# Moedas e câmbio

Moedas suportadas: **BRL, USD, EUR, JPY, GBP, CHF, KRW, CNY, HKD** (CNY e HKD desde B3.5.4, 2026-10-09). Código em `data/fx.py`; API em `/fx`
e `/fx/routes`; tela em *Market Data → Câmbio*. `/fx/routes` devolve `currencies` e `direct` (como antes, agora com
`fixing_time_utc` em cada rota) e, aditivos, `stablecoins` e `stablecoin_direct` (USDT/BRL, USDC/BRL; `kind =
exchange_price`, fixing 00:00 UTC) e `stablecoin_usd` (USDT/USD, USDC/USD pela Coinbase, decisão 2026-10-15;
`tier = exploratory`).

**Moeda de negociação, subunidades e stablecoins (multi-asset B2):**

- Cada listing tem sua moeda de negociação (`assets.currency`, ISO 4217). A moeda do fundo fica em
  `securities.fund_currency` e não é assumida igual à de negociação.
- Linhas cotadas em subunidade (`GBp`/`GBX` pence, `ZAc`, `ILA`) têm `price_scale = 0.01`. Os preços
  são convertidos para a moeda antes de qualquer cálculo, e o backtest avisa.
- **Stablecoins (USDT, USDC, DAI, BUSD, EURC) são moedas distintas** e **nunca** são tratadas como USD.
  Desde o bloco F8 (2026-10-07, decisão do usuário: só USDT e USDC) há rotas para elas:
  - **USDT/BRL e USDC/BRL:** fechamento diário da Binance (`BINANCE:USDTBRL`, `BINANCE:USDCBRL`, provider
    `binance_fx`). É **preço de corretora, não fixing oficial**; a linhagem diz isso.
  - **Data do fixing = data do fechamento.** A vela do dia UTC D fecha às 00:00 UTC de D+1 (21h de D em Brasília,
    depois do fechamento da B3 e da NYSE), então o valor é datado **D+1**. O `as_of` (fixing ≤ data da barra) nunca
    usa um preço formado depois da barra. Em listings 24/7 com barras diárias o alinhamento é por instante (seção
    *Instante de fixing e listings 24/7*): a barra D usa a vela D, que fecha no mesmo instante que a barra.
  - **Stablecoin/X, X em EUR, JPY, GBP, CHF:** cruzamento via BRL com a PTAX, só em datas em que as duas pernas
    foram publicadas. Os horários de fixing diferem (00:00 UTC × ~13h Brasília) e a linhagem avisa.
  - **USDT/USDC (e o inverso):** cruzamento via BRL das duas velas da Binance (`BINANCE:USDTBRL x
    1/BINANCE:USDCBRL`), só em datas em que as duas foram publicadas. As duas pernas têm o mesmo instante de
    fixing (00:00 UTC); **não há PTAX nem USD** nessa rota, e a nota da linhagem diz exatamente isso (a nota
    "cruzado com a PTAX" só aparece quando a rota tem uma perna PTAX).
  - **Até 2026-10-14: stablecoin/USD e stablecoin/KRW eram DATA NOT AVAILABLE** (Coinbase rejeitada nos termos,
    Kraken proíbe extração automatizada, termos da Gemini ilegíveis - 2026-10-07).
  - **USDT/USD e USDC/USD (EXPLORATÓRIO):** fechamento diário da Coinbase
    Exchange (endpoints públicos, sem conta e sem chave; provider `coinbase_public`). Mesma convenção da Binance: a
    vela do dia UTC D fecha às 00:00 UTC de D+1 e é datada **D+1** (instante 00:00 UTC, igualdade causal na
    `instant_v1`).
    - USDT/USD = `COINBASE:USDT-USD` (direto). Cobertura real: primeira vela diária **2021-05-04** (verificado
      2026-10-15); antes disso é DATA NOT AVAILABLE.
    - **USDC/USD não é produto da Coinbase** (`/products` não o lista; `/products/USDC-USD` → HTTP 404 em
      2026-10-15: a Coinbase converte USDC↔USD 1:1 fora do livro). A taxa é o cruzamento explícito
      `COINBASE:USDT-USD x 1/COINBASE:USDT-USDC` (duas velas da Coinbase no mesmo instante, só em datas em que as
      duas existem; tick do USDT-USDC = 0,0001 limita a precisão). **Nunca** é assumida igual a 1. Cobertura real:
      primeira vela do USDT-USDC **2021-05-04**; sem velas de 2022-07-14 a 2022-08-17 (fixings 2022-07-15..08-18
      ausentes, DATA NOT AVAILABLE). (Na crise do SVB a série mostra o descolamento: 2023-03-11,
      USDT-USD 1,00769 / USDT-USDC 1,0421 → USDC/USD ≈ 0,967.)
    - Stablecoin/KRW, CNY, HKD: só existem via USD (coin/USD × FRED H.10), em datas co-publicadas.
    - **Prioridade de rotas (reprodutibilidade):** toda rota que existia antes continua igual - USDT/BRL e
      USDC/BRL pela Binance, coin/EUR/JPY/GBP/CHF via BRL com PTAX, **USDT/USDC continua o cruzamento Binance via
      BRL** (o par USDT-USDC da Coinbase NÃO vira rota direta). As pernas Coinbase só atendem pares que antes eram
      DATA NOT AVAILABLE (coin/USD e coin/KRW/CNY/HKD). Snapshots usam o que gravaram. Sem as séries Coinbase
      cadastradas, coin/USD continua DATA NOT AVAILABLE. O par stablecoin/USD **nunca** é derivado via BRL.
    - **Tier:** uma conversão com perna `coinbase_public` torna o run EXPLORATÓRIO (`data_tier`, rótulo
      `fx:USDT/USD`); a linhagem e o aviso `fx_cross` levam a nota de licença.
  - **DAI, BUSD, EURC:** DATA NOT AVAILABLE.
  - **Resultados existentes:** nada muda. A PTAX continua sendo a fonte de USD/BRL e das moedas fiduciárias;
    só passam a funcionar conversões que antes respondiam DATA NOT AVAILABLE (ex.: listing em USDT numa conta
    em BRL).

## Rotas (séries verificadas em 2026-09-23)

| Par | Série | Fonte |
|---|---|---|
| USD/BRL, EUR/BRL, JPY/BRL, GBP/BRL, CHF/BRL | `<X>BRL_PTAX` | BCB PTAX, boletim de fechamento, venda |
| USD/KRW, USD/JPY, USD/CHF | `FRED:DEXKOUS`, `FRED:DEXJPUS`, `FRED:DEXSZUS` | FRED H.10 (meio-dia em Nova York) |
| EUR/USD, GBP/USD | `FRED:DEXUSEU`, `FRED:DEXUSUK` | FRED H.10 |
| USD/CNY, USD/HKD | `FRED:DEXCHUS`, `FRED:DEXHKUS` | FRED H.10 (B3.5.4; primeira observação 1981-01-02; "Public Domain: Citation Requested") |
| USD/INR | `FRED:DEXINUS` | FRED H.10 (B3.5.7; INR por 1 USD, mesma convenção de `DEXKOUS`; CSV desde 1973-01-02, 13.478 observações carregadas; última observação lida 2026-10-09: 96,73) |
| USD/TWD | `FRED:DEXTAUS` | FRED H.10 (B3.5.6; TWD por 1 USD, mesma convenção de `DEXKOUS`; CSV desde 1983-10-03; última observação lida 2026-10-09) |

- **Pares inversos:** 1 / par direto.
- **Demais pares:** **cruzamento explícito**, primeiro via BRL e depois via USD. Exemplos:
  - KRW/BRL = 1/DEXKOUS × USDBRL_PTAX.
  - EUR/JPY = EURBRL_PTAX × 1/JPYBRL_PTAX.
  - GBP/KRW = DEXUSUK × DEXKOUS.
- **Datas das pernas:** só são combinadas as datas em que **as duas pernas foram publicadas**. Nada é preenchido.
- **KRW:** não existe na PTAX, então KRW/BRL sempre cruza fontes com horários de fixing diferentes.
  A linhagem registra isso numa nota.
- **TWD (B3.5.6, 2026-10-15):** a PTAX não tem TWD. TWD/BRL = 1/DEXTAUS × USDBRL_PTAX (cruzamento via USD só nas datas em que as duas
  pernas foram publicadas; nada interpolado), com o instante de fixing do H.10 (17:00 UTC). O H.10 publica com atraso de dias
  (o aviso `fx_stale_tail` se aplica). Subunidades não existem (`price_scale` 1.0). Listings TWSE/TPEx (`XTAI`/`ROCO`) cotam em TWD.
- **SEK, NOK, DKK (B3.5.2, 2026-10-17):** a PTAX não tem as três. X/BRL = 1/DEXSDUS (SEK), 1/DEXNOUS (NOK) ou 1/DEXDNUS (DKK) × USDBRL_PTAX (cruzamento via USD só nas datas em que as
  duas pernas foram publicadas; nada interpolado), com o instante de fixing do H.10 (17:00 UTC). Convenção: unidades por 1 USD (como `DEXKOUS`; CSVs lidos em 2026-10-17: desde
  1971-01-04, última observação 2026-10-09 = 10,0039 / 9,5665 / 6,678). `fx_stale_tail` se aplica. EUR e GBP vêm do H.10 em **USD por unidade** (`DEXUSEU`, `DEXUSUK`) e para BRL pela
  PTAX direta (`EURBRL_PTAX`, `GBPBRL_PTAX`); CHF: `CHFBRL_PTAX` e `DEXSZUS` (CHF por USD). Londres cota em **pence** (`GBp`/`GBX`): a listing guarda GBP e `price_scale = 0.01`; preços
  e dividendos são escalados ao carregar as barras, o volume nunca, e o run avisa `price_scale`. As séries `FRED:DEXSDUS/DEXNOUS/DEXDNUS` estão registradas no banco.
- **INR (B3.5.7, 2026-10-16):** a PTAX não tem INR. INR/BRL = 1/DEXINUS × USDBRL_PTAX (cruzamento via USD só nas datas em que as duas
  pernas foram publicadas; nada interpolado), com o instante de fixing do H.10 (17:00 UTC). O H.10 publica com atraso de dias (`fx_stale_tail`
  se aplica: o último pregão de um run pode ser avaliado com o fixing de vários dias antes). O pregão indiano fecha às 10:00 UTC, antes do
  fixing, então em `instant_v1` a barra do dia D usa o fixing de D-1. Subunidades não existem (`price_scale` 1.0). Listings `XNSE`/`XBOM`
  cotam em INR; a série está registrada e carregada no banco (`FRED:DEXINUS`).
- **CNY e HKD (B3.5.4, 2026-10-09):** a PTAX também não tem CNY nem HKD (endpoint Olinda `Moedas`, lido em
  2026-10-09). CNY/BRL = 1/DEXCHUS × USDBRL_PTAX e HKD/BRL = 1/DEXHKUS × USDBRL_PTAX, como o KRW. O instante de
  fixing é o de todo H.10: 17:00 UTC (`FRED_H10_FIXING_TIME`, tabela de disponibilidade `instant_v1`). XSHG e XHKG
  fecham antes desse instante (07:00 e 08:00 UTC), então na regra `instant_v1` a barra do dia D usa o fixing de D-1.
  - **DEXCHUS é o renminbi ONSHORE (CNY).** Não há série offshore registrada.
  - **`CNH` não é código ISO 4217 e é rejeitado**, nunca normalizado para CNY: `normalize_currency("CNH")` lança
    `ValidationError` (cadastro de ativo, listing, importação), e `FXService.rate` com CNH responde DATA NOT
    AVAILABLE. Uma taxa CNH nunca é tirada da taxa CNY.
  - **Contadores em RMB de Hong Kong** (listings XHKG em CNY, por exemplo 80700.HK) negociam renminbi offshore, mas
    ficam cadastrados em CNY, como o Yahoo informa. Quando são convertidos para outra moeda, a conversão usa a taxa
    onshore DEXCHUS e o run avisa `fx_onshore_proxy_for_offshore_rmb`: a base offshore/onshore não é modelada.
  - Ações B de Xangai são cotadas em USD e as de Shenzhen em HKD. A moeda vem da listing, nunca do venue.
- **Linhagem de toda conversão:** par, transformação (`1/FRED:DEXKOUS x USDBRL_PTAX`), cada perna (série,
  provider, ID na fonte, invertida?, `retrieved_at`), cobertura e notas.

Checagem de consistência (2026-09-18/22):
- JPY/BRL 0,03247 com USD/BRL 5,1161 implica cerca de 157,6 JPY/USD, coerente com o DEXJPUS (155–160 no mês).
- EUR/JPY por PTAX dá 180,1, coerente com EUR/USD (FRED) × USD/JPY.

## Carteira multimoeda (engine 0.3.0)

> Desde a engine 0.7.0, runs novos usam a regra por instante (`instant_v1`, seção *Disponibilidade por instante*).
> As regras desta seção e da seguinte são a regra legada `by_date_v0`, usada em reruns, contas de paper antigas e
> reproduções de snapshots sem regra gravada.

Os ativos e o benchmark (ativo) em moeda diferente de `currency` do backtest são convertidos para a
moeda base:
- **Barras e valuation:** usam o último fixing com data ≤ data da barra (as-of, sem interpolação).
- **Execução na abertura:** usa o último fixing com data **anterior** à barra. O fixing do dia
  ainda não é conhecido na abertura, então não há look-ahead.
- **Listings 24/7 com barras diárias (alinhamento por instante, F8):** ver a seção abaixo.

### Instante de fixing e listings 24/7

Cada taxa carrega o **instante** em que um fixing datado D é conhecido = data + horário UTC da fonte
(`FIXING_TIME_UTC` em `data/fx.py`; gravado na linhagem como `fixing_time_utc`, na taxa e em cada perna). Sempre o
horário **conservador** (o mais tarde):

| Fonte | Horário (UTC) | Por quê |
|---|---|---|
| Binance, fechamento diário | 00:00 | a vela do dia UTC D fecha às 00:00 UTC de D+1 e é datada D+1 |
| BCB PTAX, boletim de fechamento | 17:00 | janelas de 10h a 13h10 de Brasília; publicado depois de 13h10 = 16h10 UTC (UTC−3; ~15h10 UTC no horário de verão, extinto em 2019). 17:00 cobre os dois com folga |
| FRED H.10 | 17:00 | meio-dia em Nova York = 16:00 UTC (EDT) ou 17:00 UTC (EST) |

Num cruzamento, o instante é o da perna **mais tardia** (máximo).

- **Listings 24/7** (calendário `24/7` do listing, o mesmo mecanismo da anualização; numa reprodução, o calendário
  gravado no snapshot) **com barras diárias**: a barra do dia UTC D é rotulada na abertura (00:00 UTC D) e fecha às
  00:00 UTC D+1. O alinhamento é por instante:
  - **fechamento/valuation:** último fixing com instante ≤ 00:00 UTC D+1;
  - **execução na abertura:** último fixing com instante ≤ 00:00 UTC D. A igualdade é causal: o fixing naquele
    instante é o preço de fechamento impresso naquele mesmo instante.
- **Efeito:** perna Binance direta (ex.: listing em USDT numa conta em BRL) → a barra D usa a vela D no fechamento
  e a vela D−1 na abertura (antes: D−1 e D−2, 24h de defasagem desnecessária). Perna PTAX/FRED, ou cruzamento com
  PTAX (ex.: USDT→EUR) → o fixing de D+1 (instante 17:00 UTC de D+1) é posterior ao fechamento, então a barra D
  continua usando o fixing de D no fechamento e o de D−1 na abertura — **idêntico** à regra por data.
- **Resultados existentes (F8):** nada mudou. Só mudaram backtests com listing 24/7 **e** perna stablecoin da Binance.
  Sob `by_date_v0`, listings de bolsa, frequências não diárias e qualquer rota só PTAX/FRED seguem a regra por data;
  desde a engine 0.7.0, runs novos usam a regra por instante para todos (seção seguinte).
- **Defasagem reportada:** dias entre a data da barra e a data do fixing usado, nunca negativa.

### Disponibilidade por instante (engine 0.7.0, regra `instant_v1`)

Regra única (bloco "horários de publicação / PIT por instante"): um valor só é usado no instante `t` se o seu
instante de disponibilidade é `<= t`; nas execuções na abertura, `<` estrito (igualdade só quando todas as pernas são
o fechamento 00:00 UTC da Binance, que é impresso exatamente naquele instante). A regra é um **parâmetro de execução**
(`BacktestRunner(..., availability_rule=...)`), **não** um campo do `BacktestConfig` — o `config_hash` não muda.

- **Instantes da barra** (`data/availability.py::bar_instants`, pelo calendário do listing; numa reprodução, o
  calendário gravado no snapshot):
  - diária de bolsa: fechamento/abertura da sessão (`session_schedule`: horário de verão e pregões reduzidos);
  - diária 24/7: abertura = rótulo (00:00 UTC D), fechamento = D+1 00:00 UTC;
  - intradiária: abertura = rótulo, fechamento = rótulo + duração, limitado ao fechamento da sessão;
  - semanal/mensal (rotulada na última sessão do período): fechamento = fechamento dessa sessão; abertura = abertura
    da **primeira** sessão do período (semana W-FRI / mês).
  - Rótulo que não é sessão do calendário (ou fora do intervalo do calendário, ou listing sem calendário): limite
    **conservador** — fechamento = 00:00 UTC da data da barra, abertura = 12 h antes do início do período (intradiária:
    o próprio rótulo) — e um aviso `bar_instants_fallback` por listing. Nunca uma sessão inventada.
- **Conversão** (`BacktestRunner._to_base_instant`), para **todo** listing e frequência (futuros contínuos incluídos):
  - `close`, dividendos, bid/ask e valuation: último fixing com instante `<=` fechamento da barra;
  - `open` e execuções na abertura: último fixing com instante `<` abertura da barra;
  - `high`/`low`: envelope — `high × max(fixing da abertura, fixing do fechamento)`, `low × min(...)`. Os dois
    fixings são conhecidos no fechamento (quando o extremo é conhecido) e o envelope mantém `low <= open, close <=
    high`.
  - O câmbio é carregado até o último fixing cujo instante pode ser `<=` o fechamento da última barra (no mínimo
    `end_date`): para 24/7 diário com fixing 00:00 UTC isso é `end+1` — o antigo ramo especial vira caso da regra geral,
    com resultado **idêntico**.
  - **Câmbio carregado** a partir de `início − 15 dias` (semanal/mensal: `início − 45 dias`, para alcançar a abertura
    da primeira sessão do período da primeira barra — sem isso ela seria descartada com `fx_coverage`).
  - **Defasagem reportada** (`max_staleness_days`, aviso `fx_staleness` acima de 5 dias; nunca negativa): no
    fechamento, dias entre a data da barra e a data do fixing usado; na abertura, dias entre a data (UTC) do
    **instante de abertura** da barra — semanal/mensal: a abertura da primeira sessão do período, nunca o rótulo, que
    somaria a duração do período — e a data do fixing usado ali.
- **Efeitos para runs novos:**
  - **Venues que fecham antes do fixing** (XTKS 06:00 UTC, XETR 15:30/16:30 UTC × PTAX/FRED 17:00 UTC): o
    fechamento de D usa o fixing de **D−1** (antes: o de D, ainda não publicado — look-ahead de horas).
  - **Intradiárias:** uma barra que fecha antes das 17:00 UTC de D usa a PTAX de D−1 (antes: a de D).
  - **Semanais/mensais:** a execução na abertura usa o fixing anterior à abertura da **primeira** sessão do período
    (antes: o anterior à última sessão).
  - **XNYS e B3 diárias** (fechamento depois das 17:00 UTC, abertura antes): **NAV, valuation e fills idênticos** à
    regra antiga, bit a bit, para os mesmos sinais (teste de regressão) — mas as **colunas `open`/`high`/`low`
    convertidas mudam**: na regra antiga as três eram multiplicadas pelo fixing do fechamento (D); agora `open` usa o
    fixing da abertura (a PTAX de D−1) e `high`/`low` o envelope dos dois. **Estratégias que leem `open`/`high`/`low`
    de um listing convertido** (ex.: `BREAKOUT`, canais de máxima/mínima) podem mudar de sinal — e portanto de NAV —
    em **runs novos**; reruns e reproduções ficam na regra legada (teste
    `test_breakout_on_a_converted_xnys_listing_diverges_only_through_open_high_low`). **24/7 diárias:** NAV/fills
    idênticos pelo mesmo motivo; as colunas `open`/`high`/`low` convertidas mudam da mesma forma.
- **Aviso `fx_stale_tail`** (achado 5, só aviso, sem mudança numérica): a última barra é avaliada com um fixing mais
  antigo do que o último cujo instante seria `<=` o seu fechamento (ainda não publicado, ausente na fonte, não lido —
  o serviço nunca lê depois de ontem — ou feriado da fonte).
- **Tabela de disponibilidade do run** (`availability.availability_table`): regra, horário de cada perna FX e
  publicação de cada série lida no caminho de decisão; gravada em `data_snapshot.availability` (com
  `data_snapshot.availability_rule`) e, num experimento, no snapshot (`methodology:availability`, item com hash; a
  união das tabelas de todas as execuções de um estudo, inclusive as dos processos filhos).

### Regra legada `by_date_v0` e reexecuções

`by_date_v0` é exatamente o comportamento até a engine 0.6.1 (as seções *Carteira multimoeda* e *Instante de fixing e
listings 24/7* acima), preservado **para sempre**, inclusive o look-ahead conhecido de intradiárias e de venues que
fecham antes do fixing:
- **Rerun de backtest** (`POST /backtests/{id}/rerun`): a regra do original (`data_snapshot.availability_rule`;
  ausente → `by_date_v0`). Um backtest anterior à 0.7.0 reproduz os mesmos valores.
- **Reprodução de experimento:** `snapshot` → a regra **e os horários** gravados no snapshot (ausentes, formatos ≤ 5 →
  `by_date_v0`; a reprodução confere a **regra** e a **pertença** de cada perna FX/série usada à tabela gravada — os
  horários/publicações em si são **aplicados a partir da gravação**, não recalculados nem comparados com o código
  atual; num run `by_date_v0`, séries sem publicação conhecida ficam fora da tabela também na reprodução); `live` → a
  regra do original
  (`services.experiments.original_availability_rule`).
- **Paper trading:** contas criadas antes da 0.7.0 ficam em `by_date_v0` para sempre; contas novas gravam
  `instant_v1` no evento `account_created` (append-only).
- **Benchmarks e fatores ex-post** continuam com o alinhamento legado em qualquer run (fora do escopo da regra), assim
  como o accrual de juros (risk-free/caixa), que acontece na data de observação.

**Limitações remanescentes:**
- O H.10 é a taxa do meio-dia, mas o Fed a publica com atraso (semanal); o instante usado é o da observação (D4).
- O horário de publicação é point-in-time; **revisões** não (sem seleção de vintage).
- **Barras antes do primeiro fixing:** são descartadas, com aviso.
- **Defasagem:** defasagem máxima acima de 5 dias gera aviso.
- **Hash:** as séries FX usadas entram no `dataset_hash`.
- **Sinais e alocadores:** veem os preços na moeda base (a moeda do investidor).
- **Benchmarks de taxa** (ex.: CDI) não são convertidos.

**Decomposição** (em `data_snapshot.currency` e na aba *Dados* do resultado):
- **Por ativo:** (1 + total) = (1 + retorno local) × (1 + retorno cambial).
- **Contribuição cambial do portfólio:** Σ w(t−1) × (r_base − r_local) dos ativos estrangeiros.
  Inclui o termo cruzado; é soma aritmética, não composta.
