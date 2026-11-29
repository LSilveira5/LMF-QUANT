# Metodologia de backtest

Este documento descreve **exatamente** o que a engine faz. Qualquer mudança que altere o
resultado numérico de um backtest exige incrementar `ENGINE_VERSION`
(`backend/src/lmf_quant/core/version.py`); a versão é gravada em cada backtest.

## 1. Linha do tempo de uma barra

Para cada barra *i* (preços já na base escolhida — ver §3):

1. **Carregamento do período (i-1, i]** sobre a carteira do fechamento anterior: caixa positivo
   rende a taxa livre de risco (`interest_on_cash`, padrão true), exceto a parte que é garantia
   de short (rende `short_rebate` × taxa); caixa negativo paga taxa livre + `financing_spread`;
   shorts pagam `short_borrow_rate` (ver §2).
2. **Execução** das ordens decididas numa barra anterior:
   - `next_open` (padrão): preço de referência = **abertura** da barra *i*;
   - `next_close`: preço de referência = **fechamento** da barra *i*.
   Vendas executam antes de compras. Um ativo sem barra em *i* (feriado local) mantém a ordem
   pendente até a sua próxima barra.
3. **Marcação a mercado** no fechamento de *i* (último fechamento conhecido para ativos sem barra).
4. **Decisão**: a estratégia fornece pesos-alvo `w_i` calculados com dados **até o fechamento
   de i**. Viram *valores-alvo* `w_i × patrimônio_i`. Um ativo só é negociado se seu peso-alvo
   mudou ou, se `rebalance_threshold` estiver definido, se o peso atual desviou mais que o limite.

Como a decisão (passo 4) é posterior à marcação (passo 3) e a execução ocorre numa barra
**posterior**, um sinal nunca é executado ao preço usado para calculá-lo.

### Reequilíbrio quando um alvo muda (engine ≥ 0.2.0)

Com `full_rebalance_on_change` (padrão), quando **qualquer** peso-alvo muda, **todas** as
posições voltam ao seu alvo. Exemplo: dois ativos a 50%; B sobe até 70% da carteira e A dá
sinal de entrada — sem esse reequilíbrio, A só poderia usar os 30% de caixa e a carteira não
refletiria os alvos da estratégia. Ajustes colaterais menores que 0,1% do patrimônio são
ignorados (evita ordens de 1 ação). Sem mudança de alvo, posições só são reequilibradas se
`rebalance_threshold` estiver definido. Backtests de um único ativo não são afetados.

### Ordens nocionais

A quantidade de ações é definida **no momento da execução**: `qtd = valor-alvo / preço de
execução` (arredondada para baixo em ações inteiras, salvo `fractional_shares`). Isso modela
uma ordem a mercado "compre R$ X na abertura": um gap entre decisão e execução não deixa
capital ocioso nem gasta mais do que o previsto. É causal — o preço de execução é conhecido
quando a ordem executa.

## 2. Custos

| Custo | Modelo |
|---|---|
| Slippage | preço de execução = ref × (1 + s) na compra, ref × (1 − s) na venda |
| Comissão | `commission × valor negociado + fixed_fee` por ordem |
| Caixa | sem alavancagem (`max_leverage ≤ 1`), compras são reduzidas ao caixa disponível; reduções > 5% geram aviso |
| Caixa negativo (alavancagem) | **sempre** paga taxa livre de risco + `financing_spread` (a.a.) por período; aviso se o spread for zero |
| Short | recursos da venda ficam como **garantia**: rendem só `short_rebate` × taxa livre (padrão 0); o short paga `short_borrow_rate` (a.a.) sobre o valor de mercado; aviso se o aluguel for zero |
| Caixa positivo | rende a taxa livre de risco (`interest_on_cash`, padrão **true** desde a engine 0.4.0); se desligado e a carteira ficar em média > 10% em caixa, há aviso |
| Deslistagem | ativo com `delisted_at` (ou inativo) cujos dados acabam antes do fim: a posição vira caixa na última barra, pelo último preço ou zero (`delisting_value`), e o ativo não é mais negociado; dados que acabam sem marcação de deslistagem geram aviso |
| Ações inteiras | com `fractional_shares=false` o arredondamento é feito em ações **como negociadas no dia** (preço ajustado ÷ fator de ajuste), não na escala ajustada — senão eventos futuros mudariam quantidades passadas |
| Margem | patrimônio ≤ 0 ou abaixo de `maintenance_margin` × exposição bruta → tudo é liquidado na barra seguinte (ordens forçadas) e a estratégia para |

Taxas anuais viram taxas por período em tempo corrido: (1 + r)^(dias/365,25) − 1. Juros,
financiamento e aluguel aparecem em colunas próprias e no snapshot (`carry`), e a identidade
P&L dos trades + proventos + juros + financiamento + aluguel = variação do patrimônio é
testada (`tests/unit/test_engine_audit.py`).

`commission` e `slippage` são **obrigatórios** na API — custo zero precisa ser declarado e
gera o aviso *"results are optimistic"*. Não modelados: emolumentos por faixa, impostos
(só estimativa via `tax_model`), lote-padrão.

### Lado do slippage e dimensionamento (`rules_v11`, engine 0.17.0; B4.2c)

Uma ordem por valor-alvo executada em t+1 (motor, passo 2; paper broker, passo 3 — a mesma regra):

1. lado σ escolhido pela referência, como antes: σ = +1 (compra) se valor-alvo − quantidade × preço de execução × multiplicador > 0;
2. referência r = ask (σ = +1) / bid (σ = −1) quando cotados, senão o preço de execução (abertura ou fechamento);
3. preço executado f = r × (1 + s × σ) e quantidade Δq = valor-alvo / (f × mult) − quantidade (ações inteiras como negociadas);
4. **`sized_side_v1`: se o sinal de Δq for o oposto de σ, a ordem NÃO é enviada** (motor: `EngineResult.side_undefined`, contada em
   `data_snapshot.capacity.orders_side_undefined`; paper: `order_done`, motivo *"side not defined after slippage (rules_v11)"*).

Logo, em todo run `rules_v11`: (f − r) × Δq com sinal = r × s × |Δq| ≥ 0 — nenhuma ordem é executada do lado favorável da referência
por causa do slippage; compra nunca no bid, venda nunca no ask; o `slippage_cost` registrado é o slippage efetivo e
`GET /backtests/{id}/costs` dá `effective.orders_filled_better_than_reference = 0`. Prova: mundo calculado à mão, propriedade em 400
mundos aleatórios (falha sob `rules_v10` nos mesmos mundos), `rules_v11` = `rules_v10` bit a bit em mundos sem ordem invertida e até a
primeira (tests/unit/test_rules_v11_engine.py). Ordens LIMITADAS manuais do paper são ordens por quantidade (lado = sinal da
quantidade, inalterado); um limite pode melhorar o preço — é o limite, não o slippage. `rules_v0..v10` (reprises, replays, contas de
paper existentes) mantêm o caminho do motor de b6f9b1f, inalterado (prova diferencial; ver §10 para o defeito que eles mantêm).

### Liquidez e capacidade (`rules_v11` `adv_participation_v1`, opt-in; B4.2c P4)

- **ADV conhecido na decisão:** ADV_j(t) = média, nos últimos L pregões **do próprio ativo** até a barra de decisão t (inclusive),
  do volume financeiro fechamento × volume (do provedor; o produto é invariante ao ajuste de split) × câmbio para a moeda da carteira
  — o valor por barra do critério de universo `adv`. Numa barra de decisão sem pregão do ativo: o valor do seu último pregão antes de
  t. **Desconhecido** (nunca zero) com menos de L pregões CARREGADOS até t (o aquecimento do próprio run; `liquidity` não o
  estende), se algum pregão da janela tiver volume desconhecido (ausente, pregão close-only, trecho de backfill, pregão complementado por
  fonte secundária - outra base de volume -, histórico emendado antes do corte) ou se TODOS os pregões da janela registrarem volume
  zero: uma janela só de zeros não distingue "nada negociado" de "a fonte não registra volume" (muitas fontes gravam 0 para não
  registrado), então o ADV é desconhecido - a ordem não é limitada nem medida e é contada (`orders_unmeasured_zero_volume`); um ativo cuja
  fonte nunca registra volume nunca tem todas as ordens descartadas por um limite zero. Um zero entre pregões com volume conta (não houve
  negócio). L = `liquidity.adv_lookback` (5..252, padrão 20).
- **Sem look-ahead:** a ordem é decidida no fechamento de t só com pregões ≤ t e executa em t+1; o volume da barra de execução nunca
  é usado (não é conhecido quando a ordem é enviada), e a elegibilidade não lê barra nenhuma. Tudo o que vale para uma ordem decidida em
  t (limitada ou não, medida ou não, o limite) não muda com preços E volumes posteriores truncados ou corrompidos - inclusive um ativo
  cujo volume só passa a ser registrado depois (achado H1 da auditoria: a isenção antiga lia todo o histórico carregado). Testes:
  tests/unit/test_liquidity_capacity.py (mundos aleatórios, painel do runner + motor) e tests/integration/test_capacity_runs.py.
- **Limite (`BacktestConfig.liquidity = {"max_participation": p, "adv_lookback": L}`, só com frequência `1d`):** |Δq| × f × mult ≤
  p × ADV_j(t), ações inteiras truncadas para zero; depois da regra de lado e antes do corte por caixa; liquidações forçadas (ruína /
  margem) não são limitadas. **Sobra:** descartada e reportada — sem livro de ofertas, sem fila; o ativo só é ordenado de novo pelas
  decisões usuais do motor (mudança de alvo, desvio além de `rebalance_threshold`, rebalanceamento programado, banda, rebalanceamento
  colateral). `liquidity` NÃO altera o histórico carregado (achado M1: estender o aquecimento mudava a entrada tardia): um limite que
  nunca age dá um run idêntico bit a bit ao mesmo run sem `liquidity`; decisão sem janela coberta fica sem medida e sem limite (contada).
- **Elegíveis** (só fatos estáticos do instrumento, nunca barras): classe `equity`, `etf` ou `fund` (cadastro do ativo) e não futuro.
  **Isentos** (nunca limitados nem medidos, "não gravado" no relatório, aviso `participation_cap_exempt` quando há limite): futuros
  (volume em contratos; série contínua emenda contratos), renda fixa e ativos sintéticos (sem volume negociado), câmbio, cripto
  (unidades de volume diferem entre fontes), índices, commodities e outras classes. Ordem de ativo elegível com ADV desconhecido: não
  limitada nem medida (contada). Com `liquidity`, os fatos de elegibilidade lidos do cadastro (classe, futuro) são um quadro dos dados
  do run (`dataset_hash`, `period_data`) e uma referência do snapshot (achado M3): um rerun depois de uma edição do cadastro diz
  `dataset_identical: false`; runs sem `liquidity` não mudam.
- **Lote:** a plataforma não tem dado de lote / passo de quantidade; nenhum lote é inventado (ações inteiras como hoje).
- **Medição em todo run `rules_v11` DIÁRIO** (com ou sem limite; L = 20 sem `liquidity`; em barras 1w / 1mo / intradiárias nada é
  medido e a capacidade é "não medida", achado M2): participação de cada ordem = valor executado /
  ADV(t), registrada em `data_snapshot.capacity` (ordens medidas / não medidas / isentas / limitadas, valor pretendido e não executado,
  maior participação com ativo e datas, por ativo do pior para o melhor) e servida por `GET /backtests/{id}/capacity`. Aviso
  `capacity_exceeded` num run **sem** limite cuja maior participação passe de 10% do ADV; `participation_capped` (info) quando o limite
  agiu. Runs `rules_v0..v10`: "não gravado" — a capacidade não é reconstruída com o volume armazenado hoje (o volume lido, a janela e
  as isenções daquele run não foram gravados).
- Paper trading recusa `liquidity` (sem painel de volume por pregão); estudos de fatores / fundamentos também (não têm ordens).
  Estudos que aceitam `liquidity` na configuração base (cada célula = o run isolado da sua configuração, testado): comparação de
  estratégias, comparação de alocadores, sensibilidade, walk-forward, Monte Carlo.
- `data_snapshot.capacity.assets` tem uma entrada por ativo com pelo menos uma ordem, sem truncamento (num universo grande pode ter
  centenas de entradas, ~250 bytes cada).

### Ciclo de vida dos instrumentos e atraso de execução (`rules_v12`, engine 0.18.0; V12)

`rules_v12` = `rules_v11` + quatro componentes gravados em `data_snapshot.execution_rules` (`futures_settlement`
`last_trade_date_v1`, `maturity_redemption` `next_bar_v1`, `roll_deadline` `exchange_calendar_v1`, `execution_delay`
`decision_bar_v1`). O código de `rules_v0..v11` NÃO foi editado (`run_engine`, `BacktestRunner._redemptions`,
`BacktestRunner._build_continuous` e os caminhos do broker são os de 67f5ef5, provado por cópias congeladas e testes diferenciais);
`rules_v12` vive em funções novas escolhidas pela versão.

- **Liquidação de futuros pelo cadastro (`last_trade_date_v1`).** Um contrato futuro (não o contínuo, que rola) é liquidado pelo
  seu `last_trade_date`. Ordem (auditoria V12 M1): se o contrato tem fechamento na ÚLTIMA barra do run datada no último dia de
  negociação (diário: essa barra; intradiário: a última barra do dia), é liquidado a esse fechamento DEPOIS da execução e do ajuste
  diário dessa barra, antes da decisão (`timing: after_close`; as ordens pendentes para essa barra executam e o caixa da abertura nunca
  contém o ajuste do fechamento dela — sem look-ahead; o ajuste final é 0). Sem fechamento ali (sem barra no último dia, dia sem
  pregão, dados que acabam antes, ou — intradiário — sua última barra do dia não é a última do dia), no INÍCIO da primeira barra
  ≥ a data que segue a sua última barra, ao seu último fechamento ≤ `last_trade_date` (`timing: start_of_bar`, `stale_price`: preço
  PASSADO, ajuste final exatamente 0). Títulos (abaixo) continuam resgatados no início da barra: o valor é o DEVIDO no vencimento,
  contratual e conhecido antes da barra — não é look-ahead. `delisted_at`, `is_active` e
  `delisting_value` NÃO se aplicam a futuros (`delisting_value` é só para valores mobiliários: um contrato nunca é liquidado a 0).
  Depois da liquidação, quantidade 0: nenhum nocional nos testes de exposição, margem de manutenção ou bandas. Até `rules_v11` o contrato só era convertido quando o cadastro registrava a
  deslistagem (na sua última barra de DADOS, a preço 0 com `delisting_value = "zero"`); registrado antes de vencer, ficava com
  quantidade morta cujo nocional seguia nos testes de margem e bandas.
- **Título que vence em dia sem barra (`next_bar_v1`).** Resgate na **primeira barra com data ≥ o vencimento** (a mesma barra quando
  há uma no vencimento), no início dela, pelo valor DEVIDO no vencimento — sem acréscimo entre o vencimento e o pagamento: (1) o
  fechamento do próprio título na barra do vencimento (inalterado); (2) senão o valor contratual quando os termos o definem sem dado de
  mercado: título não sintético cotado em moeda por título (`quote_basis = pu`), não indexado (`indexer = PRE`), na moeda da carteira:
  valor de face + cupom final (o mesmo valor que o provedor do Tesouro grava na sua barra de resgate), na base de preço do run;
  (3) senão o valor não está nos dados (VNA / indexado, cotação em %, sintético, outra moeda): `redemption_missing` como antes.
- **Prazo de rolagem pelo calendário da bolsa (`exchange_calendar_v1`).** O prazo do contrato vigente = o pregão `roll_days`
  pregões antes da data de referência no CALENDÁRIO da listagem do contrato (com o overlay de fechamentos do run e a biblioteca
  fixada), nunca os pregões armazenados até agora. Rolagem por volume / open interest: a regra de cruzamento é a mesma, limitada
  por esse prazo. Uma rolagem cuja sessão cai depois da última barra armazenada do contrato vigente só "espera" na BORDA DOS DADOS
  (auditoria V12 H1): nenhum contrato da cadeia tem barra armazenada depois dessa (as barras que o run lê no seu instante de
  conhecimento); a série fica nele até seus dados (aviso `continuous_roll_pending`; nas barras seguintes do run a posição fica
  marcada no último preço, sem ajuste) e um run com mais dados rola na mesma data — todas as barras anteriores iguais
  (reprodutível). Se um contrato POSTERIOR tem barras depois, é uma lacuna nos dados do contrato vigente: recusado (DATA NOT
  AVAILABLE), nunca um corte silencioso da série. Recusado (DATA NOT AVAILABLE): listagem sem calendário suportado ou referência fora do alcance do calendário.
  Até `rules_v11`, um run terminando a menos de `roll_days` pregões do fim dos dados rolava cedo (2 contratos) ou falhava (≥ 3).
- **Atraso de execução (`decision_bar_v1`, opt-in `execution_delay` = k, 1..10).** Uma ordem decidida no fechamento de t (alvo
  w_t × patrimônio_t, informação ≤ t) é executada na barra t + k (abertura ou fechamento conforme `execution`); um ativo sem barra ali
  executa na sua próxima barra. Fila de decisões por ativo: na barra i, as decisões tomadas até i − k estão VENCIDAS e a mais recente
  decide (ordem ou "nenhuma negociação"); as vencidas mais antigas são substituídas (contadas); uma decisão posterior não recolhe uma
  ordem em trânsito antes de ela vencer. Stops/saídas: não há stop intrabarra — saídas por sinal são decisões no fechamento, atrasadas
  como qualquer ordem. Bandas, `rebalance_threshold` e rebalanceamentos agendados são testados no fechamento sobre a carteira daquele
  fechamento (ordens em trânsito não são abatidas). Liquidações forçadas (ruína / margem) NÃO são atrasadas (próxima barra) e cancelam
  a fila. O limite de participação lê o ADV da barra de DECISÃO. Decisões de ordem ainda na fila no fim dos dados não executam
  (aviso `orders_not_executed_delay`, contagem = toda decisão de ordem ainda na fila).
  Rolagens de futuros contínuos são mecânicas, não atrasadas. k = 1 / ausente = T+1: o run usa `run_engine` (o motor com atraso, com
  k = 1, é bit a bit `run_engine` em 400 mundos aleatórios). `execution_delay` fica fora da configuração gravada e dos hashes enquanto
  ausente (1 = ausente, mesmo `config_hash`); recusado sob regras ≤ v11, no paper (`paper_execution_delay`) e em estudos de fatores /
  fundamentos. `data_snapshot.execution_delay` = {bars, rule, orders_superseded, orders_not_executed}. Estudo `delay_sensitivity`
  (docs/ROBUSTNESS.md).

## 3. Preços, proventos e splits

### Preço bruto × ajustado

- `close` = fechamento como entregue pelo provider. **No Yahoo ele já é ajustado por splits**
  (retroativamente), mas não por proventos.
- `adj_close` = fechamento ajustado do provider — **guardado apenas para referência e validação**.

### Base de preço do backtest (`price_adjustment`)

- **`total_return` (padrão)**: O/H/L/C multiplicados pelo fator de retorno total calculado
  por nós:

  ```
  fator_t = Π_{e > t} C_e / (C_e + D_e)
  ```

  onde *e* são as datas-ex, `D_e` o provento por ação e `C_e` o fechamento na data-ex. O
  retorno ajustado na data-ex é exatamente `(C_e + D_e) / C_{e−1} − 1`: o retorno de quem
  manteve a ação e recebeu o provento (reinvestido no fechamento da data-ex).
- **`split_only`**: preços do provider sem ajuste de proventos — **dividendos ignorados**
  (aviso sempre exibido).
- **`cash_income`** (engine ≥ 0.3.0): preços do provider sem ajuste; proventos e cupons são
  **pagos em caixa** na data-ex a quem detinha a posição no fechamento anterior (não reinvestidos).
  Retorno de preço e renda ficam separados. Os bid/ask executáveis são escalados pelo mesmo fator
  no modo `total_return`.

Para cada ativo, o snapshot registra a decomposição **preço / renda / total** do período (moeda local).

Por que não usar o `Adj Close` do provider? Ele é **reescrito retroativamente** a cada novo
provento; com cache incremental, linhas baixadas em datas diferentes ficariam em bases
diferentes. Além disso, Yahoo/CRSP usam a aproximação `1 − D_e / C_{e−1}`, que dá
`C_e / (C_{e−1} − D_e)`. A diferença é de segunda ordem, mas cresce com proventos grandes:
para PETR4 2020–2024 (18 eventos) o retorno total foi **+263,6%** pela fórmula exata contra
**+268,6%** pela do Yahoo (preço puro: **+17,9%**). O relatório de qualidade mostra o desvio
máximo entre as duas séries.

### Splits

Dados do Yahoo já vêm ajustados. Se um download incremental trouxer um split, o histórico
armazenado daquele ativo é **descartado e baixado de novo por completo**, pois as linhas
antigas estão em outra base. CSVs com preços brutos podem ser ajustados na importação
(`prices_split_adjusted=false` + coluna `Splits`).

### Quantidades em base ajustada

Na base `total_return`, preços antigos são menores que os negociados na época; internamente a
posição é mantida na base ajustada (o reinvestimento dos proventos aparece como fração de ação).
Com `fractional_shares=false`, porém, **cada ordem é arredondada em ações inteiras como
negociadas no dia** (engine ≥ 0.4.0): o runner informa o fator preço ajustado ÷ preço negociado,
o arredondamento é feito nessa escala e convertido de volta. Assim o lote é real e nenhum
evento futuro altera quantidades passadas (teste `test_integer_shares_are_causal`).

### Ledger de eventos corporativos e avisos de run (B3.6.1–B3.6.3, 2026-10-17)

Até `rules_v6` o motor **lê só as colunas `dividends`/`split_ratio` das barras** (B3.6.1–B3.6.3: nenhuma mudança
numérica; o que `rules_v7` acrescenta está na subseção seguinte). O ledger `corporate_actions` (append-only, por listing, ver
DATA_MODEL e `data/corporate_actions.py`) é lido por cada run **somente para avisos**:

| Código | Nível | Quando |
|---|---|---|
| `unsupported_corporate_action` | warning, "STRONG WARNING" | evento corrente, não cancelado, com ex-date no período e **não aplicado** aos preços (cisão do lado da empresa-mãe, fusão do lado da adquirida, stock dividend da Alpaca, direitos fora da China, valor de B-share em moeda não verificada, moeda ≠ listing...). Decisão de 2026-10-17: aviso, não bloqueio (quedas grandes já são pegas por `series_discontinuity`/gates) |
| `corporate_action_reconciliation` | warning | I2: as barras do run divergem do ledger do **provider das barras** em cada intervalo (fonte de backfill antes da fronteira, primária depois): valor/fator diferente, evento no ledger e não nas barras (ex.: dividendo perdido pela janela antiga de *process date* da Alpaca) ou evento nas barras sem registro. Nada é corrigido |
| `corporate_action_on_complemented_session` | warning | I3: sessão preenchida por fonte secundária (sem proventos/splits) é ex-date de um evento do ledger — o evento **não** está nas barras |
| `possible_duplicate_corporate_action` | warning | as barras somam um evento que a fonte reportou mais de uma vez e que **não foi revisado**: mesmas datas e termos (`possible_duplicate`) ou mesmo ex/registro/valor com outra data de pagamento (`same_terms_other_payment`). Pede REVISÃO HUMANA — NÃO VERIFICADO, nada corrigido. Os 21 pares revisados em 2026-10-18 (`data/corporate_action_reviews.py`: TDG, QQQ, XEL, APA, BG, FRT, GE, HACK, LIN, MRVL, STX, TPL = duplicatas; F 2025-02-18 = legítimo) não disparam mais este aviso |
| `duplicate_corporate_action_in_bars` | warning | as barras somam uma cópia **revisada como duplicata** (`reviewed_duplicate`): o dividendo está contado duas vezes nessas barras, gravadas antes da correção (base Alpaca `actions=v2` aplica uma vez). Só aparece em barras antigas (ex.: snapshot anterior a 2026-10-18); nada é corrigido no run |
| `br_unadjusted_event_in_window` | warning, "STRONG WARNING" | B3.6.6 fase 0: o run usa barras COTAHIST CRUAS e o ESPECI do COTAHIST marca ex-eventos no período (data e tipo; EB = bonificação OU desdobramento): o retorno inclui as quedas de ex não ajustadas e nenhum provento é recebido (ex. BBAS3 2024-04-16 2:1, −50% na série crua). Só aviso — **decisão D4 do usuário (2026-10-18): sem bloqueio grave** para runs brasileiros com evento não ajustado; nenhuma barra é ajustada. Uma listing precificada por outra primária (ex. BBAS3, Yahoo `.SA`) pode ser rodada sobre as barras CRUAS do COTAHIST pelo alias `<SYM>.B3` (`BBAS3.B3`, mecanismo de alias existente; a primária não muda): aí o aviso dispara. Os marcadores listados são um LIMITE INFERIOR dos eventos: um segundo evento do mesmo tipo dentro de uma janela de marcador já aberta (JCP mensal) não aparece (gate B3.6.6 §11.2). **Fase 1 (2026-10-22):** quando a listing tem linhas em `corporate_action_reconciliation`, o texto da fase 0 é mantido byte a byte e ganha uma cláusula com o valor por ação DETIDA NA EX-DATE (Yahoo `.SA`, fatores posteriores desfeitos), o tipo e a classe de cada evento Yahoo do período — inclusive os de janela de marcador já aberta, que a lista de marcadores não mostra — e os marcadores sem evento Yahoo. Valores CITADOS, nunca aplicados; snapshots formato <= 8 reproduzem sem a cláusula; formato 9 grava `corporate_action_reconciliation:<listing>` |
| `br_event_unconfirmed` | warning | B3.6.6 fase 1: o run usa barras Yahoo `.SA` de uma listing BVMF e há eventos Yahoo no período NÃO confirmados pelo marcador ESPECI da barra da ex-date (`unconfirmed`: barra sem marcador compatível; `not_covered`: sem arquivo COTAHIST/sem barra — sem evidência; `date_only`: código fora da tabela, ex. `EX`; `date_shift`: marcador numa sessão vizinha) ou disputados (`value_disputed`, `split_without_price_evidence`, `derived_with_disputed_factor`). Lista data, valor por ação na ex e classe. Só aviso; nada corrigido |
| `br_marker_without_yahoo_event` | warning | B3.6.6 fase 1: o COTAHIST marca um ex-evento no período (onset do ledger, dentro da cobertura das barras Yahoo) que nenhum evento Yahoo do mesmo tipo explica: se real, a barra Yahoo cai sem provento/split (ex. BBAS3 2023-11-22 EDJ). Só aviso |
| `event_currency_converted` | info | a barra traz dividendo numa ex-date de evento declarado em moeda ≠ listing: o valor é o do provider/ingestão, conversão NÃO VERIFICADA; o motor converte como o fechamento (fixing do fechamento da ex-date, decisão #2). Sem fixing → DATA NOT AVAILABLE como hoje |

**Correção das barras Alpaca (decisão do usuário, 2026-10-18).** A base de dados da Alpaca passou a `alpaca feed=iex actions=v2`: as barras aplicam a mesma janela de *process date* do ledger e cada dividendo reportado em duplicata e **revisado com evidência** (`data/corporate_action_reviews.py`) uma vez só. Isso muda os números de runs NOVOS apenas nas listings corrigidas (APA, BG, FRT, GE, HACK, LIN, MRVL, QQQ, STX, TDG, TPL, XEL e HRL; efeitos no plano B3.6 §6.7). É correção de DADO, não regra de execução: sem `rules_v7` nem `ENGINE_VERSION` novo (mesmo padrão das correções anteriores de provider); replays de snapshot continuam bit a bit, reruns ao vivo comparam `dataset_hash` e acusam a diferença. Casos sem evidência conclusiva (XLF 2016-03-18) ficam como estão, com aviso. **D4 (2026-10-18):** um run brasileiro com evento não ajustado NÃO é bloqueado; só o aviso STRONG.

Regras: eventos de outra listing da mesma security não entram (sem propagação, decisão #3); um evento cancelado
nunca é esperado nas barras; o I2 usa os splits que as PRÓPRIAS barras armazenadas têm depois do fim do run (registros `embedded_bars`; nunca um split anunciado e ainda não aplicado, ex. SOXX 3:1 de 2026-11-05) (os dividendos
armazenados já estão divididos por eles). Reprodutibilidade: o run grava `corporate_actions:<listing>` no snapshot
(formato 7) só quando o ledger tem linhas; replays de formatos ≤ 6 não leem ledger (sem esses avisos, idênticos ao
original); um replay de formato 7 usa o ledger gravado, mesmo após correção posterior no live. O `dataset_hash` do
backtest (hash das barras) não muda. Invariância testada: mesmo resultado com ledger vazio, com evento não
suportado e após o cancelamento (`tests/integration/test_corporate_actions_ledger.py`).

### Eventos corporativos na contabilidade e PIT de conhecimento (`rules_v7`, engine 0.14.0; B3.6.5, 2026-10-21)

**Só runs NOVOS** (`rules_v7` = `rules_v6` + `corporate_actions: ledger_v1` + `event_knowledge: knowledge_v2` +
`event_knowledge_revision: 3` - a revisão exata da regra, `detail.rule_revision`; uma revisão futura exige NOVA versão de
regras, nunca muda runs v7). Reruns,
replays e contas paper mantêm as regras gravadas em `data_snapshot.execution_rules` (provado no live, plano B3.6 §6.10).
Código: `backtest/corporate_events.py` (funções puras), `backtest/engine.py` (passos 1a/1b'/1d), `runner._ledger_accounting`,
`paper/broker.py` (mesmas regras, incremental). As barras continuam sendo a entrada numérica; o ledger só entra com o que as
barras não dizem, nunca com o que elas já carregam (**I1**). Só barras diárias (outra frequência: regra antiga, aviso
`corporate_events_daily_only`).

| Item | Regra v7 | Sem dado |
|---|---|---|
| (a) Dividendo em dinheiro (`cash_income`) | **competência na ex** (P&L e equity), **caixa na data de pagamento** do ledger do provider das barras (proporcional aos registros da mesma ex). Recebível dentro da equity, não rende juros, não compra ações; short deve o dividendo na ex (payable) e paga no pagamento. Recebível fixado na moeda da carteira pelo fixing do fechamento da ex (variação cambial entre ex e pagamento NÃO modelada) | sem `payment_date` (Yahoo, Tencent/Sina, CSV, registro Alpaca sem data): caixa na ex como antes + aviso `dividend_payment_date_missing` |
| Pagamento depois do fim do run | fica **recebível pendente**: incluído na equity final (competência), listado em `data_snapshot.income.pending_receivables` (símbolo, ex, valor, data de pagamento) e `receivable_at_end`; aviso `dividend_receivable_pending` (info). Série `income_receivable` no timeseries do motor e **persistida** em `backtest_timeseries.income_receivable` (coluna aditiva, migração `d7c1a5e3b904`; NULL para runs <= v6): equity = cash + Σ valor de mercado + recebível. Data de pagamento ANTES da ex (paga na ex) ou mais de 120 dias depois (`PAYMENT_DELAY_LIMIT_DAYS`, usada): aviso `dividend_payment_date_anomaly` | — |
| (b) Moeda do evento ≠ listing | dividendo do ledger do provider das barras em outra moeda e **ausente das barras** (Alpaca descarta não-USD): convertido pelo fixing conhecido no fechamento da ex (regra de disponibilidade do run) e somado às barras de CONTABILIDADE (`runner.accounting_bars`: proventos do ajuste/caixa, agenda de pagamento pela data do próprio registro, critérios de dividendos sob a guarda PIT e as barras do paper - paridade); o frame armazenado e o `dataset_hash` não mudam; aviso `event_currency_converted`. **Só soma quando a barra NÃO tem dividendo e o provider não tem registro na moeda da listing naquela data** (auditoria M2: um registro estrangeiro ao lado de um local pode ser a MESMA distribuição declarada duas vezes); senão `event_currency_ambiguous` e nada é somado | sem fixing: **DATA NOT AVAILABLE** (erro) |
| (c) Stock dividend / bonificação | aumento de **quantidade** na ex só para providers cujos preços NÃO carregam o evento (`QUANTITY_EVENT_PROVIDERS = {alpaca}`), com fator do ledger (`ratio_new/ratio_old`), sem split na barra da ex e queda de preço coerente com o fator (`PRICE_EVIDENCE_TOL`); a guarda `check_not_in_bars` recusa qualquer outra aplicação (teste de mutação). Yahoo (bonificação = split nas barras), Tencent/Sina (ajuste na ingestão), CSV e COTAHIST: **nunca**. Preços não são ajustados (sinais veem a queda); avisos `stock_dividend_applied` / `stock_dividend_not_applied` | fator ausente no ledger (ex. RJF 2023-04-13, só `rate` no payload, sem queda de preço): não aplicado, aviso |
| (d) Fração de split/grupamento/bonificação (ações inteiras) | só a fração **criada pelo próprio evento** é paga em dinheiro (**cash in lieu**): ações INTEIRAS antes do evento (`qty x share_scale` da barra anterior, truncado) x razão do evento, menos a parte inteira; pagamento na abertura da barra da ex (fechamento sem abertura), ao preço negociado, sem custos, antes das ordens. Uma fração que a posição já tinha **não é vendida**: em `total_return` o reinvestimento de dividendos é fracionário (convenção do projeto: idealização do retorno total; o arredondamento em ações inteiras vale só para as ordens) - auditoria M1 (antes, WMT 3:1 vendia 0,965 ação reinvestida e BBAS3 2:1 0,65). **Convenção**: aproximação estilo EUA (dinheiro pela cotação da ex); a China distribui os restos sem caixa e o Brasil leiloa as frações e paga depois - nos dois o valor é pequeno e o tempo não é modelado | `fractional_shares = true`: nada |
| (e) Fusão em dinheiro | listing **deslistada** cujo ledger tem fusão `cash`/`stock_and_cash` **implementada** (status `implemented`; `announced` nunca) do lado da adquirida com efeito em [última barra, +10 dias]: baixa pelo `cash_amount` por ação (sobrepõe `delisting_value`), aviso `merger_cash_redemption`; com `payment_date` (payable) o valor é **recebível** até essa data (mesmo mecanismo dos dividendos; sem payable: caixa na barra, dito no aviso); termo em outra moeda que a listing: convertido pelo fixing do fechamento da última barra (aviso `event_currency_converted`; sem fixing = DATA NOT AVAILABLE). `stock_and_cash`: caixa + razão x fechamento da adquirente **quando ela é ativo do run**, senão último preço + `merger_consideration_not_modelled`. Registro com data anterior à última barra = outro título que usou o ticker (COR 2021 = CoreSite) → ignorado. Cisão: segue não suportada (`unsupported_corporate_action`) | — |

Invariantes (testados: `tests/unit/test_corporate_events_v7.py`, propriedade com hypothesis): identidade de NAV por barra
`ΔNAV = Σ P&L + juros + financiamento + aluguel − custos` (equity = caixa + posições + recebíveis); cada dividendo uma vez
(competência = liquidado + imediato + pendente); paper = backtest (`tests/integration/test_rules_v7_runs.py`).

**PIT de conhecimento (decisões).** Consumidores de evento nas decisões: critério/fator `dividend_yield` do universo (e o
fator `carry`, que é ele) e `dividend_yield` da valuation (`FundamentalsView`). Os demais (sinais de preço, alocadores,
risco) só veem preços ajustados (razões invariantes ao ajuste retroativo, guardas existentes). Sob v7 cada dividendo
conta a partir da **mais tardia** entre a barra da ex e a primeira barra em/depois do `usable_from` da linha de
conhecimento (`event_knowledge`, mesma regra de `visible`; linhas de outro rótulo que não `knowledge_v2` ou de outra
revisão que não a 3 caem na ex). Bases aceitas por padrão: `cvm_ipe_decision_filing` e `provider_announcement`; a faixa de texto `cvm_ipe_text_match`
(antes de 2022-10-07) é **opt-in** (`BacktestConfig.event_knowledge_bases`, fora do hash quando ausente; aviso
`event_knowledge_text_tier`); base recusada cai em `ex_bar_open` (nunca antecipa). Como `usable_from` nunca é depois da
sessão ex, a guarda não muda número com os dados atuais (provado: universo por dividend yield v6 = v7); evento só
utilizável depois da ex → aviso `event_knowledge_after_ex`. O frame lido é gravado no snapshot
(`corporate_action_knowledge:<listing>`, **formato 8**, só quando o run o leu e não está vazio; replays de formato ≤ 7 não
leem; `MarketDataService.event_knowledge(asset, as_of)` -> `knowledge_frame(..., as_of=)`: o run fixa o instante da primeira
leitura e o grava em `data_snapshot.event_knowledge.as_of` e na meta dos itens; o **rerun** (`/backtests/{id}/rerun`)
passa esse instante (`BacktestRunner(knowledge_as_of=)`), a **reprodução live** de experimento o recebe do snapshot do
original (`preset_knowledge_as_of`) e o **replay** serve o frame gravado). Registro do run:
`data_snapshot.event_knowledge` (versão da regra, bases aceitas, por listing: linhas lidas, bases usadas, texto
aceito/recusado, eventos adiados) e `data_snapshot.corporate_events`.

### Valores de eventos do Brasil nas barras cruas do COTAHIST (`rules_v8`, engine 0.15.0; B3.6.6, decisão do usuário 2026-10-24)

**Só runs NOVOS** (`rules_v8` = `rules_v7` + `br_event_values: br_values_v3` + `br_reconciliation_rule: br_reconcile_v4` +
`br_disputes_table: br_event_disputes_v1` + `br_jcp_withholding: 0.15` + `secondary_complement: no_alias_v1`; a política
`br_values_v1` foi corrigida no lugar após a auditoria independente de 2026-10-28 (`br_values_v2`) e após a re-verificação
de 2026-10-29 (`br_values_v3`) - nenhum run v8 gravado com v1 / v2 -; o registro de `data_snapshot.execution_rules` grava
também `br_disputes_sha256` e `br_policy_sha256` - as tabelas de disputas e de política fixadas por SHA-256; um rerun com
tabela editada é recusado e o run recusa aplicar valores se o código tiver outra tabela). Reruns, replays e contas paper
mantêm as regras gravadas. Código: `backtest/br_events.py` (funções puras), `runner._br_values` / `_br_warnings`,
`services/paper._traded_bars` (mesmas barras). Nada novo na interface: só avisos de run.

**Quais barras.** Só uma listing cujas barras do run SÃO as cruas do COTAHIST (`price_basis = raw_unadjusted` e barras do
provider `b3_cotahist`: um primário COTAHIST como ITUB4, ou o alias `<SYM>.B3` de uma listing precificada pelo Yahoo).
Barras Yahoo `.SA` (que já carregam dividendos e splits do Yahoo) **nunca** recebem esses eventos (I1; `check_raw` recusa
barras com dividendo / split próprios - teste de mutação). Só barras diárias (outra frequência: preço cru, aviso
`br_event_values_daily_only`). Barras com backfill histórico de outra fonte: não aplicado (aviso).

**Quais linhas.** As linhas da reconciliação (`corporate_action_reconciliation`) da regra **fixada** `br_reconcile_v4` (linhas
de outra regra nunca são lidas: aviso `br_event_not_applied`), **correntes no instante do run** - o instante de conhecimento
do run (`br_events.rows_as_of`: versões vistas até ele e não fechadas até ele), gravado como `knowledge:as_of`, em
`data_snapshot.event_knowledge.as_of` e em `data_snapshot.br_event_values.listings.*.as_of`; o rerun e a reprodução live
passam esse instante, o replay usa o gravado e o frame de reconciliação gravado no snapshot (formato 9, já existente). Só
eventos do provider (`yahoo`: fonte primária `.SA` ou papel `events`), com os fatores posteriores desfeitos
(`derived_cash_amount` = por ação detida NA ex).

| Linha | Regra v8 |
|---|---|
| dinheiro `confirmed` (onset ou janela aberta) | aplicado na barra da ex |
| dinheiro `date_shift` | aplicado na barra do **marcador COTAHIST** (`marker_date`: o preço cru cai ali - a data que a B3 publicou para o evento; a data do Yahoo fica no registro) |
| dinheiro `date_only` (código fora da tabela, `EX`) cujo marcador **abre na barra da ex do Yahoo** (`onset_unknown_code`) | aplicado na barra da ex, aviso `br_event_not_confirmed` (decisão do usuário 2026-10-28: os DIVIDENDOS de ações - EX semestrais do BBAS3); tipo desconhecido -> JCP líquido assumido. **Só o código `EX` de listing que não é cota de fundo**: `ERS` / `EA` / `ERA` e qualquer código de FUND / ETF (BDIF11, BDIV11: amortização / redução de capital) **não** aplicados; marcador que não abre na própria barra: **não** aplicado |
| dinheiro `not_covered` / `no_bar_on_ex` (a ex do Yahoo não tem barra) | aplicado **só** se a primeira barra depois da ex (até 31 dias) abre um marcador de PROVENTO no ledger COTAHIST (vira um date shift: aplicado nessa barra, tipo pelo marcador), aviso `br_event_not_confirmed`; sem marcador: **não** aplicado. Outras evidências `not_covered`: não aplicado |
| dinheiro `unconfirmed` (a barra da ex EXISTE e não tem marcador compatível) | **não** aplicado |
| split / bonificação / grupamento | aplicado **só** (a) com marcador de código `B` (split / bonificação) ou `G` (grupamento) - nunca `EX` / desconhecido - na barra de aplicação: a da ex (`confirmed`) ou a do marcador (`date_shift`, ex. VLID3 2011) - E preço cru nessa barra que não contradiz o fator (variação overnight ou fechamento-fechamento dentro da tolerância da reconciliação, ou fator pequeno demais para ver); ou (b) disputa revisada `dispute_resolved_by_price` (PETR4 2005-09-01 x4). Todo o resto (`date_only`, `unconfirmed`, `EX`, ex. CGRA3 / CGRA4 2025-12-23; preço contraditório): **não** aplicado |
| linha com flag de disputa | **não** aplicada: `value_disputed` (sem resolução), `dispute_value_changed`, `split_without_price_evidence`, `factor_price_mismatch`, `derived_with_disputed_factor`, `predates_instrument` (evento de um código antecessor - troca de ticker, ex. ITAU4 -> ITUB4) |
| registro do ledger | precisa estar corrente no instante, não cancelado, sem `quality_flags` e sem `unsupported_reason`; evento antes da primeira barra do run ou sem barra anterior: não aplicado |

**Um evento por marcador (auditoria F1, 2026-10-29).** Cada marcador COTAHIST (listing, barra, família caixa / split)
respalda no máximo UM evento aplicado: prioridade `confirmed` > `date_shift` > `date_only` > `not_covered`; vários da
melhor classe na mesma barra -> um só quando o valor é o mesmo (duplicata), nenhum quando divergem; os demais entram em
`br_event_not_applied` (`marker_already_used` / `conflicting_values`). Antes, um marcador da barra seguinte podia
"confirmar" um `not_covered` e o evento já confirmado daquela barra (KLBN3 2010-04-27: 0,0594 duas vezes; SOND5 2022-05-06;
BRSR5 2021-01-04 e 2025-12-29; SOND6 2013-01-03; BSLI4 2018-09-13). Outra rota de dupla aplicação: o mesmo evento em duas
classes não existe (uma linha corrente por identidade de evento na reconciliação); dois eventos com chaves diferentes na
mesma barra caem nesta regra.

**O que nunca fica calado (auditoria H1).** Todo marcador COTAHIST do período que nenhum valor aplicado explica (um
componente `C` de `EDC` - cisão -, um `EX` sem valor, subscrição `ES`...) mantém o aviso FORTE
`br_unadjusted_event_in_window`; marcadores sem valor (`marker_without_yahoo`) e eventos Yahoo do ledger sem linha de
reconciliação entram em `br_event_not_applied`.

**Imposto (o dinheiro que o detentor recebe).** `jcp` (EJ) -> **líquido** de IRRF 15% (x 0,85); `dividend` (ED, isento) ->
bruto; tipo indeterminado que pode ser JCP (`dividend_or_jcp` EDJ, `rendimento_or_jcp`, `cash_mixed`, `cash_unknown`) ->
tratado como JCP líquido (conservador), aviso `br_dividend_or_jcp_assumed_jcp`; `rendimento` / `dividend_or_rendimento`
(ER: rendimentos de FII e de ações) -> **bruto**: o projeto não tem regra de retenção para eles (`backtest/tax.py` só estima
impostos por alíquotas configuradas) - NÃO VERIFICADO por tipo de detentor; cota de fundo (tipo `FUND` / `ETF`: FII,
FIAGRO, ETF) nunca paga JCP -> toda distribuição bruta. **O líquido vale só para a CONTABILIDADE** (caixa / retorno total
do motor): as DECISÕES (sinais de preço - a série de retorno total que a estratégia vê -, `dividend_yield` / carry,
valuation) usam os valores BRUTOS, para todas as listings, consistente com as barras Yahoo `.SA` (auditoria M4). O resto do
run continua antes de impostos (o
equity não desconta IR sobre ganhos; a estimativa de `tax_model` segue à parte). Listings Yahoo `.SA` continuam com o JCP
**bruto** do Yahoo (sem mudança).

**Como (I1, sem dupla aplicação).** As barras cruas viram barras canônicas na base do provider exatamente como o caminho de
ingestão Tencent + Sina (`adjustments.apply_ex_right_events`): o dinheiro líquido na barra do evento (por ação NOVA quando a
mesma barra tem um split cuja ex NÃO é anterior à do provento - convenção `same_day_split`; um provento deslocado para a barra
de um split com ex anterior já está por ação nova e não é dividido de novo: FRAS3 2014-04-15), o fator como
`split_ratio` na barra da ex e `split_adjust` (preços anteriores divididos pelos fatores posteriores, volume multiplicado,
dividendos re-expressos). Daí em diante o motor as trata como barras Yahoo: o preço negociado (ordens, ações inteiras) é o
fechamento / abertura CRU (`share_scale` desfaz o ajuste), a quantidade real segue o fator na ex, a fração criada pelo
evento é paga em dinheiro (cash in lieu, item (d) da v7), o dividendo entra no retorno total ou em caixa (`cash_income`:
recebível até o `payment_date` do registro do ledger quando houver; o Yahoo não publica data de pagamento -> caixa na ex com
o aviso existente `dividend_payment_date_missing`). As barras ARMAZENADAS, o `dataset_hash` (frames crus), os checks de
qualidade e os erros graves continuam sobre as barras cruas; o snapshot grava barras cruas + frame de reconciliação +
instante, e o replay re-deriva as barras canônicas bit a bit.

**Decisões (PIT).** Cada valor só entra nas decisões a partir da mais tardia entre a barra onde foi aplicado e o
`usable_from` da linha de conhecimento DO PRÓPRIO evento (`event_knowledge`, provider `yahoo`, mesmo `event_key`,
`knowledge_v2` revisão 3, re-datada na barra de aplicação: `br_events.knowledge_for_bars` + `corporate_events.
visible_dividends`); evento sem linha conta a partir da sua barra (`ex_bar_open`). Splits entram nas decisões só como
reescala constante do passado (razões invariantes); o dividendo entra no fator de retorno total na barra e depois. A camada
de conhecimento recebeu as linhas dos eventos novos (3 609 marcadores COTAHIST 2005-2013 + 13 266 eventos Yahoo
events-only) pelo recálculo incremental `python -m lmf_quant.data.event_knowledge knowledge` (sem rede, 2026-10-24:
16 875 inseridas, 1 023 revisadas - eventos antigos cujo `prior_ex` mudou com os marcadores novos; runs v7 fixam o instante
e não mudam).

**Valuation.** `splits_known` (preço por ação negociada) só é verdadeiro quando nenhum evento tipo split da listing ficou
sem aplicação na janela das barras (linha não aplicada ou marcador B / G sem valor aplicado); senão DATA NOT AVAILABLE como
antes (auditoria M4b).

**Instante.** O instante dos eventos é gravado para TODA listing COTAHIST crua de um run v8, mesmo sem valor aplicado (o
rerun lê o mesmo estado; auditoria M2); `first_seen_at` das linhas de reconciliação é o relógio (`clock_timestamp`), não o
início da transação.

**Barras de alias nunca complementam (`secondary_complement: no_alias_v1`).** Um run do alias `<SYM>.B3` grava as barras
COTAHIST da fonte secundária; até a v7 elas passavam a preencher sessões que faltavam na série primária Yahoo de runs
seguintes (PETR4: 1 681 -> 1 682 barras; BOVA11 / IVVB11 em 4 runs gravados). Sob `rules_v8` uma fonte registrada com alias
nunca complementa a primária (`MarketDataService.get_bars(..., alias_complement=False)`, argumento explícito como os
calendários); runs gravados (v7 e anteriores) mantêm o comportamento antigo e não mudam.

**Tier de dados.** Os valores do Yahoo aplicados às barras cruas entram em todos os números: o registro do ativo no snapshot
ganha `event_values: {"provider": "yahoo", ...}` e o tier conta o Yahoo (EXPLORATORY), como os eventos Sina das barras
Tencent.

**Avisos (texto, sem interface nova):** `br_event_values_applied` (info: quantos proventos - quantos JCP líquidos - e quais
splits entraram), `br_event_not_confirmed`, `br_dividend_or_jcp_assumed_jcp`, `br_event_not_applied` (o que ficou de fora e
por quê; o preço cru continua sem compensação nessas datas). `br_unadjusted_event_in_window` ("nada foi ajustado") e
`raw_prices` deixam de aparecer quando os valores são aplicados.

Testes: `tests/unit/test_br_events_v8.py` e `tests/integration/test_rules_v8_runs.py` (também as regressões da
auditoria: H1 marcador sem valor, M1 marcador B/G e VLID3 na barra do marcador, CGRA3 EX não aplicado, M2 instante sem valor,
M3 not_covered com / sem marcador, M4 bruto nas decisões e `splits_known`, FRAS3, FUND bruto, alias sem complemento): classes e disputas, JCP
líquido, EDJ assumido JCP, splits por veredito, ledger com flags, antes da primeira barra, barras canônicas e retorno total,
mesmo dia, dupla aplicação recusada + mutação, PIT `usable_from`, agenda / recebível, tabelas fixadas; alias `.B3` e
primário COTAHIST; Yahoo `.SA` v7 = v8 bit a bit; ações inteiras ao preço cru; regra de outro rótulo ignorada; instante
fixado (rerun); replay de snapshot exato e reprodução live idêntica; paper = backtest; derivação = TR Yahoo com JCP líquido.

## 4. Sinais e posições

- `generate_signals` → valores em [−1, +1] por ativo (+1 comprado, 0 zerado, −1 vendido,
  intermediários = convicção parcial), usando **apenas dados até o fechamento de cada barra**.
- `generate_positions` → pesos-alvo (padrão: sinal ÷ nº de ativos).
- Pesos com soma absoluta acima de `max_leverage` são reescalados (aviso).
- Indicadores são calculados na base de preço escolhida (quedas de data-ex não geram sinais falsos).
- **Aquecimento**: cada estratégia declara `warmup_bars`; dados anteriores ao início são
  carregados para calcular indicadores. Os trades começam na data inicial.

### Garantias contra look-ahead

1. O deslocamento T → T+1 é feito **só na engine**; estratégias não controlam execução.
2. **Teste de invariância por truncamento** aplicado automaticamente a toda estratégia
   registrada: o sinal em *t* calculado com `dados[:t]` deve ser igual ao sinal em *t*
   calculado com a série completa. Um meta-teste confirma que uma estratégia que olha o dia
   seguinte é reprovada.
3. **Fundamentos (Fase C):** estratégias com `uses_fundamentals` recebem `MarketData.fundamentals`. O
   valor da barra t é pedido com `as_of` = data de t e usa só fatos com `availability_date <= as_of` e o
   fechamento de t. Um `as_of` depois da última barra entregue é recusado, inclusive nas dobras do
   walk-forward. Detalhes e testes em "4g" e em ARCHITECTURE.md ("look-ahead transversal").

### Rebalanceamento periódico em estratégias

Estratégias com parâmetro `rebalance` (D/W/M/Q) avaliam o sinal na **primeira barra de cada
período** e o mantêm até o próximo. A primeira barra é identificável no momento em que ocorre;
usar a *última* barra do mês exigiria saber que o dia seguinte já está no mês seguinte — um
vazamento sutil de informação futura (e o teste de truncamento o reprovaria).

## 4b. Alocação de portfólio

Com `portfolio.method` diferente de `strategy`, o peso-alvo de cada ativo é

```
peso_alvo(t, i) = orçamento(t, i) × sinal(t, i)
```

A estratégia decide **se/em que direção** estar no ativo; o alocador decide **quanto**. O
orçamento soma no máximo 100% (o resto fica em caixa), é calculado na **primeira barra de cada
período** de `rebalance` com dados até essa barra (inclusive) e mantido até o próximo. Nas datas
de rebalanceamento a engine traz **todas** as posições de volta ao alvo, mesmo que o orçamento
não tenha mudado (engine ≥ 0.2.1). Antes de haver `lookback` retornos, métodos que estimam risco
ficam em caixa.

| Método | Orçamento |
|---|---|
| `equal_weight` | 1/N |
| `fixed_weight` | pesos informados (≥ 0, soma ≤ 1; o restante é caixa) |
| `inverse_vol` | ∝ 1/σᵢ (desvio amostral dos retornos da janela) |
| `risk_parity` | contribuições de risco iguais: wᵢ(Σw)ᵢ idênticos; resolvido por descida coordenada cíclica (Griveau-Billion, Richard & Roncalli, 2013) em NumPy |
| `momentum` | ∝ max(retorno da janela, 0); todos ≤ 0 → caixa |
| `vol_target` | inverse vol escalado para que a vol ex-ante da carteira = `target_vol`, limitado a 100% investido |

| `min_variance` | otimizador: min w'Σw sujeito às restrições |
| `max_sharpe` | otimizador: max (μ − r_f)'w / √(w'Σw) sujeito às restrições |
| `max_diversification` | otimizador: max σ'w / √(w'Σw) (Choueifaty & Coignard, 2008) sujeito às restrições |
| `hrp` | Hierarchical Risk Parity (López de Prado, 2016); sem restrições |

Notas de estimação: retornos simples na base de preço do backtest; `inverse_vol`, `risk_parity`
e `vol_target` usam covariância amostral; ativos de calendários diferentes são alinhados por
*forward-fill* (um feriado local aparece como retorno 0, subestimando levemente a vol desse ativo).

### Frequências semestral / anual e bandas de tolerância (B4.2b P5, opt-in)

Código: `portfolio/allocators.py` (`rebalance_bars`, `DriftBand`), `portfolio/bands.py` (a regra), `backtest/engine.py` e
`paper/broker.py` (os dois chamam a MESMA função `bands.breach`). Uma configuração sem os valores novos tem o mesmo `config_hash`
(pins literais em `tests/unit/test_hash_pins.py`) e o mesmo resultado: `drift_band` ausente fica fora de todo dump do
`PortfolioConfig` (como `UNSET_FIELDS_OUT_OF_HASH` no nível de cima) e o ramo da banda no motor e no broker nunca é executado.
Nenhuma versão de regras / engine nova: o significado de toda configuração existente não muda.

* **Calendário** `rebalance` do alocador: além de D/W/M/Q, `S` (semestres civis jan–jun / jul–dez) e `A` (ano civil). Regra única
  para todos: a barra abre período quando o período da sua data no relógio do próprio índice (o `tz_localize(None)` de
  `rebalance_mask`; auditoria L2) difere do da barra anterior do índice do run — os limites de S / A são sempre subconjunto dos de Q (união das barras
  de todas as listagens: em calendários mistos o período abre na primeira barra da união dentro dele) e na primeira barra. D/W/M/Q
  continuam sendo `strategies.helpers.rebalance_mask` (bit a bit). Decisão no fechamento, execução na barra seguinte.
* **Banda relativa por ativo** b: no fechamento de t (pesos conhecidos em t = carteira marcada no fechamento; alvos de t), o ativo
  sai da banda quando |peso − alvo| > b × |alvo| (saiu de alvo × (1 ± b); alvo 0 com posição = fora). **Banda por grupo** b_g (nomes
  de `constraints.groups`): |Σ pesos − Σ alvos dos membros presentes| > b_g × |Σ alvos|. Só ativos negociáveis (preço em t, não
  resgatados). Tolerância 1e-12 (o EPS do motor) na comparação; somas de grupo com `math.fsum` (resultado independente da ordem em
  que motor e broker listam os membros).
* **Efeito**: qualquer quebra rebalanceia TODA a carteira de volta aos alvos (o mesmo rebalanceamento completo de uma data de
  calendário, mesma tolerância `MIN_REBALANCE` de 0,1% do patrimônio por ordem), decidido no fechamento de t e executado em t+1.
  **Só banda alcançável** (auditoria MEDIUM-1): um ativo fora da banda só conta se a SUA ordem corretiva existiria com o
  dimensionamento do run — diferença ≥ 0,1% do patrimônio e quantidade não nula em ações inteiras / escala de ações / frações
  (`bands.corrective`, calculado por cada lado com a sua função de dimensionamento e decidido pela mesma `bands.breach`); um grupo
  só conta se algum membro tem essa ordem. Um alvo inalcançável (2% do patrimônio quando uma ação vale 3%) nunca dispara a banda;
  antes cada fechamento a rompia e cada quebra renegociava os demais ativos. `band_rebalances` conta só barras em que a banda gerou
  ao menos uma ordem; acima de 50% das barras de decisão o run emite o aviso `drift_band_frequent`. Com
  banda, o calendário só recalcula os alvos (o `schedule` do alocador não é passado ao motor nem ao paper): um alvo novo (orçamento
  recalculado, sinal, universo) é executado como sempre; a banda governa só a deriva. O run grava
  `data_snapshot.drift_band = {band_rebalances, decision_dates}`; o paper marca `band_breach: true` no evento `decision`.
* O `rebalance_threshold` absoluto (de nível superior, por ativo, negocia só o ativo que derivou) não muda e pode ser combinado.
* Não disponível nesta fase (código congelado / pinado): S/A em `rebalance` de parâmetros de estratégia, do RULE_BUILDER, do universo
  (`universe/engine.py` é semântica pinada de rules_v10) e do estudo de fatores (que copia o `rebalance` para o universo).

### Otimização de portfólio (B5)

Código: `portfolio/covariance.py`, `portfolio/qp.py`, `portfolio/optimizers.py` (NumPy puro, sem
pandas, banco ou API) e `OptimizedAllocation` em `portfolio/allocators.py`.

**Nenhum método é "o melhor" nem é escolhido por padrão**: o padrão continua `strategy`, e o
otimizador só roda quando escolhido explicitamente.

**Covariância (`portfolio.covariance`)** — explícita e registrada na configuração (omitida ⇒
resolvida para `sample` e gravada assim):

| `method` | Estimador |
|---|---|
| `sample` | amostral não viesada (ddof = 1) |
| `ledoit_wolf` | Ledoit & Wolf (2004): combinação de S com m·I (m = tr(S)/N) e intensidade analítica δ; δ é registrado |
| `ewma` | pesos ∝ 0,5^((T−1−t)/h), média ponderada, correção de viés 1/(1 − Σw²); `halflife` obrigatório |

**Retornos esperados (`max_sharpe`)** — `expected_returns = "historical_mean"` (único estimador
oferecido, registrado): média dos retornos em excesso rᵢ,ₜ − r_f,ₜ na janela, com r_f por barra da
mesma fonte da taxa livre de risco do backtest (CDI, SELIC ou constante), calculada sobre o
índice completo (inclui o aquecimento). Média histórica é um estimador ruidoso; o resultado deve
ser lido com isso em mente (ver Deflated Sharpe/PBO na pesquisa).

**Restrições (`portfolio.constraints`, só `min_variance`, `max_sharpe`, `max_diversification`)**:

| Campo | Significado |
|---|---|
| `long_only` (true) | orçamentos ≥ 0 |
| `min_weight` / `max_weight` | limites padrão por ativo |
| `asset_bounds` | `{símbolo: [mín, máx]}` sobrepõe o padrão |
| `groups` | `[{name, assets, min, max}]`: limites da soma do grupo |
| `invested` (1) | Σ orçamentos; 1 − invested fica em caixa |
| `max_gross` | Σ\|orçamento\| (alavancagem bruta) |
| `max_turnover` | Σ\|orçamento − orçamento anterior\| por rebalanceamento |

`hrp`, `risk_parity`, `inverse_vol` etc. **rejeitam** restrições (erro de validação), em vez de
ignorá-las em silêncio. O turnover é medido sobre os **orçamentos** (antes da multiplicação pelo
sinal da estratégia) contra os orçamentos em vigor; na primeira alocação não há orçamento anterior
e o limite não se aplica (registrado como `turnover_constraint: not applied (initial allocation)`).
Orçamentos negativos só fazem sentido com estratégias de sinal +1 (ex.: Buy & Hold), pois o sinal
multiplica o orçamento.

**Solver** — um único QP convexo min ½x'Px + q'x s.t. l ≤ Ax ≤ u, resolvido por ADMM no estilo
OSQP (Stellato et al., 2020) com fatoração de Cholesky e **polimento**: o conjunto ativo é lido
das variáveis duais/primais e o sistema KKT é resolvido diretamente; linhas degeneradas com
multiplicador de sinal errado são removidas e o sistema é resolvido de novo (passo de conjunto
ativo). O ponto polido só é aceito se for viável e todos os multiplicadores tiverem o sinal
correto — ou seja, se satisfaz as condições KKT e é ótimo (status `solved`). Sem polimento válido
o status é `solved_inaccurate` (resíduos < 1e-7, aceito e registrado). Status `primal_infeasible`
(certificado de inviabilidade) e `max_iter` são falhas.

- **Razões (max Sharpe / max diversificação)** são resolvidas exatamente pela homogeneização de
  Charnes–Cooper: y = κw, min y'Σy com c'y = 1, l·κ ≤ Ay ≤ u·κ, κ ≥ 0 — continua um QP convexo com
  todas as restrições lineares. Exige uma carteira viável com c'w > 0; se não houver, o QP é
  inviável e isso é reportado ("no feasible portfolio with a positive objective ratio").
- **Turnover e exposição bruta** usam variáveis auxiliares (tᵢ ≥ \|wᵢ − w⁰ᵢ\|, gᵢ ≥ \|wᵢ\|) e são
  adicionados **só se violados** pela solução sem eles (se a solução do problema relaxado os
  respeita, ela é ótima para o problema completo). Quando adicionados estão ativos, as auxiliares
  ficam justas e o polimento é exato. Auxiliares recebem regularização 1e-9 (efeito em w < 1e-8).
- Covariância é escalada pela média da diagonal antes de resolver (condicionamento; w é
  invariante à escala).

**HRP** — distância dᵢⱼ = √((1 − ρᵢⱼ)/2); distância euclidiana entre colunas de d; ligação simples
(convenção da matriz de ligação do SciPy, desempate determinístico pelo menor par); ordem
quase-diagonal; bissecção recursiva com variância de cluster pelos pesos de variância inversa.
Com ativos não correlacionados, HRP = variância inversa (testado).

**Política de falha** — se a otimização falha (restrições inviáveis, nenhum excesso de retorno
positivo, não convergência, limite inferior > 0 num ativo sem janela completa), **os orçamentos
anteriores são mantidos** (na primeira alocação: caixa) e o backtest recebe o aviso
`optimizer_failed` com datas e motivos. O método **nunca é trocado** automaticamente.

**Ativos sem janela completa** (listados depois, ou com retorno constante na janela) ficam fora da
otimização daquela data (orçamento 0) e aparecem em `excluded` e no aviso `optimizer_excluded`.
Um orçamento anterior num ativo excluído vai a 0 e esse turnover forçado é descontado do limite.

**Registro** — `data_snapshot.portfolio_optimizer`: totais por status, falhas, ativos excluídos,
maior número de condição da covariância, turnover médio e, **por rebalanceamento**: data, status,
iterações, resíduos primal/dual, estimador (observações, δ, meia-vida, nº de condição), excesso de
retorno esperado (max Sharpe), pesos, turnover, vol ex-ante anualizada, motivo e ação. A aba
**Dados** do resultado mostra essa tabela. Resíduos de arredondamento \|w\| < 1e-10 viram 0 (evita
ordens-poeira).

**Causalidade** — a otimização de cada data usa só retornos até a barra de rebalanceamento
(inclusive); a auditoria de look-ahead (`tests/integration/test_lookahead_audit.py`) cobre os
quatro métodos com todas as estratégias e os dois modos de execução.

**Desempenho** (NumPy, uma otimização, janela 252): N = 5: 1–5 ms; N = 20: 3–13 ms; N = 50:
3–75 ms; N = 100: 9 ms (HRP) a 155 ms (min variância com turnover ativo). Dez anos de
rebalanceamento mensal com 100 ativos: ≲ 20 s no pior caso.

**Limitações** — sem restrições não lineares (vol-alvo ex-ante, CVaR, tracking error); sem
custos de transação na função objetivo (só o limite de turnover); média histórica como único
estimador de retorno esperado; sem Black-Litterman/fatores (B3); a covariância é estimada
sobre preços *forward-filled* (feriados locais viram retorno 0).

## 4d. Universo de investimento (B2)

Código: `universe/config.py`, `universe/engine.py` (puros), integração em `backtest/runner.py`.
Com `universe` definido, a lista `assets` passa a ser o conjunto de **candidatos** (até 1000; sem
universo o limite continua 50) e é obrigatório um método de portfólio explícito — a alocação é
distribuída entre os membros de cada data (nunca um padrão silencioso).

| Tipo | Membros |
|---|---|
| `static` | os candidatos, enquanto negociam |
| `dynamic` | candidatos que passam em todos os `filters`, opcionalmente cortados por `ranking` |
| `membership` | membros de um conjunto importado (composição de índice ou lista) na data, ∩ candidatos; filtros e ranking ainda se aplicam |

**Correção temporal.** Cada critério é um painel causal: o valor em t usa só barras até t
(janelas móveis que terminam em t, preço propagado para a frente, atributos conhecidos a partir
do seu `valid_from`). Os membros são escolhidos na primeira barra de cada período de `rebalance`
e mantidos até a próxima seleção; a decisão no fechamento de t é executada em t+1 pela engine,
como qualquer alvo. Testes: truncar os dados depois de uma data não altera nenhuma escolha até ela
(`tests/unit/test_universe.py`), e a auditoria de look-ahead de ponta a ponta (preços, proventos e
split futuros diferentes) passa com filtros de ADV e preço que efetivamente cortam.

**Critérios** (`window` em barras; obrigatório onde indicado):

| Critério | Definição |
|---|---|
| `price` | preço negociado no dia (o ajuste retroativo de splits do provider é desfeito), moeda local |
| `adv` (window) | média do volume financeiro diário = preço × volume (invariante ao ajuste de split, supondo que o provider ajuste volume junto com o preço, como o Yahoo), convertido para a moeda base; dia sem negócio = 0 |
| `presence` (window) | fração das sessões da janela com barra |
| `history` | nº de barras até a data |
| `volatility` (window) | desvio dos retornos na base de preço do backtest × √ppy |
| `momentum` (window, skip) | P(t−skip)/P(t−window) − 1 na base de preço do backtest |
| `market_cap` | atributo `market_cap`, ou `shares_outstanding` × preço negociado |
| `asset_class` | ponto no tempo pelas linhas `asset_class` de `asset_attributes` quando a listing as tem (antes da primeira: sem valor); sem histórico, o cadastro da listing para toda a vida dela (`UNBOUNDED`, ver §9 "Universos históricos") |
| `exchange`, `currency`, `country` | cadastro da listing (estruturais: outro venue ou moeda = outra listing) |
| outro nome (ex.: `sector`) | atributo ponto-no-tempo importado |

**Dado ausente ⇒ inelegível** na data, contado por motivo (`no data: <critério>`). Um critério que
não tem dado para nenhum candidato gera o aviso `universe_attribute_missing`. Nenhum valor é
estimado.

**Ranking.** Ordena os elegíveis pelo critério (maiores primeiro com `descending`; empate pelo
símbolo, determinístico) e mantém `top` N, `bottom` N, o quantil q de k (`quantile`, grupo 1 =
primeiro na ordem) ou `long_short` (1º quantil comprado, último vendido). Na perna vendida o alvo
é −orçamento (a engine precisa de `max_leverage` suficiente); os orçamentos das duas pernas somam
no máximo 100%.

**Alocação.** O alocador calcula orçamentos só entre os membros da data e é recalculado também
quando o conjunto de membros muda (além do seu calendário); nesses dias a engine rebalanceia todas
as posições. Um limite de turnover desconta o turnover forçado por ativos que saíram.

**Viés de sobrevivência.** Um ativo só pode ser escolhido enquanto negocia (barra nas últimas
`stale_bars` sessões): listados depois entram quando começam a negociar, deslistados saem quando
param (e a engine converte a posição em caixa no deslistamento). Se todos os candidatos negociam
até o fim de um período de 3+ anos, o aviso `universe_survivorship` lembra que a lista pode ter
sido montada com os sobreviventes. Para uma base sem esse viés, o job `b3_register` cadastra todos
os instrumentos do mercado à vista da B3 no período a partir do COTAHIST (inclusive os que deixaram
de negociar). Limitações dessa base: preços **brutos** (sem ajuste de splits/proventos, com aviso);
deslistamento **inferido** pela ausência de negócios por mais de 30 dias antes do fim dos arquivos
lidos (pode ser troca de ticker, evento societário, suspensão ou apenas iliquidez) e registrado em
`metadata.delisting_inferred`. Desde a B3.7 C4 o registro separa os fatos: `cotahist_last_seen` (última sessão
observada, só mercado à vista lote padrão), `delisting_status` = `inactive_observed` (silêncio longo em relação ao
ritmo do próprio papel: mantém `delisted_at`/`is_active=False`, com `delisting_evidence`) ou `ambiguous` (silêncio
até 3x o intervalo típico entre sessões: o listing fica **aberto** e o caso vai para `delisting_review`);
deslistagem **confirmada** exige fonte primária (aviso B3/CVM) e nunca é gravada pelo registro. A regra de 30 dias
sozinha não distingue pausa de deslistagem (papéis ilíquidos voltaram a negociar depois do registro): a inferência é
revalidada contra arquivos mais novos pela consulta de encerramento da C4.

A partir de `rules_v10`, atributos são lidos do livro `asset_attribute_versions`, conhecidos só desde a disponibilidade comprovada, e o
candidato deixa de ser selecionado após o `delisted_at`. O texto a seguir descreve `rules_v0..v9`.

**Dados ponto-no-tempo importados** (`asset_attributes`, `universe_memberships`, via CSV, tudo ou
nada, com fonte obrigatória): `valid_from` deve ser a data em que a informação ficou conhecida
(publicação), não o período de referência — a correção temporal depende disso. Ambos são lidos por
métodos nomeados do serviço de dados e congelados no snapshot do experimento.

**Registro.** `data_snapshot.universe`: configuração, por data de seleção os membros (long/short),
nº de elegíveis e excluídos por motivo (com até 50 símbolos por motivo), membros que já passaram
pelo universo, diagnóstico de sobrevivência e a base de preço de cada critério. Aba **Dados**.

**Ainda não disponível.** Setor, market cap e composições históricas de índices não vêm de nenhum
provider cadastrado — só por importação. Fatores (Fama-French/NEFIN) são o bloco B3.

## 4e. Pesquisa de fatores (B3)

Código: `factors/config.py`, `factors/scoring.py`, `factors/study.py` (puros),
`research/factor_study.py` (orquestração) e os painéis de `universe/engine.py`.

**Dois tipos de fator, sem mistura:**

1. **Retornos de fatores publicados** (séries): NEFIN-USP para o Brasil (MKT, SMB, HML, WML, IML,
   RF; retornos diários em decimal) e Kenneth French para os EUA (FF3, FF5 2×3 e Momentum; em %),
   providers `nefin` e `french`, verificados baixando os arquivos reais.
   Usados como regressores no relatório de risco (B4): por serem excesso de retorno ou long-short,
   o r_f **não** é subtraído deles (a carteira continua em excesso). Só entram as datas com
   observação do fator — nenhum dia é preenchido com retorno 0 (feriados de outro mercado, ou após o
   fim da série, que gera o aviso `factor_coverage`).
2. **Fatores por característica** calculados pela plataforma, orientados para que maior = mais
   exposição:

| Fator | Característica (ponto no tempo) | Sinal | Dados |
|---|---|---|---|
| momentum | retorno t−252..t−21 | + | preços |
| reversal | retorno das últimas 21 barras | − | preços |
| low_volatility | vol. anualizada 252 | − | preços |
| illiquidity | Amihud: média de \|r\| / volume financeiro (por milhão), 252 | + | preços + volume |
| carry | dividendos com data-ex nas últimas 252 barras / preço (unidades do provider) | + | proventos armazenados |
| size | log(market cap) | − | atributo importado |
| value | book_equity / market cap | + | atributo importado |
| quality | net_income / book_equity, senão `roe` | + | atributos importados |
| attribute:<x> | qualquer atributo numérico importado | informado | atributo importado |

Janela, skip, orientação e transformação resolvidos são gravados na configuração. `carry` não
existe para fontes sem proventos (COTAHIST) — fica sem dado, não zero. Sem os atributos, size,
value e quality ficam `DATA NOT AVAILABLE` e o aviso `universe_attribute_missing` é emitido.

**Score (por data, sobre o universo elegível daquela data):** orientação → transformação →
winsorização (quantis `winsorize` e 1−`winsorize`) → padronização (z-score, ou z-score dos ranks)
→ neutralização opcional (demean por grupo de um atributo categórico, ex. setor; depois resíduo de
OLS contra fatores listados em `neutralize_against`) → re-padronização. Score = soma ponderada dos
z-scores (`require_all`: sem score se faltar algum fator; `available`: pesos renormalizados), padronizado
de novo. Menos de `min_assets` ativos com score na data ⇒ sem score naquela data.

**Estudo de fator** (`POST /research/factor`, job `factor`, estudo `factor` em Experimentos): em cada
data de rebalanceamento t, universo elegível e score com dados até o fechamento de t; retorno de
cada ativo do fechamento de **t+1** ao fechamento da barra seguinte ao próximo rebalanceamento
(períodos sem sobreposição; ativo que para de negociar fica pelo último preço). Por período: IC de
Spearman, retornos médios por quantil (Q1 = maior score), long-short Q1 − Qk (o retorno do fator),
inclinação de Fama-MacBeth, cobertura e turnover do Q1. Agregados: IC médio, IR, t, % de IC > 0,
monotonicidade (Spearman entre quantil e retorno médio), retorno anualizado por quantil e do
long-short, t e Sharpe do long-short, t de Fama-MacBeth. **Bruto de custos**; a versão investível é
um backtest cujo universo ranqueia pelo mesmo score (`ranking.criterion = "score"`), com custos,
execução em t+1 e caixa. Os dados do estudo (preços, atributos, composições) entram no snapshot:
reprodução exata testada.

**Testes:** passos do scoring à mão; neutralização (média por grupo 0, correlação 0 com o regressor);
um sinal plantado ponto-no-tempo é detectado (IC > 0,3, t > 5, quantis monotônicos) e, sem sinal,
IC ≈ 0; truncar os dados não altera os períodos já encerrados; ranking do universo por score igual ao
ordenamento esperado.

**Limitações:** t-estatísticas clássicas (sem Newey-West; períodos não se sobrepõem); ao testar muitos
scores há viés de seleção (usar Deflated Sharpe/PBO); quantis com pesos iguais; fatores
fundamentalistas dependem de importação com `valid_from` = data de publicação; NEFIN é atualizado
~mensalmente (a série termina antes de hoje).

## 4h. Disponibilidade point-in-time por instante (engine ≥ 0.7.0)

**Regra:** um valor só é usado no instante `t` se o seu instante de disponibilidade é `<= t` (execuções na abertura:
`<` estrito; igualdade só no fechamento 00:00 UTC da Binance). Código em `data/availability.py`; câmbio em
[CURRENCY.md](CURRENCY.md).

- **Parâmetro de execução, não de configuração.** `BacktestRunner(..., availability_rule=...)` /
  `run(..., availability_rule=...)`: `instant_v1` ou `by_date_v0`. Não é campo do `BacktestConfig`, então o
  `config_hash` de uma configuração não muda. Resolução: reprodução por snapshot → a regra (e os horários) gravados;
  senão o parâmetro explícito; senão a regra já gravada pela gravação em curso (células seguintes de um estudo);
  senão `instant_v1` (runs novos). Gravada em `data_snapshot.availability_rule` e, com a tabela efetiva
  (`data_snapshot.availability`), no snapshot do experimento.
- **Instante de decisão de cada barra:** o fechamento da barra no calendário do listing. Num índice-união de vários
  calendários, o **fechamento mais cedo** entre os listings que têm barra naquele rótulo (conservador: nenhuma
  decisão usa um valor publicado depois do fechamento de algum dos seus listings).
- **Informação × accrual.** A regra vale para o caminho de **informação/decisão** e para a marcação de preços
  convertidos:
  - séries lidas por estratégias e alocadores passam pela porta point-in-time `MarketData.series(code)`
    (`PitSeriesPort`), alinhada aos instantes de decisão; o port é argumento de construção e não um atributo
    público (`MarketData.series_source` não existe; a `truncate` o embrulha para nunca devolver rótulo depois do
    fim do truncamento). Para universos a infraestrutura está disponível (`UniverseInputs.series_source`), mas
    **nenhum critério de universo a consome ainda** — um critério que use séries deverá lê-las por ela;
  - o risk-free do alocador `max_sharpe` é o índice de accrual **conhecido** no instante de decisão (o índice até a
    data d exige a observação anterior a d **publicada**); a taxa por barra é o incremento entre decisões
    consecutivas, NaN enquanto nada foi publicado.
  - **Não mudam:** o accrual de juros sobre caixa, financiamento e o risk-free das métricas (acumulam na data de
    observação — §6), e benchmarks/fatores ex-post (§7, alinhamento legado).
- **Legado `by_date_v0`:** o comportamento até a 0.6.1, preservado bit a bit (inclusive o look-ahead intradiário e
  o de venues que fecham antes do fixing) para: rerun de backtest sem regra gravada, reprodução *live* de
  experimento cujo original não gravou regra, reprodução por snapshot sem regra (formatos ≤ 5) e contas de paper
  criadas antes da 0.7.0 (para sempre). Sob `by_date_v0` a porta de séries alinha por data.
- **Avisos:** `publication_lag_assumed` (série sem defasagem documentada: default conservador por frequência —
  diário: só no fim do dia da **próxima observação** da série; semanal 14, mensal 65, trimestral 150 dias), `publication_lag_typical` (defasagem vinda do metadado do catálogo —
  valor típico/aproximado, não pior caso verificado),
  `bar_instants_fallback` (rótulo sem sessão conhecida: instante limitado conservadoramente), `fx_stale_tail` (última
  barra avaliada com fixing mais antigo que o esperado).
- **Testes:** `tests/integration/test_availability_runner.py` (XTKS/XETR × PTAX, regressão XNYS/B3, semanal/mensal,
  rerun, união de calendários, truncamento por instante, risk-free do alocador, paper),
  `test_fx_stablecoin_e2e.py`, `test_fx_instant_alignment.py`, `test_experiments_availability.py`.

## 4i. Regras de execução versionadas: entrada tardia e ações inteiras em moeda estrangeira (engine ≥ 0.8.0)

Decisão de 2026-10-15. Código em `backtest/execution_rules.py` e `backtest/late_entry.py`.

- **Parâmetro de execução, não de configuração** (como a regra de disponibilidade, §4h):
  `BacktestRunner(..., execution_rules=...)` / `run(..., execution_rules=...)`: `rules_v1` (runs novos) ou
  `rules_v0` (legado). Não entra no `config_hash`. Gravado em `data_snapshot.execution_rules`
  (`{"version", "late_entry", "whole_shares"}`) e, quando não é o legado, no snapshot do experimento como item com hash
  `methodology:execution_rules` (runs legados gravam exatamente o que gravavam antes). Resolução: replay de snapshot →
  a versão gravada (ausente → `rules_v0`); senão o parâmetro explícito (rerun: a do original, ausente → `rules_v0`;
  paper: a fixada no evento `account_created`, ausente → `rules_v0` para sempre; reprodução *live* de experimento: a
  do snapshot do original, ausente → `rules_v0`); senão a já gravada pela gravação em curso (células seguintes de um
  estudo; filhos paralelos recebem a resolvida); senão `rules_v12` (runs novos, engine ≥ 0.18.0, V12: ciclo de vida dos instrumentos e atraso de execução, §2; `rules_v11` em 0.17.0, B4.2c: lado do slippage e capacidade; `rules_v10` em 0.16.x; `rules_v9` em 0.15.2; `rules_v8` em 0.15.0/0.15.1; `rules_v7` em 0.14.x, `rules_v6` em 0.13.x,
  `rules_v5` em 0.12.x).

| Versão | Entrada tardia | Ações inteiras |
|---|---|---|
| `rules_v0` (engine ≤ 0.7.0, reruns/replays/paper antigos) | `cash_v0` | `local_price_v0` (defeito preservado só para reprodução) |
| `rules_v1` (engine 0.8.0; reruns/replays/paper desses runs) | `renormalize_v1` | `base_price_v1` |
| `rules_v2` (engine 0.9.x; reruns/replays/paper desses runs) | `renormalize_v1` | `base_price_v1` + backfill histórico `source_backfill_v1` (abaixo) |
| `rules_v3` (engine 0.10.x; reruns/replays/paper desses runs) | `renormalize_v1` | `base_price_v1` + backfill `source_backfill_v1` + barras de suspensão `xtai_xkrx_v1` (abaixo) |
| `rules_v4` (engine 0.11.x; reruns/replays/paper desses runs) | `renormalize_v1` | idem `rules_v3` + fechamentos evidenciados `evidenced_v1` (seção seguinte; registro `evidenced_v1`; B3.7: o calendário XBOM é lido como o único run `rules_v4` o rodou, ver "B3.7 - significados gravados restaurados") |
| `rules_v5` (engine 0.12.x) | `renormalize_v1` | idem `rules_v4` + suspensão `xtai_xkrx_xbom_v2` + tabela de overlay **versionada e imutável** `evidenced_v2` (fechamentos + sessões especiais do XBOM; hash SHA-256 no registro: `closures_sha256`) |
| `rules_v6` (engine 0.13.x) | `renormalize_v1` | idem `rules_v5` + calendários europeus (`evidenced_v3`, `xtai_xkrx_xbom_eu_v3`) |
| `rules_v7` (engine 0.14.x) | `renormalize_v1` | idem `rules_v6` + `corporate_actions: ledger_v1` (recebível por data de pagamento, moeda do evento, stock dividend, cash in lieu, fusão em dinheiro) + `event_knowledge: knowledge_v2` (§3, "Eventos corporativos na contabilidade") |
| `rules_v8` (engine 0.15.0/0.15.1; reruns/replays/paper desses runs) | `renormalize_v1` | idem `rules_v7` + `secondary_complement: no_alias_v1` + `br_event_values: br_values_v2` (valores de eventos do Brasil reconciliados - `br_reconcile_v4` - aplicados às barras cruas do COTAHIST; JCP líquido de IRRF 15%; §3, "Valores de eventos do Brasil") |
| `rules_v9` (runs novos, engine ≥ 0.15.2; B3.7 C9) | `renormalize_v1` | idem `rules_v8` (nenhum número muda) + **biblioteca de calendários fixada** `calendar_pin: xc_4.13.2` (`calendar_library`, `calendar_sessions_through`, `calendar_sessions_sha256`; seção seguinte) |

### Biblioteca de calendários fixada (`rules_v9`, engine 0.15.2; B3.7 C9, 2026-10-31)

Toda sessão, abertura/fechamento e intervalo de almoço vem de `exchange_calendars` (mais as tabelas de overlay versionadas
da plataforma). Uma atualização da biblioteca que mova uma sessão ou um horário do passado mudaria runs gravados sem aviso
(sessões faltantes, instantes de disponibilidade, anualização). Por isso a biblioteca é **fixada** (`data/calendar_pin.py`):

- **Pin `xc_4.13.2`**: `exchange_calendars 4.13.2` (a única versão travada no `uv.lock` desde 2026-09-22, logo a de todo
  run, snapshot e conta paper gravados) e, para cada um dos 26 calendários da tabela de venues (24/7 é regra da plataforma),
  o SHA-256 da grade (`data,open,break_start,break_end,close` em UTC, uma linha por sessão, mais o cabeçalho com a primeira
  e a última sessão) do primeiro dia da plataforma (`calendar_first_day`) até o **horizonte 2027-12-31** ou o `bound_max` da
  biblioteca, o que vier antes (XSHG/XBOM: 2026-12-31). Hash combinado
  `d1fb44e61ff6c42b5223470543db2e5d12563ea22319da44bb3d9e923ce7bf8d` (mesmo valor nas imagens de teste e de API).
- **`rules_v9` = `rules_v8` + o pin**: o registro (`data_snapshot.execution_rules` e o item `methodology:execution_rules`)
  ganha `calendar_pin`, `calendar_library`, `calendar_sessions_through` e `calendar_sessions_sha256`; todas as regras de
  `rules_v8` são as mesmas e os números são os mesmos. Um registro cujo pin difere do código é **recusado** (rerun/replay
  não seria reprodução); com outra versão da biblioteca instalada, um run `rules_v9` recusa gravar o pin e uma conta paper
  `rules_v9` recusa avançar. Um run que termina depois do horizonte avisa `calendar_pin_horizon`. Os registros
  `rules_v0`..`rules_v8` ficam **byte a byte iguais** (o significado deles é o calendário 4.13.2).
- **Gate de teste** (`tests/unit/test_calendar_pin.py`): falha se a versão instalada não for a do pin ou se qualquer
  sessão/horário de qualquer calendário no horizonte mudar (mutação: tirar uma sessão ou mover um fechamento muda o hash).
- **Procedimento de atualização** (obrigatório antes de mudar `backend/pyproject.toml`/`uv.lock`): `python -m
  lmf_quant.data.calendar_pin dump DIR` na imagem antiga e na nova, `compare OLD NEW --until <hoje>` arquivado.
  (a) Nenhuma diferença em **todo o horizonte** do pin, em nenhum calendário (o gate roda na imagem nova) → a versão nova
  entra em `CalendarPin.compatible` (sem regra nova; os runs novos gravam a versão instalada, o hash é o mesmo e os registros
  antigos continuam válidos). (b) Qualquer diferença no horizonte (inclusive um `bound_max` estendido, como os feriados de
  2027 de XSHG/XBOM) → **nova versão de regras** (`rules_v10` com pin novo); as versões
  anteriores continuam lendo as sessões antigas (shim/tabela congelada com SHA, p.ex. o span XSHG/XBOM limitado a
  2026-12-31 se só 2027 mudar), nunca *in place*. O item `listing_context` do snapshot também grava
  `exchange_calendars <versão>` (o id de um snapshot novo muda com a versão; os gravados não são reescritos).
- **Limite da biblioteca (C9).** Em 2026-10-31 a última versão no PyPI é a 4.13.2 (2026-03-10) e o repositório do autor não
  tem feriados de 2027 para XSHG/XBOM (últimos commits: XSHG 2026-01-07, XBOM 2026-02-26; a versão com 2026 saiu em
  2026-01-08). Até a biblioteca registrar 2027, datas depois de 2026-12-31 nesses calendários são **DATA NOT AVAILABLE**:
  as barras do provedor são guardadas e servidas, nenhuma sessão é inventada, as sessões faltantes não são contadas depois
  do limite, os instantes dessas barras são o limite conservador (`bar_instants_fallback`) e todo run/advance avisa
  `calendar_library_bound`; o veredito de backfill usa só sessões dentro do span (um limite depois do span é UNAVAILABLE
  explícito). Testado com `today=2027-01-15` e backtest até 2027-03-31 (`tests/integration/test_calendar_bound_2027.py`).

### B3.7 - significados gravados restaurados, PIT-4 e avisos (engine 0.15.1; 2026-10-30)

A reexecução (rollback) de todos os runs gravados achou dois que não reproduziam porque uma versão havia mudado de significado *in
place* depois de um run gravado. Os registros não foram tocados; a restauração é por versão (`execution_rules._EFFECTIVE`,
`RULES_V2_NO_SUSPENSION`).

- **`rules_v2` e o corte por instante gravado.** O run `8099e4d8` (2330.TW, criado 2026-10-16 02:51:43Z) é anterior à regra de suspensão
  `xtai_v0` e negociou a barra plana de volume zero de 2021-08-17, que todo run posterior retém. Só a versão não distingue: o run
  `27f26a19` (também `rules_v2`, engine 0.9.0) grava a retenção e os dois registros são idênticos. Um registro `rules_v2` **sem a chave
  `suspension_bars`** gravado antes de `2026-10-16T17:33:15Z` (`XTAI_SUSPENSION_RECORDED_FROM`, o instante do primeiro registro que
  mostra a regra) resolve para a versão interna **`rules_v2+suspension_none_v0`** (`RULES_V2_NO_SUSPENSION`): nenhuma barra de suspensão
  é retida; o registro dessa versão é o `rules_v2` + `suspension_bars: none_v0` explícito (um rerun do rerun mantém o significado).
  O instante é passado por quem chama (`version_of_record(rec, recorded_at=original.created_at)`: endpoint de rerun); sem ele
  (manifestos de snapshot, contas paper) resolve como antes. Nenhum snapshot ou conta paper é afetado; `rules_v0`/`rules_v1` seguem em `xtai_v0`.
- **`rules_v4` e o XBOM.** O único run gravado em `rules_v4` (`06725191`, criado 2026-10-16 20:36Z, quando a B3.5.7 ainda estendia o
  `rules_v4` in place) negociou as 8 sessões Muhurat (2017-10-19 ... 2025-10-21) e reteve o filler de suspensão de 2025-03-18. Sob
  `rules_v4`, o XBOM usa o conteúdo da tabela `evidenced_v2` (sessões especiais) e **os fillers de suspensão do XBOM são retidos**
  (XTAI/XKRX idênticos; só o XBOM muda). O registro segue `closures: evidenced_v1` / `suspension_bars: xtai_xkrx_v1`, sem hash,
  exatamente como gravado. `rules_v3` não mudou (nenhum run gravado nele). `rules_v5+` inalteradas.
- **PIT-4 (deslistagem no run).** Um listing só é deslistado *neste run* quando `delisted_at <= fim do run`. O `is_active = False` de hoje
  é fato futuro para um run que termina antes da data (escrevia a posição a zero na última barra de um listing ainda negociando). Sem
  `delisted_at` (data desconhecida) o inativo só conta com a evidência da própria janela (dados terminam antes do fim do run - regra
  pré-existente). Vale para **todas as versões** (correção de look-ahead, não regra versionada); nenhum run gravado é afetado.
- **Aviso `risk_free_tail`.** Dentro da tolerância de 7 dias, as barras depois da última observação da série de risk-free acumulam **zero**
  (juros do caixa, financiamento e o rf das métricas); agora isso é dito num aviso (`risk_free_tail`, com a data e o número de barras).
  Os números não mudam.
- **Aliases e COTAHIST `TICKER@ISIN` (ID-1).** Quando o security do listing tem um **único** ISIN conhecido (`securities.isin` + histórico
  de identificadores ISIN), o símbolo do provedor `b3_cotahist` é qualificado `TICKER@ISIN`: linhas de outro ISIN do mesmo código (ex.:
  recibos de subscrição KLBN11, 2013-11/12) são excluídas (DATA NOT AVAILABLE na janela, nunca barras de outro instrumento) e o filtro é
  nomeado no lineage (`cotahist_isin_filter=`). Vários ISINs ou nenhum: símbolo simples e a guarda própria do provedor. Na troca de base /
  refresh completo a busca agora vem **antes** do apagamento (uma falha de rede não apaga nada).

### Fechamentos evidenciados (`rules_v4`, engine 0.11.0; 2026-10-16)

A biblioteca `exchange_calendars` 4.13.2 lista como sessão dias em que a bolsa esteve **fechada**. `calendars.EVIDENCED_CLOSURES`
guarda, por calendário, só as datas **CONFIRMED** (>= 2 relatos independentes confiáveis do aviso da bolsa, ou dado da própria
bolsa sem pregão, mais a ausência do dia no provedor), cada uma com sua fonte: XTAI 2022-02-04, 2023-01-18, 2024-10-31
(tufão Kong-rey), 2026-07-10 (tufão Bavi); XKRX 2026-06-03 (eleições locais), 2026-07-17 (Dia da Constituição).
Candidatos sem evidência (XTAI 2019-09-09) continuam sessões e em
`CALENDAR_DEFECT_WATCH`; 2021-04-06 foi **rejeitado** (a TWSE operou). Em runs `rules_v4` essas datas **não são sessões**: saem
das sessões esperadas (`missing_sessions`, completude e score em `data_quality`), do cronograma que dá os instantes das barras
(abertura de barras semanais/mensais, teto intradiário) e uma barra do provedor datada nelas é **retida** com alerta (barra com
dividendo/split é mantida). Retornos, trades e NAV de uma série **sem** barra nesses dias (o caso do Yahoo) não mudam; só mudam
os contadores de qualidade — mas eles ficam gravados em `data_snapshot.assets[]` (medido em 2026-10-16: os 9 backtests gravados
com 2330.TW/005930.KS teriam `missing_sessions` 7 → 3 e 7 → 5), por isso a regra é **versionada**: reruns de runs `rules_v3` ou
anteriores, replays de snapshot e contas paper existentes usam o calendário da biblioteca, bit a bit. O conjunto de calendários
chega à camada de dados como **argumento explícito** (`closures=` em `expected_sessions`/`session_schedule`/`bar_instants`;
`closure_calendars=` em `get_bars`/`load_bars`/`quality`; valor de `execution_rules.closure_calendars(versão)`; o cache de
pesquisa o inclui na chave) — sem chave global. `instruments.last_session_before` (dado mestre, não é run) aplica sempre as
datas evidenciadas. Runs sem listings XTAI/XKRX dão os mesmos números que `rules_v3`.

**Sessões especiais evidenciadas (B3.5.7, Índia; 2026-10-16).** O espelho dos fechamentos: `calendars.EVIDENCED_SPECIAL_SESSIONS`
(calendário `XBOM`, usado por `XNSE` e `XBOM`) lista as sessões **reais** que a biblioteca marca como não-sessão — os pregões Muhurat
de Diwali (2017-10-19, 2018-11-07, 2019-10-27, 2020-11-14, 2021-11-04, 2022-10-24, 2023-11-12, 2024-11-01, 2025-10-21) e as sessões
especiais de sábado/domingo (2024-03-02, 2024-05-18, 2026-02-01) — cada uma com horário local (ex.: 2025-10-21 13:45–14:45 IST;
2024-11-01 18:00–19:00; 2018-11-07 17:30–18:30; sábados 09:15–12:30) e fontes. Em runs `rules_v5` elas **são sessões** (sessões
esperadas, cronograma e instante de fechamento real da barra), pelo **mesmo argumento explícito** `closures=`; a barra de uma sessão
evidenciada só é mantida sob a tabela que o run nomeia (`rules_v5`, `evidenced_v2`); sob `rules_v4` e anteriores é uma barra de não-sessão, retida e reportada como qualquer outra (sem exceção global). Uma sessão evidenciada **sem barra** do provedor (2023-11-12, os
sábados, 2026-02-01: o Yahoo não as tem) é um achado de qualidade em `missing_sessions`, nunca preenchida. Nenhum run, snapshot ou
conta paper gravado tem listing XNSE/XBOM (banco consultado em modo leitura em 2026-10-16; exceção: o primeiro smoke test, artefato de teste), e mesmo assim as tabelas são **versionadas**
(auditoria rt8 M1): `rules_v4` continua **gravando** `evidenced_v1` e `rules_v5` grava `closures_sha256` (B3.7: o `rules_v4` *lê* o conteúdo `evidenced_v2` para o XBOM, abaixo); reruns/replays/contas paper usam a tabela da
versão gravada (um hash divergente é recusado) e uma data nova (Muhurat 2026...) é uma tabela nova só para runs novos (`evidenced_v3` foi usada pela Europa, abaixo; a próxima será `evidenced_v4`). Muhurat 2026 (domingo 2026-11-08,
horário a notificar) está **NOT VERIFIED** e em `CALENDAR_DEFECT_WATCH["XBOM"]`. **`rules_v6` (runs novos desde o motor 0.13.0, 2026-10-17; Europa via Yahoo, B3.5.2):** `rules_v5` + as 16 calendários europeus
(`calendars.EUROPE_CALENDARS`) entram nas regras de retenção: barra do provedor em não-sessão da biblioteca é retida e reportada (tabela `evidenced_v3`, SHA-256 gravado, `OverlayTable.non_session`; mesmo conteúdo da
`evidenced_v2`, nenhum fechamento europeu confirmado) e o filler de suspensão (`suspension_bars = xtai_xkrx_xbom_eu_v3`) é, nesses calendários, uma barra **plana de volume 0 cujo fechamento repete o da barra anterior**
(`SUSPENSION_STALE_ONLY`: os históricos só-fechamento dos anos 1990 de NESN.SW, GSK.L etc. são preços reais e ficam). **Trechos só-fechamento** (`calendars.close_only_mask`: sequência de barras planas de volume 0 com >= 2 fechamentos que mudam e >= 50% deles): open/high/low viram NaN, o volume é DESCONHECIDO (ADV/Amihud NaN, aviso `close_only_volume_unknown`), fechamentos repetidos nesses trechos não são filler, um run `next_open` de lista estática que cruza o trecho é **erro grave** `close_only_history` (override libera; `next_close` roda com o aviso `close_only_history`). No período de baixa confiança do calendário, barra COM volume em não-sessão é mantida e reportada. Gate de dados graves `spliced_series` (série que alterna entre dois níveis de preço, >= 3 reversões) bloqueia run novo. Banco ao vivo checado em modo leitura (2026-10-17): nenhum run/snapshot/conta paper/estudo
com listing europeia; mesmo assim versionado, para que reruns e replays de `rules_v5` e anteriores leiam as barras europeias como sempre leram. Feriados da biblioteca antes de **2014-10-03** têm
**baixa confiança** (lista de corretora; 1998 incompleto; Muharram 2013 errado): não é piso, o run que começa antes avisa
`calendar_low_confidence` e nada é removido.

### Barras de suspensão (`rules_v3`, engine 0.10.0; decisão do usuário 2026-10-16)

Uma barra de pregão real com **volume 0 e abertura = máxima = mínima = fechamento** é um preenchimento do provedor (repete o
último preço; nada negociou). Em runs `rules_v3` essas barras são **retidas** da série carregada — XKRX (Coreia), XTAI/ROCO
(Taiwan) e, desde a B3.5.7, XBOM (NSE/BSE; listings fantasma como JETAIRWAYS.NS) —, com alerta `data_quality` ("trading-SUSPENSION fillers ... WITHHELD"); as linhas gravadas não mudam e nada é
preenchido (um retorno que cruza a suspensão é medido entre as barras dos dois lados). Barra com dividendo/split é mantida.
Antes (`rules_v0`–`rules_v2`) as barras de XKRX são lidas como sempre (2.888 barras assim em 32 de 35 listings coreanos, medido em
2026-10-16): **reruns** de runs gravados, **replays** de snapshot e contas **paper** existentes usam a regra do original e leem
exatamente as mesmas barras (os 2 backtests coreanos gravados não mudam); XTAI/ROCO é retida em toda versão (regra de
calendário; nenhum run taiwanês anterior). A regra chega à camada de dados como **argumento explícito**
(`MarketDataService.get_bars(..., suspension_calendars=)`, valor de `execution_rules.suspension_calendars(versão)`; o cache de
pesquisa a inclui na chave) — não há chave global. Runs sem listings XKRX dão os mesmos números que `rules_v2`.

### Entrada tardia (`renormalize_v1`)

O ativo entra na carteira **a partir do momento em que seus dados são válidos** — nada é preenchido ou estimado
antes disso.

- **Carga.** Um provedor que só serve a partir de uma data posterior ao pedido (`DataUnavailableError.coverage_start`:
  Alpaca feed `iex` antes de 2020-07-27, janela rolante de intraday) é carregado a partir dessa data. Um ativo **sem
  nenhuma barra** no período (ou com barras só antes dele) é **excluído** com o aviso forte `asset_no_data_in_period`,
  listado em `data_snapshot.late_entry.excluded_assets`; se **todos** faltam: `DataUnavailableError` "DATA NOT
  AVAILABLE: no asset has data...". Justificativa: um ativo que nunca fica válido no período é o caso-limite da
  entrada tardia (nunca entra; a alocação é renormalizada entre os demais) — e a exclusão é sempre declarada, nunca
  silenciosa. Num universo, candidatos sem barras seguem a regra já existente (`universe_no_data`).
- **Disponibilidade sem look-ahead.** O ativo é **investível** na barra `t` quando tem pelo menos
  `max(aquecimento, 1)` barras **próprias** até `t` (o aquecimento do run: o da estratégia, `lookback + 1` de
  alocadores que estimam, a janela do universo). A primeira barra é conhecida no fechamento dessa barra; a ordem
  executa em T+1. **Estritamente causal** (auditoria RT4, M-1): a máscara em `t` depende só das barras próprias até
  `t` — nenhuma tolerância baseada na data futura em que o ativo fica investível; um run truncado produz exatamente o
  prefixo dos alvos do run completo (e o paper, que recalcula a cada avanço, não diverge). A contagem inclui as
  barras próprias de uma janela curta **antes** do início da carga (`prior_pad`: 10 dias corridos em barras diárias,
  2 barras em semanais/mensais; informação anterior ao run, só contada, nunca usada como dado): um listing que já
  negociava fica investível desde a sua primeira barra no período mesmo quando ela cai depois de um feriado do seu
  mercado (registro em `data_snapshot.late_entry.prior_bars`). "Tardio" (aviso/registro, nunca entrada da máscara) =
  não investível no primeiro pregão do período.
- **Alocação enquanto o ativo não existe: renormalizar entre os disponíveis.**
  - Dimensionamento da própria estratégia (1/N): vira 1/N_t (N_t = investíveis); para estratégias com parâmetro
    `rebalance` (MOMENTUM, VOL_TARGET...) N_t só muda no primeiro pregão de cada período de rebalanceamento.
    **BUY_AND_HOLD**: o ativo entra no pregão seguinte à sua primeira barra (T+1) e os demais são reduzidos pro rata
    (não há calendário de rebalanceamento: a mudança do alvo é o rebalanceamento). DUAL_MOMENTUM (slots de 1/top_n)
    e FUNDAMENTAL_FILTER (peso igual entre selecionados) mantêm o próprio dimensionamento, sobre os investíveis.
  - Alocadores (`Allocator.budgets(..., available=...)`): cada rebalanceamento aloca só entre os investíveis (peso
    igual 1/N_t; `fixed_weight` reescalado para o total configurado, ex. {A: 0,3, B: 0,5} → A = 0,8 antes de B
    existir). **A disponibilidade não dispara rebalanceamento**: o ativo entra no próximo rebalanceamento agendado.
  - Estimadores (inverse_vol, risk_parity, vol_target, min_variance, max_sharpe, max_diversification, hrp) só
    incluem num rebalanceamento os ativos com janela própria **completa** nos dados carregados (`lookback + 1` preços:
    há preço em `pos − lookback`; `Allocator.budgets`, auditoria RT4 M-2) — ex.: com 18 dos 21 preços o ativo fica
    com 0 e entra no rebalanceamento seguinte em que a janela estiver completa. Sob `cash_v0` inverse_vol/vol_target estimavam com
    janela parcial e risk_parity preenchia a janela parcial com retornos 0 (volatilidade artificialmente baixa →
    peso indevido) — corrigido em `renormalize_v1`, preservado no legado.
  - Universos dinâmicos: a seleção já exigia que o candidato estivesse negociando; a alocação entre os membros
    passa a usar só os investíveis.
- **Aviso estável `late_data_start`** por ativo: primeira barra, data em que fica investível, limite de cobertura do
  provedor (quando a carga foi encurtada) e a data de listagem (`listed_at`) — se a listagem é anterior, o aviso diz
  que **o dado da FONTE começa depois da listagem (não é IPO)** e sugere registrar uma fonte com histórico mais longo
  (ex. Yahoo) como **secundária** e usá-la por alias, ou importar CSV. **A fonte primária nunca é trocada
  automaticamente** (regra H3; a complementação por fonte secundária só preenche sessões *dentro* do intervalo da
  primária). O que `listed_at` **é** vem do contrato `metadata_["listed_at_source"]` (2026-10-15): só `{"kind":
  "user"}` ou lista oficial (SSE, `metadata_["sse_reference"]`) contam como data real de listagem ("starts trading in
  the period" / IPO); `source_first_bar*` (Yahoo firstTradeDate, primeiro candle Coinbase) é só o primeiro dado da
  fonte — o aviso diz "not necessarily an IPO" e sugere fonte mais longa; sem proveniência = "unknown provenance"
  (`late_assets[SYM].listed_at_kind`: `listing` | `source_first_bar` | `unknown`). Registro em `data_snapshot.late_entry` (`need_bars`, `prior_pad_days`, `prior_bars`, `late_assets`,
  `excluded_assets`).
  Num replay de snapshot o limite do provedor não é reconsultado (os dados gravados já começam na data de
  cobertura): os números são os mesmos, só o texto do aviso não cita o provedor.
- **Estudos.** Sensibilidade e walk-forward: uma célula/dobra em que o ativo ainda não existe simplesmente não o
  inclui; o estudo recebe o aviso `late_entry_in_study` ("Grid cells: ...", "Fold k (train/test): ...") em vez de
  falhar.
- **Backfill histórico (`rules_v2`, `history_backfill: source_backfill_v1`; decisão de 2026-10-16, redesenhado
  após a auditoria rt5).** Código em `data/backfill.py`.
  - **Veredito por listing, preparado uma vez, nunca por run.** `prepare_backfill(listing)` (script/job, sequencial,
    retomável por `data.backfill.pending`) baixa a fonte `backfill` da listing (ex. Yahoo, alias `NVDA.YH`) de
    `FLOOR` = 2016-01-01 até o fim da janela de sobreposição, avalia e grava em
    `asset_sources.metadata.backfill.verdict`: `SPLICE` / `REFUSED` (com `reason_code`) / `UNAVAILABLE` (re-tentável:
    resposta vazia ou falha de rede não é gravada como cobertura) / `STALE` / `NOT_APPLICABLE`, com estatísticas, data
    do preparo e SHA-256 das barras verificadas. Os runs **só leem** o veredito e as barras gravadas: nenhum download,
    nenhuma decisão; o mesmo passado para qualquer início/fim (inclusive janelas que terminam antes da fronteira),
    dobra de walk-forward ou passo de paper; falha de rede nunca derruba um run (sem veredito SPLICE = sem backfill,
    com aviso).
  - **A decisão usa barras posteriores à fronteira** (a janela de sobreposição) — é **limpeza de dados no nível da
    listing** (as duas séries são o mesmo instrumento na mesma base?), igual para todos os runs, gravada com data;
    nunca entra como sinal.
  - **Só listings que já existiam na cobertura da primária**: primeira barra da primária até 5 pregões após o
    `coverage_start`. Listagens posteriores (spin-offs, IPOs, fusões: CEG, SOLV, GEV, VTRS...) recebem `REFUSED`
    `late_listing` e nunca são emendadas (entrada tardia normal).
  - **Verificações do SPLICE** (qualquer falha → `REFUSED`): janela de sobreposição **fixa** = as 60 primeiras barras
    da primária a partir da fronteira (≥ 50 comuns, veredito `consistent` de `compare`, e a barra da fronteira dentro
    de `DISCREPANCY_TOL`); **continuidade na fronteira**: o retorno emendado (último backfill → primeira primária) igual
    ao retorno do próprio Yahoo no mesmo dia (±0,5 pp), e esse retorno não pode ser um salto (> max(10%, 6 σ
    robustos) sem split); nenhuma lacuna antes da fronteira; **heurísticas de identidade antes da fronteira**: split
    com razão não simples (não p:q com inteiros ≤ 50, ex. DELL 1806:1000), mais de 5% de barras com volume zero ou de
    fechamentos repetidos (cotações velhas/OTC), lacuna > 5 pregões do calendário, movimento de um dia além de ×3/÷3
    sem split. **A identidade pré-fronteira NÃO é verificada por fonte independente**: um ticker reutilizado que passe
    nessas heurísticas não é detectado.
  - **Emenda só na fronteira**: barras de backfill estritamente antes da primeira barra da primária; nada é
    intercalado; base de preço da primária (`to_primary_basis`); dividendos e splits da própria fonte.
  - **Volume antes da fronteira = NaN (DATA NOT AVAILABLE).** O volume do Yahoo é outra base (consolidado × só IEX);
    escalá-lo por uma razão de sobreposição inventaria um volume IEX que nunca existiu. Fica só em `source_bars`
    (lido pelo alias). Critérios de volume (ADV, Amihud) dão NaN em qualquer janela que alcance o trecho emendado
    (`UniverseInputs.volume_unknown`) — nunca 0, nunca duas bases na mesma janela — com o aviso forte
    `backfill_volume_unavailable`.
  - **Rebase da primária** (refresh completo por split ou troca de base): a ingestão marca o veredito `STALE`; o run
    compara os SHA-256 e, se mudaram, não emenda (`source_backfill_stale`); o próximo preparo baixa a fonte de novo.
  - **Avisos estáveis**: `source_backfill` (fonte, alias, intervalo, fronteira, data do preparo, sobreposição, volume
    NaN), `source_backfill_survivorship` (pré-fronteira só para listings vivas na cobertura e listadas hoje na Alpaca;
    recusas concentradas em ETFs/ilíquidos), `source_backfill_refused` / `_stale` / `_unavailable`. Registro em
    `data_snapshot.assets[].backfill`; o provider de backfill entra no nível de dado (Yahoo → **EXPLORATORY**).
  - **Reprodutibilidade**: `rules_v1`/`rules_v0` (reruns, replays e contas paper antigas) nunca fazem backfill. Um run
    `rules_v2` grava no snapshot o veredito (`backfill:<listing>`, qualquer status) e os `source_bars`; o replay aplica
    — ou reporta — exatamente o mesmo, bit a bit. Runs sem fonte de backfill dão os números de `rules_v1`.
  - **Por que regra versionada (e não opt-in por config)**: a montagem dos dados não entra no `config_hash`;
    versionar garante que um rerun de um run 0.8.0 continue idêntico depois do cadastro da fonte de backfill.
  - **Re-auditoria rt6 (algoritmo `backfill_prepare_v2`, gravado no veredito com todos os limiares):**
    - o veredito é lido **uma vez por listing por run** (cache do runner); um `STALE` gravado por uma ingestão no meio
      do run não muda esse run (o SHA-256 decide) e o snapshot grava um único valor;
    - **benchmark e fatores de risco** usam o mesmo caminho (`_reference`): a mesma listing tem um único passado no
      run (ex. SPY benchmark desde 2016); `rules_v0`/`v1` inalterados;
    - o preparo **ingere a primária primeiro** e baixa a fonte de novo quando os splits da primária ou a janela
      mudaram desde o veredito anterior (um `REFUSED` por base desatualizada não fica permanente); um refresh completo
      da primária **ou da fonte** marca `STALE` só se as barras verificadas mudaram;
    - **início em outro regime (when-issued / OTC)**: numa série que começa depois de `FLOOR`, o backfill é **cortado**
      (não recusado) na última barra t das 60 primeiras em que a barra anterior e a mediana anterior negociam menos
      de 1/5 da mediana das 20 barras seguintes (estendido enquanto a primeira barra mantida também for fina). Live:
      CARR/OTIS → 2020-04-02, FOXA → 2019-03-13, FOX → 2019-03-18, VICI → 2018-01-31, BOTZ, HWM, XLC; DOW →
      2019-03-29 (um pregão when-issued residual: a heurística é aproximada); VST fica a partir de 2016-12-05 (o
      período OTC até 2017-05 são negócios reais do mesmo papel, mantidos). Sem fonte independente de datas de
      listagem, o corte é heurístico e gravado (`trimmed_start`);
    - janelas de 20 barras com mais de 25% de volume zero ou fechamentos repetidos recusam (`identity`); razões de
      split 1:N / N:1 com N ≤ 100 são aceitas (1:100, 1:80...), razões não simples continuam recusadas;
    - **resposta parcial** da fonte (não alcança a janela, ou começa depois de um SPLICE anterior) → `UNAVAILABLE`
      re-tentável, nada gravado como cobertura;
    - a diferença de **abertura** na fronteira é gravada; em runs `next_open` acima de 0,5% → aviso
      `source_backfill_boundary_open`;
    - `source_backfill_unavailable` só aparece quando a janela do run alcança antes da fronteira; todos os códigos
      de backfill sobrevivem nos estudos (`DATA_WARNING_CODES`); o aviso de volume vale também para factor studies
      (illiquidity);
    - CLI: `python -m lmf_quant.data.backfill prepare [SÍMBOLOS] [--refresh] | pending | fix-metadata`
      (sequencial, uma transação por listing, retomável; `pending` inclui vereditos de outra versão do algoritmo).
- **Legado `cash_v0`:** ativo sem barras na janela ou com limite de cobertura do provedor derruba o run (o erro
  `DataUnavailableError`, como antes); um ativo que começa no meio do período deixa sua fatia em **caixa** até a
  primeira barra (1/N sobre todos os ativos).

### Ações inteiras em moeda diferente da carteira (`base_price_v1`)

Com `fractional_shares=false` a quantidade inteira é calculada com **preço e caixa na mesma moeda**: o fator do
arredondamento (`share_scale`) é só o fator de ajuste de preço (fechamento ajustado local ÷ fechamento negociado
local), então `preço ÷ fator` é o preço negociado **convertido para a moeda da carteira**. Até a 0.7.0 o fator era
fechamento ajustado na moeda BASE ÷ fechamento negociado LOCAL: o valor-alvo em BRL era dividido pelo preço em
KRW/JPY/USD — uma "ação" valia o preço local em reais (KRW: blocos de ~270 ações; antes do split 50:1 o preço local
excedia o alvo e o run não gerava nenhuma ordem; USD: arredondava em 1/5 de ação). Listings na moeda da carteira não
mudam. Reruns/replays de runs antigos (`rules_v0`) reproduzem o defeito com o aviso `legacy_whole_share_rounding`,
que diz explicitamente que o run original tinha o defeito. No banco live em 2026-10-15, 23 dos 87 backtests (ações
inteiras com algum ativo em moeda ≠ base: USD, JPY, KRW, HKD, CNY) estão afetados.

- **Testes:** `tests/integration/test_late_entry.py` (estática renormalizada, buy & hold, SMA com aquecimento
  próprio, MOMENTUM no rebalanceamento seguinte, equal/fixed weight, estimadores, universo dinâmico, ativo sem dado,
  cobertura do provedor, truncamento, walk-forward, rerun legado, ações inteiras JPY/KRW com e sem split),
  `tests/integration/test_experiments_execution_rules.py` (snapshot, reprodução live/snapshot de original sem
  regra, leque do Monte Carlo).

## 4c. Renda fixa, bid/ask e múltiplas moedas (engine ≥ 0.3.0)

- **Cotações executáveis:** ativos com cotações executáveis publicadas (Tesouro Direto: PU de
  compra/venda) executam **compras no ask e vendas no bid**, em vez de abertura/fechamento.
  Slippage configurado soma-se ao spread.
- **Resgate no vencimento:** a posição vira caixa pelo valor de resgate, sem custos. Não há
  negociação na barra do vencimento nem depois. Detalhes em [FIXED_INCOME.md](FIXED_INCOME.md).
- **Impostos:** `tax_model` com alíquotas informadas como dados; a estimativa é reportada ao lado.
  O patrimônio é **antes de impostos**.
- **Múltiplas moedas:** ativos em outra moeda são convertidos para a moeda base.
  - Runs novos (engine ≥ 0.7.0, `instant_v1`): fechamento/valuation no último fixing com instante ≤ fechamento da
    barra; abertura/execução na abertura no último fixing com instante < abertura da barra (§4h).
  - Regra legada (`by_date_v0`): barras e valuation usam o fixing ≤ data; execução na abertura usa o fixing
    **anterior** à data.
  - A linhagem e a decomposição local × câmbio ficam no snapshot. Ver [CURRENCY.md](CURRENCY.md).
- **Renda fixa sintética pós-fixada (CDI e IPCA+):** títulos cadastrados com `indexer` CDI ou IPCA são
  **sintéticos** (não negociados): a barra de cada data é o acúmulo contratual do índice **já publicado** no instante
  de avaliação da barra (00:00 UTC da data, o instante de fechamento que o runner dá a uma listing sem calendário);
  o que ainda não foi publicado é projetado pelo último valor publicado (CDI: o dia útil anterior; IPCA: o mês
  corrente e o anterior até a divulgação). Sem look-ahead (testes de truncamento), sem impostos/taxas além de
  `tax_model`/`commission`, liquidez infinita, bullet (resgate no vencimento pelo evento `redemption` normal), sem
  marcação a mercado. Só se projeta o que pela regra ainda não saiu; um valor que já deveria estar publicado e falta
  no banco **para** a série. Um run novo remarca a série ao ler as barras (como `ensure_bars` baixa os demais ativos);
  se ainda assim ela termina antes de min(fim, vencimento, hoje): aviso forte `synthetic_series_ends` e a política de
  `data_ends` (posição marcada no último valor). Vol/Sharpe/Sortino/drawdown desses ativos são artificiais (aviso;
  `synthetic_in_risk_allocator` com alocadores de risco); resgate com índice projetado: `redemption_projected`.
  Aviso estável `synthetic_fixed_income` (no lugar de `model_prices`); o snapshot de dados grava as
  barras **e** a série do índice (`obs:CDI` / `obs:IPCA`) para linhagem; a reprodução usa as barras gravadas. Não
  muda nenhum run existente (tipo de ativo novo; engine inalterada). Detalhes em
  [FIXED_INCOME.md](FIXED_INCOME.md#títulos-sintéticos-pós-fixados-cdi-e-ipca).

## 4f. Futuros e commodities (engine ≥ 0.6.0, blocos 8 e 9)

**Contratos na engine** (`backtest/engine.py`; `margined` + `multiplier`):
- A quantidade é medida em **contratos**. O **nocional** (contratos × preço × multiplicador, ex.:
  1000 bbl no CL) define pesos, dimensionamento, exposição, alavancagem e a checagem de margem de
  manutenção.
- **Ajuste diário (variation margin):**
  - numa negociação, só custos saem do caixa;
  - a posição existente é liquidada no preço de referência da execução e, a cada fechamento, no
    fechamento: caixa += contratos × Δpreço × multiplicador;
  - o caixa inteiro rende a taxa livre de risco (carteira colateralizada);
  - futuros não recebem proventos, não pagam aluguel e vendidos não geram recursos.
- **Identidade contábil mantida:** Δpatrimônio = Σ P&L por ativo + juros − custos. O P&L de um futuro
  é o ajuste liquidado.
- **Vencimento:** a listing de um contrato fica encerrada após o último dia de negociação, e uma
  posição aberta é liquidada no último pregão.
- **Termos obrigatórios:** um futuro sem termos cadastrados (multiplicador) é **DATA NOT AVAILABLE**.
- **Futuro em outra moeda (engine ≥ 0.6.1):** ex.: contrato em USD numa carteira em BRL.
  - A base de liquidação fica na **moeda do contrato**, e cada ajuste é convertido pela cotação do
    dia: ajuste = contratos × Δpreço (USD) × multiplicador × USD/BRL do dia.
  - O nocional **não tem exposição cambial**: só o P&L diário tem. A engine 0.6.0 liquidava sobre
    preços já convertidos, o que criava P&L de câmbio sobre o nocional inteiro. Futuros na moeda da
    carteira e backtests sem futuros não mudam.
  - O P&L de um trade de futuro é a soma dos ajustes liquidados enquanto esteve aberto, menos os
    custos. A quantidade do trade é em contratos (a 0.6.0 reportava contratos × multiplicador).

**Futuro contínuo** (`data/continuous.py`, `ContinuousFutureBuilder`), montado na execução e
**nunca gravado como contrato**:
- Configuração em `BacktestConfig.continuous_futures` (`chave → {underlying, venue, roll_rule,
  roll_days, roll_reference, price_adjustment}`). Faz parte do hash quando presente.
- **Regras de rolagem:**
  - `calendar`: no fechamento do pregão `roll_days` pregões antes do `last_trade_date` (ou do
    `first_notice_date`);
  - `volume` / `open_interest`: o sinal é o primeiro pregão em que o contrato seguinte supera o atual.
    Como o sinal só se conhece após o fechamento, a rolagem ocorre no fechamento do pregão seguinte.
    A data do calendário é o prazo máximo.
- **Duas séries:**
  - **sinais** usam a série ajustada (`back_adjusted`: soma dos gaps posteriores; `ratio_adjusted`:
    produto das razões; `unadjusted`: concatenação);
  - **execução e P&L** usam o preço real do contrato mantido.
- **Na rolagem:** a posição é liquidada no fechamento do contrato velho, a marcação passa ao
  fechamento do novo (sem P&L na troca), e as duas pernas pagam comissão e slippage (ordens
  `roll_out`/`roll_in`). Assim **não há retorno falso no dia do roll**, e o dimensionamento usa o
  preço real.
- **Dados faltando:** contrato sem barra no dia da rolagem, `first_notice_date` ausente ou falta de
  volume/OI para a regra geram **DATA NOT AVAILABLE**. Um contrato da cadeia sem dados no período é
  avisado (`futures_chain_gap`).
- **Registro:** o snapshot grava a cadeia (`future_chain:…`) e os termos. O backtest registra em
  `data_snapshot.futures` o método, as rolagens e o multiplicador.
- **Fim do período:** a série contínua termina no `end_date` do backtest e nenhuma rolagem
  posterior é aplicada (a cadeia é lida até 400 dias depois só para achar os contratos). A 0.6.0 não
  cortava a série e o backtest seguia negociando depois do fim. Uma rolagem que cairia exatamente
  no último dia não é feita.
- **Checagens de contrato (bloco 12):** ao montar a série, cada contrato passa pela checagem de
  futuros. Barras depois do `last_trade_date` são **excluídas** da série, com o alerta
  `futures_after_last_trade` e a contagem registrada no método (`bars_after_last_trade_excluded`).
- **Frequência:** só diária. Paper trading ainda não aceita futuros.

**Commodities spot** (FRED/EIA):
- São avaliações diárias de preço (venue `OTCSPOT`, sem calendário de bolsa), com barras **só de
  fechamento**: abertura, máxima, mínima e volume ficam NaN e nunca são copiados do fechamento.
- Backtests nelas exigem execução `next_close`; `next_open` dá erro explícito.
- A unidade (`quote_unit`: bbl, MMBtu, gal) fica na listing.

## 4g. Fundamentos e múltiplos no backtest (Fase C, blocos 16 e 17)

**Acesso pela estratégia** (`fundamentals/view.py`, via `MarketData.fundamentals`):
- `get_normalized_metric(símbolo, "roic", as_of)`: métricas `lmf-norm-2` (FUNDAMENTALS.md, seção 9);
- `get_valuation_multiple(símbolo, "ev_ebitda", as_of)`: múltiplos de valuation;
- `value(...)`: o número, ou `None` quando é DATA NOT AVAILABLE.

Cada valor usado é registrado (`data_snapshot.fundamentals.values`: símbolo, métrica, `as_of`, status,
valor, data de referência e documentos de origem) e também gravado no dataset snapshot.

**Múltiplos** (`fundamentals/valuation.py`, `ValuationMetricsCalculator`), sempre fundamentos
disponíveis no `as_of` × último fechamento até o `as_of`:
- **`market_cap`** = ações em circulação × fechamento **negociado** no dia.
  - Ações: CVM, composição do capital (integralizadas − tesouraria); SEC,
    `dei:EntityCommonStockSharesOutstanding`.
  - As ações são levadas da data da contagem até a data do preço pelos splits do período.
- **`enterprise_value`** = market cap + dívida líquida + minoritários.
- **`ev_ebitda`** = EV / EBITDA (TTM ou exercício).
- **`dividend_yield`** = proventos em dinheiro por ação com data-ex nos últimos 365 dias / fechamento,
  na mesma base de preço.

**DATA NOT AVAILABLE, nunca aproximação**, quando:
- a fonte de preço não informa splits (ex.: COTAHIST, preço bruto); no caso do dividend yield, quando
  não informa proventos;
- a contagem de ações tem mais de 200 dias;
- a companhia CVM tem mais de uma classe de ação (PN > 0): o preço de uma listing não avalia a outra
  classe;
- o fechamento está mais de 7 dias antes do `as_of`;
- a moeda da listing difere da dos fundamentos;
- o histórico de preços não alcança a data da contagem ou a janela de 365 dias.

**Estratégia `FUNDAMENTAL_FILTER`** (fator de qualidade, valor etc.):
- em cada rebalanceamento (primeira barra do mês, do trimestre ou diário), seleciona com pesos iguais os
  ativos cuja métrica passa do limite (ex.: ROIC > 15%);
- a seleção é mantida até o próximo rebalanceamento;
- métrica indisponível não seleciona; nenhum selecionado significa caixa.

**Teste de fator de qualidade** (`tests/integration/test_quality_factor.py`):
- QX, com ROIC de 30%, fica na carteira o período todo; QY, com 5%, nunca entra; ação B3 sem dados e
  futuro contínuo nunca entram;
- QZ passa de 5% para 25% com um 10-K aceito às 16:30 ET de 20/02/2024. Como foi depois do corte, só
  vale no pregão seguinte: entra no rebalanceamento de 01/03/2024, com execução em 04/03;
- um 10-K/A de QY ingerido **depois** do snapshot é ignorado na reprodução e usado na reexecução com
  dados vivos.

## 5. Métricas

Retornos simples por barra `r_t = V_t / V_{t−1} − 1`. `ppy` = barras por ano (ver abaixo).
Desvios amostrais (ddof = 1). Resultados indefinidos (amostra curta, variância zero) são `null`,
**nunca 0**.

### Anualização por calendário (multi-asset, bloco 7)

`ppy` vem dos **calendários das listings** do backtest (`core/annualization.py`), não de um valor fixo.

| Listings | 1d | 1w | 1mo | intraday |
|---|---|---|---|---|
| só calendários de bolsa (B3, NYSE, LSE…) | 252 | 52 | 12 | pregão de 6,5 h (inalterado) |
| alguma listing 24/7 (cripto) | **365** | 52 | 12 | 365 × barras por 24 h |

- **Por que 365:** com um ativo 24/7, o índice do backtest (união das sessões) tem uma barra por dia
  corrido. Um ano bissexto tem uma barra a mais, sem ajuste especial. O CAGR continua usando dias
  corridos / 365,25.
- **Carteira mista** (cripto + ações): usa 365 e emite o aviso `mixed_calendars`. Nos dias sem pregão,
  os preços das ações são mantidos e não há negociação delas.
- **Registro:** o fator e a base ficam em `data_snapshot.annualization`. Painel de performance, Monte
  Carlo, walk-forward, experimentos e o painel "explicar métrica" leem esse valor. Backtests antigos,
  sem o campo, usam o fator da frequência.
- **Compatibilidade:** backtests de ações (B3/EUA) continuam com 252. Reexecutar backtests existentes
  deu dados e métricas idênticos.

| Métrica | Definição |
|---|---|
| Total Return | V_T / V_0 − 1 |
| CAGR | (V_T / V_0)^(365,25 / dias corridos) − 1 |
| Annualized Return | (1 + R_total)^(ppy / n) − 1 |
| Excess Return | CAGR − taxa livre de risco anualizada no período |
| Volatility | std(r) × √ppy |
| Downside Volatility | √mean(min(r − rf, 0)²) × √ppy (todas as observações) |
| Sharpe | mean(r − rf) / std(r − rf) × √ppy |
| Sortino | mean(r − rf) / √mean(min(r − rf, 0)²) × √ppy |
| Max Drawdown | min(V_t / max_{s≤t} V_s − 1) |
| Calmar | CAGR / \|Max Drawdown\| |
| Omega | Σ ganhos acima de 0 / Σ perdas abaixo de 0 |
| VaR 95% | quantil 5% dos retornos por barra (histórico, interpolação linear) |
| CVaR 95% | média dos retornos ≤ VaR 95% |
| Beta | Cov(r_p, r_b) / Var(r_b) |
| Alpha (Jensen) | [mean(r_p − rf) − β · mean(r_b − rf)] × ppy |
| Tracking Error | std(r_p − r_b) × √ppy |
| Information Ratio | mean(r_p − r_b) × ppy / Tracking Error |
| Active Return | Annualized Return(p) − Annualized Return(b) |
| Turnover (a.a.) | Σ valor negociado / patrimônio anterior ÷ anos |

Tolerância numérica: dispersão < 1e-12 é tratada como zero (evita Sharpe ~10¹⁶ em série constante).

**Estatísticas de trade**: um trade abre quando a posição sai de zero e fecha quando volta a
zero (inversão de sinal fecha um e abre outro). P&L líquido de comissões; slippage já está no
preço. Trades abertos no fim são marcados a mercado mas **excluídos** de win rate, profit
factor etc. Menos de 30 trades fechados geram aviso.

## 5b. Relatório de risco (engine ≥ 0.5.0)

Código: `risk/attribution.py`, `risk/factors.py`, `risk/report.py` (puros) e
`risk/fixed_income.py`. Configuração `risk` do backtest (opcional; omitida = padrões, **gravados**
no relatório em `settings`): `lookback` (252 barras), `confidence` (0,95), `covariance`
(`sample` | `ledoit_wolf` | `ewma`, ver §4b), `factors` (lista, vazia por padrão), `drawdowns` (3).
O relatório fica em `metrics.risk.full`, é calculado no mesmo run (logo é reproduzido pelo
snapshot do experimento) e não altera nenhum número do backtest.

**Atribuição de P&L (engine 0.5.0).** A engine passou a registrar o P&L de cada ativo em cada
barra, a preços de referência (antes do slippage): variação do valor de mercado − caixa aplicado
na posição + proventos (+ resgate). Slippage e comissões são `trading_costs`. Vale por barra, exatamente:

```
ΔPL_t = Σ_j P&L_{j,t} + juros + financiamento + aluguel − custos
```

(verificado em `tests/unit/test_engine_audit.py` por re-derivação independente).

**Ex-post (realizado).** Contribuição do componente k (cada ativo, `cash_carry`, `trading_costs`)
ao retorno da barra: c_{k,t} = P&L_{k,t} / PL_{t−1}; Σ_k c_{k,t} = r_{p,t}.

| Medida | Definição |
|---|---|
| Contribuição ao retorno | Σ_t c_{k,t} (aritmética) |
| Contribuição à volatilidade | Cov(c_k, r_p) / σ_p × √ppy (Euler); soma = vol da carteira |
| % da variância | Cov(c_k, r_p) / Var(r_p); soma = 1 |
| Contribuição ao drawdown | Σ_{t ∈ (pico, fundo]} P&L_{k,t} / PL_pico; soma = profundidade |

**Ex-ante (último pregão).** Pesos do fechamento da última barra; Σ = covariância dos retornos
por barra dos ativos na janela `lookback` (preços da base do backtest, na moeda base, com
*forward-fill* entre calendários). Caixa tem variância zero. σ_p = √(w'Σw).

| Medida | Definição |
|---|---|
| MCTR_i | (Σw)_i / σ_p (anualizado × √ppy) |
| CTR_i | w_i · MCTR_i; soma = vol ex-ante |
| VaR paramétrico | −z_α σ_p (normal, média zero, 1 barra) |
| VaR marginal_i | −z_α (Σw)_i / σ_p = ∂VaR/∂w_i |
| VaR componente_i | w_i · VaR marginal_i; soma = VaR |
| VaR / ES histórico | pesos atuais aplicados aos retornos da janela; quantil 1−α (interpolação linear); ES = média da cauda |
| ES componente_i | w_i · média de r_i nos cenários da cauda; soma = ES (exato) |

Ativo mantido sem janela completa ⇒ seção ex-ante `DATA NOT AVAILABLE` com o motivo (nada é
preenchido).

**Fatores.** OLS com intercepto de r_p − r_f sobre os fatores: séries de retorno de fatores
publicadas (NEFIN, Kenneth French — unidades `return_*`) entram como publicadas (já são excesso ou
long-short); ativos/índices entram como retorno − r_f (convertidos para a moeda base como o
benchmark). O tratamento de cada fator fica em `factor_treatment`. Exposições β, erros-padrão
clássicos (homocedásticos), t, R², alfa anualizado aritmético. Risco: Var(r_p) = β'Σ_fβ + Var(e)
exato in-sample (resíduos ortogonais aos regressores); contribuição do fator k = β_k(Σ_fβ)_k.
Mínimo de 30 observações. Os dados dos fatores entram no dataset (hash e snapshot). Não há
biblioteca de fatores (Fama-French, momentum etc.) — isso é o bloco B3; sem fatores a seção diz
"not configured".

**Renda fixa (sob demanda).** `GET /backtests/{id}/fixed-income-risk?on=` e
`POST /risk/fixed-income` — ver [FIXED_INCOME.md](FIXED_INCOME.md#risco-de-taxa-de-uma-carteira-b4).
Usa cotações e curvas armazenadas na data (não o snapshot do experimento): o resultado informa a
data da taxa e da curva usadas.

**Limitações.** VaR paramétrico supõe normalidade e média zero; ES histórico com janela de 252
barras a 95% usa ~13 cenários (ruidoso); horizonte de 1 barra (sem escalonamento √h); fatores
por OLS sem correção de autocorrelação/heterocedasticidade; atribuição ex-post é aritmética
(não compõe) e a volatilidade usa a mesma convenção das métricas.

### Risco ex-ante no tempo e atribuição por grupo de um run gravado (B4.2b P6, somente leitura)

Código: `analytics/risk_series.py`, `analytics/attribution_groups.py`, `services/portfolio_risk.py`; endpoints em docs/API.md
(`/risk/ex-ante`, `/attribution`). Nada do run muda e nada é reconstruído com dados de mercado de hoje: só o que o run gravou
(posições, ordens, série temporal, relatório de risco, data_snapshot) e o livro de atributos ponto no tempo (regra de `/exposure`).

* **Ex-ante em série.** Em cada barra t em que o run executou ordem (não rolagem): o estimador do relatório de risco
  (`risk.attribution.ex_ante`, covariância de `risk.covariance`, janela `risk.lookback` ou a da consulta) sobre retornos de barras ≤ t
  e os pesos gravados no fechamento de t; beta / TE contra a curva gravada do benchmark a partir de UMA Σ conjunta
  [ativos | benchmark] (TE = forma quadrática dela, nunca negativa); volatilidade / CTR / VaR da Σ só dos ativos (a do relatório de
  risco) — com `sample`/`ewma` o bloco de ativos da Σ conjunta é idêntico; com `ledoit_wolf` difere levemente (a contração depende
  do conjunto de séries; auditoria L7, testado). Retornos = retorno total por unidade da posição carregada de t−1 (auditoria
  MEDIUM-3): preço gravado (valor de mercado ÷ quantidade) × fator da quantidade que mudou SEM ordem (bonificação aplicada à
  quantidade: o valor é contínuo, nunca um falso −9,09%), só onde o ativo estava em carteira nas duas barras (o aquecimento não é
  gravado: o começo do run e ativos recém-comprados dão `DATA NOT AVAILABLE`); na barra de rolagem, o contrato antigo. Onde o preço
  gravado não é retorno total o ponto não é previsão e diz por quê: futuro em outra moeda (o "preço" carrega câmbio sobre o nocional;
  excluído pelo registro do run) e barras com fluxo que o run não grava por barra (proventos em caixa, cupom, resgate, fração em
  dinheiro), detectadas SÓ com as linhas até a barra: r_t − Σ contribuições − custos − carrego reconstruído do caixa gravado, do CDI
  gravado e das taxas do run (passo 1 do motor) ≠ 0 → a barra é marcada nos ativos mantidos no fechamento anterior. Resíduo
  declarado: fração de ação paga em dinheiro num evento tipo split (menos de uma ação). Ao lado: o realizado em (t, próxima data].
  Aceite: o valor em t não muda quando as linhas gravadas depois de t são truncadas ou corrompidas (testes unitário e no banco; a
  janela é copiada em ordem C para que a soma do BLAS não dependa do layout de memória).
* **Atribuição por grupo.** Contribuição de barra do ativo = (VM_t − VM_{t−1} − fluxo_t) ÷ patrimônio_{t−1} com fluxos das ordens
  gravadas a preço de referência (pernas de rolagem incluídas). Isso É o P&L por ativo do motor (§5b) — igualdade barra a barra
  verificada contra o `asset_pnl` do motor rodado no teste (`tests/unit/test_portfolio_attribution_audit.py`,
  `test_portfolio_risk_attribution.py`) — para ações / ETFs / cripto (convertidos ou não), vendidos (o aluguel é carrego),
  bonificações aplicadas à quantidade e futuros na moeda da carteira com rolagens. NÃO é (auditoria MEDIUM-2) para futuro em outra
  moeda (o motor liquida o ajuste na moeda do contrato no câmbio do dia; o valor gravado é o nocional convertido), renda paga em
  caixa (proventos sob `cash_income`, cupons), resgate e fração paga em dinheiro: esses ativos são **não separáveis** (futuro em
  outra moeda pelo registro do run; os demais porque a soma reconstruída difere do total por ativo que o run gravou no relatório de
  risco; sem esse relatório, todos quando o run registrou essas entradas) — ficam fora dos grupos, com o motivo em pt-BR, e o seu P&L
  fica explicitamente em `other` ("Caixa e outros"); a resposta diz `partial: true`. Custos = comissão + slippage com sinal das ordens
  (exato). Grupo = rótulo ponto no tempo na barra. Encadeamento de Carino (Σ dos componentes = retorno composto, exato). A conciliação
  compara cada ativo separável com o total gravado e `other` com o carrego gravado + os totais gravados dos não separáveis.
  Barra de ruína (patrimônio anterior ≤ 0): valores nulos e `linking_reason` (nunca NaN).
* **Brinson-Fachler** (alocação, seleção, interação; convenções: b_g = 0 → B_g := B; w_g = 0 → R_g := B_g; contribuição sem peso no
  fechamento anterior → `residual`; encadeado pelo fator ativo de Carino; Σ efeitos + residual = R − B exatamente) está implementado
  e testado, mas exige benchmark com constituintes e pesos conhecidos: nenhum run tem um hoje (benchmark = série única), então o
  endpoint diz `not_available` com o motivo — pesos por grupo de um índice nunca são inventados.

## 6. Taxa livre de risco

- Padrão: **CDI** (BCB/SGS série 12) para carteiras em BRL; **0%** para outras moedas (com aviso).
- CDI diário é composto entre barras: `rf_i = Π_{d ∈ (t_{i−1}, t_i]} (1 + cdi_d) − 1`.
- Taxa constante anual: `rf_i = (1 + r)^(dias/365,25) − 1`.
- A taxa por barra é gravada com a série temporal de cada backtest.
- **Accrual × informação:** o accrual (juros do caixa, financiamento, métricas) acumula na data de observação, em
  qualquer regra de disponibilidade. Só o risk-free usado por um **alocador** para decidir é point-in-time por
  instante sob `instant_v1` (§4h).

## 7. Benchmark

Qualquer ativo cadastrado (ex. IBOV = `^BVSP`) ou série de taxa (CDI, SELIC). É alinhado ao
calendário do backtest (último valor conhecido em dias sem pregão), normalizado ao capital
inicial. Um ativo em outra moeda é convertido para a moeda do backtest pelo mesmo caminho de
câmbio dos ativos (registrado em `data_snapshot`). Séries de taxa não são convertidas.

### Benchmarks adicionais (`extra_benchmarks`)

`benchmark` é o **principal**: é dele o beta, o alpha e o relatório de risco. `extra_benchmarks`
(até 5; exige um principal; sem repetir o principal) acrescenta comparações, por exemplo SP500 e CDI
ao lado de IBOV:

- cada um é calculado exatamente como o principal (mesmo alinhamento, normalização e câmbio) e
  ganha as mesmas métricas (`benchmark`) e as mesmas métricas relativas (`relative`) por amostra
  (full/IS/OOS);
- não alteram nada da estratégia nem do benchmark principal, verificado por teste;
- são gravados em `backtest_metrics` com escopo `benchmarks` ({amostra: {código: {benchmark, relative}}}),
  e a curva por barra vai em `backtest_timeseries.extra_benchmarks`. Os dados usados entram no
  `dataset_hash`, e a proveniência entra em `data_snapshot.extra_benchmarks`;
- sem benchmarks adicionais, o `config_hash` é o mesmo de antes: o campo fica fora do hash quando
  vazio, e backtests antigos continuam reproduzindo;
- beta e alpha contra uma série de taxa (CDI) são formalmente calculáveis, porque a taxa diária
  varia um pouco, mas não têm interpretação econômica. Para uma série de taxa, leia só o retorno
  e o retorno ativo.

### Benchmark e ativo sintético "taxa + spread" (B4.2b SY1)

"CDI + 3,00% a.a.", "x% do CDI", "IPCA + 5,00% a.a." ou um prefixado "12,00% a.a." são **instrumentos sintéticos**
(`POST /fixed-income`, tipos `SYNTHETIC_*`, FIXED_INCOME.md): a série é o acúmulo contratual do índice como PUBLICADO em
cada barra (00:00 UTC da data; CDI: regra D2 da próxima observação; IPCA: 45 dias após o mês de referência; o valor ainda
não publicado é projetado pelo último publicado - regra documentada pré-existente, rotulada no método; um valor que
deveria estar publicado e falta PARA a série). Como benchmark (principal ou adicional) entram pelo caminho de ativo
(acima) e o run grava `benchmark.synthetic`, o aviso `synthetic_benchmark` e `data_tier.synthetic_symbols`; como ativo,
`assets[i].synthetic` e o aviso `synthetic_fixed_income`. Sem bid/ask, risco de crédito ou imposto: nunca confundir com um
negociável. Diferença para o benchmark de SÉRIE `CDI`: este é ex-post na data de observação (sem projeção, ver §4 PIT).

### Emenda de histórico com proxy declarado (B4.2b SY2)

`history_splices` (configuração explícita, no hash só quando usada) estende para trás um ativo de histórico curto: antes da
primeira barra do ativo em/após `cut_date`, os retornos do proxy declarado (menos o `annual_drag` opcional, ACT/365),
contínuos em nível no corte; a partir dela, o próprio ativo (definição exata, recusas e registro em FIXED_INCOME.md e
API.md). Nunca automática nem silenciosa: registro em `data_snapshot.history_splices`, aviso forte `history_splice` em todo
run, `data_tier.spliced_symbols`, ressalva `history_splice` nas comparações. Sem look-ahead nos retornos: proxy e ativo no
mesmo calendário de pregão (ou proxy sintético, avaliado às 00:00 UTC); as barras antes do corte dependem do ativo só pelo
seu preço NA barra de corte (nível, como num ajuste retroativo de proventos; testado por truncamento/corrupção do que vem
depois). Não modela tracking difference, taxas, liquidez nem eventos do ativo antes do corte (salvo o drag declarado).
Recusada com universo dinâmico/estático (o histórico do proxy entraria na seleção), no paper trading e com proxy ou ativo de base de preço bruta (`raw_unadjusted`, ex. B3 COTAHIST: seus retornos precisam do tratamento de eventos da plataforma, que a emenda não aplica). A pré-checagem de qualidade de um estudo avalia as mesmas barras emendadas que o run. O rótulo de um benchmark sintético é aditivo e não lê nenhum dado novo: replays e reruns de runs/estudos antigos dão resultados comparados idênticos (testado).

## 8. In-sample × out-of-sample

Com `out_of_sample_start`, as métricas são calculadas separadamente para IS (antes da data)
e OOS (a partir da data; o primeiro retorno OOS parte do último valor IS). São gravadas em
amostras distintas (`backtest_metrics.sample`) e nunca misturadas.

## 9. Reprodutibilidade

Cada backtest grava: configuração completa (JSON) + `config_hash`; `dataset_hash` (SHA-256
das barras, benchmark e taxas efetivamente usados); versões do app, da engine e da estratégia
(com hash do código-fonte); provider e símbolos; data/hora; semente aleatória. `POST
/backtests/{id}/rerun` reexecuta e informa se config, dados e métricas são idênticos.

### Experimentos e snapshots de dados (reprodução exata)

O `rerun` só **detecta** mudanças: se o provider reescreveu o histórico, o dado original não
existe mais. Um **experimento** (`POST /experiments`) resolve isso:

- **Especificação completa** (`ResearchSpec`): universo, estratégia e parâmetros, modelo de
  carteira e restrições, execução, custos, benchmark, taxa livre de risco, período, frequência,
  moeda, semente e o estudo (backtest, sensibilidade, walk-forward com janelas, Monte Carlo).
  O `spec_hash` é determinístico; nome e notas ficam fora dele.
- **Snapshot automático dos dados:** tudo o que o experimento leu do banco, com o histórico
  completo de cada chave. Inclui:
  - barras (com proventos e splits), barras das fontes secundárias e eventos de split;
  - séries de taxa livre de risco, benchmark, macro e câmbio;
  - dados de referência (ativo, fontes, termos de renda fixa, metadados de séries, frequência
    nativa do provider).

  Gravado em Parquet endereçado pelo hash do conteúdo, com manifesto (item, provider, ID na
  fonte, período, frequência, unidade, colunas, linhagem das ingestões, hash) e versões das
  bibliotecas. Dados idênticos geram o mesmo snapshot, reutilizado entre experimentos.
- **Valores resolvidos:** insumos fixados na execução que não são dados de mercado. São a
  semente do Monte Carlo quando sorteada e o número de combinações testadas antes (DSR
  acumulado). A reprodução usa os mesmos valores.
- **Reprodução pelo snapshot:** serve exclusivamente os dados congelados, inclusive aos
  processos paralelos, e cada arquivo é conferido contra o hash antes do uso. O cálculo é o
  mesmo código, então os resultados precisam ser idênticos valor a valor.
  - Chave ausente no snapshot → DATA NOT AVAILABLE (nunca lê o banco).
  - Arquivo alterado → erro.
- **Reexecução com dados atuais:** grava um snapshot novo e compara item a item. Se os dados
  mudaram, o veredito diz isso e lista o que mudou.

"Reprodução exata" só é declarada quando o snapshot é o mesmo **e** todos os resultados são
iguais. O protocolo é testado em `tests/integration/test_experiments.py`: executar, gravar,
alterar dados vivos, reproduzir pelo snapshot, exigir identidade, reexecutar com dados vivos,
detectar a mudança. Há também o caso paralelo, pela fila, em `test_jobs.py`.

**Metodologia registrada no snapshot (formato 3, multi-asset bloco 13).** Além dos dados, o
snapshot grava obrigatoriamente, como itens com hash (fazem parte do id do snapshot):

- `listing_context:<id>` (e `source_context:<id>:<provider>` para fontes secundárias): venue,
  fuso da listing, **calendário usado** (código, método e a biblioteca que o define, ex.:
  `exchange_calendars 4.13.2`, a versão fixada - ver "Biblioteca de calendários fixada"; `24/7` é regra da plataforma) e o **fuso e convenção originais do
  provider** (`data/provenance.py`: COTAHIST `America/Sao_Paulo`; Alpaca `America/New_York` com barra
  diária na meia-noite de NY; Binance UTC; FRED/EIA data da observação; CSV: fuso declarado no
  mapeamento de cada arquivo, com o SHA-256). A convenção comum de sessão diária é registrada junto:
  00:00 UTC da data local do pregão.
- `continuous:<chave>:<hash>`: para cada série contínua montada, a **metodologia** (regra de
  rolagem, dias, referência, ajuste de preço), a janela, os contratos, as barras excluídas após o
  último dia de negociação e **cada rolagem** (data, de → para, fechamentos, gap, razão, gatilho).

O manifesto resume esses itens na seção `methodology`, também gravada na coluna
`dataset_snapshots.methodology`. Um snapshot em que alguma barra gravada não tenha o contexto da
listing é recusado. Na reprodução, uma série contínua remontada precisa gerar exatamente as rolagens
gravadas para a mesma metodologia e janela. Se o código do builder mudar e as rolagens divergirem,
é erro, nunca uma troca silenciosa. Janelas montadas fora do processo que grava (células de um
estudo paralelo, que só diferem no aquecimento) são remontadas a partir dos contratos e da cadeia
gravados, que estão completos. Snapshots de formato 1 e 2 continuam reproduzíveis.

**Identidade e master data no snapshot (formato 4, bloco B3.2).** O `DatasetSnapshot` passa a ser
linhagem de dados de mercado **e** linhagem de identidade: além de *quais preços*, registra *qual
instrumento* cada símbolo significou. Itens novos, com hash (entram no id do snapshot):

- `resolution:symbol:<ENTRADA>` — para cada símbolo resolvido pelo run (`resolve_asset`): tipo de identificador
  (`ticker`, `ticker_mic`, `historical_ticker`, `source_alias`), `listing_id`, `security_id`, de onde veio
  a resolução (`assets.symbol`, `asset_identifiers#<id> (<fonte>)`, `asset_sources.alias#<id>`) e a `basis`:
  `valid_at_as_of` (listing que carregava o ticker na data) ou `ever_carried` (nenhuma carregava na data;
  caiu no fallback "qualquer listing que já carregou o ticker"). O cálculo é o de
  `repositories.resolve_symbol_explained`, que tem exatamente o mesmo resultado e as mesmas exceções de
  `resolve_symbol` (que delega a ele). *Formato 4; no formato 5 o backtest resolve historicamente, com a
  chave `resolution:symbol:<ENTRADA>@<início>..<fim>` — ver "Resolução histórica de instrumentos" abaixo.*
- `identity:<listing_id>` — manifesto de identidade de cada listing resolvida, montado **uma vez por
  listing por run** (`data/identity.py`): listing (venue, país, moeda de negociação e de liquidação,
  `price_scale`, calendário, tipo de instrumento e sua fonte, classe, período ativo, provider e símbolo
  primários), security (ISIN atual, nome, classificação e fonte, domicílio, moeda do fundo; `null` se não
  houver), **todo** o histórico de `asset_identifiers` da listing e da security (ordem determinística) e os
  mapeamentos de provider (mapeamento primário `assets.provider_id/provider_symbol` + linhas de
  `asset_sources`). Como nos fatos de fundamentos, grava-se o histórico completo e a seleção ponto no tempo
  é feita depois: `identity_as_of(identidade, dia)` devolve ticker/ISIN/FIGI/MIC válidos no dia; sem linha válida
  → `DATA NOT AVAILABLE`, nunca o valor atual. Identificadores de listing (ticker, FIGI, MIC) só valem enquanto
  a listing existe ([listed_at, delisted_at], inclusivo): a resolução de FIGI exige a linha válida **e** a listing
  viva na data. Ticker sem histórico = `assets.symbol` no período
  [listed_at, delisted_at]; ISIN sem histórico = ISIN atual da security (mesmas regras dos resolvedores).
  **`valid_from` nulo = início desconhecido, não "desde sempre":** a validade começa no `listed_at` da
  listing dona (identificadores de listing) ou no menor `listed_at` das listings da security
  (`first_listed_at`, para ISIN — inclusive o ISIN atual sem histórico); antes disso → `DATA NOT AVAILABLE`
  (`NotFoundError` no resolvedor), e depois a `basis` diz "validity start unknown; bounded by listed_at". Se
  esse `listed_at` também é desconhecido, a linha continua válida com a `basis` "validity start unknown;
  listing start unknown" e o **status `valid_unbounded`** (nunca `valid`; nenhuma data é inventada).
  Consumidores devem tratar `valid_unbounded` como **não ponto no tempo**: o identificador casa, mas não há
  evidência de que já valia na data. O mesmo `status` (`valid` / `valid_unbounded`) vem no resultado de
  `resolve_identifier`. Regra conservadora para securities: se QUALQUER listing da security não tem
  `listed_at`, o início da security é desconhecido (o menor `listed_at` conhecido não é limite, pois a listing
  sem data pode ser anterior) → `valid_unbounded`, nunca `valid` nem `DATA NOT AVAILABLE`.
  `security_by_isin` e `resolve_symbol` (B2) não mudam.
- `resolution:id:<JSON canônico de [TIPO, VALOR, MIC, PROVIDER, as_of]>` — resoluções explícitas ponto no tempo de
  `MarketDataService.resolve_identifier` (TICKER, TICKER+MIC, ISIN → security e a listing só quando há
  exatamente uma ativa na data, FIGI → listing viva na data, PROVIDER_SYMBOL com o código do provider; com MIC,
  vale o MIC da listing **na data**, nunca o atual). Com data
  explícita **não há fallback "ever carried"**: ticker que nenhuma listing carregava na data →
  `NotFoundError`, como ISIN/FIGI/PROVIDER_SYMBOL. Os erros `NotFoundError`, `AmbiguousSymbolError` e
  `ValidationError` (tipo desconhecido, PROVIDER_SYMBOL sem provider) também são gravados, e a reprodução
  levanta o **mesmo tipo e mensagem**. O runner usa `resolve_asset` (com o período, desde o formato 5).

Linhagem por registro: `source`, `provider`, `provider_symbol`, `retrieved_at`, `source_version` e
`record_hash` (SHA-256 do registro canônico sem a linhagem). **`retrieved_at` ≠ `as_of`:** `retrieved_at`
é quando a linha foi gravada no banco (`recorded_at` de `asset_identifiers`, `added_at` de `asset_sources`,
`created_at` de `assets`/`securities`); `as_of` é o dia em que o run leu a master data (ou a data usada na
resolução). `as_of` fica no item, **fora** do hash: a mesma master data lida em dias diferentes é o mesmo
dado e gera o mesmo id. Por isso o `as_of` é **informativo e não verificado** no carregamento. Em
`resolution:symbol:<ENTRADA>` de uma consulta ATUAL (sem período) ele é o `date.today()` que `resolve_symbol` efetivamente usou
(`as_of_rule: "today (current lookup)"`; no formato 4, "today (resolve_symbol default)"; data local do processo) — não o `today` injetado no serviço
(`recorded_today`, data UTC), que pode diferir perto da meia-noite. `source_version` é `null` (nenhuma fonte publica versão formal desse cadastro; não
se inventa). A linha primária de `asset_sources` que `repositories.asset_sources` cria sob demanda, idêntica
ao mapeamento primário, não é listada separadamente (senão a identidade mudaria só porque um run leu as
fontes).

O manifesto ganha a seção `identity` = `{identity_hash, listings, resolutions, as_of}`. `identity_hash` é o
SHA-256 canônico dos pares (chave, hash) dos itens `identity:*`/`resolution:*` em ordem de chave; o id do
snapshot continua sendo o hash de todos os pares (chave, hash), então a identidade já está nele. A seção
`corporate_actions` só aparece quando o run leu dividendos/splits: os eventos são colunas embutidas nas
barras do provider (`MarketDataCapability.bars_include_events` e `price_basis` no meta de cada item
`bars:`/`source_bars:`/`splits:`), **não** um dataset de corporate actions, por isso `dataset: null`
(nenhum provider declara `CorporateActionsCapability`). Os fatos de fundamentos (`facts:`) já guardam
`period_end` **e** `availability_date` lado a lado (testado).

Imutabilidade e compatibilidade:

- Um diretório de snapshot nunca é reescrito (`write_snapshot` reaproveita o existente) e nenhum caminho
  atualiza `dataset_snapshots.manifest`. **Uma mudança no cadastro vivo** (ticker, ISIN, nome, FIGI,
  mapeamento) **não altera um snapshot histórico**: a reprodução serve a identidade gravada; um run novo
  grava outro snapshot, com outro id.
- **Chaves sem ambiguidade:** as resoluções têm namespaces separados (`resolution:symbol:` para
  `resolve_asset`, `resolution:id:` + JSON para `resolve_identifier`), então nenhum valor com ":" faz dois
  pedidos diferentes compartilharem uma chave; e regravar a mesma chave com valor DIFERENTE no mesmo run é
  `SnapshotError` (nunca substituição silenciosa).
- **Contratos de futuro:** cada contrato lido por `future_chain` (futuro contínuo) também ganha
  `identity:<id>`; ele não passa por `resolve_asset`, então não tem `resolution:`. Um snapshot em que um
  contrato gravado na cadeia não tenha identidade é recusado.
- Em **todos os formatos** o carregamento recalcula o id a partir dos pares (chave, hash) do manifesto
  (a regra do id é a mesma desde o formato 1; os snapshots reais existentes foram conferidos antes de
  ativar). Na reprodução, o formato declarado no arquivo precisa ser o registrado em `dataset_snapshots`
  (rebaixar o formato para pular as checagens do formato 4 → `SnapshotError`).
- No formato 4 o carregamento também recalcula as seções
  derivadas a partir dos itens com hash: `identity` (hash e listas de chaves) e `methodology` no load,
  `corporate_actions` (que precisa das barras) em `verify()`, que a reprodução sempre chama antes de usar o
  snapshot. Divergência → `SnapshotError`. Só o `as_of` (data de leitura) fica fora dessa verificação.
- Snapshots de formato 1 a 3 continuam carregáveis e reproduzíveis exatamente como antes, com os mesmos
  ids e arquivos. Neles `identity` é `null`, e `listing_identity`/`resolve_identifier` respondem
  `DATA NOT AVAILABLE` ("não registrado no formato N"); nenhuma identidade é gerada retroativamente.
- A reexecução **com dados atuais** de um experimento com snapshot antigo grava um snapshot do formato atual
  (5). Se a ÚNICA diferença forem itens `identity:*`/`resolution:*` **adicionados** (o original, formato < 4, não
  os registrava) — e, desde o formato 5, as chaves re-chaveadas por período (ver "Resolução histórica de
  instrumentos") —, o veredito diz `dataset_equivalent: true` com a nota "dataset identical except identity
  not recorded in the original (format N)" (ou "... except the snapshot format (original format 4)") e compara
  os resultados normalmente; não é "NOT a reproduction", mas também não é "exata" (os ids diferem). Qualquer
  outra diferença (item de identidade removido ou alterado, qualquer dado de mercado, re-chaveamento para outra
  listing, ou original já do formato atual) continua sendo diferença real.

### Resolução histórica de instrumentos (formato 5, bloco B3.2.1)

**1. Como um símbolo vira listing.** `repositories.resolve_symbol(session, símbolo, as_of=None, *, period=None)`
é a única resolução de símbolo (não há uma paralela). Ela tem dois modos, registrados no campo `mode`:

- **Histórico** (`as_of` ou `period=(início, fim)`; `as_of` = período de um dia). É o que **todo** caminho de
  backtest, pesquisa e universo usa. Candidatas = os períodos em que cada listing carregou o ticker: as linhas
  `TICKER` de `asset_identifiers` (uma listing com histórico é descrita só por elas) ou, sem histórico,
  `assets.symbol` em [listed_at, delisted_at]. `valid_from` nulo segue a regra do B3.2 (início = `listed_at`;
  sem `listed_at`, início desconhecido). A listing casa se o período dela **intersecta** o pedido. Ordem:
  ticker (atual ou antigo, qualquer venue) → `TICKER:MIC` (mesma regra, um venue) → alias de fonte
  (`asset_sources.alias`; a listing precisa estar ativa no período). **Sem fallback** para quem carregou o
  ticker em outra época. Status (`core.enums.ResolutionStatus`):
  - `TEMPORAL_MATCH` — exatamente uma listing carregou o ticker no período, por uma validade de início conhecido;
  - `UNBOUNDED` — exatamente uma, mas só por validade de início desconhecido (sem `valid_from` e sem
    `listed_at`), ou por alias de fonte (o mapeamento não tem validade — gap abaixo). Casa, mas não é
    evidência ponto no tempo;
  - `AMBIGUOUS` — duas ou mais → `AmbiguousSymbolError` com o símbolo, o período e as candidatas com as
    validades (use `TICKER:MIC` ou um alias);
  - `UNRESOLVED` — nenhuma → `DataUnavailableError` "DATA NOT AVAILABLE: symbol 'X' in [início, fim] - no
    listing carried it then", citando as listings que carregaram o ticker em outras épocas (orientação; **nunca
    usadas**). Um símbolo que **nenhuma** listing jamais carregou (nem alias) continua sendo erro de
    configuração: `ValidationError` "Asset 'X' is not registered" (HTTP 422, como antes), também com status
    `UNRESOLVED`.
  O dict de `resolve_symbol_explained` (e o atributo `resolution` da exceção) traz `input`, `mode`, `period`,
  `identifier_type`, `status`, `listing_id`, `security_id`, `resolution_source`, `basis` e `candidates` (cada
  período considerado, com validade e `in_period`).
- **Atual** (sem data — `INTENTIONALLY_CURRENT`): rotas que acham um ativo cadastrado para consultar/editar
  (`GET/PATCH /assets/{symbol}`, crosscheck, upload de CSV, cadastro, seed, sync de títulos, existência antes
  de criar). Mantém o comportamento B2: o ticker hoje (`CURRENT`) e, se nenhuma listing o carrega hoje, a
  única que já o carregou (`EVER_CARRIED`); alias = `UNBOUNDED`; não achado = `None`. **Nunca** é usada por
  backtest/pesquisa/universo.

Classificação dos chamadores (auditoria de `resolve_symbol` / `get_asset_by_symbol` / `resolve_asset`):

| Chamador | Classe | Período |
|---|---|---|
| `BacktestRunner._asset` (ativos, benchmark, fatores) via `resolve_assets` | REQUIRES_AS_OF | [start_date, end_date] |
| `research/sensitivity` (via runner; todas as células têm a mesma janela) | REQUIRES_AS_OF | [start_date, end_date] |
| `research/walk_forward`, lista FIXA (H1) | REQUIRES_AS_OF | uma vez em [start_date, end_date] do estudo; todo fold é conferido contra esses listing_ids |
| `research/walk_forward`, UNIVERSO | REQUIRES_AS_OF | janela de cada fold (candidatos PIT) |
| `research/factor_study` (via `runner.resolve_assets`, cross-section) | REQUIRES_AS_OF | [start_date, end_date] |
| `research/fundamental_study` | REQUIRES_AS_OF | um período único [min(as_of_dates), max(as_of_dates)]: um símbolo = uma listing no estudo (troca de dono dentro do intervalo → AMBIGUOUS) |
| `GET /fundamentals/valuation/{symbol}` | REQUIRES_AS_OF | `as_of` |
| `GET /assets/{symbol}/identity?as_of=` | REQUIRES_AS_OF quando há `as_of`; senão atual (símbolo nunca cadastrado: 404; DATA NOT AVAILABLE / AMBIGUOUS: 422) | `as_of` |
| `services/paper.create_account` e `reconcile` | REQUIRES_AS_OF | janela da conta / do backtest de conciliação |
| `services/universes.import_attributes` | REQUIRES_AS_OF | `valid_from` de cada linha |
| `services/universes.import_membership` | REQUIRES_AS_OF | [start_date, end_date ou hoje] de cada linha |
| `GET/PATCH /assets/{symbol}`, `GET /assets/{symbol}/crosscheck`, job `crosscheck`, `api/routers/data` (`_asset`, upload CSV), `services/csv_import` (`TICKER:MIC`), `services/assets` (benchmark padrão), `services/universes._existing_b3_listing`, `api/routers/fixed_income` (existe?), `fixed_income/service.load` e `sync.upsert_instrument`, `database/seed` | INTENTIONALLY_CURRENT | — |
| `research/parallel` (filhos rodam `runner.run`), `research/cache` (repassa ao serviço) | SAFE (herdam o período do runner) | — |

**2. Data de resolução do backtest (decisão D2).** A lista `assets` de um backtest é estática e cada listing é
mantida durante a janela inteira, então o ticker resolve para a listing que o carregou **em algum momento de
[start_date, end_date]**. Uma listing → ela; duas ou mais → `AMBIGUOUS`; nenhuma → `DATA NOT AVAILABLE`. O
aquecimento (barras antes de `start_date`) não entra no período. Consequências:

- **Ticker reutilizado** (A carregou REUS3 em 2010-2018, B a partir de 2022, `replace_listing`): janela em
  2015 → A; em 2025 → B; em 2019 → `DATA NOT AVAILABLE` (citando A e B); uma janela que cruza 2018 e 2022 →
  `AMBIGUOUS` (nunca um palpite). Antes, com `as_of = hoje`, qualquer janela ia para B.
- **Empresa renomeada** (mesma listing, `change_ticker`): um backtest longo com o ticker ATUAL continua
  válido (a listing carregou o ticker novo em parte da janela); uma janela inteiramente anterior à troca
  precisa do ticker antigo (com o novo → `DATA NOT AVAILABLE` citando a listing).
- **Listing futura** (`listed_at` > `end_date`, ou validade do ticker começando depois) nunca casa.
- **`TICKER:MIC`** e **alias** seguem a mesma regra de período.
- **Walk-forward com lista fixa** (H1): o estudo é UM conjunto de instrumentos. Os ativos são resolvidos uma vez
  em [start_date, end_date] do estudo (janela que cruza uma troca de dono → `AMBIGUOUS` antes de qualquer fold;
  nenhum dono → `DATA NOT AVAILABLE`) e cada fold OOS/estático é conferido contra esses listing_ids (divergência →
  erro). Como toda janela de fold está contida na do estudo, um fold só pode resolver para a mesma listing ou
  falhar (fold num intervalo sem dono → `DATA NOT AVAILABLE`); a trilha OOS nunca é costurada entre listings.
  Com universo, cada fold resolve os candidatos na própria janela (PIT por construção).
- **Troca de dono** (`replace_listing(effective=D)`): a listing antiga é fechada no **último pregão antes de D**
  pelo calendário da listing/venue (`instruments.last_session_before`; ex.: troca numa segunda → fechada na sexta,
  ou antes num feriado de fim de ano), então uma janela de calendário que começa no fim de semana pertence só à
  nova. Sem calendário suportado (venue sem calendário como TESOURO_DIRETO/OTCSPOT, venue desconhecida ou
  ausente, data fora do calendário): **`DataUnavailableError`** - nunca `D - 1` nem o dia útil anterior (D3.1); quem
  tem a evidência informa o último pregão (`last_session=`), validado antes de qualquer alteração (entre `listed_at`
  e `D`, e um pregão real quando há calendário). Em 24/7, `D - 1` é o pregão anterior. A linha `TICKER` aberta da
  antiga é fechada na mesma data.
- **Status `UNBOUNDED`** de um ativo gera o aviso `symbol_resolution_unbounded` (M1) e cada entrada de
  `data_snapshot.assets` traz `resolution` (`mode`, `status`, `identifier_type`, `period`, `resolution_source`;
  ausente no replay de snapshot de formato ≤ 4, que não tinha status).

**3. Delistings.** Uma listing deslistada é selecionável em qualquer janela que intersecte [listed_at,
delisted_at] (o tratamento da posição na saída — §4d, `delisting_value` — não muda). Fora disso ela não é
candidata do ticker; se nenhuma outra o carregava → `DATA NOT AVAILABLE`.

**4. Universos históricos.** A seleção por data já era ponto no tempo (barras, atributos, membership); agora
também a **resolução dos candidatos**: `BacktestRunner.resolve_assets` resolve cada candidato no período; um
candidato que nenhuma listing carregou na janela (ex.: listado depois) **não é um instrumento do período** — fica
fora, com o aviso `universe_candidate_unresolved` e o motivo em `universe.unresolved_candidates` (nunca é
trocado por uma listing de outra época). Candidato ambíguo continua erro. Lista fixa de ativos (sem universo):
qualquer não resolvido é erro. `universe.survivorship.unresolved_candidates` lista esses candidatos (aditivo;
`candidates` mantém o significado anterior). Os imports de atributos e membership também resolvem cada linha no
período dela (atributo: `valid_from`; membership: [start, end ou hoje]) e o período da linha precisa estar
**inteiramente** dentro de uma validade de **um único** portador do ticker (início desconhecido não limita, como
em `UNBOUNDED`); senão o arquivo inteiro é rejeitado com o identificador, o período da linha e os portadores com
suas validades — nunca se corta ou reatribui a linha (ex.: "X desde 2019-06, aberta" com A até 2018 e B desde 2020
→ rejeitada; dividir na troca). No atributo a linha é uma data, então a regra é o próprio casamento no `as_of`.

**Membership por listing (H2, formato ≥ 5).** `membership_rows` devolve o `asset_id` de cada linha e o painel
casa a linha com a chave do **candidato que nomeia essa listing** — ticker antigo, `TICKER:MIC`, alias
(`LabeledAsset`/`PinnedAsset`); uma listing pedida por duas chaves recebe a linha nas duas; linha de listing que
não é candidata fica com o ticker atual (aviso `universe_members_not_candidates`). O replay de snapshot de formato
≤ 4 (frame sem `asset_id`) casa pelo símbolo gravado, exatamente como antes.

Critério `asset_class` (decisão D4 do usuário): um **PATCH de `asset_class` é correção do cadastro** (vale para
toda a vida da listing), não mudança no tempo. Quando a listing tem linhas `asset_class` em `asset_attributes`
(importáveis por `POST /universes/attributes`, valores validados contra `AssetClass`), a classe é ponto no
tempo — a linha com `valid_from <= data`; antes da primeira, sem valor (inelegível; nenhuma data é inventada).
Sem histórico, vale o cadastro com status `UNBOUNDED`, registrado em `universe.classification.asset_class`
(`point_in_time` / `unbounded` / `continuous_futures`) e avisado em `universe_classification_unbounded` (info).
`exchange`, `currency`, `country` são **estruturais** da listing (B2: outro venue ou moeda = outra listing):
SAFE, um valor para a vida toda. Usos de `instrument_type` no runner: o registro em `data_snapshot.assets`
(informativo) e a detecção de contrato futuro (`FUTURE_TYPES`: multiplicador, margem diária) — o tipo de
contrato é estrutural da listing: SAFE. `Security.classification` não é lida por nenhum caminho de backtest.

**5. Quando `DATA NOT AVAILABLE` é retornado na resolução.** (a) nenhuma listing carregou o símbolo no período
(nem por ticker, nem `TICKER:MIC`, nem alias ativo no período) — lista fixa: o backtest falha; universo /
estudo de fatores: o candidato sai com aviso; estudo de fundamentos: linhas `unavailable` com a mensagem; (b)
replay de snapshot sem a chave pedida ("not used by the original run"); (c) replay de uma falha gravada (mesmo
tipo e mensagem).

**6. Live × replay por snapshot.** Um run live (`RecordingMarketData`) grava `asset:<SYM>@<início>..<fim>` e
`resolution:symbol:<SYM>@<início>..<fim>` (o período na chave: walk-forward e estudos resolvem o mesmo símbolo
com janelas diferentes no mesmo run, e "mesma chave, valor diferente" continua sendo erro). Uma resolução
histórica que FALHOU (`AMBIGUOUS`/`UNRESOLVED`) também é gravada (`error`, `message`, `candidates`; sem item
`asset:`), e o replay levanta o mesmo erro. `identity:<id>` como no formato 4. O universo com `asset_class` grava
as linhas de `attributes:<id>`. Um replay (`SnapshotMarketData`) de formato 5 serve exatamente a resolução da
chave com período; **nunca re-resolve**: uma mudança posterior no cadastro (ticker, delisting, listing nova com o
mesmo ticker) não altera a reprodução. Snapshots de formato ≤ 4 **não são reinterpretados**: servem a chave
antiga `asset:<SYM>` (resolvida no dia da gravação, com a regra antiga) qualquer que seja o período pedido, e
`asset_class_history` é `None` (o run original usou o cadastro congelado na referência do ativo). Reexecução
live de experimento com snapshot antigo: o veredito é `dataset_equivalent: true` quando as únicas diferenças vêm
do formato — itens de identidade adicionados (original < 4) e chaves **re-chaveadas por período**:
`asset:<SYM>` removido + `asset:<SYM>@<período>` adicionado com o MESMO conteúdo e, do formato 4,
`resolution:symbol:<SYM>` removido + `resolution:symbol:<SYM>@<período>` apontando a MESMA listing e security.
Se a resolução histórica escolher outra listing (o caso do ticker reutilizado), é diferença real.

**Efeito em backtests existentes (live).** Mudam de resultado/passam a falhar só os casos em que a regra antiga
errava: ticker reutilizado (janela antiga ia para a listing nova → agora a antiga, ou `DATA NOT AVAILABLE` no
intervalo sem dono, ou `AMBIGUOUS` se a janela cruza os dois donos); ticker atual de empresa renomeada numa
janela toda anterior à troca (antes resolvia pelo ticker de hoje → agora `DATA NOT AVAILABLE`, use o ticker
antigo); ticker que só uma listing deslistada carregou, numa janela fora da vida dela (antes `EVER_CARRIED` →
agora `DATA NOT AVAILABLE`); listing com início desconhecido + outra com o mesmo ticker numa janela comum → agora
`AMBIGUOUS`. Universos com `asset_class` só mudam se houver histórico importado. Walk-forward com lista fixa cuja
janela cruza uma troca de dono → `AMBIGUOUS` (antes cada fold escolhia o seu dono). Listing deslistada à mão com
linha `TICKER` aberta deixa de casar após o delisting. `replace_listing` novo fecha a antiga no último pregão.
Universos de membership com candidatos por ticker antigo / `TICKER:MIC` / alias passam a ter esses membros (antes
nunca casavam). Ativos com início desconhecido ganham o aviso `symbol_resolution_unbounded`. Reproduções por
snapshot não mudam.

**Regra de disponibilidade PIT no snapshot (formato 6).** A regra de alinhamento por instante
(`data/availability.py`: `by_date_v0` | `instant_v1`) é parâmetro de EXECUÇÃO, não campo do `BacktestConfig`. O
run grava a tabela EFETIVA (`availability_table`: regra, hora de fixing de cada perna FX, lag/hora de publicação de
cada série) com `RecordingMarketData.record_availability` como item HASHEADO `methodology:availability`
(`kind: availability_rule`), resumido em `methodology.availability` (verificado no load) e conferido contra o hash
ao carregar. Tem de ser item e não campo do manifest: o `format` fica fora do content-id e `write_snapshot`
reaproveita o diretório de mesmo id — com o item, os mesmos dados sob outra regra (ou sem regra) dão OUTRO id.
Replay: `SnapshotMarketData.availability_rule()` devolve a regra gravada e `availability_table()` a tabela gravada
(as horas gravadas, não as do código atual); sem o item (formatos ≤ 5, ou run que não gravou) a regra é
`by_date_v0` e a tabela `None` (decisão D6: reexecução usa a regra do original). `record_availability` num replay
exige a tabela gravada (sem item: regra `by_date_v0`) — outra coisa é `SnapshotError`. Para reprodução live,
`services.experiments.availability_rule_for(manifest | DatasetSnapshot | SnapshotData | None)` /
`original_availability_rule(session, experiment)` dão a regra do original. No veredito, a ADIÇÃO de
`methodology:availability` com regra `by_date_v0` a um original que não a tinha é `dataset_equivalent` (a mesma
regra, explicitada); remoção, valor diferente ou adição com `instant_v1` é diferença real
(`availability_rules: {original, reproduction}` no veredito).

**Gaps conhecidos:**

- **Mapeamentos de provider e aliases sem validade** (gap LOW, sem migration nesta etapa): `asset_sources`
  (`provider_symbol`, `alias`) e o mapeamento primário `assets.provider_id/provider_symbol` não têm
  `valid_from/valid_to`. A resolução por alias (e `PROVIDER_SYMBOL` em `resolve_identifier`) só exige a listing
  ativa no período e é sempre `UNBOUNDED` (alias) / `valid_unbounded` quando a listing não tem início; um
  mapeamento trocado no tempo não é representável. Correção exige colunas novas (handoff para `database`).
- **Consultas atuais** (`INTENTIONALLY_CURRENT`, tabela acima) mantêm o fallback `EVER_CARRIED`; são de
  cadastro/edição e não entram em backtest.
- **Barras pelo ticker/mapeamento atual (M3)**: a resolução escolhe a listing certa, mas o download/ingestão de
  barras (inclusive do aquecimento) usa o `provider_symbol` atual da listing, sem corte pela validade do ticker; um
  provider que reutiliza o símbolo pode devolver barras de outro instrumento fora da validade. Depende do gap de
  mapeamentos acima.
- **Paper trading com janela crescente (KNOWN RISK)**: `paper.advance` resolve os símbolos da conta em
  [start_date, até]; se outro instrumento assumir o ticker depois do início da conta, o primeiro avanço que cruza a
  troca é `AMBIGUOUS` e a conta trava (erro explícito, nunca troca silenciosa). Correção: fixar o listing_id na
  criação da conta (domínio `portfolio`).
- **Listing deslistada no mesmo venue da sucessora (L1)**: numa janela que cruza as duas, `TICKER:MIC` não
  desambigua (mesmo ticker, mesmo venue); só o alias de fonte nomeia uma delas. Sugestão futura: aceitar chave
  por listing_id ou ISIN.
- **Estudo de fundamentos com período único (L3)**: `fundamental_study` resolve sobre [min, max] das `as_of_dates`;
  um ticker reutilizado dentro desse intervalo torna o estudo inteiro `AMBIGUOUS`, embora cada data isolada tenha
  um dono só (falha explícita, nunca listing errada).
- **Relógio do modo atual (L4)**: a resolução sem data (`INTENTIONALLY_CURRENT`) usa `date.today()` local, não o
  `today` injetado no serviço; snapshots antigos sem `recorded_today` usam `date.today()` como data de referência.
  Não afeta caminhos históricos.
- **Consultas atuais que recebem datas (L5)**: `POST /data/ingest`, `GET /data/prices`, `GET /data/quality`, o
  upload de CSV e `GET /universes/...` resolvem o símbolo pelo portador atual (com ticker reutilizado, o ingest
  grava barras do período pedido na listing atual — ver M3); são operações de cadastro/consulta, fora de backtest.

O fim da validade de uma linha `TICKER` é limitado pelo `delisted_at` da listing (M2): uma listing deslistada
(inclusive por PATCH, com a linha `TICKER` aberta) não carrega ticker depois do delisting, nem torna `AMBIGUOUS`
a sucessora — mesma regra em `resolve_symbol`, `resolve_identifier` e `identity_as_of`. O cadastro de fonte
(`services/assets._same_instrument`, M4) é determinístico: listing ativa primeiro, depois por id; nunca anexa a
fonte à homônima deslistada quando há uma ativa.

**Prova de fogo (bloco 14)** — `tests/integration/test_multi_asset_reproduction.py`:
1. Um experimento com ação B3 (BRL, proventos), ação dos EUA via CSV estruturado (USD), cripto em
   venue 24/7 (USD) e futuro contínuo (USD, rolagem por open interest), em BRL com CDI.
2. O experimento roda e grava o snapshot.
3. A base viva é alterada: preços americanos revisados, barras de um contrato futuro apagadas e um
   fim de semana de cripto apagado.
4. O experimento é reproduzido a partir do snapshot.
5. Resultado, conferido duas vezes (com cripto → 365 barras/ano; sem cripto → 252):
   - P&L, trades, ordens, curva de patrimônio e métricas de risco são **idênticos**;
   - a reexecução com dados vivos acusa exatamente os itens alterados.

## 9b. Qualidade dos dados no backtest

O relatório de qualidade de cada ativo é recalculado para o período do backtest. Achados que
podem **distorcer o resultado** aparecem como alertas; os demais como notas. Nada é corrigido
automaticamente.

| Alerta | Critério |
|---|---|
| Tick provavelmente errado | salto |r_t| > max(10%, 6 × vol das 20 barras anteriores) revertido na barra seguinte (|r_t + r_{t+1}| < 25% de |r_t|, em log) |
| Preço parado / ilíquido | > 20% das barras repetem o fechamento anterior |
| Preço inválido | não-positivo, sem fechamento ou OHLC inconsistente |
| Completude baixa | < 95% das sessões esperadas pelo calendário da bolsa |
| Volume negativo | qualquer barra com volume < 0 (valor impossível; erro grave) |
| Lacuna não justificada (ações, BDRs, ETFs, fundos) | ≥ 5 sessões esperadas seguidas sem barra. A plataforma não tem registro de suspensões, então nenhuma lacuna é "justificada" |
| Cripto fora do calendário 24/7 | listing cripto avaliada num calendário de bolsa |
| Cripto sem fim de semana | dias de sábado/domingo sem barra num mercado 24/7 (fonte ou importação em horário de bolsa) |
| Futuro após o vencimento | barra depois do `last_trade_date` do contrato (erro grave) |
| Multiplicador inválido | multiplicador ausente, zero ou negativo (nota 0). O banco também impõe `multiplier > 0` |
| Termos do futuro ausentes | DATA NOT AVAILABLE: as checagens do contrato não rodam |

**Perfis por classe (bloco 12, `data/quality.py`).** O conjunto de checagens vem do tipo de
instrumento da listing (`profile`): `equity` (ações, BDRs, ETFs, fundos), `crypto`, `future`
(contrato), `continuous_future` (checado contrato a contrato ao montar a série) e `generic` (índices,
títulos, commodities spot, câmbio). O relatório registra o perfil, as checagens aplicadas (`checks`),
as lacunas (`gaps`, da maior para a menor), os dias de fim de semana faltando (cripto) e as barras
após o vencimento (futuro).

O limiar relativo à volatilidade local evita marcar movimentos reais em regimes de crise (ex.:
BOVA11 em março/2020) e continua pegando erros como IMAB11 em 24/10/2025 (+33% e −25% no dia
seguinte), que inflaria a volatilidade estimada e distorceria alocações por risco.

### Erros graves de dado: bloqueio de runs novos (política aprovada em 2026-10-12)

**Nada é corrigido** (sem exclusão nem reescala de proventos; engine 0.7.0 - a exclusão automática de
dividendos que chegou a ser implementada como 0.7.1 foi removida antes de ser publicada). Três tipos de
**erro grave** (`data/quality.grave_data_errors`), medidos nas barras que o run carrega (aquecimento
incluído) e contados só dentro de [início, fim]:

| Tipo | Critério |
|---|---|
| `scale_break` | fechamento/fechamento anterior a ±10% de 10, 100 ou 1000 (ou inversos), sem `split_ratio` na barra, os dois fechamentos ≥ 0,20 (abaixo, o tick de 0,01 torna essas razões comuns) e **confirmado pela barra seguinte** (novo nível sustentado - próxima razão em ×[0,8; 1,25] - ou revertido - próxima razão ≈ potência inversa). Não checado em listings 24/7 (cripto). "Possível split / mudança de unidade não registrado"; raramente um −90% / ×10 real (há o override para isso) |
| `implausible_dividend` | dividendo > 50% do fechamento da barra **anterior** (a primeira barra não é julgada) - erro de unidade ou devolução de capital real |
| `pre_split_unit_dividend` | dividendo com rendimento > 10%, > 5× a mediana dos dividendos **anteriores** (≥ 2) e com uma quebra de escala entre o dividendo anterior e ele, o salto de rendimento ≥ metade da potência de 10 da quebra (1306.T 2015-07-10) |

Dividendo **suspeito** (rendimento > 5% e > 5× a mediana causal dos anteriores, sem quebra de
escala): só alerta.

**Regra:** um run **novo** (POST /backtests, jobs, paper - avanço e reconciliação; a criação da conta não carrega dados, o bloqueio vem no primeiro avanço -, sensibilidade,
walk-forward, fatores, Monte Carlo e experimentos novos) cujos ativos **ou candidatos do universo** tenham
erro grave no período **para** com `DataQualityError` (HTTP 422, `data_quality_errors` por símbolo: tipo,
data, detalhe), a menos que a configuração traga `data_quality_override: true`; com o override o run
segue com o dado como servido e o aviso estável `data_quality_grave` lista os erros. **Reproduções**
(`POST /backtests/{id}/rerun`, reprodução ao vivo de experimento) e **replays de snapshot** nunca são
bloqueados: só avisam (reprodutibilidade). O override é permissão de execução: **fora** do
`config_hash`. Benchmarks não passam pelo bloqueio (só ativos e candidatos).

Candidatos de universo com erro grave **não** são descartados em silêncio: descartar por defeito de dado
é uma seleção (ex.: ações que sofreram grupamento após uma queda) que o resultado não revelaria; o run
para, e o usuário corrige o dado, muda o período/universo ou usa o override (e o aviso lista os
candidatos). Paper e backtest tratam proventos igual (ambos usam o dado servido).

## 9b-1. Dados exploratórios (política de 2026-10-09)

O Yahoo Finance é a fonte principal para ativos fora da base licenciada. Os termos continuam
restritivos; a plataforma trata a fonte como exploratória. Para que
isso fique visível em cada resultado, todo backtest registra o **nível do dado**: em
`data_snapshot.data_tier`, e na API em `BacktestDetail.data_tier` e `BacktestSummary.data_tier_level`.

- **Onde o nível existe (contrato versão 1, `data/data_tier.py`):**
  - backtest: `data_snapshot.data_tier`, `BacktestDetail.data_tier`, `BacktestSummary.data_tier_level`;
    exportação CSV (`data_tier.json` no zip) e XLSX (linhas "data tier..." na aba `summary` e aba
    `data_tier` com os motivos);
  - walk-forward e sensibilidade: `result.data_tier` (união dos runs/células válidas); a sensibilidade
    também leva para `result.warnings` os avisos de dados das células (licença, Yahoo, venue,
    calendário, complemento, divergência de fonte), sem duplicatas;
  - estudo de fatores: `result.data_tier` (barras dos candidatos);
  - Monte Carlo: `result.data_tier` do backtest reamostrado;
  - estudos em `GET /research`: `data_tier_level` (None para estudos gravados antes);
  - paper trading: evento aditivo `data_tier` gravado pelo `advance` quando o nível muda; `GET
    /paper/accounts/{id}` traz `data_tier` e as listas trazem `data_tier_level` (derivado das listings
    atuais, `derived: true`, para conta ainda não avançada desde então).
- **`tier`:**
  - `exploratory`: alguma barra de preço veio de um provider com risco de licença aceito. Pode ser a
    fonte primária, o complemento de sessões faltantes, um benchmark que seja ativo (principal ou
    extra) ou um ativo usado como fator de risco (`risk.factors`). Séries (taxa livre de risco,
    benchmarks/fatores que são séries) não são barras de preço e não contam.
  - `exploratory` também quando o provider de um ativo de referência não foi registrado e não pôde ser
    resolvido (`provider_unknown`, conservador).
  - `standard`: nenhuma barra veio de um provider assim. `standard` **não** quer dizer licenciado:
    `unreviewed_providers` lista os providers cujos termos não foram revisados (`not_reviewed`,
    `per_series`, ou ausentes da tabela de licenças).
- **`reasons`:** cada motivo tem um código estável.
  - `license_accepted_risk`: licença com risco aceito.
  - `survivorship_unverified`: deslistados em geral ausentes no Yahoo.
  - `identity_not_point_in_time`: só o ticker atual, sem ISIN/MIC histórico; reuso de ticker pode
    emendar dois instrumentos.
  - `provider_adjustment_retroactive`: o `Close` vem ajustado por split na data do download. O fator de
    retorno total é nosso, mas a base de split é do Yahoo.
  - `dynamic_universe_exploratory_source`: universo não estático com candidatos do Yahoo.
  - `provider_unknown`: provider de um benchmark/fator ativo não registrado nem resolvível.
- **Avisos** (gerados dos MESMOS registros do nível - ativos, complementos, benchmarks e fatores
  ativos -, então nível e avisos sempre concordam; benchmarks e fatores aparecem como
  `benchmark:CODE` / `factor:CODE`):
  - `license`;
  - `yahoo_survivorship_unverified`;
  - `yahoo_identity_not_pit`;
  - `yahoo_retroactive_adjustment` (info);
  - `universe_dynamic_yahoo`: aviso **forte**, emitido sempre que um universo `dynamic` ou `membership`
    tem candidatos do Yahoo. Isso vale mesmo com deslistados ou com período menor que 3 anos.
  - O aviso `universe_survivorship` continua com a regra de antes (≥ 3 anos e nenhum candidato
    deslistado).
- **Nada é bloqueado e nenhum número muda:**
  - O nível é calculado do que o run já registrou.
  - NAV, ordens, trades e `dataset_hash` são idênticos aos de antes da política, e não houve mudança na
    versão da engine.
  - Backtests antigos sem o campo recebem um nível derivado na leitura (`derived: true`). O provider de
    um benchmark ativo (não registrado antes de 2026-10-09) e os fatores de risco (não registrados
    antes de `data_snapshot.risk_factors`) são resolvidos pelo snapshot de dataset do experimento que
    rodou o backtest; senão, pelo banco hoje; senão contam como `provider_unknown` (exploratório).
- **Walk-forward:** o resultado traz `data_tier`, a união dos níveis dos runs fora da amostra e estáticos
  de cada fold.

Um resultado `exploratory` serve para estudo interno. Não deve ser apresentado como evidência
institucional, e os dados brutos não são redistribuídos.

## 9b-2. Compatibilidade de portfólio misto (bloco 15)

`tests/integration/test_mixed_portfolio_compatibility.py` é um teste documentado que a LMF pode
rodar localmente. Com o banco no ar (`docker compose up -d db`), a partir de `backend/`:

```bash
uv run pytest tests/integration/test_mixed_portfolio_compatibility.py -v
```

O teste roda um backtest em BRL com ação B3 (proventos pagos em caixa), ação dos EUA, cripto 24/7 e
futuro contínuo em USD, com comissão, taxa fixa por ordem e slippage. Em **todas as barras**, verifica:

| # | Invariante |
|---|---|
| I1 | Δpatrimônio = Σ P&L por ativo + juros + financiamento + aluguel − custos |
| I2 | Δcaixa refeito só a partir das ordens: ações e cripto pagam/recebem quantidade × preço + comissão; futuros só mexem no caixa por custos e pelo ajuste liquidado; proventos e juros entram em caixa |
| I3 | patrimônio − caixa = valor de mercado das posições que não são futuros (o nocional do futuro está nos pesos, não no caixa) |
| I4 | custos de cada barra = comissões + slippage das ordens (rolagens incluídas) |
| I5 | preço de referência da ação americana = fechamento em USD × PTAX do dia |
| I6 | P&L do futuro num dia sem negociação = contratos × Δpreço em USD × 1000 × PTAX do dia (sem câmbio sobre o nocional) |
| I7 | anualização 365 (há listing 24/7) |
| I8 | P&L dos trades de futuro = ajuste liquidado − custos |

Os dados são sintéticos, criados numa transação desfeita ao final. Nada é baixado e nada fica no
banco. O I6 falha com a regra da engine 0.6.0 (verificado).

## 9c. Análise de sensibilidade

`POST /research/sensitivity` roda o backtest base numa grade de 1 ou 2 parâmetros da estratégia
(máx. 400 combinações). O objetivo é **verificar estabilidade**, não escolher o melhor parâmetro.

- Cada célula é **idêntica a um backtest avulso** com aqueles parâmetros: os dados são
  carregados uma vez com o maior aquecimento da grade e recortados, em cada célula, para o
  aquecimento que ela teria sozinha (estratégias com estado — RSI de Wilder, histerese —
  dependem do histórico visto). Um teste automatizado verifica essa equivalência.
- Combinações inválidas (ex.: rápida ≥ lenta) são registradas com a mensagem de erro, sem
  interromper o estudo.

| Diagnóstico | Regra de alerta |
|---|---|
| Pico isolado | (vizinhos/melhor < 0,5 **e** melhor − média dos vizinhos > 0,2 de Sharpe) ou melhor − mediana > 0,5 |
| Maioria negativa | < 50% das combinações com Sharpe > 0 |
| Ranking instável | correlação de Spearman entre Sharpe IS e OOS < 0,3 (requer `out_of_sample_start`) |
| Viés de seleção | sempre informado: o melhor de N é uma estimativa otimista |

Exemplo real (PETR4, SMA rápida {10..40} × lenta {50..200}, 2015–2025, OOS desde 2022): a melhor
combinação in-sample (10/50, Sharpe 0,51) ficou em 15º de 16 fora da amostra (−0,30); Spearman
IS×OOS = −0,39.

### Viés de seleção quantificado (`research/overfitting.py`)

- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014) da melhor célula: probabilidade de o
  Sharpe verdadeiro superar o máximo esperado de N tentativas sem habilidade,
  SR₀ = √V·[(1−γ)·z(1−1/N) + γ·z(1−1/(N·e))], corrigido por assimetria e curtose dos retornos.
  É calculado com N = células do estudo e com N **acumulado**, que soma todas as combinações já
  testadas em estudos salvos da mesma estratégia, ativos e frequência (o que conta são as
  tentativas, não só as do último estudo). DSR acumulado < 95% → aviso.
- **PBO via CSCV** (Bailey, Borwein, López de Prado & Zhu, 2016): a matriz T × N de retornos em
  excesso das células é dividida em até 16 blocos; em cada uma das C(16,8) = 12 870 divisões
  IS/OOS, localiza-se o vencedor IS no ranking OOS. PBO = fração em que ele fica na metade de
  baixo. PBO ≥ 50% → aviso.
- Testes: ruído puro dá PBO ≈ 0,5; uma configuração com retorno real dá PBO < 5%; o DSR cai
  quando N cresce.
- O walk-forward reporta as tentativas do estudo (janelas × combinações) e as anteriores.

## 9d. Walk-forward

`POST /research/walk-forward` divide o período em janelas de **treino** (`train_months`) e
**teste** (`test_months`) consecutivas e sem sobreposição. Em cada janela de treino a grade de
parâmetros é avaliada (mesma mecânica da sensibilidade) e o melhor conjunto pela métrica escolhida
é aplicado **somente** na janela de teste seguinte. As janelas de teste encadeadas formam uma
série inteiramente fora da amostra.

- `rolling`: treino de tamanho fixo que avança; `anchored`: treino sempre desde o início.
- Cada janela de teste começa em caixa e paga os custos de entrada (reotimização realista);
  histórico anterior ao teste pode ser usado para aquecimento (é passado).
- A mesma série é recalculada com os **parâmetros fixos do backtest base**, para mostrar se
  reotimizar ajuda.
- **Eficiência walk-forward** = Sharpe OOS encadeado ÷ média do Sharpe in-sample dos parâmetros
  escolhidos. Alertas: eficiência < 0,5; Sharpe IS médio ≤ 0; parâmetros trocados em mais de
  metade das transições; menos de 3 janelas. Limite: 600 backtests por estudo.

Exemplo real (PETR4, SMA, treino 36m / teste 12m, 2015–2025): Sharpe IS médio 0,68, OOS
encadeado −0,07 (eficiência −0,10); parâmetros trocados em 6 de 7 transições; reotimizar teve
CAGR OOS de 1,6% contra 4,1% com o 20/50 fixo.

## 9e. Monte Carlo

`POST /research/monte-carlo` reamostra um backtest salvo:

| Método | O que reamostra | Observação |
|---|---|---|
| `bootstrap` | retornos por barra, i.i.d. | ignora agrupamento de volatilidade; tende a subestimar drawdowns |
| `block_bootstrap` | blocos circulares de `block_size` barras | preserva dependência de curto prazo (padrão) |
| `trade_bootstrap` | P&L dos trades fechados, com reposição | caminho aditivo: capital + P&L acumulado (sem composição) |
| `trade_shuffle` | ordem dos trades | resultado final fixo por construção; só o caminho varia |

Saídas: percentis 5/25/50/75/95 de CAGR (métodos de retornos: `final^(ppy/n) − 1`), retorno total
e drawdown máximo; P(perda) = P(valor final < inicial); P(drawdown pior que cada limiar); faixas de
percentis do caminho (até 1.000 caminhos). **A semente é sempre registrada**; se omitida, uma é
sorteada e gravada, então todo estudo pode ser reproduzido.

Em **experimentos** o leque de caminhos é gravado à parte, em `results.display.monte_carlo_fan` (desde 2026-10-15):
fica fora do registro comparado na reprodução (`services.experiments.compared_results`), então o veredito nunca
depende dele; experimentos anteriores não o têm.

Exemplo real (Buy & Hold PETR4 2015–2025, 5.000 simulações, semente 2026): CAGR mediano 26,3%
(realizado 26,1%); p5 do drawdown −90,4% no bootstrap em blocos contra −86,3% no i.i.d.;
P(drawdown > 50%) ≈ 92%.

## 10. Limitações conhecidas

- **Survivorship bias**: o Yahoo não cobre ativos deslistados; os ativos são escolhidos hoje.
- **Yahoo Finance** é uma API não oficial (pode mudar/limitar; termos restritos a uso pessoal).
- Câmbio: benchmarks de taxa (CDI etc.) não são convertidos entre moedas; cruzamentos com KRW
  combinam fixings de horários diferentes (registrado).
- Sem lote-padrão (a plataforma não tem dado de lote); impostos apenas como estimativa (`tax_model`); aluguel e spread de
  financiamento são dados informados pelo usuário (padrão zero, com aviso).
- Capacidade (`rules_v11`): o limite de participação é por ordem contra o ADV histórico; sem livro de ofertas, sem impacto de
  mercado modelado no preço, sem fila para a sobra; ativos sem volume utilizável ficam isentos (com aviso).
- Curvas do Tesouro Direto têm poucos vértices; não há curva DI futuro integrada.
- Pregões complementados por uma fonte secundária (ver DATA_MODEL "Um ativo, várias fontes")
  não têm proventos nesses dias; sempre há aviso e o `dataset_hash` reflete os dados usados.
- Barras 1w/1mo são reamostradas do diário; 4h do 1h (âncora à meia-noite UTC).
- Intraday no Yahoo: ~30 dias (1m), ~60 dias (5–30m), ~730 dias (1h).
- Proventos são reinvestidos na data-ex (não na data de pagamento).
- **Slippage do lado favorável numa ordem minúscula — SÓ em runs `rules_v0..v10` (achado B4.2a, confirmado pela auditoria;
  corrigido para runs novos em `rules_v11` / engine 0.17.0, §2 "Lado do slippage e dimensionamento"; os runs, reprises, replays e
  contas de paper gravados sob `rules_v10` ou anteriores mantêm este comportamento, de propósito, para reproduzir bit a bit).** O
  que acontece nesses runs (`backtest/engine.py`, passo 2 "execute pending orders", e
  `paper/broker.py`, a mesma lógica): o **lado** do slippage é escolhido pelo valor-alvo contra a posição avaliada ao preço de
  **referência** (`side = +1` se alvo − q·ref·mult > 0), o preço executado é `fill = ref·(1 + s·side)` e a **quantidade** é calculada
  ao preço **executado** (`Δq = alvo / fill − q`). Quando o alvo está entre o valor da posição a `ref` e esse valor ×(1 + s) (ou o
  simétrico na venda), `Δq` sai com o sinal oposto ao lado: a ordem é executada do lado **favorável** da referência (vende acima /
  compra abaixo dela) e o patrimônio **ganha** `|Δq|·ref·s` em vez de pagar. Limite: `|Δq|·ref ≤ s·V/(1+s)` (V = valor da posição ao
  preço de referência), então o ganho indevido por ordem é ≤ `s²·V` (contra a mesma ordem pagando slippage, a diferença é o dobro).
  O registro da ordem (`backtest_orders.slippage_cost` = |Δq|·ref·s·mult, e a métrica `total_slippage`) conta o valor como **pago**;
  o custo de negociação do motor por barra (`trading_costs`, base do relatório de risco) usa o valor **efetivo** com sinal.
  Magnitudes medidas: run alavancado com vendas a descoberto do mundo multiativo de teste (SMA 5/20 com short, min_variance,
  rebalance mensal, slippage 0,05%): 3 de 409 ordens, slippage registrado − efetivo = 0,37 (moeda da carteira); run de
  rebalanceamento diário da auditoria (equal_weight diário, slippage 0,2%): 35 de 1.159 ordens, 27,70, otimismo até 3,7e-5 do
  patrimônio final. O paper trading reproduz o backtest (mesma escolha de lado e de quantidade; o `slippage_cost` do fill também é
  o valor absoluto), então a paridade engine/paper se mantém. `GET /backtests/{id}/costs` mostra o efeito: o bloco `effective`
  (`slippage` efetivo, `orders_filled_better_than_reference`) e o cost drag calculado sobre o custo efetivo; nenhum número gravado
  muda.
