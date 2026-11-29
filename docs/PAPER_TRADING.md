# Paper trading (B6)

Camada desacoplada do backtest histórico, **sem corretora real**:

```
Sinal → Alvo de carteira → Ordem → Paper broker → Fill → Posição → Estado da carteira
```

| Peça | Código |
|---|---|
| Sinal e alvo | `BacktestRunner.prepare` — o mesmo carregamento de dados, estratégia, universo e alocador do backtest, avaliado no fechamento de cada pregão |
| Ordens, fills, posições, caixa, P&L | `paper/broker.py` (puro, orientado a eventos) |
| Conta, log, projeções, reconciliação | `services/paper.py`; tabelas `paper_accounts`, `paper_events`, `paper_orders`, `paper_fills`, `paper_nav` |
| API / job / tela | `/paper/*`, job `paper_advance`, menu **Paper Trading** |

## Conta

Criada a partir de uma configuração de backtest (`start_date` = primeiro pregão negociado). A conta
guarda **ações reais**: preço efetivamente negociado no dia (o ajuste retroativo de splits do provider é
desfeito), o split multiplica a quantidade na barra em que vale, e o provento cai no caixa na data-ex
para a quantidade detida no fechamento anterior. Por isso a configuração precisa usar
`price_adjustment = cash_income`. Sem venda a descoberto manual. Desde P7 a conta aceita também renda fixa (Tesouro
Direto, títulos marcados a modelo, ativos sintéticos de taxa), contratos futuros e ativos em outra moeda (modelo
`multi_asset_v1`, seção abaixo).

## Um pregão (`process_bar` + `decide`)

1. Carry de (t−1, t]: caixa positivo rende a taxa livre de risco (proceeds de short só `short_rebate`),
   caixa negativo paga financiamento, short paga aluguel.
2. Eventos corporativos: split (quantidade × razão), provento (caixa += quantidade × valor por ação).
3. Execução das ordens decididas **em barra anterior**, vendas primeiro: abertura (`next_open`) ou
   fechamento (`next_close`), ou o ask/bid publicado; slippage contra o investidor; comissão = taxa ×
   notional + taxa fixa. Ordens da estratégia são **ordens de valor-alvo** dimensionadas no preço de
   execução (ações inteiras ou frações); compras são cortadas ao caixa disponível sem alavancagem.
   Ordens manuais: quantidade, a mercado ou limitadas (executam se a faixa do pregão alcança o limite,
   ao melhor entre abertura e limite; DAY expira no fim do pregão, GTC permanece). Ativo sem barra no
   pregão: a ordem espera a próxima barra dele.
4. Marcação no fechamento (último fechamento conhecido para ativo sem barra).
5. Decisão no fechamento: pesos-alvo → valores-alvo × patrimônio; ordem quando o alvo muda, quando o
   desvio passa de `rebalance_threshold`, ou — com `full_rebalance_on_change` / nas datas do calendário
   do alocador e de mudança do universo — para trazer todas as posições ao alvo (desvios < 0,1% do
   patrimônio ignorados). Uma nova decisão substitui a ordem da estratégia ainda pendente no ativo.
   B4.2b (opt-in): calendário do alocador também `S` (semestral) / `A` (anual) — vem do mesmo `prepare` do backtest; com
   `portfolio.drift_band` o calendário não força rebalanceamento e a carteira inteira volta ao alvo quando um peso (banda
   relativa) ou a soma de um grupo de `constraints.groups` (banda por grupo) sai da banda no fechamento — a MESMA função
   `portfolio.bands.breach` que a engine chama; o evento `decision` dessa barra traz `band_breach: true`. Paridade verificada em
   `tests/unit/test_portfolio_bands.py` (broker × engine, ações inteiras e frações) e `tests/integration/test_portfolio_bands_runs.py`
   (reconciliação "paper = backtest").

São as regras da engine (`backtest/engine.py`), implementadas de forma incremental.

**Regras de execução da conta (B4.2c, `rules_v11`, engine 0.17.0).** Contas NOVAS gravam `execution_rules: "rules_v11"` no evento
`account_created` e seguem a regra do lado do slippage do motor (`Settings.slippage_side = "sized_side_v1"`): uma ordem de valor-alvo
cuja quantidade dimensionada no preço com slippage tem o sinal oposto ao lado escolhido pela referência NÃO é enviada — evento
`order_done` com motivo `side not defined after slippage (rules_v11)` (BACKTEST_METHODOLOGY §2). Contas existentes mantêm as regras
gravadas (`rules_v0..v10`: o caminho de b6f9b1f, inalterado; prova diferencial em `tests/unit/test_rules_v11_engine.py`). O limite de
participação no volume (`liquidity`) **não** é suportado: a criação da conta é recusada (422).

## Multiativo (P7, modelo `multi_asset_v1`)

Uma conta NOVA cujo ativo não é uma ação / ETF / fundo na moeda da conta grava `"paper_model": "multi_asset_v1"` no evento
`account_created` (append-only; sem migração). Ausente = `equity_v0`: o caminho original (`process_bar` / `decide`), byte a
byte - toda conta criada antes de P7 e toda conta só de ações na moeda da conta. Contas `multi_asset_v1` usam
`broker.process_bar_multi` / `decide_multi`, na ordem de passos da engine:

| Tipo | Como é marcado e executado (as regras da engine) |
|---|---|
| Ativo em outra moeda | as barras são os arrays que a engine recebe (`_multi_bars`): fechamento, proventos e bid/ask convertidos na fixing <= barra; abertura (`next_open`) na fixing anterior à barra; divididos pela escala de ações da engine (unidades reais; o split multiplica a quantidade) |
| Renda fixa (Tesouro Direto, modelo, sintético "IPCA + x% a.a.") | marcada pela série da plataforma (PU / modelo / acúmulo); com cotações executáveis compra no PU Compra (ask) e vende no PU Venda (bid); cupom = evento `coupon` na data-ex; resgate no pregão do vencimento (`redemption`, motivo `maturity`): caixa += quantidade x fechamento, ordens pendentes canceladas, sem negociação depois |
| Contrato futuro | quantidade em contratos, exposição = contratos x preço x multiplicador; ajuste diário (`variation_margin`) na moeda do contrato convertido na fixing do dia; um fill liquida os contratos abertos no preço de referência e move o caixa só pelos custos; liquidação final no pregão da `last_trade_date` dos termos (`redemption`, motivo `last_trade_date`) - ver "Fim de um contrato" |
| Margem | `maintenance_margin` / patrimônio <= 0: evento `halted`, ordens `forced` zeram tudo no pregão seguinte (sem corte por caixa) e não há mais decisões (a regra da engine); a liquidação não pode ser cancelada (`paper_forced_order`) e a conta não aceita ordens (`paper_halted`) |
| Ordem manual | limitada a `max_leverage` x patrimônio (depois dos custos dela) de exposição bruta - nocional em futuros -, cortada (`cash_limited.reason = "max_leverage"`) ou rejeitada (`paper_manual_leverage`); quantidade inteira quando a conta não opera frações (`paper_manual_fraction`) |

**Fim de um contrato (P7 v2, auditoria H1 / M3).** O backtest só converte um contrato que o cadastro registra como deslistado
(`delisted_at`, ou inativo): no INÍCIO do seu último pregão (ordens pendentes canceladas). Um contrato cadastrado antes de vencer
não tem `delisted_at`: o backtest ainda EXECUTA ordens pendentes na `last_trade_date` e nunca o liquida - depois dela fica uma
quantidade morta, marcada no último preço, sem ajuste e sem efeito no patrimônio. O paper segue isso onde é honesto: contrato
deslistado no cadastro -> liquidado no início do pregão da `last_trade_date` (instrumento `settlement: "start_of_bar"`);
não deslistado -> as ordens daquele pregão executam, o fechamento faz o ajuste e então o contrato é liquidado (valor 0, o ajuste
já parou ali; `settlement: "after_close"`). Patrimônio, caixa, ordens e custos = backtest em todo pregão, antes e depois do
vencimento; as posições também, exceto a quantidade morta do backtest depois do vencimento (o paper mostra 0). O que não dá para
igualar sem reproduzir o defeito é RECUSADO: `maintenance_margin` com um contrato não deslistado que vence dentro da conta (o
backtest manteria o nocional morto no teste de margem): `paper_futures_unsettled_margin`. Sem barra do contrato na
`last_trade_date` (os outros ativos negociam): liquidado nesse pregão (ou no primeiro depois) pelo último fechamento, sem novo
ajuste (`redemption` com `stale_price: true`) - nunca bloqueia a conta; igual ao backtest para contrato não deslistado; para
contrato deslistado o backtest converte já no último pregão COM dado (diferença só se havia ordem pendente para esse pregão).

**Título com vencimento sem pregão (auditoria M4).** O backtest só resgata no pregão DATADO do vencimento (Tesouro: 1º de janeiro,
15/05 ou 15/08 num fim de semana não são pregões) e senão avisa `redemption_missing`; o paper faz o mesmo (paper = backtest) e diz:
evento `redemption_missing` no primeiro pregão depois do vencimento, instrumento `matured_unredeemed` no detalhe da conta,
posição marcada no último preço, sem novas ordens (`paper_matured`). O resgate no pregão seguinte muda resultados do backtest:
fica para `rules_v12`.

**Contas `rules_v12` (toda conta NOVA desde a engine 0.18.0; V12).** As contas existentes mantêm suas regras e o comportamento
acima. Numa conta `rules_v12`: (1) TODO contrato futuro é liquidado ao fechamento do pregão da sua `last_trade_date`, DEPOIS das
ordens desse pregão e do ajuste diário (`settlement: "after_close"`; auditoria V12 M1: sem look-ahead no caixa da abertura) ou, sem
barra dele ali, no início do primeiro pregão seguinte ao último fechamento (`stale_price: true`, ajuste 0) - exatamente como o
backtest `rules_v12` (`last_trade_date_v1`), deslistado ou não no cadastro;
por isso `paper_futures_unsettled_margin` e `paper_futures_delisting_zero` NÃO se aplicam a contas `rules_v12` (o backtest não tem
mais nocional morto nem liquida contrato a 0); (2) um título cujo vencimento não tem barra é resgatado no primeiro pregão >= o
vencimento pelo valor devido (face + cupom final de um título PU prefixado na moeda da conta: `backtest.maturity`), evento
`redemption` com `late: true`; `redemption_missing` / `matured_unredeemed` / `paper_matured` só quando o valor devido não está nos
dados (indexado / VNA, sintético, outra moeda) - como o backtest. Paper = backtest provado: 32 mundos aleatórios no teste unitário
(tests/unit/test_rules_v12_lifecycle.py) e a conta mista com margem de manutenção, `delisting_value = "zero"`, contrato não
deslistado e LTN vencendo num sábado, avançada dia a dia (tests/integration/test_rules_v12_runs.py: diferença relativa máxima do
patrimônio 3,4e-16 em 338 pregões).

Recusado (422; a mensagem começa por um código estável `<código>: ...` que a tela traduz):
- `paper_continuous_futures` - futuros contínuos: o broker não implementa rolagens (fechar o contrato vigente e abrir o próximo no
  fechamento, com a marcação passando ao próximo contrato). Com `rules_v12` o prazo de rolagem do backtest vem do calendário da
  bolsa (final no limite ao vivo), mas o lado do paper não foi implementado nem provado: recusa mantida;
- `paper_execution_delay` (V12) - `execution_delay`: o paper executa na barra seguinte (T+1) e não reproduziria o backtest com
  atraso;
- `paper_bands_redeemable` - bandas de desvio com um ativo resgatado dentro da conta (a engine tira da banda o ativo resgatado na
  barra seguinte, que o paper não conhece de antemão). Se o ativo só se tornar resgatável depois da criação (termos cadastrados
  depois), o avanço registra UMA vez o evento `not_reconcilable` (código `paper_bands_redeemable`) e segue - nunca bloqueia;
- `paper_futures_delisting_zero` - contrato futuro com `delisting_value = "zero"` (o backtest liquidaria o contrato a preço 0) -
  só contas `rules_v11` (nenhuma conta nova);
- `paper_futures_unsettled_margin` - acima - só contas `rules_v11` (nenhuma conta nova);
- contrato sem termos (multiplicador); contrato com barras depois da `last_trade_date` (no avanço);
- ordem manual: `paper_redeemed`, `paper_matured`, `paper_halted`, `paper_manual_fraction`; cancelar liquidação forçada:
  `paper_forced_order`.

Proventos de um ativo classificado como renda fixa só pelo `asset_class` (não `BOND`): seguem o plano de pagamento que o serviço
fornece, como a engine (auditoria L2).

**Rollback (auditoria L3).** Depois que existir uma conta `multi_asset_v1`, o código ANTERIOR a P7 não consegue listar contas
(`GET /paper/accounts`: o estado salvo tem campos novos - `futures`, `basis`, `redeemed`, `matured`, `halted` - que o `State`
antigo não aceita). Mudança só para frente: para voltar a imagem antiga, apagar antes essas contas (ou restaurar o backup).

**Avanço em etapas (auditoria L4, pré-existente).** O juro do caixa de cada etapa usa a série livre de risco recortada naquele
avanço: contas avançadas em etapas diferentes podem diferir nos últimos bits (patrimônio igual a ~1e-16); ambas reconciliam
com o backtest.

Paridade: `tests/unit/test_paper_broker_multi_asset.py` (24 mundos aleatórios com ação em BRL, ação em USD, título com bid/ask,
cupons e vencimento, futuro x50 em USD com vencimento; splits, proventos, short, alavancagem, financiamento, aluguel,
margem de manutenção; frações e ações inteiras; next_open / next_close: patrimônio, caixa, quantidades e custos = engine a
1e-9 relativo; mundo à mão do ajuste diário em outra moeda e do título; reinício no meio do histórico = avanço único;
log -> livro) e `tests/integration/test_paper_multi_asset.py` (conta mista B3 + EUA + Tesouro IPCA+ + futuro, avançada em
etapas e dia a dia em torno do vencimento do contrato e do título, contra a conta avançada de uma vez e contra o backtest:
diferença relativa máxima do patrimônio 4,9e-16; reconciliação ok).

## Avanço, log e idempotência

`POST /paper/accounts/{id}/advance` (ou job `paper_advance`) processa todos os pregões **completos**
(até ontem) depois do último processado. Toda mudança de estado é um evento em `paper_events`
(`seq` contínuo, append-only): `order_created`, `fill`, `order_expired|rejected|cancelled|replaced|done`,
`dividend`, `split`, `interest`, `financing`, `borrow_fee`, `mark`, `decision`, `targets_scaled`,
`data_warnings`, `status`, `account_created`. Ordens, fills e NAV diário são projeções desse log; o
estado do broker é salvo na conta. Rodar de novo sem pregão novo não faz nada. Decisões registradas
não são refeitas: uma revisão posterior dos dados não reescreve o passado (a reconciliação a aponta).

## Reconciliação (`POST /paper/accounts/{id}/reconcile`)

| Verificação | O quê |
|---|---|
| event sequence | `seq` contínuo 1..n |
| book = event log | caixa e quantidades reconstruídos só a partir dos eventos = estado salvo |
| NAV identity | cada NAV diário = caixa + quantidades × fechamentos usados |
| paper = backtest | backtest da mesma configuração no mesmo período: patrimônio dia a dia (tolerância relativa 1e-6); divergência é explicada — ordens manuais (esperada, a partir da 1ª) ou revisão de dados |
| fill prices vs stored data | preço de referência de cada fill vs o dado armazenado hoje (revisões) |

## Testes e resultados

* `tests/unit/test_paper_broker.py`: o broker incremental é alimentado com os mesmos dados da engine
  em lote (split 2:1, proventos, juros, custos, taxa fixa, ações inteiras e frações, limiar de desvio)
  e produz o **mesmo patrimônio barra a barra** (1e-10) e o mesmo número de ordens; ordens limitadas
  DAY/GTC; nenhuma ordem executa na barra da decisão; caixa respeitado.
* `tests/integration/test_paper_trading.py`: avanço em etapas = avanço único; reconciliação completa
  (incl. paper = backtest) com split real de quantidade; ordens manuais e cancelamento, com a
  reconciliação apontando a causa da divergência.
* Dados reais (PETR4, VALE3, WEGE3, BBAS3, BOVA11; SMA 10/40, equal weight mensal; 04/05–23/09/2026,
  dois avanços): 101 pregões, 39 execuções, todas as verificações ok, paper = backtest com diferença
  relativa máxima de 1,5e-16.

## Limitações

Sem corretora real; execução simulada no preço de abertura/fechamento do pregão (sem livro de
ofertas, sem participação no volume — `liquidity` é recusado —, lote padrão 1 ação); dados diários (sem intradiário); futuros
contínuos recusados (P7); margem/liquidação forçada só em contas `multi_asset_v1`; ação deslistada não é convertida em caixa
(o backtest converte na última barra); venda a descoberto manual proibida; um pregão só é processado depois de completo (dado do dia
seguinte), e o último pregão do Yahoo pode ser revisado.
