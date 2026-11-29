# Renda fixa

Código: `backend/src/lmf_quant/fixed_income/` (calendar, pricing, instruments, sync, service,
curves). API: `/fixed-income`, `/yield-curves`.

## Modelo

| Tabela | Conteúdo |
|---|---|
| `fixed_income_instruments` | termos: tipo, categoria, país, ISIN, emissor, emissão, vencimento, face, cupom, frequência, indexador, spread, day count, base de cotação, pricing suportado, notas |
| `cash_flows` | cronograma gerado dos termos (cupom/principal, valor, base, `engine_version`) |
| `fixed_income_quotes` | cotações publicadas: taxa e preço bid/ask, preço de referência, provider, `retrieved_at` |

Cada título também é um `asset` (classe `fixed_income`). Os campos `metadata` do ativo guardam:
- `price_basis` (preço sujo no Brasil);
- `executable_quotes`;
- `schedule_start` e `schedule_start_rule`.

**Início do cronograma armazenado:**
1. Data de emissão, se houver.
2. Senão, a 1ª cotação publicada (Tesouro, cuja emissão não consta do dataset).
3. Senão, a data de cadastro.

## Títulos do Tesouro Direto

| Título | Tipo | Fluxos |
|---|---|---|
| Tesouro Prefixado (LTN) | zero cupom, PU | R$ 1000 no vencimento |
| Prefixado c/ juros (NTN-F) | 10% a.a., semestral | cupom R$ 1000 × (1,10^0,5 − 1) |
| IPCA+ (NTN-B Principal) | zero cupom sobre VNA | cotação em % do VNA |
| IPCA+ c/ juros (NTN-B) | 6% a.a., semestral | cupom (1,06^0,5 − 1) × VNA |
| Selic (LFT) | zero cupom sobre VNA | cotação em % do VNA |
| IGPM+ (NTN-C), Educa+, Renda+ | — | armazenados; **pricing não suportado** (termos/fluxos não verificados) |

Os cupons usam taxa efetiva exata por período, **sem truncamento**. As regras de truncamento
não foram verificadas, por isso não são aplicadas.

### Convenções verificadas empiricamente (histórico oficial completo)

- **Liquidação:** o valor por trás da cotação é o de liquidação (preço cotado na data D, liquidado na data de liquidação).
  - Até 2021-09-10: D+1 no calendário B3 (que fecha em feriados de São Paulo).
  - A partir de 2021-09-13: D+0. Data **inferida** dos dados.
- **Calendário nacional point-in-time:** 20 de novembro é feriado apenas para datas de avaliação a partir de
  2023-12-22 (Lei 14.759).
- **Precisão:** 99,5% dos PUs de LTN e 99,2% dos de NTN-F são reproduzidos com erro de até R$ 0,02.
- **VNA implícito (NTN-B):** consistente entre os títulos da família; 0,5% das datas têm outlier.
- **LFT:** a taxa publicada com 2 casas explica a dispersão (~2,5e-4).
- **Marcação = PU Venda.** O "PU Base" antes de set/2021 é o PU Venda do dia útil anterior.
- **Datas-ex dos cupons são determinadas pelos preços oficiais:** o título é reprecificado com e sem o
  cupom à taxa oficial.
  - Resultado: 113 de 114 datas decididas pelos preços, 1 pela regra de fallback (liquidação ≥ data do cupom).
  - A convenção de corte mudou ao longo do tempo.
  - Cada decisão fica em `ex_date_log`.

### Barras geradas (para o backtest)

- **Preços:** `open = high = low = close = PU Venda`, com `bid = PU Venda` e `ask = PU Compra`.
- **Dividendos:** o cupom em R$ na data-ex.
- **Barra final:** no vencimento, com o valor de resgate — R$ 1000, ou o VNA da família naquela data.
  Se nenhum título da família for cotado nesse dia, a barra é omitida (DATA NOT AVAILABLE).

## Precificação (`pricing.py`)

`FlowSet(times, amounts, compounding, frequency)`:
- **Brasil:** exponencial, dias úteis/252 — `P = Σ CF / (1 + y)^(du/252)`.
- **EUA:** periódica semestral, ACT/ACT — `P = Σ CF / (1 + y/2)^(w + k)`.

Medidas:
- **Preço ↔ taxa:** solver de Newton com bracketing (sem SciPy).
- **Juros acumulados, preço limpo e sujo.**
- **Duration** de Macaulay e modificada.
- **Convexidade.**
- **DV01.**
- **Cenários ±25/50/100 bp** com reprecificação completa e a estimativa por duration + convexidade ao lado.

A duration de key-rate ainda não está implementada.

Cadastro manual (`POST /fixed-income`):
- Instrumentos prefixados (CDB, LCI, LCA, debênture, bond corporativo, Treasury) a partir dos termos.
- Não há dado de mercado anexado.
- A calculadora (`POST /fixed-income/{symbol}/price`) aceita taxa **ou** preço.

## Risco de taxa de uma carteira (B4)

`risk/fixed_income.py`, reaproveitando `pricing.py` (duration, modificada, convexidade, DV01 de
cada título à taxa publicada — taxa de compra/`bid_rate` da última cotação até a data) e
`zero_curve.py`:

- **Agregados** ponderados por valor de mercado (duration, modificada, convexidade) e aditivos
  (DV01 = VM × D_mod × 1e-4). Totais **e por base de taxa** (nominal, real, spread sobre Selic):
  somar DV01 nominal com DV01 de spread da LFT mistura riscos diferentes, por isso ambos aparecem.
- **Key rate durations**: o título é precificado na curva zero (BR_PRE para prefixados, BR_REAL
  para IPCA) + o Z-spread que reproduz o preço à taxa publicada; as taxas zero são deslocadas
  em ±1 bp com pesos triangulares nos vértices-chave 6M, 1A, 2A, 3A, 5A, 10A, 20A (126 … 5040
  dias úteis; planos antes do primeiro e depois do último). Σ h_k = 1, logo Σ KRD = duration
  efetiva (paralela) — testado. Numa curva plana a duration efetiva é a duration modificada.
- **Exposição à curva**: VM × KRD_k × 1e-4 por vértice, somada **por curva** (nominal e real nunca
  são somadas).
- LFT (Selic): sem curva — `key_rates = null` com o motivo; suas durations são em relação ao
  spread. Sem cotação até a data: `DATA NOT AVAILABLE`, título excluído e fração coberta
  reportada. Fluxos além do último vértice: não extrapola (motivo reportado).

## Curva → precificação → marcação (fecha a cadeia)

| Elo | Implementação |
|---|---|
| Precificação pela curva | `fixed_income/zero_curve.py`: fluxos descontados pela curva zero (flat-forward, ponta curta plana, sem extrapolação longa) + Z-spread. `POST /fixed-income/{symbol}/curve-price`; o detalhe do título mostra o preço pela curva e o Z-spread do preço publicado. |
| VNA oficial | `fixed_income/vna.py`. **NTN-B:** 1000 em 15/07/2000 × IPCA mensal (SGS 433) a cada dia 15; bate com o VNA implícito nos preços com erro ~1,6e-5. **LFT:** 1000 em 01/07/2000 × Selic diária (SGS 11); erro de 3e-6 a 6e-5. Entre dias 15 a projeção pró-rata do IPCA (ANBIMA) não é uma série disponível: o valor é o do último dia 15, com o pró-rata marcado como DATA NOT AVAILABLE, e a API mostra a projeção de IPCA implícita no preço do Tesouro. Usar o último IPCA realizado como projeção foi testado e rejeitado: errou 0,1% em 18/09/2026. |
| Marcação por modelo | `fixed_income/marking.py`, para títulos **sem cotação** (CDB, LCI, LCA, debênture prefixados; CDI/IPCA+: seção "Títulos sintéticos"). Com `issue_date` e `issue_yield_pct`: s₀ = Z-spread que reproduz, na curva da emissão, o preço da taxa contratada. Preço diário = fluxos restantes na curva do dia + s₀; cupons como proventos; barra final no vencimento. Provider `model`, linhagem na ingestão, remarcado quando as curvas são reconstruídas. Carregado até o vencimento, rende exatamente a taxa contratada. |
| Backtest / portfólio | Títulos marcados por modelo entram como qualquer ativo; o resultado avisa que são **preços de modelo** (spread de crédito constante, sem liquidez). |

Ainda não suportado (DATA NOT AVAILABLE): marcação **a mercado** (curva + spread) de títulos IPCA/Selic privados e
de Treasuries (a curva par dos EUA não é convertida em curva zero). Títulos privados CDI e IPCA+ podem ser
cadastrados como **sintéticos** (acúmulo do índice, seção abaixo).

## Títulos sintéticos pós-fixados (CDI e IPCA+)

Código: `fixed_income/synthetic.py` (funções puras), `fixed_income/marking.py::mark_indexed` (gravação),
`POST /fixed-income` com `indexer` = `CDI` ou `IPCA`. No frontend: *Dados de mercado → Renda fixa → Cadastrar título*,
campo **Indexador** (Prefixado | CDI | IPCA+), com prévia do rótulo da taxa.

**O que é.** Um contrato registrado pelos termos, **não um título negociado**: o valor diário é o acúmulo contratual
do índice publicado ("marcação na curva do papel"), sem preço de mercado. Premissas (na API em `model.assumptions`
e no aviso `synthetic_fixed_income` do backtest):
- sem impostos nem taxas, salvo os modelados no backtest (`tax_model`, `commission`);
- liquidez infinita ao valor acumulado; sem evento de crédito;
- **bullet**: principal + juros só no vencimento. Cupons periódicos **não** são suportados (o modelo de cupons do
  `instruments.py` é de fluxos fixos; um cupom pós-fixado exigiria reiniciar o acúmulo em cada data de pagamento) - a
  API recusa `coupon_rate` em CDI/IPCA;
- sem marcação a mercado: a série IPCA+ não tem risco de juro real (duration), a de CDI não tem risco de spread.
  `pricing_supported = false` (sem calculadora taxa ↔ preço, sem duration/DV01; o risco de taxa de carteira os exclui).

**Contratos** (face F, emissão I, data d):

| Indexador | Rótulo | Valor |
|---|---|---|
| CDI, `cdi_mode=percent` | `110% do CDI` | F × ∏ (1 + x/100 × cdi_i) |
| CDI, `cdi_mode=spread` | `CDI + 1,50% a.a.` | F × ∏ (1 + cdi_i) × (1 + s/100)^(1/252) |
| IPCA | `IPCA + 6,00% a.a.` | F × J(d)/J(I) × (1 + s/100)^(du(I,d)/252) |

- CDI: série `CDI` (BCB SGS 12, % ao dia útil), produto sobre as observações com I ≤ data < d (a taxa do dia i rende
  de i ao próximo dia útil - a mesma convenção do VNA da LFT e de `rate_growth`). Feriado não tem observação e não
  rende (nem o spread). Sem arredondamento/truncamento CETIP dos fatores diários.
- IPCA: série `IPCA` (BCB SGS 433, variação mensal, datada no 1º dia do mês de referência). J segue a convenção do VNA
  da NTN-B (`vna.py`): o IPCA do mês m rende do dia 15 de m ao dia 15 de m+1, pró-rata exponencial em dias úteis.
  Juro real: exponencial BUS/252. Coerência verificada por teste: com todos os IPCAs publicados, J(15)/J(15) = razão
  dos VNAs de `ntnb_vna_15ths`.
- du e grade de datas: calendário nacional (`BrazilCalendar`, como conhecido na data). Barras em todo dia útil de I
  até o vencimento (o vencimento deve ser dia útil - a API recusa o contrário, para o resgate ter barra).

**Point-in-time (sem look-ahead).** A barra de d usa **só** observações já publicadas no instante de avaliação
**00:00 UTC de d** - o instante de fechamento que o backtest atribui a uma listing sem calendário (títulos sintéticos
são OTC), então a barra nunca contém algo publicado depois do instante em que o backtest a considera conhecida. Os
instantes de publicação são os da regra da plataforma (`data/availability.py`, gravados em
`model.index_series.publication`):
- CDI: sem horário documentado → padrão D2 de série diária: utilizável a partir do fim do dia (UTC) da **próxima**
  observação. Na prática a barra de d conhece o CDI até dois dias úteis antes; o dia útil anterior é projetado.
- IPCA: 45 dias após o início do mês de referência, fim do dia (D3; o IBGE divulga ~dia 10 de M+1).

**Entre publicações (decisão de 2026-10-15).** Um valor do índice que o contrato precisa e que ainda não foi publicado
é **projetado pelo último valor publicado**:
- CDI: cada dia útil após o último CDI publicado rende a esse último CDI (normalmente 1 dia);
- IPCA: cada mês cujo IPCA ainda não foi publicado (normalmente o corrente e, até a divulgação, o anterior) usa o
  **último IPCA mensal publicado**, pró-rata como acima - inclusive o mês da emissão, de modo que a base J(I) também é
  reestimada até a publicação. Não é a projeção ANBIMA (não é uma série disponível, ver `vna.py`) e por isso é marcada
  como projeção (`model.projection_rule`, `bars_with_projection`, `max_projected`). Quando o índice sai, as barras
  **seguintes** usam o valor publicado (um salto na data de publicação); nenhuma barra anterior é revisada.
- Rejeitado: carregar o valor do último dia 15 sem pró-rata - concentra a inflação do mês em um dia e deixa a série
  plana por um mês.
- **Só se projeta o que genuinamente ainda não saiu (red-team rt7 M3).** O instante de publicação *esperado* de cada
  valor vem da regra e do calendário nacional (CDI `next_observation`: o próximo dia útil, não a próxima linha do
  banco), não do que foi baixado. Um valor que pela regra já deveria estar publicado na barra mas falta no banco
  (update falhou, atraso, buraco) **para** a série na barra anterior (`marking.stopped`, DATA NOT AVAILABLE, com a
  data que falta); nunca é projetado. Falha do update da cauda (`ensure_series` → `update_failed`) é propagada para
  `marking.stopped` e `model.index_update_failed`. Na prática a projeção é de 1 dia útil (CDI) e até 2 meses (IPCA);
  os limites 5 dias / 2 meses ficam só como salvaguarda. Consequência: uma marcação feita no dia T com o que era
  baixável em T é idêntica à marcação completa em toda barra ≤ T (testado).
- Extensão: `POST /fixed-income/{symbol}/mark`, `remark_all` (reconstrução de curvas) e - desde rt7 H1 - a própria
  leitura das barras por um run novo (`MarketDataService.ensure_bars` → `_extend_synthetic`: remarca quando a série
  termina antes de min(fim, vencimento, hoje); replay por snapshot não remarca). Remarcar nunca reescreve barras
  passadas (cada barra só usa o publicado na sua data). `remark_all` registra a falha por instrumento (LMFError,
  erros de rede) e segue, em savepoint; `/yield-curves/sync` grava as curvas antes de remarcar.

**Resgate projetado no vencimento (rt7 M1, L5).** A barra do vencimento também é avaliada às 00:00 UTC do dia, então:
- CDI: o último dia útil antes do vencimento ainda não foi publicado e é projetado (1 dia; o contrato real usaria o
  CDI desse dia, divulgado pela B3 à noite);
- IPCA: com a regra de 45 dias o IPCA do mês anterior a um vencimento no dia 15 sai em M+1 dia 16/17 - o resgate usa
  ~2 meses projetados (o mês anterior inteiro e o do vencimento com fração 0).
A regra PIT não muda; o resgate é **marcado como projetado** em `model.redemption_projected` (meses/dias projetados,
valor PIT, valor ex-post com o índice publicado desde e a diferença) e no aviso `redemption_projected` do backtest.
Pendência: verificar o calendário de divulgação do IBGE (IPCA sai ~dia 10 de M+1) para afinar a regra de
disponibilidade do IPCA (hoje 45 dias, conservadora) - com ela, vencimentos no dia 15 deixariam de projetar o mês
anterior.

Cada barra é função de (termos, d, observações publicadas em d): a série até t é idêntica qualquer que seja a data
final ou as observações posteriores (testes de truncamento bit a bit em `tests/unit/test_synthetic_accrual.py`).

**Gravação e linhagem.** Como a marcação PRE: barras diárias do provider `model` (abertura = fechamento = valor,
proventos 0, barra final no vencimento = valor de resgate), uma ingestão com o método, e `asset.metadata.model` com
`synthetic: true`, `rate_label`, termos, `valuation_instant`, `projection_rule`, `assumptions` e `index_series`
(código, provider, SGS, unidade, regra de publicação, última observação usada, nº de observações e **sha256** das
observações usadas). Os termos ficam em `fixed_income_instruments` (`indexer` CDI/IPCA, `spread` = s em decimal,
`metadata` com `cdi_mode`, `cdi_pct`, `spread_pct`, `rate_label`).

**Backtest e reprodutibilidade.** Entram como qualquer ativo (redenção normal no vencimento). O aviso estável
`synthetic_fixed_income` substitui `model_prices` para esses ativos e diz que volatilidade, Sharpe, Sortino e
drawdown são **artificiais** (série de acúmulo) e que otimizadores/alocadores de risco tenderão a concentrar nela;
`synthetic_in_risk_allocator` quando o run usa `inverse_vol`, `risk_parity`, `vol_target`, `min_variance`,
`max_sharpe`, `max_diversification` ou `hrp`; `synthetic_series_ends` (aviso forte) quando a série não pôde ser
estendida até min(fim, vencimento, hoje) - como em `data_ends`, a posição fica marcada no último valor e o acúmulo
dos dias seguintes **falta** no resultado; `redemption_projected` quando o run chega a um vencimento projetado. Ao
montar o aviso o runner **lê a série do
índice**, então o snapshot de dados grava `obs:CDI`/`obs:IPCA` e `series:*` junto com as barras; a reprodução por
snapshot usa as barras gravadas (exata mesmo que o BCB revise a série e o título seja remarcado - testado). Nenhum
run existente muda (tipo de ativo novo; engine version inalterada).

## Ativos sintéticos taxa + spread como ativo e benchmark; emenda de histórico (B4.2b)

Melhoria do mecanismo acima (nenhum segundo mecanismo; nenhum número de run existente muda; sem migração, sem nova
versão de regras, sem bump de engine). Contrato da API para o frontend: `docs/API.md` ("Ativos sintéticos").

**Índice de taxa (`instrument_type` `SYNTHETIC_CDI` | `SYNTHETIC_IPCA` | `SYNTHETIC_PRE`, `category` `synthetic`).** O
mesmo título sintético bullet, cadastrado como **índice de taxa** (sem emissor), para usar como ativo e como benchmark:
"CDI + 3,00% a.a.", "110% do CDI", "IPCA + 5,00% a.a." (mesmos contratos e regras PIT da seção anterior) e o novo
**prefixado** "12,00% a.a.": V(d) = F × (1 + r/100)^(du(I, d)/252), du = dias úteis nacionais em [I, d) com o
calendário como conhecido em d (a mesma convenção do juro real do IPCA+). Taxa em `issue_yield_pct`, faixa (-20, 100).
Sem índice: nada a publicar nem a projetar (todo termo é conhecido na emissão); `model.index_series = null`,
`max_projected = "0 business day(s)"`. Um `CDB_PRE`/`DEBENTURE_PRE` etc. continua sendo a marcação por curva (com risco
de duration); só `SYNTHETIC_PRE` é acúmulo contratual. `category: "synthetic"` é obrigatória com os três tipos e
recusada com qualquer outro. O vencimento é obrigatório (coluna NOT NULL; o calendário vai até 2099): para um
benchmark, escolha um vencimento posterior à janela de análise (no vencimento a posição é resgatada no backtest).
Selic como indexador sintético **não** foi feito (não pedido).

**Rótulos e camada de dados.** O rótulo (`rate_label`, formato do usuário "IPCA + x% a.a.") aparece onde o ativo
aparece: `GET /assets` / `GET /assets/{symbol}` → `synthetic {kind, indexer, rate_label, issue_date, maturity}` (null
para os demais); no run, `data_snapshot.assets[i].synthetic`, `data_snapshot.benchmark.synthetic` (sem `maturity`: o rótulo do benchmark não lê nada novo - auditoria HIGH-1, um replay de run antigo nunca falha por ele) /
`extra_benchmarks[CODE].synthetic` e `data_tier.synthetic_symbols` (ausente quando vazio; o `tier` não muda: o provider
`model` é `permitted`). Como **benchmark** (main ou extra), o aviso novo `synthetic_benchmark` diz que o benchmark é um
acúmulo contratual quase sem risco (beta, alfa e tracking error medidos contra ele); como ativo, o
`synthetic_fixed_income` de sempre (texto próprio para o prefixado: sem índice, nada projetado). Sem bid/ask, sem risco
de crédito, sem imposto. A série de um benchmark sintético é a das barras do ativo (projeção documentada da seção
anterior, rotulada); um benchmark de SÉRIE (`CDI`) continua ex-post na data de observação, como antes.

**Emenda de histórico (`BacktestConfig.history_splices`).** Um ativo de histórico curto estendido para trás com um proxy
DECLARADO (seu índice, outra listing, um sintético): `{"FUND11": {"proxy": "IBOV", "cut_date": "2021-03-01",
"annual_drag": 0.005}}`. Código: `backtest/history_splice.py` (puro) e `BacktestRunner._apply_splice`. Definição (barras
diárias): c = primeira barra do ativo em/após `cut_date`; âncora = última barra do proxy com fechamento finito positivo
em/antes da data de c; antes de c, as barras do proxy (datas < c), todas as colunas de preço e o provento escalados por
k(t) = P_ativo(c) / P_proxy(âncora) × (1 − drag)^(−dias(t, c)/365) (ACT/365, multiplicativo). Logo: **contínuo em
nível** no corte, retornos do proxy (menos o drag) antes, do ativo a partir de c. O retorno que entra em c é o do proxy:
o provento do próprio ativo na barra c (se houver) é trocado pelo do proxy na âncora (escalado) e registrado
(`asset_dividend_at_cut_dropped`). Volume e `adj_close` antes de c são NaN; `split_ratio` 1. O `price_adjustment` do
run aplica-se às barras emendadas como a quaisquer barras (escalar proventos com os preços preserva a razão de retorno
total do proxy). Como num ajuste retroativo de proventos, o NÍVEL antes do corte é escalado pelo preço do ativo NO
corte: retornos e decisões invariantes à escala não mudam; o arredondamento de cotas inteiras antes do corte depende
dessa escala. Tracking difference e taxas do fundo real **não** são modelados antes do corte, salvo `annual_drag`
(explícito, no hash, rotulado no registro e no aviso).

Recusas: na validação (422) chave fora de `assets`, proxy = chave, proxy que também é emendado (sem cadeias), com
`universe`, chave em `continuous_futures`, `cut_date` após `end_date`, frequência ≠ 1d, drag fora de [-0,1; 0,1]; no
run (422 `ValidationError`) moeda do proxy ≠ do ativo, calendário de pregão diferente (uma barra do proxy poderia fechar
depois do fechamento do ativo na mesma data: look-ahead) - exceto proxy sintético (avaliado às 00:00 UTC); ativo sem
barra em/após o corte e proxy sem âncora (DATA NOT AVAILABLE). Paper trading recusa `history_splices`.
Base de preço (auditoria HIGH-2): proxy e ativo precisam de barras que já carregam seus desdobramentos (base `provider`, do provedor ajustado, ou `model`); uma listing de base bruta (`raw_unadjusted`, ex. B3 COTAHIST) é RECUSADA (422), pois seus retornos exigem o tratamento de eventos da plataforma (desdobramentos, valores de eventos rules_v8) que a emenda não aplica - use a fonte ajustada da listing (alias). O estudo (pré-checagem de qualidade de sensibilidade/walk-forward) avalia as MESMAS barras emendadas que o run (auditoria L3), inclusive barras não finitas do proxy. O aviso `history_splice` sempre diz que os NÍVEIS antes do corte são os do proxy reescalados ao preço do ativo no corte (auditoria L6). O proxy é lido do seu provider primário (sem o backfill de fontes rules_v2) desde o início da carga; as barras dele
usadas entram em `frames` (`splice:<ATIVO>:<PROXY>`: dataset_hash e `period_data`), e o provider entra no data tier
(`bar_providers`). Registro em `data_snapshot.history_splices[ATIVO]` e `data_snapshot.assets[i].history_splice`; aviso
forte estruturado `history_splice` em **todo** run (também mantido pelas células de estudos); `data_tier.spliced_symbols`;
na comparação, uma dimensão `history_splice` (efeito `caveat`) só quando algum run emenda (payloads sem emenda idênticos).
O registro de qualidade do ativo é calculado só sobre as barras próprias (a partir de c).

**Hash.** `history_splices` fica FORA do dump (config gravada, API, JSON canônico, config_hash, spec_hash) enquanto não
usado (`LATE_UNSET_FIELDS` + serializer de `BacktestConfig`; `UNSET_FIELDS_OUT_OF_HASH` está congelado pelo pin): uma
configuração sem ele é bit a bit idêntica (pins literais de `test_hash_pins.py`, `test_strategy_identity_pins.py`,
`test_rule_builder_pins.py` inalterados e verdes). Testes: `tests/unit/test_synthetic_sy_unit.py`,
`tests/integration/test_synthetic_sy_api.py` (fixtures reais em `tests/fixtures/synthetic/`).

## Renda fixa no backtest (engine 0.3.0)

- **Execução:** onde há cotações executáveis (Tesouro Direto), a compra é feita no **ask** e a venda no **bid**.
  O spread aparece como custo; slippage configurado soma-se a ele.
- **Cupons:**
  - `price_adjustment = total_return`: cupons reinvestidos implicitamente (fator exato C/(C+D)).
    O bid/ask é escalado pelo mesmo fator.
  - `cash_income`: cupons **pagos em caixa** na data-ex a quem detinha a posição no fechamento
    anterior (evento `income`).
- **Vencimento:** na barra de vencimento a posição vira caixa pelo valor de resgate, **sem custos**
  (evento `redemption`).
  - Ordens pendentes são canceladas.
  - Não há negociação na barra do vencimento nem depois.
  - Metas posteriores são ignoradas, com aviso.
  - Sem barra na data de vencimento → aviso "DATA NOT AVAILABLE: redemption value" e nenhum resgate simulado.
- **Decomposição por ativo:** retorno de preço, de renda e total, com (1+total) = (1+preço)(1+renda).
- **Impostos:** `tax_model` (opcional) recebe **as alíquotas como dados**, em faixas por prazo em dias
  corridos, mais uma alíquota opcional sobre renda. Não há tabela embutida no código.
  - O resultado é uma **estimativa ao lado** do resultado, que continua **antes de impostos**.
  - Simplificações: por trade fechado; perdas não compensadas; posições abertas não tributadas.

  ```json
  "tax_model": {"name": "tabela informada pelo usuário", "applies_to": ["fixed_income"],
                "brackets": [{"max_days": 180, "rate": 0.225}, {"max_days": 360, "rate": 0.2},
                             {"max_days": 720, "rate": 0.175}, {"max_days": null, "rate": 0.15}]}
  ```

- **Validação (dados reais):** buy-and-hold da NTN-F 2023 de 2021-01-05 até o vencimento.
  - Cupons de R$ 48,808848 por título.
  - Resgate de R$ 1000.
  - +9,35% em `total_return` e +8,02% em `cash_income`. A diferença é o reinvestimento dos cupons,
    já que o caixa não rende juros sem `interest_on_cash`.
