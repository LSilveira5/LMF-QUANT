# Robustez de um backtest (B4.3, onda 1)

Tudo aqui é **analítica somente-leitura sobre o que a execução gravou** (curva de patrimônio, risk-free por barra, curva do
benchmark primário, pesos por barra) ou um **estudo novo que só orquestra backtests avulsos** (custo × slippage). Nenhum número
gravado, nenhum `config_hash` / `spec_hash` / `dataset_hash`, nenhuma versão de regras ou do motor muda. Não há nota geral,
ranking nem cor de vencedor: cada critério aparece lado a lado com a sua regra e o seu motivo.

Código: `analytics/robustness.py` (matemática pura), `services/robustness.py` (leituras do banco), `research/crisis_windows.py`
(lista versionada), `research/cost_sensitivity.py` (estudo), `api/routers/robustness.py`; endpoints em docs/API.md
("Robustez"). Testes: `tests/unit/test_robustness.py`, `tests/integration/test_robustness_fixtures.py` (fixtures reais em
`backend/tests/fixtures/robustness/` = `frontend/src/lib/__fixtures__/robustness/`).

## Convenções

- Retorno simples por barra do patrimônio gravado, `r_t = V_t / V_{t-1} - 1`; retorno excedente = `r_t - rf_t` com o risk-free
  **por barra gravado** (a mesma série que o Sharpe gravado usou; a coluna é NOT NULL com padrão 0 desde a primeira migração,
  então todo run gravado a tem).
- **Ruína**: o motor grava patrimônio <= 0 e para. A partir da primeira barra com patrimônio <= 0 os retornos simples trocam de
  sinal e não têm sentido: PSR / DSR ficam `not_available` (motivo "ruína ..."), regimes e o mapa usam só as barras anteriores
  (`ruin_note`), nenhuma janela mede retorno através da ruína e o drawdown informa `ruin_date`.
- Sharpe **por período** = média / desvio (ddof = 1) dos excedentes; anualizado × `sqrt(ppy)` com o fator **gravado** da execução
  (`data_snapshot.annualization`, nunca 252 fixo). Verificado: o Sharpe anualizado daqui = o Sharpe gravado (tolerância 1e-9).
- Curtose de **Pearson** (normal = 3). Nada é preenchido: uma barra sem valor fica de fora; um bloco sem o seu insumo responde
  `not_available` com o motivo.

## R5 — PSR e DSR

- **PSR** (Bailey & López de Prado 2012, *The Sharpe Ratio Efficient Frontier*, Journal of Risk 15(2)):
  `PSR(SR*) = Φ( (SR − SR*) · sqrt(T − 1) / sqrt(1 − γ3·SR + (γ4 − 1)/4 · SR²) )`, SR por período, γ3 assimetria, γ4 curtose de
  Pearson, T número de retornos. Para um backtest: SR* = 0. Limiar: **PSR ≥ 0,95** (95% de confiança).
- **DSR** (Bailey & López de Prado 2014, *The Deflated Sharpe Ratio*, Journal of Portfolio Management 40(5)): o mesmo PSR com
  `SR* = SR0 = sqrt(V) · [(1 − γ)·Z⁻¹(1 − 1/N) + γ·Z⁻¹(1 − 1/(N·e))]` (γ de Euler-Mascheroni), N tentativas e V a variância dos
  Sharpes por período entre elas — o código existente `research.overfitting.expected_max_sharpe` (o artigo: "DSR is a PSR where
  the rejection threshold is adjusted to reflect the multiplicity of trials"). `probabilistic_sharpe` / `sharpe_moments` são o
  mesmo cálculo de `deflated_sharpe` (teste bit a bit). Limiar **DSR ≥ 0,95** (= `DSR_MIN` do estudo de sensibilidade).
- **Valor de referência publicado** (teste `test_dsr_reproduces_the_published_numerical_example`): seção "A numerical example"
  do artigo de 2014 (versão de 31/07/2014, `davidhbailey.com/dhbpapers/deflated-sharpe.pdf`, pp. 9–10): SR anualizado 2,5, T = 1250
  (5 anos diários, 250 por ano), N = 100, V[SR] = 1/2 (anualizado), assimetria −3, curtose 10 → **SR0 = 0,1132** (por período) e
  **DSR = 0,9004**; "com N = 46 tentativas, 0,9505"; com retornos normais (0, 3), **0,9505 após N = 88**. Reproduzidos com 4 casas.
  Ressalva honesta: no PDF os glifos das equações não têm mapeamento de texto; N, V, assimetria e curtose foram lidos da sequência
  de glifos de dígitos da fonte Cambria Math e são confirmados pelos valores legíveis (T = 1250, 46 → 0,9505, 88 → 0,9505, "only a
  90% chance"). O exemplo próprio do artigo do PSR de 2012 **não** foi verificado (não li o texto); o PSR é testado pela identidade
  PSR = DSR com N = 1 e pelo exemplo de 2014.

### Número de tentativas (N) de um backtest avulso

Chave = (estratégia, ativos ordenados, frequência) — a chave de `prior_trials`. N = tentativas **distintas** entre os runs e
estudos **gravados no instante da consulta** (`trials.counted_at`). **N pode diminuir** quando runs ou estudos são apagados
(`DELETE /backtests/{id}`, `DELETE /research/{id}`): o DSR de um run gravado **não é um número fixo**; não há livro de tentativas
que sobreviva a exclusões (decisão: sem migração nesta onda). Contagem:
1. backtests com a chave, por `config_hash` distinto (este incluído); células de estudos de comparação de estratégias e de
   alocadores contam (cada uma é um backtest persistido). Células de estudos custo × slippage são excluídas por **pertencerem** ao
   estudo (`result.backtest_ids`), nunca pelo `config_hash`: um backtest avulso com o mesmo `config_hash` de uma célula continua
   contando (auditoria H1);
2. cada estudo custo × slippage com a chave conta **uma** tentativa — a sua configuração base (custos não são uma busca de
   parâmetros da estratégia) —, salvo se essa configuração (a configuração sem comissão, slippage e nome) já foi contada;
3. células de estudos de sensibilidade e walk-forward com a chave (válidas ou não), sem repetir um `config_hash` já contado (um run
   que é também uma célula conta uma vez — auditoria L5).

**V** = variância (ddof = 1) dos Sharpes por período medidos **na mesma amostra deste run** (auditoria M4: a variância de um
Sharpe estimado é ~1/T da amostra, então misturar janelas infla V e SR0): backtests contados e células de sensibilidade com a
**mesma data inicial e final** deste run (Sharpe anualizado / sqrt(ppy) deste run). Células de walk-forward (janelas de treino),
estudos de custo e backtests de outras janelas contam em N, não em V (`trials.comparable` diz quantos entraram). DSR
`not_available` com motivo quando N = 1, quando há menos de 2 Sharpes comparáveis, ou quando V = 0 (SR0 seria 0 e o DSR igual ao
PSR, sem deflação — auditoria L4).

### `prior_trials` (revisão pedida para B4.3) — decisão

`research.sensitivity.prior_trials` **não muda**: alimenta o DSR acumulado gravado nos estudos de sensibilidade e walk-forward, e
as reproduções passam o valor original; mudar a contagem mudaria o resultado de um estudo novo idêntico a um antigo sem mudar a
sua especificação. Lá as células de comparação continuam contando zero (documentado em `strategy_comparison` /
`allocator_comparison`). A contagem nova acima (só para o DSR de um backtest avulso, não gravada) é que as inclui. Nenhum valor
gravado muda.

### Walk-forward fora da amostra

`GET /research/{id}/robustness` (só `walk_forward`): PSR da trilha fora da amostra costurada (`result.equity.walk_forward`).
O risk-free por barra não é gravado com o estudo: usa-se a taxa constante por barra `(1 + rf_anual)^(anos/obs) − 1` a partir do
`oos.risk_free_annualized` gravado (dito em `risk_free_note`). N para uma trilha fora da amostra = número de estudos walk-forward
gravados com a mesma chave no instante da consulta (cada um produz UMA trilha; N diminui se estudos forem apagados); as combinações
da grade são escolhidas **dentro** da amostra e não são tentativas fora dela. V = variância dos Sharpes por período só das trilhas
com as **mesmas datas** fora da amostra (mesma amostra).

## Drawdown, Ulcer index e recuperação

- Drawdown `D_t = V_t / max_{s≤t} V_s − 1`; episódio mais profundo de `risk.drawdown.drawdown_episodes` (pico, fundo, recuperação
  = primeira barra que volta ao pico). Entre episódios igualmente profundos (tolerância relativa 1e-12) informa-se o que está
  **aberto** no fim, senão o mais recente (auditoria L1).
- **Ulcer index** (Martin & McCann 1989, *The Investor's Guide to Fidelity Funds*): `sqrt(mean(D_t²))` sobre todas as barras, em
  fração (não em pontos percentuais).
- Meses = dias corridos / 30,4375: pico→fundo, fundo→recuperação (`null` se não recuperou), pico→recuperação ou pico→última barra.
- Benchmark: os mesmos números da curva do benchmark primário gravada **e da estratégia nas mesmas barras** (as barras em que o
  benchmark existe; `benchmark.bars`, `first`, `last`, `strategy_max_drawdown`, `strategy_ulcer_index`): o painel compara esses
  dois (auditoria M2). O drawdown da estratégia nessas barras parte do primeiro valor delas.

## R1 — Janelas de crise e choques sintéticos

Lista versionada `crisis_windows_v1` (`GET /robustness/crisis-windows`); uma correção é uma **nova versão**, nunca edição.
Início e fim definidos por eventos documentados ou por datações oficiais de ciclo — nunca por picos/vales escolhidos nos preços.
Fontes lidas em 2026-11-27:

| chave | janela | fonte do início / fim |
|---|---|---|
| `gfc_2008` | 2008-09-15 → 2009-06-30 | falência do Lehman em 15/09/2008 (Harvard Business School, Baker Library, exposição "Lehman Brothers Collapse"); vale do ciclo americano em jun/2009 (NBER, *US Business Cycle Expansions and Contractions*) |
| `taper_2013` | 2013-05-22 → 2013-09-18 | depoimento de Bernanke ao Joint Economic Committee, 22/05/2013 (federalreserve.gov); FOMC de 18/09/2013 manteve o ritmo de compras (federalreserve.gov) |
| `br_recession_2014_2016` | 2014-04-01 → 2016-12-31 | CODACE/FGV IBRE: recessão do 2º tri/2014 ao 4º tri/2016 (Blog do IBRE, 31/10/2017) |
| `joesley_2017` | 2017-05-18 → 2017-05-18 | pregão do circuit breaker na Bovespa (Agência Brasil, 18/05/2017) |
| `covid_2020` | 2020-02-01 → 2020-04-30 | NBER: pico fev/2020, vale abr/2020 |
| `fed_hikes_2022` | 2022-03-16 → 2023-07-26 | FOMC de 16/03/2022 (primeira alta) e de 26/07/2023 (última) (federalreserve.gov) |

Resultado de um run numa janela [início, fim] (datas de calendário das barras em UTC):
- barra-base = última barra **antes** do início; fim efetivo = última barra ≤ fim;
- retorno = `V(fim efetivo) / V(base) − 1`; drawdown máximo no caminho [base, fim efetivo] com máximo corrente a partir da base;
  o mesmo para o benchmark; `excess_return` = diferença simples;
- cobertura `full` se existe barra-base e o fim foi alcançado (há barra depois do fim, ou o fim configurado do run ≥ fim da janela
  e a última barra está a no máximo 5 dias corridos dele — 8 para semanal, 32 para mensal); `partial` se falta um dos dois (medido
  na sobreposição, com a nota); `none` sem barra dentro da janela. Uma janela de uma barra sem barra-base não tem retorno.
- Runs semanais / mensais: uma janela mais curta que uma barra (ex. `joesley_2017`) é medida na barra que a **contém** (da última
  barra antes do início à primeira depois do fim), `partial`, com a nota "inclui dias fora da janela" (auditoria L7).

**Choque sintético** (`GET /backtests/{id}/robustness/shock`): choque instantâneo e **linear** nas posições gravadas numa barra,
`ΔV/V = Σ_i w_i · choque_i`, com `w_i` o peso gravado (exposição com sinal / patrimônio; futuros pelo nocional). O choque é um
**retorno de preço** aplicado igualmente a cada posição — inclusive títulos de renda fixa e o nocional de futuros —, **não** um
choque de taxa de juros. **Não é uma nova simulação**: sem trajetória, sem rebalanceamento, sem convexidade, sem efeito cambial de
segunda ordem, sem liquidez, sem chamada de margem. Com alavancagem ou futuros a perda pode passar do patrimônio: `ruin: true` e
`ruin_note` quando o patrimônio após o choque é <= 0 (auditoria L2).

## R3 — Regimes causais

Regra declarada `benchmark_vol_terciles_v1`: em cada barra t, σ_t = desvio (ddof = 1) dos últimos 63 retornos simples do
benchmark gravado até t (todos presentes); limiares q1_t, q2_t = quantis 1/3 e 2/3 (interpolação linear) de **todos** os σ_s com
s ≤ t (janela em expansão, a partir de 252 valores); rótulo baixa (σ ≤ q1), média (≤ q2) ou alta. O rótulo de t classifica o
retorno **seguinte** (t, t+1]: só dados até t entram na regra. Testes: avaliador ingênuo independente (laço que só vê `b[:t+1]`)
igual; invariância por truncamento e por corrupção do futuro. Sem benchmark gravado → `not_available` (a regra usa o benchmark,
exógeno à estratégia).

Benchmark degenerado (auditoria H2) — duas camadas, ambas invariantes por truncamento:
- **fato estático** do que o run gravou sobre o benchmark (`data_snapshot.benchmark`, igual em toda barra): série de taxa ou índice
  (`type: series` com unidade que não é de retorno — CDI, Selic, IPCA...) ou instrumento sintético (acúmulo contratual, provedor
  `model`) → `not_available` com o motivo; uma série de retornos (carteira de fator) segue para a regra;
- **guarda numérica por janela, sem escala**, dentro da própria regra causal: a janela de 63 retornos que termina em t só é
  **informativa** se o desvio dos retornos supera o valor absoluto da média (um acúmulo de taxa tem média muito maior que o desvio
  — o desvio é ruído de ponto flutuante; um Sharpe diário acima de 1 é impossível para um preço de mercado) **e** no máximo 50%
  dos retornos são exatamente zero (série publicada em degraus, como IPCA mensal mantido constante, ou benchmark parado após o fim
  dos dados). Janelas não informativas não recebem rótulo nem entram no histórico dos tercis (`uninformative_bars`); sem nenhuma
  janela informativa → `not_available` "a volatilidade realizada do benchmark não é informativa". Por ser calculada só com dados
  até t, a decisão em cada t é invariante por truncamento (testado). Por regime: barras, participação, retorno anualizado aritmético (média × ppy), volatilidade, retorno
excedente anualizado, Sharpe, retorno composto, retorno do benchmark. Um regime com menos de 63 retornos aparece mas não entra no
painel.

## Mapa início × horizonte (CAGR real)

Da curva de patrimônio gravada **somente**. Ano Y de início: ponto inicial = última barra ≤ 31/12 de Y−1; no primeiro ano do run
só se ele começa até 5 dias corridos depois de 1º de janeiro (partindo da sua primeira barra). Ano final E completo: há barra depois
de 31/12/E, ou o fim configurado ≥ 31/12/E e a última barra está a até 5 dias. Célula (Y, H): `(V_fim / V_início)^(1/H) − 1` por
ano-calendário. **Real** = deflacionado pelo IPCA mensal (IBGE, série BCB SGS 433, como gravado na plataforma no momento da
consulta — deflator ex post, não insumo de decisão) dos meses jan/Y … dez/E: `((V_fim/V_início) / Π(1 + IPCA_m/100))^(1/H) − 1`.
Real só quando a moeda do run é BRL e o IPCA gravado cobre **todos** os meses do mapa; senão o mapa inteiro é nominal, com o motivo.
Com ruína, o mapa termina na última barra solvente (`ruin_note`).

## R2 (parcial) — estudo custo × slippage

Job `cost_sensitivity`: a mesma configuração numa grade comissão × slippage (1–6 valores cada, 2–25 células). Cada célula é o
backtest avulso da sua configuração (`name` nulo; mesmo `config_hash` / `dataset_hash` / métricas que `POST /backtests` — testado),
num único instante de conhecimento, tudo-ou-nada (falha ou cancelamento não deixa backtest nem estudo). Métrica padrão
`excess_return` (CAGR − risk-free: "bate o caixa?"). **Custo de equilíbrio** = interpolação linear entre o primeiro par de
células **vizinhas calculadas** em que a métrica passa de > 0 para ≤ 0, ao longo de cada eixo (o outro fixo); rotulado
"interpolado", nunca um backtest. Só o padrão de sinais `+ … + − … −` sem lacuna é `crossed`: a métrica é positiva na célula de
menor custo, continua positiva até o par vizinho em que fica <= 0 e não volta a ser positiva. Todas > 0 → `always_positive`;
todas <= 0 → `always_non_positive`; qualquer outro padrão (célula faltando, sinal não monótono, célula de menor custo <= 0 e uma
posterior > 0) → `not_computable` (auditoria M3).

## R2 (segunda parte, V12) — estudo de atraso de execução

Com `rules_v12` (engine 0.18.0) existe `BacktestConfig.execution_delay` (k barras entre a decisão no fechamento de t e a execução em
t + k; docs/BACKTEST_METHODOLOGY.md §2 "Ciclo de vida dos instrumentos e atraso de execução"). Job `delay_sensitivity` (estudo
SEPARADO do custo × slippage: um eixo só, mais simples na tela): a mesma configuração com 2–6 atrasos distintos em 1..10 barras.
Cada célula é o backtest avulso da sua configuração (atraso 1 = sem `execution_delay`, a configuração T+1; mesmo `config_hash` /
`dataset_hash` / métricas que `POST /backtests` — testado), num único instante de conhecimento, tudo-ou-nada. **Atraso de
equilíbrio** = a mesma interpolação do custo de equilíbrio (`break_even_axis`) ao longo dos atrasos, rotulado "interpolado". No DSR
o estudo conta EXATAMENTE como um estudo de custo (auditoria V12 L1): as células são excluídas (variam só a execução) e o estudo
soma UMA tentativa pela sua configuração base, salvo se já contada (`trials.delay_studies`). O paper recusa `execution_delay`.

## R4 — Painel de critérios

Dez linhas fixas (V12: + atraso de equilíbrio, a última), cada uma com status, motivo, regra e fonte; **sem total**. Status: `ok` / `attention` (sobre o valor, contra a
regra — ou, no custo de equilíbrio sem cruzamento, sobre o resultado do estudo), `info` (há valor mas a regra não tem referência
para julgá-lo, ex. sem benchmark: motivo começa com "sem referência"), `not_available` (sem valor). Invariante: `not_available` ⇒
`value` nulo; um valor ⇒ `ok` / `attention` / `info`. Os motivos mostram casas decimais suficientes para nunca coincidir com o
limiar quando o valor é diferente dele (auditoria L8); PBO exatamente 0,5 é `attention`.

| critério | regra | fonte |
|---|---|---|
| PSR | ok se ≥ 0,95 | Bailey & López de Prado 2012 |
| DSR | ok se ≥ 0,95; n/d com < 2 tentativas com Sharpe | Bailey & López de Prado 2014 |
| PBO | ok se < 0,5 (estudo de sensibilidade mais recente da mesma chave) | Bailey, Borwein, López de Prado & Zhu 2016 |
| Drawdown máximo | ok se não for pior que o do benchmark nas mesmas barras (as do benchmark; valor = o da estratégia nessas barras); `info` sem benchmark | convenção da plataforma |
| Ulcer index | idem | convenção da plataforma |
| Recuperação | ok se o drawdown máximo foi recuperado até o fim | convenção da plataforma |
| Pior janela de crise | entre as janelas **cobertas por inteiro**: ok se o retorno não ficou abaixo do benchmark; `info` sem benchmark na janela | convenção da plataforma |
| Custo de equilíbrio | só se o backtest é célula de um estudo custo × slippage: ok se positivo em toda a grade | convenção da plataforma |
| Dispersão entre regimes | ok se o retorno excedente tem o mesmo sinal em todos os regimes com ≥ 63 retornos; valor = maior − menor Sharpe | convenção da plataforma |
| Atraso de execução de equilíbrio (V12) | só se o backtest é célula de um estudo `delay_sensitivity`: ok se positivo em todos os atrasos; atenção se cruza (valor = atraso interpolado, em barras) ou nunca é positivo | convenção da plataforma |

"Convenção da plataforma" = regra declarada aqui, sem número arbitrário; não é um limiar da literatura.

## Runs antigos

Tudo é calculado do que o run gravou: qualquer backtest com série temporal é servido. Sem série → `status: not_recorded`.
Sem benchmark gravado → regimes `not_available`; drawdown, Ulcer e pior janela com valor e status `info` ("sem referência"). O
choque precisa das posições gravadas.
