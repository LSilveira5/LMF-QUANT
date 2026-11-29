# Biblioteca de indicadores (B4.1.1)

Pacote `backend/src/lmf_quant/strategies/indicators/`, dentro do escopo de identidade das estratégias. Funções puras e causais sobre
painéis T×N (`RawPanels`), só pandas/numpy/pydantic. Nenhuma das 9 estratégias existentes usa o pacote: a identidade delas não muda
(teste `test_indicators_identity.py`).

## Interface

| Módulo | Conteúdo |
|---|---|
| `panels.py` | `RawPanels`: open/high/low/close/volume (float64, mesmo índice ordenado e únicas colunas), NaN onde não há valor, **nunca preenchido**; `present` (bool): a linha é um pregão daquela listagem. `from_bars(bars, present=None)` (união dos índices, sem ffill), `truncate(end)`. ±inf vira NaN na construção. |
| `spec.py` | `IndicatorSpec`: `code`, `name`, `description` (fórmula), `Params` (pydantic `extra=forbid`, `strict`, `frozen`, sem NaN/inf, com limites), `inputs`, `outputs`, `invariance[out]`, `additive[out]` e `additive_safe[out]` (derivado), `warmup(params)` (maior aquecimento), `output_warmups(params)` (por saída), `compute(panels, params)`. O catálogo JSON tem uma forma só: `api/routers/indicators.describe` (`GET /indicators`, fora da identidade). |
| `registry.py` | `INDICATORS`: dicionário **literal e estático** (sem decorador, sem efeito de import, sem `getattr` por texto — revisão H7); `get_indicator(code)`, `compute(code, panels, params)`. |
| `_core.py` | blocos numéricos (janelas, desvio em duas passagens, média recursiva com reinício). Só operações elemento a elemento: valor em t depende só de linhas ≤ t, de nada fora da janela, e não depende das outras colunas. |
| `averages.py`, `momentum.py`, `volatility.py`, `channels.py`, `volume.py` | um módulo por família. |

`raw_strategy.py` (mesmo pacote) é do agente de integração (como os painéis chegam à estratégia), não da biblioteca.

## Regras comuns

**Dados ausentes (regra de reinício).** Uma linha com `present` falso não é barra daquela listagem (fim de semana de uma ação num
calendário misto com cripto, dia antes da listagem): é **pulada** — não entra em janela nenhuma e a saída é NaN. Uma linha com `present`
verdadeiro em que algum dos `inputs` do indicador é NaN é uma **barra ausente**: o indicador reinicia depois dela — nenhum valor até o
aquecimento completo ter passado nas barras seguintes, exatamente como se a série começasse na barra seguinte ao buraco (janela que contém
barra ausente dá NaN; estado recursivo de EMA/RSI/ATR/MACD/OBV é descartado e semeado de novo). Provado bit a bit:
`test_after_a_missing_bar_the_series_restarts_exactly`. `present` padrão = "algum campo tem valor ou ±inf" (um campo infinito faz da
linha uma barra AUSENTE, igual ao `present` explícito — nunca uma não-barra; auditoria L2); quem conhece o calendário passa
`present` explícito para que um buraco de dados num dia de pregão conte como ausente e não como pulado. Uma barra em que falta um dos inputs
é ausente para todos os inputs daquele indicador (fechamento sem volume é barra ausente para o OBV, não para a SMA).

**Sem preenchimento; ±inf → NaN** nas entradas e nas saídas. Divisão por zero → NaN (nunca inf).

**Imutabilidade.** `RawPanels` guarda os valores em arrays somente leitura; `open`…`volume`, `present` e `field()` devolvem a cada acesso um
DataFrame novo sobre esses arrays (sem cópia): escrever por `.loc`/`.iloc`/`to_numpy()` levanta erro e trocar uma coluna do frame devolvido
muda só aquele frame. (Quem religar de propósito a flag `writeable` de um array numpy não é impedido; a proteção é contra escrita
acidental.)

**Parâmetros estritos.** Nenhuma conversão silenciosa: `"20"`, `20.0`, `True`/`False` (inclusive num `Literal[0, 1]` como `ddof`) e inteiros
numpy (`np.int64`) são recusados — uma grade montada com numpy deve converter para `int`/`float` do Python.

**Desempenho.** `compute` roda o kernel uma única vez para todas as colunas: as linhas presentes de cada coluna são empacotadas em ordem
num bloco, e colunas com máscaras `present` diferentes não custam nada a mais (resultado bit a bit igual ao do driver anterior, que rodava
por grupo de máscara — teste `test_indicators_performance.py`). T = 5000 × N = 500 com 500 máscaras distintas: ~0,1–1 s por indicador
nos parâmetros padrão. Janelas muito longas de soma/desvio (BOLLINGER/ZSCORE/VOLATILITY com centenas a milhares de barras) continuam
O(n) passagens; máximo/mínimo são por dobramento (log n).

**Dados com ffill.** `RawPanels.from_bars(md.bars)` aceita, sem aviso, barras já preenchidas para frente (o `MarketData` comum das
estratégias): os valores repetidos viram barras presentes e as janelas deixam de ser as dos dados crus. A biblioteca não tem como
distinguir um valor repetido de um negociado. A única fonte sancionada de painéis para estratégias é a rota do runner
(`RawPanelStrategy.raw_panels(data)`, que exige `RawMarketData` montado por `BacktestRunner.prepare` a partir dos frames ANTES do ffill);
construir painéis a partir de `md.bars` é um erro de uso (auditoria L6).

**Preços zero ou negativos.** Mantidos como vieram. Níveis (médias, canais, bandas) são definidos para qualquer preço finito (futuros com
ajuste aditivo podem ficar negativos). Razões de preços (ROC, retornos da VOLATILITY, `bandwidth`) exigem preços > 0; senão NaN.

**Volume zero.** Válido: o OBV não muda, a média de volume entra com 0; RELATIVE_VOLUME com média 0 → NaN.

**Volume não registrado (rota do backtest).** Um volume que a camada de dados marca como não registrado (o 0 servido num trecho só de
fechamento, um período preenchido por backfill) chega aos painéis como NaN, então os indicadores de volume tratam essas barras como
barras ausentes e reiniciam depois delas; qualquer outro 0 servido é um zero real. O envelope de câmbio da máxima/mínima convertidas e a
regra dos pregões não servidos estão em docs/API.md, seção "Painéis crus no backtest".

**Janela plana (todos os valores iguais).** Média, WMA e semente das médias recursivas dão exatamente o valor comum (a soma sequencial de
n floats iguais dividida por n pode errar 1 ulp e fazer uma SMA(5) cruzar uma SMA(20) de série parada); desvio-padrão exatamente 0, portanto
`percent_b`, z-score e %K (máxima = mínima) ficam NaN; RSI sem ganho nem perda → NaN.

**Semente (convenção publicada).** EMA e MACD: média simples dos n primeiros valores (Appel; StockCharts ChartSchool), não a primeira
observação do `ewm(adjust=False)` do pandas. RSI e ATR: método de Wilder (1978) — média simples dos n primeiros ganhos/perdas ou TRs, depois
`S_t = (S_{t-1}(n-1) + x_t)/n`. TR exige o fechamento anterior (as tabelas de Wilder começam na segunda barra; não se usa H−L na primeira
barra como a StockCharts).

**Somas** acumuladas da barra mais antiga para a mais nova da janela, como as referências em laço; escala por potência de 2 é exata.

**Causalidade.** O valor em t usa só dados até o fechamento de t: invariância por truncamento bit a bit em toda barra, todo indicador, toda
saída (`test_truncation_invariance_bit_for_bit_at_every_bar`).

## Classes de invariância e ajuste aditivo

- `price`: escala com a unidade de preço (ajuste por provento multiplica a janela inteira por k); `ratio`: adimensional; `volume`: escala
  com o volume (desdobramento); `price_volume`: volume financeiro (nenhum indicador desta fase).
- Ajuste aditivo (futuros contínuos, janela deslocada por c): `shift` (nível: move c, comparações com preço mantêm o sentido),
  `invariant` (diferenças: não muda), `unsafe` (razões: muda de sentido; `additive_safe = False`).
- Prova: `test_indicators_invariance.py` — escala por potências de 2 bit a bit e por fatores genéricos com tolerância declarada; nenhuma
  outra classe passaria; deslocamento aditivo `shift`/`invariant` dentro de tolerância e `unsafe` mostrado mudando.

## Tabela

n = `period` salvo indicação. Aquecimento = barras antes do primeiro valor numa série sem buracos.

| Código | Fórmula | Parâmetros (padrão; limites) | Aquecimento | Entradas | Saídas | Invariância | Aditivo | Referência |
|---|---|---|---|---|---|---|---|---|
| SMA | média dos últimos n fechamentos | period 20; 1–1000 | n−1 | close | value | price | shift (safe) | laço `indicator_reference.sma` |
| EMA | `E_t = E_{t-1} + α(C_t − E_{t-1})`, α = 2/(n+1), semente SMA | period 20; 1–1000 | n−1 | close | value | price | shift (safe) | Appel/StockCharts; laço `ema(seed="sma")` |
| WMA | pesos 1..n (atual pesa n) / (n(n+1)/2) | period 20; 1–1000 | n−1 | close | value | price | shift (safe) | laço `wma` |
| ROC | `100 (C_t / C_{t-n} − 1)`; preços ≤ 0 → NaN; exige as n+1 barras | period 12; 1–2000 | n | close | value | ratio | unsafe | StockCharts; = 100 × `helpers.trailing_return(n, 0)` bit a bit |
| RSI | Wilder: ganhos/perdas suavizados, `100 − 100/(1 + G/L)`; L = 0 < G → 100; ambos 0 → NaN | period 14; 2–500 | n | close | value | ratio | invariant (safe) | **tabela publicada StockCharts** (ver abaixo) |
| MACD | `line = EMA_f − EMA_s`; `signal = EMA_sig(line)`; `hist = line − signal` | fast 12, slow 26, signal 9; fast < slow | line: s−1; signal/hist: s+sig−2 | close | line, signal, hist | price | invariant (safe) | Appel/StockCharts; laço `macd(seed="sma")` |
| STOCHASTIC | `%K = 100 (C − LL_k)/(HH_k − LL_k)` (barra atual incluída), `%D = SMA_d(%K)`; HH = LL → NaN | k_period 14 (1–500), d_period 3 (1–100) | k: k−1; d: k+d−2 | high, low, close | k, d | ratio | invariant (safe) | Lane; laço `stochastic` |
| BOLLINGER | `mid = SMA_n`; `upper/lower = mid ± k·σ_n`; `percent_b = (C − lower)/(upper − lower)`; `bandwidth = (upper − lower)/mid` (fração) | period 20 (2–1000), num_std 2.0 (>0–10), ddof 0 (0/1) | n−1 | close | mid, upper, lower, percent_b, bandwidth | price ×3, ratio ×2 | shift ×3, percent_b invariant, **bandwidth unsafe** | Bollinger (2001): σ populacional; laço `bollinger` |
| TRUE_RANGE | `max(H−L, abs(H−C_{t-1}), abs(L−C_{t-1}))` | — | 1 | high, low, close | value | price | invariant (safe) | Wilder; laço `true_range(first="none")` |
| ATR | Wilder do TR, semente = média dos TRs das barras 1..n | period 14; 1–500 | n | high, low, close | value | price | invariant (safe) | Wilder; laço `atr(first="none")` |
| VOLATILITY | desvio (ddof 1) dos últimos n retornos simples `C_t/C_{t-1} − 1` ou log; × √ppy só se `periods_per_year` for dado | period 20 (2–2000), returns simple/log, ddof 1, periods_per_year None (>0) | n | close | value | ratio | unsafe | laço `historical_volatility` |
| ZSCORE | `(C − SMA_n)/σ_n`; σ = 0 → NaN | period 20 (2–1000), ddof 1 | n−1 | close | value | ratio | invariant (safe) | laço `zscore` |
| DONCHIAN | `upper = max(H, n)`, `lower = min(L, n)` (barra atual incluída), `mid = (upper+lower)/2` | period 20; 1–1000 | n−1 | high, low | upper, lower, mid | price | shift (safe) | laço `donchian(include_current=True)` |
| ROLLING_MAX | `max(C_{t-n+1..t})` | period 20; 1–1000 | n−1 | close | value | price | shift (safe) | laço escrito no teste |
| ROLLING_MIN | `min(C_{t-n+1..t})` | period 20; 1–1000 | n−1 | close | value | price | shift (safe) | laço escrito no teste |
| OBV | 0 na primeira barra; `±V_t` conforme `C_t` vs `C_{t-1}`, igual → 0 | — | 0 | close, volume | value | volume | invariant (safe) | Granville; laço `obv` |
| VOLUME_SMA | média dos últimos n volumes | period 20; 1–1000 | n−1 | volume | value | volume | invariant (safe) | laço `sma` |
| RELATIVE_VOLUME | `V_t / média(V_{t-n..t-1})` (barra atual **excluída**); média 0 → NaN | period 20; 1–1000 | n | volume | value | ratio | invariant (safe) | laço escrito no teste |

Regra de dados ausentes: a regra de reinício acima, para todos. Particularidades: ROC exige todas as n+1 barras (não só as pontas); o OBV
reinicia a soma em 0 depois de um buraco (o nível é arbitrário: compare só dentro de uma sequência sem buracos).

### Fontes de referência e tolerâncias

- **Única tabela publicada embutida:** exemplo do RSI da StockCharts ChartSchool (QQQQ, 14 dias, dez/2009–fev/2010; reprodução em
  texto em timestored.com). Os 19 valores impressos (2 casas) são reproduzidos (± 0,005) com os fechamentos de 4 casas publicados na
  suíte aberta github.com/bukosabino/ta, arquivo `test/data/cs-rsi.csv` (coluna Close, conferida dígito a dígito; só os fechamentos
  são usados, a coluna de RSI dela usa outro método). Esses fechamentos arredondam para os de 2 casas da reprodução em texto (testado);
  com os de 2 casas a diferença máxima no RSI é 0,07 (só arredondamento). A semente "primeira variação" não reproduz a tabela.
  (A versão anterior desta lista tinha 5 fechamentos mal transcritos; corrigido após a auditoria, M3.)
- Os demais indicadores: sem tabela publicada citável aqui; conferidos contra as referências independentes em laço
  (`tests/indicator_reference.py`, ou laço escrito no próprio teste, dito no teste) e contra valores derivados à mão.
- Tolerância declarada contra o laço: **bit a bit** para todos, exceto WMA, BOLLINGER, ZSCORE e VOLATILITY (rtol = atol = 1e-12): as
  referências usam `sum()` do Python, compensado desde a 3.12, e `math.log` pode diferir de `np.log` em 1 ulp. Em séries geradas por
  hypothesis (com janelas planas), 1e-12 para todos.

## Paridade com as 9 estratégias (dados com ffill, como o runner entrega)

| Estratégia | Relação | Teste |
|---|---|---|
| SMA_CROSSOVER | SMA = média móvel do pandas (≤ 1e-12); sinais idênticos | `test_sma_crossover` |
| MEAN_REVERSION | ZSCORE(ddof 1) = seu z (≤ 1e-9); sinais idênticos | `test_mean_reversion` |
| BREAKOUT | seus canais = DONCHIAN deslocado 1 barra, bit a bit | `test_breakout_channels_are_donchian_shifted_by_one_bar` |
| VOL_TARGET | VOLATILITY(simple, ddof 1, ppy do run) = sua vol (≤ 1e-9) | `test_vol_target_volatility` |
| MOMENTUM | ROC(n) = 100 × `trailing_return(n, 0)` bit a bit | `test_roc_is_100_times_trailing_return` |
| RSI | **diferença intencional**: semente de Wilder vs primeira variação; janela parada NaN vs 50. Convergem (< 1e-6 após ~20 períodos) | `test_rsi_differs_from_wilder_rsi_early_and_converges` |

Outras diferenças intencionais registradas: BOLLINGER usa σ populacional (MEAN_REVERSION/VOL_TARGET usam amostral; ddof é parâmetro);
DONCHIAN inclui a barra atual; com ffill, uma série encerrada vira cauda constante em que o desvio rolante do pandas é ruído (~1e-9) e o da
biblioteca é exatamente 0 (VOL_TARGET vai ao peso máximo ali; a biblioteca não define volatilidade); nos dados crus a biblioteca reinicia
após barra ausente em vez de enxergar retorno zero.

## Adiados (não nesta fase)

| Indicador | Motivo |
|---|---|
| ADX (+DI/−DI) | fase seguinte (B4.1.0 §11); referência em laço já existe (`indicator_reference.adx`) |
| Ichimoku | fase seguinte; deslocamentos para frente (Senkou) exigem cuidado de causalidade próprio |
| MFI | fase seguinte; referência em laço já existe (`indicator_reference.mfi`) |
| VWAP | precisa de dado intradiário (preço × volume por negócio/intervalo); com barras diárias, um "VWAP" de (H+L+C)/3 × V seria outro indicador com o mesmo nome. Só com dado adequado ou com aviso explícito |

## Testes (marcador `strategy_research`, sem banco)

`tests/unit/test_indicators_core.py` (interface, registro estático, parâmetros, painéis), `test_indicators_values.py` (tabela publicada,
valores à mão, referências em laço no mundo OHLCV e em hypothesis `derandomize=True`, aquecimento exato), `test_indicators_invariance.py`
(truncamento bit a bit em toda barra, classes de invariância, ajuste aditivo, regra de reinício, calendário misto, zero/negativo/inf),
`test_indicators_parity.py` (estratégias), `test_indicators_identity.py` (identidade das 9 intacta; estratégia que lê o registro tem todo
indicador na identidade; mutação de cada indicador muda só o componente dele), `test_indicators_performance.py` (driver empacotado = driver
por grupo de máscara bit a bit, máximo/mínimo por dobramento = laço sequencial, regressão de desempenho 5000 × 500).

## Congelamento dos parâmetros

Os `Params` de um código de indicador nunca mudam depois de publicados: um parâmetro novo ou alterado significa um código de indicador NOVO (pinos literais em `tests/unit/test_rules_freeze.py`); `history_dependent` lista as saídas cujo nível depende de quanto histórico foi carregado (hoje `OBV.value`).
