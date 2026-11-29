# Estratégias

## Interface

```python
class Strategy(ABC):
    code: str            # identificador único (ex. "SMA_CROSSOVER")
    name: str
    version: str         # incremente quando os sinais mudarem
    description: str
    Params: type[StrategyParams]   # modelo pydantic → validação + JSON Schema para a UI

    def warmup_bars(self) -> int: ...                                   # histórico necessário
    def generate_signals(self, data: MarketData) -> pd.DataFrame: ...   # [-1, +1] por ativo
    def generate_positions(self, signals) -> pd.DataFrame: ...          # pesos-alvo
```

`MarketData` dá acesso às barras por ativo (`data.bars[symbol]`) e a painéis
(`data.close`, `data.field("open")`), na base de preço do backtest.

**Regra de ouro**: o valor na linha *t* só pode usar dados até o fechamento de *t*. Nunca
desloque sinais para execução — a engine faz isso. O teste
`tests/unit/test_strategies.py::test_no_lookahead_truncation_invariance` roda
automaticamente para toda estratégia registrada.

## Adicionar uma estratégia

```python
# backend/src/lmf_quant/strategies/rsi.py
from pydantic import Field
from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.registry import register

class RSIParams(StrategyParams):
    period: int = Field(14, ge=2, le=200, description="RSI length (bars)")
    oversold: float = Field(30, ge=0, le=100)
    overbought: float = Field(70, ge=0, le=100)

@register
class RSIMeanReversion(Strategy):
    code, name, version = "RSI", "RSI mean reversion", "1.0.0"
    Params = RSIParams

    def warmup_bars(self): return self.params.period + 1

    def generate_signals(self, data: MarketData):
        ...  # usar apenas rolling/ewm "para trás"
```

Nada mais é necessário: a auto-descoberta registra o módulo, `GET /strategies` passa a listá-lo
e a interface gera o formulário a partir do JSON Schema. Rode `uv run pytest` para passar pelo
teste de look-ahead.

## Versão como gate

`version` é obrigatória de verdade: a identidade da implementação (`strategies/identity.py`, hash do AST da classe, da
base, de `MarketData`, dos auxiliares que ela realmente usa e de `FundamentalsView` quando `uses_fundamentals`) é registrada
na primeira execução de cada (code, version). Um run ou estudo novo com identidade diferente é recusado até o bump da
versão; comentários, docstrings e formatação não contam. Reruns e replays nunca são recusados: anotam a divergência. A
identidade fica em `data_snapshot.strategy` e em `experiment.resolved.strategy_implementation`, fora de `config_hash` e
`spec_hash`.

## Estratégias disponíveis

### BUY_AND_HOLD v1.0.0
Investido desde a primeira barra negociável, pesos iguais. Sem rebalanceamento, a menos que
`rebalance_threshold` seja definido.

### SMA_CROSSOVER v1.0.0
Comprado quando a média móvel simples rápida está acima da lenta; zerado (ou vendido com
`allow_short`) quando abaixo. Sem sinal até a média lenta ter a janela completa.

| Parâmetro | Padrão | Faixa |
|---|---|---|
| `fast_period` | 20 | 2–500 (menor que `slow_period`) |
| `slow_period` | 50 | 3–1000 |
| `allow_short` | false | — |

### MOMENTUM v1.0.0 — momentum de série temporal
Comprado quando o retorno de t−lookback até t−skip supera `threshold`; zerado (ou vendido com
`allow_short` quando abaixo de −threshold). Padrão 252/21 = momentum "12−1". Avaliado na primeira
barra de cada período `rebalance` (padrão mensal).

### MEAN_REVERSION v1.0.0 — reversão por z-score
z = (close − SMA_n) / desvio_n. Entra comprado quando z < −entry_z; sai quando z > −exit_z
(histerese). `allow_short` adiciona o lado simétrico.

### RSI v1.0.0 — reversão por RSI
RSI de Wilder (EMA com α = 1/período). Compra quando RSI < `oversold`; sai quando RSI >
`exit_level`. Aquecimento de 3× o período para a média de Wilder estabilizar.

### BREAKOUT v1.0.0 — canal de Donchian
Compra quando o fechamento rompe a máxima das `entry_window` barras **anteriores**; sai quando
rompe a mínima das `exit_window` barras anteriores.

### DUAL_MOMENTUM v1.0.0 — momentum relativo + absoluto
Ordena os ativos pelo retorno de `lookback`; seleciona os `top_n`; mantém um selecionado apenas
se seu retorno supera `absolute_threshold` (senão a fatia fica em caixa). Cada selecionado
recebe 1/top_n do patrimônio. Faz sentido com 2+ ativos.

### VOL_TARGET v1.0.0 — volatility targeting
Exposição comprada = min(`max_weight`, `target_vol` / vol realizada anualizada da janela
`vol_window`), dividida igualmente entre os ativos; rebalanceada no período `rebalance`
(padrão semanal). Nunca zera a posição, por isso quase não gera trades "ida e volta": avalie
pelas métricas de carteira.

### FUNDAMENTAL_FILTER v1.0.0 — filtro fundamentalista point-in-time (Fase C)

Mantém, com pesos iguais, os ativos cuja métrica passa do limite em cada rebalanceamento.
- **Métricas:** normalizadas (`roic`, `roe`, `net_debt_to_ebitda`, `revenue`...) ou de valuation
  (`ev_ebitda`, `dividend_yield`, `market_cap`, `enterprise_value`).
- **Fundamentos:** a estratégia declara `uses_fundamentals = True` e lê os dados de
  `MarketData.fundamentals` com `as_of` = data da barra.
- **Sem dado** (DATA NOT AVAILABLE): o ativo não é selecionado.
- **Nenhum ativo selecionado:** carteira em caixa.
- **Histórico de preço:** com métricas de valuation, a estratégia pede 300 barras de aquecimento
  (contagem de ações e janela de proventos).

| Parâmetro | Padrão | Faixa |
|---|---|---|
| `metric` | `roic` | métricas normalizadas ou de valuation |
| `threshold` | 0.15 | razões como fração (0.15 = 15%) |
| `direction` | `above` | `above` (métrica > limite) ou `below` (métrica < limite) |
| `basis` | `ttm` | `ttm` ou `fy` |
| `rebalance` | `monthly` | `monthly`, `quarterly`, `daily` |

## Parâmetros de rebalanceamento

`rebalance` ∈ `D` (diário), `W` (semanal), `M` (mensal), `Q` (trimestral) — ver
BACKTEST_METHODOLOGY §4.
