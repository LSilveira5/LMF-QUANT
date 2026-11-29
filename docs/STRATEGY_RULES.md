# Gramática de regras de estratégia (B4.1.2)

Pacote `backend/src/lmf_quant/strategies/rules/`, dentro do escopo de identidade das estratégias. Define a árvore declarativa que a
estratégia interpretadora `RULE_BUILDER` (B4.1.3a, `strategies/rule_builder.py`, seção *RULE_BUILDER* abaixo) executa: gramática
completa (`grammar_version` 1), validação semântica por caminho, avaliação causal das condições, forma canônica congelada e, desde a
B4.1.3a, pesos-alvo (`weights.py`). Nenhuma estratégia é registrada no pacote e nenhuma das 9 estratégias existentes o importa
(identidade delas intacta, `test_rules_identity.py`).

| Módulo | Conteúdo |
|---|---|
| `grammar.py` | modelos pydantic fechados (`extra="forbid"`), congelados, uniões discriminadas por `kind` (`type` nos parâmetros livres); limites `MAX_*`; `Issue` (caminho, código, mensagem; caminho e mensagem cortados em 300 caracteres) e `RuleValidationError` (subclasse do `ValidationError` de domínio → 422); leitor `read_v1` com pré-varredura iterativa do JSON |
| `canonical.py` | texto canônico, `definition_hash`, registros estáticos `READERS = {1: read_v1}` e `WRITERS = {1: write_v1}`, tabela de campos por nó (`_V1_FIELDS`); uma instância de `RuleTree` é sempre lida de novo (uma cópia feita com `model_copy(update=...)` nunca é confiada sem leitura) |
| `validate.py` | `validate_definition` (nunca levanta: devolve erros e avisos por caminho, aquecimento, hash — inclusive para inteiros enormes e cópias inválidas), `require_valid` (levanta), `substitute` (parâmetros livres), `tree_warmup` |
| `evaluate.py` | `evaluate` (entrada e saída → `Truth` T×N de três valores), `evaluate_condition`, `position_state` (máquina de estados long-only); `evaluate_exits` / `evaluate_sizing` levantam `NotEvaluatedInGrammarV1` (o dimensionamento é avaliado em `weights.py`) |
| `weights.py` (B4.1.3a; saídas B4.1.4) | `target_weights` (árvore concreta → pesos-alvo T×N: máquina de estados com capacidade e bloco de saídas, dimensionamento, rebalanceamento), `exit_decisions` (motivo de cada saída decidida), `held_state`; despachos estáticos `_SIZES` e `_EXITS`; `EXIT_REASONS` (ordem de prioridade) |

## A árvore (grammar_version 1)

**Sem padrões.** Todo campo de todo nó é obrigatório; um campo anulável (`exit`, `max_positions`) é escrito como `null`. O leitor
nunca injeta valor (revisão H5) e os parâmetros de cada indicador também precisam estar completos (a árvore não depende de padrão
da biblioteca). Um editor pode preencher padrões ao **criar** a árvore; o leitor nunca. **Toda escolha que uma fase seguinte
precisa implementar é um campo explícito**, mesmo quando a v1 só admite um valor (`side: "long"`, `on_conflict: "exit"`, e os campos
de saídas e dimensionamento abaixo): um valor novo no futuro é mudança aditiva, nunca v2.

```json
{
  "grammar_version": 1,
  "parameters": {
    "fast": {"type": "int", "default": 10, "min": 2, "max": 50},
    "slow": {"type": "int", "default": 30, "min": 20, "max": 200}
  },
  "entry": {"kind": "compare", "op": "crosses_above",
            "left":  {"kind": "indicator", "code": "SMA", "params": {"period": "$fast"}, "output": "value", "lag": 0},
            "right": {"kind": "indicator", "code": "SMA", "params": {"period": "$slow"}, "output": "value", "lag": 0}},
  "exit":  {"kind": "compare", "op": "crosses_below",
            "left":  {"kind": "indicator", "code": "SMA", "params": {"period": "$fast"}, "output": "value", "lag": 0},
            "right": {"kind": "indicator", "code": "SMA", "params": {"period": "$slow"}, "output": "value", "lag": 0}},
  "position": {"side": "long", "on_conflict": "exit", "cooldown_bars": 0},
  "exits": [],
  "sizing": {"kind": "equal_weight", "basis": "active", "max_positions": null, "selection": "held_then_symbol"},
  "rebalance": "D"
}
```

**Números.** Inteiro é `int` do Python (nunca `bool`, nunca inteiro numpy); real é float finito (inteiro aceito onde se espera
real). Inteiro com mais de 308 dígitos é recusado com erro de leitura (não estoura). **Dentro de `params` de indicador, valor
integral é escrito como inteiro** (`2`, não `2.0`; `period: 20.0` é recusado na leitura): o texto canônico escreve os dois igual, e
assim uma árvore recusada nunca compartilha o texto de uma válida.

### Operandos

| `kind` | Campos | Classe de unidade |
|---|---|---|
| `indicator` | `code` (do registro estático `INDICATORS`), `params` (**todos** os parâmetros do indicador; valor ou `"$nome"`), `output`, `lag` (barras, 0–1000) | `invariance[output]` do indicador |
| `price` | `field` ∈ open/high/low/close/volume, `lag` (barras, 0–1000, nunca negativo) | `price` (volume: `volume`) |
| `constant` | `value` (número finito ou `"$nome"`), `unit` ∈ price/ratio/volume/price_volume | a declarada — distingue constante em unidade de preço de razão |
| `scaled` | `operand` (um operando `indicator` ou `price`), `factor` (0 < fator ≤ 1000, ou `"$nome"`; adimensional) | a do operando (fator adimensional preserva a classe) |

`scaled` = operando × fator: `close > 1.02 × SMA`, `volume > 2 × VOLUME_SMA`, `SMA_rápida > 1.05 × SMA_lenta`. O `lag` é o do
operando interno; um produto que estoura para ±inf é desconhecido (nunca verdadeiro). Não se escala um `scaled` (escreva um fator
só) nem uma constante (escreva a constante): erro de leitura em `….operand`. **Fronteira da v1:** `scaled` é a única aritmética —
não há soma, subtração nem divisão entre operandos.

```json
{"kind": "compare", "op": ">", "left": {"kind": "price", "field": "close", "lag": 0},
 "right": {"kind": "scaled", "factor": 1.02,
           "operand": {"kind": "indicator", "code": "SMA", "params": {"period": 50}, "output": "value", "lag": 0}}}
```

`lag` conta as barras **da própria listagem** (linha sem pregão dela não conta). Parâmetro livre como operando = constante com
`"value": "$nome"` (uma só forma, um só hash).

### Condições

| `kind` | Campos | Significado |
|---|---|---|
| `compare` | `op` ∈ `>`, `>=`, `<`, `<=`, `crosses_above`, `crosses_below`; `left`, `right` | `crosses_above`: `left > right` na barra **e** `left <= right` na barra anterior da listagem; `crosses_below`: `<` agora e `>=` antes |
| `and`, `or` | `conditions` (1 a 64) | lógica de Kleene (abaixo) |
| `not` | `condition` | |
| `persist` | `condition`, `bars` (1–1000 ou `"$nome"`) | verdadeira quando a condição é verdadeira nas últimas `bars` barras da listagem (a atual incluída) |

### Posição, saídas, dimensionamento, rebalanceamento

Saídas no nível do sinal (decisão D1, opção A; revisão H9): toda saída é decidida com fechamentos até a barra t e executada em T+1
pelo motor atual. Os campos de valor único abaixo nomeiam essas escolhas.

- `position`: `side` = `"long"`, `on_conflict` = `"exit"` (saída vence entrada na mesma barra), `cooldown_bars` (0–1000): depois de
  sair por **qualquer** saída (condição ou bloco), entradas ignoradas nas `cooldown_bars` barras seguintes da listagem.
- `exit`: a **saída por condição** (null = nenhuma). O bloco `exits` contém as demais.
- `exits`: **no máximo uma por tipo, escritas na ordem `stop_loss, atr_stop, trailing_stop, take_profit, time_stop, reversal`**
  (fora dessa ordem: erro `exits_order` no caminho; assim a ordem não muda o hash). A mesma ordem é a prioridade do motivo
  registrado quando várias disparam na mesma barra, e a saída por condição vem depois de todas. Avaliação: `RULE_BUILDER`
  1.1.0 (B4.1.4), seção *Saídas automáticas* abaixo.

| `kind` | Campos | Significado |
|---|---|---|
| `stop_loss` | `fraction` (0 < f < 1), `reference: "entry_close"`, `trigger: "close"` | sai quando o fechamento cai `fraction` abaixo do fechamento da barra cujo sinal abriu a posição |
| `atr_stop` | `period`, `multiple` (0 < m ≤ 50), `trailing` (bool), `reference: "entry_close"`, `anchor: "highest_close"`, `atr: "current"`, `trigger: "close"` | distância = `multiple` × ATR(`period`) **da barra avaliada** (não a da entrada); abaixo de `reference` (fixo) ou, com `trailing`, abaixo de `anchor` |
| `trailing_stop` | `fraction` (0 < f < 1), `anchor: "highest_close"`, `trigger: "close"` | sai quando o fechamento cai `fraction` abaixo do maior fechamento desde a barra do sinal de entrada (inclusive) |
| `take_profit` | `fraction` (0 < f ≤ 10), `reference: "entry_close"`, `trigger: "close"` | sai quando o fechamento sobe `fraction` acima da referência |
| `time_stop` | `bars` (1–10000) | sai na `bars`-ésima barra da listagem depois da barra do sinal de entrada (barras próprias, ausentes incluídas) |
| `reversal` | — | sai quando a condição de entrada é **sabidamente falsa** |

- `sizing` — todos com `max_positions` (1–10000, `"$nome"` ou `null` = sem limite) e `selection: "held_then_symbol"` (posições já
  abertas mantêm a vaga; entradas novas da mesma barra preenchem as vagas livres em ordem crescente do símbolo — determinístico e
  independente da ordem das colunas):

| `kind` | Campos próprios | Significado |
|---|---|---|
| `equal_weight` | `basis: "active"` | 1 / número de posições ativas (uma ativa em N listagens pesa 100 %) |
| `fixed_fraction` | `fraction` (0 < f ≤ 1) | cada posição ativa pesa `fraction`; total acima de 1 é reescalado para 1 (sem alavancagem na v1) |
| `volatility_scaled` | `target` (anualizado, 0 < t ≤ 5), `volatility`, `max_weight` (0 < w ≤ 1), `when_undefined: "zero_weight"` | peso `min(max_weight, target / vol anualizada)`, total reescalado para 1; `volatility` é VOLATILITY com `periods_per_year: null` (o interpretador anualiza pelo calendário do run: 252 bolsas, 365 cripto/misto); onde a vol é desconhecida (NaN) ou 0 o peso-alvo é 0 (não entra; posição aberta é encerrada) — nunca se inventa peso. Um operando de vol com `lag` > 0 é aceito (vol defasada) |

- `rebalance` ∈ `D`, `W`, `M`, `Q` (os valores de `helpers.RebalanceFreq`): quando os pesos de posições já abertas voltam ao alvo do
  dimensionamento; entradas e saídas agem na barra em que disparam (definição para B4.1.3a).

Exemplo com todas as partes: `tests/rules_trees.py::full_tree` (texto canônico fixado em `test_rules_canonical.py`).

### Parâmetros livres (revisão H6)

`parameters` declara `{nome: {type: int|float, default, min, max}}` (nome `lower_snake`, até 32 caracteres, no máximo 16);
`"$nome"` é aceito onde a gramática aceita número: parâmetros de indicador, constantes, fator do `scaled`, `lag`, `persist.bars`,
`cooldown_bars`, campos das saídas e do dimensionamento (`max_positions` inclusive).

- **Grades (decisão B4.1.2):** sensibilidade e walk-forward endereçam um parâmetro livre pela chave `"$nome"` (que nenhum campo de
  schema de estratégia pode ter). Por isso **não há nomes reservados** (`RESERVED_NAMES` vazio, final e fixado).
- `substitute(tree, {nome: valor})` troca cada referência pelo valor (padrões nos demais), devolve uma árvore concreta (sem
  `parameters`) e confere tipo e intervalo. Valor de parâmetro `int` é `int` do Python: **o código da grade converte inteiros numpy**
  (`np.arange` → `int(x)`), que são recusados (`assignment_type`).
- Tipo estrito por posição: parâmetro `float` só onde a posição aceita real (`param_type` em posição inteira ou `Literal`); parâmetro
  `int` num campo `Literal` de indicador (ex.: `ddof`) só se **todo** valor do intervalo é um dos literais (até 1000 valores).
- O hash de uma árvore com `"$f"` (padrão 10) difere do da mesma árvore com o literal 10, e muda se só o intervalo `[min, max]`
  mudar: a definição inclui a grade. A chave de `prior_trials` (H10) não é afetada.

## Validação (antes de qualquer execução)

Erros com caminho exato (`entry.conditions[1].right.params.period`) e código estável. Leitura (`schema.<tipo pydantic>`): campo
ausente (no próprio campo), campo desconhecido, tipo errado — sem coerção: booleano, inteiro numpy, `"20"`, `20.0` onde se exige
inteiro (inclusive dentro de `params`), `lag` negativo, `$ref` malformada (inclusive com quebra de linha final) são recusados;
`grammar_version` lido primeiro (desconhecido → erro). Semântica:

| Código | Regra |
|---|---|
| `unknown_indicator`, `unknown_output` | código fora do registro; saída que o indicador não tem |
| `missing_params` | parâmetro do indicador não escrito |
| `invalid_params` | delegado ao `Params` do próprio indicador (limites, `fast < slow`, literais, booleanos recusados), no padrão **e em todo canto da caixa** dos parâmetros livres usados naquela chamada (mensagem diz o canto: `with $f=30, $s=20`) |
| `param_type` | parâmetro `float` numa posição inteira ou `Literal` (da gramática ou de um indicador) |
| `param_bounds` | intervalo [min, max] fora do que a posição aceita (ou, num `Literal`, algum valor do intervalo fora dos literais) |
| `param_undeclared`, `param_unused` | referência sem declaração; declaração sem uso (variar um parâmetro inerte inflaria tentativas) |
| `unit_mismatch` | lados de classes de unidade diferentes (`price` × `ratio`, `volume` × `price`, …); `price` × `price` e `volume` × `volume` ok |
| `constant_comparison` | duas constantes (comparação que não depende dos dados) |
| `duplicate_exit`, `exits_order`, `sizing_volatility` | tipo de saída repetido; bloco fora da ordem `EXIT_KINDS`; dimensionamento por volatilidade sem VOLATILITY ou com `periods_per_year` escrito |
| `limit_*` | ver *Limites* |

**Avisos estruturados** (o interpretador mostra conforme os dados do run — B4.1.0 §10 "Médios"):

| Código | Quando |
|---|---|
| `scale_dependent_constant` | quantidade não adimensional comparada com constante ≠ 0: não invariante ao ajuste por proventos/desdobramentos (o nível passado depende de eventos posteriores); comparar com 0 é teste de sinal, invariante |
| `additive_unsafe` | saída de indicador com `additive_safe` falso (ROC, VOLATILITY, `BOLLINGER.bandwidth`): razões sobre futuros contínuos com ajuste aditivo |
| `additive_dependent` | os dois lados não se movem juntos sob o ajuste aditivo (deslocamento c): nível de preço (move c) contra algo que não desloca (constante, diferença como ATR/MACD), ou nível escalado por k (move k·c) contra nível com outro fator (`close > 1.02 × SMA`); mesmo fator dos dois lados (literal igual ou o mesmo `$nome`) não gera aviso |
| `history_dependent` | uma saída cujo NÍVEL depende de quanto histórico foi carregado (`IndicatorSpec.history_dependent`: hoje `OBV.value`, soma acumulada desde a primeira barra e reiniciada após barra ausente) é comparada: o sinal numa data muda com o aquecimento carregado, não só com os dados da janela. Médias recursivas (EMA, RSI, ATR) não entram: a semente é esquecida geometricamente |
| `degenerate_condition` | os dois lados são o mesmo operando (`>`, `<` e cruzamentos nunca verdadeiros; `>=`, `<=` sempre verdadeiros onde conhecidos) |
| `entry_equals_exit` | a saída é a própria entrada: a saída vence toda barra, a árvore nunca fica comprada |
| `no_exit` | sem saída por condição e sem bloco de saídas: uma posição aberta nunca é encerrada |

### Limites

Profundidade de condições 16; 256 nós; 64 filhos por grupo; 16 parâmetros; 4 referências por chamada de indicador; **32 chamadas
distintas de indicador contadas com os parâmetros livres não resolvidos** (substituir só pode juntar duas chamadas, nunca separar:
o limite vale para toda atribuição dentro dos intervalos); aquecimento 5000 barras (nos limites superiores); `lag` 1000, `persist`
1000, `cooldown_bars` 1000, `time_stop` 10000, `max_positions` 10000; texto de parâmetro/código 64 caracteres. Pré-varredura do JSON
sem recursão: 44 níveis, 1024 objetos+listas, 256 entradas por objeto/lista, 256 caracteres por chave ou texto (códigos
`limit_depth`, `limit_nodes`, `limit_width`, `limit_text`, `limit_parameters`, `limit_refs`, `limit_indicators`, `limit_warmup`).

## Avaliação

Cada condição vira um `Truth` (T×N, índice e colunas dos painéis): `known` (valor determinado), `value` (verdadeiro; implica
`known` — **desconhecido nunca é verdadeiro**), `defined` (todo operando da subárvore tem valor naquela barra).

- **Causal:** o valor em t usa só dados até o fechamento de t (indicadores causais, lags e cruzamentos olham para trás, persistência
  olha para trás). Provado bit a bit em toda barra sobre árvores **geradas** (hypothesis, `derandomize=True`, e o gerador
  independente da auditoria), não só padrões.
- **Por coluna:** resultado independente das outras colunas e da ordem delas.
- **Barras:** linha com `present` falso não é barra da listagem — tudo desconhecido ali, e ela não entra em lag, cruzamento nem
  janela de persistência. Linha presente com entrada NaN é barra ausente: os operandos são NaN (o indicador reinicia, regra da
  biblioteca) e as condições que a leem ficam desconhecidas.
- **Lógica de três valores (Kleene forte, U = desconhecido):** comparação U se algum lado é NaN; `not` T↔F, U→U; `and` F se algum F,
  senão U se algum U, senão T; `or` T se algum T, senão U se algum U, senão F; cruzamento precisa de **duas barras consecutivas
  conhecidas** da listagem (a primeira barra é U); `persist(N)` F se alguma das N últimas barras é F, T se todas são T (exige N
  barras), senão U.
- **Indicadores** pelo registro estático, memoizados por avaliação (uma computação por código + parâmetros, qualquer que seja o
  número de ocorrências, lags ou fatores); a memória guarda só as saídas que a árvore lê.
- **Despacho:** todo tipo de nó de condição e de operando, de verificação e de aquecimento passa por dicionário literal estático
  (`_CONDITIONS`, `_OPERANDS`, `_ORDER`, `_CROSSES`, `_CONDITION_CHECKS`, `_OPERAND_CHECKS`, `_EXIT_CHECKS`, `_SIZING_CHECKS`,
  `_WARMUP_*`) — revisão H7. Funções auxiliares (contagem de chamadas, saídas lidas, a parte de saídas do aquecimento) ramificam por
  `kind` com `if` estático (visível à identidade).

**Máquina de estados** (`position_state`, long-only): comprado a partir da barra em que a entrada é verdadeira; zerado a partir da barra
em que a saída é verdadeira; **saída vence** entrada na mesma barra; entrada desconhecida não entra e saída desconhecida não sai;
depois de sair, entradas ignoradas nas `cooldown_bars` barras seguintes da listagem (barras ausentes contam, linhas sem pregão não);
em linha sem pregão da listagem o estado se mantém. Com bloco de saídas não vazio levanta `NotEvaluatedInGrammarV1` (nunca ignora
em silêncio: o bloco é avaliado pelo interpretador, `weights.py`, desde a B4.1.4 — como o dimensionamento). Toda árvore validada
avalia em toda atribuição dentro dos intervalos sem outro erro.

## Aquecimento

`ValidationReport.warmup` (parâmetros no padrão), `warmup_max` (todos no limite superior) e `warmup_parts` (entry, exit, exits,
sizing, total): barras de uma listagem antes de todo operando da parte estar definido, numa série sem barra ausente e sem razão
indefinida. Preço: `lag`; indicador: aquecimento da saída + `lag`; `scaled`: o do operando; constante: 0; `>`/`>=`/`<`/`<=`: máximo
dos lados; cruzamento: máximo + 1; and/or/not: máximo dos filhos; persist: filho + N − 1; total: máximo de entrada, saída, bloco de
saídas (ATR do `atr_stop`) e dimensionamento (sua volatilidade). Exato: em toda árvore gerada, `defined` é falso antes e verdadeiro a
partir dessa barra. Antes dele o resultado ainda pode ser **conhecido** por absorção (F and U = F). `warmup_max` é o máximo sobre a
caixa porque o aquecimento de todo indicador é não decrescente em cada parâmetro inteiro (testado). O aquecimento do OBV é 0, mas seu
nível depende do histórico carregado (aviso `history_dependent`).

## Canonicalização, versionamento e congelamento

- A árvore carrega `grammar_version`; `READERS`/`WRITERS` (dicionários literais) mapeiam cada versão ao seu leitor/escritor.
- Texto canônico v1: JSON com chaves ordenadas por ponto de código, sem espaços, só ASCII; strings com o escape de `json.dumps`;
  `true`/`false`/`null`; inteiro em decimal; real finito de valor inteiro com |x| < 2^53 escrito como inteiro (`2.0` → `2`,
  `-0.0` → `0`), qualquer outro real no `repr` mais curto do Python (`0.1`, `1e-05`, `1e+16`). Listas mantêm a ordem (trocar a
  ordem de filhos de `and`/`or` muda o hash; o bloco de saídas tem ordem única). O escritor v1 emite exatamente os campos da tabela
  `_V1_FIELDS` e recusa um nó cujos campos mudaram.
- **Validar antes de canonicalizar:** o texto é definido para árvores válidas. Ida e volta `read_definition(json.loads(
  canonical_text(t))) == t` vale por igualdade do Python (um real integral de uma posição real volta como o mesmo valor).
- `definition_hash` = SHA-256 do texto canônico. Informativo: a árvore viaja em `config.parameters` e já entra em `config_hash`
  (B4.1.0 §6.2.4); o hash não entra sozinho em nenhum hash gravado.
- **Congelamento (auditoria M3, `tests/unit/test_rules_freeze.py`, pinos literais):** (a) o JSON Schema de todo nó da v1 (sem
  títulos/descrições); (b) todos os `MAX_*`, intervalos e constantes (`EXIT_KINDS`, padrões, `RESERVED_NAMES`); (c) o JSON Schema
  dos `Params` de cada um dos 18 indicadores. Uma árvore gravada continua lendo e validando igual para sempre (reproduções revalidam
  a árvore de `config.parameters`).
- **Política:** mudança aditiva é permitida na v1 quando toda árvore existente lê, escreve e valida igual (código de indicador novo,
  tipo de nó novo, valor novo de enum); qualquer mudança num nó, campo, limite ou intervalo existente exige um leitor novo
  (`grammar_version` 2). **Um parâmetro novo ou alterado significa um código de indicador NOVO; os `Params` de um código existente
  nunca mudam** (código novo acrescenta pino; pino existente nunca muda; código fixado nunca some).
- Texto e hash de 6 árvores representativas fixados literalmente em `test_rules_canonical.py` — **nunca** atualizar os pinos para
  passar um teste.

## Identidade: nada fora do alcance da identidade (auditoria H1)

A identidade de implementação (`strategies/identity.py`, congelada com os 9 hashes) segue nomes: um módulo importado só pelo efeito
colateral, ou código num `__init__` de pacote, rodaria sem ser componente da identidade. A regra, verificada estaticamente por
`tests/import_guard.py` / `tests/unit/test_strategies_import_guard.py`:

1. todo `__init__.py` sob `lmf_quant/strategies/` contém só docstring, imports simples e `__all__`;
2. em `strategies/indicators/` e `strategies/rules/`, todo import de módulo do projeto no nível do módulo liga um nome que o código
   do módulo LÊ (`__all__` não conta) — nenhum import só por efeito colateral;
3. nesses pacotes, nenhuma instrução no nível do módulo muda estado: só docstring, imports, `def`/`class` (decorador só
   `dataclass`), atribuição a nome simples e `<Classe>.model_rebuild()` de classe do próprio módulo — nada de monkeypatch,
   `X[k] = …`, `setattr`, decorador de registro, `if`/`for` no nível do módulo.

O nível de cima de `strategies/` (as 9 estratégias com `@register` e o `del` de `base.py`) não muda: suas violações atuais estão
fixadas literalmente, e nenhuma nova pode aparecer. O guarda dispara nos dois ataques da auditoria (cópias renomeadas) e em outras
cinco formas do mesmo buraco.

## RULE_BUILDER (B4.1.3a)

Estratégia interpretadora registrada (`strategies/rule_builder.py`, código `RULE_BUILDER`, versão 1.1.0 desde a B4.1.4 — a 1.0.0
recusava o bloco de saídas —, subclasse de
`RawPanelStrategy`: lê os painéis crus). **`Params` = a árvore**; ela viaja em `config.parameters`, portanto já entra em
`config_hash` e `spec_hash` sem nenhum campo novo. Os pesos-alvo saem pelo mesmo contrato das 9 estratégias (`generate_signals` =
pesos no fechamento de t; `generate_positions` devolve os próprios pesos); execução T+1, custos, eventos, contabilidade,
métricas, snapshots, estudos, jobs e comparação são o caminho atual.

**Validação e forma canônica (revisão H5).** `interpreter_report` = `validate_definition` + os avisos próprios do interpretador
sobre o bloco de saídas (`additive_exit_fraction`, abaixo). A versão 1.0.0 recusava todo bloco `exits` não vazio (erro
`exit_not_evaluated` em `exits[i]`); a 1.1.0 executa todos os tipos e não recusa nada além da gramática v1. Validar antes de canonicalizar:
`canonical_parameters` devolve a forma canônica congelada (leitor/escritor da `grammar_version`, nada injetado). O mesmo valor é
gravado em `BacktestConfig.parameters` **só para este código** (validador de `BacktestConfig`): duas grafias da mesma árvore
dão o mesmo `config_hash`; reler uma configuração gravada dá o mesmo hash (idempotente); uma gramática futura não muda o texto
de uma árvore v1 (leitores por versão). Árvore inválida → `RuleValidationError` (422, erros por caminho, `location`) em toda
porta de criação: `POST /backtests`, `POST /jobs` (backtest, sensitivity, walk_forward, candidatos de strategy_comparison),
`POST /experiments` e `POST /research/*`, antes de qualquer download ou linha de job/experimento.

**Pesos (`weights.target_weights`; leituras conservadoras onde o texto deixava margem, fixadas por teste em
`test_rule_builder.py`):**

- **Estado:** a máquina de `position_state` (entrada VERDADEIRA entra, saída VERDADEIRA sai, saída vence, desconhecido não age,
  `cooldown_bars` em barras próprias, estado mantido em linha sem pregão) mais duas regras do dimensionamento:
  - **capacidade** (`max_positions` = K): no máximo K listagens compradas no fechamento. `held_then_symbol`: quem estava
    comprado e não sai na barra mantém a vaga; vagas liberadas pelas saídas da barra ficam livres na própria barra; as entradas
    novas da barra preenchem as vagas em ordem crescente do símbolo (ordem de ponto de código do rótulo da coluna). Uma entrada
    recusada por falta de vaga **não** é tomada (nem estado nem cooldown) e volta a concorrer em qualquer barra posterior em que a
    entrada ainda seja verdadeira (a máquina é por nível, como `position_state`);
  - **`volatility_scaled` com `when_undefined: zero_weight`:** numa BARRA da listagem em que a volatilidade é desconhecida (NaN)
    ou 0 a listagem não entra e uma posição aberta é encerrada — saída forçada, conta como saída (cooldown). Em linha sem pregão
    nada é decidido (estado e volatilidade da última barra própria);
  - **ausência (auditoria M1):** uma listagem sem NENHUMA barra própria nas últimas `STALE_ROWS` = **21** linhas
    consecutivas do índice do run (dados encerrados, suspensão longa, deslistagem) fica AUSENTE a partir dessa linha: a
    posição é encerrada (é uma saída: o cooldown conta nas barras próprias quando ela voltar), não ocupa vaga e nenhum
    dimensionamento a conta. Volta só por uma entrada VERDADEIRA numa barra própria. Causal: a decisão em t conta as linhas
    ≤ t desde a última barra da listagem (nunca se sabe que "esta foi a última barra"). Por que 21: maior que todo
    fechamento regular visto de um índice 24/7 (fim de semana 2 linhas; Natal/Ano-Novo até 4–5; Ano-Novo chinês ou Golden
    Week até 10; o fechamento de 8 pregões do mundo de teste, 12), de modo que um feriado nunca encerra posição numa carteira
    mista; preço: uma listagem morta segura a vaga e o peso por até 20 linhas. Em frequência semanal/mensal as linhas são
    semanas/meses (a constante é em linhas). **O que o motor faz com isso** (lido em `backtest/engine.py` e `runner._redemptions`):
    uma listagem deslistada já foi convertida em caixa na sua última barra e alvos depois disso são ignorados (com a regra, o
    alvo vai a 0 e os demais pesos são recalculados, então o caixa da deslistagem volta a ser investido, em vez de "ficar
    parado a menos que outros alvos mudem"); uma listagem cujos dados acabam sem deslistagem: a ordem de venda fica pendente
    até uma barra própria (nunca executada, posição marcada ao último preço, aviso `data_ends` do runner) e, com
    `max_leverage` ≤ 1, as compras das demais são limitadas ao caixa disponível — nenhuma alavancagem nem ordem a preço
    inexistente; numa suspensão que volta, a venda executa na primeira barra de volta (T+1), e uma reentrada só é decidida no
    fechamento de uma barra própria.
  Sem capacidade, sem dimensionamento por volatilidade e sem ausência o estado é bit a bit o de `position_state` (testado).
- **Tamanho:** `equal_weight` 1/(número de comprados); `fixed_fraction` `fraction` cada, total reescalado para 1 só acima de 1;
  `volatility_scaled` `min(max_weight, target / (vol × √ppy))` cada, `ppy` = calendário do run (`MarketData.periods_per_year`:
  252 bolsas, 365 cripto/misto), total reescalado para 1 só acima de 1. **Calendários misturados (auditoria M2):** a
  volatilidade é calculada nas barras PRÓPRIAS de cada listagem, mas anualizada pelo fator ÚNICO do run (convenção do motor:
  um `periods_per_year` por run). Numa carteira com uma listagem 24/7 o fator é 365, então a volatilidade anualizada de uma
  listagem de bolsa sai √(365/252) ≈ 1,20 × a de pregões e seu peso ≈ 17 % menor que num run só de bolsa, onde o
  `max_weight` não limita. O run diz isso com o aviso `rule_tree_volatility_mixed_calendars`. Sem alavancagem e sem venda a descoberto: todo peso em
  [0, 1], soma ≤ 1 (até um arredondamento da divisão); desconhecido nunca vira entrada nem peso.
- **Rebalanceamento** (`helpers.rebalance_mask`, primeira barra de cada período do índice do run; `W` = semanas de sábado a
  sexta (W-FRI), `M` / `Q` = mês / trimestre civil): num índice só de dias úteis a primeira barra da semana é a segunda-feira;
  num run misto com uma listagem 24/7 é o SÁBADO, que não é barra das listagens de bolsa — o tamanho por volatilidade delas
  nesse rebalanceamento é o da última barra própria (sexta), mesma convenção das 9 estratégias. Os pesos são recalculados
  numa barra de rebalanceamento E em toda barra em que o conjunto de comprados muda (entrada/saída age na barra em que dispara e
  os demais pesos são recalculados junto, então a soma nunca passa de 1); nas outras barras cada peso é o da barra anterior. Para
  `equal_weight` e `fixed_fraction` os tamanhos só mudam com o conjunto (o rebalanceamento não muda nada); para
  `volatility_scaled` é quando a volatilidade é lida de novo. Se o motor negocia de volta uma posição que derivou com alvo
  inalterado é regra do motor (`rebalance_threshold`), não da árvore.
- **Aquecimento:** `warmup_bars()` = aquecimento exato da árvore com os parâmetros livres no padrão (`tree_warmup(substitute)`).

**Saídas automáticas — o bloco `exits` (B4.1.4, `RULE_BUILDER` 1.1.0; decisão D1, opção A).** Toda saída do bloco é decidida
no FECHAMENTO de uma barra t da listagem, só com dados até t, para uma posição comprada no fechamento da linha anterior, e
executada pelo motor atual em T+1 como qualquer mudança de alvo (abertura ou fechamento seguinte, conforme `execution`). Não há
preço intradiário nem regra nova de motor. Por listagem comprada a máquina guarda três números, fixados na barra cujo sinal
de entrada abriu a posição:

- **referência** (`reference: entry_close`) = o fechamento dessa barra — **não o preço de execução**, que o motor obtém em T+1;
- **âncora** (`anchor: highest_close`) = o maior fechamento desde essa barra (inclusive), atualizado a cada barra própria com
  fechamento conhecido;
- **barras mantidas** = linhas próprias da listagem desde essa barra (barras ausentes contam; linhas sem pregão dela não).

| `kind` | Dispara no fechamento de t quando | Entrada desconhecida |
|---|---|---|
| `stop_loss` | fechamento ≤ referência × (1 − `fraction`) | fechamento NaN: não dispara |
| `atr_stop` | fechamento ≤ (âncora se `trailing`, senão referência) − `multiple` × ATR(`period`) **de t** | fechamento ou ATR NaN (aquecimento, ou as barras depois de uma barra ausente — regra de reinício da biblioteca): não dispara |
| `trailing_stop` | fechamento ≤ âncora × (1 − `fraction`) | fechamento NaN: não dispara |
| `take_profit` | fechamento ≥ referência × (1 + `fraction`) | fechamento NaN: não dispara |
| `time_stop` | barras mantidas ≥ `bars` (dispara na `bars`-ésima linha própria depois da barra de entrada, **mesmo se o fechamento dela for desconhecido**: a entrada desta saída é a contagem, que é conhecida) | — |
| `reversal` | a condição de entrada é **sabidamente falsa** em t | entrada desconhecida: não dispara |

Os limites são inclusivos (`≤`, `≥`) e comparados em ponto flutuante binário, **sem tolerância**: um limite exato em decimal
pode não disparar — referência 6,0 e stop de 1 %: 6,0 × 0,99 = 5,9399999999999995, então um fechamento de 5,94 NÃO dispara;
take profit de 1 %: 6,0 × 1,01 = 6,0600000000000005, então 6,06 não dispara (fixado por teste). Em linha sem pregão da listagem
nada é decidido. Nada é inventado: um dado desconhecido nunca dispara uma saída nem cria uma.

**Prioridade e interação (fixadas por teste, `test_rule_builder_exits.py`):**

| Situação | Regra |
|---|---|
| várias saídas na mesma barra | UMA saída; o motivo registrado é o primeiro destes nove, nesta ordem (`EXIT_REASONS`): 1 `stop_loss`, 2 `atr_stop`, 3 `trailing_stop`, 4 `take_profit`, 5 `time_stop`, 6 `reversal` (1–6 = a ordem `EXIT_KINDS`), 7 `condition` (saída por condição), 8 `volatility_undefined` (saída forçada: dimensionamento por volatilidade sem vol), 9 `absent` (saída forçada: regra de ausência, `STALE_ROWS`). Fixado por teste em cadeia (cada um vence os seguintes quando disparam juntos). Na prática `take_profit` nunca dispara junto de um stop (os níveis se excluem), e `absent` nunca divide a linha com outro motivo (só acontece em linha sem pregão, onde nada mais é decidido) |
| entrada e saída verdadeiras na mesma barra | saída vence (`on_conflict: exit`): comprado sai; zerado com saída por condição verdadeira não entra. As saídas do bloco só existem para posição aberta |
| depois de qualquer saída | `cooldown_bars` barras próprias sem entrada; com cooldown 0 a listagem **reentra na barra seguinte** se a entrada ainda for verdadeira (nova referência = fechamento dessa barra). Para evitar a reentrada imediata depois de um stop, use `cooldown_bars` |
| capacidade (`max_positions`) | a vaga liberada por uma saída do bloco fica livre na própria barra (como a saída por condição) |
| entrada que não pode ser medida | com saída de preço no bloco (stop, ATR fixo ou móvel, trailing, take profit) a entrada só é tomada se o fechamento da barra de entrada é conhecido (sem ele o ATR fixo nunca dispararia), e **estritamente positivo** quando há saída por fração (fechamento de entrada exatamente 0 é recusado; o ATR aceita qualquer nível finito). Recusada como uma entrada sem vaga: sem estado, sem cooldown, volta a concorrer depois. Só acontece com entrada que lê operandos defasados numa barra ausente, ou com nível ≤ 0 (preço real ≤ 0; futuros com ajuste aditivo e saída por fração são recusados antes, ver abaixo) |
| árvore sem bloco | estado e pesos **bit a bit** os da 1.0.0 (teste de propriedade contra uma cópia congelada do avaliador 1.0.0, `tests/rule_builder_v100.py`, e os pinos de bits da 1.0.0 inalterados) |

**Limitações (ditas, não escondidas):** decisão só no fechamento (nada intradiário); execução na sessão seguinte, então **um
gap pode tornar a perda maior que o stop** (o stop dispara no fechamento de t e a ordem executa na abertura/fechamento de t+1 ao
preço que houver — testado com o motor: stop de 5 %, perda realizada de 18 % num gap); o stop é medido a partir do fechamento do
sinal, não do preço de compra (a diferença entre os dois aparece na execução T+1); o ATR reinicia depois de uma barra ausente,
então o `atr_stop` fica inativo até o ATR voltar a ser definido; as séries são as do run: na moeda base (o movimento cambial entra
no stop de um ativo estrangeiro) e na base de preço do run. **Posição aberta no aquecimento:** a máquina roda desde a primeira
linha carregada, então uma posição cuja entrada foi decidida no aquecimento tem referência, âncora e contagem de barras
(`time_stop`) começando no aquecimento — o motor só começa a negociar no período (compra na 2ª barra dele), de modo que a
diferença entre a referência e o preço de compra pode vir de várias barras, não só de T+1; uma saída decidida na 1ª barra do
período fecha uma posição que o motor nunca teve (não é contada nos motivos do run, abaixo).

**Base de preço e eventos corporativos.** `total_return` (padrão) sobre preços ajustados: fechamentos ajustados por proventos e
desdobramentos — um provento ou desdobramento nunca dispara uma saída por si só, e as saídas medem o retorno total desde o
fechamento de entrada (testado no mundo OHLCV: as decisões sobre a série ajustada são as da trajetória econômica). **Exceção:
listagens cuja fonte é BRUTA** (`price_basis: raw_unadjusted`, sem ajuste por desdobramento/bonificação — o runner já avisa
`raw_prices`): mesmo em `total_return` um desdobramento derruba o fechamento e **dispara o stop** sem perda para o investidor
(testado: desdobramento 2:1 → `stop_loss` na data). `split_only` / `cash_income`: os fechamentos não reinvestem proventos — na
data-ex o fechamento cai o valor do provento e isso pode disparar um stop ou trailing (ou atrasar um take profit) sem que o
retorno total tenha caído. Nos dois casos o run avisa com `rule_tree_exit_price_only_basis` (a mensagem diz qual: base de
preço e/ou as listagens brutas).

**Futuros contínuos (auditoria B4.1.4 M1).** O ajuste vem de `continuous_futures[*].price_adjustment` da configuração (padrão
`back_adjusted`), portanto é conhecido na validação. Com **ajuste aditivo** (`back_adjusted`) o NÍVEL ajustado de cada data
passada muda a cada rolagem posterior: uma porcentagem dele não é conhecida no momento da decisão (usaria rolagens futuras —
look-ahead). Por isso um run com um futuro contínuo `back_adjusted` e uma saída por fração (`stop_loss`, `trailing_stop`,
`take_profit`) é **recusado** na configuração (`BacktestConfig`), antes de qualquer download ou linha de job: 422
`RuleValidationError`, `location: "parameters"`, código `exit_additive_adjustment` no caminho `exits[i]` de cada saída por
fração, mensagem "use o ATR stop ou uma série ajustada por razão / sem ajuste". `atr_stop`, `time_stop` e `reversal` continuam
permitidos: são invariantes a um deslocamento aditivo de todos os preços até t (testado deslocando TODO preço ≤ t, não só os
posteriores). Com a recusa, a verificação "fechamento de entrada > 0" (só existe com saída por fração) nunca é alcançada por
um nível deslocado aditivamente. Séries `ratio_adjusted` e `unadjusted`: permitidas, sem aviso no run. `POST
/strategies/rules/validate` não conhece os ativos: mantém o aviso `additive_exit_fraction` em `exits[i]`, cujo texto diz
exatamente essa consequência; um run nunca o repete.

**Outras regras do run, inalteradas (o que acontece com elas):** entrada tardia `renormalize_v1` — o runner zera o alvo da
listagem ainda não investível; a máquina da árvore não conhece a máscara, então pode "abrir" e "encerrar" uma posição que o motor
nunca comprou (as contagens de motivo são da árvore, antes dessa máscara); liquidação por margem/ruína do motor — impossível em
regime normal (long-only, soma ≤ 1, sem alavancagem); se acontecer o motor encerra tudo e para de negociar, independente da árvore;
deslistagem — o motor resgata na última barra e a regra de ausência encerra a posição da árvore depois de `STALE_ROWS` linhas
(motivo `absent`); nenhum stop dispara depois da última barra (não há barras).

**Motivos das saídas no run (sem migração, fora de todo hash).** `data_snapshot.strategy.exit_reasons` do backtest:
`{counts: {motivo: n} (todos os motivos de EXIT_REASONS, 0 incluído), by_symbol: {símbolo: {motivo: n}} (só não nulos),
on_last_bar: n (decisões na última barra do período, não executadas neste run), basis}` — **decisões das regras** da árvore
nos fechamentos das barras do período, calculadas da mesma avaliação dos sinais (`RuleBuilder.exit_decisions`). O aquecimento
não conta e a **1ª barra do período também não** (o motor começa zerado ali: uma saída nela fecha uma posição aberta no
aquecimento que nunca foi negociada). Uma decisão contada **pode não ter negociação**: listagem cujos dados acabaram ou que foi
deslistada (a regra de ausência a encerra 21 linhas depois, sem barra para negociar), listagem que a entrada tardia ainda não
deixou o motor comprar, decisão na última barra (`on_last_bar`). O `basis` gravado diz isso. O JSONB não guarda a ordem das
chaves: a interface usa a ordem de `EXIT_REASONS`.

**Paper trading.** O paper usa o mesmo `prepare` com o mesmo início: as mesmas decisões, inclusive as saídas (máquina causal,
truncamento bit a bit); a reconciliação paper = backtest cobre árvores com saídas (teste de integração).

**Combinações com o runner (item 5):**

| Combinação | Decisão | Por quê |
|---|---|---|
| `portfolio` nulo ou método `strategy` | permitida | os pesos da árvore são os alvos (`generate_positions` = identidade) |
| `portfolio` com alocador (equal_weight, inverse_vol, risk_parity, momentum, vol_target, otimizadores, ...) | **recusada** (422 na configuração) | o runner multiplica o orçamento do alocador pelos sinais: dimensionaria de novo sobre os pesos da árvore ou trocaria seu `sizing` em silêncio |
| `universe` dinâmico | **recusada** | exige alocador e abre/fecha posições fora do estado por listagem da árvore (revisão H9: v1 sem universo) |
| fundamentos (`uses_fundamentals`) | não se aplica | a gramática v1 não tem operando de fundamentos; `RULE_BUILDER` não recebe `FundamentalsView` |
| estudos de fatores / fundamentos | permitidos | não executam a estratégia (a árvore é validada e não usada) |
| entrada tardia `renormalize_v1` | permitida | o runner zera a listagem ainda não investível (máscara lida no rebalanceamento da árvore, como nas 9) e mantém o dimensionamento da árvore para as demais (como DUAL_MOMENTUM). **Limitação aceita:** a vaga e a fração contadas para a listagem zerada ficam em caixa até ela ficar investível (o interpretador não conhece a máscara) |
| futuros contínuos | permitidos | os avisos `additive_*` da árvore entram nos avisos do run |
| paper trading | permitido | o mesmo `prepare` (mesmos alvos); `paper.reconcile` confere com o backtest (teste de integração) |

**Parâmetros livres em grades (revisão H6).** `research/rule_grid.py` é o gancho que sensibilidade e walk-forward usam para este
código (`grid_hook`); `base.py` e as 9 estratégias intactas, e as grades delas seguem bit a bit como antes. Chave `"$nome"` de um
parâmetro declarado; valor do tipo declarado (`int` → `int` do Python, inteiro numpy convertido, booleano/real recusado; `float`
→ número finito) dentro de `[min, max]`, sem repetição (como número); a árvore de cada célula é validada (grammar + interpretador).
Célula = a árvore base com o `default` do parâmetro trocado pelo valor (declaração e intervalo mantidos): configuração completa e
avulsa, com seu `config_hash`, reproduzível como backtest. O maior aquecimento da grade é carregado uma vez, como antes. A grade
de `RULE_BUILDER` é verificada já na submissão (`POST /jobs`, `POST /experiments`, `POST /research/*`): erro → 422
`RuleValidationError` com `location: "grid"` e cada problema no seu caminho (`grid["$fast"][2]`, códigos `grid_key`,
`grid_undeclared`, `grid_empty`, `grid_type`, `grid_bounds`, `grid_duplicate`, `grid_cell`); um job que falhe assim grava os
mesmos `rule_errors` em `error_detail` (auditoria L12). **`prior_trials` (H10)** mantém a chave
(estratégia, ativos, frequência): toda árvore sobre os mesmos ativos e frequência soma no mesmo contador.

**Identidade (revisão H7).** A classe alcança por nomes estáticos todo kernel de indicador (registro estático), todo nó
(dicionários de despacho), o canonicalizador, o dimensionamento e a construção dos painéis crus: qualquer mudança neles muda o
hash de implementação de `RULE_BUILDER` e a trava recusa run novo até subir a versão (mutação de cada peça em cópia renomeada:
`test_rule_builder_identity.py`; pinos literais: `test_rule_builder_pins.py`). A árvore não é implementação: é parâmetro
(`config_hash`); `definition_hash` vai em `data_snapshot.strategy.definition_hash` do backtest, fora de todo hash. Trava de versão
de um código novo: automática — sem linha no registro o gate aceita e o primeiro run novo grava a linha com o hash de
implementação (`identity.anchor_identity`); nenhuma escrita prévia no live é necessária.

**Avisos.** Os avisos estruturados da árvore entram nos avisos do backtest como `rule_tree_<código>`; `additive_unsafe` /
`additive_dependent` só quando o run negocia futuros contínuos (única série com ajuste aditivo);
`rule_tree_volatility_mixed_calendars` quando uma árvore `volatility_scaled` roda com listagens 24/7 e de bolsa juntas;
B4.1.4: `rule_tree_exit_price_only_basis` (saída de preço com `price_adjustment` `split_only` ou `cash_income`, e/ou com
listagens de fonte bruta); `additive_exit_fraction` só no validate (um run com futuro `back_adjusted` e saída por fração é
recusado com `exit_additive_adjustment`; nos demais o aviso não se aplica).

**Versão 1.1.0 e runs gravados da 1.0.0.** A trava de versão recusa um run NOVO de 1.0.0 com o código atual; a 1.1.0 é
registrada automaticamente pelo primeiro run (sem escrita prévia no live). Um rerun (`POST /backtests/{id}/rerun`) ou uma
reprodução de um run gravado pela 1.0.0 nunca é recusado: roda o código 1.1.0 (a configuração é a mesma; uma árvore da 1.0.0
tem bloco vazio, então os pesos são bit a bit os mesmos e as métricas reproduzem), grava `version` 1.1.0, cria a linha
(RULE_BUILDER, 1.1.0) do registro se ainda não existir, e diz a divergência: `strategy_implementation.identical: false` na
resposta e o aviso `strategy_implementation_diverged` no novo backtest (testado). Uma comparação entre o run 1.0.0 e o 1.1.0
mostra a dimensão `strategy_implementation` diferente e `strategy` (código e parâmetros) igual.

**Diferenças em relação às 9 estratégias (registradas, não "corrigidas"; `test_rule_builder.py`).** Numa listagem limpa as
árvores equivalentes reproduzem o estado de SMA_CROSSOVER e BREAKOUT; o RSI da biblioteca usa a semente de Wilder (média dos n
primeiros) e NaN em janela parada, o RSI codificado usa a primeira variação e 50 (convergem); o `equal_weight` da árvore é 1/número
de COMPRADOS (as 9 usam 1/N de todos os ativos); nos painéis crus uma barra ausente reinicia todo indicador (as 9 leem dados com
ffill).

## Adiado

| Fase | O quê |
|---|---|
| B4.1.3b | editor da árvore na interface, biblioteca de estratégias salvas (D2) |
| ~~B4.1.4~~ | feito: bloco de saídas no nível do sinal (`RULE_BUILDER` 1.1.0), paridade com o paper |
| futuro | soma, subtração e divisão entre operandos (a v1 só tem `scaled`), lado vendido, outros `on_conflict`, outros valores dos campos de valor único (aditivos: valor novo de enum) |

## Testes (marcador `strategy_research`, sem banco)

`test_rules_grammar.py` (todo campo obrigatório e reportado no próprio caminho, campos desconhecidos, sem coerção, campos de valor
único, versão, limites), `test_rules_validate.py` (cada regra com caminho e código, matriz de classes de unidade, avisos, parâmetros
livres, tipos estritos, ordem das saídas, `max_positions`, aquecimento à mão), `test_rules_evaluate.py` (tabelas-verdade à mão,
máquina de estados e, com hypothesis sobre árvores geradas: truncamento bit a bit em toda barra, igualdade com um avaliador de
referência em laço independente, ordem/subconjunto de colunas, aquecimento exato), `test_rules_canonical.py` (pinos literais, ida e
volta, formato numérico, ordem de chaves, nada injetado), `test_rules_freeze.py` (congelamento), `test_rules_identity.py` (9
estratégias intactas, tabelas de despacho literais, todo nó/canonicalizador/kernel na identidade de uma estratégia sonda, mutação de
cada tipo de nó muda só o seu componente), `test_strategies_import_guard.py` (guarda H1), `test_b412_audit.py` (arquivo da auditoria
independente, permanente: avaliador e gerador próprios, fuzz, correções e comportamentos documentados).

B4.1.3a: `test_rule_builder.py` (parâmetros canônicos, recusas, pesos à mão, propriedades sobre árvores geradas pela estratégia:
truncamento e as duas perturbações do futuro bit a bit, estado = `position_state`, aquecimento exato; avaliador independente em
laço; gancho de grade; chave do `prior_trials`), `test_rule_builder_identity.py` (H7: componentes e mutação de cada peça),
`test_rule_builder_pins.py` (pinos literais) e, com banco, `tests/integration/test_rule_builder_runs.py` (backtest ponta a ponta,
rerun, replay, job, sensibilidade e walk-forward sobre `"$nome"`, serial = paralelo, célula avulsa, `prior_trials`, estudo de
comparação, experimento e reprodução exata, paper, todas as recusas 422).

B4.1.4: `test_rule_builder_exits.py` (cada tipo de saída à mão, prioridade, cooldown e reentrada, desconhecido nunca dispara,
entrada não mensurável recusada, saídas forçadas, capacidade, gap com o motor, custos, eventos corporativos; propriedades:
árvores sem bloco bit a bit iguais à cópia congelada da 1.0.0, árvores geradas COM bloco iguais ao avaliador em laço
independente `rules_trees.naive_exit_state`, truncamento e as duas perturbações bit a bit, aquecimento; grades com `"$stop"`;
avisos; motivos por run) e, com banco, os testes de saídas em `test_rule_builder_runs.py` (ponta a ponta com motivos e T+1,
rerun, replay, rerun de um run 1.0.0, sensibilidade serial = paralelo e walk-forward sobre `"$stop"`, estudo de comparação com
e sem saídas, paper com saídas).
