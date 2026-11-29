# Pinos de identidade das estratégias (B4.1.0a)

## O que está fixado

- **Nove estratégias** (`tests/unit/test_strategy_identity_pins.py`), todas na versão 1.0.0: hash de implementação (`strategies/identity.py`),
  lista de componentes da identidade e o hash de cada um, hash do texto da classe (`source_hash`), hash do JSON schema dos parâmetros e os bits
  de `generate_signals` no mundo OHLCV determinístico (`tests/ohlcv_world.py`), com parâmetros padrão e com um conjunto "ativo" que de fato opera.
- **Hashes de configuração e de spec** (`tests/unit/test_hash_pins.py`): 15 variantes de `config_hash` (custos, execução, risco, carteira, universo,
  impostos, cada campo de `UNSET_FIELDS_OUT_OF_HASH`) e 8 `spec_hash` (backtest, sensibilidade, walk-forward, Monte Carlo, fatores, fundamentos,
  backtest com universo).
- **Estado do registro no live** (committed, `tests/fixtures/strategy_registry_pins.json`): por estratégia só código, versão, hashes (implementação,
  texto da classe, schema de parâmetros) e o estado da linha do live em 2026-11-13 (hash de implementação, hash do texto da classe, ou sem linha).
  Sem configurações, ativos, parâmetros nem ids. Testes que rodam sempre: o snapshot concorda com os pins e cada linha gravada bate com o código atual.
- **Conferência com o export do live** (OPCIONAL, exportação privada somente leitura de 2026-11-13, fora do repositório, nunca commitada;
  `LMF_LIVE_EXPORT=<caminho>`, testes pulam sem ela, `tests/live_export.py`): toda linha de `strategies` bate com o snapshot e com o código atual; as 115
  identidades gravadas nos backtests batem; 79 de 115 `config_hash` e 2 de 2 `spec_hash` se reproduzem. Os 36 backtests dos motores 0.1.0 a 0.5.0 que
  não se reproduzem têm os ids (UUIDs aleatórios) listados em `test_hash_pins.py`, e o conjunto não pode crescer nem encolher em silêncio. O hash
  gravado deles é o da configuração como era gravada na época; o schema atual tem campos com padrão não nulo que entraram no hash depois.
  `.gitignore` impede commitar um export (`backend/tests/fixtures/live_*.json`, `*live_export*`).
- Os registros das regras de execução continuam fixados em `test_rules_v10_identity.py`.

| Estratégia | Hash de implementação | Componentes | Linha no registro do live |
|---|---|---|---|
| BUY_AND_HOLD | `bbe75a55884033b8…` | 6 | hash de implementação |
| SMA_CROSSOVER | `24a8945e144c9c0e…` | 6 | hash do texto da classe (linha antiga) |
| MOMENTUM | `f1fe1e3faf9cc75c…` | 11 | sem linha |
| MEAN_REVERSION | `68d201b224aaae4e…` | 7 | hash do texto da classe (linha antiga) |
| RSI | `977c4ceb2e4a8c8f…` | 8 | hash do texto da classe (linha antiga) |
| BREAKOUT | `427726389654271f…` | 7 | hash do texto da classe (linha antiga) |
| DUAL_MOMENTUM | `e6e4e79bab09ea62…` | 11 | sem linha |
| VOL_TARGET | `a6326948acc188c4…` | 10 | hash do texto da classe (linha antiga) |
| FUNDAMENTAL_FILTER | `302fbfbb0b36d3db…` | 58 | sem linha |

## Componentes da identidade

- **Todas:** `Strategy`, `StrategyParams`, `MarketData` e o trecho de módulo de `base.py`; a classe e sua classe de parâmetros.
- **Helpers:** MOMENTUM e DUAL_MOMENTUM: `trailing_return`, `hold_between_rebalances`, `rebalance_mask`, `_PERIOD`, `RebalanceFreq`; VOL_TARGET: o mesmo
  sem `trailing_return`; RSI: `hysteresis`, `wilder_rsi`; MEAN_REVERSION e BREAKOUT: `hysteresis`.
- **FUNDAMENTAL_FILTER:** também o `FundamentalsView` injetado e 52 símbolos de `fundamentals.normalization`, `.pit`, `.valuation` e `.view`.
- **Fora da identidade, por desenho:** pandas, numpy e pydantic (cobertos pelos pinos de bits dos sinais), `core.errors`, o decorador de registro e o
  que o runner entrega (`MarketData` montado, fundamentos), que versão do motor, regras de execução e `dataset_hash` cobrem.

## Por quê

Mudar um helper, `base.py`, `MarketData` ou `FundamentalsView` muda o comportamento de estratégias sem tocar na classe. Mutações comprovam que cada
mudança dessas muda o hash das estratégias afetadas (e só delas) e faz a trava recusar um run novo sem versão nova; comentários, docstrings e
formatação não mudam nada. Os pinos também guardam o que a trava não vê enquanto uma linha do registro for antiga (achado F1).

## Quando um pino falhar

1. Leia a mensagem: ela diz quais componentes mudaram e quais estratégias são afetadas.
2. Se o comportamento muda: suba `version` na classe, acrescente os pinos da nova versão e documente a antiga aqui (runs gravados guardam a identidade antiga).
3. Se não muda: prove (bits dos sinais inalterados no mundo OHLCV e reprodução idêntica de um run gravado) e só então registre o novo valor, com a prova.
4. Bits de sinais ou schema mudando sem mudança de identidade: ambiente (pandas, numpy, pydantic). Compare com `tests.comparison.assert_close` e registre.
5. `config_hash`/`spec_hash`: campo novo fica fora do hash enquanto não definido (`UNSET_FIELDS_OUT_OF_HASH`, inclusive em modelos aninhados); mudar o
   significado de um campo existente exige decisão explícita.

Nunca copie o valor novo para a constante sem um dos dois caminhos acima.

## Fundações para os indicadores

- `tests/ohlcv_world.py`: gerador determinístico sem semente aleatória, com OHLC distintos e coerentes, volume variável, gaps, desdobramento, provento,
  fechamento de 8 dias, série 24/7, barras NaN e volume zero. As 9 estratégias passam no teste de truncamento bit a bit nesse mundo (BREAKOUT agora
  com máxima e mínima reais).
- `tests/indicator_reference.py`: referências em laço simples, independentes de pandas, para SMA, EMA, WMA, RSI, MACD, TR, ATR, Bollinger, Keltner,
  Estocástico, Williams %R, CCI, ROC, Momentum, OBV, MFI, Donchian, z-score, volatilidade histórica e ADX, com valores conhecidos derivados à mão.
  Diferenças de convenção registradas, sem mudar o código: `wilder_rsi` usa a primeira variação como semente, e não a média simples de Wilder (converge);
  MEAN_REVERSION e VOL_TARGET usam desvio amostral; os canais do BREAKOUT excluem a barra corrente.
- Marcador `strategy_research`: camada rápida sem banco (~1,5 min).

## Achado em aberto (F1)

Uma linha antiga do registro guarda só o hash do texto da classe. Uma mudança em helper ou em `base.py` não altera esse texto: a trava aceita o run e
atualiza a linha para a implementação alterada. Afeta hoje SMA_CROSSOVER, MEAN_REVERSION, RSI, BREAKOUT e VOL_TARGET até o primeiro run novo com código
inalterado; MOMENTUM, DUAL_MOMENTUM e FUNDAMENTAL_FILTER não têm linha, e o primeiro run registra o código implantado. Testes `xfail` estritos em
`test_strategy_identity_mutations.py` marcam o ponto. Remédios possíveis: atualizar uma vez as linhas do live com os hashes atuais (escrita no live,
exige autorização) ou endurecer a trava.

**Estado (2026-11-13): pendente.** As 12 falhas esperadas da suíte (`xfail` estrito, `raises=AssertionError`, em
`test_finding_a_legacy_live_row_does_not_catch_a_helper_or_base_change`) são este achado, uma por mutação de helper, `base.py` ou `MarketData`; não
são falhas a corrigir nos testes. A operação de correção (5 atualizações guardadas e 3 inserções no registro, transação única e idempotente, com
verificação, reversão e recuperação) está preparada e testada numa cópia descartável do live, fora do repositório. Ela será executada depois da
B4.1.0b e imediatamente antes da B4.1.1, somente se nenhum componente de identidade tiver mudado e com autorização expressa. Depois dela, a trava
deve passar a recusar linhas antigas e os `xfail` viram testes que esperam a recusa.

As conferências com o live (identidades gravadas, `config_hash` dos backtests, os 36 legados, experimentos) são opcionais: rodam só com
`LMF_LIVE_EXPORT` apontando para uma exportação privada somente leitura, que nunca entra no repositório.

## Guarda estático de imports (B4.1.2, auditoria H1)

A identidade segue nomes: um import só por efeito colateral ou código em `__init__` de pacote rodaria sem ser componente. `tests/unit/test_strategies_import_guard.py` (regras em `tests/import_guard.py`) proíbe isso em `strategies/indicators/` e `strategies/rules/` (`__init__` só com docstring, imports e `__all__`; todo import de projeto lido pelo módulo; nenhuma instrução de nível de módulo que mude estado) e fixa literalmente as violações atuais do nível de cima de `strategies/` (`@register` das 9 estratégias, o `del` de `base.py`), que não mudam e não podem crescer. `identity.py` e os 9 hashes ficam intactos.

## RULE_BUILDER, a 10ª estratégia (B4.1.3a)

`RULE_BUILDER` (1.0.0 na B4.1.3a; 1.1.0 desde a B4.1.4, abaixo) (interpretador de árvores de regras, `docs/STRATEGY_RULES.md`) tem pinos próprios em
`tests/unit/test_rule_builder_pins.py`; os pinos das 9 não mudam (os testes que enumeram o registro comparam as 9 e deixam a 10ª
para o arquivo dela). Fixados: versão, hash de implementação (286 componentes e o resumo da lista), hash do JSON schema dos
parâmetros (só as 8 chaves da árvore), texto canônico e `definition_hash` de 3 árvores representativas, `config_hash` de uma
configuração fixa com cada uma e os bits dos pesos-alvo no mundo OHLCV (painéis crus: dias úteis, calendário misto e uma listagem cujos dados acabam — regra de ausência).

- Componentes: todo kernel e `IndicatorSpec` do registro estático, todo nó da gramática (avaliação, verificação, aquecimento),
  os modelos da v1, o canonicalizador, `rules.weights` (estado com capacidade, dimensionamento, rebalanceamento), a rota dos
  painéis crus (`RawMarketData`, `RawPanels`) e o próprio módulo. Mutação de cada peça numa cópia renomeada muda o hash e só o
  componente dela (`tests/unit/test_rule_builder_identity.py`).
- A árvore NÃO é implementação: vai em `config.parameters` (no `config_hash`); `definition_hash` fica em
  `data_snapshot.strategy.definition_hash`, fora de todo hash.
- Trava de versão: sem linha no registro o gate aceita e o primeiro run novo grava a linha (`identity.anchor_identity`) com o
  hash de implementação; não há escrita prévia no live. Daí em diante mudar interpretador, gramática ou indicador exige subir a
  versão do `RULE_BUILDER`.
- O guarda estático de imports fixa também `rule_builder.py` (só o `@register`, como as 9).

### RULE_BUILDER 1.1.0 (B4.1.4: bloco de saídas)

A implementação mudou (saídas avaliadas em `rules.weights`: `_EXITS`, `_Block`, `held_state` com o bloco, `_evaluated`,
`exit_decisions`, `EXIT_REASONS`, `PRICE_EXITS`, `FRACTION_EXITS`; `interpreter_report` sem a recusa e com o aviso
`additive_exit_fraction`), então a versão subiu para **1.1.0** (a trava recusaria código novo sob 1.0.0, já registrada no live
com `56ea1f7b…`). Repinado em `test_rule_builder_pins.py`: versão `1.1.0`, hash de implementação `2c802b34cdd0…` (após as correções da auditoria; antes `4154b4880d9f…`) (298
componentes; antes 286), resumo da lista de componentes; hash do schema dos parâmetros **inalterado**. Os textos canônicos,
`definition_hash`, `config_hash` e **todos os pinos de bits dos pesos** das 3 árvores da 1.0.0 (bloco vazio) ficaram
**inalterados**: pesos bit a bit iguais (requisito duro; também uma propriedade contra a cópia congelada do avaliador 1.0.0,
`tests/rule_builder_v100.py`, em `test_rule_builder_exits.py`). Acrescentada a árvore `exits` (todos os tipos, `"$stop"`,
capacidade) com seus pinos. Cada avaliador de saída é componente e a mutação de cada um muda só o seu componente
(`test_rule_builder_identity.py`). Os 9 hashes: idênticos.
