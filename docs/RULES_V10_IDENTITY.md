# Identidade final de `rules_v10` (B4.0.2, atualizada na B4.0.3)

## Problema (achado A8)

`rules_v10` mudou de significado quatro vezes sob o mesmo nome: no commit `d98d02d` (motor 0.16.0), nas correções da B4.0.1,
nas da B4.0.2 (motor 0.16.1) e na B4.0.3 (país PIT). Um registro `attribute_pit: available_at_v1` podia significar qualquer uma das três primeiras. Nenhum artefato `rules_v10` existe no
live (0.16.0 nunca foi implantado; 0 runs, snapshots, contas de paper ou experimentos v10).

## Decisão

- **O nome continua `rules_v10`.** Criar `rules_v11` não traria compatibilidade com nada (não há artefato v10 a preservar) e deixaria uma versão
  morta, com uma semântica que nunca valeu, no registro de regras. Não é uma versão nova por conveniência: é a correção da identidade antes da ativação.
- **O registro passa a dizer o que significa.** Os componentes do registro, que entram no item hasheado `methodology:execution_rules`, mudaram:

| Componente | Valor final | Antes |
|---|---|---|
| `attribute_pit` | `available_at_v2` (tipo por linha, valor incompatível não elegível, leitura estrita) | `available_at_v1` (0.16.0 e B4.0.1) |
| `asset_class_pit` | `known_only_v1` (classe só de linhas conhecidas; o cadastro não classifica) | — |
| `nonfinite_inputs` | `excluded_v1` (`docs/DATA_QUALITY.md` §3) | — |
| `universe_delisted` | `excluded_after_v1` | igual |
| `country_pit` | `listing_country_known_only_v1` (critério `country` = país de listagem, só de linhas conhecidas; B4.0.3) | — (0.16.1 lia o `market` do cadastro) |

- **Motor 0.16.2.** As identidades 0.16.0 e 0.16.1 existem no git com semânticas antigas; o número novo separa cada uma.
- **Registro de outro significado é recusado.** `execution_rules.version_of_record` recusa um registro v10 completo com outros rótulos, e o replay
  vira `SnapshotError`. Nenhum snapshot ou experimento 0.16.0 ou 0.16.1 é reproduzido em silêncio com a semântica nova.

## Hashes fixados (`tests/unit/test_rules_v10_identity.py`)

- entrada `VERSIONS[rules_v10]`: `889ed237bdf7ce3903140a048268728dc4a3435b002473a4796436379cf99e37`;
- registro de `rules_v10`: `544467cc75d7599dedafa7b60ab65a6e1abcdfa9dcad5e4cf11cc7bcfa8b4a69`;
- registro v10 de 0.16.1 (sem `country_pit`), que nunca pode voltar: `92a74c9234e729878a80c03304094ff8962cdf0fc98fea12772dd1fa41a94447`;
- registro v10 de 0.16.0, que nunca pode voltar: `4556e76504fd7913c5e29b2e30c3a30f71d428c74981b6ebf745ac12c84611f6`;
- registros de `rules_v0..v9`: byte-idênticos a `1fadbcc` e `1fadbcc~` (fixados por versão).

## Trava de implementação

O mesmo teste fixa o hash de AST normalizado (`strategies/identity.py`: comentários, docstrings e formatação não contam) de cada função que
define a semântica de `rules_v10`: leitura do livro, painéis e tipos, classe, valores não finitos, barras e séries, seleção do universo, scores e
instantes de decisão. Depois do deploy, mudar qualquer uma delas falha o teste: a mudança exige uma nova versão de regras, ou a decisão
explícita de que não altera semântica, com o hash refixado no mesmo commit. A mensagem de falha diz o que fazer.

Desde a B4.0.3 a trava também cobre as constantes dos códigos de aviso da v10, `PIT_WARNING_CODES`, `pit_record`, `_empty_reasons` e os conjuntos `PRICE_CRITERIA` e `ATTRIBUTE_CRITERIA`; os textos literais dos códigos são fixados num teste próprio.

Limite: a trava cobre as funções listadas. Funções comuns a todas as versões (juros por barra, relatório de overfitting, validação de entrada)
não fazem parte da semântica de v10 e ficam de fora; suas mudanças são cobertas pela regra geral de não alterar resultados registrados.
