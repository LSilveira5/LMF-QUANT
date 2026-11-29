# Qualidade de dados — números, valores inválidos e entradas

Política em vigor desde B4.0.2 (motor 0.16.1, `rules_v10`, componente `nonfinite_inputs: excluded_v1`). As regras de leitura valem só para
`rules_v10`; `rules_v0..v9` leem como sempre leram. As regras de importação valem para todo arquivo novo e não mudam nada já gravado.

Código: `core/numbers.py`, `core/import_text.py`, `services/universes.py`, `data/csv_structured.py`, `data/providers/csv_provider.py`,
`data/invalid_values.py`, `data/attribute_pit.py`, `backtest/runner.py`, `factors/scoring.py`, `research/study_warnings.py`.

## 1. Gramática de números

Um número em arquivo importado segue, inteiro, a forma `^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$`, com dígitos ASCII `0-9`. O **ponto é o único
separador decimal**; não há separador de milhar.

| Entrada | Resultado |
|---|---|
| `5`, `+5`, `-5`, `1e6`, `1.5E-3`, `.5`, `5.`, `007` | número (`007` = 7) |
| `0`, `0.0`, `0e5`, `-0` | zero (+0,0) |
| `1.000`, `12.345` (1 a 3 dígitos sem zero à esquerda, ponto, exatamente 3 dígitos) | em atributo livre, recusado como ambíguo (forma de milhar pt-BR); aceito com `value_type=numeric` (1,0; 12,345) |
| `1_000`, `1,5`, `1.000,50`, `1 000`, `1'000`, dígitos árabes ou de largura total | recusado (separador); com `value_type=text`, guardado como texto |
| `nan`, `inf`, `-inf`, `Infinity` (qualquer caixa) | recusado (não finito); com `value_type=text`, guardado como texto |
| `1e400` e expoentes maiores | recusado (overflow) |
| `1e-400`, `1e-320` (não nulo abaixo do menor normal) | recusado (underflow); **nunca vira zero** |
| vazio | recusado em atributo (`empty value`); em coluna opcional de preço, ausente |

Cada motivo tem mensagem própria, com linha, coluna e valor. Atributos que o motor lê como número (`market_cap`, `shares_outstanding`,
`book_equity`, `net_income`, `roe`) só aceitam número. `asset_class` aceita só uma classe conhecida.

Nos CSVs de preço (`/data/import`, `/data/import/structured`), a convenção decimal do arquivo é aplicada antes; depois, uma célula não vazia fora da
gramática **rejeita a linha** com o motivo nomeado. Tokens de ausência (`-`, `NA`, `null`, `nan`, vazio) em coluna opcional contam como ausente.
Desdobramento: razão finita entre 1e-6 e 1e6 por evento (limite econômico de sanidade contra erro de digitação ou de unidade: os eventos gravados no live vão de 1e-4 a 1e3; redenominações de moeda não são desdobramentos, e casos como os do Zimbábue, 1e10, são recusados de propósito; envie a série já na nova unidade); zero ou vazio = sem desdobramento; um ajuste acumulado que tornaria qualquer coluna não finita, zero ou subnormal recusa o arquivo.

## 2. Limites de entrada

| Item | Limite | Resposta |
|---|---|---|
| Corpo / arquivo | CSV 25 MiB, CVM 200 MiB, demais 8 MiB (`LMF_UPLOAD_MAX_BYTES`, `LMF_UPLOAD_MAX_ARCHIVE_BYTES`, `LMF_REQUEST_MAX_BYTES`) | 413 |
| Linhas por arquivo de atributos ou composição | 200.000 (operacional: tempo da importação síncrona, cerca de 60 s no máximo contra o limite de 300 s do proxy; atributos são degraus, então um histórico realista cabe; acima disso, dividir o arquivo) | 422 sem gravar nada |
| `symbol` 50, `attribute` 40, `value` 200, `source` 200, evidência 500, nota 500, `source_kind` 20, código de conjunto 40 caracteres | tamanho das colunas | 422, sem cortar |
| Datas | ISO `YYYY-MM-DD`, de 1800-01-01 a 2200-12-31, em atributos, composição e CSVs de preço (operacional: o motor usa timestamps em ns, 1677 a 2262; dados reais começam em 1962); fim aberto = vazio | 422 (atributos, composição) ou linha rejeitada nomeada (preço) |
| Codificação | UTF-8 (BOM aceito); sem NUL nem caracteres de controle; sem caracteres de formato ou invisíveis em identificadores; sem controles bidi em texto livre | 422 |
| Estrutura | arquivo vazio, só cabeçalho, coluna faltando ou repetida, linha com campos a mais, aspas abertas | 422 |
| JSON da API | `NaN`/`Infinity` em qualquer campo, aninhamento excessivo | 422 |

Uma importação com erro não grava nada. Nenhum erro de entrada responde 500.

## 3. Valores não finitos e inválidos na leitura (`rules_v10`)

Princípio: **nunca um número artificial**. Um valor inválido não vira zero, não é substituído por um valor anterior e não é convertido. A observação
é isolada quando isso preserva a integridade do resultado; senão o run para com mensagem clara. Toda exclusão é registrada com origem, campo e valor.

| Onde | Tratamento | Aviso |
|---|---|---|
| Atributo do livro (`inf`, `-inf`, `NaN`) | a linha não tem valor nas barras em que vale; nenhuma linha anterior a substitui; o ativo fica sem dado naquelas decisões; os outros não mudam | `attribute_value_nonfinite` |
| Critério derivado ou score infinito (divisão por zero, overflow) | ausente | — |
| Valor que estoura a média ou o desvio de um z-score | só esse valor sai do z-score; os outros mantêm o score | `score_value_overflow` |
| Barra com OHLC ou volume infinito | a barra é retida, como se não existisse; o evento dela é nomeado como não aplicado | `price_bar_nonfinite` |
| Dividendo infinito | erro grave (`nonfinite_event`); com permissão, o valor é excluído e o aviso diz isso | `price_bar_nonfinite` |
| `NaN` gravado entre valores válidos | continua ausente, registrado | `price_bar_nonfinite` |
| Série de juros, câmbio, benchmark ou fator (não finito; juros ≤ −100%; câmbio ≤ 0) | lida como não publicada naquele dia: resultado idêntico a apagar a observação | `series_observation_invalid` |
| Bloco de resultado não finito | `null` com o caminho e o motivo | `result_value_nonfinite` |
| Patrimônio não finito | o run para antes de gravar (`ValidationError`), sem permissão que libere | — |

Limitações: preço zero ou negativo não é tratado como inválido (há futuros negativos); não há regra de plausibilidade para valores finitos
extremos (um CDI de −99,9999% ainda é lido); a leitura não distingue NULL de `NaN` gravado em colunas anuláveis.

## 4. Avisos em estudos derivados

Os códigos de `attribute_pit.PIT_WARNING_CODES` sobrevivem a sensibilidade (serial e paralela, mesma ordem), walk-forward (treino, teste,
estático), estudo de fatores, Monte Carlo, experimentos, comparação e exportações (JSON, CSV, XLSX). Cada um mantém `level`, `message` e `rows`, e
ganha `context`: estudo, contagem e lugares (célula, dobra, fase, janela). Iguais são unidos sem perder contagem nem lugares. Uma célula que falha
mantém os avisos reunidos até a falha; uma dobra pulada nomeia a causa. O `context` fica fora do registro comparado na reprodução.

## 5. Critérios de comparação nos testes

`tests/comparison.py` separa três critérios, e o nome do teste diz qual aplica:

- `assert_identical_bits`: mesma representação (bytes de float64, `-0.0 ≠ 0.0`, NaN só igual a NaN de mesmo payload, tipos, rótulos e fuso);
- `assert_close(rtol, atol)`: igualdade numérica com tolerância declarada, sem padrão;
- `assert_equivalent(key)`: equivalência metodológica por um critério declarado.

Comparações descritas como "bit a bit" na documentação usam o primeiro. A igualdade série = paralelo usa o texto JSON (`repr`), exato para
floats finitos; payloads de NaN não são distinguidos ali.
