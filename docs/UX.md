# Interface (B7)

Objetivo: um analista usa a plataforma sem conhecer a implementação — e nada do que importa para
a correção dos resultados fica escondido.

## Navegação

Rotas por hash (`#/seção/página/id`), então links, favoritos e o botão voltar funcionam
(`frontend/src/lib/router.ts`).

| Seção | Páginas |
|---|---|
| Dashboard | trabalho recente, contas paper, tarefas, **frescor dos dados** |
| Research | Novo estudo · Estudos (sensibilidade, walk-forward, Monte Carlo, fatores) · Estratégias · Universos · Experimentos · Comparação |
| Portfolio | Carteiras · Otimização · Risco · Exposição |
| Market Data | Ativos · **Importar CSV** · Explorar · Renda fixa · Curvas · Macro · FX · Fatores · Fontes |
| Paper Trading | contas, ordens, execuções, log, reconciliação |
| History | Backtests · Estudos · Tarefas |

## Divulgação progressiva

O formulário abre no **modo simples**: estratégia e parâmetros, ativos, período, frequência,
capital, custos e benchmark. Os ativos são escolhidos por **busca** (`components/AssetPicker.tsx`,
`lib/assetSearch.ts`): código, nome, classe, moeda ou bolsa, sem diferenciar maiúsculas e acentos,
todas as palavras precisam casar; código exato e prefixo de código vêm primeiro. Enter adiciona o
primeiro resultado, os selecionados viram chips removíveis, a lista mostra até 50 resultados e
ativos deslistados continuam selecionáveis (viés de sobrevivência), com a marca “deslistado”. Logo abaixo, um quadro **Premissas** mostra o que vale mesmo sem
abrir nada (execução no pregão seguinte, custos, base de preço, ações inteiras, alavancagem,
taxa livre de risco, remuneração do caixa) — nenhum padrão fica implícito. “Carteira e universo”
e “Personalizar opções avançadas” abrem a configuração completa. Portfolio → Otimização é o mesmo
formulário com um ponto de partida de otimizador.

## Importar CSV (Market Data)

Tela para quem não programa subir históricos exportados de terminais da universidade
(`views/ImportCsvView.tsx`, `lib/csvMapping.ts`):

1. **Arquivo:** o cabeçalho e as primeiras linhas são lidos no navegador. O separador (`,` `;` tab) e
   o separador decimal são detectados.
2. **Ativo:** ticker, bolsa de listagem (MIC), moeda de negociação (GBp = pence), tipo, ISIN opcional
   (liga ao instrumento econômico), nome e **origem do arquivo (obrigatória)**.
3. **Colunas:**
   - cada campo (Data, Abertura, Máxima, Mínima, Fechamento, Volume, Proventos, Desdobramentos,
     Fechamento ajustado) recebe uma coluna do arquivo, com sugestão automática pelo nome;
   - formato da data e fuso para horários sem fuso;
   - opção "preços já ajustados por desdobramentos".

Um arquivo sem cabeçalho (primeira linha só com números) é reconhecido, e as colunas passam a ser
numeradas. O botão **"Formato Binance"** preenche o mapeamento dos klines diários: data em epoch UTC,
venue BINANCE, par em USDT, tipo CRYPTO_SPOT.

A prévia mostra qual campo cada coluna alimenta. O botão só é liberado com os campos obrigatórios
mapeados, sem coluna repetida e com a origem preenchida.

O resultado mostra:
- sessões gravadas e período;
- linhas rejeitadas, com o motivo;
- ajustes aplicados;
- sessões ausentes em relação ao calendário da bolsa (não preenchidas);
- o SHA-256 do arquivo.

Um arquivo repetido não faz nada; um arquivo que contradiz o histórico é recusado com as datas.

## Explicabilidade

Clicar no nome de qualquer métrica (KPIs, tabela de métricas, comparativo, quadro de risco) abre um
painel com: fórmula/metodologia, anualização e o `ppy` da frequência, período da amostra (datas,
barras, anos), frequência, benchmark (tipo e método), taxa livre de risco (série, provedor, unidade
e valor anualizado no período), séries usadas (base de preço, ativos e provedores), identificação
dos dados (hash do dataset e da configuração, versão da engine) e a regra de execução.

As definições vêm do backend (`analytics/definitions.py`, `GET /metrics/definitions`), ao lado do
código que calcula; um teste exige definição para toda métrica que um backtest reporta.

## Estados

`frontend/src/components/State.tsx`: **Loading**, **Empty** (com o próximo passo), **ErrorState**,
**Partial** (resultado incompleto: combinações inválidas de uma grade, períodos sem cobertura num
estudo de fatores) e **Stale** (dado desatualizado: ativos cujos dados terminam antes do fim pedido
no backtest; no Dashboard, ativos e séries atrasados em relação ao último pregão completo — ver
`services/dashboard.py`). Um `ErrorBoundary` por área transforma falhas de renderização em mensagem
legível, sem derrubar a aplicação.

## Erros

Toda chamada passa por `lib/http.ts` (um único cliente), que guarda status e tipo do erro do
backend. `lib/errors.ts` traduz para o usuário: título pelo que se tentava fazer (“Não foi possível
executar o estudo”), categoria (configuração inválida, dados indisponíveis, não encontrado, falha do
provedor, erro interno, plataforma fora do ar), a explicação do backend quando ela é útil e uma
sugestão. Um erro 500 nunca aparece como “500 Internal Server Error”; os detalhes técnicos ficam no
log da API. Respostas 4xx não são repetidas automaticamente (só falhas de rede e 5xx, até 2 vezes).

## Visualizações

Curva de patrimônio, drawdown, Sharpe e volatilidade móveis, retornos mensais, distribuição,
exposição, turnover, pesos, contribuição de risco (vol, drawdown, VaR/ES), sensibilidade,
walk-forward, Monte Carlo, **Deflated Sharpe** (barra com a linha de 95%) e **PBO** (distribuição
dos logits das divisões CSCV), IC e quantis de fatores, curvas de juros, duration, convexidade,
DV01 e key rates.

## Seleção de ativos, disclaimers e séries (redesign 2026-10-29)

Mudanças só de apresentação: payloads, identificadores e cálculos não mudaram (um backtest
reexecutado pela tela nova teve `config_hash`, `dataset_hash`, métricas, avisos e trades idênticos).

- **Novo estudo → Ativos**: busca rápida (código + Enter) para quem já sabe o ticker e um
  explorador (`<dialog>` nativo) com filtros facetados — classe (de `instrument_type`), bolsa
  (MIC com nome curto), moeda, fonte primária e situação (deslistados continuam selecionáveis).
  Cada contagem é o que o clique devolve; facetas sem ativo não aparecem. Cada linha é uma
  **listagem**; listagens do mesmo `security_id` são indicadas ("mesmo instrumento também listado
  como…"). O valor enviado continua sendo a chave de `listingKeys` (ticker ou `TICKER:MIC`).
  Regras em `lib/assetFilters.ts`.
- **Resultado → Disclaimers** (ao lado de Dados): todos os `warnings` da execução, agrupados por
  categoria (por código, `lib/disclaimers.ts`) e ordenados por gravidade (crítico, atenção, nota),
  com filtro por gravidade e por ativo; nível do dado/licença e ativos com dados encerrados antes do
  fim também ficam ali. O topo do resultado mantém só os avisos **críticos** e uma linha-resumo com
  as contagens. Os textos continuam os da engine (em inglês); código desconhecido cai em "Outros".
- **Risco**: ticker como identificador principal, bolsa · moeda como subtítulo, nome completo no
  tooltip e para leitor de tela (`components/AssetLabel.tsx`); siglas (MCTR, CTR…) com a definição no
  cabeçalho.
- **Fatores da regressão** (opções avançadas → relatório de risco): presets NEFIN, Fama-French 3,
  Carhart 4 e Fama-French 5 aparecem só quando todas as séries estão registradas e avisam quando
  alguma ainda não tem observações; continua possível informar qualquer ativo/série pelo código.
- **Market Data → Macro / Fatores**: busca, categorias da API em português, país, frequência,
  "só com dados armazenados" e comparação de até 4 séries, cada uma no próprio eixo e unidade (sem
  reescala ou transformação). Regras em `lib/seriesCatalog.ts`.
- **Estudo de fatores**: tabela com significado e dado exigido de cada fator, aviso quando o
  atributo necessário não foi importado, padrões explícitos e um bloco de revisão antes de executar.

## Testes

`npm test` (vitest): classificação e tradução de erros (inclusive que um 500 não mostra o status),
política de retry, roteamento (parse e ida-e-volta), busca de ativos (ordem e acentos); filtros facetados
de ativos, listagens irmãs, classificação dos disclaimers (nenhum aviso descartado), filtros de séries e
presets de fatores (`lib/redesign.test.ts`). Backend: definições cobrem as métricas
reportadas; regras de frescor; `/dashboard` e `/metrics/definitions`.

## Limitações

Há testes de render e de contrato sobre fixtures reais da API (`frontend/src/lib/*.test.ts(x)`), sem E2E em navegador automatizado (a verificação das 21 páginas originais foi feita no navegador);
algumas mensagens vindas do backend continuam em inglês (a categoria e o título são em português);
a seleção para comparação fica no navegador (localStorage).
