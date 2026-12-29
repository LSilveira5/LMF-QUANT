# LMF Quant

> **English summary.** LMF Quant is a local-first, multi-asset quantitative research and backtesting platform:
> FastAPI + pandas + PostgreSQL backend, a PostgreSQL-backed job queue with workers, and a React/TypeScript frontend,
> all started with one `docker compose` command. It focuses on correctness and reproducibility: next-bar execution
> with explicit costs, point-in-time data without look-ahead, dataset snapshots with lineage, versioned execution
> rules, and a deterministic re-run check for every backtest. It is a personal, non-commercial project that serves as
> the base for the Asset Management module of Liga de Mercado Financeiro UFU (a student finance league at the Federal
> University of Uberlândia, Brazil). The rest of this document is in Portuguese. Educational use only; nothing here is
> investment advice.

## O que é

LMF Quant é uma plataforma de pesquisa quantitativa e backtesting multiativo que roda inteira na máquina de quem a
usa (local-first): dados de mercado com cache e controle de qualidade, estratégias plugáveis, motor de backtest com
execução na barra seguinte e custos obrigatórios, estudos de robustez, paper trading simulado, API REST e interface
web.

É um projeto pessoal, sem fins comerciais, que serve de base para o módulo de Asset Management da Liga de Mercado
Financeiro UFU. Este repositório é uma exportação pública do projeto: o código da aplicação é o mesmo da versão de
desenvolvimento; o que ficou de fora e por quê está em [PUBLIC_EXPORT_NOTES.md](PUBLIC_EXPORT_NOTES.md).

Prioridades do projeto, nesta ordem: correção matemática, qualidade dos dados, reprodutibilidade, ausência de vieses,
arquitetura, performance, experiência de uso.

Versão: aplicação 0.1.0, motor 0.18.0, regras de execução `rules_v12` para execuções novas.

## Funcionalidades

**Backtests e reprodução**
- Backtest de uma ou várias estratégias com custos, slippage, proventos, splits, alavancagem e venda a descoberto
  explícitos; a identidade contábil do patrimônio é verificada a cada barra.
- Cada execução grava a configuração completa, os hashes (`config_hash`, `dataset_hash`) e as versões do aplicativo,
  do motor, da estratégia e das regras de execução. `POST /backtests/{id}/rerun` reexecuta e informa se configuração,
  dados e métricas são idênticos; um experimento congela os dados em um snapshot para reprodução exata.
- Exportação em JSON, CSV e XLSX e relatório HTML autossuficiente e determinístico.

**Estratégias e construtor de regras**
- Dez estratégias registradas: `BUY_AND_HOLD`, `SMA_CROSSOVER`, `MOMENTUM`, `MEAN_REVERSION`, `RSI`, `BREAKOUT`,
  `DUAL_MOMENTUM`, `VOL_TARGET`, `FUNDAMENTAL_FILTER` e `RULE_BUILDER`.
- `RULE_BUILDER` interpreta uma árvore de regras sobre uma biblioteca de indicadores
  ([docs/STRATEGY_RULES.md](docs/STRATEGY_RULES.md), [docs/INDICATORS.md](docs/INDICATORS.md)); as árvores salvas são
  versionadas.

**Portfólio**
- Alocadores `equal_weight`, `fixed_weight`, `inverse_vol`, `risk_parity`, `momentum`, `vol_target`, `min_variance`,
  `max_sharpe`, `max_diversification` e `hrp`; rebalanceamento por calendário ou por bandas; universo ponto-no-tempo.
- Exposição, custos, capacidade, risco ex-ante e atribuição de um backtest gravado.
- Fronteira eficiente com ações, fundos e renda fixa na mesma carteira.

**Renda fixa, futuros e câmbio**
- Tesouro Direto (LTN, NTN-F, NTN-B, LFT), títulos marcados a modelo por curva e títulos sintéticos indexados a CDI
  ou IPCA, com rótulos como "IPCA + 6,00% a.a."; curvas de juros, duration, convexidade, DV01 e key rates
  ([docs/FIXED_INCOME.md](docs/FIXED_INCOME.md), [docs/YIELD_CURVES.md](docs/YIELD_CURVES.md)).
- Futuros com multiplicador e ajuste diário, futuros contínuos com regra de rolagem, carteiras multimoeda com
  decomposição do retorno ([docs/CURRENCY.md](docs/CURRENCY.md)).

**Análise de empresas (Equity Research)**
- Ficha da empresa a partir dos demonstrativos oficiais (CVM e SEC), lidos pela data em que eram públicos:
  histórico financeiro, indicadores de crédito e covenants com distância até o limite.
- Valuation por fluxo de caixa descontado e modelo de três demonstrações preenchido por planilha (o usuário baixa o
  modelo, preenche as premissas e envia de volta).

**Fundos, crédito privado e imposto**
- Fundos não listados pela cota diária da CVM; CDB, LCI, LCA, CRI e CRA cadastrados pelo contrato, com marcação pela
  curva quando pedido.
- Séries do setor elétrico brasileiro: reservatórios, afluência, carga e custo marginal (ONS); bandeira e tarifa
  residencial de 34 distribuidoras (ANEEL).
- Estimativa do resultado depois do imposto de um backtest, por perfil (pessoa física ou cotista de fundo), com as
  regras e os limites usados à mostra. É uma estimativa com as regras atuais e não substitui um contador.

**Estudos de pesquisa**
- Sensibilidade de parâmetros, walk-forward, Monte Carlo, pesquisa de fatores, comparação de estratégias e de
  alocadores, sensibilidade a custos e a atraso de execução.
- Painel de robustez (PSR, DSR, regimes, janelas de crise, choques) e Deflated Sharpe / PBO nos estudos de
  sensibilidade ([docs/ROBUSTNESS.md](docs/ROBUSTNESS.md)).

**Paper trading e organização**
- Paper trading orientado a eventos (log append-only), com as mesmas regras do motor e reconciliação com o backtest
  ([docs/PAPER_TRADING.md](docs/PAPER_TRADING.md)). É simulado: não há conexão com corretora.
- Comparação lado a lado, sem ranking; projetos, etiquetas, notas e favoritos, fora de qualquer hash.
- Modo opcional com token JWT emitido por um site externo e separação por conta (`LMF_AUTH_MODE=jwt`); o padrão é
  local, de um só usuário.

## Arquitetura

```mermaid
flowchart LR
    U[Navegador] --> FE[Frontend<br/>React + TypeScript, nginx]
    FE -->|/api| API[API<br/>FastAPI]
    API --> DB[(PostgreSQL<br/>dados, resultados, fila de jobs)]
    API -->|enfileira jobs| DB
    W[Worker<br/>jobs e agendador diário] -->|retira jobs<br/>FOR UPDATE SKIP LOCKED| DB
    API --> ENG[Motor quantitativo<br/>estratégias, portfólio, backtest,<br/>risco, renda fixa, robustez]
    W --> ENG
    ENG --> DB
    API --> PRV[Providers de dados<br/>capacidades declaradas por fonte]
    W --> PRV
    PRV -->|ingestão incremental,<br/>validação, linhagem| DB
    EXT[Fontes externas<br/>e CSV do usuário] --> PRV
```

| Serviço (compose) | O que faz | Porta no host (padrão) |
|---|---|---|
| `db` | PostgreSQL 16 | `127.0.0.1:5433` |
| `api` | FastAPI; aplica as migrações ao subir | `127.0.0.1:8000` |
| `worker` | executa os jobs da fila e o agendador diário | nenhuma |
| `frontend` | nginx com o build estático; encaminha `/api/*` para a API | `127.0.0.1:5173` |
| `test` | executor de testes (perfil `test`) | nenhuma |

Backend em Python 3.12 (FastAPI, SQLAlchemy 2, Alembic, pandas, NumPy, SciPy), gerenciado com `uv`; frontend em
React 19, TypeScript, Vite, Tailwind, TanStack Query e ECharts. A fila de jobs fica no próprio PostgreSQL, sem Redis.
Detalhes em [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) e [docs/DATA_MODEL.md](docs/DATA_MODEL.md).

### Decisões de projeto

- **Identidade de listagem `TICKER:MIC` com validade temporal.** Um ativo é uma listagem em um venue (MIC ISO 10383),
  e os identificadores (ticker, ISIN, FIGI) têm período de validade. Um ticker ambíguo é erro, não um palpite;
  `TICKER:MIC` é a forma explícita. Calendário, país e fuso vêm do venue; mudança de ticker, de venue ou de MIC não
  quebra o histórico.
- **Ponto-no-tempo, sem look-ahead.** O sinal é calculado com informação até o fechamento de T e a ordem é executada
  em T+1. Universos, atributos de ativos, fundamentos e eventos corporativos são lidos pela data em que a informação
  ficou disponível, não pela data a que se referem. Há testes dedicados a detectar look-ahead.
- **`DatasetSnapshot` e linhagem.** Cada backtest registra um `dataset_hash` dos dados que usou; um experimento
  congela esses dados em um snapshot, com a origem de cada série (provider, data de obtenção, ajustes aplicados).
  Reexecutar compara configuração, dados e métricas, e as regras de execução são versionadas (`rules_v0` a
  `rules_v12`): resultados gravados sob uma versão antiga continuam reproduzíveis.
- **Capacidades por provider e `DataUnavailableError`.** Cada provider declara o que oferece
  (`ProviderCapabilities`). Quando um dado não existe na fonte, a plataforma levanta `DataUnavailableError` em vez de
  preencher, interpolar ou trocar de fonte em silêncio. Dado faltante é informado, nunca inventado.
- **Custos obrigatórios e avisos.** Não existe backtest sem custos declarados; diagnósticos avisam sobre taxa livre
  de risco zero, dados exploratórios, cobertura incompleta e outros limites do resultado.

## Desenvolvimento com subagentes do Claude Code

O projeto foi desenvolvido com o Claude Code, usando subagentes especializados definidos em
[`.claude/agents/`](.claude/agents/) e regras comuns em [CLAUDE.md](CLAUDE.md). Os arquivos estão no repositório
como registro do método de trabalho.

| Agente | Papel |
|---|---|
| `architect` | orquestra tarefas que cruzam domínios, decide a que especialista delegar e consolida os resultados |
| `data` | ingestão, normalização, proveniência, identificadores e providers |
| `database` | schema, migrações Alembic, integridade e índices |
| `portfolio` | motor de backtest, execução, contabilidade de caixa e posições, paper trading |
| `quant` | métricas, estatística, risco de carteira e metodologia de pesquisa |
| `fixed-income` | títulos, curvas, duration, convexidade e marcação a modelo |
| `fundamentals` | demonstrativos das empresas (CVM e SEC), normalização de contas e leitura ponto-no-tempo |
| `valuation` | projeções, fluxo de caixa descontado, custo de capital e cenários |
| `credit` | indicadores de crédito do emissor, covenants e folga até o limite |
| `api` | contratos REST: rotas, schemas, validação e erros |
| `frontend` | telas, componentes e gráficos |
| `performance` | profiling e otimização, só com medição |
| `testing` | testes unitários, de integração, baseados em propriedades e de regressão |
| `auditor` | auditoria adversarial independente; encontra problemas e não os corrige |

Todo agente segue o mesmo fluxo, descrito em [.claude/AGENT_PROTOCOL.md](.claude/AGENT_PROTOCOL.md):

```
INSPECT → PLAN → IMPLEMENT → TEST → REVIEW → REPORT
```

O resultado de cada tarefa volta em um formato fixo de handoff (Task, Context, Findings, Changes, Files Modified,
Tests, Risks, Open Questions, Recommended Next Agent), para que o agente seguinte não precise reconstruir o contexto.
Quando uma tarefa exige mudança fora do domínio do especialista, ele para e devolve ao `architect`. Mudanças de
maior risco passam por uma auditoria separada antes de serem aceitas.

## Resultados

### Backtest de demonstração

Os números abaixo são uma **demonstração sobre dados sintéticos**: os ativos `DEMOA` a `DEMOD` e o benchmark
`DEMOIDX` são fictícios, gerados com semente fixa por `examples/demo/generate_demo_data.py`. Eles mostram o fluxo
(importar, rodar, reproduzir) e o formato dos resultados. Não descrevem nenhum mercado real, não indicam desempenho
esperado de estratégia alguma e não são recomendação.

Configuração: quatro ativos com pesos iguais, de 2023-01-02 a 2024-12-31, capital inicial de 100.000, execução na
abertura da barra seguinte, comissão de 0,10% e slippage de 0,05% por execução, ações inteiras, sem alavancagem,
taxa livre de risco zero.

| Métrica | SMA 20/50 | Buy and hold | Benchmark DEMOIDX |
|---|---:|---:|---:|
| Retorno total | 8,49% | 18,63% | 10,17% |
| CAGR | 4,17% | 8,94% | 4,97% |
| Volatilidade anualizada | 13,10% | 19,59% | 18,11% |
| Sharpe | 0,37 | 0,52 | 0,35 |
| Drawdown máximo | -14,47% | -24,48% | -20,12% |
| Ordens executadas | 92 | 4 | — |
| Comissão total | 1.070,78 | 99,81 | — |

![SMA 20/50: patrimônio](docs/img/demo_sma_crossover_equity.svg)

![SMA 20/50: drawdown](docs/img/demo_sma_crossover_drawdown.svg)

A tabela completa, os hashes de reprodução e os gráficos do buy and hold estão em
[docs/demo_results.md](docs/demo_results.md); os valores exatos devolvidos pela API, em
[docs/demo_results.json](docs/demo_results.json). Rodar a demonstração quatro vezes a partir de um banco limpo
produziu o mesmo arquivo de resultados, byte a byte.

### Testes

Medido nesta versão pública, a partir de um clone limpo, com `docker compose`:

| Suíte | Resultado |
|---|---|
| Backend (`pytest -m "not network"`) | 8138 passaram, 0 falharam, 182 pulados, 12 falhas esperadas (xfail), 81 de rede fora da execução |
| Frontend (`vitest`) | 1008 passaram, 0 falharam, 2 pulados |
| Frontend (`tsc`) | sem erros de tipo |

Os testes pulados têm o motivo registrado: 29 dependem de fixtures ou de textos de licença que não fazem parte desta
versão pública; os demais são pulos de projeto (geradores de fixtures que só rodam quando chamados pelo nome,
verificações opcionais contra dados locais que não estão no repositório, casos parametrizados que não se aplicam a um
provider). Os testes marcados `network`, que chamam fontes reais pela internet, ficam fora da execução padrão. A
lista dos testes pulados por causa da versão pública está em [PUBLIC_EXPORT_NOTES.md](PUBLIC_EXPORT_NOTES.md).

## Como rodar

Requisito: Docker com o plugin Compose.

```bash
cp .env.example .env
# edite o .env: defina POSTGRES_PASSWORD (obrigatória; não há senha padrão)
docker compose --profile full up -d --build
```

- Interface: http://localhost:5173
- API e documentação interativa: http://localhost:8000/docs (`GET /health` informa as versões)
- Se as portas 5173, 8000 ou 5433 estiverem em uso, mude `LMF_FRONTEND_PORT`, `LMF_API_PORT` e `POSTGRES_PORT` no
  `.env`.

As portas são publicadas só em `127.0.0.1`. Com `LMF_AUTH_MODE=off` (o padrão) a API não tem autenticação: não a
exponha na rede.

Demonstração (com a plataforma no ar; só biblioteca padrão do Python):

```bash
python examples/demo/run_demo.py --api http://127.0.0.1:8000
```

O script importa os CSVs sintéticos, roda os dois backtests e grava as métricas e os gráficos. Ver
[examples/demo/README.md](examples/demo/README.md).

Testes do backend (em um PostgreSQL descartável, nunca no banco da aplicação):

```bash
docker network create --internal lmf-public-testnet
docker run -d --name lmf-public-testpg --network lmf-public-testnet --network-alias lmf-testpg \
  -e POSTGRES_USER=lmftest -e POSTGRES_PASSWORD=<senha-de-teste> -e POSTGRES_DB=lmf_quant_test1 postgres:16-alpine
export LMF_TEST_DATABASE_URL=postgresql+psycopg://lmftest:<senha-de-teste>@lmf-testpg:5432/lmf_quant_test1
docker compose --profile test run --rm test -m "not network" -rs
```

Testes do frontend:

```bash
cd frontend && npm ci && npm test && npm run typecheck
```

Para parar: `docker compose --profile full down` (sem `-v`, para manter os dados).

Dados reais: a plataforma baixa dados de terceiros quando o usuário pede. Alguns providers precisam de chave ou de
um User-Agent com contato declarado, configurados no `.env`; sem isso eles recusam rodar com um erro claro. Quem
opera a instalação é responsável por respeitar os termos de uso de cada fonte. Ver
[DATA_SOURCES.md](DATA_SOURCES.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | componentes, fluxo de dados, fila de jobs |
| [docs/BACKTEST_METHODOLOGY.md](docs/BACKTEST_METHODOLOGY.md) | regras de execução, custos, versões `rules_v*` |
| [docs/DATA_MODEL.md](docs/DATA_MODEL.md) | listagens, identificadores, snapshots |
| [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md) | validação e qualidade dos dados |
| [docs/STRATEGIES.md](docs/STRATEGIES.md), [docs/STRATEGY_RULES.md](docs/STRATEGY_RULES.md), [docs/INDICATORS.md](docs/INDICATORS.md) | estratégias, gramática de regras, indicadores |
| [docs/FIXED_INCOME.md](docs/FIXED_INCOME.md), [docs/YIELD_CURVES.md](docs/YIELD_CURVES.md) | renda fixa e curvas |
| [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md) | estudos de robustez |
| [docs/PAPER_TRADING.md](docs/PAPER_TRADING.md) | paper trading |
| [docs/CURRENCY.md](docs/CURRENCY.md), [docs/FUNDAMENTALS.md](docs/FUNDAMENTALS.md) | câmbio e fundamentos |
| [docs/API.md](docs/API.md), [docs/UX.md](docs/UX.md) | API REST e interface |

## Roadmap

A versão 1.0 trouxe o motor multiativo, renda fixa, construtor de regras, portfólio, robustez, paper trading,
relatórios e modo com autenticação por token. A 2.0 acrescentou a análise de empresas, fundos da CVM, crédito privado
por contrato, covenants, fronteira com renda fixa e a estimativa de imposto. Ideias para depois, sem data:

- valuation por múltiplos e simulação de premissas;
- imposto sobre rendimentos (dividendos, juros sobre capital próprio, cupons) e regras por período histórico;
- mais fontes de dados com licença adequada para uso institucional.

## Limitações

- **Os resultados dependem dos dados.** As fontes gratuitas têm limites: o Yahoo Finance é uma fonte não oficial,
  com termos de uso pessoal e sem ativos deslistados, o que introduz viés de sobrevivência em universos montados só
  com ele. A plataforma marca esses dados como exploratórios e avisa, mas não substitui a escolha das fontes.
- **Nenhum dado de mercado acompanha o repositório.** Só há dados sintéticos de demonstração e pequenos trechos de
  fontes públicas usados como fixtures de teste, cada um sob a licença da própria fonte.
- **Versão pública reduzida.** O registro de licenças de dados é mínimo, alguns documentos internos não foram
  publicados e parte dos testes é pulada por depender de fixtures que não podem ser redistribuídas.
- **Backtest não é previsão.** Custos, slippage e liquidez são modelos; execução real difere. O paper trading é
  simulado.
- **Uso local.** O modo padrão não tem autenticação e foi pensado para uma máquina. O modo com token JWT existe e é
  testado, mas a plataforma não passou por auditoria de segurança externa nem foi operada em produção pública.
- **Projeto de uma pessoa.** Os números foram verificados por testes e por auditorias internas feitas com
  subagentes, não por revisão independente de terceiros.
- **Idioma.** A interface e a documentação estão em português; o código e os comentários, em inglês.

## Aviso

Projeto educacional e de pesquisa. Nada neste repositório é recomendação de investimento, oferta de valores
mobiliários ou consultoria financeira. Resultados de backtest, inclusive os de demonstração, não garantem resultados
futuros. O software é fornecido como está, sem garantias, nos termos da licença.

## Licença

Código sob a [licença MIT](LICENSE). Os arquivos de dados de terceiros usados como fixtures de teste continuam sob
as licenças das respectivas fontes, listadas em [DATA_SOURCES.md](DATA_SOURCES.md).

## Autor

Luciano Lorenzato da Silveira — Economia UFU, Diretor Acadêmico da Liga de Mercado Financeiro UFU.
[linkedin.com/in/luciano-lorenzato-da-silveira](https://www.linkedin.com/in/luciano-lorenzato-da-silveira)
