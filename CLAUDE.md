# asset-lmf — instruções do projeto

Plataforma de research quant e backtesting multi-asset (LMF Asset
Management). Prioridade de design (ver `README.md`): correção matemática →
qualidade de dados → reprodutibilidade → ausência de bias → arquitetura →
performance → UX.

## Arquitetura

- **Backend**: Python 3.12, FastAPI, SQLAlchemy 2.0 + Postgres, Alembic,
  gerenciado com `uv`. Sem Redis — fila de jobs é a própria Postgres
  (`SKIP LOCKED`, `backend/src/lmf_quant/jobs/`). QP solver de portfólio é
  NumPy puro (ADMM+KKT), deliberadamente sem scipy/cvxpy nesse caminho.
  Código em `backend/src/lmf_quant/`: `analytics`, `api`, `backtest`,
  `config`, `core`, `data` (+`providers/`), `database`, `diagnostics`,
  `factors`, `fixed_income`, `fundamentals`, `jobs`, `paper`, `portfolio`,
  `research`, `risk`, `services`, `strategies`, `universe`.
- **Frontend**: React 19 + Vite + TypeScript + Tailwind v4 + TanStack Query +
  ECharts, roteamento hash próprio, UI em português. `frontend/src/`.
- **Dados**: identidade em 3 camadas — `securities` (instrumento econômico)
  → `assets`/listings → `asset_identifiers` (ticker/FIGI/SEDOL/ISIN
  time-valid). Providers: Yahoo, B3 COTAHIST, Tesouro Direto, BCB SGS, FRED,
  US Treasury, Binance Public, Alpaca, CSV estruturado.
- **Engine**: execução T+1, identidade contábil exata de NAV por barra,
  custos obrigatórios, short borrow/rebate, multi-currency com decomposição
  de retorno, annualization dinâmica por calendário.
- **Renda fixa**: LTN/NTN-F/NTN-B/LFT, curvas BR_PRE/BR_REAL/BR_BREAKEVEN/
  US_TREASURY_PAR, VNA, duration/convexity/DV01/KRD.
- **Paper trading**: broker incremental event-sourced (`paper_events`
  append-only), reconciliado contra backtest em lote.
- **Research**: sensitivity, walk-forward, Monte Carlo, Deflated Sharpe
  Ratio, Probability of Backtest Overfitting (CSCV).

Docs detalhados em `docs/` (`ARCHITECTURE.md`, `DATA_MODEL.md`,
`BACKTEST_METHODOLOGY.md`, `FIXED_INCOME.md`, `CURRENCY.md`,
`STRATEGIES.md`, `YIELD_CURVES.md`, `PAPER_TRADING.md`, `API.md`, `UX.md`,
entre outros) — leia antes de assumir que um risco é novo.

## Princípios críticos (aplicam-se a todos os agentes e a você)

1. Não inventar dados financeiros. Sem cobertura → `DATA NOT AVAILABLE`
   explícito, nunca fill silencioso.
2. Não assumir comportamento não verificado — inspecione o código real antes
   de alterar.
3. Evitar duplicação: antes de implementar, procure se já existe (engine de
   renda fixa, QP solver, validação de dados, framework de research
   robustness já existem — não crie um segundo).
4. Preservar compatibilidade quando possível; mudança destrutiva é proposta
   explicitamente, nunca aplicada silenciosa.
5. Não alterar módulo fora do escopo da tarefa sem justificar.
6. Mudança relevante exige teste; nunca apague teste existente para passar.
7. Não mascarar erro (não capturar exception só para silenciar).
8. Não alterar resultado histórico de backtest silenciosamente — snapshots
   existem para reprodutibilidade bit-a-bit.
9. Prevenir look-ahead bias ativamente — é a causa de erro mais cara nesta
   plataforma (ver guards já testados: `test_lookahead_audit.py`,
   `test_engine_audit.py`, `test_no_lookahead_truncation_invariance`).
10. Priorizar determinismo/reprodutibilidade sobre conveniência.
11. Documentar decisão importante (metodologia nova de renda fixa, fórmula
    nova de quant) em `docs/`, não só no código.
12. Nunca substituir uma implementação existente sem entender por que ela
    existe (ex.: QP puro NumPy existe para não depender de extensões
    nativas, não por acaso).

## Regras financeiras (backtest/portfolio/fixed-income)

- Identidade contábil: `ΔNAV = Σ P&L_j + interest + financing − borrow_fee −
  costs` — não pode divergir.
- T+1 sempre: sinal usa dado até close de `i`, execução em `i+1`.
- Custo de transação é obrigatório; custo zero é warning, não omissão.
- Leverage e short accounting (borrow fee/rebate) são explícitos, nunca
  implícitos.
- `PaperEvent` é append-only — nunca editar retroativamente.

## Regras de dados

- Toda transformação importante é rastreável até a fonte (`provenance.py`,
  `DataIngestion`).
- Resolução de ticker é point-in-time; ambiguidade lança erro, não resolve
  "na sorte".
- FX: cross-rate via BRL/USD só em datas co-publicadas, sem interpolação.

## Regras de schema

- Toda mudança de schema é uma migration Alembic nova.
- Mudança destrutiva (drop, narrowing, NOT NULL retroativo) é proposta
  explicitamente antes de gerar a migration.
- Não editar migration já aplicada/mergeada.

## Workflow e testes

`backend/`: `uv run pytest` (unit+integration, exclui marker `network` por
padrão); `uv run pytest -m network` valida contra providers reais.
`frontend/`: `npm test` (Vitest).

Protocolo de trabalho (todos os agentes): `INSPECT → PLAN → IMPLEMENT → TEST
→ REVIEW → REPORT`. Formato de handoff entre agentes em
`.claude/AGENT_PROTOCOL.md`.

## Subagentes (`.claude/agents/`)

| Agent | Domínio |
|---|---|
| `architect` | orquestração, decomposição de tarefas, decisões cross-domínio |
| `data` | dados de mercado: ingestão, providers, identidade de ativos, FX, provenance; fundos não listados (CVM) |
| `fundamentals` | demonstrações CVM/SEC, normalização, leitura ponto-no-tempo, múltiplos "na data" |
| `valuation` | premissas, projeção, DCF e métodos alternativos, cenários |
| `credit` | crédito do emissor, covenants cadastrados, estresse |
| `database` | schema, migrations, modelos SQLAlchemy |
| `quant` | métricas, risco agregado, research (sensitivity/walk-forward/MC/DSR/PBO), factors |
| `portfolio` | backtest engine, contabilidade, execução, paper trading |
| `fixed-income` | bonds, curvas, VNA, duration/DV01 |
| `testing` | testes unit/integration/property, tentar quebrar o sistema |
| `auditor` | auditoria adversarial read-only, classifica achados, não corrige |
| `frontend` | views/componentes/gráficos React |
| `api` | contratos REST FastAPI (routers/schemas) |
| `performance` | profiling, jobs/fila, paralelismo — só com medição |

Delegue para o especialista quando a tarefa cai claramente no domínio dele;
use `architect` quando a tarefa cruza domínios ou o escopo/risco não está
claro. Mudança em `backtest/`, `portfolio/`, `fixed_income/`,
`fundamentals/`, `valuation/` ou `credit/` sempre termina com handoff para
`testing`. Cada agente edita só as pastas do seu domínio; trabalho que cruza
backend e frontend começa pelo contrato em `docs/contracts/`.
