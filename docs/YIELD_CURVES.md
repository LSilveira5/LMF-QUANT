# Curvas de juros

Tabelas: `curve_definitions` (metadados e método) e `yield_curves` (pontos por curva e data).
Código em `fixed_income/curves.py`; API em `/yield-curves`; tela em *Market Data → Curvas de juros*.

| Curva | Fonte | Tipo | Construção |
|---|---|---|---|
| `BR_PRE` | Tesouro Direto | zero nominal, exponencial DU/252 | taxa de venda (bid) das **LTN** (zero cupom) |
| `BR_REAL` | Tesouro Direto | zero real, exponencial DU/252 | taxa de venda das **NTN-B Principal** (zero cupom sobre VNA) |
| `BR_BREAKEVEN` | derivada | inflação implícita | (1 + pré) / (1 + real) − 1 nos vértices padrão cobertos pelas duas curvas |
| `US_TREASURY_PAR` | US Treasury | par yield, semestral | publicada, sem transformação; `tenor_days = round(anos × 365)` |

- **Prazo (Brasil):** dias úteis da liquidação até o vencimento. Usa o calendário nacional point-in-time
  e a convenção de liquidação do Tesouro (ver [FIXED_INCOME.md](FIXED_INCOME.md)).
- **Bootstrapping:** os títulos zero cupom (LTN; NTN-B Principal) definem a curva até o vencimento
  mais longo deles. Cada título com cupom que vence além disso (NTN-F; NTN-B) acrescenta um vértice
  no seu vencimento, resolvido para que seus fluxos descontados pela curva reproduzam o preço na
  taxa publicada. O rótulo do vértice registra o título de origem (`LTN`, `NTN-F`, `NTNB-P`,
  `NTN-B`). Em 2026-09-18 a BR_PRE passou a ir até 2037 (antes 2032) e a BR_REAL até 2060. NTN-F e
  NTN-B que não entram no bootstrapping precificam a −18 a +4 bp da curva (Z-spread).
- **Ponta curta:** fluxos antes do primeiro vértice usam a taxa do primeiro vértice (convenção
  usual de mercado), e todo resultado que usa essa convenção a informa.
- **Interpolação (Brasil): flat-forward.** O log do fator de desconto é linear no tempo entre os vértices,
  que é a convenção de mercado para curvas DU/252.
- **Sem extrapolação:** prazo fora do intervalo [vértice mais curto, mais longo] retorna
  `DATA NOT AVAILABLE (outside curve range)`. Exemplo (2026-09-18): a BR_PRE vai de 71 a 1323 du,
  então 1M, 3M, 7Y e 10Y ficam indisponíveis.
- **Forwards:** calculados entre vértices consecutivos, `((1+z2)^t2 / (1+z1)^t1)^(1/(t2−t1)) − 1`.
- **Curva dos EUA:** vértices como publicados. Um prazo ausente numa data fica ausente.

## Cobertura construída (verificação de 2026-09-23)

| Curva | Datas | Pontos | Início |
|---|---|---|---|
| `BR_PRE` | 5421 | 28 099 | 2004-12-31 |
| `BR_REAL` | 5285 | 18 832 | 2005-07-18 |
| `BR_BREAKEVEN` | 3309 | 8 378 | 2012-05-11 |
| `US_TREASURY_PAR` | 1682 | 21 565 | 2020-01-02 (período baixado) |

A curva BR_REAL começa quando há NTN-B Principal suficiente.

## Limitações

- **Poucos vértices:** as curvas do Tesouro Direto têm poucos vértices (os títulos ofertados).
  Para uma curva pré mais densa (DI futuro / taxas referenciais B3), não há fonte integrada: a página
  da B3 retornou erro na verificação.
- **Curvas de spread:** as de crédito (spreads corporativos) ainda não estão implementadas.
- **Taxas de venda:** as taxas são as de venda do Tesouro Direto, não taxas de mercado secundário.

## API

- `GET /yield-curves`: definições e cobertura.
- `GET /yield-curves/{code}?on=AAAA-MM-DD`: última data até `on`, com pontos, vértices padrão e forwards.
- `GET /yield-curves/{code}/history?tenor_days=&start_date=&end_date=`: série de um vértice
  (interpolado nas curvas zero).
- `POST /yield-curves/sync`: reconstrói as curvas brasileiras a partir das cotações armazenadas e baixa a curva dos EUA.
