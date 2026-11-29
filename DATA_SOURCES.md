# Origem dos arquivos de dados

Todo arquivo de dados deste repositório está listado aqui, com a origem e as condições de uso. Há três tipos:

- **sintético**: gerado por código deste repositório (testes ou script), sem nenhum dado de mercado;
- **real, uso livre com atribuição**: pequenos trechos de respostas oficiais de órgãos públicos ou de dados abertos,
  usados como fixtures de teste dos providers; continuam sob a licença da fonte (indicada abaixo), não sob a licença
  do código deste repositório;
- **não incluído**: fixtures que existem na versão de desenvolvimento e ficaram fora daqui (ver o fim deste arquivo).

Os providers de dados da plataforma baixam dados de terceiros quando o usuário pede. Quem roda a plataforma é
responsável por respeitar os termos de cada fonte; nenhum dado baixado faz parte deste repositório.

## Sintéticos

| Caminho | Conteúdo | Como foi gerado |
|---|---|---|
| `examples/demo/data/` | 5 CSVs diários (`DEMOA`, `DEMOB`, `DEMOC`, `DEMOD`, benchmark `DEMOIDX`; tickers fictícios), 2023-01-02 a 2024-12-31 | sintético, gerado por `examples/demo/generate_demo_data.py` (semente 20240101; modelo descrito em `examples/demo/README.md`) |
| `docs/demo_results.json`, `docs/demo_results.md`, `docs/img/demo_*.svg`, `docs/demo_example_output.txt` | resultado do backtest de demonstração (métricas, gráficos, saída do script) | sintético: produzido por `examples/demo/run_demo.py` sobre os CSVs de `examples/demo/data/`; números de demonstração, sem relação com nenhum mercado |
| `backend/tests/fixtures/comparison/` | respostas da API de comparação de estratégias | sintético, gerado por `backend/tests/integration/test_comparison_fixtures.py` (`test_print_comparison_fixtures`) sobre um mundo de preços sintético |
| `backend/tests/fixtures/portfolio/` | respostas da API de pesquisa de carteiras (exposição, custos, ordens, estudo de alocadores) | sintético, gerado por `backend/tests/integration/test_portfolio_fixtures.py` e `test_portfolio_fixtures_mixed.py` |
| `backend/tests/fixtures/portfolio2/` | atribuição, bandas de rebalanceamento, risco ex-ante | sintético, gerado por `backend/tests/integration/test_portfolio2_fixtures.py` |
| `backend/tests/fixtures/builder/` | respostas da API do construtor de regras | sintético, gerado por `backend/tests/integration/test_builder_fixtures.py` |
| `backend/tests/fixtures/capacity/` | capacidade / liquidez | sintético, gerado por `backend/tests/integration/test_capacity_runs.py` |
| `backend/tests/fixtures/robustness/` | robustez (janelas de crise, choques, walk-forward, custos) | sintético, gerado por `backend/tests/integration/test_robustness_fixtures.py` |
| `backend/tests/fixtures/report/` | comparação unificada e relatórios HTML | sintético, gerado por `backend/tests/integration/test_report_fixtures.py` |
| `backend/tests/fixtures/paper2/` | paper trading multiativo | sintético, gerado por `backend/tests/integration/test_paper_multi_asset.py` (`test_print_paper2_fixtures`) |
| `backend/tests/fixtures/v12/` | atraso de execução (`rules_v12`) | sintético, gerado por `backend/tests/integration/test_v12_fixtures.py` |
| `backend/tests/fixtures/org/` | projetos, etiquetas, notas e respostas de autenticação da API `/org` | sintético, gerado por `backend/tests/integration/test_b44_org.py` |
| `backend/tests/fixtures/synthetic/` | ativos sintéticos de renda fixa e emenda de histórico | sintético, gerado por `backend/tests/integration/test_synthetic_sy_api.py` |
| `backend/tests/fixtures/availability_parity/` | hashes de resultados do motor 0.6.1 sobre mundos sintéticos (caminhadas com semente) | sintético, referência de `backend/tests/integration/test_availability_parity_attack.py` |
| `backend/tests/fixtures/jwt/` | chave pública RSA descartável e tokens assinados com ela (a chave privada não foi guardada) | sintético, gerado com OpenSSL para `backend/tests/unit/test_b44_jwt.py` |
| `backend/tests/fixtures/strategy_registry_pins.json` | hashes de identidade das estratégias embutidas (sem dados de mercado) | gerado a partir do código das estratégias; lido por `backend/tests/unit/test_strategy_identity_pins.py` |
| `frontend/src/lib/__fixtures__/` | cópias byte a byte das famílias sintéticas acima (builder, capacity, comparison, org, paper2, portfolio, portfolio2, report, robustness, synthetic, v12) | sintético (mesma origem das cópias em `backend/tests/fixtures/`) |

Os testes também constroem, em código, linhas no formato de cada provider (COTAHIST, CVM, SEC, Binance, Alpaca, ...)
com valores sintéticos; cada módulo de teste diz quando um valor é real.

## Reais, uso livre com atribuição

Trechos pequenos (poucas linhas) de respostas oficiais, baixados para servir de fixture dos testes dos providers.
Licenças conforme os termos de cada fonte; os valores não foram alterados.

| Caminho | Fonte | Licença / termos | Atribuição |
|---|---|---|---|
| `backend/tests/fixtures/tw/` (`STOCK_DAY_ALL.sample.json`, `t187ap03_L.sample.json`, `holidaySchedule.json`, `README.md`) | Taiwan Stock Exchange, OpenAPI oficial (https://openapi.twse.com.tw/v1), obtido em 2026-10-16 | Open Government Data License, versão 1.0 (https://data.gov.tw/license): qualquer finalidade, com atribuição | Taiwan Stock Exchange (臺灣證券交易所) 2026, OpenAPI datasets STOCK_DAY_ALL, t187ap03_L e holidaySchedule: estes dados abertos são publicados sob a Open Government Data License, versão 1.0 (https://data.gov.tw/license). |
| `backend/tests/fixtures/tesouro_direto_sample.csv` | Tesouro Transparente, dataset "Taxas dos Títulos Ofertados pelo Tesouro Direto" (66 linhas copiadas sem alteração) | Open Database License (ODbL) 1.0 (https://opendatacommons.org/licenses/odbl/1-0/): o trecho continua sob ODbL | Fonte: Tesouro Nacional / Tesouro Transparente. |
| `backend/tests/fixtures/ecb/` (`est_b_wt.csv`, `exr_d_usd_eur.csv`, `fm_d_dfr.csv`, `yc_b_aaa_sr_10y.csv`) | ECB Data Portal (primeiras linhas de respostas `format=csvdata`), obtido em 2026-10-07 | política de uso das estatísticas do BCE: reuso livre, citando a fonte, sem alterar os valores | Source: ECB statistics. |
| `backend/tests/fixtures/eurostat/` (`namq_10_gdp_ea_2024.csv`, `prc_hicp_minr_ea_2024q1.csv`) | Eurostat (SDMX-CSV), obtido em 2026-10-07 | política de reuso da Comissão Europeia (Decisão 2011/833/UE), CC BY 4.0 | Source: Eurostat. |
| `backend/tests/fixtures/bls/cpi_2024q1.json` | U.S. Bureau of Labor Statistics, Public Data API (CPI-U, 1º trim. 2024), obtido em 2026-10-07 | estatística do governo dos EUA; termos da API do BLS: citar a data de obtenção e que o BLS não responde pelos dados após a obtenção | Fonte: U.S. Bureau of Labor Statistics, obtido em 2026-10-07. BLS.gov cannot vouch for the data or analyses derived from these data after the data have been retrieved from BLS.gov. |
| `backend/tests/fixtures/frb/h6_2024q1.csv` | Board of Governors of the Federal Reserve System, Data Download Program (H.6), obtido em 2026-10-07 | domínio público (salvo indicação em contrário), citando o Board | Fonte: Board of Governors of the Federal Reserve System, H.6. |
| `backend/tests/fixtures/nyfed/` (`effr_search.json`, `sofr_search.json`) | Federal Reserve Bank of New York, Markets Data API (dois registros de cada taxa), obtido em 2026-10-07 | Terms of Use do New York Fed: uso e distribuição permitidos mantendo o aviso das taxas de referência | The EFFR and the SOFR are subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of the EFFR or the SOFR by this repository, does not sanction or endorse any part of it, and is not affiliated with it. |
| `backend/tests/fixtures/cftc/gold_oi_2024_12.json` | U.S. Commodity Futures Trading Commission, Commitments of Traders (Public Reporting Environment), obtido em 2026-10-07 | domínio público; a CFTC pede reconhecimento da fonte | Fonte: U.S. Commodity Futures Trading Commission. |
| `backend/tests/fixtures/gleif/petrobras_cnpj.json` | GLEIF, API de dados LEI (registro de um emissor, campos reduzidos), obtido em 2026-10-07 | CC0 1.0 | Fonte: GLEIF (Global Legal Entity Identifier Foundation). |

## Não incluídos

Ficaram fora desta versão, e os testes que dependem deles são pulados com o motivo (ver `PUBLIC_EXPORT_NOTES.md`):

- `backend/tests/fixtures/cn/` (Tencent, Sina, SSE): os termos dessas fontes não permitem redistribuição;
- `backend/tests/fixtures/coinbase/`: os termos da Coinbase proíbem compartilhar os dados;
- `backend/tests/fixtures/boj/` (Banco do Japão): decisão do autor.
