# Fundamentos e dados regulatórios point-in-time (Fase B)

Estado em 2026-09-25:
- **10A (CVM) e 10D/10F (fundação point-in-time):** aprovados;
- **10B (SEC EDGAR), 10C (normalização) e 10E (snapshots):** implementados, aguardando revisão
  (seções 8 a 10).

## 1. Por que não é um MarketDataProvider

Preço é uma série com uma dimensão de tempo. Um dado fundamentalista tem **duas**:

| Dimensão | Campo | Exemplo |
|---|---|---|
| Período financeiro (a que o valor se refere) | `period_start` .. `period_end` (`period_start` vazio para posições de balanço) | Receita de 2025-01-01 a 2025-12-31 |
| Quando se tornou público | `filing_date` (recebimento pela CVM) e `availability_date` (primeiro dia utilizável) | recebido em 2026-03-15, utilizável a partir de 2026-03-16 |

Por isso a fase B tem interfaces próprias, em `fundamentals/base.py`:

- `RegulatoryDataProvider`: cadastro de companhias;
- `FundamentalDataProvider`: documentos periódicos e os valores que eles reportam;
- `DocumentProvider`: onde obter o documento original.

A CVM (`fundamentals/cvm.py`) implementa as três.

## 2. Fonte: portal de dados abertos da CVM

Os formatos foram verificados em 2026-09-25 no portal, nos dicionários de dados (`META`) e nos
arquivos reais `cad_cia_aberta.csv`, `dfp_cia_aberta_2025.zip` e `itr_cia_aberta_2025.zip`.

- **Licença:** ODbL (Open Database License), indicada em cada página de conjunto de dados.
  - Exige atribuição.
  - Uma base derivada redistribuída tem de continuar sob ODbL; o uso da LMF é interno e acadêmico.
  - Registrada em `data/licensing.py` (`cvm`).
- **Formato:** CSV separado por `;`, codificação Latin-1.
- **Cadastro** (`CAD/DADOS/cad_cia_aberta.csv`):
  - é uma **fotografia atual**, com uma linha por registro (CD_CVM);
  - um CNPJ pode ter mais de um código, por exemplo um registro cancelado e outro posterior;
  - linhas do mesmo código que diferem só no tipo de mercado (bolsa e balcão) são unificadas.
- **DFP / ITR** (`DOC/{DFP,ITR}/DADOS/<form>_cia_aberta_<ano>.zip`):
  - o **índice** `<form>_cia_aberta_<ano>.csv` lista **todas as versões** de cada documento, com
    `DT_RECEB` (data de recebimento, sem horário) e `ID_DOC`;
  - as demonstrações (BPA, BPP, DRE, DFC_MD, DFC_MI; consolidadas e individuais) **não têm data de
    recebimento**. A data de publicação de um valor vem do índice, pela chave (CNPJ, DT_REFER, VERSAO);
  - **as demonstrações trazem só a última versão de cada documento**: os valores de versões anteriores
    deixam de ser publicados. No DFP 2025 real, 87 das 753 versões listadas estão nessa situação;
  - no ITR, a DRE tem o trimestre (3 meses) e o acumulado do ano, distinguidos por `DT_INI_EXERC`. A
    DFC é acumulada. O balanço é uma posição em `DT_FIM_EXERC`;
  - `ORDEM_EXERC = PENÚLTIMO` marca os números comparativos do período anterior, republicados (e
    possivelmente reapresentados) no documento novo;
  - `ESCALA_MOEDA` vale MIL ou UNIDADE e é aplicada na ingestão; `MOEDA` é REAL (BRL).

## 3. Modelo de dados

Migração `e4b8c1d2a9f3`; detalhes em DATA_MODEL.md.

| Tabela | Conteúdo |
|---|---|
| `companies` | Entidade legal (emissor), identificada por CNPJ (só dígitos) |
| `company_registrations` | Registro no regulador (código CVM): data de registro, situação e início, cancelamento e motivo, categoria, situação do emissor, setor, mercado, controle |
| `securities.company_id` | Ligação do Instrument Master (Fase A) ao emissor. É **explícita e com fonte** (`company_link_source`), nunca inferida |
| `fundamental_ingestions` | Cada arquivo ingerido: SHA-256, cópia guardada, URL, relatório do parse |
| `filings` | Cada **versão** de um DFP/ITR: `reference_date` (DT_REFER), `filing_date` (DT_RECEB), `availability_date`, `values_published`, link do documento. Só recebe inclusões |
| `fundamental_facts` | Um valor reportado: demonstração, escopo (con/ind), conta, `period_start`, `period_end`, `comparative`, valor em BRL, `report_date`, `filing_date`, `availability_date` |

## 4. Consulta point-in-time

O módulo `fundamentals/pit.py` é o único caminho de consulta para backtests.

- **`as_of` é obrigatório** e tem de ser uma data. Não há valor padrão; `None`, datetime ou texto
  geram erro.
- **Regra de disponibilidade:**
  - `DT_RECEB` não tem horário, então o documento pode ter chegado depois do fechamento;
  - por isso o valor só é utilizável **a partir do pregão da B3 seguinte** ao recebimento;
  - vale sempre `filing_date < availability_date <= as_of`.
- **O filtro está no SQL** (`availability_date <= as_of`): nenhum dado posterior é lido do banco.
- **Valor vigente:** para cada (demonstração, escopo, conta, período), vale o do documento disponível
  mais recente. Uma reapresentação, ou o comparativo de um documento posterior, substitui o valor
  apenas a partir da sua própria data de disponibilidade.
- **Versões sem valores publicados:** nunca recebem os números da versão seguinte. Nas datas em que
  só elas eram públicas, o resultado é `unavailable`.
- **Resultado indisponível:** `status = "unavailable"` (DATA NOT AVAILABLE), nunca uma estimativa. O
  motivo não revela nada posterior ao `as_of`.
- **Funções:**
  - `facts_as_of` retorna todos os valores conhecidos em uma data;
  - `fact_as_of` retorna uma conta num período;
  - `latest_as_of` retorna o período mais recente conhecido (12 meses, 3 meses, ou posição de balanço).

## 5. Testes

**Causalidade (10F).** `tests/integration/test_fundamentals_pit.py` faz a ingestão completa de um
DFP sintético no layout exato da CVM: receita líquida de FY2025, recebida em 2026-03-15.

| `as_of` | Resultado |
|---|---|
| 2026-01-30 | `unavailable` |
| 2026-03-15 (dia do recebimento) | `unavailable` |
| 2026-03-16 (pregão seguinte) | disponível |
| 2026-03-20 | disponível, com o valor |

O mesmo arquivo cobre também:
- reapresentação de um documento;
- versão sem valores publicados;
- comparativo reapresentado de um ano anterior;
- trimestre vs. acumulado do ano;
- balanço sem `period_start`;
- ingestão idempotente, com linhagem;
- conflito de data de recebimento (nunca aplicado);
- cadastro de companhias;
- ligação de um security ao emissor.

**Parser** (`tests/unit/test_cvm_parser.py`):
- escala aplicada;
- linha sem índice rejeitada;
- escala desconhecida rejeitada;
- duplicata conflitante rejeitada; duplicata idêntica descartada;
- regra do pregão seguinte, com feriados da B3.

**Dados reais** (banco de desenvolvimento, 2026-09-25):
- cadastro com 2.678 linhas → 2.531 companhias e 2.567 registros;
- DFP 2025: 753 versões e 586.629 valores, em 52 s;
- ITR 2025: 2.262 versões e 1.948.581 valores, em 159 s;
- nenhuma linha rejeitada e nenhum conflito.

Conferência no Banco do Brasil, DFP 2025, recebido em 2026-02-11:

| `as_of` | Receita FY2025 |
|---|---|
| 2026-02-11 | indisponível |
| 2026-02-12 | R$ 319.462.104 mil, igual ao arquivo |

O último trimestre conhecido em 2025-10-01 é o 2º (o ITR do 3º foi recebido em 2025-11-12). Em
2026-01-15 já é o 3º.

## 6. API

- `GET /companies?q=`
- `GET /companies/{cnpj}`
- `POST /companies/{cnpj}/securities`
- `GET /companies/{cnpj}/filings`
- `GET /fundamentals/{cnpj}/facts?as_of=` e `GET /fundamentals/{cnpj}/fact?as_of=`: `as_of` é
  obrigatório; sem ele, a resposta é 422.
- `POST /fundamentals/cvm/import` (upload do arquivo da CVM)
- `POST /fundamentals/cvm/fetch` (download do portal)
- `GET /fundamentals/sources`

## 7. Limitações (documentadas)

- **Valores de versões anteriores:** os arquivos da CVM só trazem a última versão. Valores originais
  de documentos reapresentados antes da primeira ingestão da LMF são DATA NOT AVAILABLE. Daqui em
  diante, ingestões periódicas preservam cada versão.
- **Cadastro:** é uma fotografia atual. Só os campos datados (registro, situação, categoria,
  cancelamento) são histórico; setor e tipo de mercado descrevem apenas a data da ingestão.
- **Dados abertos:** cobrem os últimos anos (DFP desde 2010) e a política de atualização semanal da
  CVM.
- **Ligação security → emissor:** manual e com fonte. Não há correspondência ISIN ↔ CNPJ nos arquivos
  usados.
- **Contas:** os códigos são os da CVM (`3.01` etc.) e variam por tipo de empresa. Por exemplo, em
  bancos a conta 3.01 é "Receitas de Intermediação Financeira". A normalização entre empresas e com a
  SEC é o bloco 10C.
- **Integração com backtests:** a extração point-in-time já está nos experimentos (estudo
  `fundamentals`, seção 10). Estratégias e estudos de fatores ainda não leem as métricas normalizadas.

## 8. SEC EDGAR (bloco 10B)

`fundamentals/sec.py`. As APIs oficiais e as respostas reais da Apple (CIK 0000320193) foram
verificadas em 2026-09-25.

- **APIs:**
  - `data.sec.gov/submissions/CIK##########.json`: dados da empresa (nome, EIN, tickers, bolsas,
    SIC, categoria) e a lista de filings, com `acceptanceDateTime`. Filings antigos ficam em páginas
    extras, no mesmo formato;
  - `data.sec.gov/api/xbrl/companyfacts/CIK##########.json`: todos os fatos XBRL de taxonomias
    padrão (us-gaap, ifrs-full, dei, srt). Há **um registro por (fato, accession)**: comparativos e
    reapresentações guardam cada um a sua data de filing.
- **Acesso justo:**
  - `LMF_SEC_USER_AGENT` é obrigatório, no formato "Organização contato@instituição"; sem ele,
    nenhuma requisição é enviada;
  - no máximo `LMF_SEC_MAX_REQUESTS_PER_SECOND` requisições por segundo (padrão 8; o limite da SEC é
    10), com um limitador compartilhado pelo processo;
  - respostas 403/429 geram erro e não são repetidas.
- **Cadastro:**
  - a empresa é identificada pelo EIN quando a SEC o informa; senão, pelo CIK;
  - o registro `SEC:<CIK>` guarda categoria, SIC e bolsas;
  - a ligação ao Instrument Master continua explícita (`securities.company_id`, com fonte).
- **Fatos:** a tag XBRL fica em `account_code` (o original), a taxonomia em `statement` e a unidade em
  `currency` (USD, shares, USD/shares). Um fato repetido com o mesmo valor no mesmo filing é
  descartado uma vez; com valores diferentes, os dois são rejeitados.
- **Disponibilidade:** `acceptanceDateTime` está em UTC. Isso foi conferido nas páginas de índice do
  EDGAR, que mostram o mesmo instante em horário de Nova York, tanto no horário de verão quanto no
  padrão.
  - Aceito até 15:30 ET num pregão da NYSE: utilizável no mesmo pregão. A margem de 30 minutos antes
    do fechamento cobre a disseminação, que vem depois do aceite.
  - Depois disso, em dia sem pregão, ou sem timestamp: utilizável no pregão seguinte ao da data do
    filing.
  - Cada filing registra a regra aplicada em `availability_basis`.
- **Licença:** obra do governo dos EUA (domínio público), sujeita à política de acesso justo.
- **Validação com dados reais** (2026-09-25, `LMF_SEC_USER_AGENT` configurado no `.env`):
  - Apple (CIK 320193): 3 requisições, 72 filings e 25.135 fatos, sem rejeições nem conflitos;
  - o 10-K FY2025 foi aceito em 31/10/2025 às 06:01 ET e vale no mesmo pregão;
  - receita do último exercício: US$ 391.035 mi em 30/10/2025 (FY2024) e US$ 416.161 mi em 31/10/2025
    (FY2025), iguais aos valores do sec.gov;
  - todas as métricas normalizadas foram calculadas, com as tags de origem.

## 9. Normalização (bloco 10C)

`fundamentals/normalization.py`, versão das regras **`lmf-norm-1`**.

- **`NormalizedMetric`:** métrica, `status`, valor, unidade, `basis`, período, regulador, fórmula e
  `components`.
  - Cada componente aponta para o fato original: `source_concept` (conta CVM ou tag XBRL),
    demonstração, nome da conta, `source_document` (ID_DOC ou accession), tipo de formulário, datas
    de filing e disponibilidade, período, valor e peso.
  - A normalização é calculada a partir dos fatos point-in-time e **nunca grava nem altera o dado
    original** (testado).
- **Conceitos padronizados:** `revenue`, `ebit`, `ebitda`, `net_income`, `total_assets`,
  `total_equity`, `net_debt`, `operating_cash_flow`, `capex`, e os auxiliares `pretax_income`,
  `income_tax`, `gross_debt`, `cash_and_investments` e `depreciation_amortization`.
- **Derivadas:**
  - `roe` = lucro líquido / patrimônio;
  - `roic` = EBIT × (1 − IR/LAIR) / (patrimônio + dívida líquida);
  - `net_debt_to_ebitda` = dívida líquida / EBITDA.

  O balanço usado é o da mesma data-fim do fluxo. Denominador ≤ 0 ou prejuízo antes do IR dão DATA
  NOT AVAILABLE, nunca um valor truncado.
- **Definições comuns às duas fontes:**
  - lucro e patrimônio **consolidados, com minoritários**;
  - dívida bruta = empréstimos, financiamentos e debêntures (curto e longo prazo), **sem
    arrendamentos**;
  - caixa = caixa e equivalentes + aplicações de curto prazo;
  - capex = aquisições de imobilizado e intangível, como saída positiva.
- **CVM: o nome da conta é conferido junto com o código.**
  - Numa companhia industrial, 3.05 é EBIT; num banco, 3.05 é o resultado **antes dos tributos** e o
    patrimônio fica em 2.07. Sem essa checagem, o EBIT de um banco sairia errado sem aviso.
  - Por isso receita, EBIT, dívida líquida e ROIC de um banco são DATA NOT AVAILABLE. Lucro,
    patrimônio e ROE saem normalmente.
  - D&A (linhas 6.01.01.xx) e capex (linhas 6.02.xx) são linhas de texto livre na DFC: entram por
    padrão de nome, e cada linha usada aparece nos componentes. Vendas de imobilizado não entram.
- **SEC:** tags US-GAAP em ordem de prioridade (ex.: Revenues, depois
  RevenueFromContractWithCustomerExcludingAssessedTax). Termos opcionais que o filer não reporta
  (ex.: commercial paper) aparecem como "not reported". Filers IFRS (20-F) não estão mapeados nesta
  versão.
- **Períodos:**
  - `fy` = último exercício conhecido;
  - `ttm` = exercício, quando é o período mais recente; senão, exercício anterior + acumulado do ano
    − acumulado do ano anterior, os três conhecidos no `as_of`.

  A duração é classificada em dias (ano = 365 ± 30; trimestre = 91 ± 30), o que cobre exercícios de
  52/53 semanas, como o da Apple.
- **Fora desta versão:** EV/EBITDA e dividend yield precisam de preço e número de ações point-in-time.
- **API:** `GET /fundamentals/{id}/normalized?metric=&as_of=&basis=&id_type=` (CNPJ, EIN ou CIK).

**Testes** (`tests/integration/test_normalization.py`):
- **CVM × SEC na mesma métrica:** em 20/03/2026, a receita FY2025 da companhia CVM (conta 3.01,
  documento 9001) e a do filer SEC (tag Revenues, accession do 10-K) saem como `revenue`, com unidade
  e fonte de cada uma;
- **Disponibilidade por fonte:** em 20/02/2026, a SEC está disponível (aceito às 10:00 ET) e a CVM
  não;
- **TTM:** o 10-Q aceito às 16:30 ET só entra no TTM no pregão seguinte;
- **Todos os conceitos e derivadas:** arrendamentos e venda de imobilizado ficam fora;
- **Layout de banco:** 3.05 nunca é lido como EBIT;
- **Dado original intocado.**

**Dados reais** (banco de desenvolvimento, `as_of` 30/06/2026):

| Companhia | Resultado |
|---|---|
| Petrobras | todas as métricas: receita R$ 497,5 bi, EBITDA R$ 230,0 bi, dívida líquida R$ 94,9 bi, ROE 26,5%, ROIC 20,9%, dívida líquida/EBITDA 0,41 |
| Banco do Brasil | receita, EBIT e dívida líquida DATA NOT AVAILABLE; lucro, patrimônio e ROE calculados |

## 10. Snapshots (bloco 10E)

- **O que o snapshot grava:** o serviço de dados ganhou `company_of` (o emissor de cada listing) e
  `company_facts` (todo o histórico de fatos da companhia, como estava gravado no momento). Os dois
  são registrados no snapshot:
  - `company:<listing>`;
  - `facts:<company_id>`, com datas em texto ISO e tipos estáveis, para que o hash sobreviva ao
    Parquet.
- **Seleção point-in-time:** acontece depois, sobre esse quadro (`pit.select_as_of`, mesma regra do
  SQL). Na reprodução, **todo filing ingerido depois do snapshot é ignorado**, inclusive
  reapresentações com data de filing anterior ao `as_of`.
- **Estudo `fundamentals`:** extrai métricas normalizadas dos ativos da configuração em datas
  passadas (`metrics`, `as_of_dates`, `basis`). Cada linha traz valor e proveniência. Datas futuras
  são recusadas; listing sem emissor ligado é DATA NOT AVAILABLE.
- **Teste** (`tests/integration/test_fundamentals_snapshot.py`):
  1. O experimento extrai ROIC, dívida líquida/EBITDA, receita e lucro de uma ação B3 (emissor CVM) e
     de uma americana (emissor SEC) em três datas.
  2. **Depois** do snapshot, entra uma reapresentação CVM recebida em 18/09/2026, anterior ao
     `as_of` de 21/09/2026. Um fato SEC é alterado.
  3. A reprodução pelo snapshot é **idêntica** (valores e fontes) e ignora a reapresentação.
  4. A reexecução com dados vivos usa a reapresentação e acusa os itens alterados.

## 11. Integração com o backtest (Fase C)

- **Composição do capital (CVM):**
  - o arquivo `<form>_cia_aberta_composicao_capital_<ano>.csv`, dentro dos ZIPs DFP/ITR, traz a
    quantidade de ações de cada versão de documento: ON, PN e total integralizadas, e em tesouraria;
  - dicionário conferido no `META` e dados reais conferidos no ITR 2025;
  - é gravado como demonstração `CAPITAL` (unidade `shares`, posição na DT_REFER), com os nomes originais
    das colunas;
  - uma versão já gravada passa a receber só as demonstrações que ainda não tinha. Nada gravado é
    reescrito;
  - na base de desenvolvimento, a reingestão dos arquivos de 2025 acrescentou 3.996 fatos (DFP) e
    12.486 (ITR), sem conflitos.
- **Regras `lmf-norm-2`:**
  - `shares_outstanding`: CVM, total integralizado − tesouraria; SEC, `dei:EntityCommonStockSharesOutstanding`;
  - `preferred_shares_outstanding` (CVM);
  - `minority_interest`: CVM, "Participação dos Acionistas Não Controladores"; SEC, `MinorityInterest`;
  - as regras de `lmf-norm-1` não mudaram.
- **Múltiplos:** `fundamentals/valuation.py`; regras em BACKTEST_METHODOLOGY.md, seção 4g.
- **API:** `GET /valuation/{listing}?metric=&as_of=&basis=`.
- **Dados reais** (base de desenvolvimento, `as_of` 30/06/2026; as ligações entre listing e emitente
  foram feitas numa transação desfeita ao final):

  | Ativo | Resultado |
  |---|---|
  | PETR3 (preço COTAHIST) | ROIC 20,9%. Market cap, EV, EV/EBITDA e DY são DATA NOT AVAILABLE: a fonte não informa splits nem proventos. A companhia ainda tem 5,4 bi de PN, e também seria recusada pela regra de classe única |
  | WEGE3 (preço Yahoo, com eventos; só ON) | market cap R$ 196,8 bi, EV R$ 195,3 bi (caixa líquido), EV/EBITDA 21,7, ROIC 41,9% |

  O dividend yield da WEGE3 (4,6%) segue os eventos do Yahoo, com destaque para R$ 1,24 com data-ex
  22/12/2025. Esses eventos **não foram conferidos** com a fonte oficial, e o Yahoo está marcado como não
  licenciado para uso institucional.
