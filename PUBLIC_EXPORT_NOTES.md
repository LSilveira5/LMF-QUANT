# Notas da versão pública

Este repositório é uma exportação de um projeto de pesquisa acadêmica desenvolvido em repositório próprio. O código da
aplicação é o mesmo; algumas partes ficaram de fora ou foram ajustadas para publicação. Esta página diz o quê, para
que nada falte em silêncio.

## O que é diferente da versão de desenvolvimento

- **Sem credenciais nem contatos no código.** O banco não tem senha padrão (defina `POSTGRES_PASSWORD` e
  `LMF_DATABASE_URL` no `.env`, a partir de `.env.example`). Os providers que pedem um User-Agent com contato
  declarado (portais da China, Coinbase pública, TWSE OpenAPI, índice IPE da CVM; a SEC já era assim) não têm valor
  padrão: sem `LMF_*_USER_AGENT` configurado eles recusam rodar com um erro de configuração. As tarefas agendadas do
  worker que usam esses providers (arquivo diário da TWSE, índice IPE semanal) falham com essa mensagem até o
  User-Agent ser configurado (ou `LMF_SCHEDULE_ENABLED=false`).
- **Registro de licenças mínimo** (`backend/src/lmf_quant/data/licensing.py`): só a situação de cada fonte, que o
  código lê (nível EXPLORATORY dos resultados, bloqueio de fontes, feed `sip` do Alpaca, datasets da CVM). Os textos
  de termos de uso e as decisões ficaram fora. Na API (`GET /providers`, proveniência de experimentos, relatórios) a
  licença de cada fonte aparece só com a situação; data de revisão e resumo dos termos aparecem como "-" (exceto para
  arquivos importados pelo usuário, `csv`).
- **docker compose** com nome de projeto próprio (`lmf-quant-public`), portas do host configuráveis
  (`LMF_API_PORT`, `LMF_FRONTEND_PORT`, `POSTGRES_PORT`) e rede do banco de testes configurável (`LMF_TEST_NETWORK`).
- Alguns comentários, docstrings e textos de interface foram neutralizados (sem nomes de pessoas, contatos ou
  decisões internas); nenhum cálculo mudou.

## Dados

A origem e a licença de cada arquivo de dados estão em `DATA_SOURCES.md`. Os dados de demonstração
(`examples/demo/`) são sintéticos.

## Testes que não rodam aqui

Nada foi apagado em silêncio: `backend/tests/public_skips.py` pula, com o motivo, os testes que dependem do que ficou
de fora. No relatório do pytest eles aparecem como SKIPPED com a razão.

| O quê | Quantos | Motivo |
|---|---|---|
| módulos `tests/unit/test_cn_providers.py`, `test_cn_audit_regressions.py`, `test_cn_suspension_adjustment.py`, `tests/integration/test_cn_registration.py` | 4 módulos (72 funções de teste, algumas parametrizadas) | fixture `cn` não incluída: licença das fontes (Tencent, Sina, SSE) sem redistribuição |
| testes que leem a fixture `coinbase` | 4 (2 listados em `SKIP_TESTS` e 2 que falhariam ao abrir a fixture, pulados pela rede de segurança) | os termos da Coinbase proíbem compartilhar os dados |
| testes que leem a fixture `boj` | 3 | fixture não incluída (decisão do autor) |
| testes que afirmam sobre textos do registro completo de licenças | 18 | registro de licenças mínimo nesta versão; `tests/unit/test_licensing_public.py` cobre o que o código lê |

Arquivo de teste não incluído:

- `backend/tests/unit/test_rt3_data_regressions.py` (10 funções de teste): contém valores copiados de uma resposta
  real de uma fonte de cotações cujos termos não permitem redistribuição.

Para os testes offline que resolvem os providers Alpaca e EIA pelo registro (que recusa um provider sem credenciais), `tests/public_skips.py` define credenciais de teste fictícias no processo do pytest (`LMF_ALPACA_API_KEY_ID`, `LMF_ALPACA_API_SECRET_KEY`, `LMF_EIA_API_KEY`, só se não houver valor no ambiente); nenhum desses testes acessa a rede.

Os testes marcados `network` (chamam fontes reais pela internet) continuam como estão e ficam fora da execução padrão.
Alguns testes leem dados locais que não fazem parte do repositório (cache de arquivos da B3, exportação de um banco
de produção) e se pulam sozinhos quando esses dados não existem.

## Documentação

Os documentos de `docs/` são os da versão de desenvolvimento, com referências a documentos internos removidas.
Ficaram de fora relatórios internos de auditoria, de avaliação de fontes e de implantação, e o documento de
provedores de dados (`DATA_PROVIDERS.md`), que é organizado em torno dos termos de uso e das decisões de licença.
Quatro comentários ainda citam esses documentos pelo nome, em três arquivos cujo conteúdo é travado por hash nos
testes de identidade e por isso não foi alterado: `backend/src/lmf_quant/backtest/execution_rules.py` (dois),
`backend/src/lmf_quant/data/attribute_pit.py` e `backend/src/lmf_quant/database/ownership.py`.
