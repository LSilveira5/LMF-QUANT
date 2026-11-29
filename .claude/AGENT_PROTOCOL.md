# Agent Protocol — asset-lmf

Como os subagentes em `.claude/agents/` colaboram e passam contexto entre si,
sem forçar o próximo agente a reconstruir tudo do zero.

## Workflow obrigatório

```
INSPECT → PLAN → IMPLEMENT → TEST → REVIEW → REPORT
```

- **INSPECT**: ler o código/schema/dados relevantes antes de propor qualquer mudança.
  Nunca presumir comportamento não verificado.
- **PLAN**: objetivo, escopo, módulos afetados, dependências, riscos, critérios de
  aceitação, estratégia de teste — antes de editar.
- **IMPLEMENT**: menor diff que resolve a causa raiz (não o sintoma), respeitando
  implementações existentes.
- **TEST**: executar os testes relevantes (`uv run pytest ...`); criar teste novo
  quando a mudança for relevante; nunca apagar teste existente para passar.
- **REVIEW**: verificar regressão, invariantes de domínio, efeitos colaterais em
  módulos vizinhos.
- **REPORT**: usar o formato de handoff abaixo.

Princípios compartilhados (ver `CLAUDE.md` na raiz do projeto) aplicam-se a
todos os agentes e não são repetidos em cada arquivo de agente.

## Formato de handoff

Todo agente especialista deve devolver o resultado da sua tarefa (para o
Architect ou para o usuário) nesta estrutura:

```markdown
## Task
<o que foi pedido>

## Context
<estado relevante que o próximo agente precisa saber sem reler tudo>

## Findings
<o que foi descoberto na inspeção — inclusive "nada encontrado">

## Changes
<o que foi de fato alterado, em alto nível>

## Files Modified
<lista de arquivos tocados>

## Tests
<quais testes rodaram, resultado — comandos exatos usados>

## Risks
<o que pode quebrar, dúvidas de correção que não foram resolvidas>

## Open Questions
<decisões que precisam do usuário ou do Architect>

## Recommended Next Agent
<qual especialista deveria continuar, se algum, e por quê>
```

- "Findings" vazio é diferente de "não inspecionado" — sempre deixar explícito.
- Se nenhuma mudança foi feita (ex.: auditor, ou investigação sem fix), "Changes"
  e "Files Modified" ficam `(nenhuma)` explicitamente, não omitidos.

## Quando o Architect delega

O Architect (`architect.md`) não delega tudo de imediato: primeiro inspeciona o
pedido e só então decide se um especialista é necessário. Delega quando a tarefa
cai claramente no domínio de um especialista (ver tabela em `architect.md`) e
quando múltiplos domínios estão envolvidos, decompõe em sub-tarefas sequenciais
ou paralelas e consolida os handoffs recebidos.

## Conflitos entre agentes

Se dois agentes tocam o mesmo arquivo/módulo em paralelo, ou um especialista
descobre que a tarefa exige mudança de schema/contrato fora do seu domínio, ele
PARA, registra em "Open Questions" / "Recommended Next Agent" e devolve ao
Architect em vez de seguir adiante sem coordenação.
