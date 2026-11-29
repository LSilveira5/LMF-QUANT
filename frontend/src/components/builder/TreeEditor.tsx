import { createContext, useContext, useState, type ReactNode } from "react";
import type { RuleIssue } from "../../api/builder";
import type { IndicatorInfo, IndicatorParamProp } from "../../api/types";
import {
  COMPARE_OPS, EXIT_FIELDS, PRICE_FIELDS, REBALANCES, SIZING_KINDS, UNITS, changeIndicator, changeOperandKind, defaultCondition, isInside,
  isRef, missingExitKinds, paramChoices, paramPath, pathId, refTo, setScaled,
  type Action, type Condition, type EditorState, type IndicatorOp, type NotCond, type Num, type Operand, type ParamDecl, type PersistCond,
  type PriceOp, type Ref, type SizingKind, type TreeModel,
} from "../../lib/ruleTree";
import {
  ADDITIVE_FRACTION_NOTE, EXITS_PRIORITY_TEXT, EXITS_TIMING_TEXT, EXITS_WARMUP_TEXT, EXIT_PT, FRACTION_EXIT_KINDS, FIELD_PT, OP_PT, REBALANCE_PT, SIZING_PT, UNIT_PT, exitText, noExitText, numText, paramLabel,
  sizingText, withNames,
} from "../../lib/ruleText";
import { IssueText } from "./RuleIssues";

/** What every node of the editor reads: the tree (free parameters), the indicator catalog, the issues by path, the dispatcher. */
interface Ctx {
  tree: TreeModel;
  catalog: IndicatorInfo[];
  issues: Map<string, Array<RuleIssue & { local?: boolean }>>;
  dispatch: (a: Action) => void;
  readOnly?: boolean;
}
const EditorCtx = createContext<Ctx | null>(null);
const useEditor = (): Ctx => {
  const c = useContext(EditorCtx);
  if (!c) throw new Error("TreeEditor context missing");
  return c;
};

const muted = { color: "var(--text-muted)" } as const;
const small = { padding: "2px 8px", fontWeight: 500 } as const;
const describedBy = (path: string, has: boolean) => (has ? `${pathId(path)}-issues` : undefined);
const UNBOUND = "__unbound__";
const paramOptionLabel = (p: ParamDecl) => (p.name ? `$${p.name}` : "(parâmetro sem nome)");
const refLabel = (t: TreeModel, r: Ref) => withNames(t, () => numText(r));

/** The issues shown AT `path` (assigned there by `assignIssues`), in pt-BR. */
function FieldIssues({ path }: { path: string }) {
  const list = useEditor().issues.get(path);
  if (!list?.length) return null;
  return (
    <ul id={`${pathId(path)}-issues`} role="alert" className="text-xs space-y-0.5 mt-1" style={{ color: "var(--bad)" }}>
      {list.map((i, k) => <li key={k}><IssueText issue={i} /></li>)}
    </ul>
  );
}

/** The anchor of a path: the error summary moves focus here; every path of `collectPaths` has one (tested). */
function Anchor({ path, children, className, style, label }: { path: string; children: ReactNode; className?: string; style?: React.CSSProperties; label?: string }) {
  return (
    <div id={pathId(path)} data-path={path} tabIndex={-1} className={className} style={style} aria-label={label}>
      {children}
      <FieldIssues path={path} />
    </div>
  );
}

// ---- numeric slot: a number or a free parameter ------------------------------------------------------------------------------------

function NumField({ path, label, value, onChange, slot, nullable, step, hint, width }: {
  path: string; label: string; value: Num; onChange: (v: Num) => void; slot: "int" | "number";
  /** empty field = null (meaning given by the label, e.g. "vazio = sem limite"). */
  nullable?: string; step?: number | "any"; hint?: string; width?: number;
}) {
  const { tree, issues, readOnly } = useEditor();
  const choices = paramChoices(tree, slot);
  const has = !!issues.get(path)?.length;
  // a reference is selected by the parameter's id; an unbound one ("$x" no declaration had) keeps its own option
  const refValue = isRef(value) ? (value.ref !== null && choices.some((c) => c.id === value.ref) ? value.ref : UNBOUND) : null;
  return (
    <Anchor path={path} className="min-w-0">
      <label className="block">
        <span className="label">{label}</span>
        <span className="flex gap-1 mt-0.5">
          {isRef(value) ? (
            <select className="field" aria-label={`${label}: parâmetro livre`} aria-invalid={has || undefined} aria-describedby={describedBy(path, has)}
              disabled={readOnly} value={refValue ?? UNBOUND} style={width ? { width } : undefined}
              onChange={(e) => { const p = choices.find((c) => c.id === e.target.value); if (p) onChange(refTo(p)); }}>
              {refValue === UNBOUND && <option value={UNBOUND}>{refLabel(tree, value)} (não declarado)</option>}
              {choices.map((c) => <option key={c.id} value={c.id}>{paramOptionLabel(c)}</option>)}
            </select>
          ) : (
            <input className="field" type="number" step={step ?? (slot === "int" ? 1 : "any")} aria-invalid={has || undefined}
              aria-describedby={describedBy(path, has)} disabled={readOnly} placeholder={nullable ?? ""}
              style={width ? { width } : undefined}
              value={typeof value === "number" ? value : ""}
              onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
          )}
          {(choices.length > 0 || isRef(value)) && (
            <select className="field" style={{ width: 118, flex: "none" }} aria-label={`${label}: origem do valor`} disabled={readOnly}
              value={isRef(value) ? "param" : "fixed"}
              onChange={(e) => onChange(e.target.value === "param" ? (choices[0] ? refTo(choices[0]) : value) : (typeof value === "number" ? value : null))}>
              <option value="fixed">valor</option>
              <option value="param" disabled={!choices.length}>parâmetro</option>
            </select>
          )}
        </span>
      </label>
      {hint && <span className="block text-xs mt-0.5" style={muted}>{hint}</span>}
    </Anchor>
  );
}

// ---- operands ----------------------------------------------------------------------------------------------------------------------

const KIND_PT: Record<string, string> = { indicator: "Indicador", price: "Preço", constant: "Constante" };

function slotOfProp(p: IndicatorParamProp): "int" | "number" {
  if (p.type === "integer") return "int";
  if (p.anyOf?.some((x) => x.type === "integer") && !p.anyOf?.some((x) => x.type === "number")) return "int";
  return "number";
}

/** One parameter of an indicator, rendered from the catalog's JSON Schema (no indicator is hard-coded). */
function IndicatorParam({ op, path, name, prop, onChange }: { op: IndicatorOp; path: string; name: string; prop: IndicatorParamProp; onChange: (v: Num) => void }) {
  const { tree, issues, readOnly } = useEditor();
  const value = op.params[name] ?? null;
  const label = paramLabel(name);
  const p = `${path}.params.${name}`;
  if (prop.enum) {
    const ints = prop.enum.every((x) => typeof x === "number");
    const refs = ints ? paramChoices(tree, "int") : [];
    const has = !!issues.get(p)?.length;
    return (
      <Anchor path={p}>
        <label className="block"><span className="label">{label}</span>
          <select className="field mt-0.5" disabled={readOnly} aria-invalid={has || undefined} aria-describedby={describedBy(p, has)}
            value={value === null ? "" : isRef(value) ? (value.ref !== null && refs.some((r) => r.id === value.ref) ? `ref:${value.ref}` : UNBOUND) : String(value)}
            title={prop.description}
            onChange={(e) => {
              const v = e.target.value;
              if (v === UNBOUND) return;
              const p = v.startsWith("ref:") ? refs.find((r) => r.id === v.slice(4)) : undefined;
              onChange(v === "" ? null : p ? refTo(p) : ints ? Number(v) : v);
            }}>
            {value === null && <option value="">—</option>}
            {prop.enum.map((x) => <option key={String(x)} value={String(x)}>{String(x)}</option>)}
            {refs.map((r) => <option key={r.id} value={`ref:${r.id}`}>{paramOptionLabel(r)}</option>)}
            {isRef(value) && !(value.ref !== null && refs.some((r) => r.id === value.ref)) && <option value={UNBOUND}>{refLabel(tree, value)} (não declarado)</option>}
          </select>
        </label>
      </Anchor>
    );
  }
  const nullable = prop.anyOf?.some((x) => x.type === "null") ? "vazio = nulo" : undefined;
  return <NumField path={p} label={label} value={value} slot={slotOfProp(prop)} nullable={nullable} onChange={onChange} />;
}

function IndicatorFields({ op, path, onChange }: { op: IndicatorOp; path: string; onChange: (o: IndicatorOp) => void }) {
  const { catalog, readOnly, issues } = useEditor();
  const info = catalog.find((c) => c.code === op.code);
  const props = info?.param_schema.properties ?? {};
  const outputs = info?.outputs ?? [];
  const codeHas = !!issues.get(`${path}.code`)?.length;
  return (
    <div className="space-y-2">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        <Anchor path={`${path}.code`}>
          <label className="block"><span className="label">Indicador</span>
            <select className="field mt-0.5" disabled={readOnly} value={op.code} aria-invalid={codeHas || undefined}
              aria-describedby={describedBy(`${path}.code`, codeHas)}
              onChange={(e) => {
                const next = catalog.find((c) => c.code === e.target.value);
                if (next) onChange(changeIndicator(op, next));
              }}>
              {!info && <option value={op.code}>{op.code} (fora do catálogo)</option>}
              {catalog.map((c) => <option key={c.code} value={c.code}>{c.code} — {c.name}</option>)}
            </select>
          </label>
        </Anchor>
        <Anchor path={`${path}.output`}>
          {outputs.length > 1 || !outputs.some((o) => o.name === op.output) ? (
            <label className="block"><span className="label">Saída</span>
              <select className="field mt-0.5" disabled={readOnly} value={op.output} onChange={(e) => onChange({ ...op, output: e.target.value })}>
                {!outputs.some((o) => o.name === op.output) && <option value={op.output}>{op.output || "—"}</option>}
                {outputs.map((o) => <option key={o.name} value={o.name}>{o.name} ({UNIT_PT[o.invariance] ?? o.invariance})</option>)}
              </select>
            </label>
          ) : <span className="text-xs" style={muted}>Saída única: {op.output} ({UNIT_PT[outputs[0]?.invariance] ?? ""})</span>}
        </Anchor>
      </div>
      {info && <p className="text-xs" lang="en" style={muted}>{info.description}</p>}
      <Anchor path={`${path}.params`}>
        {Object.keys(props).length > 0 && (
          <div className="grid grid-cols-2 gap-2">
            {Object.entries(props).map(([k, p]) => (
              <IndicatorParam key={k} op={op} path={path} name={k} prop={p} onChange={(v) => onChange({ ...op, params: { ...op.params, [k]: v } })} />
            ))}
          </div>
        )}
        {/* parameters the tree has and the catalog does not know (shown, so an error at them has a place) */}
        {Object.keys(op.params).filter((k) => !(k in props)).map((k) => (
          <NumField key={k} path={`${path}.params.${k}`} label={`${k} (desconhecido)`} value={op.params[k]} slot="number"
            onChange={(v) => onChange({ ...op, params: { ...op.params, [k]: v } })} />
        ))}
      </Anchor>
      <NumField path={`${path}.lag`} label="Barras atrás" value={op.lag} slot="int" width={90} onChange={(v) => onChange({ ...op, lag: v })}
        hint="0 = barra atual; 1 = barra anterior da própria listagem." />
    </div>
  );
}

function PriceFields({ op, path, onChange }: { op: PriceOp; path: string; onChange: (o: PriceOp) => void }) {
  const { readOnly } = useEditor();
  return (
    <div className="grid grid-cols-2 gap-2">
      <Anchor path={`${path}.field`}>
        <label className="block"><span className="label">Campo</span>
          <select className="field mt-0.5" disabled={readOnly} value={op.field} onChange={(e) => onChange({ ...op, field: e.target.value as PriceOp["field"] })}>
            {PRICE_FIELDS.map((f) => <option key={f} value={f}>{FIELD_PT[f]}</option>)}
          </select>
        </label>
      </Anchor>
      <NumField path={`${path}.lag`} label="Barras atrás" value={op.lag} slot="int" onChange={(v) => onChange({ ...op, lag: v })} />
    </div>
  );
}

/** An operand: indicator (from the catalog), price field, constant (with its unit) or free parameter (a constant whose value is
 * "$name"), optionally × factor. */
function OperandEditor({ op, path, label, indicatorOnly }: { op: Operand; path: string; label: string; indicatorOnly?: boolean }) {
  const { dispatch, catalog, readOnly } = useEditor();
  const set = (o: Operand) => dispatch({ type: "setOperand", id: op.id, operand: o });
  const base = op.kind === "scaled" ? op.operand : op;
  const scaled = op.kind === "scaled";
  const kind = base.kind;
  const innerPath = scaled ? `${path}.operand` : path;
  const changeKind = (k: string) => { if (k !== kind) set(changeOperandKind(op, k as Operand["kind"], catalog)); };
  const setInner = (o: IndicatorOp | PriceOp) => (scaled ? set({ ...op, operand: o }) : set({ ...o, id: op.id }));
  return (
    <Anchor path={path} className="rounded-lg p-2 space-y-2 min-w-0" style={{ border: "1px solid var(--border)", background: "var(--surface-1)" }}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="label">{label}</span>
        {!indicatorOnly && (
          <select className="field" style={{ width: "auto" }} aria-label={`${label}: tipo`} disabled={readOnly} value={kind} onChange={(e) => changeKind(e.target.value)}>
            {(scaled ? ["indicator", "price"] : ["indicator", "price", "constant"]).map((k) => <option key={k} value={k}>{KIND_PT[k]}</option>)}
          </select>
        )}
        {kind !== "constant" && !indicatorOnly && (
          <label className="flex items-center gap-1 text-xs">
            <input type="checkbox" disabled={readOnly} checked={scaled}
              onChange={(e) => set(setScaled(op, e.target.checked))} />
            × fator
          </label>
        )}
      </div>
      {scaled && (
        <NumField path={`${path}.factor`} label="Fator (multiplica o operando)" value={op.factor} slot="number" width={110}
          onChange={(v) => set({ ...op, factor: v })} hint="Ex.: 1,02 × SMA. Entre 0 (exclusive) e 1000." />
      )}
      {scaled ? (
        <Anchor path={innerPath}>
          {base.kind === "indicator" ? <IndicatorFields op={base} path={innerPath} onChange={setInner} />
            : <PriceFields op={base as PriceOp} path={innerPath} onChange={setInner} />}
        </Anchor>
      ) : base.kind === "indicator" ? <IndicatorFields op={base} path={path} onChange={setInner} />
        : base.kind === "price" ? <PriceFields op={base} path={path} onChange={setInner} />
        : base.kind === "constant" ? (
          <div className="grid grid-cols-2 gap-2">
            <NumField path={`${path}.value`} label="Valor" value={base.value} slot="number" onChange={(v) => set({ ...base, value: v })} />
            <Anchor path={`${path}.unit`}>
              <label className="block"><span className="label">Unidade</span>
                <select className="field mt-0.5" disabled={readOnly} value={base.unit} onChange={(e) => set({ ...base, unit: e.target.value as typeof base.unit })}>
                  {UNITS.map((u) => <option key={u} value={u}>{UNIT_PT[u]}</option>)}
                </select>
              </label>
            </Anchor>
          </div>
        ) : null}
    </Anchor>
  );
}

// ---- conditions --------------------------------------------------------------------------------------------------------------------

const GROUP_PT: Record<string, string> = { and: "E — todas verdadeiras", or: "OU — pelo menos uma verdadeira" };

function NodeActions({ c, onRemove, removeLabel = "Remover" }: { c: Condition; onRemove: () => void; removeLabel?: string }) {
  const { dispatch, readOnly } = useEditor();
  if (readOnly) return null;
  return (
    <span className="flex flex-wrap gap-1 ml-auto">
      <button type="button" className="btn text-xs" style={small} title="Coloca esta condição dentro de um grupo E"
        onClick={() => dispatch({ type: "wrapCondition", id: c.id, kind: "and" })}>Agrupar</button>
      <button type="button" className="btn text-xs" style={small} title="Inverte esta condição (NÃO)"
        onClick={() => dispatch({ type: "wrapCondition", id: c.id, kind: "not" })}>NÃO</button>
      <button type="button" className="btn text-xs" style={small} title="Exige esta condição verdadeira por N barras seguidas"
        onClick={() => dispatch({ type: "wrapCondition", id: c.id, kind: "persist" })}>por N barras</button>
      <button type="button" className="btn text-xs" style={small} aria-label={removeLabel} title={removeLabel} onClick={onRemove}>✕</button>
    </span>
  );
}

function ConditionEditor({ c, path, depth, onRemove, move }: {
  c: Condition; path: string; depth: number; onRemove: () => void;
  move?: { up: (() => void) | null; down: (() => void) | null };
}) {
  const { dispatch, readOnly } = useEditor();
  const box = { border: "1px solid var(--border)", borderLeft: `3px solid ${depth % 2 ? "var(--accent)" : "var(--border-strong)"}`, background: "var(--surface-2)" };
  const moveButtons = move && !readOnly && (
    <span className="flex gap-1">
      <button type="button" className="btn text-xs" style={small} aria-label="Mover para cima" disabled={!move.up} onClick={move.up ?? undefined}>↑</button>
      <button type="button" className="btn text-xs" style={small} aria-label="Mover para baixo" disabled={!move.down} onClick={move.down ?? undefined}>↓</button>
    </span>
  );
  if (c.kind === "compare") {
    return (
      <Anchor path={path} className="rounded-lg p-2 space-y-2" style={box} label="Comparação">
        <div className="flex flex-wrap items-center gap-2">
          <span className="label">Comparação</span>
          {moveButtons}
          <NodeActions c={c} onRemove={onRemove} />
        </div>
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] gap-2 items-start">
          <OperandEditor op={c.left} path={`${path}.left`} label="Esquerda" />
          <Anchor path={`${path}.op`} className="xl:pt-8">
            <select className="field" style={{ width: "auto" }} aria-label="Operador da comparação" disabled={readOnly} value={c.op}
              onChange={(e) => dispatch({ type: "setCompareOp", id: c.id, op: e.target.value as typeof c.op })}>
              {COMPARE_OPS.map((o) => <option key={o} value={o}>{OP_PT[o]}</option>)}
            </select>
          </Anchor>
          <OperandEditor op={c.right} path={`${path}.right`} label="Direita" />
        </div>
      </Anchor>
    );
  }
  if (c.kind === "and" || c.kind === "or") {
    const g = c;
    return (
      <Anchor path={path} className="rounded-lg p-2 space-y-2" style={box} label="Grupo de condições">
        <div className="flex flex-wrap items-center gap-2">
          <select className="field" style={{ width: "auto" }} aria-label="Tipo do grupo" disabled={readOnly} value={g.kind}
            onChange={(e) => dispatch({ type: "setGroupKind", id: g.id, kind: e.target.value as "and" | "or" })}>
            <option value="and">{GROUP_PT.and}</option><option value="or">{GROUP_PT.or}</option>
          </select>
          {moveButtons}
          <NodeActions c={c} onRemove={onRemove} removeLabel="Remover o grupo inteiro" />
        </div>
        <Anchor path={`${path}.conditions`} className="space-y-2 pl-2">
          {g.conditions.map((x, i) => (
            <ConditionEditor key={x.id} c={x} path={`${path}.conditions[${i}]`} depth={depth + 1}
              onRemove={() => dispatch({ type: "removeCondition", id: x.id })}
              move={{ up: i > 0 ? () => dispatch({ type: "moveCondition", groupId: g.id, index: i, delta: -1 }) : null,
                down: i < g.conditions.length - 1 ? () => dispatch({ type: "moveCondition", groupId: g.id, index: i, delta: 1 }) : null }} />
          ))}
        </Anchor>
        {!readOnly && (
          <div className="flex flex-wrap gap-1">
            <button type="button" className="btn text-xs" style={small} onClick={() => dispatch({ type: "addCondition", groupId: g.id })}>+ Comparação</button>
            <button type="button" className="btn text-xs" style={small} onClick={() => dispatch({ type: "addCondition", groupId: g.id, node: defaultCondition(g.kind === "and" ? "or" : "and") })}>
              + Grupo {g.kind === "and" ? "OU" : "E"}</button>
          </div>
        )}
      </Anchor>
    );
  }
  const wrapper = c as NotCond | PersistCond;   // compare and groups returned above
  return (
    <Anchor path={path} className="rounded-lg p-2 space-y-2" style={box} label={wrapper.kind === "not" ? "Negação" : "Persistência"}>
      <div className="flex flex-wrap items-center gap-2">
        {wrapper.kind === "not" ? <span className="label">NÃO é verdade que</span> : (
          <>
            <span className="label">Verdadeira por</span>
            <NumField path={`${path}.bars`} label="barras seguidas" value={wrapper.bars} slot="int" width={80}
              onChange={(v) => dispatch({ type: "setPersistBars", id: wrapper.id, bars: v })} />
          </>
        )}
        {moveButtons}
        {!readOnly && (
          <span className="flex gap-1 ml-auto">
            <button type="button" className="btn text-xs" style={small} onClick={() => dispatch({ type: "unwrapCondition", id: wrapper.id })}>
              Tirar {wrapper.kind === "not" ? "o NÃO" : "o “por N barras”"}</button>
            <button type="button" className="btn text-xs" style={small} aria-label="Remover" title="Remover" onClick={onRemove}>✕</button>
          </span>
        )}
      </div>
      <div className="pl-2">
        <ConditionEditor c={wrapper.condition} path={`${path}.condition`} depth={depth + 1} onRemove={() => dispatch({ type: "removeCondition", id: wrapper.condition.id })} />
      </div>
    </Anchor>
  );
}

// ---- free parameters ---------------------------------------------------------------------------------------------------------------

function ParametersEditor() {
  const { tree, dispatch, readOnly } = useEditor();
  return (
    <Anchor path="parameters" className="space-y-2">
      <p className="text-xs" style={muted}>
        Um parâmetro livre ($nome) pode ser usado em qualquer campo numérico (escolha “parâmetro” ao lado do campo). Sensibilidade e
        walk-forward variam os parâmetros livres dentro de [mínimo, máximo].
      </p>
      {tree.parameters.map((p) => {
        const base = paramPath(tree, p);   // unique per row even with an empty or repeated name
        const patch = (x: Partial<typeof p>) => dispatch({ type: "patchParameter", id: p.id, patch: x });
        return (
          <Anchor key={p.id} path={base} className="rounded-lg p-2 grid grid-cols-2 sm:grid-cols-[minmax(0,1.3fr)_90px_repeat(3,minmax(0,1fr))_auto] gap-2 items-end"
            style={{ border: "1px solid var(--border)" }}>
            <label className="block"><span className="label">Nome</span>
              <span className="flex items-center gap-0.5 mt-0.5"><span className="mono" style={muted}>$</span>
                <input className="field" disabled={readOnly} value={p.name} maxLength={32} aria-label="Nome do parâmetro livre"
                  onChange={(e) => patch({ name: e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, "") })} /></span></label>
            <Anchor path={`${base}.type`}>
              <label className="block"><span className="label">Tipo</span>
                <select className="field mt-0.5" disabled={readOnly} value={p.type} onChange={(e) => patch({ type: e.target.value as "int" | "float" })}>
                  <option value="int">inteiro</option><option value="float">real</option>
                </select></label>
            </Anchor>
            {(["default", "min", "max"] as const).map((k) => (
              <Anchor key={k} path={`${base}.${k}`}>
                <label className="block"><span className="label">{k === "default" ? "Padrão" : k === "min" ? "Mínimo" : "Máximo"}</span>
                  <input className="field mt-0.5" type="number" step={p.type === "int" ? 1 : "any"} disabled={readOnly}
                    value={typeof p[k] === "number" ? (p[k] as number) : ""}
                    onChange={(e) => patch({ [k]: e.target.value === "" ? null : Number(e.target.value) })} /></label>
              </Anchor>
            ))}
            {!readOnly && <button type="button" className="btn text-xs" style={small} aria-label={`Remover o parâmetro ${p.name}`}
              title="Remover (os campos que o usam voltam ao valor padrão)" onClick={() => dispatch({ type: "removeParameter", id: p.id })}>✕</button>}
          </Anchor>
        );
      })}
      {!readOnly && <button type="button" className="btn text-xs" style={small} disabled={tree.parameters.length >= 16}
        onClick={() => dispatch({ type: "addParameter" })}>+ Parâmetro livre</button>}
    </Anchor>
  );
}

// ---- position, sizing, rebalance ---------------------------------------------------------------------------------------------------

function SizingEditor() {
  const { tree, dispatch, catalog, readOnly } = useEditor();
  const s = tree.sizing;
  const patch = (p: Record<string, Num>) => dispatch({ type: "patchSizing", patch: p });
  return (
    <Anchor path="sizing" className="space-y-2">
      <label className="block"><span className="label">Tamanho das posições</span>
        <select className="field mt-0.5" disabled={readOnly} value={s.kind} onChange={(e) => dispatch({ type: "setSizingKind", kind: e.target.value as SizingKind, catalog })}>
          {SIZING_KINDS.map((k) => <option key={k} value={k}>{SIZING_PT[k]}</option>)}
        </select></label>
      <div className="grid grid-cols-2 gap-2">
        {s.kind === "fixed_fraction" && <NumField path="sizing.fraction" label="Fração por posição (0–1)" value={s.fraction} slot="number" onChange={(v) => patch({ fraction: v })}
          hint="Ex.: 0,1 = 10% do patrimônio cada; total limitado a 100%." />}
        {s.kind === "volatility_scaled" && <>
          <NumField path="sizing.target" label="Volatilidade-alvo a.a. (0–5)" value={s.target} slot="number" onChange={(v) => patch({ target: v })} hint="Ex.: 0,15 = 15% ao ano." />
          <NumField path="sizing.max_weight" label="Peso máximo por posição (0–1)" value={s.max_weight} slot="number" onChange={(v) => patch({ max_weight: v })} />
        </>}
        <NumField path="sizing.max_positions" label="Máximo de posições" value={s.max_positions} slot="int" nullable="vazio = sem limite"
          onChange={(v) => patch({ max_positions: v })} hint="Vagas preenchidas por quem já está comprado; entradas novas em ordem do símbolo." />
      </div>
      {s.kind === "volatility_scaled" && (
        <div>
          <OperandEditor op={s.volatility} path="sizing.volatility" label="Volatilidade usada" indicatorOnly />
          <p className="text-xs mt-1" style={muted}>Deixe “periods_per_year” vazio: o run anualiza pelo seu calendário (252 bolsa, 365 cripto/misto). Volatilidade desconhecida ou zero = peso zero.</p>
        </div>
      )}
    </Anchor>
  );
}

// ---- automatic exits (the exits block) ---------------------------------------------------------------------------------------------

const EXIT_FIELD_PT: Record<string, { label: string; hint?: string }> = {
  "stop_loss.fraction": { label: "Queda desde o fechamento da entrada (fração, 0–1)", hint: "Ex.: 0,05 = sai quando o fechamento fica 5% abaixo." },
  "atr_stop.period": { label: "Período do ATR (barras)" },
  "atr_stop.multiple": { label: "Múltiplo do ATR (até 50)", hint: "Ex.: 3 = sai 3 ATR abaixo." },
  "trailing_stop.fraction": { label: "Queda desde o maior fechamento (fração, 0–1)", hint: "Ex.: 0,1 = sai 10% abaixo do topo desde a entrada." },
  "take_profit.fraction": { label: "Alta desde o fechamento da entrada (fração, até 10)", hint: "Ex.: 0,2 = sai com 20% de alta." },
  "time_stop.bars": { label: "Barras depois da entrada (1–10000)" },
};

/** The exits block: one row per exit (its fields; numeric slots take free parameters), "add" offers the kinds not present yet. The
 * single-valued fields of v1 are not shown (written by `toJson`); the plain-language line under each row says what they mean. */
function ExitsEditor() {
  const { tree, dispatch, catalog, readOnly } = useEditor();
  const missing = missingExitKinds(tree);
  return (
    <Anchor path="exits" className="space-y-2">
      {tree.exits.length === 0 && <p className="text-xs" style={muted}>Nenhuma. Opcional: stop de perda, stop móvel, alvo de lucro… encerram a posição além da saída por condição.</p>}
      {tree.exits.map((e, i) => {
        const base = `exits[${i}]`;
        const patch = (p: Parameters<typeof patchOf>[0]) => dispatch(patchOf(p, e.id));
        return (
          <Anchor key={e.id} path={base} className="rounded-lg p-2 space-y-2" style={{ border: "1px solid var(--border)", background: "var(--surface-2)" }} label={EXIT_PT[e.kind]}>
            <div className="flex flex-wrap items-center gap-2">
              <span className="label">{EXIT_PT[e.kind]}</span>
              {!readOnly && <button type="button" className="btn text-xs ml-auto" style={small} aria-label={`Remover ${EXIT_PT[e.kind]}`} title="Remover"
                onClick={() => dispatch({ type: "removeExit", id: e.id })}>✕</button>}
            </div>
            {(EXIT_FIELDS[e.kind].length > 0 || e.kind === "atr_stop") && (
              <div className="grid grid-cols-2 gap-2">
                {EXIT_FIELDS[e.kind].map((f) => {
                  const text = EXIT_FIELD_PT[`${e.kind}.${f.key}`];
                  return <NumField key={f.key} path={`${base}.${f.key}`} label={text?.label ?? f.key} hint={text?.hint} slot={f.slot}
                    value={(e as unknown as Record<string, Num>)[f.key]} onChange={(v) => patch({ [f.key]: v })} />;
                })}
                {e.kind === "atr_stop" && (
                  <Anchor path={`${base}.trailing`}>
                    <label className="flex items-center gap-1 text-xs mt-5">
                      <input type="checkbox" disabled={readOnly} checked={e.trailing} onChange={(x) => patch({ trailing: x.target.checked })} />
                      móvel (a partir do maior fechamento desde a entrada)
                    </label>
                  </Anchor>
                )}
              </div>
            )}
            <p className="text-xs" style={muted}>{withNames(tree, () => exitText(e))}</p>
          </Anchor>
        );
      })}
      {!readOnly && missing.length > 0 && (
        <select className="field" style={{ width: "auto" }} aria-label="Adicionar saída automática" value=""
          onChange={(x) => { const k = missing.find((m) => m === x.target.value); if (k) dispatch({ type: "addExit", kind: k, catalog }); }}>
          <option value="">+ Adicionar saída automática…</option>
          {missing.map((k) => <option key={k} value={k}>{EXIT_PT[k]}</option>)}
        </select>
      )}
      {tree.exits.length > 0 && (
        <div className="text-xs space-y-1" style={muted}>
          <p>{EXITS_TIMING_TEXT}</p>
          <p>{EXITS_PRIORITY_TEXT}</p>
          <p>{EXITS_WARMUP_TEXT}</p>
          {tree.exits.some((e) => FRACTION_EXIT_KINDS.includes(e.kind)) && <p>{ADDITIVE_FRACTION_NOTE}</p>}
        </div>
      )}
    </Anchor>
  );
}
const patchOf = (patch: Extract<Action, { type: "patchExit" }>["patch"], id: string): Action => ({ type: "patchExit", id, patch });

function AdvancedSection({ title, summary, forced, defaultOpen, children }: { title: string; summary: string; forced: boolean; defaultOpen?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(!!defaultOpen);
  const shown = open || forced;
  return (
    <section className="panel p-3 space-y-2">
      <button type="button" className="w-full text-left flex items-baseline justify-between gap-2" aria-expanded={shown} onClick={() => setOpen(!shown)}>
        <span><span className="label" style={{ color: "var(--text-secondary)" }}>{title}</span> <span className="text-xs" style={muted}>· {summary}</span></span>
        <span className="text-xs" style={muted}>{shown ? "▾" : "▸ configurar"}</span>
      </button>
      {/* kept in the page while closed (hidden), so an error inside always has its anchor; an error inside opens it */}
      <div hidden={!shown} className="space-y-3">{children}</div>
    </section>
  );
}

/** The whole editor of one strategy (name, description, entry and exit trees, position, sizing, rebalance, free parameters). Every
 * node is anchored at its path (`data-path`), where the issues of that path are shown. */
export function TreeEditor({ state, dispatch, catalog, issues, readOnly }: {
  state: EditorState; dispatch: (a: Action) => void; catalog: IndicatorInfo[];
  issues: Map<string, Array<RuleIssue & { local?: boolean }>>; readOnly?: boolean;
}) {
  const t = state.tree;
  const inside = (prefix: string) => [...issues.keys()].some((k) => isInside(k, prefix));
  const positionSummary = withNames(t, () => `${sizingText(t.sizing)} · rebalanceamento ${REBALANCE_PT[t.rebalance]}${t.cooldown ? ` · espera ${numText(t.cooldown)} barra(s) após sair` : ""}`);
  const exitsSummary = t.exits.length ? t.exits.map((e) => EXIT_PT[e.kind]).join(", ") : "nenhuma";
  return (
    <EditorCtx.Provider value={{ tree: t, catalog, issues, dispatch, readOnly }}>
      <div className="space-y-3">
        <Anchor path="" className="space-y-3">
          <section className="panel p-3 space-y-2">
            <Anchor path="name">
              <label className="block"><span className="label">Nome da estratégia</span>
                <input className="field mt-0.5" disabled={readOnly} value={state.name} maxLength={120} aria-invalid={!!issues.get("name")?.length || undefined}
                  onChange={(e) => dispatch({ type: "setName", value: e.target.value })} placeholder="Ex.: Cruzamento de médias 10/30" /></label>
            </Anchor>
            <Anchor path="description">
              <label className="block"><span className="label">Descrição (opcional)</span>
                <textarea className="field mt-0.5" rows={2} disabled={readOnly} value={state.description} aria-invalid={!!issues.get("description")?.length || undefined}
                  onChange={(e) => dispatch({ type: "setDescription", value: e.target.value })} /></label>
            </Anchor>
            <div className="text-xs p-2 rounded" style={{ background: "var(--surface-2)", color: "var(--text-secondary)" }} aria-label="Premissas das regras">
              <div className="label">Premissas</div>
              Só comprado · sinal no fechamento da barra, execução no pregão seguinte · se entrada e saída valem na mesma barra, a saída vence ·
              dado desconhecido nunca vira entrada · um ativo sem barra própria por 21 linhas seguidas sai da posição e libera a vaga ·
              saídas automáticas (stops) também decidem no fechamento e executam no pregão seguinte.
            </div>
          </section>

          <section className="panel p-3 space-y-2" aria-label="Condição de entrada">
            <h3 className="label" style={{ color: "var(--text-secondary)" }}>Entra (compra) quando</h3>
            <ConditionEditor c={t.entry} path="entry" depth={0} onRemove={() => dispatch({ type: "removeCondition", id: t.entry.id })} />
          </section>

          {/* the "exit" anchor is the exit condition itself, or the "no exit" text: one element per path (unique ids, audit L11) */}
          <section className="panel p-3 space-y-2" aria-label="Condição de saída">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="label" style={{ color: "var(--text-secondary)" }}>Sai (vende) quando</h3>
              <label className="flex items-center gap-1 text-xs ml-auto">
                <input type="checkbox" disabled={readOnly} checked={!!t.exit} onChange={(e) => dispatch({ type: "setExitEnabled", enabled: e.target.checked })} />
                sair por condição
              </label>
            </div>
            {t.exit ? <ConditionEditor c={t.exit} path="exit" depth={0} onRemove={() => dispatch({ type: "removeCondition", id: t.exit!.id })} />
              : <Anchor path="exit"><p className="text-xs" style={muted}>{noExitText(t.sizing, t.exits.length > 0).replace(/^s/, "S")}.</p></Anchor>}
          </section>

          <AdvancedSection title="Saídas automáticas" summary={exitsSummary} forced={inside("exits")} defaultOpen={t.exits.length > 0}>
            <ExitsEditor />
          </AdvancedSection>

          <AdvancedSection title="Parâmetros livres" summary={t.parameters.length ? t.parameters.map((p) => `$${p.name}`).join(", ") : "nenhum"}
            forced={inside("parameters")} defaultOpen={t.parameters.length > 0}>
            <ParametersEditor />
          </AdvancedSection>

          <AdvancedSection title="Posição e tamanho" summary={positionSummary} forced={inside("position") || inside("sizing") || inside("rebalance")}>
            <Anchor path="position">
              <NumField path="position.cooldown_bars" label="Espera após sair (barras)" value={t.cooldown} slot="int" width={110}
                onChange={(v) => dispatch({ type: "setCooldown", value: v })} hint="Entradas ignoradas nas N barras seguintes a uma saída (0 = nenhuma espera)." />
            </Anchor>
            <SizingEditor />
            <Anchor path="rebalance">
              <label className="block"><span className="label">Rebalanceamento dos pesos</span>
                <select className="field mt-0.5" disabled={readOnly} value={t.rebalance} onChange={(e) => dispatch({ type: "setRebalance", value: e.target.value as typeof t.rebalance })}>
                  {REBALANCES.map((r) => <option key={r} value={r}>{REBALANCE_PT[r]}</option>)}
                </select></label>
              <span className="block text-xs mt-0.5" style={muted}>Entradas e saídas agem na barra em que disparam; o rebalanceamento só leva os pesos de volta ao alvo.</span>
            </Anchor>
          </AdvancedSection>
        </Anchor>
      </div>
    </EditorCtx.Provider>
  );
}
