import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { UniverseData } from "../components/UniverseData";
import { Empty, ErrorState, Loading } from "../components/State";
import { date } from "../lib/format";
import { navigate } from "../lib/router";

/** Research > Estratégias: what each strategy does and its parameters. */
export function StrategiesView() {
  const q = useQuery({ queryKey: ["strategies"], queryFn: api.strategies });
  if (q.isLoading) return <Loading what="Carregando estratégias" />;
  if (q.error) return <ErrorState error={q.error} action="carregar as estratégias" onRetry={() => q.refetch()} />;
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      {(q.data ?? []).map((s) => {
        const props = (s.param_schema?.properties ?? {}) as Record<string, { title?: string; description?: string; default?: unknown; minimum?: number; maximum?: number }>;
        return (
          <section key={s.code} className="panel p-4 space-y-2">
            <div className="flex items-baseline justify-between gap-2">
              <h2 className="font-semibold">{s.name} <span className="label">{s.code} · v{s.version}</span></h2>
              <button className="btn text-xs" onClick={() => navigate({ section: "research", page: "new" })}>Usar em um estudo</button>
            </div>
            <p className="text-sm" style={{ color: "var(--text-secondary)" }}>{s.description}</p>
            {Object.keys(props).length > 0 && (
              <table className="data"><thead><tr><th>Parâmetro</th><th>Padrão</th><th>Faixa</th><th>Descrição</th></tr></thead>
                <tbody>{Object.entries(props).map(([k, p]) => (
                  <tr key={k}><td className="mono">{k}</td><td className="mono">{p.default === undefined ? "—" : String(p.default)}</td>
                    <td className="mono text-xs">{p.minimum ?? ""}{p.minimum !== undefined || p.maximum !== undefined ? " … " : ""}{p.maximum ?? ""}</td>
                    <td className="text-xs">{p.description ?? p.title ?? ""}</td></tr>))}
                </tbody></table>
            )}
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>Sinais usam só dados até o fechamento de cada barra; a execução é no pregão seguinte.</p>
          </section>
        );
      })}
    </div>
  );
}

/** Research > Universos: point-in-time data for universes and what is stored. */
export function UniversesView() {
  const sets = useQuery({ queryKey: ["membership-sets"], queryFn: api.membershipSets });
  const attrs = useQuery({ queryKey: ["attribute-summary"], queryFn: api.attributeSummary });
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[400px_minmax(0,1fr)] gap-4 items-start">
      <UniverseData />
      <div className="space-y-4">
        <section className="panel p-4 space-y-2">
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>Como usar um universo</h2>
          <p className="text-sm" style={{ color: "var(--text-secondary)" }}>
            Em Novo estudo, selecione os candidatos e abra “Carteira e universo”. Estático = os ativos enquanto negociam; dinâmico = filtros
            (liquidez, preço, volatilidade, setor…) e ranking a cada reseleção; composição = um conjunto importado (ex.: índice).
            Toda escolha usa só dados conhecidos na data. Para evitar viés de sobrevivência, inclua ativos que deixaram de negociar (cadastro B3 ao lado).
          </p>
          <button className="btn text-xs" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo</button>
        </section>
        <section className="panel p-4">
          <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Composições importadas</h2>
          {sets.isLoading ? <Loading /> : sets.error ? <ErrorState error={sets.error} compact /> : (sets.data ?? []).length === 0
            ? <Empty title="Nenhuma composição">Importe um CSV com símbolo, início e fim (ex.: carteiras teóricas de um índice).</Empty> : (
            <table className="data"><thead><tr><th>Conjunto</th><th className="num">Ativos</th><th className="num">Linhas</th><th>Desde</th><th>Último fim</th></tr></thead>
              <tbody>{sets.data!.map((s) => <tr key={s.set_code}><td className="mono">{s.set_code}</td><td className="num">{s.assets}</td><td className="num">{s.rows}</td>
                <td className="mono">{date(s.first_start)}</td><td className="mono">{s.last_end ? date(s.last_end) : "em aberto"}</td></tr>)}</tbody></table>
          )}
        </section>
        <section className="panel p-4">
          <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Atributos ponto no tempo</h2>
          {attrs.isLoading ? <Loading /> : attrs.error ? <ErrorState error={attrs.error} compact /> : (attrs.data ?? []).length === 0
            ? <Empty title="Nenhum atributo">Setor, market cap, ações em circulação e fundamentos entram por importação, com a data de publicação.</Empty> : (
            <table className="data"><thead><tr><th>Atributo</th><th className="num">Ativos</th><th className="num">Linhas</th><th>Primeiro valid_from</th></tr></thead>
              <tbody>{attrs.data!.map((a) => <tr key={a.attribute}><td className="mono">{a.attribute}</td><td className="num">{a.assets}</td><td className="num">{a.rows}</td>
                <td className="mono">{date(a.first_valid_from)}</td></tr>)}</tbody></table>
          )}
        </section>
      </div>
    </div>
  );
}
