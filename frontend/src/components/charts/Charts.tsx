import { useMemo, useState } from "react";
import type { Charts, Trade } from "../../api/types";
import { pct } from "../../lib/format";
import { EChart, baseOption, useTokens, type Tokens } from "./EChart";

const MONTHS = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez", "Ano"];

const pctAxis = (digits = 0) => ({ formatter: (v: number) => `${(v * 100).toFixed(digits)}%` });
const zoom = [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, showDetail: false }];

function drawdownOf(values: (number | null)[]): (number | null)[] {
  let peak = -Infinity;
  return values.map((v) => {
    if (v == null) return null;
    peak = Math.max(peak, v);
    return v / peak - 1;
  });
}

/** Extra benchmarks: categorical slots 3.. (slots 1-2 are the strategy and the primary benchmark), thinner line. */
function extraSeries(c: Charts, t: Tokens, f: (d: (number | null)[]) => (number | null)[]): object[] {
  return Object.entries(c.benchmarks ?? {}).map(([code, data], i) => {
    const color = t.cats[(2 + i) % t.cats.length];
    return { name: code, type: "line", data: f(data), showSymbol: false, lineStyle: { width: 1.5, color }, itemStyle: { color } };
  });
}

export function EquityChart({ c, benchmarkName, currency }: { c: Charts; benchmarkName?: string; currency: string }) {
  const t = useTokens();
  const [log, setLog] = useState(false);
  const option = useMemo(() => {
    const b = baseOption(t);
    const fmt = new Intl.NumberFormat("pt-BR", { style: "currency", currency, maximumFractionDigits: 0 });
    const series: object[] = [
      { name: "Estratégia", type: "line", data: c.equity, showSymbol: false, lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 } },
    ];
    if (c.benchmark) series.push({
      name: benchmarkName ?? "Benchmark", type: "line", data: c.benchmark, showSymbol: false,
      lineStyle: { width: 2, color: t.s2 }, itemStyle: { color: t.s2 },
    });
    series.push(...extraSeries(c, t, (d) => d));
    return {
      ...b,
      legend: { ...(b.legend as object), show: series.length > 1 },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : fmt.format(v)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: log ? "log" : "value", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, formatter: (v: number) => fmt.format(v) } },
      grid: { ...(b.grid as object), left: 96 },
      dataZoom: zoom,
      series,
    };
  }, [c, t, log, benchmarkName, currency]);
  return (
    <div>
      <div className="flex justify-end">
        <label className="flex items-center gap-2 text-xs" style={{ color: "var(--text-secondary)" }}>
          <input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /> escala log
        </label>
      </div>
      <EChart option={option} height={360} ariaLabel="Curva de patrimônio da estratégia versus benchmark" />
    </div>
  );
}

export function DrawdownChart({ c, benchmarkName }: { c: Charts; benchmarkName?: string }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const series: object[] = [{
      name: "Estratégia", type: "line", data: c.drawdown, showSymbol: false,
      lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 },
      areaStyle: { color: t.s1, opacity: 0.15 },
    }];
    if (c.benchmark) series.push({
      name: benchmarkName ?? "Benchmark", type: "line", data: drawdownOf(c.benchmark), showSymbol: false,
      lineStyle: { width: 2, color: t.s2 }, itemStyle: { color: t.s2 },
    });
    series.push(...extraSeries(c, t, drawdownOf));
    return {
      ...b,
      legend: { ...(b.legend as object), show: series.length > 1 },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => pct(v) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", max: 0, scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series,
    };
  }, [c, t, benchmarkName]);
  return <EChart option={option} height={300} ariaLabel="Drawdown da estratégia e do benchmark" />;
}

/** Compact cell label: integer for |v| >= 10%, one decimal otherwise, never "-0.0". */
function cellLabel(v: number | null): string {
  if (v == null) return "";
  const p = v * 100;
  const txt = Math.abs(p) >= 10 ? p.toFixed(0) : p.toFixed(1);
  return /^-0(\.0)?$/.test(txt) ? txt.slice(1) : txt;
}

export function MonthlyHeatmap({ c }: { c: Charts }) {
  const t = useTokens();
  const option = useMemo(() => {
    const years = c.monthly_returns.map((r) => String(r.year));
    const months: [number, number, number | null][] = [];
    const annual: [number, number, number | null][] = [];
    let maxAbs = 0.01;
    c.monthly_returns.forEach((row, yi) => {
      for (let m = 1; m <= 12; m++) {
        const v = row[String(m)];
        months.push([m - 1, yi, v ?? null]);
        if (v != null) maxAbs = Math.max(maxAbs, Math.abs(v));
      }
      annual.push([12, yi, row["YTD"] ?? null]);
    });
    const b = baseOption(t);
    const label = (color: string, weight: number) => ({
      show: true, color, fontSize: 10.5, fontFamily: "JetBrains Mono", fontWeight: weight,
      formatter: (p: { data: [number, number, number | null] }) => cellLabel(p.data[2]),
    });
    return {
      ...b,
      tooltip: {
        ...(b.tooltip as object), trigger: "item",
        formatter: (p: { data: [number, number, number | null] }) =>
          `${p.data[0] === 12 ? "Ano" : MONTHS[p.data[0]]} ${years[p.data[1]]}: <b>${pct(p.data[2])}</b>`,
      },
      grid: { left: 56, right: 16, top: 8, bottom: 56 },
      xAxis: { type: "category", data: MONTHS, splitArea: { show: false }, axisLabel: { color: t.textMuted }, axisLine: { show: false }, axisTick: { show: false } },
      yAxis: { type: "category", data: years, inverse: true, axisLabel: { color: t.textMuted, fontFamily: "JetBrains Mono" }, axisLine: { show: false }, axisTick: { show: false } },
      // Diverging scale (red - neutral gray - blue), symmetric around 0, months only: the annual
      // column would otherwise saturate the scale and flatten the monthly contrast.
      visualMap: [{
        seriesIndex: 0, min: -maxAbs, max: maxAbs, calculable: false, orient: "horizontal", left: "center", bottom: 4,
        itemHeight: 160, itemWidth: 10, text: [`+${pct(maxAbs, 0)}`, pct(-maxAbs, 0)],
        textStyle: { color: t.textMuted, fontSize: 11 },
        inRange: { color: [t.divNeg, t.divMid, t.divPos] },
      }, {
        // ECharts requires a visualMap per heatmap series: the annual column maps to one neutral color.
        seriesIndex: 1, show: false, min: -1e9, max: 1e9, inRange: { color: [t.surface2, t.surface2] },
      }],
      series: [
        { name: "Mês", type: "heatmap", data: months, label: label(t.text, 400),
          itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 2 } },
        { name: "Ano", type: "heatmap", data: annual, label: label(t.text, 600),
          itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 2 } },
      ],
    };
  }, [c, t]);
  return <EChart option={option} height={Math.max(160, 30 * c.monthly_returns.length + 80)} ariaLabel="Mapa de calor de retornos mensais; coluna Ano sem cor" />;
}

export function RollingChart({ c, kind }: { c: Charts; kind: "sharpe" | "volatility" }) {
  const t = useTokens();
  const windows = [30, 90, 252].filter((w) => c.rolling[`${kind}_${w}`]);
  const [w, setW] = useState(windows.includes(90) ? 90 : windows[0]);
  const option = useMemo(() => {
    const b = baseOption(t);
    const data = c.rolling[`${kind}_${w}`] ?? [];
    const isVol = kind === "volatility";
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : isVol ? pct(v) : v.toFixed(2)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...(isVol ? pctAxis() : {}) } },
      dataZoom: zoom,
      series: [{
        name: `${isVol ? "Volatilidade" : "Sharpe"} ${w} barras`, type: "line", data, showSymbol: false,
        lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 },
        markLine: isVol ? undefined : { symbol: "none", silent: true, lineStyle: { color: t.textMuted, type: "solid", width: 1 }, label: { show: false }, data: [{ yAxis: 0 }] },
      }],
    };
  }, [c, t, w, kind]);
  if (!windows.length) return <p className="text-sm" style={{ color: "var(--text-muted)" }}>Amostra curta demais para janelas móveis.</p>;
  return (
    <div>
      <div className="flex gap-1 mb-1" role="tablist" aria-label="Janela">
        {windows.map((x) => (
          <button key={x} className="btn" style={{ padding: "3px 10px", ...(x === w ? { borderColor: "var(--accent)", color: "var(--accent)" } : {}) }}
            onClick={() => setW(x)} aria-pressed={x === w}>{x}</button>
        ))}
      </div>
      <EChart option={option} height={260} ariaLabel={`${kind} móvel`} />
    </div>
  );
}

export function ExposureChart({ c }: { c: Charts }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => pct(v, 1) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series: [{ name: "Exposição líquida", type: "line", step: "end", data: c.exposure, showSymbol: false,
        lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 }, areaStyle: { color: t.s1, opacity: 0.12 } }],
    };
  }, [c, t]);
  return <EChart option={option} height={220} ariaLabel="Exposição líquida ao longo do tempo" />;
}

export function TurnoverChart({ c }: { c: Charts }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => pct(v, 1) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series: [{ name: "Turnover da barra", type: "bar", data: c.turnover, barMaxWidth: 6,
        itemStyle: { color: t.s1, borderRadius: [2, 2, 0, 0] } }],
    };
  }, [c, t]);
  return <EChart option={option} height={200} ariaLabel="Turnover por barra" />;
}

export function HistogramChart({ c }: { c: Charts }) {
  const t = useTokens();
  const h = c.returns_histogram;
  const option = useMemo(() => {
    if (!h.counts || !h.edges) return {};
    const labels = h.counts.map((_, i) => ((h.edges![i] + h.edges![i + 1]) / 2));
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item",
        formatter: (p: { dataIndex: number; value: number }) =>
          `${pct(h.edges![p.dataIndex])} a ${pct(h.edges![p.dataIndex + 1])}: <b>${p.value}</b> barras` },
      xAxis: { ...(b.xAxis as object), type: "category", data: labels.map((x) => (x * 100).toFixed(1) + "%") },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false },
      grid: { ...(b.grid as object), bottom: 32 },
      series: [{ type: "bar", data: h.counts, barCategoryGap: 1,
        itemStyle: { color: t.s1, borderRadius: [2, 2, 0, 0], borderColor: t.surface, borderWidth: 1 } }],
    };
  }, [h, t]);
  if (!h.counts) return null;
  return <EChart option={option} height={240} ariaLabel="Histograma dos retornos por barra" />;
}

export function TradePnlChart({ trades }: { trades: Trade[] }) {
  const t = useTokens();
  const closed = trades.filter((x) => !x.is_open && x.pnl != null);
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item",
        formatter: (p: { dataIndex: number }) => {
          const tr = closed[p.dataIndex];
          return `#${p.dataIndex + 1} ${tr.symbol} ${tr.direction}<br/>${tr.entry_ts.slice(0, 10)} → ${tr.exit_ts?.slice(0, 10)}<br/>P&L <b>${tr.pnl?.toFixed(2)}</b> (${pct(tr.return_pct)})`;
        } },
      xAxis: { ...(b.xAxis as object), type: "category", data: closed.map((_, i) => i + 1), name: "trade #", nameLocation: "middle", nameGap: 26 },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false },
      grid: { ...(b.grid as object), bottom: 40 },
      series: [{ type: "bar", barMaxWidth: 14,
        data: closed.map((x) => ({ value: x.pnl, itemStyle: { color: (x.pnl ?? 0) >= 0 ? t.divPos : t.divNeg,
          borderRadius: (x.pnl ?? 0) >= 0 ? [2, 2, 0, 0] : [0, 0, 2, 2] } })) }],
    };
  }, [closed, t]);
  if (!closed.length) return <p className="text-sm" style={{ color: "var(--text-muted)" }}>Nenhum trade fechado.</p>;
  return <EChart option={option} height={240} ariaLabel="P&L por trade fechado (azul positivo, vermelho negativo)" />;
}

export function RiskReturnScatter({ points }: { points: Array<{ name: string; vol: number | null; cagr: number | null }> }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item",
        formatter: (p: { data: [number, number, string] }) => `${p.data[2]}<br/>Vol ${pct(p.data[0])} · CAGR ${pct(p.data[1])}` },
      xAxis: { ...(b.xAxis as object), type: "value", name: "Volatilidade", nameLocation: "middle", nameGap: 28, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() }, splitLine: { lineStyle: { color: t.grid } } },
      yAxis: { ...(b.yAxis as object), type: "value", name: "CAGR", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      grid: { ...(b.grid as object), bottom: 44 },
      series: [{ type: "scatter", symbolSize: 11,
        data: points.filter((p) => p.vol != null && p.cagr != null).map((p) => [p.vol, p.cagr, p.name]),
        itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 2 },
        label: { show: true, position: "right", color: t.textSecondary, fontSize: 11, formatter: (p: { data: [number, number, string] }) => p.data[2] } }],
    };
  }, [points, t]);
  return <EChart option={option} height={300} ariaLabel="Dispersão risco versus retorno das estratégias comparadas" />;
}

/** Stacked portfolio weights. Colors follow the asset's position in the backtest's asset
 *  list (fixed order, never re-assigned by size); beyond 8 assets the tail folds into "Outros". */
export function WeightsChart({ c, assets }: { c: Charts; assets: string[] }) {
  const t = useTokens();
  const option = useMemo(() => {
    const w = c.weights ?? {};
    const present = assets.filter((a) => w[a]);
    const named = present.length <= 8 ? present : present.slice(0, 7);
    const rest = present.filter((a) => !named.includes(a));
    const groups: Array<[string, number[]]> = named.map((a) => [a, w[a]]);
    if (rest.length) {
      groups.push([`Outros (${rest.length})`, c.dates.map((_, i) => rest.reduce((acc, a) => acc + w[a][i], 0))]);
    }
    const cash = c.dates.map((_, i) => Math.max(0, 1 - groups.reduce((acc, [, v]) => acc + v[i], 0)));
    const b = baseOption(t);
    return {
      ...b,
      legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => pct(v, 1) },
      xAxis: { ...(b.xAxis as object), type: "category", data: c.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", min: 0, max: 1, scale: false,
        axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series: [
        ...groups.map(([name, data], i) => ({
          name, type: "line", stack: "w", data, showSymbol: false, step: "end",
          lineStyle: { width: 0 }, itemStyle: { color: t.cats[i] },
          areaStyle: { color: t.cats[i], opacity: 0.85 },
        })),
        { name: "Caixa", type: "line", stack: "w", data: cash, showSymbol: false, step: "end",
          lineStyle: { width: 0 }, itemStyle: { color: t.surface2 }, areaStyle: { color: t.surface2 } },
      ],
    };
  }, [c, t, assets]);
  if (!c.weights || !Object.keys(c.weights).length) return null;
  return <EChart option={option} height={300} ariaLabel="Pesos da carteira por ativo ao longo do tempo (área empilhada)" />;
}
