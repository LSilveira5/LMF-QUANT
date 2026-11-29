import { useMemo } from "react";
import { pct } from "../../lib/format";
import { axisDates, hasValues, seriesColor, seriesStyle } from "../../lib/comparison";
import { EChart, baseOption, useTokens } from "./EChart";

export type CompareChartKind = "equity" | "drawdown" | "exposure";

const zoom = [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, showDetail: false }];
const ARIA: Record<CompareChartKind, string> = {
  equity: "Patrimônio rebaseado de cada backtest na janela comum",
  drawdown: "Drawdown de cada backtest na janela comum",
  exposure: "Exposição de cada backtest na janela comum",
};

/** One line per backtest on the common dates, the same colour (and dash) for the same backtest in every chart: styled by position
 * in `ids`, never by performance. `null` points stay gaps (connectNulls off): nothing is interpolated. The tooltip lists the series
 * in the order of `ids`. */
export function CompareLineChart({ kind, dates, rows, names }: {
  kind: CompareChartKind; dates: string[]; rows: Array<Array<number | null>>; names: string[];
}) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const axis = b.yAxis as { axisLabel: object };
    const series = rows.map((data, i) => {
      const st = seriesStyle(i);
      const color = seriesColor(i);
      return {
        name: names[i], type: "line", data, showSymbol: false, connectNulls: false,
        lineStyle: { width: 1.8, color, type: st.dashed ? "dashed" : "solid" }, itemStyle: { color },
      };
    });
    const fmt = kind === "equity" ? (v: number | null) => (v == null ? "—" : v.toFixed(3)) : (v: number | null) => (v == null ? "—" : pct(v));
    return {
      ...b,
      legend: { ...(b.legend as object), show: true, type: "scroll" },
      grid: { ...(b.grid as object), top: 44, left: kind === "equity" ? 64 : 70 },
      tooltip: { ...(b.tooltip as object), valueFormatter: fmt, order: "seriesAsc" },
      xAxis: { ...(b.xAxis as object), type: "category", data: axisDates(dates), boundaryGap: false },
      yAxis: {
        ...(b.yAxis as object), type: "value", scale: kind !== "drawdown",
        ...(kind === "drawdown" ? { max: 0 } : {}),
        axisLabel: { ...axis.axisLabel, formatter: kind === "equity" ? (v: number) => v.toFixed(2) : (v: number) => `${(v * 100).toFixed(0)}%` },
      },
      dataZoom: zoom,
      series,
    };
  }, [t, kind, dates, rows, names]);
  if (!rows.some(hasValues)) return <p className="text-xs" style={{ color: "var(--text-muted)" }}>Sem dados para este gráfico.</p>;
  return <EChart option={option} height={kind === "equity" ? 360 : 300} ariaLabel={ARIA[kind]} />;
}
