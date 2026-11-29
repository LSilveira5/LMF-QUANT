import { useMemo } from "react";
import { moneyNz, pctNz } from "../../lib/format";
import type { ChartGroup } from "../../lib/exposure";
import { EChart, baseOption, useTokens } from "./EChart";

const pctAxis = (digits = 0) => ({ formatter: (v: number) => pctNz(v, digits) });
const zoom = [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, showDetail: false }];

/** Exposure by group: long stacked above zero, short stacked below zero (same group colour, lighter), net as a line. Colours follow
 * the group's position (never its size or sign); a group with no short has no short series. */
export function ExposureStackChart({ dates, groups, net, hasShort, label }: {
  dates: string[]; groups: ChartGroup[]; net: Array<number | null>; hasShort: boolean; label: string;
}) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const color = (i: number) => (i < 8 ? t.cats[i] : t.textMuted);
    const series: object[] = [];
    groups.forEach((g, i) => {
      series.push({ name: g.name, type: "line", stack: "long", step: "end", data: g.long, showSymbol: false, connectNulls: false,
        lineStyle: { width: 0 }, itemStyle: { color: color(i) }, areaStyle: { color: color(i), opacity: 0.85 } });
    });
    if (hasShort) {
      groups.forEach((g, i) => {
        if (!g.short.some((v) => v != null && v !== 0)) return;
        series.push({ name: `${g.name} (vendido)`, type: "line", stack: "short", step: "end", data: g.short, showSymbol: false, connectNulls: false,
          lineStyle: { width: 0 }, itemStyle: { color: color(i) }, areaStyle: { color: color(i), opacity: 0.4 } });
      });
      series.push({ name: "Líquido", type: "line", step: "end", data: net, showSymbol: false, connectNulls: false,
        lineStyle: { width: 2, color: t.text }, itemStyle: { color: t.text } });
    }
    return {
      ...b,
      legend: { ...(b.legend as object), show: true, type: "scroll" },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : pctNz(v, 1)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: dates.map((d) => d.slice(0, 10)), boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series,
    };
  }, [dates, groups, net, hasShort, t]);
  return <EChart option={option} height={320} ariaLabel={label} />;
}

/** Cash as a fraction of equity, apart from the exposure groups. */
export function CashChart({ dates, cash }: { dates: string[]; cash: Array<number | null> }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : pctNz(v, 1)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: dates.map((d) => d.slice(0, 10)), boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series: [{ name: "Caixa", type: "line", step: "end", data: cash, showSymbol: false, connectNulls: false,
        lineStyle: { width: 1.5, color: t.textMuted }, itemStyle: { color: t.textMuted }, areaStyle: { color: t.surface2, opacity: 0.9 } }],
    };
  }, [dates, cash, t]);
  return <EChart option={option} height={180} ariaLabel="Caixa como fração do patrimônio ao longo do tempo" />;
}

/** Trading costs per rebalance date, stacked by kind (money). */
export function CostBarsChart({ dates, commission, slippage, roll, currency, showRoll }: {
  dates: string[]; commission: number[]; slippage: number[]; roll: number[]; currency: string; showRoll: boolean;
}) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const bar = (name: string, data: number[], color: string) => ({ name, type: "bar", stack: "c", data, barMaxWidth: 14, itemStyle: { color } });
    const series = [bar("Comissão", commission, t.cats[0]), bar("Slippage", slippage, t.cats[1])];
    if (showRoll) series.push(bar("Rolagem", roll, t.cats[3]));
    return {
      ...b,
      legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => moneyNz(v, currency, 2) },
      xAxis: { ...(b.xAxis as object), type: "category", data: dates.map((d) => d.slice(0, 10)) },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false },
      grid: { ...(b.grid as object), left: 72 },
      dataZoom: zoom,
      series,
    };
  }, [dates, commission, slippage, roll, currency, showRoll, t]);
  return <EChart option={option} height={240} ariaLabel="Custos de negociação por rebalanceamento, empilhados por tipo" />;
}

/** B4.2b P6.1: predicted volatility (dots on each forecast date) next to the volatility realized over the period that followed it
 * (a step from that date to the next); tracking error likewise when there is a benchmark. Null = no value (gap). */
export function ExAnteChart({ dates, predictedVol, realizedVol, predictedTe, realizedTe, hasTe }: {
  dates: string[]; predictedVol: Array<number | null>; realizedVol: Array<number | null>;
  predictedTe: Array<number | null>; realizedTe: Array<number | null>; hasTe: boolean;
}) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const pred = (name: string, data: Array<number | null>, color: string) => ({ name, type: "line", data, showSymbol: true, symbolSize: 6,
      connectNulls: false, lineStyle: { width: 1, type: "dashed", color }, itemStyle: { color } });
    const real = (name: string, data: Array<number | null>, color: string) => ({ name, type: "line", step: "end", data, showSymbol: false,
      connectNulls: false, lineStyle: { width: 2, color }, itemStyle: { color } });
    const series: object[] = [pred("Volatilidade prevista", predictedVol, t.cats[0]), real("Volatilidade realizada no período seguinte", realizedVol, t.cats[1])];
    if (hasTe) series.push(pred("Tracking error previsto", predictedTe, t.cats[2]), real("Tracking error realizado", realizedTe, t.cats[3]));
    return {
      ...b,
      legend: { ...(b.legend as object), show: true, type: "scroll" },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : pctNz(v, 1)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis() } },
      dataZoom: zoom,
      series,
    };
  }, [dates, predictedVol, realizedVol, predictedTe, realizedTe, hasTe, t]);
  return <EChart option={option} height={300} ariaLabel={`Volatilidade anualizada prevista em cada rebalanceamento e realizada no período seguinte${hasTe ? ", e o tracking error" : ""}`} />;
}

/** B4.2b P6.2: linked contribution of each group (and costs, cash and others) to the period return; one colour, sign by position. */
export function AttributionBarsChart({ names, values }: { names: string[]; values: Array<number | null> }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "axis", valueFormatter: (v: number) => (v == null ? "—" : pctNz(v, 2)) },
      grid: { ...(b.grid as object), left: 140 },
      xAxis: { ...(b.xAxis as object), type: "value", scale: false, axisLabel: { ...(b.xAxis as { axisLabel?: object }).axisLabel, ...pctAxis(1) } },
      yAxis: { ...(b.yAxis as object), type: "category", data: names, inverse: true },
      series: [{ name: "Contribuição", type: "bar", data: values, barMaxWidth: 16, itemStyle: { color: t.cats[0] } }],
    };
  }, [names, values, t]);
  return <EChart option={option} height={Math.max(140, 36 * names.length + 40)} ariaLabel="Contribuição de cada grupo, dos custos e de caixa e outros para o retorno do período" />;
}
