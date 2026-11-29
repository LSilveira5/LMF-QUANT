// B4.3 — charts of the "Robustez" tab: the equity curve with the crisis windows shaded, and the start year x horizon CAGR heatmap.
import { useMemo } from "react";
import type { Charts } from "../../api/types";
import type { HeatmapBlock } from "../../api/robustness";
import { horizonLabel, heatmapMatrix, type HeatBasis, type WindowSpan } from "../../lib/robustness";
import { pctNz } from "../../lib/format";
import { EChart, baseOption, useTokens } from "./EChart";

/** Equity (and benchmark) with each covered crisis window as a neutral band; the band label is its name (not colour alone). */
export function ShadedEquityChart({ c, spans, benchmarkName, currency }: { c: Charts; spans: WindowSpan[]; benchmarkName?: string; currency: string }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const fmt = new Intl.NumberFormat("pt-BR", { style: "currency", currency, maximumFractionDigits: 0 });
    const dates = c.dates.map((d) => d.slice(0, 10));
    const areas = spans.map((s) => [
      { name: s.label, xAxis: s.from, itemStyle: { color: t.textMuted, opacity: s.partial ? 0.1 : 0.2 } },
      { xAxis: s.to },
    ]);
    const series: object[] = [{
      name: "Estratégia", type: "line", data: c.equity, showSymbol: false, lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 },
      markArea: { silent: true, label: { show: spans.length <= 4, color: t.textSecondary, fontSize: 10, position: "insideTop" }, data: areas },
    }];
    if (c.benchmark) series.push({ name: benchmarkName ?? "Benchmark", type: "line", data: c.benchmark, showSymbol: false, lineStyle: { width: 2, color: t.s2 }, itemStyle: { color: t.s2 } });
    return {
      ...b,
      legend: { ...(b.legend as object), show: series.length > 1 },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? "—" : fmt.format(v)) },
      xAxis: { ...(b.xAxis as object), type: "category", data: dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, formatter: (v: number) => fmt.format(v) } },
      grid: { ...(b.grid as object), left: 96 },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, showDetail: false }],
      series,
    };
  }, [c, spans, t, benchmarkName, currency]);
  return <EChart option={option} height={340} ariaLabel={`Curva de patrimônio com ${spans.length} ${spans.length === 1 ? "janela de crise sombreada" : "janelas de crise sombreadas"}`} />;
}

/** CAGR by start year (rows) x horizon (columns); diverging scale symmetric around 0; a cell beyond the run is empty. */
export function CagrHeatmap({ h, basis }: { h: HeatmapBlock; basis: HeatBasis }) {
  const t = useTokens();
  const m = useMemo(() => heatmapMatrix(h, basis), [h, basis]);
  const option = useMemo(() => {
    const b = baseOption(t);
    const data = m.cells.filter((c) => c.value != null).map((c) => [c.hi, c.yi, c.value]);
    const periodOf = new Map(m.cells.map((c) => [`${c.hi}|${c.yi}`, c.period]));
    return {
      ...b,
      tooltip: {
        ...(b.tooltip as object), trigger: "item",
        formatter: (p: { data: [number, number, number] }) =>
          `Início em ${m.years[p.data[1]]}, ${horizonLabel(m.horizons[p.data[0]])}: <b>${pctNz(p.data[2], 1)}</b> a.a.${periodOf.get(`${p.data[0]}|${p.data[1]}`) ? `<br/>${periodOf.get(`${p.data[0]}|${p.data[1]}`)}` : ""}`,
      },
      grid: { left: 56, right: 16, top: 8, bottom: 56 },
      xAxis: { type: "category", data: m.horizons.map(horizonLabel), axisLabel: { color: t.textMuted }, axisLine: { show: false }, axisTick: { show: false }, splitArea: { show: false } },
      yAxis: { type: "category", data: m.years.map(String), inverse: true, axisLabel: { color: t.textMuted, fontFamily: "JetBrains Mono" }, axisLine: { show: false }, axisTick: { show: false } },
      visualMap: {
        min: -m.maxAbs, max: m.maxAbs, calculable: false, orient: "horizontal", left: "center", bottom: 4, itemHeight: 160, itemWidth: 10,
        text: [`+${pctNz(m.maxAbs, 0)}`, pctNz(-m.maxAbs, 0)], textStyle: { color: t.textMuted, fontSize: 11 },
        inRange: { color: [t.divNeg, t.divMid, t.divPos] },
      },
      series: [{
        type: "heatmap", data,
        label: { show: true, color: t.text, fontSize: 10.5, fontFamily: "JetBrains Mono", formatter: (p: { data: [number, number, number] }) => pctNz(p.data[2], 1) },
        itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 2 },
      }],
    };
  }, [m, t]);
  return <EChart option={option} height={Math.max(160, 34 * m.years.length + 90)}
    ariaLabel={`Mapa de calor do CAGR ${basis === "real" ? "real" : "nominal"} por ano de início e horizonte; a tabela abaixo traz os mesmos valores`} />;
}
