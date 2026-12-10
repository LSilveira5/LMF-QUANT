import { useMemo } from "react";
import type { FrontierResult } from "../../lib/frontier";
import { pct } from "../../lib/format";
import { EChart, baseOption, useTokens } from "./EChart";

const pctAxis = { formatter: (v: number) => `${(v * 100).toFixed(1)}%` };

/** Risk x return: the frontier (line), the items on their own (hollow dots) and the chosen portfolio (filled dot). */
export function FrontierChart({ data, selected }: { data: FrontierResult; selected: number }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const pts = data.frontier.points;
    const chosen = pts[selected];
    const tip = (p: { seriesName: string; data: [number, number, string?] }) =>
      `${p.data[2] ?? p.seriesName}<br/>Risco ${pct(p.data[0])} · Retorno ${pct(p.data[1])}`;
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item", formatter: tip },
      legend: { ...(b.legend as object), data: ["Fronteira", "Itens isolados", "Carteira escolhida"] },
      xAxis: { ...(b.xAxis as object), type: "value", scale: true, name: "Risco (volatilidade anual)", nameLocation: "middle", nameGap: 28,
        axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis }, splitLine: { lineStyle: { color: t.grid } } },
      yAxis: { ...(b.yAxis as object), type: "value", scale: true, name: data.return_mode === "excess" ? "Retorno em excesso (a.a.)" : "Retorno (a.a.)",
        axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, ...pctAxis } },
      grid: { ...(b.grid as object), bottom: 48 },
      series: [
        { name: "Fronteira", type: "line", data: pts.map((p, i) => [p.risk, p.return, `Ponto ${i + 1}`]), symbolSize: 6, smooth: false,
          lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 } },
        { name: "Itens isolados", type: "scatter", symbolSize: 9, data: data.items.map((i) => [i.volatility, i.mean, i.code]),
          itemStyle: { color: t.surface, borderColor: t.s2, borderWidth: 2 },
          label: { show: data.items.length <= 12, position: "right", color: t.textSecondary, fontSize: 10, formatter: (p: { data: [number, number, string] }) => p.data[2] } },
        { name: "Carteira escolhida", type: "scatter", symbolSize: 15, z: 5, data: chosen ? [[chosen.risk, chosen.return, `Ponto ${selected + 1}`]] : [],
          itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 3 } },
      ],
    };
  }, [data, selected, t]);
  return <EChart option={option} height={360} ariaLabel="Fronteira eficiente: risco versus retorno das carteiras ótimas e dos itens isolados" />;
}
