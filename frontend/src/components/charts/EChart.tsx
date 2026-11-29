import { Component, useEffect, useRef, useState, type ReactNode } from "react";
import * as echarts from "echarts/core";
import { BarChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import {
  DataZoomComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsCoreOption } from "echarts/core";

echarts.use([
  LineChart, BarChart, HeatmapChart, ScatterChart, GridComponent, TooltipComponent, LegendComponent,
  DataZoomComponent, VisualMapComponent, MarkLineComponent, MarkAreaComponent, CanvasRenderer,
]);

export interface Tokens {
  surface: string; surface2: string; border: string; grid: string;
  text: string; textSecondary: string; textMuted: string;
  s1: string; s2: string; divNeg: string; divMid: string; divPos: string;
  cats: string[];  // categorical slots 1..8, fixed order
}

function readTokens(): Tokens {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string) => cs.getPropertyValue(n).trim();
  return {
    surface: v("--surface-1"), surface2: v("--surface-2"), border: v("--border"), grid: v("--grid"),
    text: v("--text-primary"), textSecondary: v("--text-secondary"), textMuted: v("--text-muted"),
    s1: v("--series-1"), s2: v("--series-2"), divNeg: v("--div-neg"), divMid: v("--div-mid"), divPos: v("--div-pos"),
    cats: Array.from({ length: 8 }, (_, i) => v(`--cat-${i + 1}`)),
  };
}

/** Theme tokens that update when the OS / app theme changes. */
export function useTokens(): Tokens {
  const [tokens, setTokens] = useState<Tokens>(readTokens);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const update = () => setTokens(readTokens());
    mq.addEventListener("change", update);
    const obs = new MutationObserver(update);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => { mq.removeEventListener("change", update); obs.disconnect(); };
  }, []);
  return tokens;
}

/** Shared axis/tooltip styling: recessive grid and axes, text in text tokens. */
export function baseOption(t: Tokens): EChartsCoreOption {
  const axisCommon = {
    axisLine: { lineStyle: { color: t.border } },
    axisTick: { show: false },
    axisLabel: { color: t.textMuted, fontFamily: "JetBrains Mono", fontSize: 11 },
    splitLine: { lineStyle: { color: t.grid } },
  };
  return {
    animation: false,
    textStyle: { fontFamily: "Inter", color: t.textSecondary },
    grid: { left: 64, right: 20, top: 36, bottom: 56 },
    xAxis: { ...axisCommon, splitLine: { show: false } },
    yAxis: { ...axisCommon, scale: true },
    tooltip: {
      trigger: "axis",
      backgroundColor: t.surface,
      borderColor: t.border,
      textStyle: { color: t.text, fontFamily: "JetBrains Mono", fontSize: 12 },
      axisPointer: { type: "line", lineStyle: { color: t.textMuted, type: "dashed" } },
    },
    // Off by default: a single series is named by the panel title. Charts with >= 2 series enable it.
    legend: { show: false, top: 4, left: 0, textStyle: { color: t.textSecondary }, icon: "roundRect", itemWidth: 14, itemHeight: 4 },
  };
}

/** Keeps one broken chart from taking down the whole page. */
class ChartBoundary extends Component<{ children: ReactNode; height: number }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  render() {
    if (this.state.error) {
      return (
        <div role="alert" style={{ height: this.props.height, color: "var(--bad)" }} className="text-xs p-3">
          Falha ao desenhar o gráfico: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

export function EChart(props: { option: EChartsCoreOption; height?: number; ariaLabel: string }) {
  return <ChartBoundary height={props.height ?? 320}><EChartInner {...props} /></ChartBoundary>;
}

function EChartInner({ option, height = 320, ariaLabel }: { option: EChartsCoreOption; height?: number; ariaLabel: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    chart.current = echarts.init(ref.current);
    const ro = new ResizeObserver(() => chart.current?.resize());
    ro.observe(ref.current);
    return () => { ro.disconnect(); chart.current?.dispose(); chart.current = null; };
  }, []);

  useEffect(() => {
    chart.current?.setOption(option, { notMerge: true });
  }, [option]);

  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ width: "100%", height }} />;
}
