import type { Asset } from "../api/types";

/** Pure helpers for the correlation matrix heatmap (Risk tab). */

export const corrText = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? "—" : v.toFixed(2).replace("-0.00", "0.00").replace(".", ",");

type RGB = [number, number, number];
const WHITE: RGB = [255, 255, 255];
const POS: RGB = [29, 78, 216];   // +1: strong blue
const NEG: RGB = [220, 38, 38];   // -1: red (light/pink near 0)
const mix = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t)) as RGB;
const lum = (c: RGB): number => {
  const [r, g, b] = c.map((v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a: RGB, b: RGB): number => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
const DARK: RGB = [17, 24, 39];

/** Diverging scale: -1 red, 0 white, +1 blue; null → neutral gray. Text colour chosen for the best WCAG contrast. */
export function corrColor(v: number | null | undefined): { background: string; color: string } {
  if (v == null || !Number.isFinite(v)) return { background: "#e5e7eb", color: "#4b5563" };
  const x = Math.max(-1, Math.min(1, v));
  const bg = x >= 0 ? mix(WHITE, POS, x) : mix(WHITE, NEG, -x * 0.85);
  const text = contrast(bg, WHITE) >= contrast(bg, DARK) ? WHITE : DARK;
  return { background: `rgb(${bg.join(",")})`, color: `rgb(${text.join(",")})` };
}

/** "SYMBOL - Name" when the asset is known; the portfolio shows as given ("Carteira"). */
export function corrLabel(key: string, label: string, index: Map<string, Asset>): string {
  if (key === "portfolio") return "Carteira";
  const name = index.get(key)?.name ?? index.get(label)?.name;
  return name ? `${label} - ${name}` : label;
}

/** Tooltip for one cell. */
export function corrTitle(rowLabel: string, colLabel: string, v: number | null, n: number | null | undefined, minOverlap?: number): string {
  const obs = n != null ? `${n} observações em comum` : "";
  if (v == null) return `${rowLabel} × ${colLabel}: dados insuficientes${obs ? ` (${obs}${minOverlap ? `; mínimo ${minOverlap}` : ""})` : ""}`;
  return `${rowLabel} × ${colLabel}: ${corrText(v)}${obs ? ` (${obs})` : ""}`;
}

export const CORR_UNAVAILABLE = "Matriz de correlação indisponível para este backtest (calculada a partir desta versão; rode-o de novo).";
