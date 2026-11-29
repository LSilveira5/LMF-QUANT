import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Asset } from "../api/types";
import { listingKeys } from "../lib/assetSearch";
import { assetCategory, categoryLabel, venueLabel } from "../lib/assetFilters";
import { syntheticOf, syntheticTitle } from "../lib/synthetic";

/** Listing key (as used in backtest configs and results: ticker or TICKER:MIC) → asset. Shares the ["assets"]
 * query of the study form, so no extra request when the form is on screen. */
export function useAssetIndex(): Map<string, Asset> {
  const assets = useQuery({ queryKey: ["assets"], queryFn: api.assets, staleTime: 5 * 60_000 });
  return useMemo(() => {
    const list = assets.data ?? [];
    const keys = listingKeys(list);
    const m = new Map<string, Asset>();
    for (const a of list) m.set(keys.get(a)!, a);
    for (const a of list) if (!m.has(a.symbol)) m.set(a.symbol, a);
    return m;
  }, [assets.data]);
}

export function assetDescription(key: string, a: Asset | undefined): string {
  if (!a) return key;
  const syn = syntheticOf(a);
  if (syn) return syntheticTitle(key, syn);
  return `${a.name ?? a.provider_symbol ?? key} · ${categoryLabel(assetCategory(a))} · ${venueLabel(a.exchange)} (${a.exchange}) · ${a.currency}`;
}

/** Ticker as the dominant identifier; venue and currency as a quiet subtitle that keeps listings apart;
 * full name in the tooltip and for screen readers. Unknown keys (cash, costs, factors) show as given. */
export function AssetLabel({ k, index, display }: { k: string; index: Map<string, Asset>; display?: string }) {
  const a = index.get(k);
  const ticker = display ?? (k.includes(":") ? k.split(":")[0] : k);
  if (!a) return <span className="mono">{display ?? k}</span>;
  return (
    <span className="inline-flex flex-col leading-tight" title={assetDescription(k, a)}>
      <span className="mono font-semibold">{ticker}</span>
      <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
        {syntheticOf(a) ? `${syntheticOf(a)!.rate_label} · sintético` : `${venueLabel(a.exchange)} · ${a.currency}`}
        <span className="sr-only"> — {a.name ?? ""}</span>
      </span>
    </span>
  );
}
