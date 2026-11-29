// B4.2c — run form: "Limite de participação no volume" (config.liquidity). One field; the lookback appears only once a cap is filled.
import { useEffect, useState } from "react";
import {
  LIQUIDITY_HINT, LIQUIDITY_LABEL, LOOKBACK_LABEL, DEFAULT_ADV_LOOKBACK, MAX_ADV_LOOKBACK, MIN_ADV_LOOKBACK,
  cleanLiquidity, inputsOfLiquidity, liquidityFromInputs, liquidityProblems, liquidityUnavailable, sameLiquidity, withLiquidity, type Liquidity,
} from "../lib/liquidity";

export function LiquidityField({ value, frequency, unavailable, onChange }: {
  value: Liquidity | null | undefined; frequency: string;
  /** One-line reason when the cap cannot be used here (non-daily frequency, ...): the inputs are disabled and say why. */
  unavailable: string | null;
  /** null = unset (the caller removes the key). */
  onChange: (l: Liquidity | null) => void;
}) {
  const init = inputsOfLiquidity(value);
  const [cap, setCap] = useState(init.cap);
  const [look, setLook] = useState(init.lookback);
  // an opened / reset configuration replaces what is typed
  useEffect(() => {
    if (sameLiquidity(liquidityFromInputs(cap, look), value ?? null)) return;
    const next = inputsOfLiquidity(value);
    setCap(next.cap); setLook(next.lookback);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  const edit = (c: string, l: string) => { setCap(c); setLook(l); onChange(liquidityFromInputs(c, l)); };
  const problems = unavailable ? [] : liquidityProblems({ liquidity: liquidityFromInputs(cap, look), frequency });
  const filled = cap.trim() !== "";
  const id = "liquidity-problems";
  return (
    <div className="space-y-2">
      <label className="block">
        <span className="label">{LIQUIDITY_LABEL}</span>
        <div className="mt-1">
          <input className="field" type="text" inputMode="decimal" placeholder="sem limite" value={cap} disabled={!!unavailable}
            aria-invalid={problems.length > 0} aria-describedby={`${id} liquidity-hint`}
            onChange={(e) => edit(e.target.value, look)} />
        </div>
      </label>
      {filled && !unavailable && (
        <label className="block">
          <span className="label">{LOOKBACK_LABEL}</span>
          <div className="mt-1">
            <input className="field" type="number" step={1} min={MIN_ADV_LOOKBACK} max={MAX_ADV_LOOKBACK} placeholder={String(DEFAULT_ADV_LOOKBACK)}
              value={look} onChange={(e) => edit(cap, e.target.value)} aria-describedby={id} />
          </div>
        </label>
      )}
      <span id="liquidity-hint" className="block text-xs" style={{ color: "var(--text-muted)" }}>{unavailable ?? LIQUIDITY_HINT}</span>
      <ul id={id} className="text-xs" aria-live="polite" style={{ color: "var(--bad)" }}>
        {problems.map((p) => <li key={p}>{p}</li>)}
      </ul>
    </div>
  );
}

/** Studies built from a saved backtest (sensitivity, walk-forward, experiments): the base run's cap can be changed for the study.
 * `apply` puts the chosen cap into the study's config (key absent when unset or not allowed); `problems` keep the submit disabled. */
export function useLiquidityOverride(base: { id: string; config: { liquidity?: Liquidity | null; frequency: string } } | undefined) {
  const [liq, setLiq] = useState<Liquidity | null>(null);
  const baseId = base?.id;
  useEffect(() => { setLiq(base?.config.liquidity ?? null); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [baseId]);
  const frequency = base?.config.frequency ?? "1d";
  const unavailable = liquidityUnavailable({ frequency });
  const problems = unavailable ? [] : liquidityProblems({ liquidity: liq, frequency });
  const ui = base ? <LiquidityField value={liq} frequency={frequency} unavailable={unavailable} onChange={setLiq} /> : null;
  const apply = <T extends { liquidity?: Liquidity | null; frequency: string }>(cfg: T): T => cleanLiquidity(withLiquidity(cfg, liq));
  return { ui, apply, problems };
}
