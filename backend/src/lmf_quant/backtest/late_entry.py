"""Late entry of assets whose data start after the beginning of the backtest (execution rule, versioned).

Decision 2026-10-15 (docs/BACKTEST_METHODOLOGY.md, "Entrada tardia de ativos"). The rule is part of the run's
versioned EXECUTION RULES (``backtest.execution_rules``: ``rules_v0`` -> ``cash_v0``, ``rules_v1`` ->
``renormalize_v1``), recorded in ``data_snapshot.execution_rules``; what the rule did in a run is recorded in
``data_snapshot.late_entry``.

``cash_v0`` (legacy, engine <= 0.7.0; every run recorded without the rule): an asset whose provider cannot serve the
requested window (e.g. Alpaca feed iex before 2020-07-27) or with no bar in the window stops the run (a universe
candidate without bars is left out); an asset that starts trading inside the period keeps its slot of the sizing in
CASH until its first bar (strategy sizing 1/N over every asset; allocators over every asset with the windows they
happen to have).

``renormalize_v1`` (new runs since engine 0.8.0):
* loading: an asset the provider serves only from a later date (``DataUnavailableError.coverage_start``) is loaded
  from that date; an asset with NO bar in the period is left out with the STRONG warning ``asset_no_data_in_period``
  (the run fails only when no asset is left);
* an asset is INVESTABLE at bar t once it has ``max(warm-up, 1)`` bars of its OWN up to t (its first bar is known at
  that bar's close: no look-ahead; the strategy / allocator warm-up is completed on its own history). The count
  includes the own bars of a short pad just before the load start (``prior_pad``: information older than the run),
  so a listing that already traded is investable from its first bar in the period even after a holiday. Strictly
  causal: the mask at t depends on no date after t (a truncated run gives the prefix of the full run's targets);
* estimators (inverse_vol, risk_parity, vol_target, optimizers) include an asset at a rebalance only with a complete
  window of its own (``lookback + 1`` prices in the loaded data) - ``Allocator.budgets(available=...)``;
* before a late asset is investable it has weight 0 and its share is RENORMALIZED among the investable assets:
  strategy sizing 1/N becomes 1/N_t (N_t = investable assets; held between the strategy's own rebalances when it
  has a ``rebalance`` parameter); allocators allocate among the investable assets at each rebalance bar
  (fixed_weight rescaled to the configured total) and the late asset enters at the NEXT scheduled rebalance after it
  becomes investable - never mid-period. Strategies with their own sizing (DUAL_MOMENTUM slots, FUNDAMENTAL_FILTER)
  keep it, over the investable assets;
* the stable warning ``late_data_start`` lists each late asset with its first bar, the date it becomes investable,
  the provider coverage limit when the request was clamped, and whether the listing date (listed_at) is earlier -
  the SOURCE starts after the listing, it is not an IPO.
"""

from __future__ import annotations

import pandas as pd

CASH_V0 = "cash_v0"
RENORMALIZE_V1 = "renormalize_v1"


def own_bar_counts(own_index: pd.DatetimeIndex, full_index: pd.DatetimeIndex) -> pd.Series:
    """Number of the asset's OWN bars up to and including each bar of ``full_index`` (causal)."""
    present = pd.Series(1, index=own_index).reindex(full_index, fill_value=0)
    return present.cumsum()


def investable_mask(own_indexes: dict[str, pd.DatetimeIndex], full_index: pd.DatetimeIndex, need: int,
                    first_trading: pd.Timestamp, prior_bars: dict[str, int] | None = None,
                    ) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """(T x N bool mask, {late symbol: first investable bar}). STRICTLY CAUSAL (audit RT4 M-1): a symbol is
    investable at t when it has at least ``max(need, 1)`` own bars up to t - its loaded bars up to t plus
    ``prior_bars[sym]``, the own bars it had in the short window just before the load start (``PRIOR_PAD``,
    information older than every t of the run). Nothing depends on a date after t: the mask of a truncated run is
    the prefix of the full run's (no tolerance on a future first-investable date).

    "Late" (record / warning only, never an input of the mask): not investable on ``first_trading``; its first
    investable bar is reported (NaT when never investable in the run)."""
    need = max(int(need), 1)
    prior_bars = prior_bars or {}
    cols, late = {}, {}
    for sym, idx in own_indexes.items():
        ok = (own_bar_counts(idx, full_index) + int(prior_bars.get(sym, 0))) >= need
        cols[sym] = ok
        head = ok.loc[:first_trading]
        if head.empty or not bool(head.iloc[-1]):
            late[sym] = ok.idxmax() if bool(ok.any()) else pd.NaT
    mask = pd.DataFrame(cols, index=full_index)[list(own_indexes)]
    return mask, late


def hold_mask(mask: pd.DataFrame, freq: str | None) -> pd.DataFrame:
    """The mask read only on the first bar of each rebalance period (``strategies.helpers.rebalance_mask``) and
    held until the next: an asset that becomes investable mid-period enters at the next rebalance."""
    from lmf_quant.strategies.helpers import hold_between_rebalances

    if freq not in ("W", "M", "Q"):
        return mask
    return hold_between_rebalances(mask.astype(float), freq).fillna(0.0).astype(bool)


def renormalized_positions(strategy, signals: pd.DataFrame, investable: pd.DataFrame) -> pd.DataFrame:
    """Target weights of a strategy's OWN sizing under ``renormalize_v1``: signals of non-investable assets are 0;
    the default 1/N sizing (``Strategy.generate_positions``) divides by the investable count N_t; a strategy with its
    own sizing keeps it (over the gated signals)."""
    from lmf_quant.strategies.base import Strategy

    freq = getattr(getattr(strategy, "params", None), "rebalance", None)
    held = hold_mask(investable, freq)
    gated = signals.where(held, 0.0)
    if type(strategy).generate_positions is Strategy.generate_positions:
        n_t = held.sum(axis=1).clip(lower=1).astype(float)
        return gated.clip(-1.0, 1.0).div(n_t, axis=0)
    return strategy.generate_positions(gated)


def prior_pad(per_bar_days: int) -> int:
    """Calendar days read just before the load start to count the own bars an asset ALREADY had (``prior_bars``):
    a listing that traded before the period is investable from its first bar in the period even when that bar falls
    after a holiday of its market (10 days of daily bars, two bars of weekly / monthly bars). The bars of this pad are
    only counted - they never enter the run's data."""
    return max(10, 2 * int(per_bar_days))


def late_records(late: dict[str, pd.Timestamp], own_indexes: dict[str, pd.DatetimeIndex]) -> dict[str, dict]:
    return {s: {"first_bar": own_indexes[s][0].isoformat() if len(own_indexes[s]) else None,
                "investable_from": None if pd.isna(t) else pd.Timestamp(t).isoformat()}
            for s, t in sorted(late.items())}


__all__ = ["CASH_V0", "RENORMALIZE_V1", "investable_mask", "hold_mask", "renormalized_positions", "prior_pad",
           "late_records", "own_bar_counts", "study_warning"]


def study_warning(late_entry: dict | None, where: str) -> dict | None:
    """Stable warning ``late_entry_in_study`` of a study run (a sensitivity grid, a walk-forward fold): which assets a
    run left out (no data in its window) and which entered late - from the run's ``data_snapshot.late_entry``. None
    when nothing of the kind happened."""
    from lmf_quant.diagnostics.checks import msg

    if not late_entry:
        return None
    excluded = sorted(late_entry.get("excluded_assets") or {})
    late = {s: (r.get("investable_from") or "never")[:10] for s, r in (late_entry.get("late_assets") or {}).items()
            if s not in excluded}
    if not excluded and not late:
        return None
    parts = []
    if excluded:
        parts.append(f"left out (no data in the window): {', '.join(excluded)}")
    if late:
        parts.append("late entry (investable from): " + ", ".join(f"{s} {d}" for s, d in sorted(late.items())))
    return msg("warning", "late_entry_in_study", f"{where}: {'; '.join(parts)} (late-entry rule {RENORMALIZE_V1}).")
