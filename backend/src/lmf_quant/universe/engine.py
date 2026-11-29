"""Point-in-time universe selection (pure: pandas/NumPy in, membership out).

Temporal correctness
--------------------
Every criterion is a causal panel: its value at bar t uses bars up to and including t only
(rolling windows ending at t, prices forward-filled forward in time, point-in-time attributes
known from their ``valid_from``). Members are chosen on selection bars (first bar of each
period, see strategies.helpers.rebalance_mask) and kept until the next selection bar. The
engine trades a decision taken at the close of t on bar t+1 at the earliest, like any target.

Survivorship
------------
Candidates are whatever the caller supplies, delisted instruments included: an asset can only
be selected while it trades (a bar within ``stale_bars`` sessions), so a listed-later asset
enters when it starts trading and a delisted one leaves when it stops. Whether the candidate
list itself is free of survivorship bias depends on where it came from (reported by the runner).

Missing data
------------
An asset whose criterion value is not available on a selection date (not enough history, no
attribute imported, ...) is NOT eligible on that date; each exclusion is counted by reason. Under rules_v10 a value that is not a
finite number (a zero denominator, an overflow) is missing too: it never passes a filter and never ranks first.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.data import attribute_pit as ap
from lmf_quant.factors.config import FactorSpec, ScoreConfig
from lmf_quant.factors.scoring import cross_section_score
from lmf_quant.strategies.helpers import rebalance_mask
from lmf_quant.universe.config import STATIC, Filter, Ranking, UniverseConfig

MAX_LISTED = 50   # symbols listed per exclusion reason in the record (counts are always complete)
PRICE_CRITERIA = {"price", "adv", "presence", "history", "volatility", "momentum", "dividend_yield", "illiquidity",
                  "asset_class", "exchange", "currency", "country"}
ATTRIBUTE_CRITERIA = {"market_cap", "book_to_market", "roe"}      # derived from imported attributes


def universe_panel_keys(cfg: UniverseConfig) -> list[tuple]:
    """(criterion, window, skip) of every panel the universe reads."""
    keys = [(f.criterion, f.window, f.skip) for f in cfg.filters]
    r = cfg.ranking
    if r is not None:
        if r.criterion == "score":
            keys += [f.panel_key for f in r.score.factors]
            keys += [FactorSpec(name=n).panel_key for n in r.score.neutralize_against]
            if r.score.neutralize_groups:
                keys.append((r.score.neutralize_groups, None, 0))
        else:
            keys.append((r.criterion, r.window, r.skip))
    return keys


def universe_criteria(cfg: UniverseConfig) -> set[str]:
    return {k[0] for k in universe_panel_keys(cfg)}


def attribute_usage(cfg: UniverseConfig) -> tuple[set[str], set[str]]:
    """(names read as numbers, names read as categories) by a universe's criteria, derived criteria expanded to their inputs."""
    numeric = {f.criterion for f in cfg.filters if f.op not in ("in", "not_in")}
    text = {f.criterion for f in cfg.filters if f.op in ("in", "not_in")}
    r = cfg.ranking
    if r is not None:
        if r.criterion == "score":
            numeric |= {f.panel_key[0] for f in r.score.factors}
            numeric |= {FactorSpec(name=n).panel_key[0] for n in r.score.neutralize_against}
            if r.score.neutralize_groups:
                text.add(r.score.neutralize_groups)
        else:
            numeric.add(r.criterion)
    return numeric.union(*[ap.DERIVED_INPUTS[c] for c in numeric & set(ap.DERIVED_INPUTS)]), text


@dataclass
class UniverseInputs:
    index: pd.DatetimeIndex
    symbols: list[str]
    present: pd.DataFrame            # bool: the asset has a bar on that date
    traded_close: pd.DataFrame       # price actually traded that day (local currency), NaN without a bar
    fin_volume: pd.DataFrame         # traded price x volume in the base currency, NaN without a bar
    close: pd.DataFrame              # backtest price basis (base currency), NaN without a bar
    ppy: float
    static: dict[str, dict] = field(default_factory=dict)          # symbol -> {asset_class, exchange, ...}
    attributes: dict[str, pd.DataFrame] = field(default_factory=dict)  # name -> T x N point-in-time values
    membership: pd.DataFrame | None = None                          # bool T x N (membership universes)
    dividends: pd.DataFrame | None = None     # cash dividend per share with ex-date t (provider units), 0 / NaN
    provider_close: pd.DataFrame | None = None  # close in the same provider units as ``dividends``
    corporate_actions: dict[str, bool] = field(default_factory=dict)  # symbol -> provider supplies dividends
    # point-in-time series port (``data.service.PitSeriesPort``): ``code -> Series`` on ``index``, each value published
    # by the bar's decision instant (the run's availability rule) - the only door to scalar series for criteria
    series_source: Callable[[str], pd.Series] | None = None
    # bool T x N: bars whose VOLUME is DATA NOT AVAILABLE (history backfill before the primary's boundary, rules_v2) -
    # volume criteria are NaN on any window that contains one (never 0, never another source's volume basis)
    volume_unknown: pd.DataFrame | None = None
    # bool T x N (rules_v10): the candidate's delisted_at is before the date - it cannot be selected any more, however recent
    # its last bar (``stale_bars``). None: not applied (rules_v0..v9)
    delisted: pd.DataFrame | None = None
    # rules_v10: ``attributes`` are typed cell by cell (``data.attribute_pit``): numbers and categories are read apart, nothing is
    # converted. False: the panels and the reads of rules_v0..v9, unchanged
    typed_attributes: bool = False
    # rules_v10: a criterion value or a score that is not finite is missing (``Panels.get``, ``score_at``). False: as it was
    finite_only: bool = False
    # rules_v10: the values ``score_at`` left out of a z-score because they overflow it (``runner.warn_score_overflow``)
    overflow_rows: list[dict] = field(default_factory=list)


@dataclass
class UniverseResult:
    side: pd.DataFrame               # T x N in {-1, 0, 1}: short member, not a member, long member
    selections: list[dict]
    selection_bars: pd.Series        # bool: bars where membership was decided


class Panels:
    """Criterion panels, computed once per (criterion, window, skip)."""

    def __init__(self, inp: UniverseInputs):
        self.inp = inp
        self.history = inp.present.cumsum()
        self._cache: dict[tuple, pd.DataFrame] = {}

    def get(self, criterion: str, window: int | None = None, skip: int = 0) -> pd.DataFrame:
        key = (criterion, window, skip)
        if key not in self._cache:
            panel = self._compute(criterion, window, skip)
            self._cache[key] = _finite(panel) if self.inp.finite_only else panel
        return self._cache[key]

    def _attr(self, name: str) -> pd.DataFrame:
        """An imported attribute read as a number: rules_v10, the numbers of its typed panel (a text cell is NaN, never converted,
        never zero; named by ``runner._attributes_pit``); before, the column as it was."""
        if not self.inp.typed_attributes:
            return self.inp.attributes[name].astype(float)
        return self._memo(("number", name), lambda: ap.numeric_cells(self.inp.attributes[name]))

    def _memo(self, key: tuple, build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def _direct(self, c: str) -> bool:
        """rules_v10: a criterion that IS a typed attribute panel (a derived one is a float panel already)."""
        return self.inp.typed_attributes and c in self.inp.attributes and c not in ap.DERIVED_INPUTS

    def numeric(self, criterion: str, window: int | None = None, skip: int = 0) -> pd.DataFrame:
        """The panel as a reader of numbers sees it. rules_v0..v9: ``get``."""
        if not self._direct(criterion):
            return self.get(criterion, window, skip)
        return self._attr(criterion)

    def categorical(self, criterion: str) -> pd.DataFrame:
        """The panel as a reader of categories sees it. rules_v0..v9: ``get``."""
        if not self._direct(criterion):
            return self.get(criterion)
        return self._memo(("text", criterion), lambda: ap.text_cells(self.inp.attributes[criterion]))

    def incompatible(self, criterion: str, numeric: bool = True) -> pd.DataFrame | None:
        """bool T x N (rules_v10): the value known is of a type the criterion cannot read; None where that cannot happen. A derived
        criterion: no value, and a text cell among its inputs."""
        attrs = self.inp.attributes
        if not self.inp.typed_attributes:
            return None
        if criterion in ap.DERIVED_INPUTS:
            inputs = [n for n in sorted(ap.DERIVED_INPUTS[criterion]) if n in attrs]
            if not inputs:
                return None
            texts = [self._memo(("is_text", n), lambda n=n: ap.is_text(attrs[n])) for n in inputs]
            any_text = texts[0]
            for t in texts[1:]:
                any_text = any_text | t
            return any_text & self.get(criterion).isna()
        if criterion not in attrs:
            return None
        return (self._memo(("is_text", criterion), lambda: ap.is_text(attrs[criterion])) if numeric
                else self._memo(("is_number", criterion), lambda: ap.is_number(attrs[criterion])))

    def _unknown_in_window(self, w: int) -> pd.DataFrame:
        """True where the trailing ``w``-bar window contains a bar with unknown volume (``volume_unknown``)."""
        u = self.inp.volume_unknown.reindex(index=self.inp.index, columns=self.inp.symbols, fill_value=False)
        return u.astype(float).rolling(w, min_periods=1).max().fillna(0.0) > 0

    def _compute(self, c: str, w: int | None, skip: int) -> pd.DataFrame:
        inp = self.inp
        if c == "price":
            return inp.traded_close.ffill()
        if c == "history":
            return self.history.astype(float)
        if c == "adv":
            v = inp.fin_volume.fillna(0.0).rolling(w, min_periods=w).mean()
            v = v.where(self.history >= w)
            if inp.volume_unknown is not None:
                v = v.where(~self._unknown_in_window(w))
            return v
        if c == "presence":
            return inp.present.astype(float).rolling(w, min_periods=w).mean().where(self.history >= 1)
        if c == "volatility":
            r = inp.close.ffill().pct_change(fill_method=None)
            return (r.rolling(w, min_periods=w).std(ddof=1) * math.sqrt(inp.ppy)).where(self.history >= w + 1)
        if c == "momentum":
            px = inp.close.ffill()
            return (px.shift(skip) / px.shift(w) - 1.0).where(self.history >= w + 1)
        if c == "dividend_yield":   # trailing cash dividends / price, both in provider units
            if inp.dividends is None or inp.provider_close is None:
                return pd.DataFrame(np.nan, index=inp.index, columns=inp.symbols)
            divs = inp.dividends.fillna(0.0).rolling(w, min_periods=w).sum()
            dy = (divs / inp.provider_close.ffill()).where(self.history >= w)
            no_ca = [s for s in inp.symbols if not inp.corporate_actions.get(s, False)]
            dy[no_ca] = np.nan      # a source without corporate actions says nothing about dividends
            return dy
        if c == "illiquidity":      # Amihud (2002): mean |r| / financial volume over days with volume
            r = inp.close.ffill().pct_change(fill_method=None).abs()
            vol = inp.fin_volume.where(inp.fin_volume > 0)
            ratio = r / vol
            valid = ratio.notna().astype(float).rolling(w, min_periods=w).sum()
            amihud = ratio.rolling(w, min_periods=1).mean() * 1e6          # per million of volume
            out = amihud.where((valid >= w / 2) & (self.history >= w + 1))
            if inp.volume_unknown is not None:
                out = out.where(~self._unknown_in_window(w))
            return out
        if c == "book_to_market":
            if "book_equity" not in inp.attributes:
                return pd.DataFrame(np.nan, index=inp.index, columns=inp.symbols)
            be = self._attr("book_equity")
            mc = self.get("market_cap")
            return (be / mc).where(mc > 0)
        if c == "roe":
            if "net_income" in inp.attributes and "book_equity" in inp.attributes:
                be = self._attr("book_equity")
                roe = self._attr("net_income") / be.where(be > 0)
                if "roe" in inp.attributes:
                    roe = roe.fillna(self._attr("roe"))
                return roe
            if "roe" in inp.attributes:
                return self._attr("roe")
            return pd.DataFrame(np.nan, index=inp.index, columns=inp.symbols)
        if c == "market_cap":
            if "market_cap" in inp.attributes:
                mc = self._attr("market_cap")
                if "shares_outstanding" in inp.attributes:
                    mc = mc.fillna(self._attr("shares_outstanding") * self.get("price"))
                return mc
            if "shares_outstanding" in inp.attributes:
                return self._attr("shares_outstanding") * self.get("price")
            return pd.DataFrame(np.nan, index=inp.index, columns=inp.symbols)
        if c in STATIC:
            if c in inp.attributes:   # a point-in-time T x N panel given by the caller (asset_class, B3.2.1)
                return inp.attributes[c]
            row = {s: (inp.static.get(s, {}).get(c) or None) for s in inp.symbols}
            return pd.DataFrame([row] * len(inp.index), index=inp.index, columns=inp.symbols)
        if c in inp.attributes:
            return inp.attributes[c]
        return pd.DataFrame(np.nan, index=inp.index, columns=inp.symbols)   # attribute never imported


def _finite(values):
    """NaN where a float panel or series holds inf / -inf. A typed attribute panel or a category panel (object) never holds one."""
    array = values.to_numpy()
    return values.where(np.isfinite(array)) if array.dtype.kind == "f" else values


def _passes(f: Filter, values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(pass, missing) for one filter on one date."""
    missing = values.isna() | values.map(lambda v: v is None or v == "")
    if f.op in ("in", "not_in"):
        allowed = {str(x).upper() for x in f.value}
        hit = values.map(lambda v: str(v).upper() in allowed if v is not None and v == v else False)
        ok = hit if f.op == "in" else ~hit
    else:
        num = pd.to_numeric(values, errors="coerce")
        ok = {">=": num >= f.value, "<=": num <= f.value, ">": num > f.value, "<": num < f.value}[f.op]
    return ok & ~missing, missing


def _slice(r: Ranking, values: pd.Series) -> tuple[list[str], list[str]]:
    """(long members, short members) from ranked values (NaN already removed)."""
    order = sorted(values.index, key=lambda s: ((-values[s]) if r.descending else values[s], s))
    n = len(order)
    if n == 0:
        return [], []
    if r.select == "top":
        return order[: r.n], []
    if r.select == "bottom":
        return order[-r.n:], []
    groups = [int(i * r.quantiles // n) + 1 for i in range(n)]     # 1 = first in rank order
    if r.select == "quantile":
        return [s for s, g in zip(order, groups, strict=True) if g == r.quantile], []
    return ([s for s, g in zip(order, groups, strict=True) if g == 1],
            [s for s, g in zip(order, groups, strict=True) if g == r.quantiles])


def score_at(cfg: ScoreConfig, panels: Panels, pos: int, symbols: list[str]) -> tuple[pd.Series, dict]:
    """Multi-factor score over ``symbols`` on bar ``pos`` (see factors/scoring.py)."""
    raw = {f.name: panels.numeric(*f.panel_key).iloc[pos].reindex(symbols) for f in cfg.factors}
    against = {n: panels.numeric(*FactorSpec(name=n).panel_key).iloc[pos].reindex(symbols)
               for n in cfg.neutralize_against}
    groups = panels.categorical(cfg.neutralize_groups).iloc[pos].reindex(symbols) if cfg.neutralize_groups else None
    if not panels.inp.finite_only:
        return cross_section_score(cfg, raw, groups, against)
    overflow: dict[str, list] = {}
    score, exposures = cross_section_score(cfg, raw, groups, against, overflow)
    day = panels.inp.index[pos].date().isoformat()
    for factor, labels in overflow.items():
        source = raw.get(factor, against.get(factor))
        panels.inp.overflow_rows += [{"symbol": s, "factor": factor, "date": day, "value": str(float(source[s]))} for s in labels]
    return _finite(score), {name: _finite(z) for name, z in exposures.items()}


def _ranking_incompatible(r: Ranking, panels: Panels, pos: int, symbols: list[str]) -> pd.Series:
    """rules_v10: the candidates of a ranking whose value - or a value of its score - is of a type the criterion cannot read."""
    if r.criterion != "score":
        masks = [panels.incompatible(r.criterion)]
    else:
        masks = [panels.incompatible(f.panel_key[0]) for f in r.score.factors]
        masks += [panels.incompatible(FactorSpec(name=n).panel_key[0]) for n in r.score.neutralize_against]
        if r.score.neutralize_groups:
            masks.append(panels.incompatible(r.score.neutralize_groups, numeric=False))
    out = pd.Series(False, index=symbols)
    for m in masks:
        if m is not None:
            out |= m.iloc[pos].reindex(symbols).astype(bool)
    return out


def _drop(mask: pd.Series, reason: str, alive: pd.Series, excluded: dict[str, list[str]]) -> pd.Series:
    """Remove ``mask`` from the alive set, recording who was removed and why."""
    gone = alive & mask
    if gone.any():
        excluded.setdefault(reason, []).extend(gone[gone].index.tolist())
    return alive & ~mask


def trading_panel(cfg: UniverseConfig, present: pd.DataFrame) -> pd.DataFrame:
    """bool T x N: the candidate has a bar within ``stale_bars`` sessions, the first condition of a selection."""
    return present.astype(float).rolling(cfg.stale_bars, min_periods=1).max().fillna(0).astype(bool)


def select(cfg: UniverseConfig, inp: UniverseInputs) -> UniverseResult:
    panels = Panels(inp)
    idx, syms = inp.index, inp.symbols
    trading = trading_panel(cfg, inp.present)
    bars = rebalance_mask(idx, cfg.rebalance)
    side = pd.DataFrame(np.nan, index=idx, columns=syms)
    selections = []
    for pos in np.flatnonzero(bars.to_numpy()):
        t = idx[pos]
        excluded: dict[str, list[str]] = {}
        alive = pd.Series(True, index=syms)
        alive = _drop(~trading.iloc[pos], "not trading", alive, excluded)
        if inp.delisted is not None:
            alive = _drop(inp.delisted.iloc[pos], "delisted", alive, excluded)
        if inp.membership is not None:
            alive = _drop(~inp.membership.iloc[pos].astype(bool), "not a member of the set", alive, excluded)
        for f in cfg.filters:
            values = panels.get(f.criterion, f.window, f.skip).iloc[pos]
            bad = panels.incompatible(f.criterion, numeric=f.op not in ("in", "not_in"))
            if bad is not None:         # rules_v10: not eligible, and said so; never compared after a conversion
                alive = _drop(bad.iloc[pos], f"{ap.INCOMPATIBLE_REASON}: {f.criterion}", alive, excluded)
                values = values.where(~bad.iloc[pos])
            ok, missing = _passes(f, values)
            alive = _drop(missing, f"no data: {f.criterion}", alive, excluded)
            alive = _drop(~ok & ~missing, f"filter {f.criterion} {f.op} {f.value}", alive, excluded)
        longs, shorts = alive[alive].index.tolist(), []
        if cfg.ranking is not None and longs:
            r = cfg.ranking
            if r.criterion == "score":
                vals = score_at(r.score, panels, pos, longs)[0]
            else:
                vals = pd.to_numeric(panels.numeric(r.criterion, r.window, r.skip).iloc[pos][longs], errors="coerce")
            if inp.typed_attributes:
                alive = _drop(vals.isna().reindex(syms, fill_value=False) & _ranking_incompatible(r, panels, pos, syms),
                              f"{ap.INCOMPATIBLE_REASON}: {r.criterion} (ranking)", alive, excluded)
            alive = _drop(vals.isna().reindex(syms, fill_value=False), f"no data: {r.criterion} (ranking)",
                          alive, excluded)
            longs, shorts = _slice(r, vals.dropna())
        row = pd.Series(0.0, index=syms)
        row[longs] = 1.0
        row[shorts] = -1.0
        side.iloc[pos] = row
        selections.append({
            "date": t.isoformat(), "members": sorted(longs), "short_members": sorted(shorts),
            "eligible": int(alive.sum()), "candidates": len(syms),
            "excluded": {k: {"count": len(v), "symbols": sorted(v)[:MAX_LISTED]} for k, v in excluded.items()},
        })
    return UniverseResult(side.ffill().fillna(0.0), selections, bars)


def effective_selection_bars(cfg: UniverseConfig, index: pd.DatetimeIndex, start) -> np.ndarray:
    """bool per bar: the selections that reach the run - those in the period and the last one of the warm-up, whose members are
    carried into it; earlier warm-up selections decide nothing (B4 F0.3: attributes are read on selection bars only)."""
    bars = rebalance_mask(index, cfg.rebalance).to_numpy()
    in_period = np.asarray(index >= pd.Timestamp(start, tz="UTC"))
    out = bars & in_period
    before = np.flatnonzero(bars & ~in_period)
    if len(before):
        out[before[-1]] = True
    return out


def _dates(index: pd.DatetimeIndex) -> np.ndarray:
    return np.array([t.date() for t in index])


def attribute_panels(rows: dict[str, pd.DataFrame], index: pd.DatetimeIndex,
                     symbols: list[str]) -> dict[str, pd.DataFrame]:
    """{attribute: T x N} with the value known at each bar (last row with valid_from <= date)."""
    days = np.array(_dates(index), dtype="datetime64[D]")
    names = sorted({a for df in rows.values() for a in df["attribute"]})
    out = {}
    for name in names:
        cols, numeric_all = {}, True
        for s, df in rows.items():
            d = df[df["attribute"] == name].sort_values("valid_from")
            if d.empty:
                continue
            since = np.array(pd.to_datetime(d["valid_from"]).dt.date.to_numpy(), dtype="datetime64[D]")
            pos = np.searchsorted(since, days, side="right") - 1          # last row known on each day
            numeric = bool(d["value_num"].notna().all())
            numeric_all &= numeric
            vals = (d["value_num"].astype(float).to_numpy() if numeric else d["value_text"].to_numpy(dtype=object))
            col = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan if numeric else None)
            cols[s] = col
        panel = pd.DataFrame(cols, index=index).reindex(columns=symbols)
        out[name] = panel.astype(float) if numeric_all else panel.astype(object)
    return out


def membership_panel(rows: pd.DataFrame, index: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    """bool T x N: member on the dates within [start_date, end_date] (end inclusive, '' = open)."""
    days = _dates(index)
    out = pd.DataFrame(False, index=index, columns=symbols)
    for _, r in rows.iterrows():
        if r["symbol"] not in out.columns:
            continue
        start = pd.Timestamp(r["start_date"]).date()
        end = pd.Timestamp(r["end_date"]).date() if r["end_date"] else None
        m = (days >= start) & ((days <= end) if end else True)
        out[r["symbol"]] = out[r["symbol"]] | m
    return out
