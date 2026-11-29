"""Fundamentals as seen by a strategy (phase C, block 17): ``MarketData.fundamentals``.

A strategy computes its signal for bar t at the close of t, so it may only ask for values known on t's date:

    view.get_normalized_metric("PETR3:BVMF", "roic", as_of)       -> NormalizedMetric
    view.get_valuation_multiple("PETR3:BVMF", "ev_ebitda", as_of) -> ValuationMetric
    view.value(symbol, metric, as_of)                              -> float | None (None = DATA NOT AVAILABLE)

Guards against cross-domain look-ahead:
* every call requires ``as_of``, and the values come from ``pit.select_as_of`` (fundamentals available on
  ``as_of``) and from the listing's last close on or before ``as_of``;
* ``as_of`` may not be after ``max_as_of`` - the last bar the strategy was given. ``truncate`` (walk-forward
  folds, ``MarketData.truncate``) lowers it, so a fold can never read a later date;
* every value used is logged (``used``): the backtest records this "photo" in its data snapshot and in the
  dataset snapshot, and a replay must obtain the same values.

Normalized metrics only change when a filing becomes available: results are cached per (symbol, metric,
basis, set of available filings), which is exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.normalization import METRICS, NormalizedMetric, normalized
from lmf_quant.fundamentals.pit import _check_as_of
from lmf_quant.fundamentals.valuation import VALUATION_METRICS, ListingPrices, ValuationMetric, valuation


def _sources(components: list[dict]) -> list[str]:
    return sorted({f"{c.get('regulator')}:{c.get('source_document')}" for c in components if c.get("source_document")}
                  | {f"price:{c.get('source')}:{c.get('date')}" for c in components if c.get("part") == "price"})


@dataclass
class FundamentalsView:
    companies: dict[str, dict | None]                 # symbol -> issuer (company_of) or None
    facts: dict[int, pd.DataFrame]                    # company_id -> facts (full stored history)
    listings: dict[str, ListingPrices]                # symbol -> prices for valuation
    max_as_of: date | None = None
    used: dict = field(default_factory=dict)          # (symbol, metric, basis, as_of) -> summary
    _cache: dict = field(default_factory=dict, repr=False)
    _avail: dict = field(default_factory=dict, repr=False)

    # --- guards -----------------------------------------------------------------------------------
    def _check(self, symbol: str, as_of) -> date:
        as_of = _check_as_of(as_of)
        if self.max_as_of is not None and as_of > self.max_as_of:
            raise ValidationError(f"Look-ahead refused: fundamentals asked on {as_of}, after the last bar available "
                                  f"to the strategy ({self.max_as_of}).")
        if symbol not in self.companies and symbol not in self.listings:
            raise ValidationError(f"{symbol} is not an asset of this backtest.")
        return as_of

    def truncate(self, end) -> FundamentalsView:
        end = pd.Timestamp(end).date()
        new_max = end if self.max_as_of is None else min(end, self.max_as_of)
        return replace(self, max_as_of=new_max, used=self.used, _cache=self._cache, _avail=self._avail)

    # --- queries ----------------------------------------------------------------------------------
    def _facts(self, symbol: str) -> pd.DataFrame | None:
        c = self.companies.get(symbol)
        return None if c is None else self.facts.get(c["company_id"])

    def _state(self, symbol: str, as_of: date) -> int:
        """Number of facts available on ``as_of`` (the result of a normalized metric depends only on it)."""
        f = self._facts(symbol)
        if f is None or f.empty:
            return 0
        if symbol not in self._avail:
            self._avail[symbol] = np.sort(np.array([d.toordinal() for d in f["availability_date"]]))
        return int(np.searchsorted(self._avail[symbol], as_of.toordinal(), side="right"))

    def get_normalized_metric(self, symbol: str, metric: str, as_of, basis: str = "ttm") -> NormalizedMetric:
        as_of = self._check(symbol, as_of)
        if metric not in METRICS:
            raise ValidationError(f"Unknown metric {metric!r}; one of {METRICS}")
        facts = self._facts(symbol)
        key = ("n", symbol, metric, basis, self._state(symbol, as_of))
        if key not in self._cache:
            self._cache[key] = (NormalizedMetric(metric, "unavailable", as_of, basis,
                                                 reason="DATA NOT AVAILABLE: no issuer linked to this listing's "
                                                        "security") if facts is None
                                else normalized(facts, metric, as_of, basis=basis))
        cached = self._cache[key]
        r = replace(cached, as_of=as_of, reason=cached.reason.replace(str(cached.as_of), str(as_of))
                    if cached.reason else None)
        self._log(symbol, metric, basis, as_of, r.status, r.value, r.period_end, r.components, r.reason)
        return r

    def get_valuation_multiple(self, symbol: str, metric: str, as_of, basis: str = "ttm") -> ValuationMetric:
        as_of = self._check(symbol, as_of)
        if metric not in VALUATION_METRICS:
            raise ValidationError(f"Unknown valuation metric {metric!r}; one of {VALUATION_METRICS}")
        listing = self.listings.get(symbol)
        key = ("v", symbol, metric, basis, as_of)
        if key not in self._cache:
            self._cache[key] = (ValuationMetric(metric, "unavailable", as_of, reason=f"DATA NOT AVAILABLE: {symbol} "
                                                "is not a listing with an issuer (e.g. a continuous future)")
                                if listing is None else valuation(self._facts(symbol), listing, metric, as_of,
                                                                  basis=basis))
        r = self._cache[key]
        self._log(symbol, metric, basis, as_of, r.status, r.value, r.price_date, r.components, r.reason)
        return r

    def value(self, symbol: str, metric: str, as_of, basis: str = "ttm") -> float | None:
        r = (self.get_valuation_multiple(symbol, metric, as_of, basis) if metric in VALUATION_METRICS
             else self.get_normalized_metric(symbol, metric, as_of, basis))
        return r.value if r.status == "available" else None

    def _log(self, symbol, metric, basis, as_of, status, value, ref_date, components, reason) -> None:
        self.used[(symbol, metric, basis, as_of)] = {
            "symbol": symbol, "metric": metric, "basis": basis, "as_of": as_of.isoformat(), "status": status,
            "value": value, "reference_date": ref_date.isoformat() if ref_date else None,
            "sources": _sources(components), "reason": reason}

    def photo(self) -> list[dict]:
        """Every value the strategy used, in a deterministic order."""
        return [self.used[k] for k in sorted(self.used, key=lambda k: (k[0], k[1], k[2], k[3]))]
