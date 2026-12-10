"""Efficient frontier of registered assets and fixed-income blocks (v2.0). Contract: docs/contracts/v2_frontier.md.

Pipeline (every step is stated in the answer, nothing is filled or guessed):
1. Each ITEM gets a DAILY total-return series on its own calendar: an asset from its bars on the total-return basis
   (distributions reinvested on the ex-date); a fixed-income block from ``fixed_income.blocks`` (rule ``blocks_v1``).
2. Returns are compounded into PERIODS (W = weeks ending Friday, M = calendar months, D = days). Weeks / months cut by
   the edge of the window are left out (they would be shorter periods). A period of an item is valid only when the
   item has a return on EVERY day of its own calendar inside the period and at least one such day:
   a gap makes the period missing for that item, it is never bridged.
3. ``excess`` mode subtracts the risk-free return of the same period (accrual index of a rate series such as CDI, or a
   constant annual rate) from every item.
4. The estimation sample is the set of periods where ALL items are valid (complete cases). Items that shorten it are
   named. Fewer than ``MIN_OBSERVATIONS`` periods, or not more periods than items: refused.
5. Mean and covariance of that sample feed ``portfolio.frontier.efficient_frontier`` with the asset / group limits.

Annualization (convention, stated in the answer): mean x periods-per-year (arithmetic), volatility x sqrt(periods per
year); periods per year = 252 (D), 52 (W), 12 (M).

One currency per frontier: items quoted in different currencies are refused (returns are not converted in this
version). The frontier describes the chosen window; it is not a forecast.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.adjustments import PriceAdjustment, apply_price_adjustment
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, FixedIncomeTerms
from lmf_quant.fixed_income import blocks as fb
from lmf_quant.portfolio.covariance import CovarianceConfig, estimate
from lmf_quant.portfolio.frontier import efficient_frontier
from lmf_quant.portfolio.optimizers import Group, Problem

RULE = "frontier_v1"
MIN_OBSERVATIONS = 26
PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12}
PANDAS_RULE = {"W": "W-FRI", "M": "ME"}
MAX_ITEMS = 40


class Limit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: float | None = Field(None, ge=0, le=1)
    max: float | None = Field(None, ge=0, le=1)


class GroupLimit(Limit):
    name: str = Field(..., min_length=1, max_length=60)
    members: list[str] = Field(..., min_length=1)


class FrontierRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assets: list[str] = Field(default_factory=list, description="registered asset symbols")
    blocks: list[str] = Field(default_factory=list, description="fixed-income block codes (GET /frontier/blocks)")
    start_date: date
    end_date: date
    sampling: Literal["D", "W", "M"] = "W"
    return_mode: Literal["total", "excess"] = "total"
    risk_free: str | float | None = Field(
        None,
        description="rate series code (CDI) or constant annual rate; default "
        "CDI for BRL, required for other currencies in excess mode",
    )
    min_weight: float = Field(0.0, ge=0, le=1)
    max_weight: float = Field(1.0, gt=0, le=1)
    limits: dict[str, Limit] = Field(default_factory=dict, description="per item (symbol or block code)")
    groups: list[GroupLimit] = Field(default_factory=list)
    n_points: int = Field(25, ge=2, le=100)
    covariance: CovarianceConfig = Field(default_factory=CovarianceConfig)

    @model_validator(mode="after")
    def _check(self):
        self.assets = [a.strip().upper() for a in self.assets]
        self.blocks = [b.strip().upper() for b in self.blocks]
        codes = self.assets + self.blocks
        if len(codes) < 2:
            raise ValueError("a frontier needs at least two items (assets and / or blocks)")
        if len(codes) > MAX_ITEMS:
            raise ValueError(f"at most {MAX_ITEMS} items")
        if len(set(codes)) != len(codes):
            raise ValueError("an item is listed twice")
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight exceeds max_weight")
        self.limits = {k.strip().upper(): v for k, v in self.limits.items()}
        known = set(codes)
        for k, lim in self.limits.items():
            if k not in known:
                raise ValueError(f"limits: '{k}' is not one of the items")
            if lim.min is not None and lim.max is not None and lim.min > lim.max:
                raise ValueError(f"limits: '{k}' has min above max")
        names = [g.name for g in self.groups]
        if len(set(names)) != len(names):
            raise ValueError("group names must be unique")
        for g in self.groups:
            g.members = [m.strip().upper() for m in g.members]
            bad = [m for m in g.members if m not in known]
            if bad:
                raise ValueError(f"group '{g.name}': {bad} are not items of the frontier")
            if g.min is None and g.max is None:
                raise ValueError(f"group '{g.name}' needs min and / or max")
            if g.min is not None and g.max is not None and g.min > g.max:
                raise ValueError(f"group '{g.name}' has min above max")
        return self


# --- pure steps (tested without a database) ---------------------------------------------------------------------


def period_returns(daily: pd.Series, sampling: str) -> pd.Series:
    """Compound a daily return series (own calendar; NaN = no return that day) into periods. A period is valid only
    when every day of the series inside it has a return (module notes, step 2). Index = period end label."""
    daily = daily.sort_index()
    if daily.empty:
        return pd.Series(dtype="float64")
    if sampling == "D":
        return daily.dropna()
    grp = daily.groupby(pd.Grouper(freq=PANDAS_RULE[sampling]))
    comp = grp.apply(lambda s: float(np.prod(1.0 + s.to_numpy())) - 1.0 if len(s) and s.notna().all() else np.nan)
    return comp.dropna()


def whole_periods(index: pd.DatetimeIndex, start: date, end: date, sampling: str) -> np.ndarray:
    """Mask of the periods that lie ENTIRELY inside [start, end]: a week or month cut by the edge of the window is a
    shorter period than the others and is left out (daily sampling has no such case)."""
    if sampling == "D" or len(index) == 0:
        return np.ones(len(index), dtype=bool)
    if sampling == "W":
        first = index - pd.Timedelta(days=6)
    else:
        first = pd.DatetimeIndex([ts.replace(day=1) for ts in index])
    lo, hi = pd.Timestamp(start, tz=index.tz), pd.Timestamp(end, tz=index.tz)
    return np.asarray((first >= lo) & (index.normalize() <= hi))


def risk_free_periods(growth: pd.Series, index: pd.DatetimeIndex, sampling: str) -> pd.Series:
    """Risk-free return of each period in ``index`` from an accrual index (value held between observations)."""
    days = pd.date_range(growth.index[0], max(growth.index[-1], index[-1]), freq="D", tz=growth.index.tz)
    level = growth.reindex(days).ffill()
    if sampling == "D":
        ends, starts = index, index - pd.Timedelta(days=1)
    elif sampling == "W":
        ends, starts = index, index - pd.Timedelta(days=7)
    else:
        ends, starts = index, (index - pd.offsets.MonthEnd(1))
    e, s = level.reindex(ends).to_numpy(), level.reindex(starts).to_numpy()
    return pd.Series(e / s - 1.0, index=index)


def complete_sample(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Rows where every item has a return, and which items shorten the sample (by how many periods)."""
    full = panel.dropna(how="any")
    span = panel.loc[panel.notna().any(axis=1)]
    notes = []
    for col in panel.columns:
        valid = panel[col].dropna()
        lost = len(span) - len(valid)
        if lost > 0:
            notes.append(
                {
                    "item": col,
                    "missing_periods": int(lost),
                    "first": valid.index[0].date().isoformat() if len(valid) else None,
                    "last": valid.index[-1].date().isoformat() if len(valid) else None,
                }
            )
    return full, notes


def solve(panel: pd.DataFrame, req: FrontierRequest, rf_period: float) -> dict:
    """Frontier of a complete return panel (columns = items, rows = periods)."""
    codes = list(panel.columns)
    ppy = PERIODS_PER_YEAR[req.sampling]
    x = panel.to_numpy(dtype=float)
    mean = x.mean(axis=0)
    cov = estimate(x, req.covariance)
    lo = np.array(
        [(req.limits[c].min if c in req.limits and req.limits[c].min is not None else req.min_weight) for c in codes]
    )
    hi = np.array(
        [(req.limits[c].max if c in req.limits and req.limits[c].max is not None else req.max_weight) for c in codes]
    )
    groups = [Group(g.name, np.array([codes.index(m) for m in g.members]), g.min, g.max) for g in req.groups]
    front = efficient_frontier(mean, Problem(cov.matrix, lo, hi, groups=groups), n_points=req.n_points, rf=rf_period)

    def point(p):
        if p is None:
            return None
        ret, risk = p.ret * ppy, p.risk * np.sqrt(ppy)
        excess = ret - rf_period * ppy
        return {
            "return": ret,
            "risk": risk,
            "sharpe": (excess / risk) if risk > 0 else None,
            "weights": {c: float(w) for c, w in zip(codes, p.weights, strict=True)},
            "groups": {g.name: float(p.weights[g.members].sum()) for g in groups},
        }

    vol = np.sqrt(np.diag(cov.matrix))
    denom = np.outer(vol, vol)
    corr = np.divide(cov.matrix, denom, out=np.full_like(cov.matrix, np.nan), where=denom > 0)
    points = [point(p) for p in front.points]
    tangent, tangent_source = point(front.max_sharpe), "optimizer"
    rated = [p for p in points if p["sharpe"] is not None]
    if rated:
        best = max(rated, key=lambda p: p["sharpe"])
        # the optimizer's own answer is kept unless it failed or a point of the curve is strictly better
        if tangent is None or tangent["sharpe"] is None or best["sharpe"] > tangent["sharpe"] + 1e-9:
            tangent, tangent_source = best, "curve"
    return {
        "ok": front.ok,
        "reason": front.reason,
        "points": points,
        "min_variance": point(front.min_variance),
        "max_sharpe": tangent,
        "max_sharpe_source": tangent_source,
        "max_return": point(front.max_return),
        "failed_targets": [{"return": f["target"] * ppy, "status": f["status"]} for f in front.failed],
        "stats": {
            c: {"mean": float(mean[i] * ppy), "volatility": float(vol[i] * np.sqrt(ppy))} for i, c in enumerate(codes)
        },
        "correlation": {
            "items": codes,
            "matrix": [[None if not np.isfinite(v) else float(v) for v in row] for row in corr],
        },
        "covariance": cov.summary(),
    }


# --- data ---------------------------------------------------------------------------------------------------------


def _asset_daily(svc: MarketDataService, asset: Asset, start: date, end: date) -> pd.Series:
    bars = svc.get_bars(asset, Frequency.D1, start, end)
    adj = apply_price_adjustment(bars, PriceAdjustment.TOTAL_RETURN).bars["close"]
    return adj.pct_change().iloc[1:]


def _tesouro_bonds(
    session: Session, svc: MarketDataService, families: set[str], start: date, end: date, warnings: list[dict]
) -> list[fb.Bond]:
    types = [t for f in families for t in fb.FAMILIES[f]]
    rows = session.execute(
        select(Asset, FixedIncomeTerms)
        .join(FixedIncomeTerms, FixedIncomeTerms.asset_id == Asset.id)
        .where(
            FixedIncomeTerms.instrument_type.in_(types),
            FixedIncomeTerms.country == "BR",
            FixedIncomeTerms.category == "government",
            FixedIncomeTerms.maturity_date >= start,
        )
    ).all()
    bonds, skipped = [], []
    for asset, terms in rows:
        if asset.provider is None or asset.provider.code != "tesouro_direto":
            continue
        try:
            bars = svc.get_bars(asset, Frequency.D1, start, end)
        except DataUnavailableError:
            skipped.append(asset.symbol)
            continue
        bonds.append(
            fb.Bond(asset.symbol, terms.instrument_type, terms.maturity_date, bars["close"], bars["dividends"])
        )
    if skipped:
        warnings.append(
            {
                "level": "info",
                "code": "block_bond_without_quotes",
                "message": f"{len(skipped)} Tesouro bond(s) have no quotes in the window and are not in any "
                f"block: {', '.join(sorted(skipped)[:12])}{'…' if len(skipped) > 12 else ''}.",
            }
        )
    return bonds


def block_catalog(session: Session) -> list[dict]:
    synced = session.scalar(
        select(FixedIncomeTerms.asset_id)
        .where(FixedIncomeTerms.category == "government", FixedIncomeTerms.country == "BR")
        .limit(1)
    )
    return [
        {
            "code": b.code,
            "name": b.name,
            "family": b.family,
            "band": b.band,
            "currency": "BRL",
            "rule": fb.RULE,
            "available": synced is not None,
        }
        for b in fb.catalog()
    ]


def compute(session: Session, req: FrontierRequest, svc: MarketDataService | None = None) -> dict:
    svc = svc or MarketDataService(session)
    warnings: list[dict] = []
    start = req.start_date - timedelta(days=10)  # the first period needs the previous close
    items: list[dict] = []
    daily: dict[str, pd.Series] = {}

    for symbol in req.assets:
        asset = repo.get_asset_by_symbol(session, symbol)
        if asset is None:
            raise ValidationError(f"Asset '{symbol}' is not registered.")
        daily[symbol] = _asset_daily(svc, asset, start, req.end_date)
        basis = (asset.metadata_ or {}).get("price_basis")
        provider = asset.provider.code if asset.provider else None
        if provider == "cvm_funds":
            warnings.append(
                {
                    "level": "warning",
                    "code": "fund_quota",
                    "message": f"{symbol}: fund quota - net of the fund's fees, before the investor's taxes; "
                    "cash paid out to investors (amortization) is not in the series.",
                }
            )
        elif basis == "raw_unadjusted":
            warnings.append(
                {
                    "level": "warning",
                    "code": "raw_prices",
                    "message": f"{symbol}: source prices are RAW (not adjusted for splits or dividends; "
                    f"provider {provider}): returns across corporate events are wrong.",
                }
            )
        elif basis == "model":
            warnings.append(
                {
                    "level": "warning",
                    "code": "model_prices",
                    "message": f"{symbol}: prices are MODEL values, not market quotes.",
                }
            )
        items.append(
            {
                "code": symbol,
                "kind": "asset",
                "name": asset.name,
                "asset_class": asset.asset_class,
                "currency": asset.currency,
                "provider": provider,
            }
        )

    wanted = []
    for code in req.blocks:
        blk = fb.block(code)
        if blk is None:
            raise ValidationError(f"Unknown fixed-income block '{code}'. Known: {[b.code for b in fb.catalog()]}")
        wanted.append(blk)
    if wanted:
        bonds = _tesouro_bonds(session, svc, {b.family for b in wanted}, start, req.end_date, warnings)
        if not bonds:
            raise DataUnavailableError(
                "DATA NOT AVAILABLE: no Tesouro Direto bond is registered, so no fixed-income block can be built.",
                suggestion="Run the Tesouro Direto synchronization (Market Data → Renda fixa) first.",
            )
        calendar = fb.market_days(bonds)
        bad = sum(int((b.close <= 0).sum()) for b in bonds)
        if bad:
            warnings.append(
                {
                    "level": "info",
                    "code": "block_quote_ignored",
                    "message": f"{bad} Tesouro quote(s) with a non-positive price in the source file are ignored "
                    "(treated as no quote).",
                    "context": {"quotes": bad},
                }
            )
        for blk in wanted:
            ret, members = fb.block_returns(blk, bonds, calendar)
            daily[blk.code] = ret.reindex(calendar[1:])  # days without members stay missing
            items.append(
                {
                    "code": blk.code,
                    "kind": "block",
                    "name": blk.name,
                    "asset_class": "fixed_income",
                    "currency": "BRL",
                    "provider": "tesouro_direto",
                    "rule": fb.RULE,
                    "members_mean": float(members["n"].mean()) if len(members) else 0.0,
                    "members_min": int(members["n"].min()) if len(members) else 0,
                    "days_with_members": int(len(members)),
                }
            )
        warnings.append(
            {
                "level": "info",
                "code": "blocks_rule",
                "message": "Fixed-income blocks are equal-weighted sub-indices of Tesouro Direto bonds by type "
                "and remaining maturity (rule blocks_v1), built from the Treasury's retail buy-back "
                "prices. They are not ANBIMA IMA indices.",
            }
        )

    currencies = sorted({i["currency"] for i in items})
    if len(currencies) != 1:
        raise ValidationError(
            f"The items are quoted in different currencies ({', '.join(currencies)}): one currency "
            "per frontier (returns are not converted in this version)."
        )
    currency = currencies[0]

    panel = pd.DataFrame(
        {
            c: period_returns(s[s.index >= pd.Timestamp(req.start_date, tz="UTC")], req.sampling)
            for c, s in daily.items()
        }
    )
    panel = panel[[i["code"] for i in items]]
    panel = panel[whole_periods(panel.index, req.start_date, req.end_date, req.sampling)]

    rf_spec = req.risk_free if req.risk_free is not None else ("CDI" if currency == "BRL" else None)
    rf_info: dict = {"type": "none"}
    rf_series = pd.Series(0.0, index=panel.index)
    if rf_spec is None:
        if req.return_mode == "excess":
            raise ValidationError(
                f"Excess return needs a risk-free rate for {currency}: give risk_free (a rate series "
                "code or a constant annual rate)."
            )
        warnings.append(
            {
                "level": "info",
                "code": "risk_free_zero",
                "message": f"No risk-free rate for {currency}: the Sharpe ratio uses 0%.",
            }
        )
    elif isinstance(rf_spec, str):
        code = rf_spec.upper()
        growth = svc.rate_growth(code, start, req.end_date)
        rf_series = risk_free_periods(growth, panel.index, req.sampling) if len(panel) else rf_series
        rf_info = {"type": "series", "code": code}
        if len(panel) and growth.index[-1] < panel.index[-1] - pd.Timedelta(days=7):
            warnings.append(
                {
                    "level": "warning",
                    "code": "risk_free_coverage",
                    "message": f"{code} is published only until {growth.index[-1].date()}: no accrual is "
                    "assumed after that date.",
                }
            )
    else:
        ppy = PERIODS_PER_YEAR[req.sampling]
        rf_series = pd.Series((1.0 + float(rf_spec)) ** (1.0 / ppy) - 1.0, index=panel.index)
        rf_info = {"type": "constant_annual", "value": float(rf_spec)}

    if req.return_mode == "excess":
        panel = panel.sub(rf_series, axis=0)
    sample, shortened = complete_sample(panel)
    for s in shortened:
        warnings.append(
            {
                "level": "info",
                "code": "sample_shortened",
                "message": f"{s['item']}: no return in {s['missing_periods']} period(s) of the window (data "
                f"from {s['first']} to {s['last']}); the sample uses only periods where every item "
                "has a return.",
                "context": s,
            }
        )
    n = len(sample)
    if n < MIN_OBSERVATIONS or n <= len(items):
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: only {n} period(s) where every item has a return (minimum {MIN_OBSERVATIONS}, more "
            f"than the {len(items)} items).",
            suggestion="Use a longer window, a finer sampling or fewer items.",
        )
    rf_period = 0.0 if req.return_mode == "excess" else float(rf_series.reindex(sample.index).mean())
    out = solve(sample, req, rf_period)
    for i in items:
        i.update(out["stats"].get(i["code"], {}))
        valid = panel[i["code"]].dropna()
        i["observations"] = int(len(valid))
    if out["max_sharpe"] is not None and out["max_sharpe_source"] == "curve":
        warnings.append(
            {
                "level": "info",
                "code": "max_sharpe_from_curve",
                "message": "The maximum-Sharpe portfolio shown is the best point of the computed curve (the exact "
                "tangency could not be solved to tolerance): it is accurate to the spacing between points.",
            }
        )
    if out["failed_targets"]:
        warnings.append(
            {
                "level": "warning",
                "code": "frontier_points_missing",
                "message": f"{len(out['failed_targets'])} point(s) of the frontier could not be solved and are "
                "left out (never interpolated).",
            }
        )
    warnings.append(
        {
            "level": "info",
            "code": "frontier_in_sample",
            "message": "Mean and covariance are sample estimates of the chosen window: the frontier describes "
            "that window, it is not a forecast. Its upper end is the most sensitive to estimation "
            "error.",
        }
    )
    return {
        "rule": RULE,
        "currency": currency,
        "sampling": req.sampling,
        "periods_per_year": PERIODS_PER_YEAR[req.sampling],
        "return_mode": req.return_mode,
        "risk_free": {
            **rf_info,
            "mean_annual": float(rf_series.reindex(sample.index).mean() * PERIODS_PER_YEAR[req.sampling]),
        },
        "window": {
            "start": sample.index[0].date().isoformat(),
            "end": sample.index[-1].date().isoformat(),
            "observations": n,
            "requested_start": req.start_date.isoformat(),
            "requested_end": req.end_date.isoformat(),
        },
        "items": items,
        "correlation": out["correlation"],
        "covariance": out["covariance"],
        "frontier": {
            k: out[k]
            for k in ("ok", "reason", "points", "min_variance", "max_sharpe", "max_sharpe_source", "max_return",
                      "failed_targets")
        },
        "annualization": "mean x periods per year (arithmetic); volatility x sqrt(periods per year)",
        "warnings": warnings,
    }
