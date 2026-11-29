"""Backtest configuration: the single object that fully specifies (and reproduces) a run.

Costs have NO defaults on purpose: callers must state commission and slippage explicitly,
even when they are zero, so a free-trading assumption is always a visible choice.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from lmf_quant.backtest.tax import TaxModelConfig
from lmf_quant.core.enums import ExecutionTiming, Frequency, PriceAdjustment
from lmf_quant.core.numbers import first_non_finite
from lmf_quant.data.continuous import ContinuousFutureSpec
from lmf_quant.portfolio.allocators import PortfolioConfig
from lmf_quant.risk.report import RiskConfig
from lmf_quant.universe.config import UniverseConfig


MAX_ASSETS = 50          # without a universe every asset is held at once
MAX_CANDIDATES = 1000    # candidates of a universe (selected per date)


UNSET_FIELDS_OUT_OF_HASH = ("continuous_futures", "extra_benchmarks", "event_knowledge_bases", "attributes_pit_override")
# knowledge bases of corporate-action events a decision may use (data.event_knowledge; rules_v7, B3.6.5)
EVENT_KNOWLEDGE_BASES = ("cvm_ipe_decision_filing", "cvm_ipe_text_match", "provider_announcement")
MAX_EXTRA_BENCHMARKS = 5
# B4.2b: fields added after UNSET_FIELDS_OUT_OF_HASH was frozen by its pin (tests/unit/test_hash_pins.py): absent from
# ``model_dump`` - so from the stored configuration, the canonical JSON, config_hash and spec_hash - while unset
# (``BacktestConfig._drop_unset_late_fields``). A configuration that does not use them is bit-identical to before.
LATE_UNSET_FIELDS = ("history_splices", "liquidity", "execution_delay")     # V12: + execution_delay (rules_v12)
MAX_DRAG = 0.1
MAX_EXECUTION_DELAY = 10      # V12 (rules_v12 ``decision_bar_v1``): bars between decision and execution


class LiquidityConfig(BaseModel):
    """B4.2c (P4, rules_v11 ``adv_participation_v1``): the notional of an order executed at t+1 is capped at ``max_participation``
    x the ADV known at the decision bar t (``backtest.liquidity``); the remainder is dropped and reported. Opt-in."""
    model_config = ConfigDict(extra="forbid")

    max_participation: float = Field(..., gt=0, le=1, description="Largest fraction of the average daily financial volume "
                                                                  "(ADV) one order may trade (0.1 = 10%)")
    adv_lookback: int = Field(20, ge=5, le=252, description="Bars of the listing in the ADV mean, ending at the decision bar")

    @field_validator("max_participation", "adv_lookback", mode="before")
    @classmethod
    def _no_booleans(cls, v):
        """B4.2c audit L6: ``true`` is not a fraction nor a number of bars (pydantic would read it as 1)."""
        if isinstance(v, bool):
            raise ValueError("a boolean is not accepted here: give a number")
        return v


class HistorySplice(BaseModel):
    """B4.2b (SY2): the history of an asset before ``cut_date`` taken from a DECLARED proxy listing, level-continuous at the
    cut (``backtest.history_splice``). Explicit, part of the configuration and of its hash; never automatic."""
    model_config = ConfigDict(extra="forbid")

    proxy: str = Field(..., min_length=1, max_length=60, description="Symbol of the proxy listing (its index, another "
                                                                     "listing, a synthetic instrument)")
    cut_date: date = Field(..., description="Bars of the asset from its first bar on/after this date are its own; "
                                            "before it, the proxy's returns")
    annual_drag: float | None = Field(
        None, ge=-MAX_DRAG, le=MAX_DRAG, description="Yearly FRACTION removed from the proxy's returns before the cut "
                                                     "(tracking difference / fees of the real fund, 0.005 = 0.5% a.a.; "
                                                     "ACT/365, multiplicative). Absent = not modelled.")

    @field_validator("proxy")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


class BacktestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    name: str | None = Field(None, max_length=200)
    assets: list[str] = Field(..., min_length=1, max_length=MAX_CANDIDATES,
                              description=f"Assets to trade (at most {MAX_ASSETS}), or the candidates of a universe "
                                          f"(at most {MAX_CANDIDATES})")
    strategy: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    start_date: date
    end_date: date
    frequency: Frequency = Frequency.D1
    initial_capital: float = Field(..., gt=0)
    currency: str = Field("BRL", min_length=3, max_length=5,
                          description="Portfolio currency (ISO 4217, or a crypto monetary asset such as USDT)")

    commission: float = Field(..., ge=0, le=0.1, description="Fraction of traded notional, e.g. 0.0005 = 0.05%")
    slippage: float = Field(..., ge=0, le=0.1, description="Adverse price move per fill, fraction of price")
    fixed_fee: float = Field(0.0, ge=0, description="Fixed fee per order, in portfolio currency")

    execution: ExecutionTiming = ExecutionTiming.NEXT_OPEN
    price_adjustment: PriceAdjustment = PriceAdjustment.TOTAL_RETURN
    fractional_shares: bool = False
    max_leverage: float = Field(1.0, gt=0, le=10)
    rebalance_threshold: float | None = Field(
        None, gt=0, le=1,
        description="Rebalance a position when |weight - target| exceeds this. None = trade only when the target changes.",
    )
    interest_on_cash: bool = Field(
        True, description="Positive cash (net of short collateral) earns the risk-free rate, as idle cash in a "
                          "fund would (the Sharpe ratio subtracts that same rate)",
    )
    financing_spread: float = Field(
        0.0, ge=0, le=0.5, description="Annual spread over the risk-free rate paid on negative cash (leverage). "
                                       "Negative cash always pays at least the risk-free rate.",
    )
    short_borrow_rate: float = Field(
        0.0, ge=0, le=1, description="Annual borrow fee on the market value of short positions",
    )
    short_rebate: float = Field(
        0.0, ge=0, le=1, description="Fraction of the risk-free rate earned by short proceeds (collateral)",
    )
    delisting_value: Literal["last_price", "zero"] = Field(
        "last_price", description="Value paid for a position in a delisted asset at its last bar",
    )
    maintenance_margin: float | None = Field(
        None, gt=0, le=1, description="Liquidate everything when equity < this x gross exposure. Equity <= 0 "
                                      "always liquidates.",
    )
    full_rebalance_on_change: bool = Field(
        True, description="When any target weight changes, rebalance every position to its target",
    )

    portfolio: PortfolioConfig | None = Field(
        None, description="Allocation across assets. None / method 'strategy' = the strategy's own sizing",
    )
    benchmark: str | None = Field(None, description="Asset symbol (e.g. IBOV) or rate series (CDI). The primary "
                                                  "benchmark: the one beta, alpha and the risk report use.")
    extra_benchmarks: list[str] | None = Field(
        None, description="Further comparisons (e.g. SPX next to IBOV): each gets its own curve, metrics and "
                          "relative metrics; none of them changes the strategy or the primary benchmark's figures.",
    )
    risk_free: str | float | None = Field(
        None, description="Rate series code (CDI) or constant annual rate. None: CDI for BRL, 0 otherwise.",
    )
    out_of_sample_start: date | None = Field(
        None, description="If set, metrics are reported separately before (in-sample) and from this date (out-of-sample).",
    )
    random_seed: int | None = None
    tax_model: TaxModelConfig | None = Field(
        None, description="Tax rates supplied as data; the estimate is reported next to the pre-tax results.",
    )
    universe: UniverseConfig | None = Field(
        None, description="Point-in-time universe over the asset list (candidates). None = every asset, always.",
    )
    risk: RiskConfig | None = Field(
        None, description="Risk report settings (look-back, confidence, covariance, factors). None = defaults, "
                          "recorded in the report.",
    )
    data_quality_override: bool | None = Field(
        None, description="Run even if the assets / universe candidates have GRAVE data errors inside the period "
                          "(price-scale break with no split recorded, dividend above 50% of the previous close, "
                          "dividend in a pre-split unit): the data are used as served and a strong warning lists them. "
                          "Unset/false: such a run stops with a DataQualityError (HTTP 422, data_quality_errors). An "
                          "execution permission: never part of the config hash.",
    )
    attributes_pit_override: bool | None = Field(
        None, description="rules_v10: run even if an imported attribute the universe reads has no verifiable availability for "
                          "the decisions that would use it: each listed version is read as known from its available_at or, "
                          "without one, its valid_from, and a strong warning lists them. Unset/false: such a run stops with a "
                          "DataQualityError (HTTP 422, type attributes_not_pit). Independent of data_quality_override: neither "
                          "releases the other. An execution permission: never part of the config hash.",
    )
    event_knowledge_bases: list[str] | None = Field(
        None, description="rules_v7: knowledge bases of corporate-action events the decisions accept (an event of another "
                          "basis counts from its ex bar, never earlier). None = cvm_ipe_decision_filing and "
                          "provider_announcement; add cvm_ipe_text_match to OPT IN to the CVM IPE text tier (before "
                          "2022-10-07, precision not measured against an independent source; warned).",
    )
    continuous_futures: dict[str, ContinuousFutureSpec] | None = Field(
        None, description="Continuous futures traded in this backtest: asset key -> methodology (underlying, venue, "
                          "roll rule, roll days, price adjustment). Built at run time from the stored contracts.",
    )
    history_splices: dict[str, HistorySplice] | None = Field(
        None, description="B4.2b: asset -> declared history splice (proxy listing, cut date, optional annual drag). The "
                          "asset's history before the cut is the proxy's, level-continuous at the cut; recorded in the "
                          "run and warned on every run. Absent from the stored configuration and the hash while unset.",
    )
    liquidity: LiquidityConfig | None = Field(
        None, description="B4.2c (rules_v11): participation cap per order, max_participation x the ADV of the listing's last "
                          "adv_lookback bars up to the decision bar (daily bars only); the unfilled remainder is dropped and "
                          "reported. Absent from the stored configuration and the hash while unset.",
    )
    execution_delay: int | None = Field(
        None, ge=1, le=MAX_EXECUTION_DELAY,
        description="V12 (rules_v12): bars between the decision (close of t) and the execution (bar t + k, at its open or close per "
                    "'execution'). Unset or 1 = the next bar (T+1, the default; 1 is stored as unset). Absent from the stored "
                    "configuration and the hash while unset.",
    )

    @field_validator("execution_delay", mode="before")
    @classmethod
    def _delay(cls, v):
        """V12: a whole number of bars; ``true`` / 2.5 are not (pydantic would read ``true`` as 1); 1 IS the default (T+1), so it is
        the same configuration as unset (same config_hash)."""
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("execution_delay is a whole number of bars (1 = next bar)")
        return None if v == 1 else v

    @field_validator("assets")
    @classmethod
    def _upper_unique(cls, v: list[str]) -> list[str]:
        out = [s.strip().upper() for s in v]
        if len(set(out)) != len(out):
            raise ValueError("assets must be unique")
        return out

    @field_validator("extra_benchmarks")
    @classmethod
    def _extra_benchmarks(cls, v: list[str] | None) -> list[str] | None:
        if not v:
            return None                      # [] and None are the same configuration (same hash)
        out = [s.strip().upper() for s in v]
        if len(set(out)) != len(out) or not all(out):
            raise ValueError("extra_benchmarks must be unique, non-empty codes")
        if len(out) > MAX_EXTRA_BENCHMARKS:
            raise ValueError(f"at most {MAX_EXTRA_BENCHMARKS} extra benchmarks")
        return out

    @field_validator("history_splices", mode="before")
    @classmethod
    def _splice_keys(cls, v):
        if not v:
            return None                      # {} and None are the same configuration (same hash)
        if isinstance(v, dict):
            out = {}
            for k, spec in v.items():
                key = str(k).strip().upper()
                if key in out:
                    raise ValueError(f"history_splices: {key} appears twice")
                out[key] = spec
            return out
        return v

    @field_validator("event_knowledge_bases")
    @classmethod
    def _bases(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        out = sorted({b.strip() for b in v})
        unknown = set(out) - set(EVENT_KNOWLEDGE_BASES)
        if unknown:
            raise ValueError(f"unknown event knowledge bases {sorted(unknown)} (known: {', '.join(EVENT_KNOWLEDGE_BASES)})")
        return out

    @field_validator("strategy")
    @classmethod
    def _upper_strategy(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("currency")
    @classmethod
    def _upper_ccy(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="before")
    @classmethod
    def _finite_numbers(cls, data):
        """NaN / Infinity (valid for Python's JSON decoder, never a config value) are a 422, not a 500 further down."""
        hit = first_non_finite(data) if isinstance(data, dict) else None
        if hit:
            raise ValueError(f"'{hit}' is not a finite number: NaN and Infinity are not accepted")
        return data

    @model_validator(mode="after")
    def _benchmarks(self):
        if self.extra_benchmarks:
            if not self.benchmark:
                raise ValueError("extra_benchmarks need a primary benchmark")
            if self.benchmark.upper() in self.extra_benchmarks:
                raise ValueError("extra_benchmarks must not repeat the primary benchmark")
        return self

    @model_validator(mode="after")
    def _splices(self):
        """B4.2b: what a declared splice may name (the data-dependent checks - currency, calendar, bars at the cut - are
        made by the run, ``backtest.history_splice``)."""
        if not self.history_splices:
            return self
        keys = set(self.history_splices)
        unknown = keys - set(self.assets)
        if unknown:
            raise ValueError(f"history_splices keys must be in assets: {sorted(unknown)}")
        if self.frequency != Frequency.D1:
            raise ValueError("history_splices are defined on daily bars (frequency 1d): the cut and the anchor are dates")
        if self.universe is not None:
            raise ValueError("history_splices are not supported with a universe: the proxy's history would take part in "
                             "the selection of the candidates before the cut (use a fixed asset list)")
        clash = keys & set(self.continuous_futures or {})
        if clash:
            raise ValueError(f"history_splices cannot splice a continuous future: {sorted(clash)}")
        for k, spec in sorted(self.history_splices.items()):
            if spec.proxy == k:
                raise ValueError(f"history_splices[{k}]: the proxy must be another listing")
            if spec.proxy in keys:
                raise ValueError(f"history_splices[{k}]: the proxy {spec.proxy} is itself spliced (no chains)")
            if spec.cut_date > self.end_date:
                raise ValueError(f"history_splices[{k}]: cut_date {spec.cut_date} is after end_date {self.end_date}")
        return self

    @model_validator(mode="after")
    def _liquidity(self):
        if self.liquidity is not None and self.frequency != Frequency.D1:
            raise ValueError("liquidity (participation cap) is defined on daily bars (frequency 1d): the ADV is a mean of "
                             "daily financial volumes")
        return self

    @model_validator(mode="after")
    def _continuous(self):
        if self.continuous_futures:
            unknown = set(self.continuous_futures) - set(self.assets)
            if unknown:
                raise ValueError(f"continuous_futures keys must be in assets: {sorted(unknown)}")
            if self.frequency != Frequency.D1:
                raise ValueError("continuous futures are built from daily contract bars (frequency 1d)")
        return self

    @model_validator(mode="after")
    def _dates(self):
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        if self.out_of_sample_start is not None and not (
            self.start_date < self.out_of_sample_start < self.end_date
        ):
            raise ValueError("out_of_sample_start must fall strictly inside the backtest period")
        if self.universe is None and len(self.assets) > MAX_ASSETS:
            raise ValueError(f"at most {MAX_ASSETS} assets without a universe; with more, define a universe (the list "
                             "becomes its candidates)")
        if self.universe is not None and (self.portfolio is None or self.portfolio.method == "strategy"):
            raise ValueError("a universe needs an explicit portfolio method (e.g. equal_weight): the allocation is "
                             "spread over the members of each date")
        if self.portfolio and self.portfolio.weights:
            unknown = set(self.portfolio.weights) - set(self.assets)
            if unknown:
                raise ValueError(f"portfolio weights reference assets not in the backtest: {sorted(unknown)}")
        return self

    @model_validator(mode="after")
    def _rule_tree(self):
        """B4.1.3a (review H5): for RULE_BUILDER only, ``parameters`` IS the rule tree - validated first (grammar v1 and
        what the interpreter version runs; an invalid tree raises ``RuleValidationError``, a 422 with every error by
        path, before anything is downloaded or queued) and then replaced by its FROZEN canonical form (the reader /
        writer of its ``grammar_version``, no default injected): two spellings of one tree give one ``config_hash``, and
        a later grammar version cannot change the hash of a stored v1 tree. Every other strategy's ``parameters`` are
        left exactly as given (their hashes do not move). Combinations whose meaning would contradict the tree's own
        per-listing position state and sizing are refused (docs/STRATEGY_RULES.md, "RULE_BUILDER")."""
        from lmf_quant.strategies.rule_builder import RuleBuilder, additive_exit_issues, canonical_parameters
        from lmf_quant.strategies.rules.grammar import RuleValidationError

        if self.strategy != RuleBuilder.code:
            return self
        try:
            self.parameters = canonical_parameters(self.parameters)
        except RuleValidationError as exc:
            exc.location = "parameters"          # the issue paths are inside the tree, which is this field
            raise
        # B4.1.4 audit M1: fraction exits on an ADDITIVELY back-adjusted continuous future would read future rolls (the
        # adjusted level of every past date changes with each later roll); the adjustment is known here (the spec)
        if any(spec.price_adjustment == "back_adjusted" for spec in (self.continuous_futures or {}).values()):
            issues = additive_exit_issues(self.parameters)
            if issues:
                exc = RuleValidationError(issues)
                exc.location = "parameters"
                raise exc
        if self.universe is not None:
            raise ValueError("RULE_BUILDER does not run with a dynamic universe: universe membership would open and "
                             "close positions outside the tree's per-listing position state (B4.1.0 review H9); use a "
                             "fixed asset list")
        if self.portfolio is not None and self.portfolio.method != "strategy":
            raise ValueError(f"RULE_BUILDER sizes its own positions (the tree's 'sizing'): the portfolio method "
                             f"'{self.portfolio.method}' would size them again over the tree's weights; use portfolio "
                             "null or method 'strategy'")
        return self

    @model_serializer(mode="wrap")
    def _drop_unset_late_fields(self, handler):
        """B4.2b: ``LATE_UNSET_FIELDS`` are left out of every dump while unset (stored config, API, canonical JSON)."""
        d = handler(self)
        if isinstance(d, dict):
            for k in LATE_UNSET_FIELDS:
                if d.get(k, 0) is None:
                    d.pop(k)
        return d

    def canonical_json(self) -> str:
        d = self.model_dump(mode="json")
        # fields added after configurations were stored: left out while unset, so older hashes hold
        for k in UNSET_FIELDS_OUT_OF_HASH:
            if d.get(k) is None:
                d.pop(k, None)
        # an execution permission, not a parameter: the same data and config give the same numbers with or without it
        d.pop("data_quality_override", None)
        d.pop("attributes_pit_override", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def execution_description(self) -> str:
        when = "next bar's open" if self.execution == ExecutionTiming.NEXT_OPEN else "next bar's close"
        return (
            f"Signals use data up to the close of bar T; orders fill at the {when} (T+1) "
            f"with {self.slippage:.4%} adverse slippage, {self.commission:.4%} commission"
            f"{f' + {self.fixed_fee:g} per order' if self.fixed_fee else ''}. "
            f"Order size is computed from equity and prices at the close of T."
        )
