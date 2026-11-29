"""Factor study orchestration: load the data exactly as a backtest does, then factors/study.py.

The study uses the backtest configuration for everything data-related (assets = candidates,
period, frequency, currency, price basis) and its ``universe`` (without ranking) for
eligibility; costs, strategy and portfolio are not used (the study is gross of costs - the
investable version is a backtest ranked by the same score).
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import collapse_warnings
from lmf_quant.data.data_tier import data_tier, membership_set_of
from lmf_quant.data.service import dataset_hash
from lmf_quant.factors.config import ScoreConfig
from lmf_quant.factors.study import factor_study
from lmf_quant.strategies.helpers import RebalanceFreq
from lmf_quant.universe.config import Ranking, UniverseConfig


class FactorStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["factor"] = "factor"
    score: ScoreConfig
    quantiles: int = Field(5, ge=2, le=10)
    rebalance: RebalanceFreq = Field("M", description="score dates / holding periods")


def eligibility_universe(cfg: BacktestConfig, study: FactorStudy) -> UniverseConfig:
    u = cfg.universe or UniverseConfig(type="static")
    if u.ranking is not None:
        raise ValueError("the factor study ranks by the score itself: remove the universe ranking "
                         "(keep filters for eligibility)")
    return u.model_copy(update={"rebalance": study.rebalance})


def run_factor_study(runner, cfg: BacktestConfig, study: FactorStudy) -> dict:
    if cfg.liquidity is not None:      # B4.2c: never silently ignored
        raise ValueError("liquidity (participation cap) applies to executed orders: a factor study has none - remove it")
    if cfg.execution_delay is not None:   # V12: idem
        raise ValueError("execution_delay applies to executed orders: a factor study has none - remove it")
    t0 = time.perf_counter()
    ucfg = eligibility_universe(cfg, study)
    warnings: list[dict] = []
    assets = runner.resolve_assets(cfg, warnings, cross_section=True)   # historical: the listings of the window
    warmup = max(ucfg.max_window(), study.score.max_window()) + 2
    load_start = cfg.start_date - timedelta(days=runner._warmup_days(warmup, cfg.frequency))
    # inputs built for the eligibility filters AND the score's factors (attributes, checks)
    probe = ucfg.model_copy(update={"type": "dynamic" if ucfg.type == "static" else ucfg.type,
                                    "ranking": Ranking(criterion="score", score=study.score, select="top", n=1)})
    runner.gate_universe = probe        # a stop of the grave-data gate also lists the attributes the score would refuse
    ld = runner.load_assets(cfg, assets, load_start, False, warnings)
    runner.record_availability(runner._rule)      # the study's availability table (FX legs it converted)
    record_rules = getattr(runner.data, "record_execution_rules", None)
    if callable(record_rules):      # B4 F0.3: a replay must read as the study did (absent: rules_v0, the older snapshots)
        record_rules(runner._xr)
    inp = runner.universe_inputs(probe, cfg, ld.assets, ld.frames, ld.local, ld.adjusted, ld.full_index,
                                 ld.no_data, warnings)
    res = factor_study(ucfg, study.score, inp, study.quantiles, pd.Timestamp(cfg.start_date, tz="UTC"))
    runner.warn_score_overflow(inp, warnings)
    runner.warn_invalid_series(warnings)
    res["dataset_hash"] = dataset_hash(ld.frames)
    # additive (policy 2026-10-09): tier of the candidates' bars (same contract as a backtest's data_tier)
    res["data_tier"] = data_tier(ld.snapshot_assets, None, ucfg.type != "static",
                                 membership_set=membership_set_of(ucfg), fx_conversions=ld.fx_info)
    if runner._unresolved:
        res["unresolved_candidates"] = dict(sorted(runner._unresolved.items()))
    if runner._classification is not None:
        res["classification"] = runner._classification
    if runner._attributes_pit_info is not None:         # rules_v10: how the attributes read were classified
        res["attributes_pit"] = runner._attributes_pit_info
    res["warnings"] = collapse_warnings(warnings)
    res["settings"] = {"universe": ucfg.model_dump(), "score": study.score.model_dump(),
                       "quantiles": study.quantiles, "rebalance": study.rebalance,
                       "price_adjustment": cfg.price_adjustment.value, "currency": cfg.currency,
                       "candidates": len(cfg.assets), "candidates_without_data": ld.no_data}
    res["duration_ms"] = int((time.perf_counter() - t0) * 1000)
    return res
