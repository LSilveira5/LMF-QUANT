"""F0.4 - RESEARCH EXECUTION INTEGRITY (B4 phase 0).

A. serial == parallel. The same grid (sensitivity) and the same walk-forward run serially and with 2+ worker
   PROCESSES, with different worker counts: configurations, cell order and identity, results, metrics, warnings,
   diagnostics, hashes. The only fields allowed to differ are the operational ``duration_ms`` (listed in
   ``OPERATIONAL``). The parallel path needs COMMITTED data (children open their own sessions): the module-scoped
   fixture ``committed_world`` creates a synthetic listing in the TEST database only and deletes exactly the rows it
   (and the runs it triggered) created at the end.
B. walk-forward truncation invariance. Truncating or CHANGING the data after an instant never changes what was
   computed before it: the parameters chosen in a fold (only data up to ``train_end``), the in-sample metrics, the
   fold tests that end before the instant, the stitched out-of-sample equity prefix, the valid-cell filter and the
   normalisation of the chained series. Changing future observations is tested, not only a future index.
C. mutations of the production code (a mounted copy, never the repo) are detected by these tests: see the evidence
   in the internal development notes (not included in the repository).

Every value is SYNTHETIC (seeded regime-switching walks on the BVMF calendar); nothing here is market data and the
tests are deterministic (fixed seeds, no clock)."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, select, tuple_
from sqlalchemy.orm import sessionmaker

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.enums import InstrumentType
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Base, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.walk_forward import Fold, _stitch, make_folds, run_walk_forward
from lmf_quant.services import instruments as ins
from tests.comparison import assert_close, assert_identical_bits

pytestmark = pytest.mark.integration

# fields that may differ between two runs of the same study: wall-clock duration only
OPERATIONAL = {"duration_ms"}

DATA_START, DATA_END = date(2020, 6, 1), date(2023, 12, 29)
SMA_GRID = {"fast_period": [3, 8, 20], "slow_period": [15, 40]}          # (20, 15) is an invalid combination
WF_GRID = {"fast_period": [3, 8], "slow_period": [15, 40]}
MR_GRID = {"window": [10, 30], "entry_z": [1.0, 2.0]}


# --- synthetic world -

def _idx():
    return session_schedule("BVMF", pd.Timestamp(DATA_START), pd.Timestamp(DATA_END)).index


def _closes(n: int, seed: int) -> np.ndarray:
    """Regime-switching walk (drift / vol change every half year) so the best parameters differ by window."""
    rng = np.random.default_rng(seed)
    regime = (np.arange(n) // 126) % 4
    drift = np.array([0.0008, -0.0006, 0.0003, -0.0009])[regime]
    vol = np.array([0.010, 0.014, 0.008, 0.016])[regime]
    return 20 * np.exp(np.cumsum(rng.normal(drift, vol)))


def _frame(idx, close, seed) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    o = close * np.exp(rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame({"open": o, "high": np.maximum(o, close) * 1.004, "low": np.minimum(o, close) * 0.996,
                         "close": close, "adj_close": np.nan, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0},
                        index=idx)


class World:
    def __init__(self, session, ticker: str, seed: int = 11):
        self.s, self.ticker = session, ticker
        self.idx = _idx()
        self.close = _closes(len(self.idx), seed)
        prov = repo.get_provider(session, "csv") or ProviderRow(code="csv", name="CSV import")
        session.add(prov)
        session.flush()
        self.prov = prov
        self.asset = ins.create_listing(session, ticker=ticker, venue="BVMF", currency="BRL",
                                        instrument_type=InstrumentType.STOCK,
                                        instrument_type_source="test (synthetic)", provider_id=prov.id,
                                        provider_symbol=f"{ticker}.SA")
        repo.upsert_bars(session, self.asset.id, "1d", prov.id, _frame(self.idx, self.close, seed))

    def svc(self) -> MarketDataService:
        return MarketDataService(self.s)

    def cfg(self, strategy="SMA_CROSSOVER", parameters=None, start=date(2021, 1, 4), end=DATA_END) -> BacktestConfig:
        return BacktestConfig(assets=[self.ticker], strategy=strategy,
                              parameters=parameters or {"fast_period": 5, "slow_period": 20},
                              start_date=start, end_date=end, initial_capital=100_000, commission=0.0005,
                              slippage=0.0005, risk_free=0.10, benchmark=None)

    # -- change the stored data (only in the transactional world) -
    def _pos(self, frm: date) -> int:
        return int(np.searchsorted(self.idx.date, frm))

    def truncate_from(self, frm: date) -> None:
        self.s.execute(delete(PriceBar).where(PriceBar.asset_id == self.asset.id, PriceBar.ts >= pd.Timestamp(frm, tz="UTC")))
        self.s.expire_all()

    def alter_from(self, frm: date, seed: int = 777) -> None:
        """Replace every observation from ``frm`` on by a DIFFERENT path (other drift sign, 3x the vol), glued to
        the last past close: the past is untouched, the future is not the same future."""
        p = self._pos(frm)
        rng = np.random.default_rng(seed)
        new = self.close[p - 1] * np.exp(np.cumsum(rng.normal(-0.0005, 0.03, len(self.idx) - p)))
        alt = np.concatenate([self.close[:p], new])
        repo.upsert_bars(self.s, self.asset.id, "1d", self.prov.id, _frame(self.idx, alt, 5)[p:])
        self.s.expire_all()


def _norm_json(x) -> str:
    """Exact comparison that treats NaN == NaN: the JSON text. Floats go through repr, which round-trips every finite float64 (so any
    1-ulp difference and -0.0 vs 0.0 show); NaN payloads are not told apart."""
    return json.dumps(x, sort_keys=True, default=str)


def _sens_dict(res) -> dict:
    d = res.to_dict()
    for k in OPERATIONAL:
        d.pop(k, None)
    return d


def _wf_dict(res) -> dict:
    d = res.to_dict()
    for k in OPERATIONAL:
        d.pop(k, None)
    d["cells_by_fold"] = [(k, cells) for k, cells in res.cells_by_fold]
    return d


@pytest.fixture
def world(db_session):
    return World(db_session, "RINT3")


# --- committed world for the parallel path -

@pytest.fixture(scope="module")
def committed_world(db_engine, shared_seed, request):
    """COMMITTED synthetic listing (worker processes open their own sessions on the TEST database and must find every
    bar already stored: ``csv`` listings are never downloaded). Declared as a shared seed (``tests/db_state.py``): the
    isolation hook keeps it between the tests of the module and restores it (same rows, same keys) after a test that
    leaves other committed rows. Everything created by the fixture and by the studies it ran (strategy
    records, snapshots...) is deleted at the end: the pre-existing primary keys are recorded first and only the new rows
    are removed, children before parents."""
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    tables = list(Base.metadata.sorted_tables)

    def pks(s):
        return {t.name: {tuple(r) for r in s.execute(select(*t.primary_key.columns)).all()} for t in tables}

    with f() as s:
        before = pks(s)
        w = World(s, "RPAR3", seed=23)
        s.commit()
        w.s = None
    release = shared_seed("research_execution_integrity: RPAR3 committed world", request)
    try:
        yield f, w
    finally:
        release()
        with f() as s:
            s.rollback()
            after = pks(s)
            for t in reversed(tables):
                new = list(after[t.name] - before[t.name])
                for i in range(0, len(new), 500):
                    s.execute(delete(t).where(tuple_(*t.primary_key.columns).in_(new[i:i + 500])))
            s.commit()


def _cfg_for(w: World, **kw) -> BacktestConfig:
    return World.cfg(w, **kw)


# --- A. serial == parallel -

def _expected_order(grid):
    import itertools

    names = list(grid)
    return [dict(zip(names, v, strict=True)) for v in itertools.product(*grid.values())]


@pytest.mark.parametrize("workers", [2, 3, 4])
def test_sensitivity_parallel_is_identical_to_serial(committed_world, workers):
    f, w = committed_world
    cfg = _cfg_for(w, start=date(2021, 1, 4), end=date(2022, 12, 30),
                   parameters={"fast_period": 5, "slow_period": 20})
    with f() as s:
        serial = run_sensitivity(s, cfg, SMA_GRID, "sharpe", data=MarketDataService(s), workers=1)
        s.rollback()
        par = run_sensitivity(s, cfg, SMA_GRID, "sharpe", data=MarketDataService(s), workers=workers, commit=s.commit)
    # order and identity of the cells: the grid's product order, the config hash of each combination
    assert [c["params"] for c in par.cells] == _expected_order(SMA_GRID) == [c["params"] for c in serial.cells]
    for c in par.cells:
        if c["valid"]:
            want = BacktestConfig.model_validate(
                cfg.model_copy(update={"parameters": {**cfg.parameters, **c["params"]}, "name": None}).model_dump()
            ).config_hash()
            assert c["config_hash"] == want, c["params"]
    invalid = [c for c in par.cells if not c["valid"]]
    assert [c["params"] for c in invalid] == [{"fast_period": 20, "slow_period": 15}]
    assert sum(c["valid"] for c in par.cells) == 5
    # everything else, exactly
    assert _norm_json(_sens_dict(par)) == _norm_json(_sens_dict(serial))
    assert set(_sens_dict(par)) >= {"cells", "diagnostics", "warnings", "dataset_hashes", "data_tier"}


def test_sensitivity_parallel_result_does_not_depend_on_the_worker_count(committed_world):
    f, w = committed_world
    cfg = _cfg_for(w, start=date(2021, 1, 4), end=date(2022, 6, 30))
    grid = {"fast_period": [3, 5, 8], "slow_period": [20]}
    with f() as s:
        a = run_sensitivity(s, cfg, grid, "sharpe", data=MarketDataService(s), workers=2, commit=s.commit)
        b = run_sensitivity(s, cfg, grid, "sharpe", data=MarketDataService(s), workers=3, commit=s.commit)
    assert _norm_json(_sens_dict(a)) == _norm_json(_sens_dict(b))


@pytest.mark.parametrize("workers", [2, 3])
def test_walk_forward_parallel_is_identical_to_serial(committed_world, workers):
    f, w = committed_world
    cfg = _cfg_for(w, start=date(2021, 1, 4), end=date(2022, 12, 30))
    with f() as s:
        serial = run_walk_forward(s, cfg, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=1)
        s.rollback()
        par = run_walk_forward(s, cfg, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=workers,
                               commit=s.commit)
    assert len(serial.folds) == 3 and all(r["out_of_sample"] for r in serial.folds)
    assert [r["chosen_params"] for r in par.folds] == [r["chosen_params"] for r in serial.folds]
    assert [k for k, _ in par.cells_by_fold] == [1, 2, 3]
    for (_, pc), (_, sc) in zip(par.cells_by_fold, serial.cells_by_fold, strict=True):
        assert [c["params"] for c in pc] == _expected_order(WF_GRID)
        assert [(c["config_hash"], c["dataset_hash"]) for c in pc] == [(c["config_hash"], c["dataset_hash"]) for c in sc]
    assert _norm_json(_wf_dict(par)) == _norm_json(_wf_dict(serial))


def test_the_parallel_path_is_really_exercised(committed_world, monkeypatch):
    """Guard against a vacuous A: with workers > 1 and a commit, run_parallel IS entered with the remaining cells."""
    import lmf_quant.research.parallel as P

    f, w = committed_world
    calls = []
    real = P.run_parallel

    def spy(cfg_dicts, workers, *a, **kw):
        calls.append((len(cfg_dicts), workers))
        return real(cfg_dicts, workers, *a, **kw)

    monkeypatch.setattr(P, "run_parallel", spy)
    cfg = _cfg_for(w, start=date(2021, 1, 4), end=date(2022, 3, 31))
    with f() as s:
        run_sensitivity(s, cfg, {"fast_period": [3, 5, 8, 10], "slow_period": [30]}, "sharpe",
                        data=MarketDataService(s), workers=3, commit=s.commit)
    assert calls == [(3, 3)]       # 4 cells: the first runs in the parent, the other 3 in 3 processes


# --- A'. cell isolation (state reuse between cells) -

def test_every_cell_equals_a_standalone_backtest_and_is_independent_of_the_cell_order(world):
    """A cell must not inherit state from the cell before it (capital, positions, caches): the grid in any order
    gives each combination the result of a standalone run."""
    from lmf_quant.backtest.runner import BacktestRunner

    cfg = world.cfg(start=date(2021, 1, 4), end=date(2022, 6, 30))
    fwd = {"fast_period": [3, 8, 12], "slow_period": [30]}
    rev = {"fast_period": [12, 8, 3], "slow_period": [30]}
    a = run_sensitivity(world.s, cfg, fwd, "sharpe", data=world.svc())
    b = run_sensitivity(world.s, cfg, rev, "sharpe", data=world.svc())
    by_a = {c["params"]["fast_period"]: c for c in a.cells}
    by_b = {c["params"]["fast_period"]: c for c in b.cells}
    assert by_a.keys() == by_b.keys() == {3, 8, 12}
    runner = BacktestRunner(world.s, world.svc())
    for fp, c in by_a.items():
        assert _norm_json(c) == _norm_json(by_b[fp]), fp
        alone = runner.run(BacktestConfig.model_validate(
            {**cfg.model_dump(), "name": None, "parameters": {"fast_period": fp, "slow_period": 30}}), persist=False)
        full = alone.report["strategy"]["full"]
        for k in ("total_return", "sharpe", "max_drawdown", "number_of_trades"):
            assert _norm_json(c["metrics"][k]) == _norm_json(full[k]), (fp, k)
        assert c["dataset_hash"] == alone.backtest.dataset_hash


def test_cached_market_data_hands_out_independent_frames(world):
    """The research cache is shared by every cell of a study: a consumer mutating a served frame must not change what
    the next cell reads."""
    from lmf_quant.core.enums import Frequency
    from lmf_quant.research.cache import CachedMarketData

    cache = CachedMarketData(world.svc())
    a, b = date(2021, 1, 4), date(2021, 6, 30)
    first = cache.get_bars(world.asset, Frequency.D1, a, b)
    pristine = first.copy()
    first["close"] = -1.0
    first.iloc[0, :] = 0.0
    again = cache.get_bars(world.asset, Frequency.D1, a, b)
    assert_identical_bits(again, pristine, "bars after the caller mutated its copy")
    sub = cache.get_bars(world.asset, Frequency.D1, date(2021, 2, 1), date(2021, 3, 31))
    sub["close"] = -2.0
    assert_identical_bits(cache.get_bars(world.asset, Frequency.D1, a, b), pristine, "bars after a sub-range mutation")


# --- B. walk-forward truncation invariance -

def _wf(world, cfg, grid, months=(12, 6)):
    return run_walk_forward(world.s, cfg, grid, "sharpe", months[0], months[1], data=world.svc())


def _row_key(r, with_oos=True):
    keys = ["fold", "train_start", "train_end", "test_start", "test_end", "chosen_params", "in_sample"]
    if with_oos:
        keys += ["out_of_sample", "static", "error"]
    return _norm_json({k: r[k] for k in keys})


def _eq(res) -> pd.Series:
    return pd.Series(res.equity["walk_forward"], index=pd.to_datetime(res.equity["dates"]))


@pytest.fixture
def full_run(world):
    cfg = world.cfg()
    res = _wf(world, cfg, WF_GRID)
    assert len(res.folds) == 4 and all(r["out_of_sample"] for r in res.folds)
    assert len({_norm_json(r["chosen_params"]) for r in res.folds}) >= 1
    return cfg, res


def test_each_fold_choice_uses_only_data_up_to_train_end(world, full_run):
    """ORACLE: for each fold, physically delete every observation after ``train_end`` and optimise the grid on the
    train window alone; the walk-forward must have chosen the same parameters with the same in-sample metrics."""
    cfg, res = full_run
    for r in reversed(res.folds):               # delete progressively more of the future
        world.truncate_from(date.fromisoformat(r["train_end"]) + timedelta(days=1))
        train_cfg = world.cfg(start=date.fromisoformat(r["train_start"]), end=date.fromisoformat(r["train_end"]))
        sens = run_sensitivity(world.s, train_cfg, WF_GRID, "sharpe", data=world.svc(), prior=0)
        valid = [c for c in sens.cells if c["valid"]]
        best = max(valid, key=lambda c: c["metrics"]["sharpe"])
        assert r["chosen_params"] == best["params"], r["fold"]
        assert _norm_json(r["in_sample"]) == _norm_json(best["metrics"]), r["fold"]


@pytest.mark.parametrize("k", [2, 3, 4])
def test_changing_the_future_of_fold_k_changes_nothing_before_it(world, full_run, k):
    cfg, res = full_run
    f = res.folds[k - 1]
    cut = date.fromisoformat(f["test_start"])
    world.alter_from(cut)
    alt = _wf(world, cfg, WF_GRID)
    assert len(alt.folds) == len(res.folds)
    # folds that end before the instant: identical in every field (choice, in-sample, test, static)
    for a, b in zip(res.folds[:k - 1], alt.folds[:k - 1], strict=True):
        assert _row_key(a) == _row_key(b), a["fold"]
    # the fold whose TEST window starts at the instant: its choice used train data only
    assert _row_key(res.folds[k - 1], with_oos=False) == _row_key(alt.folds[k - 1], with_oos=False)
    # the train-window cells (the filter of valid cells included) of folds 1..k identical, hashes included
    for (_, a), (_, b) in zip(res.cells_by_fold[:k], alt.cells_by_fold[:k], strict=True):
        assert _norm_json(a) == _norm_json(b)
    # the stitched series before the instant
    e0, e1 = _eq(res), _eq(alt)
    before = e0.index < pd.Timestamp(cut)
    assert before.sum() > 100
    assert_identical_bits(e0[before], e1[e1.index < pd.Timestamp(cut)], "stitched equity before the instant")
    # discrimination: the altered future IS visible after the instant (otherwise this test proves nothing)
    assert _norm_json(res.folds[k - 1]["out_of_sample"]) != _norm_json(alt.folds[k - 1]["out_of_sample"])


@pytest.mark.parametrize("k", [2, 3])
def test_truncating_data_and_period_at_the_end_of_fold_k_reproduces_folds_1_to_k(world, full_run, k):
    cfg, res = full_run
    end_k = date.fromisoformat(res.folds[k - 1]["test_end"])
    world.truncate_from(end_k + timedelta(days=1))
    cut = _wf(world, world.cfg(end=end_k), WF_GRID)
    assert len(cut.folds) == k
    for a, b in zip(res.folds[:k], cut.folds, strict=True):
        assert _row_key(a) == _row_key(b), a["fold"]
    for (_, a), (_, b) in zip(res.cells_by_fold[:k], cut.cells_by_fold, strict=True):
        assert _norm_json(a) == _norm_json(b)
    e0, e1 = _eq(res), _eq(cut)
    assert_identical_bits(e0[e0.index <= e1.index[-1]], e1, "stitched equity of the truncated run")
    # the folds' parameter-change bookkeeping up to k
    assert cut.efficiency["folds"] == k


MID_CASES = [("SMA_CROSSOVER", {"fast_period": 5, "slow_period": 20}, WF_GRID),
             ("MEAN_REVERSION", {"window": 20, "entry_z": 1.5, "exit_z": 0.0}, MR_GRID)]


@pytest.mark.parametrize("strategy,params,grid", MID_CASES, ids=["sma", "mean_reversion"])
def test_truncating_in_the_middle_of_a_window_keeps_the_choice_and_the_equity_prefix(world, strategy, params, grid):
    """Cut INSIDE a test window: the strategy's own normalisation (rolling z-score) must not use the bars after the
    instant, so the equity up to it is bit-identical. A full-sample normalisation changes this prefix (it sees a
    different sample when the data end earlier) - this is the assertion that detects it."""
    cfg = world.cfg(strategy=strategy, parameters=params)
    res = _wf(world, cfg, grid)
    f = res.folds[2]
    mid = date.fromisoformat(f["test_start"]) + timedelta(days=75)
    assert mid < date.fromisoformat(f["test_end"])
    world.truncate_from(mid + timedelta(days=1))
    cut = _wf(world, world.cfg(strategy=strategy, parameters=params, end=mid), grid)
    assert len(cut.folds) == 3
    for a, b in zip(res.folds[:2], cut.folds[:2], strict=True):
        assert _row_key(a) == _row_key(b)
    assert _row_key(res.folds[2], with_oos=False).replace(f["test_end"], "X") ==         _row_key(cut.folds[2], with_oos=False).replace(cut.folds[2]["test_end"], "X")
    e0, e1 = _eq(res), _eq(cut)
    assert e1.index[-1] <= pd.Timestamp(mid)
    # every point of the truncated series except the forced last bar equals the full run's
    assert_identical_bits(e0.loc[e1.index[:-1]], e1.iloc[:-1], "equity prefix")


def test_mean_reversion_walk_forward_is_invariant_to_a_changed_future(world):
    """A strategy that NORMALISES prices (rolling z-score): a full-sample normalisation anywhere would leak the future
    into the past, so the folds before the instant must be bit-identical after the future is replaced."""
    cfg = world.cfg(strategy="MEAN_REVERSION", parameters={"window": 20, "entry_z": 1.5, "exit_z": 0.0})
    res = _wf(world, cfg, MR_GRID)
    assert len(res.folds) == 4
    k = 3
    cut = date.fromisoformat(res.folds[k - 1]["test_start"])
    world.alter_from(cut)
    alt = _wf(world, cfg, MR_GRID)
    for a, b in zip(res.folds[:k - 1], alt.folds[:k - 1], strict=True):
        assert _row_key(a) == _row_key(b)
    assert _row_key(res.folds[k - 1], with_oos=False) == _row_key(alt.folds[k - 1], with_oos=False)
    e0, e1 = _eq(res), _eq(alt)
    assert_identical_bits(e0[e0.index < pd.Timestamp(cut)], e1[e1.index < pd.Timestamp(cut)], "equity before the instant")
    assert _norm_json(res.folds[k - 1]["out_of_sample"]) != _norm_json(alt.folds[k - 1]["out_of_sample"])


# --- B'. pure pieces: folds, stitching, filter -

CASES = [(date(2015, 1, 1), date(2019, 12, 31), 24, 12, "rolling"),
         (date(2015, 1, 1), date(2019, 12, 31), 24, 12, "anchored"),
         (date(2021, 1, 4), date(2023, 12, 29), 12, 6, "rolling"),
         (date(2021, 1, 4), date(2023, 12, 29), 12, 5, "anchored"),
         (date(2020, 3, 31), date(2023, 2, 28), 7, 3, "rolling")]


@pytest.mark.parametrize("start,end,tr,te,mode", CASES)
def test_make_folds_never_lets_a_train_window_see_its_test_window(start, end, tr, te, mode):
    folds = make_folds(start, end, tr, te, mode)
    for f in folds:
        assert f.train_start <= f.train_end < f.test_start <= f.test_end <= end
        assert f.train_end + timedelta(days=1) == f.test_start
        if mode == "anchored":
            assert f.train_start == start
    for a, b in zip(folds, folds[1:], strict=False):          # consecutive, disjoint test windows
        assert a.test_end + timedelta(days=1) == b.test_start
    # no fold's TRAIN window contains a test day of a LATER fold (a leak between folds)
    for i, f in enumerate(folds):
        for later in folds[i + 1:]:
            assert f.train_end < later.test_start


@pytest.mark.parametrize("start,end,tr,te,mode", CASES)
def test_make_folds_is_truncation_invariant(start, end, tr, te, mode):
    full = make_folds(start, end, tr, te, mode)
    for k in range(1, len(full)):
        cut = make_folds(start, full[k - 1].test_end, tr, te, mode)
        assert cut == full[:k]
    # a shorter end inside the last fold only shortens that fold's test window
    last = full[-1]
    mid = last.test_start + timedelta(days=20)
    if mid < last.test_end:
        part = make_folds(start, mid, tr, te, mode)
        assert part[:-1] == full[:len(part) - 1] and part[-1].train_end == last.train_end
        assert part[-1] == Fold(last.train_start, last.train_end, last.test_start, mid)


def _pieces(seed, n_folds=4, n=40):
    rng = np.random.default_rng(seed)
    out, d0 = [], pd.Timestamp("2022-01-03", tz="UTC")
    for k in range(n_folds):
        idx = pd.bdate_range(d0 + pd.Timedelta(days=60 * k), periods=n, tz="UTC")
        out.append(pd.Series(1e5 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))), index=idx))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_stitch_is_causal_bit_for_bit_and_chains_returns_within_tolerance(seed):
    """The chained curve's normalisation (capital, running level) only looks back: stitching fewer pieces, or pieces
    whose later observations are replaced, leaves the earlier part of the curve bit-identical; and each piece's
    returns are preserved within rtol 1e-9 (the chaining rescales, so they are not the same bits)."""
    pieces = _pieces(seed)
    cap = 1e5
    full = _stitch(pieces, cap)
    for j in range(1, len(pieces)):
        part = _stitch(pieces[:j], cap)
        assert_identical_bits(full.iloc[:len(part)], part, "stitched prefix")
    changed = [p.copy() for p in pieces]
    changed[-1] = changed[-1] * np.linspace(1.0, 3.0, len(changed[-1]))
    changed[-1].iloc[0] = pieces[-1].iloc[0]
    alt = _stitch(changed, cap)
    n_before = sum(len(p) for p in pieces[:-1])
    assert_identical_bits(full.iloc[:n_before], alt.iloc[:n_before], "stitched curve before the changed piece")
    assert not np.allclose(full.iloc[n_before:], alt.iloc[n_before:])
    # chaining preserves each piece's own returns, and the first level is the capital of the first piece's start
    off = 0
    for p in pieces:
        seg = full.iloc[off:off + len(p)]
        assert_close(seg.pct_change().iloc[1:].to_numpy(), p.pct_change().iloc[1:].to_numpy(), rtol=1e-9, atol=1e-12, what="piece returns")
        off += len(p)
    assert full.iloc[0] == pytest.approx(pieces[0].iloc[0])
    assert math.isclose(float(full.iloc[len(pieces[0]) ]) / float(full.iloc[len(pieces[0]) - 1]),
                        float(pieces[1].iloc[0]) / cap, rel_tol=1e-12)


def test_the_valid_cell_filter_ignores_invalid_and_non_numeric_metrics(world):
    """Invalid cells never win a fold: with a grid containing an invalid combination the chosen parameters are always
    valid ones, and the choice equals the argmax over the valid cells only."""
    cfg = world.cfg()
    res = _wf(world, cfg, {"fast_period": [3, 20], "slow_period": [15, 40]})
    for r in res.folds:
        assert r["chosen_params"] != {"fast_period": 20, "slow_period": 15}
    for (_, cells), r in zip(res.cells_by_fold, res.folds, strict=True):
        valid = [c for c in cells if c["valid"]]
        assert len(valid) == 3 and len(cells) == 4
        assert r["chosen_params"] == max(valid, key=lambda c: c["metrics"]["sharpe"])["params"]


def test_memoised_growth_series_are_independent_copies(world, monkeypatch):
    """_memo (rate_growth / benchmark_growth) serves copies, like get_bars and daily_rate."""
    from lmf_quant.research.cache import CachedMarketData

    idx = pd.bdate_range("2021-01-04", periods=5, tz="UTC")
    svc = world.svc()
    monkeypatch.setattr(svc, "rate_growth", lambda c, a, b: pd.Series(np.arange(5.0) + 1, index=idx), raising=False)
    monkeypatch.setattr(svc, "benchmark_growth", lambda c, a, b: (pd.Series(np.arange(5.0) + 1, index=idx), "m"),
                        raising=False)
    cache = CachedMarketData(svc)
    a, b = date(2021, 1, 4), date(2021, 1, 8)
    g = cache.rate_growth("CDI", a, b)
    g.iloc[:] = -1.0
    assert cache.rate_growth("CDI", a, b).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    lvl, m = cache.benchmark_growth("IBOV", a, b)
    lvl.iloc[:] = -1.0
    assert cache.benchmark_growth("IBOV", a, b)[0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0] and m == "m"
