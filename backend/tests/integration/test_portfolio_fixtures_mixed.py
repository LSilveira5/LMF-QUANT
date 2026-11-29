"""B4.2a (audit LOW-10): REAL exposure / costs payload fixtures of the multi-asset world - a B3 stock in BRL, a US stock and a
crypto pair in USD converted to the BRL portfolio, a continuous future with rolls - as a long-only run and a run with SHORTS and
LEVERAGE (whose costs show orders filled better than their reference). No committed market data: the world is built inside a
transaction rolled back at the end (``multi_asset_world``), the payloads come from FastAPI's TestClient and are normalized like
the other portfolio fixtures (``test_portfolio_fixtures.normalize``).

Canonical copy ``backend/tests/fixtures/portfolio/mixed_*.json``; UI copy ``frontend/src/lib/__fixtures__/portfolio/mixed_*.json``,
byte-identical (checked when visible). Regenerate: ``test_print_portfolio_mixed_fixtures`` (runs only when named) and
``backend/tools/fixtures/b42a/write_fixtures.py mixed``. Own module: its world must not share a transaction with a committed world (both insert
reference rows)."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from tests.integration.multi_asset_world import build_world
from tests.integration.test_portfolio_fixtures import dumps, normalize
from tests.integration.test_portfolio_research_runs import LONG, SHORT_LEVERAGED, _client

pytestmark = pytest.mark.integration
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "portfolio"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "portfolio"
MARK_BEGIN, MARK_END = "===PORTFOLIO_MIXED_FIXTURE ", "===END_PORTFOLIO_MIXED_FIXTURE==="
NAMES = ("mixed_exposure_long", "mixed_costs_long", "mixed_exposure_short", "mixed_costs_short")


@pytest.fixture(scope="module")
def produced(db_engine, tmp_path_factory):
    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        build_world(s, tmp_path_factory.mktemp("imports"))
        out = {}
        with _client(s) as c:
            for key, cfg in (("long", LONG), ("short", SHORT_LEVERAGED)):
                # B4.2c: these payloads document runs under rules_v10, whose costs show the flipped-fill case (rules_v11 sends no
                # such order); the exposure / costs payloads carry no engine or rules version, so they stay byte-identical
                run = BacktestRunner(s, MarketDataService(s, today=date(2026, 9, 24)),
                                     execution_rules=xr.RULES_V10).run(BacktestConfig(**cfg))
                s.flush()
                out[f"mixed_exposure_{key}"] = c.get(f"/backtests/{run.backtest.id}/exposure").json()
                out[f"mixed_costs_{key}"] = c.get(f"/backtests/{run.backtest.id}/costs").json()
        assert out["mixed_costs_long"]["totals"]["roll"] > 0                                   # futures rolls
        assert out["mixed_costs_short"]["effective"]["orders_filled_better_than_reference"] > 0  # the flipped-fill case
        assert max(out["mixed_exposure_short"]["total"]["short"]) > 0 and max(out["mixed_exposure_short"]["total"]["gross"]) > 1
        assert all(out[k]["reconciliation"]["ok"] is True for k in NAMES)
        yield {k: normalize(v) for k, v in out.items()}
    finally:
        s.close()
        trans.rollback()
        conn.close()


def test_committed_mixed_fixtures_are_what_the_api_returns(produced):
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


@pytest.mark.skipif(not any("test_print_portfolio_mixed_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_portfolio_mixed_fixtures(produced, capsys):
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(produced[k])}{MARK_END}\n")
        sys.stdout.flush()
