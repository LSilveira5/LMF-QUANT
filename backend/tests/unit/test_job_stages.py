"""B4.1.0b (LOW-4): backtest job stages. ``stage_hook`` -> durable ``message`` prefix -> API ``stage``; no invented fractions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lmf_quant.core.errors import JobCancelled
from lmf_quant.jobs.backtest_job import JobMarketData, job_stage


class FakeCtx:
    def __init__(self, cancel: bool = False):
        self.calls, self.cancel = [], cancel

    def progress(self, fraction, message=None, force=False):
        self.calls.append((fraction, message, force))

    def cancelled(self, fresh: bool = False):
        return self.cancel


def _jmd(ctx, total=None):
    return JobMarketData(MagicMock(), ctx, total)


def test_hook_records_phases_without_fraction_and_dedups():
    ctx = FakeCtx()
    d = _jmd(ctx)
    assert d.stage_hook is not None
    # a fake service calling the hook the way ensure_bars does
    for st in ("planning", "fetching", "fetching", "persisting"):
        d.stage_hook(st, {"kind": "bars", "label": "PETR4"})
    assert ctx.calls == [(None, "planning: bars PETR4", True), (None, "fetching: bars PETR4", True),
                         (None, "persisting: bars PETR4", True)]


def test_hook_propagates_cancel():
    with pytest.raises(JobCancelled):
        _jmd(FakeCtx(cancel=True)).stage_hook("planning", {"kind": "bars", "label": "X"})


def test_get_bars_fraction_only_from_real_count(monkeypatch):
    from lmf_quant.data.service import MarketDataService
    monkeypatch.setattr(MarketDataService, "get_bars", lambda self, asset, *a, **k: None)
    ctx = FakeCtx()
    d = _jmd(ctx, total=4)
    d.get_bars(SimpleNamespace(id=1, symbol="A"))
    assert ctx.calls[0] == (pytest.approx(0.05 + 0.55 * 1 / 4), "loading data: A (1 of 4)", True)
    ctx2 = FakeCtx()
    u = _jmd(ctx2, total=None)       # universe: N unknown -> no invented fraction
    u.get_bars(SimpleNamespace(id=1, symbol="A"))
    assert ctx2.calls == [(None, "loading data: A (listing 1)", True)]


@pytest.mark.parametrize("status,msg,expect", [
    ("queued", None, ("queued", None, False)),
    ("running", "validating", ("planning", None, False)),
    ("running", None, ("planning", None, False)),
    ("running", "planning: bars PETR4", ("planning", "PETR4", False)),
    ("running", "fetching: series 432", ("fetching", "432", False)),
    ("running", "persisting: bars VALE3", ("persisting", "VALE3", False)),
    ("running", "loading data: PETR4 (2 of 5)", ("fetching", "PETR4", True)),
    ("running", "loading data: PETR4 (listing 2)", ("fetching", "PETR4", False)),
    ("running", "running the engine", ("running", None, False)),
    ("succeeded", "Completed.", ("succeeded", None, False)),
    ("failed", "x", ("failed", None, False)),
    ("cancelled", "x", ("cancelled", None, False)),
])
def test_job_stage_mapping(status, msg, expect):
    s = job_stage("backtest", status, msg)
    assert (s["stage"], s["label"], s["determinate"]) == expect


def test_job_stage_counts_and_other_kinds():
    s = job_stage("backtest", "running", "loading data: PETR4 (2 of 5)")
    assert (s["current"], s["total"]) == (2, 5)
    assert job_stage("research", "running", "x") is None


# --- LOW-D: the stage must not go backwards after the engine started -------------------------------------------

def _patched_series(monkeypatch):
    """Parent ensure_series / rate_growth shaped like the real service: a download calls the hook planning -> fetching ->
    persisting; rate_growth loads through self.ensure_series (nested), like the real one."""
    from lmf_quant.data.service import MarketDataService as M

    def ensure_series(self, code, start, end):
        for st in ("planning", "fetching", "persisting"):
            self.stage_hook(st, {"kind": "series", "label": code})
        return {}

    monkeypatch.setattr(M, "ensure_series", ensure_series)
    monkeypatch.setattr(M, "load_series", lambda self, code, s, e, ensure=True: self.ensure_series(code, s, e))
    monkeypatch.setattr(M, "rate_growth", lambda self, code, s, e: self.load_series(code, s, e))
    monkeypatch.setattr(M, "get_bars", lambda self, asset, *a, **k: None)


def _msgs(ctx):
    return [m for _, m, _ in ctx.calls]


def test_stage_returns_to_running_after_a_post_engine_download(monkeypatch):
    _patched_series(monkeypatch)
    ctx = FakeCtx()
    d = _jmd(ctx, total=1)
    d.get_bars(SimpleNamespace(id=1, symbol="A"))                 # last listing -> engine started
    d.rate_growth("CDI", None, None)                              # risk-free download after that
    assert _msgs(ctx) == ["loading data: A (1 of 1)", "running the engine", "planning: series CDI",
                          "fetching: series CDI", "persisting: series CDI", "running the engine"]


def test_universe_engine_start_is_reported_at_the_first_engine_only_call(monkeypatch):
    _patched_series(monkeypatch)
    ctx = FakeCtx()
    d = _jmd(ctx, total=None)
    d.get_bars(SimpleNamespace(id=1, symbol="A"))
    assert "running the engine" not in _msgs(ctx)                 # N unknown: not claimed while listings load
    d.rate_growth("CDI", None, None)
    m = _msgs(ctx)
    assert m[1] == "running the engine" and m[-1] == "running the engine" and "persisting: series CDI" in m


def test_download_phase_series_call_does_not_claim_running(monkeypatch):
    _patched_series(monkeypatch)
    ctx = FakeCtx()
    d = _jmd(ctx, total=3)
    d.ensure_series("CDI", None, None)                             # before the engine started (e.g. download phase)
    assert "running the engine" not in _msgs(ctx)
