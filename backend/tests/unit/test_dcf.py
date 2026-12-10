# ruff: noqa: E501
"""DCF, sensitivity, multiples, reverse DCF and Monte Carlo (``valuation.dcf``) against hand calculations."""

import numpy as np
import pytest

from lmf_quant.valuation.dcf import (
    DCFError,
    Dist,
    assumptions,
    dcf,
    implied_growth,
    monte_carlo,
    multiples_value,
    project,
    sensitivity,
)

BASE = dict(revenue0=1000.0, years=3, growth=0.10, ebit_margin=0.20, tax_rate=0.30, da_pct=0.05, capex_pct=0.06,
            nwc_pct=0.10, wacc=0.12, terminal="gordon", terminal_growth=0.03, net_debt=300.0, minority_interest=20.0,
            shares=100.0)


def a(**kw):
    return assumptions(**{**BASE, **kw})


def test_projection_and_gordon_value_by_hand():
    r = dcf(a())
    assert r.status == "ok"
    rev = [1100.0, 1210.0, 1331.0]
    fcff = []
    prev = 1000.0
    for x in rev:
        fcff.append(x * 0.20 * 0.70 + 0.05 * x - 0.06 * x - 0.10 * (x - prev))
        prev = x
    assert [y["revenue"] for y in r.years] == pytest.approx(rev)
    assert [y["fcff"] for y in r.years] == pytest.approx(fcff)
    assert r.years[0]["fcff"] == pytest.approx(154.0 + 55.0 - 66.0 - 10.0)          # 133
    pv = sum(f / 1.12 ** (i + 1) for i, f in enumerate(fcff))
    tv = fcff[-1] * 1.03 / (0.12 - 0.03)
    assert r.pv_explicit == pytest.approx(pv) and r.terminal_value == pytest.approx(tv)
    assert r.enterprise_value == pytest.approx(pv + tv / 1.12 ** 3)
    assert r.equity_value == pytest.approx(r.enterprise_value - 320.0)
    assert r.value_per_share == pytest.approx(r.equity_value / 100.0)
    assert r.terminal_share == pytest.approx(r.pv_terminal / r.enterprise_value)


def test_paths_per_year_and_exit_multiple():
    r = dcf(a(growth=[0.10, 0.05, 0.0], ebit_margin=[0.20, 0.25, 0.30], terminal="multiple", exit_multiple=8.0, terminal_growth=None))
    assert [y["revenue"] for y in r.years] == pytest.approx([1100.0, 1155.0, 1155.0])
    last = r.years[-1]
    assert last["ebitda"] == pytest.approx(1155.0 * 0.30 + 0.05 * 1155.0)
    assert r.terminal_value == pytest.approx(last["ebitda"] * 8.0)
    assert last["delta_nwc"] == pytest.approx(0.0)


def test_a_loss_year_pays_no_tax():
    rows = project(a(ebit_margin=[-0.10, 0.20, 0.20]))
    assert rows[0]["tax"] == 0.0 and rows[0]["nopat"] == pytest.approx(-110.0)
    assert rows[1]["tax"] == pytest.approx(1210.0 * 0.20 * 0.30)


def test_refusals_are_explicit():
    with pytest.raises(DCFError, match="must be above terminal growth"):
        a(wacc=0.03, terminal_growth=0.03)
    with pytest.raises(DCFError, match="needs terminal_growth"):
        a(terminal_growth=None)
    with pytest.raises(DCFError, match="positive exit_multiple"):
        a(terminal="multiple", exit_multiple=None)
    with pytest.raises(DCFError, match="base revenue must be positive"):
        a(revenue0=0.0)
    with pytest.raises(DCFError, match="one value per projected year"):
        a(growth=[0.1, 0.1])
    with pytest.raises(DCFError, match="years must be between"):
        a(years=0)
    with pytest.raises(DCFError, match="tax_rate"):
        a(tax_rate=1.0)
    with pytest.raises(DCFError, match="not a finite"):
        a(wacc=float("nan"))
    with pytest.raises(DCFError, match="shares must be positive"):
        a(shares=0)
    negative = dcf(a(ebit_margin=-0.05))
    assert negative.status == "refused" and "not positive" in negative.reason and negative.enterprise_value is None
    assert dcf(a(ebit_margin=-0.10, terminal="multiple", exit_multiple=8.0)).status == "refused"


def test_sensitivity_grid_matches_single_runs_and_marks_refused_cells():
    s = sensitivity(a(), [0.10, 0.12, 0.14], [0.02, 0.03, 0.11])
    assert s["rows"] == "wacc" and s["columns"] == "terminal_growth" and s["measure"] == "value_per_share"
    assert s["values"][1][1] == pytest.approx(dcf(a()).value_per_share)
    assert s["values"][0][0] == pytest.approx(dcf(a(wacc=0.10, terminal_growth=0.02)).value_per_share)
    assert s["values"][0][2] is None                          # wacc 10% <= g 11%: refused, not a number
    assert s["values"][2][0] < s["values"][1][0] < s["values"][0][0]       # higher discount rate, lower value
    m = sensitivity(a(terminal="multiple", exit_multiple=8.0), [0.10, 0.12], [6.0, 8.0])
    assert m["columns"] == "exit_multiple" and m["values"][1][1] > m["values"][1][0]
    assert sensitivity(a(shares=None), [0.12], [0.03])["measure"] == "equity_value"


def test_multiples():
    ev = multiples_value(260.0, 7.0, "ev", net_debt=300.0, minority_interest=20.0, shares=100.0)
    assert ev == {"enterprise_value": 1820.0, "equity_value": 1500.0, "value_per_share": 15.0}
    pe = multiples_value(105.0, 10.0, "equity", net_debt=300.0, shares=100.0)
    assert pe == {"enterprise_value": None, "equity_value": 1050.0, "value_per_share": 10.5}
    with pytest.raises(DCFError, match="not positive"):
        multiples_value(-5.0, 10.0, "equity")
    with pytest.raises(DCFError, match="multiple must be positive"):
        multiples_value(5.0, 0.0, "ev")


def test_reverse_dcf_recovers_the_growth_that_was_used():
    target = dcf(a(growth=0.07)).equity_value
    out = implied_growth(a(growth=0.0), target)
    assert out["status"] == "ok" and out["growth"] == pytest.approx(0.07, abs=1e-5)
    far = implied_growth(a(), 1e12)
    assert far["status"] == "not_found" and far["growth"] is None


def test_monte_carlo_is_reproducible_and_counts_refused_draws():
    d = {"growth": Dist("normal", mean=0.10, sd=0.03), "wacc": Dist("normal", mean=0.12, sd=0.01, clip_low=0.06),
         "ebit_margin": Dist("triangular", low=0.15, mode=0.20, high=0.24)}
    one = monte_carlo(a(), d, 2000, seed=42, price=10.0)
    two = monte_carlo(a(), dict(reversed(list(d.items()))), 2000, seed=42, price=10.0)
    assert one == two                                                   # same seed, same numbers, whatever the dict order
    assert one["valid"] + one["refused"] == 2000 and one["sampled"] == ["ebit_margin", "growth", "wacc"]
    assert one["percentiles"]["5"] < one["percentiles"]["50"] < one["percentiles"]["95"]
    assert abs(one["percentiles"]["50"] - dcf(a()).value_per_share) / dcf(a()).value_per_share < 0.10
    assert 0.0 <= one["prob_above_price"] <= 1.0 and sum(one["histogram"]["counts"]) <= one["valid"]
    assert monte_carlo(a(), d, 2000, seed=43)["mean"] != one["mean"]
    # a wide terminal-growth distribution crosses the wacc: those draws are refused and counted
    wide = monte_carlo(a(), {"terminal_growth": Dist("normal", mean=0.10, sd=0.05)}, 1000, seed=1)
    assert wide["refused"] > 100 and wide["valid"] + wide["refused"] == 1000
    # zero dispersion reproduces the deterministic value
    flat = monte_carlo(a(), {"growth": Dist("normal", mean=0.10, sd=0.0)}, 100, seed=5)
    assert flat["mean"] == pytest.approx(dcf(a()).value_per_share) and flat["sd"] == pytest.approx(0.0, abs=1e-9)


def test_monte_carlo_refuses_bad_requests():
    with pytest.raises(DCFError, match="draws must be"):
        monte_carlo(a(), {"growth": Dist("normal", mean=0.1, sd=0.1)}, 10, seed=1)
    with pytest.raises(DCFError, match="cannot sample"):
        monte_carlo(a(), {"net_debt": Dist("normal", mean=0.1, sd=0.1)}, 100, seed=1)
    with pytest.raises(DCFError, match="at least one"):
        monte_carlo(a(), {}, 100, seed=1)
    with pytest.raises(DCFError, match="triangular"):
        monte_carlo(a(), {"growth": Dist("triangular", low=0.2, mode=0.1, high=0.3)}, 100, seed=1)
    assert np.isfinite(dcf(a()).enterprise_value)
