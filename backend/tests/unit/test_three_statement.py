# ruff: noqa: E501
"""Three-statement model against a hand calculation; the statements must reconcile."""

import pytest

from lmf_quant.valuation.three_statement import Inputs, ModelError, run

BASE = {"revenue": 1000.0, "cash": 100.0, "nwc": 150.0, "fixed_assets": 800.0, "debt": 400.0, "equity": 500.0}
YEAR = {"growth": 0.10, "ebitda_margin": 0.25, "da_pct": 0.05, "capex_pct": 0.06, "nwc_pct": 0.15, "interest_rate": 0.10,
        "cash_yield": 0.05, "tax_rate": 0.30, "net_borrowing": 0.0, "payout": 0.5}


def inp(years=None, **kw):
    return Inputs(base={**BASE, **kw.pop("base", {})}, years=[dict(YEAR), dict(YEAR)] if years is None else years, wacc=kw.pop("wacc", 0.12),
                  terminal_growth=kw.pop("terminal_growth", 0.03), **kw)


def test_first_year_by_hand_and_the_statements_reconcile():
    out = run(inp(shares=100.0, minority_interest=10.0))
    assert out["base"]["other"] == 100 + 150 + 800 - 400 - 500                   # 150: what the model does not project
    y = out["years"][0]
    assert y["revenue"] == pytest.approx(1100.0) and y["ebitda"] == pytest.approx(275.0) and y["da"] == pytest.approx(55.0)
    assert y["ebit"] == pytest.approx(220.0) and y["interest"] == pytest.approx(40.0) and y["fin_income"] == pytest.approx(5.0)
    assert y["pretax"] == pytest.approx(185.0) and y["tax"] == pytest.approx(55.5) and y["net_income"] == pytest.approx(129.5)
    assert y["nwc"] == pytest.approx(165.0) and y["delta_nwc"] == pytest.approx(15.0) and y["capex"] == pytest.approx(66.0)
    assert y["cfo"] == pytest.approx(129.5 + 55 - 15) and y["cfi"] == pytest.approx(-66.0)
    assert y["dividends"] == pytest.approx(64.75) and y["cff"] == pytest.approx(-64.75)
    assert y["cash"] == pytest.approx(100 + 169.5 - 66 - 64.75) and y["fixed_assets"] == pytest.approx(811.0)
    assert y["debt"] == 400.0 and y["equity"] == pytest.approx(500 + 129.5 - 64.75)
    assert y["fcff"] == pytest.approx(220 * 0.7 + 55 - 66 - 15)
    assert y["net_debt_to_ebitda"] == pytest.approx((400 - y["cash"]) / 275) and y["interest_coverage"] == pytest.approx(275 / 40)
    for r in out["years"]:
        assert r["balance_check"] == pytest.approx(0.0, abs=1e-9)
        assert r["delta_cash"] == pytest.approx(r["cfo"] + r["cfi"] + r["cff"])
    y2 = out["years"][1]
    assert y2["cash"] - y["cash"] == pytest.approx(y2["delta_cash"]) and y2["interest"] == pytest.approx(40.0)
    assert y2["fin_income"] == pytest.approx(y["cash"] * 0.05)
    v = out["valuation"]
    pv = y["fcff"] / 1.12 + y2["fcff"] / 1.12 ** 2
    tv = y2["fcff"] * 1.03 / 0.09
    assert v["pv_explicit"] == pytest.approx(pv) and v["terminal_value"] == pytest.approx(tv)
    assert v["enterprise_value"] == pytest.approx(pv + tv / 1.12 ** 2)
    assert v["equity_value"] == pytest.approx(v["enterprise_value"] - 300 - 10) and v["value_per_share"] == pytest.approx(v["equity_value"] / 100)
    assert any(w["code"] == "terminal_dominates" for w in out["warnings"])


def test_borrowing_losses_and_funding_gap():
    years = [{**YEAR, "net_borrowing": 200.0}, {**YEAR, "ebitda_margin": -0.30, "net_borrowing": -100.0, "payout": 1.0}]
    out = run(inp(years))
    a, b = out["years"]
    assert a["debt"] == 600.0 and b["debt"] == 500.0 and b["interest"] == pytest.approx(60.0)
    assert b["pretax"] < 0 and b["tax"] == 0.0 and b["dividends"] == 0.0           # a loss: no tax, no dividend
    assert b["balance_check"] == pytest.approx(0.0, abs=1e-9)
    assert out["valuation"]["status"] == "refused" and out["valuation"]["equity_value"] is None
    gap = run(inp([{**YEAR, "ebitda_margin": -0.5}], base={"cash": 10.0}))
    assert [w["code"] for w in gap["warnings"]] == ["cash_negative"] and gap["years"][0]["cash"] < 0
    assert gap["years"][0]["net_debt_to_ebitda"] is None                           # EBITDA <= 0: undefined
    assert run(inp([{**YEAR, "interest_rate": 0.0}]))["years"][0]["interest_coverage"] is None


@pytest.mark.parametrize("change, needle", [
    (dict(wacc=0.02), "above terminal growth"), (dict(base={"revenue": 0.0}), "base revenue"),
    (dict(years=[{**YEAR, "tax_rate": 1.0}]), "tax_rate"), (dict(years=[{**YEAR, "payout": 1.5}]), "payout"),
    (dict(years=[{k: v for k, v in YEAR.items() if k != "growth"}]), "'growth' is missing"),
    (dict(years=[{**YEAR, "net_borrowing": -500.0}]), "larger than the debt"),
    (dict(years=[{**YEAR, "da_pct": 0.9}]), "fixed assets"), (dict(years=[]), "between 1 and"),
    (dict(shares=0.0), "shares"), (dict(base={"debt": -1.0}), "cannot be negative"),
])
def test_refusals(change, needle):
    with pytest.raises(ModelError, match=needle):
        run(inp(**change))
