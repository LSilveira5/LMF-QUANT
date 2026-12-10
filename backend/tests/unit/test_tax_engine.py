# ruff: noqa: E501
"""Brazilian tax estimate (tax_br_v1) against hand calculations."""

import pandas as pd
import pytest

from lmf_quant.tax import rules as R
from lmf_quant.tax.engine import estimate

IDX = pd.bdate_range("2024-01-02", "2025-12-30")
FLAT = pd.Series(1_000_000.0, index=IDX)
CLS = {"PETR4": "br_stock", "BOVA11": "br_etf", "HGLG11": "br_fii", "CDB1": "fixed_income", "LCI1": "fixed_income_exempt",
       "SPY": "foreign", "BTC": "crypto", "FUNDO": "fund", "IBOV": "none"}


def tr(symbol, entry, exit_, pnl, sales=100_000.0, is_open=False):
    return {"symbol": symbol, "entry_ts": pd.Timestamp(entry, tz="UTC"), "exit_ts": pd.Timestamp(exit_, tz="UTC"), "quantity": 1.0,
            "exit_price": sales, "pnl": pnl, "is_open": is_open}


def run(rows, equity=FLAT, **kw):
    return estimate(pd.DataFrame(rows), equity, CLS, **kw)


def test_classes():
    assert R.tax_class("equity", "STOCK", "BR", None) == "br_stock" and R.tax_class("equity", "BDR", "BR", None) == "br_bdr"
    assert R.tax_class("etf", "ETF", "BR", None) == "br_etf" and R.tax_class("fund", "FUND", "BR", None) == "br_fii"
    assert R.tax_class("equity", "STOCK", "US", None) == "foreign" and R.tax_class("etf", "ETF", "US", None) == "foreign"
    assert R.tax_class("fund", "FUND", "BR", None, provider="cvm_funds") == "fund"
    assert R.tax_class("fixed_income", "BOND", "BR", "CRI_IPCA") == "fixed_income_exempt" and R.tax_class("fixed_income", "BOND", "BR", "CDB_PRE") == "fixed_income"
    assert R.tax_class("crypto", "CRYPTO_SPOT", None, None) == "crypto" and R.tax_class("future", "COMMODITY_FUTURE", "BR", None) == "future"
    assert R.tax_class("index", "INDEX", "BR", None) == "none"
    assert [R.table_rate(R.REGRESSIVE, d) for d in (1, 180, 181, 360, 361, 720, 721)] == [0.225, 0.225, 0.20, 0.20, 0.175, 0.175, 0.15]
    assert R.crypto_tax(1_000_000) == pytest.approx(150_000) and R.crypto_tax(6_000_000) == pytest.approx(5e6 * 0.15 + 1e6 * 0.175)


def test_stock_month_netting_loss_carry_and_the_20k_exemption():
    out = run([tr("PETR4", "2024-01-10", "2024-03-05", -30_000), tr("BOVA11", "2024-01-10", "2024-03-20", 10_000),     # March: net -20 000 carried
               tr("PETR4", "2024-02-01", "2024-04-10", 50_000),                                                         # April: 50 000 - 20 000 = 30 000
               tr("PETR4", "2024-02-01", "2024-06-10", 8_000, sales=15_000),                                            # June: sales <= 20 000 -> exempt
               tr("HGLG11", "2024-02-01", "2024-06-12", 10_000), tr("HGLG11", "2024-02-01", "2024-06-14", -4_000),      # FII pool: 6 000 at 20%
               tr("PETR4", "2024-07-01", "2024-07-01", 5_000), tr("IBOV", "2024-02-01", "2024-08-01", 99_999),          # day trade 20%; no rule
               tr("PETR4", "2025-01-01", "2025-02-01", 77_000, is_open=True)])
    pay = {(p["tax_class"], str(p["due"])): p["tax"] for p in out["payments"]}
    assert pay == {("br_stock", "2024-05-31"): pytest.approx(30_000 * 0.15), ("br_fii", "2024-07-31"): pytest.approx(6_000 * 0.20),
                   ("day_trade", "2024-08-31"): pytest.approx(5_000 * 0.20)}
    assert out["tax_total"] == pytest.approx(4_500 + 1_200 + 1_000) and out["tax_by_year"] == [{"year": 2024, "tax": pytest.approx(6_700)}]
    assert any("sem regra de imposto" in n for n in out["notes"])
    # flat pre-tax equity: the net curve steps down by each payment's fraction on its payment date
    net = pd.Series(out["curve"]["net"], index=out["curve"]["dates"])
    assert net["2024-05-30"] == 1_000_000 and net["2024-05-31"] == pytest.approx(1_000_000 * (1 - 0.0045))
    assert out["net"]["final"] == pytest.approx(1_000_000 * (1 - 0.0045) * (1 - 0.0012) * (1 - 0.001))
    assert out["gross"]["total_return"] == 0.0 and out["tax_share_of_gain"] is None


def test_exempt_month_keeps_the_carried_loss_and_a_loss_in_it_is_carried():
    out = run([tr("PETR4", "2024-01-10", "2024-02-05", -10_000), tr("PETR4", "2024-01-10", "2024-03-05", 9_000, sales=18_000),
               tr("PETR4", "2024-01-10", "2024-04-05", -2_000, sales=5_000), tr("PETR4", "2024-01-10", "2024-05-06", 20_000)])
    assert [(str(p["due"]), p["base"]) for p in out["payments"]] == [("2024-06-30", pytest.approx(8_000))]      # 20 000 - 10 000 - 2 000


def test_fixed_income_funds_foreign_and_crypto():
    out = run([tr("CDB1", "2024-01-02", "2024-06-03", 10_000), tr("CDB1", "2024-01-02", "2025-12-29", 10_000), tr("CDB1", "2024-01-02", "2024-03-01", -5_000),
               tr("LCI1", "2024-01-02", "2024-06-03", 10_000), tr("FUNDO", "2024-01-02", "2025-03-03", 10_000),
               tr("SPY", "2024-01-02", "2024-05-03", -20_000), tr("SPY", "2024-01-02", "2024-09-03", 50_000), tr("SPY", "2025-01-02", "2025-09-03", 10_000),
               tr("BTC", "2024-01-02", "2024-02-06", 9_000, sales=30_000), tr("BTC", "2024-01-02", "2024-03-06", 9_000, sales=40_000),
               tr("BTC", "2024-01-02", "2024-04-08", -9_000, sales=40_000)])
    got = sorted((p["tax_class"], str(p["due"]), round(p["tax"], 2), p["accrued"]) for p in out["payments"])
    assert got == [("crypto", "2024-04-30", 1350.0, False), ("fixed_income", "2024-06-03", 2250.0, False), ("fixed_income", "2025-12-29", 1500.0, False),
                   ("foreign", "2025-05-31", 4500.0, False), ("foreign", "2026-05-31", 1500.0, True), ("fund", "2025-03-03", 1750.0, False)]
    assert out["payments"][-1]["accrued"] and str(out["payments"][-1]["paid_on"]) == "2025-12-30"            # due after the period: deducted on the last bar
    assert {c["tax_class"] for c in out["tax_by_class"]} == {"crypto", "fixed_income", "foreign", "fund"}


def test_net_curve_scales_with_the_portfolio():
    eq = pd.Series([100.0 * 1.001 ** i for i in range(len(IDX))], index=IDX)
    out = run([tr("CDB1", "2024-01-02", "2024-06-03", 5.0)], equity=eq)
    k = list(IDX.strftime("%Y-%m-%d")).index("2024-06-03")
    f = 1 - (5.0 * 0.225) / eq.iloc[k]
    assert out["curve"]["net"][k - 1] == pytest.approx(eq.iloc[k - 1]) and out["curve"]["net"][k] == pytest.approx(eq.iloc[k] * f)
    assert out["net"]["final"] == pytest.approx(eq.iloc[-1] * f) and out["net"]["annual_return"] < out["gross"]["annual_return"]
    assert out["tax_share_of_gain"] == pytest.approx(1.125 / (eq.iloc[-1] - 100.0))
    empty = estimate(pd.DataFrame(), eq, CLS)
    assert empty["tax_total"] == 0.0 and empty["net"]["final"] == pytest.approx(eq.iloc[-1])


def test_fund_investor_come_cotas_and_redemption():
    eq = pd.Series([1000.0 * 1.0005 ** i for i in range(len(IDX))], index=IDX)
    out = estimate(pd.DataFrame(), eq, CLS, profile="fund", fund_type="long_term")
    cc = [p for p in out["payments"] if p["tax_class"] == "come_cotas"]
    assert [str(p["due"]) for p in cc] == ["2024-05-31", "2024-11-29", "2025-05-30", "2025-11-28"]
    q = eq / 1000.0
    first = (q.loc["2024-05-31"] - 1.0) * 0.15
    assert cc[0]["tax"] == pytest.approx(first * 1000.0)
    shares = 1 - first / q.loc["2024-05-31"]
    assert cc[1]["tax"] == pytest.approx(shares * (q.loc["2024-11-29"] - q.loc["2024-05-31"]) * 0.15 * 1000.0)
    assert out["redemption_rate"] == 0.15                                                                     # held 727 days: above 720
    total_gain = sum(p["base"] for p in cc) + (out["payments"][-1]["base"] - sum(p["base"] for p in cc))
    assert out["tax_total"] == pytest.approx(total_gain * out["redemption_rate"])                              # come-cotas is an advance of the same tax
    assert out["net"]["final"] < out["gross"]["final"] and out["net"]["final"] == pytest.approx(out["curve"]["net"][-1])
    eqf = estimate(pd.DataFrame(), eq, CLS, profile="fund", fund_type="equity")
    assert [p["tax_class"] for p in eqf["payments"]] == ["redemption"] and eqf["tax_total"] == pytest.approx((eq.iloc[-1] - 1000.0) * 0.15)
    with pytest.raises(ValueError, match="fund_type"):
        estimate(pd.DataFrame(), eq, CLS, profile="fund", fund_type="x")
