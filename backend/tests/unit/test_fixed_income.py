"""Fixed income: analytic identities, finite-difference checks and official Tesouro prices.

The fixture tests/fixtures/tesouro_direto_sample.csv holds 66 rows copied verbatim from the
official dataset "Taxas dos Títulos Ofertados pelo Tesouro Direto" (Tesouro Transparente,
ODbL), covering both settlement regimes and the 20-November calendar change.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.fixed_income.calendar import BrazilCalendar, national_holidays, tesouro_settlement
from lmf_quant.fixed_income.instruments import tesouro_instrument, us_treasury
from lmf_quant.fixed_income.pricing import FlowSet, price, risk_measures, scenarios, yield_from_price

FIXTURE = Path(__file__).parents[1] / "fixtures" / "tesouro_direto_sample.csv"


# --- calendar --------------------------------------------------------------------------------

def test_national_holidays_2024_include_movable_feasts():
    h = national_holidays(2024)
    # Easter 2024-03-31: Carnival 12-13 Feb, Good Friday 29 Mar, Corpus Christi 30 May
    assert {date(2024, 2, 12), date(2024, 2, 13), date(2024, 3, 29), date(2024, 5, 30), date(2024, 11, 20)} <= h


def test_point_in_time_november_20():
    assert date(2025, 11, 20) not in national_holidays(2025, as_of=date(2022, 12, 29))
    assert date(2025, 11, 20) in national_holidays(2025, as_of=date(2024, 1, 2))
    old, new = BrazilCalendar(date(2022, 12, 29)), BrazilCalendar(date(2024, 1, 2))
    # 2025-11-20 is a Thursday: one business day less under the new law
    assert old.business_days(date(2025, 11, 17), date(2025, 11, 24)) == 5
    assert new.business_days(date(2025, 11, 17), date(2025, 11, 24)) == 4


def test_tesouro_settlement_regimes():
    assert tesouro_settlement(date(2021, 9, 13)) == date(2021, 9, 13)   # D+0
    assert tesouro_settlement(date(2019, 12, 27)) == date(2019, 12, 30)  # D+1 over a weekend
    assert tesouro_settlement(date(2013, 7, 8)) == date(2013, 7, 10)     # 9 July: São Paulo holiday (B3 closed)


# --- pricing engine: analytic identities ---------------------------------------------------------

def test_zero_coupon_duration_equals_maturity():
    fs = FlowSet(np.array([3.0]), np.array([1000.0]))
    rm = risk_measures(fs, 0.10)
    assert rm.price == pytest.approx(1000 / 1.1**3)
    assert rm.macaulay_duration == pytest.approx(3.0)
    assert rm.modified_duration == pytest.approx(3.0 / 1.1)
    assert rm.convexity == pytest.approx(3 * 4 / 1.1**2)


def test_par_bond_prices_at_par_on_coupon_date():
    # annual coupon 8%, yield 8%, exponential compounding: price = 100
    fs = FlowSet(np.array([1.0, 2.0, 3.0]), np.array([8.0, 8.0, 108.0]))
    assert price(fs, 0.08) == pytest.approx(100.0)
    # semiannual 5% nominal at 5% bond-equivalent yield: price = 100
    fs2 = FlowSet(np.arange(1, 11) / 2, np.r_[np.full(9, 2.5), 102.5], "periodic", 2)
    assert price(fs2, 0.05) == pytest.approx(100.0)


@pytest.mark.parametrize("compounding,freq", [("exponential", 1), ("periodic", 2)])
def test_duration_and_convexity_match_finite_differences(compounding, freq):
    fs = FlowSet(np.array([0.4, 0.9, 1.4, 1.9, 2.4]), np.array([3.0, 3.0, 3.0, 3.0, 103.0]), compounding, freq)
    y, h = 0.07, 1e-5
    rm = risk_measures(fs, y)
    p_up, p_dn = price(fs, y + h), price(fs, y - h)
    assert rm.modified_duration == pytest.approx(-(p_up - p_dn) / (2 * h) / rm.price, rel=1e-7)
    assert rm.convexity == pytest.approx((p_up - 2 * rm.price + p_dn) / h**2 / rm.price, rel=1e-4)
    assert rm.dv01 == pytest.approx(rm.modified_duration * rm.price * 1e-4)


@pytest.mark.parametrize("y", [-0.005, 0.0, 0.03, 0.137, 0.9])
def test_price_yield_round_trip(y):
    fs = FlowSet(np.array([0.5, 1.0, 5.0, 12.0]), np.array([4.0, 4.0, 4.0, 104.0]))
    assert yield_from_price(fs, price(fs, y)) == pytest.approx(y, abs=1e-11)


def test_scenarios_full_revaluation_and_convexity_estimate():
    fs = FlowSet(np.array([10.0]), np.array([1000.0]))
    rows = {r["shift_bps"]: r for r in scenarios(fs, 0.10)}
    assert rows[0]["change"] == 0.0
    assert rows[100]["change"] == pytest.approx((1.10 / 1.11) ** 10 - 1)
    # second-order estimate is close for small shifts, and full revaluation is asymmetric (convexity)
    assert rows[25]["duration_convexity_estimate"] == pytest.approx(rows[25]["change"], abs=1e-5)
    assert rows[-100]["change"] > -rows[100]["change"]


# --- instruments --------------------------------------------------------------------------------

def test_ntnb_schedule_semiannual_back_from_maturity():
    inst = tesouro_instrument("Tesouro IPCA+ com Juros Semestrais", date(2035, 5, 15))
    sched = inst.schedule(start=date(2034, 1, 1))
    assert [f.date for f in sched] == [date(2034, 5, 15), date(2034, 11, 15), date(2035, 5, 15), date(2035, 5, 15)]
    assert sched[0].amount == pytest.approx((1.06**0.5 - 1) * 100)
    assert sched[-1].kind == "principal" and sched[-1].amount == 100.0


def test_unsupported_products_are_explicit():
    inst = tesouro_instrument("Tesouro Educa+", date(2035, 12, 15))
    with pytest.raises(DataUnavailableError):
        inst.flow_set(date(2026, 1, 5))


def test_us_treasury_accrued_and_par():
    # 4% note, coupons 15 Feb/15 Aug; settlement exactly on a coupon date: no accrued, par at 4%
    note = us_treasury("T4-2030", date(2030, 8, 15), 0.04)
    fs, acc = note.flow_set(date(2026, 8, 15))
    assert acc == 0.0 and price(fs, 0.04) == pytest.approx(100.0)
    fs, acc = note.flow_set(date(2026, 11, 15))  # 92 of 184 days into the period
    assert acc == pytest.approx(2.0 * 92 / 184)


# --- official Tesouro Direto prices ----------------------------------------------------------------

@pytest.fixture(scope="module")
def official():
    df = pd.read_csv(FIXTURE, sep=";", decimal=",")
    df["base"] = pd.to_datetime(df["Data Base"], format="%d/%m/%Y").dt.date
    df["venc"] = pd.to_datetime(df["Data Vencimento"], format="%d/%m/%Y").dt.date
    return df


def _model(row):
    inst = tesouro_instrument(row["Tipo Titulo"], row["venc"])
    fs, _ = inst.flow_set(tesouro_settlement(row["base"]), calendar_as_of=row["base"])
    return inst, fs


def test_reproduces_official_ltn_and_ntnf_prices(official):
    rows = official[official["Tipo Titulo"].isin(["Tesouro Prefixado", "Tesouro Prefixado com Juros Semestrais"])]
    errs = []
    for _, r in rows.iterrows():
        _, fs = _model(r)
        errs.append(abs(price(fs, r["Taxa Venda Manha"] / 100) - r["PU Venda Manha"]))
    assert max(errs) <= 0.02, max(errs)  # official PU is published with 2 decimals


def test_official_rate_recovered_from_official_price(official):
    r = official[official["Tipo Titulo"] == "Tesouro Prefixado com Juros Semestrais"].iloc[0]
    _, fs = _model(r)
    assert yield_from_price(fs, r["PU Venda Manha"]) == pytest.approx(r["Taxa Venda Manha"] / 100, abs=5e-6)


def test_ipca_bonds_share_one_vna_per_date(official):
    rows = official[official["Tipo Titulo"].isin(["Tesouro IPCA+", "Tesouro IPCA+ com Juros Semestrais"])]
    for day, g in rows.groupby("base"):
        vna = []
        for _, r in g.iterrows():
            _, fs = _model(r)
            vna.append(r["PU Venda Manha"] / (price(fs, r["Taxa Venda Manha"] / 100) / 100))
        vna = np.array(vna)
        assert len(vna) >= 3
        assert np.max(np.abs(vna / np.median(vna) - 1)) < 1e-4, (day, vna)
