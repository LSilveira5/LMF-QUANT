"""Real providers (network). Run with: pytest -m network"""

from datetime import date

import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.bcb_sgs import BCBProvider
from lmf_quant.data.providers.fred import FREDProvider
from lmf_quant.data.providers.us_treasury import USTreasuryProvider

pytestmark = pytest.mark.network


def test_bcb_sgs_ipca_monthly():
    df = BCBProvider().fetch_series("433", date(2024, 1, 1), date(2024, 6, 30))
    assert len(df) == 6 and df.index[0].date() == date(2024, 1, 1)
    assert df["value"].between(-2, 3).all()


def test_bcb_tr_keeps_period_end():
    df = BCBProvider().fetch_series("226", date(2024, 1, 1), date(2024, 1, 10))
    assert "period_end" in df.columns and (df["period_end"] > df.index).all()


def test_bcb_ptax_closing_bulletin_one_per_day():
    df = BCBProvider().fetch_series("PTAX:JPY", date(2024, 1, 1), date(2024, 1, 31))
    assert df.index.is_unique and 15 <= len(df) <= 23
    assert df["value"].between(0.02, 0.05).all()


def test_bcb_fx_is_cut_at_the_real():
    df = BCBProvider().fetch_series("1", date(1994, 1, 1), date(1994, 7, 15))
    assert df.index.min().date() >= date(1994, 7, 1)


def test_fred_csv_without_key_and_missing_values_dropped():
    df = FREDProvider(api_key="").fetch_series("DGS10", date(2023, 12, 20), date(2024, 1, 2))
    assert "2023-12-25" not in {str(d.date()) for d in df.index}  # holiday cell is empty -> dropped
    assert df["value"].notna().all()


def test_fred_unknown_series():
    with pytest.raises(DataUnavailableError):
        FREDProvider(api_key="").fetch_series("NOTAREALSERIESXYZ", date(2024, 1, 1), date(2024, 1, 5))


def test_us_treasury_par_curve():
    df = USTreasuryProvider().fetch_curve(date(2024, 1, 2), date(2024, 1, 5))
    day = df[df["date"] == "2024-01-02"]
    assert {"3M", "2Y", "10Y", "30Y"} <= set(day["tenor"])
    assert day["value"].between(0, 10).all()
