"""Synthetic CDI / IPCA+ accrual (fixed_income.synthetic): contracts, holidays, point in time, truncation."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.availability import DEFAULT_DAILY, SERIES_PUBLICATION, Publication, available_at
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.fixed_income.vna import ntnb_vna_15ths

CAL = BrazilCalendar()


def _cdi(start="2023-11-01", end="2025-12-31", seed=1) -> pd.Series:
    days = [d.date() for d in pd.date_range(start, end) if CAL.is_business_day(d.date())]
    rng = np.random.default_rng(seed)
    return pd.Series(0.045 + rng.normal(0, 0.002, len(days)), index=pd.DatetimeIndex(days))


def _ipca(start="2023-01-01", end="2026-06-01", seed=2) -> pd.Series:
    months = pd.date_range(start, end, freq="MS")
    rng = np.random.default_rng(seed)
    return pd.Series(np.round(0.4 + rng.normal(0, 0.3, len(months)), 2), index=months)


# every observation published one minute after its date (no projection anywhere)
EARLY = Publication(0, pd.Timedelta(minutes=1))


CDI100 = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 7, 1), 1000.0, "percent", 100.0)
CDI110 = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 7, 1), 1000.0, "percent", 110.0)
CDIS = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 7, 1), 1000.0, "spread", spread_pct=1.5)
IPCA6 = syn.IndexedTerms("IPCA", date(2024, 1, 15), date(2026, 1, 15), 1000.0, spread_pct=6.0)


def test_rate_labels():
    assert CDI110.label == "110% do CDI"
    assert syn.rate_label("CDI", cdi_mode="percent", cdi_pct=112.5) == "112,5% do CDI"
    assert CDIS.label == "CDI + 1,50% a.a."
    assert syn.rate_label("CDI", cdi_mode="spread", spread_pct=-0.25) == "CDI − 0,25% a.a."
    assert IPCA6.label == "IPCA + 6,00% a.a."
    assert syn.rate_label("PRE", rate_pct=12.5) == "12,50% a.a."


@pytest.mark.parametrize("kw", [
    dict(indexer="CDI", cdi_mode=None, cdi_pct=110.0),
    dict(indexer="CDI", cdi_mode="percent", cdi_pct=None),
    dict(indexer="CDI", cdi_mode="percent", cdi_pct=110.0, spread_pct=1.0),
    dict(indexer="CDI", cdi_mode="spread", spread_pct=None),
    dict(indexer="IPCA", spread_pct=None),
    dict(indexer="IPCA", spread_pct=6.0, cdi_mode="percent"),
    dict(indexer="IGPM", spread_pct=6.0),
])
def test_invalid_terms(kw):
    with pytest.raises(ValidationError):
        syn.IndexedTerms(issue=date(2024, 1, 2), maturity=date(2025, 1, 2), **kw)


def test_cdi_100_110_and_spread_contracts():
    cdi = _cdi()
    dates = syn.bar_dates(CDI100.issue, CDI100.maturity, date(2030, 1, 1))
    in_period = cdi[(cdi.index >= pd.Timestamp(CDI100.issue))]
    for t, factor in ((CDI100, 1 + in_period / 100), (CDI110, 1 + 1.10 * in_period / 100),
                      (CDIS, (1 + in_period / 100) * 1.015 ** (1 / 252))):
        s = syn.cdi_accrual(t, dates, cdi, EARLY)
        assert s.stopped is None and s.dates == dates and max(s.projected) == 0 and not s.calendar_mismatches
        assert s.values[0] == 1000.0                                   # issue: no accrual
        growth = factor.cumprod()
        for d, v in zip(s.dates[1:], s.values[1:], strict=True):       # rate of day i earned from i to i+1
            assert v == pytest.approx(1000 * growth[growth.index < pd.Timestamp(d)].iloc[-1], rel=1e-13)
    # 100% CDI is exactly the accumulated CDI index of the platform (rate_growth convention)
    s100 = syn.cdi_accrual(CDI100, dates, cdi, EARLY)
    idx = (1 + in_period / 100).cumprod().shift(1).fillna(1.0)
    assert s100.values[-1] == pytest.approx(1000 * idx.loc[pd.Timestamp(CDI100.maturity)], rel=1e-13)
    assert s100.dates[-1] == CDI100.maturity


def test_cdi_holidays_do_not_accrue():
    cdi = _cdi()
    dates = syn.bar_dates(CDI100.issue, CDI100.maturity, date(2030, 1, 1))
    assert date(2024, 2, 12) not in dates and date(2024, 2, 13) not in dates        # Carnival 2024
    s = pd.Series(syn.cdi_accrual(CDIS, dates, cdi, EARLY).values, index=dates)
    friday = cdi.loc["2024-02-09"]
    # Fri 9 -> Wed 14: only Friday's rate (one business day of CDI and of the spread)
    assert s[date(2024, 2, 14)] / s[date(2024, 2, 9)] == pytest.approx((1 + friday / 100) * 1.015 ** (1 / 252),
                                                                       rel=1e-14)


def test_cdi_point_in_time_platform_rule_projects_the_unpublished_day():
    cdi = _cdi()
    avail = DEFAULT_DAILY          # usable from the end of the day of the NEXT observation
    dates = syn.bar_dates(CDI100.issue, date(2024, 6, 28), date(2030, 1, 1))
    s = syn.cdi_accrual(CDI110, dates, cdi, avail)
    assert s.stopped is None and set(s.projected[1:]) == {1}   # the previous business day is never published yet
    d = date(2024, 3, 6)                                    # Wednesday: CDI of Mon 4 published, Tue 5 not yet
    k = s.dates.index(d)
    assert s.last_published[k] == date(2024, 3, 4)
    known = cdi[(cdi.index >= pd.Timestamp(CDI110.issue)) & (cdi.index <= pd.Timestamp("2024-03-04"))]
    expected = 1000 * float((1 + 1.1 * known / 100).prod()) * (1 + 1.1 * cdi.loc["2024-03-04"] / 100)
    assert s.values[k] == pytest.approx(expected, rel=1e-13)


def test_cdi_no_look_ahead_and_truncation():
    cdi = _cdi()
    dates = syn.bar_dates(CDI100.issue, CDI100.maturity, date(2030, 1, 1))
    full = syn.cdi_accrual(CDIS, dates, cdi, DEFAULT_DAILY)
    for cut in (date(2024, 3, 15), date(2024, 11, 20), date(2025, 2, 3)):
        trunc_obs = cdi[cdi.index <= pd.Timestamp(cut)]
        tr = syn.cdi_accrual(CDIS, [d for d in dates if d <= cut], trunc_obs,
                             DEFAULT_DAILY)
        n = len(tr.dates)
        assert n and tr.dates == full.dates[:n] and tr.values == full.values[:n]   # bit for bit
    # a change of the CDI of day X reaches only bars valued after its publication (end of the next business day)
    x = pd.Timestamp("2024-05-08")
    bumped = cdi.copy()
    bumped[x] += 0.01
    b = syn.cdi_accrual(CDIS, dates, bumped, DEFAULT_DAILY)
    changed = [d for d, v1, v2 in zip(full.dates, full.values, b.values, strict=True) if v1 != v2]
    avail_x = available_at(cdi.index, DEFAULT_DAILY)[cdi.index.get_loc(x)]
    assert avail_x == pd.Timestamp("2024-05-10", tz="UTC")
    assert changed[0] == date(2024, 5, 10) and all(syn.valuation_instant(d) >= avail_x for d in changed)
    # the bar of X+1 accrues day X at the PROJECTION (last published: X-1)
    assert full.last_published[full.dates.index(date(2024, 5, 9))] == date(2024, 5, 7)


def test_cdi_stops_when_the_index_stops():
    cdi = _cdi(end="2024-06-14")
    dates = syn.bar_dates(CDI100.issue, CDI100.maturity, date(2030, 1, 1))
    s = syn.cdi_accrual(CDI100, dates, cdi, DEFAULT_DAILY)
    assert s.stopped and "DATA NOT AVAILABLE" in s.stopped
    assert s.dates[-1] < date(2024, 6, 28) and s.dates == dates[:len(s.dates)]


def test_ipca_matches_the_ntnb_vna_convention_when_everything_is_published():
    ipca = _ipca(start="2000-07-01")
    dates = syn.bar_dates(IPCA6.issue, IPCA6.maturity, date(2030, 1, 1))
    s = pd.Series(syn.ipca_accrual(IPCA6, dates, ipca, EARLY).values, index=dates)
    v15 = ntnb_vna_15ths(ipca)
    for d in (date(2024, 4, 15), date(2025, 1, 15), date(2025, 7, 15)):
        du = CAL.business_days(IPCA6.issue, d)
        expected = 1000 * v15[pd.Timestamp(d)] / v15[pd.Timestamp(IPCA6.issue)] * 1.06 ** (du / 252)
        assert s[d] == pytest.approx(expected, rel=1e-12)
    assert s.iloc[0] == 1000.0
    # between 15ths: pro rata (exponential, business days) with the IPCA of the period's month
    d = date(2024, 5, 3)
    a = date(2024, 4, 15)
    frac = CAL.business_days(a, d) / CAL.business_days(a, date(2024, 5, 15))
    base = v15[pd.Timestamp(a)] / v15[pd.Timestamp(IPCA6.issue)] * (1 + ipca[pd.Timestamp("2024-04-01")] / 100) ** frac
    assert s[d] == pytest.approx(1000 * base * 1.06 ** (CAL.business_days(IPCA6.issue, d) / 252), rel=1e-12)


def test_ipca_publication_lag_projection_no_look_ahead_and_truncation():
    ipca = _ipca()
    pub = SERIES_PUBLICATION["IPCA"]                        # 45 days from the month start, end of the day
    t = syn.IndexedTerms("IPCA", date(2024, 2, 20), date(2025, 12, 16), 1000.0, spread_pct=6.0)
    dates = syn.bar_dates(t.issue, t.maturity, date(2030, 1, 1))
    full = syn.ipca_accrual(t, dates, ipca, pub)
    assert full.stopped is None and full.dates == dates and 1 <= max(full.projected) <= syn.MAX_PROJECTED_MONTHS
    # at 2024-03-05 the last published IPCA is January (Feb 1 + 45 d = Mar 17): Feb (issue month) is projected
    k = full.dates.index(date(2024, 3, 5))
    assert full.last_published[k] == date(2024, 1, 1) and full.projected[k] == 1
    filled = ipca.copy()
    filled[pd.Timestamp("2024-02-01")] = ipca[pd.Timestamp("2024-01-01")]
    alt = syn.ipca_accrual(t, dates, filled, EARLY)
    assert full.values[k] == pytest.approx(alt.values[k], rel=1e-14)        # projection = last published value
    # changing February's IPCA moves only bars valued after its publication (2024-03-18 00:00 UTC)
    bumped = ipca.copy()
    bumped[pd.Timestamp("2024-02-01")] += 0.5
    b = syn.ipca_accrual(t, dates, bumped, pub)
    changed = [d for d, v1, v2 in zip(full.dates, full.values, b.values, strict=True) if v1 != v2]
    assert changed[0] == date(2024, 3, 18)
    assert all(syn.valuation_instant(d) >= pd.Timestamp("2024-03-18", tz="UTC") for d in changed)
    # truncation: the series up to t is identical whatever the later observations / final date
    for cut in (date(2024, 3, 17), date(2024, 9, 30), date(2025, 3, 14)):
        obs = ipca[ipca.index <= pd.Timestamp(cut)]
        tr = syn.ipca_accrual(t, [d for d in dates if d <= cut], obs, pub)
        n = len(tr.dates)
        assert n and tr.dates == full.dates[:n] and tr.values == full.values[:n]


def test_ipca_stops_when_publication_stops_and_at_gaps():
    ipca = _ipca(end="2024-08-01")
    pub = SERIES_PUBLICATION["IPCA"]
    s = syn.ipca_accrual(IPCA6, syn.bar_dates(IPCA6.issue, IPCA6.maturity, date(2030, 1, 1)), ipca,
                         pub)
    assert s.stopped and "DATA NOT AVAILABLE" in s.stopped and s.dates[-1] < date(2024, 11, 15)
    gap = _ipca().drop(pd.Timestamp("2024-03-01"))
    g = syn.ipca_accrual(IPCA6, [date(2024, 6, 3)], gap, EARLY)
    assert not g.dates and "2024-03" in g.stopped and "missing from the database" in g.stopped


def test_bar_dates_are_business_days_and_end_at_maturity():
    d = syn.bar_dates(date(2024, 11, 18), date(2024, 11, 22), date(2030, 1, 1))
    assert d == [date(2024, 11, 18), date(2024, 11, 19), date(2024, 11, 21), date(2024, 11, 22)]   # 20/11 holiday
    assert syn.bar_dates(date(2024, 11, 18), date(2024, 11, 22), date(2024, 11, 19))[-1] == date(2024, 11, 19)
    assert syn.valuation_instant(date(2024, 1, 2)) == pd.Timestamp("2024-01-02", tz="UTC")


# --- red-team rt7 regressions (inverted: each attack must now fail) ------------------------------------------------

def test_rt7_m3_cdi_stale_database_stops_instead_of_projecting():
    """M3: the database lacks CDIs that were already published (update failed / delayed): the series stops at the
    first bar that needs one - the tolerance of 5 projected days no longer absorbs it."""
    cdi = _cdi(end="2024-03-31")
    t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2024, 12, 2), 1000.0, "percent", 100.0)
    dates = syn.bar_dates(t.issue, t.maturity, date(2024, 3, 15))
    stale = cdi[cdi.index < pd.Timestamp("2024-03-11")]          # 4 business days behind
    s = syn.cdi_accrual(t, dates, stale, DEFAULT_DAILY)
    assert s.dates[-1] == date(2024, 3, 12) and set(s.projected[1:]) == {1}   # only the genuinely unpublished day
    assert "2024-03-11" in s.stopped and "missing from the database" in s.stopped
    full = syn.cdi_accrual(t, dates, cdi, DEFAULT_DAILY)
    assert s.values == full.values[:len(s.values)]


def test_rt7_m3_download_time_invariance_cdi_and_ipca():
    """A mark made on day T with only what was downloadable then equals the complete mark on every bar <= T (the
    expected publication instant comes from the rule and the calendar, not from the next row of the database)."""
    cdi = _cdi(end="2024-03-31")
    t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2024, 12, 2), 1000.0, "percent", 100.0)
    dates = syn.bar_dates(t.issue, t.maturity, date(2024, 3, 15))
    sa = syn.cdi_accrual(t, dates, cdi[cdi.index < pd.Timestamp("2024-03-14")], DEFAULT_DAILY)
    sb = syn.cdi_accrual(t, dates, cdi[cdi.index < pd.Timestamp("2024-03-15")], DEFAULT_DAILY)
    assert sa.stopped is None and sa.dates == dates and sa.values == sb.values
    ipca = _ipca(start="2021-06-01", end="2023-03-01")
    pub = SERIES_PUBLICATION["IPCA"]
    ti = syn.IndexedTerms("IPCA", date(2022, 1, 20), date(2022, 12, 15), 1000.0, spread_pct=5.0)
    tdates = syn.bar_dates(ti.issue, ti.maturity, date(2030, 1, 1))
    full = syn.ipca_accrual(ti, tdates, ipca, pub)
    av = available_at(ipca.index, pub)
    for T in tdates[::7]:
        tr = ipca[np.asarray(av <= pd.Timestamp(T, tz="UTC") + pd.Timedelta(days=1))]   # downloadable on day T
        part = syn.ipca_accrual(ti, [d for d in tdates if d <= T], tr, pub)
        assert part.stopped is None and part.values == full.values[:len(part.values)], T


def test_rt7_m1_ipca_redemption_is_projected_and_reported():
    """M1: under the 45-day rule the IPCA of the month before maturity is not published at 00:00 UTC of a maturity
    on the 15th: the redemption bar is projected (kept, PIT) and ``redemption_check`` reports the ex-post value."""
    vals = {"2022-01": 0.54, "2022-02": 1.01, "2022-03": 1.62, "2022-04": 1.06, "2022-05": 0.47, "2022-06": 0.67,
            "2022-07": -0.68, "2022-08": -0.36}
    ipca = pd.Series(list(vals.values()), index=pd.DatetimeIndex([pd.Timestamp(k + "-01") for k in vals]))
    t = syn.IndexedTerms("IPCA", date(2022, 3, 15), date(2022, 8, 15), 1000.0, spread_pct=5.0)
    s = syn.ipca_accrual(t, syn.bar_dates(t.issue, t.maturity, date(2030, 1, 1)), ipca, SERIES_PUBLICATION["IPCA"])
    assert s.dates[-1] == t.maturity and s.projected[-1] == 2 and s.last_published[-1] == date(2022, 6, 1)
    r = syn.redemption_check(t, ipca, s.values[-1], s.projected[-1])
    assert r["unit"] == "month(s)" and r["difference"] == pytest.approx(1.0067 / (1 - 0.0068) - 1, rel=1e-9)


def test_rt7_l5_cdi_redemption_projects_the_last_business_day():
    days = [d.date() for d in pd.date_range("2023-11-01", "2024-07-31") if CAL.is_business_day(d.date())]
    cdi = pd.Series([0.04] * len(days), index=pd.DatetimeIndex(days))
    cdi[cdi.index >= pd.Timestamp("2024-06-28")] = 0.05           # step on the last business day before maturity
    t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2024, 7, 1), 1000.0, "percent", 100.0)
    s = syn.cdi_accrual(t, syn.bar_dates(t.issue, t.maturity, date(2030, 1, 1)), cdi, DEFAULT_DAILY)
    assert s.dates[-1] == t.maturity and s.projected[-1] == 1
    r = syn.redemption_check(t, cdi, s.values[-1], s.projected[-1])
    assert r["unit"] == "business day(s)" and r["difference"] == pytest.approx(1.0004 / 1.0005 - 1, rel=1e-9)
    assert syn.redemption_check(t, cdi, s.values[-1], 0)["difference"] is None
