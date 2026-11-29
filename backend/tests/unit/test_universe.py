"""Universe engine (B2): filters, ranking slices, point-in-time data, causality, survivorship."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.universe.config import UniverseConfig
from lmf_quant.universe.engine import UniverseInputs, attribute_panels, membership_panel, select

IDX = pd.bdate_range("2021-01-01", periods=400, tz="UTC")


def inputs(n=6, seed=0, **kw):
    rng = np.random.default_rng(seed)
    syms = [f"S{i}" for i in range(n)]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (len(IDX), n)) * np.linspace(0.5, 2, n),
                                               axis=0)), index=IDX, columns=syms)
    vol = pd.DataFrame(np.tile(np.geomspace(1e3, 1e6, n), (len(IDX), 1)), index=IDX, columns=syms)
    present = close.notna()
    for k, v in kw.items():
        if k == "late":           # symbol listed late: no bars before bar v
            s, bar = v
            close.iloc[:bar, syms.index(s)] = np.nan
        if k == "delisted":       # symbol stops trading at bar v
            s, bar = v
            close.iloc[bar:, syms.index(s)] = np.nan
    present = close.notna()
    return UniverseInputs(IDX, syms, present, close, close * vol, close, 252.0,
                          static={s: {"asset_class": "equity" if i % 2 == 0 else "etf", "exchange": "BVMF",
                                      "currency": "BRL", "country": "BR"} for i, s in enumerate(syms)})


def members(res, date):
    row = res.side.loc[date]
    return sorted(row[row > 0].index), sorted(row[row < 0].index)


def test_static_universe_follows_trading_life():
    inp = inputs(late=("S1", 100), delisted=("S2", 250))
    res = select(UniverseConfig(type="static", rebalance="M"), inp)
    first = res.selections[0]
    assert "S1" not in first["members"] and "S1" in first["excluded"]["not trading"]["symbols"]
    later = next(s for s in res.selections if pd.Timestamp(s["date"]) > IDX[100])
    assert "S1" in later["members"]
    after = next(s for s in res.selections if pd.Timestamp(s["date"]) > IDX[260])
    assert "S2" not in after["members"]


def test_filters_by_hand():
    inp = inputs()
    cfg = UniverseConfig(rebalance="M", filters=[
        {"criterion": "adv", "op": ">=", "value": 1e6, "window": 21},
        {"criterion": "asset_class", "op": "in", "value": ["equity"]}])
    res = select(cfg, inp)
    sel = res.selections[-1]
    t = pd.Timestamp(sel["date"])
    pos = IDX.get_loc(t)
    adv = inp.fin_volume.iloc[pos - 20: pos + 1].mean()
    expected = sorted(s for s in inp.symbols if adv[s] >= 1e6 and int(s[1:]) % 2 == 0)
    assert sel["members"] == expected
    # before 21 bars of history the ADV is not available: nobody is eligible, and it is said why
    assert res.selections[0]["members"] == [] and "no data: adv" in res.selections[0]["excluded"]


def test_ranking_slices_and_long_short():
    inp = inputs(n=10)
    mom = {"criterion": "momentum", "window": 63, "skip": 5}
    res = select(UniverseConfig(rebalance="M", ranking={**mom, "select": "quantile", "quantiles": 5,
                                                        "quantile": 1}), inp)
    sel = res.selections[-1]
    pos = IDX.get_loc(pd.Timestamp(sel["date"]))
    m = inp.close.iloc[pos - 5] / inp.close.iloc[pos - 63] - 1
    assert sel["members"] == sorted(m.sort_values(ascending=False).index[:2])
    ls = select(UniverseConfig(rebalance="M", ranking={**mom, "select": "long_short", "quantiles": 5}), inp)
    long_, short = members(ls, pd.Timestamp(ls.selections[-1]["date"]))
    assert long_ == sorted(m.sort_values(ascending=False).index[:2])
    assert short == sorted(m.sort_values(ascending=True).index[:2])
    top = select(UniverseConfig(rebalance="M", ranking={"criterion": "volatility", "window": 63, "descending": False,
                                                        "select": "top", "n": 3}), inp)
    v = inp.close.pct_change().iloc[pos - 62: pos + 1].std()
    assert top.selections[-1]["members"] == sorted(v.sort_values().index[:3])


@pytest.mark.parametrize("cfg", [
    {"type": "static"},
    {"filters": [{"criterion": "adv", "op": ">=", "value": 1e5, "window": 42}]},
    {"ranking": {"criterion": "momentum", "window": 126, "skip": 21, "select": "long_short", "quantiles": 3}},
    {"filters": [{"criterion": "volatility", "op": "<=", "value": 0.3, "window": 63},
                 {"criterion": "price", "op": ">=", "value": 10}],
     "ranking": {"criterion": "presence", "window": 21, "select": "top", "n": 2}},
])
def test_membership_is_causal(cfg):
    """Truncating the data after a date never changes the membership decided up to it."""
    inp = inputs(late=("S3", 150))
    full = select(UniverseConfig(rebalance="W", **cfg), inp)
    cut = 300
    trunc = UniverseInputs(IDX[:cut], inp.symbols, inp.present.iloc[:cut], inp.traded_close.iloc[:cut],
                           inp.fin_volume.iloc[:cut], inp.close.iloc[:cut], 252.0, inp.static)
    part = select(UniverseConfig(rebalance="W", **cfg), trunc)
    assert full.side.iloc[:cut].equals(part.side)


def test_point_in_time_attributes_and_membership_sets():
    rows = {"S0": pd.DataFrame({"attribute": ["sector", "sector"], "valid_from": ["2021-01-01", "2021-06-01"],
                                "value_num": pd.array([None, None], dtype="Float64"),
                                "value_text": ["Energy", "Utilities"], "source": ["test", "test"]}),
            "S1": pd.DataFrame({"attribute": ["shares_outstanding"], "valid_from": ["2021-03-01"],
                                "value_num": pd.array([1e6], dtype="Float64"), "value_text": [""], "source": ["t"]})}
    attrs = attribute_panels(rows, IDX, ["S0", "S1"])
    assert attrs["sector"].loc["2021-05-31", "S0"] == "Energy"
    assert attrs["sector"].loc["2021-06-01", "S0"] == "Utilities"
    assert pd.isna(attrs["shares_outstanding"].loc["2021-02-26", "S1"])
    inp = inputs(n=2)
    inp.attributes = attrs
    res = select(UniverseConfig(rebalance="M", filters=[{"criterion": "market_cap", "op": ">=", "value": 1}]), inp)
    feb = next(s for s in res.selections if s["date"].startswith("2021-02"))
    mar = next(s for s in res.selections if s["date"].startswith("2021-03"))
    assert feb["members"] == [] and mar["members"] == ["S1"]          # known only from 2021-03-01
    assert "no data: market_cap" in mar["excluded"]                   # S0 has no market cap data
    mem = membership_panel(pd.DataFrame({"symbol": ["S0", "S1"], "start_date": ["2021-01-01", "2021-07-01"],
                                         "end_date": ["2021-06-30", ""], "source": ["x", "x"]}), IDX, ["S0", "S1"])
    inp2 = inputs(n=2)
    inp2.membership = mem
    res = select(UniverseConfig(type="membership", membership_set="TEST", rebalance="M"), inp2)
    assert members(res, pd.Timestamp("2021-06-15", tz="UTC"))[0] == ["S0"]
    assert members(res, pd.Timestamp("2021-07-15", tz="UTC"))[0] == ["S1"]


def test_config_validation():
    with pytest.raises(ValidationError):
        UniverseConfig(filters=[{"criterion": "adv", "op": ">=", "value": 1}])            # window required
    with pytest.raises(ValidationError):
        UniverseConfig(filters=[{"criterion": "exchange", "op": ">=", "value": 1}])       # categorical
    with pytest.raises(ValidationError):
        UniverseConfig(type="membership")
    with pytest.raises(ValidationError):
        UniverseConfig(ranking={"criterion": "momentum", "window": 20, "skip": 20, "select": "top", "n": 3})
    assert UniverseConfig(filters=[{"criterion": "adv", "op": ">=", "value": 1, "window": 63}],
                          ranking={"criterion": "momentum", "window": 252, "skip": 21, "select": "top",
                                   "n": 5}).max_window() == 252


def test_identical_per_asset_warnings_are_collapsed():
    from lmf_quant.backtest.runner import collapse_warnings

    w = [{"level": "warning", "code": "raw_prices", "message": f"A{i}: source prices are RAW"} for i in range(5)]
    w += [{"level": "warning", "code": "raw_prices", "message": "ZZ1: something else"},
          {"level": "info", "code": "x", "message": "No symbol prefix here"}]
    out = collapse_warnings(w)
    assert len(out) == 3 and out[0]["symbols"] == [f"A{i}" for i in range(5)]
    assert out[0]["message"].startswith("5 assets (A0, A1") and out[1]["message"] == "ZZ1: something else"
