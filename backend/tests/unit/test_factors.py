"""Factor research (B3): scoring steps by hand, a planted point-in-time signal, causality."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.factors.config import FactorSpec, ScoreConfig
from lmf_quant.factors.scoring import cross_section_score, neutralize, winsorize, zscore
from lmf_quant.factors.study import factor_study
from lmf_quant.universe.config import UniverseConfig
from lmf_quant.universe.engine import UniverseInputs, attribute_panels, select


def test_winsorize_and_zscore_by_hand():
    x = pd.Series([1.0, 2, 3, 4, 100, np.nan], index=list("abcdef"))
    w = winsorize(x, 0.1)
    lo, hi = np.quantile([1, 2, 3, 4, 100], [0.1, 0.9])
    assert w["e"] == pytest.approx(hi) and w["a"] == pytest.approx(lo) and np.isnan(w["f"])
    z = zscore(w)
    assert z.mean() == pytest.approx(0, abs=1e-12) and z.std(ddof=1) == pytest.approx(1)


def test_neutralization_removes_group_means_and_regressor():
    rng = np.random.default_rng(0)
    idx = [f"S{i}" for i in range(40)]
    size = pd.Series(rng.normal(size=40), index=idx)
    groups = pd.Series(["A"] * 20 + ["B"] * 20, index=idx)
    z = 0.8 * size + (groups == "A") * 1.5 + pd.Series(rng.normal(size=40), index=idx)
    out = neutralize(z, groups, size.to_frame("size"))
    assert abs(np.corrcoef(out, size)[0, 1]) < 1e-10
    g = neutralize(z, groups, None).groupby(groups).mean()
    assert np.allclose(g, 0, atol=1e-12)


def test_composite_score_missing_policies():
    idx = [f"S{i}" for i in range(8)]
    a = pd.Series(np.arange(8.0), index=idx)
    b = pd.Series([np.nan, 1, 2, 3, 4, 5, 6, 7.0], index=idx)
    specs = [{"name": "attribute:a", "orientation": 1}, {"name": "attribute:b", "orientation": -1}]
    req = ScoreConfig(factors=specs, winsorize=None)
    s, _ = cross_section_score(req, {"attribute:a": a, "attribute:b": b})
    assert np.isnan(s["S0"]) and s.notna().sum() == 7
    avail = ScoreConfig(factors=specs, winsorize=None, missing="available")
    s2, _ = cross_section_score(avail, {"attribute:a": a, "attribute:b": b})
    assert s2.notna().sum() == 8
    few = ScoreConfig(factors=specs[:1], winsorize=None, min_assets=10)
    assert cross_section_score(few, {"attribute:a": a})[0].isna().all()     # fewer than min_assets


def test_config_is_explicit_and_resolved():
    f = FactorSpec(name="momentum")
    assert (f.window, f.skip, f.orientation) == (252, 21, 1)                  # recorded, not implicit
    assert FactorSpec(name="low_volatility").orientation == -1
    with pytest.raises(ValidationError):
        FactorSpec(name="attribute:ebitda")                                    # orientation required
    with pytest.raises(ValidationError):
        FactorSpec(name="magic_alpha")
    with pytest.raises(ValidationError):
        ScoreConfig(factors=[{"name": "size"}], neutralize_against=["size"])


# --- planted signal ------------------------------------------------------------------------

IDX = pd.bdate_range("2020-01-01", "2023-12-29", tz="UTC")


def planted(n=30, strength=0.002, seed=1):
    """Monthly attribute a_i known from the first bar of each month (valid_from); during that
    month asset i drifts by strength x a_i per bar. The characteristic predicts the returns that
    FOLLOW its publication, nothing else."""
    rng = np.random.default_rng(seed)
    syms = [f"S{i:02d}" for i in range(n)]
    months = IDX.to_period("M").unique()
    rets = np.zeros((len(IDX), n))
    rows = {s: [] for s in syms}
    for m in months:
        a = rng.normal(size=n)
        mask = IDX.to_period("M") == m
        first = IDX[mask][0]
        for i, s in enumerate(syms):
            rows[s].append((first.date().isoformat(), a[i]))
        rets[mask] = strength * a + rng.normal(0, 0.01, (mask.sum(), n))
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=IDX, columns=syms)
    attr = {s: pd.DataFrame({"attribute": "signal", "valid_from": [d for d, _ in r],
                             "value_num": pd.array([v for _, v in r], dtype="Float64"), "value_text": "",
                             "source": "test"}) for s, r in rows.items()}
    inp = UniverseInputs(IDX, syms, close.notna(), close, close * 1e5, close, 252.0,
                         attributes=attribute_panels(attr, IDX, syms))
    return inp


SCORE = ScoreConfig(factors=[{"name": "attribute:signal", "orientation": 1}])


def test_planted_signal_is_detected():
    inp = planted()
    out = factor_study(UniverseConfig(type="static", rebalance="M"), SCORE, inp, 5, IDX[0])
    assert out["status"] == "ok" and out["periods_used"] >= 40
    assert out["ic"]["mean"] > 0.3 and out["ic"]["t_stat"] > 5
    q = out["quantile_mean_return"]
    assert q[0] > q[-1] and out["monotonicity"] > 0.8 and out["long_short"]["mean"] > 0
    assert out["fama_macbeth"]["mean"] > 0 and out["fama_macbeth"]["t_stat"] > 5


def test_no_signal_gives_no_significant_ic():
    inp = planted(strength=0.0, seed=7)
    out = factor_study(UniverseConfig(type="static", rebalance="M"), SCORE, inp, 5, IDX[0])
    assert abs(out["ic"]["mean"]) < 0.05 and abs(out["ic"]["t_stat"]) < 3


def test_study_is_causal():
    """Periods that end before a cut are identical with and without the data after it."""
    inp = planted()
    full = factor_study(UniverseConfig(type="static", rebalance="M"), SCORE, inp, 5, IDX[0])
    cut = 600
    attrs = {k: v.iloc[:cut] for k, v in inp.attributes.items()}
    trunc = UniverseInputs(IDX[:cut], inp.symbols, inp.present.iloc[:cut], inp.traded_close.iloc[:cut],
                           inp.fin_volume.iloc[:cut], inp.close.iloc[:cut], 252.0, attributes=attrs)
    part = factor_study(UniverseConfig(type="static", rebalance="M"), SCORE, trunc, 5, IDX[0])
    done = [p for p in full["periods"] if pd.Timestamp(p["exit"]) < IDX[cut - 1]]
    assert len(done) > 20
    for a, b in zip(done, part["periods"], strict=False):
        assert a["date"] == b["date"] and a.get("ic") == pytest.approx(b.get("ic"))


def test_score_ranking_in_the_universe():
    inp = planted()
    res = select(UniverseConfig(rebalance="M", ranking={"criterion": "score", "score": SCORE.model_dump(),
                                                        "select": "quantile", "quantiles": 5, "quantile": 1}), inp)
    sel = res.selections[-1]
    pos = IDX.get_loc(pd.Timestamp(sel["date"]))
    sig = inp.attributes["signal"].iloc[pos].astype(float)
    assert sel["members"] == sorted(sig.sort_values(ascending=False).index[:6])
