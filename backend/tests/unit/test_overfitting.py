import math

import numpy as np
import pytest

from lmf_quant.research.overfitting import deflated_sharpe, expected_max_sharpe, pbo_cscv


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    vals = [expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    # E[max of 100 standard normals] = 2.508; the Bailey-Lopez de Prado closed form approximates it (2.53)
    assert expected_max_sharpe(100, 1.0) == pytest.approx(2.508, abs=0.03)


def test_dsr_with_one_trial_is_the_probabilistic_sharpe_and_falls_with_trials():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 2500)
    one = deflated_sharpe(r, 1, 0.0)
    sr = r.mean() / r.std(ddof=1)
    assert one["dsr"] == pytest.approx(0.5 * (1 + math.erf(sr * math.sqrt(2499) / math.sqrt(2)
                                                          / math.sqrt(1 - one["skewness"] * sr + (one["kurtosis"] - 1) / 4 * sr ** 2))),
                                       rel=1e-9)
    many = deflated_sharpe(r, 500, 0.02 ** 2)
    assert many["dsr"] < one["dsr"] and many["expected_max_sharpe_per_period"] > 0


def test_pbo_near_half_for_noise_and_near_zero_with_real_skill():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, (2000, 40))
    assert pbo_cscv(noise)["pbo"] == pytest.approx(0.5, abs=0.2)
    skilled = noise.copy()
    skilled[:, 7] += 0.004                                   # one configuration really works
    res = pbo_cscv(skilled)
    assert res["pbo"] < 0.05 and res["splits"] == 12870
    assert pbo_cscv(noise[:30])["pbo"] is None               # too short for 4+ blocks
