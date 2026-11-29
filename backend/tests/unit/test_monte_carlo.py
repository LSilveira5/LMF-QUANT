import numpy as np
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.research.monte_carlo import _block_indices, run_monte_carlo


def test_constant_returns_give_identical_paths():
    r = np.full(252, 0.001)
    res = run_monte_carlo(r, np.array([]), 1000, 252, "bootstrap", n_sims=200, seed=1)
    expected_cagr = 1.001**252 - 1  # exactly one year of bars
    assert res.stats["cagr"]["p5"] == pytest.approx(expected_cagr)
    assert res.stats["cagr"]["p95"] == pytest.approx(expected_cagr)
    assert res.stats["max_drawdown"]["p50"] == 0.0
    assert res.probabilities["loss"] == 0.0


def test_all_negative_returns_always_lose():
    res = run_monte_carlo(np.full(100, -0.002), np.array([]), 1000, 252, "block_bootstrap", n_sims=100, seed=2)
    assert res.probabilities["loss"] == 1.0
    assert res.stats["max_drawdown"]["p50"] == pytest.approx(0.998**100 - 1)


def test_seed_reproducibility_and_recording():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 500)
    a = run_monte_carlo(r, np.array([]), 1e5, 252, "block_bootstrap", n_sims=300, seed=42)
    b = run_monte_carlo(r, np.array([]), 1e5, 252, "block_bootstrap", n_sims=300, seed=42)
    c = run_monte_carlo(r, np.array([]), 1e5, 252, "block_bootstrap", n_sims=300, seed=43)
    assert a.stats == b.stats and a.stats != c.stats
    auto = run_monte_carlo(r, np.array([]), 1e5, 252, "bootstrap", n_sims=50)
    assert isinstance(auto.settings["seed"], int)  # drawn and recorded
    again = run_monte_carlo(r, np.array([]), 1e5, 252, "bootstrap", n_sims=50, seed=auto.settings["seed"])
    assert again.stats == auto.stats


def test_trade_shuffle_keeps_final_result():
    pnl = np.array([500.0, -300, 200, -100, 400, -250])
    res = run_monte_carlo(np.array([]), pnl, 10_000, 252, "trade_shuffle", n_sims=200, seed=3)
    final = pnl.sum() / 10_000
    assert res.stats["total_return"]["p5"] == pytest.approx(final)
    assert res.stats["total_return"]["p95"] == pytest.approx(final)
    # original order: 10000 -> 10500 -> 10200 ... worst drop from the 10500 peak is to 10200
    assert res.original["max_drawdown"] == pytest.approx(10_200 / 10_500 - 1)
    assert "cagr" not in res.stats


def test_block_indices_are_contiguous_and_circular():
    rng = np.random.default_rng(0)
    idx = _block_indices(rng, 3, 10, 4)
    assert idx.shape == (3, 10)
    for row in idx:
        for blk in (row[0:4], row[4:8]):
            assert all((blk[i + 1] - blk[i]) % 10 == 1 for i in range(3))


def test_validation():
    with pytest.raises(ValidationError):
        run_monte_carlo(np.zeros(5), np.array([]), 1, 252, "bootstrap", n_sims=100)
    with pytest.raises(ValidationError):
        run_monte_carlo(np.array([]), np.array([1.0]), 1, 252, "trade_bootstrap", n_sims=100)
    with pytest.raises(ValidationError):
        run_monte_carlo(np.zeros(100), np.array([]), 1, 252, "bootstrap", n_sims=5)
