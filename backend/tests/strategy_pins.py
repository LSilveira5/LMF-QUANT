"""What the strategy identity pins measure (B4.1.0a), computed from the current code. The frozen values live in
``tests/unit/test_strategy_identity_pins.py``; this module only computes, so that the same computation runs in the test
process and in a fresh interpreter (``python -m tests.strategy_pins`` prints it as JSON, for the determinism check)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.registry import get_strategy_class

CODES = ("BUY_AND_HOLD", "SMA_CROSSOVER", "MOMENTUM", "MEAN_REVERSION", "RSI", "BREAKOUT", "DUAL_MOMENTUM",
         "VOL_TARGET", "FUNDAMENTAL_FILTER")

# parameters that make each strategy trade often on the 320-bar OHLCV world (the defaults of MOMENTUM / DUAL_MOMENTUM
# need 252 bars of history and barely move); every value is inside the strategy's Params schema
ACTIVE_PARAMS: dict[str, dict] = {
    "BUY_AND_HOLD": {},
    "SMA_CROSSOVER": {"fast_period": 5, "slow_period": 20, "allow_short": True},
    "MOMENTUM": {"lookback": 40, "skip": 5, "threshold": 0.01, "allow_short": True, "rebalance": "W"},
    "MEAN_REVERSION": {"window": 10, "entry_z": 1.2, "exit_z": 0.2, "allow_short": True},
    "RSI": {"period": 5, "oversold": 35, "exit_level": 55},
    "BREAKOUT": {"entry_window": 10, "exit_window": 5},
    "DUAL_MOMENTUM": {"lookback": 30, "skip": 2, "top_n": 2, "absolute_threshold": -0.02, "rebalance": "W"},
    "VOL_TARGET": {"target_vol": 0.25, "vol_window": 10, "max_weight": 0.8, "rebalance": "D"},
    "FUNDAMENTAL_FILTER": {"metric": "roic", "threshold": 0.15, "rebalance": "quarterly"},
}


def frame_bits_hash(df: pd.DataFrame) -> str:
    """sha256 of the exact representation of a float frame: index (int64 ns + tz), columns, dtypes and float64 bytes.
    -0.0 and 0.0 differ, as do two NaN payloads (criterion 1 of tests/comparison.py)."""
    h = hashlib.sha256()
    h.update(str(df.index.tz).encode())
    h.update(np.ascontiguousarray(df.index.asi8).tobytes())
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(json.dumps([str(t) for t in df.dtypes]).encode())
    h.update(np.ascontiguousarray(df.to_numpy(dtype="float64")).tobytes())
    return h.hexdigest()


def param_schema_hash(cls) -> str:
    return hashlib.sha256(json.dumps(cls.Params.model_json_schema(), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def signal_inputs(cls):
    from tests.ohlcv_world import market_data, with_fundamentals

    data = market_data("business")
    return with_fundamentals(data) if cls.uses_fundamentals else data


def signal_hashes(cls) -> dict[str, str]:
    data = signal_inputs(cls)
    return {"default": frame_bits_hash(cls().generate_signals(data)),
            "active": frame_bits_hash(cls(ACTIVE_PARAMS[cls.code]).generate_signals(data))}


def current_pins() -> dict:
    out = {}
    for code in CODES:
        cls = get_strategy_class(code)
        ident = implementation_identity(cls)
        out[code] = {"version": cls.version, "implementation_hash": ident["implementation_hash"],
                     "source_hash": ident["source_hash"],
                     "components": {c["component"]: c["hash"] for c in ident["components"]},
                     "param_schema_hash": param_schema_hash(cls), "signals": signal_hashes(cls)}
    return out


if __name__ == "__main__":
    print(json.dumps(current_pins(), sort_keys=True))
