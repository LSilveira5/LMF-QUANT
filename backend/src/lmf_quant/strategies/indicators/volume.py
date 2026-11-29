"""Volume indicators: OBV, volume SMA, relative volume (B4.1.1). Formulas and conventions in docs/INDICATORS.md."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from ._core import RESTART_RULE, lag, run_start, safe_divide, window_mean
from .spec import IndicatorParams, IndicatorSpec


class NoParams(IndicatorParams):
    pass


class VolumeWindowParams(IndicatorParams):
    period: int = Field(20, ge=1, le=1000, description="Window length (bars)")


def _obv(x: dict[str, np.ndarray], p: NoParams) -> dict[str, np.ndarray]:
    c, v = x["close"], x["volume"]
    prev = lag(c, 1)
    ok = ~np.isnan(c)                         # close and volume present (the driver voids both on a missing bar)
    start = run_start(ok)
    step = np.where(c > prev, v, np.where(c < prev, -v, 0.0))
    out = np.full(c.shape, np.nan)
    state = np.full(c.shape[1], np.nan)
    for t in range(c.shape[0]):               # running sum, restarted at 0 on the first bar of each unbroken run
        state = np.where(start[t], 0.0, np.where(ok[t], state + step[t], np.nan))
        out[t] = state
    return {"value": out}


def _volume_sma(x: dict[str, np.ndarray], p: VolumeWindowParams) -> dict[str, np.ndarray]:
    return {"value": window_mean(x["volume"], p.period)}


def _relative_volume(x: dict[str, np.ndarray], p: VolumeWindowParams) -> dict[str, np.ndarray]:
    v = x["volume"]
    return {"value": safe_divide(v, lag(window_mean(v, p.period), 1), positive=True)}


OBV = IndicatorSpec(
    code="OBV", name="On-Balance Volume",
    description=("OBV = 0 on the first bar; then OBV_t = OBV_{t-1} + V_t if C_t > C_{t-1}, - V_t if lower, unchanged "
                 "if equal. Zero volume adds nothing. The level is arbitrary (anchored at 0 at the start of the run)."),
    Params=NoParams, inputs=("close", "volume"), outputs=("value",),
    invariance={"value": "volume"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": 0}, kernel=_obv,
    missing_data=(RESTART_RULE + " For OBV the restart re-anchors the running sum at 0 on the first bar after the "
                  "hole: compare OBV levels only inside one unbroken run."),
    reference="Granville (1963); loop reference tests/indicator_reference.py::obv (no published table).",
    history_dependent=frozenset({"value"}),
)

VOLUME_SMA = IndicatorSpec(
    code="VOLUME_SMA", name="Simple moving average of volume",
    description="(V_{t-n+1} + ... + V_t) / n.",
    Params=VolumeWindowParams, inputs=("volume",), outputs=("value",),
    invariance={"value": "volume"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_volume_sma,
    missing_data=RESTART_RULE + " A NaN volume on a bar with a price is a missing bar for this indicator.",
    reference="Definition; loop reference tests/indicator_reference.py::sma on volume.",
)

RELATIVE_VOLUME = IndicatorSpec(
    code="RELATIVE_VOLUME", name="Relative volume",
    description=("RVOL_t = V_t / mean(V_{t-n}, ..., V_{t-1}): the current volume over the average of the n PREVIOUS "
                 "bars (current bar excluded). Average 0 -> NaN."),
    Params=VolumeWindowParams, inputs=("volume",), outputs=("value",),
    invariance={"value": "ratio"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": p.period}, kernel=_relative_volume,
    missing_data=RESTART_RULE + " A NaN volume on a bar with a price is a missing bar for this indicator.",
    reference="Common 'RVOL' definition (previous-n average); independent loop reference in the tests.",
)
