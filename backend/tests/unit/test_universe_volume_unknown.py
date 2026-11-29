"""Volume criteria over a history-backfilled span (audit rt5 H5): the backfill's volume is DATA NOT AVAILABLE, so ADV
and Amihud illiquidity are NaN on every window that reaches into it - never 0, never another source's volume basis."""

import numpy as np
import pandas as pd

from lmf_quant.universe.engine import Panels, UniverseInputs


def _inp(unknown: bool):
    idx = pd.bdate_range("2024-01-01", periods=40, tz="UTC")
    syms = ["A", "B"]
    present = pd.DataFrame(True, index=idx, columns=syms)
    px = pd.DataFrame({"A": 10 + np.arange(40) * 0.1, "B": 20 + np.sin(np.arange(40))}, index=idx)
    fin = pd.DataFrame(1e6, index=idx, columns=syms)
    vu = None
    if unknown:                    # A's first 15 bars come from a backfill source: volume unknown
        fin.iloc[:15, 0] = np.nan
        vu = pd.DataFrame(False, index=idx, columns=syms)
        vu.iloc[:15, 0] = True
    return UniverseInputs(idx, syms, present, px, fin, px, 252.0, volume_unknown=vu)


def test_adv_and_illiquidity_are_nan_on_windows_reaching_the_backfilled_span():
    p = Panels(_inp(True))
    adv, ill = p.get("adv", 10), p.get("illiquidity", 10)
    a_adv, a_ill = adv["A"], ill["A"]
    assert a_adv.iloc[:24].isna().all() and a_adv.iloc[24:].notna().all()     # window [t-9, t] clear of bars 0..14
    assert a_ill.iloc[:24].isna().all() and a_ill.iloc[24:].notna().all()
    assert adv["B"].iloc[9:].notna().all()                                       # other assets unaffected


def test_without_unknown_volume_nothing_changes():
    a, b = Panels(_inp(False)).get("adv", 10), Panels(UniverseInputs(**{
        **_inp(False).__dict__, "volume_unknown": None})).get("adv", 10)
    pd.testing.assert_frame_equal(a, b)
