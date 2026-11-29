"""B4.1.5 audit H1: ``data.period_data`` - the in-period content hash per input. DB-free, on the OHLCV world."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from lmf_quant.data.period_data import PERIOD_DATA_VERSION, clip_to_period, period_data
from lmf_quant.data.service import dataset_hash
from tests.ohlcv_world import world

pytestmark = pytest.mark.strategy_research

W = world()
BARS = W["EQ_C"]                                     # business days from 2020-01-01
START, END = date(2020, 6, 1), date(2020, 12, 31)


def level() -> pd.DataFrame:
    idx = pd.date_range("2020-01-31", "2021-03-31", freq="ME", tz="UTC")
    return pd.DataFrame({"value": [100.0 + k for k in range(len(idx))]}, index=idx)


def test_clip_keeps_the_window_and_only_an_as_of_level_keeps_the_row_in_force_at_the_start():
    c = clip_to_period(BARS, START, END)
    assert c.index[0] >= pd.Timestamp(START, tz="UTC") and c.index[-1] <= pd.Timestamp(END, tz="UTC")
    assert len(c) == ((BARS.index >= pd.Timestamp(START, tz="UTC")) & (BARS.index <= pd.Timestamp(END, tz="UTC"))).sum()
    lv = clip_to_period(level(), START, END)
    assert lv.index[0] == pd.Timestamp("2020-05-31", tz="UTC")      # the monthly observation in force on 2020-06-01
    assert lv.index[-1] == pd.Timestamp("2020-12-31", tz="UTC")


def test_hash_is_the_dataset_hash_of_the_clipped_frame():
    out = period_data({"EQ_C": BARS, "series:X": level()}, START, END)
    assert out["version"] == PERIOD_DATA_VERSION and out["start"] == "2020-06-01" and out["end"] == "2020-12-31"
    assert out["inputs"]["EQ_C"] == {"hash": dataset_hash({"EQ_C": clip_to_period(BARS, START, END)}),
                                     "rows": len(clip_to_period(BARS, START, END))}
    assert list(out["inputs"]) == ["EQ_C", "series:X"]


def test_an_interior_revision_changes_the_hash_and_warm_up_history_does_not():
    base = period_data({"EQ_C": BARS}, START, END)["inputs"]["EQ_C"]["hash"]
    revised = BARS.copy()
    revised.loc[pd.Timestamp("2020-09-15", tz="UTC"), "close"] *= 1.004       # one interior close
    assert period_data({"EQ_C": revised}, START, END)["inputs"]["EQ_C"]["hash"] != base
    vol = BARS.copy()
    vol.loc[pd.Timestamp("2020-09-15", tz="UTC"), "volume"] += 1.0            # any column counts
    assert period_data({"EQ_C": vol}, START, END)["inputs"]["EQ_C"]["hash"] != base
    shorter = BARS[BARS.index >= pd.Timestamp("2020-05-01", tz="UTC")]       # another warm-up length
    none = BARS[BARS.index >= pd.Timestamp(START, tz="UTC")]                  # no warm-up at all
    before = BARS.copy()
    before.loc[pd.Timestamp("2020-03-02", tz="UTC"), "close"] *= 1.1          # a revision BEFORE the window
    for f in (shorter, none, before):
        assert period_data({"EQ_C": f}, START, END)["inputs"]["EQ_C"]["hash"] == base


def test_a_revision_of_the_as_of_observation_in_force_at_the_start_changes_the_hash():
    lv = level()
    base = period_data({"series:X": lv}, START, END)["inputs"]["series:X"]["hash"]
    lv.loc[pd.Timestamp("2020-05-31", tz="UTC"), "value"] += 0.5
    assert period_data({"series:X": lv}, START, END)["inputs"]["series:X"]["hash"] != base
