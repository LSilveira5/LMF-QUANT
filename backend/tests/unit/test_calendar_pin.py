"""B3.7 C9 (2026-10-31): the pinned calendar library (``data.calendar_pin``) and rules_v9.

THE GATE: the installed exchange_calendars must reproduce the pin - version AND the schedule (sessions, open, break, close)
of every exchange calendar of the venue table through the pin's horizon. An upgrade (``uv lock --upgrade``) that moves one
past session or one close fails here, before any run is silently changed; the procedure is in docs/BACKTEST_METHODOLOGY.md
("Biblioteca de calendarios fixada"): archived ``dump`` / ``compare`` of the old and the new library, then either the pin's
label is updated (no difference in the horizon) or a NEW execution-rules version is added (never in place).
Pure tests, no network, no database."""

from datetime import date

import exchange_calendars as xc
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.data import calendar_pin as cp
from lmf_quant.data import calendars

CAL_KEYS = {"calendar_pin", "calendar_library", "calendar_sessions_through", "calendar_sessions_sha256"}


# --- the gate ---------------------------------------------------------------------------------------------------------

def test_the_installed_calendar_library_is_the_pinned_one():
    pin = cp.CALENDAR_PINS[cp.LATEST_PIN]
    assert xc.__version__ == pin.library_version == "4.13.2", (
        f"exchange_calendars {xc.__version__} is installed but the pin is {pin.library_version}: run the archived "
        "comparison (python -m lmf_quant.data.calendar_pin dump/compare) and pin it - see docs/BACKTEST_METHODOLOGY.md")


def test_every_venue_calendar_is_pinned():
    pin = cp.CALENDAR_PINS[cp.LATEST_PIN]
    assert set(pin.calendars) == set(cp.pinned_calendar_names()), (
        "a calendar of the venue table is not pinned (or a pinned one left it): a NEW pin and execution-rules version")
    assert len(pin.calendars) == 26 and calendars.CONTINUOUS not in pin.calendars


def test_the_installed_schedules_reproduce_the_pin_through_its_horizon():
    pin = cp.CALENDAR_PINS[cp.LATEST_PIN]
    live = cp.fingerprint(pin.through)
    changed = sorted(n for n in pin.calendars if live.get(n) != pin.calendars[n])
    assert not changed, (f"the installed exchange_calendars changes the schedule of {changed} through {pin.through}: "
                         "compare them (calendar_pin dump/compare) - a past difference needs a NEW rules version")
    assert cp.combined_sha256(live) == pin.sha256() == cp.SESSIONS_SHA256


def test_the_xshg_and_xbom_spans_end_at_the_library_bound():
    """C9: no newer release (PyPI checked 2026-10-31: 4.13.2 of 2026-03-10 is the latest; upstream master has no 2027
    XSHG / XBOM holidays). The pin hashes the span itself, so a release that extends the bound breaks the gate."""
    for cal in ("XSHG", "XBOM"):
        head = cp.schedule_text(cal, cp.PIN_THROUGH).splitlines()[0]
        assert "last=2026-12-31" in head, head
        assert calendars.CALENDAR_BOUND_WATCH[cal][0] == date(2027, 1, 1)
    assert "last=2027-12-31" in cp.schedule_text("XNYS", cp.PIN_THROUGH).splitlines()[0]


# --- the hash is sensitive to one session and to one hour (mutations) ----------------------------------------------

class _Shifted:
    """A calendar whose schedule differs from the library's in one row (a mutation of the installed library)."""

    def __init__(self, cal, drop=None, shift=None):
        self._cal, self._drop, self._shift = cal, drop, shift

    def bound_max(self):
        return self._cal.bound_max()

    @property
    def schedule(self):
        s = self._cal.schedule.copy()
        if self._drop is not None:
            s = s.drop(pd.Timestamp(self._drop))
        if self._shift is not None:
            s.loc[pd.Timestamp(self._shift), "close"] += pd.Timedelta(minutes=30)
        return s


@pytest.mark.parametrize("change", [{"drop": "2024-07-03"}, {"shift": "2024-07-03"}])
def test_one_session_or_one_close_changes_the_calendar_hash(monkeypatch, change):
    real = xc.get_calendar
    base = cp.fingerprint(cp.PIN_THROUGH, ("XNYS",))["XNYS"]
    assert base == cp.CALENDAR_PINS[cp.LATEST_PIN].calendars["XNYS"]
    def fake(name, **kw):
        return _Shifted(real(name, **kw), **change) if name == "XNYS" and kw else real(name, **kw)

    monkeypatch.setattr(cp.xc, "get_calendar", fake)
    assert cp.fingerprint(cp.PIN_THROUGH, ("XNYS",))["XNYS"] != base


# --- rules_v9 records the pin; rules_v0..v8 are byte-identical --------------------------------------------------------

def test_rules_v9_is_rules_v8_plus_the_calendar_pin():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12      # V12; B4.2c: rules_v11
    r8, r9 = xr.record(xr.RULES_V8), xr.record(xr.RULES_V9)
    assert {k: v for k, v in r9.items() if k not in CAL_KEYS} == {**r8, "version": "rules_v9"}    # no rule changes
    assert {k: r9[k] for k in CAL_KEYS} == {
        "calendar_pin": "xc_4.13.2", "calendar_library": "exchange_calendars 4.13.2",
        "calendar_sessions_through": "2027-12-31", "calendar_sessions_sha256": cp.SESSIONS_SHA256}
    assert {k: xr.record(xr.RULES_V10)[k] for k in CAL_KEYS} == {k: r9[k] for k in CAL_KEYS}     # rules_v10 keeps the pin
    assert {k: xr.record(xr.RULES_V11)[k] for k in CAL_KEYS} == {k: r9[k] for k in CAL_KEYS}     # rules_v11 too (B4.2c)
    assert {k: xr.record(xr.RULES_V12)[k] for k in CAL_KEYS} == {k: r9[k] for k in CAL_KEYS}     # rules_v12 too (V12)
    for v in xr.VERSIONS:
        if v not in (xr.RULES_V9, xr.RULES_V10, xr.RULES_V11, xr.RULES_V12):
            assert not CAL_KEYS & set(xr.record(v)), v                      # older records: nothing added
            assert xr.calendar_pin_of(v) is None and xr.calendar_pin_warnings(v, date(2030, 1, 1)) == []
    for fn in (xr.closure_calendars, xr.suspension_calendars, xr.history_backfill, xr.ledger_accounting,
               xr.knowledge_rule, xr.knowledge_revision, xr.br_event_values, xr.bar_load_rules, xr.br_reconciliation_rule):
        assert fn(xr.RULES_V9) == fn(xr.RULES_V8), fn.__name__


def test_a_rules_v9_record_resolves_only_with_this_codes_pin():
    rec = xr.record(xr.RULES_V9)
    assert xr.version_of_record(rec) == xr.RULES_V9
    assert xr.version_of_record({"version": "rules_v9"}) == xr.RULES_V9         # a paper account's label-only record
    for key, bad in (("calendar_sessions_sha256", "0" * 64), ("calendar_library", "exchange_calendars 4.14"),
                     ("calendar_sessions_through", "2028-12-31"), ("calendar_pin", "xc_4.14")):
        with pytest.raises(ValueError, match="calendar pin"):
            xr.version_of_record({**rec, key: bad})
    with pytest.raises(ValueError, match="names the calendar pin None"):
        xr.version_of_record({k: v for k, v in rec.items() if k != "calendar_pin"})    # a full record without its pin
    with pytest.raises(ValueError, match="names the calendar pin 'xc_4.13.2', the version pins None"):
        xr.version_of_record({**xr.record(xr.RULES_V8), "calendar_pin": "xc_4.13.2"})  # no pin smuggled into v8


def test_another_installed_library_is_refused_for_rules_v9_only(monkeypatch):
    rec9, rec8 = xr.record(xr.RULES_V9), xr.record(xr.RULES_V8)
    monkeypatch.setattr(cp.xc, "__version__", "4.14")
    with pytest.raises(cp.CalendarPinError, match="exchange_calendars 4.14 is not the pinned 4.13.2"):
        xr.record(xr.RULES_V9)                                   # a new run never records a pin it did not use
    with pytest.raises(ValueError, match="not the pinned"):
        xr.version_of_record(rec9)                               # a rerun / replay of a rules_v9 run
    with pytest.raises(ValueError, match="not the pinned"):
        xr.version_of_record({"version": "rules_v9"})            # a rules_v9 paper account
    assert xr.record(xr.RULES_V8) == rec8 and xr.version_of_record(rec8) == xr.RULES_V8   # older: the gate test


def test_a_version_proven_compatible_runs_under_the_same_pin(monkeypatch):
    """Upgrade case (a): a later library that reproduces the whole horizon joins ``compatible`` (no new rules); the old
    records stay valid and the new runs record the library they actually used."""
    import dataclasses

    old_rec = xr.record(xr.RULES_V9)
    pin = cp.CALENDAR_PINS[cp.LATEST_PIN]
    monkeypatch.setitem(cp.CALENDAR_PINS, cp.LATEST_PIN, dataclasses.replace(pin, compatible=("4.14",)))
    monkeypatch.setattr(cp.xc, "__version__", "4.14")
    new_rec = xr.record(xr.RULES_V9)
    assert new_rec["calendar_library"] == "exchange_calendars 4.14"
    assert new_rec["calendar_sessions_sha256"] == old_rec["calendar_sessions_sha256"]
    assert xr.version_of_record(old_rec) == xr.version_of_record(new_rec) == xr.RULES_V9
    with pytest.raises(ValueError, match="calendar pin"):
        xr.version_of_record({**new_rec, "calendar_library": "exchange_calendars 4.15"})


def test_a_run_past_the_pin_horizon_warns():
    assert xr.calendar_pin_warnings(xr.RULES_V9, date(2027, 12, 31)) == []
    w = xr.calendar_pin_warnings(xr.RULES_V9, date(2028, 1, 3))
    assert [x["code"] for x in w] == ["calendar_pin_horizon"] and "2027-12-31" in w[0]["message"]
    assert cp.PIN_REVIEW_BY < cp.PIN_THROUGH


# --- the archived comparison (CLI) ---------------------------------------------------------------------------------

def test_compare_reports_sessions_and_hours_per_calendar(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old, new):
        d.mkdir()
        (d / "manifest.json").write_text('{"library": "x"}', encoding="utf-8")
    text = cp.schedule_text("XSHG", cp.PIN_THROUGH)
    (old / "XSHG.txt").write_text(text, encoding="utf-8")
    lines = text.splitlines(keepends=True)
    moved = [ln.replace("T07:00:00", "T07:30:00") if ln.startswith("2020-01-02") else ln for ln in lines]
    moved = [ln for ln in moved if not ln.startswith("2020-01-03")]
    moved.append("2027-01-04,2027-01-04T01:30:00+00:00,,,2027-01-04T07:00:00+00:00\n")   # a later bound
    (new / "XSHG.txt").write_text("".join(moved), encoding="utf-8")
    rep = cp.compare(old, new)
    c = rep["calendars"]["XSHG"]
    assert (c["only_old"], c["only_new"], c["hours_changed"]) == (["2020-01-03"], ["2027-01-04"], ["2020-01-02"])
    assert rep["identical"] is False
    past = cp.compare(old, new, until=date(2019, 12, 31))       # only the window of the recorded data counts
    assert past["identical"] is True
    future_only = cp.compare(old, new, until=date(2026, 10, 31))["calendars"]["XSHG"]
    assert future_only["only_new"] == [] and future_only["only_old"] == ["2020-01-03"]
