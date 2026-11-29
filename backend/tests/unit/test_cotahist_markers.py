"""B3.6.6 phase 0 - COTAHIST ESPECI ex-markers as marker-only ledger records (no network; synthetic records with the
real layout). Tickers, ISINs and prices are SYNTHETIC; the
marker patterns copy the observed ones (BBAS3 'ON  EB  NM' 2024-04-16..26, PETR4 'PN  EDJ N2', 'PN  EX', 'ON ATZ')."""

import zipfile
from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from tests.unit.test_b3_cotahist import record

ISIN = "BRBBASACNOR3"


def sessions(start: str, n: int) -> list[str]:
    return [d.strftime("%Y%m%d") for d in pd.bdate_range(start, periods=n)]


def especi_series(spec: list[tuple[int, str]], start: str = "2024-04-01") -> list[tuple[str, str]]:
    """[(n sessions, ESPECI)] -> [(yyyymmdd, ESPECI)]."""
    days = sessions(start, sum(n for n, _ in spec))
    out, i = [], 0
    for n, e in spec:
        for _ in range(n):
            out.append((days[i], e))
            i += 1
    return out


def frame(series: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime([d for d, _ in series]), "especi": [e for _, e in series]})


def test_marker_codes():
    assert ca.especi_marker("PN  EDJ N2") == "EDJ" and ca.especi_marker("ON  EB  NM") == "EB"
    assert ca.especi_marker("ON  NM") is None and ca.especi_marker("ON ATZ NM") is None      # ATZ is no event
    assert ca.especi_marker("PN  EX  N2") == "EX" and ca.especi_marker("CI  ER") == "ER"
    assert ca.especi_marker("") is None and ca.especi_marker(None) is None


def test_onset_is_the_first_marked_session_not_every_persisting_one():
    s = especi_series([(10, "ON  NM"), (9, "ON  EB  NM"), (5, "ON  NM"), (3, "ON  EJ  NM"), (4, "ON  EDJ NM")])
    onsets, undated = ca.especi_onsets(frame(s))
    assert [(o["ex_date"].isoformat(), o["code"]) for o in onsets] == [
        (pd.Timestamp(s[10][0]).date().isoformat(), "EB"),        # 9 marked sessions -> ONE event
        (pd.Timestamp(s[24][0]).date().isoformat(), "EJ"),
        (pd.Timestamp(s[27][0]).date().isoformat(), "EDJ")]      # a kind change inside a window is a new event
    assert undated == []


def test_gap_reset_and_coverage_start():
    s = especi_series([(3, "ON  ED  NM")], "2024-01-02") + especi_series([(2, "ON  ED  NM")], "2024-03-01")
    onsets, undated = ca.especi_onsets(frame(s), coverage_start=date(2024, 1, 1))
    assert undated == [{"date": "2024-01-02", "code": "ED"}]     # onset possibly in December: not dated, not recorded
    assert [o["ex_date"] for o in onsets] == [date(2024, 3, 1)]  # > 30 days without bars: a new window


def test_records_eb_ambiguous_combined_and_unknown_codes():
    onsets = [{"ex_date": date(2024, 4, 16), "code": "EB", "especi": "ON EB NM"},
              {"ex_date": date(2024, 8, 24), "code": "EDJ", "especi": "PN EDJ N2"},
              {"ex_date": date(2026, 6, 3), "code": "EX", "especi": "PN EX N2"}]
    recs = {r.event_key: r for r in ca.marker_records(onsets, "BBAS3@" + ISIN)}
    eb = recs["marker:2024-04-16:EB:bonus_or_split"]
    assert (eb.action_type, eb.subtype, eb.marker_only, eb.ratio_new) == ("other", "bonus_or_split", True, None)
    assert eb.field_status["ratio_new"] == ca.NOT_PUBLISHED and "NOT published" in eb.unsupported_reason
    assert {k for k in recs if k.startswith("marker:2024-08-24")} == {"marker:2024-08-24:EDJ:dividend",
                                                                     "marker:2024-08-24:EDJ:jcp"}
    assert recs["marker:2024-08-24:EDJ:jcp"].cash_amount is None
    unk = recs["marker:2026-06-03:EX:unknown"]
    assert unk.subtype == "unknown" and unk.payload["in_official_table"] is False
    ok, rej = ca.validate(list(recs.values()), listing=None)
    assert rej == [] and all({f["code"] for f in flags} == {"marker_only"} for _, flags in ok)


def _zip(tmp_path, year: int, rows: list[tuple[str, str, int]]):
    lines = [f"00COTAHIST.{year}BOVESPA {year}0110".ljust(245)]
    for d, e, c in rows:
        lines.append(record(d, "BBAS3", especi=e, o=c, h=c, lo=c, avg=c, c=c, isin=ISIN))
    lines.append(f"99COTAHIST.{year}BOVESPA {year}0110".ljust(245))
    with zipfile.ZipFile(tmp_path / f"COTAHIST_A{year}.ZIP", "w") as z:
        z.writestr(f"COTAHIST_A{year}.TXT", "\r\n".join(lines) + "\r\n")


def provider(tmp_path):
    p = B3CotahistProvider(cache_dir=tmp_path)
    p.cache_dir = tmp_path
    p._stale = lambda path, year: not path.exists()  # noqa: SLF001 - no download in tests
    return p


def test_fetch_bars_carries_the_markers_and_the_bars_stay_raw(tmp_path):
    s = especi_series([(10, "ON  NM"), (9, "ON  EB  NM"), (6, "ON  NM")])
    _zip(tmp_path, 2024, [(d, e, 5646 if i < 10 else 2791) for i, (d, e) in enumerate(s)])
    p = provider(tmp_path)
    bars = p.fetch_bars("BBAS3", Frequency.D1, date(2024, 4, 1), date(2024, 5, 31))
    assert (bars["dividends"] == 0).all() and (bars["split_ratio"] == 1).all()       # raw, nothing adjusted
    (batch,) = bars.attrs["corporate_action_batches"]
    assert batch.origin == "marker" and [r.event_key for r in batch.records] == [
        f"marker:{pd.Timestamp(s[10][0]).date()}:EB:bonus_or_split"]
    # the internal marker API answers the same; the uniform contract method is NOT served (no capability, B3.7 C6)
    with pytest.raises(DataUnavailableError):
        p.fetch_corporate_actions("BBAS3", date(2024, 1, 1), date(2024, 12, 31))
    again = p.marker_batch("BBAS3", date(2024, 1, 1), date(2024, 12, 31))
    assert [r.event_key for r in again.records] == [r.event_key for r in batch.records]
    assert p.held_years() == [2024]


def test_onset_on_the_first_bar_of_a_held_year_is_dated_by_the_previous_year(tmp_path):
    _zip(tmp_path, 2024, [("20241227", "ON  ED  NM", 1000), ("20241230", "ON  ED  NM", 1000)])
    _zip(tmp_path, 2025, [("20250102", "ON  ED  NM", 1000), ("20250103", "ON  NM", 1000),
                          ("20250106", "ON  EJ  NM", 1000)])
    p = provider(tmp_path)
    b = p.marker_batch("BBAS3", date(2025, 1, 1), date(2025, 12, 31))
    assert [r.ex_date for r in b.records] == [date(2025, 1, 6)]   # 2025-01-02 continues the 2024-12-27 window
    only = p.marker_batch("BBAS3", None, None, years=[2025])       # 2024 not read: the 2025-01-02 marker is undatable
    assert [r.ex_date for r in only.records] == [date(2025, 1, 6)]
    assert only.lineage["undated_at_coverage_start"] == [{"date": "2025-01-02", "code": "ED"}]


def _ledger(records):
    return ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                         "record_hash": r.record_hash(), "first_seen_at": "2026-10-18T00:00:00+00:00",
                         "quality_flags": ca._flags(r, None)} for i, r in enumerate(records)])


@pytest.mark.parametrize("src,warns", [("b3_cotahist", True), ("yahoo", False)])
def test_br_unadjusted_event_in_window(src, warns):
    days = pd.bdate_range("2024-04-01", periods=25, tz="UTC")
    bars = pd.DataFrame({"open": 56.46, "high": 56.46, "low": 56.46, "close": 56.46, "adj_close": float("nan"),
                         "volume": 1.0, "dividends": 0.0, "split_ratio": 1.0}, index=days)
    bars.attrs["source"] = {"provider": src}
    led = _ledger(ca.marker_records([{"ex_date": date(2024, 4, 16), "code": "EB", "especi": "ON EB NM"}], "BBAS3"))
    w = ca.run_warnings("BBAS3", led, bars, currency="BRL", backfill=None, start=date(2024, 4, 1),
                        end=date(2024, 5, 3))
    assert [x["code"] for x in w] == (["br_unadjusted_event_in_window"] if warns else [])   # never the generic one
    if warns:
        assert "2024-04-16 EB (bonus_or_split)" in w[0]["message"] and "STRONG" in w[0]["message"]
    outside = ca.run_warnings("BBAS3", led, bars, currency="BRL", backfill=None, start=date(2024, 4, 17),
                              end=date(2024, 5, 3))
    assert outside == []


# --- audit 2026-10-19 (repros of the auditor, kept as regressions)

def test_fetch_bars_window_without_bars_in_a_held_year(tmp_path):
    # HIGH-1: a window without bars (a weekend) and no ISIN in the provider symbol raised IndexError (phase 0
    # regression): it returns the empty frame as before, with no marker batch
    s = especi_series([(10, "ON  NM"), (9, "ON  EB  NM"), (6, "ON  NM")])
    _zip(tmp_path, 2024, [(d, e, 1000) for d, e in s])
    p = provider(tmp_path)
    bars = p.fetch_bars("BBAS3", Frequency.D1, date(2024, 5, 11), date(2024, 5, 12))   # Sat-Sun
    assert bars.empty and "corporate_action_batches" not in bars.attrs
    assert not p.fetch_bars("BBAS3", Frequency.D1, date(2024, 4, 1), date(2024, 5, 3)).empty


def test_kind_change_repeats_a_component_already_open():
    # MEDIUM-1, ITUB4 pattern: EB on 2025-12-26 (bonus), EJB from 2026-01-02 (JCP while still ex-bonus), then EJ
    s = especi_series([(3, "PN  N1"), (4, "PN  EB  N1"), (5, "PN  EJB N1"), (4, "PN  EJ  N1")], "2025-12-19")
    onsets, _ = ca.especi_onsets(frame(s))
    recs = ca.marker_records(onsets, "ITUB4@X")
    assert [r.ex_date for r in recs if r.subtype == "bonus_or_split"] == [pd.Timestamp(s[3][0]).date()]
    assert [r.ex_date for r in recs if r.subtype == "jcp"] == [pd.Timestamp(s[7][0]).date()]
    assert [r.event_key for r in recs if r.subtype == "jcp"][0].endswith(":EJB:jcp")


def test_ex_inside_a_window_is_a_continuation_and_a_new_window_is_whole():
    # A -> EX -> A is ONE event; EX opening a window is an (unknown) event; after a bar without a marker, a full event
    s = especi_series([(2, "PN  N2"), (3, "PN  EJ  N2"), (2, "PN  EX  N2"), (3, "PN  EJ  N2"), (2, "PN  N2"),
                       (2, "PN  EX  N2"), (1, "PN  N2"), (2, "PN  EDJ N2")], "2026-05-25")
    onsets, _ = ca.especi_onsets(frame(s))
    assert [(o["code"], o["components"]) for o in onsets] == [("EJ", ["J"]), ("EX", ["?"]), ("EDJ", ["D", "J"])]
    assert [o["ex_date"] for o in onsets] == [pd.Timestamp(s[i][0]).date() for i in (2, 12, 15)]


def test_marker_on_bar_is_the_comparison_rule_not_the_onset(tmp_path):
    # MEDIUM-2: a monthly JCP inside an open JCP window has NO onset, but its ex bar carries the marker
    s = especi_series([(3, "PN  N1"), (25, "PN  EJ  N1"), (3, "PN  N1")], "2024-03-01")
    _zip(tmp_path, 2024, [(d, e, 1000) for d, e in s])
    p = provider(tmp_path)
    second = pd.Timestamp(s[3 + 21][0]).date()                     # a later JCP ex-date inside the same window
    assert second not in {o["ex_date"] for o in ca.especi_onsets(frame(s))[0]}
    assert p.marker_on_bar("BBAS3", second) == {"bar": True, "held": True, "code": "EJ", "especi": "PN EJ N1"}
    assert p.marker_on_bar("BBAS3", date(2024, 3, 2))["bar"] is False                   # Saturday: no evidence
    assert p.marker_on_bar("BBAS3", date(2023, 3, 1)) == {"bar": False, "held": False, "code": None, "especi": None}
