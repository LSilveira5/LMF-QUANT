"""Pinned trading-calendar library (B3.7 C9, 2026-10-31).

Every session, open / close and lunch break the platform evaluates comes from the ``exchange_calendars`` library (plus the
platform's own versioned overlays, ``calendars.OVERLAY_TABLES``). A library upgrade that moved one past session or one close
would change recorded runs silently (missing-session counts, availability instants, annualization...). This module pins
what the library gives:

* ``CALENDAR_PINS[pin]``: the library version and, per calendar of the venue table (``calendars.SUPPORTED_CALENDARS``
  without 24/7), the SHA-256 of its schedule - every session from the platform's first day (``calendars.calendar_first_day``)
  to the earlier of the pin's horizon (``through``) and the library's own ``bound_max`` (XSHG / XBOM: 2026-12-31), one row
  per session with its open, break start, break end and close in UTC. The span itself (first and last session) is in the
  hashed text, so a library that extends a bound changes the hash.
* ``SESSIONS_SHA256``: one SHA-256 over the per-calendar hashes of the pin (content only - an upgrade that changes
  nothing in the horizon keeps it).
* A test (``tests/unit/test_calendar_pin.py``) recomputes the live fingerprint and fails when the installed library
  differs from the pin in version or in any session / hour of the horizon: an upgrade is never silent. The decision is
  then explicit (docs/BACKTEST_METHODOLOGY.md, "Biblioteca de calendarios fixada"): no difference in the whole horizon
  -> the new version joins the pin's ``compatible`` versions (archived comparison, ``compare``); a difference -> a NEW
  execution-rules version with a new pin, the older versions reading the old sessions (a shim / frozen table), never in
  place.
* ``rules_v9`` (``backtest.execution_rules``) records the pin in ``data_snapshot.execution_rules`` (``calendar_pin``,
  ``calendar_library``, ``calendar_sessions_through``, ``calendar_sessions_sha256``); a record whose pin is not this code's
  is refused (a rerun would not be a reproduction). rules_v0 .. rules_v8 records are unchanged (they ran on 4.13.2: the
  only version ever locked in ``backend/uv.lock``, from 2026-09-22).

CLI (the archived comparison of an upgrade; run once in the OLD image and once in the NEW one, then compare):

    python -m lmf_quant.data.calendar_pin dump OUT_DIR [--through YYYY-MM-DD]
    python -m lmf_quant.data.calendar_pin compare OLD_DIR NEW_DIR [--until YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import exchange_calendars as xc
import pandas as pd

from lmf_quant.data import calendars

LIBRARY = "exchange_calendars"


@dataclass(frozen=True)
class CalendarPin:
    library_version: str                 # exchange_calendars.__version__ the pin was computed with
    through: date                        # the horizon of the hashed schedules (or the library bound, if earlier)
    calendars: dict[str, str] = field(default_factory=dict)    # calendar -> SHA-256 of its schedule text
    # later library versions PROVEN to give the same schedules through the whole horizon (archived ``compare`` + the
    # gate test on the new version): they may run and record under this pin. Any difference is a NEW pin, never added here
    compatible: tuple[str, ...] = ()

    @property
    def library(self) -> str:
        return f"{LIBRARY} {self.library_version}"

    @property
    def versions(self) -> tuple[str, ...]:
        return (self.library_version, *self.compatible)

    def sha256(self) -> str:
        return combined_sha256(self.calendars)


def combined_sha256(per_calendar: dict[str, str]) -> str:
    """One SHA-256 over the per-calendar hashes (sorted by calendar)."""
    text = "".join(f"{name}:{sha}\n" for name, sha in sorted(per_calendar.items()))
    return hashlib.sha256(text.encode()).hexdigest()


# the pin of exchange_calendars 4.13.2 (computed in the test image, --network none, 2026-10-31; 26 calendars). Horizon
# 2027-12-31: it covers every session a run can use until the end of 2027 (data never reach past today); revisit it before
# ``PIN_REVIEW_BY`` and at any library upgrade (a run ending after the horizon warns ``calendar_pin_horizon``).
PIN_XC_4_13_2 = "xc_4.13.2"
CALENDAR_PINS: dict[str, CalendarPin] = {
    PIN_XC_4_13_2: CalendarPin("4.13.2", date(2027, 12, 31), {
        "BVMF": "14ad1778f2d726059d4ce1577f1e3103b55b7aa33b968396842c9e2bfc7f6c74",
        "CMES": "bfb9cb7f27228b2d56d3fb4963e8aab35aa75abcecf244bdcd6fcd1027987d74",
        "XAMS": "cb6d31e883dd39552f224d0c708aa4fecf77fd50714b310c83314e53739dd09f",
        "XBOM": "4894783e92cfdc2e35660acde1056c1c4bd6fa90f8989db22f15456ffd2735df",
        "XBRU": "a44dafddaea6eeb4367b087f80256b4b78bdc1d9f9b097392399013003e0a97f",
        "XCSE": "518a91b43e4e5a2131046e83421f7108238a825d5a168ff2a9459e24aeff5d98",
        "XDUB": "eedbf2235f44919f8d4dc51127f0d31aec99bef314809c52fb20d817bf714997",
        "XETR": "c21f2cb424176141735870a85d97655448f7e81142dabf34ba76aa6d1b67f56a",
        "XFRA": "2bcdac1c82cfe4d5efd246630828245ee906bf46b7e30e7807c6b108c9e5e6e0",
        "XHEL": "c12e055f097e769eddbef7d64e30cb69b8632e4498d7d69469bfb200395468e4",
        "XHKG": "4113635c65a26e323e4a711a79f2de17ab1b58bca1a12ea25e69037f2c612ad5",
        "XKRX": "4ed6d0b5cd9fb447cad23cb556d615cffc8c6d2f0fadcf188a3dc0321e4eaf1d",
        "XLIS": "3fcf1f442ca13171ba4f68f4d56800fad5b7116f5fa7a77747718ddcffd8838b",
        "XLON": "50c67d41686bb1fa40474265f741eee9ed1f83737b0b2e60de55a7e482b0f961",
        "XMAD": "943221a48bad477985a0430d2278cda759f2777836a8921376f848b94242947a",
        "XMIL": "664e0bd45986fcf9036f737975fb6ddef9a857d988feb1835106fee9073f6571",
        "XNYS": "805ece51f97b2390024cbab30308f55c24f7df08315b3be3531156b4323f99fc",
        "XOSL": "259b91bf4fb5aaf38e001e77476406b5b935d2524a6243d731f557187ef12419",
        "XPAR": "a1448a10186829675000e0df0ab78f2e24485ff3b268886abd4ce8bac7f08c0f",
        "XSHG": "19554a020992e9c6b5e5b93c86c042f646fa7de4f8c99d62440a45d6a70efb11",
        "XSTO": "b5314dd591cd9d8b1ff9cdc42bd4bd05d850ca8575922cd96fc94d7d30067b32",
        "XSWX": "5a48406f9c583588f7f486bdc4b58545a21acc37d7a14ec9977ab74eb25d29ee",
        "XTAI": "e4b6d162a48a15923a4dda49e9bf1a3971d6bae8eb387539b86b8c7270cd398b",
        "XTKS": "4d42277e8dfa9b2348323b3d7401a76c411296f4d8435e11584039f371fe68fb",
        "XTSE": "45cc39f49faab6f630f993deda2a521ecf52c68383b00d2719fb399cd8c6927d",
        "XWBO": "67e3554acc4c946fbb52d088251e361509b35f2b3467192a161cb84222829cbe",
    }),
}
LATEST_PIN = PIN_XC_4_13_2
PIN_REVIEW_BY = date(2027, 12, 1)
PINNED_LIBRARY = CALENDAR_PINS[LATEST_PIN].library
PIN_THROUGH = CALENDAR_PINS[LATEST_PIN].through
SESSIONS_SHA256 = CALENDAR_PINS[LATEST_PIN].sha256()


class CalendarPinError(ValueError):
    """The installed calendar library is not the pinned one, or a recorded pin is not this code's."""


def pinned_calendar_names() -> tuple[str, ...]:
    """The exchange calendars of the venue table (24/7 is a platform rule, not a library calendar)."""
    return tuple(sorted(c for c in calendars.SUPPORTED_CALENDARS if c != calendars.CONTINUOUS))


def _iso(ts) -> str:
    return "" if pd.isna(ts) else pd.Timestamp(ts).tz_convert("UTC").isoformat()


def schedule_text(name: str, through: date) -> str:
    """The hashed text of one calendar: a header with the span, then one line per session
    ``date,open,break_start,break_end,close`` (UTC ISO, empty for no break). Built from the platform's first day
    (``calendar_first_day``: CALENDAR_START, the library's bound_min or an evidenced floor) to the earlier of ``through``
    and the library's bound_max. Library schedule only - the platform's overlays are versioned on their own."""
    first = calendars.calendar_first_day(name)
    end = pd.Timestamp(through)
    bound = xc.get_calendar(name).bound_max()
    if bound is not None:
        end = min(end, pd.Timestamp(bound).tz_localize(None))
    sched = xc.get_calendar(name, start=first, end=end).schedule
    lines = [f"{name} first={sched.index[0].date().isoformat()} last={sched.index[-1].date().isoformat()} "
             f"n={len(sched)}\n"]
    lines += [f"{d.date().isoformat()},{_iso(r.open)},{_iso(r.break_start)},{_iso(r.break_end)},{_iso(r.close)}\n"
              for d, r in zip(sched.index, sched.itertuples(index=False), strict=True)]
    return "".join(lines)


def fingerprint(through: date | None = None, names: tuple[str, ...] | None = None) -> dict[str, str]:
    """Per-calendar SHA-256 of the installed library (``schedule_text``); ~10 s for the 26 calendars."""
    through = through or PIN_THROUGH
    return {n: hashlib.sha256(schedule_text(n, through).encode()).hexdigest()
            for n in (names or pinned_calendar_names())}


def check_installed_library(pin: str = LATEST_PIN) -> None:
    """Cheap guard (no calendar is built): the installed library version must be the pin's (or one proven compatible).
    A run recording a pin with another library installed would record a hash it did not use."""
    p = CALENDAR_PINS[pin]
    if xc.__version__ not in p.versions:
        raise CalendarPinError(
            f"the installed {LIBRARY} {xc.__version__} is not the pinned {' / '.join(p.versions)} (pin {pin}): "
            "compare the sessions (python -m lmf_quant.data.calendar_pin dump / compare) and pin the new version - an "
            "unchanged horizon keeps "
            "the execution rules, any difference needs a NEW execution-rules version (docs/BACKTEST_METHODOLOGY.md).")


def record(pin: str) -> dict:
    """The keys a rules version with a calendar pin records (``data_snapshot.execution_rules``): the pin, the INSTALLED
    library (``check_installed_library`` first: the pin's or a proven-compatible version), the horizon and the hash."""
    check_installed_library(pin)
    p = CALENDAR_PINS[pin]
    return {"calendar_pin": pin, "calendar_library": f"{LIBRARY} {xc.__version__}",
            "calendar_sessions_through": p.through.isoformat(), "calendar_sessions_sha256": p.sha256()}


def check_record(rec: dict) -> None:
    """A recorded pin must be this code's pin: same horizon and hash, a library version of the pin."""
    pin = rec.get("calendar_pin")
    if pin not in CALENDAR_PINS:
        raise CalendarPinError(f"unknown calendar pin {pin!r} in the record (known: {', '.join(CALENDAR_PINS)})")
    p = CALENDAR_PINS[pin]
    want = {"calendar_sessions_through": p.through.isoformat(), "calendar_sessions_sha256": p.sha256(),
            "calendar_library": [f"{LIBRARY} {v}" for v in p.versions]}
    bad = {k: (rec.get(k), v) for k, v in want.items()
           if (rec.get(k) not in v if isinstance(v, list) else rec.get(k) != v)}
    if bad:
        raise CalendarPinError(f"the recorded calendar pin {pin!r} differs from this code's ({bad}): the calendar "
                               "library or its pinned sessions changed after the run - a rerun would not be a "
                               "reproduction")


def horizon_warnings(pin: str | None, end) -> list[dict]:
    """``calendar_pin_horizon`` (warning): the run ends after the pin's horizon - sessions there are the installed
    library's, not covered by the pinned hash (an upgrade could change them without the gate noticing)."""
    if pin is None:
        return []
    p = CALENDAR_PINS[pin]
    if pd.Timestamp(end).date() <= p.through:
        return []
    return [{"level": "warning", "code": "calendar_pin_horizon",
             "message": f"the period ends {pd.Timestamp(end).date()}, after {p.through}, the horizon of the "
                        f"calendar pin {pin} ({p.library}): sessions after it are not covered by the pinned hash. Pin the calendars "
                        "again (a new execution-rules version) before relying on them."}]


# --- archived comparison of two library versions (CLI) ---------------------------------------------------------------

def dump(out: Path, through: date | None = None) -> dict:
    """Write one text file per calendar (``schedule_text``) and ``manifest.json`` (library version, horizon, hashes)."""
    through = through or PIN_THROUGH
    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for name in pinned_calendar_names():
        text = schedule_text(name, through)
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
        per[name] = hashlib.sha256(text.encode()).hexdigest()
    manifest = {"library": f"{LIBRARY} {xc.__version__}", "through": through.isoformat(), "calendars": per,
                "sha256": combined_sha256(per)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return manifest


def _rows(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return {ln.split(",", 1)[0]: ln.split(",", 1)[1] for ln in lines}


def compare(old: Path, new: Path, until: date | None = None) -> dict:
    """Per calendar: sessions only in OLD, only in NEW and sessions whose hours differ, restricted to dates <= ``until``
    (default: no limit). ``identical`` is True only when no calendar differs in that window."""
    lim = until.isoformat() if until else "9999-12-31"
    report: dict = {"old": json.loads((old / "manifest.json").read_text(encoding="utf-8")).get("library"),
                    "new": json.loads((new / "manifest.json").read_text(encoding="utf-8")).get("library"),
                    "until": until.isoformat() if until else None, "calendars": {}}
    names = sorted({p.stem for p in old.glob("*.txt")} | {p.stem for p in new.glob("*.txt")})
    for name in names:
        a = _rows(old / f"{name}.txt") if (old / f"{name}.txt").exists() else {}
        b = _rows(new / f"{name}.txt") if (new / f"{name}.txt").exists() else {}
        a = {d: v for d, v in a.items() if d <= lim}
        b = {d: v for d, v in b.items() if d <= lim}
        only_old, only_new = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        hours = sorted(d for d in set(a) & set(b) if a[d] != b[d])
        report["calendars"][name] = {"sessions_old": len(a), "sessions_new": len(b), "only_old": only_old,
                                     "only_new": only_new, "hours_changed": hours,
                                     "identical": not (only_old or only_new or hours)}
    report["identical"] = all(c["identical"] for c in report["calendars"].values())
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lmf_quant.data.calendar_pin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out", type=Path)
    d.add_argument("--through", type=date.fromisoformat, default=None)
    c = sub.add_parser("compare")
    c.add_argument("old", type=Path)
    c.add_argument("new", type=Path)
    c.add_argument("--until", type=date.fromisoformat, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "dump":
        m = dump(args.out, args.through)
        print(json.dumps({k: m[k] for k in ("library", "through", "sha256")}))
        return 0
    rep = compare(args.old, args.new, args.until)
    print(json.dumps(rep, indent=1))
    return 0 if rep["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
