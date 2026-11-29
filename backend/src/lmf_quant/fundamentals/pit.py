"""Point-in-time access to fundamental facts: the ONLY query path a backtest may use.

Two time dimensions
-------------------
Every fact has the FINANCIAL PERIOD it describes (``period_start`` .. ``period_end``; a balance-sheet
position has only ``period_end``) and the dates it became public: ``filing_date`` (the regulator's
receipt date of the filing that reported it) and ``availability_date`` (first date a backtest may use it).

Availability rules (``availability_for``)
-----------------------------------------
* CVM: DT_RECEB is a DATE without time of day - the filing may have arrived after the close. A value is
  usable from the NEXT B3 session after the receipt date, never on that date.
* SEC: the submissions API gives ``acceptanceDateTime`` (verified to be UTC: EDGAR index pages show the
  same instant in Eastern time). A filing accepted on a NYSE session day at or before ``SEC_CUTOFF``
  (15:30 ET - 30 minutes before the close, a margin for dissemination, which follows acceptance) is usable
  on that session; later, on a non-session day, or without an acceptance timestamp: the next NYSE session
  after the filing date.
Always ``filing_date <= availability_date``; each filing records the rule applied (``availability_basis``).

Query rule
----------
Every function requires ``as_of`` (the backtest's virtual date; a ``date``, not a datetime) and only uses
facts with ``availability_date <= as_of``. For each (statement, scope, account, period) the value known on
``as_of`` is the one of the most recently available filing (a restatement, an amendment or a later
document's comparative figure replaces the earlier value only from its own availability). Nothing is
carried back from a later filing. When nothing is available the result is ``unavailable`` (DATA NOT
AVAILABLE), never an estimate, and its reason never reveals information dated after ``as_of``.

``facts_as_of`` reads the database (the filter is in the SQL); ``select_as_of`` applies the same rule to a
frame of a company's facts (the path used by the data service, whose frames can come from a dataset
snapshot).

Periods
-------
Fiscal years are not always calendar months (US 52/53-week years), so period lengths are classified by
days with the SEC frames tolerance: a year is 365 +/- 30 days, a quarter 91 +/- 30 days.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.calendars import _calendar
from lmf_quant.database.models import Filing, FundamentalFact

CVM_BASIS = "CVM receipt date without time: next B3 session"
AVAILABILITY_RULE = ("CVM: next B3 (BVMF) session after the receipt date (DT_RECEB has no time of day). "
                     "SEC: same NYSE session if accepted by 15:30 ET on a session day, else next NYSE session.")
SEC_CUTOFF = time(15, 30)
NEW_YORK = ZoneInfo("America/New_York")
PERIOD_DAYS = {12: (335, 395), 3: (61, 121), 6: (152, 212), 9: (244, 304)}
KEY = ["statement", "scope", "account_code", "period_start", "period_end"]
FACT_COLUMNS = ["statement", "scope", "account_code", "account_name", "period_start", "period_end", "comparative",
                "value", "currency", "report_date", "filing_date", "availability_date", "regulator", "form_type",
                "document_id", "version", "accepted_at", "filing_id"]


def _next_session(cal_name: str, d: date, inclusive: bool) -> date:
    cal = _calendar(cal_name)
    ts = pd.Timestamp(d) + (pd.Timedelta(0) if inclusive else pd.Timedelta(days=1))
    last = cal.last_session.tz_localize(None) if cal.last_session.tz else cal.last_session
    if ts > last:
        raise ValidationError(f"Date {d} is beyond the {cal_name} calendar ({last.date()}).")
    return cal.date_to_session(ts, direction="next").date()


def availability_date(filing_date: date) -> date:
    """CVM rule: first B3 session strictly after ``filing_date``."""
    return _next_session("BVMF", filing_date, inclusive=False)


def availability_for(regulator: str, filing_date: date, accepted_at: datetime | None = None) -> tuple[date, str]:
    """(availability_date, basis) of a filing under its regulator's rule (module notes)."""
    if regulator == "CVM":
        return availability_date(filing_date), CVM_BASIS
    if regulator == "SEC":
        if accepted_at is not None:
            if accepted_at.tzinfo is None:
                raise ValidationError("SEC acceptance timestamp must be timezone-aware (UTC).")
            local = accepted_at.astimezone(NEW_YORK)
            day = local.date()
            if _calendar("XNYS").is_session(pd.Timestamp(day)) and local.time() <= SEC_CUTOFF:
                return day, f"SEC accepted {local:%Y-%m-%d %H:%M} ET, by 15:30 on a session: same NYSE session"
            return (_next_session("XNYS", day, inclusive=False),
                    f"SEC accepted {local:%Y-%m-%d %H:%M} ET, after 15:30 or not a session: next NYSE session")
        return _next_session("XNYS", filing_date, inclusive=False), "SEC filing date without time: next NYSE session"
    raise ValidationError(f"No availability rule for regulator {regulator!r}.")


def _check_as_of(as_of) -> date:
    if as_of is None:
        raise ValidationError("as_of is required: a point-in-time query needs the backtest's virtual date.")
    if isinstance(as_of, datetime) or not isinstance(as_of, date):
        raise ValidationError(f"as_of must be a date (not {type(as_of).__name__}): availability is by day.")
    return as_of


def span_days(start, end) -> int | None:
    if start is None or pd.isna(start):
        return None
    return (pd.Timestamp(end) - pd.Timestamp(start)).days + 1


def is_period(start, end, months: int | None) -> bool:
    """``months`` None = balance-sheet position; 12 / 9 / 6 / 3 = period of about that length."""
    n = span_days(start, end)
    if months is None:
        return n is None
    lo, hi = PERIOD_DAYS[months]
    return n is not None and lo <= n <= hi


@dataclass
class FactAsOf:
    status: str                         # available | unavailable
    as_of: date
    account_code: str
    period_start: date | None
    period_end: date | None
    value: float | None = None
    currency: str | None = None
    statement: str | None = None
    scope: str | None = None
    account_name: str | None = None
    comparative: bool | None = None
    filing_date: date | None = None
    availability_date: date | None = None
    form_type: str | None = None
    document_id: str | None = None
    version: int | None = None
    regulator: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def select_as_of(facts: pd.DataFrame, as_of: date, *, account_code: str | None = None, statement: str | None = None,
                 scope: str | None = "con", period_end: date | None = None) -> pd.DataFrame:
    """The facts known on ``as_of`` in a frame of a company's facts (latest available value per key)."""
    as_of = _check_as_of(as_of)
    if facts is None or facts.empty:
        return pd.DataFrame(columns=FACT_COLUMNS)
    df = facts[(facts["availability_date"] <= as_of) & (facts["filing_date"] <= as_of)]
    if account_code is not None:
        df = df[df["account_code"] == account_code]
    if statement is not None:
        df = df[df["statement"] == statement]
    if scope is not None:
        df = df[df["scope"] == scope]
    if period_end is not None:
        df = df[df["period_end"] == period_end]
    if df.empty:
        return pd.DataFrame(columns=FACT_COLUMNS)
    order = df.assign(_acc=pd.to_datetime(df["accepted_at"], utc=True).fillna(pd.Timestamp.min.tz_localize("UTC")),
                      _ps=df["period_start"].fillna(date.min))
    order = order.sort_values(["availability_date", "_acc", "filing_date", "version", "filing_id"], kind="mergesort")
    out = order.drop_duplicates(["statement", "scope", "account_code", "_ps", "period_end"], keep="last")
    return out.drop(columns=["_acc", "_ps"]).sort_values(KEY[:3] + ["period_end"]).reset_index(drop=True)


def load_company_facts(session: Session, company_id: int, as_of: date | None = None) -> pd.DataFrame:
    """All facts of a company with their filing (``as_of`` given: only those available on it - SQL filter)."""
    q = (select(FundamentalFact.statement, FundamentalFact.scope, FundamentalFact.account_code,
                FundamentalFact.account_name, FundamentalFact.period_start, FundamentalFact.period_end,
                FundamentalFact.comparative, FundamentalFact.value, FundamentalFact.currency,
                FundamentalFact.report_date, FundamentalFact.filing_date, FundamentalFact.availability_date,
                Filing.regulator, Filing.form_type, Filing.document_id, Filing.version, Filing.accepted_at,
                Filing.id.label("filing_id"))
         .join(Filing, Filing.id == FundamentalFact.filing_id)
         .where(FundamentalFact.company_id == company_id))
    if as_of is not None:
        q = q.where(FundamentalFact.availability_date <= as_of, FundamentalFact.filing_date <= as_of)
    rows = session.execute(q.order_by(FundamentalFact.id)).mappings().all()
    return pd.DataFrame(rows, columns=FACT_COLUMNS)


def facts_as_of(session: Session, company_id: int, as_of: date, *, account_code: str | None = None,
                statement: str | None = None, scope: str = "con", period_end: date | None = None) -> pd.DataFrame:
    """Every fact of a company known on ``as_of`` (nothing later is read from the database)."""
    as_of = _check_as_of(as_of)
    return select_as_of(load_company_facts(session, company_id, as_of), as_of, account_code=account_code,
                        statement=statement, scope=scope, period_end=period_end)


def pick_fact(known: pd.DataFrame, as_of: date, *, account_code: str, period_end: date,
              period_start: date | None = None) -> FactAsOf:
    df = known[(known["account_code"] == account_code) & (known["period_end"] == period_end)]
    if len(df):
        df = df[df["period_start"].isna()] if period_start is None else df[df["period_start"] == period_start]
    if df.empty:
        return FactAsOf("unavailable", as_of, account_code, period_start, period_end,
                        reason=f"DATA NOT AVAILABLE: no filing available on {as_of} reports {account_code} for "
                               f"{period_start or ''}..{period_end}")
    if len(df["statement"].unique()) > 1:
        raise ValidationError(f"Account {account_code} exists in statements {sorted(df['statement'].unique())}; "
                              "choose one (statement=...).")
    return to_fact(df.iloc[0], as_of)


def fact_as_of(session: Session, company_id: int, as_of: date, *, account_code: str, period_end: date,
               period_start: date | None = None, statement: str | None = None, scope: str = "con") -> FactAsOf:
    """The value of one account for one financial period, as known on ``as_of``."""
    known = facts_as_of(session, company_id, as_of, account_code=account_code, statement=statement, scope=scope,
                        period_end=period_end)
    return pick_fact(known, as_of, account_code=account_code, period_end=period_end, period_start=period_start)


def latest_in(known: pd.DataFrame, as_of: date, *, account_code: str, months: int | None) -> FactAsOf:
    df = known[known["account_code"] == account_code]
    if len(df):
        df = df[[is_period(s, e, months) for s, e in zip(df["period_start"], df["period_end"], strict=True)]]
    if df.empty:
        return FactAsOf("unavailable", as_of, account_code, None, None,
                        reason=f"DATA NOT AVAILABLE: no {months or 'point-in-time'}-month value of {account_code} "
                               f"available on {as_of}")
    if len(df["statement"].unique()) > 1:
        raise ValidationError(f"Account {account_code} exists in statements {sorted(df['statement'].unique())}; "
                              "choose one (statement=...).")
    return to_fact(df.sort_values("period_end").iloc[-1], as_of)


def latest_as_of(session: Session, company_id: int, as_of: date, *, account_code: str, months: int | None,
                 statement: str | None = None, scope: str = "con") -> FactAsOf:
    """The most recent period known on ``as_of`` for an account: ``months`` = period length (12 annual,
    3 quarter, None = balance-sheet position). Only facts available on ``as_of`` are considered."""
    known = facts_as_of(session, company_id, as_of, account_code=account_code, statement=statement, scope=scope)
    return latest_in(known, as_of, account_code=account_code, months=months)


def to_fact(r, as_of: date) -> FactAsOf:
    ps = r["period_start"]
    return FactAsOf("available", as_of, r["account_code"], None if pd.isna(ps) else ps, r["period_end"],
                    value=float(r["value"]), currency=r["currency"], statement=r["statement"], scope=r["scope"],
                    account_name=r["account_name"], comparative=bool(r["comparative"]),
                    filing_date=r["filing_date"], availability_date=r["availability_date"],
                    form_type=r["form_type"], document_id=r["document_id"], version=int(r["version"]),
                    regulator=r.get("regulator"))



DATE_COLUMNS = ("period_start", "period_end", "report_date", "filing_date", "availability_date")
STR_COLUMNS = ("statement", "scope", "account_code", "account_name", "currency", "regulator", "form_type",
               "document_id")


def to_storage(facts: pd.DataFrame) -> pd.DataFrame:
    """Stable, Parquet-safe form of a company's facts (dataset snapshots): ISO strings for dates ('' = none),
    fixed dtypes, deterministic row order."""
    df = facts.reindex(columns=FACT_COLUMNS)
    out = pd.DataFrame(index=range(len(df)))
    for c in FACT_COLUMNS:
        v = df[c].reset_index(drop=True)
        if c in DATE_COLUMNS:
            out[c] = ["" if x is None or pd.isna(x) else pd.Timestamp(x).date().isoformat() for x in v]
        elif c == "accepted_at":
            out[c] = ["" if x is None or pd.isna(x) else pd.Timestamp(x).tz_convert("UTC").isoformat() for x in v]
        elif c in STR_COLUMNS:
            out[c] = ["" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x) for x in v]
        elif c == "comparative":
            out[c] = v.astype(bool)
        elif c in ("version", "filing_id"):
            out[c] = v.astype("int64")
        else:
            out[c] = v.astype("float64")
    for c in STR_COLUMNS + DATE_COLUMNS + ("accepted_at",):
        out[c] = out[c].astype("str")          # the dtype Parquet returns them as: the content hash survives
    return out.sort_values(["filing_id", "statement", "scope", "account_code", "period_end", "period_start"],
                           kind="mergesort").reset_index(drop=True)


def from_storage(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse of ``to_storage``: dates as ``datetime.date`` (None when absent), acceptance as UTC timestamps."""
    out = df.copy()
    for c in DATE_COLUMNS:
        out[c] = [None if not x else date.fromisoformat(x) for x in out[c]]
    out["accepted_at"] = [None if not x else pd.Timestamp(x) for x in out["accepted_at"]]
    return out
