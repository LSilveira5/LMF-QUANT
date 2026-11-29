"""Official VNA (valor nominal atualizado) from the BCB index series (pure functions).

NTN-B / NTN-B Principal (IPCA)
  VNA = 1000 on 2000-07-15 (base date). On the 15th of month m it is multiplied by
  (1 + IPCA of month m-1): the index published in month m for the previous month.
  Between two 15ths the official VNA is projected pro rata (in business days) with a PROJECTED
  IPCA for the current month (ANBIMA's projection), which is not an available series. Without a
  projection supplied by the caller, the value returned is the VNA of the last 15th and the
  pro-rata part is reported as DATA NOT AVAILABLE. (Using the last realized IPCA as the
  projection was tested and rejected: on 2026-09-18 it missed the VNA implied by prices by 0.1%,
  because August 2026 had deflation while the market projected +0.4% a month.)
  Checked 2026-09-23 against the VNA implied by Tesouro Direto prices: relative difference
  ~1.6e-5 on the 15ths (2024-2026); SGS 433 publishes the monthly IPCA with 2 decimals, so
  small differences to the official VNA are expected.

LFT (Selic)
  VNA = 1000 on 2000-07-01, multiplied every business day by (1 + Selic of that day), for the
  days strictly before the settlement date. Checked 2026-09-23 against implied VNA: 3e-6 to 6e-5.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.fixed_income.calendar import BrazilCalendar

NTNB_BASE = date(2000, 7, 15)
LFT_BASE = date(2000, 7, 1)


def ntnb_vna_15ths(ipca_monthly: pd.Series) -> pd.Series:
    """VNA on the 15th of each month from the monthly IPCA (% change, indexed by month start)."""
    ipca = ipca_monthly.sort_index()
    out = {pd.Timestamp(NTNB_BASE): 1000.0}
    d, v = pd.Timestamp(NTNB_BASE), 1000.0
    while True:
        ref = d.replace(day=1)                 # month of d; its IPCA updates the VNA on the next 15th
        if ref not in ipca.index:
            break
        v *= 1.0 + float(ipca[ref]) / 100.0
        d = d + pd.DateOffset(months=1)
        out[d] = v
    return pd.Series(out)


def ntnb_vna(settlement: date, ipca_monthly: pd.Series, projection_pct: float | None = None) -> tuple[float, dict]:
    """VNA at ``settlement``: exact on the 15ths; in between, pro rata with ``projection_pct`` (the
    projected IPCA of the month, % ) when given, else the last 15th's VNA (projection unavailable)."""
    v15 = ntnb_vna_15ths(ipca_monthly)
    known = v15[v15.index <= pd.Timestamp(settlement)]
    if known.empty:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: settlement {settlement} is before the NTN-B base date.")
    last15, vna = known.index[-1], float(known.iloc[-1])
    info = {"method": "IPCA (BCB SGS 433) chained from 1000 on 2000-07-15", "last_update": last15.date().isoformat(),
            "vna_last_15th": vna}
    if last15.date() == settlement:
        return vna, {**info, "projection": None}
    nxt = last15 + pd.DateOffset(months=1)
    cal = BrazilCalendar(settlement)
    elapsed = cal.business_days(last15.date(), settlement)
    total = cal.business_days(last15.date(), nxt.date())
    if projection_pct is None:
        return vna, {**info, "projection": None, "elapsed_business_days": elapsed, "month_business_days": total,
                     "pro_rata": f"DATA NOT AVAILABLE: {elapsed}/{total} business days of the month's IPCA "
                                 "projection (ANBIMA) are not included; value = VNA of the last 15th"}
    value = vna * (1.0 + projection_pct / 100.0) ** (elapsed / total)
    return value, {**info, "projection": {"ipca_pct": projection_pct, "business_days": f"{elapsed}/{total}",
                                          "source": "supplied by the caller"}}


def lft_vna(settlement: date, selic_daily: pd.Series) -> tuple[float, dict]:
    """VNA of the LFT at ``settlement`` from the daily Selic (% per business day)."""
    s = selic_daily.sort_index()
    s = s[(s.index >= pd.Timestamp(LFT_BASE)) & (s.index < pd.Timestamp(settlement))]
    if s.empty:
        raise DataUnavailableError("DATA NOT AVAILABLE: no Selic observations before the settlement date.")
    gap = (pd.Timestamp(settlement) - s.index[-1]).days
    if gap > 7:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: Selic series ends {gap} days before {settlement}.")
    value = 1000.0 * float((1.0 + s / 100.0).prod())
    return value, {"method": "Selic (BCB SGS 11) compounded daily from 1000 on 2000-07-01",
                   "last_selic_date": s.index[-1].date().isoformat(), "observations": len(s)}
