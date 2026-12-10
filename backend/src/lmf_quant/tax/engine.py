"""After-tax estimate of a finished backtest (rule ``tax_br_v1``). Pure: frames in, dict out.

Individual (``pf``) - from the CLOSED round-trip trades the engine recorded (gain = the trade's P&L, net of fees):
  * stock exchange, per month: gains and losses of the month are netted inside each loss pool (common: stocks, ETFs,
    BDRs, futures; FII apart; day trade apart, entry and exit on the same day); a month's loss is carried forward
    without limit of time; stocks are exempt in a month whose stock SALES total up to 20 000 (the exempt gain uses no
    carried loss; a loss of such a month is still carried); tax is paid at the end of the following month;
  * fixed income and non-listed funds: per trade, on a positive gain, at the regressive rate of its holding period in
    calendar days, withheld on the exit date; LCI / LCA / CRI / CRA exempt; no offset of losses;
  * assets abroad: net gain of the calendar year at 15%, losses carried forward, paid at the end of May of the
    following year;
  * crypto: per month, exempt when the month's sales are up to 35 000, progressive from 15%; no loss carry.
After-tax curve: each payment removes its fraction of the PRE-TAX equity of the payment date (tax_k / equity_k), as if
paid by selling a pro-rata slice of the portfolio; net_t = equity_t x product(1 - tax_k / equity_k) over the payments
up to t. A tax due after the last bar is deducted on the last bar (marked ``accrued``).

Fund (``fund``): the portfolio pays nothing; the INVESTOR of the quota does. An investor who enters on the first bar
and redeems on the last: come-cotas on the last bar of May and November (quotas are cancelled), then the redemption
tax at the rate of the holding period, less what come-cotas already took.

Not covered (said in ``limits``): income events (dividends, coupons, rents) - the backtest does not store them; open
positions (no sale, no tax); IOF; the R$ 50 000 monthly dividend withholding; average-cost matching (the engine's
round trips are used); the rules of past years.
"""

from __future__ import annotations

import pandas as pd

from lmf_quant.tax import rules as R

LIMITS = [
    "Estimativa com as regras de hoje aplicadas a todo o período; não substitui a apuração de um contador.",
    "Rendimentos (dividendos, JCP, cupons, aluguéis) não entram: o backtest não guarda esses eventos. Dividendos de "
    "ações e rendimentos de FII são, em regra, isentos; cupons de renda fixa tributável não estão descontados.",
    "Posições ainda abertas no fim do período não pagam imposto (não houve venda).",
    "O ganho de cada venda é o da operação registrada pelo motor (entrada e saída casadas), não o preço médio fiscal.",
    "IOF de resgates em menos de 30 dias e a retenção de 10% sobre dividendos acima de R$ 50 mil por mês não são "
    "calculados.",
]


def _month_end(period: pd.Period) -> pd.Timestamp:
    return period.to_timestamp(how="end").normalize()


def _pf_payments(trades: pd.DataFrame, classes: dict[str, str]) -> tuple[list[dict], list[str]]:
    """[{due, tax, tax_class, base}] of an individual, from closed trades (symbol, entry_ts, exit_ts, quantity,
    exit_price, pnl)."""
    notes: list[str] = []
    if not len(trades):
        return [], notes
    t = trades.copy()
    t["entry"] = pd.to_datetime(t["entry_ts"], utc=True).dt.tz_localize(None)
    t["exit"] = pd.to_datetime(t["exit_ts"], utc=True).dt.tz_localize(None)
    t["cls"] = t["symbol"].map(lambda s: classes.get(s, "none"))
    t["sales"] = (t["quantity"].abs() * t["exit_price"]).astype(float)
    t["month"] = t["exit"].dt.to_period("M")
    t["day_trade"] = t["entry"].dt.normalize() == t["exit"].dt.normalize()
    out: list[dict] = []

    # --- stock exchange: monthly, by loss pool ---
    ex = t[t["cls"].isin(R.EXCHANGE)]
    carried = {"common": 0.0, "fii": 0.0, "day": 0.0}
    for month in sorted(ex["month"].unique()):
        m = ex[ex["month"] == month]
        due = _month_end(month + 1)
        day = m[m["day_trade"]]
        normal = m[~m["day_trade"]]
        if len(day):
            net = float(day["pnl"].sum()) + carried["day"]
            carried["day"] = min(net, 0.0)
            if net > 0:
                out.append({"due": due, "tax": net * R.DAY_TRADE_RATE, "tax_class": "day_trade", "base": net})
        stock = normal[normal["cls"] == "br_stock"]
        exempt = len(stock) > 0 and float(stock["sales"].sum()) <= R.EXCHANGE["br_stock"]["exempt_sales"]
        for pool in ("common", "fii"):
            part = normal[normal["cls"].map(lambda c: R.EXCHANGE[c]["pool"]) == pool]
            if not len(part):
                continue
            by_cls = part.groupby("cls")["pnl"].sum().to_dict()
            if pool == "common" and exempt and by_cls.get("br_stock", 0.0) > 0:
                by_cls.pop("br_stock")                      # exempt gain: not taxed, uses no carried loss
            net = float(sum(by_cls.values())) + carried[pool]
            carried[pool] = min(net, 0.0)
            if net > 0:
                # one rate per pool (15% common, 20% FII); the class shown is the one with the largest gain
                lead = max(by_cls, key=lambda c: by_cls[c])
                out.append({"due": due, "tax": net * R.EXCHANGE[lead]["rate"], "tax_class": lead, "base": net})
    if any(v < 0 for v in carried.values()):
        notes.append("Há prejuízo de bolsa ainda não compensado no fim do período.")

    # --- fixed income and non-listed funds: withheld per trade ---
    fi = t[t["cls"].isin(("fixed_income", "fund")) & (t["pnl"] > 0)]
    for r in fi.itertuples():
        rate = R.table_rate(R.REGRESSIVE, int((r.exit - r.entry).days))
        out.append({"due": r.exit.normalize(), "tax": float(r.pnl) * rate, "tax_class": r.cls, "base": float(r.pnl)})
    if (t["cls"] == "fund").any():
        notes.append("Fundos não listados: imposto só no resgate, pela tabela regressiva (o come-cotas semestral, que "
                     "antecipa parte desse imposto, não é simulado no perfil pessoa física).")

    # --- assets abroad: calendar year ---
    fo = t[t["cls"] == "foreign"]
    carry = 0.0
    for year in sorted(fo["exit"].dt.year.unique()):
        net = float(fo.loc[fo["exit"].dt.year == year, "pnl"].sum()) + carry
        carry = min(net, 0.0)
        if net > 0:
            out.append({"due": pd.Timestamp(year=int(year) + 1, month=5, day=31), "tax": net * R.FOREIGN_RATE,
                        "tax_class": "foreign", "base": net})
    if len(fo):
        notes.append("Ativos no exterior: o ganho é o da operação na moeda do backtest; a variação cambial só entra se "
                     "o backtest foi feito em reais.")

    # --- crypto: monthly ---
    cr = t[t["cls"] == "crypto"]
    for month in sorted(cr["month"].unique()):
        m = cr[cr["month"] == month]
        gain = float(m["pnl"].sum())
        if gain > 0 and float(m["sales"].sum()) > R.CRYPTO_EXEMPT_SALES:
            out.append({"due": _month_end(month + 1), "tax": R.crypto_tax(gain), "tax_class": "crypto", "base": gain})
    return out, notes


def _net_curve(equity: pd.Series, payments: list[dict]) -> tuple[pd.Series, list[dict]]:
    idx = equity.index
    factor = pd.Series(1.0, index=idx)
    rows = []
    for p in sorted(payments, key=lambda x: x["due"]):
        pos = int(idx.searchsorted(p["due"], side="left"))
        accrued = pos >= len(idx)
        pos = min(pos, len(idx) - 1)
        eq = float(equity.iloc[pos])
        frac = min(p["tax"] / eq, 1.0) if eq > 0 else 0.0
        factor.iloc[pos:] *= (1.0 - frac)
        rows.append({**p, "due": p["due"].date(), "paid_on": idx[pos].date(), "accrued": accrued})
    return equity * factor, rows


def _annual(series: pd.Series, ppy: float) -> float | None:
    n = len(series) - 1
    if n < 1 or series.iloc[0] <= 0 or series.iloc[-1] <= 0:
        return None
    return float((series.iloc[-1] / series.iloc[0]) ** (ppy / n) - 1.0)


def _fund_investor(equity: pd.Series, fund_type: str) -> tuple[pd.Series, list[dict], float]:
    spec = R.FUND_TYPES[fund_type]
    idx = equity.index
    quota = equity / float(equity.iloc[0])
    shares, cost, taxed_gain, cc_paid = 1.0, 1.0, 0.0, 0.0
    held = pd.Series(1.0, index=idx)
    rows = []
    if spec["come_cotas"] is not None:
        months = pd.Series(idx.month, index=idx)
        last_of_month = months.ne(months.shift(-1))
        for i, d in enumerate(idx[:-1]):
            if d.month in (5, 11) and bool(last_of_month.iloc[i]) and i > 0:
                gain = shares * (float(quota.iloc[i]) - cost)
                if gain > 0:
                    tax = gain * spec["come_cotas"]
                    shares -= tax / float(quota.iloc[i])
                    cost = float(quota.iloc[i])
                    taxed_gain += gain
                    cc_paid += tax
                    held.iloc[i:] = shares
                    rows.append({"due": d.date(), "paid_on": d.date(), "accrued": False, "tax_class": "come_cotas",
                                 "tax": tax * float(equity.iloc[0]), "base": gain * float(equity.iloc[0])})
    days = int((idx[-1] - idx[0]).days)
    rate = R.table_rate(spec["table"], days)
    last_gain = max(shares * (float(quota.iloc[-1]) - cost), 0.0)
    final = max((last_gain + taxed_gain) * rate - cc_paid, 0.0)
    rows.append({"due": idx[-1].date(), "paid_on": idx[-1].date(), "accrued": False, "tax_class": "redemption",
                 "tax": final * float(equity.iloc[0]), "base": (last_gain + taxed_gain) * float(equity.iloc[0])})
    net = held * quota * float(equity.iloc[0])
    net.iloc[-1] -= final * float(equity.iloc[0])
    return net, rows, rate


def estimate(trades: pd.DataFrame, equity: pd.Series, classes: dict[str, str], profile: str = "pf",
             fund_type: str = "long_term", periods_per_year: float = 252.0) -> dict:
    """``equity``: pre-tax equity by bar (DatetimeIndex, naive or UTC). ``classes``: symbol -> ``rules.tax_class``."""
    if profile not in ("pf", "fund"):
        raise ValueError("profile must be 'pf' or 'fund'")
    if profile == "fund" and fund_type not in R.FUND_TYPES:
        raise ValueError(f"fund_type must be one of {sorted(R.FUND_TYPES)}")
    eq = equity.astype(float).copy()
    eq.index = pd.DatetimeIndex(pd.to_datetime(eq.index, utc=True)).tz_localize(None).normalize()
    notes: list[str] = []
    extra: dict = {}
    if profile == "pf":
        closed = trades[~trades["is_open"].astype(bool)] if len(trades) else trades
        payments, notes = _pf_payments(closed, classes)
        net, rows = _net_curve(eq, payments)
        used = sorted({classes.get(s, "none") for s in (trades["symbol"].unique() if len(trades) else [])})
        if "none" in used:
            notes.append("Há ativos sem regra de imposto nesta tabela (índices, moedas, commodities à vista): o ganho "
                         "deles não foi tributado.")
        if "br_etf" in used:
            notes.append("ETFs tratados como de renda variável (15%); ETFs de renda fixa têm alíquota própria (25%, "
                         "20% ou 15% conforme o prazo da carteira).")
        if "br_fii" in used:
            notes.append("Fundos listados em bolsa tratados como FII / Fiagro (20% sobre o ganho).")
        extra["classes"] = {c: R.CLASS_LABEL.get(c, c) for c in used}
    else:
        net, rows, rate = _fund_investor(eq, fund_type)
        extra.update(fund_type=fund_type, redemption_rate=rate)
        notes.append("Perfil gestora: a carteira do fundo não paga imposto; o valor líquido é o de um cotista que "
                     "entra no primeiro dia e resgata no último.")
    total = float(sum(r["tax"] for r in rows))
    by_year: dict[int, float] = {}
    by_class: dict[str, float] = {}
    for r in rows:
        by_year[r["paid_on"].year] = by_year.get(r["paid_on"].year, 0.0) + r["tax"]
        by_class[r["tax_class"]] = by_class.get(r["tax_class"], 0.0) + r["tax"]
    gross_gain = float(eq.iloc[-1] - eq.iloc[0])
    return {"rule": R.RULE, "rules_checked_on": R.CHECKED_ON, "profile": profile, **extra,
            "tax_total": total, "tax_by_year": [{"year": y, "tax": v} for y, v in sorted(by_year.items())],
            "tax_by_class": [{"tax_class": c, "label": {**R.CLASS_LABEL, "day_trade": "Day trade",
                                                         "come_cotas": "Come-cotas", "redemption": "Resgate"}.get(c, c),
                              "tax": v} for c, v in sorted(by_class.items(), key=lambda kv: -kv[1])],
            "payments": rows,
            "gross": {"final": float(eq.iloc[-1]), "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
                      "annual_return": _annual(eq, periods_per_year)},
            "net": {"final": float(net.iloc[-1]), "total_return": float(net.iloc[-1] / eq.iloc[0] - 1.0),
                    "annual_return": _annual(net, periods_per_year)},
            "tax_share_of_gain": total / gross_gain if gross_gain > 0 else None,
            "curve": {"dates": [d.date().isoformat() for d in eq.index], "gross": [float(v) for v in eq.to_numpy()],
                      "net": [float(v) for v in net.to_numpy()]},
            "notes": notes, "limits": LIMITS}
