"""rules_v12 ``maturity_redemption`` = ``next_bar_v1`` (V12): the value DUE AT MATURITY of a bond whose maturity date has no bar.

One function for the backtest (``BacktestRunner._redemptions_v12``) and the paper broker (``services.paper.instrument_of``), so both
redeem at the same value. Used ONLY when the bond has no close dated on its maturity date (with one, that close is the value - the
provider's redemption bar, unchanged). There is no accrual between the maturity and the bar the redemption is paid on: the value is
the one due at maturity.

The value is CONTRACTUAL - read from the terms, never from market data - and only where the terms define it in the unit of the bars:
a bond quoted in currency per bond (``quote_basis`` ``pu``), not index-linked (``indexer`` ``PRE``), in the portfolio / account
currency, priced as a bond (``pricing_supported``; a SYNTHETIC rate asset is not - its value is an index accrual): face value + the
final coupon (``FixedIncomeInstrument.coupon_amount``) - exactly what ``data.providers.tesouro_direto`` writes on its own redemption
bar of a PU bond. Anything else (VNA / index-linked bonds, % quotes, synthetic assets, another currency) has no value due in the data:
``None`` with the reason (the run warns ``redemption_missing`` and does not redeem, as before)."""

from __future__ import annotations

import math

RULE = "next_bar_v1"


def contractual_redemption(asset, terms, currency: str) -> tuple[float | None, str]:
    """(value per bond in the listing currency, how it was obtained) or (None, why it is not in the data)."""
    meta = getattr(asset, "metadata_", None) or {}
    model = meta.get("model") or {}
    terms_meta = getattr(terms, "metadata_", None) or {}
    kind = str(getattr(terms, "instrument_type", "") or "")
    if (model.get("synthetic") or getattr(terms, "pricing_supported", True) is False or kind.upper().startswith("SYNTHETIC")
            or terms_meta.get("synthetic")):
        return None, "a synthetic rate asset: its value is an index accrual, not stored for the maturity date"
    basis = getattr(terms, "quote_basis", None)
    if basis != "pu":
        return None, f"quoted as {basis!r}, not in currency per bond"
    indexer = str(getattr(terms, "indexer", "") or "").upper()
    if indexer != "PRE":
        return None, f"indexed to {indexer or 'an index'}: the value due at maturity (VNA) is market data, not a contractual number"
    if getattr(asset, "currency", None) != currency:
        return None, f"in {getattr(asset, 'currency', None)}, not in the portfolio currency {currency}"
    face = getattr(terms, "face_value", None)
    if face is None or not math.isfinite(float(face)) or float(face) <= 0:
        return None, "no face value in the terms"
    face = float(face)
    freq, rate = int(getattr(terms, "coupon_frequency", 0) or 0), getattr(terms, "coupon_rate", None)
    coupon = 0.0
    if freq and rate:
        # FixedIncomeInstrument.coupon_amount for a PU bond (unit = face value)
        if getattr(terms, "day_count", None) == "BUS/252":
            coupon = ((1.0 + float(rate)) ** (1.0 / freq) - 1.0) * face
        else:
            coupon = float(rate) / freq * face
    return face + coupon, ("face value + final coupon" if coupon else "face value")
