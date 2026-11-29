"""Seeding of the international Market Data catalog (``data/international_catalog.py``). Idempotent: an instrument
already registered is reported, never duplicated or overwritten. Every step returns a report; a part that cannot run
(e.g. Alpaca without credentials) says why and registers nothing - no fallback to another source.

Parts:
* ``crypto``       Binance spot pairs (public data; pair existence checked against exchangeInfo);
* ``commodities``  commodity spot listings of the catalog, priced by FRED;
* ``ucits``        Irish UCITS ETFs: security (ISIN, domicile, fund currency), fund terms and listings - no prices;
* ``us``           US ETFs + S&P 100 via Alpaca (venue from Alpaca's assets endpoint; needs the free API keys), the
                   S&P 100 membership set, and the issuer links of the stocks already ingested from the SEC;
* ``sec``          SEC fundamentals of the S&P 100 issuers (ticker -> CIK from SEC company_tickers.json).
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.core.errors import LMFError
from lmf_quant.data import international_catalog as cat
from lmf_quant.data.commodities import SPOT
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database.models import (
    Asset,
    CompanyRegistration,
    DataProvider,
    Security,
    UniverseMembership,
)
from lmf_quant.services import instruments
from lmf_quant.services.assets import register_asset

PARTS = ("crypto", "commodities", "ucits", "us", "sec")


def _listing(session: Session, ticker: str, venue: str) -> Asset | None:
    return session.scalar(select(Asset).where(Asset.symbol == ticker, Asset.exchange == venue,
                                              Asset.is_active.is_(True)))


def _register(session: Session, registry: ProviderRegistry, body: AssetCreate) -> tuple[str, str]:
    try:
        with session.begin_nested():
            asset, merged = register_asset(session, body, registry)
        return ("merged" if merged else "registered"), f"{asset.symbol}:{asset.exchange}"
    except LMFError as exc:
        msg = str(exc)
        return ("exists" if "already registered" in msg else "error"), msg[:200]


def seed_crypto(session: Session, registry: ProviderRegistry) -> dict:
    out = {}
    for pair in cat.CRYPTO_PAIRS:
        if _listing(session, pair, "BINANCE"):
            out[pair] = "exists"
            continue
        out[pair] = _register(session, registry, AssetCreate(symbol=pair, provider="binance_public",
                                                             asset_class=AssetClass.CRYPTO))[0]
    return {"source": cat.CRYPTO_SOURCE, "pairs": out}


def seed_commodities(session: Session) -> dict:
    out = {}
    for code in SPOT:
        had = _listing(session, code, "OTCSPOT") is not None
        from lmf_quant.services.futures import register_spot_commodity

        try:
            register_spot_commodity(session, code, provider="fred")
            out[code] = "exists" if had else "registered"
        except LMFError as exc:
            out[code] = f"error: {str(exc)[:150]}"
    return {"source": "data/commodities.py (FRED daily series)", "commodities": out}


def seed_ucits(session: Session) -> dict:
    out = {}
    read = date.fromisoformat(cat.SP100_AS_OF)
    for f in cat.UCITS:
        src = cat.JUSTETF.format(isin=f["isin"])
        sec = instruments.ensure_security(session, isin=f["isin"], name=f["name"], source=src)
        sec.domicile_country, sec.fund_currency = "IE", f["fund_currency"]
        if instruments.fund_terms_at(session, sec.id, read) is None:
            instruments.set_fund_terms(session, sec, valid_from=read, source=src, fund_group=f["fund_group"],
                                       issuer=f["issuer"], benchmark=f["benchmark"], ucits=True,
                                       distribution_policy=f["distribution_policy"],
                                       distribution_frequency=f["distribution_frequency"],
                                       replication_method=f["replication_method"], expense_ratio=f["expense_ratio"])
        for ticker, venue, ccy in f["listings"]:
            key = f"{ticker}:{venue}"
            if _listing(session, ticker, venue) is not None:
                out[key] = "exists"
                continue
            instruments.create_listing(session, ticker=ticker, venue=venue, currency=ccy,
                                       instrument_type=InstrumentType.ETF, instrument_type_source=src, security=sec,
                                       name=f["name"], metadata={"prices": "DATA NOT AVAILABLE (decision 2026-09-24: "
                                                                          "no licensed UCITS price source)"})
            out[key] = "registered"
    session.flush()
    return {"source": "justETF (read 2026-09-25)", "listings": out, "prices": "DATA NOT AVAILABLE"}


def seed_us(session: Session, registry: ProviderRegistry) -> dict:
    try:
        registry.get("alpaca")
    except LMFError as exc:
        return {"status": "not run", "reason": f"{exc} Set LMF_ALPACA_API_KEY_ID and LMF_ALPACA_API_SECRET_KEY in .env "
                                               "(free Alpaca account) and run the 'us' part again."}
    out = {}
    for ticker, name in cat.US_ETFS.items():
        out[ticker] = _register(session, registry, AssetCreate(symbol=ticker, provider="alpaca", name=name,
                                                               asset_class=AssetClass.ETF))[0]
    for ticker, theme in cat.THEMATIC_ETFS.items():
        out[ticker] = _register(session, registry, AssetCreate(symbol=ticker, provider="alpaca",
                                                               asset_class=AssetClass.ETF))[0]
        a = _alpaca_listing(session, ticker)
        if a is not None and (a.metadata_ or {}).get("theme") != theme:
            a.metadata_ = {**(a.metadata_ or {}), "theme": theme, "theme_source": cat.THEMATIC_SOURCE}
    for ticker in cat.US_STOCKS:
        out[ticker] = _register(session, registry, AssetCreate(symbol=ticker, provider="alpaca",
                                                               asset_class=AssetClass.EQUITY))[0]
    members = {cat.SP100_SET: _membership(session, cat.SP100_SET, cat.SP100, cat.SP100_SOURCE),
               cat.SP500_SET: _membership(session, cat.SP500_SET, cat.SP500, cat.SP500_SOURCE)}
    links = link_us_issuers(session)
    return {"source": {"etfs": cat.US_ETFS_SOURCE, "thematic": cat.THEMATIC_SOURCE, "sp100": cat.SP100_SOURCE,
                       "sp500": cat.SP500_SOURCE}, "listings": out, "memberships": members, "issuer_links": links}


def _alpaca_listing(session: Session, ticker: str) -> Asset | None:
    return session.scalar(select(Asset).join(DataProvider, DataProvider.id == Asset.provider_id)
                          .where(Asset.symbol == ticker, Asset.is_active.is_(True), DataProvider.code == "alpaca"))


def _membership(session: Session, set_code: str, tickers: list[str], source: str) -> dict:
    start = date.fromisoformat(cat.SP100_AS_OF)
    added = 0
    for t in tickers:
        a = _alpaca_listing(session, t)
        if a is None or session.get(UniverseMembership, (set_code, a.id, start)) is not None:
            continue
        session.add(UniverseMembership(set_code=set_code, asset_id=a.id, start_date=start, end_date=None,
                                       source=source))
        added += 1
    session.flush()
    return {"set": set_code, "start_date": cat.SP100_AS_OF, "added": added,
            "note": "current composition only: not back-dated (survivorship bias before this date)"}


def seed_sec(session: Session, sec_provider) -> dict:
    """SEC fundamentals of the S&P 500 issuers (S&P 100 included); links them to the US listings registered.
    The CIK comes from SEC company_tickers.json; the CIK stated by the constituents page is only a cross-check
    (a difference is reported, the SEC's is used)."""
    from lmf_quant.services.fundamentals import ingest_sec_company

    tickers = sec_provider._get_json(cat.SEC_TICKERS_URL)
    cik_of = {v["ticker"]: str(v["cik_str"]) for v in tickers.values()}
    out, done, mismatch = {}, {}, {}
    for t in cat.US_STOCKS:
        cik = cik_of.get(cat.sec_ticker(t))
        if cik is None:
            out[t] = "DATA NOT AVAILABLE: ticker not in SEC company_tickers.json"
            continue
        if cat.SP500_CIK.get(t) and cat.SP500_CIK[t] != cik:
            mismatch[t] = {"sec": cik, "constituents_page": cat.SP500_CIK[t]}
        if cik in done:
            out[t] = f"same issuer as {done[cik]} (CIK {cik})"
            continue
        try:
            with session.begin_nested():
                r = ingest_sec_company(session, sec_provider, cik)
            out[t] = f"CIK {cik}: {r['filings_new']} new filings, {r['facts_written']} facts"
        except (LMFError, SQLAlchemyError) as exc:        # one issuer's failure is reported, the others go on
            out[t] = f"error: {type(exc).__name__}: {str(exc)[:150]}"
        done[cik] = t
        session.commit()
    return {"source": f"{cat.SEC_TICKERS_URL} (ticker -> CIK)", "issuers": out, "cik_mismatches": mismatch,
            "issuer_links": link_us_issuers(session)}


def link_us_issuers(session: Session) -> dict:
    """Security of each US stock listing -> its SEC issuer, through the tickers the SEC states for the filer
    (submissions ``tickers``, kept in each SEC ingestion report); the link records its source."""
    from lmf_quant.database.models import FundamentalIngestion

    cik_by_ticker: dict[str, str] = {}
    for r in session.scalars(select(FundamentalIngestion).where(FundamentalIngestion.provider == "sec")
                             .order_by(FundamentalIngestion.id)):
        rep = r.report or {}
        for tk in rep.get("tickers") or []:
            cik_by_ticker[tk.replace("-", ".")] = str(rep.get("cik"))
    linked, missing = {}, []
    for t in cat.US_STOCKS:
        a = _alpaca_listing(session, t)
        cik = cik_by_ticker.get(t)
        if a is None:
            continue
        reg = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == "SEC",
                                                               CompanyRegistration.code == cik)) if cik else None
        if reg is None:
            missing.append(t)
            continue
        if a.security_id is None:
            sec = Security(name=a.name or t)
            session.add(sec)
            session.flush()
            instruments.link_security(session, a, sec)
        sec = session.get(Security, a.security_id)
        if sec.company_id is None:
            sec.company_id = reg.company_id
            sec.company_link_source = (f"SEC submissions tickers of CIK {reg.code} include {cat.sec_ticker(t)} "
                                       f"(catalog {cat.CATALOG_VERSION})")
            linked[t] = reg.code
    session.flush()
    return {"linked": len(linked), "without_sec_issuer": missing}


# us: first session of continuous history of Alpaca's free feed (iex); see data/providers/alpaca.py
PRICE_START = {"crypto": date(2020, 1, 1), "commodities": date(2000, 1, 3), "us": date(2020, 7, 27)}


def download_prices(session: Session, part: str, today: date | None = None) -> dict:
    """Daily bars of the part's listings from PRICE_START to yesterday (existing coverage is not re-downloaded)."""
    from lmf_quant.core.enums import Frequency
    from lmf_quant.data.service import MarketDataService

    svc = MarketDataService(session, today=today)
    end = svc.today
    if part == "crypto":
        assets = [_listing(session, p, "BINANCE") for p in cat.CRYPTO_PAIRS]
    elif part == "commodities":
        assets = [_listing(session, c, "OTCSPOT") for c in SPOT]
    elif part == "us":
        assets = [_alpaca_listing(session, t) for t in list(cat.US_ETFS) + list(cat.THEMATIC_ETFS) + cat.US_STOCKS]
    else:
        return {"status": "no prices for this part"}
    out = {}
    for a in filter(None, assets):
        try:
            s = svc.ensure_bars(a, Frequency.D1, PRICE_START[part], end)
            out[a.symbol] = {"rows": s.rows_written, "ranges": s.downloaded_ranges}
            session.commit()
        except LMFError as exc:
            session.rollback()
            out[a.symbol] = f"error: {str(exc)[:150]}"
    return out


def main(argv: list[str] | None = None) -> None:
    """``python -m lmf_quant.services.catalog --parts crypto,commodities,ucits,sec,us [--prices]``"""
    import argparse
    import json

    from lmf_quant.data.registry import default_registry
    from lmf_quant.database.session import _session_factory
    from lmf_quant.fundamentals.sec import SECEdgarProvider

    ap = argparse.ArgumentParser(description="Seed the international Market Data catalog")
    ap.add_argument("--parts", default="crypto,commodities,ucits,sec,us")
    ap.add_argument("--prices", action="store_true", help="also download daily bars (crypto, commodities, us)")
    args = ap.parse_args(argv)
    s = _session_factory()()
    reg = default_registry()
    for part in args.parts.split(","):
        if part not in PARTS:
            raise SystemExit(f"unknown part {part!r}; one of {PARTS}")
        rep = {"crypto": lambda: seed_crypto(s, reg), "commodities": lambda: seed_commodities(s),
               "ucits": lambda: seed_ucits(s), "us": lambda: seed_us(s, reg),
               "sec": lambda: seed_sec(s, SECEdgarProvider())}[part]()
        s.commit()
        if args.prices:
            rep["prices"] = download_prices(s, part)
        print(json.dumps({part: rep}, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
