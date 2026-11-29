"""KNOWLEDGE layer of corporate-action events (B3.6.4a): when could the market know each ledger event?

Inputs and outputs
------------------
* the CVM IPE filing index (``data.ipe``, provider ``providers.cvm_ipe``), stored append-only in
  ``regulatory_filing_index`` (``ingest_index``) and classified per rule version in ``regulatory_filing_classes``;
* the CURRENT ledger (``corporate_actions``, untouched);
* output: ``corporate_action_knowledge`` (``models.CorporateActionKnowledge``) - one current, append-only versioned
  row per ledger event identity (asset, provider, event_key), written by ``ingest_knowledge``. Nothing here changes
  the ledger, the bars, the snapshots or the engine: no number of any run changes (the engine reads this table only
  from B3.6.5 / ``rules_v7``; ``knowledge_frame`` / ``visible`` are the interface).

Rule ``knowledge_v2`` revision 2
--------------------------------------------------------------------------------------------------
``knowledge_v1`` (2026-10-20) had two look-ahead defects found by the independent audit of 2026-10-21 (H1: a
"re-filing" was absorbed into an earlier cluster without evidence that it re-filed anything of it; H2: chaining
decisions <= 3 days apart let late minutes of one event pull the next event's announcement earlier). Its rows stay
in ``corporate_action_knowledge`` as closed versions. The first pass of the fixes (``knowledge_v2`` revision 1,
2026-10-21: clusters were not per topic - an ESPECI "unknown" event let a split FR absorb the cash FR three days
later - and it used ``ipe_class_v2``) is closed too, as is revision 2 (2026-10-22, closed the same day);
revision 3 rows (``detail.rule_revision = 3``) replace them append-only. The label stays ``knowledge_v2`` because
``rules_v7`` pins it.

Brazil (listing on BVMF; ledger events of Yahoo ``.SA`` embedded bars and COTAHIST ESPECI markers):
1. ISSUER of the listing on the ex-date: the FCA ``valor_mobiliario`` rows that declare the listing's ticker with a
   trading period covering the ex-date (``FcaTickerIndex``, from the FCA files already stored) - the POINT-IN-TIME
   link; one CNPJ, else ambiguous (nothing matched). The security's issuer (``securities.company_id``) is a STATIC
   link: used only when no FCA row covers the date (flag ``issuer_link_not_pit``) and a conflict with the FCA issuer
   matches nothing. An ex-date BEFORE the earliest declared trading start of a ticker that only one issuer ever
   declares is accepted as ``fca_ticker_unbounded`` (flag ``issuer_unbounded``: the FCA keeps only each document's
   latest version, so older segments are missing - VALE3 before 2017-12). Issuer filings = IPE rows whose
   ``Codigo_CVM`` is one of the issuer's CVM registrations, or whose CNPJ is the issuer's (never the shared
   ``00.000.000/0000-00``). Matching is ISSUER-level: every class (ON, PN, units) sees the same filings.
2. TOPIC of the event: cash dividend -> ``cash``; split / bonus / ESPECI ``bonus_or_split`` -> ``split`` or ``bonus``
   (Yahoo and the marker cannot tell them apart); reverse split -> ``reverse_split``; rights -> ``subscription``; an
   ESPECI ``unknown`` marker -> any topic (flag ``topic_unknown``).
3. CANDIDATES: issuer filings classified (``ipe_class_v3``, ``data.ipe``) with a compatible topic, delivered in
   [ex - ``WINDOW_DAYS[topic]``, ex - 1 day]; the board minutes of a day the board calls the meeting on the same
   topic are proposals (``demote_board_calls``). ANCHORS = candidates of stage ``decision`` or ``report`` except
   (a) a re-filing whose earlier version IS in the index (``has_original``: same CVM code, category, type, species and
   ``Data_Referencia`` with a lower version - its original carries the earliest date) and (b) minutes / summaries /
   ratifications whose meeting date (``Data_Referencia``) precedes the listing's previous ex-date of a compatible
   topic (``prior_ex``: about an earlier event). A re-filing WITHOUT its original in the index (before 2021 the index
   keeps essentially only the latest version, ``data.ipe`` notes) is a filing of its own: its delivery is the earliest
   evidence available. Proposals and date notices are never anchors; second-order notices never match.
4. ANNOUNCEMENTS (per topic: a filing joins a cluster only when they share a topic of the event):
   PRIMARY filings (Fato Relevante, Comunicado ao Mercado, Aviso aos Acionistas) define clusters: a
   primary decision within ``CLUSTER_GAP_DAYS`` AFTER a cluster's FIRST primary joins it (no chaining). Secondary
   decisions (minutes, decision summaries, the regulator's ratification) join a cluster only when delivered within
   ``CLUSTER_GAP_DAYS`` after its start and their meeting date is not earlier than its start - 3 days; otherwise they
   form clusters of their own. A report joins the latest cluster started at most ``REPORT_ATTACH_DAYS`` before it.
   A cluster's date = its first primary filing (a secondary never moves a primary announcement EARLIER), else its
   first secondary decision, else its first report. The event's announcement is the LATEST cluster before the
   ex-date; more than one = ``ambiguous`` (flag ``ipe_ambiguous``, all listed in ``matches``); a chosen cluster
   without a primary filing is flagged ``ipe_minutes_only_anchor``. A PRIMARY proposal of the topic filed AFTER
   the chosen date means the event's own decision came later and was not found (BBDC4 2015-02-10: the decision
   FR spells "divendos"): the older announcement is NOT used - ``ex_bar_open`` with flag
   ``later_primary_proposal`` (the discarded date in ``detail.discarded_announcement``). The
   latest is the CONSERVATIVE choice: when the event's own announcement is among the anchors, the chosen date is
   never earlier than it.
5. BASIS: knowledge date on or after 2022-10-07 (first ``Relatorio Proventos``; gate 12.12 PASS / PARTIAL) ->
   ``cvm_ipe_decision_filing``; before -> ``cvm_ipe_text_match`` + flag ``ipe_text_only`` (subject text only;
   architect decision: OPT-IN for a run, not the default). ``match_confidence``: ``window`` when the chosen cluster
   carries a typed signal (a ``Relatorio Proventos`` or a typed ``Tipo``), ``text`` otherwise; ``protocol`` (the RP
   form names the protocol of its originating filing) is reserved - it needs the PDF, which the platform does not read.
6. TIME: ``knowledge_at`` = end of ``knowledge_date`` in the VENUE'S LOCAL time (24:00 America/Sao_Paulo for BVMF: a
   filing date has no time); ``usable_from`` = the next session after it (its open = ``usable_at``), capped at the ex
   session; ``announcement_bound`` = the earliest candidate of ANY stage (the proposal included) - a lower bound only.
   No match -> ``ex_bar_open`` (open of the ex-date session) + flag ``ipe_unmatched`` (``ipe_proposal_only``,
   ``ipe_not_covered`` before 2003, ``issuer_unresolved``). An ex-date before the first day of the listing's
   calendar -> flag ``ex_before_calendar_start`` (no session is named; never the calendar's first session). The B3
   ``approvedOn`` bases (``b3_approved_on``, ``max_of_ipe_and_b3`` - the later of the two, gate 12.5) are reserved: the
   B3 source is BLOCKED (``licensing.b3_company_events``).
Elsewhere: the provider's own announcement date when the ledger has one before the ex-date (Sina 公告日期) ->
``provider_announcement`` (end of that local day, next session of the listing's calendar); otherwise ``ex_bar_open``
(Alpaca publishes no declaration date in its payload - verified on the stored payload keys 2026-10-20 - and Yahoo
none at all). ``first_seen_at`` (ingestion time) is NEVER an announcement.

Reproducibility: ``knowledge_frame(..., as_of=T)`` / ``visible(..., as_of=T)`` give the knowledge versions the
database held at ingestion instant ``T``; B3.6.5 records the frame in the run's snapshot.

Never ``knowledge_at`` after the ex-date open: the ex bar itself reveals the event.
"""

from __future__ import annotations

import hashlib
import json
import logging
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from lmf_quant.data import ipe

log = logging.getLogger(__name__)

RULE_VERSION = "knowledge_v2"   # the label rules_v7 (B3.6.5) accepts; v1 (2026-10-20) rows stay as closed versions
# revision of knowledge_v2 (recorded in every row's detail): 1 = first audit pass 2026-10-21 (rows closed, never
# consumed by a run), 2 = per-topic clusters + ipe_class_v3 (2026-10-22, closed the same day), 3 = a PRIMARY
# proposal filed after the chosen announcement makes the decision undatable -> ex_bar_open (precision check:
# BBDC4 2015-02-10, decision FR misspelt "divendos") - the label is pinned by
# backtest.execution_rules.KNOWLEDGE_RULE_V7, so the fixes are revisions, not new labels
RULE_REVISION = 3
SOURCE = "cvm_ipe"
WINDOW_DAYS = {"cash": 60, "bonus": 180, "split": 180, "reverse_split": 180, "subscription": 120}
CLUSTER_GAP_DAYS = 3                   # primary filings within 3 days of a cluster's FIRST primary are one announcement
REPORT_ATTACH_DAYS = 20
PRIMARY_CATEGORIES = ("fato relevante", "comunicado ao mercado", "aviso aos acionistas")
REPORT_CATEGORY = "relatorio proventos"
SAME_DAY_CALL_SPECIES = ("edital de convocacao", "proposta da administracao", "proposta para a assembleia")
IPE_COVERAGE_START = date(2003, 1, 1)
BR_VENUES = frozenset({"BVMF"})
TOPIC_OF = {"cash_dividend": ("cash",), "split": ("split", "bonus"), "bonus_issue": ("bonus", "split"),
            "stock_dividend": ("bonus", "split"), "reverse_split": ("reverse_split",),
            "rights_issue": ("subscription",)}
END_OF_DAY = timedelta(hours=24)
BATCH = 5000


# --- index ingestion --------------------------------------------------------------------------------------------

def row_hash(f: ipe.IPEFiling) -> str:
    return hashlib.sha256(json.dumps(f.row_hash_fields(), separators=(",", ":"), default=str).encode()).hexdigest()


def _filing_values(f: ipe.IPEFiling, h: str, year: int | None, ingestion_id: int) -> dict:
    return {"source": SOURCE, "cvm_code": f.cvm_code, "num_protocolo": f.num_protocolo, "cnpj_digits": f.cnpj_digits,
            "company_name": f.company_name, "reference_date": f.reference_date,
            "reference_date_raw": (f.reference_date_raw or None) and f.reference_date_raw[:20],
            "category": f.category, "type": f.type, "species": f.species, "subject": f.subject,
            "delivered_on": f.delivered_on, "presentation_type": f.presentation_type,
            "protocol_delivery": (f.protocol_delivery or None) and f.protocol_delivery[:60], "version": f.version,
            "link": f.link, "row_hash": h, "file_year": year, "ingestion_id": ingestion_id}


def _class_values(filing_id: int, c: ipe.Classification) -> dict:
    t = c.primary_topic
    return {"filing_id": filing_id, "rule_version": c.rule_version, "topic": t,
            "stage": c.topics.get(t) if t in c.topics else ("excluded" if t else None),
            "topics": dict(sorted(c.topics.items())), "excluded": dict(sorted(c.excluded.items()))}


def ingest_index(session, raw, *, headers: dict | None = None, origin: str = "download",
                 data_dir: str | None = None) -> dict:
    """Store one yearly IPE zip (``RawFile``) append-only (module notes; ``models.RegulatoryFiling``).

    The file is kept by its SHA-256 and recorded in ``fundamental_ingestions`` (provider ``cvm_ipe``); a content
    already ingested is not ingested again (``status = already_ingested``, nothing written). Per row: NEW (key never
    seen) -> inserted; UNCHANGED (same key and content) -> nothing; CHANGED (same key, other content) -> inserted as
    another row and reported (``changed``, with the fields that differ). Rows of the same file year that the file no
    longer carries are reported (``absent_from_file``) and NEVER deleted. New rows are classified
    (``ipe.CLASSIFIER_VERSION``)."""
    from sqlalchemy import insert, select

    from lmf_quant.data.providers.cvm_ipe import require_license
    from lmf_quant.database.models import FundamentalIngestion, RegulatoryFiling, RegulatoryFilingClass
    from lmf_quant.services.fundamentals import _ingestion, _store

    require_license()
    sha, rel = _store(raw, SOURCE, data_dir)
    prior = session.scalar(select(FundamentalIngestion).where(
        FundamentalIngestion.provider == SOURCE, FundamentalIngestion.sha256 == sha).order_by(FundamentalIngestion.id))
    if prior is not None:
        return {"status": "already_ingested", "ingestion_id": prior.id, "sha256": sha, "year": prior.year,
                "filename": raw.filename}
    parsed = ipe.parse_zip(raw.content, raw.filename)
    year = parsed.year
    report: dict[str, Any] = {"origin": origin, "parse": parsed.report, "headers": headers or {},
                              "classifier": ipe.CLASSIFIER_VERSION}
    ing = _ingestion(session, SOURCE, "ipe_cia_aberta", year, raw, sha, rel, dict(report))
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    q = select(RegulatoryFiling.id, RegulatoryFiling.cvm_code, RegulatoryFiling.num_protocolo,
               RegulatoryFiling.row_hash, RegulatoryFiling.delivered_on, RegulatoryFiling.first_seen_at).where(
        RegulatoryFiling.source == SOURCE, RegulatoryFiling.file_year == year)
    for rid, code, num, h, d, seen in session.execute(q):
        cur = existing.setdefault((code, num), {"hashes": set(), "latest": None})
        cur["hashes"].add(h)
        if cur["latest"] is None or seen >= cur["latest"][1]:
            cur["latest"] = (rid, seen, d)
    seen_keys: set[tuple[str, int]] = set()
    new_rows, changed, dup_in_file = [], [], 0
    hashes_in_file: set[tuple[str, int, str]] = set()
    for f in parsed.filings:
        key = (f.cvm_code, f.num_protocolo)
        h = row_hash(f)
        if (key[0], key[1], h) in hashes_in_file:
            dup_in_file += 1
            continue
        hashes_in_file.add((key[0], key[1], h))
        seen_keys.add(key)
        known = existing.get(key)
        if known and h in known["hashes"]:
            continue
        if known:
            changed.append({"cvm_code": f.cvm_code, "num_protocolo": f.num_protocolo,
                            "delivered_on": f.delivered_on.isoformat(),
                            "delivered_on_before": known["latest"][2].isoformat()})
        new_rows.append((f, h))
    absent = [k for k in existing if k not in seen_keys]
    inserted = 0
    classified = 0
    for i in range(0, len(new_rows), BATCH):
        chunk = new_rows[i:i + BATCH]
        ids = session.execute(insert(RegulatoryFiling).returning(RegulatoryFiling.id, sort_by_parameter_order=True),
                              [_filing_values(f, h, year, ing.id) for f, h in chunk]).scalars().all()
        inserted += len(ids)
        cls = []
        for fid, (f, _) in zip(ids, chunk, strict=True):
            c = ipe.classify(f)
            if c.topics or c.excluded:
                cls.append(_class_values(fid, c))
        if cls:
            session.execute(insert(RegulatoryFilingClass), cls)
            classified += len(cls)
    report.update({"rows_in_file": len(parsed.filings), "duplicate_rows_in_file": dup_in_file, "inserted": inserted,
                   "unchanged": len(parsed.filings) - dup_in_file - len(new_rows), "changed": len(changed),
                   "changed_sample": changed[:20],
                   "delivered_on_changed": sum(1 for c in changed if c["delivered_on"] != c["delivered_on_before"]),
                   "absent_from_file": len(absent),
                   "absent_sample": [{"cvm_code": c, "num_protocolo": n} for c, n in sorted(absent)[:20]],
                   "classified": classified})
    ing.report = report
    session.flush()
    return {"status": "ingested", "origin": origin, "ingestion_id": ing.id, "sha256": sha, "year": year,
            "filename": raw.filename,
            **{k: report[k] for k in ("rows_in_file", "inserted", "unchanged", "changed", "delivered_on_changed",
                                      "absent_from_file", "classified", "duplicate_rows_in_file")}}


def classify_missing(session, rule_version: str = ipe.CLASSIFIER_VERSION) -> int:
    """Classify the stored filings that have no row for ``rule_version`` yet (a new rule version adds rows; the
    rows of earlier versions stay). Returns the number of class rows written."""
    from sqlalchemy import insert, select

    from lmf_quant.database.models import RegulatoryFiling, RegulatoryFilingClass

    if rule_version != ipe.CLASSIFIER_VERSION:
        raise ValueError(f"only the current classifier {ipe.CLASSIFIER_VERSION} can be applied (asked {rule_version})")
    done = select(RegulatoryFilingClass.filing_id).where(RegulatoryFilingClass.rule_version == rule_version)
    cols = [getattr(RegulatoryFiling, c) for c in ("id", "cvm_code", "num_protocolo", "cnpj_digits", "company_name",
                                                   "reference_date", "reference_date_raw", "category", "type",
                                                   "species", "subject", "delivered_on", "presentation_type",
                                                   "protocol_delivery", "version", "link")]
    # plain rows (not ORM objects): the whole index (~750k rows) is read once when a rule version is introduced
    rows = session.execute(select(*cols).where(RegulatoryFiling.id.not_in(done)).order_by(RegulatoryFiling.id))
    out = []
    for r in rows:
        c = ipe.classify(_as_filing(r))
        if c.topics or c.excluded:
            out.append(_class_values(r.id, c))
    for i in range(0, len(out), BATCH):
        session.execute(insert(RegulatoryFilingClass), out[i:i + BATCH])
    session.flush()
    return len(out)


def _as_filing(r) -> ipe.IPEFiling:
    return ipe.IPEFiling(cvm_code=r.cvm_code, num_protocolo=r.num_protocolo, cnpj_digits=r.cnpj_digits,
                         company_name=r.company_name, reference_date=r.reference_date,
                         reference_date_raw=r.reference_date_raw, category=r.category, type=r.type,
                         species=r.species, subject=r.subject, delivered_on=r.delivered_on,
                         presentation_type=r.presentation_type, protocol_delivery=r.protocol_delivery,
                         version=r.version, link=r.link)


# --- issuer link ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Issuer:
    tax_id: str
    cvm_codes: frozenset
    basis: str               # security_company_link | fca_ticker | fca_ticker_unbounded
    evidence: str
    company_id: int | None = None
    # the link holds ON the event date (FCA trading period covering it); False = a static link (the security's issuer
    # today, or a single issuer outside its declared period): flag ``issuer_link_not_pit`` / ``issuer_unbounded``
    pit: bool = True


class FcaTickerIndex:
    """B3 ticker -> [(CNPJ, trading start, trading end, FCA document)] from the FCA files already stored
    (``fundamental_ingestions`` dataset ``fca``; read from disk, no network). The FCA publishes only each document's
    latest version; a ticker declared by several issuers over time is kept per trading period (point in time by the
    event date, never merged)."""

    def __init__(self, rows: dict[str, list[tuple[str, date | None, date | None, str]]] | None = None,
                 files: list[str] | None = None):
        self.rows = rows or {}
        self.files = files or []

    @classmethod
    def from_stored(cls, session, data_dir: str | None = None) -> FcaTickerIndex:
        from pathlib import Path

        from sqlalchemy import select

        from lmf_quant.config import get_settings
        from lmf_quant.database.models import FundamentalIngestion
        from lmf_quant.fundamentals.base import RawFile
        from lmf_quant.fundamentals.cvm import CVMOpenDataProvider

        base = Path(data_dir or get_settings().data_dir)
        rows: dict[str, set] = {}
        files = []
        prov = CVMOpenDataProvider()
        for ing in session.scalars(select(FundamentalIngestion).where(
                FundamentalIngestion.provider == "cvm", FundamentalIngestion.dataset == "fca")
                .order_by(FundamentalIngestion.year, FundamentalIngestion.id)):
            p = base / (ing.stored_as or "")
            if not ing.stored_as or not p.exists():
                log.warning("FCA file of ingestion %s not on disk (%s): skipped", ing.id, p)
                continue
            parsed = prov.parse_fca(RawFile(ing.filename, p.read_bytes(), ing.source_url, ing.retrieved_at))
            files.append(f"{ing.filename} sha256 {ing.sha256[:12]}")
            for s in parsed.securities:
                if s.ticker and (s.administrator or "B3") == "B3":
                    rows.setdefault(s.ticker, set()).add((s.tax_id, s.trading_start, s.trading_end, s.document_id))
        return cls({k: sorted(v, key=lambda r: (r[1] or date.min, r[0])) for k, v in rows.items()}, files)

    def issuers(self, ticker: str, on: date) -> set[str]:
        out = set()
        for tax_id, start, end, _ in self.rows.get(ticker, []):
            if (start is None or start <= on) and (end is None or on <= end):
                out.add(tax_id)
        return out

    def first_declared(self, ticker: str) -> tuple[set[str], date | None]:
        """Every issuer that ever declares ``ticker`` in the stored files and the earliest declared trading start."""
        rows = self.rows.get(ticker, [])
        starts = [r[1] for r in rows if r[1] is not None]
        return {r[0] for r in rows}, (min(starts) if starts else None)


def _tickers_on(session, asset, on: date) -> list[str]:
    from sqlalchemy import select

    from lmf_quant.database.models import AssetIdentifier

    out = []
    for r in session.scalars(select(AssetIdentifier).where(AssetIdentifier.asset_id == asset.id,
                                                           AssetIdentifier.id_type == "TICKER")):
        if (r.valid_from is None or r.valid_from <= on) and (r.valid_to is None or on <= r.valid_to):
            out.append(r.value.split(":")[0].split(".")[0].upper())
    return sorted(set(out)) or [asset.symbol.upper()]


def _company_codes(session, company_id: int) -> tuple[str, frozenset]:
    from sqlalchemy import select

    from lmf_quant.database.models import Company, CompanyRegistration

    c = session.get(Company, company_id)
    codes = frozenset(session.scalars(select(CompanyRegistration.code).where(
        CompanyRegistration.company_id == company_id, CompanyRegistration.regulator == "CVM")))
    return c.tax_id, codes


def issuer_of(session, asset, on: date, fca: FcaTickerIndex | None) -> tuple[Issuer | None, str | None]:
    """The issuer of ``asset`` on ``on`` (module notes, step 1) or (None, reason).

    knowledge_v2 (audit M2): the FCA trading periods are the POINT-IN-TIME link and win when they cover ``on``; the
    security's issuer (``securities.company_id``) is a STATIC link (who the issuer is today) and is used only when no
    FCA row covers the date, with ``pit=False`` (flag ``issuer_link_not_pit``). An FCA issuer different from the
    security's issuer is a conflict: nothing is matched."""
    from sqlalchemy import select

    from lmf_quant.database.models import Company, CompanyRegistration, Security

    sec = session.get(Security, asset.security_id) if asset.security_id else None
    static = None
    if sec is not None and sec.company_id is not None:
        tax_id, codes = _company_codes(session, sec.company_id)
        static = Issuer(tax_id, codes, "security_company_link", (sec.company_link_source or "")[:200],
                        sec.company_id, pit=False)
    if fca is None:
        if static is not None:
            return static, None
        return None, "listing has no issuer link and no FCA ticker index was given"
    tickers = _tickers_on(session, asset, on)
    found = set()
    for t in tickers:
        found |= fca.issuers(t, on)
    if len(found) == 1 and static is not None:
        if next(iter(found)) != static.tax_id:
            return None, (f"conflict: FCA rows declare {tickers} for {sorted(found)} on {on}, the security is linked "
                          f"to {static.tax_id}")
        return Issuer(static.tax_id, static.cvm_codes, "security_company_link", static.evidence, static.company_id,
                      pit=True), None
    if not found and static is not None:
        return static, None
    basis = "fca_ticker"
    if not found:
        # The FCA publishes only each document's LATEST version: a ticker's earlier trading periods (another listing
        # segment before a migration, e.g. VALE3 before 2017-12) are often not declared. When the event PRECEDES the
        # earliest declared start and exactly ONE issuer ever declares the ticker, that issuer is accepted as the
        # listing's issuer, recorded as ``fca_ticker_unbounded`` (flag ``issuer_unbounded``) - the precedent of the
        # UNBOUNDED single candidate of ``ingest_fca``; anything else stays unresolved.
        ever, first = set(), None
        for t in tickers:
            e, f = fca.first_declared(t)
            ever |= e
            first = f if first is None or (f is not None and f < first) else first
        if len(ever) == 1 and first is not None and on < first:
            found, basis = ever, "fca_ticker_unbounded"
        else:
            return None, f"no FCA valor_mobiliario row declares {tickers} with a trading period covering {on}"
    if len(found) > 1:
        return None, f"ambiguous: FCA rows of {sorted(found)} declare {tickers} on {on}"
    tax_id = found.pop()
    comp = session.scalar(select(Company).where(Company.tax_id_type == "CNPJ", Company.tax_id == tax_id))
    codes = frozenset(session.scalars(select(CompanyRegistration.code).where(
        CompanyRegistration.company_id == comp.id, CompanyRegistration.regulator == "CVM"))) if comp else frozenset()
    return Issuer(tax_id, codes, basis, f"FCA valor_mobiliario ticker {tickers} on {on}",
                  comp.id if comp else None, pit=basis == "fca_ticker"), None


# --- candidate filings ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """A classified filing of the issuer (latest reading of its key). Positional fields are those of knowledge_v1;
    knowledge_v2 adds ``reference_date`` (the meeting date of minutes), ``has_original`` (an earlier version of this
    re-filing is in the index - evidence, not presumption) and ``demoted`` (topics turned into proposals by a
    cross-filing rule)."""

    id: int
    num_protocolo: int
    cvm_code: str
    delivered_on: date
    category: str
    subject: str | None
    topics: dict
    excluded: dict
    refiling: bool
    typed: frozenset = frozenset()       # topics whose signal is typed (RP category, Tipo), not subject text
    delivered_on_conflict: bool = False
    reference_date: date | None = None
    has_original: bool = False
    demoted: tuple = ()
    type: str | None = None
    species: str | None = None

    @property
    def kind(self) -> str:
        """``primary`` (a notice to the market: FR, Comunicado, Aviso), ``report`` (Relatorio Proventos) or
        ``secondary`` (minutes, decision summaries, the regulator's ratification)."""
        c = ipe.norm(self.category)
        if c == REPORT_CATEGORY:
            return "report"
        return "primary" if c in PRIMARY_CATEGORIES else "secondary"

    @property
    def meeting_date(self) -> date:
        """The date the document is about: ``Data_Referencia`` when it is a plausible past date (minutes: the
        meeting), else the delivery date."""
        r = self.reference_date
        if r is not None and r <= self.delivered_on and (self.delivered_on - r).days <= 366:
            return r
        return self.delivered_on


def _original_key(f) -> tuple:
    return (f.cvm_code, ipe.norm(f.category), ipe.norm(f.type), ipe.norm(f.species), f.reference_date)


def demote_board_calls(cands: list[Candidate]) -> list[Candidate]:
    """Cross-filing rule of ``ipe_class_v2`` (audit H1): the board minutes delivered on the day the company calls a
    shareholders' meeting (an ``Assembleia`` call / management proposal of the same day) on an overlapping topic are
    the board PROPOSING to the meeting - their decision topics become ``proposal`` (``demoted`` lists them). Pure."""
    calls: dict[date, set[str]] = {}
    for c in cands:
        if ipe.norm(c.category) == "assembleia" and ipe.norm(c.species) in SAME_DAY_CALL_SPECIES:
            calls.setdefault(c.delivered_on, set()).update(t for t, s in c.topics.items() if s == "proposal")
    out = []
    for c in cands:
        hit = calls.get(c.delivered_on, set())
        if ipe.norm(c.category) == "reuniao da administracao" and hit:
            dem = tuple(sorted(t for t, s in c.topics.items() if s == "decision" and t in hit))
            if dem:
                topics = {t: ("proposal" if t in dem else s) for t, s in c.topics.items()}
                c = replace(c, topics=topics, demoted=dem)
        out.append(c)
    return out


def _has_original(f, pool) -> bool:
    """A re-filing ``f`` whose earlier version is in ``pool`` (rows of the same ``_original_key``)."""
    return any(r.id != f.id and ((f.version is not None and r.version is not None and r.version < f.version)
                                 or (f.version is None and (r.presentation_type or "AP") == "AP"
                                     and r.delivered_on <= f.delivered_on))
               for r in pool)


@dataclass(frozen=True)
class _Row:
    id: int
    cvm_code: str
    category: str
    type: str | None
    species: str | None
    reference_date: date | None
    version: int | None
    presentation_type: str | None
    delivered_on: date


def build_candidates(filings: list[tuple[int, ipe.IPEFiling]],
                     rule_version: str = ipe.CLASSIFIER_VERSION) -> list[Candidate]:
    """Pure twin of ``issuer_candidates`` for filings held in memory (tests, audits): classify, ``has_original``
    against the same list, board-call rule."""
    rows = [_Row(i, f.cvm_code, f.category, f.type, f.species, f.reference_date, f.version, f.presentation_type,
                 f.delivered_on) for i, f in filings]
    pool: dict[tuple, list] = {}
    for r in rows:
        pool.setdefault(_original_key(r), []).append(r)
    out = []
    for (i, f), r in zip(filings, rows, strict=True):
        c = ipe.classify(f, rule_version)
        if not (c.topics or c.excluded):
            continue
        typed = frozenset({"cash"} if ipe.norm(f.category) == REPORT_CATEGORY else
                          {t for t in c.topics if t == "subscription" and "subscri" in ipe.norm(f.type)})
        refiling = ipe.is_refiling(f)
        out.append(Candidate(i, f.num_protocolo, f.cvm_code, f.delivered_on, f.category, f.subject, dict(c.topics),
                             dict(c.excluded), refiling, typed, reference_date=f.reference_date,
                             has_original=refiling and _has_original(r, pool.get(_original_key(r), [])),
                             type=f.type, species=f.species))
    out.sort(key=lambda c: (c.delivered_on, c.num_protocolo))
    return demote_board_calls(out)


def issuer_candidates(session, issuer: Issuer, rule_version: str = ipe.CLASSIFIER_VERSION) -> list[Candidate]:
    """The classified filings of an issuer, ordered by (delivered_on, num_protocolo); a key read differently by two
    files keeps its latest reading, with the LATER delivery date when the files disagree (conservative, flagged).
    ``has_original``: a re-filing whose lower version (same CVM code, category, type, species, ``Data_Referencia``) is
    in the index (any classification); the board-call rule (``demote_board_calls``) is applied."""
    from sqlalchemy import and_, or_, select

    from lmf_quant.database.models import RegulatoryFiling, RegulatoryFilingClass

    cond = [RegulatoryFiling.cvm_code.in_(sorted(issuer.cvm_codes))] if issuer.cvm_codes else []
    if issuer.tax_id and issuer.tax_id != ipe.SHARED_CNPJ:
        cond.append(RegulatoryFiling.cnpj_digits == issuer.tax_id)
    if not cond:
        return []
    every: dict[tuple, list] = {}
    for r in session.execute(select(RegulatoryFiling.id, RegulatoryFiling.cvm_code, RegulatoryFiling.category,
                                    RegulatoryFiling.type, RegulatoryFiling.species, RegulatoryFiling.reference_date,
                                    RegulatoryFiling.version, RegulatoryFiling.presentation_type,
                                    RegulatoryFiling.delivered_on)
                             .where(RegulatoryFiling.source == SOURCE, or_(*cond))):
        every.setdefault(_original_key(r), []).append(r)
    rows = session.execute(select(RegulatoryFiling, RegulatoryFilingClass).join(
        RegulatoryFilingClass, and_(RegulatoryFilingClass.filing_id == RegulatoryFiling.id,
                                    RegulatoryFilingClass.rule_version == rule_version))
        .where(RegulatoryFiling.source == SOURCE, or_(*cond))).all()
    by_key: dict[tuple[str, int], list] = {}
    for f, c in rows:
        by_key.setdefault((f.cvm_code, f.num_protocolo), []).append((f, c))
    out = []
    for versions in by_key.values():
        versions.sort(key=lambda fc: (fc[0].first_seen_at, fc[0].id))
        f, c = versions[-1]
        days = {v[0].delivered_on for v in versions}
        typed = frozenset({"cash"} if ipe.norm(f.category) == REPORT_CATEGORY else
                          {t for t in c.topics if t == "subscription" and "subscri" in ipe.norm(f.type)})
        refiling = ipe.is_refiling(_as_filing(f))
        has_original = refiling and _has_original(f, every.get(_original_key(f), []))
        out.append(Candidate(f.id, f.num_protocolo, f.cvm_code, max(days), f.category, f.subject, dict(c.topics),
                             dict(c.excluded), refiling, typed, len(days) > 1, reference_date=f.reference_date,
                             has_original=has_original, type=f.type, species=f.species))
    out.sort(key=lambda c: (c.delivered_on, c.num_protocolo))
    return demote_board_calls(out)


# --- matching (pure) --------------------------------------------------------------------------------------------

@dataclass
class Match:
    knowledge_date: date | None = None
    decision: Candidate | None = None
    confidence: str | None = None
    ambiguous: bool = False
    clusters: int = 0
    announcement_bound: date | None = None
    proposal_only: bool = False
    matches: list = field(default_factory=list)
    excluded: int = 0
    minutes_only: bool = False          # the chosen announcement has no primary filing (minutes / ratification only)
    later_proposal: bool = False        # a PRIMARY proposal of the topic was filed after the chosen announcement
    ignored: dict = field(default_factory=dict)   # why candidates were not anchors (counts)


def event_topics(action_type: str, subtype: str | None) -> tuple[tuple[str, ...], bool]:
    """(topics, topic_unknown) of a ledger event (module notes, step 2)."""
    if action_type == "other":
        if subtype == "bonus_or_split":
            return ("split", "bonus"), False
        return ipe.TOPICS, True
    return TOPIC_OF.get(action_type, ()), False


def match_event(ex_date: date, topics: tuple[str, ...], candidates: list[Candidate], *,
                use_reports: bool = True, prior_ex: date | None = None) -> Match:
    """Steps 3-5 of the module notes (``knowledge_v2``) for one event. ``candidates`` ordered by (delivered_on,
    num_protocolo). ``prior_ex``: the listing's previous ex-date of a compatible topic (minutes of a meeting held before
    it are about an earlier event and never anchor). ``use_reports=False`` ignores ``Relatorio Proventos`` (the
    text-only rule, for the recall measure)."""
    m = Match()
    if not topics:
        return m
    window = max(WINDOW_DAYS[t] for t in topics)
    lo, hi = ex_date - timedelta(days=window), ex_date - timedelta(days=1)
    keys = [c.delivered_on for c in candidates]
    sel = candidates[bisect_left(keys, lo):bisect_right(keys, hi)]
    anchors, others = [], []

    def ignore(c, stage, why):
        m.ignored[why] = m.ignored.get(why, 0) + 1
        others.append((c, stage, why))

    for c in sel:
        stages = [c.topics[t] for t in topics if t in c.topics]
        if not stages:
            if any(t in c.excluded for t in topics):
                m.excluded += 1
            continue
        if "decision" in stages:
            stage = "decision"
        elif "report" in stages and use_reports:
            stage = "report"
        elif "report" in stages:
            continue
        else:
            others.append((c, "date_notice" if "date_notice" in stages else "proposal", None))
            continue
        if c.refiling and c.has_original:
            ignore(c, stage, "refiling_with_original")       # its original carries the earliest date
        elif c.kind == "secondary" and prior_ex is not None and c.meeting_date < prior_ex:
            ignore(c, stage, "minutes_before_prior_ex")      # a meeting held before the previous event's ex-date
        else:
            anchors.append((c, stage))
    # announcements: primary decisions cluster from the cluster's FIRST primary (no chaining); secondary decisions and
    # reports join a cluster only AFTER its start; a secondary never moves a primary cluster earlier
    clusters: list[dict] = []

    def tset(c) -> set:
        return {t for t in topics if c.topics.get(t) in ("decision", "report")}

    for c, stage in anchors:
        if stage == "decision" and c.kind == "primary":
            # one announcement = primary filings of a SHARED topic within CLUSTER_GAP_DAYS of its FIRST primary (an
            # ESPECI "unknown" event matches every topic: a split FR never absorbs the cash FR three days later)
            cl = next((x for x in reversed(clusters) if x["primary"] and x["topics"] & tset(c)
                       and 0 <= (c.delivered_on - x["primary"]).days <= CLUSTER_GAP_DAYS), None)
            if cl is None:
                clusters.append({"primary": c.delivered_on, "secondary": None, "items": [(c, stage)],
                                 "topics": tset(c)})
            else:
                cl["items"].append((c, stage))
    for c, stage in anchors:
        if stage == "decision" and c.kind == "primary":
            continue
        if stage == "report":
            cl = next((x for x in reversed(clusters) if x["topics"] & tset(c)
                       and 0 <= (c.delivered_on - _start(x)).days <= REPORT_ATTACH_DAYS), None)
        else:
            # minutes belong to the announcement of THEIR meeting: meeting date within CLUSTER_GAP_DAYS of the cluster's
            # start, however late they are delivered (BBAS3: the 02-07 board's minutes delivered 02-20 belong to the
            # FR of 02-08, never to the FR of 02-23); they never move the cluster's date
            cl = next((x for x in reversed(clusters) if x["topics"] & tset(c)
                       and abs((c.meeting_date - _start(x)).days) <= CLUSTER_GAP_DAYS), None)
        if cl is None:
            clusters.append({"primary": None, "secondary": c.delivered_on if stage == "decision" else None,
                             "items": [(c, stage)], "topics": tset(c)})
        else:
            cl["items"].append((c, stage))
            if cl["primary"] is None and stage == "decision" and (cl["secondary"] is None
                                                                  or c.delivered_on < cl["secondary"]):
                cl["secondary"] = c.delivered_on
    clusters.sort(key=_start)
    every = sorted([(c, s, None) for c, s in anchors] + others,
                   key=lambda cs: (cs[0].delivered_on, cs[0].num_protocolo))
    if every:
        m.announcement_bound = every[0][0].delivered_on
    cluster_of = {id(c): i for i, cl in enumerate(clusters) for c, _ in cl["items"]}
    chosen = len(clusters) - 1
    for c, s, why in every:
        i = cluster_of.get(id(c))
        rec = {"filing_id": c.id, "num_protocolo": c.num_protocolo, "delivered_on": c.delivered_on.isoformat(),
               "category": c.category, "stage": s, "kind": c.kind,
               "topics": sorted(t for t in topics if t in c.topics), "refiling": c.refiling,
               "cluster": i, "chosen": i is not None and i == chosen}
        if why:
            rec["ignored"] = why
        if c.demoted:
            rec["demoted"] = list(c.demoted)
        m.matches.append(rec)
    m.clusters = len(clusters)
    if not clusters:
        m.proposal_only = any(s == "proposal" for _, s, w in others if w is None)
        return m
    cl = clusters[chosen]
    prim = [c for c, s in cl["items"] if s == "decision" and c.kind == "primary"]
    dec = [c for c, s in cl["items"] if s == "decision"]
    first = (prim or dec or [cl["items"][0][0]])[0]
    m.decision, m.knowledge_date = first, first.delivered_on
    m.minutes_only = not prim
    m.later_proposal = any(s_ == "proposal" and w is None and c.kind == "primary" and c.delivered_on > m.knowledge_date
                           for c, s_, w in others)
    m.ambiguous = len(clusters) > 1
    m.confidence = "window" if any(set(topics) & c.typed for c, _ in cl["items"]) else "text"
    return m


def _start(cl: dict) -> date:
    """The announcement date of a cluster: its first primary filing, else its first secondary decision, else its
    first report."""
    if cl["primary"] is not None:
        return cl["primary"]
    if cl["secondary"] is not None:
        return cl["secondary"]
    return cl["items"][0][0].delivered_on


# --- sessions ---------------------------------------------------------------------------------------------------

class Sessions:
    """Session dates and open instants of a calendar (cached; ``calendars.session_schedule``)."""

    def __init__(self):
        self._cache: dict[str, tuple[list[date], list[pd.Timestamp]] | None] = {}

    def _load(self, code: str | None):
        from lmf_quant.data.calendars import CONTINUOUS, calendar_span, session_schedule

        if not code or code == CONTINUOUS:
            return None
        if code not in self._cache:
            span = calendar_span(code)
            if span is None:
                self._cache[code] = None
            else:
                sch = session_schedule(code, span[0], span[1])
                self._cache[code] = ([d.date() for d in sch.index], list(sch["market_open"]))
        return self._cache[code]

    def has_schedule(self, code: str | None) -> bool:
        return self._load(code) is not None

    def before_start(self, code: str | None, d: date) -> bool:
        """``d`` precedes the first day the calendar knows (no session can be named for it)."""
        s = self._load(code)
        return s is not None and bool(s[0]) and d < s[0][0]

    def timezone(self, code: str | None) -> str | None:
        from lmf_quant.data.calendars import CONTINUOUS, _calendar

        if not code or code == CONTINUOUS or not self.has_schedule(code):
            return None
        return str(_calendar(code).tz)

    def session_on_or_after(self, code: str | None, d: date) -> tuple[date, datetime] | None:
        s = self._load(code)
        if s is None or self.before_start(code, d):
            return None                                  # before the calendar: DATA NOT AVAILABLE, never its 1st day
        i = bisect_left(s[0], d)
        return (s[0][i], s[1][i].to_pydatetime()) if i < len(s[0]) else None

    def session_after(self, code: str | None, d: date) -> tuple[date, datetime] | None:
        return self.session_on_or_after(code, d + timedelta(days=1))


# --- knowledge records ------------------------------------------------------------------------------------------

def _end_of_day(d: date, tz: str | None = None) -> datetime:
    """End of the filing / announcement day ``d`` (no time is published): 24:00 in the venue's LOCAL time zone (audit
    LOW 2026-10-21; BVMF: America/Sao_Paulo), as a UTC instant; without a known zone, 24:00 UTC."""
    if tz:
        from zoneinfo import ZoneInfo

        nxt = d + timedelta(days=1)
        return datetime(nxt.year, nxt.month, nxt.day, tzinfo=ZoneInfo(tz)).astimezone(UTC)
    return datetime(d.year, d.month, d.day, tzinfo=UTC) + END_OF_DAY


def _canon(obj: Any) -> bytes:
    def conv(v):
        if isinstance(v, (date, datetime)):
            return v.isoformat()
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in sorted(v.items())}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return json.dumps(conv(obj), sort_keys=True, separators=(",", ":")).encode()


@dataclass
class KnowledgeRecord:
    asset_id: int
    provider_id: int
    event_key: str
    corporate_action_id: int
    ex_date: date
    knowledge_basis: str
    knowledge_date: date | None
    knowledge_at: datetime | None
    usable_from: date
    usable_at: datetime | None
    ex_bar_open_at: datetime | None
    announcement_bound: date | None = None
    decision_filing_id: int | None = None
    match_confidence: str | None = None
    ambiguous: bool = False
    flags: list = field(default_factory=list)
    matches: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)
    rule_version: str = ""                 # filled with the module's RULE_VERSION at creation
    ledger_hash: str = ""

    def __post_init__(self):
        if not self.rule_version:
            self.rule_version = RULE_VERSION

    def record_hash(self) -> str:
        body = {k: getattr(self, k) for k in ("asset_id", "provider_id", "event_key", "corporate_action_id", "ex_date",
                                              "knowledge_basis", "knowledge_date", "knowledge_at", "usable_from",
                                              "usable_at", "ex_bar_open_at", "announcement_bound",
                                              "decision_filing_id", "match_confidence", "ambiguous", "flags",
                                              "matches", "detail", "rule_version", "ledger_hash")}
        return hashlib.sha256(_canon(body)).hexdigest()

    def values(self) -> dict:
        out = {k: getattr(self, k) for k in ("asset_id", "provider_id", "event_key", "corporate_action_id", "ex_date",
                                             "rule_version", "knowledge_basis", "knowledge_date", "knowledge_at",
                                             "usable_from", "usable_at", "ex_bar_open_at", "announcement_bound",
                                             "decision_filing_id", "match_confidence", "ambiguous")}
        out.update({"flags": list(self.flags), "matches": json.loads(_canon(self.matches)),
                    "detail": json.loads(_canon(self.detail)), "record_hash": self.record_hash()})
        return out


def _fallback(base: dict, ex: tuple[date, datetime] | None, flags: list, detail: dict) -> KnowledgeRecord:
    usable = ex[0] if ex else base["ex_date"]
    at = ex[1] if ex else None
    if ex is None and "ex_before_calendar_start" not in flags:
        flags = flags + ["no_session_schedule"]
    return KnowledgeRecord(**base, knowledge_basis="ex_bar_open", knowledge_date=None, knowledge_at=at,
                           usable_from=usable, usable_at=at, ex_bar_open_at=at, flags=sorted(set(flags)),
                           detail=detail)


def _dated(base: dict, basis: str, d: date, cal: str | None, ex: tuple[date, datetime] | None, sessions: Sessions,
           flags: list, detail: dict, **extra) -> KnowledgeRecord:
    nxt = sessions.session_after(cal, d)
    if nxt is None:
        # DATA NOT AVAILABLE: the next session after the dated announcement is unknown (no supported calendar for
        # the listing, or a date outside its span) - the announcement is kept in ``detail``, never used
        why = "no_session_schedule" if sessions.has_schedule(cal) is False else "knowledge_date_outside_calendar"
        detail = {**detail, "unusable_announcement": {"basis": basis, "date": d.isoformat(), "why": why}}
        return _fallback(base, ex, flags + [why], detail)
    if ex is not None and nxt[0] > ex[0]:
        nxt = ex                                  # never later than the ex bar, which reveals the event itself
        flags = flags + ["not_before_ex_session"]
    if ex is not None and nxt[0] == ex[0]:
        flags = flags + ["usable_only_at_ex_session"]
    return KnowledgeRecord(**base, knowledge_basis=basis, knowledge_date=d,
                           knowledge_at=_end_of_day(d, sessions.timezone(cal)),
                           usable_from=nxt[0], usable_at=nxt[1], ex_bar_open_at=ex[1] if ex else None,
                           flags=sorted(set(flags)), detail=detail, **extra)


def knowledge_for(row, asset, provider_code: str, sessions: Sessions, *, issuer: Issuer | None = None,
                  issuer_reason: str | None = None, candidates: list[Candidate] | None = None,
                  prior_ex: date | None = None) -> KnowledgeRecord:
    """The knowledge record of one CURRENT ledger row (module notes). ``issuer`` / ``candidates`` / ``prior_ex``:
    Brazil only (``prior_ex``: the listing's previous ex-date of a compatible topic)."""
    from lmf_quant.data.calendars import listing_calendar

    cal, _ = listing_calendar(asset)
    ex_day = row.ex_date
    ex = sessions.session_on_or_after(cal, ex_day)
    base = {"asset_id": asset.id, "provider_id": row.provider_id, "event_key": row.event_key,
            "corporate_action_id": row.id, "ex_date": ex_day, "ledger_hash": row.record_hash}
    detail: dict[str, Any] = {"calendar": cal, "provider": provider_code, "action_type": row.action_type,
                              "subtype": row.subtype, "rule_revision": RULE_REVISION,
                              "classifier": ipe.CLASSIFIER_VERSION}
    flags0 = ["ex_before_calendar_start"] if sessions.before_start(cal, ex_day) else []
    if ex is not None and ex[0] != ex_day:
        detail["ex_session"] = ex[0].isoformat()
    if (asset.exchange or "").upper() in BR_VENUES:
        topics, unknown = event_topics(row.action_type, row.subtype)
        flags = flags0 + (["topic_unknown"] if unknown else [])
        detail["topics"] = list(topics)
        if not topics:
            return _fallback(base, ex, flags + ["ipe_unmatched", "topic_not_matchable"], detail)
        if ex_day - timedelta(days=max(WINDOW_DAYS[t] for t in topics)) < IPE_COVERAGE_START:
            return _fallback(base, ex, flags + ["ipe_unmatched", "ipe_not_covered"], detail)
        if issuer is None:
            detail["issuer_reason"] = issuer_reason
            return _fallback(base, ex, flags + ["ipe_unmatched", "issuer_unresolved"], detail)
        detail["issuer"] = {"tax_id": issuer.tax_id, "cvm_codes": sorted(issuer.cvm_codes), "basis": issuer.basis,
                            "pit": issuer.pit}
        if issuer.basis == "fca_ticker_unbounded":
            flags.append("issuer_unbounded")
        elif not issuer.pit:
            flags.append("issuer_link_not_pit")
        if prior_ex is not None:
            detail["prior_ex"] = prior_ex.isoformat()
        m = match_event(ex_day, topics, candidates or [], prior_ex=prior_ex)
        if m.excluded:
            detail["second_order_notices_ignored"] = m.excluded
        if m.ignored:
            detail["not_anchors"] = dict(sorted(m.ignored.items()))
        extra = {"announcement_bound": m.announcement_bound, "matches": m.matches}
        if m.knowledge_date is None:
            rec = _fallback(base, ex, flags + ["ipe_unmatched"] + (["ipe_proposal_only"] if m.proposal_only else []),
                            detail)
            rec.announcement_bound, rec.matches = m.announcement_bound, m.matches
            return rec
        if m.later_proposal:
            # the event's decision followed a primary proposal filed after the chosen announcement and was not found:
            # the chosen (older) announcement belongs to another event - undatable, the ex bar reveals it
            detail.update({"discarded_announcement": m.knowledge_date.isoformat(),
                           "discarded_protocolo": m.decision.num_protocolo})
            rec = _fallback(base, ex, flags + ["ipe_unmatched", "later_primary_proposal"], detail)
            rec.announcement_bound, rec.matches = m.announcement_bound, m.matches
            return rec
        text_tier = m.knowledge_date < ipe.FIRST_REPORT_DATE
        basis = "cvm_ipe_text_match" if text_tier else "cvm_ipe_decision_filing"
        flags += (["ipe_text_only"] if text_tier else []) + (["ipe_ambiguous"] if m.ambiguous else [])
        if m.minutes_only:
            flags.append("ipe_minutes_only_anchor")
        if m.announcement_bound is not None and m.announcement_bound < m.knowledge_date:
            flags.append("earlier_filing_before_decision")
        if m.decision.delivered_on_conflict:
            flags.append("delivered_on_conflict")
        detail.update({"clusters": m.clusters, "decision_protocolo": m.decision.num_protocolo,
                       "decision_category": m.decision.category})
        return _dated(base, basis, m.knowledge_date, "BVMF", ex, sessions, flags, detail,
                      decision_filing_id=m.decision.id, match_confidence=m.confidence, ambiguous=m.ambiguous,
                      **extra)
    ann = row.announcement_date
    if ann is not None and ann < ex_day:
        return _dated(base, "provider_announcement", ann, cal, ex, sessions, list(flags0), detail)
    flags = flags0 + (["announcement_not_before_ex"] if ann is not None else ["no_provider_announcement"])
    return _fallback(base, ex, flags, detail)


def prior_ex_dates(rows) -> dict[int, date | None]:
    """ledger row id -> the previous ex-date (strictly earlier) of the SAME listing among current, non-cancelled events
    of a compatible topic (``event_topics`` intersect). Pure."""
    by_asset: dict[int, list] = {}
    for r in rows:
        if r.status != "cancelled":
            tps = set(event_topics(r.action_type, r.subtype)[0])
            by_asset.setdefault(r.asset_id, []).append((r.ex_date, tps, r.id))
    out: dict[int, date | None] = {}
    for evs in by_asset.values():
        evs.sort(key=lambda e: e[0])
        for ex, tps, rid in evs:
            prev = [e for e, t, _ in evs if e < ex and t & tps]
            out[rid] = max(prev) if prev else None
    return out


def ingest_knowledge(session, *, asset_ids: list[int] | None = None, fca: FcaTickerIndex | None = None,
                     now: datetime | None = None, log=None) -> dict:
    """Compute the knowledge record of every CURRENT ledger event (status not ``cancelled``) and store it append-only:
    same ``record_hash`` as the current row -> unchanged; else a new row closes the current one
    (``superseded_at`` / ``superseded_by``). A current knowledge row whose event is no longer current in the ledger
    is closed without successor. Idempotent. ``asset_ids`` restricts the run (and the closures) to those listings."""
    from sqlalchemy import func, insert, select, update

    from lmf_quant.database.models import Asset, CorporateAction, CorporateActionKnowledge, DataProvider

    stamp = now or session.scalar(select(func.now()))
    codes = dict(session.execute(select(DataProvider.id, DataProvider.code)).all())
    q = select(CorporateAction).where(CorporateAction.superseded_at.is_(None))
    if asset_ids is not None:
        q = q.where(CorporateAction.asset_id.in_(asset_ids))
    ledger = session.scalars(q.order_by(CorporateAction.asset_id, CorporateAction.ex_date, CorporateAction.id)).all()
    # plain tuples, not ORM objects: tens of thousands of loaded rows would make every autoflush of the loop scan them
    cur_q = select(CorporateActionKnowledge.id, CorporateActionKnowledge.asset_id, CorporateActionKnowledge.provider_id,
                   CorporateActionKnowledge.event_key, CorporateActionKnowledge.record_hash).where(
        CorporateActionKnowledge.superseded_at.is_(None))
    if asset_ids is not None:
        cur_q = cur_q.where(CorporateActionKnowledge.asset_id.in_(asset_ids))
    current = {(r.asset_id, r.provider_id, r.event_key): r for r in session.execute(cur_q)}
    sessions = Sessions()
    prior = prior_ex_dates(ledger)
    issuers: dict[tuple[int, date], tuple[Issuer | None, str | None]] = {}
    cands: dict[tuple[str, frozenset], list[Candidate]] = {}
    report: dict[str, Any] = {"rule_version": RULE_VERSION, "classifier": ipe.CLASSIFIER_VERSION, "events": 0,
                              "inserted": 0, "revised": 0, "unchanged": 0, "closed": 0, "skipped_cancelled": 0,
                              "by_basis": {}, "by_flag": {}}
    assets: dict[int, Any] = {}
    pending: list[tuple[KnowledgeRecord, Any]] = []
    live: set[tuple[int, int, str]] = set()
    for row in ledger:
        if row.status == "cancelled":
            report["skipped_cancelled"] += 1
            continue
        a = assets.get(row.asset_id) or assets.setdefault(row.asset_id, session.get(Asset, row.asset_id))
        kw: dict[str, Any] = {}
        if (a.exchange or "").upper() in BR_VENUES:
            k = (a.id, row.ex_date)
            if k not in issuers:
                issuers[k] = issuer_of(session, a, row.ex_date, fca)
            iss, why = issuers[k]
            kw = {"issuer": iss, "issuer_reason": why}
            if iss is not None:
                ck = (iss.tax_id, iss.cvm_codes)
                if ck not in cands:
                    cands[ck] = issuer_candidates(session, iss)
                kw["candidates"] = cands[ck]
        if kw:
            kw["prior_ex"] = prior.get(row.id)
        rec = knowledge_for(row, a, codes.get(row.provider_id, "?"), sessions, **kw)
        report["events"] += 1
        report["by_basis"][rec.knowledge_basis] = report["by_basis"].get(rec.knowledge_basis, 0) + 1
        for fl in rec.flags:
            report["by_flag"][fl] = report["by_flag"].get(fl, 0) + 1
        ident = (rec.asset_id, rec.provider_id, rec.event_key)
        live.add(ident)
        old = current.get(ident)
        if old is not None and old.record_hash == rec.record_hash():
            report["unchanged"] += 1
            continue
        pending.append((rec, old))
    for i in range(0, len(pending), BATCH):
        chunk = pending[i:i + BATCH]
        olds = [o.id for _, o in chunk if o is not None]
        if olds:          # close first: the partial unique index allows one current row per identity
            session.execute(update(CorporateActionKnowledge).where(CorporateActionKnowledge.id.in_(olds))
                            .values(superseded_at=stamp).execution_options(synchronize_session=False))
        ids = session.execute(insert(CorporateActionKnowledge).returning(CorporateActionKnowledge.id,
                                                                         sort_by_parameter_order=True),
                              [{**r.values(), "first_seen_at": stamp} for r, _ in chunk]).scalars().all()
        for new_id, (_, o) in zip(ids, chunk, strict=True):
            if o is not None:
                session.execute(update(CorporateActionKnowledge).where(CorporateActionKnowledge.id == o.id)
                                .values(superseded_by=new_id).execution_options(synchronize_session=False))
                report["revised"] += 1
            else:
                report["inserted"] += 1
        if log:
            log(f"knowledge: {min(i + BATCH, len(pending))}/{len(pending)} written")
    gone = [k.id for ident, k in current.items() if ident not in live]
    if gone:
        session.execute(update(CorporateActionKnowledge).where(CorporateActionKnowledge.id.in_(gone))
                        .values(superseded_at=stamp).execution_options(synchronize_session=False))
        report["closed"] = len(gone)
    session.flush()
    report["by_basis"] = dict(sorted(report["by_basis"].items()))
    report["by_flag"] = dict(sorted(report["by_flag"].items()))
    report["fca_files"] = len(fca.files) if fca else 0
    return report


# --- consumer interface (B3.6.5) --------------------------------------------------------------------------------

KNOWLEDGE_COLUMNS = ["id", "asset_id", "provider", "event_key", "corporate_action_id", "ex_date", "rule_version",
                     "knowledge_basis", "knowledge_date", "knowledge_at", "usable_from", "usable_at", "ex_bar_open_at",
                     "announcement_bound", "decision_filing_id", "match_confidence", "ambiguous", "flags", "matches",
                     "detail", "record_hash", "first_seen_at", "superseded_at", "superseded_by"]


def knowledge_frame(session, asset_id: int, *, as_of=None) -> pd.DataFrame:
    """Every version of the knowledge rows of a listing, in a stable form (dates / instants ISO text, JSON as canonical
    text, ordered by id) - the form a dataset snapshot stores (B3.6.5 records the frame of every listing a run reads,
    so a replay serves the recorded state, never the live table).

    ``as_of`` (audit M3; an instant, naive = UTC): only the versions the database HELD at that instant -
    ``first_seen_at <= as_of``, and ``superseded_at`` beyond ``as_of`` is shown as open (the version was current then).
    A knowledge version is computed from the index rows already stored when it was written, so filtering the knowledge
    versions reproduces the index state of that time too (``regulatory_filing_index`` is append-only)."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateActionKnowledge, DataProvider

    q = select(CorporateActionKnowledge, DataProvider.code).join(
        DataProvider, DataProvider.id == CorporateActionKnowledge.provider_id).where(
        CorporateActionKnowledge.asset_id == asset_id)
    t = None
    if as_of is not None:
        t = pd.Timestamp(as_of)
        t = (t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")).to_pydatetime()
        q = q.where(CorporateActionKnowledge.first_seen_at <= t)
    rows = session.execute(q.order_by(CorporateActionKnowledge.id)).all()
    data = []
    for k, code in rows:
        rec = {}
        for c in KNOWLEDGE_COLUMNS:
            v = code if c == "provider" else getattr(k, c)
            if t is not None and c in ("superseded_at", "superseded_by") and k.superseded_at is not None \
                    and k.superseded_at > t:
                v = None                                   # not yet closed at as_of
            if c in ("flags", "matches", "detail"):
                v = json.dumps(v if v is not None else ([] if c != "detail" else {}), sort_keys=True,
                               separators=(",", ":"))
            elif isinstance(v, (date, datetime)):
                v = v.isoformat()
            rec[c] = v
        data.append(rec)
    return pd.DataFrame(data, columns=KNOWLEDGE_COLUMNS)


def visible(df: pd.DataFrame, at, *, accept: tuple[str, ...] | None = None, as_of=None) -> pd.DataFrame:
    """The CURRENT knowledge rows a decision at instant ``at`` may use: ``usable_at <= at`` (the open of the session
    ``usable_from``; without a schedule, ``usable_from`` <= the date of ``at``). ``accept``: the bases a consumer
    accepts - a row of another basis falls back to its ``ex_bar_open_at`` (the instant the ex bar reveals the event)
    and, without that instant, to its ex-date by date (audit M4: never to its own ``usable_from``), so refusing a
    basis never makes an event visible EARLIER. ``as_of``: the rows current at that ingestion instant (versions first
    seen by then and not closed by then) instead of the rows current now."""
    if df is None or df.empty:
        return df
    if as_of is None:
        cur = df[df["superseded_at"].isna()]
    else:
        ta = pd.Timestamp(as_of)
        ta = ta.tz_localize("UTC") if ta.tz is None else ta.tz_convert("UTC")
        seen = pd.to_datetime(df["first_seen_at"], utc=True, format="ISO8601") <= ta
        closed = pd.to_datetime(df["superseded_at"], utc=True, format="ISO8601")
        cur = df[seen & (closed.isna() | (closed > ta))]
    t = pd.Timestamp(at)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    when = pd.to_datetime(cur["usable_at"], utc=True, format="ISO8601")
    by_date = pd.to_datetime(cur["usable_from"]).dt.date <= t.date()
    if accept is not None:
        refused = ~cur["knowledge_basis"].isin(accept)
        when = when.where(~refused, pd.to_datetime(cur["ex_bar_open_at"], utc=True, format="ISO8601"))
        ex_by_date = pd.to_datetime(cur["ex_date"]).dt.date <= t.date()
        by_date = by_date.where(~refused, ex_by_date)
    ok = when.le(t).where(when.notna(), by_date)
    return cur[ok.astype(bool)]


# --- recall / lag measure (task item 5) -------------------------------------------------------------------------

BANDS = (("2003-01-01..2013-12-31", date(2003, 1, 1), date(2013, 12, 31)),
         ("2014-01-01..2018-12-31", date(2014, 1, 1), date(2018, 12, 31)),
         ("2019-01-01..2022-10-06", date(2019, 1, 1), date(2022, 10, 6)),
         ("2022-10-07..2026-12-31", date(2022, 10, 7), date(2026, 12, 31)))
RECALL_SYMBOLS = ("PETR4", "ITUB4", "BBAS3", "WEGE3", "VALE3", "BBDC4")


def _q(xs: list[int], p: float) -> int | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def recall_report(session, symbols: tuple[str, ...] = RECALL_SYMBOLS, start: date = date(2014, 1, 1),
                  end: date = date(2026, 12, 31), fca: FcaTickerIndex | None = None) -> dict:
    """Per band of ex-dates, per kind (cash / stock) and per ledger origin (``marker`` / ``embedded_bars``): events,
    events matched to an IPE decision announcement, ambiguous, typed (RP), lag decision -> ex (days: median, p10, p90,
    max) - from the CURRENT knowledge rows of the BVMF listings ``symbols``. Plus, on 2022-10-07 onward, the
    agreement of the TEXT-ONLY rule (``use_reports=False``) with the full rule: the proxy of how the text tier behaves
    when the typed signal exists (earlier = the text rule would have been too early)."""
    from sqlalchemy import select

    from lmf_quant.database.models import Asset, CorporateAction, CorporateActionKnowledge

    out: dict[str, Any] = {"rule_version": RULE_VERSION, "symbols": list(symbols), "window_days": WINDOW_DAYS,
                           "bands": {}, "per_symbol": {}, "text_rule_vs_full_2022_10_07_on": {}}
    agg: dict[tuple, dict] = {}
    agree = {"events": 0, "same_date": 0, "text_later": 0, "text_earlier": 0, "text_unmatched": 0}
    for sym in symbols:
        a = session.scalar(select(Asset).where(Asset.symbol == sym, Asset.exchange == "BVMF").order_by(Asset.id))
        if a is None:
            out["per_symbol"][sym] = "DATA NOT AVAILABLE: no BVMF listing"
            continue
        rows = session.execute(select(CorporateActionKnowledge, CorporateAction).join(
            CorporateAction, CorporateAction.id == CorporateActionKnowledge.corporate_action_id).where(
            CorporateActionKnowledge.asset_id == a.id, CorporateActionKnowledge.superseded_at.is_(None),
            CorporateActionKnowledge.ex_date >= start, CorporateActionKnowledge.ex_date <= end)).all()
        ps = out["per_symbol"].setdefault(sym, {"events": 0, "matched": 0})
        cache: dict = {}
        for k, ca in rows:
            topics, _ = event_topics(ca.action_type, ca.subtype)
            kind = "cash" if topics == ("cash",) else "stock"
            band = next((b for b, lo, hi in BANDS if lo <= k.ex_date <= hi), "other")
            for key in ((band, kind, ca.origin), (band, kind, "all")):
                t = agg.setdefault(key, {"events": 0, "matched": 0, "ambiguous": 0, "typed": 0, "lags": [],
                                         "unmatched_proposal_only": 0})
                t["events"] += 1
                if k.knowledge_basis.startswith("cvm_ipe"):
                    t["matched"] += 1
                    t["ambiguous"] += int(k.ambiguous)
                    t["typed"] += int(k.match_confidence == "window")
                    t["lags"].append((k.ex_date - k.knowledge_date).days)
                elif "ipe_proposal_only" in (k.flags or []):
                    t["unmatched_proposal_only"] += 1
            ps["events"] += 1
            ps["matched"] += int(k.knowledge_basis.startswith("cvm_ipe"))
            if k.ex_date >= ipe.FIRST_REPORT_DATE and k.knowledge_basis.startswith("cvm_ipe"):
                iss = (k.detail or {}).get("issuer")
                if iss:
                    ck = (iss["tax_id"], frozenset(iss["cvm_codes"]))
                    if ck not in cache:
                        cache[ck] = issuer_candidates(session, Issuer(iss["tax_id"], frozenset(iss["cvm_codes"]),
                                                                      iss["basis"], ""))
                    pe = (k.detail or {}).get("prior_ex")
                    mt = match_event(k.ex_date, topics, cache[ck], use_reports=False,
                                     prior_ex=date.fromisoformat(pe) if pe else None)
                    agree["events"] += 1
                    if mt.knowledge_date is None:
                        agree["text_unmatched"] += 1
                    elif mt.knowledge_date == k.knowledge_date:
                        agree["same_date"] += 1
                    elif mt.knowledge_date > k.knowledge_date:
                        agree["text_later"] += 1
                    else:
                        agree["text_earlier"] += 1
    for (band, kind, origin), t in sorted(agg.items()):
        lags = t.pop("lags")
        t.update({"recall": round(t["matched"] / t["events"], 3) if t["events"] else None,
                  "lag_days": {"median": _q(lags, 0.5), "p10": _q(lags, 0.1), "p90": _q(lags, 0.9),
                               "max": max(lags) if lags else None}})
        out["bands"].setdefault(band, {}).setdefault(kind, {})[origin] = t
    out["text_rule_vs_full_2022_10_07_on"] = agree
    return out


# --- CLI --------------------------------------------------------------------------------------------------------

def _years(spec: str) -> list[int]:
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        lo, sep, hi = part.partition("-")
        a, b = int(lo), int(hi) if sep else int(lo)
        out.update(range(a, b + 1))
    return sorted(out)


def backfill_index(session, provider, years: list[int], *, network: bool, refresh: tuple[int, ...] = (),
                   data_dir: str | None = None, log=print) -> dict:
    """Ingest each year from the held copy (no network) or, when ``network`` and the year is in ``refresh`` or has no
    held copy, from a download. One commit per year. Idempotent (a content already ingested writes nothing)."""
    from lmf_quant.core.errors import LMFError

    out = {"years": {}, "errors": []}
    held = set(provider.held_years())
    for y in years:
        try:
            if network and (y in refresh or y not in held):
                raw, headers = provider.fetch(y)
                origin = "download"
            elif y in held:
                raw, headers, origin = provider.held_copy(y), {}, "held_copy"
            else:
                out["errors"].append({"year": y, "error": "no held copy and network disabled"})
                continue
            rep = ingest_index(session, raw, headers=headers, origin=origin, data_dir=data_dir)
            session.commit()
        except (LMFError, ValueError) as exc:
            session.rollback()
            out["errors"].append({"year": y, "error": str(exc)[:300]})
            log(json.dumps({"year": y, "error": str(exc)[:300]}))
            continue
        out["years"][str(y)] = rep
        log(json.dumps({"year": y, **{k: rep.get(k) for k in ("status", "origin", "sha256", "rows_in_file",
                                                                 "inserted", "changed", "absent_from_file",
                                                                 "classified")}}, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m lmf_quant.data.event_knowledge index --years 2003-2026 [--network] [--refresh 2026,2025]``
    | ``knowledge`` | ``report``."""
    import argparse

    from lmf_quant.data.providers.cvm_ipe import CVMIPEIndexProvider, require_license
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="lmf_quant.data.event_knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("index")
    b.add_argument("--years", default=f"2003-{datetime.now(UTC).year}")
    b.add_argument("--network", action="store_true", help="download years without a held copy (and --refresh)")
    b.add_argument("--refresh", default="", help="years to re-download even when held (files rebuilt in place)")
    b.add_argument("--data-dir", default=None)
    b.add_argument("--classify-missing", action="store_true",
                   help="also classify stored filings without a row of the current classifier (new rule version)")
    k = sub.add_parser("knowledge")
    k.add_argument("--data-dir", default=None)
    r = sub.add_parser("report")
    r.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    lic = require_license()
    with _session_factory()() as session:
        if args.cmd == "index":
            print(json.dumps({"dataset": "cvm ipe_cia_aberta", "license": lic["license"], "source": lic["source"]},
                             ensure_ascii=False), flush=True)
            prov = CVMIPEIndexProvider(args.data_dir)
            out = backfill_index(session, prov, _years(args.years), network=args.network,
                                 refresh=tuple(_years(args.refresh)) if args.refresh else (), data_dir=args.data_dir)
            if args.classify_missing:
                out["classified_missing"] = classify_missing(session)
                session.commit()
        elif args.cmd == "knowledge":
            fca = FcaTickerIndex.from_stored(session, args.data_dir)
            out = ingest_knowledge(session, fca=fca, log=lambda m: print(m, flush=True))
            session.commit()
        else:
            out = recall_report(session)
    print(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
