"""CVM IPE filing index: parsing and the VERSIONED classification of filings (B3.6.4a, knowledge layer).

Source: ``ipe_cia_aberta_<year>.zip`` (CVM open data, dataset licence ``("cvm", "ipe_cia_aberta")``, ODbL, confirmed).
The zip is an INDEX of filed documents - never the
event: the value / factor / class live only in the linked PDF, which the platform does not download. What the index
gives is "a document about topic T was filed by issuer I on date D" (``Data_Entrega``, a date without time).

Layout (verified 2003..2026, section 12.12): one CSV member, cp1252, ``;``, CRLF, 13 stable columns
``CNPJ_Companhia;Nome_Companhia;Codigo_CVM;Data_Referencia;Categoria;Tipo;Especie;Assunto;Data_Entrega;
Tipo_Apresentacao;Protocolo_Entrega;Versao;Link_Download``. Key of a filing = (``Codigo_CVM``, ``numProtocolo`` of
``Link_Download``): ``numProtocolo`` exists in every row of every year and orders filings inside a day;
``Protocolo_Entrega`` is empty in many years (and for every ``Relatorio Proventos`` row) and is never a key; CNPJ
``00.000.000/0000-00`` is shared by foreign issuers (match by CVM code), while Banco do Brasil's real CNPJ is
``00.000.000/0001-91``. ``Data_Referencia`` is dirty (dates up to 3036) and is never a knowledge date. A re-filing is a
row with a new ``numProtocolo``, ``Versao`` > 1 and/or presentation ``RE``/``RC``. The index does NOT always keep the
earlier versions (measured on the live index 2026-10-21, audit H1): of the rows with ``Versao`` > 1, the share whose
lower version (same CVM code, category, type, species and ``Data_Referencia``) is also in the index is 4-8% in
2015-2020, 30% in 2021 and 79-87% in 2022-2026 - before 2021 the index keeps essentially only the LATEST version, so a
re-filing is often the only row of its document and its delivery date is the earliest evidence available.

This module is pure (standard library only): parsing (``parse_zip``) and classification (``classify``). Storage,
issuer link and matching to ledger events are in ``data.event_knowledge``; the download in ``providers.cvm_ipe``.

Classification ``ipe_class_v1`` (versioned: a change of rule is a new ``CLASSIFIER_VERSION``, old rows stay)
---------------------------------------------------------------------------------------------------------------
The ``Assunto`` is split in items (``||``); each item is matched against the TOPIC patterns (accent-stripped,
lower-cased text of ``Tipo``, ``Especie`` and the item). Topics: ``cash`` (dividend, JCP, proventos, remuneration
TO SHAREHOLDERS, allocation of the result), ``bonus``, ``split``, ``reverse_split``, ``subscription``. Remuneration of
managers / committees, debenture interest and "informe de rendimentos" are not topics. A ``Relatorio Proventos`` row
is always ``cash`` (the category is the signal; its fields are empty).

Stage of a (filing, topic) - section 12.11 of the gate:
* ``report``: ``Relatorio Proventos`` (filed 0..12 days after the approval it reports);
* ``proposal``: the meeting's call / management proposal / voting material (``Assembleia`` documents that are not the
  minutes), ``Aviso aos Acionistas`` "Data prevista para a assembleia", the fiscal council's opinion, or an item
  whose text proposes (``propo``, ``convoca``, ``submet``) unless it states the approval ("aprovacao da proposta",
  "aprovar proposta" - but not "a ser submetida ... para aprovacao");
* ``date_notice``: a notice of the record date / schedule (``data-base``, ``data com``, ``prazos e orientacoes``,
  updates ``atualiz``); notices about fractions / auctions (``fracoes``, ``leilao``, ``sobras``) are date notices AND
  ``excluded`` (second-order notices, never an event);
* ``decision``: ``Fato Relevante``, ``Comunicado ao Mercado``, ``Aviso aos Acionistas`` (other types), the minutes /
  decision summary of the board, of the executive board or of a shareholders' meeting, the regulator's ratification
  (``Ato Homologatorio``). In the minutes of a shareholders' meeting every topic item is a decision ("aprovar a
  proposta ..." is the vote); in a board's minutes an item that proposes to the meeting is a proposal.
Other categories (results releases, calendars, policies, ...) are not classified. A topic found in several items of
one filing keeps its strongest stage (decision > report > date_notice > proposal).

Classification ``ipe_class_v3`` (current; audit 2026-10-21 M1; ``classify(f, "ipe_class_v1")`` reproduces v1)
---------------------------------------------------------------------------------------------------------------
Same topics and category stages, plus, per item: (a) a study / recommendation / intention (``estud``, ``recomend``,
``possibilidade``, ``intencao``) is a ``proposal``; (b) for the share-capital topics (split, bonus, grupamento,
subscription) a proposal word is a ``proposal`` even when "approved" - "Conselho aprova proposta de grupamento" is the
board PROPOSING to the meeting; for ``cash`` an approved proposal not still to be submitted is the decision ("Aprovacao
de proposta para pagamento de JCP": the board decides JCP / interim dividends);
(c) debt securities (``debentures``, notes, bonds) without shares are not a ``subscription`` nor ``cash``; (d) a
dividend policy, a "no distribution" notice ("Nao distribuicao de dividendos") and a cancellation / withdrawal
("Grupamento - cancelamento") are ``excluded`` with the reason; (e) "informe de rendimentos" is ``excluded`` (v1 dropped
it silently). Cross-filing rule (applied when matching, ``event_knowledge.demote_board_calls``): the board minutes of
the day the board calls a shareholders' meeting on the same topic (``Edital`` / management proposal delivered the same
day) are a ``proposal``.

``ipe_class_v2`` was the first pass of these rules (2026-10-21; its rows stay in ``regulatory_filing_classes``,
never consumed by a run): it demanded the word "diretoria" for a cash approval to be a decision, which turned
"Aprovacao de proposta para pagamento de JCP" (Bradesco 2014) into a proposal and let an OLDER announcement be
chosen - the look-ahead direction; ``ipe_class_v3`` drops that requirement.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import date

CLASSIFIER_VERSIONS = ("ipe_class_v1", "ipe_class_v2", "ipe_class_v3")
CLASSIFIER_VERSION = "ipe_class_v3"            # current rule (v1 / v2 kept to reproduce their stored rows)
ENCODING = "cp1252"
COLUMNS = ("CNPJ_Companhia", "Nome_Companhia", "Codigo_CVM", "Data_Referencia", "Categoria", "Tipo", "Especie",
           "Assunto", "Data_Entrega", "Tipo_Apresentacao", "Protocolo_Entrega", "Versao", "Link_Download")
SHARED_CNPJ = "00000000000000"            # foreign issuers share it: never a match key (match by CVM code)
FIRST_REPORT_DATE = date(2022, 10, 7)     # first ``Relatorio Proventos`` row of the series (gate 12.12)
TOPICS = ("cash", "bonus", "split", "reverse_split", "subscription")
STAGES = ("proposal", "decision", "date_notice", "report")
STAGE_RANK = {"decision": 3, "report": 2, "date_notice": 1, "proposal": 0}
NUM_PROTOCOLO = re.compile(r"numProtocolo=(\d+)", re.IGNORECASE)


def norm(text: str | None) -> str:
    """Accent-stripped, lower-cased, single-spaced text."""
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return " ".join(t.lower().split())


@dataclass(frozen=True)
class IPEFiling:
    """One row of the index, as filed (text fields stripped; empty -> None)."""

    cvm_code: str                    # Codigo_CVM without leading zeros
    num_protocolo: int               # from Link_Download (key + intra-day order)
    cnpj_digits: str | None          # digits of CNPJ_Companhia (14) or None when unreadable
    company_name: str | None
    reference_date: date | None      # Data_Referencia when readable (dirty: never a knowledge date)
    reference_date_raw: str | None
    category: str
    type: str | None
    species: str | None
    subject: str | None
    delivered_on: date               # Data_Entrega (date, no time)
    presentation_type: str | None    # AP / RE / RC (first two letters of Tipo_Apresentacao)
    protocol_delivery: str | None    # Protocolo_Entrega (often empty; never a key)
    version: int | None              # Versao (empty in the older files: None, never guessed)
    link: str

    def row_hash_fields(self) -> tuple:
        return (self.cvm_code, self.num_protocolo, self.cnpj_digits, self.company_name, self.reference_date_raw,
                self.category, self.type, self.species, self.subject, self.delivered_on.isoformat(),
                self.presentation_type, self.protocol_delivery, self.version, self.link)


@dataclass
class ParsedIndex:
    year: int | None
    member: str
    filings: list[IPEFiling]
    report: dict = field(default_factory=dict)


def _text(v: str | None) -> str | None:
    v = (v or "").strip()
    return v or None


def _iso(v: str | None) -> date | None:
    try:
        return date.fromisoformat((v or "").strip())
    except ValueError:
        return None


def is_refiling(f: IPEFiling) -> bool:
    """A re-filing (``Versao`` > 1 or presentation ``RE`` / ``RC``): never earlier evidence than its original."""
    return (f.version is not None and f.version > 1) or (f.presentation_type or "AP") in ("RE", "RC")


def num_protocolo(link: str | None) -> int | None:
    m = NUM_PROTOCOLO.search(link or "")
    return int(m.group(1)) if m else None


def parse_csv(content: bytes, *, member: str = "ipe_cia_aberta.csv") -> ParsedIndex:
    """Rows of one IPE CSV (cp1252, ``;``). A row without a readable CVM code, ``Data_Entrega``, ``Versao`` or
    ``numProtocolo`` is rejected (counted by reason, never repaired); an EMPTY ``Versao`` (older files) is kept as
    None; a layout change raises ``ValueError``."""
    text = content.decode(ENCODING)
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=";")
    header = tuple(reader.fieldnames or ())
    if header != COLUMNS:
        raise ValueError(f"{member}: unexpected IPE layout {header!r} (expected the 13 columns {COLUMNS!r})")
    m = re.search(r"(\d{4})", member)
    year = int(m.group(1)) if m else None
    rejected: dict[str, int] = {}
    out: list[IPEFiling] = []
    weekend = dirty_ref = no_version = 0

    def rej(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for r in reader:
        code = (r["Codigo_CVM"] or "").strip()
        if not code.isdigit():
            rej("unreadable Codigo_CVM")
            continue
        delivered = _iso(r["Data_Entrega"])
        if delivered is None:
            rej("unreadable Data_Entrega")
            continue
        vtext = (r["Versao"] or "").strip()
        if vtext and not vtext.isdigit():
            rej("unreadable Versao")
            continue
        version = int(vtext) if vtext else None
        no_version += version is None
        num = num_protocolo(r["Link_Download"])
        if num is None:
            rej("no numProtocolo in Link_Download")
            continue
        digits = re.sub(r"\D", "", r["CNPJ_Companhia"] or "")
        ref_raw = _text(r["Data_Referencia"])
        ref = _iso(ref_raw)
        if ref is None or ref > delivered:
            dirty_ref += 1
        weekend += delivered.weekday() >= 5
        out.append(IPEFiling(
            cvm_code=str(int(code)), num_protocolo=num, cnpj_digits=digits if len(digits) == 14 else None,
            company_name=_text(r["Nome_Companhia"]), reference_date=ref, reference_date_raw=ref_raw,
            category=(r["Categoria"] or "").strip(), type=_text(r["Tipo"]), species=_text(r["Especie"]),
            subject=_text(r["Assunto"]), delivered_on=delivered,
            presentation_type=(_text(r["Tipo_Apresentacao"]) or "")[:2] or None,
            protocol_delivery=_text(r["Protocolo_Entrega"]), version=version, link=(r["Link_Download"] or "").strip()))
    dates = [f.delivered_on for f in out]
    report = {"member": member, "rows": len(out) + sum(rejected.values()), "parsed": len(out), "rejected": rejected,
              "delivered_min": min(dates).isoformat() if dates else None,
              "delivered_max": max(dates).isoformat() if dates else None,
              "weekend_deliveries": weekend, "version_empty": no_version,
              "reference_date_unreadable_or_after_delivery": dirty_ref,
              "outside_file_year": sum(1 for d in dates if year is not None and d.year != year)}
    return ParsedIndex(year, member, out, report)


def parse_zip(content: bytes, filename: str = "ipe_cia_aberta.zip") -> ParsedIndex:
    """The single CSV member of a yearly IPE zip. Anything else than exactly one ``ipe_cia_aberta_<year>.csv`` raises
    ``ValueError`` (the platform never guesses which member is the index)."""
    try:
        z = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{filename}: not a ZIP file") from exc
    names = [n for n in z.namelist() if re.fullmatch(r"ipe_cia_aberta_\d{4}\.csv", n)]
    if len(names) != 1 or len(z.namelist()) != 1:
        raise ValueError(f"{filename}: expected exactly one member ipe_cia_aberta_<year>.csv, got {z.namelist()}")
    return parse_csv(z.read(names[0]), member=names[0])


# --- classification -------------------------------------------------------------------------------------------

_TOPIC_RE = {
    "cash": re.compile(
        r"dividend|juros sobre (o )?capital|\bjcp\b|provento|remuneracao (\w+ ){0,2}(ao|aos) acionista"
        r"|distribuicao (de |do )?(lucro|resultado)|destinacao (de |do )?(lucro|resultado)"),
    "bonus": re.compile(r"bonifica"),
    "split": re.compile(r"desdobr|\bsplit\b"),
    "reverse_split": re.compile(r"grupament|\binplit\b|reverse split"),
    "subscription": re.compile(r"subscric"),        # subscricao; never "capital subscrito"
}
_NOT_CASH = re.compile(r"informe de rendimento")          # tax-report notices for JCP: second-order, not the event
_SECOND_ORDER = re.compile(r"fraco|fracao|fracionad|leilao|sobras")
_DATE_NOTICE = re.compile(r"data[- ]?base|data[- ]com\b|data de corte|prazos e orientac|atualiz")
_PROPOSAL = re.compile(r"\bpropo|propost|convoca|submet|submiss")
# "Aprovacao da proposta ..." / "Aprovar proposta da Diretoria ..." states the decision; "... a ser submetida ... para
# aprovacao" does not
_APPROVED = re.compile(r"\baprov(a|ou|ad[ao]s?|acao|ar)\b")
_TO_BE_APPROVED = re.compile(r"submet|submiss|\ba ser\b|para (a )?aprovacao|convoca|propoe|\bpropor\b")
# ipe_class_v2 (audit 2026-10-21, M1)
_TENTATIVE = re.compile(r"\bestud|recomend|possibilidade|\bpossive|intencao|avaliar (a |o )?(proposta|possib)")
_DEBT = re.compile(r"debentur|nota(s)? promissoria|nota(s)? comercia|\bnotes\b|\bbonds?\b|certificados? de recebiveis")
_SHARES = re.compile(r"\bacoes\b|\bacao\b|acionista")
_POLICY = re.compile(r"politica (de |da |do )?(dividend|distribuicao|remuneracao|destinacao|pagamento|proventos)")
_NO_DISTRIBUTION = re.compile(r"\bnao (distribuicao|distribuir|pagamento|pagar|havera|sera|declaracao)|ausencia de "
                              r"(distribuicao|dividend|pagamento)|suspen(sao|der) (d[oa]s? )?(pagamento|distribuicao|"
                              r"dividend)")
_CANCELLED = re.compile(r"(cancelament|revog|desist)\w*\W+(\w+\W+){0,4}?(grupament|desdobr|bonifica|split|dividend|jcp|"
                        r"juros|provento|subscric|distribuicao)|(grupament|desdobr|bonifica|split|dividend|jcp|provento|"
                        r"subscric)\w*\W+(\w+\W+){0,4}?(cancelament|revog|desist)")
DECISION_CATEGORIES = ("fato relevante", "comunicado ao mercado", "aviso aos acionistas")
MINUTES = ("ata", "sumario das decisoes")
DELIBERATIVE_BODIES = ("conselho de administracao", "diretoria")


@dataclass(frozen=True)
class Classification:
    """Topic -> stage of one filing under ``rule_version``; ``excluded`` topics are second-order notices (never an
    event). Empty ``topics`` = the filing is not about a corporate action."""

    rule_version: str
    topics: dict            # topic -> stage
    excluded: dict          # topic -> reason

    @property
    def primary_topic(self) -> str | None:
        for t in TOPICS:
            if t in self.topics:
                return t
        for t in TOPICS:
            if t in self.excluded:
                return t
        return None


def _category_stage(cat: str, typ: str, spe: str) -> str | None:
    """The stage a filing's category / type / species imposes, or None when the category is not classified."""
    if cat == "relatorio proventos":
        return "report"
    if cat == "assembleia":
        return "decision" if spe in MINUTES else "proposal"
    if cat == "reuniao da administracao":
        if typ == "conselho fiscal":
            return "proposal"
        if typ in DELIBERATIVE_BODIES and spe in MINUTES:
            return "decision"
        return None                                   # advisory committees, audit committee: not deliberative
    if cat == "aviso aos acionistas" and typ == "data prevista para a assembleia":
        return "proposal"
    if cat in DECISION_CATEGORIES:
        return "decision"
    if cat.startswith("ato homologatorio"):
        return "decision"
    return None


def classify(f: IPEFiling, rule_version: str | None = None) -> Classification:
    """``ipe_class_v3`` by default (module notes); ``rule_version="ipe_class_v1"`` / ``"ipe_class_v2"`` reproduce the
    earlier rules exactly
    (its stored rows stay; a rule change is a new version, never an edit). Pure and deterministic."""
    v = rule_version or CLASSIFIER_VERSION
    if v not in CLASSIFIER_VERSIONS:
        raise ValueError(f"unknown classifier {v!r}; known {CLASSIFIER_VERSIONS}")
    cat, typ, spe = norm(f.category), norm(f.type), norm(f.species)
    base = _category_stage(cat, typ, spe)
    topics: dict[str, str] = {}
    excluded: dict[str, str] = {}
    if base is None:
        return Classification(v, topics, excluded)
    if base == "report":
        return Classification(v, {"cash": "report"}, excluded)
    items = [norm(i) for i in (f.subject or "").split("||")] or [""]
    head = f"{typ} {spe}".strip()
    for item in items:
        text = f"{head} {item}".strip()
        found = [t for t, rx in _TOPIC_RE.items() if rx.search(text)]
        if v == "ipe_class_v1":
            if "cash" in found and _NOT_CASH.search(text) and not re.search(r"dividend|juros sobre|\bjcp\b", item):
                found.remove("cash")
        elif "cash" in found and _NOT_CASH.search(item):
            found.remove("cash")          # v2: a tax-report notice is never the event, whatever it names
            excluded.setdefault("cash", "tax-report notice (informe de rendimentos)")
        if not found:
            continue
        if _SECOND_ORDER.search(item):
            for t in found:
                excluded.setdefault(t, f"second-order notice ({_SECOND_ORDER.search(item).group(0)})")
            continue
        if v != "ipe_class_v1":
            found = _v2_filter(item, found, excluded)
            if not found:
                continue
        for t in found:
            stage = _stage(v, base, cat, item, t)
            if t not in topics or STAGE_RANK[stage] > STAGE_RANK[topics[t]]:
                topics[t] = stage
    for t in list(excluded):
        if t in topics:
            excluded.pop(t)              # another item of the same filing states the event itself
    return Classification(v, topics, excluded)


def _stage(v: str, base: str, cat: str, item: str, topic: str) -> str:
    if base == "proposal":
        return "proposal"
    if cat == "assembleia":
        return "decision"                # the meeting's minutes: "aprovar a proposta ..." IS the decision
    if _DATE_NOTICE.search(item):
        return "date_notice"
    if v == "ipe_class_v1":
        if _PROPOSAL.search(item) and not (_APPROVED.search(item) and not _TO_BE_APPROVED.search(item)):
            return "proposal"
        return "decision"
    # ipe_class_v2 (audit 2026-10-21, M1): studies / recommendations / intentions are never decisions; a proposal
    # word is a proposal for the share-capital topics; for cash see below
    if _TENTATIVE.search(item):
        return "proposal"
    if _PROPOSAL.search(item):
        # cash: the board approving a proposal of a distribution IS the decision for JCP / interim dividends
        # ("Aprovacao de proposta para pagamento de JCP", Bradesco 2014) - unless it is still to be submitted;
        # share-capital topics (split, bonus, grupamento, subscription) need the meeting: a proposal stays a proposal
        if topic == "cash" and _APPROVED.search(item) and not _TO_BE_APPROVED.search(item) \
                and (v != "ipe_class_v2" or "diretoria" in item):     # v2 (superseded 2026-10-21) required it
            return "decision"
        return "proposal"
    return "decision"


def _v2_filter(item: str, found: list[str], excluded: dict) -> list[str]:
    """ipe_class_v2 item filters (audit M1): debt securities are not a share subscription / distribution; policies,
    "no distribution" notices and cancellations are not events (kept as ``excluded`` with the reason)."""
    out = list(found)
    if _DEBT.search(item) and not _SHARES.search(item):
        for t in ("subscription", "cash"):
            if t in out:
                out.remove(t)
                excluded.setdefault(t, "debt security (debentures / notes), not shares")
    for rx, why in ((_POLICY, "policy document, not an event"), (_NO_DISTRIBUTION, "no distribution"),
                    (_CANCELLED, "cancellation / withdrawal")):
        if out and rx.search(item):
            for t in out:
                excluded.setdefault(t, why)
            return []
    return out
