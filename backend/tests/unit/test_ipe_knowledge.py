"""B3.6.4a - CVM IPE index parsing, versioned classification and the matching of filings to events (no network,
no database). Golden dates are the real ones of the gate (section 12.5 / 12.11); protocols are synthetic."""

from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.data import event_knowledge as ek
from lmf_quant.data import ipe
from tests import ipe_files as F


def parsed(rows, year=2026):
    return ipe.parse_zip(F.ipe_zip(year, rows).content, f"ipe_cia_aberta_{year}.zip")


def cands(rows, code: str) -> list[ek.Candidate]:
    """Candidates of one CVM code as ``issuer_candidates`` builds them (pure twin ``build_candidates``)."""
    return ek.build_candidates([(i, f) for i, f in enumerate(parsed(rows).filings) if f.cvm_code == code])


ALL = F.rows_2018() + F.rows_2024() + F.rows_2026()


# --- parsing

def test_parse_real_layout_cp1252_keys_and_dirty_fields():
    p = parsed(F.rows_2026())
    assert p.year == 2026 and p.report["parsed"] == len(F.rows_2026()) and p.report["rejected"] == {}
    bb = next(f for f in p.filings if f.num_protocolo == 9_200_020)
    assert (bb.cvm_code, bb.cnpj_digits, bb.company_name) == ("1023", "00000000000191", "BANCO DO BRASIL S.A.")
    assert bb.delivered_on == date(2026, 2, 11) and bb.presentation_type == "AP" and bb.version == 1
    foreign = [f for f in p.filings if f.cvm_code == "900003"]
    assert len(foreign) == 2 and foreign[0].cnpj_digits == ipe.SHARED_CNPJ      # duplicate row kept by the parser
    sat = next(f for f in p.filings if f.num_protocolo == 9_200_040)
    assert sat.delivered_on.weekday() == 5 and sat.reference_date == date(3036, 3, 20)
    assert p.report["weekend_deliveries"] >= 1 and p.report["reference_date_unreadable_or_after_delivery"] >= 1
    assert "PETRÓLEO" in next(f for f in p.filings if f.cvm_code == "9512").company_name     # cp1252 decoded


def test_empty_version_is_none_and_refiling_detected():
    old = next(f for f in parsed(F.rows_2018(), 2018).filings if f.num_protocolo == 7_100_004)
    assert old.version is None and old.presentation_type == "RE" and ipe.is_refiling(old)
    v2 = next(f for f in parsed(F.rows_2026()).filings if f.num_protocolo == 9_200_003)
    assert v2.version == 2 and ipe.is_refiling(v2)


def test_layout_change_and_bad_rows():
    with pytest.raises(ValueError, match="layout"):
        ipe.parse_csv(b"A;B\r\n1;2\r\n")
    bad = F.row(F.TEST, "2026-01-05", F.FR, "Dividendos", num=1)
    bad["Link_Download"] = "https://example.invalid/no-protocol"
    p = ipe.parse_zip(F.ipe_zip(2026, [bad, F.row(F.TEST, "not-a-date", F.FR, num=2)]).content)
    assert p.filings == [] and p.report["rejected"] == {"no numProtocolo in Link_Download": 1,
                                                        "unreadable Data_Entrega": 1}
    with pytest.raises(ValueError, match="exactly one member"):
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("a.csv", b"x")
            z.writestr("ipe_cia_aberta_2026.csv", F.csv_bytes([]))
        ipe.parse_zip(buf.getvalue())


# --- classification (ipe_class_v1)

@pytest.mark.parametrize("num,topics,excluded", [
    (9_100_001, {"split": "proposal"}, {}),                    # AGE convocation
    (9_100_002, {"split": "proposal"}, {}),                    # management proposal
    (9_100_010, {"split": "decision"}, {}),                    # FR "Decisao AGE"
    (9_100_020, {"split": "date_notice"}, {}),                 # record-date notice
    (9_100_030, {}, {}),                                       # managers' remuneration: not a cash topic
    (9_200_002, {"cash": "report"}, {}),                       # Relatorio Proventos
    (9_200_012, {}, {"bonus": "second-order notice (leilao)"}),
    (9_200_041, {"cash": "proposal"}, {}),                     # AGO proposal
    (9_200_042, {"cash": "decision"}, {}),                     # AGO minutes
    (9_200_043, {}, {}),                                       # results release: category not classified
    (7_100_003, {"split": "decision"}, {}),                    # regulator's ratification
    (7_100_002, {"split": "date_notice"}, {}),                 # "prazos e orientacoes"
    (7_100_004, {"cash": "decision"}, {}),                     # "Aprovar proposta da Diretoria ..."
])
def test_classification(num, topics, excluded):
    f = next(f for y, rows in ((2018, F.rows_2018()), (2024, F.rows_2024()), (2026, F.rows_2026()))
             for f in parsed(rows, y).filings if f.num_protocolo == num)
    c = ipe.classify(f)
    assert (c.topics, c.excluded, c.rule_version) == (topics, excluded, "ipe_class_v3")


def test_board_item_proposing_to_the_meeting_is_a_proposal_and_capital_subscrito_is_no_subscription():
    f = ipe.parse_zip(F.ipe_zip(2018, [F.row(F.TEST, "2018-02-27", "Reunião da Administração",
                                             "Distribuição de Dividendos/Juros sobre Capital Próprio||Proposta de "
                                             "aumento de capital com bonificação de ações", num=1, **F.RCA),
                                       F.row(F.TEST, "2025-02-05", "Reunião da Administração",
                                             "Elevar o capital social subscrito e integralizado", num=2,
                                             **F.RCA)]).content).filings
    assert ipe.classify(f[0]).topics == {"cash": "decision", "bonus": "proposal"}
    assert ipe.classify(f[1]).topics == {}


# --- matching (knowledge_v1)

def test_golden_petr_itub_wege_style_same_day_decisions():
    m = ek.match_event(date(2026, 8, 24), ("cash",), cands(ALL, "9512"))       # PETR4, data-com 08-21
    assert (m.knowledge_date, m.decision.num_protocolo, m.confidence, m.ambiguous) == \
        (date(2026, 8, 6), 9_200_001, "window", False)
    m = ek.match_event(date(2026, 6, 19), ("cash",), cands(ALL, "19348"))      # ITUB4 JCP 2Q26
    assert m.knowledge_date == date(2026, 5, 28) and not m.ambiguous
    assert m.excluded == 0                                    # the auction notice is a bonus topic, not cash
    m = ek.match_event(date(2026, 6, 19), ("split", "bonus"), cands(ALL, "19348"))
    assert m.knowledge_date is None and m.excluded == 1      # fractions / auction: never an event


def test_bbas_two_announcements_eight_days_apart_take_the_later_conservatively():
    c = cands(ALL, "1023")
    first = ek.match_event(date(2026, 2, 24), ("cash",), c)     # true decision filed 02-11 (approvedOn 02-10)
    second = ek.match_event(date(2026, 3, 3), ("cash",), c)     # true decision filed 02-19
    assert first.ambiguous and first.clusters == 2 and first.knowledge_date == date(2026, 2, 19)
    assert first.knowledge_date >= date(2026, 2, 11)            # never earlier than the event's own decision
    assert second.knowledge_date == date(2026, 2, 19)
    assert {x["num_protocolo"] for x in first.matches} >= {9_200_020, 9_200_022}
    # the v2 re-filing of the RP belongs to the 02-19 cluster, never a cluster of its own
    assert next(x for x in first.matches if x["num_protocolo"] == 9_200_023)["cluster"] == 1


def test_bbas_split_decision_not_the_proposal():
    m = ek.match_event(date(2024, 4, 16), ("split", "bonus"), cands(ALL, "1023"))
    assert m.knowledge_date == date(2024, 2, 5) and m.decision.num_protocolo == 9_100_010
    assert m.announcement_bound == date(2024, 1, 3) and not m.ambiguous
    assert {x["stage"] for x in m.matches} == {"proposal", "decision", "date_notice"}


def test_itub_2018_text_era_takes_the_ratification_cluster():
    m = ek.match_event(date(2018, 11, 21), ("split", "bonus"), cands(ALL, "19348"))
    assert m.knowledge_date == date(2018, 11, 1) and m.ambiguous and m.confidence == "text"
    assert m.announcement_bound == date(2018, 8, 6)


def test_weekend_delivery_proposal_only_and_window_limits():
    c = cands(ALL, "99001")
    assert ek.match_event(date(2026, 9, 21), ("cash",), c).knowledge_date == date(2026, 9, 12)    # a Saturday
    po = ek.match_event(date(2026, 3, 10), ("cash",), c)
    assert po.knowledge_date is None and po.proposal_only and po.announcement_bound == date(2026, 3, 2)
    # the AGO minutes of 03-30 are 61 days before an ex on 05-30: outside the cash window
    assert ek.match_event(date(2026, 5, 30), ("cash",), c).knowledge_date is None
    assert ek.match_event(date(2026, 5, 29), ("cash",), c).knowledge_date == date(2026, 3, 30)
    # a filing delivered ON the ex-date is not knowledge before it
    assert ek.match_event(date(2026, 3, 30), ("cash",), c).knowledge_date is None


def test_text_only_rule_ignores_reports():
    rp_only = [F.row(F.TEST, "2026-04-01", F.RP, num=1)]
    c = cands(rp_only, "99001")
    assert ek.match_event(date(2026, 4, 10), ("cash",), c).knowledge_date == date(2026, 4, 1)
    assert ek.match_event(date(2026, 4, 10), ("cash",), c, use_reports=False).knowledge_date is None


def test_event_topics():
    assert ek.event_topics("cash_dividend", "jcp") == (("cash",), False)
    assert ek.event_topics("other", "bonus_or_split") == (("split", "bonus"), False)
    assert ek.event_topics("other", "unknown") == (ipe.TOPICS, True)
    assert ek.event_topics("reverse_split", None) == (("reverse_split",), False)
    assert ek.event_topics("spin_off", None) == ((), False)


def test_knowledge_never_after_ex_and_never_before_its_anchor():
    """Property over every ex-date of 2026 for every issuer of the fixture."""
    from datetime import timedelta
    for code in ("1023", "9512", "19348", "99001"):
        c = cands(ALL, code)
        d = date(2026, 1, 1)
        while d < date(2026, 12, 31):
            for topics in (("cash",), ("split", "bonus")):
                m = ek.match_event(d, topics, c)
                if m.knowledge_date is not None:
                    assert m.knowledge_date < d and m.decision.delivered_on == m.knowledge_date
                    assert m.announcement_bound <= m.knowledge_date
                    assert m.knowledge_date >= d - timedelta(days=max(ek.WINDOW_DAYS[t] for t in topics))
            d += timedelta(days=1)


# --- audit 2026-10-21 regressions (each failed under knowledge_v1 / ipe_class_v1)

def _c(i, d, cat, stage, topic, refiling=False, typed=frozenset()):
    return ek.Candidate(i, i, "1", d, cat, None, {topic: stage}, {}, refiling, typed)


def test_auditor_repro_h1_refiling_without_original_is_its_own_filing():
    """The auditor's repro (internal development repro script, not included), verbatim candidates: CSAN3 ex 2021-05-06."""
    c1 = [_c(1, date(2021, 3, 31), "Reuniao", "decision", "split"),
          _c(2, date(2021, 4, 30), "Fato Relevante", "decision", "split", refiling=True)]
    m = ek.match_event(date(2021, 5, 6), ("split", "bonus"), c1)
    assert m.knowledge_date == date(2021, 4, 30) and m.decision.id == 2


def test_auditor_repro_h2_late_minutes_never_pull_the_next_fr_earlier():
    """The auditor's repro, verbatim candidates: BBAS3 JCP 1T24 ex 2024-03-12 -> its own FR 2024-02-23."""
    c2 = [_c(3, date(2024, 2, 8), "Fato Relevante", "decision", "cash"),
          _c(4, date(2024, 2, 20), "Reuniao", "decision", "cash"),
          _c(5, date(2024, 2, 23), "Fato Relevante", "decision", "cash")]
    m = ek.match_event(date(2024, 3, 12), ("cash",), c2)
    assert m.knowledge_date == date(2024, 2, 23) and m.decision.id == 5 and m.ambiguous


def test_csan3_2021_split_and_dividend_take_the_decision_of_04_30():
    c = cands(F.rows_2021_csan(), "19836")
    rca = next(x for x in c if x.num_protocolo == 8_300_002)
    assert rca.demoted == ("cash", "split") and rca.topics == {"cash": "proposal", "split": "proposal"}
    for topics in (("split", "bonus"), ("cash",)):
        m = ek.match_event(date(2021, 5, 6), topics, c)
        assert m.knowledge_date == date(2021, 4, 30), topics
        assert m.announcement_bound == date(2021, 3, 31)
    split = ek.match_event(date(2021, 5, 6), ("split", "bonus"), c)
    assert split.decision.num_protocolo == 8_300_005 and not split.minutes_only
    assert any(x.get("demoted") for x in split.matches)


def test_bbas3_jcp_1t24_gets_its_own_fr_with_and_without_prior_ex():
    c = cands(F.rows_2024_bbas_feb(), "1023")
    late = next(x for x in c if x.num_protocolo == 9_100_042)
    assert late.kind == "secondary" and late.meeting_date == date(2024, 2, 7)
    for prior in (None, date(2024, 2, 22)):
        m = ek.match_event(date(2024, 3, 12), ("cash",), c, prior_ex=prior)
        assert m.knowledge_date == date(2024, 2, 23) and m.decision.num_protocolo == 9_100_044
    m = ek.match_event(date(2024, 3, 12), ("cash",), c, prior_ex=date(2024, 2, 22))
    assert m.ignored == {"minutes_before_prior_ex": 1}
    assert next(x for x in m.matches if x["num_protocolo"] == 9_100_042)["ignored"] == "minutes_before_prior_ex"
    # the 4T23 event (ex 2024-02-22) keeps its FR of 02-08
    assert ek.match_event(date(2024, 2, 22), ("cash",), c).knowledge_date == date(2024, 2, 8)


def test_a_refiling_with_its_original_in_the_index_is_not_an_anchor():
    rows = [F.row(F.TEST, "2026-04-01", F.FR, "Pagamento de dividendos", num=1, ref="2026-04-01"),
            F.row(F.TEST, "2026-04-20", F.FR, "Pagamento de dividendos", num=2, ref="2026-04-01", pres=F.RE,
                  version="2")]
    c = cands(rows, "99001")
    assert [x.has_original for x in c] == [False, True]
    m = ek.match_event(date(2026, 5, 10), ("cash",), c)
    assert m.knowledge_date == date(2026, 4, 1) and m.clusters == 1
    assert m.ignored == {"refiling_with_original": 1}
    # the same re-filing WITHOUT its original (index keeps only the latest version): its delivery is the evidence
    m2 = ek.match_event(date(2026, 5, 10), ("cash",), cands(rows[1:], "99001"))
    assert m2.knowledge_date == date(2026, 4, 20)


def test_primary_clusters_do_not_chain():
    c = [_c(1, date(2026, 1, 5), "Fato Relevante", "decision", "cash"),
         _c(2, date(2026, 1, 8), "Fato Relevante", "decision", "cash"),
         _c(3, date(2026, 1, 11), "Fato Relevante", "decision", "cash")]
    m = ek.match_event(date(2026, 2, 1), ("cash",), c)
    assert m.clusters == 2 and m.knowledge_date == date(2026, 1, 11)      # v1 chained all three into 01-05


@pytest.mark.parametrize("subject", F.M1_SUBJECTS)
def test_m1_phrases_are_never_decisions(subject):
    f = parsed([F.row(F.TEST, "2026-04-01", F.FR, subject, num=1)]).filings[0]
    c = ipe.classify(f)
    assert "decision" not in c.topics.values(), (subject, c)
    assert c.rule_version == "ipe_class_v3"


def test_v1_rule_is_frozen_for_reproduction():
    f = parsed([F.row(F.TEST, "2026-04-01", F.FR, "Conselho aprova proposta de grupamento", num=1)]).filings[0]
    assert ipe.classify(f, "ipe_class_v1").topics == {"reverse_split": "decision"}
    assert ipe.classify(f).topics == {"reverse_split": "proposal"}
    with pytest.raises(ValueError, match="unknown classifier"):
        ipe.classify(f, "ipe_class_v9")


def test_prior_ex_dates_by_compatible_topic():
    from types import SimpleNamespace as N
    rows = [N(id=1, asset_id=7, ex_date=date(2024, 2, 22), action_type="other", subtype="unknown",
              status="implemented"),
            N(id=2, asset_id=7, ex_date=date(2024, 3, 12), action_type="cash_dividend", subtype=None,
              status="implemented"),
            N(id=3, asset_id=7, ex_date=date(2024, 4, 16), action_type="split", subtype=None, status="implemented"),
            N(id=4, asset_id=7, ex_date=date(2024, 3, 1), action_type="cash_dividend", subtype=None,
              status="cancelled")]
    p = ek.prior_ex_dates(rows)
    assert p[2] == date(2024, 2, 22) and p[3] == date(2024, 2, 22) and p[1] is None and 4 not in p


def test_unknown_marker_clusters_per_topic():
    """BBAS3 EX marker ex 2024-02-22 (any topic): the split FR of 02-05 must not absorb the cash FR of 02-08."""
    c = [ek.Candidate(1, 1, "1", date(2024, 2, 5), "Fato Relevante", None, {"split": "decision"}, {}, False),
         ek.Candidate(2, 2, "1", date(2024, 2, 8), "Fato Relevante", None, {"cash": "decision"}, {}, False)]
    m = ek.match_event(date(2024, 2, 22), ipe.TOPICS, c)
    assert m.clusters == 2 and m.knowledge_date == date(2024, 2, 8) and m.decision.id == 2


def test_cash_approval_of_a_proposal_is_the_decision_v3_not_v2():
    """Bradesco 2014 ("Aprovacao de proposta para pagamento de JCP"): ipe_class_v2 made it a proposal, so an OLDER
    announcement was chosen (look-ahead); v3 restores the decision."""
    f = parsed([F.row(F.TEST, "2014-02-10", F.FR, "Aprovação de proposta para pagamento de juros sobre o capital "
                                                  "próprio complementares", num=1)]).filings[0]
    assert ipe.classify(f).topics == {"cash": "decision"}
    assert ipe.classify(f, "ipe_class_v2").topics == {"cash": "proposal"}
    older = F.row(F.TEST, "2014-01-17", F.COM, "Pagamento de juros sobre o capital próprio mensais", num=2)
    rows = [older, F.row(F.TEST, "2014-02-10", F.FR, "Aprovação de proposta para pagamento de juros sobre o capital "
                                                     "próprio complementares", num=1)]
    assert ek.match_event(date(2014, 2, 11), ("cash",), cands(rows, "99001")).knowledge_date == date(2014, 2, 10)


def test_later_primary_proposal_is_flagged():
    c = [ek.Candidate(1, 1, "1", date(2026, 3, 2), "Fato Relevante", None, {"split": "decision"}, {}, False),
         ek.Candidate(2, 2, "1", date(2026, 3, 20), "Fato Relevante", None, {"split": "proposal"}, {}, False)]
    m = ek.match_event(date(2026, 4, 30), ("split", "bonus"), c)
    assert m.knowledge_date == date(2026, 3, 2) and m.later_proposal


def test_bbdc4_2015_misspelt_decision_never_takes_an_older_announcement():
    """Precision check 2026-10-22 (live BBDC4, ex 2015-02-10): the decision FR of 02-09 spells "divendos" (no topic);
    the primary proposal of 01-29 follows the monthly-JCP notice of 01-16 -> the older notice is NOT the knowledge."""
    from types import SimpleNamespace as N
    rows = [F.row(F.TEST, "2015-01-16", F.COM, "Pagamento de juros sobre o capital próprio mensais", num=1),
            F.row(F.TEST, "2015-01-29", F.FR, "Proposta a ser submetida ao Conselho de Administração para pagamento "
                                              "de dividendos.", num=2),
            F.row(F.TEST, "2015-02-09", F.FR, "Aprovação pelo Conselho de Administração da proposta da Diretoria para "
                                              "pagamento de divendos.", num=3)]
    c = cands(rows, "99001")
    m = ek.match_event(date(2015, 2, 10), ("cash",), c)
    assert m.knowledge_date == date(2015, 1, 16) and m.later_proposal
    row = N(id=1, provider_id=1, event_key="e", record_hash="0" * 64, ex_date=date(2015, 2, 10),
            action_type="cash_dividend", subtype="dividend", announcement_date=None)
    asset = N(id=1, exchange="BVMF", calendar="BVMF")
    iss = ek.Issuer("12345678000195", frozenset({"99001"}), "fca_ticker", "")
    rec = ek.knowledge_for(row, asset, "b3_cotahist", ek.Sessions(), issuer=iss, candidates=c)
    assert rec.knowledge_basis == "ex_bar_open" and rec.usable_from == date(2015, 2, 10)
    assert {"later_primary_proposal", "ipe_unmatched"} <= set(rec.flags)
    assert rec.detail["discarded_announcement"] == "2015-01-16"
