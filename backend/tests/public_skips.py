"""Versão pública: testes que não rodam neste repositório e o motivo de cada um (nada é apagado em silêncio).

Carregado por ``tests/conftest.py`` (``from tests.public_skips import *``). Três mecanismos, todos com motivo explícito:

1. ``SKIP_MODULES``: módulos inteiros que dependem, já na importação, de uma fixture não incluída. O módulo aparece no
   relatório como SKIPPED (um por módulo), sem ser importado.
2. ``SKIP_TESTS``: testes individuais (node id sem parâmetros) que leem uma fixture não incluída ou afirmam sobre textos
   do registro de licenças, que na versão pública é mínimo (``lmf_quant/data/licensing.py``).
3. Rede de segurança: um teste que falha porque um arquivo de uma fixture NÃO INCLUÍDA (``tests/fixtures/cn``,
   ``coinbase``, ``boj``) não existe é relatado como SKIPPED com o motivo da família. Qualquer outra falha continua falha.

Também define, só para o processo de testes, um User-Agent de teste para os providers que exigem um contato declarado
(na versão pública não há valor padrão: ``LMF_CN_PORTAL_USER_AGENT``, ``LMF_COINBASE_USER_AGENT``,
``LMF_TWSE_USER_AGENT``, ``LMF_CVM_IPE_USER_AGENT``). Nenhum teste fora dos marcados ``network`` faz requisição real.

Define também credenciais de teste (valores fictícios) do Alpaca e do EIA: testes offline resolvem esses providers por
``default_registry().get(...)``, que recusa um provider sem credenciais (``LMF_ALPACA_API_KEY_ID``,
``LMF_ALPACA_API_SECRET_KEY``, ``LMF_EIA_API_KEY``; uma chave real já exportada no ambiente é mantida).

Testes já marcados ``network`` continuam como estão (excluídos por padrão em ``pyproject.toml``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

__all__ = ["pytest_pycollect_makemodule", "pytest_collection_modifyitems", "pytest_runtest_makereport"]

TEST_USER_AGENT = ("asset-lmf/test (lmf-quant public test suite - academic, non-commercial research; "
                   "contact contato@exemplo.org)")
for _var in ("LMF_CN_PORTAL_USER_AGENT", "LMF_COINBASE_USER_AGENT", "LMF_TWSE_USER_AGENT", "LMF_CVM_IPE_USER_AGENT"):
    os.environ[_var] = TEST_USER_AGENT

# Placeholder credentials, same idea: several offline tests resolve the Alpaca / EIA providers through
# ``default_registry().get(...)``, which refuses a provider without credentials ("requires credentials that are not
# configured"). The tests never reach the network (they replace httpx or only inspect the declared capabilities), so any
# value works. ``setdefault``: a real key exported by whoever runs ``-m network`` is kept; a ``.env`` file never matters
# here because an environment variable wins over it.
for _var, _value in (("LMF_ALPACA_API_KEY_ID", "test-key-id"), ("LMF_ALPACA_API_SECRET_KEY", "test-secret"),
                     ("LMF_EIA_API_KEY", "test-key")):
    os.environ.setdefault(_var, _value)

REASON_CN = "fixture cn não incluída: licença das fontes (Tencent, Sina, SSE) sem redistribuição"
REASON_COINBASE = "fixture coinbase não incluída: os termos da Coinbase proíbem compartilhar os dados"
REASON_BOJ = "fixture boj não incluída (decisão do autor)"
REASON_LICENSING = ("registro de licenças mínimo na versão pública: o teste afirma sobre termos/decisões/datas de revisão "
                    "que não fazem parte desta versão")

DENIED_FIXTURES = {"cn": REASON_CN, "coinbase": REASON_COINBASE, "boj": REASON_BOJ}

SKIP_MODULES: dict[str, str] = {
    "tests/unit/test_cn_providers.py": REASON_CN,
    "tests/unit/test_cn_audit_regressions.py": REASON_CN + " (importa as fixtures de test_cn_providers)",
    "tests/unit/test_cn_suspension_adjustment.py": REASON_CN + " (importa as fixtures de test_cn_providers)",
    "tests/integration/test_cn_registration.py": REASON_CN + " (importa as fixtures de test_cn_providers)",
}

SKIP_TESTS: dict[str, str] = {
    # fixture coinbase
    "tests/unit/test_coinbase_public.py::test_real_response_is_parsed_in_coinbase_column_order_at_00_utc": REASON_COINBASE,
    "tests/unit/test_coinbase_public.py::test_fx_close_of_day_d_is_dated_d_plus_one_and_never_before_it_printed":
        REASON_COINBASE,
    # fixture boj
    "tests/unit/test_eurostat_boj_providers.py::test_boj_daily_series_nulls_dropped_and_window_filtered": REASON_BOJ,
    "tests/unit/test_eurostat_boj_providers.py::test_boj_monthly_series_has_period_end": REASON_BOJ,
    "tests/unit/test_eurostat_boj_providers.py::test_boj_errors_are_explicit": REASON_BOJ,
    # registro de licenças mínimo
    "tests/unit/test_licensing.py::test_cvm_ipe_dataset_licence_is_confirmed_and_scoped_to_the_index": REASON_LICENSING,
    "tests/unit/test_licensing.py::test_yahoo_is_accepted_risk_and_others_are_recorded": REASON_LICENSING,
    "tests/unit/test_licensing.py::test_every_entry_states_terms_and_decision": REASON_LICENSING,
    "tests/unit/test_licensing.py::test_b3_company_events_is_blocked_and_never_registered": REASON_LICENSING,
    "tests/unit/test_alpaca.py::test_default_feed_stays_iex_and_sip_is_not_adopted": REASON_LICENSING,
    "tests/unit/test_binance_fx.py::test_catalogue_capability_and_licence": REASON_LICENSING,
    "tests/unit/test_bls_frb_providers.py::test_catalogues_capabilities_and_licences": REASON_LICENSING,
    "tests/unit/test_cftc_provider.py::test_catalogue_pit_metadata_capability_and_licence": REASON_LICENSING,
    "tests/unit/test_cvm_fca.py::test_fca_dataset_licence_is_recorded_separately": REASON_LICENSING,
    "tests/unit/test_ecb_provider.py::test_capabilities_and_licence": REASON_LICENSING,
    "tests/unit/test_eurostat_boj_providers.py::test_eurostat_catalogue_and_licence": REASON_LICENSING,
    "tests/unit/test_eurostat_boj_providers.py::test_boj_spacing_catalogue_and_licence": REASON_LICENSING,
    "tests/unit/test_gleif_provider.py::test_capability_and_licence": REASON_LICENSING,
    "tests/unit/test_nyfed_provider.py::test_catalogue_capability_and_licence": REASON_LICENSING,
    "tests/unit/test_openfigi_provider.py::test_capability_and_licence": REASON_LICENSING,
    "tests/unit/test_twse_openapi.py::test_licence_entries_cite_the_ogdl_and_keep_the_standard_tier": REASON_LICENSING,
    "tests/unit/test_coinbase_public.py::test_licence_records_the_decision_of_2026_10_15": REASON_LICENSING,
    "tests/integration/test_experiment_provenance.py::test_license_summary_never_changes_or_upgrades_a_status":
        REASON_LICENSING,
}

_BACKEND = Path(__file__).resolve().parents[1]
_DENIED_PATH = re.compile(r"/tests/fixtures/(" + "|".join(DENIED_FIXTURES) + r")/")


def _rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(_BACKEND).as_posix()
    except ValueError:
        return Path(path).as_posix()


class _SkippedModule(pytest.Module):
    """A test module that is reported as skipped (with its reason) instead of being imported."""

    public_reason = ""

    def collect(self):
        pytest.skip(self.public_reason, allow_module_level=True)


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    reason = SKIP_MODULES.get(_rel(module_path))
    if reason is None:
        return None
    module = _SkippedModule.from_parent(parent, path=module_path)
    module.public_reason = reason
    return module


def pytest_collection_modifyitems(config, items):
    for item in items:
        reason = SKIP_TESTS.get(item.nodeid.split("[", 1)[0])
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))


def _denied_fixture(exc: BaseException | None) -> str | None:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, FileNotFoundError) and exc.filename:
            m = _DENIED_PATH.search(str(exc.filename).replace("\\", "/"))
            if m:
                return m.group(1)
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None:
        family = _denied_fixture(call.excinfo.value)
        if family is not None:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), (item.location[1] or 0) + 1, f"Skipped: {DENIED_FIXTURES[family]}")
