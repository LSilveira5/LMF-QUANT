"""Situação de licença de cada fonte de dados: registro MÍNIMO da versão pública.

Este módulo guarda só o que o código lê para funcionar: a situação (``status``) de cada código de provider e, onde o
código precisa, a data da política (``decided``), a situação por feed (``feeds``) e a licença declarada de dois datasets
da CVM. Não há aqui texto de termos de uso, decisões, pessoas nem contatos. Antes de usar uma fonte, leia os termos
dela: a situação abaixo descreve como a plataforma trata a fonte, não é uma autorização.

``status``:

* ``permitted``: licença aberta / domínio público para o uso previsto;
* ``academic_use_assumed``: termos de "uso pessoal"; uso acadêmico presumido, sem confirmação escrita;
* ``per_series``: depende de cada série (rótulos de copyright do FRED);
* ``not_reviewed``: termos não revisados;
* ``user_supplied``: os direitos são os do arquivo enviado pelo usuário;
* ``not_licensed_institutional``: os termos não permitem o uso; mantido só para reprodutibilidade (resultado EXPLORATÓRIO);
* ``accepted_risk_internal``: termos restritivos; fonte usada como EXPLORATÓRIA, sem redistribuição de dados brutos
  (todo resultado que usa suas barras é marcado EXPLORATORY em ``data/data_tier.py``);
* ``sandbox_only``: só o ambiente de testes do provider;
* ``blocked``: nenhum uso automatizado; ``data.registry.ProviderRegistry`` recusa registrar um provider com esse código.
"""

from __future__ import annotations

POLICY_DATE = "2026-10-09"   # data da política de fontes exploratórias (status accepted_risk_internal)
# statuses whose bars make a result EXPLORATORY (data/data_tier.py)
EXPLORATORY_STATUSES = frozenset({"accepted_risk_internal", "not_licensed_institutional"})

PROVIDER_LICENSES: dict[str, dict] = {
    "yahoo": {"status": "accepted_risk_internal"},
    "tencent": {"status": "accepted_risk_internal", "decided": "2026-10-11"},
    "sina": {"status": "accepted_risk_internal", "decided": "2026-10-11"},
    "coinbase_public": {"status": "accepted_risk_internal", "decided": "2026-10-15"},
    "sse_reference": {"status": "academic_use_assumed"},
    "twse_openapi": {"status": "permitted"},
    "b3_cotahist": {"status": "academic_use_assumed"},
    # a feed whose state starts with "BLOCKED" is refused by the Alpaca provider (data/providers/alpaca.py)
    "alpaca": {"status": "academic_use_assumed", "feeds": {"iex": "in use", "sip": "BLOCKED"}},
    "binance_public": {"status": "academic_use_assumed"},
    "eia": {"status": "permitted"},
    "tesouro_direto": {"status": "permitted"},
    "sec": {"status": "permitted"},
    "b3_company_events": {"status": "blocked"},
    "cvm": {"status": "permitted"},
    "cvm_funds": {"status": "permitted"},
    "ons": {"status": "permitted"},
    "aneel": {"status": "permitted"},
    "bcb": {"status": "not_reviewed"},
    "us_treasury": {"status": "not_reviewed"},
    "fred": {"status": "per_series"},
    "nefin": {"status": "not_reviewed"},
    "french": {"status": "not_reviewed"},
    "ecb": {"status": "permitted"},
    "nyfed": {"status": "permitted"},
    "cftc": {"status": "permitted"},
    "gleif": {"status": "permitted"},
    "eurostat": {"status": "permitted"},
    "boj": {"status": "permitted"},
    "openfigi": {"status": "permitted"},
    "binance_fx": {"status": "academic_use_assumed"},
    "bls": {"status": "permitted"},
    "frb": {"status": "permitted"},
    "csv": {"status": "user_supplied", "checked": "2026-09-24", "terms": "rights are those of the uploaded file's source"},
    "model": {"status": "permitted"},
}


# Dataset-level licences read by the CVM ingestions (services/fundamentals.py, data/providers/cvm_ipe.py): only
# ``permitted`` lets them run; ``license`` and ``source`` are printed by the FCA ingestion.
_ODBL = "Licença Aberta para Bases de Dados (ODbL) do Open Data Commons"
DATASET_LICENSES: dict[tuple[str, str], dict] = {
    ("cvm", "fca_cia_aberta"): {"status": "permitted", "license": _ODBL,
                                "source": "https://dados.cvm.gov.br/dataset/cia_aberta-doc-fca"},
    ("cvm", "ipe_cia_aberta"): {"status": "permitted", "license": _ODBL,
                                "source": "https://dados.cvm.gov.br/dataset/cia_aberta-doc-ipe"},
}


def dataset_license_info(provider_code: str, dataset: str) -> dict | None:
    """The licence recorded for one dataset of a provider (None when that dataset is not in the table)."""
    info = DATASET_LICENSES.get((provider_code, dataset))
    return dict(info) if info else None


def license_info(provider_code: str | None) -> dict | None:
    if provider_code is None:
        return None
    info = PROVIDER_LICENSES.get(provider_code)
    return dict(info) if info else None


def is_not_licensed(provider_code: str | None) -> bool:
    """Status ``not_licensed_institutional``."""
    info = PROVIDER_LICENSES.get(provider_code or "")
    return bool(info) and info["status"] == "not_licensed_institutional"


def is_accepted_risk(provider_code: str | None) -> bool:
    """Status ``accepted_risk_internal``."""
    info = PROVIDER_LICENSES.get(provider_code or "")
    return bool(info) and info["status"] == "accepted_risk_internal"


def is_blocked(provider_code: str | None) -> bool:
    """Any automated use of this provider code is blocked (status ``blocked``)."""
    info = PROVIDER_LICENSES.get(provider_code or "")
    return bool(info) and info["status"] == "blocked"


def is_exploratory_source(provider_code: str | None) -> bool:
    """Bars of this provider make a result EXPLORATORY (either status of ``EXPLORATORY_STATUSES``)."""
    info = PROVIDER_LICENSES.get(provider_code or "")
    return bool(info) and info["status"] in EXPLORATORY_STATUSES
