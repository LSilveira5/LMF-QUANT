"""B3.7 closure C6 - generic guard of the provider contract.

Every registered provider x every operation of the DataProvider contract: an operation whose capability is NOT
declared raises ``DataUnavailableError`` (DATA NOT AVAILABLE) - no side effect (no network, nothing written to the
provider cache), no fallback, never an empty result. An operation whose capability IS declared must be backed by a real
implementation (no fictitious capability). Fakes show the declared path still works.

``b3_cotahist`` serves ESPECI ex-MARKERS only through its INTERNAL API (``marker_batch`` / ``held_year_frame``): it does
not declare ``CorporateActionsCapability``, so ``fetch_corporate_actions`` must raise like any other non-declaring one.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.base import (
    CorporateActionsCapability,
    DataProvider,
    InstrumentReferenceCapability,
    MarketDataCapability,
    ProviderCapabilities,
    SeriesCapability,
)
from lmf_quant.data.registry import default_registry

D0, D1 = date(2024, 1, 2), date(2024, 1, 5)

# operation -> (capability class, call)
OPS = {
    "fetch_bars": (MarketDataCapability, lambda p: p.fetch_bars("X", Frequency.D1, D0, D1)),
    "fetch_series": (SeriesCapability, lambda p: p.fetch_series("X", D0, D1)),
    "fetch_instrument_reference": (InstrumentReferenceCapability,
                                   lambda p: p.fetch_instrument_reference("TICKER", "X")),
    "fetch_corporate_actions": (CorporateActionsCapability, lambda p: p.fetch_corporate_actions("X", D0, D1)),
}


def _declared(p: DataProvider, op: str) -> bool:
    cap = OPS[op][0]
    # yahoo derives its records from its bars (embedded_corporate_actions): a documented, non-dataset answer
    return p.supports(cap) or (op == "fetch_corporate_actions" and p.embedded_corporate_actions)


def _tree(p: DataProvider) -> dict[str, tuple[int, int]] | None:
    root = getattr(p, "cache_dir", None)
    if root is None:
        return None
    root = Path(root)
    if not root.exists():
        return {}
    return {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in root.rglob("*") if f.is_file()}


@pytest.fixture
def no_network(monkeypatch):
    calls: list[str] = []

    def boom(*a, **k):
        calls.append("network")
        raise RuntimeError("NETWORK-ATTEMPT")
    for name in ("get", "post", "stream", "request"):
        monkeypatch.setattr(httpx, name, boom)
    monkeypatch.setattr(httpx.Client, "send", boom)
    monkeypatch.setattr(httpx.Client, "request", boom)
    return calls


PAIRS = [(p.code, op) for p in default_registry().all() for op in OPS]


@pytest.mark.parametrize("code,op", PAIRS)
def test_undeclared_operation_raises_data_unavailable_without_side_effects(code, op, no_network):
    p = default_registry().get(code)
    if _declared(p, op):
        pytest.skip("declared operation: covered by the implementation / fake tests")
    before = _tree(p)
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        OPS[op][1](p)
    assert no_network == []                       # nothing downloaded
    assert _tree(p) == before                     # nothing written to the provider cache


@pytest.mark.parametrize("code,op", PAIRS)
def test_declared_operation_is_really_implemented(code, op):
    """A declared capability is never fictitious: the provider overrides the operation (base.py's only legitimate
    non-overridden answer is the ``embedded_corporate_actions`` derivation from bars)."""
    p = default_registry().get(code)
    if not _declared(p, op):
        pytest.skip("not declared")
    impl = getattr(type(p), op)
    base = getattr(DataProvider, op)
    embedded = op == "fetch_corporate_actions" and p.embedded_corporate_actions
    assert impl is not base or embedded, f"{code} declares the capability of {op} but does not implement it"


def test_cotahist_markers_are_not_a_contract_operation():
    p = default_registry().get("b3_cotahist")
    assert not p.supports(CorporateActionsCapability) and not p.embedded_corporate_actions
    assert type(p).fetch_corporate_actions is DataProvider.fetch_corporate_actions      # no override of the contract
    assert callable(p.marker_batch) and callable(p.held_year_frame)                     # the internal API stays


# --- declared path with fakes -----------------------------------------------------------------------------------

class _Declaring(DataProvider):
    code, name = "fake_all", "Fake all"
    embedded_corporate_actions = False

    @property
    def capabilities(self):
        return ProviderCapabilities(
            native_frequencies={Frequency.D1: None},
            series=SeriesCapability(supported=True),
            instrument_reference=InstrumentReferenceCapability(supported=True),
            corporate_actions=CorporateActionsCapability(supported=True))

    def fetch_bars(self, provider_symbol, frequency, start, end):
        return pd.DataFrame({"close": [1.0]})

    def fetch_series(self, source_id, start, end):
        return pd.DataFrame({"value": [1.0]})

    def fetch_instrument_reference(self, identifier_type, identifier_value, as_of=None):
        return []

    def fetch_corporate_actions(self, provider_symbol, start, end):
        return "batch"


class _Silent(DataProvider):
    code, name = "fake_none", "Fake none"

    @property
    def capabilities(self):
        return ProviderCapabilities()


@pytest.mark.parametrize("op", list(OPS))
def test_declared_operations_work_on_a_fake(op):
    assert OPS[op][1](_Declaring()) is not None


@pytest.mark.parametrize("op", list(OPS))
def test_nothing_declared_raises_on_a_fake(op):
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        OPS[op][1](_Silent())
