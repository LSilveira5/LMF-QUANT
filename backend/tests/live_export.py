"""Access to the OPTIONAL private export of the live database used by the B4.1.0a cross-checks.

The export holds real configurations (asset lists, parameters) of stored backtests and experiments, so it is NEVER committed
(.gitignore: ``backend/tests/fixtures/live_*.json``, ``*live_export*``). It is a READ ONLY file kept outside the repository and
mounted when someone wants to run the live cross-checks::

    LMF_LIVE_EXPORT=/path/to/live_hash_records_YYYYMMDD.json uv run pytest -m strategy_research tests/unit

* variable unset: ``live_export()`` skips the calling test with a clear reason (the committed pins still run);
* variable set but the file is missing or is not the expected export: the test FAILS (a mistyped mount must not turn into
  a silent skip that looks like a green cross-check).

What is committed instead is ``tests/fixtures/strategy_registry_pins.json`` (``REGISTRY``): per strategy only the code,
version, hashes and the status of its live registry row.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pytest

LIVE_EXPORT_ENV = "LMF_LIVE_EXPORT"
SKIP_REASON = (f"optional live cross-check: set {LIVE_EXPORT_ENV} to the private READ ONLY export of the live database "
               "(kept outside the repository, never committed) to run it")

_REGISTRY_FILE = Path(__file__).resolve().parent / "fixtures" / "strategy_registry_pins.json"
REGISTRY: dict[str, dict] = json.loads(_REGISTRY_FILE.read_text())["strategies"]


@lru_cache(maxsize=1)
def _load(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        pytest.fail(f"{LIVE_EXPORT_ENV}={path!r} does not point to a readable file (mount the export read-only)", pytrace=False)
    data = json.loads(p.read_text())
    if not isinstance(data, dict) or not {"backtests", "experiments", "strategies"} <= set(data):
        pytest.fail(f"{LIVE_EXPORT_ENV}={path!r} is not a live export (expected keys backtests, experiments, strategies)",
                    pytrace=False)
    return data


def live_export() -> dict:
    """The private export, or skip the calling test when ``LMF_LIVE_EXPORT`` is not set."""
    path = os.environ.get(LIVE_EXPORT_ENV)
    if not path:
        pytest.skip(SKIP_REASON)
    return _load(path)
