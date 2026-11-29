"""CVM IPE filing index (``cvm_ipe``; B3.6.4a): download of the yearly index zips of the CVM open-data portal.

Scope and access rules
----------------------
* Dataset licence ``DATASET_LICENSES[("cvm", "ipe_cia_aberta")]`` (ODbL, CONFIRMED 2026-10-17/19): the INDEX only.
  The linked documents (``Link_Download``, PDFs) are outside the licence and are NEVER downloaded here; nothing in
  this module follows a link of a row. A licence record that is not ``permitted`` stops every call.
* URL: ``https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_<year>.zip`` (2003..current year).
  Static files, no API, no key, no account. Serial requests at least ``cvm_ipe_min_interval_seconds`` (>= 4 s) apart,
  an honest User-Agent (``cvm_ipe_user_agent``). Volume: one file per year (about 0.2-2.3 MB).
* A refusal (401/403/418/451, a redirect) or an answer that is not a zip stops the call - no retry, no header or
  route change. 404 = DATA NOT AVAILABLE for that year.
* The file of the current year (and of the previous one, rebuilt after year end - gate 12.11) is rebuilt IN PLACE by
  the CVM: a re-download can differ. Each distinct content is kept by its SHA-256 (``services.fundamentals._store``
  under ``<data_dir>/regulatory/cvm_ipe/``) and recorded in ``fundamental_ingestions``; the index rows are
  append-only (``data.event_knowledge.ingest_index``): a row is never deleted because a later file lacks it.
* ``held_copy``: a copy already on disk (``<data_dir>/cvm_ipe/ipe_cia_aberta_<year>.zip``), read without network -
  the backfill re-uses copies downloaded earlier (their SHA-256 is recorded like a download's).
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from lmf_quant.config import get_settings
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.fundamentals.base import RawFile

CODE = "cvm_ipe"
DATASET = ("cvm", "ipe_cia_aberta")
BASE_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS"
FIRST_YEAR = 2003
REFUSALS = (401, 403, 418, 451)


def ipe_url(year: int) -> str:
    return f"{BASE_URL}/ipe_cia_aberta_{int(year)}.zip"


def require_license() -> dict:
    """The dataset licence record; anything but ``permitted`` stops (DATA NOT AVAILABLE, never a fallback)."""
    from lmf_quant.data.licensing import dataset_license_info

    lic = dataset_license_info(*DATASET)
    if not lic or lic.get("status") != "permitted":
        raise DataUnavailableError("DATA NOT AVAILABLE: the CVM IPE dataset licence is not recorded as permitted "
                                   "(data.licensing.DATASET_LICENSES[('cvm', 'ipe_cia_aberta')]).")
    return lic


class CVMIPEIndexProvider:
    """Fetches yearly IPE index zips (module notes). ``transport`` / ``clock`` / ``sleep`` are injectable for tests."""

    code = CODE

    def __init__(self, data_dir: str | None = None, *, transport=None, clock=time.monotonic, sleep=time.sleep,
                 timeout: float | None = None, user_agent: str | None = None):
        s = get_settings()
        self.held_dir = Path(data_dir or s.data_dir) / CODE
        self.user_agent = (user_agent or s.cvm_ipe_user_agent).strip()
        if not self.user_agent:
            raise ProviderError("cvm_ipe: an honest User-Agent is required (cvm_ipe_user_agent is empty).")
        self.min_interval = float(s.cvm_ipe_min_interval_seconds)
        self._timeout = timeout or max(60.0, s.http_timeout_seconds)
        self._transport = transport
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def held_path(self, year: int) -> Path:
        return self.held_dir / f"ipe_cia_aberta_{int(year)}.zip"

    def held_years(self) -> list[int]:
        """Years with a copy on disk (never downloads)."""
        if not self.held_dir.exists():
            return []
        out = []
        for p in self.held_dir.glob("ipe_cia_aberta_*.zip"):
            tail = p.stem.rsplit("_", 1)[-1]
            if tail.isdigit():
                out.append(int(tail))
        return sorted(out)

    def held_copy(self, year: int) -> RawFile:
        """The copy on disk as a ``RawFile`` (``retrieved_at`` = the file's modification time: when it was obtained,
        recorded as such; the lineage also keeps its SHA-256)."""
        p = self.held_path(year)
        if not p.exists():
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no held copy of the IPE index for {year} ({p}).")
        return RawFile(p.name, p.read_bytes(), f"held copy of {ipe_url(year)}",
                       datetime.fromtimestamp(p.stat().st_mtime, UTC))

    def fetch(self, year: int, *, keep_held: bool = True) -> tuple[RawFile, dict]:
        """GET one yearly zip (module notes). Returns the file and the response headers kept for the lineage
        (``last_modified``, ``etag``, ``content_length``). ``keep_held``: replace the held copy by this content."""
        import httpx

        require_license()
        year = int(year)
        if year < FIRST_YEAR or year > datetime.now(UTC).year:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: the IPE index exists for {FIRST_YEAR}..current year "
                                       f"(asked {year}).")
        url = ipe_url(year)
        with self._lock:
            if self._last is not None:
                wait = self.min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=False) as c:
                    resp = c.get(url, headers={"User-Agent": self.user_agent})
            except httpx.HTTPError as exc:
                raise ProviderError(f"cvm_ipe: request failed ({type(exc).__name__}: {exc}) for {url}. Stopped - not "
                                    "retried.") from exc
            finally:
                self._last = self._clock()
        code = resp.status_code
        if code in REFUSALS or 300 <= code < 400:
            raise ProviderError(f"cvm_ipe: HTTP {code} (refusal / redirect) for {url}. Stopped - not retried, no "
                                "header or route change.")
        if code == 404:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {url} returned HTTP 404.")
        if code != 200:
            raise ProviderError(f"cvm_ipe: unexpected HTTP {code} for {url}. Stopped - not retried.")
        body = resp.content
        if body[:4] != b"PK\x03\x04":
            raise ProviderError(f"cvm_ipe: the answer for {url} is not a zip archive ({len(body)} bytes). Stopped.")
        headers = {"last_modified": resp.headers.get("last-modified"), "etag": resp.headers.get("etag"),
                   "content_length": resp.headers.get("content-length")}
        raw = RawFile(url.rsplit("/", 1)[-1], body, url, datetime.now(UTC))
        if keep_held:
            self.held_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.held_path(year).with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(self.held_path(year))
        return raw, headers
