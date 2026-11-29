"""Taiwan fallback policy PER CAPABILITY (B3.5.6, gate section 9b; decisions D-TW1 / D-TW2 of the Architect).

There is no global "if the official source fails, use Yahoo". Each capability has an exact rule:

=====================  ==========================  ==========================================================
capability             primary                     Yahoo fallback
=====================  ==========================  ==========================================================
daily_bars_history     yahoo (exploratory),        none needed: Yahoo IS the automatic primary for XTAI / ROCO
                       twse_openapi = secondary    (no official history exists). ``twse_openapi`` is only a
                       raw archive for cross-check secondary, never spliced onto Yahoo's basis
reference              twse_openapi (t187ap03_L)   NEVER (Yahoo has no listing date, industry or list of
                                                   companies): a transient failure is a structured WARNING
delisted_membership    none yet (TWSE delisted     NEVER (Yahoo cannot serve it)
                       list not integrated)
corporate_actions      twse_openapi (forward       Yahoo dividends only on a TRANSIENT failure, flagged
                       forecast not integrated)    exploratory, per capability
=====================  ==========================  ==========================================================

When the official call fails, the failure kind decides (``TwseError.kind``):

* ``transient`` (down, unreachable, HTTP 429 / 5xx) - the ONLY kind a fallback may answer, and only for the
  capabilities above that allow it. The result records ``how = "auto: twse_openapi unavailable (<reason>) - Yahoo
  fallback (exploratory)"`` and ``source`` = the provider that REALLY served the data.
* ``refusal`` (401 / 403 / 418 / 451, redirect, challenge page - an access or LICENCE change), ``schema`` (renamed /
  missing / extra field), ``identity`` (unknown code, bad shape), ``integrity`` (empty array, collapsed row count,
  Last-Modified backwards, several dates) - NEVER a fallback: the error propagates, nothing is substituted silently.

TPEx has NO official provider (TPEx OpenAPI: Cloudflare 403, not circumvented; R-TW2): its only price source is Yahoo
``.TWO`` and the broad TPEx universe is BLOCKED (``TPEX_UNIVERSE_BLOCKED``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from lmf_quant.core.errors import ProviderError

OFFICIAL = "twse_openapi"
FALLBACK = "yahoo"
OFFICIAL_VENUES = frozenset({"XTAI"})
TW_VENUES = frozenset({"XTAI", "ROCO"})

TPEX_UNIVERSE_BLOCKED = ("TPEx broad universe BLOCKED: the TPEx OpenAPI answers HTTP 403 (Cloudflare) to programmatic "
                         "clients and was not circumvented (R-TW2 pending); the TWSE ISIN host is not used (terms NOT "
                         "VERIFIED). TPEx listings are registered one by one with Yahoo (.TWO), exploratory.")

# capability -> (official source, may a TRANSIENT failure be answered by Yahoo?, why)
CAPABILITY_POLICY: dict[str, dict] = {
    "daily_bars_history": {"official": None, "primary": FALLBACK, "transient_fallback": False,
                           "why": "no official history exists (STOCK_DAY_ALL has no date parameter): Yahoo is the "
                                  "automatic primary; twse_openapi is the raw secondary archive for cross-check"},
    "daily_bars_archive": {"official": OFFICIAL, "primary": OFFICIAL, "transient_fallback": False,
                           "why": "the archive is OFFICIAL raw bars from its first run on; a missed day is a gap, "
                                  "never filled from Yahoo (different price basis)"},
    "reference": {"official": OFFICIAL, "primary": OFFICIAL, "transient_fallback": False,
                  "why": "Yahoo has no listing date, industry code or company list: a warning, not a substitute"},
    "delisted_membership": {"official": None, "primary": None, "transient_fallback": False,
                            "why": "Yahoo's silence is not a delisting; the TWSE delisted list is not integrated"},
    "corporate_actions": {"official": OFFICIAL, "primary": OFFICIAL, "transient_fallback": True,
                          "why": "Yahoo dividends are an exploratory check, flagged; splits are not events in Yahoo"},
}
NEVER_FALLBACK_KINDS = frozenset({"refusal", "schema", "identity", "integrity"})


@dataclass
class CapabilityResult:
    capability: str
    source: str                      # the provider that REALLY served the data
    value: object
    how: str
    fallback_used: bool = False
    warnings: list[dict] = field(default_factory=list)


def error_kind(exc: Exception) -> str:
    """Failure kind of an official-source error (``TwseError.kind``); anything else is treated as an integrity error
    (never a reason to substitute silently)."""
    return getattr(exc, "kind", "integrity")


def run_capability(capability: str, official: Callable[[], object],
                   fallback: Callable[[], object] | None = None) -> CapabilityResult:
    """Run ``official``; answer with ``fallback`` ONLY for a transient failure of a capability whose policy allows it.

    * the official call succeeds -> ``fallback`` is NOT called;
    * a refusal / schema / identity / integrity error -> re-raised (no fallback, whatever ``fallback`` is);
    * a transient error on a capability that allows no fallback -> a structured WARNING result (``value`` None) for
      ``reference`` - the caller decides - or the error itself for the others;
    * a transient error on a capability that allows it -> the fallback's value with ``fallback_used`` and the reason."""
    if capability not in CAPABILITY_POLICY:
        raise ValueError(f"unknown Taiwan capability {capability!r}")
    policy = CAPABILITY_POLICY[capability]
    try:
        value = official()
    except ProviderError as exc:
        kind = error_kind(exc)
        if kind in NEVER_FALLBACK_KINDS:
            raise
        reason = str(exc).splitlines()[0][:200]
        if not policy["transient_fallback"] or fallback is None:
            if capability == "reference":
                return CapabilityResult(capability, OFFICIAL, None,
                                        f"twse_openapi unavailable ({reason}); no substitute exists for {capability}",
                                        warnings=[{"level": "warning", "code": "tw_reference_unavailable",
                                                   "message": f"twse_openapi unavailable ({reason}): the reference "
                                                              "was not refreshed; Yahoo is never a substitute."}])
            raise
        return CapabilityResult(capability, FALLBACK, fallback(),
                                f"auto: twse_openapi unavailable ({reason}) - Yahoo fallback (exploratory)",
                                fallback_used=True,
                                warnings=[{"level": "warning", "code": "tw_yahoo_fallback",
                                           "message": f"{capability}: twse_openapi unavailable ({reason}); served by "
                                                      "Yahoo (exploratory), flagged."}])
    return CapabilityResult(capability, OFFICIAL, value, "official")
