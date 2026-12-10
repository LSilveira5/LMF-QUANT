"""B4.4 U6: the ownership decision of EVERY endpoint (jwt mode). Contract: docs/contracts/b44_org.md section 4.

Each route (method + path template) has one policy:

* ``PUBLIC``       - no token (only ``GET /health``; enforced by ``api.auth.AuthMiddleware``);
* ``SHARED_READ``  - any account: reference data (market data, instruments, curves, series, fundamentals, the strategy
                     registry) and pure computations. Downloads a computation triggers from the configured providers are
                     allowed (the data does not come from the user);
* ``ADMIN``        - writes to shared reference data (imports, registrations, syncs): the admin claim only (403);
* ``OWNER_SCOPED`` - any account; the rows it reads through the ORM are the account's own and the rows it creates belong to
                     it (``database.ownership``): lists, creates, endpoints taking object ids in the body;
* ``owned(resource, param)`` - the object named by the path parameter must be visible to the account, else 404 (the same
                     body whether it does not exist or belongs to another account) before the handler runs.

``enforce`` is installed as an app-level dependency in jwt mode only. A route without a policy makes ``create_app`` refuse
to start in jwt mode (``missing_policies``) and answers 403 if it is ever reached; ``tests/integration/test_b44_auth.py``
enumerates the router table. New endpoints declare their policy with ``declare`` at import time of their router module (or
in ``ROUTE_POLICIES`` below).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.api.auth import principal_of
from lmf_quant.core.errors import LMFError, NotFoundError
from lmf_quant.database.session import get_session

log = logging.getLogger("lmf_quant.api.policy")


class ForbiddenError(LMFError):
    """HTTP 403: the account may not do this (admin-only write, admin-only job kind, endpoint without a decision)."""


class UnauthorizedError(LMFError):
    """HTTP 401 raised past the middleware (no principal on a protected route: never expected, fail closed)."""


@dataclass(frozen=True)
class Policy:
    kind: str                    # public | shared | admin | admin_unless | owner | owned
    resource: str | None = None
    param: str | None = None

    def __str__(self) -> str:
        if self.kind == "admin_unless":
            return f"admin_unless:{self.param}"
        if self.kind == "admin" and self.param == OPEN_REGISTRATION:
            return "admin_or_open"
        return self.kind if self.kind != "owned" else f"owned:{self.resource}:{self.param}"


OPEN_REGISTRATION = "open_registration"
FALSE_VALUES = frozenset({"false", "0", "f", "n", "no", "off"})      # what FastAPI parses as a false bool
PUBLIC = Policy("public")
SHARED_READ = Policy("shared")
ADMIN = Policy("admin")
# v2.0: admin only, unless the deployment opens asset registration to every account (LMF_OPEN_ASSET_REGISTRATION=true;
# off by default). Only for registering an asset and downloading its prices from the configured providers: the data does
# not come from the user, and what is registered is shared with everyone.
ADMIN_OR_OPEN = Policy("admin", None, OPEN_REGISTRATION)


def registration_open() -> bool:
    from lmf_quant.config.settings import get_settings

    return bool(get_settings().open_asset_registration)
OWNER_SCOPED = Policy("owner")


def admin_unless_false(query_param: str) -> Policy:
    """Admin only, unless the boolean query parameter ``query_param`` is false (audit L4: ``GET /assets/{s}/crosscheck``
    downloads and stores every source of the asset unless ``download=false``; the read-only form stays open to everyone)."""
    return Policy("admin_unless", None, query_param)


def owned(resource: str, param: str) -> Policy:
    if resource not in RESOURCES:
        raise ValueError(f"unknown owned resource {resource!r}; known: {sorted(RESOURCES)}")
    return Policy("owned", resource, param)


# --- resources: (label of the 404, visibility check under the ownership scope) ---------------------------------------

def _uuid(v: str):
    try:
        return uuid.UUID(str(v))
    except ValueError:
        return None


BIGINT_MIN, BIGINT_MAX = -(2 ** 63), 2 ** 63 - 1


def _int(v: str):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _exists_by_id(model_name: str, parse):
    def check(session: Session, value: str, _params: dict) -> bool | None:
        from lmf_quant.database import models

        key = parse(value)
        if key is None:
            return None              # not an id at all: the handler's own validation answers (422)
        if isinstance(key, int) and not BIGINT_MIN <= key <= BIGINT_MAX:
            return False             # audit L2: beyond bigint no row can have it -> 404, never a database error (500)
        model = getattr(models, model_name)
        return session.scalar(select(model.id).where(model.id == key).limit(1)) is not None
    return check


def _strategy_definition(session: Session, value: str, _params: dict) -> bool | None:
    from lmf_quant.database.models import StrategyDefinition

    return session.scalar(select(StrategyDefinition.id).where(StrategyDefinition.key == value).limit(1)) is not None


def _dataset_snapshot(session: Session, value: str, _params: dict) -> bool | None:
    from lmf_quant.database.models import Experiment

    # a content-addressed snapshot is visible to an account that has an experiment using it
    return session.scalar(select(Experiment.id).where(Experiment.dataset_snapshot_id == value).limit(1)) is not None


def _org_object(session: Session, value: str, params: dict) -> bool | None:
    from lmf_quant.services.org import object_visible

    return object_visible(session, params.get("object_type"), value)


RESOURCES = {
    "backtest": ("Backtest {} not found", _exists_by_id("Backtest", _uuid)),
    "research_run": ("Research run {} not found", _exists_by_id("ResearchRun", _uuid)),
    "experiment": ("Experiment {} not found", _exists_by_id("Experiment", _uuid)),
    "job": ("Job {} not found", _exists_by_id("Job", _uuid)),
    "paper_account": ("Paper account {} not found", _exists_by_id("PaperAccount", _uuid)),
    "strategy_definition": ("Strategy '{}' not found in the library.", _strategy_definition),
    "project": ("Project {} not found", _exists_by_id("OrgProject", _int)),
    "note": ("Note {} not found", _exists_by_id("OrgNote", _int)),
    "covenant": ("Covenant {} not found", _exists_by_id("Covenant", _int)),
    "dataset_snapshot": ("Dataset snapshot {} not found", _dataset_snapshot),
    "org_object": ("Object {} not found", _org_object),
}


# --- the route table ---------------------------------------------------------------------------------------------------
# "METHOD path policy" - policy: public | shared | admin | owner | owned:<resource>:<path param>

ROUTE_POLICIES_TEXT = """
GET /health public
GET /metrics/definitions shared
GET /dashboard owner
GET /providers shared
GET /providers/{code}/capabilities shared
GET /benchmarks shared
GET /data-sources shared
GET /assets shared
GET /assets/{symbol} shared
GET /assets/{symbol}/identity shared
GET /assets/{symbol}/crosscheck admin_unless:download
POST /assets admin_or_open
PATCH /assets/{symbol} admin
POST /data/ingest admin_or_open
GET /data/prices/{symbol} shared
GET /data/quality/{symbol} shared
POST /data/import/structured admin
POST /data/import admin
GET /series shared
POST /series admin
GET /series/{code} shared
GET /series/{code}/observations shared
POST /fixed-income/tesouro/sync admin
GET /fixed-income shared
GET /fixed-income/{symbol} shared
GET /fixed-income/{symbol}/quotes shared
POST /fixed-income/{symbol}/price shared
POST /fixed-income/{symbol}/curve-price shared
POST /fixed-income/{symbol}/mark admin
POST /fixed-income admin
GET /fixed-income/{symbol}/schedule shared
POST /yield-curves/sync admin
GET /yield-curves shared
GET /yield-curves/{code} shared
GET /yield-curves/{code}/history shared
GET /fx/routes shared
GET /fx shared
GET /search shared
GET /funds/search shared
GET /frontier/blocks shared
POST /frontier shared
GET /valuation/base/{tax_id} shared
POST /valuation/dcf shared
GET /valuation/model/{tax_id}/template shared
POST /valuation/model shared
GET /covenants/metrics shared
GET /covenants owner
POST /covenants owner
PATCH /covenants/{covenant_id} owned:covenant:covenant_id
DELETE /covenants/{covenant_id} owned:covenant:covenant_id
POST /jobs owner
GET /jobs owner
GET /jobs/schedule shared
GET /jobs/{job_id} owned:job:job_id
POST /jobs/{job_id}/cancel owned:job:job_id
POST /experiments owner
GET /experiments owner
POST /experiments/compare owner
GET /experiments/{experiment_id} owned:experiment:experiment_id
POST /experiments/{experiment_id}/run owned:experiment:experiment_id
POST /experiments/{experiment_id}/reproduce owned:experiment:experiment_id
GET /dataset-snapshots/{snapshot_id} owned:dataset_snapshot:snapshot_id
GET /strategies shared
POST /strategies/rules/validate shared
GET /strategies/{code} shared
POST /backtests owner
GET /backtests owner
POST /backtests/comparison owner
POST /backtests/compare owner
GET /backtests/{backtest_id} owned:backtest:backtest_id
DELETE /backtests/{backtest_id} owned:backtest:backtest_id
GET /backtests/{backtest_id}/performance owned:backtest:backtest_id
GET /backtests/{backtest_id}/risk owned:backtest:backtest_id
GET /backtests/{backtest_id}/fixed-income-risk owned:backtest:backtest_id
GET /backtests/{backtest_id}/timeseries owned:backtest:backtest_id
GET /backtests/{backtest_id}/trades owned:backtest:backtest_id
GET /backtests/{backtest_id}/orders owned:backtest:backtest_id
GET /backtests/{backtest_id}/tax owned:backtest:backtest_id
POST /backtests/{backtest_id}/rerun owned:backtest:backtest_id
GET /backtests/{backtest_id}/export owned:backtest:backtest_id
GET /backtests/{backtest_id}/exposure owned:backtest:backtest_id
GET /backtests/{backtest_id}/costs owned:backtest:backtest_id
GET /backtests/{backtest_id}/capacity owned:backtest:backtest_id
GET /backtests/{backtest_id}/orders/page owned:backtest:backtest_id
GET /backtests/{backtest_id}/risk/ex-ante owned:backtest:backtest_id
GET /backtests/{backtest_id}/attribution owned:backtest:backtest_id
GET /backtests/{backtest_id}/robustness owned:backtest:backtest_id
GET /backtests/{backtest_id}/robustness/shock owned:backtest:backtest_id
GET /backtests/{backtest_id}/report owned:backtest:backtest_id
POST /research/sensitivity owner
POST /research/factor owner
POST /research/walk-forward owner
POST /research/monte-carlo owner
GET /research owner
GET /research/{run_id} owned:research_run:run_id
GET /research/{run_id}/comparison owned:research_run:run_id
DELETE /research/{run_id} owned:research_run:run_id
GET /research/{run_id}/robustness owned:research_run:run_id
GET /research/{run_id}/cells owned:research_run:run_id
GET /research/{run_id}/report owned:research_run:run_id
POST /comparison/unified owner
POST /risk/fixed-income shared
POST /universes/attributes admin
GET /universes/attributes shared
GET /universes/attributes/history shared
POST /universes/memberships/{code} admin
GET /universes/memberships shared
GET /universes/memberships/{code} shared
POST /paper/accounts owner
GET /paper/accounts owner
GET /paper/accounts/{account_id} owned:paper_account:account_id
PATCH /paper/accounts/{account_id} owned:paper_account:account_id
DELETE /paper/accounts/{account_id} owned:paper_account:account_id
POST /paper/accounts/{account_id}/advance owned:paper_account:account_id
POST /paper/accounts/{account_id}/orders owned:paper_account:account_id
POST /paper/accounts/{account_id}/orders/{order_id}/cancel owned:paper_account:account_id
GET /paper/accounts/{account_id}/orders owned:paper_account:account_id
GET /paper/accounts/{account_id}/fills owned:paper_account:account_id
GET /paper/accounts/{account_id}/events owned:paper_account:account_id
GET /paper/accounts/{account_id}/nav owned:paper_account:account_id
POST /paper/accounts/{account_id}/reconcile owned:paper_account:account_id
POST /securities admin
GET /securities/by-isin/{isin} shared
GET /securities/{security_id} shared
POST /securities/{security_id}/fund-terms admin
POST /listings admin
GET /commodities shared
POST /commodities/{code}/listing admin
POST /futures/contracts admin
GET /futures/{underlying} shared
POST /futures/continuous/preview shared
GET /companies shared
GET /companies/{tax_id} shared
POST /companies/{tax_id}/securities admin
GET /companies/{tax_id}/filings shared
GET /companies/{tax_id}/sheet shared
GET /fundamentals/{tax_id}/facts shared
GET /fundamentals/{tax_id}/fact shared
POST /fundamentals/cvm/import admin
POST /fundamentals/cvm/fetch admin
GET /fundamentals/{tax_id}/normalized shared
POST /fundamentals/sec/fetch admin
GET /fundamentals/sources shared
GET /valuation/{symbol} shared
GET /indicators shared
GET /strategy-definitions owner
GET /strategy-definitions/by-hash/{definition_hash} owner
GET /strategy-definitions/{key} owned:strategy_definition:key
GET /strategy-definitions/{key}/versions/{version} owned:strategy_definition:key
POST /strategy-definitions owner
POST /strategy-definitions/{key}/versions owned:strategy_definition:key
POST /strategy-definitions/{key}/archive owned:strategy_definition:key
POST /strategy-definitions/{key}/unarchive owned:strategy_definition:key
GET /robustness/crisis-windows shared
GET /org/projects owner
POST /org/projects owner
GET /org/projects/{project_id} owned:project:project_id
PATCH /org/projects/{project_id} owned:project:project_id
DELETE /org/projects/{project_id} owned:project:project_id
PUT /org/projects/{project_id}/items/{object_type}/{object_id} owned:project:project_id
DELETE /org/projects/{project_id}/items/{object_type}/{object_id} owned:project:project_id
GET /org/tags owner
GET /org/objects/{object_type} owner
GET /org/objects/{object_type}/{object_id} owned:org_object:object_id
PUT /org/objects/{object_type}/{object_id}/tags owned:org_object:object_id
PUT /org/objects/{object_type}/{object_id}/favorite owned:org_object:object_id
DELETE /org/objects/{object_type}/{object_id}/favorite owned:org_object:object_id
POST /org/objects/{object_type}/{object_id}/notes owned:org_object:object_id
PATCH /org/notes/{note_id} owned:note:note_id
DELETE /org/notes/{note_id} owned:note:note_id
"""


def _parse(text: str) -> dict[tuple[str, str], Policy]:
    out: dict[tuple[str, str], Policy] = {}
    for line in text.strip().splitlines():
        method, path, spec = line.split()
        if spec.startswith("owned:"):
            _, resource, param = spec.split(":")
            pol = owned(resource, param)
        elif spec.startswith("admin_unless:"):
            pol = admin_unless_false(spec.split(":")[1])
        else:
            pol = {"public": PUBLIC, "shared": SHARED_READ, "admin": ADMIN, "admin_or_open": ADMIN_OR_OPEN,
                   "owner": OWNER_SCOPED}[spec]
        key = (method, path)
        if key in out:
            raise ValueError(f"duplicate policy for {method} {path}")
        out[key] = pol
    return out


ROUTE_POLICIES: dict[tuple[str, str], Policy] = _parse(ROUTE_POLICIES_TEXT)


def declare(method: str, path: str, pol: Policy) -> None:
    """Declare the policy of a route (idempotent for the same policy; a different one for the same route is an error)."""
    key = (method.upper(), path)
    prev = ROUTE_POLICIES.get(key)
    if prev is not None and prev != pol:
        raise ValueError(f"conflicting ownership policy for {method} {path}: {prev} vs {pol}")
    ROUTE_POLICIES[key] = pol


def policy_for(method: str, path: str) -> Policy | None:
    return ROUTE_POLICIES.get(("GET" if method.upper() == "HEAD" else method.upper(), path))


def route_table(app) -> list[tuple[str, str]]:
    """(method, path template) of every API route of the app, including routers included lazily (FastAPI >= 0.140)."""
    from fastapi.routing import APIRoute

    out: set[tuple[str, str]] = set()

    def walk(routes, prefix: str):
        for r in routes:
            if isinstance(r, APIRoute):
                out.update((m, prefix + r.path) for m in r.methods if m != "HEAD")
            inner = getattr(r, "original_router", None)          # an included router (lazy include of FastAPI 0.14x)
            if inner is not None:
                walk(inner.routes, prefix + (getattr(getattr(r, "include_context", None), "prefix", "") or ""))
    walk(app.routes, "")
    return sorted(out)


def missing_policies(app) -> list[tuple[str, str]]:
    return [k for k in route_table(app) if policy_for(*k) is None]


# --- job kinds (POST /jobs is OWNER_SCOPED; the kind decides more) -----------------------------------------------------
ADMIN_JOB_KINDS = frozenset({"tesouro_sync", "curves_sync", "twse_archive", "cvm_ipe_refresh", "crosscheck", "b3_register"})
ACCOUNT_JOB_KINDS = frozenset({"experiment", "sensitivity", "walk_forward", "backtest", "factor", "paper_advance",
                               "strategy_comparison", "allocator_comparison", "cost_sensitivity", "delay_sensitivity"})
JOB_REFERENCES = {"experiment": ("experiment_id", "Experiment", "Experiment {} not found"),
                  "paper_advance": ("account_id", "PaperAccount", "Paper account {} not found")}


def check_job_submit(request: Request, session: Session, kind: str, params: dict) -> None:
    """jwt mode: data / sync kinds need the admin claim (403); a kind classified nowhere is refused to non-admins (fail
    closed); ``experiment`` / ``paper_advance`` must name an object visible to the account (404). Off mode: nothing."""
    principal = principal_of(request)
    if principal is None or principal.mode != "jwt":
        return
    if kind in ADMIN_JOB_KINDS or kind not in ACCOUNT_JOB_KINDS:
        if not principal.admin:
            raise ForbiddenError(f"Job kind '{kind}' changes shared reference data and needs the admin claim.")
    ref = JOB_REFERENCES.get(kind)
    if ref is not None and isinstance(params, dict) and params.get(ref[0]) is not None:
        from lmf_quant.core.errors import ValidationError
        from lmf_quant.database import models

        key = _uuid(params[ref[0]])
        if key is None:
            raise ValidationError(f"{ref[0]} must be a UUID")
        model = getattr(models, ref[1])
        if session.scalar(select(model.id).where(model.id == key).limit(1)) is None:
            raise NotFoundError(ref[2].format(params[ref[0]]))


def enforce(request: Request, session: Session = Depends(get_session)) -> None:
    """App-level dependency of jwt mode: the route's policy for the request's principal (see the module docstring)."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    pol = policy_for(request.method, path) if path is not None else None
    if pol is None:
        log.error("endpoint without an ownership decision refused", extra={"method": request.method, "path": path})
        raise ForbiddenError("This endpoint has no ownership decision; it is refused in jwt mode (fail closed).")
    if pol.kind == "public":
        return
    principal = principal_of(request)
    if principal is None or principal.account_id is None:
        raise UnauthorizedError("Authentication required.")
    if pol.kind == "admin_unless":
        if not principal.admin and request.query_params.get(pol.param, "").strip().lower() not in FALSE_VALUES:
            raise ForbiddenError(f"This call stores shared market data and needs the admin claim; send {pol.param}=false to "
                                 "read only what is stored.")
        return
    if pol.kind == "admin":
        if not principal.admin and not (pol.param == OPEN_REGISTRATION and registration_open()):
            raise ForbiddenError("This operation changes shared reference data and needs the admin claim.")
        return
    if pol.kind == "owned":
        label, check = RESOURCES[pol.resource]
        value = request.path_params.get(pol.param)
        if value is None:
            raise ForbiddenError("Ownership policy names a missing path parameter (fail closed).")
        if check(session, value, request.path_params) is False:
            raise NotFoundError(label.format(value))
