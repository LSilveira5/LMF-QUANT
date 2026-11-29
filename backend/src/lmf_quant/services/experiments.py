"""Experiment registry (application service): create, run, reproduce, compare.

Run
  The spec is executed against ``RecordingMarketData`` (live data). Afterwards the recording is
  written as a content-addressed dataset snapshot (reused when identical) and linked to the
  experiment together with the backtest / study it produced.

Reproduce
  A new experiment with the same spec and the original's resolved inputs, either
  * ``snapshot``: served entirely from the original snapshot (``SnapshotMarketData``), or
  * ``live``: against current data (recorded as its own snapshot).
  The verdict compares the dataset (snapshot ids, item by item) and the results (value by
  value). "Exact reproduction" is claimed ONLY when both are identical.

Compare
  Configuration, methodology, dataset and results side by side, with the differences listed.
  No ranking, no score.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.config import get_settings
from lmf_quant.core.errors import JobCancelled, NotFoundError, ValidationError
from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
from lmf_quant.data.availability import BY_DATE_V0
from lmf_quant.data.snapshots import (
    AVAILABILITY_KEY,
    IDENTITY_FORMAT,
    KNOWLEDGE_AS_OF_KEY,
    KNOWLEDGE_FORMAT,
    KNOWLEDGE_PREFIX,
    LEDGER_FORMAT,
    LEDGER_PREFIX,
    RECONCILIATION_FORMAT,
    RECONCILIATION_PREFIX,
    SNAPSHOT_FORMAT,
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    manifest_availability_rule,
    manifest_execution_rules,
    snapshot_dir,
    write_snapshot,
)
from lmf_quant.database.models import DataIngestion, DataSeries, DatasetSnapshot, Experiment
from lmf_quant.jobs.queue import enqueue, sanitize_error
from lmf_quant.research.experiment import ResearchSpec, execute
from lmf_quant.services.provenance import experiment_provenance, provenance_rows
from lmf_quant.strategies.identity import compare_identities, divergence_note, implementation_identity, strategy_gate
from lmf_quant.strategies.registry import get_strategy_class

MAX_DIFFS = 200
# B4 F0.1: studies that run the strategy (factor and fundamentals studies do not use it); ``resolved`` key of the identity
STUDIES_RUNNING_THE_STRATEGY = ("backtest", "monte_carlo", "sensitivity", "walk_forward")
STRATEGY_KEY = "strategy_implementation"


def snapshots_root() -> Path:
    root = Path(get_settings().data_dir) / "snapshots"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get(session: Session, experiment_id) -> Experiment:
    exp = session.get(Experiment, experiment_id)
    if exp is None:
        raise NotFoundError(f"Experiment {experiment_id} not found")
    return exp


def create(session: Session, spec: ResearchSpec, name: str | None = None, notes: str | None = None,
           data_mode: str = "live", reproduction_of: uuid.UUID | None = None) -> Experiment:
    _check_rule_tree_grid(spec)
    exp = Experiment(name=name, notes=notes, spec=spec.model_dump(mode="json"), spec_hash=spec.spec_hash(),
                     study=spec.study.type, status="draft", data_mode=data_mode, reproduction_of=reproduction_of,
                     engine_version=ENGINE_VERSION, app_version=APP_VERSION)
    session.add(exp)
    session.flush()
    return exp


def _check_rule_tree_grid(spec: ResearchSpec) -> None:
    """B4.1.3a: the tree of a RULE_BUILDER spec is validated when the spec is parsed (``BacktestConfig``); its grid
    ("$name" free parameters, ``research.rule_grid``) is checked here, before the experiment row exists. The grids of the
    coded strategies keep being checked by the study itself, exactly as before."""
    from lmf_quant.research.rule_grid import grid_hook
    from lmf_quant.research.sensitivity import validate_grid

    if spec.study.type in ("sensitivity", "walk_forward") and grid_hook(spec.config.strategy) is not None:
        validate_grid(spec.config, spec.study.grid)


def submit(session: Session, exp: Experiment) -> Experiment:
    if exp.status in ("queued", "running"):
        raise ValidationError(f"Experiment {exp.id} is already {exp.status}.")
    if exp.reproduction_of is None and exp.study in STUDIES_RUNNING_THE_STRATEGY:
        strategy_gate(session, get_strategy_class(exp.spec["config"]["strategy"]))   # refused now, not by the job
    job = enqueue(session, "experiment", {"experiment_id": str(exp.id)}, name=exp.name)
    exp.job_id, exp.status, exp.error = job.id, "queued", None
    session.flush()
    return exp


def reproduce(session: Session, experiment_id, mode: str) -> Experiment:
    orig = get(session, experiment_id)
    if orig.status != "succeeded":
        raise ValidationError("Only a succeeded experiment can be reproduced.")
    if mode == "snapshot" and not orig.dataset_snapshot_id:
        raise ValidationError("This experiment has no dataset snapshot.")
    label = "snapshot" if mode == "snapshot" else "dados atuais"
    exp = create(session, ResearchSpec.model_validate(orig.spec), name=f"{orig.name or 'Experimento'} · reprodução "
                 f"({label})", data_mode=mode, reproduction_of=orig.id)
    return submit(session, exp)


# --- availability rule of an original (D6) -----------------------------------------------------

def availability_rule_for(snapshot_or_manifest) -> str:
    """Availability rule an ORIGINAL ran under, for its reruns (D6: snapshot replays AND live reproductions use the
    rule of the original). Pure: takes a snapshot manifest (dict), a ``DatasetSnapshot`` row or a ``SnapshotData``
    (anything with ``.manifest``), or None. The recorded ``methodology:availability`` (hash checked) gives the rule;
    absent - formats <= 5, a run that did not record it, or no snapshot at all - is ``by_date_v0``."""
    if snapshot_or_manifest is None:
        return BY_DATE_V0
    manifest = getattr(snapshot_or_manifest, "manifest", snapshot_or_manifest)
    if not isinstance(manifest, dict):
        raise ValidationError(f"availability_rule_for: expected a snapshot manifest, got {type(manifest).__name__}.")
    return manifest_availability_rule(manifest)


def original_availability_rule(session: Session, experiment: Experiment) -> str:
    """``availability_rule_for`` the registered snapshot of ``experiment`` (by_date_v0 when it has none)."""
    snap = session.get(DatasetSnapshot, experiment.dataset_snapshot_id) if experiment.dataset_snapshot_id else None
    if experiment.dataset_snapshot_id and snap is None:
        raise SnapshotError(f"Snapshot {experiment.dataset_snapshot_id[:12]} of experiment {experiment.id} is not "
                            "registered: its availability rule is unknown.")
    return availability_rule_for(snap)


def original_execution_rules(session: Session, experiment: Experiment) -> str:
    """Execution-rules version (``backtest.execution_rules``) of the registered snapshot of ``experiment``: the
    recorded ``methodology:execution_rules``, else ``rules_v0`` (snapshots before engine 0.8.0, legacy runs, no
    snapshot). A live reproduction runs under it, like under the original's availability rule (D6)."""
    snap = session.get(DatasetSnapshot, experiment.dataset_snapshot_id) if experiment.dataset_snapshot_id else None
    if experiment.dataset_snapshot_id and snap is None:
        raise SnapshotError(f"Snapshot {experiment.dataset_snapshot_id[:12]} of experiment {experiment.id} is not "
                            "registered: its execution rules are unknown.")
    return manifest_execution_rules(snap.manifest) if snap is not None else "rules_v0"


def original_knowledge_as_of(session: Session, experiment: Experiment) -> str | None:
    """The instant whose event-knowledge state the original read (rules_v7: meta ``as_of`` of its recorded
    ``corporate_action_knowledge:*`` items), None when it read none."""
    snap = session.get(DatasetSnapshot, experiment.dataset_snapshot_id) if experiment.dataset_snapshot_id else None
    items = (snap.manifest.get("items") or []) if snap is not None else []
    for i in items:                                   # the recorded instant (written even when every frame was empty)
        if i.get("key") == KNOWLEDGE_AS_OF_KEY:
            return i.get("value")
    for i in items:
        if i.get("kind") == "corporate_action_knowledge" and i.get("as_of"):
            return i["as_of"]
    return None


# --- execution (job) ---------------------------------------------------------------------------

def _lineage(session: Session, rec) -> dict[str, list]:
    """Ingestion records behind each recorded frame (manifest lineage)."""
    out: dict[str, list] = {}
    for key, meta in rec.meta.items():
        q = None
        if meta.get("kind") == "bars":
            q = select(DataIngestion).where(DataIngestion.asset_id == meta["asset_id"],
                                            DataIngestion.provider_code == meta.get("provider"))
        elif meta.get("kind") == "source_bars":
            q = select(DataIngestion).where(DataIngestion.asset_id == meta["asset_id"],
                                            DataIngestion.provider_code == meta.get("provider"))
        elif meta.get("kind") == "series":
            sid = session.scalar(select(DataSeries.id).where(DataSeries.code == meta["code"]))
            q = select(DataIngestion).where(DataIngestion.data_series_id == sid) if sid else None
        if q is not None:
            out[key] = [{"provider": i.provider_code, "source_id": i.source_id, "frequency": i.frequency,
                         "requested": [str(i.requested_start), str(i.requested_end)], "rows": i.rows,
                         "status": i.status, "transformation": i.transformation,
                         "retrieved_at": i.finished_at.isoformat() if i.finished_at else None}
                        for i in session.scalars(q.order_by(DataIngestion.requested_start, DataIngestion.id))]   # total (B4.0.3)
    return out


def run(session: Session, experiment_id, ctx=None, workers: int | None = None) -> dict:
    """Execute a queued experiment (called by the job worker)."""
    from lmf_quant.research.parallel import default_workers

    exp = get(session, experiment_id)
    exp.status, exp.started_at = "running", datetime.now(UTC)
    session.commit()
    try:
        spec = ResearchSpec.model_validate(exp.spec)
        orig = get(session, exp.reproduction_of) if exp.reproduction_of else None
        resolved = dict(orig.resolved or {}) if orig else {}
        if exp.data_mode == "snapshot":
            snap = SnapshotData(snapshots_root(), orig.dataset_snapshot_id)
            _check_registered_format(session, snap)
            snap.verify()                       # every item against its hash before using any of it
            data = SnapshotMarketData(snap)
        else:
            data = RecordingMarketData(session)
        # D6: a live reproduction runs under the ORIGINAL's rule (absent -> by_date_v0); a snapshot replay under the
        # rule recorded in the snapshot (the runner reads it); a new experiment under the rule of new runs
        rule = original_availability_rule(session, orig) if orig is not None and exp.data_mode != "snapshot" else None
        if orig is not None and exp.data_mode != "snapshot":     # engine 0.8.0: and the original's execution rules
            data.preset_execution_rules(original_execution_rules(session, orig))
            kas = original_knowledge_as_of(session, orig)         # rules_v7: and the knowledge state it read
            if kas is not None:
                data.preset_knowledge_as_of(kas)
        outcome = execute(session, spec, data, resolved=resolved,
                          workers=workers if workers is not None else default_workers(),
                          progress=ctx.progress if ctx else None, cancelled=ctx.cancelled if ctx else None,
                          commit=session.commit, name=exp.name, availability_rule=rule,
                          reproduction=orig is not None)
        if spec.study.type in STUDIES_RUNNING_THE_STRATEGY:
            # this experiment's own identity (informational: not in the spec, its hash or the compared results)
            outcome.resolved[STRATEGY_KEY] = implementation_identity(get_strategy_class(spec.config.strategy))
        if exp.data_mode == "snapshot":
            exp.dataset_snapshot_id = orig.dataset_snapshot_id
        else:
            exp.dataset_snapshot_id = _store_snapshot(session, data)
        exp.results, exp.resolved = outcome.results, outcome.resolved
        exp.backtest_id = uuid.UUID(outcome.backtest_id) if outcome.backtest_id else None
        exp.research_run_id = uuid.UUID(outcome.research_run_id) if outcome.research_run_id else None
        if orig is not None:
            exp.reproduction = verdict(session, orig, exp)
        exp.status, exp.finished_at = "succeeded", datetime.now(UTC)
        session.commit()
        return {"experiment_id": str(exp.id), "dataset_snapshot_id": exp.dataset_snapshot_id,
                "reproduction": (exp.reproduction or {}).get("summary")}
    except JobCancelled:
        session.rollback()
        _finish(session, experiment_id, "cancelled", "Cancelled by the user.")
        raise
    except Exception as exc:
        session.rollback()
        _finish(session, experiment_id, "failed", sanitize_error(exc, 2000))
        raise


def _finish(session: Session, experiment_id, status: str, error: str | None) -> None:
    exp = session.get(Experiment, experiment_id)
    exp.status, exp.error, exp.finished_at = status, error, datetime.now(UTC)
    session.commit()


def _check_registered_format(session: Session, snap: SnapshotData) -> None:
    """The snapshot file must declare the format registered for it in ``dataset_snapshots`` (a manifest whose
    format was rewritten - e.g. downgraded to skip the format-4 checks - is refused)."""
    row = session.get(DatasetSnapshot, snap.id)
    if row is not None and int(row.manifest.get("format") or 1) != snap.format:
        raise SnapshotError(f"Snapshot {snap.id[:12]}: the file declares format {snap.format} but format "
                            f"{int(row.manifest.get('format') or 1)} was registered (manifest altered).")


def _store_snapshot(session: Session, data: RecordingMarketData) -> str:
    rec = data.recording
    snapshot_id, manifest, size = write_snapshot(rec, snapshots_root(), _lineage(session, rec))
    if session.get(DatasetSnapshot, snapshot_id) is None:
        session.add(DatasetSnapshot(id=snapshot_id, storage_path=str(snapshot_dir(snapshots_root(), snapshot_id)),
                                    items=len(manifest["items"]), bytes=size, manifest=manifest,
                                    methodology=manifest.get("methodology")))
        session.flush()
    return snapshot_id


# --- verdict / comparison ------------------------------------------------------------------------

def compared_results(results: dict | None) -> dict:
    """The compared record of an experiment's results: everything except the presentation data
    (``research.experiment.DISPLAY_KEY``, e.g. the Monte Carlo fan), which never enters a reproduction verdict."""
    from lmf_quant.research.experiment import DISPLAY_KEY

    return {k: v for k, v in (results or {}).items() if k != DISPLAY_KEY}


def _diff(a, b, path: str = "", out: list | None = None) -> list:
    out = [] if out is None else out
    if len(out) >= MAX_DIFFS:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            _diff(a.get(k), b.get(k), f"{path}.{k}" if path else str(k), out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append({"path": path, "a": a, "b": b})
    return out


def _items(session: Session, snapshot_id: str | None) -> dict[str, dict]:
    if not snapshot_id:
        return {}
    snap = session.get(DatasetSnapshot, snapshot_id)
    return {i["key"]: i for i in (snap.manifest["items"] if snap else [])}


def dataset_diff(session: Session, a: str | None, b: str | None) -> list[dict]:
    ia, ib = _items(session, a), _items(session, b)
    out = []
    for key in sorted(set(ia) | set(ib)):
        x, y = ia.get(key), ib.get(key)
        if x and y and x["hash"] == y["hash"]:
            continue
        out.append({"key": key, "change": "added" if not x else "removed" if not y else "changed",
                    "a": {k: x.get(k) for k in ("hash", "rows", "first", "last")} if x else None,
                    "b": {k: y.get(k) for k in ("hash", "rows", "first", "last")} if y else None})
    return out


IDENTITY_PREFIXES = ("identity:", "resolution:")


def _snapshot_format(session: Session, snapshot_id: str | None) -> int | None:
    snap = session.get(DatasetSnapshot, snapshot_id) if snapshot_id else None
    return int(snap.manifest.get("format") or 1) if snap else None


def _base(key: str, prefix: str) -> str | None:
    """'asset:PETR4@2020-01-02..2021-12-30' -> 'PETR4' for ``prefix`` 'asset:' (None for another kind / no period)."""
    if not key.startswith(prefix) or "@" not in key:
        return None
    return key[len(prefix):].rsplit("@", 1)[0]


def identity_only_addition(session: Session, orig_id: str | None, changes: list[dict],
                           rep_id: str | None = None) -> int | None:
    """Format of the original snapshot when the ONLY dataset differences come from the snapshot FORMAT, not from
    the data; None otherwise (any other difference is real). Accepted, for an original older than the current
    format:

    * identity:* / resolution:* items ADDED because the original (format < 4) did not record identity;
    * RE-KEYED symbol resolutions (original format <= 4 -> 5, block B3.2.1): ``asset:<SYM>`` removed and
      ``asset:<SYM>@<period>`` added with the SAME content (same listing reference), and - format 4 -
      ``resolution:symbol:<SYM>`` removed and ``resolution:symbol:<SYM>@<period>`` added naming the SAME
      listing and security (the record itself has new fields: status, period, candidates). For format < 4 the
      period-keyed resolution is an addition.

    * (any original format) ``methodology:availability`` ADDED with rule ``by_date_v0``: the original recorded no
      availability rule, which means ``by_date_v0`` (D6), and the reproduction recorded that same rule explicitly.
    * (original format < 7, B3.6.3) ``corporate_actions:<listing>`` items ADDED: the original did not read the
      corporate-actions ledger (it did not exist); the ledger only feeds run warnings, never the engine's numbers.
    * (original format < 9, B3.6.6 phase 1) ``corporate_action_reconciliation:<listing>`` items ADDED: warnings only.

    A removed old key without its re-keyed counterpart, a re-keyed item naming another listing, any market data
    item, an added identity:* to a format-4 original, an original of the current format (except the availability
    addition), or ``methodology:availability`` removed / changed / added with another rule: a real change."""
    fmt = _snapshot_format(session, orig_id)
    if fmt is None or not changes:
        return None
    ib = _items(session, rep_id)
    rest = [c for c in changes if not _availability_addition(c, ib) and not _ledger_addition(c, fmt)
            and not _knowledge_addition(c, fmt) and not _reconciliation_addition(c, fmt)]
    if not rest:                         # only the (legacy) availability rule / the ledger read (B3.6.3) were added
        return fmt
    if fmt >= SNAPSHOT_FORMAT:
        return None
    ia = _items(session, orig_id)
    removed = {c["key"] for c in rest if c["change"] == "removed"}
    matched: set[str] = set()
    for c in rest:
        key = c["key"]
        if c["change"] == "added" and _base(key, "asset:") is not None:
            old = f"asset:{_base(key, 'asset:')}"
            if old not in removed or ia[old]["hash"] != ib[key]["hash"]:
                return None
            matched.add(old)
        elif c["change"] == "added" and _base(key, "resolution:symbol:") is not None and fmt >= IDENTITY_FORMAT:
            old = f"resolution:symbol:{_base(key, 'resolution:symbol:')}"
            a, b = (ia.get(old) or {}).get("value") or {}, ib[key].get("value") or {}
            if old not in removed or "error" in b or (a.get("listing_id"), a.get("security_id")) != (
                    b.get("listing_id"), b.get("security_id")):
                return None
            matched.add(old)
        elif c["change"] == "added" and key.startswith(IDENTITY_PREFIXES):
            if fmt >= IDENTITY_FORMAT:
                return None
        elif c["change"] != "removed":
            return None
    return fmt if removed == matched else None


def _availability_addition(change: dict, rep_items: dict[str, dict]) -> bool:
    """``methodology:availability`` added by the reproduction with rule ``by_date_v0`` (hash checked) - the rule the
    original, which recorded none, ran under (D6)."""
    if change["key"] != AVAILABILITY_KEY or change["change"] != "added" or AVAILABILITY_KEY not in rep_items:
        return False
    return manifest_availability_rule({"items": [rep_items[AVAILABILITY_KEY]]}) == BY_DATE_V0


def _knowledge_addition(change: dict, orig_format: int) -> bool:
    """``corporate_action_knowledge:<listing>`` / ``knowledge:as_of`` ADDED by a reproduction of an original older than
    format 8 (B3.6.5: it read no knowledge layer). The results comparison still says whether a number changed."""
    return (change["change"] == "added" and orig_format < KNOWLEDGE_FORMAT
            and (change["key"].startswith(KNOWLEDGE_PREFIX) or change["key"] == KNOWLEDGE_AS_OF_KEY))


def _reconciliation_addition(change: dict, orig_format: int) -> bool:
    """``corporate_action_reconciliation:<listing>`` ADDED by a reproduction of an original older than format 9
    (B3.6.6 phase 1: it read no reconciliation rows; they feed run warnings only, never the engine)."""
    return (change["change"] == "added" and change["key"].startswith(RECONCILIATION_PREFIX)
            and orig_format < RECONCILIATION_FORMAT)


def _ledger_addition(change: dict, orig_format: int) -> bool:
    """``corporate_actions:<listing>`` ADDED by a reproduction of an original older than format 7 (it read no
    ledger: B3.6.3)."""
    return (change["change"] == "added" and change["key"].startswith(LEDGER_PREFIX)
            and orig_format < LEDGER_FORMAT)


def _rules(session: Session, orig: Experiment, rep: Experiment) -> dict:
    return {"original": availability_rule_for({"items": list(_items(session, orig.dataset_snapshot_id).values())}),
            "reproduction": availability_rule_for({"items": list(_items(session, rep.dataset_snapshot_id).values())})}


def verdict(session: Session, orig: Experiment, rep: Experiment) -> dict:
    same_data = orig.dataset_snapshot_id == rep.dataset_snapshot_id
    diffs = _diff(compared_results(orig.results), compared_results(rep.results))
    data_changes = [] if same_data else dataset_diff(session, orig.dataset_snapshot_id, rep.dataset_snapshot_id)
    exact = same_data and not diffs
    legacy_fmt = None if same_data else identity_only_addition(session, orig.dataset_snapshot_id, data_changes,
                                                               rep.dataset_snapshot_id)
    rules = _rules(session, orig, rep)
    engines = [orig.engine_version, rep.engine_version]
    # red team L6: a different engine version is said explicitly in every verdict
    engine_note = (f" Engine versions differ: {engines[0]} (original) vs {engines[1]} (reproduction)."
                   if engines[0] != engines[1] else "")
    # B4 F0.1: a different strategy implementation is said as well; it never decides ``exact`` (results and data do)
    implementation = compare_identities((orig.resolved or {}).get(STRATEGY_KEY), (rep.resolved or {}).get(STRATEGY_KEY) or {})
    note = divergence_note(implementation)
    engine_note += f" {note}" if note else ""
    if exact:
        summary = "Exact reproduction: same dataset snapshot and identical results."
    elif legacy_fmt is not None:
        rep_items = _items(session, rep.dataset_snapshot_id)
        n_avail = sum(1 for c in data_changes if _availability_addition(c, rep_items))
        n_ledger = sum(1 for c in data_changes if _ledger_addition(c, legacy_fmt))
        n_know = sum(1 for c in data_changes if _knowledge_addition(c, legacy_fmt))
        n_recon = sum(1 for c in data_changes if _reconciliation_addition(c, legacy_fmt))
        n_ident = len(data_changes) - n_avail - n_ledger - n_know - n_recon
        rekeyed = sum(1 for c in data_changes if c["change"] == "removed")
        parts = []
        if n_ident:
            parts.append((f"dataset identical except identity not recorded in the original (format {legacy_fmt}): "
                          if legacy_fmt < IDENTITY_FORMAT else f"dataset identical except the snapshot format "
                          f"(original format {legacy_fmt}): ")
                         + f"{n_ident} identity/resolution item(s) added or re-keyed by period "
                           f"({rekeyed} format-{legacy_fmt} key(s) re-keyed to the same listing)")
        if n_avail:
            parts.append(f"{'dataset identical except ' if not n_ident else ''}the availability rule, not recorded "
                         f"in the original (format {legacy_fmt}: {BY_DATE_V0}), recorded explicitly as {BY_DATE_V0} "
                         f"({AVAILABILITY_KEY} added)")
        if n_ledger:
            parts.append(f"{'dataset identical except ' if not (n_ident or n_avail) else ''}{n_ledger} "
                         f"corporate-actions ledger item(s) ({LEDGER_PREFIX}*) read by the reproduction, which the "
                         f"original (format {legacy_fmt}) did not read: warnings only, never an input of the engine")
        if n_know:
            parts.append(f"{'dataset identical except ' if not (n_ident or n_avail or n_ledger) else ''}{n_know} "
                         f"corporate-action knowledge item(s) ({KNOWLEDGE_PREFIX}* / {KNOWLEDGE_AS_OF_KEY}) read by the "
                         f"reproduction, which the original (format {legacy_fmt}) did not read")
        if n_recon:
            parts.append(f"{'dataset identical except ' if not (n_ident or n_avail or n_ledger or n_know) else ''}"
                         f"{n_recon} Brazilian event reconciliation item(s) ({RECONCILIATION_PREFIX}*) read by the "
                         f"reproduction, which the original (format {legacy_fmt}) did not read: warnings only")
        note = "; ".join(parts)
        summary = (f"Reproduction with an equivalent dataset - {note}; the results "
                   f"{'are identical' if not diffs else f'differ in {len(diffs)} value(s)'}.")
        return {"mode": rep.data_mode, "original": str(orig.id), "exact": False, "dataset_identical": False,
                "dataset_equivalent": True, "dataset_note": note, "results_identical": not diffs,
                "result_differences": diffs, "dataset_changes": data_changes, "availability_rules": rules,
                "engine_versions": engines, "engine_versions_identical": engines[0] == engines[1],
                STRATEGY_KEY: implementation, "summary": summary + engine_note}
    elif not same_data:
        summary = (f"The dataset changed since the original run ({len(data_changes)} item(s) differ); the results "
                   f"{'are nevertheless identical' if not diffs else f'differ in {len(diffs)} value(s)'}. This is "
                   "NOT a reproduction of the original informational state.")
        if rules["original"] != rules["reproduction"]:
            summary += (f" The point-in-time availability rule differs: {rules['original']} (original) vs "
                        f"{rules['reproduction']} (reproduction).")
    else:
        summary = (f"Same dataset snapshot but {len(diffs)} result value(s) differ: the computation is not "
                   "reproducible (engine or library change?).")
    return {"mode": rep.data_mode, "original": str(orig.id), "exact": exact, "dataset_identical": same_data,
            "dataset_equivalent": same_data,
            "results_identical": not diffs, "result_differences": diffs, "dataset_changes": data_changes,
            "availability_rules": rules,
            "engine_versions": engines, "engine_versions_identical": engines[0] == engines[1],
            STRATEGY_KEY: implementation, "summary": summary + engine_note}


def _flatten(d, prefix: str = "") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


ROBUSTNESS = ("sensitivity.diagnostics.overfitting.dsr", "sensitivity.diagnostics.overfitting.dsr_cumulative",
              "sensitivity.diagnostics.overfitting.pbo", "sensitivity.diagnostics.overfitting.trials_in_study",
              "sensitivity.diagnostics.overfitting.trials_before", "sensitivity.diagnostics.plateau_ratio",
              "sensitivity.diagnostics.is_oos_rank_correlation", "walk_forward.efficiency.walk_forward_efficiency",
              "walk_forward.efficiency.mean_in_sample_sharpe", "walk_forward.efficiency.oos_sharpe",
              "walk_forward.efficiency.parameter_changes", "walk_forward.efficiency.trials")


def compare(session: Session, ids: list) -> dict:
    """Side by side: configuration, methodology, dataset, metrics, robustness. No ranking."""
    if not 2 <= len(ids) <= 10:
        raise ValidationError("Compare between 2 and 10 experiments.")
    exps = [get(session, i) for i in ids]

    def rows(values: list[dict], only_diff: bool) -> list[dict]:
        keys = sorted(set().union(*[v.keys() for v in values]))
        out = []
        for k in keys:
            vals = [v.get(k) for v in values]
            if only_diff and all(x == vals[0] for x in vals):
                continue
            out.append({"key": k, "values": vals, "differs": any(x != vals[0] for x in vals)})
        return out

    specs = [_flatten({k: v for k, v in e.spec.items() if k != "study"}) for e in exps]
    method = [{**_flatten({"study": e.spec.get("study")}), "engine_version": e.engine_version,
               "app_version": e.app_version, "data_mode": e.data_mode,
               **_flatten({"resolved": e.resolved or {}})} for e in exps]
    metrics = []
    for e in exps:
        r = e.results or {}
        m = {}
        if "backtest" in r:
            m.update(_flatten({"strategy": r["backtest"].get("strategy") or {}}))
            m.update(_flatten({"benchmark": r["backtest"].get("benchmark") or {}}))
            m.update(_flatten({"relative": r["backtest"].get("relative") or {}}))
        if "walk_forward" in r:
            m.update(_flatten({"walk_forward_oos": r["walk_forward"].get("oos") or {}}))
        if "factor" in r and r["factor"].get("status") == "ok":
            f = r["factor"]
            m.update(_flatten({"factor": {"ic": f.get("ic"), "long_short": f.get("long_short"),
                                          "fama_macbeth": f.get("fama_macbeth"), "monotonicity": f.get("monotonicity"),
                                          "coverage_mean": f.get("coverage_mean")}}))
        if "monte_carlo" in r:
            m.update(_flatten({"monte_carlo": {"stats": r["monte_carlo"].get("stats"),
                                               "probabilities": r["monte_carlo"].get("probabilities")}}))
        metrics.append(m)
    robustness = [{k: v for k, v in _flatten(e.results or {}).items() if k in ROBUSTNESS} for e in exps]
    blocks = [experiment_provenance(session, e) for e in exps]
    snaps = [e.dataset_snapshot_id for e in exps]
    dataset = {"snapshots": snaps, "identical": len(set(snaps)) == 1 and snaps[0] is not None,
               "differences_vs_first": [dataset_diff(session, snaps[0], s) for s in snaps[1:]]}
    return {"experiments": [{"id": str(e.id), "name": e.name, "study": e.study, "status": e.status,
                             "spec_hash": e.spec_hash, "created_at": e.created_at} for e in exps],
            "same_spec": len({e.spec_hash for e in exps}) == 1,
            "configuration": rows(specs, only_diff=False), "methodology": rows(method, only_diff=False),
            "dataset": dataset, "metrics": rows(metrics, only_diff=False),
            "robustness": rows(robustness, only_diff=False),
            # B4 F0.2: data tier, licence per source, strategy/rules versions, warnings - informational, in no hash
            "provenance": blocks, "provenance_rows": provenance_rows(blocks),
            "note": "Values side by side; no ranking or score is computed."}
