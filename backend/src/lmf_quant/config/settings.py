"""Application settings loaded from environment variables / .env (prefix ``LMF_``).

Secrets use SecretStr so they never appear in logs or API responses.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ScheduleEntry(BaseModel):
    """One recurring task of the worker's scheduler (``jobs/schedule.py``): enqueue a job of ``kind`` once per UTC
    day at ``time_utc`` ("HH:MM", UTC) on ``weekdays`` (0 = Monday ... 6 = Sunday, UTC date). If the worker was not
    running at that time, the task is still enqueued (once) while the day lasts and ``tolerance_minutes`` have not
    passed since the scheduled time; older days are never replayed."""

    name: str = Field(min_length=1, max_length=40)
    kind: str
    time_utc: str = "00:00"
    weekdays: list[int] = [0, 1, 2, 3, 4]
    params: dict = {}
    enabled: bool = True
    tolerance_minutes: int | None = None       # None = the global schedule_tolerance_minutes

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, v: str) -> str:
        from lmf_quant.jobs.kinds import JOB_KINDS

        if v not in JOB_KINDS:
            raise ValueError(f"unknown job kind '{v}'; available: {sorted(JOB_KINDS)}")
        return v

    @field_validator("time_utc")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        try:
            h, m = (int(x) for x in v.split(":"))
        except ValueError:
            raise ValueError("time_utc must be 'HH:MM'") from None
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError("time_utc must be 'HH:MM' (00:00-23:59)")
        return f"{h:02d}:{m:02d}"

    @field_validator("weekdays")
    @classmethod
    def _days(cls, v: list[int]) -> list[int]:
        if not v or any(d not in range(7) for d in v):
            raise ValueError("weekdays: non-empty list of 0 (Mon) .. 6 (Sun)")
        return sorted(set(v))


# default agenda: curves_sync (Tesouro + curves + re-mark of the model-priced bonds) after the BCB publishes the CDI;
# twse_archive at ~06:00 Taipei of the next day for the trading day just ended; cvm_ipe_refresh WEEKLY (Saturday 09:00
# UTC; B3.6.5): the current year's CVM IPE index (rebuilt in place by the CVM) + incremental knowledge recomputation
DEFAULT_SCHEDULE = [
    ScheduleEntry(name="twse_archive", kind="twse_archive", time_utc="22:00", weekdays=[0, 1, 2, 3, 4]),
    ScheduleEntry(name="curves_sync", kind="curves_sync", time_utc="13:00", weekdays=[0, 1, 2, 3, 4]),
    ScheduleEntry(name="cvm_ipe_refresh", kind="cvm_ipe_refresh", time_utc="09:00", weekdays=[5]),
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LMF_",
        env_file=(".env", "../.env"),
        extra="ignore",
    )

    # no credential in code: set LMF_DATABASE_URL (with the password) in .env - see .env.example
    database_url: str = "postgresql+psycopg://lmf@localhost:5433/lmf_quant"
    # B4.4 (audit M2): URL alembic uses (a schema-owner role); unset = database_url. The app never reads it. Like database_url
    # it may carry a password: never logged.
    migration_database_url: str | None = None
    log_level: str = "INFO"
    research_workers: int = 0          # processes for grid cells; 0 = CPU count - 1
    job_stale_seconds: int = 180       # a running job without heartbeat for this long is failed
    schedule_enabled: bool = True      # worker scheduler (daily tasks); LMF_SCHEDULE_ENABLED=false turns it off
    schedule_tolerance_minutes: int = 720   # catch-up window after the scheduled time (never past the UTC day)
    schedule: list[ScheduleEntry] = DEFAULT_SCHEDULE   # env: LMF_SCHEDULE='[{"name":..,"kind":..}]'
    inline_jobs: bool = False          # run jobs in the API process (no separate worker)
    # v2.0 (jwt mode): true lets ANY account register an asset and download its prices (POST /assets,
    # POST /data/ingest); what is registered is shared with every account. Default: administrators only.
    open_asset_registration: bool = False

    # --- operational limits (F0.5). 0 disables a limit. ---
    upload_max_bytes: int = 25 * 1024 * 1024              # CSV uploads (bars, universes attributes / memberships)
    upload_max_archive_bytes: int = 200 * 1024 * 1024     # CVM zips; also the cap of ANY multipart body (middleware)
    request_max_bytes: int = 8 * 1024 * 1024              # any other (JSON) request body
    job_queue_max_pending: int = 50                       # queued jobs; POST /jobs and /experiments refuse above it
    job_timeout_seconds: int = 7200                       # default wall-clock limit of a running job
    job_timeout_overrides: dict[str, int] = {             # per kind (seconds); live max: curves_sync 298 s
        "tesouro_sync": 1800, "curves_sync": 1800, "twse_archive": 1800, "cvm_ipe_refresh": 1800,
        "crosscheck": 1800, "paper_advance": 1800}
    job_timeout_grace_seconds: int = 120                  # after the limit the job is stopped by force (worker exits)
    # per-role PostgreSQL limits (ms), set as connection options by database/session.py; the role is "api" in the API
    # process, "worker" in the worker and its pool children, unset (no limits) in CLI scripts / ingestions
    db_api_statement_timeout_ms: int = 120_000
    db_api_lock_timeout_ms: int = 30_000
    db_api_idle_in_transaction_timeout_ms: int = 600_000
    db_worker_statement_timeout_ms: int = 1_800_000
    db_worker_lock_timeout_ms: int = 120_000
    db_worker_idle_in_transaction_timeout_ms: int = 0
    # B4.1.0b: market-data ingestion on its own session (data/service.py ``ensure_bars``): plan, fetch with no transaction
    # open, then write in one short transaction, under a per-listing advisory lock. False = the previous behaviour (the
    # caller's transaction, network inside it). Lock wait: how long an ingestion waits for another one of the same listing.
    ingest_isolated: bool = True
    ingest_lock_wait_seconds: float = 900.0
    ingest_lock_poll_seconds: float = 0.25
    research_max_workers: int = 8                         # cap of processes per study (0 = no cap)
    worker_instances: int = 1                             # worker processes running at once (CPU budget is shared)
    research_sync_max_cells: int = 400                    # grid combinations accepted by the synchronous /research/*
    research_sync_max_seconds: int = 240                  # time limit of a synchronous study (< nginx 300 s)
    log_json: bool = False
    cors_origins: list[str] = ["http://localhost:5173"]

    # --- B4.4 U6: authentication and per-account separation. "off" = the local single-user API exactly as
    # before (no auth, no owner filter). "jwt" = a bearer token from the site on every request but /health; a missing or
    # invalid configuration refuses to start the API (api/auth.py ``auth_config``). Secrets are SecretStr: never logged.
    auth_mode: str = "off"
    auth_jwt_issuer: str | None = None
    auth_jwt_audience: str | None = None
    auth_jwt_algorithms: list[str] = ["RS256"]
    auth_jwt_jwks_url: str | None = None
    auth_jwt_public_key: SecretStr | None = None      # PEM (public, but kept out of logs / repr like the rest)
    auth_jwt_hs_secret: SecretStr | None = None
    auth_jwt_leeway_seconds: int = 30
    auth_jwt_max_lifetime_seconds: int = 86_400
    auth_jwks_cache_seconds: int = 300
    auth_account_claim: str = "sub"
    auth_admin_claim: str = "lmf_role"
    auth_admin_value: str = "admin"
    auth_legacy_account: str | None = None            # owns the rows with owner_id NULL (created before accounts existed)
    # per-account limits (jwt mode; T5). 0 disables a limit.
    account_request_max_bytes: int = 1024 * 1024      # body of one request of a NON-admin account (413)
    account_job_queue_max_pending: int = 10           # queued jobs of one account (429)
    account_jobs_max_running: int = 2                 # running jobs of one account (the worker leaves the rest queued)

    fred_api_key: SecretStr | None = None
    # Alpaca market data (free plan): credentials only from the environment / .env, never in code
    eia_api_key: SecretStr | None = None         # EIA API v2 (free key); FRED serves WTI/Brent without one
    openfigi_api_key: SecretStr | None = None    # optional (higher OpenFIGI limits); never in code
    # Tiingo: key only stored; no tiingo provider in this version
    tiingo_api_key: SecretStr | None = None
    # J-Quants (JPX): key only stored; no jquants provider in this version
    jquants_api_key: SecretStr | None = None
    # EODHD (free plan): key only stored; no eodhd provider in this version
    eodhd_api_key: SecretStr | None = None
    alpaca_api_key_id: SecretStr | None = None
    alpaca_api_secret_key: SecretStr | None = None
    # IEX feed of the free plan (IEX-only prices/volume, continuous from 2020-07-27). "sip" is supported by the
    # provider but NOT adopted: Alpaca says a paper-only account is entitled to IEX data only (blocked in
    # data/licensing.py)
    alpaca_feed: str = "iex"
    alpaca_data_url: str = "https://data.alpaca.markets"
    alpaca_trading_url: str = "https://paper-api.alpaca.markets"   # assets endpoint (listing exchange)
    # SEC EDGAR fair access: a DECLARED user agent "Organization contact@institution" (no default, never invented)
    sec_user_agent: str | None = None
    sec_max_requests_per_second: float = 8.0     # SEC limit is 10/s per user; kept below it

    # China portal / exchange web sources (tencent, sina, sse_reference; B3.5.4 decision 2026-10-11): an HONEST
    # User-Agent naming the academic project (never a browser string), serial requests >= 4 s apart
    cn_portal_user_agent: str = ""   # no default contact: empty = not configured, the provider refuses to run
    cn_portal_min_interval_seconds: float = 4.0     # floor 4 s (validator): the decision's minimum, never lowered

    @field_validator("cn_portal_min_interval_seconds")
    @classmethod
    def _cn_interval_floor(cls, v: float) -> float:
        if v < 4.0:
            raise ValueError("cn_portal_min_interval_seconds must be >= 4 (CN access rules, decision 2026-10-11)")
        return v

    # Coinbase Exchange PUBLIC market data (coinbase_public; decision 2026-10-15, accepted risk): no account, no key;
    # an HONEST User-Agent naming the academic project, serial requests >= 1 s apart (Coinbase's public limit is
    # 10 requests/s per IP: this stays an order of magnitude below it)
    coinbase_user_agent: str = ""   # no default contact: empty = not configured, the provider refuses to run
    coinbase_min_interval_seconds: float = 1.0      # floor 1 s (validator), never lowered

    @field_validator("coinbase_min_interval_seconds")
    @classmethod
    def _coinbase_interval_floor(cls, v: float) -> float:
        if v < 1.0:
            raise ValueError("coinbase_min_interval_seconds must be >= 1 (Coinbase access rules, decision 2026-10-15)")
        return v

    # Taiwan Stock Exchange OpenAPI (twse_openapi; B3.5.6, Open Government Data License v1.0): only openapi.twse.com.tw,
    # NEVER www.twse.com.tw (its terms forbid automated download); no account, no key. An HONEST User-Agent naming the
    # academic project, serial requests >= 1 s apart (the OpenAPI publishes no limit: kept conservative)
    twse_user_agent: str = ""   # no default contact: empty = not configured, the provider refuses to run
    twse_min_interval_seconds: float = 1.0          # floor 1 s (validator), never lowered

    @field_validator("twse_min_interval_seconds")
    @classmethod
    def _twse_interval_floor(cls, v: float) -> float:
        if v < 1.0:
            raise ValueError("twse_min_interval_seconds must be >= 1 (TWSE OpenAPI access rules, B3.5.6)")
        return v

    # CVM IPE filing index (cvm_ipe; B3.6.4a, dataset licence ("cvm", "ipe_cia_aberta") ODbL): yearly zips of the
    # static open-data portal only (never the linked PDFs); an HONEST User-Agent naming the academic project, serial
    # requests >= 4 s apart (low volume: one file per year)
    cvm_ipe_user_agent: str = ""   # no default contact: empty = not configured, the provider refuses to run
    cvm_ipe_min_interval_seconds: float = 4.0       # floor 4 s (validator), never lowered

    @field_validator("cvm_ipe_min_interval_seconds")
    @classmethod
    def _cvm_ipe_interval_floor(cls, v: float) -> float:
        if v < 4.0:
            raise ValueError("cvm_ipe_min_interval_seconds must be >= 4 (CVM IPE access rule, B3.6.4a)")
        return v

    http_timeout_seconds: float = 30.0
    data_dir: str = "data"  # file cache for bulk downloads (B3 COTAHIST, Tesouro Direto)


@lru_cache
def get_settings() -> Settings:
    return Settings()
