FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Test runner (docker compose run --rm test): the same lock plus the dev group. tests/ is excluded from the build
# context (.dockerignore) and src/ is overridden by the working tree: both are bind-mounted by the compose service,
# so the suite always runs against the checked-out code. Never deployed.
FROM base AS test
RUN uv sync --frozen --no-install-project
COPY . .
RUN uv sync --frozen
CMD ["uv", "run", "--no-sync", "pytest"]

# Production image (the default target: last stage)
FROM base AS production
COPY . .
RUN uv sync --frozen --no-dev
EXPOSE 8000
# Apply migrations, then serve. Secrets come from the environment (.env), never the image.
# B4.4: LMF_MIGRATE_ON_START=false skips the migration (hosted deployments run `alembic upgrade head` as a
# separate step with LMF_MIGRATION_DATABASE_URL = the schema-owner role); unset / anything else = the previous behaviour.
CMD ["sh", "-c", "if [ \"${LMF_MIGRATE_ON_START:-true}\" != \"false\" ]; then uv run --no-sync alembic upgrade head || exit $?; fi; uv run --no-sync uvicorn lmf_quant.api.main:app --host 0.0.0.0 --port 8000"]
