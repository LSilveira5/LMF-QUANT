"""asset sources: one asset per instrument, several providers

Creates ``asset_sources`` (primary/secondary providers of an asset) and ``source_bars``
(bars of secondary providers). Registers the current provider of every asset as its primary
source, then UNIFIES duplicates: assets that are the same instrument registered through
different providers (same ticker after removing provider suffixes .SA/.B3, same exchange and
currency). The asset whose provider supplies corporate actions (Yahoo) stays; each duplicate
becomes a secondary source of it, with its symbol kept as ``alias`` (so PETR4.B3 still reads
the COTAHIST data), its bars MOVED to ``source_bars`` and its ingestion records re-pointed.
Price data is not deleted.

Revision ID: b7a1c2d3e4f5
Revises: 613d3b914218
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b7a1c2d3e4f5"
down_revision: Union[str, Sequence[str], None] = "613d3b914218"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SUFFIXES = (".SA", ".B3")
CORPORATE_ACTION_PROVIDERS = ("yahoo",)  # providers whose bars carry dividends and splits


def _key(symbol: str) -> str:
    s = symbol.upper()
    for suf in SUFFIXES:
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def upgrade() -> None:
    op.create_table(
        "asset_sources",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("asset_id", sa.Integer(), sa.ForeignKey("assets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("provider_id", sa.Integer(), sa.ForeignKey("data_providers.id"), nullable=False),
        sa.Column("provider_symbol", sa.String(50), nullable=False),
        sa.Column("role", sa.String(10), nullable=False),
        sa.Column("price_basis", sa.String(30), nullable=False),
        sa.Column("alias", sa.String(50), nullable=True, unique=True),
        sa.Column("added_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="{}"),
        sa.UniqueConstraint("asset_id", "provider_id", name="uq_asset_sources_asset_provider"),
    )
    op.create_index("ix_asset_sources_asset_id", "asset_sources", ["asset_id"])
    op.create_table(
        "source_bars",
        sa.Column("asset_id", sa.Integer(), sa.ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("provider_id", sa.Integer(), sa.ForeignKey("data_providers.id"), primary_key=True),
        sa.Column("frequency", sa.String(5), primary_key=True),
        sa.Column("ts", sa.DateTime(timezone=True), primary_key=True),
        *[sa.Column(c, sa.Double(), nullable=True) for c in ("open", "high", "low")],
        sa.Column("close", sa.Double(), nullable=False),
        *[sa.Column(c, sa.Double(), nullable=True) for c in ("adj_close", "volume")],
        sa.Column("dividends", sa.Double(), nullable=False, server_default="0"),
        sa.Column("split_ratio", sa.Double(), nullable=False, server_default="1"),
        *[sa.Column(c, sa.Double(), nullable=True) for c in ("bid", "ask")],
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )

    conn = op.get_bind()
    # 1. primary source of every asset that has a provider
    conn.execute(sa.text("""
        INSERT INTO asset_sources (asset_id, provider_id, provider_symbol, role, price_basis)
        SELECT a.id, a.provider_id, COALESCE(a.provider_symbol, a.symbol), 'primary',
               COALESCE(a.metadata->>'price_basis', 'provider')
        FROM assets a WHERE a.provider_id IS NOT NULL
    """))

    # 2. unify duplicates
    rows = conn.execute(sa.text("""
        SELECT a.id, a.symbol, a.exchange, a.currency, a.asset_class, p.code
        FROM assets a LEFT JOIN data_providers p ON p.id = a.provider_id
        WHERE a.asset_class <> 'fixed_income' AND a.provider_id IS NOT NULL
        ORDER BY a.id
    """)).all()
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((_key(r.symbol), r.exchange, r.currency), []).append(r)
    for (key, _, _), members in groups.items():
        if len(members) < 2:
            continue
        keep = next((m for m in members if m.code in CORPORATE_ACTION_PROVIDERS and m.symbol == key),
                    next((m for m in members if m.code in CORPORATE_ACTION_PROVIDERS), members[0]))
        for m in members:
            if m.id == keep.id:
                continue
            p = {"keep": keep.id, "dup": m.id}
            conn.execute(sa.text("""
                UPDATE asset_sources SET asset_id = :keep, role = 'secondary', alias = a.symbol
                FROM assets a WHERE a.id = :dup AND asset_sources.asset_id = :dup
            """), p)
            conn.execute(sa.text("""
                INSERT INTO source_bars (asset_id, provider_id, frequency, ts, open, high, low, close, adj_close,
                                         volume, dividends, split_ratio, bid, ask, ingested_at)
                SELECT :keep, a.provider_id, b.frequency, b.ts, b.open, b.high, b.low, b.close, b.adj_close,
                       b.volume, b.dividends, b.split_ratio, b.bid, b.ask, b.ingested_at
                FROM price_bars b JOIN assets a ON a.id = b.asset_id WHERE b.asset_id = :dup
            """), p)
            conn.execute(sa.text("UPDATE data_ingestions SET asset_id = :keep WHERE asset_id = :dup"), p)
            conn.execute(sa.text("UPDATE assets SET default_benchmark_id = :keep WHERE default_benchmark_id = :dup"), p)
            conn.execute(sa.text("""
                UPDATE assets SET metadata = COALESCE(assets.metadata, '{}'::jsonb) ||
                    jsonb_build_object('merged', COALESCE(assets.metadata->'merged', '[]'::jsonb) ||
                        jsonb_build_array(jsonb_build_object('symbol', d.symbol, 'name', d.name, 'provider', CAST(:code AS text))))
                FROM assets d WHERE assets.id = :keep AND d.id = :dup
            """), {**p, "code": m.code})
            # the duplicate's price_bars were copied above; its quality reports are derived data
            conn.execute(sa.text("DELETE FROM assets WHERE id = :dup"), p)


def downgrade() -> None:
    op.drop_table("source_bars")
    op.drop_index("ix_asset_sources_asset_id", table_name="asset_sources")
    op.drop_table("asset_sources")
