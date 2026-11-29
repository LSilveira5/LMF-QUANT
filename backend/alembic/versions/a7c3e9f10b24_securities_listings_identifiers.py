"""securities, listing identity and identifier history (multi-asset B2)

Revision ID: a7c3e9f10b24
Revises: e81b0c2d4f19
Create Date: 2026-09-24 18:00:00

``assets`` keeps its name and becomes explicitly the LISTING table. New: ``securities``
(economic instrument), ``asset_identifiers`` (identifiers with validity) and listing columns.
The (symbol, exchange) uniqueness applies to ACTIVE listings only, so a ticker re-used by a
different instrument on the same venue can be modelled as a new listing.

Backfill (documented rules, nothing inferred beyond them):
* instrument_type: B3 COTAHIST registrations use the BDI code recorded at registration
  (02 -> STOCK, 34 -> BDR, 12/14 -> FUND: BDI 14 mixes ETFs with FIAGRO/FIP/FIDC); the other
  listings map their existing asset_class, with the source saying so.
* BDI 14 listings previously stored as asset_class 'etf' become 'fund'.
* calendar / listing_country: from the venue (ISO 10383 MIC -> country; exchange_calendars).
* securities: one per ISIN recorded at registration (COTAHIST reference, fixed income terms).
"""
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = 'a7c3e9f10b24'
down_revision: str | Sequence[str] | None = 'e81b0c2d4f19'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# frozen copy of data/calendars.VENUES at this revision (migrations must not change with app code)
VENUES = {
    "BVMF": ("BR", "BVMF"), "TESOURO_DIRETO": ("BR", None),
    "XNYS": ("US", "XNYS"), "XNAS": ("US", "XNYS"), "ARCX": ("US", "XNYS"), "XASE": ("US", "XNYS"),
    "BATS": ("US", "XNYS"), "XLON": ("GB", "XLON"), "XETR": ("DE", "XETR"), "XAMS": ("NL", "XAMS"),
    "XPAR": ("FR", "XPAR"), "XMIL": ("IT", "XMIL"), "XSWX": ("CH", "XSWX"), "XDUB": ("IE", "XDUB"),
    "XTSE": ("CA", "XTSE"), "CCC": (None, "24/7"), "BINANCE": (None, "24/7"), "COINBASE": (None, "24/7"),
    "KRAKEN": (None, "24/7"), "CRYPTO": (None, "24/7"),
}
CLASS_TO_TYPE = {
    "equity": "STOCK", "etf": "ETF", "fund": "FUND", "index": "INDEX", "fixed_income": "BOND", "fx": "FX",
    "rate": "RATE", "crypto": "CRYPTO_SPOT", "commodity": "COMMODITY_SPOT", "future": "OTHER", "other": "OTHER",
}
BDI_TYPE = {"02": "STOCK", "34": "BDR", "12": "FUND", "14": "FUND"}


def upgrade() -> None:
    op.create_table(
        'securities',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('isin', sa.String(length=12), nullable=True),
        sa.Column('name', sa.String(length=200), nullable=True),
        sa.Column('classification', sa.String(length=30), nullable=True),
        sa.Column('classification_source', sa.String(length=200), nullable=True),
        sa.Column('domicile_country', sa.String(length=2), nullable=True),
        sa.Column('fund_currency', sa.String(length=10), nullable=True),
        sa.Column('metadata', JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    )
    op.create_index('uq_securities_isin', 'securities', ['isin'], unique=True,
                    postgresql_where=sa.text('isin IS NOT NULL'))

    op.add_column('assets', sa.Column('security_id', sa.Integer(),
                                      sa.ForeignKey('securities.id', ondelete='SET NULL'), nullable=True))
    op.create_index('ix_assets_security_id', 'assets', ['security_id'])
    op.add_column('assets', sa.Column('instrument_type', sa.String(length=30), nullable=True))
    op.add_column('assets', sa.Column('instrument_type_source', sa.String(length=200), nullable=True))
    op.add_column('assets', sa.Column('listing_country', sa.String(length=2), nullable=True))
    op.add_column('assets', sa.Column('settlement_currency', sa.String(length=10), nullable=True))
    op.add_column('assets', sa.Column('price_scale', sa.Double(), nullable=False, server_default=sa.text('1.0')))
    op.add_column('assets', sa.Column('calendar', sa.String(length=20), nullable=True))

    op.create_table(
        'asset_identifiers',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='CASCADE'), nullable=True),
        sa.Column('security_id', sa.Integer(), sa.ForeignKey('securities.id', ondelete='CASCADE'), nullable=True),
        sa.Column('id_type', sa.String(length=12), nullable=False),
        sa.Column('value', sa.String(length=50), nullable=False),
        sa.Column('valid_from', sa.Date(), nullable=True),
        sa.Column('valid_to', sa.Date(), nullable=True),
        sa.Column('source', sa.String(length=200), nullable=False),
        sa.Column('recorded_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('(asset_id IS NULL) <> (security_id IS NULL)', name='ck_asset_identifiers_owner'),
    )
    op.create_index('ix_asset_identifiers_asset_id', 'asset_identifiers', ['asset_id'])
    op.create_index('ix_asset_identifiers_security_id', 'asset_identifiers', ['security_id'])
    op.create_index('ix_asset_identifiers_value', 'asset_identifiers', ['value'])

    op.drop_constraint('uq_assets_symbol_exchange', 'assets', type_='unique')
    op.create_index('uq_assets_active_symbol_exchange', 'assets', ['symbol', 'exchange'], unique=True,
                    postgresql_where=sa.text('is_active'))

    conn = op.get_bind()
    # instrument type: B3 BDI recorded at registration first, then the legacy asset class
    for bdi, itype in BDI_TYPE.items():
        conn.execute(sa.text(
            "UPDATE assets SET instrument_type = :t, instrument_type_source = :src "
            "WHERE metadata->>'bdi' = :b"),
            {"t": itype, "b": bdi, "src": f"b3_cotahist: BDI {bdi} recorded at registration"
             + (" (ETF, FIAGRO, FIP, FIDC... not distinguishable by BDI)" if bdi in ("12", "14") else "")})
    conn.execute(sa.text(
        "UPDATE assets SET asset_class = 'fund' WHERE metadata->>'bdi' = '14' AND asset_class = 'etf'"))
    for cls, itype in CLASS_TO_TYPE.items():
        conn.execute(sa.text(
            "UPDATE assets SET instrument_type = :t, instrument_type_source = :src "
            "WHERE instrument_type IS NULL AND asset_class = :c"),
            {"t": itype, "c": cls, "src": f"migration a7c3e9f10b24: asset_class '{cls}' as classified at registration"})
    for mic, (country, cal) in VENUES.items():
        conn.execute(sa.text("UPDATE assets SET listing_country = :k, calendar = :c WHERE exchange = :m"),
                     {"k": country, "c": cal, "m": mic})
    # securities from ISINs recorded with the listing (COTAHIST reference data, fixed income terms)
    conn.execute(sa.text("""
        INSERT INTO securities (isin, name, metadata)
        SELECT DISTINCT ON (isin) isin, name, jsonb_build_object('source', src)
        FROM (
            SELECT a.metadata->>'isin' AS isin, a.name, 'b3_cotahist reference recorded at registration' AS src, a.id
            FROM assets a WHERE coalesce(a.metadata->>'isin', '') <> ''
            UNION ALL
            SELECT f.isin, a.name, 'fixed income terms', a.id
            FROM fixed_income_instruments f JOIN assets a ON a.id = f.asset_id WHERE coalesce(f.isin, '') <> ''
        ) x ORDER BY isin, id
    """))
    conn.execute(sa.text("""
        UPDATE assets a SET security_id = s.id FROM securities s
        WHERE s.isin = a.metadata->>'isin'
    """))
    conn.execute(sa.text("""
        UPDATE assets a SET security_id = s.id FROM securities s, fixed_income_instruments f
        WHERE f.asset_id = a.id AND s.isin = f.isin AND a.security_id IS NULL
    """))


def downgrade() -> None:
    op.drop_index('uq_assets_active_symbol_exchange', table_name='assets')
    op.create_unique_constraint('uq_assets_symbol_exchange', 'assets', ['symbol', 'exchange'])
    op.drop_table('asset_identifiers')
    op.drop_index('ix_assets_security_id', table_name='assets')
    for col in ('calendar', 'price_scale', 'settlement_currency', 'listing_country', 'instrument_type_source',
                'instrument_type', 'security_id'):
        op.drop_column('assets', col)
    op.drop_index('uq_securities_isin', table_name='securities')
    op.drop_table('securities')
