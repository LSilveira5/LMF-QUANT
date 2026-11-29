"""Phase B: regulatory, fundamental and document data (CVM now; SEC later) with point-in-time access.

These sources are NOT market-data providers: they deliver legal entities, filings (documents with a
receipt date and versions) and reported facts that have two time dimensions - the financial period a
value refers to and the date it became public. See ``base.py`` for the interfaces, ``cvm.py`` for the
CVM open data and ``pit.py`` for the only query path a backtest may use.
"""
