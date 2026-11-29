"""NEFIN and Kenneth French parsers on files with the verified layouts (synthetic values), plus
a network test against the real files."""

import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.factor_libraries import KenFrenchProvider, NEFINProvider, parse_french, parse_nefin

NEFIN = (b'"","Date","Rm_minus_Rf","SMB","HML","WML","IML","Risk_Free"\n'
         b'"1",2001-01-02,0.0066,0.0115,0.006,-0.0049,0.0078,0.00057\n'
         b'"2",2001-01-03,0.0624,0.0383,0.0084,-0.0370,0.0180,0.00057\n')

FRENCH_TEXT = """This file was created by using the 202607 CRSP database.
The Tbill return is the simple daily rate ...

,Mkt-RF,SMB,HML,RF
19260701,    0.09,   -0.23,   -0.28,    0.01
19260702,    0.45,   -99.99,   -0.03,    0.01

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
1927,   29.47,   -2.46,   -3.75,    3.12

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def french_zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Research_Data_Factors_daily.csv", text)
    return buf.getvalue()


def test_parse_nefin_decimal_returns():
    df = parse_nefin(NEFIN)
    assert list(df.index.date) == [date(2001, 1, 2), date(2001, 1, 3)]
    assert df.loc["2001-01-03", "WML"] == pytest.approx(-0.0370)
    with pytest.raises(ProviderError):
        parse_nefin(b'"","Date","SMB"\n"1",2001-01-02,0.1\n')        # layout change is an error


def test_parse_french_first_table_only_and_missing_codes():
    df = parse_french(french_zip(FRENCH_TEXT))
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 2                                               # the annual table is not read
    assert df.loc["1926-07-01", "Mkt-RF"] == pytest.approx(0.09)
    assert np.isnan(df.loc["1926-07-02", "SMB"])                      # -99.99 = missing, not a return
    with pytest.raises(ProviderError):
        parse_french(french_zip("no table here\n"))


def test_catalog_units_and_codes():
    nef = {s.code: s for s in NEFINProvider().series_catalog()}
    assert nef["NEFIN:SMB"].unit == "return_decimal" and nef["NEFIN:SMB"].country == "BR"
    ff = {s.code: s for s in KenFrenchProvider().series_catalog()}
    assert ff["FF:FF5:RMW"].unit == "return_percent" and "FF:MOM:MOM" in ff
    # series codes are looked up upper-cased: every catalog code must already be upper case
    assert all(code == code.upper() for code in list(ff) + list(nef))


@pytest.mark.network
def test_real_factor_files():
    n = NEFINProvider().fetch_series("SMB", date(2020, 1, 1), date(2020, 12, 31))
    assert 240 <= len(n) <= 252 and n["value"].abs().max() < 0.2
    f = KenFrenchProvider().fetch_series("FF3:HML", date(2020, 1, 1), date(2020, 12, 31))
    assert 250 <= len(f) <= 253 and f["value"].abs().max() < 20       # percent units
    m = KenFrenchProvider().fetch_series("MOM:Mom", date(2020, 3, 1), date(2020, 3, 31))
    assert isinstance(m.index, pd.DatetimeIndex) and len(m) > 15
