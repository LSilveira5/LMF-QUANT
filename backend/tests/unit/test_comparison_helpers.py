"""Self-test of tests/comparison.py: each helper must fail where it has to, so a green comparison means what its name says."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.comparison import assert_close, assert_equivalent, assert_identical_bits

IDX = pd.date_range("2020-01-01", periods=3, tz="UTC")


def frame(v) -> pd.DataFrame:
    return pd.DataFrame({"a": v, "b": [1.0, 2.0, 3.0]}, index=IDX)


def test_bits_accepts_the_same_values_and_nan_in_the_same_place():
    assert_identical_bits(frame([1.0, np.nan, 3.0]), frame([1.0, np.nan, 3.0]))
    assert_identical_bits(pd.Series([0.1, np.nan], index=IDX[:2]), pd.Series([0.1, np.nan], index=IDX[:2]))


def test_bits_rejects_a_one_ulp_difference_that_assert_close_accepts():
    x = 1.0
    y = float(np.nextafter(1.0, 2.0))
    with pytest.raises(AssertionError, match="differ in bits"):
        assert_identical_bits(frame([x, 2.0, 3.0]), frame([y, 2.0, 3.0]))
    assert_close(frame([x, 2.0, 3.0]), frame([y, 2.0, 3.0]), rtol=1e-12, atol=0.0)
    with pytest.raises(AssertionError):
        assert_close(frame([x, 2.0, 3.0]), frame([y, 2.0, 3.0]), rtol=0.0, atol=0.0)
    pd.testing.assert_frame_equal(frame([x, 2.0, 3.0]), frame([y, 2.0, 3.0]))     # the default pandas check is NOT bit-exact


def test_bits_rejects_negative_zero_against_zero_even_though_they_compare_equal():
    assert -0.0 == 0.0
    with pytest.raises(AssertionError, match="differ in bits"):
        assert_identical_bits(pd.Series([-0.0], index=IDX[:1]), pd.Series([0.0], index=IDX[:1]))
    pd.testing.assert_series_equal(pd.Series([-0.0], index=IDX[:1]), pd.Series([0.0], index=IDX[:1]), check_exact=True)
    assert_close(pd.Series([-0.0], index=IDX[:1]), pd.Series([0.0], index=IDX[:1]), rtol=0.0, atol=0.0)


def test_bits_rejects_nan_in_another_position_and_nan_against_a_number():
    with pytest.raises(AssertionError):
        assert_identical_bits(frame([np.nan, 2.0, 3.0]), frame([1.0, np.nan, 3.0]))
    with pytest.raises(AssertionError):
        assert_identical_bits(frame([np.nan, 2.0, 3.0]), frame([0.0, 2.0, 3.0]))


def test_bits_rejects_different_nan_payloads():
    quiet = np.array([np.nan])
    other = quiet.view("uint64") | np.uint64(1)
    with pytest.raises(AssertionError):
        assert_identical_bits(quiet, other.view("float64"))


def test_bits_rejects_different_labels_columns_order_dtype_and_type():
    base = frame([1.0, 2.0, 3.0])
    with pytest.raises(AssertionError, match="index"):
        assert_identical_bits(base, base.set_axis(IDX + pd.Timedelta(days=1), axis=0))
    with pytest.raises(AssertionError, match="columns"):
        assert_identical_bits(base, base[["b", "a"]])
    with pytest.raises(AssertionError, match="dtype"):
        assert_identical_bits(base, base.astype("float32"))
    with pytest.raises(AssertionError, match="types differ"):
        assert_identical_bits(base, base["a"])


def _objects(*values) -> pd.DataFrame:
    return pd.DataFrame({"a": pd.Series(list(values), dtype=object, index=IDX[:len(values)])})


@pytest.mark.parametrize("left,right", [
    (-0.0, 0.0), (1, 1.0), (True, 1), (None, float("nan")), (pd.NA, None), ("1", 1), ([1, 2], [1.0, 2.0]), ({"a": 1}, {"a": 1.0}),
    (pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-01-01")),
    (pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2019-12-31 21:00", tz="America/Sao_Paulo")),
], ids=["neg_zero", "int_float", "bool_int", "none_nan", "na_none", "str_int", "list", "dict", "naive_ts", "other_zone"])
def test_bits_on_object_columns_compares_the_representation(left, right):
    with pytest.raises(AssertionError, match="object values differ"):
        assert_identical_bits(_objects(left), _objects(right))
    assert_identical_bits(_objects(left), _objects(left))


def test_bits_on_object_columns_rejects_nan_payloads():
    other = np.array([np.nan]).view("uint64") | np.uint64(1)
    with pytest.raises(AssertionError, match="object values differ"):
        assert_identical_bits(_objects(float("nan")), _objects(float(other.view("float64")[0])))


def test_bits_rejects_category_against_object_and_a_time_zone_against_another():
    obj = pd.DataFrame({"a": pd.Series(["x", "y"], dtype=object)})
    with pytest.raises(AssertionError, match="dtypes differ"):
        assert_identical_bits(obj, obj.astype("category"))
    with pytest.raises(AssertionError, match="dtypes differ"):
        assert_identical_bits(obj["a"], obj["a"].astype("category"))
    utc = pd.DataFrame({"a": pd.Series(pd.date_range("2020-01-01", periods=2, tz="UTC"))})
    with pytest.raises(AssertionError, match="dtypes differ"):
        assert_identical_bits(utc, utc.apply(lambda c: c.dt.tz_convert("America/Sao_Paulo")))
    with pytest.raises(AssertionError, match="index"):
        assert_identical_bits(pd.Series([1.0], index=IDX[:1]), pd.Series([1.0], index=IDX[:1].tz_convert("America/Sao_Paulo")))


def test_bits_rejects_negative_zero_in_the_labels():
    with pytest.raises(AssertionError, match="index"):
        assert_identical_bits(pd.Series([1.0], index=pd.Index([-0.0])), pd.Series([1.0], index=pd.Index([0.0])))
    with pytest.raises(AssertionError, match="columns"):
        assert_identical_bits(pd.DataFrame({-0.0: [1.0]}), pd.DataFrame({0.0: [1.0]}))
    with pytest.raises(AssertionError, match="index"):
        assert_identical_bits(pd.Series([1.0], index=pd.Index([1], dtype=object)), pd.Series([1.0], index=pd.Index([1.0], dtype=object)))


def test_close_rejects_nan_position_shape_labels_and_values_outside_the_tolerance():
    with pytest.raises(AssertionError, match="NaN positions"):
        assert_close(np.array([np.nan, 1.0]), np.array([1.0, np.nan]), rtol=1.0, atol=1.0)
    with pytest.raises(AssertionError, match="shapes"):
        assert_close(np.zeros(2), np.zeros(3), rtol=1.0, atol=1.0)
    with pytest.raises(AssertionError, match="index"):
        assert_close(pd.Series([1.0], index=IDX[:1]), pd.Series([1.0], index=IDX[1:2]), rtol=1.0, atol=1.0)
    with pytest.raises(AssertionError, match="outside"):
        assert_close(np.array([1.0]), np.array([1.001]), rtol=1e-6, atol=0.0)
    assert_close(np.array([1.0, np.nan]), np.array([1.0 + 1e-9, np.nan]), rtol=1e-6, atol=0.0)


def test_close_requires_an_explicit_tolerance():
    with pytest.raises(TypeError):
        assert_close(np.zeros(1), np.zeros(1))      # type: ignore[call-arg]


def test_equivalent_compares_only_the_stated_criterion():
    a, b = {"members": ["X"], "equity": 1.0}, {"members": ["X"], "equity": 1.0000001}
    assert_equivalent(a, b, key=lambda r: r["members"])
    assert_equivalent(a, b, key=lambda r: round(r["equity"], 4))
    with pytest.raises(AssertionError, match="not equivalent"):
        assert_equivalent(a, b, key=lambda r: r["equity"])
