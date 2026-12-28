"""Tests for how pandas DataFrames and Series are recorded on spans."""

import json
import subprocess
import sys
import types
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

import traceroot
from traceroot import observe
from traceroot.span_attributes import SpanAttributes
from traceroot.utils import serialize_value


def _cells(series: pd.Series) -> list:
    """Serialized values of a Series, checked to be strict JSON."""
    values = serialize_value(series)["values"]
    json.dumps(values, allow_nan=False)
    return values


class TestDataFrame:
    def test_records_shape_columns_and_rows(self):
        df = pd.DataFrame({"city": ["Seattle", "Tacoma"], "count": [3, 5]})
        assert serialize_value(df) == {
            "type": "DataFrame",
            "shape": [2, 2],
            "columns": ["city", "count"],
            "rows": [["Seattle", 3], ["Tacoma", 5]],
        }

    def test_mixed_numeric_columns_keep_their_types(self):
        big = 2**62 + 1  # not representable as a float
        rows = serialize_value(pd.DataFrame({"i": [big], "f": [0.5], "b": [True]}))["rows"]
        assert rows == [[big, 0.5, True]]
        assert [type(v) for v in rows[0]] == [int, float, bool]

    def test_long_frame_is_cut_and_keeps_its_full_shape(self):
        result = serialize_value(pd.DataFrame({"a": range(11)}))
        assert result["shape"] == [11, 1]
        assert result["rows"] == [[i] for i in range(10)]
        assert "index" not in result

    def test_wide_frame_is_cut_and_keeps_its_full_shape(self):
        result = serialize_value(pd.DataFrame(np.zeros((1, 51))))
        assert result["shape"] == [1, 51]
        assert result["columns"] == list(range(50))
        assert len(result["rows"][0]) == 50

    def test_meaningful_index_is_recorded(self):
        result = serialize_value(pd.DataFrame({"a": [1, 2]}).describe())
        assert result["index"][:3] == ["count", "mean", "std"]

    def test_filtered_rows_keep_their_labels(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        assert serialize_value(df[df["a"] != 2])["index"] == [0, 2]

    def test_multi_index_rows_and_columns(self):
        df = pd.DataFrame({"a": [1, 1], "b": [2, 3], "c": [4, 5]})
        result = serialize_value(df.groupby(["a", "b"]).agg({"c": ["sum", "max"]}))
        assert result["columns"] == [["c", "sum"], ["c", "max"]]
        assert result["index"] == [[1, 2], [1, 3]]
        assert result["rows"] == [[4, 4], [5, 5]]

    def test_repeated_column_names(self):
        result = serialize_value(pd.DataFrame([[1, 2]], columns=["a", "a"]))
        assert result["columns"] == ["a", "a"]
        assert result["rows"] == [[1, 2]]

    @pytest.mark.parametrize(
        ("df", "shape", "rows"),
        [
            (pd.DataFrame(), [0, 0], []),
            (pd.DataFrame({"a": []}), [0, 1], []),
            (pd.DataFrame(index=range(2)), [2, 0], [[], []]),
        ],
    )
    def test_empty_frames(self, df, shape, rows):
        result = serialize_value(df)
        assert result["shape"] == shape
        assert result["rows"] == rows

    def test_input_is_not_changed(self):
        df = pd.DataFrame({"a": [1, None], "b": ["x", "y"]}, index=["r", "s"])
        before = df.copy(deep=True)
        serialize_value(df)
        pd.testing.assert_frame_equal(df, before)

    def test_frame_that_contains_itself(self):
        df = pd.DataFrame({"a": [None]}, dtype=object)
        df.iat[0, 0] = df
        assert serialize_value(df)["rows"] == [["<circular ref: DataFrame>"]]

    def test_same_frame_twice_is_not_circular(self):
        df = pd.DataFrame({"a": [1]})
        first, second = serialize_value([df, df])
        assert first == second
        assert first["rows"] == [[1]]

    def test_inside_other_values(self):
        @dataclass
        class Batch:
            frame: pd.DataFrame

        df = pd.DataFrame({"a": [1]})
        expected = serialize_value(df)
        assert serialize_value({"x": [df]}) == {"x": [expected]}
        assert serialize_value(Batch(df)) == {"frame": expected}


class TestSeries:
    def test_records_name_and_values(self):
        assert serialize_value(pd.Series([3, 5], name="count")) == {
            "type": "Series",
            "shape": [2],
            "name": "count",
            "values": [3, 5],
        }

    def test_labels_are_recorded(self):
        result = serialize_value(pd.Series(["b", "a", "b"]).value_counts())
        assert result["index"] == ["b", "a"]
        assert result["values"] == [2, 1]

    def test_labels_equal_to_row_numbers_are_still_recorded(self):
        # False == 0 and True == 1, so comparing with the row numbers would drop these.
        index = serialize_value(pd.Series([5, 6], index=[False, True]))["index"]
        assert index == [False, True]
        assert all(isinstance(label, bool) for label in index)

    def test_long_series_is_cut(self):
        result = serialize_value(pd.Series(range(11)))
        assert result["shape"] == [11]
        assert result["values"] == list(range(10))


class TestCells:
    def test_non_finite_floats_match_plain_floats(self):
        assert _cells(pd.Series([np.nan, np.inf, -np.inf])) == ["NaN", "Infinity", "-Infinity"]

    @pytest.mark.parametrize("dtype", ["Int64", "boolean", "string"])
    def test_missing_nullable_values_are_null(self, dtype):
        assert _cells(pd.Series([pd.NA], dtype=dtype)) == [None]

    def test_datetimes(self):
        naive = pd.Series(pd.to_datetime(["2026-01-01", None]))
        assert _cells(naive) == ["2026-01-01T00:00:00", None]
        aware = pd.Series(pd.to_datetime(["2026-01-01"]).tz_localize("UTC"))
        assert _cells(aware) == ["2026-01-01T00:00:00+00:00"]

    def test_pandas_scalars_are_text(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # reading every attribute of a Period warns
            assert _cells(pd.Series(pd.to_timedelta([1], unit="h"))) == ["0 days 01:00:00"]
            assert _cells(pd.Series(pd.period_range("2026", periods=1, freq="D"))) == ["2026-01-01"]
            assert _cells(pd.Series(pd.interval_range(0, 1))) == ["(0, 1]"]

    def test_categorical(self):
        assert _cells(pd.Series(pd.Categorical(["a", "b"]))) == ["a", "b"]

    def test_numpy_scalars_are_numbers(self):
        values = _cells(pd.Series([np.int64(3), np.float32(0.5), np.bool_(True)], dtype=object))
        assert values == [3, 0.5, True]
        assert _cells(pd.Series(pd.arrays.SparseArray([0, 1]))) == [0, 1]

    def test_nested_python_values(self):
        assert _cells(pd.Series([{"k": (1, 2)}, None])) == [{"k": [1, 2]}, None]

    def test_unreadable_cell_keeps_the_rest(self):
        class Unreadable:
            __slots__ = ("x",)

            def __getattribute__(self, name):
                if name == "x":
                    raise RuntimeError("closed")
                return super().__getattribute__(name)

        broken, kept = _cells(pd.Series([Unreadable(), 1], dtype=object))
        assert broken.endswith("Unreadable>")
        assert kept == 1


class TestSafety:
    def test_broken_subclass_does_not_raise(self):
        class Broken(pd.DataFrame):
            @property
            def shape(self):
                raise RuntimeError("no shape")

        assert serialize_value(Broken({"a": [1]})).endswith("Broken>")

    def test_subclass_records_its_own_name(self):
        class Orders(pd.DataFrame):
            pass

        result = serialize_value(Orders({"a": [1]}))
        assert result["type"] == "Orders"
        assert result["rows"] == [[1]]

    @pytest.mark.parametrize("module", [None, types.ModuleType("pandas")])
    def test_pandas_missing_or_still_importing(self, monkeypatch, module):
        class Plain:
            def __init__(self):
                self.a = 1

        monkeypatch.setitem(sys.modules, "pandas", module)
        assert serialize_value(Plain()) == {"a": 1}

    def test_sdk_does_not_import_pandas(self):
        code = (
            "import sys; sys.modules['pandas'] = None\n"
            "from traceroot.utils import serialize_value\n"
            "class Plain: pass\n"
            "p = Plain(); p.a = 1\n"
            "assert serialize_value(p) == {'a': 1}\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


class TestSpans:
    @staticmethod
    def _attributes(exporter) -> dict:
        (span,) = exporter.get_finished_spans()
        return span.attributes

    def test_observe_records_input_and_output(self, memory_exporter):
        @observe()
        def double(df):
            return df * 2

        df = pd.DataFrame({"a": [1, 2]})
        pd.testing.assert_frame_equal(double(df), pd.DataFrame({"a": [2, 4]}))

        attributes = self._attributes(memory_exporter)
        recorded = json.loads(attributes[SpanAttributes.SPAN_INPUT])
        assert recorded["df"]["rows"] == [[1], [2]]
        assert json.loads(attributes[SpanAttributes.SPAN_OUTPUT])["rows"] == [[2], [4]]

    async def test_async_observe_records_a_series(self, memory_exporter):
        @observe()
        async def pick(df):
            return df["a"]

        await pick(pd.DataFrame({"a": [1, 2]}))
        output = json.loads(self._attributes(memory_exporter)[SpanAttributes.SPAN_OUTPUT])
        assert output["values"] == [1, 2]

    def test_llm_span_output_with_a_choices_column(self, memory_exporter):
        # The finish reason lookup reads ``output.choices``, which here is a column.
        @observe(type="llm")
        def rank():
            return pd.DataFrame({"choices": ["x"]})

        rank()
        output = json.loads(self._attributes(memory_exporter)[SpanAttributes.SPAN_OUTPUT])
        assert output["rows"] == [["x"]]

    def test_update_current_span(self, memory_exporter):
        df = pd.DataFrame({"a": [1]})

        @observe(capture_input=False, capture_output=False)
        def step():
            traceroot.update_current_span(input=df, output=df["a"], metadata={"df": df})

        step()
        attributes = self._attributes(memory_exporter)
        assert json.loads(attributes[SpanAttributes.SPAN_INPUT])["rows"] == [[1]]
        assert json.loads(attributes[SpanAttributes.SPAN_OUTPUT])["values"] == [1]
        assert json.loads(attributes[SpanAttributes.SPAN_METADATA])["df"]["rows"] == [[1]]
