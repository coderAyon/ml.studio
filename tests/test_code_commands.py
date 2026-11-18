import numpy as np
import pandas as pd
import pytest

from mlstudio.code_commands import CodeCommands


@pytest.fixture
def frame():
    return pd.DataFrame({
        "age": [10.0, np.nan, 30.0],
        "city": ["A", None, "A"],
        "unused": [1, 2, 3],
    })


def test_drop_and_keep_columns_return_new_frames_without_changing_source(frame):
    commands = CodeCommands()

    dropped = commands.drop_column(frame, "unused")
    kept = commands.keep_columns(frame, ["city", "age"])

    assert list(dropped.columns) == ["age", "city"]
    assert list(kept.columns) == ["city", "age"]
    assert list(frame.columns) == ["age", "city", "unused"]


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("mean", 20.0), ("median", 20.0), ("mode", 10.0)],
)
def test_fill_missing_supports_mean_median_mode_and_preserves_input(frame, strategy, expected):
    filled = CodeCommands().fill_missing(frame, "age", strategy=strategy)

    assert filled.age.tolist() == [10.0, expected, 30.0]
    assert pd.isna(frame.age.iloc[1])


def test_fill_missing_auto_uses_numeric_median_and_category_mode(frame):
    filled = CodeCommands().fill_missing(frame, strategy="auto")

    assert filled.age.tolist() == [10.0, 20.0, 30.0]
    assert filled.city.tolist() == ["A", "A", "A"]
    assert pd.isna(frame.city.iloc[1])


def test_replace_scale_encode_convert_and_duplicate_commands_compute_results(frame):
    commands = CodeCommands()
    replaced = commands.replace_values(frame, "city", "A", "North")
    scaled = commands.normalize(frame, "age", method="minmax")
    encoded = commands.one_hot_encode(frame, "city")
    converted = commands.convert_type(frame, "unused", "category")

    assert replaced.city.iloc[0] == "North"
    assert scaled.age.iloc[0] == 0 and scaled.age.iloc[2] == 1
    assert "city_A" in encoded.columns and "city_B" not in encoded.columns
    assert str(converted.unused.dtype) == "category"
    assert list(frame.city.dropna().unique()) == ["A"]


def test_map_values_encodes_yes_no_preserves_missing_and_source():
    source = pd.DataFrame({"RainToday": ["No", "Yes", None, "No"]})

    mapped = CodeCommands().map_values(source, "RainToday", {"No": 0, "Yes": 1})

    assert mapped.RainToday.iloc[[0, 1, 3]].tolist() == [0, 1, 0]
    assert pd.isna(mapped.RainToday.iloc[2])
    assert source.RainToday.iloc[[0, 1, 3]].tolist() == ["No", "Yes", "No"]
    assert pd.isna(source.RainToday.iloc[2])


def test_map_values_reports_categories_that_would_be_lost():
    source = pd.DataFrame({"RainToday": ["No", "Yes", "Maybe", None]})

    with pytest.raises(ValueError, match="Unmapped values.*Maybe"):
        CodeCommands().map_values(source, "RainToday", {"No": 0, "Yes": 1})

    kept = CodeCommands().map_values(source, "RainToday", {"No": 0, "Yes": 1}, unmatched="keep")
    assert kept.RainToday.iloc[:3].tolist() == [0, 1, "Maybe"]
    assert pd.isna(kept.RainToday.iloc[3])


def test_unknown_command_column_and_strategy_give_specific_suggestions(frame):
    commands = CodeCommands()

    with pytest.raises(AttributeError, match="drop_colum"):
        commands.drop_colum(frame, "unused")
    with pytest.raises(ValueError, match="did you mean `age`"):
        commands.fill_missing(frame, "agge", strategy="median")
    with pytest.raises(ValueError, match="Did you mean `median`"):
        commands.fill_missing(frame, "age", strategy="medain")


def test_row_and_label_commands_return_expected_rows_and_names(frame):
    commands = CodeCommands()
    with_duplicates = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    complete = commands.drop_missing_rows(with_duplicates, columns="age")
    unique = commands.remove_duplicates(with_duplicates)
    renamed = commands.rename_column(frame, "age", "years")
    help_text = commands.help("fill_missing")

    assert len(complete) == 3
    assert len(unique) == 3
    assert "years" in renamed.columns and "age" not in renamed.columns
    assert "median" in help_text and "ml.fill_missing" in help_text


def test_outlier_and_log_commands_change_only_the_returned_copy():
    commands = CodeCommands()
    source = pd.DataFrame({"value": [1., 2., 3., 4., 5., 6., 7., 8., 1000.]})

    capped = commands.cap_outliers(source, "value")
    dropped = commands.drop_outliers(source, "value")
    logged = commands.log_transform(source, "value")

    assert capped.value.iloc[-1] == 13
    assert len(dropped) == 8
    assert logged.value.iloc[0] == pytest.approx(np.log1p(1))
    assert source.value.iloc[-1] == 1000


def test_auto_missing_fill_uses_mode_for_boolean_columns():
    source = pd.DataFrame({"consent": pd.Series([True, pd.NA, False], dtype="boolean")})

    filled = CodeCommands().fill_missing(source, strategy="auto")

    assert filled.consent.tolist() == [True, False, False]
    assert pd.isna(source.consent.iloc[1])
