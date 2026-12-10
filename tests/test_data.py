import pandas as pd
import pytest

from stellar import data
from tests.conftest import write_csv


# --- real dataset -------------------------------------------------------------------
def test_real_dataset_schema(real_path):
    raw = data.read_raw(real_path)
    assert list(raw.columns) == ["Temperature", "L", "R", "A_M", "Color", "Spectral_Class", "Type"]


def test_real_dataset_validates(real_path):
    report = data.validate_dataset(data.read_raw(real_path))
    assert report.ok, report.errors
    assert report.n_rows == 240
    assert sum(report.missing_by_column.values()) == 0
    assert report.duplicate_rows == 0


def test_real_dataset_class_balance(real_df):
    assert real_df["Type"].value_counts().to_dict() == {t: 40 for t in range(6)}


def test_ids_are_stable_and_unique(real_df):
    assert real_df[data.ID_COLUMN].is_unique
    assert real_df[data.ID_COLUMN].iloc[0] == "STAR-000"
    assert real_df[data.ID_COLUMN].iloc[-1] == "STAR-239"


def test_raw_colour_values_are_preserved(real_path, real_df):
    raw = data.read_raw(real_path)
    assert (real_df["Color"].to_numpy() == raw["Color"].str.strip().to_numpy()).all()


# --- loading ------------------------------------------------------------------------
def test_explicit_missing_path_raises(tmp_path):
    with pytest.raises(data.DatasetNotFoundError):
        data.resolve_dataset_path(tmp_path / "nope.csv")


def test_env_var_overrides_defaults(tmp_path, monkeypatch, tiny_raw):
    path = write_csv(tmp_path, tiny_raw)
    monkeypatch.setenv(data.ENV_VAR, str(path))
    assert data.resolve_dataset_path() == path


def test_env_var_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(data.ENV_VAR, str(tmp_path / "missing.csv"))
    with pytest.raises(data.DatasetNotFoundError):
        data.resolve_dataset_path()


def test_no_default_file_raises(tmp_path, monkeypatch):
    monkeypatch.delenv(data.ENV_VAR, raising=False)
    monkeypatch.setattr(data, "DEFAULT_CANDIDATES", (tmp_path / "a.csv", tmp_path / "b.csv"))
    with pytest.raises(data.DatasetNotFoundError):
        data.resolve_dataset_path()


def test_empty_file_raises_schema_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(data.DatasetSchemaError):
        data.read_raw(path)


def test_header_whitespace_is_stripped(tmp_path, tiny_raw):
    path = write_csv(tmp_path, tiny_raw.rename(columns={"Type": " Type "}))
    df, report = data.load_dataset(path)
    assert "Type" in df.columns and report.ok


def test_load_tiny_dataset(tmp_path, tiny_raw):
    df, report = data.load_dataset(write_csv(tmp_path, tiny_raw))
    assert len(df) == 6
    assert df["Type_Name"].tolist()[:1] == ["Brown Dwarf"]


# --- validation ---------------------------------------------------------------------
def test_missing_column_is_error(tiny_raw):
    report = data.validate_dataset(tiny_raw.drop(columns=["R"]))
    assert not report.ok
    assert any("R" in e for e in report.errors)


def test_missing_column_blocks_load(tmp_path, tiny_raw):
    with pytest.raises(data.DatasetSchemaError):
        data.load_dataset(write_csv(tmp_path, tiny_raw.drop(columns=["Type"])))


def test_non_numeric_value_is_error(tiny_raw):
    bad = tiny_raw.astype({"L": object})
    bad.loc[0, "L"] = "bright"
    assert any("non-numeric" in e for e in data.validate_dataset(bad).errors)


def test_non_positive_value_is_error(tiny_raw):
    bad = tiny_raw.copy()
    bad.loc[0, "Temperature"] = 0
    assert any("<= 0" in e for e in data.validate_dataset(bad).errors)


def test_missing_values_warn_and_are_dropped(tiny_raw):
    raw = tiny_raw.copy()
    raw.loc[1, "A_M"] = None
    report = data.validate_dataset(raw)
    assert report.ok and report.missing_by_column["A_M"] == 1
    prepared = data.prepare_dataset(raw)
    assert len(prepared) == 5
    assert "STAR-001" not in prepared[data.ID_COLUMN].tolist()  # IDs keep original row positions


def test_duplicates_are_reported(tiny_raw):
    report = data.validate_dataset(pd.concat([tiny_raw, tiny_raw.iloc[[0]]]))
    assert report.duplicate_rows == 1


def test_unknown_type_and_spectral_class_warn(tiny_raw):
    raw = tiny_raw.copy()
    raw.loc[0, "Type"] = 9
    raw.loc[1, "Spectral_Class"] = "X"
    warnings = " ".join(data.validate_dataset(raw).warnings)
    assert "Unknown Type" in warnings and "spectral" in warnings


def test_empty_frame_is_error(tiny_raw):
    assert not data.validate_dataset(tiny_raw.iloc[0:0]).ok


@pytest.mark.parametrize("raw,expected", [("Blue-white", "Blue White"), ("blue  white", "Blue White"),
                                          ("white", "White"), ("Yellowish White", "Yellowish White")])
def test_normalize_color(raw, expected):
    assert data.normalize_color(raw) == expected


def test_summarize(real_df):
    s = data.summarize(real_df)
    assert s["types"]["count"].sum() == len(real_df)
    assert s["spectral"]["count"].sum() == len(real_df)
    assert set(s["numeric"].index) == set(data.NUMERIC_COLUMNS)
