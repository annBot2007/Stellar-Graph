"""Dataset loading and validation.

The schema below was read from the project's own CSV (``Stars.csv``):

    Temperature,L,R,A_M,Color,Spectral_Class,Type

Meanings and units follow the Kaggle "Star Type Classification" dataset description:
Temperature in kelvin, L and R relative to the Sun, A_M absolute magnitude, and
Type an integer code 0-5. The dataset contains no star names, so every record is
identified by a stable ID derived from its row position in the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the loader looks, in order. ``Stars.csv`` in the project root is where the
# dataset lives today; ``data/stars.csv`` is accepted too. STELLARGRAPH_DATA overrides both.
DEFAULT_CANDIDATES = (
    PROJECT_ROOT / "Stars.csv",
    PROJECT_ROOT / "data" / "stars.csv",
)
ENV_VAR = "STELLARGRAPH_DATA"

NUMERIC_COLUMNS = ("Temperature", "L", "R", "A_M")
CATEGORICAL_COLUMNS = ("Color", "Spectral_Class")
LABEL_COLUMN = "Type"
REQUIRED_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + (LABEL_COLUMN,)

# Physically these must be strictly positive (they are also log-scaled later).
POSITIVE_COLUMNS = ("Temperature", "L", "R")

ID_COLUMN = "star_id"
TYPE_NAME_COLUMN = "Type_Name"
COLOR_NORM_COLUMN = "Color_Normalized"

# Label meanings as documented for the Kaggle Star Type Classification dataset.
TYPE_NAMES = {
    0: "Brown Dwarf",
    1: "Red Dwarf",
    2: "White Dwarf",
    3: "Main Sequence",
    4: "Supergiant",
    5: "Hypergiant",
}
SPECTRAL_ORDER = ("O", "B", "A", "F", "G", "K", "M")

COLUMN_DESCRIPTIONS = {
    "Temperature": "Surface temperature (K)",
    "L": "Luminosity relative to the Sun (L/L☉)",
    "R": "Radius relative to the Sun (R/R☉)",
    "A_M": "Absolute magnitude (Mv)",
    "Color": "Observed colour label (raw text from the file)",
    "Spectral_Class": "Spectral class (O, B, A, F, G, K, M)",
    "Type": "Reference star type code (0-5); used only as a label, never as a graph feature",
}


class DatasetNotFoundError(FileNotFoundError):
    """Raised when no dataset file can be located."""


class DatasetSchemaError(ValueError):
    """Raised when the file cannot be used because required columns are missing."""


@dataclass
class ValidationReport:
    """Outcome of :func:`validate_dataset`. ``errors`` block use; ``warnings`` do not."""

    n_rows: int = 0
    n_columns: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_by_column: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def resolve_dataset_path(path: str | os.PathLike | None = None) -> Path:
    """Return the dataset path: explicit argument, then $STELLARGRAPH_DATA, then defaults."""
    if path is not None:
        candidate = Path(path)
        if not candidate.is_file():
            raise DatasetNotFoundError(f"Dataset file not found: {candidate}")
        return candidate

    env_value = os.environ.get(ENV_VAR)
    if env_value:
        candidate = Path(env_value)
        if not candidate.is_file():
            raise DatasetNotFoundError(f"{ENV_VAR} points to a missing file: {candidate}")
        return candidate

    for candidate in DEFAULT_CANDIDATES:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_CANDIDATES)
    raise DatasetNotFoundError(f"No dataset found. Looked for: {searched}")


def read_raw(path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Read the CSV exactly as stored, with surrounding whitespace stripped from headers."""
    resolved = resolve_dataset_path(path)
    try:
        df = pd.read_csv(resolved)
    except pd.errors.EmptyDataError as exc:
        raise DatasetSchemaError(f"Dataset file is empty: {resolved}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    return df


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Check schema, types, missing values, duplicates and physical plausibility."""
    report = ValidationReport(n_rows=len(df), n_columns=df.shape[1])

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.errors.append(f"Missing required columns: {', '.join(missing_cols)}")
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra_cols:
        report.warnings.append(f"Extra columns ignored: {', '.join(extra_cols)}")

    if len(df) == 0:
        report.errors.append("Dataset has no rows.")

    report.missing_by_column = {c: int(df[c].isna().sum()) for c in df.columns}
    total_missing = sum(report.missing_by_column.values())
    if total_missing:
        report.warnings.append(f"{total_missing} missing values; affected rows are dropped on load.")

    report.duplicate_rows = int(df.duplicated().sum())
    if report.duplicate_rows:
        report.warnings.append(
            f"{report.duplicate_rows} exact duplicate rows found; they are kept (each is its own record)."
        )

    for col in NUMERIC_COLUMNS + (LABEL_COLUMN,):
        if col not in df.columns:
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = int((coerced.isna() & df[col].notna()).sum())
        if bad:
            report.errors.append(f"Column '{col}' has {bad} non-numeric values.")

    for col in POSITIVE_COLUMNS:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        nonpositive = int((values <= 0).sum())
        if nonpositive:
            report.errors.append(f"Column '{col}' has {nonpositive} values <= 0 (must be positive).")

    if LABEL_COLUMN in df.columns:
        labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce").dropna()
        unknown = sorted(set(labels.unique()) - set(TYPE_NAMES))
        if unknown:
            report.warnings.append(f"Unknown Type codes present: {unknown}")

    if "Spectral_Class" in df.columns:
        classes = df["Spectral_Class"].dropna().astype(str).str.strip()
        unknown = sorted(set(classes.unique()) - set(SPECTRAL_ORDER))
        if unknown:
            report.warnings.append(f"Unexpected spectral classes: {unknown}")

    if "Color" in df.columns:
        raw = df["Color"].dropna().astype(str)
        n_raw = raw.nunique()
        n_norm = raw.map(normalize_color).nunique()
        if n_norm < n_raw:
            report.warnings.append(
                f"'Color' has {n_raw} raw spellings that reduce to {n_norm} after normalising "
                "case, hyphens and spacing (raw values are kept)."
            )

    return report


def normalize_color(value: object) -> str:
    """Normalise a colour label's case, hyphens and spacing, e.g. 'Blue-white' -> 'Blue White'."""
    text = str(value).replace("-", " ").replace("_", " ")
    return " ".join(text.split()).title()


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return an analysis-ready copy: typed columns, stable IDs, readable labels."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    # IDs come from the original row position, so they stay fixed even if rows are dropped.
    out.insert(0, ID_COLUMN, [f"STAR-{i:03d}" for i in range(len(out))])

    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[LABEL_COLUMN] = pd.to_numeric(out[LABEL_COLUMN], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("string").str.strip()

    out = out.dropna(subset=list(REQUIRED_COLUMNS))
    for col in POSITIVE_COLUMNS:
        out = out[out[col] > 0]

    out[LABEL_COLUMN] = out[LABEL_COLUMN].astype(int)
    out[TYPE_NAME_COLUMN] = out[LABEL_COLUMN].map(TYPE_NAMES).fillna("Unknown")
    out[COLOR_NORM_COLUMN] = out["Color"].map(normalize_color)
    return out.reset_index(drop=True)


def load_dataset(path: str | os.PathLike | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    """Locate, read, validate and prepare the dataset.

    Raises :class:`DatasetNotFoundError` if no file exists and :class:`DatasetSchemaError`
    if validation reports errors.
    """
    raw = read_raw(path)
    report = validate_dataset(raw)
    if not report.ok:
        raise DatasetSchemaError("; ".join(report.errors))
    return prepare_dataset(raw), report


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables for the overview page: numeric ranges and class distributions."""
    numeric = df[list(NUMERIC_COLUMNS)].describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]]
    type_counts = (
        df.groupby([LABEL_COLUMN, TYPE_NAME_COLUMN]).size().rename("count").reset_index()
    )
    spectral = df["Spectral_Class"].value_counts().reindex(SPECTRAL_ORDER, fill_value=0)
    spectral = spectral.rename("count").rename_axis("Spectral_Class").reset_index()
    colors = df["Color"].value_counts().rename("count").rename_axis("Color").reset_index()
    return {"numeric": numeric, "types": type_counts, "spectral": spectral, "colors": colors}
