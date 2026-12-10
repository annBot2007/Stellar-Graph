"""Shared fixtures.

``real_df`` is the project's actual dataset. ``tiny_df`` is a hand-written six-row table used
only to test validation and graph edge cases; it is never used by the application.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stellar import data  # noqa: E402


@pytest.fixture(scope="session")
def real_path():
    try:
        return data.resolve_dataset_path()
    except data.DatasetNotFoundError:
        pytest.skip("Project dataset (Stars.csv) not available")


@pytest.fixture(scope="session")
def real_df(real_path):
    df, _ = data.load_dataset(real_path)
    return df


@pytest.fixture
def tiny_raw():
    return pd.DataFrame(
        {
            "Temperature": [3000, 3100, 3050, 20000, 21000, 20500],
            "L": [0.001, 0.0012, 0.0011, 1000.0, 1100.0, 1050.0],
            "R": [0.1, 0.11, 0.105, 10.0, 11.0, 10.5],
            "A_M": [15.0, 14.8, 14.9, -3.0, -3.1, -3.05],
            "Color": ["Red", "red", "Red", "Blue-white", "Blue White", "Blue white"],
            "Spectral_Class": ["M", "M", "M", "B", "B", "B"],
            "Type": [0, 0, 0, 4, 4, 4],
        }
    )


@pytest.fixture
def tiny_df(tiny_raw):
    return data.prepare_dataset(tiny_raw)


def write_csv(tmp_path, df, name="stars.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path
