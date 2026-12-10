from pathlib import Path

import pytest

from stellar import hr

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_should_use_log():
    import pandas as pd
    assert hr.should_use_log(pd.Series([0.001, 1000]))
    assert not hr.should_use_log(pd.Series([1, 2, 3]))
    assert not hr.should_use_log(pd.Series([0, 10, 1000]))


def test_hr_axes_reversed_and_log(real_df):
    fig = hr.build_hr_figure(real_df)
    assert fig.layout.xaxis.autorange == "reversed"
    assert fig.layout.yaxis.type == "log"  # luminosity spans ~10 orders of magnitude
    assert sum(len(t.x) for t in fig.data) == len(real_df)


def test_hr_highlight_and_neighbours(real_df):
    fig = hr.build_hr_figure(real_df, highlight_id="STAR-005", neighbour_ids=["STAR-006", "STAR-007"])
    names = [t.name for t in fig.data]
    assert "Selected star" in names and "Graph neighbours" in names


def test_hr_colour_by_spectral(real_df):
    fig = hr.build_hr_figure(real_df, color_by="Spectral_Class")
    assert {t.name for t in fig.data} == {f"Class {c}" for c in "OBAFGKM"}


def test_filter_stars(real_df):
    out = hr.filter_stars(real_df, types=[2], spectral_classes=None, temperature_range=(0, 1e6))
    assert (out["Type"] == 2).all() and len(out) == 40
    assert hr.filter_stars(real_df, types=[]).empty


@pytest.mark.parametrize("page", ["Overview", "H–R Diagram", "Relationship Network", "Star Explorer",
                                  "Classifier", "Graph Theory"])
def test_app_pages_render(real_path, page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.message for e in at.exception]


def test_app_threshold_mode_isolated_star(real_path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.sidebar.radio(key="page").set_value("Classifier").run()
    at.sidebar.radio[1].set_value("Similarity threshold").run()
    at.sidebar.slider[1].set_value(0.99).run()
    assert not at.exception
    assert any("No neighbours" in w.value for w in at.warning)


def test_app_explorer_search(real_path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.sidebar.radio(key="page").set_value("Star Explorer").run()
    at.text_input[0].set_value("42").run()
    assert not at.exception
    assert any("1 matching" in c.value for c in at.caption)
    at.text_input[0].set_value("NOPE").run()
    assert any("No stars match" in i.value for i in at.info)
