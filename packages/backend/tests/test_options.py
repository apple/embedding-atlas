# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import pytest
from embedding_atlas.options import make_embedding_atlas_props


def test_empty_options():
    assert make_embedding_atlas_props() == {}


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match="not_an_option"):
        make_embedding_atlas_props(not_an_option=1)  # type: ignore


def test_data_columns():
    props = make_embedding_atlas_props(
        table="t", row_id="id", x="px", y="py", text="body", neighbors="nn"
    )
    assert props["data"] == {
        "table": "t",
        "id": "id",
        "projection": {"x": "px", "y": "py"},
        "text": "body",
        "neighbors": "nn",
    }


def test_projection_needs_both_x_and_y():
    assert "data" not in make_embedding_atlas_props(x="px")


def test_labels_disabled():
    props = make_embedding_atlas_props(labels="disabled")
    assert props["embeddingViewConfig"] == {"autoLabelEnabled": False}


def test_labels_automatic_sets_nothing():
    assert make_embedding_atlas_props(labels="automatic") == {}


def test_invalid_labels_keyword():
    with pytest.raises(ValueError, match="Invalid labels option"):
        make_embedding_atlas_props(labels="manual")  # type: ignore


def test_custom_labels_accept_text_alias():
    props = make_embedding_atlas_props(
        labels=[{"x": 1, "y": 2, "text": "a"}, {"x": 3, "y": 4, "content": "b"}]
    )
    assert props["embeddingViewLabels"] == [
        {"x": 1, "y": 2, "content": "a"},
        {"x": 3, "y": 4, "content": "b"},
    ]


def test_stop_words_and_point_size():
    props = make_embedding_atlas_props(stop_words=["the"], point_size=2.5)
    assert props["embeddingViewConfig"] == {
        "autoLabelStopWords": ["the"],
        "pointSize": 2.5,
    }


@pytest.mark.parametrize("value", [0, 0.001, 0.5, 1])
def test_label_density_threshold(value):
    props = make_embedding_atlas_props(label_density_threshold=value)
    assert props["embeddingViewConfig"] == {"autoLabelDensityThreshold": value}
    assert isinstance(props["embeddingViewConfig"]["autoLabelDensityThreshold"], float)


def test_label_density_threshold_with_other_label_options():
    props = make_embedding_atlas_props(
        stop_words=["the"], label_density_threshold=0.001
    )
    assert props["embeddingViewConfig"] == {
        "autoLabelStopWords": ["the"],
        "autoLabelDensityThreshold": 0.001,
    }


@pytest.mark.parametrize("value", [-0.1, 1.5, float("nan"), True, "0.01"])
def test_invalid_label_density_threshold(value):
    with pytest.raises(ValueError, match="label_density_threshold"):
        make_embedding_atlas_props(label_density_threshold=value)


def test_category_without_default_charts_config():
    props = make_embedding_atlas_props(category="topic")
    assert props["defaultChartsConfig"] == {
        "embedding": {"data": {"category": "topic"}}
    }


def test_category_merges_into_default_charts_config_without_mutating_it():
    config = {"embedding": {"data": {"text": "body"}}, "table": False}
    props = make_embedding_atlas_props(category="topic", default_charts_config=config)
    assert props["defaultChartsConfig"] == {
        "embedding": {"data": {"text": "body", "category": "topic"}},
        "table": False,
    }
    assert config == {"embedding": {"data": {"text": "body"}}, "table": False}


def test_default_charts_config_category_wins():
    config = {"embedding": {"data": {"category": "explicit"}}}
    props = make_embedding_atlas_props(category="topic", default_charts_config=config)
    assert props["defaultChartsConfig"]["embedding"]["data"]["category"] == "explicit"


def test_category_with_disabled_embedding_chart():
    with pytest.raises(ValueError, match="category"):
        make_embedding_atlas_props(
            category="topic", default_charts_config={"embedding": False}
        )


def test_initial_state_and_additional_tables():
    props = make_embedding_atlas_props(
        initial_state={"charts": {}},
        additional_tables={"t2": {"id": "id"}},
    )
    assert props["initialState"] == {"charts": {}}
    assert props["additionalTables"] == {"t2": {"id": "id"}}
