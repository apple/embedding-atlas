# Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import pytest

from embedding_atlas.options import make_embedding_atlas_props


def test_category_sets_default_charts_config():
    props = make_embedding_atlas_props(x="x", y="y", category="label")
    assert props["defaultChartsConfig"] == {
        "embedding": {"data": {"category": "label"}},
    }


def test_default_charts_config_is_deep_copied_and_merged_with_category():
    original_config = {"embedding": {"mode": "density", "data": {"text": "body"}}}
    props = make_embedding_atlas_props(
        category="label",
        default_charts_config=original_config,
    )
    assert props["defaultChartsConfig"] == {
        "embedding": {
            "mode": "density",
            "data": {"text": "body", "category": "label"},
        }
    }
    # Caller's dict must not be mutated.
    assert original_config == {
        "embedding": {"mode": "density", "data": {"text": "body"}}
    }


def test_default_charts_config_category_takes_precedence_if_already_set():
    props = make_embedding_atlas_props(
        category="fallback_col",
        default_charts_config={"embedding": {"data": {"category": "explicit_col"}}},
    )
    assert (
        props["defaultChartsConfig"]["embedding"]["data"]["category"] == "explicit_col"
    )


def test_category_raises_when_embedding_chart_disabled():
    with pytest.raises(ValueError, match="default_charts_config"):
        make_embedding_atlas_props(
            category="label",
            default_charts_config={"embedding": False},
        )


def test_cli_exposes_category_option():
    from embedding_atlas.cli import main

    option_names = {opt for param in main.params for opt in param.opts}
    assert "--category" in option_names
