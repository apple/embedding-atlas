# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import io
import json

import pandas as pd

from embedding_atlas.options import make_embedding_atlas_props


def test_labels_with_empty_optional_cells_are_valid_json():
    # A labels CSV where only some rows set the optional columns, as passed to --labels.
    csv = "x,y,content,priority,level\n0.0,0.0,alpha,2,\n1.0,1.0,beta,,1\n"
    labels = pd.read_csv(io.StringIO(csv)).to_dict("records")

    props = make_embedding_atlas_props(labels=labels)

    # Metadata is served and exported as JSON, which has no NaN.
    json.dumps(props, allow_nan=False)
    assert props["embeddingViewLabels"] == [
        {"x": 0.0, "y": 0.0, "content": "alpha", "priority": 2.0},
        {"x": 1.0, "y": 1.0, "content": "beta", "level": 1.0},
    ]
