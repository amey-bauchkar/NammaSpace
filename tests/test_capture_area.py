import json
from pathlib import Path

import numpy as np

from namma.studio.package import capture_area


def test_capture_area_moves_to_model_frame_and_thins_per_cell():
    T = np.eye(4)
    T[:3, 3] = [1.0, 5.0, -2.0]                              # splat -> model: a shift
    pts = [[0, 1.4, 0], [0.01, 1.3, 0.02], [0.5, 1.4, 0.5]]  # first two share a 10 cm cell
    assert capture_area(pts, T) == [[1.0, -2.0], [1.5, -1.5]]


def test_package_schema_allows_the_walk_limit_the_builder_writes():
    schema = json.loads((Path(__file__).parents[1] / "architecture/schemas/IF-13.schema.json").read_text("utf-8"))
    splat = schema["properties"]["appearance"]["properties"]["splat"]
    assert "capture_xz" in splat["properties"]        # additionalProperties is false: unlisted = publish fails
