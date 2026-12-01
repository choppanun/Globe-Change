"""A tiny stand-in for the trained urban model, with the real file contract:
inputs `before`/`after` (float32 N x 6 x H x W reflectance), output `prob` (N x 1 x H x W),
plus the `urban.json` sidecar. prob = sigmoid(10 * (mean_bands |after - before| - 0.1))."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


def make_model(models_dir: Path, threshold: float = 0.5, fill: float = 0.1) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    dims: list[str | int | None] = ["n", 6, "h", "w"]
    nodes = [
        helper.make_node("Sub", ["after", "before"], ["d"]),
        helper.make_node("Abs", ["d"], ["ad"]),
        helper.make_node("ReduceMean", ["ad"], ["m"], axes=[1], keepdims=1),
        helper.make_node("Sub", ["m", "c01"], ["s"]),
        helper.make_node("Mul", ["s", "c10"], ["z"]),
        helper.make_node("Sigmoid", ["z"], ["prob"]),
    ]
    graph = helper.make_graph(
        nodes, "fake_urban",
        [helper.make_tensor_value_info("before", TensorProto.FLOAT, dims),
         helper.make_tensor_value_info("after", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["n", 1, "h", "w"])],
        initializer=[numpy_helper.from_array(np.array(0.1, np.float32), "c01"),
                     numpy_helper.from_array(np.array(10.0, np.float32), "c10")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = models_dir / "urban.onnx"
    onnx.save(model, str(path))
    (models_dir / "urban.json").write_text(json.dumps(
        {"bands": BANDS, "threshold": threshold, "norm_mean": [fill] * 6}))
    return path
