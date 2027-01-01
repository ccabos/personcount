"""
Erzeugt die Modelle der Web-Version in docs/models/.

    pip install ultralytics onnx onnxslim
    python export_web_models.py

Die Gewichte werden als float16 gespeichert und beim Laden nach float32 gewandelt.
Das halbiert den Download, gerechnet wird weiter mit float32.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

MODELS = ["yolo26n", "yolo26s"]
TARGET = Path(__file__).parent / "docs" / "models"


def halve_weights(model: onnx.ModelProto) -> None:
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) <= 256:
            continue
        name = tensor.name
        values = numpy_helper.to_array(tensor).astype(np.float16)
        tensor.CopyFrom(numpy_helper.from_array(values, f"{name}_f16"))
        casts.append(helper.make_node("Cast", [f"{name}_f16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        exported = YOLO(f"{name}.pt").export(
            format="onnx", imgsz=1024, opset=17, simplify=True, dynamic=True
        )
        model = onnx.load(exported)
        halve_weights(model)
        onnx.save(model, TARGET / f"{name}.onnx")
        print(f"{TARGET / name}.onnx")
