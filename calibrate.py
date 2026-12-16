import cv2
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from vision import ROOT, checked, prepare


class Calibration(CalibrationDataReader):
    def __init__(self):
        items = sorted((ROOT / "data/images/train").glob("*.jpg"))
        if len(items) != 16:
            raise ValueError("Expected 16 calibration frames")
        self.paths = iter(items)

    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            return None
        frame = cv2.imread(str(checked(path)))
        return {"images": prepare(frame)[0]}


if __name__ == "__main__":
    source = checked(ROOT / "models/fish.onnx")
    target = ROOT / "reports/rebuilt-int8.onnx"
    target.parent.mkdir(exist_ok=True)
    nodes = onnx.load(source).graph.node
    head = [n.name for n in nodes if n.name.startswith("/model.23/")]
    quantize_static(
        str(source),
        str(target),
        Calibration(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=head,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    onnx.checker.check_model(str(target))
    print(target)
