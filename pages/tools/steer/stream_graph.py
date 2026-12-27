"""Expose the fixed release's start features and predicted states for rolling inference."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
import onnx
from onnx import helper, numpy_helper, TensorProto

directory = Path(sys.argv[1])
archive = directory / "joystick.onnx.gz"
signature = directory / "signature.json"
spec = json.loads(signature.read_text())
if hashlib.sha256(archive.read_bytes()).hexdigest() != Path(__file__).with_name("browser.sha256").read_text().split()[0]:
    raise ValueError("Expected verified g1-webgpu-mixed-v1")
with gzip.open(archive) as f:
    model = onnx.load_model_from_string(f.read())
graph = model.graph
nodes = {n.name:n for n in graph.node}
for i, key, size in [(311,"history",366),(312,"local_history",365)]:
    node = nodes[f"/Constant_{i}"]
    seed = numpy_helper.to_array(node.attribute[0].t)
    assert seed.shape == (1,4,size)
    spec[key] = seed.flatten().tolist()
    for consumer in graph.node:
        for j, name in enumerate(consumer.input):
            if name == node.output[0]:
                consumer.input[j] = key
    graph.node.remove(node)
    graph.input.append(helper.make_tensor_value_info(key,TensorProto.FLOAT,[1,4,size]))
    spec["inputs"].append(key)
spec["forecast"] = nodes["/Slice_73"].output[0]
graph.output.append(helper.make_tensor_value_info(spec["forecast"],TensorProto.FLOAT,[1,60,366]))
spec["outputs"].append(spec["forecast"])
onnx.checker.check_model(model)
with gzip.GzipFile(str(archive), "wb", compresslevel=1, mtime=0) as out:
    out.write(model.SerializeToString())
signature.write_text(json.dumps(spec))
