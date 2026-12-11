#!/usr/bin/env python3
"""Run `oxfuse conform` and `oxfuse analyze` on the 150 iris rows against onnxruntime.

Two models, one procedure:
  fetch   download the public model at its pinned commit and check its sha256 (network).
  twin    build a seeded 4-50-50-3 network of the same shape (numpy only) and run it.
  run     run a model file you already have.

Per row the script runs onnxruntime with every node traced, then `oxfuse conform --trace`,
and counts per step how many values are inside the enclosure. `oxfuse analyze` gives the
certified error bound of each class probability; a row's argmax is certified when the top
class beats the runner-up by more than both bounds together.

Usage (needs scripts/requirements-onnx.txt and an oxfuse built with --features onnx):
  .venv-onnx/bin/python -I scripts/public_model.py fetch --out DIR
  .venv-onnx/bin/python -I scripts/public_model.py run DIR/iris.onnx --oxfuse target/release/oxfuse
  .venv-onnx/bin/python -I scripts/public_model.py twin --oxfuse target/release/oxfuse
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ort_trace  # noqa: E402

REPO = "Ritual-Net/iris-classification"
COMMIT = "273d867c65e8e5fa5c64c23dcf19738282452beb"
SHA256 = "2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e"
IRIS = Path(__file__).resolve().parent / "iris.json"
BOX = 0.05  # half-width of the measurement box in cm, the resolution of the recorded values
INPUT = "input"


def rows():
    return np.array(json.loads(IRIS.read_text())["rows"], dtype=np.float32)


def fetch(out):
    """Download model and card at the pinned commit into OUT; refuse a model whose hash differs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("iris.onnx", "README.md"):
        url = f"https://huggingface.co/{REPO}/resolve/{COMMIT}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if name == "iris.onnx" and hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit(f"{url}: sha256 {hashlib.sha256(data).hexdigest()} is not the pinned {SHA256}")
        (out / name).write_bytes(data)
    print(f"model and card at {COMMIT} in {out}")


def twin_model(seed=0):
    """A 4-50-50-3 Gemm/Relu network with a Softmax head, trained with numpy on the iris rows."""
    rs = np.random.RandomState(seed)
    x = rows().astype(np.float64)
    labels = np.repeat(np.arange(3), 50)
    sizes = (4, 50, 50, 3)
    w = [rs.uniform(-1, 1, (a, b)) * np.sqrt(2.0 / a) for a, b in zip(sizes, sizes[1:])]
    b = [np.zeros(n) for n in sizes[1:]]
    for _ in range(400):
        acts = [x]
        for i in range(3):
            z = acts[-1] @ w[i] + b[i]
            acts.append(np.maximum(z, 0) if i < 2 else z)
        p = np.exp(acts[-1] - acts[-1].max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = p.copy()
        g[np.arange(150), labels] -= 1
        g /= 150
        for i in (2, 1, 0):
            gw, gb = acts[i].T @ g, g.sum(0)
            if i:
                g = (g @ w[i].T) * (acts[i] > 0)
            w[i] -= 0.1 * gw
            b[i] -= 0.1 * gb
    return build(w, b)


def build(w, b):
    nodes, inits, last = [], [], INPUT
    for i in range(3):
        # Gemm with transB, like the exported public model: B holds (out, in).
        inits.append(numpy_helper.from_array(w[i].T.astype(np.float32).copy(), f"layer{i + 1}.weight"))
        inits.append(numpy_helper.from_array(b[i].astype(np.float32), f"layer{i + 1}.bias"))
        out = f"g{i + 1}"
        nodes.append(helper.make_node("Gemm", [last, f"layer{i + 1}.weight", f"layer{i + 1}.bias"], [out], transB=1))
        if i < 2:
            nodes.append(helper.make_node("Relu", [out], [f"r{i + 1}"]))
            last = f"r{i + 1}"
    nodes.append(helper.make_node("Softmax", ["g3"], ["output"], axis=1))
    graph = helper.make_graph(
        nodes, "iris_twin",
        [helper.make_tensor_value_info(INPUT, TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def oxfuse(binary, *args):
    done = subprocess.run([binary, *args], capture_output=True, text=True)
    return done.stdout


def evaluate(binary, model_path, ran_path=None, report=True):
    """Counts over the 150 rows. onnxruntime runs RAN_PATH (default: the model itself)."""
    ran_path = ran_path or model_path
    data = rows()
    steps = {}
    first = {}
    certified = agree = boxed = 0
    reach = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for k in range(len(data)):
            inputs = tmp / "in.json"
            inputs.write_text(json.dumps({INPUT: {"shape": [1, 4], "values": data[k].tolist()}}))
            outputs, trace = ort_trace.run(str(ran_path), str(inputs))
            ort_trace.write(tmp / "out.json", outputs)
            ort_trace.write(tmp / "trace.json", trace)
            text = oxfuse(binary, "conform", str(tmp / "out.json"), "--graph", str(model_path),
                          "--inputs", str(inputs), "--trace", str(tmp / "trace.json"))
            order = []
            for line in text.splitlines():
                head, _, rest = line.partition(": ")
                if head.startswith(("output", "step ")) and " of " in rest and "inside" in rest:
                    name = head if head != "output" else "output (final)"
                    order.append(name)
                    n_in = int(rest.split(" of ")[0])
                    n_all = int(rest.split(" of ")[1].split(" ")[0])
                    slot = steps.setdefault(name, [0, 0])
                    slot[0] += n_in
                    slot[1] += n_all
                    if n_in < n_all and name.startswith("step "):
                        first.setdefault(k, name)
                if "enclosure reach over value" in line:
                    reach = max(reach, float(line.rsplit("max ", 1)[1]))
            answer = json.loads(oxfuse(binary, "analyze", str(model_path), "--inputs", str(inputs)))["outputs"][0]
            p, e = np.array(answer["values"]), np.array(answer["bounds"])
            top = np.argsort(p)[::-1]
            certified += p[top[0]] - p[top[1]] > e[top[0]] + e[top[1]]
            agree += int(np.argmax(p)) == int(np.argmax(outputs[0][1]))
            box = tmp / "box.json"
            box.write_text(json.dumps({INPUT: {"shape": [1, 4], "lo": (data[k] - BOX).tolist(), "hi": (data[k] + BOX).tolist()}}))
            span = json.loads(oxfuse(binary, "analyze", str(model_path), "--inputs", str(box)))["outputs"][0]
            lo, hi = np.array(span["lo"]), np.array(span["hi"])
            win = int(np.argmax(p))
            boxed += lo[win] > max(hi[j] for j in range(len(hi)) if j != win)
    if report:
        print(f"cpu: {platform.machine()} {platform.processor()}")
        for name, (n_in, n_all) in steps.items():
            print(f"{name}: {n_in} of {n_all} values inside")
        print(f"argmax equal between oxfuse and onnxruntime: {agree} of {len(data)}")
        print(f"argmax certified by the analyze bounds: {certified} of {len(data)}")
        print(f"class certified for every input within +-{BOX} of the row: {boxed} of {len(data)}")
        print(f"largest enclosure reach over value on any traced output: {reach:.1e}")
    return steps, first, certified, agree, boxed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("--out", required=True)
    run = sub.add_parser("run")
    run.add_argument("model")
    run.add_argument("--oxfuse", required=True)
    twin = sub.add_parser("twin")
    twin.add_argument("--oxfuse", required=True)
    args = parser.parse_args()
    if args.cmd == "fetch":
        fetch(args.out)
    elif args.cmd == "run":
        evaluate(args.oxfuse, args.model)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "twin.onnx"
            onnx.save(twin_model(), path)
            evaluate(args.oxfuse, path)


if __name__ == "__main__":
    main()
