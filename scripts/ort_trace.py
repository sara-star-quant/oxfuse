#!/usr/bin/env python3
"""Run an ONNX model in onnxruntime and write what `oxfuse conform` reads.

OUTPUTS holds the model's outputs, TRACE the value of every node output that oxfuse
names after the ONNX output (MatMul, Add, Mul, Sub, Div, Neg, Relu, Sigmoid, Min, Max,
Clip, Gemm, Softmax, and the ONNX-ML Scaler and LinearRegressor). Identity, Dropout and Constant produce no entry: their value is the one of
their source, which is traced under its own name. Float tensors only.

onnxruntime runs with every graph optimization off, so this checks the execution of the
graph as written, not a fused or rewritten one.

Usage (needs the virtualenv from scripts/requirements-onnx.txt):
  .venv-onnx/bin/python -I scripts/ort_trace.py MODEL INPUTS --outputs OUTPUTS --trace TRACE
  oxfuse conform OUTPUTS --graph MODEL --inputs INPUTS --trace TRACE
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

TRACED_OPS = {
    "MatMul", "Add", "Mul", "Sub", "Div", "Neg", "Relu", "Sigmoid", "Min", "Max", "Clip", "Gemm",
    "Scaler", "LinearRegressor", "Softmax",
}


def traced_names(model):
    """Node outputs to add as graph outputs, in graph order, without duplicates."""
    have = {o.name for o in model.graph.output}
    names = []
    for node in model.graph.node:
        if node.op_type not in TRACED_OPS:
            continue
        for name in node.output:
            if name and name not in have and name not in names:
                names.append(name)
    return names


def run(model_path, inputs_path):
    """(outputs, trace): lists of (name, array) from one unoptimized onnxruntime run."""
    model = onnx.load(model_path)
    outputs = [o.name for o in model.graph.output]
    extra = traced_names(model)
    for name in extra:
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    given = json.loads(Path(inputs_path).read_text())
    feeds = {
        name: np.asarray(entry["values"], dtype=np.float32).reshape(entry["shape"])
        for name, entry in given.items()
    }
    values = dict(zip([o.name for o in session.get_outputs()], session.run(None, feeds)))
    return [(n, values[n]) for n in outputs], [(n, values[n]) for n in extra]


def write(path, entries):
    listed = [
        {"name": name, "shape": list(array.shape), "values": array.astype(np.float32).ravel().tolist()}
        for name, array in entries
    ]
    Path(path).write_text(json.dumps({"outputs": listed}))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("inputs", help="oxfuse inputs file: name -> {shape, values}")
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--trace", required=True)
    args = parser.parse_args()
    outputs, trace = run(args.model, args.inputs)
    write(args.outputs, outputs)
    write(args.trace, trace)


if __name__ == "__main__":
    main()
