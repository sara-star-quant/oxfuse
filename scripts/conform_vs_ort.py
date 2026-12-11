#!/usr/bin/env python3
"""Measure `oxfuse conform` against onnxruntime on seeded MatMul/Relu networks.

Gates (exit 1 if one fails):
  1. Unmodified networks, depth 2 to 12: never outside, whole and step by step.
  2. A layer whose weights are rounded to float16 (depth 8, every seed): outside step by
     step, and the first outside step is that layer's MatMul.
  3. The iris twin (scripts/public_model.py, a 4-50-50-3 network with a Softmax head), 150 rows:
     every traced value and the final probabilities inside; with the second layer's weights
     rounded to float16, outside on every row, first at that layer.
Reported only: how often the whole-graph check also catches the fp16 layer at each depth,
and what Sigmoid networks do (onnxruntime's own exp is not ours, so outside is expected).

Usage (needs the virtualenv from scripts/requirements-onnx.txt and an oxfuse built with
--features onnx):
  .venv-onnx/bin/python -I scripts/conform_vs_ort.py --oxfuse target/release/oxfuse
"""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ort_trace  # noqa: E402
import public_model  # noqa: E402

WIDTH = 64
DEPTHS = (2, 4, 8, 12)
FP16_DEPTH = 8


def network(seed, depth, fp16_layer=None, op="Relu"):
    """(model, inputs): layers m1 = x @ w1, h1 = op(m1), ...; output y is the last h."""
    rs = np.random.RandomState(seed)
    x = (rs.uniform(0.2, 2.0, size=(1, WIDTH))).astype(np.float32)
    nodes, inits, last = [], [], "x"
    for layer in range(1, depth + 1):
        w = (rs.uniform(-1.0, 1.0, size=(WIDTH, WIDTH)) * 0.306).astype(np.float32)
        if layer == fp16_layer:
            w = w.astype(np.float16).astype(np.float32)
        inits.append(numpy_helper.from_array(w, f"w{layer}"))
        last_name = "y" if layer == depth else f"h{layer}"
        nodes.append(helper.make_node("MatMul", [last, f"w{layer}"], [f"m{layer}"]))
        nodes.append(helper.make_node(op, [f"m{layer}"], [last_name]))
        last = last_name
    graph = helper.make_graph(
        nodes,
        "net",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, WIDTH])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, WIDTH])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    inputs = {"x": {"shape": [1, WIDTH], "values": x.ravel().tolist()}}
    return model, inputs


def conform(oxfuse, outputs, model_path, inputs_path, trace=None):
    """(verdict, first outside step or None) from one `oxfuse conform` run."""
    command = [oxfuse, "conform", outputs, "--graph", model_path, "--inputs", inputs_path]
    if trace:
        command += ["--trace", trace]
    done = subprocess.run(command, capture_output=True, text=True)
    verdict, first = None, None
    for line in done.stdout.splitlines():
        if line.startswith("verdict: "):
            verdict = line.split(": ", 1)[1]
        if line.startswith("first outside step: "):
            first = line.split(": ", 1)[1]
    if verdict is None:
        raise SystemExit(f"conform gave no verdict ({done.returncode}): {done.stderr}")
    return verdict, first


def check(oxfuse, work, seed, depth, fp16_layer=None, op="Relu"):
    """Judge the onnxruntime run of a (possibly modified) network against the unmodified one."""
    good, inputs = network(seed, depth, op=op)
    ran, _ = network(seed, depth, fp16_layer, op=op)
    paths = {k: str(work / f"{k}.json") for k in ("inputs", "outputs", "trace")}
    model = str(work / "good.onnx")
    ran_path = str(work / "ran.onnx")
    onnx.save(good, model)
    onnx.save(ran, ran_path)
    Path(paths["inputs"]).write_text(json.dumps(inputs))
    outputs, trace = ort_trace.run(ran_path, paths["inputs"])
    ort_trace.write(paths["outputs"], outputs)
    ort_trace.write(paths["trace"], trace)
    whole = conform(oxfuse, paths["outputs"], model, paths["inputs"])
    steps = conform(oxfuse, paths["outputs"], model, paths["inputs"], paths["trace"])
    return whole, steps


def twin_gates(oxfuse, work):
    model = public_model.twin_model()
    good = work / "twin.onnx"
    onnx.save(model, good)
    steps, first, certified, agree, _ = public_model.evaluate(oxfuse, good, report=False)
    failures = []
    inside = {name: counts for name, counts in steps.items() if counts[0] != counts[1]}
    print(f"twin, unmodified: {len(inside)} of {len(steps)} traced outputs not fully inside, argmax certified {certified} of 150")
    if inside or first:
        failures.append(f"twin unmodified: not inside: {sorted(inside)}")
    for init in model.graph.initializer:
        if init.name == "layer2.weight":
            rounded = numpy_helper.to_array(init).astype(np.float16).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(rounded, init.name))
    ran = work / "twin_fp16.onnx"
    onnx.save(model, ran)
    _, first, _, _, _ = public_model.evaluate(oxfuse, good, ran, report=False)
    right = sum(name == "step g2 (Add)" for name in first.values())
    print(f"twin, layer 2 in float16: outside on {len(first)} of 150 rows, first step right on {right}")
    if len(first) != 150 or right != 150:
        failures.append(f"twin fp16 layer 2: outside {len(first)}, right step {right} of 150")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oxfuse", required=True, help="an oxfuse built with --features onnx")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    print(f"cpu: {platform.machine()} {platform.processor()}")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for depth in DEPTHS:
            outside = []
            for s in range(args.seeds):
                whole, steps = check(args.oxfuse, work, s, depth)
                if "outside" in (whole[0], steps[0]):
                    outside.append(s)
            print(f"unmodified depth {depth}: {len(outside)} of {args.seeds} outside")
            if outside:
                failures.append(f"unmodified depth {depth}: outside for seeds {outside}")
        for depth in DEPTHS:
            layer = max(1, depth // 2)
            caught_steps = caught_whole = right_step = 0
            for s in range(args.seeds):
                whole, steps = check(args.oxfuse, work, s, depth, fp16_layer=layer)
                caught_whole += whole[0] == "outside"
                caught_steps += steps[0] == "outside"
                right_step += steps[1] == f"m{layer} (MatMul)"
            print(
                f"fp16 layer {layer} of {depth}: step by step {100 * caught_steps // args.seeds}%"
                f" (first step right {100 * right_step // args.seeds}%),"
                f" whole graph {100 * caught_whole // args.seeds}%"
            )
            if depth == FP16_DEPTH and (caught_steps != args.seeds or right_step != args.seeds):
                failures.append(
                    f"fp16 layer {layer} of {depth}: caught {caught_steps}, right step {right_step}"
                    f" of {args.seeds}"
                )
        sig = [check(args.oxfuse, work, s, 4, op="Sigmoid") for s in range(args.seeds)]
        print(
            "sigmoid depth 4 (report only): whole outside "
            f"{sum(w[0] == 'outside' for w, _ in sig)}, step by step outside "
            f"{sum(t[0] == 'outside' for _, t in sig)} of {args.seeds}"
        )
        failures += twin_gates(args.oxfuse, work)
    for failure in failures:
        print("FAIL", failure)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
