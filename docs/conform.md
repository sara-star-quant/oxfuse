# Checking another runtime: `oxfuse conform`

You have the outputs another runtime (or another backend) produced for a graph and some inputs. `oxfuse conform` computes the enclosure of every output element (see [analysis.md](analysis.md): the exact real-number result and the reference float32 result, for every input in a box) and says, for every element of your outputs, whether it is **inside**, **outside** or **unresolved**. There is no tolerance parameter.

```sh
oxfuse conform OUTPUTS --graph GRAPH --inputs INPUTS
```

`OUTPUTS` is the JSON `oxfuse run` prints (`{"outputs": [{"name", "shape", "values"}, ...]}`); `GRAPH` is the graph file or ONNX model (`--dim NAME=VALUE` fixes a named dimension, as for the other commands); `INPUTS` is an inputs file whose inputs are points or boxes, exactly as for `analyze`.

## Example

The reference backend's outputs for the example network are inside the enclosure of the same inputs:

```sh
oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json --backend reference > out.json
oxfuse conform out.json --graph examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json
```

```
out: 4 of 4 inside, 0 outside, 0 unresolved
out: enclosure reach over value: median 2.4e-7, max 2.4e-7
verdict: inside
```

A copy with one element moved from 1.0 to 1.5:

```json
{"outputs":[{"name":"out","shape":[2,2],"values":[0.0,1.0,1.5,0.0]}]}
```

```
out: 3 of 4 inside, 1 outside, 0 unresolved; first outside at index 2: 1.5 is not in [0.9999999105930306, 1.0000001192092918]
out: enclosure reach over value: median 2.4e-7, max 2.4e-7
verdict: outside
```

The report goes to standard output: for each output a line with the counts and the first element that is outside, then, for point inputs, how far the enclosure reaches. The last line is the verdict.

## What the verdicts mean

- **inside**: the value is a finite number between the two ends of the enclosure, ends included. The ends are compared as float64, not rounded to float32.
- **outside**: the value is a finite number past a finite end of the enclosure, whatever the other end is.
- **unresolved**: the enclosure is unbounded on a side (a divisor whose range reaches zero, or a result that can pass the largest float32) and the value is not past the finite end, or the value is not a finite number, or, for point inputs, the enclosure is too wide to confirm the reference value: from that value it reaches at least as far as zero is. Every enclosure of a nonzero value that contains zero is such a case. None of these is ever a pass.

The run's verdict is outside if any element is outside, else unresolved if any is unresolved, else inside. The exit code is 0 only for inside. For outside and unresolved it is 1, the report is still printed to standard output, and the error line says which (`error[E114]`).

A file that does not match the graph is an error with no verdict: an output of the graph that is missing, an output the graph does not have, a different shape, an output named twice, a file over 1 GiB, or a file that is not valid outputs JSON (`error[E115]`, `error[E111]`, `error[E113]`). NaN and infinity are not valid JSON, so a file that contains one is rejected as unreadable instead of getting a verdict.

## Step by step: `--trace`

The enclosure of a deep network is wide, so a wrong layer early on can hide inside it. `--trace FILE` takes intermediate values in the same JSON format as the outputs file (one entry per value, named as in the graph). Each traced value is then judged from the traced values before it, not from the graph's inputs: the graph is cut at every traced value, the consumers read the observed tensor, and the traced step is recomputed from what the other runtime had in hand. One wrong layer is then outside at its own step and inside after it. The outputs are judged the same way, from the last traced values before them.

    oxfuse conform out.json --graph model.json --inputs in.json --trace trace.json
    step projection (MatMul): 3 of 4 inside, 1 outside, 0 unresolved; first outside at index 0: ...
    step biased (Add): 4 of 4 inside, 0 outside, 0 unresolved
    verdict: outside
    first outside step: projection (MatMul)

Steps print in execution order and the last line names the first one that is outside. A traced name that is not a value of the graph, is a graph input or is a constant is an error (`E115`), as is a different shape. An empty trace file gives the report of no trace. A value an ONNX model aliases (`Identity`, `Dropout`) has no step of its own, so name its source. A step judged from an observed value only says that step is explained by the reference arithmetic; it does not say the earlier values were right.

## Measured against onnxruntime

`scripts/conform_vs_ort.py` builds seeded networks (64 wide, depth 2 to 12), runs them in onnxruntime (the version in `scripts/requirements-onnx.txt`) with graph optimizations off (`scripts/ort_trace.py` writes the outputs and the trace), and runs `conform` with and without `--trace`. CI runs it on a native x86_64 and a native arm64 runner and prints the CPU model. Gates: an unmodified network is never outside, and a layer whose weights are rounded to float16 is outside step by step at depth 8 with the first outside step on that layer. On an Apple M1 Pro with onnxruntime 1.31.0 (2026-12-10, 10 seeds per row):

| Network | Whole graph | Step by step |
|---|---|---|
| unmodified, depth 2, 4, 8, 12 | 0 outside | 0 outside |
| float16 layer, depth 2 and 4 | 100% outside | 100% outside, first step right |
| float16 layer, depth 8 and 12 | 0% outside | 100% outside, first step right |

At depth 8 and 12 the enclosure of the whole network is too wide to see a float16 layer; one traced layer at a time is not. `Sigmoid` networks are reported, not gated: onnxruntime's `exp` is not ours, so every traced step is outside (10 of 10 at depth 4) while the whole-graph check, whose enclosure is wide, shows none. On the CI runners the same script gave the same rows on x86_64 and on arm64; each run prints its CPU model in the job log.

A scikit-learn pipeline works the same way. `make_pipeline(StandardScaler(), LinearRegression())` exported with skl2onnx 1.20.0 (opset 13, ML opset 3) and run in onnxruntime 1.31.0 on 16 rows is inside (16 of 16, reach over value at most 2.7e-7), and the same output with one value scaled by 1.0001 is outside:

    oxfuse conform out.json --graph model.onnx --inputs in.json --dim input:0=16 --trace trace.json

A float16 layer is one kind of fault; this does not measure how often other faults are found.

## What outside means, and does not

The enclosure is the range of the reference arithmetic of this graph: the operator order, the fused multiply-add chain of every `MatMul`, the own `exp`. Outside means the value is not explained by that model. A runtime that sums in another order has its own rounding error, so it can be outside and still be accurate; a wider box gives a wider enclosure. Outside is evidence that the outputs do not follow the reference contract, not a measurement of how wrong they are. Inside means the value lies in the enclosure, not that it came from an input in the box.

It does not run the other runtime, rank anything, or apply a tolerance. The GPU backend is allowed by the contract to differ from the reference ([semantics.md](semantics.md)), so its outputs can be outside without being a defect.

## How much inside means

The enclosure adds a worst case for every rounding step, so it grows with the inner dimension of a `MatMul` and much faster with depth. A wide enclosure contains many wrong values: read the `enclosure reach over value` line, the distance from the reference value to the farther end of its enclosure over the size of that value. Each element is judged against its own enclosure, so the max is the largest relative error that any element lets pass (a max of `1e-2` means some element accepts a one percent error) and the median shows the typical element.

An element whose reach is 1 or more is unresolved, so a network too deep to check does not pass. Neither does a value that nearly cancels, such as a sum much smaller than its terms: even in a shallow network, and even for the reference backend's own output, the rounding bound can reach zero, and the run is then unresolved. What can still pass with a wide enclosure: an element whose reference value is exactly zero, an output squeezed into a fixed range (`Sigmoid`), and any element when an input is a box, since a box has no single reference value.

## For comparison: tolerances elsewhere

A tolerance is a number someone chose. The node tests of the ONNX backend suite, for example, build every test case with `rtol=1e-3, atol=1e-7` ([`onnx/backend/test/case/node/__init__.py`](https://github.com/onnx/onnx/blob/v1.23.2/onnx/backend/test/case/node/__init__.py#L327-L328), onnx v1.23.2, read 2026-11-25) and compare with `np.testing.assert_allclose` ([`onnx/backend/test/runner/__init__.py`](https://github.com/onnx/onnx/blob/v1.23.2/onnx/backend/test/runner/__init__.py#L240), same version and date). `oxfuse conform` takes no such number: an element is inside the enclosure or it is not. That is a different question, not a better one: a tolerance says "close enough to a reference", the enclosure says "explained by the reference arithmetic".
