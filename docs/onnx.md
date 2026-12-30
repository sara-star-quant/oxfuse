# ONNX import

`oxfuse run model.onnx` reads a float32 ONNX model made of a small operator subset and runs it on any backend. The importer is the optional crate `oxfuse-onnx`, behind the CLI feature `onnx`:

    cargo install oxfuse --features onnx
    oxfuse run model.onnx --inputs inputs.json --backend cpu
    oxfuse check model.onnx
    oxfuse inspect model.onnx

A model with a named dimension (`N`, `batch`) needs a value for it: `--dim N=1`. A dimension without a name (what scikit-learn exports for the batch) is set by input and axis: `--dim input:0=16`; the axis form also overrides a name. The flag repeats; naming a dimension twice is an error. Without the feature, an `.onnx` file fails with `E107`. A file of many tiny messages costs far more memory than its bytes (a 16 MiB file of empty nodes peaked at 1.2 GB), so the importer counts messages before decoding, node input and output names, string data and external data entries among them, and refuses more than ten per `max_values` (`E314`). A value name is at most 1024 bytes. Protobuf groups, which ONNX does not use, are a decode error. A graph output listed twice is an error.

## What is supported

Default-domain opsets 13 through 21 only (the ML domain has no version check; the two operators below have not changed in its versions 1 to 3). Anything else fails with "re-export with opset 13 or newer". All tensors are float32; `int64` is accepted only as the shape operand of `Reshape`.

| ONNX op | Lowered to | Rules |
|---|---|---|
| `Relu`, `Sigmoid` | same op | |
| `Softmax` | `Softmax` | opset 13 semantics: `axis` defaults to -1, may be negative and must name a dimension of the input (a scalar has none), normalised at import; one input |
| `MatMul` | `MatMul` | rank 2 only |
| `Add`, `Mul`, `Sub`, `Div` | same op | operands broadcast like NumPy in the IR, whether they are initializers, inputs or computed values; nothing is expanded at import |
| `Neg` | `Neg` | one input |
| `Min`, `Max` | same op, folded pairwise from the left | two or more operands, broadcast together (one operand is an error); the fold is exact because both are associative and commutative bit for bit |
| `Clip` | `Max` with `min`, then `Min` with `max` | opset 13 inputs only, the bounds are scalars; an omitted bound skips its step, so with neither the result is the input. With `min` above `max` every element becomes `max`, as in ONNX. A NaN stays NaN. Two corners differ between runtimes (checked 2026-11-15): with a bound omitted onnxruntime 1.31.0 clamps infinity to the largest float, while NumPy and the ONNX reference evaluator leave it alone, as we do; and `Clip(-0.0, 0.0, 1.0)` is `+0.0` in onnxruntime and here, `-0.0` in the reference evaluator |
| `Gemm` | `MatMul`, then `Transpose`, `Mul`, `Add` as needed | `alpha`, `beta`, `transA`, `transB`, optional `C` (any shape that broadcasts to the output, constant or not; C is scaled by `beta` with a `Mul` node, never folded at import, so `oxfuse analyze` counts that rounding; `beta = 0` drops `C` as ONNX does, even a `C` full of infinity or NaN, and still checks its shape) |
| `Scaler` (domain `ai.onnx.ml`) | `Sub`, then `Mul` | `offset` and `scale`, each one value or one per column; input of rank 1 or 2 |
| `LinearRegressor` (domain `ai.onnx.ml`) | `MatMul`, then `Add` when there are `intercepts` | rank 2 input, `coefficients` of `targets` rows by one column per feature, `post_transform` `NONE` only. Other ML-domain operators fail naming their domain, for example `ai.onnx.ml::TreeEnsembleRegressor` |
| `Reshape` | `Reshape` | the shape is an int64 initializer or `Constant`; `0` and `-1` are resolved at import; `allowzero=1` with a literal `0` is an error, the IR has no zero-size tensors |
| `Flatten` | `Reshape` | `axis` in `[-rank, rank]` |
| `Transpose` | `Transpose` | default `perm` reverses the axes |
| `Identity`, `Dropout` | no node | `Dropout` is the inference identity; a `mask` output or a `training_mode` input is an error |
| `Constant` | constant | one of `value`, `value_float`, `value_floats`, `value_int`, `value_ints` |

Every attribute a handler does not read is an error that names the node, so nothing is dropped silently. Initializers that are also listed as graph inputs (older IR versions) are constants; the initializer decides their type and shape, the declaration is not read. Unused initializers do not reach the graph.

Not supported: convolution, pooling, normalization, attention, quantization, control flow, sequences, sparse tensors, external data files, dtypes other than float32, dynamic shapes, general broadcasting.

## Numerics

Lowering never changes a computation. With `alpha = beta = 1` and no transposes `Gemm` is exactly `MatMul` plus `Add`. Any other setting adds one multiplication by a constant (`alpha` is never dropped, only an exact `1.0` skips the multiply, compared by bit pattern) or one `Transpose`, so such a model sits inside the `MatMul` bound of [semantics.md](semantics.md) plus one rounding per added multiplication. Models that run on the GPU backend follow its two-tier contract.

## Limits and untrusted models

A model is untrusted input, like a graph file. The size cap, the tensor element caps and the value cap are the core `Limits`. Nesting is capped by the protobuf decoder (100 messages). Every dimension product is checked with checked arithmetic against the limits before anything is allocated.

## Errors

| Code | Meaning |
|---|---|
| E300 | the bytes are not a decodable model |
| E301 | the file is over the size limit |
| E302 | messages nest too deeply |
| E303 | opset outside 13 to 21, or missing |
| E304 | a node uses a domain other than the default |
| E305 | unsupported op |
| E306 | unsupported attribute |
| E307 | an element type other than float32 |
| E308 | a malformed tensor (shape, data length, external data) |
| E309 | invalid structure: no graph, unknown or misordered values, no outputs |
| E310 | a value name defined twice |
| E311 | a node-level shape or operand error |
| E312 | a named dimension without `--dim` |
| E313 | retired: its number is not reused (limits are reported by the core codes) |
| E314 | more messages than the importer allows (ten per `max_values`, so a file of tiny messages cannot exhaust memory) |

Errors from the IR (`E0xx`) pass through with their own codes. `E107` to `E113` come from the CLI.

## How it is checked

`scripts/gen_onnx_fixtures.py` builds 20 small models with the `onnx` package and evaluates each three times: onnxruntime, the `onnx` package's reference evaluator at float32, and the same evaluator on a float64 copy of the model. Generation fails unless all three agree, and the committed expected values are the float64 run. Data are multiples of 0.25, so every fixture without `Sigmoid` or `Softmax` is exact in float32 and must match bit for bit; the others use an absolute and relative tolerance of 1e-6. `just onnx-check` recomputes and compares the committed files. The Rust tests run every fixture on the reference and fast CPU backends (the two must print the same bits) and, in the CLI tests, on the GPU backend when an adapter exists. The GPU backend refuses the `Softmax` models and holds `Sigmoid` within 100 times that tolerance.
