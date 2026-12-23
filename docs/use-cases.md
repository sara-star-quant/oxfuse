# What Oxfuse is for

Oxfuse runs small float32 graphs and gives you the same bits on every platform it is tested on, with the evidence to back that up. That is a narrow promise, and it decides where Oxfuse helps AI work and where it does not. It is experimental software. It is not a production inference engine, and nothing here claims otherwise.

Every statement below points at a command you can run or a row in [claims.md](claims.md).

## Find yourself

| If you are | Oxfuse gives you | Start with |
|---|---|---|
| Testing a runtime, a compiler or a kernel library | Graphs with the exact output bits, and a verdict on a difference | the [golden corpus](golden-corpus.md), `oxfuse compare` |
| Studying numerical reproducibility or error | A fixed summation order and an `exp` with a known error, on five platforms | [semantics.md](semantics.md), `oxfuse run --manifest` |
| Checking another runtime's outputs without choosing a tolerance | An enclosure of the reference arithmetic over the inputs, and inside, outside or unresolved per element | `oxfuse conform`, [conform.md](conform.md) |
| Choosing a GPU or a driver for numerics | A report on fused multiply-add use, flushing and error per adapter | `oxfuse gpu-selftest`, [adapters.md](adapters.md) |
| Keeping regression tests for a small model | Golden outputs that fail when one bit moves | `--backend reference`, then `cmp` |
| Learning how a tensor compiler fits together | A small typed IR, a verifier and four exact passes | [architecture.md](architecture.md) |
| Running a large model, training, or serving traffic | Nothing. Use ONNX Runtime, `tract`, `candle` or `burn` | [comparison.md](comparison.md) |

## Why exact bits matter

Two runtimes can run the same model and disagree in the last bits of a result. A bit is one "ulp", the unit in the last place of a float32. A difference of a few ulp is usually harmless, but it turns a regression test into a judgment call ("is this drift or a bug?"), and on near-tied scores it can change which class wins. When every platform agrees to the bit, any difference you see is a real change, and you can say so. Oxfuse gets there by defining the arithmetic: `MatMul` is one fused multiply-add (a multiply and an add with one rounding) per step in a fixed order, and `Sigmoid` uses an `exp` written for this project.

## Research

- **Reproducibility studies.** The reference and the fast CPU backend return the same bits on Linux and Windows (x86_64, arm64) and macOS (arm64), at any SIMD level and thread count. If two runs differ, the difference is not Oxfuse's arithmetic. `oxfuse run --manifest run.json` records the version, backend, SIMD level and SHA-256 of the model, inputs and each output; `oxfuse compare a.json b.json` reports the bit differences and whether the contract permits them ([manifest.md](manifest.md)).
- **An oracle for another runtime.** The [golden corpus](golden-corpus.md) is a set of graphs with the exact output bits Oxfuse returns. Another project can run it in its CI to check its own `MatMul`, `Sigmoid` and layout ops against one fixed definition, and `compare` says whether a difference is a bug or an allowed variation.
- **An enclosure instead of a tolerance.** `oxfuse analyze` over an input box returns, for every output element, an interval that holds the exact result and the reference float32 result for every input in the box, and `oxfuse conform` says whether another runtime's outputs are inside it ([analysis.md](analysis.md), [conform.md](conform.md)). Outside means "not explained by the reference rounding model", not "wrong by this much".
- **Numerical behaviour of a GPU.** `oxfuse gpu-selftest` reports FMA use, subnormal flushing, NaN behaviour and ulp error on any wgpu adapter. Results so far are in [adapters.md](adapters.md); a report for a card we have not seen is welcome.
- **Studying summation order.** `MatMul` is one fused multiply-add per step in ascending `k`, and `Sigmoid` uses an `exp` written for this project and hash-checked over all 2^32 inputs ([semantics.md](semantics.md)). Order and rounding are defined, not left to a library, so you can reason about the error of a graph exactly. A tool that bounds the error of a whole graph is on the [roadmap](../ROADMAP.md) and does not exist yet.
- **Teaching and review.** The IR, the verifier and the four exact passes are small enough to read in an afternoon ([architecture.md](architecture.md), [ir.md](ir.md)).

## Production, in a narrow sense

- **Regression and audit tests.** Keep golden outputs for a small model in the repository and fail a build when any bit moves: run `--backend reference` once, then `cmp` against `--backend cpu` or against the output of a new release.
- **A check on other stacks.** Run the same ONNX model on Oxfuse and on another runtime, then `compare` the outputs. Oxfuse reads float32 models built from a small operator subset ([onnx.md](onnx.md), 20 fixtures checked against onnxruntime and the `onnx` reference evaluator).
- **Small exact models where the bits matter more than the speed.** On the recorded machine the fast backend is about as fast as `ndarray` for small products and ahead of it at batch 1 ([benchmarks.md](benchmarks.md)). That is not a claim about your hardware, and large models need a real inference engine.

## What the fixed order costs

Each output element of a product is one chain of fused multiply-adds in ascending `k`. That is what gives the same bits on every tested platform, and it rules out splitting a sum across lanes or threads, tree sums and matrix units, which fast BLAS libraries use. The single-threaded `cpu` backend against `ndarray` on the 784-256-10 classifier, where above 1 means Oxfuse is faster:

| Machine | batch 1 | batch 8 | batch 32 |
|---|---|---|---|
| Apple M1 Pro (quiet laptop, [benchmarks.md](benchmarks.md)) | 3.90x | 0.97x | 0.70x |
| Xeon 2.2 GHz, AVX2 (Kaggle, five-round medians, [benchmarks.md](benchmarks.md)) | 3.84x | 0.75x | 0.55x |
| GitHub-hosted `ubuntu-latest` (x86_64, one weekly run) | 5.45x | 1.39x | 0.85x |
| GitHub-hosted `macos-latest` (arm64, one weekly run) | 3.70x | 0.60x | 0.73x |

The hosted rows are one run of the weekly `bench-trend` workflow on 2026-11-11 at the 0.7.0 head, on shared runners whose exact CPU is not pinned, so read them as a rough check on the others, not as a measurement of a named chip. This is the gap to `ndarray`, not the isolated price of determinism: `ndarray` also differs in blocking and packing, and no unordered variant of our own kernel has been timed. Batch 1 is ahead on every machine; from batch 8 up the result depends on the machine.

## What it is not

Not an inference server, not for training, not for large models, and not for speed-critical CPU work. The operator set is thirteen float32 ops plus a small ONNX subset, with NumPy broadcasting in `Add`, `Mul`, `Sub`, `Div`, `Min` and `Max` only and no batched `MatMul`. For those jobs use ONNX Runtime (through `ort`), `tract`, `candle` or `burn`; [comparison.md](comparison.md) quotes what each says about itself.

## What would have to change

Batched `MatMul`, more operators, and a stable API (the crates are below 1.0, and a minor version can break). The order and the evidence for each step are in the [roadmap](../ROADMAP.md); there are no dates.

## Try it

```sh
cargo install oxfuse
git clone https://github.com/sara-star-quant/oxfuse && cd oxfuse
oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json --backend reference --manifest ref.json > ref_out.json
oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json --backend cpu --manifest cpu.json > cpu_out.json
oxfuse compare ref_out.json cpu_out.json
```

The last command prints `verdict: identical`. Output from another runtime has no run record, so `compare` cannot say whether a difference is allowed. It reports it and exits 1:

```
out: 1 of 4 values differ, max 8 ulp, first at index 1
verdict: unresolved
error[E110]: outputs differ: unresolved
```

With run records from two Oxfuse runs (`--manifest-a`, `--manifest-b`) the verdict is `identical`, `permitted variation` (for example a GPU inside its documented bound) or `contract violation` ([manifest.md](manifest.md)).
