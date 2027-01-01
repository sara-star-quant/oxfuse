# Oxfuse

**A tensor-graph compiler in Rust whose float32 results are defined to the bit.**

[![crates.io](https://img.shields.io/crates/v/oxfuse.svg)](https://crates.io/crates/oxfuse)
[![docs.rs](https://img.shields.io/docsrs/oxfuse-core)](https://docs.rs/oxfuse-core)
[![MSRV](https://img.shields.io/crates/msrv/oxfuse)](https://crates.io/crates/oxfuse)
[![license](https://img.shields.io/crates/l/oxfuse.svg)](LICENSE)

[![ci](https://github.com/sara-star-quant/oxfuse/actions/workflows/ci.yml/badge.svg)](https://github.com/sara-star-quant/oxfuse/actions/workflows/ci.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/sara-star-quant/oxfuse/badges/coverage.json)](https://github.com/sara-star-quant/oxfuse/actions/workflows/coverage.yml)
[![kani](https://github.com/sara-star-quant/oxfuse/actions/workflows/kani.yml/badge.svg)](https://github.com/sara-star-quant/oxfuse/actions/workflows/kani.yml)
[![mutants](https://github.com/sara-star-quant/oxfuse/actions/workflows/mutants.yml/badge.svg)](docs/mutation-testing.md)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/19145/badge)](https://www.bestpractices.dev/projects/19145)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/sara-star-quant/oxfuse/badge)](https://scorecard.dev/viewer/?uri=github.com/sara-star-quant/oxfuse)

Define a small float32 graph once (JSON, or an ONNX model), type-check it, optimize it without changing a result bit and run it on a reference CPU backend, a fast SIMD CPU backend or, optionally, a GPU through wgpu. The CPU results are the same bits on every tested platform (Linux and Windows on arm64 and x86_64, macOS on arm64). Every claim has a test and a row in [docs/claims.md](docs/claims.md).

| Use Oxfuse when | Use something else when |
|---|---|
| float32 outputs must repeat bit for bit across x86 and ARM | you serve production traffic or large models |
| you need a reference to test a runtime, a kernel or an export against | you train models |
| you want a bound on how far an output is from the exact result | speed comes first |

For the right-hand column, use ONNX Runtime (through `ort`), `tract`, `candle` or `burn`; [docs/comparison.md](docs/comparison.md) quotes what several of the others say about themselves.

> **Status: experimental.** Thirteen float32 operators plus a small ONNX subset. The API is below 1.0. [Who it is for, and who it is not](docs/use-cases.md).

**Jump to:** [first run](#a-first-run) | [commands](#what-you-can-do-with-it) | [AI development](#for-ai-development-and-experiments) | [contract](#the-contract) | [operators](#operators-and-limits) | [platforms](#platforms) | [internals](#for-the-curious-how-it-is-built-and-checked) | [docs](#documentation)

## A first run

```sh
cargo install oxfuse                  # CPU backends; add --features wgpu and/or onnx
git clone https://github.com/sara-star-quant/oxfuse && cd oxfuse
oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json --backend cpu
```

No Rust toolchain? Each [release](https://github.com/sara-star-quant/oxfuse/releases) has prebuilt binaries (ONNX and GPU on) for the five platforms below, with `SHA256SUMS`. Check one with `shasum -a 256 -c SHA256SUMS --ignore-missing` and `gh attestation verify FILE --repo sara-star-quant/oxfuse`. As a library, depend on `oxfuse-core` and `oxfuse-runtime`, plus `oxfuse-wgpu` for the GPU backend and `oxfuse-onnx` for ONNX import.

A graph is named inputs, constants and nodes. This one is `relu(x @ w + b)` (`examples/tiny_mlp.json`):

```json
{
  "format_version": 1,
  "inputs": [{ "name": "x", "dtype": "f32", "shape": [2, 3] }],
  "constants": [
    { "name": "w", "dtype": "f32", "shape": [3, 2], "values": [1.0, 0.0, 0.0, 1.0, 1.0, 1.0] },
    { "name": "b", "dtype": "f32", "shape": [2, 2], "values": [-5.0, 0.0, 2.0, -4.0] }
  ],
  "nodes": [
    { "name": "projection", "op": "MatMul", "inputs": ["x", "w"] },
    { "name": "biased", "op": "Add", "inputs": ["projection", "b"] },
    { "name": "out", "op": "Relu", "inputs": ["biased"] }
  ],
  "outputs": ["out"]
}
```

    $ oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json
    {"outputs":[{"name":"out","shape":[2,2],"values":[0.0,1.0,1.0,0.0]}]}

Errors carry a code and a location: ``error[E017]: node `y`: MatMul: inner dimensions differ: [2, 3] x [4, 5] (at nodes[0])``.

## What you can do with it

**Run and reproduce**

| You want | Command |
|---|---|
| Golden outputs for a test suite: the fast backend must match the reference byte for byte | `oxfuse run g.json --inputs i.json --backend reference > golden.json`, then `--backend cpu > out.json`, then `cmp` |
| A record of a run plus a verdict on a difference | `oxfuse run ... --manifest run.json`, then `oxfuse compare golden.json out.json` ([docs/manifest.md](docs/manifest.md)) |
| To run a small ONNX model on the reference arithmetic | `oxfuse run model.onnx --inputs i.json --backend reference` (needs `--features onnx`) |
| What each optimization pass changes | `oxfuse inspect g.json` |

**Check and bound**

| You want | Command |
|---|---|
| To check another runtime's outputs against the exact result and the reference arithmetic, with no tolerance | `oxfuse conform out.json --graph g.json --inputs i.json` ([docs/conform.md](docs/conform.md)) |
| A bound on how far each output is from the exact result | `oxfuse analyze g.json --inputs i.json` ([docs/analysis.md](docs/analysis.md)) |
| A guaranteed range for each output over a whole range of inputs | `oxfuse analyze g.json --inputs boxes.json`, each input `{"shape", "lo", "hi"}` ([docs/analysis.md](docs/analysis.md)) |
| To check your own runtime against fixed outputs | the [golden corpus](docs/golden-corpus.md) attached to each release |
| To know whether a GPU can be trusted for your numerics | `oxfuse gpu-selftest` (needs `--features wgpu`) |

## For AI development and experiments

A numerical oracle for the code that runs your models. Useful when you write a kernel, export a model, change a runtime or let a coding agent do any of these, and want a yes or no that does not depend on a hand-picked tolerance.

```mermaid
flowchart LR
    M["graph or ONNX model"] --> C{"oxfuse conform"}
    Y["your runtime, kernel or export"] --> O["outputs (JSON)"]
    O --> C
    C --> V["inside, outside or unresolved"]
```

Try the loop from a clone. Here the `cpu` backend stands in for your runtime:

```sh
oxfuse run examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json --backend cpu > out.json
oxfuse conform out.json --graph examples/tiny_mlp.json --inputs examples/tiny_mlp.inputs.json
```

```text
out: 4 of 4 inside, 0 outside, 0 unresolved
out: enclosure reach over value: median 2.4e-7, max 2.4e-7
verdict: inside
```

- **Scriptable.** `conform` exits 0 only when every element is inside. An element it cannot decide is `unresolved`, never a pass. Outputs are JSON and errors have stable codes.
- **Find the wrong layer.** `--trace` judges each traced value from the ones before it and names the first step outside ([docs/conform.md](docs/conform.md)).
- **See it on a real model.** A public iris classifier checked against onnxruntime: [docs/public-model.md](docs/public-model.md).
- **Experiment with numerics.** `analyze` shows how rounding error grows through a graph, for one input or a box of them ([docs/analysis.md](docs/analysis.md)).

## The contract

- **Same bits on the tested platforms.** `MatMul` is one fused multiply-add per step in ascending `k`. `Sigmoid` uses an `exp` written for this project. The reference and the fast CPU backend agree bit for bit on x86 and ARM, at any SIMD level and thread count. A NaN's sign and payload are the one thing IEEE 754 leaves to the hardware.
- **Exact optimizer.** Four passes (constant folding, layout elision, common-subexpression elimination, dead-code elimination) never change an output bit, infinity and signed zero included.
- **A GPU is measured, not trusted.** `MatMul` matches the reference bit for bit on the measured devices that fuse the same way (Apple silicon through Metal and a Tesla T4; [docs/adapters.md](docs/adapters.md) lists the chips); the other ops are exact or have a documented bound, except `Softmax`, which the GPU backend refuses. `oxfuse gpu-selftest` measures any adapter.
- **Malformed input is rejected, not guessed.** Every error has a stable code and the JSON path of the offender; sizes and element counts are bounded before anything is allocated.

The precise rules are in [docs/semantics.md](docs/semantics.md).

## Operators and limits

| Op | Inputs | Attributes | Rule |
|---|---|---|---|
| `Relu` | 1 | none | `x > 0 ? x : 0`, NaN propagates |
| `Sigmoid` | 1 | none | `1 / (1 + exp(-x))` in `f32` |
| `Softmax` | 1 | `axis` | `exp(x - max) / sum` along `axis`, sum in ascending index order, same shape |
| `Add` | 2 | none | NumPy broadcasting: trailing dimensions are aligned, while a dimension of 1 (or a missing one) stretches |
| `Mul` | 2 | none | as `Add` |
| `Sub` | 2 | none | as `Add`; first minus second |
| `Div` | 2 | none | as `Add`; first divided by second |
| `Neg` | 1 | none | same shape; flips the sign |
| `Min` | 2 | none | as `Add`; NaN if either is NaN, `-0.0` below `+0.0` |
| `Max` | 2 | none | as `Add`; NaN if either is NaN, `+0.0` above `-0.0` |
| `MatMul` | 2 | none | rank 2: `[M, K] x [K, N]` |
| `Reshape` | 1 | `shape` | element count must match |
| `Transpose` | 1 | `perm` | output dim `i` is input dim `perm[i]` |

`f32` only, row-major. CPU by default; an optional GPU backend (`--features wgpu`, `--backend wgpu`) is measured on the devices in [docs/adapters.md](docs/adapters.md), with no support claimed for any device. The GPU backend refuses `Softmax`, a graph with more than 10,000 values and outputs together and tensors over the device's storage-buffer limit. Not supported: broadcasting in `MatMul`, batched `MatMul`, `-1` in `Reshape`, NaN or infinity in JSON files, a GPU in the default build. The plan for more operators is in [ROADMAP.md](ROADMAP.md).

## Platforms

Every pull request that changes code runs the tests, the threaded tests and the sweep that hashes all 2^32 `exp` and `Sigmoid` inputs on five platforms. The hash must come out the same on all of them. The GPU tests run on one of them, Linux x86_64, on a software adapter. The macOS job does not block a merge; a release needs it green.

| OS | Architecture | CI runner |
|---|---|---|
| Linux (Ubuntu) | x86_64 | `ubuntu-latest` |
| Linux (Ubuntu) | arm64 | `ubuntu-24.04-arm` |
| macOS | arm64 (Apple silicon) | `macos-latest` |
| Windows | x86_64 | `windows-latest` |
| Windows | arm64 | `windows-11-arm` |

It needs Rust 1.89 or newer. macOS on Intel passes the same checks in a [manual workflow](.github/workflows/platforms.yml), not on every pull request. Not tested: 32-bit targets, big-endian targets, WebAssembly. The optional GPU backend is measured on the adapters in [docs/adapters.md](docs/adapters.md), not on every CI platform.

### GPUs

The GPU backend runs on wgpu (Vulkan, Metal, DX12). It is measured on Apple silicon (Metal; the M1 Pro and the macOS CI runner's device, other Apple chips are untested), a Tesla T4 (NVIDIA, Vulkan, a free notebook) and on software adapters, see [docs/adapters.md](docs/adapters.md). AMD and Intel Arc cards should work through Vulkan or DX12 but are untested. If you try your card, run `oxfuse gpu-selftest` and share the report in an issue.

## For the curious: how it is built and checked

```mermaid
flowchart LR
    I["JSON graph or ONNX"] --> T["typed IR and verifier"]
    T --> P["4 exact passes"]
    P --> R["reference backend"]
    P --> S["SIMD CPU backend"]
    P --> G["wgpu backend (optional)"]
    T --> A["analyze and conform"]
```

| Crate | What it holds |
|---|---|
| [`oxfuse-core`](crates/core) | IR, verifier, passes |
| [`oxfuse-runtime`](crates/runtime) | tensors, reference and CPU backends, analysis |
| [`oxfuse-wgpu`](crates/wgpu) | GPU backend and self-test |
| [`oxfuse-onnx`](crates/onnx) | ONNX import |
| [`oxfuse`](crates/cli) | command line |

As a library: `cargo run --release -p oxfuse-runtime --example optimize_and_run` (passes, then both CPU backends) and `cargo run --release -p oxfuse-wgpu --example matmul` (GPU, with the bound check).

| Property | How it is established |
|---|---|
| Correct against an independent implementation | NumPy float64 oracle, seeded random corpus plus all examples |
| `MatMul` and `Sigmoid` return the same bits on the tested platforms | One fused multiply-add per matmul step, an `exp` of our own plus a hash of all 2^32 `exp` and `Sigmoid` outputs that macOS, Linux and Windows CI each reproduce |
| Fast backend equals reference, bit for bit (all NaNs count as one value) | Contract tests, random-graph tests, differential fuzzing on arm64 and x86_64 |
| Optimizations are exact, including infinity, signed zero and where NaNs appear | Equivalence tests with and without passes |
| Tests detect real defects | cargo-mutants: the tests stopped every viable mutant of the CPU-side crates in the last full run, reproduced by parallel CI shards (counts and date in the linked page); the GPU crate is mutation-tested locally on a real adapter ([docs/mutation-testing.md](docs/mutation-testing.md)) |
| Line coverage | cargo-llvm-cov in CI, library code only; it says what the tests run, mutation testing says how well they check it |
| Hostile input is handled | Loader fuzzing, bounded allocation, 3.07M generated graphs compared across backends with no divergence (run of 2026-10-20) |
| GPU backend: exact where IEEE allows, bounded elsewhere | Relu bit-exact on all 2^32 inputs; MatMul bit-identical to the reference on the Apple silicon GPUs and the Tesla T4 measured so far (inside the float64 bound on any adapter); Sigmoid inside a measured ulp bound; a CPU model of every kernel grid; Kani bounded model checking of the dispatch fold and the matmul, transpose, permute and broadcast index arithmetic (bounded sizes, not a proof of the whole backend) |
| ONNX models run correctly | 20 fixtures checked against onnxruntime and the `onnx` reference evaluator, bit-exact except the `Sigmoid` and `Softmax` models; importer fuzzing ([docs/onnx.md](docs/onnx.md)) |
| Builds on Rust 1.89 or newer | MSRV job in CI |

Every claim maps to a row and a reproduction command in [docs/claims.md](docs/claims.md).

Measured speeds, with machine and commands, are in [docs/benchmarks.md](docs/benchmarks.md). On a 512x512 matmul the single-threaded fast backend runs at 0.77x of `ndarray`'s speed (3.6x with threads), while one row against a 784x10 weight runs at 3.4x `ndarray`'s speed. A 784-256-10 classifier with a bias after each product runs at 3.9x `ndarray`'s speed at batch 1, 0.97x at batch 8 and 0.70x at batch 32 (0.85x with threads), all on the recorded machine.

## Documentation

| To | Read |
|---|---|
| Decide whether it fits | [Use cases](docs/use-cases.md), [Comparison](docs/comparison.md), [Benchmarks](docs/benchmarks.md), [Roadmap](ROADMAP.md), [Changelog](CHANGELOG.md) |
| Use it | [ONNX import](docs/onnx.md), [Conformance](docs/conform.md), [Error bounds](docs/analysis.md), [Run record](docs/manifest.md), [Golden corpus](docs/golden-corpus.md), [Public model](docs/public-model.md), [Adapters](docs/adapters.md) |
| Understand it | [Architecture](docs/architecture.md), [IR](docs/ir.md), [Numerical semantics](docs/semantics.md), [Numeric contract matrix](docs/contract.json), [Optimization passes](docs/optimization-passes.md) |
| Verify it | [Claims and how to reproduce them](docs/claims.md), [Mutation testing](docs/mutation-testing.md), [Audit guide](docs/audit.md), [Provenance](docs/provenance.md), [Licensing](docs/licensing.md), [AI use](docs/ai-use.md) |
| Change it | [Contributing](CONTRIBUTING.md), [Adding an op](docs/adding-an-op.md) |

## AI use

AI tools (Claude Code) write most of the code under one maintainer's direction and review. Tests, mutation testing, fuzzing and comparisons with NumPy and onnxruntime check it. [docs/ai-use.md](docs/ai-use.md) has the history, the tools and the limits.

## Security, contributing, citing

Report a vulnerability through the private channel in [SECURITY.md](SECURITY.md). Contributions are welcome under a sign-off (DCO) rule: see [CONTRIBUTING.md](CONTRIBUTING.md) for the gate (`just ci`), the oracle check and the release steps. [GOVERNANCE.md](GOVERNANCE.md) says who decides and what happens if the maintainer stops; [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) says how to behave and where to report. To cite Oxfuse, use "Cite this repository" on GitHub ([CITATION.cff](CITATION.cff)).

Copyright 2026 SARA STAR QUANT LLC. Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
