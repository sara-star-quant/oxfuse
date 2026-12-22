# Changelog

All notable changes. The format follows Keep a Changelog; versions follow Semantic Versioning, and the crates move together on one version.

## Unreleased

## 0.11.1 - 2026-12-22

- Security: the GPU backend refuses a graph with more than 10,000 values and outputs together (`E010`); releasing its buffers took time that grew with the square of their number. The CPU and reference backends have no such cap.
- Security: `analyze` and `conform` bound a `Softmax` row in linear time; the work grew with the square of the row length.
- Security: a graph or ONNX model that lists one output name twice is now an error. Outputs count against `max_values` and, when a value repeats, against `max_total_elements`.
- Security: the ONNX importer refuses protobuf groups, which skipped the message limit.
- Security: the ONNX importer bounds the memory a small model can take. Value names are at most 1024 bytes, repeated strings count against the message limit, tensor rank and `Reshape` shapes are checked first and `Identity` no longer copies int64 data.
- Security: `compare` and `conform` cap outputs files at 1 GiB and run records at 64 MiB.

## 0.11.0 - 2026-12-11

- Add `scripts/public_model.py` and a page that records a public iris model checked against onnxruntime with `conform` and `analyze`; `conform_vs_ort.py` gates a seeded twin of that model.
- `Softmax` joins the operator set (ONNX opset 13 semantics, any axis). Each row is `exp(x - max) / sum` with the project's own `exp` and the sum in ascending index order, so the reference and the CPU backend agree bit for bit and a row never depends on the other rows. `analyze` and box analysis bound it. The GPU backend refuses a graph that contains it. `Op` gains a variant, so an exhaustive `match` on it needs an arm.

## 0.10.0 - 2026-12-10

- ONNX import reads the ML-domain `Scaler` and `LinearRegressor`, so a scikit-learn pipeline of a scaler and a linear model loads and can be checked with `conform`.
- `--dim INPUT:AXIS=N` sets a dimension that has no name in the model.
- The GPU backend moves to wgpu and naga 31.
- `scripts/ort_trace.py` writes the outputs and the trace of an ONNX model run in onnxruntime, and `scripts/conform_vs_ort.py` measures `conform` against it; CI runs it on native x86_64 and arm64 runners.
- `oxfuse conform --trace FILE` judges intermediate values step by step: each traced value is checked from the traced values before it, so a wrong layer is outside at its own step and the report ends with `first outside step: NAME (OP)`. The library function `oxfuse::conform` takes the trace path as a new last argument.
- The value a `Min`, `Max` or `Clip` node produces now carries its ONNX output name in graph dumps. Before, it ended in `.max` or `.fold` plus a number.
- `oxfuse-wgpu` on a software DX12 adapter (Windows without a GPU) now makes devices, compiles pipelines, submits and waits one thread at a time. The renderer Windows ships could end the process with an access violation when threads drove it at once. Real GPUs are unaffected.

## 0.9.1 - 2026-12-07

- 0.9.1 fixes two defects of 0.9.0: `conform` passing outputs it could not check, and Linux binaries that did not start on older distributions. The public API does not change, but `conform` now exits 1 for some runs that exited 0.
- Require `serde_json` 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650). Both need its `raw_value` feature, which oxfuse does not enable.
- The Linux release binaries build on Ubuntu 22.04 and need glibc 2.35 or older. The x86_64 binaries of 0.8.0 and 0.9.0 need glibc 2.43 and do not start on Ubuntu 24.04; `cargo install oxfuse --features onnx` builds from source instead. The packaging smoke test now refuses a binary above that floor.
- `oxfuse conform` could answer `inside` for any output of a deep network, because the enclosure had grown wider than the values themselves. For point inputs an element whose enclosure reaches from the reference value at least as far as zero is now `unresolved` (exit 1), and the report says how far the enclosure reaches. This includes a correct value that nearly cancels to zero. Nothing that was outside or unresolved before passes now. See `docs/conform.md`.

## 0.9.0 - 2026-11-25

- 0.9.0 adds conformance: an enclosure of the reference arithmetic over a box of inputs (`analyze`, `analyze_box`) and a verdict on another runtime's outputs against it (`conform`), with no tolerance to choose. It is a minor release because it adds public API and commands; `cargo semver-checks` finds no breaking change against 0.8.0, and the new error variants sit on enums that are already `#[non_exhaustive]`. New error codes: `E022` (an input box with a NaN end or `lo > hi`), `E114` and `E115` (`conform`: outputs not inside the enclosure, and outputs that do not match the graph).
- The library crates `oxfuse-core` and `oxfuse-onnx` now deny panicking indexing, `unwrap`, `expect` and `panic` outside tests (two documented exceptions), so a crafted file reaches an error, not a panic, by construction. No behavior change.

- New command `oxfuse conform OUTPUTS --graph G --inputs I`: checks another runtime's outputs (the JSON `run` prints) against the enclosure of the graph over the inputs (points or boxes) and says, per element, inside, outside or unresolved, with no tolerance. Exit code 0 only when every element is inside; the report is printed either way. A missing or extra output, a different shape and an unreadable file are named errors (E115, E111, E113). See `docs/conform.md`.

- New library function `oxfuse_runtime::analyze_box` (and `analyze_box_with` for a chosen symbol budget, default `DEFAULT_MAX_SYMBOLS` = 256): for an input box `[lo, hi]` it returns, per output element, an interval that contains the exact real result and the reference float32 result for every input in the box. It tracks correlations with affine forms (a value used twice is not counted twice, so the width grows slowly with depth) and intersects them with plain interval arithmetic with outward rounding, so it is never wider than that. On random 16-wide ReLU networks at +-1 percent boxes the median width stays within 2.6 times the range the reference backend reaches over 400 sampled points up to depth 6, where plain intervals reach 287 times. A divisor that reaches zero, an infinite endpoint, or a result that can be NaN (0 / 0, infinity minus infinity, zero times infinity) gives an element unbounded on both sides, and so does anything computed from it: a finite enclosure never claims to contain a NaN. It refuses to run on a thread that flushes subnormals to zero, like `analyze`. New error `Error::InvalidBox` (E022) for a NaN endpoint or `lo > hi`.
- `oxfuse analyze` accepts a box for any input, `{"shape", "lo", "hi"}` instead of `{"shape", "values"}` (points and boxes can be mixed), and then prints `lo` and `hi` per output element, with `null` for an unbounded end. A file of points prints exactly what it did before. `oxfuse run` still takes points only.

- `oxfuse analyze` states its assumptions (round to nearest, a correctly rounded fused multiply-add, gradual underflow, float32 inputs) and refuses to run on a thread that flushes subnormal floats to zero, where its rounding model would not hold.

- `oxfuse analyze` on an imported `Gemm` with `beta` other than 1 and a constant `C` now counts the rounding of `beta * C`. The importer used to fold that product before the graph existed, so the interval left it out. The output bits do not change, and the bound grows by that one rounding.

## 0.8.0 - 2026-11-17

- New operators `Min` and `Max`, exact: IEEE 754-2019 `minimum` and `maximum` per element, so a NaN in either operand gives NaN and `-0.0` sorts below `+0.0` whichever order the operands come in (onnxruntime 1.31.0 on CPU gives the same). They broadcast like `Add`, and because the result is always one of the operands the CPU backend may write it into either operand's buffer. `analyze` carries the larger input bound. The ONNX importer lowers `Min` and `Max` of two or more operands, and `Clip` as `Min(Max(x, min), max)` (opset 13 inputs, scalar bounds; an omitted bound skips its step, see `docs/onnx.md` for where onnxruntime differs). Adding a variant to `Op` is breaking for code that matches it exhaustively, so this ships as a minor release.
- The GPU backend runs `Min` and `Max` too, on the bit pattern, so they are exact for every input including NaN, infinity and the two zeros.
- Release binaries and `SHA256SUMS` carry a keyless cosign bundle (`<file>.sigstore.json`) next to the build attestation; verify with `cosign verify-blob` (see `docs/audit.md`). `release.py check` also compares `fuzz/Cargo.lock` with the workspace version, and CI has one `required` job for the branch ruleset.
- The GPU backend runs `Sub`, `Div` and `Neg`, with the same broadcasting as `Add`. `Sub` is bit-exact on normal values like `Add`, `Neg` flips the sign bit on the bit pattern and is exact for every input, and `Div` is bounded: the shading language allows 2.5 ulp, the tests enforce 3 on every adapter and an Apple M1 Pro measured 2. Before, `compile` returned `Error::Backend` for these three.

## 0.7.0 - 2026-11-08

- New operators `Sub`, `Div` and `Neg`, all exact (one IEEE operation per element, no rounding for `Neg`). `Sub` and `Div` broadcast like `Add`, and operand order is part of their meaning, so the fast CPU backend overwrites only the first operand's buffer for them. `analyze` bounds them (`Div` is infinite when the divisor's interval reaches zero), the ONNX importer lowers `Sub`, `Div` and `Neg`, and the NumPy oracle corpus covers all three. The GPU backend has no kernel for them yet and returns `Error::Backend` naming the operator. Adding a variant to `Op` is breaking for code that matches it exhaustively, so this ships as a minor release.
- Each library crate is tested on its own: a `standalone` CI job runs `cargo test -p` for `oxfuse-core`, `oxfuse-runtime` and `oxfuse-onnx` and fails if core depends on another oxfuse crate, onnx on a backend, or runtime on onnx or wgpu. The crate README examples run as doctests, and the `oxfuse-onnx` example now builds a model in memory and imports it with no runtime.

## 0.6.0 - 2026-11-05

- `Add` and `Mul` broadcast like NumPy: trailing dimensions are aligned and a dimension of 1 or a missing one stretches, so a bias `[n]` adds to `[m, n]` and a column `[m, 1]` scales it (`examples/bias_add.json`). The rule is `numpy_broadcast`; the reference kernel reads each operand through `broadcast_map`, equal shapes and scalars keep their own loops, and `analyze` bounds broadcast operands. The ONNX importer still expands constants itself (see below).
- The `mlp` benchmark graph has a bias after each product, so it times the work of a real classifier. Speeds in `docs/benchmarks.md` are re-measured on a quiet M1 Pro: batch 1 is 3.9x `ndarray`, batch 8 0.97x and batch 32 0.70x (0.85x with threads; the bias is a separate pass over the activations). On the Kaggle Xeon the single-thread `cpu` backend is 3.84x `ndarray` at batch 1, 0.75x at batch 8 and 0.55x at batch 32.
- The ONNX importer passes `Add`, `Mul` and the `Gemm` bias to the IR's broadcasting instead of expanding constants. A bias or scale that is a runtime input now imports; before it was an error. The `OnnxError::Limit` variant (`E313`) is removed, since nothing raised it any more; the core limits apply to the output and E313 is not reused (breaking for code that matched it).
- The GPU backend runs the broadcast too: a strided kernel (`shaders::binary_strided`, output rank up to 8) with a CPU model of its grid, tests of all 940 small shape pairs against the reference on the model and on an adapter, and a Kani proof that the walk stays inside each operand and reaches all of it. Equal shapes and scalars keep the plain kernel.
- Breaking: `Limits` is `#[non_exhaustive]`, so a later limit is not a breaking change. Build one from `Limits::default()` and the `with_*` methods (`Limits::default().with_max_values(10)`); a struct literal no longer compiles outside `oxfuse-core`. New limit `max_macs` (no cap by default): `GraphBuilder::finish` refuses a graph whose `estimated_macs` is above it with `LimitExceeded { what: "multiply-adds" }`, so a library user or an ONNX import is protected before any pass runs. `oxfuse run --max-macs N` now sets it and still reports `E109`.
- Licensing: a sign-off (DCO) rule for outside commits, a ScanCode licence scan on release branches and a local snippet scan (`just licence-snippets`) for releases. `docs/licensing.md` records the licence review (what ships, under what terms, the options compared, why Apache-2.0 stays). `NOTICE` now credits the ONNX project for the file format description the importer follows, and the binary's `THIRD_PARTY_LICENSES.txt` says its own crates are listed under their own licence.
- `oxfuse analyze graph.json --inputs inputs.json` prints every output with a bound: the exact real-number result lies within `value +- bound`, computed by replaying the fixed operator order with the standard rounding model. `oxfuse_runtime::analyze` is the library entry point. For the inputs given only, and pessimistic (3.7 times the real error at the median on the oracle corpus). See `docs/analysis.md`.
## 0.5.1 - 2026-10-30

- With the `parallel` feature, a few rows (4 to 16) of a large product are split by columns over up to four threads, where before they ran on one. With a 1024 by 1024 weight, 5 rows take 0.6x and 8 rows 0.5x of the time on an M1 Pro and on x86 (4 vCPU Xeon). Each sum stays whole in one task, so the bits do not change with the thread count.
- The fast CPU matmul runs one and two rows as wider blocks (four and two strips of 16 columns), which hides the latency of the fused multiply-add. The bits do not change. A 784-256-10 classifier at batch 1 is 1.5x faster on an M1 Pro and on x86 (Xeon 2.2 GHz), batch 8 is 8 percent faster, batch 32 is unchanged.- Docs: `docs/use-cases.md` says what Oxfuse is for in research and in narrow production uses, and what it is not for; the crate READMEs link it. Each crate README now says what the crate is for in AI work and carries an example that runs from crates.io alone (the `oxfuse` README is a complete run without a clone).
- CI: `cargo semver-checks` runs on release branches, the NumPy oracle check runs on every change (bounded outputs are compared inside their bound, since a BLAS differs in the last bits between machines), and the pull request mutants job runs as four shards and is cancelled by a new push.

## 0.5.0 - 2026-10-29

- Breaking: `Error`, `OnnxError` and `CliError` are `#[non_exhaustive]`, so a `match` on them needs a `_` arm and later variants are not breaking. `OnnxError::TooManyMessages` and the new `CliError` variants (`E109` to `E113`) arrive with this release, and `RunOptions` gained fields.
- Prebuilt `oxfuse` binaries (ONNX and GPU features on) for Linux and Windows on x86_64 and arm64 and macOS on arm64, attached to each release with `SHA256SUMS` and a build attestation (`gh attestation verify`). Each archive carries `LICENSE`, `NOTICE` and `THIRD_PARTY.txt`.
- Benchmarks: an `mlp` group (a 784-256-10 classifier at batch 1, 8 and 32) with an `ndarray` control, the report regenerated from one run, and a weekly non-gating `bench-trend` workflow on one x86_64 and one arm64 runner.
- A golden corpus for other runtimes' CI: graphs with the exact bits Oxfuse returns, built by `just golden`. See `docs/golden-corpus.md`.
- `oxfuse compare A B` compares two outputs files bit by bit and gives a verdict (identical, permitted variation, contract violation, unresolved) using the run records from `--manifest`. See `docs/manifest.md`.
- `oxfuse run --manifest FILE` writes a JSON record of the run: version, backend, platform, SIMD level, and SHA-256 of the model, inputs and each output. See `docs/manifest.md`.
- `oxfuse run --max-macs N` refuses a graph that needs more than `N` multiply-adds (`E109`) before any pass runs, and `Graph::estimated_macs` gives the number.
- The ONNX importer counts messages before decoding and refuses more than ten per `max_values` (`E314`). A 16 MiB file of empty nodes took 1.2 GB to decode and now fails at 21 MB.

## 0.4.1 - 2026-10-27

- GPU backend: a panic in one thread no longer poisons the device state for every later call (locks recover instead of panicking); a failed shader compile is dropped from the shared pipeline cache so a retry compiles again; when a device error and a backend error happen in one call, the device error is reported first and the backend error follows as context (typed errors such as a wrong input count are never replaced).
- Tests and docs: a row's result is proven independent of the batch size (row counts from 1 to 13 and 31 to 70, across the register block, the k-tile, the tail columns and the thread split) on the reference and fast CPU backends and on fusing GPU adapters; `docs/semantics.md` states it.
- `docs/contract.json` states each operator's numeric contract on the reference, CPU and GPU backends (exact, fused-defined, own-math, bounded or measured). A test fails when an operator has no row, an evidence path is missing or a named test does not exist.
- `docs/provenance.md` records the source and licence of every algorithm and of the dependencies; a test fails when a function of the math and kernel files has no row.
- `docs/comparison.md`: what ONNX Runtime, tract, rten, candle, Burn and the RepDL paper say about themselves (scope, licence, devices, training, reproducibility, ONNX operators, releases), each cell quoted from the page at a named version with the link and the date read. No speed column, no ranking. `just links` checks the links before a release.
- CI and `cargo deny`: unknown registries and git sources are denied, and the mutants workflow no longer interpolates the base branch name into a shell command.

## 0.4.0 - 2026-10-23

- Testing and evidence: CI runs the test suite and a hash over all 2^32 `exp` and `Sigmoid` inputs on five platforms (Linux, Windows on x86_64 and arm64, macOS on arm64) and the hash must match; weekly mutation testing runs in nine parallel jobs with a known-survivors ratchet, and all 973 viable mutants of the CPU-side crates are stopped (1062 in total, 0 missed); Kani proofs cover the transpose composition and band placement.
- Licence: `LICENSE` names the copyright owner (Copyright 2026 SARA STAR QUANT LLC) and every crate ships `LICENSE` and a `NOTICE` file.
- The fast CPU matmul reads the last columns of B in place instead of copying them first, which makes narrow outputs such as a 784 by 10 classifier head 3 to 4 times faster at one row. `just bench` now also times small batches against a hidden-layer weight and the classifier head.
- The reference matmul runs with hardware fused multiply-add on x86 too (it was 2.4 times slower there than in 0.3.0 after the fused definition). The bits do not change.
- Breaking: `Sigmoid` uses an `exp` written for this project instead of the platform's, so it no longer depends on the platform's math library: the same bits on the tested platforms, within 1 ulp of the correctly rounded result (6,412,479 of 2^32 inputs differ from it, all by 1 ulp). The bits differ from 0.3.0 in the last place for some inputs. The fast CPU `Sigmoid` runs on SIMD vectors and takes about half the time (1.76 ms to 0.84 ms for 2^20 elements on an M1 Pro).
- The fast CPU matmul runs on explicit SIMD vectors (`fearless_simd`), and x86 picks AVX2 or AVX-512 at run time with no build flags. Without it the fused multiply-add would call into libm on x86 and run about 40 times slower. Minimum Rust is now 1.89.
- Breaking: `MatMul` now does one fused multiply-add per step (`acc = fma(a, b, acc)`, ascending k, from `+0.0`), so results can differ from 0.3.0 in the last bits. The reference and the CPU backends agree bit for bit on the tested platforms, and the GPU backend matches them on the adapters that fuse (Apple M1 Pro and Tesla T4 measured). The fast CPU matmul is about 1.5 times faster at 512 by 512.
- `Executable::run_many` runs a batch of inputs; the GPU backend submits the batch at once and waits once. The default implementation calls `run` per element.
- GPU backend: `run` records the kernels and the output copies in one command buffer and waits once for all outputs.
- `just bench-ab` compares a benchmark filter between a base commit and the working tree over interleaved rounds.
- GPU backend: a lost device is reported as `Error::Backend("device lost ...")` by every call, and a later call no longer panics inside wgpu; validation and out-of-memory errors are attributed to the thread and call that caused them; uploads write straight into the mapped buffer; `Context::with_timeout` replaces the fixed 30 second wait.
- The weekly fuzz run also compares generated graphs on a software Vulkan device (`gpu_generated`).
- GPU backend: executables on one device share compiled pipelines, so compiling many graphs no longer recompiles the same shaders.
- Crate metadata: `artificial-intelligence` category and the `onnx`, `inference` and `wgpu` keywords where they apply, shorter descriptions, `docs.rs` builds with all features for `oxfuse` and `oxfuse-wgpu`.
- Crate-level docs with a runnable quick start for `oxfuse-core` and `oxfuse-runtime`; sub-crate READMEs point to the root README.
- README: who the project is for and who it is not for.
- GPU backend: `Context::with_timeout` clamps the timeout to one year, so `Duration::MAX` no longer panics; a device loss during `wait_idle` is reported as a loss and not as a poll error.
- Docs: the `Sigmoid` accuracy claim names the exact count (6,412,479 inputs differ from the correctly rounded result), and `docs/semantics.md` states the default floating-point environment and that `parallel` is tested on 64-bit only.

## 0.3.0 - 2026-10-21

- ONNX import for a small float32 operator subset (`oxfuse-onnx`, `oxfuse --features onnx`), opsets 13 to 21, every unsupported feature a named error.
- Simpler GPU host code, measured NVIDIA wording, a security policy.

## 0.2.1 - 2026-10-21

- Crate descriptions, keywords and READMEs updated for the GPU backend. No code changes.

## 0.2.0 - 2026-10-21

- wgpu backend (`oxfuse-wgpu`, `--backend wgpu`, `oxfuse gpu-selftest`).
- Breaking: `Error::Backend` (E021) added to `oxfuse-core`.

## 0.1.0 - 2026-10-20

- First release: seven ops, exact optimization passes (constant folding, common-subexpression elimination, dead-code elimination), reference and fast CPU backends, JSON graph format, NumPy oracle.
