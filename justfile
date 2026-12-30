set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

export RUSTDOCFLAGS := "-D warnings"

default: ci

fmt-check:
    cargo fmt --all -- --check

lint:
    cargo clippy --workspace --all-targets --locked -- -D warnings

test:
    cargo test --workspace --locked
    cargo test -p oxfuse --features onnx --locked --test onnx

# Build everything and run every test on the oldest supported compiler.
msrv:
    cargo +1.89 check --workspace --all-targets --locked
    cargo +1.89 test --workspace --locked
    cargo +1.89 test -p oxfuse-runtime -p oxfuse --features parallel --locked

doc:
    cargo doc --workspace --no-deps --locked

deny:
    cargo deny check

# The fuzz crate sits outside the workspace, so an exhaustive match on `Op` there is invisible to the other recipes.
fuzz-check:
    cargo check --manifest-path fuzz/Cargo.toml --all-targets --locked

ci: fmt-check lint test doc fuzz-check

# Everything the required CI jobs run that a laptop can: run it before every push.
ready: ci scripts-test

# Cross-check hand-computed examples and the committed corpus against the NumPy oracle.
oracle-check:
    python3 -I scripts/gen_expected.py examples --check
    python3 -I scripts/gen_expected.py corpus --check
    just scripts-test

# Check the committed ONNX fixtures against onnxruntime and the onnx reference
# evaluator. Needs the virtualenv: `uv venv --python 3.14 .venv-onnx` (onnxruntime
# has no wheel for newer Pythons), then `uv pip install --python .venv-onnx/bin/python -r scripts/requirements-onnx.txt`.
onnx-check:
    .venv-onnx/bin/python -I scripts/test_gen_onnx_fixtures.py
    .venv-onnx/bin/python -I scripts/gen_onnx_fixtures.py --check

# Check `oxfuse conform` against onnxruntime on seeded networks (gates and a report). Needs the onnx virtualenv.
conform-ort:
    cargo build --release -p oxfuse --features onnx --locked
    .venv-onnx/bin/python -I scripts/conform_vs_ort.py --oxfuse target/release/oxfuse

# Build the golden corpus archive for a release: graphs plus the exact bits (docs/golden-corpus.md).
golden:
    GOLDEN_OUT="$PWD/target/golden" cargo test -p oxfuse --test golden --locked -- --ignored write_corpus
    python3 -I scripts/pack_golden.py target/golden target/oxfuse-corpus-$(cargo pkgid -p oxfuse | sed 's/.*[#@]//').tar.gz

# The stdlib-only tests of the helper scripts (CI runs this).
scripts-test:
    python3 -I scripts/test_pack_golden.py
    python3 -I scripts/test_bench_trend.py
    python3 -I scripts/test_package_release.py
    python3 -I scripts/test_gen_expected.py
    python3 -I scripts/test_release.py
    python3 -I scripts/test_dco_check.py
    python3 -I scripts/test_licence_scan_check.py
    python3 -I scripts/test_coverage_badge.py
    python3 -I scripts/test_pre_merge.py

# Regenerate the seeded random-graph corpus (needs numpy, see scripts/requirements.txt).
corpus:
    python3 -I scripts/gen_expected.py corpus

# Mutation testing is split into shards, one package each. The recipes below run
# the same commands as the weekly CI jobs (docs/mutation-testing.md, "Shards").
mutants_opts := "-j 2 --timeout-multiplier 5 --minimum-test-timeout 20"

# All CPU-side shards in a row (about 1 hour on an M1 Pro). The wgpu shard is separate: it needs an adapter.
mutants: mutants-core mutants-runtime mutants-cli mutants-onnx

mutants-core *args:
    cargo mutants -p oxfuse-core --test-workspace true {{mutants_opts}} {{args}}

# The CI job splits this into 12 shards that run in parallel; run one with `just mutants-runtime --shard 2/12` (shards are numbered 0 to 11).
mutants-runtime *args:
    cargo mutants -p oxfuse-runtime --features parallel --test-workspace true {{mutants_opts}} {{args}}

# Builds the CLI with both optional backends; the GPU tests need an adapter or they do nothing.
mutants-cli:
    cargo mutants -p oxfuse --features wgpu,onnx --test-workspace true {{mutants_opts}}

mutants-onnx:
    cargo mutants -p oxfuse-onnx --test-package oxfuse-onnx {{mutants_opts}}

# The GPU crate (634 mutants, about 100 minutes on an M1 Pro). Needs an adapter. Narrow it with
# extra arguments, for example `just mutants-wgpu -f crates/wgpu/src/exec.rs`.
mutants-wgpu *args:
    cargo mutants -p oxfuse-wgpu --test-package oxfuse-wgpu {{mutants_opts}} {{args}}

# Compare the missed mutants of the last run with docs/known-survivors.txt. Example: `just mutants-check crates/core/`.
mutants-check prefix:
    python3 -I scripts/mutants_check.py --full --only {{prefix}}

# Compare a benchmark filter between a base commit and the working tree, interleaved over several rounds,
# so a result is judged against the run-to-run spread. Example:
# just bench-ab 'sigmoid/cpu' --package oxfuse-runtime --features parallel
bench-ab filter *args:
    python3 -I scripts/bench_ab.py {{args}} '{{filter}}'

# Full benchmark run. Slow, noisy on a busy machine; close other apps first.
bench:
    cargo bench -p oxfuse-runtime --locked

# Rewrite docs/benchmarks.md from the last benchmark run.
bench-report:
    python3 -I scripts/bench_report.py --write

# Compile the benchmarks without running them (what CI does).
bench-check:
    cargo bench -p oxfuse-runtime -p oxfuse-wgpu --locked --no-run

# The CLI built with the GPU backend: lint and tests (needs an adapter, or the tests do nothing).
test-wgpu:
    cargo clippy -p oxfuse -p oxfuse-wgpu --all-targets --features oxfuse/wgpu,oxfuse/onnx --locked -- -D warnings
    cargo test -p oxfuse -p oxfuse-wgpu --features oxfuse/wgpu,oxfuse/onnx --locked

# Hash of exp and sigmoid over all 2^32 inputs, on this machine. CI runs it on every OS: one hash everywhere.
exp-sweep:
    cargo test --release -p oxfuse-runtime --lib --locked vecmath -- --ignored

# Tests with the threaded matmul compiled in.
test-parallel:
    cargo clippy -p oxfuse-runtime -p oxfuse --all-targets --features parallel --locked -- -D warnings
    cargo test -p oxfuse-runtime -p oxfuse --features parallel --locked

# Fuzzing needs the nightly toolchain and `cargo +stable install cargo-fuzz --version 0.13.2 --locked`.
fuzz_toolchain := "nightly-2026-05-22"

# Copy every shipped graph into the fuzz corpus.
fuzz-seed:
    mkdir -p fuzz/corpus/loader fuzz/corpus/differential fuzz/corpus/onnx
    cp crates/onnx/tests/fixtures/*.onnx fuzz/corpus/onnx/
    for dir in examples tests/corpus tests/invalid tests/passes; do \
      for f in $dir/*.json; do \
        case "$f" in *.inputs.json|*.expected.json) continue;; esac; \
        cp "$f" "fuzz/corpus/loader/$(echo $f | tr / _)"; \
        cp "$f" "fuzz/corpus/differential/$(echo $f | tr / _)"; \
      done; \
    done

# `just fuzz loader 60` runs one target for that many seconds. The target triple is the compiler's host, because a
# cargo-fuzz installed as a static musl binary (as in CI) would otherwise build for musl, where sanitizers fail.
fuzz target seconds="60": fuzz-seed
    cd fuzz && cargo +{{fuzz_toolchain}} fuzz run --target "$(rustc +{{fuzz_toolchain}} -vV | sed -n 's/host: //p')" {{ if target =~ '^gpu' { '--sanitizer none' } else { '' } }} {{target}} -- -max_total_time={{seconds}}

# All 2^32 f32 patterns through Relu and Sigmoid on the GPU (minutes); writes the measured Sigmoid error.
gpu-exhaustive:
    cargo test -p oxfuse-wgpu --release --locked --test sweep sweep_exhaustive -- --ignored --nocapture

# Bounded proofs of the GPU index arithmetic and of the permutation composition in the layout pass. Needs `cargo +stable install kani-verifier --version 0.68.0 --locked` and `cargo kani setup`.
kani:
    cargo kani -p oxfuse-core --lib
    cargo kani -p oxfuse-wgpu --lib

# GPU benchmarks against the fast CPU backend. Slow, needs an adapter; writes target/criterion for bench-report.
bench-gpu:
    cargo bench -p oxfuse-wgpu --locked

# Fetch every link in docs/comparison.md (needs the network; run before a release).
links:
    python3 -I scripts/check_links.py

# The release version lives in one place (see CONTRIBUTING.md, "Releasing").
release-status:
    python3 -I scripts/release.py status

release-check *flags:
    python3 -I scripts/release.py check {{flags}}

release-bump version:
    python3 -I scripts/release.py bump {{version}}

release-post:
    python3 -I scripts/release.py post

# Snippet scan before a release: fingerprints of our source against open-source code (SCANOSS,
# public API, no source leaves the machine). Needs `uv`. A new match fails until it is read and
# added to ASSESSED in scripts/licence_scan_check.py.
licence-snippets:
    rm -rf target/snippets-in && mkdir -p target/snippets-in
    git ls-files -- '*.rs' '*.py' '*.wgsl' '*.yml' '*.toml' '*.hbs' justfile | tar -cf - -T - | tar -xf - -C target/snippets-in
    uvx --from scanoss==1.54.3 scanoss-py scan target/snippets-in -o target/snippets.json
    python3 -I scripts/licence_scan_check.py snippets target/snippets.json

# Read every check of a pull request, including the ones the gate does not require.
pre-merge pr *args:
    python3 -I scripts/pre_merge.py {{pr}} {{args}}
