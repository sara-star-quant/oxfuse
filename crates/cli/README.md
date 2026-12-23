# oxfuse

Command-line tool for [oxfuse](https://github.com/sara-star-quant/oxfuse), a small tensor graph compiler in Rust.

```sh
cargo install oxfuse                  # add --features onnx,wgpu for ONNX import and the GPU backend
oxfuse check graph.json
oxfuse run graph.json --inputs inputs.json [--backend reference|cpu|wgpu] [--manifest run.json] [--max-macs N]
oxfuse run model.onnx --inputs inputs.json [--dim N=1]   # needs --features onnx; --dim sets a named dimension
oxfuse inspect graph.json
oxfuse compare a.json b.json          # bit differences between two outputs files
oxfuse analyze graph.json --inputs inputs.json   # each output with a bound on its distance from the exact result
oxfuse analyze graph.json --inputs boxes.json    # inputs as {"shape", "lo", "hi"}: a range per output for every input in the box
oxfuse conform out.json --graph graph.json --inputs inputs.json   # inside, outside or unresolved per element, no tolerance
oxfuse conform out.json --graph graph.json --inputs inputs.json --trace trace.json   # also judges each traced step
oxfuse gpu-selftest                   # needs --features wgpu
```

**For AI work:** exact, repeatable float32 results, golden outputs and a corpus for checking other runtimes, run records with `compare`, an enclosure of the reference arithmetic over a range of inputs with a verdict on another runtime's outputs (`analyze` and `conform`, no tolerance to choose) plus a GPU numerics probe. Not for large models, training or production inference ([use cases](https://github.com/sara-star-quant/oxfuse/blob/main/docs/use-cases.md)).

Try it with no clone (this is a complete run; the graph is `relu(x @ w)`):

```sh
cargo install oxfuse
cat > graph.json <<'EOF'
{"format_version":1,"inputs":[{"name":"x","dtype":"f32","shape":[2,3]}],"constants":[{"name":"w","dtype":"f32","shape":[3,2],"values":[0.5,-1.0,1.5,2.0,-0.5,1.0]}],"nodes":[{"name":"m","op":"MatMul","inputs":["x","w"]},{"name":"y","op":"Relu","inputs":["m"]}],"outputs":["y"]}
EOF
echo '{"x":{"shape":[2,3],"values":[1.0,-2.0,3.0,4.0,5.0,-6.0]}}' > inputs.json
oxfuse check graph.json
oxfuse run graph.json --inputs inputs.json --backend reference --manifest ref.json > ref.out
oxfuse run graph.json --inputs inputs.json --backend cpu --manifest cpu.json > cpu.out
oxfuse compare ref.out cpu.out --manifest-a ref.json --manifest-b cpu.json   # verdict: identical
oxfuse conform cpu.out --graph graph.json --inputs inputs.json   # verdict: inside
```

`cpu.out` holds `{"outputs":[{"name":"y","shape":[2,2],"values":[0.0,0.0,12.5,0.0]}]}`. `conform` prints `y: 4 of 4 inside, 0 outside, 0 unresolved`, then `y: enclosure reach over value: median 8.6e-8, max 8.6e-8` (how large a relative error could still pass) and `verdict: inside`: every element lies in the enclosure of the graph over the inputs (see [conform](https://github.com/sara-star-quant/oxfuse/blob/main/docs/conform.md)).

Experimental. The API is below 1.0; a minor version can break it. The `wgpu` backend and `oxfuse gpu-selftest` need the `wgpu` feature. See the repository for the graph format, examples and benchmarks.

Licensed under Apache-2.0.
