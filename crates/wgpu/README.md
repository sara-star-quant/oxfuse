# oxfuse-wgpu

Part of [oxfuse](https://github.com/sara-star-quant/oxfuse), a small tensor graph compiler in Rust. Start with the [repository README](https://github.com/sara-star-quant/oxfuse#readme) if you landed here from a search.

An optional GPU backend for [oxfuse](https://github.com/sara-star-quant/oxfuse) tensor graphs, written as WGSL compute kernels on wgpu. Tensors stay on the device between ops. Kani bounded model checking covers the index arithmetic of the kernels. Every kernel has a CPU model with tests against it. Results are exact where the shading language allows and bounded elsewhere; the contract is in the [semantics](https://github.com/sara-star-quant/oxfuse/blob/main/docs/semantics.md) and the measured devices are in [adapters](https://github.com/sara-star-quant/oxfuse/blob/main/docs/adapters.md). The GPU backend refuses a graph with `Softmax`, or with more than 10,000 values and outputs together (`E010`). The CPU and reference backends run both.

**For AI work:** run the same graph on a GPU and measure how its numbers differ from the exact CPU reference, on any adapter. Not for large models, training or production inference ([use cases](https://github.com/sara-star-quant/oxfuse/blob/main/docs/use-cases.md)).

The quickest try is the command-line tool: `cargo install oxfuse --features wgpu`, then `oxfuse gpu-selftest` (it needs a GPU or a software Vulkan adapter). `oxfuse run --backend wgpu` runs a graph on it. `gpu-selftest` measures any adapter against the reference backend.

A complete example, with the bound check and the device-resident path, is `examples/matmul.rs`:

```sh
cargo run --release -p oxfuse-wgpu --example matmul
```

The GPU backend runs on wgpu. It is measured on Apple silicon (Metal; the M1 Pro and the macOS CI runner's device, other Apple chips are untested), a Tesla T4 (NVIDIA, Vulkan) and on software adapters. AMD and Intel Arc cards should work through Vulkan or DX12 but are untested. If you try your card, run `oxfuse gpu-selftest` and share the report.

Experimental. The API is below 1.0; a minor version can break it. No device or vendor support is claimed.

Licensed under Apache-2.0.
