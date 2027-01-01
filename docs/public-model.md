# One public model, checked end to end

This page records one run of a model that someone else trained and published: the Hugging Face repository `Ritual-Net/iris-classification`, a 4-50-50-3 iris classifier (three `Gemm`, two `Relu`, `Softmax`; 2953 parameters; opset 17, exported by PyTorch 2.1.2).

The model is not part of this repository. `scripts/public_model.py fetch` downloads `iris.onnx` and its card at commit `273d867c65e8e5fa5c64c23dcf19738282452beb` and refuses a file whose sha256 is not `2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e`. The card declares the BSD-3-Clause licence; this repository ships nothing derived from the model.

## What is measured

For each of the 150 iris rows (`scripts/iris.json`, the four measurements per flower):

1. onnxruntime runs the model with every graph optimization off and every node output traced (`scripts/ort_trace.py`).
2. `oxfuse conform --trace` judges the outputs and every traced step against the enclosure of the graph at that row: inside, outside or unresolved ([conform.md](conform.md)).
3. `oxfuse analyze` gives the certified error bound of each class probability. The bounds certify a row's argmax when the top class beats the runner-up by more than both bounds together.
4. `oxfuse analyze` with a box of +-0.05 cm around the row (the resolution of the recorded values) gives a guaranteed range for each probability. The class holds for the whole box when its lower end is above the upper end of both others.

```sh
cargo build --release -p oxfuse --features onnx
python3 -I scripts/public_model.py fetch --out model
python3 -I scripts/public_model.py run model/iris.onnx --oxfuse target/release/oxfuse
```

The `public-model` workflow runs the same commands on a hosted runner (dispatch only).

## Result (onnxruntime 1.31.0 and 1.32.0)

The same counts come out on an arm64 laptop with 1.31.0 and on a hosted x86_64 runner with 1.31.0 and 1.32.0 (the `public-model` workflow).

| Check | Result |
|---|---|
| Final probabilities inside the enclosure | 450 of 450 |
| Every traced step (`Gemm`, `Relu`, `Gemm`, `Relu`, `Gemm`) inside | 30450 of 30450 |
| Argmax equal between oxfuse and onnxruntime | 150 of 150 |
| Argmax certified by the analyze bounds | 150 of 150 |
| Class certified for every input in the +-0.05 cm box | 149 of 150 |

## Limits

- The enclosure is the range of this project's reference arithmetic, which has its own `exp` and a fixed order of summation. Inside means onnxruntime lies in that range, not that onnxruntime computes the same bits. onnxruntime's `Softmax` is up to 18 ulp from the float64 result on random rows; the enclosure around these probabilities is wider than that, so it passes here. A different row or model can come out outside without a defect in either side.
- One model, 150 rows and the machines and onnxruntime versions above. The numbers say nothing about other models.
- `Softmax` runs on the reference and CPU backends only; the GPU backend refuses it by name.
- The box result needs the measurement to be within the box. It does not cover other kinds of input error.

## A control that needs no download

`scripts/public_model.py twin` trains a network of the same shape with numpy (seeded) and runs the same procedure. `scripts/conform_vs_ort.py` gates it in CI. Every traced value and the probabilities must be inside. With the second layer's weights rounded to float16, all 150 rows must come out outside, first at that layer.
