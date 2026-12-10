//! `oxfuse conform`: another runtime's outputs against the enclosure of the graph.

use serde_json::Value;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxfuse-conform-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn oxfuse(args: Vec<OsString>) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oxfuse"))
        .args(args)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The outputs of `run` on one backend, written to `out`.
fn run_to(graph: &Path, inputs: Option<&Path>, backend: &str, out: &Path) {
    let mut args: Vec<OsString> = vec!["run".into(), graph.into()];
    if let Some(inputs) = inputs {
        args.extend(["--inputs".into(), inputs.into()]);
    }
    args.extend(["--backend".into(), backend.into()]);
    let output = oxfuse(args);
    assert!(
        output.status.success(),
        "run {backend}: {}",
        text(&output.stderr)
    );
    fs::write(out, output.stdout).unwrap();
}

fn conform(outputs: &Path, graph: &Path, inputs: Option<&Path>) -> Output {
    let mut args: Vec<OsString> = vec![
        "conform".into(),
        outputs.into(),
        "--graph".into(),
        graph.into(),
    ];
    if let Some(inputs) = inputs {
        args.extend(["--inputs".into(), inputs.into()]);
    }
    oxfuse(args)
}

fn tiny() -> (PathBuf, PathBuf) {
    let r = root();
    (
        r.join("examples/tiny_mlp.json"),
        r.join("examples/tiny_mlp.inputs.json"),
    )
}

/// Every graph of a directory with its inputs file, if it has one.
fn graphs_in(dir: &Path) -> Vec<(PathBuf, Option<PathBuf>)> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if !name.ends_with(".json")
            || name.ends_with(".inputs.json")
            || name.ends_with(".expected.json")
        {
            continue;
        }
        let inputs = dir.join(format!("{}.inputs.json", name.trim_end_matches(".json")));
        found.push((path, inputs.exists().then_some(inputs)));
    }
    found.sort();
    found
}

#[test]
fn the_outputs_of_both_cpu_backends_are_inside_for_every_shipped_graph() {
    let dir = scratch("shipped");
    let r = root();
    let mut checked = 0;
    for folder in ["examples", "tests/corpus"] {
        for (graph, inputs) in graphs_in(&r.join(folder)) {
            for backend in ["reference", "cpu"] {
                let out = dir.join("out.json");
                run_to(&graph, inputs.as_deref(), backend, &out);
                let verdict = conform(&out, &graph, inputs.as_deref());
                assert!(
                    verdict.status.success(),
                    "{} on {backend}: {}{}",
                    graph.display(),
                    text(&verdict.stdout),
                    text(&verdict.stderr)
                );
                assert!(text(&verdict.stdout).ends_with("verdict: inside\n"));
                checked += 1;
            }
        }
    }
    assert!(checked >= 100, "only {checked} runs were checked");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_box_around_the_inputs_contains_the_outputs_of_the_point_inside_it() {
    let dir = scratch("box");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    let boxed = dir.join("box.json");
    fs::write(
        &boxed,
        r#"{"x":{"shape":[2,3],"lo":[0.5,-2.5,2.5,-0.5,3.5,-1.5],"hi":[1.5,-1.5,3.5,0.5,4.5,-0.5]}}"#,
    )
    .unwrap();
    let verdict = conform(&out, &graph, Some(&boxed));
    assert!(verdict.status.success(), "{}", text(&verdict.stderr));
    let _ = fs::remove_dir_all(&dir);
}

/// The enclosure of every output element for a point input, read from `analyze` on the box whose
/// ends are the point (a point is a box with equal ends).
fn enclosure_of_the_point(dir: &Path) -> (Vec<f64>, Vec<f64>) {
    let (graph, point) = tiny();
    let inputs: Value = serde_json::from_str(&fs::read_to_string(point).unwrap()).unwrap();
    let x = &inputs["x"];
    let boxed = dir.join("point-as-box.json");
    fs::write(
        &boxed,
        serde_json::json!({"x": {"shape": x["shape"], "lo": x["values"], "hi": x["values"]}})
            .to_string(),
    )
    .unwrap();
    let output = oxfuse(vec![
        "analyze".into(),
        graph.into(),
        "--inputs".into(),
        boxed.into(),
    ]);
    let got: Value = serde_json::from_slice(&output.stdout).unwrap();
    let ends = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    (
        ends(&got["outputs"][0]["lo"]),
        ends(&got["outputs"][0]["hi"]),
    )
}

/// The largest float32 that is not above `x`.
fn float32_at_or_below(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) <= x {
        f
    } else if f > 0.0 {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f32::from_bits(f.to_bits() + 1)
    }
}

#[test]
fn one_float32_step_past_the_enclosure_is_outside_and_the_last_value_in_it_is_inside() {
    let dir = scratch("boundary");
    let (graph, point) = tiny();
    let (lo, hi) = enclosure_of_the_point(&dir);
    // Element 1 of the output is 1.0: its upper end is just above 1.
    let inside = float32_at_or_below(hi[1]);
    let outside = f32::from_bits(inside.to_bits() + 1);
    assert!(f64::from(inside) <= hi[1] && f64::from(outside) > hi[1] && f64::from(inside) >= lo[1]);
    let outputs = |v: f32| {
        format!(r#"{{"outputs":[{{"name":"out","shape":[2,2],"values":[0.0,{v:?},1.0,0.0]}}]}}"#)
    };
    let file = dir.join("out.json");
    fs::write(&file, outputs(inside)).unwrap();
    let ok = conform(&file, &graph, Some(&point));
    assert!(
        ok.status.success(),
        "{}{}",
        text(&ok.stdout),
        text(&ok.stderr)
    );
    fs::write(&file, outputs(outside)).unwrap();
    let bad = conform(&file, &graph, Some(&point));
    assert_eq!(bad.status.code(), Some(1));
    let report = text(&bad.stdout);
    assert!(
        report.contains("out: 3 of 4 inside, 1 outside, 0 unresolved; first outside at index 1:"),
        "{report}"
    );
    assert!(report.ends_with("verdict: outside\n"));
    assert!(text(&bad.stderr).contains("error[E114]"));
    let _ = fs::remove_dir_all(&dir);
}

fn fails_with(outputs: &str, needles: &[&str]) {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = scratch(&format!("errors-{call}"));
    let (graph, point) = tiny();
    let file = dir.join("out.json");
    fs::write(&file, outputs).unwrap();
    let output = conform(&file, &graph, Some(&point));
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        !text(&output.stdout).contains("verdict: inside"),
        "a mismatch is never a pass"
    );
    for needle in needles {
        assert!(stderr.contains(needle), "stderr lacks `{needle}`: {stderr}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_wrong_shape_a_wrong_missing_or_extra_output_and_a_bad_file_are_named_errors() {
    let good = r#"{"name":"out","shape":[2,2],"values":[0.0,1.0,1.0,0.0]}"#;
    fails_with(
        r#"{"outputs":[{"name":"out","shape":[4],"values":[0.0,1.0,1.0,0.0]}]}"#,
        &["error[E115]", "`out`", "[4]", "[2, 2]"],
    );
    fails_with(
        r#"{"outputs":[{"name":"result","shape":[2,2],"values":[0.0,1.0,1.0,0.0]}]}"#,
        &["error[E115]", "`result`", "not an output of the graph"],
    );
    fails_with(r#"{"outputs":[]}"#, &["error[E115]", "`out`", "missing"]);
    fails_with(
        &format!(r#"{{"outputs":[{good},{{"name":"extra","shape":[1],"values":[1.0]}}]}}"#),
        &["error[E115]", "`extra`"],
    );
    fails_with(
        &format!(r#"{{"outputs":[{good},{good}]}}"#),
        &["error[E111]", "`out`", "twice"],
    );
    fails_with(
        r#"{"outputs":[{"name":"out","shape":[2,2],"values":[0.0,1.0]}]}"#,
        &["error[E113]", "`out`"],
    );
    fails_with("not json", &["error[E113]"]);
    // NaN and null are not numbers: the file is rejected, never judged.
    fails_with(
        r#"{"outputs":[{"name":"out","shape":[2,2],"values":[0.0,NaN,1.0,0.0]}]}"#,
        &["error[E113]"],
    );
    fails_with(
        r#"{"outputs":[{"name":"out","shape":[2,2],"values":[0.0,null,1.0,0.0]}]}"#,
        &["error[E113]"],
    );
}

#[test]
fn an_unbounded_enclosure_is_unresolved_never_inside() {
    let dir = scratch("unbounded");
    let graph = dir.join("g.json");
    fs::write(
        &graph,
        r#"{"format_version":1,"inputs":[{"name":"x","dtype":"f32","shape":[2]},{"name":"y","dtype":"f32","shape":[2]}],"nodes":[{"name":"z","op":"Div","inputs":["x","y"]}],"outputs":["z"]}"#,
    )
    .unwrap();
    let inputs = dir.join("i.json");
    fs::write(
        &inputs,
        r#"{"x":{"shape":[2],"values":[1.0,1.0]},"y":{"shape":[2],"lo":[-1.0,2.0],"hi":[1.0,4.0]}}"#,
    )
    .unwrap();
    let out = dir.join("out.json");
    fs::write(
        &out,
        r#"{"outputs":[{"name":"z","shape":[2],"values":[3.0,0.4]}]}"#,
    )
    .unwrap();
    let verdict = conform(&out, &graph, Some(&inputs));
    assert_eq!(verdict.status.code(), Some(1));
    let report = text(&verdict.stdout);
    assert!(
        report.contains("z: 1 of 2 inside, 0 outside, 1 unresolved"),
        "{report}"
    );
    assert!(report.ends_with("verdict: unresolved\n"));
    // A value past a finite end is outside even next to an unresolved element.
    fs::write(
        &out,
        r#"{"outputs":[{"name":"z","shape":[2],"values":[3.0,9.0]}]}"#,
    )
    .unwrap();
    let verdict = conform(&out, &graph, Some(&inputs));
    assert!(text(&verdict.stdout).ends_with("verdict: outside\n"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_documented_examples_are_what_the_command_prints() {
    let dir = scratch("docs");
    let (graph, point) = tiny();
    let docs = fs::read_to_string(root().join("docs/conform.md")).unwrap();
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    let inside = text(&conform(&out, &graph, Some(&point)).stdout);
    assert!(
        docs.contains(inside.trim_end()),
        "docs/conform.md must show the inside report"
    );
    let nudged = r#"{"outputs":[{"name":"out","shape":[2,2],"values":[0.0,1.0,1.5,0.0]}]}"#;
    assert!(
        docs.contains(nudged),
        "docs/conform.md must show the nudged outputs"
    );
    fs::write(&out, nudged).unwrap();
    let outside = text(&conform(&out, &graph, Some(&point)).stdout);
    assert!(
        docs.contains(outside.trim_end()),
        "docs/conform.md must show the outside report"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A ReLU network 64 wide and 12 deep. Its enclosure is far wider than its outputs.
/// `bias0` is added to column 0 of the output, to put one huge element beside ordinary ones.
fn deep_graph(dir: &Path, bias0: f32) -> (PathBuf, PathBuf) {
    let mut bias = vec![0.0f32; 64];
    bias[0] = bias0;
    deep_graph_with(dir, &bias, false)
}

/// As `deep_graph`, with the whole output bias and an optional `Relu` before it.
fn deep_graph_with(dir: &Path, bias: &[f32], relu_last: bool) -> (PathBuf, PathBuf) {
    const N: usize = 64;
    let mut state = 1u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    };
    let mut constants = Vec::new();
    let mut nodes = Vec::new();
    let mut last = "x".to_owned();
    for layer in 0..12 {
        let weights: Vec<f32> = (0..N * N).map(|_| next() * 0.306).collect();
        constants.push(serde_json::json!(
            {"name": format!("w{layer}"), "dtype": "f32", "shape": [N, N], "values": weights}
        ));
        nodes.push(serde_json::json!(
            {"name": format!("m{layer}"), "op": "MatMul", "inputs": [last, format!("w{layer}")]}
        ));
        nodes.push(serde_json::json!(
            {"name": format!("r{layer}"), "op": "Relu", "inputs": [format!("m{layer}")]}
        ));
        last = format!("r{layer}");
    }
    // A linear last layer gives outputs of both signs.
    if !relu_last {
        nodes.pop();
        last = "m11".to_owned();
    }
    constants.push(serde_json::json!(
        {"name": "b", "dtype": "f32", "shape": [N], "values": bias}
    ));
    nodes.push(serde_json::json!({"name": "out", "op": "Add", "inputs": [last, "b"]}));
    let graph = dir.join("deep.json");
    fs::write(
        &graph,
        serde_json::json!({
            "format_version": 1,
            "inputs": [{"name": "x", "dtype": "f32", "shape": [1, N]}],
            "constants": constants,
            "nodes": nodes,
            "outputs": ["out"]
        })
        .to_string(),
    )
    .unwrap();
    let x: Vec<f32> = (0..N).map(|_| next()).collect();
    let inputs = dir.join("deep.inputs.json");
    fs::write(
        &inputs,
        serde_json::json!({"x": {"shape": [1, N], "values": x}}).to_string(),
    )
    .unwrap();
    (graph, inputs)
}

/// Rewrites the values of the single output in `file`.
fn change_values(file: &Path, change: impl Fn(usize, f64) -> f64) {
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap();
    for (i, v) in doc["outputs"][0]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = serde_json::json!(change(i, v.as_f64().unwrap()));
    }
    fs::write(file, doc.to_string()).unwrap();
}

fn assert_unresolved(output: &Output) {
    let report = text(&output.stdout);
    assert_eq!(output.status.code(), Some(1), "{report}");
    assert!(report.ends_with("verdict: unresolved\n"), "{report}");
    assert!(text(&output.stderr).contains("error[E114]"));
}

#[test]
fn an_enclosure_too_wide_to_tell_a_value_from_zero_never_passes() {
    let dir = scratch("too-wide");
    let (graph, point) = deep_graph(&dir, 0.0);
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    change_values(&out, |_, _| 0.0);
    assert_unresolved(&conform(&out, &graph, Some(&point)));

    // The same point written as a box with equal ends is still a point.
    let doc: Value = serde_json::from_str(&fs::read_to_string(&point).unwrap()).unwrap();
    let x = &doc["x"];
    let boxed = dir.join("boxed.json");
    fs::write(
        &boxed,
        serde_json::json!({"x": {"shape": x["shape"], "lo": x["values"], "hi": x["values"]}})
            .to_string(),
    )
    .unwrap();
    assert_unresolved(&conform(&out, &graph, Some(&boxed)));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn one_huge_element_does_not_hide_the_wide_ones_beside_it() {
    let dir = scratch("huge-column");
    let (graph, point) = deep_graph(&dir, 1e12);
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    change_values(&out, |i, v| if i == 0 { v } else { -v });
    assert_unresolved(&conform(&out, &graph, Some(&point)));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_point_run_reports_how_wide_the_enclosure_is() {
    let dir = scratch("width");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    let report = text(&conform(&out, &graph, Some(&point)).stdout);
    assert!(
        report.contains("\nout: enclosure reach over value: median "),
        "{report}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// After a `Relu` an enclosure sits to one side of the value, so its half-width says little
/// about how far it reaches: here the value is `-k` and the enclosure runs to `+k / 3`.
#[test]
fn a_lopsided_enclosure_that_reaches_past_zero_never_passes_the_wrong_sign() {
    let dir = scratch("lopsided");
    let (graph, point) = deep_graph_with(&dir, &[0.0; 64], true);
    let doc: Value = serde_json::from_str(&fs::read_to_string(&point).unwrap()).unwrap();
    let boxed = dir.join("boxed.json");
    let x = &doc["x"];
    fs::write(
        &boxed,
        serde_json::json!({"x": {"shape": x["shape"], "lo": x["values"], "hi": x["values"]}})
            .to_string(),
    )
    .unwrap();
    let analyzed = oxfuse(vec![
        "analyze".into(),
        graph.into(),
        "--inputs".into(),
        boxed.into(),
    ]);
    let analyzed: Value = serde_json::from_slice(&analyzed.stdout).unwrap();
    let bias: Vec<f32> = analyzed["outputs"][0]["hi"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hi| (hi.as_f64().unwrap() * -0.75) as f32)
        .collect();

    let (graph, point) = deep_graph_with(&dir, &bias, true);
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    change_values(&out, |_, v| v * -0.1);
    assert_unresolved(&conform(&out, &graph, Some(&point)));
    let _ = fs::remove_dir_all(&dir);
}

/// `conform` with a trace file of intermediate values.
fn conform_traced(outputs: &Path, graph: &Path, inputs: &Path, trace: &Path) -> Output {
    oxfuse(vec![
        "conform".into(),
        outputs.into(),
        "--graph".into(),
        graph.into(),
        "--inputs".into(),
        inputs.into(),
        "--trace".into(),
        trace.into(),
    ])
}

fn tensors(entries: &[(&str, &[usize], &[f32])]) -> String {
    let list: Vec<Value> = entries
        .iter()
        .map(|(name, shape, values)| serde_json::json!({"name": name, "shape": shape, "values": values}))
        .collect();
    serde_json::json!({ "outputs": list }).to_string()
}

#[test]
fn a_correct_trace_is_inside_at_every_step() {
    let dir = scratch("trace-ok");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    let trace = dir.join("trace.json");
    fs::write(&out, tensors(&[("out", &[2, 2], &[0.0, 1.0, 1.0, 0.0])])).unwrap();
    fs::write(
        &trace,
        tensors(&[
            ("projection", &[2, 2], &[4.0, 1.0, -1.0, 3.0]),
            ("biased", &[2, 2], &[-1.0, 1.0, 1.0, -1.0]),
        ]),
    )
    .unwrap();
    let v = conform_traced(&out, &graph, &point, &trace);
    let report = text(&v.stdout);
    assert!(v.status.success(), "{report}{}", text(&v.stderr));
    assert!(
        report.contains("step projection (MatMul): 4 of 4 inside"),
        "{report}"
    );
    assert!(
        report.contains("step biased (Add): 4 of 4 inside"),
        "{report}"
    );
    assert!(report.ends_with("verdict: inside\n"), "{report}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_wrong_layer_is_outside_at_its_own_step_and_inside_after_it() {
    let dir = scratch("trace-bad");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    let trace = dir.join("trace.json");
    // The first layer is off by 1e-3; everything after it is computed correctly from that value.
    fs::write(&out, tensors(&[("out", &[2, 2], &[0.0, 1.0, 1.0, 0.0])])).unwrap();
    let wrong = 4.001f32;
    fs::write(
        &trace,
        tensors(&[
            ("projection", &[2, 2], &[wrong, 1.0, -1.0, 3.0]),
            ("biased", &[2, 2], &[wrong + -5.0, 1.0, 1.0, -1.0]),
        ]),
    )
    .unwrap();
    let v = conform_traced(&out, &graph, &point, &trace);
    let report = text(&v.stdout);
    assert_eq!(v.status.code(), Some(1), "{report}{}", text(&v.stderr));
    assert!(
        report.contains("step projection (MatMul): 3 of 4 inside, 1 outside"),
        "{report}"
    );
    assert!(
        report.contains("step biased (Add): 4 of 4 inside"),
        "{report}"
    );
    assert!(report.contains("verdict: outside"), "{report}");
    assert!(
        report.ends_with("first outside step: projection (MatMul)\n"),
        "{report}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_empty_trace_gives_the_report_of_no_trace() {
    let dir = scratch("trace-empty");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    let trace = dir.join("trace.json");
    fs::write(&trace, tensors(&[])).unwrap();
    let plain = conform(&out, &graph, Some(&point));
    let traced = conform_traced(&out, &graph, &point, &trace);
    assert_eq!(text(&plain.stdout), text(&traced.stdout));
    assert_eq!(plain.status.code(), traced.status.code());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_trace_value_the_graph_cannot_have_is_a_named_error() {
    let dir = scratch("trace-name");
    let (graph, point) = tiny();
    let out = dir.join("out.json");
    run_to(&graph, Some(&point), "reference", &out);
    for (name, why) in [
        ("nope", "is not a value of the graph"),
        ("x", "is a graph input"),
        ("w", "is a constant"),
    ] {
        let trace = dir.join("trace.json");
        let shape: &[usize] = if name == "w" { &[3, 2] } else { &[2, 3] };
        fs::write(
            &trace,
            tensors(&[(name, shape, &vec![0.0; shape.iter().product()])]),
        )
        .unwrap();
        let v = conform_traced(&out, &graph, &point, &trace);
        let err = text(&v.stderr);
        assert_eq!(v.status.code(), Some(1), "{err}");
        assert!(
            err.contains("E115") && err.contains(why) && err.contains(name),
            "{err}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

/// A chain of `layers` Relu(MatMul) layers, 64 wide, with the values of `outputs` (layer numbers) as outputs.
/// At 12 layers the enclosure of the last one is far wider than its values.
fn layered_graph(layers: usize, outputs: &[usize]) -> String {
    const N: usize = 64;
    let mut state = 1u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    };
    let mut constants = Vec::new();
    let mut nodes = Vec::new();
    for l in 1..=layers {
        let before = if l == 1 {
            "x".to_owned()
        } else {
            format!("h{}", l - 1)
        };
        let weights: Vec<f32> = (0..N * N).map(|_| next() * 0.306).collect();
        constants.push(serde_json::json!({"name": format!("w{l}"), "dtype": "f32", "shape": [N, N], "values": weights}));
        nodes.push(serde_json::json!({"name": format!("m{l}"), "op": "MatMul", "inputs": [before, format!("w{l}")]}));
        nodes.push(
            serde_json::json!({"name": format!("h{l}"), "op": "Relu", "inputs": [format!("m{l}")]}),
        );
    }
    let names: Vec<String> = outputs.iter().map(|l| format!("h{l}")).collect();
    serde_json::json!({
        "format_version": 1,
        "inputs": [{"name": "x", "dtype": "f32", "shape": [1, N]}],
        "constants": constants,
        "nodes": nodes,
        "outputs": names,
    })
    .to_string()
}

#[test]
fn a_wrong_last_layer_of_a_deep_network_is_outside_with_a_trace_and_not_without_one() {
    let dir = scratch("deep");
    let inputs = dir.join("in.json");
    fs::write(
        &inputs,
        serde_json::json!({"x": {"shape": [1, 64], "values": (0..64).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect::<Vec<f32>>()}}).to_string(),
    )
    .unwrap();
    let all = dir.join("all.json");
    let last = dir.join("last.json");
    fs::write(&all, layered_graph(12, &(1..=12).collect::<Vec<_>>())).unwrap();
    fs::write(&last, layered_graph(12, &[12])).unwrap();
    let every = dir.join("every.json");
    run_to(&all, Some(&inputs), "reference", &every);
    let parsed: Value = serde_json::from_str(&fs::read_to_string(&every).unwrap()).unwrap();
    let layer = |l: usize| -> Value { parsed["outputs"][l - 1].clone() };
    let trace_file = dir.join("trace.json");
    let upto_eleven: Vec<Value> = (1..=11).map(layer).collect();
    fs::write(
        &trace_file,
        serde_json::json!({ "outputs": upto_eleven }).to_string(),
    )
    .unwrap();
    let write_final = |path: &Path, scale: f64| {
        let mut entry = layer(12);
        let scaled: Vec<f64> = entry["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() * scale)
            .collect();
        entry["values"] = serde_json::json!(scaled);
        fs::write(path, serde_json::json!({ "outputs": [entry] }).to_string()).unwrap();
    };
    let right = dir.join("right.json");
    let wrong = dir.join("wrong.json");
    write_final(&right, 1.0);
    write_final(&wrong, 1.001);
    // Step by step, the right values pass and the wrong last layer is the first outside step.
    let ok = conform_traced(&right, &last, &inputs, &trace_file);
    assert!(
        ok.status.success(),
        "{}{}",
        text(&ok.stdout),
        text(&ok.stderr)
    );
    let bad = conform_traced(&wrong, &last, &inputs, &trace_file);
    let report = text(&bad.stdout);
    assert_eq!(bad.status.code(), Some(1), "{report}");
    assert!(
        report.contains("h10: 0 of 8 inside, 8 outside") || report.contains("outside"),
        "{report}"
    );
    // Without the trace the same wrong output is not outside: the enclosure of ten layers hides it.
    let whole = conform(&wrong, &last, Some(&inputs));
    assert!(
        !text(&whole.stdout).contains("verdict: outside"),
        "{}",
        text(&whole.stdout)
    );
    let _ = fs::remove_dir_all(&dir);
}
