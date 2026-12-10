//! The two ONNX-ML operators scikit-learn pipelines use, and dimensions given by axis.

mod common;

use common::*;
use oxfuse_onnx::{ImportOptions, OnnxError, import};

trait Rename {
    fn into_named(self, out: &str) -> Self;
}

impl Rename for oxfuse_onnx::proto::NodeProto {
    fn into_named(mut self, out: &str) -> Self {
        self.output = vec![out.into()];
        self
    }
}

fn scaler(offset: &[f32], scale: &[f32]) -> oxfuse_onnx::proto::NodeProto {
    ml(with_floats(
        with_floats(node("Scaler", &["x"], &["s"]), "offset", offset),
        "scale",
        scale,
    ))
}

fn regressor(
    coefficients: &[f32],
    intercepts: Option<&[f32]>,
    targets: i64,
) -> oxfuse_onnx::proto::NodeProto {
    let mut n = with_floats(
        with_int(node("LinearRegressor", &["s"], &["y"]), "targets", targets),
        "coefficients",
        coefficients,
    );
    if let Some(b) = intercepts {
        n = with_floats(n, "intercepts", b);
    }
    ml(n)
}

fn pipeline(nodes: Vec<oxfuse_onnx::proto::NodeProto>) -> oxfuse_onnx::proto::ModelProto {
    model(13, graph(vec![input("x", &[2, 2])], vec![], nodes, &["y"]))
}

fn reason(e: OnnxError) -> String {
    match e {
        OnnxError::Shape { reason, .. } => reason,
        other => panic!("expected a shape error, got {other:?}"),
    }
}

#[test]
fn scaler_is_a_sub_then_a_mul_and_matches_the_definition() {
    let m = model(
        13,
        graph(
            vec![input("x", &[2, 2])],
            vec![],
            vec![scaler(&[0.5, 1.0], &[2.0, 0.25]).into_named("y")],
            &["y"],
        ),
    );
    let g = load_ok(&m);
    assert_eq!(ops(&g), ["Sub", "Mul"]);
    let y = run(&g, &[(&[2, 2], &[1.5, 3.0, -0.5, 5.0])]);
    assert_eq!(y, [[2.0, 0.5, -2.0, 1.0]]);
}

#[test]
fn scaler_with_one_value_applies_it_to_every_column() {
    let m = model(
        13,
        graph(
            vec![input("x", &[1, 3])],
            vec![],
            vec![scaler(&[1.0], &[-2.0]).into_named("y")],
            &["y"],
        ),
    );
    let y = run(&load_ok(&m), &[(&[1, 3], &[1.0, 2.0, 4.0])]);
    assert_eq!(y, [[0.0, -2.0, -6.0]]);
}

#[test]
fn scaler_attribute_lengths_and_rank_are_checked() {
    let two_of_three = model(
        13,
        graph(
            vec![input("x", &[1, 3])],
            vec![],
            vec![scaler(&[1.0, 2.0], &[1.0]).into_named("y")],
            &["y"],
        ),
    );
    assert!(reason(load(&two_of_three).unwrap_err()).contains("offset"));
    let rank3 = model(
        13,
        graph(
            vec![input("x", &[1, 2, 2])],
            vec![],
            vec![scaler(&[1.0], &[1.0]).into_named("y")],
            &["y"],
        ),
    );
    assert!(reason(load(&rank3).unwrap_err()).contains("rank 1 or 2"));
    let missing = model(
        13,
        graph(
            vec![input("x", &[1, 2])],
            vec![],
            vec![ml(with_floats(
                node("Scaler", &["x"], &["y"]),
                "scale",
                &[1.0],
            ))],
            &["y"],
        ),
    );
    assert!(reason(load(&missing).unwrap_err()).contains("offset"));
}

#[test]
fn regressor_lays_the_coefficients_out_one_row_per_target() {
    // Two targets over two features: target 0 uses [1, 2], target 1 uses [3, 4].
    let m = pipeline(vec![
        scaler(&[0.0], &[1.0]),
        regressor(&[1.0, 2.0, 3.0, 4.0], Some(&[10.0, 20.0]), 2),
    ]);
    let g = load_ok(&m);
    assert_eq!(ops(&g), ["Sub", "Mul", "MatMul", "Add"]);
    let y = run(&g, &[(&[2, 2], &[1.0, 1.0, 2.0, 0.0])]);
    assert_eq!(y, [[13.0, 27.0, 12.0, 26.0]]);
}

#[test]
fn regressor_without_intercepts_is_a_single_matmul() {
    let m = pipeline(vec![
        scaler(&[0.0], &[1.0]),
        regressor(&[1.0, -1.0], None, 1),
    ]);
    let g = load_ok(&m);
    assert_eq!(ops(&g), ["Sub", "Mul", "MatMul"]);
    assert_eq!(shape_of_output(&g, 0), [2, 1]);
    assert_eq!(run(&g, &[(&[2, 2], &[5.0, 3.0, 1.0, 4.0])]), [[2.0, -3.0]]);
}

#[test]
fn regressor_refuses_what_it_would_have_to_guess() {
    let sc = || scaler(&[0.0], &[1.0]);
    // coefficients do not match features x targets
    let e = load(&pipeline(vec![sc(), regressor(&[1.0, 2.0, 3.0], None, 1)])).unwrap_err();
    assert!(reason(e).contains("3 coefficients"));
    // zero and negative targets
    for t in [0, -1] {
        assert!(load(&pipeline(vec![sc(), regressor(&[1.0, 2.0], None, t)])).is_err());
    }
    // intercepts of the wrong length
    let e = load(&pipeline(vec![
        sc(),
        regressor(&[1.0, 2.0], Some(&[1.0, 2.0]), 1),
    ]))
    .unwrap_err();
    assert!(reason(e).contains("1 intercepts"));
    // a post transform changes the values
    let soft = ml(with_string(
        regressor(&[1.0, 2.0], None, 1),
        "post_transform",
        "SOFTMAX",
    ));
    let e = load(&pipeline(vec![sc(), soft])).unwrap_err();
    assert!(reason(e).contains("SOFTMAX"));
    let none = ml(with_string(
        regressor(&[1.0, 2.0], None, 1),
        "post_transform",
        "NONE",
    ));
    assert!(load(&pipeline(vec![sc(), none])).is_ok());
    // no coefficients
    let bare = ml(node("LinearRegressor", &["s"], &["y"]));
    assert!(load(&pipeline(vec![sc(), bare])).is_err());
}

#[test]
fn an_attribute_the_regressor_does_not_read_is_an_error() {
    let n = ml(with_int(
        regressor(&[1.0, 2.0], None, 1),
        "somethingelse",
        1,
    ));
    let e = load(&pipeline(vec![scaler(&[0.0], &[1.0]), n])).unwrap_err();
    assert!(matches!(e, OnnxError::UnsupportedAttr { .. }), "{e:?}");
}

#[test]
fn other_ml_operators_are_named_with_their_domain_and_other_domains_are_refused() {
    let tree = ml(node("TreeEnsembleRegressor", &["x"], &["y"]));
    match load(&pipeline(vec![tree])).unwrap_err() {
        OnnxError::UnsupportedOp { op, .. } => assert_eq!(op, "ai.onnx.ml::TreeEnsembleRegressor"),
        other => panic!("{other:?}"),
    }
    // the same name in the default domain is not the ML operator
    let plain = node("LinearRegressor", &["x"], &["y"]);
    assert!(matches!(
        load(&pipeline(vec![plain])).unwrap_err(),
        OnnxError::UnsupportedOp { op, .. } if op == "LinearRegressor"
    ));
    let mut other = node("Relu", &["x"], &["y"]);
    other.domain = "com.example".into();
    assert!(matches!(
        load(&pipeline(vec![other])).unwrap_err(),
        OnnxError::Domain { .. }
    ));
}

fn unnamed_input() -> oxfuse_onnx::proto::ModelProto {
    model(
        13,
        graph(
            vec![value_info("x", &[D::Unknown, D::V(2)])],
            vec![],
            vec![node("Relu", &["x"], &["y"])],
            &["y"],
        ),
    )
}

fn with(pairs: &[(&str, usize)]) -> ImportOptions {
    let mut o = ImportOptions::default();
    for (k, v) in pairs {
        o.dims.insert((*k).into(), *v);
    }
    o
}

#[test]
fn an_unnamed_dimension_is_set_by_input_and_axis() {
    let g = import(&bytes(&unnamed_input()), &with(&[("x:0", 5)])).unwrap();
    assert_eq!(shape_of_output(&g, 0), [5, 2]);
    // a dimension that has a name is set by it, or by the axis, which wins
    let named = model(
        13,
        graph(
            vec![value_info("x", &[D::P("N"), D::V(2)])],
            vec![],
            vec![node("Relu", &["x"], &["y"])],
            &["y"],
        ),
    );
    let by_name = import(&bytes(&named), &with(&[("N", 3)])).unwrap();
    assert_eq!(shape_of_output(&by_name, 0), [3, 2]);
    let both = import(&bytes(&named), &with(&[("N", 3), ("x:0", 4)])).unwrap();
    assert_eq!(shape_of_output(&both, 0), [4, 2]);
}

#[test]
fn an_unnamed_dimension_without_a_value_says_which_flag_to_pass() {
    let e = import(&bytes(&unnamed_input()), &ImportOptions::default()).unwrap_err();
    match e {
        OnnxError::Structure { reason } => assert!(reason.contains("--dim x:0=N"), "{reason}"),
        other => panic!("{other:?}"),
    }
    // another axis or another input does not count, and zero is not a size
    for key in ["x:1", "y:0"] {
        assert!(import(&bytes(&unnamed_input()), &with(&[(key, 5)])).is_err());
    }
    assert!(import(&bytes(&unnamed_input()), &with(&[("x:0", 0)])).is_err());
}
