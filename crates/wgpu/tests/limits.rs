//! The backend under the smallest guaranteed device limits, with tensors too
//! large for the device, past the dispatch fold, and under repetition and threads.

mod common;

use common::{available, bits, data, gpu, reference, run_op, tensor};
use oxfuse_core::{Error, GraphBuilder, Limits, Op};
use oxfuse_runtime::{Backend, Executable, Tensor};
use oxfuse_wgpu::{
    Context, DeviceCaps, KernelConfig, LimitsProfile, WgpuBackend, gpu_matmul_bound,
};
use std::sync::Arc;

fn downlevel() -> Option<WgpuBackend> {
    Context::new(LimitsProfile::Downlevel)
        .ok()
        .map(|ctx| WgpuBackend::for_context(Arc::new(ctx)))
}

#[test]
fn softmax_is_refused_by_the_gpu_backend_with_a_message_naming_it() {
    if !available() {
        return;
    }
    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![2, 3]).unwrap();
    let y = b.node("y", Op::Softmax { axis: 1 }, &[x]).unwrap();
    let graph = b.finish(&[y]).unwrap();
    match common::gpu().compile(&graph) {
        Err(Error::Backend(message)) => assert!(message.contains("Softmax"), "{message}"),
        other => panic!("expected a backend error, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn downlevel_limits_run_every_op() {
    if !available() {
        return;
    }
    let backend = downlevel().expect("an adapter exists, so a downlevel device does too");
    assert_eq!(
        backend
            .context()
            .limits()
            .max_compute_invocations_per_workgroup,
        256
    );
    let a = tensor(&[33, 17], 1, true);
    let b = tensor(&[17, 33], 2, true);
    let s = tensor(&[], 3, true);
    let cases: Vec<(Op, Vec<Tensor>)> = vec![
        (Op::Relu, vec![tensor(&[100], 4, false)]),
        (Op::Add, vec![a.clone(), a.clone()]),
        (Op::Mul, vec![a.clone(), s.clone()]),
        (Op::Sub, vec![a.clone(), s.clone()]),
        (Op::Neg, vec![tensor(&[100], 6, false)]),
        (Op::Transpose { perm: vec![1, 0] }, vec![a.clone()]),
        (
            Op::Transpose {
                perm: vec![2, 0, 1],
            },
            vec![tensor(&[3, 4, 5], 5, false)],
        ),
        (
            Op::Reshape {
                shape: vec![17, 33],
            },
            vec![a.clone()],
        ),
    ];
    for (op, inputs) in cases {
        assert_eq!(
            bits(&run_op(&backend, op.clone(), &inputs)),
            bits(&reference(op.clone(), &inputs)),
            "{op:?}"
        );
    }
    let got = run_op(&backend, Op::MatMul, &[a.clone(), b.clone()]);
    for i in 0..33 {
        let row: Vec<f32> = (0..17).map(|x| a.data()[i * 17 + x]).collect();
        for j in 0..33 {
            let col: Vec<f32> = (0..17).map(|x| b.data()[x * 33 + j]).collect();
            let exact: f64 = row
                .iter()
                .zip(&col)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            assert!((f64::from(got[i * 33 + j]) - exact).abs() <= gpu_matmul_bound(&row, &col));
        }
    }
    // Sigmoid has its own pipeline and is bounded, not exact.
    let x = tensor(&[200], 6, true);
    let got = run_op(&backend, Op::Sigmoid, std::slice::from_ref(&x));
    let want = reference(Op::Sigmoid, std::slice::from_ref(&x));
    for i in 0..200 {
        assert!(
            oxfuse_wgpu::sigmoid_matches(got[i], want[i], common::sigmoid_bound()),
            "sigmoid({:e}) = {:e}, reference {:e}",
            x.data()[i],
            got[i],
            want[i]
        );
    }
}

#[test]
fn oversize_tensor_is_a_compile_error() {
    if !available() {
        return;
    }
    let backend = downlevel().unwrap();
    let cap = (DeviceCaps::DOWNLEVEL.max_binding_bytes / 4) as usize;
    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![cap + 1]).unwrap();
    let y = b.node("y", Op::Relu, &[x]).unwrap();
    let graph = b.finish(&[y]).unwrap();
    let message = match backend.compile(&graph) {
        Err(Error::Backend(m)) => m,
        Err(other) => panic!("wrong error: {other}"),
        Ok(_) => panic!("a tensor over the device limit must not compile"),
    };
    assert!(message.contains(&cap.to_string()), "{message}");
    assert!(message.contains("storage buffer"), "{message}");
}

#[test]
fn a_transpose_of_rank_above_eight_is_a_compile_error_not_a_panic() {
    if !available() {
        return;
    }
    let limits = Limits::default().with_max_rank(9);
    let mut b = GraphBuilder::new(limits);
    let x = b.input("x", vec![1; 9]).unwrap();
    let perm: Vec<usize> = (0..9).rev().collect();
    let y = b.node("y", Op::Transpose { perm }, &[x]).unwrap();
    let graph = b.finish(&[y]).unwrap();
    match common::gpu().compile(&graph) {
        Err(Error::Backend(m)) => assert!(m.contains("rank 9") && m.contains("8"), "{m}"),
        Err(other) => panic!("wrong error: {other}"),
        Ok(_) => panic!("a rank-9 transpose must not compile"),
    }
}

#[test]
fn a_tensor_exactly_at_the_cap_compiles() {
    if !available() {
        return;
    }
    let backend = downlevel().unwrap();
    let cap = (DeviceCaps::DOWNLEVEL.max_binding_bytes / 4) as usize;
    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![cap]).unwrap();
    let y = b.node("y", Op::Relu, &[x]).unwrap();
    let graph = b.finish(&[y]).unwrap();
    assert!(backend.compile(&graph).is_ok());
}

#[test]
fn huge_elementwise_crosses_the_dispatch_fold() {
    if !available() {
        return;
    }
    // One element more than a single row of 65535 workgroups of 256 threads covers.
    let n = 65535 * 256 + 1;
    let values: Vec<f32> = (0..n)
        .map(|i| if i % 3 == 0 { -(i as f32) } else { i as f32 })
        .collect();
    let t = Tensor::new(vec![n], values.clone()).unwrap();
    for backend in [common::gpu(), &downlevel().unwrap()] {
        let out = run_op(backend, Op::Relu, std::slice::from_ref(&t));
        assert_eq!(out.len(), n);
        for i in (0..n)
            .step_by(97)
            .chain([0, 1, n - 2, n - 1, 65535 * 256 - 1, 65535 * 256])
        {
            let want = if values[i] > 0.0 { values[i] } else { 0.0 };
            assert_eq!(out[i].to_bits(), want.to_bits(), "element {i}");
        }
    }
}

fn matmul_relu_graph() -> oxfuse_core::Graph {
    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![40, 24]).unwrap();
    let w = b
        .constant("w", vec![24, 40], data(24 * 40, 9, true))
        .unwrap();
    let p = b.node("p", Op::MatMul, &[x, w]).unwrap();
    let r = b.node("r", Op::Relu, &[p]).unwrap();
    let s = b.node("s", Op::Sigmoid, &[r]).unwrap();
    b.finish(&[s]).unwrap()
}

#[test]
fn repeat_runs_agree() {
    if !available() {
        return;
    }
    let exe = common::gpu().compile(&matmul_relu_graph()).unwrap();
    let input = tensor(&[40, 24], 11, true);
    let first = bits(exe.run(std::slice::from_ref(&input)).unwrap()[0].data());
    for run in 1..50 {
        let again = bits(exe.run(std::slice::from_ref(&input)).unwrap()[0].data());
        assert_eq!(again, first, "run {run} differs");
    }
}

#[test]
fn concurrent_runs_agree() {
    if !available() {
        return;
    }
    let exe = Arc::new(common::gpu().compile_device(&matmul_relu_graph()).unwrap());
    let input = tensor(&[40, 24], 12, true);
    let expected = bits(exe.run(std::slice::from_ref(&input)).unwrap()[0].data());
    let handles: Vec<_> = (0..4)
        .map(|t| {
            let (exe, input, expected) = (Arc::clone(&exe), input.clone(), expected.clone());
            std::thread::spawn(move || {
                for run in 0..20 {
                    let out = exe.run(std::slice::from_ref(&input)).unwrap();
                    assert_eq!(bits(out[0].data()), expected, "thread {t} run {run}");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

/// A device whose dispatch limit is lowered, so small shapes fold into a grid with
/// spare workgroups. The spare groups reach every barrier and must touch nothing.
fn capped(cap: u32) -> WgpuBackend {
    let ctx = Context::new(LimitsProfile::Capped(cap)).expect("an adapter exists");
    assert_eq!(ctx.limits().max_compute_workgroups_per_dimension, cap);
    assert_eq!(
        ctx.device().limits().max_compute_workgroups_per_dimension,
        cap
    );
    let cfg = KernelConfig {
        elementwise_wg: 4,
        tile: 2,
        reg_block: 2,
        transpose_tile: 2,
    };
    WgpuBackend::with(Arc::new(ctx), cfg)
}

#[test]
fn matmul_on_a_folded_grid_with_a_spare_workgroup_matches_the_reference() {
    if !available() {
        return;
    }
    // 5 x 13 outputs with 4 x 4 blocks: 2 x 4 = 8 tiles in a 3 x 3 grid, one spare.
    let (m, k, n) = (5, 6, 13);
    let a = tensor(&[m, k], 21, true);
    let b = tensor(&[k, n], 22, true);
    let got = run_op(&capped(3), Op::MatMul, &[a.clone(), b.clone()]);
    for i in 0..m {
        let row: Vec<f32> = (0..k).map(|x| a.data()[i * k + x]).collect();
        for j in 0..n {
            let col: Vec<f32> = (0..k).map(|x| b.data()[x * n + j]).collect();
            let exact: f64 = row
                .iter()
                .zip(&col)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            assert!(
                (f64::from(got[i * n + j]) - exact).abs() <= gpu_matmul_bound(&row, &col),
                "[{i},{j}]"
            );
        }
    }
}

#[test]
fn transpose_on_a_folded_grid_with_spare_workgroups_matches_the_reference() {
    if !available() {
        return;
    }
    // 5 x 13 with 2 x 2 tiles: 3 x 7 = 21 tiles in a 5 x 5 grid, four spare.
    let t = tensor(&[5, 13], 23, false);
    let op = Op::Transpose { perm: vec![1, 0] };
    assert_eq!(
        bits(&run_op(&capped(5), op.clone(), std::slice::from_ref(&t))),
        bits(&reference(op, std::slice::from_ref(&t)))
    );
}

#[test]
fn elementwise_ops_on_a_folded_grid_match_the_reference() {
    if !available() {
        return;
    }
    // 37 elements in groups of 4: 10 groups in a 4 x 3 grid, two spare.
    let backend = capped(4);
    let a = tensor(&[37], 24, true);
    let b = tensor(&[37], 25, true);
    let relu = tensor(&[37], 26, false);
    assert_eq!(
        bits(&run_op(&backend, Op::Relu, std::slice::from_ref(&relu))),
        bits(&reference(Op::Relu, std::slice::from_ref(&relu)))
    );
    assert_eq!(
        bits(&run_op(&backend, Op::Add, &[a.clone(), b.clone()])),
        bits(&reference(Op::Add, &[a.clone(), b.clone()]))
    );
    let perm = Op::Transpose { perm: vec![1, 0] };
    let m = tensor(&[29, 1], 27, false);
    assert_eq!(
        bits(&run_op(&backend, perm.clone(), std::slice::from_ref(&m))),
        bits(&reference(perm, std::slice::from_ref(&m)))
    );
}

// Releasing buffers costs time that grows with their number squared, and inputs,
// constants, nodes and outputs all hold one.
#[test]
fn a_graph_over_the_gpu_size_cap_is_refused() {
    if !available() {
        return;
    }
    let refused = Some(Error::LimitExceeded {
        what: "GPU backend values and outputs",
        found: 10_001,
        limit: 10_000,
    });
    let chain = |n: usize| {
        let mut b = GraphBuilder::new(Limits::default());
        let mut v = b.input("x", vec![1]).unwrap();
        for i in 0..n {
            v = b.node(&format!("n{i}"), Op::Relu, &[v]).unwrap();
        }
        b.finish(&[v]).unwrap()
    };
    assert!(gpu().compile(&chain(9_998)).is_ok());
    assert_eq!(gpu().compile(&chain(9_999)).err(), refused);

    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![1]).unwrap();
    for i in 0..9_999 {
        b.constant(&format!("c{i}"), vec![1], vec![0.0]).unwrap();
    }
    let constants = b.finish(&[x]).unwrap();
    assert_eq!(gpu().compile(&constants).err(), refused);

    let mut b = GraphBuilder::new(Limits::default());
    let x = b.input("x", vec![1]).unwrap();
    let names = (0..10_000).map(|i| (format!("o{i}"), x)).collect();
    let outputs = b.finish_named(names).unwrap();
    assert_eq!(gpu().compile(&outputs).err(), refused);
}
