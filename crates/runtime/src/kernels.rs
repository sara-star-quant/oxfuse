//! Naive reference kernels. Obviously correct beats fast here: these are the
//! oracle the optimized backend is tested against.

use fearless_simd::{Level, Simd, dispatch};
use fearless_simd_macros::simd;
use oxfuse_core::Op;
use oxfuse_core::shape::{broadcast_map, numpy_broadcast};

/// Applies `op`. `inputs` and `shapes` are parallel slices. The graph was
/// verified, so shapes are consistent with the op's shape rule.
pub(crate) fn apply(op: &Op, inputs: &[&[f32]], shapes: &[&[usize]]) -> Vec<f32> {
    match op {
        Op::Relu => relu(inputs[0]),
        Op::Sigmoid => sigmoid(inputs[0]),
        Op::Softmax { axis } => softmax(inputs[0], shapes[0], *axis),
        Op::Add => zip_broadcast(inputs, shapes, |x, y| x + y),
        Op::Mul => zip_broadcast(inputs, shapes, |x, y| x * y),
        Op::Sub => zip_broadcast(inputs, shapes, |x, y| x - y),
        Op::Div => zip_broadcast(inputs, shapes, |x, y| x / y),
        Op::Neg => inputs[0].iter().map(|&x| -x).collect(),
        Op::Min => zip_broadcast(inputs, shapes, minimum),
        Op::Max => zip_broadcast(inputs, shapes, maximum),
        Op::Reshape { .. } => inputs[0].to_vec(),
        Op::Transpose { perm } => transpose(inputs[0], shapes[0], perm),
        Op::MatMul => matmul(
            inputs[0],
            inputs[1],
            shapes[0][0],
            shapes[0][1],
            shapes[1][1],
        ),
    }
}

/// Elementwise binary op with NumPy broadcasting. Equal shapes and a scalar
/// operand take their own loops; any other pair reads each operand through
/// `broadcast_map`.
fn zip_broadcast(inputs: &[&[f32]], shapes: &[&[usize]], f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    let (a, b) = (inputs[0], inputs[1]);
    if shapes[0] == shapes[1] {
        a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
    } else if shapes[0].is_empty() {
        b.iter().map(|&y| f(a[0], y)).collect()
    } else if shapes[1].is_empty() {
        a.iter().map(|&x| f(x, b[0])).collect()
    } else {
        let out = numpy_broadcast(shapes[0], shapes[1]).expect("the graph was verified");
        let (ia, ib) = (
            broadcast_map(&out, shapes[0]),
            broadcast_map(&out, shapes[1]),
        );
        ia.iter().zip(&ib).map(|(&i, &j)| f(a[i], b[j])).collect()
    }
}

/// IEEE 754-2019 `maximum`: NaN when either operand is NaN, and `+0.0` over
/// `-0.0`. The answer does not depend on the order of the operands (apart from
/// which NaN payload comes out, and the contract counts all NaNs as one value).
pub(crate) fn maximum(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        f32::NAN
    } else if x > y || (x == y && x.is_sign_positive()) {
        // Equal numbers, or the two zeros: the one without a sign bit.
        x
    } else {
        y
    }
}

/// IEEE 754-2019 `minimum`: NaN when either operand is NaN, and `-0.0` under
/// `+0.0`.
pub(crate) fn minimum(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        f32::NAN
    } else if x < y || (x == y && x.is_sign_negative()) {
        x
    } else {
        y
    }
}

/// `x > 0 ? x : 0`, with NaN propagating. `-0.0` maps to `+0.0`.
fn relu(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| relu_one(x)).collect()
}

pub(crate) fn relu_one(x: f32) -> f32 {
    if x.is_nan() || x > 0.0 { x } else { 0.0 }
}

/// `1 / (1 + exp(-x))` in `f32`. Large negative `x` makes `exp` overflow to
/// infinity and the result 0 without producing NaN; NaN propagates.
fn sigmoid(input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    dispatch!(Level::new(), simd => sigmoid_loop(simd, input, &mut out));
    out
}

/// The plain scalar loop, inside the wrapper `#[simd]` generates so that
/// `mul_add` is one instruction on x86 (see `matmul_loops`).
#[simd]
fn sigmoid_loop<S: Simd>(_simd: S, input: &[f32], out: &mut [f32]) {
    for (o, &x) in out.iter_mut().zip(input) {
        *o = crate::math::sigmoid(x);
    }
}

/// The positions of every row of `axis`, each in ascending index along the axis. The
/// analysis uses the same layout as the kernel, so the two cannot disagree on
/// which elements belong together.
pub(crate) fn softmax_rows(shape: &[usize], axis: usize) -> Vec<Vec<usize>> {
    let len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    (0..outer)
        .flat_map(|o| (0..inner).map(move |i| (o, i)))
        .map(|(o, i)| (0..len).map(|a| (o * len + a) * inner + i).collect())
        .collect()
}

/// `exp(x - max) / sum` along `axis`, one row at a time, in the order the
/// contract fixes: the maximum (IEEE `maximum`, so a NaN makes the row NaN), the
/// subtraction, the own `exp`, the sum in ascending index from `+0.0`, then the
/// division. A row of the axis sits at `(outer * len + a) * inner + i`, so any
/// axis of any rank works and rows never read each other.
fn softmax(input: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
    let len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let mut out = vec![0.0f32; input.len()];
    for o in 0..outer {
        for i in 0..inner {
            let at = |a: usize| (o * len + a) * inner + i;
            let max = (1..len).fold(input[at(0)], |m, a| maximum(m, input[at(a)]));
            let mut sum = 0.0f32;
            for a in 0..len {
                let e = crate::math::exp(input[at(a)] - max);
                out[at(a)] = e;
                sum += e;
            }
            for a in 0..len {
                out[at(a)] /= sum;
            }
        }
    }
    out
}

/// Row-major `[m, k] x [k, n]`. Each output element sums in ascending `k`
/// order in `f32`, one fused multiply-add (a single rounding) per step.
/// `f32::mul_add` rounds once (IEEE fused multiply-add), in hardware where there
/// is any and through the C library's `fmaf` otherwise, so the bits do not
/// depend on the CPU. The fast backend must return these exact bits; this
/// kernel itself is held to the documented bound against the float64 oracle.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    dispatch!(Level::new(), simd => matmul_loops(simd, a, b, (m, k, n), &mut out));
    out
}

/// The plain triple loop. It runs inside the wrapper `#[simd]` generates, which
/// compiles it with the CPU's FMA feature where there is one, so `mul_add`
/// becomes one instruction and not a call into the math library (17 times
/// slower on x86 without it). The code is still scalar and the bits are the
/// same either way.
#[simd]
fn matmul_loops<S: Simd>(
    _simd: S,
    a: &[f32],
    b: &[f32],
    (m, k, n): (usize, usize, usize),
    out: &mut [f32],
) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc = a[i * k + p].mul_add(b[p * n + j], acc);
            }
            out[i * n + j] = acc;
        }
    }
}

/// Output dimension `i` is input dimension `perm[i]`. Walks the output in
/// row-major order with an odometer index and reads the input through
/// permuted strides.
pub(crate) fn transpose<T: Copy>(input: &[T], in_shape: &[usize], perm: &[usize]) -> Vec<T> {
    let rank = in_shape.len();
    let mut in_strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        in_strides[d] = in_strides[d + 1] * in_shape[d + 1];
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| in_shape[p]).collect();
    let src_strides: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let mut out = Vec::with_capacity(input.len());
    let mut index = vec![0usize; rank];
    for _ in 0..input.len() {
        let offset: usize = index.iter().zip(&src_strides).map(|(i, s)| i * s).sum();
        out.push(input[offset]);
        for d in (0..rank).rev() {
            index[d] += 1;
            if index[d] < out_shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply2(op: Op, a: &[f32], a_shape: &[usize], b: &[f32], b_shape: &[usize]) -> Vec<f32> {
        apply(&op, &[a, b], &[a_shape, b_shape])
    }

    /// Every class of value: both infinities, the extremes, a subnormal, both
    /// zeros, small and ordinary numbers, and NaN.
    fn classes() -> Vec<f32> {
        let tiny = f32::from_bits(1);
        vec![
            f32::NAN,
            f32::NEG_INFINITY,
            f32::MIN,
            -1.5,
            -f32::MIN_POSITIVE,
            -tiny,
            -0.0,
            0.0,
            tiny,
            f32::MIN_POSITIVE,
            1.5,
            f32::MAX,
            f32::INFINITY,
        ]
    }

    /// The float64 softmax of one row, the oracle for the bound tests.
    fn softmax_f64(row: &[f32]) -> Vec<f64> {
        let max = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &x| m.max(f64::from(x)));
        let e: Vec<f64> = row.iter().map(|&x| (f64::from(x) - max).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.iter().map(|v| v / sum).collect()
    }

    fn run_softmax(input: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
        apply(&Op::Softmax { axis }, &[input], &[shape])
    }

    #[test]
    fn softmax_rows_lists_every_position_once_in_axis_order() {
        let rows = softmax_rows(&[2, 3, 2], 1);
        assert_eq!(
            rows,
            [vec![0, 2, 4], vec![1, 3, 5], vec![6, 8, 10], vec![7, 9, 11]]
        );
        assert_eq!(softmax_rows(&[4], 0), [vec![0, 1, 2, 3]]);
        assert_eq!(softmax_rows(&[2, 2], 0), [vec![0, 2], vec![1, 3]]);
        assert_eq!(softmax_rows(&[2, 2], 1), [vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn softmax_known_rows() {
        let out = run_softmax(&[1.0, 1.0, 1.0], &[1, 3], 1);
        assert!(out.iter().all(|&v| v == 1.0 / 3.0), "{out:?}");
        assert_eq!(run_softmax(&[5.0], &[1], 0), [1.0]);
        assert_eq!(run_softmax(&[7.0], &[1, 1], 1), [1.0]);
        let out = run_softmax(&[0.0, 1000.0, -1000.0], &[3], 0);
        assert_eq!(out, [0.0, 1.0, 0.0]);
        let out = run_softmax(&[f32::NEG_INFINITY, 0.0, 1.0], &[3], 0);
        assert_eq!(out[0], 0.0);
        assert!((out[1] + out[2] - 1.0).abs() < 1e-6, "{out:?}");
        assert!(out[1] < out[2]);
        // -0.0 and 0.0 are the same number to the exponential.
        let out = run_softmax(&[-0.0, 0.0, -0.0], &[3], 0);
        assert!(out.iter().all(|&v| v == 1.0 / 3.0), "{out:?}");
    }

    #[test]
    fn softmax_of_a_row_with_nan_infinity_or_no_finite_maximum_is_all_nan() {
        for row in [
            [f32::NAN, 0.0, 1.0],
            [0.0, f32::NAN, 1.0],
            [f32::INFINITY, 0.0, 1.0],
            [f32::INFINITY, f32::INFINITY, 0.0],
            [f32::NEG_INFINITY; 3],
            [f32::NAN, f32::INFINITY, 0.0],
        ] {
            let out = run_softmax(&row, &[3], 0);
            assert!(out.iter().all(|v| v.is_nan()), "{row:?} gave {out:?}");
        }
        // The rows beside a NaN row are untouched.
        let out = run_softmax(&[f32::NAN, 0.0, 1.0, 2.0, 2.0, 2.0], &[2, 3], 1);
        assert!(out[..3].iter().all(|v| v.is_nan()));
        assert!(out[3..].iter().all(|&v| v == 1.0 / 3.0), "{out:?}");
    }

    #[test]
    fn softmax_is_the_formula_along_every_axis_of_a_rank_three_tensor() {
        let shape = [2usize, 3, 4];
        let input: Vec<f32> = (0..24)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.75)
            .collect();
        for axis in 0..3 {
            let out = run_softmax(&input, &shape, axis);
            let (len, inner) = (shape[axis], shape[axis + 1..].iter().product::<usize>());
            let outer: usize = shape[..axis].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let idx: Vec<usize> = (0..len).map(|a| (o * len + a) * inner + i).collect();
                    let row: Vec<f32> = idx.iter().map(|&p| input[p]).collect();
                    for (a, want) in softmax_f64(&row).iter().enumerate() {
                        let got = f64::from(out[idx[a]]);
                        assert!(
                            (got - want).abs() <= want * 8.0 * f64::from(f32::EPSILON),
                            "axis {axis} row ({o},{i}) element {a}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn softmax_sums_in_ascending_index_order_and_divides_once() {
        // The pinned definition, written out: serial sum from +0.0, then a division.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 12.0
        };
        let mut differs_from_reverse = 0;
        for n in [2usize, 3, 7, 16, 17, 40, 100] {
            for _ in 0..50 {
                let row: Vec<f32> = (0..n).map(|_| next()).collect();
                let max = row.iter().fold(row[0], |m, &x| maximum(m, x));
                let e: Vec<f32> = row.iter().map(|&x| crate::math::exp(x - max)).collect();
                let forward = e.iter().fold(0.0f32, |s, &v| s + v);
                let backward = e.iter().rev().fold(0.0f32, |s, &v| s + v);
                differs_from_reverse += usize::from(forward != backward);
                let want: Vec<f32> = e.iter().map(|&v| v / forward).collect();
                let got = run_softmax(&row, &[n], 0);
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n {n}"
                );
            }
        }
        // The check can fail: another order gives other bits for some rows.
        assert!(differs_from_reverse > 20, "{differs_from_reverse}");
    }

    #[test]
    fn a_softmax_row_does_not_depend_on_the_rows_beside_it() {
        let a = [0.5f32, -1.0, 2.0, 0.25];
        let b = [3.0f32, 3.0, -7.0, 1.0];
        let alone = run_softmax(&a, &[1, 4], 1);
        let batch = run_softmax(&[a, b].concat(), &[2, 4], 1);
        assert_eq!(&batch[..4], alone.as_slice());
        let swapped = run_softmax(&[b, a].concat(), &[2, 4], 1);
        assert_eq!(&swapped[4..], alone.as_slice());
    }

    #[test]
    fn softmax_outputs_stay_in_zero_one_and_sum_to_one_within_rounding() {
        for n in [1usize, 2, 5, 33] {
            let row: Vec<f32> = (0..n).map(|i| (i as f32 * 1.7).sin() * 9.0).collect();
            let out = run_softmax(&row, &[n], 0);
            assert!(out.iter().all(|&v| (0.0..=1.0).contains(&v)), "{out:?}");
            let sum: f64 = out.iter().map(|&v| f64::from(v)).sum();
            assert!((sum - 1.0).abs() < (n as f64 + 2.0) * 2.0 * f64::from(f32::EPSILON));
        }
    }

    #[test]
    fn maximum_and_minimum_follow_ieee_754_2019_for_every_pair_in_both_orders() {
        for &x in &classes() {
            for &y in &classes() {
                // The model: NaN wins, otherwise the total order, which puts -0.0 below +0.0.
                let (want_max, want_min) = if x.is_nan() || y.is_nan() {
                    (f32::NAN, f32::NAN)
                } else if x.total_cmp(&y).is_ge() {
                    (x, y)
                } else {
                    (y, x)
                };
                for (a, b) in [(x, y), (y, x)] {
                    let (got_max, got_min) = (maximum(a, b), minimum(a, b));
                    assert!(
                        got_max.to_bits() == want_max.to_bits()
                            || (got_max.is_nan() && want_max.is_nan()),
                        "maximum({a:e}, {b:e}) = {got_max:e}, want {want_max:e}"
                    );
                    assert!(
                        got_min.to_bits() == want_min.to_bits()
                            || (got_min.is_nan() && want_min.is_nan()),
                        "minimum({a:e}, {b:e}) = {got_min:e}, want {want_min:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn min_and_max_broadcast_like_add_and_do_not_care_about_the_order() {
        let t = [8.0, 1.0, 4.0, 9.0];
        let s = [5.0];
        let row = [2.0, 6.0];
        assert_eq!(apply2(Op::Max, &t, &[2, 2], &s, &[]), [8.0, 5.0, 5.0, 9.0]);
        assert_eq!(apply2(Op::Max, &s, &[], &t, &[2, 2]), [8.0, 5.0, 5.0, 9.0]);
        assert_eq!(apply2(Op::Min, &t, &[2, 2], &s, &[]), [5.0, 1.0, 4.0, 5.0]);
        assert_eq!(apply2(Op::Min, &s, &[], &t, &[2, 2]), [5.0, 1.0, 4.0, 5.0]);
        assert_eq!(
            apply2(Op::Max, &t, &[2, 2], &row, &[2]),
            [8.0, 6.0, 4.0, 9.0]
        );
        assert_eq!(
            apply2(Op::Max, &row, &[2], &t, &[2, 2]),
            [8.0, 6.0, 4.0, 9.0]
        );
        assert_eq!(
            apply2(Op::Min, &t, &[2, 2], &row, &[2]),
            [2.0, 1.0, 2.0, 6.0]
        );
        assert_eq!(
            apply2(Op::Min, &row, &[2], &t, &[2, 2]),
            [2.0, 1.0, 2.0, 6.0]
        );
        // Column against row: both operands stretch.
        assert_eq!(
            apply2(Op::Max, &[10.0, 2.0], &[2, 1], &[1.0, 5.0, 3.0], &[1, 3]),
            [10.0, 10.0, 10.0, 2.0, 5.0, 3.0]
        );
        assert_eq!(
            apply2(Op::Min, &[10.0, 2.0], &[2, 1], &[1.0, 5.0, 3.0], &[1, 3]),
            [1.0, 5.0, 3.0, 1.0, 2.0, 2.0]
        );
    }

    #[test]
    fn add_and_mul_on_equal_shapes() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(
            apply2(Op::Add, &a, &[2, 2], &b, &[2, 2]),
            [11.0, 22.0, 33.0, 44.0]
        );
        assert_eq!(
            apply2(Op::Mul, &a, &[2, 2], &b, &[2, 2]),
            [10.0, 40.0, 90.0, 160.0]
        );
    }

    #[test]
    fn scalar_on_either_side() {
        let t = [1.0, 2.0, 3.0, 4.0];
        let s = [10.0];
        assert_eq!(
            apply2(Op::Add, &s, &[], &t, &[2, 2]),
            [11.0, 12.0, 13.0, 14.0]
        );
        assert_eq!(
            apply2(Op::Add, &t, &[2, 2], &s, &[]),
            [11.0, 12.0, 13.0, 14.0]
        );
        assert_eq!(
            apply2(Op::Mul, &s, &[], &t, &[2, 2]),
            [10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(
            apply2(Op::Mul, &t, &[2, 2], &s, &[]),
            [10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(apply2(Op::Mul, &[3.0], &[], &[4.0], &[]), [12.0]);
    }

    #[test]
    fn nan_and_infinity_follow_ieee() {
        assert!(apply2(Op::Add, &[f32::NAN], &[], &[1.0], &[])[0].is_nan());
        assert!(apply2(Op::Mul, &[f32::INFINITY], &[], &[0.0], &[])[0].is_nan());
        assert_eq!(
            apply2(Op::Add, &[f32::INFINITY], &[], &[1.0], &[])[0],
            f32::INFINITY
        );
    }

    #[test]
    fn sub_and_div_keep_the_operand_order_on_every_layout() {
        let t = [8.0, 6.0, 4.0, 2.0];
        let s = [2.0];
        let row = [1.0, 2.0];
        assert_eq!(apply2(Op::Sub, &t, &[2, 2], &s, &[]), [6.0, 4.0, 2.0, 0.0]);
        assert_eq!(
            apply2(Op::Sub, &s, &[], &t, &[2, 2]),
            [-6.0, -4.0, -2.0, 0.0]
        );
        assert_eq!(
            apply2(Op::Sub, &t, &[2, 2], &row, &[2]),
            [7.0, 4.0, 3.0, 0.0]
        );
        assert_eq!(
            apply2(Op::Sub, &row, &[2], &t, &[2, 2]),
            [-7.0, -4.0, -3.0, 0.0]
        );
        assert_eq!(apply2(Op::Div, &t, &[2, 2], &s, &[]), [4.0, 3.0, 2.0, 1.0]);
        assert_eq!(
            apply2(Op::Div, &s, &[], &t, &[2, 2]),
            [0.25, 1.0 / 3.0, 0.5, 1.0]
        );
        assert_eq!(
            apply2(Op::Div, &t, &[2, 2], &row, &[2]),
            [8.0, 3.0, 4.0, 1.0]
        );
        assert_eq!(
            apply2(Op::Div, &row, &[2], &t, &[2, 2]),
            [0.125, 1.0 / 3.0, 0.25, 1.0]
        );
        // Column against row: both operands broadcast.
        assert_eq!(
            apply2(Op::Sub, &[10.0, 20.0], &[2, 1], &[1.0, 2.0, 3.0], &[1, 3]),
            [9.0, 8.0, 7.0, 19.0, 18.0, 17.0]
        );
    }

    #[test]
    fn sub_div_and_neg_follow_ieee_at_the_edges() {
        let one = |op: Op, x: f32, y: f32| apply2(op, &[x], &[], &[y], &[])[0];
        assert!(one(Op::Div, 0.0, 0.0).is_nan());
        assert!(one(Op::Div, f32::INFINITY, f32::INFINITY).is_nan());
        assert_eq!(one(Op::Div, 1.0, 0.0), f32::INFINITY);
        assert_eq!(one(Op::Div, -1.0, 0.0), f32::NEG_INFINITY);
        assert_eq!(one(Op::Div, 1.0, -0.0), f32::NEG_INFINITY);
        assert_eq!(one(Op::Div, 1.0, f32::INFINITY).to_bits(), 0.0f32.to_bits());
        assert_eq!(
            one(Op::Div, -1.0, f32::INFINITY).to_bits(),
            (-0.0f32).to_bits()
        );
        assert!(one(Op::Sub, f32::INFINITY, f32::INFINITY).is_nan());
        assert!(one(Op::Sub, f32::NAN, 1.0).is_nan());
        // x - x is +0.0, and 0 - 0 keeps its sign rules: -0 - +0 = -0, +0 - +0 = +0.
        assert_eq!(one(Op::Sub, 3.5, 3.5).to_bits(), 0.0f32.to_bits());
        assert_eq!(one(Op::Sub, -0.0, 0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(one(Op::Sub, 0.0, 0.0).to_bits(), 0.0f32.to_bits());
        // Subnormal result that an add would flush nowhere: exact difference.
        let tiny = f32::from_bits(3);
        assert_eq!(one(Op::Sub, f32::from_bits(5), tiny).to_bits(), 2);
        let neg = apply(
            &Op::Neg,
            &[&[0.0, -0.0, 1.5, f32::INFINITY, f32::NAN, tiny]],
            &[&[6]],
        );
        let bits: Vec<u32> = neg.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits[0], (-0.0f32).to_bits());
        assert_eq!(bits[1], 0.0f32.to_bits());
        assert_eq!(neg[2], -1.5);
        assert_eq!(neg[3], f32::NEG_INFINITY);
        assert!(neg[4].is_nan());
        assert_eq!(bits[5], tiny.to_bits() | 0x8000_0000);
    }

    #[test]
    fn sigmoid_known_values() {
        let out = apply(&Op::Sigmoid, &[&[0.0, 100.0, -100.0, f32::NAN]], &[&[4]]);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 0.0);
        assert!(out[3].is_nan());
    }

    #[test]
    fn sigmoid_of_large_negative_input_does_not_produce_nan() {
        let out = apply(&Op::Sigmoid, &[&[-1000.0, f32::NEG_INFINITY]], &[&[2]]);
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn sigmoid_stays_within_four_epsilon_of_the_f64_formula() {
        let xs: Vec<f32> = (-2000..=2000).map(|i| i as f32 * 0.01).collect();
        let got = apply(&Op::Sigmoid, &[&xs], &[&[xs.len()]]);
        let mut worst = 0.0f64;
        for (&x, &g) in xs.iter().zip(&got) {
            let want = 1.0 / (1.0 + (-f64::from(x)).exp());
            worst = worst.max((f64::from(g) - want).abs() / want);
        }
        let bound = 4.0 * f64::from(f32::EPSILON);
        assert!(
            worst <= bound,
            "worst relative error {worst:e} exceeds {bound:e}"
        );
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
    }

    #[test]
    fn matmul_two_by_two_by_hand() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let out = apply(&Op::MatMul, &[&a, &b], &[&[2, 2], &[2, 2]]);
        assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_non_square_by_hand() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, 1.0, 1.0];
        let out = apply(&Op::MatMul, &[&a, &b], &[&[2, 3], &[3, 1]]);
        assert_eq!(out, [6.0, 15.0]);
    }

    #[test]
    fn matmul_on_small_integers_is_bit_exact() {
        let a: Vec<f32> = (0..12).map(|i| ((i * 7) % 9) as f32 - 4.0).collect();
        let b: Vec<f32> = (0..8).map(|i| ((i * 5) % 7) as f32 - 3.0).collect();
        let out = apply(&Op::MatMul, &[&a, &b], &[&[3, 4], &[4, 2]]);
        for i in 0..3 {
            for j in 0..2 {
                let want: i32 = (0..4)
                    .map(|p| (a[i * 4 + p] as i32) * (b[p * 2 + j] as i32))
                    .sum();
                assert_eq!(out[i * 2 + j], want as f32);
            }
        }
    }

    #[test]
    fn matmul_stays_within_the_error_bound_of_the_f64_result() {
        let (m, k, n) = (5, 7, 3);
        let mut seed = 42u64;
        let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
        let out = apply(&Op::MatMul, &[&a, &b], &[&[m, k], &[k, n]]);
        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0f64;
                let mut magnitude = 0.0f64;
                for p in 0..k {
                    let term = f64::from(a[i * k + p]) * f64::from(b[p * n + j]);
                    want += term;
                    magnitude += term.abs();
                }
                let bound = k as f64 * f64::from(f32::EPSILON) * magnitude;
                let err = (f64::from(out[i * n + j]) - want).abs();
                assert!(
                    err <= bound,
                    "[{i},{j}] error {err:e} exceeds bound {bound:e}"
                );
            }
        }
    }

    /// `x = 1 + 2^-12` squares to `1 + 2^-11 + 2^-24`, which rounds to `1 + 2^-11`.
    /// Adding the second product to the first with one rounding keeps the lost
    /// `2^-24`; a separate multiply and add loses it and returns zero.
    #[test]
    fn matmul_rounds_once_per_multiply_add() {
        let x = 1.0 + 2f32.powi(-12);
        let a = [1.0 + 2f32.powi(-11), x];
        let b = [1.0, -x];
        let out = apply(&Op::MatMul, &[&a, &b], &[&[1, 2], &[2, 1]]);
        assert_eq!(out[0], -(2f32.powi(-24)));
    }

    #[test]
    fn matmul_propagates_nan() {
        let a = [f32::NAN, 1.0];
        let b = [1.0, 1.0];
        let out = apply(&Op::MatMul, &[&a, &b], &[&[1, 2], &[2, 1]]);
        assert!(out[0].is_nan());
    }

    #[test]
    fn reshape_copies_the_data_unchanged() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let op = Op::Reshape { shape: vec![3, 2] };
        assert_eq!(apply(&op, &[&data], &[&[2, 3]]), data);
    }

    #[test]
    fn transpose_two_by_three_by_hand() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let op = Op::Transpose { perm: vec![1, 0] };
        assert_eq!(
            apply(&op, &[&data], &[&[2, 3]]),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn transpose_three_dimensions_by_hand() {
        // out[a][b][c] = in[b][c][a] for perm [2, 0, 1]; input shape [1, 2, 3].
        let data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let op = Op::Transpose {
            perm: vec![2, 0, 1],
        };
        assert_eq!(
            apply(&op, &[&data], &[&[1, 2, 3]]),
            [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
    }

    #[test]
    fn transpose_handles_scalars_and_vectors() {
        let scalar = Op::Transpose { perm: vec![] };
        assert_eq!(apply(&scalar, &[&[7.0]], &[&[]]), [7.0]);
        let vector = Op::Transpose { perm: vec![0] };
        assert_eq!(
            apply(&vector, &[&[1.0, 2.0, 3.0]], &[&[3]]),
            [1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn transposing_twice_with_inverse_permutations_is_the_identity() {
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let forward = Op::Transpose {
            perm: vec![2, 0, 1],
        };
        let back = Op::Transpose {
            perm: vec![1, 2, 0],
        };
        let once = apply(&forward, &[&data], &[&[2, 3, 4]]);
        let twice = apply(&back, &[&once], &[&[4, 2, 3]]);
        assert_eq!(twice, data);
    }
}
