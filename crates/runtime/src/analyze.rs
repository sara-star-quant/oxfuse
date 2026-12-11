//! A certified error bound for a whole graph, for the inputs you give.
//!
//! Every element of an output carries `bound` such that the exact real-number
//! result of the same graph on the same float32 inputs lies within `value ± bound`.
//! `value` is what the reference backend returns, bit for bit.
//!
//! The method is the textbook first-order rounding analysis (Higham, "Accuracy
//! and Stability of Numerical Algorithms") with the IEEE 754 round-to-nearest
//! rule: a rounded result is within half an ulp of the exact one. Because the
//! order and the rounding of every operator are defined (see `docs/semantics.md`),
//! the bound is computed by replaying the same steps. It is rigorous for these
//! inputs, and pessimistic: it adds up worst cases.
//!
//! The bound itself is computed in float64 and rounded up after every operation
//! (`up`), so rounding in the analysis can only make it larger.
//!
//! Elements that are not finite get an infinite bound.

use crate::{Plan, Tensor, kernels};
use oxfuse_core::shape::{broadcast_map, numpy_broadcast};
use oxfuse_core::{Error, Graph, Op};

/// The result of [`analyze`] for one output.
#[derive(Debug, Clone, PartialEq)]
pub struct Certificate {
    pub name: String,
    pub shape: Vec<usize>,
    /// What the reference backend returns.
    pub values: Vec<f32>,
    /// `|exact - value| <= bounds[i]`, or infinity when the element is not finite.
    pub bounds: Vec<f64>,
}

/// 2^n as a float64, exactly (`n` within the normal float64 range).
const fn pow2(n: i32) -> f64 {
    f64::from_bits(((1023 + n) as u64) << 52)
}

/// Relative error of the own `sigmoid`: `exp` is within 1 ulp (2^-23 relative)
/// of the correctly rounded result for every input (docs/claims.md), the
/// addition and the division round once each (2^-24), and the second-order
/// terms fit in the factor.
pub(crate) const SIGMOID_RELATIVE: f64 = pow2(-22) * (1.0 + pow2(-20));

/// Added to a sigmoid bound: the spacing of subnormals, for results that
/// underflow.
pub(crate) const SIGMOID_ABSOLUTE: f64 = pow2(-149);

/// Below this input the sigmoid is smaller than 2^-125, where `exp` of the
/// negated input overflows and the relative model stops holding.
pub(crate) const SIGMOID_TINY_BELOW: f32 = -87.0;
pub(crate) const SIGMOID_TINY_BOUND: f64 = pow2(-125);

/// Relative error of one `Softmax` output over its exact value, for a row of `n`
/// elements, where `t` stands for `|t_i| + sum_j y_j |t_j|` with `t = x - max`
/// (the subtraction rounds, and that moves each exponential by `|t| 2^-24`).
/// Each exponential is within 2^-22 (1 ulp, with margin), the serial sum of `n`
/// terms adds `(n - 1)` roundings of 2^-24 on top of its terms' errors, and the
/// division rounds once. The factor takes the second-order terms.
pub(crate) fn softmax_relative(n: usize, t: f64) -> f64 {
    let first = add(
        add(2.0 * pow2(-22), mul(n as f64 + 1.0, pow2(-24))),
        mul(t, pow2(-24)),
    );
    mul(first, 1.0 + pow2(-19))
}

/// Added to a `Softmax` bound per element of the row: an exponential that
/// underflows is off by at most the spacing of subnormals, and the sum is at least 1.
pub(crate) const SOFTMAX_ABSOLUTE: f64 = pow2(-149);

/// The absolute term for a row of `n`: one spacing for each of its `n` exponentials and one
/// for the sum.
pub(crate) fn softmax_absolute(n: usize) -> f64 {
    mul(n as f64 + 1.0, SOFTMAX_ABSOLUTE)
}

/// Round a float64 result up by one unit of its relative error.
fn up(x: f64) -> f64 {
    x * (1.0 + f64::EPSILON)
}

/// Round a positive float64 result down by one unit of its relative error.
fn down(x: f64) -> f64 {
    x * (1.0 - f64::EPSILON)
}

/// How far `(x + dx) / (y + dy)` can be from `x / y` for `|dx| <= ex` and
/// `|dy| <= ey`: the difference is `(dx y - x dy) / (y (y + dy))`, so it is at
/// most `(ex |y| + |x| ey) / (|y| (|y| - ey))`. Infinite when the divisor's
/// interval reaches zero, where the quotient is not bounded.
fn div_bound(x: f64, y: f64, ex: f64, ey: f64) -> f64 {
    let gap = down(y.abs() - ey);
    if gap.is_nan() || gap <= 0.0 {
        return f64::INFINITY;
    }
    let top = add(mul(ex, y.abs()), mul(x.abs(), ey));
    up(top / down(y.abs() * gap))
}

fn add(x: f64, y: f64) -> f64 {
    up(x + y)
}

fn mul(x: f64, y: f64) -> f64 {
    up(x * y)
}

/// The larger of two error bounds. A NaN bound has no meaning, so it makes the
/// answer infinite instead of being skipped the way `f64::max` skips it.
fn larger_bound(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// Half an ulp of `v`: the most that rounding to nearest can move a result of
/// this size. Below the normal range the spacing is fixed at 2^-149.
pub(crate) fn half_ulp(v: f32) -> f64 {
    if !v.is_finite() {
        return f64::INFINITY;
    }
    // The exponent field is 0 for subnormals, which then count as 2^-126.
    let exponent = ((((v.abs().to_bits() >> 23) & 0xff) as i32) - 127).max(-126);
    f64::from_bits(((1023 + exponent - 24) as u64) << 52)
}

/// Whether this thread computes with gradual underflow: halving the smallest normal float32
/// gives a subnormal that survives being added to itself. Under flush-to-zero or
/// denormals-are-zero (a CPU mode some programs switch on) it does not, and the rounding
/// model of the bounds, which counts subnormals at their fixed spacing, no longer holds.
pub(crate) fn gradual_underflow(tiny: f32) -> bool {
    let half = tiny / 2.0;
    half > 0.0 && half + half == tiny
}

/// The error of every analysis on a thread that flushes subnormals to zero.
pub(crate) const FLUSHES_SUBNORMALS: &str =
    "analyze needs subnormal float32 arithmetic, but this thread flushes subnormals to zero";

/// Run `graph` on `inputs` and certify every output element.
pub fn analyze(graph: &Graph, inputs: &[Tensor]) -> Result<Vec<Certificate>, Error> {
    if !gradual_underflow(std::hint::black_box(f32::MIN_POSITIVE)) {
        return Err(Error::Backend(FLUSHES_SUBNORMALS.into()));
    }
    let plan = Plan::build(graph);
    if inputs.len() != plan.inputs.len() {
        return Err(Error::InputCount {
            expected: plan.inputs.len(),
            found: inputs.len(),
        });
    }
    let slots = plan.slot_shapes.len();
    let mut values: Vec<Vec<f32>> = vec![Vec::new(); slots];
    let mut bounds: Vec<Vec<f64>> = vec![Vec::new(); slots];
    for (binding, tensor) in plan.inputs.iter().zip(inputs) {
        if tensor.shape() != binding.shape.as_slice() {
            return Err(Error::InputShape {
                name: binding.name.clone(),
                expected: binding.shape.clone(),
                found: tensor.shape().to_vec(),
            });
        }
        values[binding.slot] = tensor.data().to_vec();
        bounds[binding.slot] = vec![0.0; tensor.data().len()];
    }
    for (slot, data) in &plan.constants {
        values[*slot] = data.to_vec();
        bounds[*slot] = vec![0.0; data.len()];
    }
    for step in &plan.steps {
        let in_values: Vec<&[f32]> = step.inputs.iter().map(|&s| values[s].as_slice()).collect();
        let in_bounds: Vec<&[f64]> = step.inputs.iter().map(|&s| bounds[s].as_slice()).collect();
        let shapes: Vec<&[usize]> = step
            .inputs
            .iter()
            .map(|&s| plan.slot_shapes[s].as_slice())
            .collect();
        let out = kernels::apply(&step.op, &in_values, &shapes);
        let mut err = propagate(&step.op, &in_values, &in_bounds, &shapes, &out);
        for (e, v) in err.iter_mut().zip(&out) {
            if !v.is_finite() {
                *e = f64::INFINITY;
            }
        }
        values[step.output] = out;
        bounds[step.output] = err;
    }
    Ok(plan
        .outputs
        .iter()
        .zip(graph.output_names())
        .map(|(&slot, name)| Certificate {
            name: name.clone(),
            shape: plan.slot_shapes[slot].clone(),
            values: values[slot].clone(),
            bounds: bounds[slot].clone(),
        })
        .collect())
}

/// For each output element of a binary op, the element each operand
/// contributes (NumPy broadcasting).
pub(crate) fn operand_maps(shapes: &[&[usize]], len: usize) -> (Vec<usize>, Vec<usize>) {
    if shapes[0] == shapes[1] {
        return ((0..len).collect(), (0..len).collect());
    }
    let out = numpy_broadcast(shapes[0], shapes[1]).expect("the graph was verified");
    (
        broadcast_map(&out, shapes[0]),
        broadcast_map(&out, shapes[1]),
    )
}

fn propagate(op: &Op, v: &[&[f32]], e: &[&[f64]], shapes: &[&[usize]], out: &[f32]) -> Vec<f64> {
    match op {
        Op::Relu => e[0].to_vec(),
        Op::Reshape { .. } => e[0].to_vec(),
        Op::Transpose { perm } => kernels::transpose(e[0], shapes[0], perm),
        Op::Add => {
            let (ia, ib) = operand_maps(shapes, out.len());
            (0..out.len())
                .map(|i| {
                    let (a, b) = (ia[i], ib[i]);
                    add(add(e[0][a], e[1][b]), half_ulp(out[i]))
                })
                .collect()
        }
        Op::Neg => e[0].to_vec(),
        // The result is one of the two operands, so nothing rounds, and `max` and
        // `min` move by no more than the larger input error.
        Op::Min | Op::Max => {
            let (ia, ib) = operand_maps(shapes, out.len());
            (0..out.len())
                .map(|i| larger_bound(e[0][ia[i]], e[1][ib[i]]))
                .collect()
        }
        Op::Sub => {
            let (ia, ib) = operand_maps(shapes, out.len());
            (0..out.len())
                .map(|i| add(add(e[0][ia[i]], e[1][ib[i]]), half_ulp(out[i])))
                .collect()
        }
        Op::Div => {
            let (ia, ib) = operand_maps(shapes, out.len());
            (0..out.len())
                .map(|i| {
                    let (a, b) = (ia[i], ib[i]);
                    let (x, y) = (f64::from(v[0][a]), f64::from(v[1][b]));
                    add(div_bound(x, y, e[0][a], e[1][b]), half_ulp(out[i]))
                })
                .collect()
        }
        Op::Mul => {
            let (ia, ib) = operand_maps(shapes, out.len());
            (0..out.len())
                .map(|i| {
                    let (a, b) = (ia[i], ib[i]);
                    let (x, y) = (f64::from(v[0][a]), f64::from(v[1][b]));
                    let cross = add(mul(x.abs(), e[1][b]), mul(y.abs(), e[0][a]));
                    add(add(cross, mul(e[0][a], e[1][b])), half_ulp(out[i]))
                })
                .collect()
        }
        Op::Sigmoid => out
            .iter()
            .zip(v[0].iter().zip(e[0]))
            .map(|(&s, (&x, &ex))| {
                let mut bound = add(mul(ex, 0.25), mul(SIGMOID_RELATIVE, f64::from(s.abs())));
                bound = add(bound, SIGMOID_ABSOLUTE);
                if x < SIGMOID_TINY_BELOW {
                    bound = add(bound, SIGMOID_TINY_BOUND);
                }
                bound
            })
            .collect(),
        Op::Softmax { axis } => softmax_bounds(v[0], e[0], out, shapes[0], *axis),
        Op::MatMul => matmul_bounds(v, e, shapes),
    }
}

/// `Softmax`: an input error `e` moves a row by at most `e / 2` (the sum of
/// `|dy_i / dx_j|` over a row is `2 y_i (1 - y_i) <= 1/2`), then the rounding of the
/// kernel's own steps, relative to the output, see [`softmax_relative`].
fn softmax_bounds(x: &[f32], ex: &[f64], out: &[f32], shape: &[usize], axis: usize) -> Vec<f64> {
    let mut bounds = vec![0.0; out.len()];
    for row in kernels::softmax_rows(shape, axis) {
        let max = row
            .iter()
            .fold(f32::NEG_INFINITY, |m, &p| kernels::maximum(m, x[p]));
        let spread = |p: usize| up(f64::from(x[p] - max).abs());
        let weighted = row
            .iter()
            .fold(0.0, |s, &p| add(s, mul(f64::from(out[p]), spread(p))));
        let input = row.iter().fold(0.0f64, |m, &p| m.max(ex[p]));
        let absolute = softmax_absolute(row.len());
        for &p in &row {
            let rel = softmax_relative(row.len(), add(spread(p), weighted));
            bounds[p] = add(add(mul(input, 0.5), mul(rel, f64::from(out[p]))), absolute);
        }
    }
    bounds
}

/// Replays the fixed order of the reference kernel: for each output element,
/// one fused multiply-add per step in ascending `k`, from `+0.0`.
fn matmul_bounds(v: &[&[f32]], e: &[&[f64]], shapes: &[&[usize]]) -> Vec<f64> {
    let (m, k, n) = (shapes[0][0], shapes[0][1], shapes[1][1]);
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            let mut err = 0.0f64;
            for p in 0..k {
                let (a, b) = (v[0][i * k + p], v[1][p * n + j]);
                let (ea, eb) = (e[0][i * k + p], e[1][p * n + j]);
                acc = a.mul_add(b, acc);
                let (x, y) = (f64::from(a), f64::from(b));
                let step = add(add(mul(x.abs(), eb), mul(y.abs(), ea)), mul(ea, eb));
                err = add(add(err, step), half_ulp(acc));
            }
            out[i * n + j] = err;
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Backend, ReferenceBackend};
    use oxfuse_core::{GraphBuilder, Limits};

    #[test]
    fn half_ulp_is_half_the_spacing_of_the_binade() {
        assert_eq!(half_ulp(1.0), pow2(-24));
        assert_eq!(half_ulp(1.5), pow2(-24));
        assert_eq!(half_ulp(-1.5), pow2(-24));
        assert_eq!(half_ulp(2.0), pow2(-23));
        assert_eq!(half_ulp(0.5), pow2(-25));
        assert_eq!(half_ulp(0.75), pow2(-25));
        assert_eq!(half_ulp(f32::MAX), pow2(103));
    }

    #[test]
    fn half_ulp_below_the_normal_range_is_the_fixed_subnormal_spacing() {
        assert_eq!(half_ulp(0.0), pow2(-150));
        assert_eq!(half_ulp(-0.0), pow2(-150));
        assert_eq!(half_ulp(f32::MIN_POSITIVE / 2.0), pow2(-150));
        assert_eq!(half_ulp(f32::MIN_POSITIVE), pow2(-150));
        assert_eq!(half_ulp(f32::MIN_POSITIVE * 2.0), pow2(-149));
    }

    #[test]
    fn half_ulp_of_a_non_finite_value_is_infinite() {
        assert_eq!(half_ulp(f32::INFINITY), f64::INFINITY);
        assert_eq!(half_ulp(f32::NAN), f64::INFINITY);
    }

    #[test]
    fn gradual_underflow_needs_a_subnormal_that_survives_addition() {
        assert!(gradual_underflow(f32::MIN_POSITIVE));
        // Flush-to-zero: the half is zero.
        assert!(!gradual_underflow(0.0));
        // Denormals-are-zero reads the half as zero, so the sum is not the whole.
        assert!(!gradual_underflow(f32::from_bits(3)));
    }

    #[test]
    fn up_only_ever_rounds_up() {
        assert!(up(1.0) > 1.0);
        assert!(up(0.0) == 0.0);
        assert!(up(1.0) <= 1.0 + 4.0 * f64::EPSILON);
        assert!(add(1.0, 2.0) >= 3.0 && mul(3.0, 4.0) >= 12.0);
    }

    /// A graph of one binary op over a fixed pair of inputs.
    fn one(op: Op, a: Vec<usize>, b: Vec<usize>, av: &[f32], bv: &[f32]) -> Certificate {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", a.clone()).unwrap();
        let y = g.input("y", b.clone()).unwrap();
        let z = g.node("z", op, &[x, y]).unwrap();
        let graph = g.finish(&[z]).unwrap();
        let inputs = [
            Tensor::new(a, av.to_vec()).unwrap(),
            Tensor::new(b, bv.to_vec()).unwrap(),
        ];
        analyze(&graph, &inputs).unwrap().remove(0)
    }

    /// Operands that carry different, known bounds (each came from an `Add` of a
    /// different constant), so a bound read from the wrong operand or element,
    /// or a sign mix-up, changes the number.
    fn with_input_errors(op: Op) -> Certificate {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let y = g.input("y", vec![2]).unwrap();
        let cx = g.constant("cx", vec![], vec![0.1]).unwrap();
        let cy = g.constant("cy", vec![], vec![0.3]).unwrap();
        let a = g.node("a", Op::Add, &[x, cx]).unwrap();
        let b = g.node("b", Op::Add, &[y, cy]).unwrap();
        let z = g.node("z", op, &[a, b]).unwrap();
        let graph = g.finish(&[a, b, z]).unwrap();
        let inputs = [
            Tensor::new(vec![2], vec![1.0, 1000.0]).unwrap(),
            Tensor::new(vec![2], vec![4.0, 0.02]).unwrap(),
        ];
        analyze(&graph, &inputs).unwrap().remove(2)
    }

    fn input_errors() -> (Vec<f64>, Vec<f64>) {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let y = g.input("y", vec![2]).unwrap();
        let cx = g.constant("cx", vec![], vec![0.1]).unwrap();
        let cy = g.constant("cy", vec![], vec![0.3]).unwrap();
        let a = g.node("a", Op::Add, &[x, cx]).unwrap();
        let b = g.node("b", Op::Add, &[y, cy]).unwrap();
        let graph = g.finish(&[a, b]).unwrap();
        let inputs = [
            Tensor::new(vec![2], vec![1.0, 1000.0]).unwrap(),
            Tensor::new(vec![2], vec![4.0, 0.02]).unwrap(),
        ];
        let outs = analyze(&graph, &inputs).unwrap();
        (outs[0].bounds.clone(), outs[1].bounds.clone())
    }

    #[test]
    fn a_difference_adds_both_input_bounds_and_a_negation_adds_nothing() {
        let (ea, eb) = input_errors();
        let c = with_input_errors(Op::Sub);
        for i in 0..2 {
            let want = ea[i] + eb[i] + half_ulp(c.values[i]);
            assert!(c.bounds[i] >= want && c.bounds[i] <= want * (1.0 + 1e-14));
        }
        // Neg: the bound of the operand, exactly.
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let cx = g.constant("cx", vec![], vec![0.1]).unwrap();
        let a = g.node("a", Op::Add, &[x, cx]).unwrap();
        let n = g.node("n", Op::Neg, &[a]).unwrap();
        let graph = g.finish(&[a, n]).unwrap();
        let input = Tensor::new(vec![2], vec![1.0, 1000.0]).unwrap();
        let outs = analyze(&graph, &[input]).unwrap();
        assert_eq!(outs[0].bounds, outs[1].bounds);
        assert_eq!(outs[1].values[0], -outs[0].values[0]);
    }

    #[test]
    fn min_and_max_carry_the_larger_input_bound_and_round_nothing() {
        let (ea, eb) = input_errors();
        // Element 0: the second operand has the larger bound; element 1: the first.
        assert!(eb[0] > ea[0] && ea[1] > eb[1]);
        let hi = with_input_errors(Op::Max);
        let lo = with_input_errors(Op::Min);
        for i in 0..2 {
            assert_eq!(hi.bounds[i], ea[i].max(eb[i]), "Max element {i}");
            assert_eq!(lo.bounds[i], ea[i].max(eb[i]), "Min element {i}");
        }
        // The values: 1.1 against 4.3, then 1000.1 against 0.32.
        assert_eq!(hi.values, [4.0f32 + 0.3, 1000.0 + 0.1]);
        assert_eq!(lo.values, [1.0f32 + 0.1, 0.02 + 0.3]);
        // Broadcast operands read their own bound: a scalar against a vector.
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let s = g.input("s", vec![]).unwrap();
        let c = g.constant("c", vec![], vec![0.1]).unwrap();
        let a = g.node("a", Op::Add, &[x, c]).unwrap();
        let b = g.node("b", Op::Add, &[s, c]).unwrap();
        let m = g.node("m", Op::Max, &[b, a]).unwrap();
        let graph = g.finish(&[a, b, m]).unwrap();
        let inputs = [
            Tensor::new(vec![2], vec![1.0, 1000.0]).unwrap(),
            Tensor::new(vec![], vec![50.0]).unwrap(),
        ];
        let outs = analyze(&graph, &inputs).unwrap();
        for i in 0..2 {
            assert_eq!(outs[2].bounds[i], outs[0].bounds[i].max(outs[1].bounds[0]));
        }
    }

    #[test]
    fn a_nan_bound_makes_the_larger_bound_infinite() {
        assert_eq!(larger_bound(f64::NAN, 1.0), f64::INFINITY);
        assert_eq!(larger_bound(1.0, f64::NAN), f64::INFINITY);
        assert_eq!(larger_bound(0.5, 2.0), 2.0);
        assert_eq!(larger_bound(2.0, 0.5), 2.0);
        assert_eq!(larger_bound(f64::INFINITY, 0.5), f64::INFINITY);
    }

    #[test]
    fn a_quotient_bound_follows_the_formula_per_element() {
        let (ea, eb) = input_errors();
        let c = with_input_errors(Op::Div);
        // Element 0: 1.1 / 4.3. Element 1: 1000.1 / 0.32 (a small divisor, a wide bound).
        let xs = [f64::from(1.0f32 + 0.1), f64::from(1000.0f32 + 0.1)];
        let ys = [f64::from(4.0f32 + 0.3), f64::from(0.02f32 + 0.3)];
        for i in 0..2 {
            let top = ea[i] * ys[i] + xs[i] * eb[i];
            let want = top / (ys[i] * (ys[i] - eb[i])) + half_ulp(c.values[i]);
            assert!(
                c.bounds[i] >= want * (1.0 - 1e-6) && c.bounds[i] <= want * (1.0 + 1e-6),
                "element {i}: {} vs {want}",
                c.bounds[i]
            );
        }
        assert!(c.bounds[1] > c.bounds[0] * 100.0);
    }

    #[test]
    fn down_and_up_move_a_positive_value_one_relative_step_in_opposite_directions() {
        for x in [1.0, 3.5, 1e-30, 1e30] {
            assert_eq!(down(x), x * (1.0 - f64::EPSILON));
            assert!(down(x) < x && x < up(x));
        }
        assert_eq!(down(0.0), 0.0);
    }

    #[test]
    fn a_divisor_interval_that_reaches_zero_has_no_bound() {
        // Divisor 0.3 with an error of 0.3 can be zero.
        assert_eq!(div_bound(1.0, 0.3, 0.0, 0.3), f64::INFINITY);
        assert_eq!(div_bound(1.0, 0.3, 0.0, 0.5), f64::INFINITY);
        assert!(div_bound(1.0, 0.3, 0.0, 0.29).is_finite());
        assert_eq!(div_bound(1.0, f64::NAN, 0.0, 0.0), f64::INFINITY);
        // Exact inputs: nothing beyond the result's own rounding.
        assert_eq!(div_bound(5.0, 2.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn an_addition_is_bounded_by_half_an_ulp_of_the_sum() {
        let c = one(Op::Add, vec![1], vec![1], &[1.0], &[1e-8]);
        assert_eq!(c.values, [1.0]);
        // The exact sum is 1 + 1e-8, so the rounding error is 1e-8 < half an ulp.
        assert!(c.bounds[0] >= pow2(-24));
        assert!(c.bounds[0] <= pow2(-24) * (1.0 + 1e-14));
        assert!(1e-8 <= c.bounds[0]);
    }

    #[test]
    fn a_product_adds_the_rounding_of_the_result_to_nothing_when_inputs_are_exact() {
        let c = one(Op::Mul, vec![1], vec![1], &[3.0], &[0.1]);
        let exact = 3.0f64 * f64::from(0.1f32);
        assert!((exact - f64::from(c.values[0])).abs() <= c.bounds[0]);
        assert!(c.bounds[0] <= half_ulp(c.values[0]) * (1.0 + 1e-14));
    }

    #[test]
    fn a_scalar_operand_pairs_with_every_element() {
        let c = one(Op::Add, vec![], vec![3], &[0.5], &[1.0, 2.0, 4.0]);
        assert_eq!(c.values, [1.5, 2.5, 4.5]);
        // The bounds differ by element: each uses the half ulp of its own result.
        assert!(c.bounds[0] < c.bounds[1] && c.bounds[1] < c.bounds[2]);
        let c = one(Op::Mul, vec![3], vec![], &[1.0, 2.0, 4.0], &[0.5]);
        assert_eq!(c.values, [0.5, 1.0, 2.0]);
    }

    #[test]
    fn non_finite_values_get_an_infinite_bound() {
        let c = one(Op::Mul, vec![2], vec![2], &[f32::MAX, 1.0], &[2.0, 1.0]);
        assert!(c.values[0].is_infinite());
        assert_eq!(c.bounds[0], f64::INFINITY);
        assert!(c.bounds[1].is_finite());
        let c = one(Op::Add, vec![1], vec![1], &[f32::NAN], &[1.0]);
        assert_eq!(c.bounds[0], f64::INFINITY);
    }

    #[test]
    fn a_wrong_input_count_or_shape_is_an_error() {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let y = g.node("y", Op::Relu, &[x]).unwrap();
        let graph = g.finish(&[y]).unwrap();
        assert!(matches!(
            analyze(&graph, &[]),
            Err(Error::InputCount { .. })
        ));
        let wrong = Tensor::new(vec![3], vec![0.0; 3]).unwrap();
        assert!(matches!(
            analyze(&graph, &[wrong]),
            Err(Error::InputShape { .. })
        ));
    }

    /// Deterministic values in [-2, 2) times a scale that spans decades.
    fn values(len: usize, seed: u64, scale: f64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = (state >> 40) as f64 / (1u64 << 24) as f64;
                ((unit * 4.0 - 2.0) * scale) as f32
            })
            .collect()
    }

    /// Where output element `i` reads an operand, by splitting `i` into
    /// per-dimension indices (written apart from `broadcast_map` on purpose).
    fn naive_operand_index(out: &[usize], operand: &[usize], mut i: usize) -> usize {
        let mut coords = vec![0usize; out.len()];
        for d in (0..out.len()).rev() {
            coords[d] = i % out[d];
            i /= out[d];
        }
        let mut index = 0;
        for (k, &size) in operand.iter().enumerate() {
            let d = out.len() - operand.len() + k;
            index = index * size + if size == 1 { 0 } else { coords[d] };
        }
        index
    }

    /// The exact real result, to within float64's own error (about 1e-16
    /// relative), which is far below any bound the analysis returns.
    pub(crate) fn exact(graph: &Graph, inputs: &[Tensor]) -> Vec<Vec<f64>> {
        let plan = Plan::build(graph);
        let mut slots: Vec<Vec<f64>> = vec![Vec::new(); plan.slot_shapes.len()];
        for (b, t) in plan.inputs.iter().zip(inputs) {
            slots[b.slot] = t.data().iter().map(|&x| f64::from(x)).collect();
        }
        for (slot, data) in &plan.constants {
            slots[*slot] = data.iter().map(|&x| f64::from(x)).collect();
        }
        for step in &plan.steps {
            let shapes: Vec<&[usize]> = step
                .inputs
                .iter()
                .map(|&s| plan.slot_shapes[s].as_slice())
                .collect();
            let a = &slots[step.inputs[0]];
            let out: Vec<f64> = match &step.op {
                Op::Relu => a.iter().map(|&x| x.max(0.0)).collect(),
                Op::Sigmoid => a.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect(),
                Op::Softmax { axis } => {
                    let mut out = vec![0.0; a.len()];
                    for row in kernels::softmax_rows(shapes[0], *axis) {
                        let max = row.iter().fold(f64::NEG_INFINITY, |m, &p| m.max(a[p]));
                        let e: Vec<f64> = row.iter().map(|&p| (a[p] - max).exp()).collect();
                        let sum: f64 = e.iter().sum();
                        for (&p, v) in row.iter().zip(&e) {
                            out[p] = v / sum;
                        }
                    }
                    out
                }
                Op::Reshape { .. } => a.clone(),
                Op::Transpose { perm } => kernels::transpose(a, shapes[0], perm),
                Op::Neg => a.iter().map(|&x| -x).collect(),
                Op::Add | Op::Mul | Op::Sub | Op::Div | Op::Min | Op::Max => {
                    let b = &slots[step.inputs[1]];
                    let n = plan.slot_shapes[step.output].iter().product::<usize>();
                    let out_shape = &plan.slot_shapes[step.output];
                    (0..n)
                        .map(|i| {
                            let (x, y) = (
                                a[naive_operand_index(out_shape, shapes[0], i)],
                                b[naive_operand_index(out_shape, shapes[1], i)],
                            );
                            match step.op {
                                Op::Add => x + y,
                                Op::Sub => x - y,
                                Op::Div => x / y,
                                Op::Min => x.min(y),
                                Op::Max => x.max(y),
                                _ => x * y,
                            }
                        })
                        .collect()
                }
                Op::MatMul => {
                    let b = &slots[step.inputs[1]];
                    let (m, k, n) = (shapes[0][0], shapes[0][1], shapes[1][1]);
                    let mut out = vec![0.0; m * n];
                    for i in 0..m {
                        for j in 0..n {
                            out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                        }
                    }
                    out
                }
            };
            slots[step.output] = out;
        }
        plan.outputs.iter().map(|&s| slots[s].clone()).collect()
    }

    /// A random small graph over every operator, with inputs of mixed magnitude.
    pub(crate) fn random_case(seed: u64) -> (Graph, Vec<Tensor>) {
        let pick = |salt: u64, n: usize| {
            (seed.wrapping_mul(2654435761).wrapping_add(salt * 97) >> 7) as usize % n
        };
        let (m, k, n) = (1 + pick(1, 5), 1 + pick(2, 40), 1 + pick(3, 6));
        let scale = [1e-3, 1.0, 1e3][pick(4, 3)];
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![m, k]).unwrap();
        let w = g
            .constant("w", vec![k, n], values(k * n, seed + 1, scale))
            .unwrap();
        let mut cur = g.node("h", Op::MatMul, &[x, w]).unwrap();
        if pick(5, 2) == 0 {
            cur = g.node("s", Op::Sigmoid, &[cur]).unwrap();
        }
        if pick(6, 2) == 0 {
            let c = g.constant("c", vec![], vec![0.37]).unwrap();
            cur = g.node("a", Op::Add, &[cur, c]).unwrap();
        }
        if pick(7, 2) == 0 {
            let c = g.constant("c2", vec![], vec![-1.7]).unwrap();
            cur = g.node("p", Op::Mul, &[c, cur]).unwrap();
        }
        if pick(10, 2) == 0 {
            // A row constant on the left: the operand order is part of the result.
            let row = g
                .constant("row", vec![n], values(n, seed + 3, 1.0))
                .unwrap();
            cur = g.node("d", Op::Sub, &[row, cur]).unwrap();
        }
        if pick(11, 2) == 0 {
            let c = g.constant("c3", vec![], vec![2.5]).unwrap();
            cur = g.node("q", Op::Div, &[cur, c]).unwrap();
        }
        if pick(12, 2) == 0 {
            cur = g.node("n", Op::Neg, &[cur]).unwrap();
        }
        if pick(13, 2) == 0 {
            // Clamp from below by a row, then from above by a scalar (a Clip).
            let row = g.constant("lo", vec![n], values(n, seed + 5, 1.0)).unwrap();
            cur = g.node("hi", Op::Max, &[cur, row]).unwrap();
        }
        if pick(14, 2) == 0 {
            let c = g.constant("cap", vec![], vec![0.9]).unwrap();
            cur = g.node("lo2", Op::Min, &[c, cur]).unwrap();
        }
        if pick(15, 3) == 0 {
            cur = g
                .node("sm", Op::Softmax { axis: pick(16, 2) }, &[cur])
                .unwrap();
        }
        if pick(8, 2) == 0 {
            cur = g.node("r", Op::Relu, &[cur]).unwrap();
        }
        if pick(9, 2) == 0 {
            cur = g
                .node("t", Op::Transpose { perm: vec![1, 0] }, &[cur])
                .unwrap();
        }
        let graph = g.finish(&[cur]).unwrap();
        let input = Tensor::new(vec![m, k], values(m * k, seed + 2, scale)).unwrap();
        (graph, vec![input])
    }

    #[test]
    fn the_exact_result_is_inside_the_bound_for_300_random_graphs() {
        let mut widest = 0.0f64;
        for seed in 0..300 {
            let (graph, inputs) = random_case(seed);
            let out = analyze(&graph, &inputs).unwrap().remove(0);
            let want = exact(&graph, &inputs).remove(0);
            for (i, ((&v, &b), &x)) in out.values.iter().zip(&out.bounds).zip(&want).enumerate() {
                let off = (x - f64::from(v)).abs();
                assert!(
                    off <= b * (1.0 + 1e-12) + 1e-300,
                    "seed {seed} element {i}: |{x} - {v}| = {off} > bound {b}"
                );
                if b > 0.0 && b.is_finite() {
                    widest = widest.max(b / off.max(f64::MIN_POSITIVE));
                }
            }
        }
        assert!(widest > 0.0);
    }

    fn softmax_graph(axis: usize, shape: Vec<usize>) -> Graph {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", shape).unwrap();
        let y = g.node("y", Op::Softmax { axis }, &[x]).unwrap();
        g.finish(&[y]).unwrap()
    }

    #[test]
    fn the_softmax_bound_contains_the_exact_result_and_is_not_loose() {
        let mut widest = 0.0f64;
        for (case, n) in [1usize, 2, 3, 7, 17, 64].into_iter().enumerate() {
            for (s, scale) in [0.1f64, 1.0, 8.0, 30.0].into_iter().enumerate() {
                let seed = (case * 10 + s) as u64;
                let graph = softmax_graph(1, vec![3, n]);
                let input = Tensor::new(vec![3, n], values(3 * n, seed, scale)).unwrap();
                let out = analyze(&graph, std::slice::from_ref(&input))
                    .unwrap()
                    .remove(0);
                let want = exact(&graph, std::slice::from_ref(&input)).remove(0);
                for (i, ((&v, &b), &x)) in out.values.iter().zip(&out.bounds).zip(&want).enumerate()
                {
                    let off = (x - f64::from(v)).abs();
                    assert!(off <= b, "n {n} scale {scale} element {i}: {off} > {b}");
                    // Loose by a few thousand at most: the bound is a worst case, not a guess.
                    if v > 1e-30 {
                        assert!(
                            b <= 8e-5 * f64::from(v) + 1e-30,
                            "n {n} scale {scale}: {b} vs {v}"
                        );
                    }
                    widest = widest.max(off / f64::from(v).max(f64::MIN_POSITIVE));
                }
            }
        }
        assert!(widest > 0.0, "no rounding observed, the test cannot fail");
    }

    #[test]
    fn a_softmax_input_error_moves_the_output_by_at_most_half_of_it() {
        let input = Tensor::new(vec![1, 3], vec![0.5, -0.25, 1.5]).unwrap();
        // The point rule on its own: a given error on each input element.
        let values_in = [input.data()];
        let errs: [&[f64]; 1] = [&[0.1, 0.0, 0.3]];
        let out = kernels::apply(&Op::Softmax { axis: 1 }, &values_in, &[&[1, 3]]);
        let b = propagate(
            &Op::Softmax { axis: 1 },
            &values_in,
            &errs,
            &[&[1, 3]],
            &out,
        );
        // 0.3 / 2 is the whole input part; the own rounding adds about 1e-6 relative.
        for (&bound, &y) in b.iter().zip(&out) {
            assert!(
                bound >= 0.15 && bound < 0.15 + 1e-5 * f64::from(y).max(1e-3),
                "{bound}"
            );
        }
        // A zero input error leaves only the rounding part, below 2^-17 of the value here.
        let zero: [&[f64]; 1] = [&[0.0, 0.0, 0.0]];
        let b = propagate(
            &Op::Softmax { axis: 1 },
            &values_in,
            &zero,
            &[&[1, 3]],
            &out,
        );
        for (&bound, &y) in b.iter().zip(&out) {
            assert!(
                bound > 0.0 && bound < f64::from(y) * pow2(-17),
                "{bound} {y}"
            );
        }
    }

    #[test]
    fn the_softmax_relative_term_grows_with_the_row_and_the_spread_and_is_pinned() {
        let base = softmax_relative(1, 0.0);
        assert!(softmax_relative(2, 0.0) > base);
        assert!(softmax_relative(1, 1.0) > base);
        // 2 * 2^-22 + 2 * 2^-24 = 2.5 * 2^-22 = 5 * 2^-23, times 1 + 2^-19.
        let want = 5.0 * pow2(-23) * (1.0 + pow2(-19));
        assert!((base / want - 1.0).abs() < 1e-9, "{base} vs {want}");
        // The spread enters with 2^-24 per unit.
        let step = softmax_relative(1, 16.0) - base;
        assert!(
            (step / (16.0 * pow2(-24) * (1.0 + pow2(-19))) - 1.0).abs() < 1e-9,
            "{step}"
        );
    }

    #[test]
    fn the_softmax_absolute_term_is_one_spacing_per_element_and_one_more() {
        for n in [1usize, 2, 7, 64] {
            let want = (n as f64 + 1.0) * pow2(-149);
            let got = softmax_absolute(n);
            // The bound arithmetic rounds up, by one relative step at most.
            assert!(
                got >= want && got <= want * (1.0 + 4.0 * f64::EPSILON),
                "n {n}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn a_softmax_of_one_element_is_one_with_a_small_bound() {
        let graph = softmax_graph(0, vec![1]);
        let input = Tensor::new(vec![1], vec![123.0]).unwrap();
        let out = analyze(&graph, &[input]).unwrap().remove(0);
        assert_eq!(out.values, [1.0]);
        assert!(
            out.bounds[0] > 0.0 && out.bounds[0] < 1e-5,
            "{}",
            out.bounds[0]
        );
    }

    #[test]
    fn the_values_are_the_reference_backends_bits() {
        for seed in 0..100 {
            let (graph, inputs) = random_case(seed);
            let out = analyze(&graph, &inputs).unwrap().remove(0);
            let run = ReferenceBackend
                .compile(&graph)
                .unwrap()
                .run(&inputs)
                .unwrap();
            let bits = |d: &[f32]| d.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out.values), bits(run[0].data()), "seed {seed}");
        }
    }

    #[test]
    fn a_long_sum_is_bounded_but_the_bound_grows_with_k() {
        let bound_for = |k: usize| {
            let mut g = GraphBuilder::new(Limits::default());
            let x = g.input("x", vec![1, k]).unwrap();
            let w = g.constant("w", vec![k, 1], values(k, 9, 1.0)).unwrap();
            let y = g.node("y", Op::MatMul, &[x, w]).unwrap();
            let graph = g.finish(&[y]).unwrap();
            let input = Tensor::new(vec![1, k], values(k, 10, 1.0)).unwrap();
            let out = analyze(&graph, std::slice::from_ref(&input))
                .unwrap()
                .remove(0);
            let want = exact(&graph, std::slice::from_ref(&input)).remove(0)[0];
            assert!((want - f64::from(out.values[0])).abs() <= out.bounds[0]);
            out.bounds[0]
        };
        assert!(bound_for(1000) > bound_for(10) * 20.0);
    }

    /// Both operands of a `MatMul` carry a different bound in every element (each
    /// came from an `Add` of a different size), so a bound read from the wrong
    /// place changes the result. Compared with a plain replay of the formula.
    #[test]
    fn matmul_reads_each_operand_bound_from_its_own_element() {
        let (m, k, n) = (2, 3, 4);
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![m, k]).unwrap();
        let cx = g.constant("cx", vec![], vec![0.3]).unwrap();
        let a = g.node("a", Op::Add, &[x, cx]).unwrap();
        let w = g.input("w", vec![k, n]).unwrap();
        let cw = g.constant("cw", vec![], vec![0.7]).unwrap();
        let b = g.node("b", Op::Add, &[w, cw]).unwrap();
        let c = g.node("c", Op::MatMul, &[a, b]).unwrap();
        let graph = g.finish(&[a, b, c]).unwrap();
        let xs = Tensor::new(vec![m, k], vec![1.0, 100.0, 0.01, 7.0, 0.5, 3000.0]).unwrap();
        let ws = Tensor::new(
            vec![k, n],
            (0..k * n).map(|i| 10f32.powi(i as i32 % 5 - 2)).collect(),
        )
        .unwrap();
        let outs = analyze(&graph, &[xs, ws]).unwrap();
        let (av, ea) = (&outs[0].values, &outs[0].bounds);
        let (bv, eb) = (&outs[1].values, &outs[1].bounds);
        assert!(ea.windows(2).any(|p| p[0] != p[1]) && eb.windows(2).any(|p| p[0] != p[1]));
        for i in 0..m {
            for j in 0..n {
                let (mut acc, mut want) = (0.0f32, 0.0f64);
                for p in 0..k {
                    let (x, y) = (av[i * k + p], bv[p * n + j]);
                    let (ex, ey) = (ea[i * k + p], eb[p * n + j]);
                    acc = x.mul_add(y, acc);
                    want +=
                        f64::from(x.abs()) * ey + f64::from(y.abs()) * ex + ex * ey + half_ulp(acc);
                }
                let got = outs[2].bounds[i * n + j];
                assert!(got >= want, "[{i}][{j}] {got} < {want}");
                assert!(got <= want * (1.0 + 1e-12), "[{i}][{j}] {got} vs {want}");
            }
        }
    }

    #[test]
    fn transpose_and_reshape_move_each_bound_with_its_element() {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2, 3]).unwrap();
        let w = g.constant("w", vec![3, 3], values(9, 3, 1000.0)).unwrap();
        let m = g.node("m", Op::MatMul, &[x, w]).unwrap();
        let t = g
            .node("t", Op::Transpose { perm: vec![1, 0] }, &[m])
            .unwrap();
        let graph = g.finish(&[m, t]).unwrap();
        let input = Tensor::new(vec![2, 3], values(6, 4, 1000.0)).unwrap();
        let outs = analyze(&graph, &[input]).unwrap();
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(outs[0].bounds[i * 3 + j], outs[1].bounds[j * 2 + i]);
            }
        }
    }

    #[test]
    fn relu_keeps_the_bound_of_its_input() {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![4]).unwrap();
        let c = g.constant("c", vec![], vec![0.1]).unwrap();
        let a = g.node("a", Op::Add, &[x, c]).unwrap();
        let r = g.node("r", Op::Relu, &[a]).unwrap();
        let graph = g.finish(&[a, r]).unwrap();
        let input = Tensor::new(vec![4], vec![-3.0, -0.05, 0.05, 3.0]).unwrap();
        let outs = analyze(&graph, &[input]).unwrap();
        assert_eq!(outs[0].bounds, outs[1].bounds);
    }

    /// The claimed relative error of the own `sigmoid` holds on a dense sample of
    /// bit patterns (the exhaustive proof of its `exp` is in docs/claims.md).
    #[test]
    fn the_own_sigmoid_stays_within_the_relative_bound_on_a_dense_sample() {
        let mut worst = 0.0f64;
        let mut bits = 0u32;
        while bits < 0x7f80_0000 {
            for sign in [0u32, 0x8000_0000] {
                let x = f32::from_bits(bits | sign);
                let got = f64::from(crate::math::sigmoid(x));
                let exact = 1.0 / (1.0 + (-f64::from(x)).exp());
                if exact >= f64::from(f32::MIN_POSITIVE) {
                    worst = worst.max(((got - exact) / exact).abs());
                }
            }
            bits += 4099;
        }
        assert!(worst <= SIGMOID_RELATIVE, "worst relative error {worst}");
        assert!(
            worst > SIGMOID_RELATIVE / 64.0,
            "the bound is not absurdly loose: {worst}"
        );
    }

    #[test]
    fn the_sigmoid_constants_are_pinned() {
        assert_eq!(SIGMOID_RELATIVE, pow2(-22) * (1.0 + pow2(-20)));
        assert_eq!(SIGMOID_ABSOLUTE, pow2(-149));
        assert_eq!(SIGMOID_TINY_BOUND, pow2(-125));
        assert_eq!(SIGMOID_TINY_BELOW, -87.0);
    }

    /// The extra absolute term starts strictly below -87 and not at it.
    #[test]
    fn the_tiny_result_term_starts_just_below_minus_87() {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![2]).unwrap();
        let y = g.node("y", Op::Sigmoid, &[x]).unwrap();
        let graph = g.finish(&[y]).unwrap();
        let below = f32::from_bits((-87.0f32).to_bits() + 1);
        assert!(below < -87.0);
        let input = Tensor::new(vec![2], vec![-87.0, below]).unwrap();
        let out = analyze(&graph, &[input]).unwrap().remove(0);
        assert!(out.bounds[0] < 1e-40, "{}", out.bounds[0]);
        assert!(out.bounds[1] > 1e-38, "{}", out.bounds[1]);
    }

    #[test]
    fn a_very_negative_input_is_still_inside_the_bound() {
        let mut g = GraphBuilder::new(Limits::default());
        let x = g.input("x", vec![3]).unwrap();
        let y = g.node("y", Op::Sigmoid, &[x]).unwrap();
        let graph = g.finish(&[y]).unwrap();
        let input = Tensor::new(vec![3], vec![-100.0, -88.0, -87.5]).unwrap();
        let out = analyze(&graph, std::slice::from_ref(&input))
            .unwrap()
            .remove(0);
        let want = exact(&graph, std::slice::from_ref(&input)).remove(0);
        for (i, ((&w, &v), &b)) in want.iter().zip(&out.values).zip(&out.bounds).enumerate() {
            assert!((w - f64::from(v)).abs() <= b, "x index {i}");
        }
    }
}
