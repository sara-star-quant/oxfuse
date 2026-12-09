//! `oxfuse conform`: another runtime's outputs against the enclosure of the graph.
//!
//! The enclosure (see `oxfuse_runtime::analyze_box`) contains the exact real result and the
//! reference float32 result of every element for every input in the box. Each element of the
//! outputs file is then **inside** it, **outside** it, or **unresolved**. Outside means "not
//! explained by the reference rounding model": a runtime that sums in another order has its
//! own rounding error and can leave the enclosure without being wrong in any other sense.
//! There is no tolerance anywhere.

use crate::commands::{Dims, boxes_of, load_and_bind};
use crate::compare::load_outputs;
use crate::slice::slice;
use crate::{CliError, RunFailure};
use oxfuse_runtime::{Backend, ReferenceBackend, Tensor};
use std::collections::BTreeMap;
use std::path::Path;

/// What one element of the outputs file is against its enclosure.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Judgement {
    Inside,
    Outside,
    Unresolved,
}

/// `lo` and `hi` may be infinite (unbounded). A value outside a finite end is outside, whatever
/// the other end is. A value that is not a finite number, or one inside an enclosure that is
/// unbounded on a side, is unresolved: neither is ever a pass.
pub(crate) fn judge(value: f32, lo: f64, hi: f64) -> Judgement {
    if !value.is_finite() {
        return Judgement::Unresolved;
    }
    let v = f64::from(value);
    if v < lo || v > hi {
        Judgement::Outside
    } else if lo == f64::NEG_INFINITY || hi == f64::INFINITY {
        Judgement::Unresolved
    } else {
        Judgement::Inside
    }
}

/// How far the enclosure reaches from the reference value, to its farther end, over the size of
/// that value. `None` for a reference of exactly zero, which has no scale, and for an unbounded
/// enclosure, which `judge` handles.
fn reach_over_value(reference: f32, lo: f64, hi: f64) -> Option<f64> {
    let r = f64::from(reference);
    let ratio = (hi - r).max(r - lo) / r.abs();
    (reference != 0.0 && ratio.is_finite()).then_some(ratio)
}

/// At 1 the enclosure admits a value as far from the reference as zero is, so being inside it
/// confirms nothing. Every enclosure of a nonzero value that contains zero gets here.
fn too_wide(reach: f64) -> bool {
    reach >= 1.0
}

/// The median (upper of the two for an even count) and the largest of the ratios.
fn median_and_max(mut ratios: Vec<f64>) -> Option<(f64, f64)> {
    ratios.sort_by(f64::total_cmp);
    Some((*ratios.get(ratios.len() / 2)?, *ratios.last()?))
}

/// Every input is a point, whether the file gave values or a box with equal ends.
fn is_point(los: &[Tensor], his: &[Tensor]) -> bool {
    los.iter().zip(his).all(|(lo, hi)| {
        lo.data()
            .iter()
            .zip(hi.data())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

/// The verdict of a whole run: any outside element decides it, then any unresolved one.
fn overall(outside: usize, unresolved: usize) -> &'static str {
    if outside > 0 {
        "outside"
    } else if unresolved > 0 {
        "unresolved"
    } else {
        "inside"
    }
}

fn reason(text: String) -> CliError {
    CliError::ConformOutputs { reason: text }
}

/// Checks `outputs_path` (the JSON `run` prints) against the graph over the inputs (points or
/// boxes). With `trace_path` (the same format, holding intermediate values) each traced value is
/// also judged from the traced values before it, so the first wrong step stands out. The report
/// goes to stdout; anything but an overall `inside` is a failure that carries the report.
// A failure carries its error and the report to show with it, once per run.
#[allow(clippy::result_large_err)]
pub fn conform(
    outputs_path: &Path,
    graph_path: &Path,
    inputs_path: Option<&Path>,
    dims: &Dims,
    trace_path: Option<&Path>,
) -> Result<String, RunFailure> {
    let run = || -> Result<(String, &'static str), CliError> {
        let given = load_outputs(outputs_path)?;
        let (graph, bound) = load_and_bind(graph_path, inputs_path, dims)?;
        let (mut los, mut his) = boxes_of(bound);
        let traced = match trace_path {
            Some(path) => load_outputs(path)?,
            None => BTreeMap::new(),
        };
        let (graph, steps) = if traced.is_empty() {
            (graph, Vec::new())
        } else {
            let mut tensors = BTreeMap::new();
            for (name, file) in &traced {
                let tensor = Tensor::new(file.shape.clone(), file.values.clone())
                    .map_err(|e| reason(format!("trace value `{name}`: {e}")))?;
                tensors.insert(name.clone(), tensor);
            }
            let sliced = slice(&graph, &tensors)?;
            for extra in sliced.extra_inputs {
                los.push(extra.clone());
                his.push(extra);
            }
            (sliced.graph, sliced.steps)
        };
        let enclosures = oxfuse_runtime::analyze_box(&graph, &los, &his)?;
        // For a point there is one reference result to hold the enclosure's width against.
        let reference = if is_point(&los, &his) {
            Some(ReferenceBackend.compile(&graph)?.run(&los)?)
        } else {
            None
        };
        if let Some(extra) = given
            .keys()
            .find(|name| !enclosures.iter().any(|e| &e.name == *name))
        {
            return Err(reason(format!(
                "output `{extra}` is not an output of the graph"
            )));
        }
        let mut report = String::new();
        let (mut outside, mut unresolved) = (0usize, 0usize);
        let mut first_outside_step = None;
        let first_step = enclosures.len().saturating_sub(steps.len());
        for (index, e) in enclosures.iter().enumerate() {
            let step = index.checked_sub(first_step).and_then(|at| steps.get(at));
            let label = match step {
                Some(step) => format!("step {} ({})", step.name, step.op),
                None => e.name.clone(),
            };
            let reference = reference
                .as_ref()
                .and_then(|outputs| outputs.get(index))
                .map(Tensor::data);
            let got = match step {
                Some(step) => traced.get(&step.name),
                None => given.get(&e.name),
            }
            .ok_or_else(|| {
                reason(format!(
                    "output `{}` is missing from the outputs file",
                    e.name
                ))
            })?;
            if got.shape != e.shape {
                return Err(reason(format!(
                    "output `{}` has shape {:?} in the outputs file and {:?} in the graph",
                    label, got.shape, e.shape
                )));
            }
            let (mut inside_n, mut outside_n, mut unresolved_n) = (0usize, 0usize, 0usize);
            let mut first = None;
            let mut ratios = Vec::new();
            for (i, &value) in got.values.iter().enumerate() {
                let mut judgement = judge(value, e.lo[i], e.hi[i]);
                let reach = reference
                    .and_then(|data| data.get(i))
                    .and_then(|&r| reach_over_value(r, e.lo[i], e.hi[i]));
                if let Some(reach) = reach {
                    ratios.push(reach);
                    if judgement == Judgement::Inside && too_wide(reach) {
                        judgement = Judgement::Unresolved;
                    }
                }
                match judgement {
                    Judgement::Inside => inside_n += 1,
                    Judgement::Outside => {
                        outside_n += 1;
                        first.get_or_insert(i);
                    }
                    Judgement::Unresolved => unresolved_n += 1,
                }
            }
            report.push_str(&format!(
                "{}: {inside_n} of {} inside, {outside_n} outside, {unresolved_n} unresolved",
                label,
                got.values.len()
            ));
            if let Some(i) = first {
                report.push_str(&format!(
                    "; first outside at index {i}: {} is not in [{}, {}]",
                    got.values[i], e.lo[i], e.hi[i]
                ));
            }
            report.push('\n');
            if let Some((median, max)) = median_and_max(ratios) {
                report.push_str(&format!(
                    "{}: enclosure reach over value: median {median:.1e}, max {max:.1e}\n",
                    label
                ));
            }
            if let (Some(step), true, None) = (step, outside_n > 0, &first_outside_step) {
                first_outside_step = Some(format!("{} ({})", step.name, step.op));
            }
            outside += outside_n;
            unresolved += unresolved_n;
        }
        let verdict = overall(outside, unresolved);
        report.push_str(&format!("verdict: {verdict}\n"));
        if let Some(step) = first_outside_step {
            report.push_str(&format!("first outside step: {step}\n"));
        }
        Ok((report, verdict))
    };
    match run() {
        Ok((report, "inside")) => Ok(report),
        Ok((report, verdict)) => Err(RunFailure::with_stdout(
            CliError::ConformDiffers { verdict },
            report,
        )),
        Err(error) => Err(RunFailure::from(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reach_is_the_distance_to_the_farther_end_over_the_size_of_a_nonzero_reference() {
        assert_eq!(reach_over_value(4.0, 3.0, 5.0), Some(0.25));
        assert_eq!(reach_over_value(4.0, 3.0, 7.0), Some(0.75));
        assert_eq!(reach_over_value(4.0, 1.0, 5.0), Some(0.75));
        assert_eq!(reach_over_value(-4.0, -7.0, -3.0), Some(0.75));
        assert_eq!(reach_over_value(-4.0, -5.0, -1.0), Some(0.75));
        assert_eq!(reach_over_value(2.0, 2.0, 2.0), Some(0.0));
        assert_eq!(reach_over_value(0.0, -1.0, 1.0), None);
        assert_eq!(reach_over_value(-0.0, 0.0, 0.0), None);
        assert_eq!(reach_over_value(1.0, f64::NEG_INFINITY, 2.0), None);
    }

    #[test]
    fn a_reach_as_far_as_zero_is_too_wide() {
        assert!(!too_wide(1.0 - f64::EPSILON));
        assert!(too_wide(1.0));
        assert!(!too_wide(0.0));
    }

    #[test]
    fn the_spread_is_the_median_and_the_maximum() {
        assert_eq!(median_and_max(vec![]), None);
        assert_eq!(median_and_max(vec![5.0]), Some((5.0, 5.0)));
        assert_eq!(median_and_max(vec![3.0, 1.0, 2.0]), Some((2.0, 3.0)));
        assert_eq!(median_and_max(vec![4.0, 1.0, 3.0, 2.0]), Some((3.0, 4.0)));
    }

    #[test]
    fn a_point_has_equal_ends_bit_for_bit_in_every_input() {
        let t = |values: &[f32]| Tensor::new(vec![values.len()], values.to_vec()).unwrap();
        assert!(is_point(&[], &[]));
        assert!(is_point(&[t(&[1.0, 2.0])], &[t(&[1.0, 2.0])]));
        assert!(!is_point(&[t(&[1.0, 2.0])], &[t(&[1.0, 2.5])]));
        assert!(!is_point(&[t(&[1.0]), t(&[1.0])], &[t(&[1.0]), t(&[2.0])]));
        assert!(!is_point(&[t(&[-0.0])], &[t(&[0.0])]));
    }

    #[test]
    fn a_value_is_inside_exactly_when_it_is_between_finite_ends_inclusive() {
        assert_eq!(judge(1.0, 1.0, 2.0), Judgement::Inside);
        assert_eq!(judge(2.0, 1.0, 2.0), Judgement::Inside);
        assert_eq!(judge(1.5, 1.0, 2.0), Judgement::Inside);
        assert_eq!(judge(0.5, 1.0, 2.0), Judgement::Outside);
        assert_eq!(judge(2.5, 1.0, 2.0), Judgement::Outside);
        // One float32 step beyond each end.
        assert_eq!(
            judge(f32::from_bits(1.0f32.to_bits() - 1), 1.0, 2.0),
            Judgement::Outside
        );
        assert_eq!(
            judge(f32::from_bits(2.0f32.to_bits() + 1), 1.0, 2.0),
            Judgement::Outside
        );
        assert_eq!(judge(-1.5, -2.0, -1.0), Judgement::Inside);
        assert_eq!(judge(0.0, 0.0, 0.0), Judgement::Inside);
        assert_eq!(judge(-0.0, 0.0, 0.0), Judgement::Inside);
    }

    #[test]
    fn an_end_is_compared_in_float64_not_rounded_to_float32() {
        // 1 + 1e-9 is not a float32: a value of 1.0 is below the lower end by less than one step.
        assert_eq!(judge(1.0, 1.0 + 1e-9, 2.0), Judgement::Outside);
        assert_eq!(judge(2.0, 1.0, 2.0 - 1e-9), Judgement::Outside);
    }

    #[test]
    fn an_unbounded_side_is_never_a_pass_but_a_value_past_the_finite_end_is_outside() {
        let inf = f64::INFINITY;
        assert_eq!(judge(1.5, f64::NEG_INFINITY, inf), Judgement::Unresolved);
        assert_eq!(judge(1.5, 1.0, inf), Judgement::Unresolved);
        assert_eq!(judge(1.5, f64::NEG_INFINITY, 2.0), Judgement::Unresolved);
        assert_eq!(judge(0.5, 1.0, inf), Judgement::Outside);
        assert_eq!(judge(2.5, f64::NEG_INFINITY, 2.0), Judgement::Outside);
    }

    #[test]
    fn a_value_that_is_not_finite_is_unresolved_whatever_the_enclosure() {
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(judge(v, -1.0, 1.0), Judgement::Unresolved);
            assert_eq!(
                judge(v, f64::NEG_INFINITY, f64::INFINITY),
                Judgement::Unresolved
            );
        }
    }

    #[test]
    fn the_overall_verdict_is_outside_before_unresolved_before_inside() {
        assert_eq!(overall(0, 0), "inside");
        assert_eq!(overall(0, 3), "unresolved");
        assert_eq!(overall(2, 0), "outside");
        assert_eq!(overall(2, 3), "outside");
        assert_eq!(overall(1, 0), "outside");
    }
}
