//! Step-wise conformance: cut a graph at the values another runtime reported, so each of
//! those steps is judged from what that runtime had in hand, not from our own rounding of
//! everything before it. One wrong layer then shows up where it happens instead of
//! drowning in the enclosure of every layer after it.

use crate::CliError;
use oxfuse_core::{Graph, GraphBuilder, Limits, Source};
use oxfuse_runtime::Tensor;
use std::collections::{BTreeMap, HashSet};

/// One traced value, in execution order.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub name: String,
    pub op: &'static str,
}

pub(crate) struct Sliced {
    /// Inputs: those of the original graph, then one per traced value, in `steps` order.
    pub graph: Graph,
    pub extra_inputs: Vec<Tensor>,
    /// Outputs: those of the original graph, then one per step, in `steps` order.
    pub steps: Vec<Step>,
}

fn reason(text: String) -> CliError {
    CliError::ConformOutputs { reason: text }
}

/// The graph with every traced value read from its observed tensor. The original outputs and
/// each traced value are recomputed from the observed tensors of the traced values before them.
pub(crate) fn slice(graph: &Graph, traced: &BTreeMap<String, Tensor>) -> Result<Sliced, CliError> {
    let labels: Vec<String> = (0..graph.values().len())
        .map(|i| graph.label(oxfuse_core::ValueId(i as u32)))
        .collect();
    let mut taken: HashSet<String> = labels.iter().cloned().collect();
    // Traced values by position in the graph, which is execution order.
    let mut at: Vec<(usize, &Tensor)> = Vec::new();
    for (name, observed) in traced {
        let index = labels
            .iter()
            .position(|label| label == name)
            .ok_or_else(|| reason(format!("trace value `{name}` is not a value of the graph")))?;
        let value = &graph.values()[index];
        match &value.source {
            Source::Node { .. } => {}
            Source::Input => {
                return Err(reason(format!("trace value `{name}` is a graph input")));
            }
            Source::Constant(_) => {
                return Err(reason(format!("trace value `{name}` is a constant")));
            }
        }
        if observed.shape() != value.ty.shape.as_slice() {
            return Err(reason(format!(
                "trace value `{name}` has shape {:?} in the trace and {:?} in the graph",
                observed.shape(),
                value.ty.shape
            )));
        }
        at.push((index, observed));
    }
    at.sort_by_key(|(index, _)| *index);

    let mut b = GraphBuilder::new(Limits::default());
    // Original inputs first, so the caller binds them by position as before.
    let mut read = vec![None; graph.values().len()];
    for id in graph.inputs() {
        read[id.index()] = Some(b.input(&labels[id.index()], graph.value(*id).ty.shape.clone())?);
    }
    for (index, _) in &at {
        let mut name = format!("{}@trace", labels[*index]);
        while taken.contains(&name) {
            name.push('@');
        }
        taken.insert(name.clone());
        read[*index] = Some(b.input(&name, graph.values()[*index].ty.shape.clone())?);
    }
    let mut made = vec![None; graph.values().len()];
    for (index, value) in graph.values().iter().enumerate() {
        match &value.source {
            Source::Input => {}
            Source::Constant(data) => {
                read[index] = Some(b.constant_shared(
                    &labels[index],
                    value.ty.shape.clone(),
                    data.clone(),
                )?);
            }
            Source::Node { op, inputs } => {
                let args: Vec<_> = inputs.iter().filter_map(|id| read[id.index()]).collect();
                if args.len() != inputs.len() {
                    return Err(reason(format!(
                        "value `{}` reads a later value",
                        labels[index]
                    )));
                }
                let id = b.node(&labels[index], op.clone(), &args)?;
                made[index] = Some(id);
                if read[index].is_none() {
                    read[index] = Some(id);
                }
            }
        }
    }
    let mut outputs = Vec::new();
    for (name, id) in graph.output_names().iter().zip(graph.outputs()) {
        let new = made[id.index()].or(read[id.index()]);
        outputs.push((
            name.clone(),
            new.ok_or_else(|| reason(format!("output `{name}` is lost")))?,
        ));
    }
    let mut steps = Vec::new();
    let mut extra_inputs = Vec::new();
    for (index, observed) in &at {
        let Source::Node { op, .. } = &graph.values()[*index].source else {
            continue;
        };
        let new = made[*index].ok_or_else(|| reason("a traced value was not built".to_owned()))?;
        outputs.push((labels[*index].clone(), new));
        steps.push(Step {
            name: labels[*index].clone(),
            op: op.name(),
        });
        extra_inputs.push((*observed).clone());
    }
    Ok(Sliced {
        graph: b.finish_named(outputs)?,
        extra_inputs,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxfuse_core::Op;
    use oxfuse_runtime::{Backend, ReferenceBackend};

    fn t(shape: &[usize], values: &[f32]) -> Tensor {
        Tensor::new(shape.to_vec(), values.to_vec()).unwrap()
    }

    /// x[1,2] -> h = x @ w -> r = Relu(h) -> out = Relu(r), with w = [[1,0],[0,1]].
    fn chain(h_name: &str) -> Graph {
        chain_named(h_name, "r")
    }

    fn chain_named(h_name: &str, r_name: &str) -> Graph {
        let mut b = GraphBuilder::new(Limits::default());
        let x = b.input("x", vec![1, 2]).unwrap();
        let w = b
            .constant("w", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
            .unwrap();
        let h = b.node(h_name, Op::MatMul, &[x, w]).unwrap();
        let r = b.node(r_name, Op::Relu, &[h]).unwrap();
        let out = b.node("out", Op::Relu, &[r]).unwrap();
        b.finish(&[out]).unwrap()
    }

    fn run(sliced: &Sliced, x: &[f32]) -> Vec<Vec<f32>> {
        let mut inputs = vec![t(&[1, 2], x)];
        inputs.extend(sliced.extra_inputs.iter().cloned());
        ReferenceBackend
            .compile(&sliced.graph)
            .unwrap()
            .run(&inputs)
            .unwrap()
            .iter()
            .map(|o| o.data().to_vec())
            .collect()
    }

    fn trace(pairs: &[(&str, Tensor)]) -> BTreeMap<String, Tensor> {
        pairs
            .iter()
            .map(|(n, v)| ((*n).to_owned(), v.clone()))
            .collect()
    }

    #[test]
    fn an_empty_trace_changes_nothing() {
        let g = chain("h");
        let s = slice(&g, &BTreeMap::new()).unwrap();
        assert!(s.steps.is_empty() && s.extra_inputs.is_empty());
        assert_eq!(s.graph.output_names(), g.output_names());
        assert_eq!(s.graph.inputs().len(), 1);
        assert_eq!(run(&s, &[2.0, -3.0]), vec![vec![2.0, 0.0]]);
    }

    #[test]
    fn consumers_read_the_observed_value_and_the_step_is_recomputed_from_the_real_inputs() {
        let g = chain("h");
        let s = slice(&g, &trace(&[("h", t(&[1, 2], &[5.0, -7.0]))])).unwrap();
        assert_eq!(
            s.steps,
            vec![Step {
                name: "h".into(),
                op: "MatMul"
            }]
        );
        assert_eq!(s.graph.inputs().len(), 2);
        // outputs: out (from the observed h: relu(relu([5, -7]))), then step h (x @ w).
        assert_eq!(run(&s, &[2.0, -3.0]), vec![vec![5.0, 0.0], vec![2.0, -3.0]]);
    }

    #[test]
    fn a_value_consumed_twice_reads_the_observed_tensor_both_times() {
        let mut b = GraphBuilder::new(Limits::default());
        let x = b.input("x", vec![1, 2]).unwrap();
        let h = b.node("h", Op::Relu, &[x]).unwrap();
        let s = b.node("s", Op::Add, &[h, h]).unwrap();
        let g = b.finish(&[s]).unwrap();
        let sl = slice(&g, &trace(&[("h", t(&[1, 2], &[10.0, 20.0]))])).unwrap();
        let mut inputs = vec![t(&[1, 2], &[1.0, 2.0])];
        inputs.extend(sl.extra_inputs.iter().cloned());
        let out = ReferenceBackend
            .compile(&sl.graph)
            .unwrap()
            .run(&inputs)
            .unwrap();
        assert_eq!(out[0].data(), [20.0, 40.0]);
        assert_eq!(out[1].data(), [1.0, 2.0]);
    }

    #[test]
    fn a_traced_graph_output_is_judged_as_an_output_and_as_a_step() {
        let g = chain("h");
        let s = slice(&g, &trace(&[("out", t(&[1, 2], &[9.0, 9.0]))])).unwrap();
        assert_eq!(
            s.graph.output_names(),
            &["out".to_owned(), "out".to_owned()]
        );
        assert_eq!(s.steps[0].op, "Relu");
    }

    #[test]
    fn steps_come_in_execution_order_whatever_order_the_names_sort_in() {
        let g = chain("zz");
        let s = slice(
            &g,
            &trace(&[
                ("r", t(&[1, 2], &[1.0, 1.0])),
                ("zz", t(&[1, 2], &[1.0, 1.0])),
            ]),
        )
        .unwrap();
        let names: Vec<_> = s.steps.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["zz", "r"]);
    }

    #[test]
    fn what_cannot_be_traced_is_named() {
        let g = chain("h");
        let ok = t(&[1, 2], &[0.0, 0.0]);
        for (name, want) in [
            ("nope", "is not a value of the graph"),
            ("x", "is a graph input"),
            ("w", "is a constant"),
        ] {
            let tensor = if name == "w" {
                t(&[2, 2], &[0.0; 4])
            } else {
                ok.clone()
            };
            let e = slice(&g, &trace(&[(name, tensor)]))
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains(want) && e.contains(name), "{e}");
        }
        let e = slice(&g, &trace(&[("h", t(&[2, 1], &[0.0, 0.0]))]))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("has shape [2, 1] in the trace and [1, 2] in the graph"),
            "{e}"
        );
    }

    #[test]
    fn a_new_input_never_takes_a_name_the_graph_uses() {
        let g = chain_named("h", "h@trace");
        let s = slice(&g, &trace(&[("h", t(&[1, 2], &[0.0, 0.0]))])).unwrap();
        let names: Vec<_> = s
            .graph
            .inputs()
            .iter()
            .map(|id| s.graph.label(*id))
            .collect();
        assert_eq!(names, ["x", "h@trace@"]);
    }
}
