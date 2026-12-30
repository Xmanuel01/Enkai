//! Tensor ops needed for transformer training (Nommo capability report gaps 7-10):
//! batched matmul, transpose/reshape gradients, causal and masked attention, and the
//! multi-threaded matmul kernel. Every result is checked against a naive Rust reference,
//! and every gradient against central finite differences of the Enkai forward pass.
use enkaic::compiler::compile_module;
use enkaic::parser::parse_module;
use enkairt::object::Obj;
use enkairt::{Value, VM};
use std::sync::{Mutex, OnceLock};

fn lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

fn run(source: &str) -> Value {
    let _guard = lock();
    let module = parse_module(&format!("import std::tensor\n{source}")).expect("parse");
    let program = compile_module(&module).expect("compile");
    VM::new(false, false, false, false)
        .run(&program)
        .unwrap_or_else(|e| panic!("run failed: {e}\n{source}"))
}

fn run_err(source: &str) -> String {
    let _guard = lock();
    let module = parse_module(&format!("import std::tensor\n{source}")).expect("parse");
    let program = compile_module(&module).expect("compile");
    VM::new(false, false, false, false)
        .run(&program)
        .expect_err("expected failure")
        .to_string()
}

fn floats(value: &Value) -> Vec<f64> {
    match value {
        Value::Obj(obj) => match obj.as_obj() {
            Obj::List(items) => items
                .borrow()
                .iter()
                .map(|v| match v {
                    Value::Float(f) => *f,
                    Value::Int(i) => *i as f64,
                    other => panic!("expected number, got {other:?}"),
                })
                .collect(),
            other => panic!("expected list, got {}", other.type_name()),
        },
        Value::Float(f) => vec![*f],
        other => panic!("expected list, got {other:?}"),
    }
}

fn lists(value: &Value) -> Vec<Vec<f64>> {
    match value {
        Value::Obj(obj) => match obj.as_obj() {
            Obj::List(items) => items.borrow().iter().map(floats).collect(),
            other => panic!("expected list, got {}", other.type_name()),
        },
        other => panic!("expected list, got {other:?}"),
    }
}

/// Deterministic test data with exactly representable values (multiples of 1/16).
fn data(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) % 33) as f64 - 16.0) / 16.0
        })
        .collect()
}

fn lit(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", items.join(", "))
}

fn shape(dims: &[usize]) -> String {
    let items: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
    format!("[{}]", items.join(", "))
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{what}[{i}]: got {a}, expected {e}"
        );
    }
}

/// Naive batched matmul reference; `None` batch stride means a shared rank-2 operand.
fn ref_matmul(
    a: &[f64],
    b: &[f64],
    batches: usize,
    (m, k, n): (usize, usize, usize),
    a_batched: bool,
    b_batched: bool,
) -> Vec<f64> {
    let mut out = vec![0.0; batches * m * n];
    for bi in 0..batches {
        let ao = if a_batched { bi * m * k } else { 0 };
        let bo = if b_batched { bi * k * n } else { 0 };
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[ao + i * k + p] * b[bo + p * n + j];
                }
                out[(bi * m + i) * n + j] = sum;
            }
        }
    }
    out
}

#[test]
fn batched_matmul_matches_reference_for_all_layouts() {
    let (m, k, n) = (3, 4, 2);
    for (a_shape, b_shape, batches, ab, bb) in [
        (vec![2, m, k], vec![2, k, n], 2, true, true),
        (vec![2, 2, m, k], vec![2, 2, k, n], 4, true, true),
        (vec![2, m, k], vec![k, n], 2, true, false),
        (vec![m, k], vec![2, k, n], 2, false, true),
        (vec![m, k], vec![k, n], 1, false, false),
    ] {
        let a = data(1, a_shape.iter().product());
        let b = data(2, b_shape.iter().product());
        let out = run(&format!(
            "let c := tensor.matmul(tensor.from_array({}, {}), tensor.from_array({}, {}))\n\
             return [tensor.to_array(c), tensor.shape(c)]\n",
            lit(&a),
            shape(&a_shape),
            lit(&b),
            shape(&b_shape)
        ));
        let parts = lists(&out);
        let expected = ref_matmul(&a, &b, batches, (m, k, n), ab, bb);
        assert_eq!(parts[0], expected, "values for {a_shape:?} @ {b_shape:?}");
        let mut expected_shape: Vec<f64> = if ab { &a_shape } else { &b_shape }
            [..if ab { a_shape.len() } else { b_shape.len() } - 2]
            .iter()
            .map(|d| *d as f64)
            .collect();
        expected_shape.extend([m as f64, n as f64]);
        assert_eq!(
            parts[1], expected_shape,
            "shape for {a_shape:?} @ {b_shape:?}"
        );
    }
}

#[test]
fn batched_matmul_rejects_mismatched_batches() {
    let err = run_err(&format!(
        "tensor.matmul(tensor.from_array({}, [2, 2, 3]), tensor.from_array({}, [3, 3, 2]))\n",
        lit(&[0.0; 12]),
        lit(&[0.0; 18])
    ));
    assert!(err.contains("batch dims must match"), "{err}");
}

#[test]
fn large_matmul_is_bit_identical_to_single_threaded_reference() {
    // 96x80x72 is above the threading threshold, so this exercises the threaded kernel;
    // each element keeps the ascending-k summation order, so results match exactly.
    let (m, k, n) = (96, 80, 72);
    let a = data(3, m * k);
    let b = data(4, k * n);
    let out = run(&format!(
        "return tensor.to_array(tensor.matmul(tensor.from_array({}, [{m}, {k}]), tensor.from_array({}, [{k}, {n}])))\n",
        lit(&a),
        lit(&b)
    ));
    assert_eq!(floats(&out), ref_matmul(&a, &b, 1, (m, k, n), false, false));
}

/// Runs `body` (which must define `loss`) and returns the gradients of the named
/// parameters, each declared with `requires_grad` from the given data and shape.
fn grads(params: &[(&str, &[f64], &[usize])], body: &str) -> Vec<Vec<f64>> {
    let mut src = String::new();
    for (name, values, dims) in params {
        src.push_str(&format!(
            "let {name} := tensor.requires_grad(tensor.from_array({}, {}))\n",
            lit(values),
            shape(dims)
        ));
    }
    src.push_str(body);
    src.push_str("tensor.backward(loss)\n");
    let names: Vec<String> = params
        .iter()
        .map(|(n, _, _)| format!("tensor.to_array(tensor.grad({n}))"))
        .collect();
    src.push_str(&format!("return [{}]\n", names.join(", ")));
    lists(&run(&src))
}

/// Value of `loss` for the given parameter data (no gradient tracking).
fn loss_value(params: &[(&str, Vec<f64>, &[usize])], body: &str) -> f64 {
    let mut src = String::new();
    for (name, values, dims) in params {
        src.push_str(&format!(
            "let {name} := tensor.from_array({}, {})\n",
            lit(values),
            shape(dims)
        ));
    }
    src.push_str(body);
    src.push_str("return tensor.get_flat(loss, 0)\n");
    match run(&src) {
        Value::Float(f) => f,
        other => panic!("expected Float loss, got {other:?}"),
    }
}

/// Checks analytic gradients against central differences (step 1e-5, float64).
fn check_grads(params: &[(&str, &[f64], &[usize])], body: &str) {
    let analytic = grads(params, body);
    let eps = 1e-5;
    for (pi, (name, values, _)) in params.iter().enumerate() {
        let mut numeric = Vec::with_capacity(values.len());
        for i in 0..values.len() {
            let eval = |delta: f64| {
                let perturbed: Vec<(&str, Vec<f64>, &[usize])> = params
                    .iter()
                    .enumerate()
                    .map(|(qi, (n, v, d))| {
                        let mut v = v.to_vec();
                        if qi == pi {
                            v[i] += delta;
                        }
                        (*n, v, *d)
                    })
                    .collect();
                loss_value(&perturbed, body)
            };
            numeric.push((eval(eps) - eval(-eps)) / (2.0 * eps));
        }
        assert_close(&analytic[pi], &numeric, 1e-6, &format!("d loss / d {name}"));
    }
}

/// Sum of all elements of a tensor of the given rank, as an Enkai expression.
fn total(expr: &str, rank: usize) -> String {
    let mut out = expr.to_string();
    for dim in (0..rank).rev() {
        out = format!("tensor.sum({out}, {dim}, false)");
    }
    out
}

#[test]
fn batched_matmul_gradients_match_finite_differences() {
    let a = data(5, 2 * 3 * 4);
    let b = data(6, 2 * 4 * 2);
    let w = data(7, 2 * 3 * 2);
    let body = format!(
        "let w := tensor.from_array({}, [2, 3, 2])\nlet loss := {}\n",
        lit(&w),
        total("tensor.mul(tensor.matmul(a, b), w)", 3)
    );
    check_grads(&[("a", &a, &[2, 3, 4]), ("b", &b, &[2, 4, 2])], &body);
}

#[test]
fn broadcast_matmul_gradient_sums_over_batches() {
    let a = data(8, 2 * 3 * 4);
    let b = data(9, 4 * 2);
    let w = data(10, 2 * 3 * 2);
    let body = format!(
        "let w := tensor.from_array({}, [2, 3, 2])\nlet loss := {}\n",
        lit(&w),
        total("tensor.mul(tensor.matmul(a, b), w)", 3)
    );
    check_grads(&[("a", &a, &[2, 3, 4]), ("b", &b, &[4, 2])], &body);
}

#[test]
fn transpose_and_reshape_pass_gradients() {
    let x = data(11, 2 * 3 * 4);
    let w = data(12, 4 * 3 * 2);
    let body = format!(
        "let w := tensor.from_array({}, [4, 3, 2])\n\
         let t := tensor.transpose(x, 0, 2)\n\
         let r := tensor.reshape(tensor.mul(t, w), [6, 4])\n\
         let loss := {}\n",
        lit(&w),
        total("tensor.mul(r, r)", 2)
    );
    check_grads(&[("x", &x, &[2, 3, 4])], &body);
}

#[test]
fn transpose_gives_k_gradient_in_attention_scores() {
    // q @ k^T through transpose + matmul, the pattern the capability report had to
    // replace with tensor.linear because transpose had no backward rule.
    let q = data(13, 3 * 4);
    let k = data(14, 3 * 4);
    let body = format!(
        "let s := tensor.softmax(tensor.matmul(q, tensor.transpose(k, 0, 1)), 1)\nlet loss := {}\n",
        total("tensor.mul(s, s)", 2)
    );
    check_grads(&[("q", &q, &[3, 4]), ("k", &k, &[3, 4])], &body);
}

/// Naive attention reference; `allowed(qi, ki)` hides keys when false.
fn ref_attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    (b, tq, tk, d, dv): (usize, usize, usize, usize, usize),
    allowed: impl Fn(usize, usize, usize) -> bool,
) -> Vec<f64> {
    let mut out = vec![0.0; b * tq * dv];
    for bi in 0..b {
        for qi in 0..tq {
            let scores: Vec<f64> = (0..tk)
                .map(|ki| {
                    if !allowed(bi, qi, ki) {
                        return f64::NEG_INFINITY;
                    }
                    (0..d)
                        .map(|di| q[(bi * tq + qi) * d + di] * k[(bi * tk + ki) * d + di])
                        .sum::<f64>()
                        / (d as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let denom: f64 = exps.iter().sum();
            for ki in 0..tk {
                for di in 0..dv {
                    out[(bi * tq + qi) * dv + di] += exps[ki] / denom * v[(bi * tk + ki) * dv + di];
                }
            }
        }
    }
    out
}

#[test]
fn causal_attention_matches_reference_including_kv_cache_offset() {
    for (tq, tk) in [(4, 4), (2, 5)] {
        let (b, d, dv) = (2, 3, 2);
        let q = data(15, b * tq * d);
        let k = data(16, b * tk * d);
        let v = data(17, b * tk * dv);
        let out = run(&format!(
            "return tensor.to_array(tensor.causal_attention(tensor.from_array({}, [{b}, {tq}, {d}]), tensor.from_array({}, [{b}, {tk}, {d}]), tensor.from_array({}, [{b}, {tk}, {dv}])))\n",
            lit(&q),
            lit(&k),
            lit(&v)
        ));
        let expected = ref_attention(&q, &k, &v, (b, tq, tk, d, dv), |_, qi, ki| {
            ki + tq <= qi + tk
        });
        assert_close(&floats(&out), &expected, 1e-12, "causal attention");
    }
}

#[test]
fn causal_attention_first_position_only_sees_itself() {
    let out = run(
        "let q := tensor.from_array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [1, 3, 2])\n\
         let v := tensor.from_array([7.0, 8.0, 100.0, 200.0, 300.0, 400.0], [1, 3, 2])\n\
         return tensor.to_array(tensor.causal_attention(q, q, v))\n",
    );
    assert_eq!(&floats(&out)[..2], &[7.0, 8.0]);
}

#[test]
fn masked_attention_supports_shared_and_per_batch_masks() {
    let (b, tq, tk, d, dv) = (2, 3, 4, 2, 3);
    let q = data(18, b * tq * d);
    let k = data(19, b * tk * d);
    let v = data(20, b * tk * dv);
    // Padding-style mask: batch 0 hides key 3, batch 1 hides keys 2 and 3.
    let visible = |bi: usize, _qi: usize, ki: usize| ki < if bi == 0 { 3 } else { 2 };
    let mut per_batch = Vec::new();
    for bi in 0..b {
        for qi in 0..tq {
            for ki in 0..tk {
                per_batch.push(if visible(bi, qi, ki) { 0.0 } else { -1.0e30 });
            }
        }
    }
    let shared: Vec<f64> = per_batch[..tq * tk].to_vec();
    let call = |mask: &[f64], mask_shape: &str| {
        floats(&run(&format!(
            "return tensor.to_array(tensor.masked_attention(tensor.from_array({}, [{b}, {tq}, {d}]), tensor.from_array({}, [{b}, {tk}, {d}]), tensor.from_array({}, [{b}, {tk}, {dv}]), tensor.from_array({}, {mask_shape})))\n",
            lit(&q),
            lit(&k),
            lit(&v),
            lit(mask)
        )))
    };
    let expected = ref_attention(&q, &k, &v, (b, tq, tk, d, dv), visible);
    assert_close(
        &call(&per_batch, &format!("[{b}, {tq}, {tk}]")),
        &expected,
        1e-12,
        "per-batch mask",
    );
    let expected_shared = ref_attention(&q, &k, &v, (b, tq, tk, d, dv), |_, qi, ki| {
        visible(0, qi, ki)
    });
    assert_close(
        &call(&shared, &format!("[{tq}, {tk}]")),
        &expected_shared,
        1e-12,
        "shared mask",
    );
}

#[test]
fn masked_attention_rejects_wrong_mask_shape() {
    let err = run_err(&format!(
        "let x := tensor.from_array({}, [1, 2, 2])\n\
             tensor.masked_attention(x, x, x, tensor.from_array({}, [3, 3]))\n",
        lit(&[0.0; 4]),
        lit(&[0.0; 9])
    ));
    assert!(err.contains("mask must be"), "{err}");
}

#[test]
fn causal_attention_gradients_match_finite_differences() {
    let (b, t, d) = (2, 3, 2);
    let q = data(21, b * t * d);
    let k = data(22, b * t * d);
    let v = data(23, b * t * d);
    let w = data(24, b * t * d);
    let body = format!(
        "let w := tensor.from_array({}, [{b}, {t}, {d}])\nlet loss := {}\n",
        lit(&w),
        total("tensor.mul(tensor.causal_attention(q, k, v), w)", 3)
    );
    check_grads(
        &[
            ("q", &q, &[b, t, d]),
            ("k", &k, &[b, t, d]),
            ("v", &v, &[b, t, d]),
        ],
        &body,
    );
}

#[test]
fn multi_head_rank4_masked_attention_gradients_match_finite_differences() {
    // [batch, heads, T, head_dim], the layout multi-head attention uses.
    let dims = [1usize, 2, 3, 2];
    let n: usize = dims.iter().product();
    let q = data(25, n);
    let k = data(26, n);
    let v = data(27, n);
    let w = data(28, n);
    let mask = [0.0, -1.0e30, -1.0e30, 0.0, 0.0, -1.0e30, 0.0, 0.0, 0.0];
    let body = format!(
        "let w := tensor.from_array({}, [1, 2, 3, 2])\n\
         let m := tensor.from_array({}, [3, 3])\n\
         let loss := {}\n",
        lit(&w),
        lit(&mask),
        total("tensor.mul(tensor.masked_attention(q, k, v, m), w)", 4)
    );
    check_grads(
        &[("q", &q, &dims), ("k", &k, &dims), ("v", &v, &dims)],
        &body,
    );
}

#[test]
fn plain_attention_still_matches_reference() {
    let (b, t, d) = (2, 3, 2);
    let q = data(29, b * t * d);
    let k = data(30, b * t * d);
    let v = data(31, b * t * d);
    let out = run(&format!(
        "return tensor.to_array(tensor.attention(tensor.from_array({}, [{b}, {t}, {d}]), tensor.from_array({}, [{b}, {t}, {d}]), tensor.from_array({}, [{b}, {t}, {d}])))\n",
        lit(&q),
        lit(&k),
        lit(&v)
    ));
    let expected = ref_attention(&q, &k, &v, (b, t, t, d, d), |_, _, _| true);
    assert_close(&floats(&out), &expected, 1e-12, "attention");
}
