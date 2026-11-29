use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) % 2048) as f32 / 1024.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn check_grad(x: &[f32], analytic: &[f32], loss: impl Fn(&[f32]) -> f64, what: &str) {
    let h = 1e-3f32;
    for i in 0..x.len() {
        let (mut p, mut m) = (x.to_vec(), x.to_vec());
        p[i] += h;
        m[i] -= h;
        let n = (loss(&p) - loss(&m)) / (2.0 * f64::from(h));
        assert!(
            (f64::from(analytic[i]) - n).abs() < 2e-3 * (1.0 + n.abs()),
            "{what}[{i}]: analytic {} vs finite difference {n}",
            analytic[i]
        );
    }
}

fn dot(a: &[f32], c: &[f32]) -> f64 {
    a.iter()
        .zip(c)
        .map(|(a, c)| f64::from(*a) * f64::from(*c))
        .sum()
}

fn shape(window: Option<usize>) -> AttnShape {
    AttnShape {
        tokens: 5,
        n_head: 4,
        n_kv: 2,
        head_dim: 6,
        scale: 0.4,
        window,
    }
}

#[test]
fn one_token_attends_to_itself() {
    let s = AttnShape {
        tokens: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 2,
        scale: 1.0,
        window: None,
    };
    let out = attention_forward(&[3.0, -1.0], &[0.5, 0.5], &[7.0, 9.0], &s)
        .expect("forward")
        .0;
    assert_eq!(out, vec![7.0, 9.0]);
}

#[test]
fn zero_queries_average_the_visible_values_causally_and_in_the_window() {
    let s = AttnShape {
        tokens: 3,
        n_head: 1,
        n_kv: 1,
        head_dim: 1,
        scale: 1.0,
        window: None,
    };
    let (out, _) =
        attention_forward(&[0.0; 3], &[1.0, 2.0, 3.0], &[10.0, 20.0, 60.0], &s).expect("f");
    assert_eq!(
        out,
        vec![10.0, 15.0, 30.0],
        "token i sees tokens 0..=i only"
    );
    let w = AttnShape {
        window: Some(2),
        ..s
    };
    let (out, _) =
        attention_forward(&[0.0; 3], &[1.0, 2.0, 3.0], &[10.0, 20.0, 60.0], &w).expect("f");
    assert_eq!(
        out,
        vec![10.0, 15.0, 40.0],
        "a window of 2 sees itself and one back"
    );
}

#[test]
fn grouped_query_heads_share_their_kv_head() {
    let s = shape(None);
    let mut rng = Rng(3);
    let q = rng.vec(s.tokens * s.n_head * s.head_dim);
    let k = rng.vec(s.tokens * s.n_kv * s.head_dim);
    let v = rng.vec(s.tokens * s.n_kv * s.head_dim);
    let (out, _) = attention_forward(&q, &k, &v, &s).expect("f");
    // Heads 0 and 1 read kv head 0; with the same query they give the same output.
    let mut q2 = q.clone();
    for t in 0..s.tokens {
        let base = t * s.n_head * s.head_dim;
        for i in 0..s.head_dim {
            q2[base + s.head_dim + i] = q2[base + i];
        }
    }
    let (out2, _) = attention_forward(&q2, &k, &v, &s).expect("f");
    for t in 0..s.tokens {
        let base = t * s.n_head * s.head_dim;
        assert_eq!(
            out2[base..base + s.head_dim],
            out2[base + s.head_dim..base + 2 * s.head_dim]
        );
    }
    assert_eq!(
        out[..s.head_dim],
        out2[..s.head_dim],
        "head 0 itself is unchanged"
    );
}

#[test]
fn attention_gradients_check_for_global_and_sliding_heads() {
    for window in [None, Some(2)] {
        let s = shape(window);
        let mut rng = Rng(17);
        let q = rng.vec(s.tokens * s.n_head * s.head_dim);
        let k = rng.vec(s.tokens * s.n_kv * s.head_dim);
        let v = rng.vec(s.tokens * s.n_kv * s.head_dim);
        let c = rng.vec(q.len());
        let (_, probs) = attention_forward(&q, &k, &v, &s).expect("f");
        let (dq, dk, dv) = attention_backward(&q, &k, &v, &probs, &c, &s).expect("b");
        let f = |q: &[f32], k: &[f32], v: &[f32]| {
            dot(&attention_forward(q, k, v, &s).expect("f").0, &c)
        };
        check_grad(&q, &dq, |x| f(x, &k, &v), "dq");
        check_grad(&k, &dk, |x| f(&q, x, &v), "dk");
        check_grad(&v, &dv, |x| f(&q, &k, x), "dv");
    }
}

#[test]
fn rope_is_a_rotation_identity_at_zero_and_its_backward_checks() {
    let (tokens, heads, d) = (3usize, 2usize, 8usize);
    let mut rng = Rng(23);
    let x = rng.vec(tokens * heads * d);
    let y = rope_forward(&x, tokens, heads, d, 10_000.0, 0).expect("rope");
    assert_eq!(y[..heads * d], x[..heads * d], "position 0 is unrotated");
    for r in 0..tokens * heads {
        let n = |v: &[f32]| {
            v[r * d..(r + 1) * d]
                .iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
        };
        assert!((n(&x) - n(&y)).abs() < 1e-5, "a rotation keeps the length");
    }
    let c = rng.vec(x.len());
    let dx = rope_backward(&c, tokens, heads, d, 10_000.0, 0).expect("back");
    check_grad(
        &x,
        &dx,
        |x| {
            dot(
                &rope_forward(x, tokens, heads, d, 10_000.0, 0).expect("f"),
                &c,
            )
        },
        "rope dx",
    );
    // The first position offset moves every rotation: position p of a slice that starts at 2.
    let shifted = rope_forward(&x, tokens, heads, d, 10_000.0, 2).expect("rope");
    assert_ne!(shifted[..heads * d], x[..heads * d]);
}

#[test]
fn shapes_are_checked() {
    let s = shape(None);
    assert!(attention_forward(&[0.0; 3], &[0.0; 3], &[0.0; 3], &s).is_err());
    let bad = AttnShape { n_kv: 3, ..s };
    assert!(
        attention_forward(&[0.0; 120], &[0.0; 90], &[0.0; 90], &bad).is_err(),
        "heads not a multiple of kv heads"
    );
    let zero = AttnShape {
        window: Some(0),
        ..s
    };
    assert!(
        attention_forward(&[0.0; 120], &[0.0; 60], &[0.0; 60], &zero).is_err(),
        "a window of 0 sees nothing"
    );
    assert!(
        rope_forward(&[0.0; 10], 1, 2, 5, 10_000.0, 0).is_err(),
        "odd head dim"
    );
}
