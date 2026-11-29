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

/// Central differences of `loss` around `x`, against `analytic`, every element.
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

#[test]
fn rms_norm_matches_a_worked_row_and_its_gradient() {
    // x = [3, 4]: mean square 12.5, rms = sqrt(12.5 + eps).
    let (y, inv) = rms_norm_forward(&[3.0, 4.0], &[1.0, 2.0], 0.0, 1).expect("forward");
    let r = 12.5f64.sqrt();
    assert!((f64::from(y[0]) - 3.0 / r).abs() < 1e-6 && (f64::from(y[1]) - 8.0 / r).abs() < 1e-6);
    assert!((f64::from(inv[0]) - 1.0 / r).abs() < 1e-6);

    let mut rng = Rng(5);
    let (tokens, d) = (3, 8);
    let x = rng.vec(tokens * d);
    let w = rng.vec(d);
    let c = rng.vec(tokens * d);
    let (_, inv) = rms_norm_forward(&x, &w, 1e-6, tokens).expect("forward");
    let dx = rms_norm_backward(&x, &w, &inv, &c, tokens).expect("backward");
    check_grad(
        &x,
        &dx,
        |x| dot(&rms_norm_forward(x, &w, 1e-6, tokens).expect("f").0, &c),
        "rms dx",
    );
}

#[test]
fn gelu_tanh_matches_reference_values() {
    for (x, want) in [
        (1.0f32, 0.841_191_990_608_276_8),
        (-1.0, -0.158_808_009_391_723_3),
        (2.0, 1.954_597_694_087_775),
        (0.0, 0.0),
    ] {
        assert!((f64::from(gelu_tanh(x)) - want).abs() < 1e-6, "gelu({x})");
    }
}

#[test]
fn geglu_gradients_check() {
    let mut rng = Rng(9);
    let n = 24;
    let (gate, up, c) = (rng.vec(n), rng.vec(n), rng.vec(n));
    let (dgate, dup) = geglu_backward(&gate, &up, &c).expect("backward");
    check_grad(
        &gate,
        &dgate,
        |g| dot(&geglu_forward(g, &up).expect("f"), &c),
        "geglu dgate",
    );
    check_grad(
        &up,
        &dup,
        |u| dot(&geglu_forward(&gate, u).expect("f"), &c),
        "geglu dup",
    );
}

#[test]
fn softcap_is_bounded_and_its_gradient_checks() {
    let y = softcap_forward(&[45.0, 0.0, -1e6], 30.0).expect("forward");
    assert!((f64::from(y[0]) - 27.154_447_609_345_993).abs() < 1e-4);
    assert_eq!(y[1], 0.0);
    assert!((y[2] + 30.0).abs() < 1e-4, "bounded by the cap");
    let mut rng = Rng(11);
    let z: Vec<f32> = rng.vec(16).iter().map(|v| v * 60.0).collect();
    let c = rng.vec(16);
    let dz = softcap_backward(&z, 30.0, &c).expect("backward");
    check_grad(
        &z,
        &dz,
        |z| dot(&softcap_forward(z, 30.0).expect("f"), &c),
        "softcap dz",
    );
    assert!(
        softcap_forward(&[1.0], 0.0).is_err(),
        "cap must be positive"
    );
}

#[test]
fn cross_entropy_is_stable_and_its_gradient_checks() {
    // Uniform logits: loss = ln(V); the gradient is softmax minus one-hot and sums to zero.
    let (loss, dz) = cross_entropy_row(&[0.0; 4], 2).expect("row");
    assert!((loss - 4f64.ln()).abs() < 1e-9);
    assert!((dz.iter().map(|v| f64::from(*v)).sum::<f64>()).abs() < 1e-6);
    assert!((f64::from(dz[2]) + 0.75).abs() < 1e-6);
    // Large logits do not overflow.
    let (loss, dz) = cross_entropy_row(&[1e4, 0.0, -1e4], 0).expect("row");
    assert!(loss.is_finite() && loss.abs() < 1e-6, "{loss}");
    assert!(dz.iter().all(|v| v.is_finite()));
    let mut rng = Rng(13);
    let z: Vec<f32> = rng.vec(32).iter().map(|v| v * 4.0).collect();
    let (_, dz) = cross_entropy_row(&z, 17).expect("row");
    check_grad(
        &z,
        &dz,
        |z| cross_entropy_row(z, 17).expect("row").0,
        "ce dz",
    );
    assert!(cross_entropy_row(&z, 32).is_err(), "target out of range");
    assert!(cross_entropy_row(&[], 0).is_err(), "empty row");
    assert!(matches!(
        cross_entropy_row(&[f32::NAN, 0.0], 0),
        Err(EngineError::NonFinite(_))
    ));
}

#[test]
fn shapes_are_checked() {
    assert!(rms_norm_forward(&[1.0; 7], &[1.0; 4], 1e-6, 2).is_err());
    assert!(
        rms_norm_forward(&[1.0; 8], &[1.0; 4], -1.0, 2).is_err(),
        "negative eps"
    );
    assert!(rms_norm_backward(&[1.0; 8], &[1.0; 4], &[1.0; 1], &[0.0; 8], 2).is_err());
    assert!(geglu_forward(&[1.0; 3], &[1.0; 4]).is_err());
    assert!(geglu_backward(&[1.0; 4], &[1.0; 4], &[1.0; 3]).is_err());
    assert!(softcap_backward(&[1.0; 2], 30.0, &[1.0; 3]).is_err());
}
