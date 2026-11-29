use super::*;
use crate::engine::lora::{FrozenWeight, LoraLinear};
use crate::engine::quant::GGML_TYPE_F32;
use std::time::Duration;

fn cfg() -> AdamWConfig {
    AdamWConfig {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    }
}

/// Worked by hand (and in plain f64 Python) for one parameter, decoupled weight decay on the
/// value before the step: p <- p - lr * (m_hat / (sqrt(v_hat) + eps) + wd * p).
#[test]
fn adamw_matches_a_worked_example() {
    let mut opt = AdamW::new(1, cfg()).expect("optimizer");
    let mut p = [1.0f32];
    opt.step(&mut p, &[0.5]).expect("step 1");
    assert!((f64::from(p[0]) - 0.899_000_002).abs() < 1e-7, "{}", p[0]);
    opt.step(&mut p, &[-0.25]).expect("step 2");
    assert!(
        (f64::from(p[0]) - 0.871_467_298_705_846_4).abs() < 1e-6,
        "{}",
        p[0]
    );
    assert_eq!(opt.steps(), 2);
}

#[test]
fn adamw_refuses_bad_hyperparameters() {
    let bad = [
        AdamWConfig { lr: 0.0, ..cfg() },
        AdamWConfig {
            lr: f64::NAN,
            ..cfg()
        },
        AdamWConfig {
            beta1: 1.0,
            ..cfg()
        },
        AdamWConfig {
            beta2: -0.1,
            ..cfg()
        },
        AdamWConfig { eps: 0.0, ..cfg() },
        AdamWConfig {
            weight_decay: -1.0,
            ..cfg()
        },
    ];
    for c in bad {
        assert!(AdamW::new(4, c).is_err(), "{c:?}");
    }
}

/// A non-finite gradient stops the run before anything changes: no parameter and no moment moves,
/// so the trainer can stop with a reason instead of writing a poisoned adapter.
#[test]
fn a_non_finite_or_mismatched_gradient_changes_nothing() {
    let mut opt = AdamW::new(3, cfg()).expect("optimizer");
    let mut p = [1.0f32, 2.0, 3.0];
    for g in [[0.1, f32::NAN, 0.1], [0.1, f32::INFINITY, 0.1]] {
        assert!(matches!(
            opt.step(&mut p, &g),
            Err(EngineError::NonFinite(_))
        ));
    }
    assert!(opt.step(&mut p, &[0.1, 0.1]).is_err(), "short gradient");
    assert!(
        opt.step(&mut [1.0, 2.0], &[0.1, 0.1, 0.1]).is_err(),
        "short parameters"
    );
    assert_eq!(p, [1.0, 2.0, 3.0]);
    assert_eq!(opt.steps(), 0);
    opt.step(&mut p, &[0.1, 0.1, 0.1])
        .expect("a good step still works");
    assert_eq!(opt.steps(), 1);
}

#[test]
fn a_zero_lora_a_is_seeded_from_the_round_and_b_is_left_alone() {
    let round = [7u8; 32];
    let mut a = vec![0.0f32; 3 * 8];
    assert!(seed_lora_a_if_zero(&mut a, &[0.0; 6], &round, 0, 3, 8));
    assert!(a.iter().any(|v| *v != 0.0));
    let bound = 1.0 / (8f32).sqrt();
    assert!(
        a.iter().all(|v| v.abs() <= bound),
        "Kaiming-uniform bound 1/sqrt(cols)"
    );
    // Same round, same layer: the same values. Another layer or round: different ones.
    let mut again = vec![0.0f32; 24];
    seed_lora_a_if_zero(&mut again, &[0.0; 6], &round, 0, 3, 8);
    assert_eq!(a, again);
    let mut other_layer = vec![0.0f32; 24];
    seed_lora_a_if_zero(&mut other_layer, &[0.0; 6], &round, 1, 3, 8);
    assert_ne!(a, other_layer);
    let mut other_round = vec![0.0f32; 24];
    seed_lora_a_if_zero(&mut other_round, &[0.0; 6], &[8u8; 32], 0, 3, 8);
    assert_ne!(a, other_round);
    // A start adapter that already has values keeps them exactly.
    let mut trained = vec![0.25f32; 24];
    assert!(!seed_lora_a_if_zero(
        &mut trained,
        &[0.0; 6],
        &round,
        0,
        3,
        8
    ));
    assert!(trained.iter().all(|v| *v == 0.25));
}

/// A tiny run: one adapted layer over an F32 base, a squared-error loss, a few AdamW steps.
fn tiny_run(round: &[u8; 32], deadline: &Deadline) -> Result<(Vec<u32>, Vec<u32>), EngineError> {
    let (cols, rows, rank, tokens) = (8usize, 4usize, 2usize, 3usize);
    let base: Vec<u8> = (0..cols * rows)
        .flat_map(|i| ((i as f32 * 0.37).sin() * 0.5).to_le_bytes())
        .collect();
    let w = FrozenWeight::new(GGML_TYPE_F32, cols, rows, base).expect("base");
    let mut a = vec![0.0f32; rank * cols];
    seed_lora_a_if_zero(&mut a, &vec![0.0; rows * rank], round, 0, rank, cols);
    let mut l = LoraLinear::new(&w, a, vec![0.0; rows * rank], rank, 16.0)?;
    let x: Vec<f32> = (0..tokens * cols)
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();
    let target: Vec<f32> = (0..tokens * rows).map(|i| (i % 3) as f32 - 1.0).collect();
    let mut opt_a = AdamW::new(rank * cols, AdamWConfig { lr: 1e-2, ..cfg() })?;
    let mut opt_b = AdamW::new(rows * rank, AdamWConfig { lr: 1e-2, ..cfg() })?;
    for _ in 0..5 {
        deadline.check()?;
        let y = l.forward(&x, tokens)?;
        let dy: Vec<f32> = y.iter().zip(&target).map(|(y, t)| 2.0 * (y - t)).collect();
        let mut g = l.zero_grads();
        l.backward(&x, &dy, tokens, &mut g)?;
        let (pa, pb) = l.params_mut();
        opt_a.step(pa, &g.a)?;
        opt_b.step(pb, &g.b)?;
    }
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    Ok((bits(l.a()), bits(l.b())))
}

#[test]
fn deterministic_with_round_seed() {
    let far = Deadline::after(Duration::from_secs(3600));
    let one = tiny_run(&[3u8; 32], &far).expect("run");
    let two = tiny_run(&[3u8; 32], &far).expect("run");
    assert_eq!(one, two, "the same round trains to the same bits");
    assert!(
        one.1.iter().any(|b| *b != 0),
        "B moved off zero: the run trained"
    );
    let other = tiny_run(&[4u8; 32], &far).expect("run");
    assert_ne!(one, other, "another round starts from another A");
}

#[test]
fn respects_timeout() {
    let gone = Deadline::after(Duration::ZERO);
    assert!(matches!(
        tiny_run(&[3u8; 32], &gone),
        Err(EngineError::Timeout)
    ));
    assert!(Deadline::after(Duration::from_secs(60)).check().is_ok());
}

/// Only a fresh adapter (A and B both zero) is seeded: an A of zeros beside a trained B is the
/// start adapter's own state and is kept, so a member never trains from a start the round did not
/// publish.
#[test]
fn a_zero_a_beside_a_nonzero_b_is_kept() {
    let mut a = vec![0.0f32; 3 * 8];
    let b = vec![0.0f32, 0.5, 0.0, 0.0, 0.0, 0.0];
    assert!(!seed_lora_a_if_zero(&mut a, &b, &[7u8; 32], 0, 3, 8));
    assert!(a.iter().all(|v| *v == 0.0));
    let zero_b = vec![0.0f32; 6];
    assert!(seed_lora_a_if_zero(&mut a, &zero_b, &[7u8; 32], 0, 3, 8));
}
