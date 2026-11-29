//! AdamW over the LoRA tensors, the round-seeded start for a zero `lora_a`, and the run deadline
//! (L8-WP23b2, ADR-L8-WP23 addendum 1).
//!
//! **AdamW** with decoupled weight decay (Loshchilov and Hutter), per element in `f64`:
//!
//! ```text
//! m <- b1 m + (1 - b1) g          v <- b2 v + (1 - b2) g^2
//! m^ = m / (1 - b1^t)             v^ = v / (1 - b2^t)
//! p <- p - lr (m^ / (sqrt(v^) + eps) + wd p)
//! ```
//!
//! A gradient with a NaN or an infinity, or of the wrong length, is refused before anything
//! moves: no parameter, no moment and no step count changes, so the trainer stops with a reason
//! instead of writing a poisoned adapter.
//!
//! **The start.** A round's start adapter carries the values every member trains from. The one
//! case that cannot train is a fresh adapter: `lora_a` and `lora_b` both all zeros, so no
//! gradient reaches either. Only then is `A` filled from the round id, Kaiming-uniform with
//! bound `1 / sqrt(cols)` as LoRA's reference implementation starts it, per layer; `B` is never
//! touched, so the adapted layer still starts equal to the base. Every member of a round fills
//! the same values, and a run is bit-identical on one machine (`deterministic_with_round_seed`).
//!
//! **The deadline** is checked between steps; the trainer stops with [`EngineError::Timeout`]
//! and writes nothing, and the worker declines the lease (its own timeout is the hard stop).

use std::time::{Duration, Instant};

use crate::engine::lora::EngineError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl AdamWConfig {
    fn problem(&self) -> Option<&'static str> {
        let finite = [self.lr, self.beta1, self.beta2, self.eps, self.weight_decay]
            .iter()
            .all(|v| v.is_finite());
        if !finite {
            return Some("AdamW settings must be finite numbers");
        }
        if self.lr <= 0.0 {
            return Some("the learning rate must be above 0");
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Some("the AdamW betas must be in [0, 1)");
        }
        if self.eps <= 0.0 {
            return Some("AdamW epsilon must be above 0");
        }
        if self.weight_decay < 0.0 {
            return Some("weight decay cannot be negative");
        }
        None
    }
}

/// AdamW state for one tensor.
pub struct AdamW {
    cfg: AdamWConfig,
    t: u64,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamW {
    pub fn new(n: usize, cfg: AdamWConfig) -> Result<Self, EngineError> {
        if let Some(p) = cfg.problem() {
            return Err(EngineError::Shape(p.into()));
        }
        Ok(Self {
            cfg,
            t: 0,
            m: vec![0.0; n],
            v: vec![0.0; n],
        })
    }

    /// Steps taken so far.
    pub fn steps(&self) -> u64 {
        self.t
    }

    /// One update of `params` from `grads`. Refuses, changing nothing, on a length mismatch or a
    /// non-finite gradient.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), EngineError> {
        if params.len() != self.m.len() || grads.len() != self.m.len() {
            return Err(EngineError::Shape(format!(
                "AdamW holds {} values, got {} parameters and {} gradients",
                self.m.len(),
                params.len(),
                grads.len()
            )));
        }
        if grads.iter().any(|g| !g.is_finite()) {
            return Err(EngineError::NonFinite("a gradient"));
        }
        let c = self.cfg;
        let t = self.t + 1;
        let exp = i32::try_from(t).unwrap_or(i32::MAX);
        let bc1 = 1.0 - c.beta1.powi(exp);
        let bc2 = 1.0 - c.beta2.powi(exp);
        for ((p, g), (m, v)) in params
            .iter_mut()
            .zip(grads)
            .zip(self.m.iter_mut().zip(self.v.iter_mut()))
        {
            let g = f64::from(*g);
            *m = c.beta1 * *m + (1.0 - c.beta1) * g;
            *v = c.beta2 * *v + (1.0 - c.beta2) * g * g;
            let update = (*m / bc1) / ((*v / bc2).sqrt() + c.eps) + c.weight_decay * f64::from(*p);
            *p = (f64::from(*p) - c.lr * update) as f32;
        }
        self.t = t;
        Ok(())
    }
}

/// SplitMix64: a small, fixed, well-mixed stream (no dependency, same on every platform).
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// When the adapter is fresh (every value of `a`, `rank x cols`, and of `b` is zero), fill `a`
/// from `round_id` and `layer`, uniform in `(-1/sqrt(cols), 1/sqrt(cols))`, and return true.
/// Otherwise (a trained `a`, or a zero `a` beside a trained `b`, which is the start adapter's own
/// state) leave it exactly as it is and return false. `b` is only read.
pub fn seed_lora_a_if_zero(
    a: &mut [f32],
    b: &[f32],
    round_id: &[u8; 32],
    layer: u32,
    rank: usize,
    cols: usize,
) -> bool {
    if cols == 0
        || a.len() != rank.saturating_mul(cols)
        || a.iter().any(|v| *v != 0.0)
        || b.iter().any(|v| *v != 0.0)
    {
        return false;
    }
    let mut state = u64::from(layer).wrapping_mul(0xd1b5_4a32_d192_ed03);
    for chunk in round_id.chunks_exact(8) {
        let mut w = [0u8; 8];
        w.copy_from_slice(chunk);
        state ^= u64::from_le_bytes(w);
        splitmix(&mut state);
    }
    let bound = 1.0 / (cols as f64).sqrt();
    for v in a.iter_mut() {
        // 24 random bits to a value in [0, 1), then to (-bound, bound).
        let u = (splitmix(&mut state) >> 40) as f64 / f64::from(1u32 << 24);
        *v = ((2.0 * u - 1.0) * bound) as f32;
    }
    true
}

/// When the run must stop.
pub struct Deadline {
    end: Option<Instant>,
}

impl Deadline {
    /// `d` from now. A duration past what the clock can represent never ends.
    pub fn after(d: Duration) -> Self {
        Self {
            end: Instant::now().checked_add(d),
        }
    }

    /// [`EngineError::Timeout`] once the deadline has passed (a zero duration has already).
    pub fn check(&self) -> Result<(), EngineError> {
        match self.end {
            Some(end) if Instant::now() >= end => Err(EngineError::Timeout),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    include!("optim_tests.rs");
}
