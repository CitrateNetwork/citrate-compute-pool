//! Causal self-attention with grouped KV heads and an optional sliding window, and rotary
//! position embedding, each with its backward (L8-WP23c1b, ADR-L8-WP23 addendum 1).
//!
//! Layouts are row-major per token: `q` is `tokens x n_head x head_dim`, `k` and `v` are
//! `tokens x n_kv x head_dim`. Query head `h` reads KV head `h / (n_head / n_kv)`, as llama.cpp
//! groups them. Token `i` attends to tokens `j <= i`, and with `window: Some(w)` only to
//! `i - j < w` (Gemma 4's sliding layers; its global layers have no window). The projections and
//! the LoRA on them are [`crate::engine::lora`]'s; Gemma 4's shared-KV layers reuse an earlier
//! layer's `k` and `v`, which the block wiring passes in (WP23c2).
//!
//! The forward keeps the attention probabilities (`tokens x n_head x tokens`, zero where masked)
//! for the backward:
//!
//! ```text
//! s_ij = scale q_i . k_j      p_i = softmax(s_i) over visible j     o_i = sum_j p_ij v_j
//! dv_j += p_ij do_i           dp_ij = do_i . v_j      ds_ij = p_ij (dp_ij - sum_j p_ij dp_ij)
//! dq_i += scale ds_ij k_j     dk_j += scale ds_ij q_i
//! ```
//!
//! **RoPE** rotates each head's pairs `(x_i, x_{i + d/2})` (the NeoX layout llama.cpp uses for
//! Gemma) by `pos * base^(-2i/d)`, with `pos = first_pos + token`. A rotation's backward is the
//! rotation by the opposite angle.

use crate::engine::lora::EngineError;

fn shape(msg: impl Into<String>) -> EngineError {
    EngineError::Shape(msg.into())
}

/// The geometry of one attention call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape {
    pub tokens: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub window: Option<usize>,
}

impl AttnShape {
    fn check(&self, q: usize, k: usize, v: usize) -> Result<(), EngineError> {
        let s = self;
        if s.tokens == 0 || s.n_head == 0 || s.n_kv == 0 || s.head_dim == 0 {
            return Err(shape("attention needs tokens, heads and a head size"));
        }
        if !s.n_head.is_multiple_of(s.n_kv) {
            return Err(shape(
                "the query heads are not a whole multiple of the KV heads",
            ));
        }
        if s.window == Some(0) {
            return Err(shape("a sliding window of 0 sees nothing"));
        }
        if !s.scale.is_finite() {
            return Err(shape("the attention scale is not finite"));
        }
        let want_q = s
            .tokens
            .checked_mul(s.n_head)
            .and_then(|x| x.checked_mul(s.head_dim));
        let want_kv = s
            .tokens
            .checked_mul(s.n_kv)
            .and_then(|x| x.checked_mul(s.head_dim));
        if want_q != Some(q) || want_kv != Some(k) || want_kv != Some(v) {
            return Err(shape("q, k or v does not have the attention's shape"));
        }
        Ok(())
    }

    fn visible(&self, i: usize, j: usize) -> bool {
        j <= i && self.window.is_none_or(|w| i - j < w)
    }

    fn kv_of(&self, h: usize) -> usize {
        h / (self.n_head / self.n_kv)
    }
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// `(out, probs)`: `out` has `q`'s shape; `probs` is `tokens x n_head x tokens`.
pub fn attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s: &AttnShape,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    s.check(q.len(), k.len(), v.len())?;
    let (t, nh, nkv, d) = (s.tokens, s.n_head, s.n_kv, s.head_dim);
    let mut out = vec![0f32; q.len()];
    let mut probs = vec![0f32; t * nh * t];
    let mut scores = vec![0f64; t];
    for i in 0..t {
        for h in 0..nh {
            let g = s.kv_of(h);
            let qi = &q[(i * nh + h) * d..(i * nh + h + 1) * d];
            let mut m = f64::NEG_INFINITY;
            for j in 0..=i {
                if s.visible(i, j) {
                    let kj = &k[(j * nkv + g) * d..(j * nkv + g + 1) * d];
                    scores[j] = f64::from(s.scale) * dot64(qi, kj);
                    m = m.max(scores[j]);
                }
            }
            let mut sum = 0f64;
            for (j, sc) in scores.iter_mut().enumerate().take(i + 1) {
                if s.visible(i, j) {
                    *sc = (*sc - m).exp();
                    sum += *sc;
                }
            }
            let row = &mut probs[(i * nh + h) * t..(i * nh + h + 1) * t];
            let mut acc = vec![0f64; d];
            for j in 0..=i {
                if s.visible(i, j) {
                    let p = scores[j] / sum;
                    row[j] = p as f32;
                    let vj = &v[(j * nkv + g) * d..(j * nkv + g + 1) * d];
                    for (a, x) in acc.iter_mut().zip(vj) {
                        *a += p * f64::from(*x);
                    }
                }
            }
            for (o, a) in out[(i * nh + h) * d..(i * nh + h + 1) * d]
                .iter_mut()
                .zip(&acc)
            {
                *o = *a as f32;
            }
        }
    }
    Ok((out, probs))
}

/// `(dq, dk, dv)` from the forward's `probs` and `dout`.
#[allow(clippy::type_complexity)]
pub fn attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    dout: &[f32],
    s: &AttnShape,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), EngineError> {
    s.check(q.len(), k.len(), v.len())?;
    let (t, nh, nkv, d) = (s.tokens, s.n_head, s.n_kv, s.head_dim);
    if probs.len() != t * nh * t || dout.len() != q.len() {
        return Err(shape(
            "the probabilities or dout do not match the attention's shape",
        ));
    }
    let scale = f64::from(s.scale);
    let mut dq = vec![0f64; q.len()];
    let mut dk = vec![0f64; k.len()];
    let mut dv = vec![0f64; v.len()];
    let mut dp = vec![0f64; t];
    for i in 0..t {
        for h in 0..nh {
            let g = s.kv_of(h);
            let qh = (i * nh + h) * d;
            let doi = &dout[qh..qh + d];
            let row = &probs[(i * nh + h) * t..(i * nh + h + 1) * t];
            let mut weighted = 0f64;
            for j in 0..=i {
                if s.visible(i, j) {
                    let kv = (j * nkv + g) * d;
                    dp[j] = dot64(doi, &v[kv..kv + d]);
                    weighted += f64::from(row[j]) * dp[j];
                    for c in 0..d {
                        dv[kv + c] += f64::from(row[j]) * f64::from(doi[c]);
                    }
                }
            }
            for j in 0..=i {
                if s.visible(i, j) {
                    let kv = (j * nkv + g) * d;
                    let ds = f64::from(row[j]) * (dp[j] - weighted) * scale;
                    for c in 0..d {
                        dq[qh + c] += ds * f64::from(k[kv + c]);
                        dk[kv + c] += ds * f64::from(q[qh + c]);
                    }
                }
            }
        }
    }
    let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    Ok((f(dq), f(dk), f(dv)))
}

fn rope(
    x: &[f32],
    tokens: usize,
    heads: usize,
    d: usize,
    base: f32,
    first_pos: usize,
    sign: f64,
) -> Result<Vec<f32>, EngineError> {
    if d == 0 || !d.is_multiple_of(2) {
        return Err(shape("RoPE needs an even head size"));
    }
    if tokens.checked_mul(heads).and_then(|r| r.checked_mul(d)) != Some(x.len()) {
        return Err(shape("x does not have RoPE's shape"));
    }
    if !(base.is_finite() && base > 1.0) {
        return Err(shape("the RoPE base must be a finite number above 1"));
    }
    let half = d / 2;
    let mut y = x.to_vec();
    for t in 0..tokens {
        let pos = (first_pos + t) as f64;
        for h in 0..heads {
            let r = (t * heads + h) * d;
            for i in 0..half {
                let theta = sign * pos * f64::from(base).powf(-2.0 * i as f64 / d as f64);
                let (sn, cs) = theta.sin_cos();
                let (a, b) = (f64::from(x[r + i]), f64::from(x[r + i + half]));
                y[r + i] = (a * cs - b * sn) as f32;
                y[r + i + half] = (a * sn + b * cs) as f32;
            }
        }
    }
    Ok(y)
}

/// Rotate `x` (`tokens x heads x d`) for positions `first_pos..`.
pub fn rope_forward(
    x: &[f32],
    tokens: usize,
    heads: usize,
    d: usize,
    base: f32,
    first_pos: usize,
) -> Result<Vec<f32>, EngineError> {
    rope(x, tokens, heads, d, base, first_pos, 1.0)
}

/// `dx` from `dy`: the rotation by the opposite angle.
pub fn rope_backward(
    dy: &[f32],
    tokens: usize,
    heads: usize,
    d: usize,
    base: f32,
    first_pos: usize,
) -> Result<Vec<f32>, EngineError> {
    rope(dy, tokens, heads, d, base, first_pos, -1.0)
}

#[cfg(test)]
mod tests {
    include!("attn_tests.rs");
}
