//! The element-wise and per-row ops of a Gemma 4 block, each with its backward (L8-WP23c1a,
//! ADR-L8-WP23 addendum 1). Activations are `tokens` rows; every sum is `f64` in a fixed order.
//!
//! - **RMSNorm**: `y = x / sqrt(mean(x^2) + eps) * w`. The weight is frozen (llama.cpp's Gemma
//!   GGUF already stores it with Gemma's `1 +` folded in), so the backward gives `dx` only:
//!   with `r = 1/rms` and `g = dy * w`, `dx = r (g - x r^2 mean(g x))`.
//! - **GeGLU**: `h = gelu(gate) * up`, GELU in its tanh form (`gelu_pytorch_tanh`, as Gemma).
//! - **Softcap**: `y = cap * tanh(z / cap)`, Gemma's final logit cap; `dy/dz = 1 - tanh^2`.
//! - **Cross-entropy** for one row of logits against one target token, stable through the
//!   row maximum; the gradient is `softmax - onehot`. Rows are processed one at a time, so the
//!   262,144-token vocabulary is never held for more than one token's row.

use crate::engine::lora::EngineError;

fn shape(msg: impl Into<String>) -> EngineError {
    EngineError::Shape(msg.into())
}

fn rows(len: usize, tokens: usize, what: &str) -> Result<usize, EngineError> {
    if tokens == 0 || len == 0 || !len.is_multiple_of(tokens) {
        return Err(shape(format!(
            "{what} holds {len} values, not a whole number of {tokens} rows"
        )));
    }
    Ok(len / tokens)
}

/// `(y, inv_rms per row)`. `w` has one value per column.
pub fn rms_norm_forward(
    x: &[f32],
    w: &[f32],
    eps: f32,
    tokens: usize,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let d = rows(x.len(), tokens, "x")?;
    if w.len() != d {
        return Err(shape(format!(
            "the norm weight holds {}, rows are {d} wide",
            w.len()
        )));
    }
    if !(eps.is_finite() && eps >= 0.0) {
        return Err(shape(
            "the norm epsilon must be a finite number, 0 or above",
        ));
    }
    let mut y = vec![0f32; x.len()];
    let mut inv = vec![0f32; tokens];
    for t in 0..tokens {
        let row = &x[t * d..(t + 1) * d];
        let ms = row
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / d as f64;
        let r = 1.0 / (ms + f64::from(eps)).sqrt();
        inv[t] = r as f32;
        for i in 0..d {
            y[t * d + i] = (f64::from(row[i]) * r * f64::from(w[i])) as f32;
        }
    }
    Ok((y, inv))
}

/// `dx` for RMSNorm with a frozen weight; `inv_rms` from the forward.
pub fn rms_norm_backward(
    x: &[f32],
    w: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    tokens: usize,
) -> Result<Vec<f32>, EngineError> {
    let d = rows(x.len(), tokens, "x")?;
    if w.len() != d || inv_rms.len() != tokens || dy.len() != x.len() {
        return Err(shape(
            "RMSNorm backward inputs do not match the forward's shapes",
        ));
    }
    let mut dx = vec![0f32; x.len()];
    for t in 0..tokens {
        let r = f64::from(inv_rms[t]);
        let (xr, dyr) = (&x[t * d..(t + 1) * d], &dy[t * d..(t + 1) * d]);
        let mean_gx = (0..d)
            .map(|i| f64::from(dyr[i]) * f64::from(w[i]) * f64::from(xr[i]))
            .sum::<f64>()
            / d as f64;
        for i in 0..d {
            let g = f64::from(dyr[i]) * f64::from(w[i]);
            dx[t * d + i] = (r * (g - f64::from(xr[i]) * r * r * mean_gx)) as f32;
        }
    }
    Ok(dx)
}

const GELU_K: f64 = 0.797_884_560_802_865_4; // sqrt(2 / pi)
const GELU_A: f64 = 0.044_715;

fn gelu_parts(x: f64) -> (f64, f64) {
    let t = (GELU_K * (x + GELU_A * x * x * x)).tanh();
    let value = 0.5 * x * (1.0 + t);
    let slope = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_K * (1.0 + 3.0 * GELU_A * x * x);
    (value, slope)
}

/// GELU, tanh form.
pub fn gelu_tanh(x: f32) -> f32 {
    gelu_parts(f64::from(x)).0 as f32
}

pub fn geglu_forward(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, EngineError> {
    if gate.len() != up.len() {
        return Err(shape("GeGLU gate and up differ in length"));
    }
    Ok(gate
        .iter()
        .zip(up)
        .map(|(g, u)| (gelu_parts(f64::from(*g)).0 * f64::from(*u)) as f32)
        .collect())
}

/// `(dgate, dup)`.
pub fn geglu_backward(
    gate: &[f32],
    up: &[f32],
    dh: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    if gate.len() != up.len() || dh.len() != gate.len() {
        return Err(shape("GeGLU backward inputs differ in length"));
    }
    let mut dg = vec![0f32; gate.len()];
    let mut du = vec![0f32; gate.len()];
    for i in 0..gate.len() {
        let (v, s) = gelu_parts(f64::from(gate[i]));
        dg[i] = (f64::from(dh[i]) * f64::from(up[i]) * s) as f32;
        du[i] = (f64::from(dh[i]) * v) as f32;
    }
    Ok((dg, du))
}

fn check_cap(cap: f32) -> Result<f64, EngineError> {
    if !(cap.is_finite() && cap > 0.0) {
        return Err(shape("the softcap must be a positive finite number"));
    }
    Ok(f64::from(cap))
}

pub fn softcap_forward(z: &[f32], cap: f32) -> Result<Vec<f32>, EngineError> {
    let c = check_cap(cap)?;
    Ok(z.iter()
        .map(|v| (c * (f64::from(*v) / c).tanh()) as f32)
        .collect())
}

pub fn softcap_backward(z: &[f32], cap: f32, dy: &[f32]) -> Result<Vec<f32>, EngineError> {
    let c = check_cap(cap)?;
    if dy.len() != z.len() {
        return Err(shape("softcap backward inputs differ in length"));
    }
    Ok(z.iter()
        .zip(dy)
        .map(|(v, d)| {
            let t = (f64::from(*v) / c).tanh();
            (f64::from(*d) * (1.0 - t * t)) as f32
        })
        .collect())
}

/// `(loss, dlogits)` for one row against `target`.
pub fn cross_entropy_row(logits: &[f32], target: usize) -> Result<(f64, Vec<f32>), EngineError> {
    if logits.is_empty() || target >= logits.len() {
        return Err(shape(format!(
            "target {target} for a row of {} logits",
            logits.len()
        )));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NonFinite("a logit"));
    }
    let m = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, v| m.max(f64::from(*v)));
    let sum: f64 = logits.iter().map(|v| (f64::from(*v) - m).exp()).sum();
    let lse = m + sum.ln();
    let loss = lse - f64::from(logits[target]);
    let mut d: Vec<f32> = logits
        .iter()
        .map(|v| (f64::from(*v) - lse).exp() as f32)
        .collect();
    d[target] -= 1.0;
    Ok((loss, d))
}

#[cfg(test)]
mod tests {
    include!("ops_tests.rs");
}
