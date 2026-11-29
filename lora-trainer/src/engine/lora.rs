//! The LoRA linear layer over a frozen base weight: forward and backward.
//!
//! Shapes follow GGML, as the adapter file stores them (`gguf.rs`, `probe.rs` step 4):
//!
//! - the base weight `W` has `cols = ne[0]` (inputs) and `rows = ne[1]` (outputs), stored row
//!   by row, each row in its GGML type;
//! - `lora_a` has `ne = [cols, rank]`: `A` is `rank` rows of `cols` values;
//! - `lora_b` has `ne = [rank, rows]`: `B` is `rows` rows of `rank` values;
//! - activations are `tokens` rows: `x` is `tokens x cols`, `y` is `tokens x rows`.
//!
//! The layer computes `y = x W^T + s (x A^T) B^T` with `s = alpha / rank`, as llama.cpp applies
//! an adapter. The base is frozen, so the backward gives the input gradient
//! `dx = dy W + s (dy B) A` and the adapter gradients `dA = s (dy B)^T x` and
//! `dB = s dy^T (x A^T)`, and never a gradient for `W`.
//!
//! `W` is read one row at a time ([`FrozenWeight::row`]) and the row is dropped after use, so a
//! quantized base is never held as a dequantized matrix. Every sum runs in a fixed order with an
//! `f64` accumulator, so a run is bit-identical to the last one on the same machine: the
//! engine's determinism comes from its loops, not from a library's thread schedule.
//!
//! The layer does not police values: a NaN or infinity in `x`, `A` or `B` comes out in `y` and
//! the gradients. The training loop (WP23d2) checks the loss and the update for finite values
//! and stops the run with a reason instead of writing an adapter.

use crate::engine::quant::{dequantize_row, row_bytes, QuantError};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Quant(#[from] QuantError),
    #[error("{0}")]
    Shape(String),
    #[error("a non-finite value in {0}; the run stops without writing an adapter")]
    NonFinite(&'static str),
    #[error("the run reached its deadline")]
    Timeout,
}

fn shape(msg: impl Into<String>) -> EngineError {
    EngineError::Shape(msg.into())
}

/// A frozen base weight kept in its GGML type, read by row.
pub struct FrozenWeight {
    ty: u32,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    data: Vec<u8>,
}

impl FrozenWeight {
    /// `data` must be exactly `rows` rows of `cols` values in type `ty`.
    pub fn new(ty: u32, cols: usize, rows: usize, data: Vec<u8>) -> Result<Self, EngineError> {
        if cols == 0 || rows == 0 {
            return Err(shape("a base weight has at least one row and one column"));
        }
        let rb = row_bytes(ty, cols)?;
        let need = rb.checked_mul(rows).ok_or(QuantError::Overflow)?;
        if data.len() != need {
            return Err(QuantError::Bytes {
                have: data.len(),
                need,
            }
            .into());
        }
        Ok(Self {
            ty,
            cols,
            rows,
            row_bytes: rb,
            data,
        })
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Dequantize row `o` into `dst` (`cols` values).
    pub fn row(&self, o: usize, dst: &mut [f32]) -> Result<(), EngineError> {
        if o >= self.rows {
            return Err(shape(format!("row {o} of a {}-row weight", self.rows)));
        }
        if dst.len() != self.cols {
            return Err(shape(format!(
                "{} values for a {}-value row",
                dst.len(),
                self.cols
            )));
        }
        let start = o * self.row_bytes;
        dequantize_row(self.ty, &self.data[start..start + self.row_bytes], dst)?;
        Ok(())
    }
}

/// Gradients for one layer's adapter, in the shapes of `A` and `B`.
pub struct LoraGrads {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// One adapted linear layer.
pub struct LoraLinear<'w> {
    base: &'w FrozenWeight,
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
    scale: f64,
}

fn dot(x: &[f32], y: &[f32]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

impl<'w> LoraLinear<'w> {
    pub fn new(
        base: &'w FrozenWeight,
        a: Vec<f32>,
        b: Vec<f32>,
        rank: usize,
        alpha: f32,
    ) -> Result<Self, EngineError> {
        if rank == 0 {
            return Err(shape("LoRA rank is at least 1"));
        }
        if !alpha.is_finite() {
            return Err(shape("LoRA alpha is not a finite number"));
        }
        let want_a = rank.checked_mul(base.cols).ok_or(QuantError::Overflow)?;
        let want_b = rank.checked_mul(base.rows).ok_or(QuantError::Overflow)?;
        if a.len() != want_a {
            return Err(shape(format!(
                "lora_a holds {} values, the layer needs {want_a}",
                a.len()
            )));
        }
        if b.len() != want_b {
            return Err(shape(format!(
                "lora_b holds {} values, the layer needs {want_b}",
                b.len()
            )));
        }
        Ok(Self {
            base,
            a,
            b,
            rank,
            // llama.cpp (`build_lora_mm`): `alpha ? alpha / rank : 1`. An adapter without
            // `adapter.lora.alpha` reads as alpha 0 and is applied at scale 1, not switched off.
            scale: if alpha == 0.0 {
                1.0
            } else {
                f64::from(alpha) / rank as f64
            },
        })
    }

    /// `A` (`rank x cols`), as trained so far.
    pub fn a(&self) -> &[f32] {
        &self.a
    }

    /// `B` (`rows x rank`), as trained so far.
    pub fn b(&self) -> &[f32] {
        &self.b
    }

    /// `A` and `B` for an optimizer step. Their lengths are fixed at construction.
    pub fn params_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.a, &mut self.b)
    }

    pub fn zero_grads(&self) -> LoraGrads {
        LoraGrads {
            a: vec![0.0; self.a.len()],
            b: vec![0.0; self.b.len()],
        }
    }

    fn check_tokens(
        &self,
        len: usize,
        tokens: usize,
        width: usize,
        what: &str,
    ) -> Result<(), EngineError> {
        if tokens == 0 {
            return Err(shape("at least one token"));
        }
        if tokens.checked_mul(width) != Some(len) {
            return Err(shape(format!(
                "{what} holds {len} values, not {tokens} tokens of {width}"
            )));
        }
        Ok(())
    }

    /// `h = x A^T`, `tokens x rank`.
    fn down(&self, x: &[f32], tokens: usize) -> Result<Vec<f64>, EngineError> {
        let (c, r) = (self.base.cols, self.rank);
        let mut h = vec![0f64; tokens.checked_mul(r).ok_or(QuantError::Overflow)?];
        for t in 0..tokens {
            for k in 0..r {
                h[t * r + k] = dot(&x[t * c..(t + 1) * c], &self.a[k * c..(k + 1) * c]);
            }
        }
        Ok(h)
    }

    /// `y = x W^T + s (x A^T) B^T`, `tokens x rows`.
    pub fn forward(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>, EngineError> {
        let (c, n, r) = (self.base.cols, self.base.rows, self.rank);
        self.check_tokens(x.len(), tokens, c, "x")?;
        let out = tokens.checked_mul(n).ok_or(QuantError::Overflow)?;
        let h = self.down(x, tokens)?;
        let mut w_row = vec![0f32; c];
        let mut y = vec![0f32; out];
        for o in 0..n {
            self.base.row(o, &mut w_row)?;
            let b_row = &self.b[o * r..(o + 1) * r];
            for t in 0..tokens {
                let base = dot(&x[t * c..(t + 1) * c], &w_row);
                let delta: f64 = (0..r).map(|k| h[t * r + k] * f64::from(b_row[k])).sum();
                y[t * n + o] = (base + self.scale * delta) as f32;
            }
        }
        Ok(y)
    }

    /// Given `dy = dL/dy`, add `dL/dA` and `dL/dB` into `grads` and return `dL/dx`.
    pub fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        tokens: usize,
        grads: &mut LoraGrads,
    ) -> Result<Vec<f32>, EngineError> {
        let (c, n, r) = (self.base.cols, self.base.rows, self.rank);
        self.check_tokens(x.len(), tokens, c, "x")?;
        self.check_tokens(dy.len(), tokens, n, "dy")?;
        if grads.a.len() != self.a.len() || grads.b.len() != self.b.len() {
            return Err(shape("the gradients are not this layer's"));
        }
        let h = self.down(x, tokens)?;
        // g = dy B, tokens x rank (the size `down` just checked).
        let mut g = vec![0f64; h.len()];
        for t in 0..tokens {
            for k in 0..r {
                g[t * r + k] = (0..n)
                    .map(|o| f64::from(dy[t * n + o]) * f64::from(self.b[o * r + k]))
                    .sum();
            }
        }
        // dB[o][k] = s * sum_t dy[t][o] h[t][k].
        for o in 0..n {
            for k in 0..r {
                let s: f64 = (0..tokens)
                    .map(|t| f64::from(dy[t * n + o]) * h[t * r + k])
                    .sum();
                grads.b[o * r + k] += (self.scale * s) as f32;
            }
        }
        // dA[k][i] = s * sum_t g[t][k] x[t][i].
        for k in 0..r {
            for i in 0..c {
                let s: f64 = (0..tokens)
                    .map(|t| g[t * r + k] * f64::from(x[t * c + i]))
                    .sum();
                grads.a[k * c + i] += (self.scale * s) as f32;
            }
        }
        // dx = dy W + s g A, with W read one row at a time.
        let mut dx = vec![0f64; tokens * c];
        let mut w_row = vec![0f32; c];
        for o in 0..n {
            self.base.row(o, &mut w_row)?;
            for t in 0..tokens {
                let d = f64::from(dy[t * n + o]);
                for (acc, w) in dx[t * c..(t + 1) * c].iter_mut().zip(&w_row) {
                    *acc += d * f64::from(*w);
                }
            }
        }
        for t in 0..tokens {
            for k in 0..r {
                let gs = self.scale * g[t * r + k];
                for (acc, a) in dx[t * c..(t + 1) * c]
                    .iter_mut()
                    .zip(&self.a[k * c..(k + 1) * c])
                {
                    *acc += gs * f64::from(*a);
                }
            }
        }
        Ok(dx.into_iter().map(|v| v as f32).collect())
    }
}

#[cfg(test)]
mod tests {
    include!("lora_tests.rs");
}
