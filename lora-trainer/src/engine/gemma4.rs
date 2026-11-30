//! Gemma 4 E4B: the model's configuration and tensor layout, read from its GGUF header
//! (L8-WP23c2a, ADR-L8-WP23 addendum 1).
//!
//! The metadata keys and tensor names are the ones `gemma-4-E4B-it-Q4_0.gguf` carries (its header
//! was read on build host 2 on 2026-11-29; the ADR lists the facts). Nothing here reads tensor
//! data: [`Gemma4Config::check_layout`] confirms that every tensor the forward pass needs is in
//! the file, with its shape and a type the engine can read, so a wrong or truncated model is
//! refused by name before any compute; [`check_bounds`] confirms each tensor's data lies inside
//! the file.
//!
//! **Layers.** `gemma4.attention.sliding_window_pattern` marks each block sliding (`true`) or
//! global. Sliding blocks use `key_length_swa` and `rope.freq_base_swa`; global blocks use
//! `key_length` and `rope.freq_base`. The last `shared_kv_layers` blocks have no K or V of their
//! own: each reuses the KV of the last KV-owning block of the same kind. That mapping is the
//! one this module states; WP23c2b checks it against llama-server's logits.

use crate::engine::lora::EngineError;
use crate::engine::quant::row_bytes;
use crate::gguf::{Gguf, TensorInfo, Value};

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::Shape(msg.into())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Global blocks' head size.
    pub head_dim: usize,
    /// Sliding blocks' head size.
    pub head_dim_swa: usize,
    pub per_layer_input: usize,
    pub vocab: usize,
    pub sliding_window: usize,
    pub shared_kv_layers: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rms_eps: f32,
    pub softcap: f32,
    /// `true` = sliding, per block.
    pub swa_pattern: Vec<bool>,
}

/// One block's geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind {
    pub sliding: bool,
    pub head_dim: usize,
    pub owns_kv: bool,
    /// The block whose K and V this block attends with (itself when it owns them).
    pub kv_from: usize,
}

fn get<'g>(g: &'g Gguf, key: &str) -> Result<&'g Value, EngineError> {
    g.get(key).ok_or_else(|| bad(format!("{key} is missing")))
}

fn uint(g: &Gguf, key: &str) -> Result<usize, EngineError> {
    match get(g, key)? {
        Value::U32(v) => Ok(*v as usize),
        Value::U64(v) => usize::try_from(*v).map_err(|_| bad(format!("{key} is too large"))),
        Value::I32(v) if *v >= 0 => Ok(*v as usize),
        _ => Err(bad(format!("{key} is not a non-negative integer"))),
    }
}

fn positive(g: &Gguf, key: &str) -> Result<usize, EngineError> {
    let v = uint(g, key)?;
    if v == 0 {
        return Err(bad(format!("{key} is 0")));
    }
    Ok(v)
}

fn float(g: &Gguf, key: &str) -> Result<f32, EngineError> {
    match get(g, key)? {
        // An F64 is narrowed first, then checked: a value past f32's range becomes inf and one
        // below its smallest positive becomes 0, and both are refused.
        Value::F32(v) => Some(*v),
        Value::F64(v) => Some(*v as f32),
        _ => None,
    }
    .filter(|v| v.is_finite() && *v > 0.0)
    .ok_or_else(|| bad(format!("{key} is not a positive finite number")))
}

/// `a * b` for a derived tensor dim, refused by name when it overflows (header values are bound
/// only by their own type; `head_count` appears in no tensor of its own).
fn mul(a: u64, b: u64, what: &str) -> Result<u64, EngineError> {
    a.checked_mul(b)
        .ok_or_else(|| bad(format!("{what} overflows")))
}

impl Gemma4Config {
    /// The configuration from a Gemma 4 GGUF header, every value checked.
    pub fn from_gguf(g: &Gguf) -> Result<Self, EngineError> {
        if g.get("general.architecture").and_then(Value::as_str) != Some("gemma4") {
            return Err(bad("this model is not a gemma4 model"));
        }
        let n_layer = positive(g, "gemma4.block_count")?;
        let n_head = positive(g, "gemma4.attention.head_count")?;
        let n_head_kv = positive(g, "gemma4.attention.head_count_kv")?;
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(bad(
                "gemma4.attention.head_count_kv does not divide the head count",
            ));
        }
        let head_dim = positive(g, "gemma4.attention.key_length")?;
        let head_dim_swa = positive(g, "gemma4.attention.key_length_swa")?;
        for (key, d) in [
            ("gemma4.attention.key_length", head_dim),
            ("gemma4.attention.key_length_swa", head_dim_swa),
        ] {
            if !d.is_multiple_of(2) {
                return Err(bad(format!("{key} is odd, and RoPE rotates pairs")));
            }
        }
        if positive(g, "gemma4.attention.value_length")? != head_dim
            || positive(g, "gemma4.attention.value_length_swa")? != head_dim_swa
        {
            return Err(bad("gemma4 value lengths differ from the key lengths"));
        }
        let shared_kv_layers = uint(g, "gemma4.attention.shared_kv_layers")?;
        if shared_kv_layers >= n_layer {
            return Err(bad(
                "gemma4.attention.shared_kv_layers leaves no block owning its KV",
            ));
        }
        let key = "gemma4.attention.sliding_window_pattern";
        let swa_pattern = match get(g, key)? {
            Value::Array(7, v) if v.len() == n_layer => v
                .iter()
                .map(|x| match x {
                    Value::Bool(b) => Ok(*b),
                    _ => Err(bad(format!("{key} holds a non-boolean"))),
                })
                .collect::<Result<Vec<bool>, _>>()?,
            _ => return Err(bad(format!("{key} is not one boolean per block"))),
        };
        let vocab = g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| bad("token_embd.weight is missing, so the vocabulary is unknown"))?;
        if vocab == 0 {
            return Err(bad(
                "token_embd.weight has 0 rows, so the vocabulary is empty",
            ));
        }
        Ok(Self {
            n_layer,
            n_embd: positive(g, "gemma4.embedding_length")?,
            n_ff: positive(g, "gemma4.feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            head_dim_swa,
            per_layer_input: positive(g, "gemma4.embedding_length_per_layer_input")?,
            vocab,
            sliding_window: positive(g, "gemma4.attention.sliding_window")?,
            shared_kv_layers,
            rope_base: float(g, "gemma4.rope.freq_base")?,
            rope_base_swa: float(g, "gemma4.rope.freq_base_swa")?,
            rms_eps: float(g, "gemma4.attention.layer_norm_rms_epsilon")?,
            softcap: float(g, "gemma4.final_logit_softcapping")?,
            swa_pattern,
        })
    }

    fn first_shared(&self) -> usize {
        self.n_layer - self.shared_kv_layers
    }

    /// Block `i`'s geometry and KV source.
    pub fn layer(&self, i: usize) -> Result<LayerKind, EngineError> {
        let sliding = *self
            .swa_pattern
            .get(i)
            .ok_or_else(|| bad(format!("block {i} of {}", self.n_layer)))?;
        let head_dim = if sliding {
            self.head_dim_swa
        } else {
            self.head_dim
        };
        let owns_kv = i < self.first_shared();
        let kv_from = if owns_kv {
            i
        } else {
            (0..self.first_shared())
                .rev()
                .find(|j| self.swa_pattern[*j] == sliding)
                .ok_or_else(|| {
                    bad(format!(
                        "block {i} shares KV but no earlier block of its kind owns any"
                    ))
                })?
        };
        Ok(LayerKind {
            sliding,
            head_dim,
            owns_kv,
            kv_from,
        })
    }

    /// Every tensor the forward pass needs, with its GGML dims.
    fn expected(&self) -> Result<Vec<(String, Vec<u64>)>, EngineError> {
        let u = |v: usize| v as u64;
        let (e, ff, h, kv, p, v, n) = (
            u(self.n_embd),
            u(self.n_ff),
            u(self.n_head),
            u(self.n_head_kv),
            u(self.per_layer_input),
            u(self.vocab),
            u(self.n_layer),
        );
        let np = mul(
            n,
            p,
            "gemma4.block_count x embedding_length_per_layer_input",
        )?;
        let mut t = vec![
            ("token_embd.weight".to_string(), vec![e, v]),
            ("output_norm.weight".to_string(), vec![e]),
            ("per_layer_token_embd.weight".to_string(), vec![np, v]),
            ("per_layer_model_proj.weight".to_string(), vec![e, np]),
            ("per_layer_proj_norm.weight".to_string(), vec![p]),
            // Proportional RoPE frequencies for the global blocks only (global head size / 2).
            // The sliding blocks use plain RoPE and never read this tensor (WP23c2b must not
            // apply it there).
            ("rope_freqs.weight".to_string(), vec![u(self.head_dim / 2)]),
        ];
        for i in 0..self.n_layer {
            let l = self.layer(i)?;
            let hd = u(l.head_dim);
            let b = |x: &str| format!("blk.{i}.{x}.weight");
            let q = mul(h, hd, "gemma4.attention.head_count x key_length")?;
            let k = mul(kv, hd, "gemma4.attention.head_count_kv x key_length")?;
            for (name, dims) in [
                ("attn_norm", vec![e]),
                ("attn_q", vec![e, q]),
                ("attn_q_norm", vec![hd]),
                ("attn_output", vec![q, e]),
                ("ffn_norm", vec![e]),
                ("ffn_gate", vec![e, ff]),
                ("ffn_up", vec![e, ff]),
                ("ffn_down", vec![ff, e]),
                ("post_attention_norm", vec![e]),
                ("post_ffw_norm", vec![e]),
                ("post_norm", vec![e]),
                ("inp_gate", vec![e, p]),
                ("proj", vec![p, e]),
                ("layer_output_scale", vec![1]),
            ] {
                t.push((b(name), dims));
            }
            if l.owns_kv {
                t.push((b("attn_k"), vec![e, k]));
                t.push((b("attn_v"), vec![e, k]));
                t.push((b("attn_k_norm"), vec![hd]));
            }
        }
        Ok(t)
    }

    /// Every needed tensor is present with its shape and an engine-readable type, and no
    /// shared-KV block carries K or V of its own.
    pub fn check_layout(&self, g: &Gguf) -> Result<(), EngineError> {
        for (name, dims) in self.expected()? {
            let t = g
                .tensor(&name)
                .ok_or_else(|| bad(format!("{name} is missing")))?;
            if t.dims != dims {
                return Err(bad(format!(
                    "{name} has dims {:?}, the config needs {dims:?}",
                    t.dims
                )));
            }
            let row = usize::try_from(dims[0])
                .map_err(|_| bad(format!("{name}: row length {} overflows", dims[0])))?;
            row_bytes(t.ggml_type, row).map_err(|e| bad(format!("{name}: {e}")))?;
        }
        for i in self.first_shared()..self.n_layer {
            for x in ["attn_k", "attn_v", "attn_k_norm"] {
                let name = format!("blk.{i}.{x}.weight");
                if g.tensor(&name).is_some() {
                    return Err(bad(format!(
                        "{name} is in the file, but block {i} shares its KV"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The absolute byte range of a weight tensor of any engine-readable type.
pub fn weight_range(g: &Gguf, t: &TensorInfo) -> Result<std::ops::Range<u64>, EngineError> {
    let overflows = || bad(format!("{} overflows", t.name));
    // The dims come from the file header: every product and narrowing is checked, so a crafted
    // header can neither panic here nor wrap to a small extent that passes the file-length check.
    let row = usize::try_from(t.dims.first().copied().unwrap_or(0)).map_err(|_| overflows())?;
    let rows = t
        .dims
        .iter()
        .skip(1)
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .ok_or_else(overflows)?;
    let row_len = u64::try_from(row_bytes(t.ggml_type, row)?).map_err(|_| overflows())?;
    let bytes = row_len.checked_mul(rows).ok_or_else(overflows)?;
    let start = g
        .data_offset
        .checked_add(t.offset)
        .ok_or_else(|| bad(format!("{} overflows", t.name)))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| bad(format!("{} overflows", t.name)))?;
    if end > g.file_len {
        return Err(bad(format!("{} lies outside the file", t.name)));
    }
    Ok(start..end)
}

/// Every tensor's data lies inside the file.
pub fn check_bounds(g: &Gguf) -> Result<(), EngineError> {
    for t in &g.tensors {
        weight_range(g, t)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    include!("gemma4_tests.rs");
}
