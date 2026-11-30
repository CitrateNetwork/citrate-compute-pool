//! The reference LoRA training engine (ADR-L8-WP23 addendum 1).
//!
//! Plain Rust over `f32` values with `f64` sums in a fixed order: every op is checked against a
//! finite difference, and a run is bit-identical to the last on the same machine. An accelerated
//! backend, if one is ever needed, is checked against this one (WP23e).
//!
//! The modules:
//!
//! - [`quant`]: reads the frozen base model's rows from their GGML blocks (WP23b1);
//! - [`lora`]: the adapted linear layer and its backward (WP23b1);
//! - [`optim`]: AdamW, the round-seeded start for a fresh adapter, the run deadline (WP23b2);
//! - [`ops`]: the per-row ops of a Gemma block with their backward (RMSNorm, GeGLU, softcap,
//!   cross-entropy; WP23c1a);
//! - [`attn`]: causal attention with grouped KV heads, a sliding window and RoPE, with their
//!   backward (WP23c1b);
//! - [`gemma4`]: Gemma 4 E4B's configuration and tensor layout from the GGUF header (WP23c2a).
//!
//! Nothing here trains a model yet; the probe's verdict stays `NoEngine` until the
//! training loop lands (WP23d2).

pub mod attn;
pub mod gemma4;
pub mod lora;
pub mod ops;
pub mod optim;
pub mod quant;
