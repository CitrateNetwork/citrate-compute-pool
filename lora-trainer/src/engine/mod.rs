//! The reference LoRA training engine (ADR-L8-WP23 addendum 1).
//!
//! Plain Rust over `f32` values with `f64` sums in a fixed order: every op is checked against a
//! finite difference, and a run is bit-identical to the last on the same machine. An accelerated
//! backend, if one is ever needed, is checked against this one (WP23e).
//!
//! This slice (WP23b1) has the pieces under every adapted layer: [`quant`] reads the frozen base
//! model's rows from their GGML blocks, and [`lora`] is the adapted linear layer with its
//! backward, and [`optim`] has AdamW, the round-seeded start for a zero `lora_a` and the run
//! deadline (WP23b2), and [`ops`] the per-row ops of a Gemma block with their backward
//! (RMSNorm, GeGLU, softcap, cross-entropy; WP23c1a). Nothing here trains a model yet; the probe's verdict stays `NoEngine` until the
//! training loop lands (WP23d2).

pub mod lora;
pub mod ops;
pub mod optim;
pub mod quant;
