//! The device LoRA trainer for federated rounds (L8-WP23, AR-E11.2).
//!
//! The device worker (`citrate-training-worker`, `fl::trainer`) runs a trainer program with its
//! inputs in `CITRATE_LORA_*` environment variables and checks what comes back. This crate is
//! the Citrate trainer for that seam:
//!
//! - [`contract`] reads and checks the `CITRATE_LORA_*` inputs, and refuses to run when any of
//!   the worker's own `CITRATE_TRAINING_*` variables (its key among them) reached it;
//! - [`gguf`] is the GGUF LoRA adapter reader and writer, shared with the worker so both sides
//!   check adapters the same way;
//! - [`probe`] decides whether this build can train a round's base model and start adapter on
//!   this machine, and says why not when it cannot. It is the probe citrate-core is to ask
//!   before a member joins (`citrate-lora-trainer --probe`, wired in L8-WP06 and WP10), so Train
//!   together shows the reason instead of a control that would fail.
//!
//! What this build does not have is a training engine. The spike in
//! `.agentile/adrs/ADR-L8-WP23-lora-trainer.md` found that neither candidate trains a LoRA on
//! the round's base model (Gemma 4 E4B) as pinned: llama.cpp b10909 has no LoRA training path,
//! and candle 0.11 has no Gemma 4 E4B text model and no backward pass through quantized
//! weights. Until the engine work packages in that ADR land, the probe answers "This computer
//! can't train this round's model yet" with the reason, on every platform, and the trainer
//! exits without writing an adapter. Nothing in this crate pretends to train.
//!
//! The binary opens no socket: it links no network crate (`trainer_links_no_network_crate`
//! holds the dependency list to an allowlist), and on a member's machine it runs under the
//! `fl-trainer` sandbox profile with networking denied.

pub mod contract;
pub mod engine;
pub mod gguf;
pub mod probe;
