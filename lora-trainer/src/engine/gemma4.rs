//! RED skeleton (WP23c2a).
use crate::engine::lora::EngineError;
use crate::gguf::Gguf;
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Config {
    pub n_layer: usize, pub n_embd: usize, pub n_ff: usize, pub n_head: usize, pub n_head_kv: usize,
    pub head_dim: usize, pub head_dim_swa: usize, pub per_layer_input: usize, pub vocab: usize,
    pub sliding_window: usize, pub shared_kv_layers: usize, pub rope_base: f32, pub rope_base_swa: f32,
    pub rms_eps: f32, pub softcap: f32, pub swa_pattern: Vec<bool>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind { pub sliding: bool, pub head_dim: usize, pub owns_kv: bool, pub kv_from: usize }
impl Gemma4Config {
    pub fn from_gguf(_g: &Gguf) -> Result<Self, EngineError> { Err(EngineError::Timeout) }
    pub fn layer(&self, _i: usize) -> Result<LayerKind, EngineError> { Err(EngineError::Timeout) }
    pub fn check_layout(&self, _g: &Gguf) -> Result<(), EngineError> { Err(EngineError::Timeout) }
}
pub fn check_bounds(_g: &Gguf) -> Result<(), EngineError> { Err(EngineError::Timeout) }
#[cfg(test)]
mod tests {
    include!("gemma4_tests.rs");
}
