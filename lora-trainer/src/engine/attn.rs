//! RED skeleton (WP23c1b).
use crate::engine::lora::EngineError;
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape { pub tokens: usize, pub n_head: usize, pub n_kv: usize, pub head_dim: usize, pub scale: f32, pub window: Option<usize> }
pub fn attention_forward(_q: &[f32], _k: &[f32], _v: &[f32], _s: &AttnShape) -> Result<(Vec<f32>, Vec<f32>), EngineError> { Err(EngineError::Timeout) }
#[allow(clippy::type_complexity)]
pub fn attention_backward(_q: &[f32], _k: &[f32], _v: &[f32], _p: &[f32], _d: &[f32], _s: &AttnShape) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), EngineError> { Err(EngineError::Timeout) }
pub fn rope_forward(_x: &[f32], _t: usize, _h: usize, _d: usize, _b: f32, _p0: usize) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
pub fn rope_backward(_x: &[f32], _t: usize, _h: usize, _d: usize, _b: f32, _p0: usize) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
#[cfg(test)]
mod tests {
    include!("attn_tests.rs");
}
