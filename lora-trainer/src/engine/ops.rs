//! RED skeleton (WP23c1a).
use crate::engine::lora::EngineError;
pub fn rms_norm_forward(_x: &[f32], _w: &[f32], _eps: f32, _t: usize) -> Result<(Vec<f32>, Vec<f32>), EngineError> { Err(EngineError::Timeout) }
pub fn rms_norm_backward(_x: &[f32], _w: &[f32], _i: &[f32], _d: &[f32], _t: usize) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
pub fn gelu_tanh(_x: f32) -> f32 { f32::NAN }
pub fn geglu_forward(_g: &[f32], _u: &[f32]) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
pub fn geglu_backward(_g: &[f32], _u: &[f32], _d: &[f32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> { Err(EngineError::Timeout) }
pub fn softcap_forward(_z: &[f32], _c: f32) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
pub fn softcap_backward(_z: &[f32], _c: f32, _d: &[f32]) -> Result<Vec<f32>, EngineError> { Err(EngineError::Timeout) }
pub fn cross_entropy_row(_z: &[f32], _t: usize) -> Result<(f64, Vec<f32>), EngineError> { Err(EngineError::Timeout) }
#[cfg(test)]
mod tests {
    include!("ops_tests.rs");
}
