//! RED skeleton (WP23b2).
use std::time::Duration;
use crate::engine::lora::EngineError;
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig { pub lr: f64, pub beta1: f64, pub beta2: f64, pub eps: f64, pub weight_decay: f64 }
pub struct AdamW;
impl AdamW {
    pub fn new(_n: usize, _c: AdamWConfig) -> Result<Self, EngineError> { Ok(AdamW) }
    pub fn steps(&self) -> u64 { 0 }
    pub fn step(&mut self, _p: &mut [f32], _g: &[f32]) -> Result<(), EngineError> { Err(EngineError::Timeout) }
}
pub fn seed_lora_a_if_zero(_a: &mut [f32], _r: &[u8; 32], _l: u32, _rank: usize, _cols: usize) -> bool { false }
pub struct Deadline;
impl Deadline {
    pub fn after(_d: Duration) -> Self { Deadline }
    pub fn check(&self) -> Result<(), EngineError> { Ok(()) }
}
#[cfg(test)]
mod tests {
    include!("optim_tests.rs");
}
