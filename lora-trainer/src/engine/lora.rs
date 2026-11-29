//! The LoRA linear layer over a frozen base weight (RED skeleton).

use crate::engine::quant::QuantError;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Quant(#[from] QuantError),
    #[error("{0}")]
    Shape(String),
}

pub struct FrozenWeight {
    cols: usize,
    rows: usize,
}

impl FrozenWeight {
    pub fn new(_ty: u32, cols: usize, rows: usize, _data: Vec<u8>) -> Result<Self, EngineError> {
        Ok(Self { cols, rows })
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn row(&self, _o: usize, _dst: &mut [f32]) -> Result<(), EngineError> {
        Err(EngineError::Shape("red".into()))
    }
}

pub struct LoraGrads {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct LoraLinear<'w> {
    _base: &'w FrozenWeight,
}

impl<'w> LoraLinear<'w> {
    pub fn new(
        base: &'w FrozenWeight,
        _a: Vec<f32>,
        _b: Vec<f32>,
        _rank: usize,
        _alpha: f32,
    ) -> Result<Self, EngineError> {
        Ok(Self { _base: base })
    }
    pub fn zero_grads(&self) -> LoraGrads {
        LoraGrads { a: vec![], b: vec![] }
    }
    pub fn forward(&self, _x: &[f32], _tokens: usize) -> Result<Vec<f32>, EngineError> {
        Err(EngineError::Shape("red".into()))
    }
    pub fn backward(
        &self,
        _x: &[f32],
        _dy: &[f32],
        _tokens: usize,
        _grads: &mut LoraGrads,
    ) -> Result<Vec<f32>, EngineError> {
        Err(EngineError::Shape("red".into()))
    }
}

#[cfg(test)]
mod tests {
    include!("lora_tests.rs");
}
