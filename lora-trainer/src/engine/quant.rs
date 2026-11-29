//! GGML block dequantization (RED skeleton).

pub use crate::gguf::{GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32};
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantError {
    #[error("ggml type {0} is not one the engine reads")]
    Type(u32),
    #[error("row length {len} is not a whole number of {block}-value blocks")]
    RowLen { len: usize, block: usize },
    #[error("{have} bytes for a row that takes {need}")]
    Bytes { have: usize, need: usize },
    #[error("row size overflows")]
    Overflow,
}

pub fn row_bytes(ty: u32, _n: usize) -> Result<usize, QuantError> {
    Err(QuantError::Type(ty))
}

pub fn dequantize_row(ty: u32, _src: &[u8], _dst: &mut [f32]) -> Result<(), QuantError> {
    Err(QuantError::Type(ty))
}

#[cfg(test)]
mod tests {
    include!("quant_tests.rs");
}
