//! GGML block dequantization, one row at a time.
//!
//! The engine keeps the frozen base model in the types it ships in (ADR-L8-WP23 addendum 1) and
//! turns one row into `f32` only when an op needs it. These are the tensor types Gemma 4 E4B
//! uses: Q4_0 (most weights), Q8_0 (`token_embd`), BF16 (`per_layer_model_proj`) and F32
//! (norms), plus F16. Any other type is refused by number; the engine never guesses a layout.
//!
//! Block layouts, as ggml defines them (`ggml-common.h`):
//!
//! - Q4_0: 32 values in 18 bytes, an f16 scale `d` then 16 bytes of nibbles. Byte `j` holds
//!   value `j` in its low nibble and value `j + 16` in its high nibble; a value is
//!   `(nibble - 8) * d`.
//! - Q8_0: 32 values in 34 bytes, an f16 scale `d` then 32 signed bytes; a value is `q * d`.

use crate::gguf::f16_to_f32;
pub use crate::gguf::{GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32};

pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;

/// Values in one Q4_0 or Q8_0 block.
const QK: usize = 32;
const Q4_0_BLOCK_BYTES: usize = 2 + QK / 2;
const Q8_0_BLOCK_BYTES: usize = 2 + QK;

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

/// Bytes one row of `n` values takes in type `ty`.
pub fn row_bytes(ty: u32, n: usize) -> Result<usize, QuantError> {
    let blocks = |block_bytes: usize| {
        if !n.is_multiple_of(QK) {
            return Err(QuantError::RowLen { len: n, block: QK });
        }
        (n / QK)
            .checked_mul(block_bytes)
            .ok_or(QuantError::Overflow)
    };
    match ty {
        GGML_TYPE_F32 => n.checked_mul(4).ok_or(QuantError::Overflow),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => n.checked_mul(2).ok_or(QuantError::Overflow),
        GGML_TYPE_Q4_0 => blocks(Q4_0_BLOCK_BYTES),
        GGML_TYPE_Q8_0 => blocks(Q8_0_BLOCK_BYTES),
        other => Err(QuantError::Type(other)),
    }
}

/// Dequantize one row: `src` must be exactly the row's bytes for `dst.len()` values.
pub fn dequantize_row(ty: u32, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let need = row_bytes(ty, dst.len())?;
    if src.len() != need {
        return Err(QuantError::Bytes {
            have: src.len(),
            need,
        });
    }
    match ty {
        GGML_TYPE_F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        GGML_TYPE_F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = f16_to_f32(u16::from_le_bytes(*c));
            }
        }
        GGML_TYPE_BF16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
            }
        }
        GGML_TYPE_Q4_0 => {
            for (out, block) in dst
                .chunks_exact_mut(QK)
                .zip(src.chunks_exact(Q4_0_BLOCK_BYTES))
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for (j, q) in block[2..].iter().enumerate() {
                    out[j] = (f32::from(q & 0x0f) - 8.0) * d;
                    out[j + QK / 2] = (f32::from(q >> 4) - 8.0) * d;
                }
            }
        }
        GGML_TYPE_Q8_0 => {
            for (out, block) in dst
                .chunks_exact_mut(QK)
                .zip(src.chunks_exact(Q8_0_BLOCK_BYTES))
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for (o, q) in out.iter_mut().zip(&block[2..]) {
                    *o = f32::from(*q as i8) * d;
                }
            }
        }
        other => return Err(QuantError::Type(other)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    include!("quant_tests.rs");
}
