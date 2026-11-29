use super::*;

/// f16 bit patterns used below: 0.5 = 0x3800, 0.25 = 0x3400, -2.0 = 0xC000.
const F16_HALF: u16 = 0x3800;
const F16_QUARTER: u16 = 0x3400;

fn q4_0_block(d: u16, qs: [u8; 16]) -> Vec<u8> {
    let mut b = d.to_le_bytes().to_vec();
    b.extend_from_slice(&qs);
    b
}

#[test]
fn q4_0_block_hand_vector() {
    // Low nibble of byte j is value j, high nibble is value j + 16, both offset by 8.
    let mut qs = [0u8; 16];
    for (j, q) in qs.iter_mut().enumerate() {
        *q = (j as u8) | ((15 - j as u8) << 4);
    }
    let src = q4_0_block(F16_HALF, qs);
    assert_eq!(src.len(), 18);
    let mut out = [0f32; 32];
    dequantize_row(GGML_TYPE_Q4_0, &src, &mut out).expect("dequantize");
    for j in 0..16 {
        assert_eq!(out[j], (j as f32 - 8.0) * 0.5, "low nibble {j}");
        assert_eq!(out[j + 16], (7.0 - j as f32) * 0.5, "high nibble {j}");
    }
}

#[test]
fn q8_0_block_hand_vector() {
    let mut src = F16_QUARTER.to_le_bytes().to_vec();
    for i in 0..32i8 {
        src.push((i - 16) as u8);
    }
    assert_eq!(src.len(), 34);
    let mut out = [0f32; 32];
    dequantize_row(GGML_TYPE_Q8_0, &src, &mut out).expect("dequantize");
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, (i as f32 - 16.0) * 0.25);
    }
}

#[test]
fn two_blocks_use_their_own_scales() {
    let mut src = q4_0_block(F16_HALF, [0x88; 16]);
    src.extend(q4_0_block(0xC000, [0x99; 16]));
    let mut out = [0f32; 64];
    dequantize_row(GGML_TYPE_Q4_0, &src, &mut out).expect("dequantize");
    assert!(out[..32].iter().all(|v| *v == 0.0));
    assert!(out[32..].iter().all(|v| *v == -2.0));
}

#[test]
fn float_rows_read_exactly() {
    let vals = [1.5f32, -0.0, 3.25, -7.0];
    let f32_src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = [0f32; 4];
    dequantize_row(GGML_TYPE_F32, &f32_src, &mut out).expect("f32");
    assert_eq!(out, vals);

    let f16_src: Vec<u8> = [0x3E00u16, 0x8000, 0x4280, 0xC700]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    dequantize_row(GGML_TYPE_F16, &f16_src, &mut out).expect("f16");
    assert_eq!(out, vals);

    let bf16_src: Vec<u8> = vals
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    dequantize_row(GGML_TYPE_BF16, &bf16_src, &mut out).expect("bf16");
    assert_eq!(out, vals);
}

#[test]
fn row_bytes_per_type() {
    assert_eq!(row_bytes(GGML_TYPE_Q4_0, 64), Ok(36));
    assert_eq!(row_bytes(GGML_TYPE_Q8_0, 64), Ok(68));
    assert_eq!(row_bytes(GGML_TYPE_F16, 3), Ok(6));
    assert_eq!(row_bytes(GGML_TYPE_BF16, 3), Ok(6));
    assert_eq!(row_bytes(GGML_TYPE_F32, 3), Ok(12));
}

#[test]
fn quantized_row_not_a_whole_number_of_blocks_refused() {
    assert_eq!(
        row_bytes(GGML_TYPE_Q4_0, 33),
        Err(QuantError::RowLen { len: 33, block: 32 })
    );
    let mut out = [0f32; 33];
    assert!(dequantize_row(GGML_TYPE_Q8_0, &[0u8; 34], &mut out).is_err());
}

#[test]
fn wrong_byte_count_refused() {
    let mut out = [0f32; 32];
    assert_eq!(
        dequantize_row(GGML_TYPE_Q4_0, &[0u8; 17], &mut out),
        Err(QuantError::Bytes { have: 17, need: 18 })
    );
    assert_eq!(
        dequantize_row(GGML_TYPE_Q4_0, &[0u8; 19], &mut out),
        Err(QuantError::Bytes { have: 19, need: 18 })
    );
}

#[test]
fn unknown_type_refused() {
    // 12 is Q4_K: E4B has none, and the engine does not guess at a layout.
    assert_eq!(row_bytes(12, 256), Err(QuantError::Type(12)));
    let mut out = [0f32; 256];
    assert_eq!(
        dequantize_row(12, &[0u8; 144], &mut out),
        Err(QuantError::Type(12))
    );
}

#[test]
fn row_bytes_overflow_refused() {
    assert_eq!(
        row_bytes(GGML_TYPE_F32, usize::MAX),
        Err(QuantError::Overflow)
    );
    assert_eq!(
        row_bytes(GGML_TYPE_Q8_0, usize::MAX / 32 * 32),
        Err(QuantError::Overflow)
    );
}
