use super::*;
use crate::gguf::{encode_f32, read_header, OutTensor, Value};
use std::io::Cursor as IoCursor;

/// A Gemma 4 E4B-shaped toy: 4 blocks (sliding, global, sliding, global), the last 2 sharing KV,
/// embedding 8, feed-forward 16, 2 query heads, 1 KV head, head size 2 (sliding) and 4 (global),
/// per-layer input 2, vocabulary 10. The metadata keys are the ones the real
/// `gemma-4-E4B-it-Q4_0.gguf` header carries (read on build host 2, 2026-11-29).
fn toy_kv() -> Vec<(String, Value)> {
    let u = |v: u32| Value::U32(v);
    vec![
        ("general.architecture".into(), Value::Str("gemma4".into())),
        ("general.type".into(), Value::Str("model".into())),
        ("gemma4.block_count".into(), u(4)),
        ("gemma4.embedding_length".into(), u(8)),
        ("gemma4.feed_forward_length".into(), u(16)),
        ("gemma4.attention.head_count".into(), u(2)),
        ("gemma4.attention.head_count_kv".into(), u(1)),
        ("gemma4.attention.key_length".into(), u(4)),
        ("gemma4.attention.value_length".into(), u(4)),
        ("gemma4.attention.key_length_swa".into(), u(2)),
        ("gemma4.attention.value_length_swa".into(), u(2)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        (
            "gemma4.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        ),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
        ("gemma4.attention.sliding_window".into(), u(512)),
        ("gemma4.attention.shared_kv_layers".into(), u(2)),
        ("gemma4.embedding_length_per_layer_input".into(), u(2)),
        (
            "gemma4.attention.sliding_window_pattern".into(),
            Value::Array(
                7,
                vec![
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Bool(true),
                    Value::Bool(false),
                ],
            ),
        ),
    ]
}

/// Every tensor the toy needs, with GGML dims, all F32 (the engine reads F32 as well as the
/// real file's Q4_0, Q8_0 and BF16).
fn toy_tensors(skip: Option<&str>) -> Vec<(String, Vec<u64>)> {
    let (e, ff, h, kv, p, v, n) = (8u64, 16u64, 2u64, 1u64, 2u64, 10u64, 4u64);
    let mut t: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![e, v]),
        ("output_norm.weight".into(), vec![e]),
        ("per_layer_token_embd.weight".into(), vec![n * p, v]),
        ("per_layer_model_proj.weight".into(), vec![e, n * p]),
        ("per_layer_proj_norm.weight".into(), vec![p]),
        ("rope_freqs.weight".into(), vec![2]),
    ];
    for i in 0..n {
        let hd = if i % 2 == 0 { 2 } else { 4 };
        let b = |x: &str| format!("blk.{i}.{x}.weight");
        for (name, dims) in [
            ("attn_norm", vec![e]),
            ("attn_q", vec![e, h * hd]),
            ("attn_q_norm", vec![hd]),
            ("attn_output", vec![h * hd, e]),
            ("ffn_norm", vec![e]),
            ("ffn_gate", vec![e, ff]),
            ("ffn_up", vec![e, ff]),
            ("ffn_down", vec![ff, e]),
            ("post_attention_norm", vec![e]),
            ("post_ffw_norm", vec![e]),
            ("post_norm", vec![e]),
            ("inp_gate", vec![e, p]),
            ("proj", vec![p, e]),
            ("layer_output_scale", vec![1]),
        ] {
            t.push((b(name), dims));
        }
        if i < 2 {
            t.push((b("attn_k"), vec![e, kv * hd]));
            t.push((b("attn_v"), vec![e, kv * hd]));
            t.push((b("attn_k_norm"), vec![hd]));
        }
    }
    t.retain(|(name, _)| Some(name.as_str()) != skip);
    t
}

fn toy(kv: Vec<(String, Value)>, tensors: Vec<(String, Vec<u64>)>) -> crate::gguf::Gguf {
    let values: Vec<Vec<f32>> = tensors
        .iter()
        .map(|(_, d)| vec![0.0; d.iter().product::<u64>() as usize])
        .collect();
    let outs: Vec<OutTensor<'_>> = tensors
        .iter()
        .zip(&values)
        .map(|((name, dims), v)| OutTensor {
            name,
            dims,
            values: v,
        })
        .collect();
    let bytes = encode_f32(&kv, &outs).expect("encode");
    read_header(IoCursor::new(bytes)).expect("header")
}

#[test]
fn the_config_reads_the_real_metadata_keys() {
    let g = toy(toy_kv(), toy_tensors(None));
    let c = Gemma4Config::from_gguf(&g).expect("config");
    assert_eq!(
        (c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv),
        (4, 8, 16, 2, 1)
    );
    assert_eq!(
        (c.head_dim, c.head_dim_swa, c.per_layer_input, c.vocab),
        (4, 2, 2, 10)
    );
    assert_eq!((c.sliding_window, c.shared_kv_layers), (512, 2));
    assert_eq!(
        (c.rope_base, c.rope_base_swa, c.softcap),
        (1_000_000.0, 10_000.0, 30.0)
    );
    assert_eq!(c.swa_pattern, vec![true, false, true, false]);
}

#[test]
fn layers_know_their_kind_and_where_their_kv_comes_from() {
    let c = Gemma4Config::from_gguf(&toy(toy_kv(), toy_tensors(None))).expect("config");
    let l = |i| c.layer(i).expect("layer");
    assert_eq!((l(0).sliding, l(0).head_dim, l(0).kv_from), (true, 2, 0));
    assert_eq!((l(1).sliding, l(1).head_dim, l(1).kv_from), (false, 4, 1));
    // Shared layers reuse the KV of the last KV-owning layer of the same kind.
    assert_eq!((l(2).sliding, l(2).kv_from), (true, 0));
    assert_eq!((l(3).sliding, l(3).kv_from), (false, 1));
    assert!(c.layer(4).is_err());
}

#[test]
fn the_layout_check_passes_a_complete_model_and_names_a_missing_tensor() {
    let g = toy(toy_kv(), toy_tensors(None));
    let c = Gemma4Config::from_gguf(&g).expect("config");
    c.check_layout(&g).expect("complete");
    check_bounds(&g).expect("every tensor's data lies inside the file");
    let g = toy(toy_kv(), toy_tensors(Some("blk.1.attn_v.weight")));
    let e = c.check_layout(&g).expect_err("missing");
    assert!(e.to_string().contains("blk.1.attn_v.weight"), "{e}");
}

#[test]
fn a_tensor_whose_dims_overflow_is_refused_not_wrapped() {
    // Review of #55: [32, 2^40, 2^40] multiplies past u64. Unchecked, the product panics in a
    // test build and wraps in release, and a wrapped small extent would pass the file-length check.
    let mut g = toy(toy_kv(), toy_tensors(None));
    g.tensors[0].dims = vec![32, 1 << 40, 1 << 40];
    let e = check_bounds(&g).expect_err("an overflowing extent is refused");
    assert!(e.to_string().contains("overflows"), "{e}");
    // A row length past usize on a 32-bit target, or a row-bytes product past u64, is refused too.
    let mut g = toy(toy_kv(), toy_tensors(None));
    g.tensors[0].dims = vec![u64::MAX - 31, 1];
    assert!(check_bounds(&g).is_err());
    // The overflowing tensor is named.
    let mut g = toy(toy_kv(), toy_tensors(None));
    let name = g.tensors[0].name.clone();
    g.tensors[0].dims = vec![32, u64::MAX, 2];
    let e = check_bounds(&g).expect_err("overflow");
    assert!(e.to_string().contains(&name), "{e}");
}

#[test]
fn a_tensor_of_the_wrong_shape_or_type_is_named() {
    let mut t = toy_tensors(None);
    for (name, dims) in t.iter_mut() {
        if name == "blk.3.attn_q.weight" {
            *dims = vec![8, 6];
        }
    }
    let g = toy(toy_kv(), t);
    let c = Gemma4Config::from_gguf(&g).expect("config");
    let e = c.check_layout(&g).expect_err("wrong shape");
    assert!(e.to_string().contains("blk.3.attn_q.weight"), "{e}");
}

#[test]
fn a_shared_layer_that_carries_its_own_kv_is_refused() {
    let mut t = toy_tensors(None);
    t.push(("blk.3.attn_k.weight".into(), vec![8, 4]));
    let g = toy(toy_kv(), t);
    let c = Gemma4Config::from_gguf(&g).expect("config");
    assert!(
        c.check_layout(&g).is_err(),
        "a shared-KV layer has no K of its own"
    );
}

#[test]
fn a_header_whose_derived_dims_overflow_is_refused_not_wrapped() {
    // Review 2 of #55: head_count is bound by no tensor of its own. With head_count =
    // head_count_kv = 2^62 and key_length 4, head_count x key_length passes u64; unchecked it
    // panics in a test build and wraps to 0 in release, so an attn_q of dims [e, 0] would pass.
    let kv: Vec<(String, Value)> = toy_kv()
        .into_iter()
        .map(|(k, v)| match k.as_str() {
            "gemma4.attention.head_count" | "gemma4.attention.head_count_kv" => (k, Value::U64(1 << 62)),
            _ => (k, v),
        })
        .collect();
    let g = toy(kv, toy_tensors(None));
    let r = Gemma4Config::from_gguf(&g).and_then(|c| c.check_layout(&g));
    let e = r.expect_err("an overflowing derived dim is refused");
    assert!(e.to_string().contains("overflows"), "{e}");
}

#[test]
fn a_zero_vocabulary_is_refused() {
    let mut t = toy_tensors(None);
    for (name, dims) in t.iter_mut() {
        if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
            dims[1] = 0;
        }
    }
    let e = Gemma4Config::from_gguf(&toy(toy_kv(), t)).expect_err("vocabulary 0");
    assert!(e.to_string().contains("vocabulary"), "{e}");
}

#[test]
fn bad_metadata_is_refused_by_name() {
    for (key, value) in [
        ("general.architecture", Value::Str("llama".into())),
        ("gemma4.block_count", Value::U32(0)),
        ("gemma4.attention.head_count_kv", Value::U32(3)),
        ("gemma4.attention.shared_kv_layers", Value::U32(4)),
        ("gemma4.final_logit_softcapping", Value::F32(f32::NAN)),
        // Review 2 of #55: an F64 is narrowed to f32 before it is checked, so a value past f32's
        // range (inf) or below its smallest positive (0) is refused, not passed through.
        ("gemma4.rope.freq_base", Value::F64(1e39)),
        ("gemma4.attention.layer_norm_rms_epsilon", Value::F64(1e-50)),
        // RoPE rotates pairs: an odd head size is refused.
        ("gemma4.attention.key_length", Value::U32(5)),
        (
            "gemma4.attention.sliding_window_pattern",
            Value::Array(7, vec![Value::Bool(true)]),
        ),
    ] {
        let kv: Vec<(String, Value)> = toy_kv()
            .into_iter()
            .map(|(k, v)| if k == key { (k, value.clone()) } else { (k, v) })
            .collect();
        let e = Gemma4Config::from_gguf(&toy(kv, toy_tensors(None))).expect_err(key);
        assert!(
            e.to_string().contains(key) || key == "general.architecture",
            "{key}: {e}"
        );
    }
    let kv: Vec<(String, Value)> = toy_kv()
        .into_iter()
        .filter(|(k, _)| k != "gemma4.rope.freq_base_swa")
        .collect();
    let e = Gemma4Config::from_gguf(&toy(kv, toy_tensors(None))).expect_err("missing key");
    assert!(e.to_string().contains("gemma4.rope.freq_base_swa"), "{e}");
}

/// Evidence, not a unit test: with `CITRATE_E4B_HEADER` naming the first 24 MiB of the real
/// `gemma-4-E4B-it-Q4_0.gguf` (build host 2), the config reads as the ADR records it. Skipped
/// when the variable is unset; the toy tests above cover the logic.
#[test]
fn the_real_e4b_header_reads_as_the_adr_records() {
    let Some(path) = std::env::var_os("CITRATE_E4B_HEADER") else {
        eprintln!("skipped: CITRATE_E4B_HEADER is not set");
        return;
    };
    let g = crate::gguf::read_header_path(std::path::Path::new(&path)).expect("header");
    let c = Gemma4Config::from_gguf(&g).expect("config");
    assert_eq!(
        (c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv),
        (42, 2560, 10240, 8, 2)
    );
    assert_eq!(
        (c.head_dim, c.head_dim_swa, c.per_layer_input, c.vocab),
        (512, 256, 256, 262_144)
    );
    assert_eq!((c.sliding_window, c.shared_kv_layers), (512, 18));
    assert_eq!(
        c.swa_pattern.iter().filter(|s| !**s).count(),
        7,
        "7 global layers in 42"
    );
    c.check_layout(&g)
        .expect("every E4B tensor present with its shape and a type the engine reads");
}
