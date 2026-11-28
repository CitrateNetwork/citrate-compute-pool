use super::*;
use crate::gguf::{encode_f32, read_header, OutTensor};
use std::io::Cursor;

/// A tensor to put in a fixture: name and GGML dims; values are zeros.
type T = (&'static str, Vec<u64>);

fn model_kv(arch: &str) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str(arch.into())),
        ("general.type".into(), Value::Str("model".into())),
    ]
}

fn adapter_kv(arch: &str) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str(arch.into())),
        ("general.type".into(), Value::Str("adapter".into())),
        ("adapter.type".into(), Value::Str("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(16.0)),
    ]
}

fn header(kv: &[(String, Value)], tensors: &[T]) -> Gguf {
    let values: Vec<Vec<f32>> = tensors
        .iter()
        .map(|(_, d)| vec![0.0; d.iter().product::<u64>() as usize])
        .collect();
    let out: Vec<OutTensor<'_>> = tensors
        .iter()
        .zip(values.iter())
        .map(|((name, dims), v)| OutTensor {
            name,
            dims,
            values: v,
        })
        .collect();
    let bytes = encode_f32(kv, &out).expect("encode");
    read_header(Cursor::new(bytes)).expect("read back")
}

/// A small stand-in for a Gemma 4 base: one attention weight, a norm vector and the embedding,
/// in llama.cpp's GGML dims (`[n_in, n_out]`; the embedding is `[n_embd, n_vocab]`).
fn base() -> Gguf {
    header(
        &model_kv("gemma4"),
        &[
            ("token_embd.weight", vec![8, 20]),
            ("blk.0.attn_norm.weight", vec![8]),
            ("blk.0.attn_q.weight", vec![8, 6]),
            ("blk.0.ffn_down.weight", vec![12, 8]),
        ],
    )
}

/// Rank-2 adapter on `attn_q`: `lora_a` is `[n_in, r]`, `lora_b` is `[r, n_out]`.
fn good_pair() -> Vec<T> {
    vec![
        ("blk.0.attn_q.weight.lora_a", vec![8, 2]),
        ("blk.0.attn_q.weight.lora_b", vec![2, 6]),
    ]
}

fn adapter(tensors: &[T]) -> Gguf {
    header(&adapter_kv("gemma4"), tensors)
}

fn layout_err(base: &Gguf, adapter: &Gguf) -> String {
    match check_layout(base, adapter) {
        Err(ProbeError::Layout(m)) => m,
        other => panic!("expected a layout error, got {other:?}"),
    }
}

#[test]
fn start_adapter_layout_checked_against_base() {
    let b = base();
    assert_eq!(
        check_layout(&b, &adapter(&good_pair())).expect("fits"),
        ("gemma4".to_string(), 1)
    );

    let mut two = good_pair();
    two.push(("blk.0.ffn_down.weight.lora_a", vec![12, 4]));
    two.push(("blk.0.ffn_down.weight.lora_b", vec![4, 8]));
    assert_eq!(check_layout(&b, &adapter(&two)).expect("fits").1, 2);

    // The embedding follows llama.cpp's flipped rule: a is [r, n_vocab], b is [r, n_embd].
    let embd = vec![
        ("token_embd.weight.lora_a", vec![3, 20]),
        ("token_embd.weight.lora_b", vec![3, 8]),
    ];
    assert_eq!(check_layout(&b, &adapter(&embd)).expect("fits").1, 1);

    let cases: Vec<(Vec<T>, &str)> = vec![
        (
            vec![
                ("blk.9.attn_q.weight.lora_a", vec![8, 2]),
                ("blk.9.attn_q.weight.lora_b", vec![2, 6]),
            ],
            "is not a tensor of the base model",
        ),
        (
            vec![
                ("blk.0.attn_q.weight.lora_a", vec![7, 2]),
                ("blk.0.attn_q.weight.lora_b", vec![2, 6]),
            ],
            "does not fit",
        ),
        (
            vec![
                ("blk.0.attn_q.weight.lora_a", vec![8, 2]),
                ("blk.0.attn_q.weight.lora_b", vec![2, 5]),
            ],
            "does not fit",
        ),
        (
            vec![
                ("blk.0.attn_q.weight.lora_a", vec![8, 2]),
                ("blk.0.attn_q.weight.lora_b", vec![3, 6]),
            ],
            "does not fit",
        ),
        (
            // Not transposed: the old `finetune` example's layout, which llama.cpp refuses.
            vec![
                ("blk.0.attn_q.weight.lora_a", vec![2, 8]),
                ("blk.0.attn_q.weight.lora_b", vec![6, 2]),
            ],
            "does not fit",
        ),
        (
            vec![
                ("token_embd.weight.lora_a", vec![3, 20]),
                ("token_embd.weight.lora_b", vec![2, 8]),
            ],
            "does not fit",
        ),
        (
            vec![("blk.0.attn_q.weight.lora_a", vec![8, 2])],
            "has no lora_b",
        ),
        (
            vec![("blk.0.attn_q.weight.lora_b", vec![2, 6])],
            "has no lora_a",
        ),
        (
            vec![
                ("blk.0.attn_norm.weight.lora_a", vec![8, 1]),
                ("blk.0.attn_norm.weight.lora_b", vec![1, 1]),
            ],
            "LoRA adapts matrices",
        ),
        (
            vec![("blk.0.attn_norm.weight", vec![8])],
            "is neither a lora_a nor a lora_b",
        ),
        (
            vec![
                ("blk.0.attn_q.weight.lora_a", vec![8, 2, 1]),
                ("blk.0.attn_q.weight.lora_b", vec![2, 6]),
            ],
            "has 3 dimensions",
        ),
        (vec![], "has no LoRA tensors"),
    ];
    for (tensors, want) in cases {
        let got = layout_err(&b, &adapter(&tensors));
        assert!(got.contains(want), "{tensors:?}: got {got:?}, want {want:?}");
    }
}

#[test]
fn the_files_must_be_a_model_and_an_adapter_for_it() {
    let b = base();
    let a = adapter(&good_pair());

    let other_arch = header(&adapter_kv("llama"), &good_pair());
    assert!(layout_err(&b, &other_arch).contains("is for llama, the base model is gemma4"));

    let not_lora = header(&model_kv("gemma4"), &good_pair());
    assert!(layout_err(&b, &not_lora).contains("not a LoRA adapter"));

    // An adapter handed over as the base model.
    assert!(layout_err(&a, &a).contains("is a LoRA adapter, not a model"));

    let no_arch = header(
        &[("general.type".into(), Value::Str("model".into()))],
        &[("blk.0.attn_q.weight", vec![8, 6])],
    );
    assert!(layout_err(&no_arch, &a).contains("names no general.architecture"));
}

#[test]
fn the_architecture_name_is_a_short_identifier() {
    let a = adapter(&good_pair());
    let (too_long, longest) = ("g".repeat(33), "g".repeat(32));
    for arch in [
        "",
        "Gemma4",
        "gemma4\u{1b}[31m",
        "gemma 4",
        "gemma4\n",
        too_long.as_str(),
    ] {
        let b = header(&model_kv(arch), &[("blk.0.attn_q.weight", vec![8, 6])]);
        assert!(
            layout_err(&b, &a).contains("not a short identifier"),
            "{arch:?}"
        );
    }
    for arch in ["gemma4", "llama", "qwen3moe", "t5encoder", longest.as_str()] {
        let b = header(&model_kv(arch), &[("blk.0.attn_q.weight", vec![8, 6])]);
        let a = header(&adapter_kv(arch), &good_pair());
        assert!(check_layout(&b, &a).is_ok(), "{arch:?}");
    }
}

#[test]
fn a_quantized_adapter_tensor_is_refused() {
    let b = base();
    let mut a = adapter(&good_pair());
    a.tensors[0].ggml_type = 2; // Q4_0
    assert!(layout_err(&b, &a).contains("only F32, F16 and BF16"));
}

#[test]
fn the_adapter_architecture_is_repeated_only_as_a_short_identifier() {
    let b = base();
    for arch in ["gemma4\u{1b}[31m", "gemma4\nforged line", "Gemma4", ""] {
        let a = header(&adapter_kv(arch), &good_pair());
        let m = layout_err(&b, &a);
        assert!(
            m.contains("is for an architecture that is not a short identifier"),
            "{m}"
        );
        assert!(!m.contains('\u{1b}') && !m.contains('\n'), "{m:?}");
    }
    let llama = header(&adapter_kv("llama"), &good_pair());
    assert!(layout_err(&b, &llama).contains("is for llama, the base model is gemma4"));
}

#[test]
fn a_truncated_adapter_is_refused_like_the_worker_refuses_it() {
    let values = [vec![0.0f32; 16], vec![0.0f32; 12]];
    let out = [
        OutTensor {
            name: "blk.0.attn_q.weight.lora_a",
            dims: &[8, 2],
            values: &values[0],
        },
        OutTensor {
            name: "blk.0.attn_q.weight.lora_b",
            dims: &[2, 6],
            values: &values[1],
        },
    ];
    let bytes = encode_f32(&adapter_kv("gemma4"), &out).expect("encode");
    let whole = read_header(Cursor::new(bytes.clone())).expect("read");
    assert!(check_layout(&base(), &whole).is_ok());
    // Keep the padded header and only part of the first tensor's data.
    let cut = usize::try_from(whole.data_offset).expect("offset") + 8;
    let truncated = read_header(Cursor::new(bytes[..cut].to_vec())).expect("header still reads");
    match check_layout(&base(), &truncated) {
        Err(ProbeError::Adapter(GgufError::TensorBounds(name))) => {
            assert_eq!(name, "blk.0.attn_q.weight.lora_a")
        }
        other => panic!("expected a tensor bounds error, got {other:?}"),
    }
}

#[test]
fn no_engine_means_the_member_wording_and_no_training() {
    let report = probe_headers(&base(), &adapter(&good_pair())).expect("probe");
    assert!(!report.can_train);
    assert!(report.reason.starts_with(CANNOT_TRAIN_YET), "{}", report.reason);
    assert!(report.reason.contains("gemma4"), "{}", report.reason);
    assert_eq!(report.architecture, "gemma4");
    assert_eq!(report.targets, 1);
    assert!(report.trainer.starts_with("citrate-lora-trainer "));

    let json: serde_json::Value = serde_json::to_value(&report).expect("json");
    let mut keys: Vec<&str> = json
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["architecture", "canTrain", "reason", "targets", "trainer"]
    );
    assert_eq!(json["canTrain"], serde_json::Value::Bool(false));
}

#[test]
fn the_member_wording_is_plain() {
    // Train together shows this sentence as is (L8 §4 WP23 risk): ASCII, no dashes.
    assert_eq!(
        CANNOT_TRAIN_YET,
        "This computer can't train this round's model yet"
    );
    let reason = verdict("gemma4").reason();
    assert!(reason.is_ascii(), "{reason}");
    assert!(!reason.contains(" - ") && !reason.contains("--"), "{reason}");
}

/// Property, enumerated: every rank and shape that follows llama.cpp's rule passes, and moving
/// any one of the four dims off it fails.
#[test]
fn property_llama_cpp_shape_rule() {
    let pair = |d: [u64; 4]| {
        adapter(&[
            ("blk.0.attn_v.weight.lora_a", vec![d[0], d[1]]),
            ("blk.0.attn_v.weight.lora_b", vec![d[2], d[3]]),
        ])
    };
    for n_in in 1u64..10 {
        for n_out in 1u64..10 {
            let b = header(&model_kv("gemma4"), &[("blk.0.attn_v.weight", vec![n_in, n_out])]);
            for r in 1u64..5 {
                let dims = [n_in, r, r, n_out];
                assert!(check_layout(&b, &pair(dims)).is_ok(), "{dims:?}");
                for which in 0..4 {
                    for delta in [1u64, 2] {
                        let mut off = dims;
                        off[which] += delta;
                        assert!(
                            matches!(check_layout(&b, &pair(off)), Err(ProbeError::Layout(_))),
                            "{off:?} on [{n_in}, {n_out}]"
                        );
                    }
                }
            }
        }
    }
}
