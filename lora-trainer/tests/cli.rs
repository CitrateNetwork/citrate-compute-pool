//! `citrate-lora-trainer` end to end, as the device worker and citrate-core run it: inputs in
//! the environment only, nothing else inherited.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use citrate_lora_trainer::gguf::{encode_f32, OutTensor, Value};
use citrate_lora_trainer::probe::CANNOT_TRAIN_YET;

const BIN: &str = env!("CARGO_BIN_EXE_citrate-lora-trainer");
const ROUND: &str = "0x00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

struct Fixture {
    dir: PathBuf,
}

fn write_gguf(path: &Path, kv: &[(String, Value)], tensors: &[(&str, Vec<u64>)]) {
    let values: Vec<Vec<f32>> = tensors
        .iter()
        .map(|(_, d)| vec![0.25; d.iter().product::<u64>() as usize])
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
    std::fs::write(path, encode_f32(kv, &out).expect("encode")).expect("write");
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("lora-trainer-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let s = |v: &str| Value::Str(v.into());
        write_gguf(
            &dir.join("base.gguf"),
            &[
                ("general.architecture".into(), s("gemma4")),
                ("general.type".into(), s("model")),
            ],
            &[("blk.0.attn_q.weight", vec![8, 6])],
        );
        write_gguf(
            &dir.join("start.gguf"),
            &[
                ("general.architecture".into(), s("gemma4")),
                ("general.type".into(), s("adapter")),
                ("adapter.type".into(), s("lora")),
            ],
            &[
                ("blk.0.attn_q.weight.lora_a", vec![8, 2]),
                ("blk.0.attn_q.weight.lora_b", vec![2, 6]),
            ],
        );
        std::fs::write(dir.join("data.jsonl"), b"{}\n").expect("dataset");
        Self { dir }
    }

    fn command(&self) -> Command {
        let mut c = Command::new(BIN);
        c.env_clear()
            .env("CITRATE_LORA_BASE_MODEL", self.dir.join("base.gguf"))
            .env("CITRATE_LORA_START_ADAPTER", self.dir.join("start.gguf"))
            .env("CITRATE_LORA_DATASET", self.dir.join("data.jsonl"))
            .env("CITRATE_LORA_OUT", self.out())
            .env("CITRATE_LORA_ROUND_ID", ROUND);
        c
    }

    fn out(&self) -> PathBuf {
        self.dir.join("out.gguf")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(c: &mut Command) -> Output {
    c.output().expect("run citrate-lora-trainer")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn train_mode_exits_with_the_reason_and_writes_nothing() {
    let fx = Fixture::new("train");
    let o = run(&mut fx.command());
    assert_eq!(o.status.code(), Some(3), "stderr: {}", stderr(&o));
    let err = stderr(&o);
    assert!(err.contains(CANNOT_TRAIN_YET), "{err}");
    assert!(err.contains("gemma4"), "{err}");
    assert!(o.stdout.is_empty());
    assert!(
        !fx.out().exists(),
        "no adapter is written by a trainer that did not train"
    );
}

#[test]
fn probe_mode_prints_one_json_report() {
    let fx = Fixture::new("probe");
    let o = run(fx
        .command()
        .arg("--probe")
        .env_remove("CITRATE_LORA_DATASET")
        .env_remove("CITRATE_LORA_OUT")
        .env_remove("CITRATE_LORA_ROUND_ID"));
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let text = String::from_utf8(o.stdout).expect("utf8");
    assert_eq!(text.lines().count(), 1, "{text}");
    let report: serde_json::Value = serde_json::from_str(text.trim()).expect("json");
    assert_eq!(report["canTrain"], serde_json::Value::Bool(false));
    assert_eq!(report["architecture"], "gemma4");
    assert_eq!(report["targets"], 1);
    let reason = report["reason"].as_str().expect("reason");
    assert!(reason.starts_with(CANNOT_TRAIN_YET), "{reason}");
}

#[test]
fn bad_inputs_exit_2_and_name_the_variable() {
    let fx = Fixture::new("bad");
    let o = run(fx.command().env_remove("CITRATE_LORA_DATASET"));
    assert_eq!(o.status.code(), Some(2));
    assert!(
        stderr(&o).contains("CITRATE_LORA_DATASET is not set"),
        "{}",
        stderr(&o)
    );

    let o = run(fx.command().env("CITRATE_LORA_ROUND_ID", "0xabc"));
    assert_eq!(o.status.code(), Some(2));
    assert!(
        stderr(&o).contains("CITRATE_LORA_ROUND_ID"),
        "{}",
        stderr(&o)
    );

    // The adapter handed over as the base model: a layout error, not a verdict.
    let o = run(fx
        .command()
        .env("CITRATE_LORA_BASE_MODEL", fx.dir.join("start.gguf")));
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("not a model"), "{}", stderr(&o));

    let o = run(fx
        .command()
        .env("CITRATE_LORA_BASE_MODEL", fx.dir.join("data.jsonl")));
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("the base model"), "{}", stderr(&o));
    assert!(!fx.out().exists());
}

#[test]
fn worker_key_in_the_environment_is_refused_without_echoing_it() {
    let fx = Fixture::new("key");
    // A stand-in value, built at run time: a key-shaped literal in the tree trips secret scanning.
    let secret = format!("0x{}", "5ac3".repeat(16));
    for args in [&[][..], &["--probe"][..]] {
        let o = run(fx.command().args(args).env("CITRATE_TRAINING_KEY", &secret));
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        let err = stderr(&o);
        assert!(err.contains("CITRATE_TRAINING_KEY"), "{err}");
        assert!(
            !err.contains(&secret[2..]),
            "the key's value must not be printed"
        );
        assert!(!String::from_utf8_lossy(&o.stdout).contains(&secret[2..]));
    }
}

#[test]
fn a_truncated_start_adapter_exits_2_in_both_modes() {
    let fx = Fixture::new("truncated");
    let path = fx.dir.join("start.gguf");
    let bytes = std::fs::read(&path).expect("read");
    // The two tensors' data is 4 * (16 + 12) bytes at the end; drop the last 20.
    std::fs::write(&path, &bytes[..bytes.len() - 20]).expect("truncate");
    for args in [&[][..], &["--probe"][..]] {
        let o = run(fx.command().args(args));
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", stderr(&o));
        assert!(
            stderr(&o).contains("lies outside the file"),
            "{}",
            stderr(&o)
        );
        assert!(o.stdout.is_empty(), "no report for a truncated adapter");
    }
    assert!(!fx.out().exists());
}

#[test]
fn an_adapter_architecture_with_control_characters_is_not_echoed() {
    let fx = Fixture::new("adapter-arch");
    let s = |v: &str| Value::Str(v.into());
    write_gguf(
        &fx.dir.join("start.gguf"),
        &[
            ("general.architecture".into(), s("gemma4\u{1b}[2J\nforged")),
            ("general.type".into(), s("adapter")),
            ("adapter.type".into(), s("lora")),
        ],
        &[
            ("blk.0.attn_q.weight.lora_a", vec![8, 2]),
            ("blk.0.attn_q.weight.lora_b", vec![2, 6]),
        ],
    );
    let o = run(fx.command().arg("--probe"));
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    let err = stderr(&o);
    assert!(err.contains("not a short identifier"), "{err}");
    assert!(
        !err.contains('\u{1b}') && !err.contains("forged"),
        "{err:?}"
    );
}

#[test]
fn an_unknown_argument_is_a_usage_error() {
    let fx = Fixture::new("usage");
    for args in [&["--train"][..], &["--probe", "extra"][..]] {
        let o = run(fx.command().args(args));
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(
            stderr(&o).contains("usage: citrate-lora-trainer"),
            "{}",
            stderr(&o)
        );
    }
}
