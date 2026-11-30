use super::*;
use crate::coordinator_protocol::{Capability, JobSpec};
use crate::fl::belnap::{ConfidenceRule, WeightRule};
use crate::fl::gguf::{encode_f32, OutTensor, Value};
use crate::fl::round::RoundConfig;
use crate::fl::trainer::TrainError;

/// A throwaway key built at run time (no key material in the source).
pub(crate) fn test_wallet(n: u64) -> Wallet {
    Wallet::from_hex(&format!("{:064x}", 0x1000 + n)).expect("wallet")
}

fn kv() -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str("gemma4".into())),
        ("general.type".into(), Value::Str("adapter".into())),
        ("adapter.type".into(), Value::Str("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(16.0)),
    ]
}

fn adapter_bytes(a: &[f32], b: &[f32]) -> Vec<u8> {
    encode_f32(
        &kv(),
        &[
            OutTensor {
                name: "blk.0.attn_v.weight.lora_a",
                dims: &[4, 2],
                values: a,
            },
            OutTensor {
                name: "blk.0.attn_v.weight.lora_b",
                dims: &[2, 4],
                values: b,
            },
        ],
    )
    .expect("encode")
}

/// Test double: "trains" by adding a fixed step to every lora_b value, or
/// writes a differently shaped adapter when asked to.
struct StepTrainer {
    step: f32,
    wrong_shape: bool,
}

#[async_trait::async_trait]
impl LoraTrainer for StepTrainer {
    fn id(&self) -> String {
        "step-trainer-test".into()
    }
    async fn train(&self, req: &TrainRequest) -> Result<(), TrainError> {
        let a = [0.01f32; 8];
        let bytes = if self.wrong_shape {
            encode_f32(
                &kv(),
                &[OutTensor {
                    name: "blk.0.attn_v.weight.lora_a",
                    dims: &[8],
                    values: &a,
                }],
            )
            .expect("encode")
        } else {
            adapter_bytes(&a, &[self.step; 8])
        };
        std::fs::write(&req.out, bytes)?;
        Ok(())
    }
}

struct Fixture {
    dir: PathBuf,
    cfg: RoundConfig,
    device: DeviceConfig,
    wallet: Wallet,
}

const DATASET: &str = r#"{"messages":[{"role":"user","content":"mint"},{"role":"assistant","content":"done"}],"metadata":{"model":"m","workflow":"hello-mint","step":"deploy","verifiers":["forge-test"]}}
{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}],"metadata":{"model":"m","workflow":null,"step":null,"verifiers":["exit-code"]}}
"#;

fn fixture(tag: &str) -> Fixture {
    let dir = std::env::temp_dir().join(format!("fl-runner-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let wallet = test_wallet(1);
    let me = wallet.address().to_fixed_bytes();
    let base = b"not really a model, but hash-verified".to_vec();
    let start = adapter_bytes(&[0.01; 8], &[0.0; 8]);
    let mut roster = vec![me, [0x01; 20], [0xfe; 20]];
    roster.sort();
    let cfg = RoundConfig {
        chain_id: 1337,
        ledger: [0x11; 20],
        cluster_id: [0x22; 32],
        base_model_sha256: sha256(&base),
        start_adapter_sha256: sha256(&start),
        roster,
        min_participants: 3,
        chunk_dim: 4,
        value_scale_log2: 8,
        threshold_pos: 32768,
        threshold_neg: -32768,
        confidence: ConfidenceRule::Nonzero,
        weight: WeightRule::Uniform,
        max_values: 1 << 20,
        clip_l2: 1 << 40,
    };
    let device = DeviceConfig {
        store: dir.join("store"),
        dataset: dir.join("export.jsonl"),
        dataset_kind: DatasetKind::Export,
        consent_file: Some(dir.join("consent.json")),
    };
    std::fs::create_dir_all(dir.join("store/models")).expect("models");
    std::fs::create_dir_all(dir.join("store/adapters")).expect("adapters");
    std::fs::write(device.model_path(&cfg.base_model_sha256), &base).expect("base");
    std::fs::write(device.adapter_path(&cfg.start_adapter_sha256), &start).expect("start");
    std::fs::write(&device.dataset, DATASET).expect("dataset");
    let round = cfg.round_id(0);
    std::fs::write(
        dir.join("consent.json"),
        format!("{{\"rounds\":[\"{}\"]}}", hex0x(&round)),
    )
    .expect("consent");
    Fixture {
        dir,
        cfg,
        device,
        wallet,
    }
}

fn job(cfg: &RoundConfig) -> JobSpec {
    JobSpec::new(
        "fl-0-0",
        Capability::Federated,
        serde_json::to_value(LoraDeltaPayload::new(cfg.clone(), 0)).expect("payload"),
    )
}

fn runner(f: &Fixture, trainer: Option<Box<dyn LoraTrainer>>) -> LoraDeltaRunner {
    LoraDeltaRunner::new(f.device.clone(), trainer, f.wallet.clone())
}

fn step(step: f32) -> Option<Box<dyn LoraTrainer>> {
    Some(Box::new(StepTrainer {
        step,
        wrong_shape: false,
    }))
}

#[tokio::test]
async fn a_round_produces_a_signed_verifiable_delta() {
    let f = fixture("ok");
    let out = runner(&f, step(0.5)).run(&job(&f.cfg)).await.expect("run");
    let r = &out.result;
    // The signature recovers to this device.
    let who = Wallet::recover_address(&r.digest(), &hex::decode(&r.signature[2..]).expect("hex"))
        .expect("recover");
    assert_eq!(who, f.wallet.address());
    // The artifact is what the result commits to.
    assert_eq!(sha256(&out.artifact), r.delta_sha256);
    let art = Artifact::decode(&out.artifact, f.cfg.max_values).expect("decode");
    assert_eq!(art.round_id, f.cfg.round_id(0));
    assert_eq!(art.worker, f.wallet.address().to_fixed_bytes());
    assert_eq!(delta::delta_root(&art.values, 4).expect("root"), r.delta_root);
    // lora_a did not move; every lora_b moved by 0.5 * 2^8 on the Q16 grid.
    assert_eq!(&art.values[..8], &[0; 8]);
    assert_eq!(&art.values[8..], &[128 * 65536; 8]);
    assert_eq!(r.examples, 2);
    assert_eq!(r.trainer, "step-trainer-test");
    // The submission payload parses back to the same result.
    let back: LoraDeltaResult = serde_json::from_str(&out.result_json).expect("json");
    assert_eq!(&back, r);
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn a_device_off_the_roster_declines() {
    let mut f = fixture("roster");
    f.wallet = test_wallet(2);
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::NotInRoster(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn without_consent_for_this_round_the_device_declines() {
    let f = fixture("consent");
    std::fs::write(f.dir.join("consent.json"), r#"{"rounds":[]}"#).expect("consent");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::NoConsent(_))
    ));
    std::fs::remove_file(f.dir.join("consent.json")).expect("rm");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::NoConsent(_))
    ));
    let mut no_file = runner(&f, step(0.5));
    no_file.device.consent_file = None;
    assert!(matches!(
        no_file.run(&job(&f.cfg)).await,
        Err(LoraRunError::NoConsent(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn a_second_job_of_the_same_round_is_left_for_another_device() {
    let f = fixture("twice");
    let r = runner(&f, step(0.5));
    r.run(&job(&f.cfg)).await.expect("first");
    r.mark_contributed(&f.cfg.round_id(0)).expect("mark");
    assert!(matches!(
        r.run(&job(&f.cfg)).await,
        Err(LoraRunError::AlreadyContributed(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn no_trainer_means_an_honest_decline() {
    let f = fixture("notrainer");
    assert!(matches!(
        runner(&f, None).run(&job(&f.cfg)).await,
        Err(LoraRunError::NoTrainer)
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn unstaged_or_wrong_inputs_are_refused_before_training() {
    let f = fixture("inputs");
    std::fs::write(f.device.model_path(&f.cfg.base_model_sha256), b"swapped").expect("swap");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::HashMismatch { .. })
    ));
    std::fs::remove_file(f.device.model_path(&f.cfg.base_model_sha256)).expect("rm");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::NotStaged { .. })
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn only_verified_trajectories_are_trained_on() {
    let f = fixture("data");
    std::fs::write(
        &f.device.dataset,
        r#"{"messages":[{"role":"user","content":"x"}],"metadata":{"model":"m","workflow":null,"step":null,"verifiers":[]}}"#,
    )
    .expect("write");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::Dataset(_))
    ));
    std::fs::write(&f.device.dataset, "free text, not an export\n").expect("write");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::Dataset(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn a_trained_adapter_of_another_shape_is_refused() {
    let f = fixture("shape");
    let t: Option<Box<dyn LoraTrainer>> = Some(Box::new(StepTrainer {
        step: 0.5,
        wrong_shape: true,
    }));
    assert!(matches!(
        runner(&f, t).run(&job(&f.cfg)).await,
        Err(LoraRunError::Adapter(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn a_tampered_payload_is_refused() {
    let f = fixture("payload");
    let mut j = job(&f.cfg);
    j.payload["ordinal"] = serde_json::json!(1);
    assert!(matches!(
        runner(&f, step(0.5)).run(&j).await,
        Err(LoraRunError::BadPayload(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[test]
fn the_export_check_reads_the_s9_3_shape() {
    assert_eq!(verify_dataset(DATASET.as_bytes()), Ok(2));
    let system = r#"{"messages":[{"role":"system","content":"s"}],"metadata":{"model":"m","workflow":null,"step":null,"verifiers":["v"]}}"#;
    assert!(verify_dataset(system.as_bytes()).is_err());
    assert!(verify_dataset(b"").is_err());
    assert!(verify_dataset(&[0xff, 0xfe]).is_err());
}

#[tokio::test]
async fn an_unreadable_consent_file_is_an_error_not_a_silent_no() {
    let f = fixture("consent-io");
    // A directory where the consent file should be: reading it fails with something other
    // than NotFound, which must surface instead of reading as "no consent".
    let _ = std::fs::remove_file(f.dir.join("consent.json"));
    std::fs::create_dir_all(f.dir.join("consent.json")).expect("dir");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job(&f.cfg)).await,
        Err(LoraRunError::Io(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

// ── Managed mode: one core-exported dataset version in the mount (L8-WP22) ──

fn vector_file(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fl/manifest-v1")
            .join(name),
    )
    .expect("vector file")
}

/// The fixture, switched to managed mode with the shared manifest-v1 vector in the mount.
fn managed_fixture(tag: &str) -> Fixture {
    let mut f = fixture(tag);
    let mount = f.dir.join("mount");
    std::fs::create_dir_all(&mount).expect("mount");
    std::fs::write(mount.join("manifest.json"), vector_file("manifest.json")).expect("m");
    std::fs::write(mount.join("rows.jsonl"), vector_file("rows.jsonl")).expect("r");
    f.device.dataset = mount;
    f.device.dataset_kind = DatasetKind::Mount;
    f
}

fn class_job(cfg: &RoundConfig, class: Option<&str>) -> JobSpec {
    let mut p = LoraDeltaPayload::new(cfg.clone(), 0);
    p.data_class = class.map(str::to_string);
    JobSpec::new(
        "fl-0-0",
        Capability::Federated,
        serde_json::to_value(p).expect("payload"),
    )
}

/// Records what the trainer was handed.
struct SeenTrainer {
    seen: std::sync::Arc<parking_lot::Mutex<Option<(PathBuf, String)>>>,
}

#[async_trait::async_trait]
impl LoraTrainer for SeenTrainer {
    fn id(&self) -> String {
        "seen-trainer-test".into()
    }
    async fn train(&self, req: &TrainRequest) -> Result<(), TrainError> {
        *self.seen.lock() = Some((req.dataset.clone(), req.dataset_format.clone()));
        std::fs::write(&req.out, adapter_bytes(&[0.01f32; 8], &[0.25; 8]))?;
        Ok(())
    }
}

#[tokio::test]
async fn a_managed_round_trains_on_the_exported_version() {
    let f = managed_fixture("managed-ok");
    let seen = std::sync::Arc::new(parking_lot::Mutex::new(None));
    let t: Option<Box<dyn LoraTrainer>> = Some(Box::new(SeenTrainer { seen: seen.clone() }));
    let out = runner(&f, t)
        .run(&class_job(&f.cfg, Some("orchard-notes")))
        .await
        .expect("run");
    let rows = vector_file("rows.jsonl");
    assert_eq!(out.result.dataset_sha256, sha256(&rows));
    assert_eq!(out.result.examples, 3);
    let (path, format) = seen.lock().clone().expect("trained");
    assert_eq!(path, f.device.dataset.join("rows.jsonl"));
    assert_eq!(format, "citrate.dataset.manifest.v1");
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn manifest_v1_hash_checked_before_training() {
    let f = managed_fixture("managed-hash");
    let mut rows = vector_file("rows.jsonl");
    rows[30] ^= 0x01;
    std::fs::write(f.device.dataset.join("rows.jsonl"), rows).expect("swap");
    match runner(&f, step(0.5))
        .run(&class_job(&f.cfg, Some("orchard-notes")))
        .await
    {
        Err(LoraRunError::Dataset(e)) => assert!(e.contains("contentHash"), "{e}"),
        other => panic!("expected a contentHash refusal, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn data_class_must_match_round() {
    let f = managed_fixture("managed-class");
    // Another class.
    match runner(&f, step(0.5))
        .run(&class_job(&f.cfg, Some("support-tickets")))
        .await
    {
        Err(LoraRunError::Dataset(e)) => {
            assert!(e.contains("\"orchard-notes\"") && e.contains("\"support-tickets\""), "{e}")
        }
        other => panic!("expected a data class refusal, got {other:?}"),
    }
    // No class named: nothing can match.
    match runner(&f, step(0.5)).run(&class_job(&f.cfg, None)).await {
        Err(LoraRunError::Dataset(e)) => assert!(e.contains("no data class"), "{e}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // A trajectory export is the hermes-conversations class, and only that.
    std::fs::remove_file(f.device.dataset.join("manifest.json")).expect("rm");
    std::fs::remove_file(f.device.dataset.join("rows.jsonl")).expect("rm");
    std::fs::write(f.device.dataset.join("trajectories.jsonl"), DATASET).expect("export");
    assert!(matches!(
        runner(&f, step(0.5))
            .run(&class_job(&f.cfg, Some("orchard-notes")))
            .await,
        Err(LoraRunError::Dataset(_))
    ));
    let out = runner(&f, step(0.5))
        .run(&class_job(&f.cfg, Some("hermes-conversations")))
        .await
        .expect("trajectory export");
    assert_eq!(out.result.examples, 2);
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[tokio::test]
async fn the_mount_holds_one_layout_and_nothing_else() {
    let f = managed_fixture("managed-layout");
    let job = class_job(&f.cfg, Some("orchard-notes"));
    // A stray file beside the version.
    std::fs::write(f.device.dataset.join("v1.rows.jsonl"), b"").expect("stray");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::Dataset(_))
    ));
    std::fs::remove_file(f.device.dataset.join("v1.rows.jsonl")).expect("rm");
    // Both layouts at once.
    std::fs::write(f.device.dataset.join("trajectories.jsonl"), DATASET).expect("both");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::Dataset(_))
    ));
    std::fs::remove_file(f.device.dataset.join("trajectories.jsonl")).expect("rm");
    // A subdirectory, or a symlink in place of the rows.
    std::fs::create_dir_all(f.device.dataset.join("more")).expect("dir");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::Dataset(_))
    ));
    std::fs::remove_dir_all(f.device.dataset.join("more")).expect("rm");
    let rows = f.device.dataset.join("rows.jsonl");
    let real = f.dir.join("elsewhere.jsonl");
    std::fs::rename(&rows, &real).expect("mv");
    std::os::unix::fs::symlink(&real, &rows).expect("symlink");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::Dataset(_))
    ));
    // An empty or missing mount.
    std::fs::remove_dir_all(&f.device.dataset).expect("rm");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::NotStaged { .. })
    ));
    std::fs::create_dir_all(&f.device.dataset).expect("mk");
    assert!(matches!(
        runner(&f, step(0.5)).run(&job).await,
        Err(LoraRunError::Dataset(_))
    ));
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// The first refusal a run stops at, by variant name, or "Ok".
async fn first_refusal(r: &LoraDeltaRunner, j: &JobSpec) -> String {
    match r.run(j).await {
        Ok(_) => "Ok".into(),
        Err(e) => format!("{e:?}"),
    }
}

/// Characterization: the refusal order 1-7 in the module header, in both modes. Every check is
/// broken at once, then fixed one at a time; each run must stop at the next check in order.
#[tokio::test]
async fn characterization_refusal_order_is_unchanged() {
    for managed in [false, true] {
        let tag = if managed { "order-managed" } else { "order-operator" };
        let f = if managed {
            managed_fixture(tag)
        } else {
            fixture(tag)
        };
        let good = class_job(&f.cfg, Some("orchard-notes"));
        let mut bad_payload = good.clone();
        bad_payload.payload["ordinal"] = serde_json::json!(1);
        let mut r = runner(&f, None);
        // Break 2-7.
        r.wallet = test_wallet(2);
        std::fs::write(f.dir.join("consent.json"), r#"{"rounds":[]}"#).expect("consent");
        r.mark_contributed(&f.cfg.round_id(0)).expect("mark");
        let base = f.device.model_path(&f.cfg.base_model_sha256);
        let base_bytes = std::fs::read(&base).expect("base");
        std::fs::remove_file(&base).expect("rm base");
        let data_path = if managed {
            f.device.dataset.join("rows.jsonl")
        } else {
            f.device.dataset.clone()
        };
        let data_bytes = std::fs::read(&data_path).expect("data");
        std::fs::write(&data_path, b"not the dataset\n").expect("break data");

        let want = |got: String, prefix: &str| {
            assert!(got.starts_with(prefix), "{tag}: expected {prefix}, got {got}");
        };
        want(first_refusal(&r, &bad_payload).await, "BadPayload");
        want(first_refusal(&r, &good).await, "NotInRoster");
        r.wallet = f.wallet.clone();
        want(first_refusal(&r, &good).await, "NoConsent");
        std::fs::write(
            f.dir.join("consent.json"),
            format!("{{\"rounds\":[\"{}\"]}}", hex0x(&f.cfg.round_id(0))),
        )
        .expect("consent");
        want(first_refusal(&r, &good).await, "AlreadyContributed");
        std::fs::remove_dir_all(f.device.store.join("contributed")).expect("unmark");
        want(first_refusal(&r, &good).await, "NoTrainer");
        r.trainer = step(0.5);
        want(first_refusal(&r, &good).await, "NotStaged");
        std::fs::write(&base, &base_bytes).expect("restore base");
        want(first_refusal(&r, &good).await, "Dataset");
        std::fs::write(&data_path, &data_bytes).expect("restore data");
        assert!(r.run(&good).await.is_ok(), "{tag}: all checks pass");
        let _ = std::fs::remove_dir_all(&f.dir);
    }
}

/// Characterization: the decline reasons the coordinator log and the member read, word for word.
#[test]
fn characterization_decline_reasons_are_unchanged() {
    let cases: Vec<(LoraRunError, &str)> = vec![
        (LoraRunError::BadPayload("x".into()), "payload is not a lora_delta job: x"),
        (
            LoraRunError::NotInRoster("0xab".into()),
            "this device (0xab) is not on the round's roster",
        ),
        (
            LoraRunError::NoConsent("0xcd".into()),
            "the member has not consented to round 0xcd. Add it to the file named by \
             CITRATE_FL_CONSENT_FILE to take part (D-29: consent is per round)",
        ),
        (
            LoraRunError::AlreadyContributed("0xcd".into()),
            "this device already contributed to round 0xcd; leaving the job to another device",
        ),
        (
            LoraRunError::NoTrainer,
            "no LoRA trainer is configured on this device (set CITRATE_LORA_TRAINER to the \
             operator's trainer program); declining so another device takes the job",
        ),
        (
            LoraRunError::NotStaged {
                what: "the base model",
                path: "/p".into(),
                detail: "gone".into(),
            },
            "the base model is not staged at /p: gone",
        ),
        (
            LoraRunError::HashMismatch {
                what: "the start adapter",
                path: "/a".into(),
                got: "01".into(),
                want: "02".into(),
            },
            "the start adapter at /a has sha256 01, the round names 02",
        ),
        (LoraRunError::Dataset("d".into()), "dataset: d"),
        (LoraRunError::Training("t".into()), "training: t"),
        (LoraRunError::Adapter("a".into()), "adapter: a"),
        (LoraRunError::Delta("x".into()), "delta: x"),
        (LoraRunError::Signing("s".into()), "signing: s"),
    ];
    for (e, want) in cases {
        assert_eq!(e.to_string(), want);
    }
}

/// FL_ROUND_V2 (SEC6-01): the worker clips its delta to the round's L2 bound before it commits
/// to the root, so what it signs is already inside the bound.
#[tokio::test]
async fn the_worker_clips_its_delta_to_the_rounds_bound_before_the_root() {
    let mut f = fixture("clip");
    // Every lora_b value moves by 0.5 * 2^8 on the Q16 grid: 8 values of 2^23, norm 2^23 * sqrt(8).
    f.cfg.clip_l2 = 1 << 23;
    let out = runner(&f, step(0.5)).run(&job(&f.cfg)).await.expect("run");
    let art = Artifact::decode(&out.artifact, f.cfg.max_values).expect("decode");
    assert!(delta::within_l2(&art.values, f.cfg.clip_l2));
    assert_eq!(&art.values[..8], &[0; 8]);
    // 2^23 * 2^23 / ceil(2^23 * sqrt 8), truncated: every moved value the same, none zero.
    let want = ((1i128 << 46) / 23_726_567) as i64;
    assert_eq!(&art.values[8..], &[want; 8]);
    assert_eq!(delta::delta_root(&art.values, 4).expect("root"), out.result.delta_root);
    let _ = std::fs::remove_dir_all(&f.dir);
}
