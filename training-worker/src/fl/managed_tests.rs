use super::*;
use crate::coordinator_protocol::{Capability, JobId};
use crate::events::WorkerEvent;

fn good() -> serde_json::Value {
    serde_json::json!({
        "v": 1,
        "coordinatorUrl": "https://fl.citrate.ai",
        "consentFile": "/data/core/fl_consent.json",
        "datasetMount": "/data/core/fl-worker/mount",
        "store": "/data/core/fl-worker/store",
        "eventsFile": "/data/core/fl-worker/events.jsonl",
        "trainer": "/data/core/components/citrate-fl-worker/lora-trainer",
        "maxHoursPerDay": 4
    })
}

fn parse(v: &serde_json::Value) -> Result<ManagedConfig, ManagedConfigError> {
    ManagedConfig::parse(&serde_json::to_vec(v).expect("json"))
}

fn with(field: &str, value: serde_json::Value) -> serde_json::Value {
    let mut v = good();
    v[field] = value;
    v
}

#[test]
fn managed_config_parsed_strictly() {
    let c = parse(&good()).expect("the core shape parses");
    assert_eq!(c.coordinator_url, "https://fl.citrate.ai");
    assert_eq!(c.max_hours_per_day, 4);

    // Unknown, missing and repeated fields.
    let mut extra = good();
    extra["probePath"] = serde_json::json!("/x");
    assert!(matches!(parse(&extra), Err(ManagedConfigError::Parse(_))));
    for field in [
        "v",
        "coordinatorUrl",
        "consentFile",
        "datasetMount",
        "store",
        "eventsFile",
        "trainer",
        "maxHoursPerDay",
    ] {
        let mut missing = good();
        missing.as_object_mut().expect("obj").remove(field);
        assert!(parse(&missing).is_err(), "{field} missing was accepted");
    }
    let dup = br#"{"v":1,"v":1,"coordinatorUrl":"https://fl.citrate.ai","consentFile":"/a/c","datasetMount":"/a/m","store":"/a/s","eventsFile":"/a/e","trainer":"/a/t","maxHoursPerDay":4}"#;
    assert!(matches!(
        ManagedConfig::parse(dup),
        Err(ManagedConfigError::Parse(_))
    ));
    // Another version.
    assert!(matches!(
        parse(&with("v", serde_json::json!(2))),
        Err(ManagedConfigError::Version(2))
    ));
    // Wrong types.
    assert!(parse(&with("maxHoursPerDay", serde_json::json!("4"))).is_err());
    assert!(parse(&with("maxHoursPerDay", serde_json::json!(2.5))).is_err());
    assert!(parse(&with("trainer", serde_json::json!(null))).is_err());

    // The coordinator URL.
    for bad in [
        "http://fl.citrate.ai",
        "ftp://fl.citrate.ai",
        "https://user:pw@fl.citrate.ai",
        "https://fl.citrate.ai/?round=1",
        "https://fl.citrate.ai/#x",
        " https://fl.citrate.ai",
        "",
        "fl.citrate.ai",
        "file:///etc/passwd",
    ] {
        assert!(
            matches!(
                parse(&with("coordinatorUrl", serde_json::json!(bad))),
                Err(ManagedConfigError::Url(_))
            ),
            "{bad:?} was accepted"
        );
    }
    for ok in [
        "https://fl.citrate.ai/base",
        "http://127.0.0.1:8484",
        "http://localhost:9",
        "http://[::1]:9",
    ] {
        assert!(
            parse(&with("coordinatorUrl", serde_json::json!(ok))).is_ok(),
            "{ok:?} was refused"
        );
    }

    // Paths: absolute, no `..`, distinct, and nothing inside the dataset mount.
    for (field, bad) in [
        ("consentFile", "fl_consent.json"),
        ("store", ""),
        ("eventsFile", "/data/core/fl-worker/../../etc/events"),
        ("trainer", "./lora-trainer"),
        ("eventsFile", "/data/core/fl-worker/mount/events.jsonl"),
        ("store", "/data/core/fl-worker/mount"),
        ("store", "/data/core"),
        ("eventsFile", "/data/core/fl_consent.json"),
    ] {
        assert!(
            matches!(
                parse(&with(field, serde_json::json!(bad))),
                Err(ManagedConfigError::Path { .. })
            ),
            "{field}={bad:?} was accepted"
        );
    }

    // Hours.
    for bad in [0u32, 25, 1000] {
        assert!(matches!(
            parse(&with("maxHoursPerDay", serde_json::json!(bad))),
            Err(ManagedConfigError::Hours(_))
        ));
    }

    // Size.
    let big = vec![b' '; (MAX_CONFIG_BYTES + 1) as usize];
    assert!(matches!(
        ManagedConfig::parse(&big),
        Err(ManagedConfigError::TooLarge)
    ));
}

/// Property: deleting any one field, or changing any one value to another JSON type, is refused.
#[test]
fn property_any_one_changed_field_is_refused() {
    let base = good();
    let fields: Vec<String> = base
        .as_object()
        .expect("obj")
        .keys()
        .cloned()
        .collect();
    let others = [
        serde_json::json!(null),
        serde_json::json!(true),
        serde_json::json!([]),
        serde_json::json!({}),
        serde_json::json!(-1),
        serde_json::json!("relative/path"),
    ];
    for f in &fields {
        for o in &others {
            let v = with(f, o.clone());
            assert!(parse(&v).is_err(), "{f}={o} was accepted");
        }
    }
}

#[test]
fn the_config_maps_to_the_runner_and_bounds_a_run() {
    let c = parse(&good()).expect("parse");
    let d = c.device();
    assert_eq!(d.dataset, PathBuf::from("/data/core/fl-worker/mount"));
    assert_eq!(d.dataset_kind, DatasetKind::Mount);
    assert_eq!(
        d.consent_file,
        Some(PathBuf::from("/data/core/fl_consent.json"))
    );
    assert_eq!(d.store, PathBuf::from("/data/core/fl-worker/store"));
    assert_eq!(c.trainer_timeout(), Duration::from_secs(4 * 3600));
    let all_day = parse(&with("maxHoursPerDay", serde_json::json!(24))).expect("parse");
    assert_eq!(all_day.trainer_timeout(), DEFAULT_TIMEOUT);
}

#[test]
fn an_operator_variable_beside_a_managed_config_is_named() {
    assert!(operator_env_conflicts(|_| false).is_empty());
    let got = operator_env_conflicts(|k| k == "CITRATE_FL_DATASET" || k == "CITRATE_LORA_TRAINER");
    assert_eq!(got, vec!["CITRATE_FL_DATASET", "CITRATE_LORA_TRAINER"]);
    assert_eq!(operator_env_conflicts(|_| true), OPERATOR_ENV.to_vec());
}

/// A throwaway key built at run time (no key material in the source).
fn test_wallet() -> Wallet {
    Wallet::from_hex(&format!("{:064x}", 0x1001)).expect("wallet")
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fl-managed-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("dir");
    d
}

fn read_events(p: &Path) -> Vec<WorkerEvent> {
    std::fs::read_to_string(p)
        .expect("events")
        .lines()
        .map(|l| serde_json::from_str(l).expect("event"))
        .collect()
}

#[tokio::test]
async fn each_poll_step_is_one_event_with_its_lease_and_round() {
    let dir = tmp("observe");
    let mut v = good();
    v["eventsFile"] = serde_json::json!(dir.join("events.jsonl"));
    v["trainer"] = serde_json::json!(dir.join("no-such-trainer"));
    let c = parse(&v).expect("parse");
    let events = Arc::new(WorkerEventLog::open(&c.events_file).expect("events"));
    let w = ManagedWorker::new(
        &c,
        test_wallet(),
        events.clone(),
    );
    let round = format!("0x{}", "ab".repeat(32));
    let job = JobSpec::new(
        "fl-7-0",
        Capability::Federated,
        serde_json::json!({"task": "lora_delta", "round_id": round}),
    );
    w.registered("registered");
    w.observe(PollStep::Leased(&job));
    // The trainer is missing: the job is declined with that reason.
    let err = w.run(job.clone()).await.expect_err("no trainer");
    assert!(format!("{err}").contains("no-such-trainer"), "{err}");
    w.observe(PollStep::Failed {
        job: &job.id,
        error: &err,
    });
    w.observe(PollStep::Leased(&job));
    w.observe(PollStep::Abandoned(&JobId("fl-7-0".into())));
    w.stopped("exiting");

    let evs = read_events(&c.events_file);
    let kinds: Vec<WorkerEventKind> = evs.iter().map(|e| e.kind).collect();
    assert_eq!(
        kinds,
        vec![
            WorkerEventKind::Registered,
            WorkerEventKind::Leased,
            WorkerEventKind::Declined,
            WorkerEventKind::Leased,
            WorkerEventKind::Stopped,
        ],
        "one stopped event, not two"
    );
    assert_eq!(
        evs.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    for e in &evs[1..] {
        assert_eq!(e.lease_id.as_deref(), Some("fl-7-0"));
        assert_eq!(e.round_id.as_deref(), Some(round.as_str()));
    }
    assert!(evs[2].detail.contains("no-such-trainer"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_managed_worker_declines_anything_but_a_federated_round() {
    let dir = tmp("nat");
    let mut v = good();
    v["eventsFile"] = serde_json::json!(dir.join("events.jsonl"));
    let c = parse(&v).expect("parse");
    let events = Arc::new(WorkerEventLog::open(&c.events_file).expect("events"));
    let w = ManagedWorker::new(
        &c,
        test_wallet(),
        events,
    );
    let job = JobSpec::new("t-1", Capability::Probe, serde_json::json!({"task": "train"}));
    let err = w.run(job).await.expect_err("declined");
    assert!(format!("{err}").contains("federated LoRA rounds only"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// SEC6-11 (INFO, private citrate-security #233): a decline reason can name a local path (the
/// runner's `NotStaged { path }`, `HashMismatch { path }`, a mount read error). Core reads the events
/// file into the app, so no event detail carries the dataset mount or the worker store path; each
/// is replaced by a label at emit time. The runner's own messages (stderr) are unchanged.
#[tokio::test]
async fn event_details_never_carry_the_dataset_mount_or_store_path() {
    let dir = tmp("scrub");
    let mut v = good();
    v["eventsFile"] = serde_json::json!(dir.join("events.jsonl"));
    v["trainer"] = serde_json::json!(dir.join("no-such-trainer"));
    let c = parse(&v).expect("parse");
    let events = Arc::new(WorkerEventLog::open(&c.events_file).expect("events"));
    let w = ManagedWorker::new(&c, test_wallet(), events);
    let round = format!("0x{}", "cd".repeat(32));
    let job = JobSpec::new(
        "fl-8-0",
        Capability::Federated,
        serde_json::json!({"task": "lora_delta", "round_id": round}),
    );
    let mount = c.dataset_mount.display().to_string();
    let store = c.store.display().to_string();
    w.observe(PollStep::Leased(&job));
    for msg in [
        format!("base model is not staged at {store}/models/aa.gguf: not found"),
        format!("dataset is not staged at {mount}: permission denied"),
    ] {
        let err = anyhow::anyhow!(msg);
        w.observe(PollStep::Failed {
            job: &job.id,
            error: &err,
        });
    }
    let evs = read_events(&c.events_file);
    let details: Vec<&str> = evs.iter().map(|e| e.detail.as_str()).collect();
    for d in &details {
        assert!(!d.contains(&mount) && !d.contains(&store), "a local path in {d:?}");
    }
    assert!(details.iter().any(|d| d.contains("<worker store>/models/aa.gguf")), "{details:?}");
    assert!(details.iter().any(|d| d.contains("staged at <dataset mount>")), "{details:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
