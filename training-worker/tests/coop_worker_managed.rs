//! `citrate-coop-worker` in managed mode (L8-WP22), end to end against a stub coordinator.
//!
//! The binary is started the way citrate-core starts it: `CITRATE_FL_MANAGED_CONFIG` naming a
//! config file, the keystore variable, a probe, and nothing else. The trainer is a shell script
//! standing in for the bundled LoRA trainer (L8-WP23): it copies the start adapter, so the delta
//! is real (all zero) and every check after training runs.
#![cfg(unix)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use citrate_training_worker::coordinator_protocol::{Capability, JobSpec};
use citrate_training_worker::events::{WorkerEvent, WorkerEventKind};
use citrate_training_worker::fl::belnap::{ConfidenceRule, WeightRule};
use citrate_training_worker::fl::gguf::{encode_f32, OutTensor, Value};
use citrate_training_worker::fl::round::{LoraDeltaPayload, RoundConfig};
use citrate_training_worker::fl::{hex0x, sha256};
use citrate_training_worker::wallet::Wallet;

const JOB_ID: &str = "fl-0-0";

/// A stub coordinator: one job on the first lease, then none. Records every request path.
struct Stub {
    url: String,
    paths: Arc<Mutex<Vec<String>>>,
}

fn read_request(sock: &mut std::net::TcpStream) -> Option<(String, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        let n = sock.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let len = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while buf.len() < head_end + len {
        let n = sock.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let first = head.lines().next().unwrap_or("").to_string();
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    Some((method, path))
}

impl Stub {
    fn start(worker: String, job: String) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        let paths = Arc::new(Mutex::new(Vec::new()));
        let p2 = paths.clone();
        std::thread::spawn(move || {
            let mut leased = false;
            for sock in listener.incoming() {
                let Ok(mut sock) = sock else { return };
                let Some((method, path)) = read_request(&mut sock) else {
                    continue;
                };
                p2.lock().expect("paths").push(format!("{method} {path}"));
                let (code, body) = if path == "/v1/register" {
                    (
                        200,
                        format!("{{\"worker\":\"{worker}\",\"capability\":\"federated\"}}"),
                    )
                } else if path == "/v1/lease" {
                    if leased {
                        (204, String::new())
                    } else {
                        leased = true;
                        (200, job.clone())
                    }
                } else if path == "/v1/heartbeat" {
                    (200, "{\"expires_at\":4102444800}".to_string())
                } else if path.starts_with("/v1/fl/delta/") {
                    (200, "{}".to_string())
                } else if path == "/v1/submit" {
                    (202, String::new())
                } else {
                    (404, String::new())
                };
                let reason = match code {
                    200 => "OK",
                    202 => "Accepted",
                    204 => "No Content",
                    _ => "Not Found",
                };
                let res = format!(
                    "HTTP/1.1 {code} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(res.as_bytes());
                let _ = sock.flush();
            }
        });
        Self { url, paths }
    }

    fn paths(&self) -> Vec<String> {
        self.paths.lock().expect("paths").clone()
    }
}

fn kv() -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::Str("gemma4".into())),
        ("general.type".into(), Value::Str("adapter".into())),
        ("adapter.type".into(), Value::Str("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(16.0)),
    ]
}

fn adapter() -> Vec<u8> {
    encode_f32(
        &kv(),
        &[
            OutTensor {
                name: "blk.0.attn_v.weight.lora_a",
                dims: &[4, 2],
                values: &[0.01; 8],
            },
            OutTensor {
                name: "blk.0.attn_v.weight.lora_b",
                dims: &[2, 4],
                values: &[0.0; 8],
            },
        ],
    )
    .expect("encode")
}

struct Setup {
    dir: PathBuf,
    config: PathBuf,
    events: PathBuf,
    mount: PathBuf,
    key_hex: String,
    stub: Stub,
    round_hex: String,
}

fn vector_file(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fl/manifest-v1")
            .join(name),
    )
    .expect("vector")
}

/// Written by a `/bin/sh` child that exits before the script runs, so no write descriptor for
/// it is ever open in this process for another test thread's fork to inherit (ETXTBSY, as core
/// #1086 fixed).
fn script(path: &Path, body: &str) {
    let status = std::process::Command::new("/bin/sh")
        .args([
            "-c",
            "printf '%s' \"$1\" > \"$2\" && chmod 755 \"$2\"",
            "sh",
        ])
        .arg(format!("#!/bin/sh\n{body}\n"))
        .arg(path)
        .status()
        .expect("sh");
    assert!(status.success(), "writing {} failed", path.display());
}

/// Stage everything core would: the store, the exported dataset version, consent for the
/// round, a trainer, a probe and the config file.
fn setup(tag: &str, key_n: u64, trainer_body: &str) -> Setup {
    let dir = std::env::temp_dir().join(format!("coop-managed-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let key_hex = format!("{:064x}", 0x2000 + key_n);
    let wallet = Wallet::from_hex(&key_hex).expect("wallet");
    let me = wallet.address().to_fixed_bytes();
    let base = b"a base model stand-in, hash-verified".to_vec();
    let start = adapter();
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
    let store = dir.join("store");
    std::fs::create_dir_all(store.join("models")).expect("models");
    std::fs::create_dir_all(store.join("adapters")).expect("adapters");
    std::fs::write(
        store
            .join("models")
            .join(format!("{}.gguf", hex::encode(cfg.base_model_sha256))),
        &base,
    )
    .expect("base");
    std::fs::write(
        store
            .join("adapters")
            .join(format!("{}.gguf", hex::encode(cfg.start_adapter_sha256))),
        &start,
    )
    .expect("start");
    let mount = dir.join("mount");
    std::fs::create_dir_all(&mount).expect("mount");
    std::fs::write(mount.join("manifest.json"), vector_file("manifest.json")).expect("m");
    std::fs::write(mount.join("rows.jsonl"), vector_file("rows.jsonl")).expect("r");
    let round = cfg.round_id(0);
    let round_hex = hex0x(&round);
    let consent = dir.join("fl_consent.json");
    std::fs::write(&consent, format!("{{\"rounds\":[\"{round_hex}\"]}}")).expect("consent");
    let trainer = dir.join("lora-trainer");
    script(&trainer, trainer_body);
    std::fs::write(dir.join("probe.json"), b"{\"probe\":\"test\"}").expect("probe");

    let payload = LoraDeltaPayload::new(cfg, 0).with_data_class("orchard-notes");
    let job = JobSpec::new(
        JOB_ID,
        Capability::Federated,
        serde_json::to_value(payload).expect("payload"),
    );
    let stub = Stub::start(hex0x(&me), serde_json::to_string(&job).expect("job"));
    let events = dir.join("events.jsonl");
    let config = dir.join("config.json");
    std::fs::write(
        &config,
        serde_json::to_vec(&serde_json::json!({
            "v": 1,
            "coordinatorUrl": stub.url,
            "consentFile": consent,
            "datasetMount": mount,
            "store": store,
            "eventsFile": events,
            "trainer": trainer,
            "maxHoursPerDay": 1
        }))
        .expect("config"),
    )
    .expect("write config");
    Setup {
        dir,
        config,
        events,
        mount,
        key_hex,
        stub,
        round_hex,
    }
}

fn spawn(s: &Setup, extra: &[(&str, &str)]) -> Child {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_citrate-coop-worker"));
    cmd.env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("RUST_LOG", "info")
        .env("CITRATE_FL_MANAGED_CONFIG", &s.config)
        .env("CITRATE_PROBE_PATH", s.dir.join("probe.json"))
        .env("CITRATE_TRAINING_PRIVATE_KEY_HEX", &s.key_hex)
        // A canary: no CITRATE_TRAINING_* variable may reach the trainer.
        .env("CITRATE_TRAINING_FL_CANARY", "visible")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.spawn().expect("spawn the worker")
}

fn events(p: &Path) -> Vec<WorkerEvent> {
    std::fs::read_to_string(p)
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).expect("an event line"))
        .collect()
}

fn wait_for(what: &str, deadline: Duration, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn has(p: &Path, kind: WorkerEventKind) -> bool {
    events(p).iter().any(|e| e.kind == kind)
}

fn sigterm(child: &mut Child) {
    if let Some(st) = child.try_wait().expect("wait") {
        panic!(
            "the worker exited early ({st}); stderr:\n{}",
            stderr_of(child)
        );
    }
    let ok = Command::new("kill")
        .arg("-TERM")
        .arg(child.id().to_string())
        .status()
        .expect("kill");
    assert!(ok.success());
}

/// Wait for the worker to exit; kill it and fail if it does not.
fn wait_exit(child: &mut Child, deadline: Duration) -> std::process::ExitStatus {
    let t = Instant::now();
    loop {
        if let Some(st) = child.try_wait().expect("wait") {
            return st;
        }
        if t.elapsed() > deadline {
            let _ = child.kill();
            let mut err = String::new();
            if let Some(mut e) = child.stderr.take() {
                let _ = e.read_to_string(&mut err);
            }
            panic!("the worker did not exit within {deadline:?}; stderr:\n{err}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn stderr_of(child: &mut Child) -> String {
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        let _ = e.read_to_string(&mut err);
    }
    err
}

#[test]
fn events_jsonl_written_per_step() {
    let s = setup(
        "steps",
        1,
        "cp \"$CITRATE_LORA_START_ADAPTER\" \"$CITRATE_LORA_OUT\"",
    );
    let mut child = spawn(&s, &[]);
    wait_for("the submitted event", Duration::from_secs(60), || {
        has(&s.events, WorkerEventKind::Submitted) || child.try_wait().ok().flatten().is_some()
    });
    sigterm(&mut child);
    let st = wait_exit(&mut child, Duration::from_secs(20));
    let err = stderr_of(&mut child);
    assert!(st.success(), "exit {st}; stderr:\n{err}");

    let evs = events(&s.events);
    let kinds: Vec<WorkerEventKind> = evs.iter().map(|e| e.kind).collect();
    assert_eq!(
        kinds,
        vec![
            WorkerEventKind::Registered,
            WorkerEventKind::Leased,
            WorkerEventKind::Trained,
            WorkerEventKind::Submitted,
            WorkerEventKind::Stopped,
        ],
        "stderr:\n{err}"
    );
    assert_eq!(
        evs.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    for e in &evs[1..4] {
        assert_eq!(e.lease_id.as_deref(), Some(JOB_ID), "{e:?}");
        assert_eq!(e.round_id.as_deref(), Some(s.round_hex.as_str()), "{e:?}");
    }
    // The delta the worker uploaded is the one both events name.
    let paths = s.stub.paths();
    let upload = paths
        .iter()
        .find(|p| p.starts_with("PUT /v1/fl/delta/"))
        .expect("an upload");
    let uploaded = upload
        .trim_start_matches("PUT /v1/fl/delta/")
        .split('?')
        .next()
        .expect("hash");
    assert_eq!(
        evs[2].delta_hash.as_deref(),
        Some(format!("0x{uploaded}").as_str())
    );
    assert_eq!(evs[3].delta_hash, evs[2].delta_hash);
    assert!(paths.contains(&"POST /v1/submit".to_string()), "{paths:?}");
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[test]
fn sigterm_leaves_lease_cleanly() {
    let s0 = std::env::temp_dir().join(format!("coop-managed-term-pid-{}", std::process::id()));
    let pid_file = s0.with_extension("pid");
    let _ = std::fs::remove_file(&pid_file);
    let s = setup(
        "term",
        2,
        &format!("echo $$ > '{}'\nexec sleep 120", pid_file.display()),
    );
    let mut child = spawn(&s, &[]);
    wait_for("the trainer to start", Duration::from_secs(60), || {
        std::fs::read_to_string(&pid_file).is_ok_and(|p| !p.trim().is_empty())
            || child.try_wait().ok().flatten().is_some()
    });
    let trainer_pid = std::fs::read_to_string(&pid_file)
        .expect("pid")
        .trim()
        .to_string();
    let t = Instant::now();
    sigterm(&mut child);
    let st = wait_exit(&mut child, Duration::from_secs(20));
    let err = stderr_of(&mut child);
    assert!(st.success(), "exit {st}; stderr:\n{err}");
    assert!(t.elapsed() < Duration::from_secs(20));

    // The trainer is gone with the job.
    wait_for("the trainer to be gone", Duration::from_secs(10), || {
        !Command::new("kill")
            .arg("-0")
            .arg(&trainer_pid)
            .stderr(Stdio::null())
            .status()
            .expect("kill -0")
            .success()
    });
    // Nothing was uploaded or submitted: the lease is left for the coordinator.
    let paths = s.stub.paths();
    assert!(
        !paths
            .iter()
            .any(|p| p.contains("/v1/submit") || p.contains("/v1/fl/delta")),
        "{paths:?}"
    );
    let evs = events(&s.events);
    let kinds: Vec<WorkerEventKind> = evs.iter().map(|e| e.kind).collect();
    assert_eq!(
        kinds,
        vec![
            WorkerEventKind::Registered,
            WorkerEventKind::Leased,
            WorkerEventKind::Stopped,
        ],
        "stderr:\n{err}"
    );
    let stopped = evs.last().expect("stopped");
    assert_eq!(stopped.lease_id.as_deref(), Some(JOB_ID));
    assert_eq!(stopped.round_id.as_deref(), Some(s.round_hex.as_str()));
    // Nothing trained was left behind in the store's scratch space.
    let scratch = s.dir.join("store/scratch");
    let left: Vec<_> = std::fs::read_dir(&scratch)
        .map(|d| d.filter_map(Result::ok).map(|e| e.file_name()).collect())
        .unwrap_or_default();
    assert!(left.is_empty(), "{left:?}");
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[test]
fn trainer_gets_no_training_env() {
    let dump = std::env::temp_dir().join(format!("coop-managed-env-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&dump);
    let s = setup(
        "env",
        3,
        &format!(
            "env > '{}'\ncp \"$CITRATE_LORA_START_ADAPTER\" \"$CITRATE_LORA_OUT\"",
            dump.display()
        ),
    );
    let mut child = spawn(&s, &[]);
    wait_for("the trained event", Duration::from_secs(60), || {
        has(&s.events, WorkerEventKind::Trained) || child.try_wait().ok().flatten().is_some()
    });
    sigterm(&mut child);
    let st = wait_exit(&mut child, Duration::from_secs(20));
    let err = stderr_of(&mut child);
    assert!(st.success(), "exit {st}; stderr:\n{err}");
    let env = std::fs::read_to_string(&dump).expect("the trainer ran");
    let names: Vec<&str> = env.lines().filter_map(|l| l.split('=').next()).collect();
    assert!(
        !names.iter().any(|n| n.starts_with("CITRATE_TRAINING_")),
        "a worker key variable reached the trainer: {names:?}"
    );
    assert!(
        !names.contains(&"CITRATE_FL_MANAGED_CONFIG"),
        "the managed config path reached the trainer"
    );
    assert!(env
        .lines()
        .any(|l| l == "CITRATE_LORA_DATASET_FORMAT=citrate.dataset.manifest.v1"));
    let rows = format!(
        "CITRATE_LORA_DATASET={}",
        s.mount.join("rows.jsonl").display()
    );
    assert!(env.lines().any(|l| l == rows), "{env}");
    let _ = std::fs::remove_file(&dump);
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[test]
fn an_operator_variable_beside_the_managed_config_is_refused() {
    let s = setup("conflict", 4, "exit 1");
    let mut child = spawn(&s, &[("CITRATE_FL_DATASET", "/tmp/export.jsonl")]);
    let st = wait_exit(&mut child, Duration::from_secs(20));
    let err = stderr_of(&mut child);
    assert!(!st.success());
    assert!(err.contains("CITRATE_FL_DATASET"), "{err}");
    assert!(s.stub.paths().is_empty(), "nothing was sent");
    let _ = std::fs::remove_dir_all(&s.dir);
}

#[test]
fn a_malformed_managed_config_is_refused_before_anything_is_sent() {
    let s = setup("badcfg", 5, "exit 1");
    std::fs::write(
        &s.config,
        b"{\"v\":1,\"coordinatorUrl\":\"http://example.com\"}",
    )
    .expect("w");
    let mut child = spawn(&s, &[]);
    let st = wait_exit(&mut child, Duration::from_secs(20));
    let err = stderr_of(&mut child);
    assert!(!st.success());
    assert!(err.contains("managed config"), "{err}");
    assert!(s.stub.paths().is_empty(), "nothing was sent");
    let _ = std::fs::remove_dir_all(&s.dir);
}
