//! L8-WP20 over the real router: `GET /v1/rounds`, `GET /v1/rounds/{id}` and
//! `GET /v1/rounds/{id}/adapter`. The catalogue is a signed, true read of the
//! coordinator's job state, and the adapter is served only for a published
//! round whose bundle and merged adapter verify.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use citrate_training_coordinator::api::{lease_digest, router, Coordinator};
use citrate_training_coordinator::fl_catalog::{
    adapter_fetch_digest, catalog_router, recover_envelope, round_dir, verify_envelope_hybrid,
    Catalog, CatalogueMldsaKey, OperatorSigner, RoundKind, RoundMeta, ADAPTER_SHA_HEADER,
    FETCH_SIG_HEADER, FETCH_TS_HEADER, FETCH_WINDOW_SECS, RECORD_DIGEST_HEADER,
};
use citrate_training_coordinator::fl_round::{
    recompute_roots, Bundle, BundleParticipant, Exclusion, BUNDLE_VERSION,
};
use citrate_training_coordinator::job::{Capability, JobSpec};
use citrate_training_coordinator::state::{JobStatus, Policy, State};
use citrate_training_coordinator::store::Store;
use citrate_training_coordinator::JobId;
use citrate_training_worker::coordinator_protocol::attestation_digest;
use citrate_training_worker::fl::belnap::{ConfidenceRule, WeightRule};
use citrate_training_worker::fl::round::{LoraDeltaPayload, LoraDeltaResult, RoundConfig};
use citrate_training_worker::fl::{hex0x, sha256};
use citrate_training_worker::wallet::Wallet;
use http_body_util::BodyExt;
use tower::ServiceExt;

/// Throwaway keys built at run time.
fn wallet(n: u64) -> Wallet {
    Wallet::from_hex(&format!("{:064x}", 0x3000 + n)).expect("wallet")
}

fn operator() -> OperatorSigner {
    let w = wallet(99);
    let a = w.address();
    OperatorSigner::new(w, a)
        .expect("operator")
        .with_catalogue_key(CatalogueMldsaKey::from_seed(&CAT_SEED).expect("catalogue key"))
}

/// Test catalogue ML-DSA-65 seed (fixed pattern, test only).
const CAT_SEED: [u8; 32] = [0x5au8; 32];

fn tmpdir(name: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("citrate-fl-cat-{name}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("dir");
    d
}

fn config(cluster: u8) -> RoundConfig {
    let mut roster: Vec<[u8; 20]> = (1..=3)
        .map(|n| wallet(n).address().to_fixed_bytes())
        .collect();
    roster.sort();
    RoundConfig {
        chain_id: 40204,
        ledger: [0x11; 20],
        cluster_id: [cluster; 32],
        base_model_sha256: [0x33; 32],
        start_adapter_sha256: [0x44; 32],
        roster,
        min_participants: 3,
        chunk_dim: 4,
        value_scale_log2: 8,
        threshold_pos: 32768,
        threshold_neg: -32768,
        confidence: ConfidenceRule::Nonzero,
        weight: WeightRule::Uniform,
        max_values: 16,
        clip_l2: 1 << 40,
    }
}

const ORDINAL: u64 = 3;

fn lora_jobs(prefix: &str, cfg: &RoundConfig) -> Vec<JobSpec> {
    let payload = serde_json::to_value(
        LoraDeltaPayload::new(cfg.clone(), ORDINAL).with_data_class("hermes-conversations"),
    )
    .expect("p");
    (0..3)
        .map(|i| {
            JobSpec::new(
                format!("{prefix}-{i}"),
                Capability::Federated,
                payload.clone(),
            )
            .with_lease_secs(6 * 3600)
        })
        .collect()
}

fn meta(cfg: &RoundConfig, title: &str) -> RoundMeta {
    RoundMeta {
        round_id: hex0x(&cfg.round_id(ORDINAL)),
        title: title.into(),
        kind: RoundKind::Cooperative,
        group_hash: None,
        data_class: "hermes-conversations".into(),
        lora_rank: 16,
        opens_at: 1_800_000_000,
        closes_at: 1_800_086_400,
        terms: None,
    }
}

/// The chain the test coordinator serves (r1007's chain id).
const CHAIN_ID: u64 = 40204;

struct Env {
    coord: Arc<Coordinator>,
    dir: std::path::PathBuf,
    cfg: RoundConfig,
    other: RoundConfig,
    catalog: Arc<Catalog>,
}

impl Env {
    fn app(&self) -> axum::Router {
        router(self.coord.clone()).merge(catalog_router(
            self.coord.clone(),
            self.catalog.clone(),
            Arc::new(operator()),
            Some(self.rounds()),
            CHAIN_ID,
        ))
    }

    fn rounds(&self) -> std::path::PathBuf {
        self.dir.join("deltas").join("rounds")
    }

    fn id(&self) -> String {
        hex0x(&self.cfg.round_id(ORDINAL))
    }
}

/// A coordinator whose state holds two rounds (three jobs each) and a ladder
/// job, written to disk first so `edit` can shape it before boot.
fn env(name: &str, edit: impl FnOnce(&mut State)) -> Env {
    env_kind(name, RoundKind::Cooperative, edit)
}

/// [`env`] with round A of `kind` (a group round carries a group hash).
fn env_kind(name: &str, kind: RoundKind, edit: impl FnOnce(&mut State)) -> Env {
    let dir = tmpdir(name);
    let (cfg, other) = (config(0x22), config(0x23));
    let mut s = State::default();
    for j in lora_jobs("fl-a", &cfg)
        .into_iter()
        .chain(lora_jobs("fl-b", &other))
    {
        s.add_job(j);
    }
    s.add_job(JobSpec::new(
        "ladder-0",
        Capability::Probe,
        serde_json::json!({"task": "train"}),
    ));
    edit(&mut s);
    let store = Store::new(dir.join("state.json"));
    store.save(&s).expect("save");
    let policy = Policy {
        open_tier: Capability::Federated,
        ..Policy::default()
    };
    let coord = Arc::new(Coordinator::open_with(store, policy).expect("coordinator"));
    let catalog = Arc::new(
        Catalog::build(
            &[
                RoundMeta {
                    kind,
                    group_hash: (kind == RoundKind::Group).then(|| hex0x(&[0x9a; 32])),
                    ..meta(&cfg, "Round A")
                },
                meta(&other, "Round B"),
            ],
            &coord.snapshot(),
        )
        .expect("catalogue"),
    );
    Env {
        coord,
        dir,
        cfg,
        other,
        catalog,
    }
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .uri(uri)
        .body(Body::empty())
        .expect("request")
}

async fn body_json(r: axum::response::Response) -> serde_json::Value {
    let b = r.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&b).expect("json")
}

async fn body_bytes(r: axum::response::Response) -> Vec<u8> {
    r.into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes()
        .to_vec()
}

fn state_bytes(e: &Env) -> Vec<u8> {
    std::fs::read(e.dir.join("state.json")).expect("state file")
}

fn snapshot_json(e: &Env) -> String {
    serde_json::to_string(&e.coord.snapshot()).expect("json")
}

/// A published round: a bundle whose roots and record digest follow from its
/// leaves, and the merged adapter beside it.
fn publish(e: &Env, cfg: &RoundConfig, adapter: &[u8]) -> Bundle {
    let round_id = cfg.round_id(ORDINAL);
    let result = LoraDeltaResult {
        task: "lora_delta".into(),
        round_id,
        worker: cfg.roster[0],
        delta_root: [5; 32],
        delta_sha256: [6; 32],
        n_values: 16,
        chunk_dim: 4,
        start_adapter_sha256: cfg.start_adapter_sha256,
        trained_adapter_sha256: [7; 32],
        dataset_sha256: [8; 32],
        examples: 10,
        trainer: "fixture".into(),
        seconds: 1.0,
        signature: "0x00".into(),
    };
    let mut b = Bundle {
        version: BUNDLE_VERSION.into(),
        ordinal: ORDINAL,
        round_id,
        config_hash: cfg.config_hash(),
        config: cfg.clone(),
        participants: vec![BundleParticipant {
            worker: cfg.roster[0],
            job: "fl-a-0".into(),
            delta_root: [5; 32],
            delta_sha256: [6; 32],
            result,
        }],
        n_values: 16,
        chunks: 4,
        input_hashes: (1..=4u8).map(|i| hex0x(&[i; 32])).collect(),
        output_hashes: (5..=8u8).map(|i| hex0x(&[i; 32])).collect(),
        participants_root: [0; 32],
        input_root: [0; 32],
        output_root: [0; 32],
        adapter_sha256: sha256(adapter),
        record_digest: [0; 32],
        state_counts: [0; 4],
        excluded: vec![
            Exclusion {
                job: "fl-a-1".into(),
                reason: "the delta signature does not recover to the worker".into(),
            },
            Exclusion {
                job: "fl-a-2".into(),
                reason: "the worker is not on the roster".into(),
            },
        ],
    };
    let r = recompute_roots(&b).expect("roots");
    b.participants_root = r.participants_root;
    b.input_root = r.input_root;
    b.output_root = r.output_root;
    b.record_digest = r.record_digest;
    let dir = round_dir(&e.rounds(), &round_id);
    std::fs::create_dir_all(&dir).expect("round dir");
    std::fs::write(
        dir.join("bundle.json"),
        serde_json::to_vec_pretty(&b).expect("bundle"),
    )
    .expect("write bundle");
    std::fs::write(
        dir.join(format!("merged-{}.gguf", hex::encode(b.adapter_sha256))),
        adapter,
    )
    .expect("write adapter");
    b
}

#[tokio::test]
async fn catalog_is_read_only_snapshot() {
    // A lease that lapsed while the coordinator was down: the next read sees
    // an expirable lease, exactly the CP-B-009 shape.
    let e = env("readonly", |s| {
        if let Some(r) = s.jobs.get_mut(&JobId("fl-a-0".into())) {
            r.status = JobStatus::Leased {
                worker: wallet(1).address(),
                expires_at: 1,
                deadline: 1,
            };
        }
    });
    publish(&e, &e.cfg, b"merged adapter bytes");
    let (disk, mem) = (state_bytes(&e), snapshot_json(&e));
    let id = e.id();
    for uri in [
        "/v1/rounds".to_string(),
        format!("/v1/rounds/{id}"),
        format!("/v1/rounds/{id}/adapter"),
    ] {
        let r = e.app().oneshot(get(&uri)).await.expect("get");
        assert_eq!(r.status(), StatusCode::OK, "{uri}");
    }
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{id}")))
        .await
        .expect("detail");
    let v = body_json(r).await;
    assert_eq!(
        v["counts"]["leased"], 0,
        "the lapsed lease counts as pending"
    );
    assert_eq!(v["counts"]["pending"], 3);
    assert_eq!(state_bytes(&e), disk, "the state file was rewritten");
    assert_eq!(snapshot_json(&e), mem, "the in-memory state changed");
    assert!(matches!(
        e.coord.snapshot().jobs[&JobId("fl-a-0".into())].status,
        JobStatus::Leased { .. }
    ));
}

#[tokio::test]
async fn catalog_signed_by_operator_key() {
    let e = env("signed", |_| {});
    let op = operator().address();
    let r = e.app().oneshot(get("/v1/rounds")).await.expect("list");
    assert_eq!(r.status(), StatusCode::OK);
    let v = body_json(r).await;
    assert_eq!(v["v"], 1);
    assert_eq!(v["chainId"], CHAIN_ID, "the signed list names its chain");
    assert!(v["issuedAt"].as_u64().is_some_and(|t| t > 1_700_000_000));
    let rounds = v["rounds"].as_array().expect("rounds");
    assert_eq!(rounds.len(), 2);
    let ids: Vec<&str> = rounds
        .iter()
        .map(|r| r["roundId"].as_str().expect("id"))
        .collect();
    let mut want = vec![e.id(), hex0x(&e.other.round_id(ORDINAL))];
    want.sort();
    assert_eq!(ids, want, "ascending round id order");
    let mine = rounds
        .iter()
        .find(|r| r["roundId"] == e.id())
        .expect("round A");
    assert_eq!(mine["title"], "Round A");
    assert_eq!(mine["leaseHours"], 6);
    assert_eq!(mine["configHash"], hex0x(&e.cfg.config_hash()));
    assert_eq!(recover_envelope(&v), Ok(op));
    // Hybrid: the served list carries both halves and both verify (lead 2026-12-09).
    let cat = CatalogueMldsaKey::from_seed(&CAT_SEED).expect("catalogue key");
    assert_eq!(verify_envelope_hybrid(&v, op, cat.public_key()), Ok(()));

    // Tampering with any entry breaks the signature.
    let mut t = v.clone();
    t["rounds"][0]["minParticipants"] = serde_json::json!(1);
    assert_ne!(recover_envelope(&t), Ok(op));

    // The detail is signed the same way.
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}", e.id())))
        .await
        .expect("detail");
    let d = body_json(r).await;
    assert_eq!(recover_envelope(&d), Ok(op));
    assert_eq!(&d["round"], mine);

    // A key other than the operator's does not verify as the operator.
    let other = wallet(98);
    let stranger = OperatorSigner::new(other.clone(), other.address()).expect("signer");
    let app = router(e.coord.clone()).merge(catalog_router(
        e.coord.clone(),
        e.catalog.clone(),
        Arc::new(stranger),
        None,
        CHAIN_ID,
    ));
    let v = body_json(app.oneshot(get("/v1/rounds")).await.expect("list")).await;
    assert_ne!(recover_envelope(&v), Ok(op));
}

fn post(path: &str, body: serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request")
}

fn sig(w: &Wallet, d: &[u8; 32]) -> String {
    format!(
        "0x{}",
        hex::encode(w.sign_digest_recoverable(d).expect("sign"))
    )
}

fn nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[tokio::test]
async fn detail_counts_match_state() {
    let e = env("counts", |s| {
        if let Some(r) = s.jobs.get_mut(&JobId("fl-a-2".into())) {
            r.status = JobStatus::Done {
                worker: wallet(3).address(),
                at: 1,
            };
        }
        if let Some(r) = s.jobs.get_mut(&JobId("fl-b-0".into())) {
            r.status = JobStatus::Quarantined {
                reason: "fixture".into(),
            };
        }
    });
    // A live lease through the real routes.
    let w1 = wallet(1);
    let probe = serde_json::json!({
        "schema": "nat.divergence-probe/1",
        "backend": "candle-metal", "dtype": "f32", "os": "macos", "arch": "aarch64",
        "perf": { "tokens_per_second": 13_472.0 },
        "self_repeat_identical": true,
    })
    .to_string();
    let ts = nanos();
    let r = e
        .app()
        .oneshot(post(
            "/v1/register",
            serde_json::json!({"probe_json": probe, "timestamp": ts,
                "signature": sig(&w1, &attestation_digest(&probe, ts))}),
        ))
        .await
        .expect("register");
    assert_eq!(r.status(), StatusCode::OK);
    let ts = nanos();
    let r = e
        .app()
        .oneshot(post(
            "/v1/lease",
            serde_json::json!({"timestamp": ts, "signature": sig(&w1, &lease_digest(ts))}),
        ))
        .await
        .expect("lease");
    assert_eq!(r.status(), StatusCode::OK);

    // What the state says, counted here independently of the route.
    let snap = e.coord.snapshot();
    let round = e.cfg.round_id(ORDINAL);
    let mine: Vec<&JobStatus> = snap
        .jobs
        .values()
        .filter(|r| {
            serde_json::from_value::<LoraDeltaPayload>(r.spec.payload.clone())
                .is_ok_and(|p| p.round_id == round)
        })
        .map(|r| &r.status)
        .collect();
    let n = |f: fn(&JobStatus) -> bool| mine.iter().filter(|s| f(s)).count();
    let leased = n(|s| matches!(s, JobStatus::Leased { .. }));
    let pending = n(|s| matches!(s, JobStatus::Pending));
    let done = n(|s| matches!(s, JobStatus::Done { .. }));
    let quarantined = n(|s| matches!(s, JobStatus::Quarantined { .. }));

    let detail = |id: String| {
        let app = e.app();
        async move {
            body_json(
                app.oneshot(get(&format!("/v1/rounds/{id}")))
                    .await
                    .expect("detail"),
            )
            .await
        }
    };
    let c = detail(e.id()).await["counts"].clone();
    // The lease went to one of this round's jobs (or the other round's); the
    // route must agree with the state either way.
    assert_eq!(c["jobs"], 3);
    assert_eq!(c["leased"], leased);
    assert_eq!(c["pending"], pending);
    assert_eq!(c["submitted"], done);
    assert_eq!(c["submitted"], 1);
    assert_eq!(c["quarantined"], quarantined);
    assert_eq!(c["verified"], 0);
    assert_eq!(c["rejected"], 0);
    assert_eq!(c["bundlePublished"], false);
    let total_leased: usize = snap
        .jobs
        .values()
        .filter(|r| matches!(r.status, JobStatus::Leased { .. }))
        .count();
    assert_eq!(total_leased, 1, "exactly one lease is out");

    // The other round counts only its own jobs.
    let c = detail(hex0x(&e.other.round_id(ORDINAL))).await["counts"].clone();
    assert_eq!(c["jobs"], 3);
    assert_eq!(c["quarantined"], 1);
    assert_eq!(c["submitted"], 0);

    // Once published, verified and rejected come from the bundle.
    let b = publish(&e, &e.cfg, b"adapter");
    let c = detail(e.id()).await["counts"].clone();
    assert_eq!(c["bundlePublished"], true);
    assert_eq!(c["verified"], b.participants.len());
    assert_eq!(c["rejected"], b.excluded.len());
}

#[tokio::test]
async fn adapter_404_before_commit() {
    let e = env("before", |_| {});
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
    let v = body_json(r).await;
    assert!(v["error"]
        .as_str()
        .is_some_and(|m| m.contains("no published bundle")));

    // A merged adapter on disk without its bundle is still not served.
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    std::fs::create_dir_all(&dir).expect("dir");
    let stray = b"not yet committed";
    std::fs::write(
        dir.join(format!("merged-{}.gguf", hex::encode(sha256(stray)))),
        stray,
    )
    .expect("write");
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::NOT_FOUND);

    // A round the catalogue does not list, and a malformed id.
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", hex0x(&[7; 32]))))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
    for bad in ["..%2F..%2Fstate.json", "0x1234", &e.id()[2..]] {
        let r = e
            .app()
            .oneshot(get(&format!("/v1/rounds/{bad}/adapter")))
            .await
            .expect("adapter");
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "{bad}");
    }

    // Without a published rounds directory the route does not exist.
    let app = router(e.coord.clone()).merge(catalog_router(
        e.coord.clone(),
        e.catalog.clone(),
        Arc::new(operator()),
        None,
        CHAIN_ID,
    ));
    let r = app
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn adapter_sha_header_matches_bundle() {
    let e = env("served", |_| {});
    let adapter: Vec<u8> = (0..4096u32).flat_map(|i| i.to_le_bytes()).collect();
    let b = publish(&e, &e.cfg, &adapter);
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    for _ in 0..2 {
        // The second read is served from the verified cache.
        let r = e.app().oneshot(get(&uri)).await.expect("adapter");
        assert_eq!(r.status(), StatusCode::OK);
        let h = r.headers().clone();
        assert_eq!(
            h.get(ADAPTER_SHA_HEADER).and_then(|v| v.to_str().ok()),
            Some(hex::encode(b.adapter_sha256).as_str())
        );
        assert_eq!(
            h.get(RECORD_DIGEST_HEADER).and_then(|v| v.to_str().ok()),
            Some(hex0x(&b.record_digest).as_str())
        );
        let body = body_bytes(r).await;
        assert_eq!(sha256(&body), b.adapter_sha256);
        assert_eq!(body, adapter);
    }
}

#[tokio::test]
async fn a_published_round_that_does_not_verify_is_not_served() {
    // The merged adapter does not hash to the bundle.
    let e = env("tampered", |_| {});
    let b = publish(&e, &e.cfg, b"the real adapter");
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    std::fs::write(
        dir.join(format!("merged-{}.gguf", hex::encode(b.adapter_sha256))),
        b"a swapped adapter",
    )
    .expect("swap");
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    let r = e.app().oneshot(get(&uri)).await.expect("adapter");
    assert_eq!(r.status(), StatusCode::CONFLICT);

    // A bundle whose stated record digest does not follow from its leaves.
    let e = env("bad-roots", |_| {});
    let mut b = publish(&e, &e.cfg, b"adapter");
    b.record_digest = [0xee; 32];
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    std::fs::write(dir.join("bundle.json"), serde_json::to_vec(&b).expect("b")).expect("w");
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let d = body_json(
        e.app()
            .oneshot(get(&format!("/v1/rounds/{}", e.id())))
            .await
            .expect("detail"),
    )
    .await;
    assert_eq!(d["counts"]["bundlePublished"], false);

    // Another round's bundle placed under this round's directory.
    let e = env("misplaced", |_| {});
    let theirs = publish(&e, &e.other, b"adapter");
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(
        dir.join("bundle.json"),
        serde_json::to_vec(&theirs).expect("b"),
    )
    .expect("w");
    std::fs::write(
        dir.join(format!(
            "merged-{}.gguf",
            hex::encode(theirs.adapter_sha256)
        )),
        b"adapter",
    )
    .expect("w");
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::CONFLICT);
}

/// Bundle verdicts are cached per file stamp, never past a change: a bundle
/// that was refused is served once the operator replaces it with a good one,
/// and one that was served is refused once it is replaced with a bad one.
#[tokio::test]
async fn a_replaced_bundle_is_judged_again() {
    let e = env("replaced", |_| {});
    let good = publish(&e, &e.cfg, b"adapter");
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    let status = |app: axum::Router, uri: String| async move {
        app.oneshot(get(&uri)).await.expect("adapter").status()
    };
    // One app (and so one cache) across every change.
    let app = e.app();
    assert_eq!(status(app.clone(), uri.clone()).await, StatusCode::OK);

    let mut bad = good.clone();
    bad.record_digest = [0xee; 32];
    std::fs::write(
        dir.join("bundle.json"),
        serde_json::to_vec(&bad).expect("b"),
    )
    .expect("w");
    assert_eq!(status(app.clone(), uri.clone()).await, StatusCode::CONFLICT);
    assert_eq!(status(app.clone(), uri.clone()).await, StatusCode::CONFLICT);
    std::fs::write(
        dir.join("bundle.json"),
        serde_json::to_vec_pretty(&good).expect("b"),
    )
    .expect("w");
    assert_eq!(status(app.clone(), uri.clone()).await, StatusCode::OK);
    std::fs::remove_file(dir.join("bundle.json")).expect("rm");
    assert_eq!(status(app, uri).await, StatusCode::NOT_FOUND);
}

/// A verified bundle replaced by a refused one of the same size with its old
/// mtime is judged again, through one router (one cache).
#[tokio::test]
async fn a_same_size_bundle_replacement_is_not_masked_by_the_cache() {
    let e = env("same-size", |_| {});
    let good = publish(&e, &e.cfg, b"adapter");
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    let path = dir.join("bundle.json");
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    let app = e.app();
    let status = |uri: String| {
        let app = app.clone();
        async move { app.oneshot(get(&uri)).await.expect("adapter").status() }
    };
    assert_eq!(status(uri.clone()).await, StatusCode::OK);
    let before = std::fs::read(&path).expect("read");
    let mtime = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .expect("mtime");
    let mut bad = good.clone();
    bad.record_digest = [0xee; 32];
    let bad_bytes = serde_json::to_vec_pretty(&bad).expect("b");
    assert_eq!(bad_bytes.len(), before.len(), "same size");
    let tmp = dir.join("bundle.json.tmp");
    std::fs::write(&tmp, &bad_bytes).expect("w");
    std::fs::File::options()
        .write(true)
        .open(&tmp)
        .and_then(|f| f.set_modified(mtime))
        .expect("set mtime");
    std::fs::rename(&tmp, &path).expect("rename");
    assert_eq!(status(uri).await, StatusCode::CONFLICT);
}

/// The adapter cache never answers past the file: a deleted adapter is 409,
/// a replaced one is re-read (and refused when it no longer hashes to the
/// bundle), and another round with the same digest is served only from its
/// own file. One router across every step.
#[tokio::test]
async fn the_adapter_cache_follows_the_published_file() {
    let e = env("adapter-cache", |_| {});
    let adapter = b"the merged adapter bytes".to_vec();
    let b = publish(&e, &e.cfg, &adapter);
    let dir = round_dir(&e.rounds(), &e.cfg.round_id(ORDINAL));
    let file = dir.join(format!("merged-{}.gguf", hex::encode(b.adapter_sha256)));
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    let app = e.app();
    let fetch = |uri: String| {
        let app = app.clone();
        async move { app.oneshot(get(&uri)).await.expect("adapter") }
    };
    for _ in 0..2 {
        let r = fetch(uri.clone()).await;
        assert_eq!(r.status(), StatusCode::OK);
        assert_eq!(body_bytes(r).await, adapter);
    }
    std::fs::remove_file(&file).expect("rm");
    assert_eq!(fetch(uri.clone()).await.status(), StatusCode::CONFLICT);
    std::fs::write(&file, &adapter).expect("restore");
    assert_eq!(fetch(uri.clone()).await.status(), StatusCode::OK);
    let mut swapped = adapter.clone();
    swapped[0] ^= 1;
    std::fs::write(&file, &swapped).expect("swap");
    assert_eq!(fetch(uri.clone()).await.status(), StatusCode::CONFLICT);
    std::fs::write(&file, &adapter).expect("restore");
    assert_eq!(fetch(uri).await.status(), StatusCode::OK);

    // Round B publishes the same adapter digest but its file is missing: the
    // bytes cached for round A do not answer for it.
    let theirs = publish(&e, &e.other, &adapter);
    assert_eq!(theirs.adapter_sha256, b.adapter_sha256);
    let other_dir = round_dir(&e.rounds(), &e.other.round_id(ORDINAL));
    std::fs::remove_file(other_dir.join(format!(
        "merged-{}.gguf",
        hex::encode(theirs.adapter_sha256)
    )))
    .expect("rm");
    let other_uri = format!("/v1/rounds/{}/adapter", hex0x(&e.other.round_id(ORDINAL)));
    assert_eq!(fetch(other_uri).await.status(), StatusCode::CONFLICT);
}

/// Characterization: merging the catalogue changes none of the existing
/// routes. `/v1/status` keeps its exact shape and the signed POST routes are
/// still served by the base router.
#[tokio::test]
async fn existing_routes_are_unchanged_with_the_catalogue_merged() {
    let e = env("existing", |_| {});
    let base = body_json(
        router(e.coord.clone())
            .oneshot(get("/v1/status"))
            .await
            .expect("s"),
    )
    .await;
    let merged = body_json(e.app().oneshot(get("/v1/status")).await.expect("s")).await;
    assert_eq!(base, merged);
    assert_eq!(
        merged,
        serde_json::json!({
            "counts": {"pending": 7, "leased": 0, "done": 0, "quarantined": 0, "workers": 0},
            "settlement": "shadow",
        })
    );
    for path in ["/v1/register", "/v1/lease", "/v1/heartbeat", "/v1/submit"] {
        let r = e
            .app()
            .oneshot(post(path, serde_json::json!({})))
            .await
            .expect("post");
        assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY, "{path}");
    }
    // The catalogue routes are GET only.
    let r = e
        .app()
        .oneshot(post("/v1/rounds", serde_json::json!({})))
        .await
        .expect("post");
    assert_eq!(r.status(), StatusCode::METHOD_NOT_ALLOWED);
}

/// The detail is signed with its chain too, so a detail served for one network never verifies as
/// another's (core #1070).
#[tokio::test]
async fn detail_is_signed_with_its_chain_id() {
    let e = env("detail-chain", |_| {});
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}", e.id())))
        .await
        .expect("detail");
    assert_eq!(r.status(), StatusCode::OK);
    let v = body_json(r).await;
    assert_eq!(v["chainId"], CHAIN_ID);
    assert_eq!(v["round"]["terms"], serde_json::Value::Null);
    assert_eq!(recover_envelope(&v), Ok(operator().address()));
    // Changing the chain id after signing breaks the signature.
    let mut t = v.clone();
    t["chainId"] = serde_json::json!(1);
    assert_ne!(recover_envelope(&t), Ok(operator().address()));
}

// SEC6-02 (lead decision 2026-11-30): a group round's merged adapter is downloadable only by that
// group's roster. The fetch carries a fresh timestamp and a signature, by a roster device key,
// over adapter_fetch_digest(round, timestamp). Open and cooperative rounds stay public.

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn signed_get(uri: &str, round: &[u8; 32], who: &Wallet, ts: u64) -> Request<Body> {
    Request::builder()
        .uri(uri)
        .header(FETCH_TS_HEADER, ts.to_string())
        .header(FETCH_SIG_HEADER, sig(who, &adapter_fetch_digest(round, ts)))
        .body(Body::empty())
        .expect("request")
}

#[tokio::test]
async fn a_group_rounds_adapter_goes_only_to_a_roster_signed_fetch() {
    let e = env_kind("group", RoundKind::Group, |_| {});
    let adapter: Vec<u8> = (0..1024u32).flat_map(|i| i.to_le_bytes()).collect();
    let b = publish(&e, &e.cfg, &adapter);
    let uri = format!("/v1/rounds/{}/adapter", e.id());
    let round = e.cfg.round_id(ORDINAL);

    // Unsigned: refused, no bytes.
    let r = e.app().oneshot(get(&uri)).await.expect("adapter");
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    // A key off the roster: refused.
    let r = e
        .app()
        .oneshot(signed_get(&uri, &round, &wallet(9), unix_now()))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    // A roster member, but a stale or a future timestamp: refused.
    for ts in [
        unix_now() - FETCH_WINDOW_SECS - 5,
        unix_now() + FETCH_WINDOW_SECS + 5,
    ] {
        let r = e
            .app()
            .oneshot(signed_get(&uri, &round, &wallet(2), ts))
            .await
            .expect("adapter");
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "ts {ts}");
    }
    // A signature over another round does not open this one.
    let other = e.other.round_id(ORDINAL);
    let ts = unix_now();
    let wrong = Request::builder()
        .uri(&uri)
        .header(FETCH_TS_HEADER, ts.to_string())
        .header(
            FETCH_SIG_HEADER,
            sig(&wallet(2), &adapter_fetch_digest(&other, ts)),
        )
        .body(Body::empty())
        .expect("request");
    assert_eq!(
        e.app().oneshot(wrong).await.expect("adapter").status(),
        StatusCode::FORBIDDEN
    );
    // A roster member with a fresh signature gets the verified adapter.
    let r = e
        .app()
        .oneshot(signed_get(&uri, &round, &wallet(2), unix_now()))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(sha256(&body_bytes(r).await), b.adapter_sha256);
}

#[tokio::test]
async fn open_and_cooperative_round_adapters_stay_public() {
    let e = env_kind("open", RoundKind::Open, |_| {});
    let adapter: Vec<u8> = (0..1024u32).flat_map(|i| i.to_le_bytes()).collect();
    publish(&e, &e.cfg, &adapter);
    let r = e
        .app()
        .oneshot(get(&format!("/v1/rounds/{}/adapter", e.id())))
        .await
        .expect("adapter");
    assert_eq!(r.status(), StatusCode::OK);
}

#[test]
fn the_fetch_digest_is_pinned() {
    let round = [0x5a; 32];
    let mut pre = b"citrate-fl-adapter-fetch/1".to_vec();
    pre.extend_from_slice(&round);
    pre.extend_from_slice(&1_800_000_000u64.to_be_bytes());
    assert_eq!(
        adapter_fetch_digest(&round, 1_800_000_000),
        citrate_training_worker::fl::keccak(&[&pre])
    );
}
