use super::*;
use crate::job::{Capability, JobId, JobSpec};
use citrate_training_worker::fl::belnap::{ConfidenceRule, WeightRule};
use citrate_training_worker::fl::round::RoundConfig;

fn config(cluster: u8) -> RoundConfig {
    RoundConfig {
        chain_id: 40204,
        ledger: [0x11; 20],
        cluster_id: [cluster; 32],
        base_model_sha256: [0x33; 32],
        start_adapter_sha256: [0x44; 32],
        roster: vec![[1; 20], [2; 20], [3; 20]],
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

fn lora_job(id: &str, cfg: &RoundConfig, ordinal: u64, lease_secs: u64) -> JobSpec {
    JobSpec::new(
        id,
        Capability::Federated,
        serde_json::to_value(
            LoraDeltaPayload::new(cfg.clone(), ordinal).with_data_class("hermes-conversations"),
        )
        .expect("payload"),
    )
    .with_lease_secs(lease_secs)
}

/// A state holding three jobs of round (cluster 0x22, ordinal 7) and one
/// unrelated ladder job.
fn state() -> (State, RoundConfig) {
    let cfg = config(0x22);
    let mut s = State::default();
    for i in 0..3 {
        s.add_job(lora_job(&format!("fl-{i}"), &cfg, 7, 6 * 3600));
    }
    s.add_job(JobSpec::new(
        "ladder-0",
        Capability::Probe,
        serde_json::json!({"task": "train"}),
    ));
    (s, cfg)
}

fn meta(cfg: &RoundConfig, ordinal: u64) -> RoundMeta {
    RoundMeta {
        round_id: hex0x(&cfg.round_id(ordinal)),
        title: "Cooperative tool-use round".into(),
        kind: RoundKind::Cooperative,
        group_hash: None,
        data_class: "hermes-conversations".into(),
        lora_rank: 16,
        opens_at: 1_800_000_000,
        closes_at: 1_800_086_400,
        terms: None,
    }
}

fn refused(metas: &[RoundMeta], s: &State) -> String {
    Catalog::build(metas, s).expect_err("must refuse").to_string()
}

#[test]
fn the_entry_joins_the_round_file_with_the_job_state() {
    let (s, cfg) = state();
    let c = Catalog::build(&[meta(&cfg, 7)], &s).expect("catalogue");
    assert_eq!(c.len(), 1);
    let e = c.get(&cfg.round_id(7)).expect("entry");
    assert_eq!(e.round_id, hex0x(&cfg.round_id(7)));
    assert_eq!(e.base_model_sha256, hex0x(&cfg.base_model_sha256));
    assert_eq!(e.start_adapter_sha256, hex0x(&cfg.start_adapter_sha256));
    assert_eq!(e.min_participants, cfg.min_participants);
    assert_eq!(e.lease_hours, 6);
    assert_eq!(e.frl_cluster_id, hex0x(&cfg.cluster_id));
    assert_eq!(e.ordinal, 7);
    assert_eq!(e.config_hash, hex0x(&cfg.config_hash()));
    assert_eq!(e.lora_rank, 16);
    assert_eq!(e.data_class, "hermes-conversations");
    assert_eq!(e.group_hash, None);
    // The wire names are the frozen lane 3.1 names, and nothing else.
    let v = serde_json::to_value(e).expect("json");
    let mut keys: Vec<&str> = v
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "baseModelSha256",
            "closesAt",
            "configHash",
            "dataClass",
            "frlClusterId",
            "groupHash",
            "kind",
            "leaseHours",
            "loraRank",
            "minParticipants",
            "opensAt",
            "ordinal",
            "roundId",
            "startAdapterSha256",
            "terms",
            "title",
        ]
    );
}

#[test]
fn a_round_file_entry_without_jobs_refuses_the_boot() {
    let (s, cfg) = state();
    let msg = refused(&[meta(&cfg, 8)], &s);
    assert!(msg.contains("no valid lora_delta job"), "{msg}");
}

#[test]
fn jobs_of_one_round_must_agree() {
    let (mut s, cfg) = state();
    s.add_job(lora_job("fl-odd-lease", &cfg, 7, 3600));
    assert!(refused(&[meta(&cfg, 7)], &s).contains("lease_secs"));

    let (mut s, cfg) = state();
    let mut other = cfg.clone();
    other.roster = vec![[1; 20], [2; 20], [3; 20], [4; 20]];
    other.min_participants = 4;
    assert_eq!(other.round_id(7), cfg.round_id(7), "same round key, other config");
    s.add_job(lora_job("fl-other-config", &other, 7, 6 * 3600));
    assert!(refused(&[meta(&cfg, 7)], &s).contains("different round configs"));
}

#[test]
fn the_jobs_must_state_the_round_files_data_class() {
    let cfg = config(0x22);
    let job = |id: &str, class: Option<&str>| {
        let mut p = LoraDeltaPayload::new(cfg.clone(), 7);
        if let Some(c) = class {
            p = p.with_data_class(c);
        }
        JobSpec::new(
            id,
            Capability::Federated,
            serde_json::to_value(p).expect("payload"),
        )
        .with_lease_secs(6 * 3600)
    };
    // A classless job (the generator before --data-class): managed workers
    // decline it, so it cannot back a catalogue round.
    let mut s = State::default();
    s.add_job(job("fl-0", None));
    let msg = refused(&[meta(&cfg, 7)], &s);
    assert!(msg.contains("data_class is missing or differs"), "{msg}");
    // A job of another class under the same round id.
    let mut s = State::default();
    s.add_job(job("fl-0", Some("hermes-conversations")));
    s.add_job(job("fl-1", Some("site-pages")));
    let msg = refused(&[meta(&cfg, 7)], &s);
    assert!(msg.contains("data_class is missing or differs"), "{msg}");
    // Every job stating the round file's class.
    let mut s = State::default();
    s.add_job(job("fl-0", Some("hermes-conversations")));
    s.add_job(job("fl-1", Some("hermes-conversations")));
    assert!(Catalog::build(&[meta(&cfg, 7)], &s).is_ok());
}

#[test]
fn the_data_class_rule_is_the_workers() {
    let (s, cfg) = state();
    for bad in ["-hermes", "hermes-", &"a".repeat(49)] {
        let mut m = meta(&cfg, 7);
        m.data_class = bad.to_string();
        assert!(refused(&[m], &s).contains("dataClass"), "{bad}");
    }
}

fn cold_app(name: &str) -> (Shared, B32, RoundCatalogEntry, PathBuf) {
    let (s, cfg) = state();
    let dir = std::env::temp_dir().join(format!("citrate-cat-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let store = crate::store::Store::new(dir.join("state.json"));
    store.save(&s).expect("save");
    let coord = Arc::new(
        Coordinator::open_with(store, crate::state::Policy::default()).expect("coordinator"),
    );
    let catalog = Arc::new(Catalog::build(&[meta(&cfg, 7)], &s).expect("catalogue"));
    let w = Wallet::from_hex(&format!("{:064x}", 0x7001)).expect("wallet");
    let addr = w.address();
    let signer = Arc::new(
        OperatorSigner::new(w, addr)
            .expect("signer")
            .with_catalogue_key(CatalogueMldsaKey::from_seed(&[0x71u8; 32]).expect("key")),
    );
    let rounds = dir.join("rounds");
    let key = cfg.round_id(7);
    std::fs::create_dir_all(round_dir(&rounds, &key)).expect("round dir");
    let entry = catalog.get(&key).expect("entry").clone();
    // Grace 0: these tests count cache hits on files written a moment ago. The racy-stamp rule
    // (a file changed within the grace is not cached) has its own tests below.
    let app = new_app_with_grace(
        coord,
        catalog,
        signer,
        Some(rounds.clone()),
        40204,
        std::time::Duration::ZERO,
    );
    (app, key, entry, round_dir(&rounds, &key).join("bundle.json"))
}

fn grace_app(name: &str, grace: std::time::Duration) -> (Shared, B32, RoundCatalogEntry, PathBuf) {
    let (app, key, entry, bundle) = cold_app(name);
    let app = new_app_with_grace(
        app.coord.clone(),
        app.catalog.clone(),
        app.signer.clone(),
        app.rounds.clone(),
        app.chain_id,
        grace,
    );
    (app, key, entry, bundle)
}

/// The racy-stamp rule: file times come from a coarse clock (one kernel tick on Linux), so two
/// same-size in-place writes inside one tick leave the same stamp. A bundle changed within the
/// grace of the moment it was stamped is therefore judged again on every request, never cached.
#[tokio::test]
async fn a_bundle_changed_within_the_grace_is_not_cached() {
    let (app, key, entry, bundle) = grace_app("racy", DEFAULT_RACY_GRACE);
    std::fs::write(&bundle, b"{\"a\": 1}").expect("write");
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 2, "a racy stamp is never a cache hit");
}

#[test]
fn a_stamp_is_settled_only_past_the_grace() {
    let dir = std::env::temp_dir().join(format!("citrate-cat-settled-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let f = dir.join("f");
    std::fs::write(&f, b"x").expect("write");
    let s = stamp_of(&f).expect("stat").expect("exists");
    let now = std::time::SystemTime::now();
    let g = DEFAULT_RACY_GRACE;
    assert!(!s.settled(now, g), "just written");
    assert!(s.settled(now + g + std::time::Duration::from_secs(1), g));
    assert!(s.settled(now, std::time::Duration::ZERO), "grace 0 keeps the old behaviour");
    // A clock behind the file (set back, or skewed) is never settled.
    assert!(!s.settled(now - std::time::Duration::from_secs(3600), g));
    // An mtime set into the past does not make a fresh file settled: the change time moved.
    std::fs::File::options()
        .write(true)
        .open(&f)
        .and_then(|h| h.set_modified(now - std::time::Duration::from_secs(3600)))
        .expect("set mtime");
    let s = stamp_of(&f).expect("stat").expect("exists");
    #[cfg(unix)]
    assert!(!s.settled(std::time::SystemTime::now(), g));
    std::fs::remove_dir_all(&dir).ok();
}

fn verifications(app: &Shared) -> u64 {
    app.verifications.load(std::sync::atomic::Ordering::Relaxed)
}

/// A burst of cold requests reads and verifies one bundle generation once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_cold_requests_verify_a_bundle_once() {
    let (app, key, entry, bundle) = cold_app("coalesce");
    std::fs::write(&bundle, b"{\"not\": \"a bundle\"}").expect("write");
    // Hold the verification slot until every request has found the cache
    // cold and is waiting for it, so the burst is really concurrent.
    let slot = Arc::clone(&app.verify_load).lock_owned().await;
    let calls: Vec<_> = (0..32)
        .map(|_| {
            let (app, entry) = (Arc::clone(&app), entry.clone());
            tokio::spawn(async move { published_off_runtime(&app, key, &entry).await })
        })
        .collect();
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert_eq!(verifications(&app), 0, "nobody verifies without the slot");
    drop(slot);
    for c in calls {
        assert!(c.await.expect("join").is_err(), "a bad bundle never verifies");
    }
    assert_eq!(verifications(&app), 1);
    // Cached while unchanged; judged again once replaced.
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 1);
    std::fs::write(&bundle, b"{\"still\": \"not a bundle\"}").expect("write");
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 2);
}

/// Same size, same mtime, different bytes: the stamp still changes (inode on
/// an atomic replace, change time on an in-place write).
#[cfg(unix)]
#[tokio::test]
async fn a_same_size_replacement_with_the_old_mtime_is_judged_again() {
    let (app, key, entry, bundle) = cold_app("stamp");
    std::fs::write(&bundle, b"{\"a\": 1}").expect("write");
    let mtime = std::fs::metadata(&bundle)
        .and_then(|m| m.modified())
        .expect("mtime");
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 1);

    // Atomic replace: write beside it, keep the old mtime, rename over it.
    let tmp = bundle.with_extension("tmp");
    std::fs::write(&tmp, b"{\"b\": 2}").expect("write");
    std::fs::File::options()
        .write(true)
        .open(&tmp)
        .and_then(|f| f.set_modified(mtime))
        .expect("set mtime");
    std::fs::rename(&tmp, &bundle).expect("rename");
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 2);

    // In-place rewrite of the same size, mtime set back.
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(&bundle, b"{\"c\": 3}").expect("write");
    std::fs::File::options()
        .write(true)
        .open(&bundle)
        .and_then(|f| f.set_modified(mtime))
        .expect("set mtime");
    assert!(published_off_runtime(&app, key, &entry).await.is_err());
    assert_eq!(verifications(&app), 3);
}

type Edit = Box<dyn Fn(&mut RoundMeta)>;

#[test]
fn the_round_file_is_checked_field_by_field() {
    let (s, cfg) = state();
    let base = meta(&cfg, 7);
    let cases: Vec<(&str, Edit)> = vec![
        ("roundId", Box::new(|m| m.round_id = m.round_id[2..].to_string())),
        ("roundId", Box::new(|m| m.round_id = "0x../../etc".into())),
        ("title", Box::new(|m| m.title = String::new())),
        ("title", Box::new(|m| m.title = "a\u{7}b".into())),
        ("title", Box::new(|m| m.title = " padded".into())),
        ("title", Box::new(|m| m.title = "x".repeat(121))),
        ("dataClass", Box::new(|m| m.data_class = "Hermes".into())),
        ("dataClass", Box::new(|m| m.data_class = String::new())),
        ("loraRank", Box::new(|m| m.lora_rank = 0)),
        ("loraRank", Box::new(|m| m.lora_rank = 257)),
        ("opensAt", Box::new(|m| m.closes_at = m.opens_at)),
        ("groupHash", Box::new(|m| m.kind = RoundKind::Group)),
        (
            "groupHash",
            Box::new(|m| m.group_hash = Some(hex0x(&[5; 32]))),
        ),
        (
            "groupHash",
            Box::new(|m| {
                m.kind = RoundKind::Group;
                m.group_hash = Some("0x1234".into());
            }),
        ),
    ];
    for (field, f) in cases {
        let mut m = base.clone();
        f(&mut m);
        let msg = refused(&[m.clone()], &s);
        assert!(msg.contains(field), "{field}: {msg} for {m:?}");
    }
    let mut g = base.clone();
    g.kind = RoundKind::Group;
    g.group_hash = Some(hex0x(&[5; 32]));
    let c = Catalog::build(&[g], &s).expect("a group round with a hash");
    assert_eq!(
        c.get(&cfg.round_id(7)).and_then(|e| e.group_hash.clone()),
        Some(hex0x(&[5; 32]))
    );
    assert!(matches!(
        Catalog::build(&[base.clone(), base], &s),
        Err(CatalogError::Duplicate(_))
    ));
}

#[test]
fn the_round_file_refuses_unknown_fields() {
    let (_, cfg) = state();
    let mut v = serde_json::json!({
        "roundId": hex0x(&cfg.round_id(7)), "title": "t", "kind": "open", "groupHash": null,
        "dataClass": "d", "loraRank": 8, "opensAt": 1, "closesAt": 2,
    });
    assert!(serde_json::from_value::<RoundMeta>(v.clone()).is_ok());
    v["minParticipants"] = serde_json::json!(1);
    assert!(serde_json::from_value::<RoundMeta>(v).is_err());
}

#[test]
fn counts_expire_on_a_clone_and_leave_the_state_alone() {
    let (mut s, cfg) = state();
    let round = cfg.round_id(7);
    let id = JobId("fl-0".into());
    let w = H160::repeat_byte(1);
    if let Some(r) = s.jobs.get_mut(&id) {
        r.status = JobStatus::Leased {
            worker: w,
            expires_at: 100,
            deadline: 100,
        };
    }
    if let Some(r) = s.jobs.get_mut(&JobId("fl-1".into())) {
        r.status = JobStatus::Done { worker: w, at: 50 };
    }
    let before = serde_json::to_value(&s).expect("json");
    let live = round_counts(&s, &round, 99);
    assert_eq!((live.jobs, live.pending, live.leased, live.submitted), (3, 1, 1, 1));
    let lapsed = round_counts(&s, &round, 101);
    assert_eq!((lapsed.pending, lapsed.leased, lapsed.submitted), (2, 0, 1));
    assert_eq!(serde_json::to_value(&s).expect("json"), before);
    assert!(matches!(s.jobs[&id].status, JobStatus::Leased { .. }));
}

#[test]
fn canonical_json_sorts_keys_at_every_depth() {
    let v: Value =
        serde_json::from_str(r#"{"b":1,"a":{"d":[2,{"z":0,"y":-1}],"c":"x\n\"é"},"A":null}"#)
            .expect("json");
    assert_eq!(
        canonical_json(&v).expect("canonical"),
        r#"{"A":null,"a":{"c":"x\n\"é","d":[2,{"y":-1,"z":0}]},"b":1}"#
    );
    assert!(canonical_json(&serde_json::json!({"x": 1.5})).is_err());
}

/// splitmix64, so the property cases are reproducible from the seed.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn string(&mut self) -> String {
        const ALPHABET: &[&str] = &[
            "a", "b", "Z", "0", "-", "_", " ", "\"", "\\", "\n", "\t", "\u{1}", "é", "ß", "中",
            "😀", "/", "{", "}",
        ];
        (0..self.below(6))
            .map(|_| ALPHABET[self.below(ALPHABET.len() as u64) as usize])
            .collect()
    }

    fn value(&mut self, depth: u32) -> Value {
        let pick = if depth == 0 { self.below(4) } else { self.below(6) };
        match pick {
            0 => Value::Null,
            1 => Value::Bool(self.below(2) == 1),
            2 => {
                let x = self.next();
                if x.is_multiple_of(2) {
                    serde_json::json!(x >> 1)
                } else {
                    serde_json::json!(-((x >> 2) as i64))
                }
            }
            3 => Value::String(self.string()),
            4 => Value::Array((0..self.below(4)).map(|_| self.value(depth - 1)).collect()),
            _ => {
                let mut m = serde_json::Map::new();
                for _ in 0..self.below(5) {
                    m.insert(self.string(), self.value(depth - 1));
                }
                Value::Object(m)
            }
        }
    }
}

/// The same value written with its object keys in a shuffled order.
fn shuffled_text(v: &Value, g: &mut Gen) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter()
                .map(|x| shuffled_text(x, g))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Object(o) => {
            let mut kv: Vec<(&String, &Value)> = o.iter().collect();
            for i in (1..kv.len()).rev() {
                kv.swap(i, g.below(i as u64 + 1) as usize);
            }
            let parts: Vec<String> = kv
                .into_iter()
                .map(|(k, x)| {
                    format!(
                        "{} : {}",
                        serde_json::to_string(k).expect("key"),
                        shuffled_text(x, g)
                    )
                })
                .collect();
            format!("{{ {} }}", parts.join(" , "))
        }
        other => serde_json::to_string(other).expect("scalar"),
    }
}

/// Property (512 seeded cases): canonical JSON is a fixed point of
/// parse-then-canonicalise, does not depend on the order keys were written in
/// or on whitespace, and the signed digest follows it exactly.
#[test]
fn catalog_canonical_json_stable() {
    let mut g = Gen(0x5eed_0020);
    for case in 0..512 {
        let v = g.value(4);
        let c = canonical_json(&v).expect("canonical");
        let back: Value = serde_json::from_str(&c).expect("canonical JSON parses");
        assert_eq!(back, v, "case {case}: round trip");
        assert_eq!(canonical_json(&back).expect("again"), c, "case {case}: fixed point");
        let text = shuffled_text(&v, &mut g);
        let reread: Value = serde_json::from_str(&text).expect("shuffled parses");
        assert_eq!(
            canonical_json(&reread).expect("shuffled"),
            c,
            "case {case}: key order"
        );
        assert_eq!(
            envelope_digest(&reread).expect("digest"),
            envelope_digest(&v).expect("digest"),
            "case {case}: digest"
        );
    }
}

/// Property: any one changed field of a catalogue body changes the digest, so a
/// signature never covers two different catalogues.
#[test]
fn any_changed_entry_field_changes_the_digest() {
    let (s, cfg) = state();
    let c = Catalog::build(&[meta(&cfg, 7)], &s).expect("catalogue");
    let body = serde_json::json!({"v": 1, "rounds": c.entries(), "issuedAt": 1_800_000_000u64});
    let d0 = envelope_digest(&body).expect("digest");
    let fields: Vec<String> = body["rounds"][0]
        .as_object()
        .expect("entry")
        .keys()
        .cloned()
        .collect();
    for f in fields {
        let mut b = body.clone();
        let old = b["rounds"][0][&f].clone();
        b["rounds"][0][&f] = match old {
            Value::Number(n) => serde_json::json!(n.as_u64().unwrap_or(0) + 1),
            Value::Null => Value::String(hex0x(&[9; 32])),
            Value::String(s) => Value::String(format!("{s}x")),
            other => panic!("unexpected {other}"),
        };
        assert_ne!(envelope_digest(&b).expect("digest"), d0, "{f}");
    }
}

#[test]
fn the_signer_must_be_the_declared_operator() {
    let w = Wallet::from_hex(&format!("{:064x}", 0x7001)).expect("wallet");
    let addr = w.address();
    assert!(OperatorSigner::new(w.clone(), H160::repeat_byte(9)).is_err());
    let s = OperatorSigner::new(w, addr)
        .expect("signer")
        .with_catalogue_key(CatalogueMldsaKey::from_seed(&[0x72u8; 32]).expect("key"));
    let env = s.sign(serde_json::json!({"v": 1, "rounds": []})).expect("sign");
    let sig = env["sig"].as_str().expect("sig");
    assert_eq!(sig.len(), 2 + 130);
    assert!(sig.ends_with("1b") || sig.ends_with("1c"), "v is 27 or 28: {sig}");
    assert_eq!(recover_envelope(&env), Ok(addr));
    // A changed body no longer recovers to the operator.
    let mut t = env.clone();
    t["v"] = serde_json::json!(2);
    assert_ne!(recover_envelope(&t), Ok(addr));
    // A recovery id outside 27/28 is refused rather than reinterpreted.
    let mut raw = sig.to_string();
    raw.truncate(raw.len() - 2);
    raw.push_str("00");
    let mut t = env;
    t["sig"] = Value::String(raw);
    assert!(recover_envelope(&t).is_err());
}

#[test]
fn ids_and_addresses_are_parsed_strictly() {
    let id = [0xab; 32];
    assert_eq!(parse_b32(&hex0x(&id)), Some(id));
    assert_eq!(parse_b32(&hex::encode(id)), None, "needs 0x");
    assert_eq!(parse_b32(&format!("{}0", hex0x(&id))), None);
    assert_eq!(parse_b32(&format!("0x{}", "g".repeat(64))), None);
    assert_eq!(
        parse_address(&format!("0x{}", "1".repeat(40))),
        Some(H160::repeat_byte(0x11))
    );
    assert_eq!(parse_address(&"1".repeat(40)), None);
    assert_eq!(parse_address("0x11"), None);
}

#[cfg(unix)]
#[test]
fn the_passphrase_file_must_be_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("citrate-cat-pass-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let p = dir.join("pass");
    std::fs::write(&p, "correct horse\n").expect("write");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o640)).expect("chmod");
    assert!(read_passphrase_file(&p)
        .expect_err("group-readable")
        .contains("group or others"));
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o400)).expect("chmod");
    assert_eq!(
        read_passphrase_file(&p).expect("private").as_str(),
        "correct horse"
    );
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).expect("chmod");
    std::fs::write(&p, "\n").expect("write");
    assert!(read_passphrase_file(&p).expect_err("empty").contains("empty"));
    assert!(load_operator(&dir.join("none.json"), &p, "0x11").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- L8-WP20b: chainId on the signed bodies and the hash-pinned round terms ----

const TERMS_SHA: &str = "0x00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

#[test]
fn terms_absent_is_null_on_the_wire() {
    let (s, cfg) = state();
    let c = Catalog::build(&[meta(&cfg, 7)], &s).expect("catalogue");
    let v = serde_json::to_value(c.get(&cfg.round_id(7)).expect("entry")).expect("json");
    assert!(v.as_object().expect("obj").contains_key("terms"), "the key is present");
    assert_eq!(v["terms"], serde_json::Value::Null);
}

#[test]
fn terms_are_a_hash_pinned_https_reference_and_nothing_else() {
    let (s, cfg) = state();
    let mut m = meta(&cfg, 7);
    m.terms = Some(RoundTerms {
        url: "https://citrate.ai/rounds/public-1/terms.pdf".into(),
        sha256: TERMS_SHA.to_ascii_uppercase().replacen("0X", "0x", 1),
    });
    let c = Catalog::build(&[m], &s).expect("catalogue");
    let v = serde_json::to_value(c.get(&cfg.round_id(7)).expect("entry")).expect("json");
    assert_eq!(
        v["terms"],
        serde_json::json!({"url": "https://citrate.ai/rounds/public-1/terms.pdf", "sha256": TERMS_SHA}),
        "the hash is normalised to lowercase"
    );
    let mut keys: Vec<&str> = v["terms"].as_object().expect("obj").keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["sha256", "url"], "no amount, schedule or pool field exists");
}

#[test]
fn bad_terms_refuse_the_boot() {
    let (s, cfg) = state();
    for (url, sha) in [
        ("http://citrate.ai/t.pdf", TERMS_SHA),
        ("https://", TERMS_SHA),
        ("https://citrate.ai/a b", TERMS_SHA),
        ("https://citrate.ai/t\u{7}", TERMS_SHA),
        ("https://user:pw@citrate.ai/t", TERMS_SHA),
        ("https://citrate.ai/t.pdf", "0x1234"),
        ("https://citrate.ai/t.pdf", "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"),
    ] {
        let mut m = meta(&cfg, 7);
        m.terms = Some(RoundTerms { url: url.into(), sha256: sha.into() });
        assert!(refused(&[m], &s).contains("terms"), "{url} {sha}");
    }
    let mut m = meta(&cfg, 7);
    m.terms = Some(RoundTerms { url: format!("https://citrate.ai/{}", "a".repeat(600)), sha256: TERMS_SHA.into() });
    assert!(refused(&[m], &s).contains("terms"), "over-long url");
}

#[test]
fn the_round_file_terms_object_is_strict() {
    let one = |terms: &str| {
        format!(
            r#"[{{"roundId":"0x{}","title":"t","kind":"open","groupHash":null,"dataClass":"x","loraRank":1,"opensAt":1,"closesAt":2{terms}}}]"#,
            "11".repeat(32)
        )
    };
    let parse = |j: &str| serde_json::from_str::<Vec<RoundMeta>>(j);
    assert!(parse(&one("")).expect("terms may be left out")[0].terms.is_none());
    assert!(parse(&one(r#","terms":null"#)).expect("null")[0].terms.is_none());
    assert!(parse(&one(&format!(r#","terms":{{"url":"https://a.b/t","sha256":"{TERMS_SHA}"}}"#))).is_ok());
    assert!(
        parse(&one(&format!(r#","terms":{{"url":"https://a.b/t","sha256":"{TERMS_SHA}","amount":"1"}}"#))).is_err(),
        "an amount (or any other field) in the terms object is refused"
    );
}

#[test]
fn chain_id_is_parsed_strictly() {
    assert_eq!(parse_chain_id("40204"), Ok(40204));
    for bad in ["", "0", "-1", "0x9d0c", " 40204", "40204 ", "4e4", "18446744073709551616"] {
        assert!(parse_chain_id(bad).is_err(), "{bad:?}");
    }
}

/// Shared terms-URL vector (the same list is in citrate-compute-pool fl_catalog_tests.rs and
/// citrate-core lanes/l8/fl_catalog_tests.rs): `true` is accepted by both sides.
const TERMS_URL_CASES: &[(&str, bool)] = &[
    ("https://citrate.ai/rounds/public-1/terms.pdf", true),
    ("https://terms.citrate.ai/r/1?v=2", true),
    ("http://citrate.ai/t.pdf", false),
    ("https://", false),
    ("https:///t", false),
    ("https://:443/x", false),
    ("https://u@citrate.ai/t", false),
    ("https://user:pw@citrate.ai/t", false),
    ("https://good.example\\.evil.example/terms", false),
    ("https://good.example%2F@evil.example/t", false),
    ("https://citrate.ai/a%20b", false),
    ("https://citrate.ai:8443/t", false),
    ("https://citrate.ai:443/t", false),
    ("https://Citrate.ai/t", false),
    ("https://citrate.ai", false),
    ("https://citrate.ai/a b", false),
    ("https://citrate.ai/t\u{7}", false),
    ("https://citr\u{e4}te.ai/t", false),
];

#[test]
fn terms_urls_follow_the_shared_vector() {
    for (u, ok) in TERMS_URL_CASES {
        assert_eq!(valid_terms_url(u), *ok, "{u:?}");
    }
}

// ---- L8-WP25: the operator key from `op run` (owner decision 2026-11-29) ----

#[test]
fn a_raw_operator_key_must_have_the_declared_address() {
    let key = zeroize::Zeroizing::new(format!("0x{:064x}", 0x7001));
    let addr = Wallet::from_hex(&format!("{:064x}", 0x7001)).expect("wallet").address();
    let s = operator_from_raw_key(key.clone(), &format!("{addr:?}")).expect("matching address");
    assert_eq!(s.address(), addr);
    assert!(
        operator_from_raw_key(key.clone(), "0x0000000000000000000000000000000000000001").is_err(),
        "a key for another address refuses the boot"
    );
    assert!(operator_from_raw_key(zeroize::Zeroizing::new("0x1234".into()), &format!("{addr:?}")).is_err());
    assert!(operator_from_raw_key(key, "not an address").is_err());
}

#[test]
fn the_operator_key_env_is_taken_once_and_removed() {
    // A name only this test uses, so no other test reads it concurrently.
    const NAME: &str = "CITRATE_TEST_TAKE_SECRET_ENV_7001";
    std::env::set_var(NAME, "  0xabc  ");
    let v = take_secret_env(NAME).expect("set");
    assert_eq!(v.as_str(), "0xabc", "trimmed");
    assert!(std::env::var_os(NAME).is_none(), "removed from the environment");
    assert!(take_secret_env(NAME).is_none(), "taken only once");
    std::env::set_var(NAME, "   ");
    assert!(take_secret_env(NAME).is_none(), "blank is unset");
    assert!(std::env::var_os(NAME).is_none());
}
