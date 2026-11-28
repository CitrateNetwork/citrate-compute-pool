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
    }
}

fn lora_job(id: &str, cfg: &RoundConfig, ordinal: u64, lease_secs: u64) -> JobSpec {
    JobSpec::new(
        id,
        Capability::Federated,
        serde_json::to_value(LoraDeltaPayload::new(cfg.clone(), ordinal)).expect("payload"),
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
    let s = OperatorSigner::new(w, addr).expect("signer");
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
