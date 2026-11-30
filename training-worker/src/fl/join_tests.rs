use super::*;
use crate::fl::hex0x;
use crate::fl::belnap::{ConfidenceRule, WeightRule};
use crate::fl::round::{ConfigError, RoundConfig};

const NOW: u64 = 1_764_460_800;

/// A test key derived from a fixed string, so no key material is written in the source.
fn device(n: u8) -> Wallet {
    let k = keccak(&[b"citrate-fl-join test device", &[n]]);
    Wallet::from_hex(&hex::encode(k)).expect("test key")
}

/// An operator's draft round config: everything but the roster.
fn draft() -> RoundConfig {
    RoundConfig {
        chain_id: 40204,
        ledger: [0x25; 20],
        cluster_id: [0x39; 32],
        base_model_sha256: [0x33; 32],
        start_adapter_sha256: [0x44; 32],
        roster: Vec::new(),
        min_participants: 3,
        chunk_dim: 4,
        value_scale_log2: 8,
        threshold_pos: 32768,
        threshold_neg: -32768,
        confidence: ConfidenceRule::Nonzero,
        weight: WeightRule::Uniform,
        max_values: 1 << 22,
    }
}

fn join(n: u8, cfg: &RoundConfig) -> JoinRequest {
    JoinRequest::sign(
        &device(n),
        cfg.chain_id,
        cfg.ledger,
        cfg.cluster_id,
        &format!("device-{n}"),
        NOW,
    )
    .expect("sign")
}

#[test]
fn a_signed_join_request_verifies_and_names_the_device_key() {
    let cfg = draft();
    let r = join(1, &cfg);
    assert_eq!(r.device, device(1).address().0);
    assert_eq!(r.v, JOIN_VERSION);
    r.verify(NOW).expect("verifies");
}

#[test]
fn the_join_file_round_trips_and_refuses_unknown_fields() {
    let r = join(1, &draft());
    let s = serde_json::to_string(&r).expect("json");
    let back: JoinRequest = serde_json::from_str(&s).expect("parse");
    assert_eq!(back, r);
    let mut v: serde_json::Value = serde_json::from_str(&s).expect("value");
    v["wallet"] = serde_json::json!("0x00");
    assert!(serde_json::from_value::<JoinRequest>(v).is_err());
}

#[test]
fn every_bound_field_changes_the_digest() {
    let r = join(1, &draft());
    let base = r.digest();
    let mut cases: Vec<JoinRequest> = Vec::new();
    let mut c = r.clone();
    c.chain_id += 1;
    cases.push(c);
    let mut c = r.clone();
    c.ledger[0] ^= 1;
    cases.push(c);
    let mut c = r.clone();
    c.cluster_id[31] ^= 1;
    cases.push(c);
    let mut c = r.clone();
    c.device[19] ^= 1;
    cases.push(c);
    let mut c = r.clone();
    c.label.push('x');
    cases.push(c);
    let mut c = r.clone();
    c.issued_at += 1;
    cases.push(c);
    for c in cases {
        assert_ne!(c.digest(), base);
        assert_eq!(c.verify(NOW), Err(JoinError::Signature), "{c:?}");
    }
}

#[test]
fn a_request_naming_another_device_is_refused() {
    let cfg = draft();
    let mut r = join(1, &cfg);
    r.device = device(2).address().0;
    assert_eq!(r.verify(NOW), Err(JoinError::Signature));
    // Signed by device 2 over device 1's fields: still refused.
    let d1 = join(1, &cfg);
    let sig = device(2)
        .sign_digest_recoverable(&d1.digest())
        .expect("sign");
    let mut forged = d1.clone();
    forged.signature = hex0x(&sig);
    assert_eq!(forged.verify(NOW), Err(JoinError::Signature));
}

#[test]
fn malformed_requests_are_refused_with_a_reason() {
    let cfg = draft();
    let mut r = join(1, &cfg);
    r.v = 2;
    assert_eq!(r.verify(NOW), Err(JoinError::Version(2)));

    let mut r = join(1, &cfg);
    r.signature = "0x1234".into();
    assert_eq!(r.verify(NOW), Err(JoinError::SignatureShape));

    let mut r = join(1, &cfg);
    r.device = [0u8; 20];
    assert_eq!(r.verify(NOW), Err(JoinError::ZeroDevice));

    let r = join(1, &cfg);
    assert_eq!(
        r.verify(NOW - MAX_FUTURE_SKEW_SECS - 1),
        Err(JoinError::Future {
            secs: MAX_FUTURE_SKEW_SECS + 1
        })
    );
    r.verify(NOW - MAX_FUTURE_SKEW_SECS).expect("within skew");
}

#[test]
fn labels_are_short_printable_text() {
    assert!(valid_label("studio-mac"));
    assert!(valid_label(&"a".repeat(MAX_LABEL_BYTES)));
    assert!(!valid_label(&"a".repeat(MAX_LABEL_BYTES + 1)));
    assert!(!valid_label(""));
    assert!(!valid_label("   "));
    assert!(!valid_label("a\nb"));
    assert!(!valid_label("a\u{1b}[31m"));
    let cfg = draft();
    assert_eq!(
        JoinRequest::sign(&device(1), cfg.chain_id, cfg.ledger, cfg.cluster_id, "a\nb", NOW),
        Err(JoinError::Label)
    );
}

#[test]
fn the_roster_is_the_sorted_device_keys_and_makes_a_valid_config() {
    let mut cfg = draft();
    let reqs: Vec<JoinRequest> = [3u8, 1, 2].iter().map(|n| join(*n, &cfg)).collect();
    let roster = build_roster(&cfg, &reqs, NOW).expect("roster");
    let mut want: Vec<Addr> = [1u8, 2, 3].iter().map(|n| device(*n).address().0).collect();
    want.sort_unstable();
    assert_eq!(roster, want);
    cfg.roster = roster;
    cfg.validate().expect("the completed config is valid");
    for n in [1u8, 2, 3] {
        assert!(cfg.in_roster(&device(n).address().0));
    }
}

#[test]
fn a_device_is_admitted_once() {
    let cfg = draft();
    let mut reqs: Vec<JoinRequest> = [1u8, 2, 3].iter().map(|n| join(*n, &cfg)).collect();
    let mut again = join(2, &cfg);
    again.issued_at = NOW - 10;
    again = JoinRequest::sign(
        &device(2),
        cfg.chain_id,
        cfg.ledger,
        cfg.cluster_id,
        "device-2-again",
        again.issued_at,
    )
    .expect("sign");
    reqs.push(again);
    assert_eq!(
        build_roster(&cfg, &reqs, NOW),
        Err(JoinError::Duplicate(hex0x(&device(2).address().0)))
    );
}

#[test]
fn a_join_file_for_another_cluster_ledger_or_chain_is_refused() {
    let cfg = draft();
    for tweak in 0..3 {
        let mut other = cfg.clone();
        match tweak {
            0 => other.chain_id += 1,
            1 => other.ledger[0] ^= 1,
            _ => other.cluster_id[0] ^= 1,
        }
        let reqs = vec![join(1, &cfg), join(2, &cfg), join(3, &other)];
        assert_eq!(build_roster(&cfg, &reqs, NOW), Err(JoinError::Scope));
    }
}

#[test]
fn fewer_than_three_devices_is_never_a_roster() {
    let mut cfg = draft();
    let two = vec![join(1, &cfg), join(2, &cfg)];
    assert_eq!(
        build_roster(&cfg, &two, NOW),
        Err(JoinError::TooFew { got: 2, need: 3 })
    );
    // A config asking for fewer than the floor still needs three.
    cfg.min_participants = 1;
    assert_eq!(
        build_roster(&cfg, &two, NOW),
        Err(JoinError::TooFew { got: 2, need: 3 })
    );
    // And one asking for more needs that many.
    cfg.min_participants = 4;
    let three: Vec<JoinRequest> = [1u8, 2, 3].iter().map(|n| join(*n, &cfg)).collect();
    assert_eq!(
        build_roster(&cfg, &three, NOW),
        Err(JoinError::TooFew { got: 3, need: 4 })
    );
}

#[test]
fn one_bad_file_refuses_the_whole_roster() {
    let cfg = draft();
    let mut bad = join(3, &cfg);
    bad.label = "changed".into();
    let reqs = vec![join(1, &cfg), join(2, &cfg), bad];
    assert_eq!(build_roster(&cfg, &reqs, NOW), Err(JoinError::Signature));
}

#[test]
fn an_empty_roster_draft_is_not_a_valid_config() {
    // The operator's draft has no roster until the join files arrive, and is never usable as is.
    assert!(matches!(
        draft().validate(),
        Err(ConfigError::RosterTooSmall { .. })
    ));
}

/// The shared test vector (also checked by citrate-core's device worker key): a fixed key, a
/// fixed request, its digest and its deterministic (RFC 6979) signature.
#[test]
fn the_join_v1_test_vector_holds() {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/join-v1/vector.json")).expect("vector");
    let key = keccak(&[v["key_preimage"].as_str().expect("preimage").as_bytes()]);
    let w = Wallet::from_hex(&hex::encode(key)).expect("key");
    let r: JoinRequest = serde_json::from_value(v["request"].clone()).expect("request");
    assert_eq!(hex0x(&r.device), hex0x(&w.address().0));
    assert_eq!(hex0x(&r.digest()), v["digest"].as_str().expect("digest"));
    let again = JoinRequest::sign(&w, r.chain_id, r.ledger, r.cluster_id, &r.label, r.issued_at)
        .expect("sign");
    assert_eq!(again, r, "signing is deterministic and matches the vector");
    r.verify(r.issued_at).expect("verifies");
}

/// Regenerates the vector: `cargo test -p citrate-training-worker write_join_v1_vector -- --ignored`.
/// Only for a deliberate format change, which also changes `JOIN_DOMAIN`.
#[test]
#[ignore]
fn write_join_v1_vector() {
    let preimage = "citrate-fl-join/1 test vector key";
    let w = Wallet::from_hex(&hex::encode(keccak(&[preimage.as_bytes()]))).expect("key");
    let r = JoinRequest::sign(&w, 40204, [0x25; 20], [0x39; 32], "qa-device-1", NOW).expect("sign");
    let v = serde_json::json!({
        "note": "L8-WP05 join file v1 test vector; the key is keccak256(key_preimage). Test only.",
        "key_preimage": preimage,
        "request": r,
        "digest": hex0x(&r.digest()),
    });
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/fl/fixtures/join-v1/vector.json");
    std::fs::write(path, serde_json::to_string_pretty(&v).expect("json") + "\n").expect("write");
}
