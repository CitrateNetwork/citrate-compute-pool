use super::*;
use crate::fl::belnap::{ConfidenceRule, WeightRule};
use crate::fl::hex0x;
use crate::fl::round::{ConfigError, RoundConfig};

const NOW: u64 = 1_764_460_800;
const MARKET: Addr = [0x4d; 20];

/// A test key derived from a fixed string, so no key material is written in the source.
fn key(tag: &str, n: u8) -> Wallet {
    let k = keccak(&[tag.as_bytes(), &[n]]);
    Wallet::from_hex(&hex::encode(k)).expect("test key")
}

fn device(n: u8) -> Wallet {
    key("citrate-fl-join test device", n)
}

fn member(n: u8) -> Wallet {
    key("citrate-fl-join test member wallet", n)
}

/// The member wallet's `personal_sign` over the binding digest, `v` 27/28 as wallets return it.
fn bind(member: &Wallet, chain_id: u64, market: Addr, worker: Addr) -> WalletBinding {
    let wallet = member.address().0;
    let d = binding_digest(chain_id, &market, &worker, &wallet);
    let mut sig = member
        .sign_digest_recoverable(&eip191_hash(&d))
        .expect("sign");
    sig[64] += 27;
    WalletBinding {
        wallet,
        market,
        signature: hex0x(&sig),
    }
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
        clip_l2: 1 << 40,
    }
}

/// Device `n` of member 1 (one member can enroll several computers).
fn join(n: u8, cfg: &RoundConfig) -> JoinRequest {
    let b = bind(&member(1), cfg.chain_id, MARKET, device(n).address().0);
    JoinRequest::sign(
        &device(n),
        cfg.chain_id,
        cfg.ledger,
        cfg.cluster_id,
        &format!("device-{n}"),
        NOW,
        b,
    )
    .expect("sign")
}

/// Re-sign `r` with its device key after a field was changed on purpose.
fn resign(n: u8, mut r: JoinRequest) -> JoinRequest {
    r.signature = hex0x(
        &device(n)
            .sign_digest_recoverable(&eip191_hash(&r.digest()))
            .expect("sign"),
    );
    r
}

#[test]
fn a_signed_join_request_verifies_and_names_the_device_key() {
    let cfg = draft();
    let r = join(1, &cfg);
    assert_eq!(r.device, device(1).address().0);
    assert_eq!(r.binding.wallet, member(1).address().0);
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
    v["extra"] = serde_json::json!("0x00");
    assert!(serde_json::from_value::<JoinRequest>(v.clone()).is_err());
    v.as_object_mut().expect("obj").remove("extra");
    v["binding"]["extra"] = serde_json::json!(1);
    assert!(serde_json::from_value::<JoinRequest>(v).is_err());
}

#[test]
fn every_device_signed_field_changes_the_digest() {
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
    let mut c = r.clone();
    c.binding.wallet[0] ^= 1;
    cases.push(c);
    let mut c = r.clone();
    c.binding.market[0] ^= 1;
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
        .sign_digest_recoverable(&eip191_hash(&d1.digest()))
        .expect("sign");
    let mut forged = d1.clone();
    forged.signature = hex0x(&sig);
    assert_eq!(forged.verify(NOW), Err(JoinError::Signature));
}

#[test]
fn the_wallet_binding_must_be_the_named_wallets_signature_for_this_device() {
    let cfg = draft();
    // Another wallet's signature under member 1's name.
    let mut r = join(1, &cfg);
    let other = bind(&member(2), cfg.chain_id, MARKET, device(1).address().0);
    r.binding.signature = other.signature;
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::Binding));
    // Member 1's binding for device 2 reused on device 1.
    let mut r = join(1, &cfg);
    r.binding = bind(&member(1), cfg.chain_id, MARKET, device(2).address().0);
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::Binding));
    // A binding for another chain or market.
    let mut r = join(1, &cfg);
    r.binding = bind(&member(1), cfg.chain_id + 1, MARKET, device(1).address().0);
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::Binding));
    let mut r = join(1, &cfg);
    let mut b = bind(&member(1), cfg.chain_id, [0x4e; 20], device(1).address().0);
    b.market = MARKET;
    r.binding = b;
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::Binding));
    // A wallet signature over the raw digest, not personal_sign.
    let mut r = join(1, &cfg);
    let raw = member(1)
        .sign_digest_recoverable(&r.binding_digest())
        .expect("sign");
    r.binding.signature = hex0x(&raw);
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::Binding));
}

#[test]
fn the_binding_accepts_v_0_1_27_28_and_refuses_high_s() {
    let cfg = draft();
    let r = join(1, &cfg);
    let mut sig = parse_hex::<65>(&r.binding.signature).expect("hex");
    let wallet = r.binding.wallet;
    let d = r.binding_digest();
    assert_eq!(recover_personal(&d, &hex0x(&sig)), Ok(wallet));
    sig[64] -= 27;
    assert_eq!(recover_personal(&d, &hex0x(&sig)), Ok(wallet));
    let mut bad_v = sig;
    bad_v[64] = 29;
    assert_eq!(recover_personal(&d, &hex0x(&bad_v)), Err(JoinError::Binding));
    // The same signature with s replaced by n - s (and v flipped) is refused.
    let s = Signature::from_slice(&sig[..64]).expect("sig");
    let (r_part, s_part) = s.split_scalars();
    let high = Signature::from_scalars(r_part, -*s_part).expect("high s");
    let mut hs = [0u8; 65];
    hs[..64].copy_from_slice(&high.to_bytes());
    hs[64] = sig[64] ^ 1;
    assert_eq!(recover_personal(&d, &hex0x(&hs)), Err(JoinError::Binding));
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
    r.binding.signature = "0x".into();
    assert_eq!(resign(1, r).verify(NOW), Err(JoinError::SignatureShape));

    for which in 0..3 {
        let mut r = join(1, &cfg);
        match which {
            0 => r.device = [0u8; 20],
            1 => r.binding.wallet = [0u8; 20],
            _ => r.binding.market = [0u8; 20],
        }
        assert_eq!(r.verify(NOW), Err(JoinError::ZeroAddress));
    }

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
    assert!(!valid_label("cam\u{202E}gpj.exe"), "bidi override");
    assert!(!valid_label("a\u{200B}b"), "zero width space");
    assert!(!valid_label("\u{FEFF}studio"), "BOM");
    assert!(valid_label("Küche-Mac 2"), "ordinary non-ASCII text is fine");
    let cfg = draft();
    let b = bind(&member(1), cfg.chain_id, MARKET, device(1).address().0);
    assert_eq!(
        JoinRequest::sign(&device(1), cfg.chain_id, cfg.ledger, cfg.cluster_id, "a\nb", NOW, b),
        Err(JoinError::Label)
    );
}

#[test]
fn the_roster_is_the_sorted_device_keys_and_makes_a_valid_config() {
    let mut cfg = draft();
    let reqs: Vec<JoinRequest> = [3u8, 1, 2].iter().map(|n| join(*n, &cfg)).collect();
    let roster = build_roster(&cfg, &MARKET, &reqs, NOW).expect("roster");
    let mut want: Vec<Addr> = [1u8, 2, 3].iter().map(|n| device(*n).address().0).collect();
    want.sort_unstable();
    assert_eq!(roster, want);
    // Device keys, never the member wallet.
    assert!(!roster.contains(&member(1).address().0));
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
    let b = bind(&member(1), cfg.chain_id, MARKET, device(2).address().0);
    let again = JoinRequest::sign(
        &device(2),
        cfg.chain_id,
        cfg.ledger,
        cfg.cluster_id,
        "device-2-again",
        NOW - 10,
        b,
    )
    .expect("sign");
    reqs.push(again);
    assert_eq!(
        build_roster(&cfg, &MARKET, &reqs, NOW),
        Err(JoinError::Duplicate(hex0x(&device(2).address().0)))
    );
}

#[test]
fn a_join_file_for_another_cluster_ledger_chain_or_market_is_refused() {
    let cfg = draft();
    for tweak in 0..3 {
        let mut other = cfg.clone();
        match tweak {
            0 => other.chain_id += 1,
            1 => other.ledger[0] ^= 1,
            _ => other.cluster_id[0] ^= 1,
        }
        let reqs = vec![join(1, &cfg), join(2, &cfg), join(3, &other)];
        assert_eq!(build_roster(&cfg, &MARKET, &reqs, NOW), Err(JoinError::Scope));
    }
    let reqs: Vec<JoinRequest> = [1u8, 2, 3].iter().map(|n| join(*n, &cfg)).collect();
    assert_eq!(
        build_roster(&cfg, &[0x4e; 20], &reqs, NOW),
        Err(JoinError::Scope)
    );
}

#[test]
fn fewer_than_three_devices_is_never_a_roster() {
    let mut cfg = draft();
    let two = vec![join(1, &cfg), join(2, &cfg)];
    assert_eq!(
        build_roster(&cfg, &MARKET, &two, NOW),
        Err(JoinError::TooFew { got: 2, need: 3 })
    );
    // A config asking for fewer than the floor still needs three.
    cfg.min_participants = 1;
    assert_eq!(
        build_roster(&cfg, &MARKET, &two, NOW),
        Err(JoinError::TooFew { got: 2, need: 3 })
    );
    // And one asking for more needs that many.
    cfg.min_participants = 4;
    let three: Vec<JoinRequest> = [1u8, 2, 3].iter().map(|n| join(*n, &cfg)).collect();
    assert_eq!(
        build_roster(&cfg, &MARKET, &three, NOW),
        Err(JoinError::TooFew { got: 3, need: 4 })
    );
}

#[test]
fn one_bad_file_refuses_the_whole_roster() {
    let cfg = draft();
    let mut bad = join(3, &cfg);
    bad.label = "changed".into();
    let reqs = vec![join(1, &cfg), join(2, &cfg), bad];
    assert_eq!(build_roster(&cfg, &MARKET, &reqs, NOW), Err(JoinError::Signature));
}

#[test]
fn an_empty_roster_draft_is_not_a_valid_config() {
    // The operator's draft has no roster until the join files arrive, and is never usable as is.
    assert!(matches!(
        draft().validate(),
        Err(ConfigError::RosterTooSmall { .. })
    ));
}

/// The binding digest is `abi.encode` of five 32-byte words, as a Solidity contract computes it.
#[test]
fn the_binding_digest_is_abi_encoded_words() {
    let (market, worker, wallet) = ([0xaa; 20], [0xbb; 20], [0xcc; 20]);
    let mut enc = Vec::new();
    enc.extend_from_slice(&keccak(&[b"citrate-fl-worker-binding/1"]));
    let mut w = [0u8; 32];
    w[24..].copy_from_slice(&40204u64.to_be_bytes());
    enc.extend_from_slice(&w);
    for a in [market, worker, wallet] {
        let mut w = [0u8; 32];
        w[12..].copy_from_slice(&a);
        enc.extend_from_slice(&w);
    }
    assert_eq!(enc.len(), 160);
    assert_eq!(binding_digest(40204, &market, &worker, &wallet), keccak(&[&enc]));
}

/// The shared test vector (also checked by citrate-core's device worker key): fixed keys, a fixed
/// request, its digests and its deterministic (RFC 6979) signatures.
#[test]
fn the_join_v1_test_vector_holds() {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/join-v1/vector.json")).expect("vector");
    let dk = keccak(&[v["device_key_preimage"].as_str().expect("preimage").as_bytes()]);
    let wk = keccak(&[v["wallet_key_preimage"].as_str().expect("preimage").as_bytes()]);
    let dev = Wallet::from_hex(&hex::encode(dk)).expect("key");
    let wal = Wallet::from_hex(&hex::encode(wk)).expect("key");
    let r: JoinRequest = serde_json::from_value(v["request"].clone()).expect("request");
    assert_eq!(r.device, dev.address().0);
    assert_eq!(r.binding.wallet, wal.address().0);
    assert_eq!(hex0x(&r.digest()), v["join_digest"].as_str().expect("digest"));
    assert_eq!(
        hex0x(&r.binding_digest()),
        v["binding_digest"].as_str().expect("digest")
    );
    let b = bind(&wal, r.chain_id, r.binding.market, r.device);
    assert_eq!(b, r.binding, "binding signing is deterministic");
    let again = JoinRequest::sign(
        &dev,
        r.chain_id,
        r.ledger,
        r.cluster_id,
        &r.label,
        r.issued_at,
        b,
    )
    .expect("sign");
    assert_eq!(again, r, "signing is deterministic and matches the vector");
    r.verify(r.issued_at).expect("verifies");
}

/// Regenerates the vector: `cargo test -p citrate-training-worker write_join_v1_vector -- --ignored`.
/// Only for a deliberate format change, which also changes `JOIN_DOMAIN`.
#[test]
#[ignore]
fn write_join_v1_vector() {
    let dp = "citrate-fl-join/1 test vector device key";
    let wp = "citrate-fl-join/1 test vector wallet key";
    let dev = Wallet::from_hex(&hex::encode(keccak(&[dp.as_bytes()]))).expect("key");
    let wal = Wallet::from_hex(&hex::encode(keccak(&[wp.as_bytes()]))).expect("key");
    let b = bind(&wal, 40204, MARKET, dev.address().0);
    let r = JoinRequest::sign(&dev, 40204, [0x25; 20], [0x39; 32], "qa-device-1", NOW, b)
        .expect("sign");
    let v = serde_json::json!({
        "note": "L8-WP05 join file v1 test vector; each key is keccak256 of its preimage. Test only.",
        "device_key_preimage": dp,
        "wallet_key_preimage": wp,
        "request": r,
        "join_digest": hex0x(&r.digest()),
        "binding_digest": hex0x(&r.binding_digest()),
    });
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/fl/fixtures/join-v1/vector.json");
    std::fs::write(path, serde_json::to_string_pretty(&v).expect("json") + "\n").expect("write");
}

#[test]
fn the_device_signature_is_eip191_and_raw_digest_signatures_are_refused() {
    let cfg = draft();
    let mut r = join(1, &cfg);
    let raw = device(1).sign_digest_recoverable(&r.digest()).expect("sign");
    r.signature = hex0x(&raw);
    assert_eq!(r.verify(NOW), Err(JoinError::Signature));
}

#[test]
fn a_high_s_device_signature_is_refused() {
    let cfg = draft();
    let mut r = join(1, &cfg);
    let sig = parse_hex::<65>(&r.signature).expect("hex");
    let s = Signature::from_slice(&sig[..64]).expect("sig");
    let (r_part, s_part) = s.split_scalars();
    let high = Signature::from_scalars(r_part, -*s_part).expect("high s");
    let mut hs = [0u8; 65];
    hs[..64].copy_from_slice(&high.to_bytes());
    hs[64] = sig[64] ^ 1;
    r.signature = hex0x(&hs);
    assert_eq!(r.verify(NOW), Err(JoinError::Signature));
}

#[test]
fn a_join_file_older_than_the_age_bound_is_refused_by_the_roster() {
    let cfg = draft();
    let reqs: Vec<JoinRequest> = [1u8, 2, 3].iter().map(|n| join(*n, &cfg)).collect();
    build_roster(&cfg, &MARKET, &reqs, NOW + MAX_AGE_SECS).expect("at the bound");
    assert_eq!(
        build_roster(&cfg, &MARKET, &reqs, NOW + MAX_AGE_SECS + 1),
        Err(JoinError::Stale {
            secs: MAX_AGE_SECS + 1
        })
    );
}
