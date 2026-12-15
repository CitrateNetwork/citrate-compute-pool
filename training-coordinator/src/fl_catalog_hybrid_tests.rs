// Hybrid catalogue signatures (lead decision 2026-12-09: a classical signature only as half of a
// hybrid with ML-DSA). Included from fl_catalog.rs. Test keys only (fixed patterns, the ACVP KAT,
// or fresh keys in a temp dir).
use super::*;
use std::os::unix::fs::PermissionsExt;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cp-cathyb-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("dir");
    d
}

fn wallet() -> (Wallet, H160) {
    let w = Wallet::from_hex(&format!("{:064x}", 0x7101)).expect("wallet");
    let a = w.address();
    (w, a)
}

fn body() -> Value {
    serde_json::json!({"v": 1, "chainId": 40204, "issuedAt": 1_900_000_000u64, "rounds": []})
}

/// The same NIST ACVP ML-DSA-65 keyGen tcId 26 known answer the chain's 0x0123 and wallet-core pin.
#[test]
fn catalogue_key_from_seed_matches_acvp_tc26() {
    let xi = hex::decode("a991fd42b071d49c48ae3e75c647459e0daad1e1ba356a04801912d3294bcff8").unwrap();
    let k = CatalogueMldsaKey::from_seed(&<[u8; 32]>::try_from(xi).unwrap()).expect("key");
    assert_eq!(hex::encode(&k.public_key()[..16]), "36db0b5dce98bd190cb139e80b71b49c");
    assert_eq!(hex::encode(k.public_key_keccak()), "65e76553456f2ea9a44b190ecfa22c2bc317ca2c1112a4b33b9100b990e29176");
}

/// REVIEWER-C2 (compute-pool#83, non-blocking): the seed is borrowed, never passed by value, so
/// no unzeroed copy is left in a caller's frame; the caller keeps (and zeroizes) its own.
#[test]
fn from_seed_borrows_the_callers_zeroizing_seed() {
    let seed = zeroize::Zeroizing::new([3u8; 32]);
    let a = CatalogueMldsaKey::from_seed(&seed).expect("key");
    let b = CatalogueMldsaKey::from_seed(&[3u8; 32]).expect("key");
    assert_eq!(a.public_key(), b.public_key());
    assert_eq!(*seed, [3u8; 32], "the caller's seed is untouched");
    assert!(CatalogueMldsaKey::from_seed(&[0u8; 32]).is_err(), "all-zero still refused");
}

/// The seed file line is encoded into a zeroizing buffer (no plain `String` temporary).
#[test]
fn seed_file_line_is_64_lowercase_hex_and_one_newline() {
    let mut seed = [0u8; 32];
    for (i, b) in seed.iter_mut().enumerate() {
        *b = 0xa0 + i as u8;
    }
    let line: Box<zeroize::Zeroizing<[u8; 65]>> = seed_file_line(&seed);
    let mut want = hex::encode(seed).into_bytes();
    want.push(b'\n');
    assert_eq!(&line[..], &want[..]);
}

#[test]
fn keygen_writes_an_owner_only_file_once_and_load_checks_the_declared_key() {
    let d = tmp("keygen");
    let p = d.join("catalogue-mldsa65.seed");
    let pk = catalogue_keygen(&p).expect("keygen");
    assert_eq!(pk.len(), 1952);
    assert_eq!(std::fs::metadata(&p).unwrap().len(), 65, "64 hex characters and one newline");
    let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o400, "0400, read-only for its owner");
    assert!(catalogue_keygen(&p).is_err(), "never overwrites an existing key");
    let declared = hex0x(&keccak(&[&pk]));
    let k = CatalogueMldsaKey::load(&p, &declared).expect("load");
    assert_eq!(k.public_key(), &pk[..]);
    assert!(CatalogueMldsaKey::load(&p, &hex0x(&[7u8; 32])).is_err(), "another declared key is refused");
    // Group/world-readable and symlinked files are refused.
    let q = d.join("open.seed");
    std::fs::write(&q, hex::encode([5u8; 32])).unwrap();
    std::fs::set_permissions(&q, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(CatalogueMldsaKey::load(&q, &declared).is_err());
    let l = d.join("link.seed");
    std::os::unix::fs::symlink(&p, &l).unwrap();
    assert!(CatalogueMldsaKey::load(&l, &declared).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_signer_without_the_ml_dsa_half_refuses_to_sign() {
    let (w, a) = wallet();
    let s = OperatorSigner::new(w, a).expect("signer");
    assert!(s.sign(body()).is_err(), "classical-only signing is refused");
}

#[test]
fn both_halves_sign_the_same_body_and_each_verifies() {
    let (w, a) = wallet();
    let k = CatalogueMldsaKey::from_seed(&[3u8; 32]).unwrap();
    let pk = k.public_key().to_vec();
    let s = OperatorSigner::new(w, a).expect("signer").with_catalogue_key(k);
    let env = s.sign(body()).expect("sign");
    assert!(env.get("sig").is_some() && env.get(SIG_MLDSA_FIELD).is_some());
    assert_eq!(recover_envelope(&env), Ok(a));
    assert_eq!(verify_envelope_hybrid(&env, a, &pk), Ok(()));
    // The ML-DSA half alone is checked under the catalogue context and the body without either sig.
    let mut tampered = env.clone();
    tampered["issuedAt"] = serde_json::json!(1_900_000_001u64);
    assert!(verify_envelope_hybrid(&tampered, a, &pk).is_err());
    let other = CatalogueMldsaKey::from_seed(&[4u8; 32]).unwrap();
    assert!(verify_envelope_hybrid(&env, a, other.public_key()).is_err(), "another ML-DSA key");
    assert!(verify_envelope_hybrid(&env, H160::repeat_byte(9), &pk).is_err(), "another classical key");
    let mut no_pq = env.clone();
    no_pq.as_object_mut().unwrap().remove(SIG_MLDSA_FIELD);
    assert!(verify_envelope_hybrid(&no_pq, a, &pk).is_err(), "the ML-DSA half is required");
    let mut no_sig = env;
    no_sig.as_object_mut().unwrap().remove("sig");
    assert!(verify_envelope_hybrid(&no_sig, a, &pk).is_err(), "the classical half is required");
}

#[test]
fn the_ml_dsa_half_is_bound_to_the_catalogue_context() {
    let k = CatalogueMldsaKey::from_seed(&[3u8; 32]).unwrap();
    let d = [0x42u8; 32];
    let sig = k.sign_digest(&d).expect("sign");
    assert_eq!(sig.len(), 3309);
    assert!(mldsa65_verify_ctx(k.public_key(), CATALOGUE_MLDSA_CTX, &d, &sig));
    assert!(!mldsa65_verify_ctx(k.public_key(), b"citrate-pq-account/v1/userop", &d, &sig));
    assert!(!mldsa65_verify_ctx(k.public_key(), b"", &d, &sig));
}

/// Writes the cross-repo golden citrate-core's catalogue verifier pins (run on demand:
/// `CP_GOLDEN_OUT=/path cargo test -p citrate-training-coordinator write_core_golden -- --ignored`).
/// Test keys only: operator 0x...7101 pattern key, catalogue seed [0x61; 32].
#[test]
#[ignore]
fn write_core_golden() {
    let Ok(out) = std::env::var("CP_GOLDEN_OUT") else { return };
    let (w, a) = wallet();
    let k = CatalogueMldsaKey::from_seed(&[0x61u8; 32]).unwrap();
    let pk = k.public_key().to_vec();
    let s = OperatorSigner::new(w, a).unwrap().with_catalogue_key(k);
    let env = s
        .sign(serde_json::json!({"v": 1, "chainId": 40204, "issuedAt": 1_900_000_000u64, "rounds": []}))
        .unwrap();
    assert_eq!(verify_envelope_hybrid(&env, a, &pk), Ok(()));
    let golden = serde_json::json!({
        "note": "written once by citrate-compute-pool fl_catalog_hybrid_tests::write_core_golden; test keys only",
        "operatorAddress": format!("{a:?}"),
        "operatorMldsaPub": hex0x(&pk),
        "envelope": env,
    });
    std::fs::write(out, serde_json::to_string_pretty(&golden).unwrap()).unwrap();
}
