// SEC6-05 (part b): deltas sealed at rest with citrate-pqc CPS-1 and deleted 30 days after the
// round closes. Test keys are throwaway values built at run time (Rule 1: fixtures only).
use super::*;

fn tmp(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("fl-vault-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("dir");
    d
}

fn key(b: u8) -> DeltaKey {
    DeltaKey::from_bytes(&[b; 32]).expect("key")
}

const ROUND: B32 = [0xa1; 32];
const WORKER: Addr = [0xb2; 20];
const PLAIN: &[u8] = b"FLD1 a member's delta, plaintext marker 7f3c";

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn a_stored_delta_is_sealed_on_disk_and_opens_to_its_bytes() {
    let d = tmp("seal");
    let v = DeltaStore::new(&d, 1 << 20, key(7)).expect("store");
    let sha = sha256(PLAIN);
    v.put(&ROUND, &WORKER, &sha, PLAIN).expect("put");
    assert!(v.contains(&ROUND, &WORKER, &sha));
    // No plaintext byte survives anywhere in the store directory.
    for e in std::fs::read_dir(&d).expect("dir") {
        let raw = std::fs::read(e.expect("entry").path()).expect("read");
        assert!(!contains(&raw, b"plaintext marker 7f3c"), "plaintext on disk");
        assert_eq!(&raw[..4], b"CPS1");
    }
    assert_eq!(v.path_of(&ROUND, &WORKER, &sha).extension().and_then(|e| e.to_str()), Some("cps1"));
    let got = v.get(&ROUND, &WORKER, &sha).expect("get");
    assert_eq!(&got[..], PLAIN);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(v.path_of(&ROUND, &WORKER, &sha)).expect("meta").permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}

#[test]
fn the_seal_binds_round_worker_and_object() {
    let d = tmp("aad");
    let v = DeltaStore::new(&d, 1 << 20, key(7)).expect("store");
    let sha = sha256(PLAIN);
    v.put(&ROUND, &WORKER, &sha, PLAIN).expect("put");
    assert!(v.get(&[0xa2; 32], &WORKER, &sha).is_err(), "another round");
    assert!(v.get(&ROUND, &[0xb3; 20], &sha).is_err(), "another member");
    // The same ciphertext under another object id, round or member name does not open.
    let other = sha256(b"another object");
    std::fs::copy(v.path_of(&ROUND, &WORKER, &sha), v.path_of(&ROUND, &WORKER, &other))
        .expect("copy");
    assert!(v.get(&ROUND, &WORKER, &other).is_err(), "another object");
    let them = [0xb3; 20];
    std::fs::copy(v.path_of(&ROUND, &WORKER, &sha), v.path_of(&ROUND, &them, &sha))
        .expect("copy");
    assert!(v.get(&ROUND, &them, &sha).is_err(), "another member's name");
    // Another key does not open it, and a changed byte does not either.
    let w = DeltaStore::new(&d, 1 << 20, key(8)).expect("store");
    assert!(w.get(&ROUND, &WORKER, &sha).is_err(), "another key");
    let p = v.path_of(&ROUND, &WORKER, &sha);
    let mut raw = std::fs::read(&p).expect("read");
    let last = raw.len() - 1;
    raw[last] ^= 1;
    std::fs::write(&p, raw).expect("write");
    assert!(v.get(&ROUND, &WORKER, &sha).is_err(), "tampered");
}

#[test]
fn bytes_that_do_not_hash_to_their_address_are_refused() {
    let d = tmp("addr");
    let v = DeltaStore::new(&d, 1 << 20, key(7)).expect("store");
    assert!(v.put(&ROUND, &WORKER, &[0; 32], PLAIN).is_err());
    assert!(!v.contains(&ROUND, &WORKER, &[0; 32]));
}

/// Golden: the sealed format is CPS-1 with this AAD, so a vault written today opens under a
/// later build (the AAD layout is pinned byte for byte).
#[test]
fn the_aad_layout_is_pinned() {
    let a = aad(&ROUND, &WORKER, &[0xcc; 32]);
    let mut want = b"citrate-fl-delta-at-rest/1".to_vec();
    want.extend_from_slice(&[0xa1; 32]);
    want.extend_from_slice(&[0xb2; 20]);
    want.extend_from_slice(&[0xcc; 32]);
    assert_eq!(a, want);
    assert_eq!(RETENTION_SECS, 30 * 86_400);
}

#[test]
fn a_key_file_must_be_32_bytes_and_owner_only() {
    let d = tmp("keyfile");
    let p = d.join("delta.key");
    std::fs::write(&p, [9u8; 31]).expect("write");
    assert!(DeltaKey::load(&p).is_err(), "short");
    std::fs::write(&p, [9u8; 32]).expect("write");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        let e = DeltaKey::load(&p).expect_err("group/world readable is refused");
        assert!(e.contains("0600"), "{e}");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).expect("chmod");
    }
    DeltaKey::load(&p).expect("a 32-byte owner-only key loads");
    assert!(DeltaKey::load(&d.join("missing.key")).is_err());
}

#[test]
fn deltas_are_deleted_30_days_after_their_round_closes() {
    let d = tmp("sweep");
    let v = DeltaStore::new(&d, 1 << 20, key(7)).expect("store");
    let (a, b) = (b"delta of round A".as_slice(), b"delta of round B".as_slice());
    let (sa, sb) = (sha256(a), sha256(b));
    let (ra, rb) = ([0xa1; 32], [0xa2; 32]);
    v.put(&ra, &WORKER, &sa, a).expect("put");
    v.put(&rb, &WORKER, &sb, b).expect("put");
    let closes = |r: &B32| -> Option<u64> {
        if *r == ra {
            Some(1_000)
        } else {
            Some(2_000_000)
        }
    };
    // Before round A's close + 30 days nothing goes.
    assert!(v.sweep(closes, 1_000 + RETENTION_SECS - 1).is_empty());
    // At it, round A's delta goes and round B's stays.
    assert_eq!(v.sweep(closes, 1_000 + RETENTION_SECS), vec![sa]);
    assert!(!v.contains(&ra, &WORKER, &sa));
    assert!(v.contains(&rb, &WORKER, &sb));
    // A round the coordinator no longer lists has closed: its delta goes 30 days after it was
    // stored (the upload is before the close, so this is never later than the rule).
    let unknown = |_: &B32| -> Option<u64> { None };
    assert!(v.sweep(unknown, now_secs()).is_empty(), "stored just now");
    assert_eq!(v.sweep(unknown, now_secs() + RETENTION_SECS + 5), vec![sb]);
    assert!(!v.contains(&rb, &WORKER, &sb));
}

#[test]
fn a_stale_sealing_temp_file_is_cleaned_up_and_other_files_are_left() {
    let d = tmp("stale");
    let v = DeltaStore::new(&d, 1 << 20, key(7)).expect("store");
    std::fs::write(d.join(".abc.1.0.sealing"), b"CPS1 sealed bytes").expect("tmp");
    std::fs::write(d.join("README"), b"not a delta").expect("other");
    let none = |_: &B32| -> Option<u64> { None };
    assert!(v.sweep(none, now_secs()).is_empty());
    assert!(d.join(".abc.1.0.sealing").exists(), "an in-flight write is left alone");
    v.sweep(none, now_secs() + 3_601);
    assert!(!d.join(".abc.1.0.sealing").exists());
    assert!(d.join("README").exists());
}
