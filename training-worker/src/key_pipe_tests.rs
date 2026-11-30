use super::*;
use std::io::Write;

/// A test key derived from a fixed string, so no key material is written in the source.
fn test_key_hex() -> String {
    hex::encode(crate::fl::keccak(&[b"key handoff test device key"]))
}

#[cfg(unix)]
fn pipe_with(bytes: &[u8]) -> std::os::fd::OwnedFd {
    let (reader, mut writer) = std::io::pipe().expect("pipe");
    writer.write_all(bytes).expect("write");
    drop(writer);
    reader.into()
}

#[cfg(unix)]
#[test]
fn the_key_on_a_pipe_becomes_the_device_wallet() {
    let hex = test_key_hex();
    let want = Wallet::from_hex(&hex).expect("wallet").address();
    for body in [
        hex.clone(),
        format!("{hex}\n"),
        format!("0x{hex}\r\n"),
    ] {
        let w = wallet_from_pipe(pipe_with(body.as_bytes())).expect("wallet");
        assert_eq!(w.address(), want, "{body:?}");
    }
}

#[cfg(unix)]
#[test]
fn anything_but_one_hex_key_is_refused() {
    let hex = test_key_hex();
    for body in [
        String::new(),
        hex[..62].to_string(),
        format!("{hex}00"),
        format!("{hex}\n{hex}"),
        "z".repeat(64),
        format!(" {hex}"),
        "a".repeat(MAX_READ + 1),
        "0".repeat(64),
    ] {
        assert_eq!(
            wallet_from_pipe(pipe_with(body.as_bytes())).map(|_| ()),
            Err(HandoffError::BadKey),
            "{} bytes",
            body.len()
        );
    }
}

#[cfg(unix)]
#[test]
fn a_regular_file_is_not_a_key_pipe() {
    let path = std::env::temp_dir().join(format!("citrate-key-pipe-{}", std::process::id()));
    std::fs::write(&path, test_key_hex()).expect("write");
    let fd: std::os::fd::OwnedFd = std::fs::File::open(&path).expect("open").into();
    let got = wallet_from_pipe(fd).map(|_| ());
    let _ = std::fs::remove_file(&path);
    assert_eq!(got, Err(HandoffError::NotAPipe));
}

#[cfg(unix)]
#[test]
fn a_descriptor_that_is_not_open_is_refused_without_taking_it() {
    // Find a number that is not open in this process.
    let n = (500..1000)
        // SAFETY: fcntl(F_GETFD) only queries the descriptor table.
        .find(|n| unsafe { libc::fcntl(*n, libc::F_GETFD) } == -1)
        .expect("a free descriptor number");
    assert_eq!(open_fd(&n.to_string()).map(|_| ()), Err(HandoffError::BadFd));
}

#[test]
fn the_descriptor_number_is_3_or_more() {
    assert_eq!(parse_fd("3"), Ok(3));
    assert_eq!(parse_fd(" 17 "), Ok(17));
    for bad in ["0", "1", "2", "-1", "", "x", "3.0", "99999999999"] {
        assert_eq!(parse_fd(bad), Err(HandoffError::BadFd), "{bad:?}");
    }
}

#[test]
fn the_pipe_never_combines_with_another_key_source() {
    assert!(conflicting_sources(|_| false).is_empty());
    let set = ["CITRATE_TRAINING_PRIVATE_KEY_HEX"];
    assert_eq!(
        conflicting_sources(|k| set.contains(&k)),
        vec!["CITRATE_TRAINING_PRIVATE_KEY_HEX"]
    );
    assert_eq!(conflicting_sources(|_| true).len(), 3);
}

#[test]
fn errors_never_quote_the_key() {
    let hex = test_key_hex();
    let mut bad = hex.clone();
    bad.push('0');
    let e = wallet_from_bytes(bad.as_bytes()).map(|_| ()).unwrap_err();
    assert!(!e.to_string().contains(&hex[..16]));
}

#[cfg(unix)]
#[test]
fn a_refused_start_closes_the_key_descriptor_unread() {
    use std::os::fd::IntoRawFd;
    let n = pipe_with(test_key_hex().as_bytes()).into_raw_fd();
    // SAFETY: fcntl(F_GETFD) only queries the descriptor table.
    assert_ne!(unsafe { libc::fcntl(n, libc::F_GETFD) }, -1);
    discard_fd(&n.to_string());
    // SAFETY: as above.
    assert_eq!(unsafe { libc::fcntl(n, libc::F_GETFD) }, -1, "closed");
    // Numbers that are not ours to close are left alone.
    discard_fd("2");
    discard_fd("not a number");
}
