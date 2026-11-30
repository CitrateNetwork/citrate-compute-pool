//! The device worker key handed to the worker on an inherited pipe (L8-WP05).
//!
//! citrate-core keeps each computer's worker key sealed in its own store and starts the worker
//! itself. Instead of a keystore file plus a passphrase in the environment, core can hand the key
//! over on a pipe: it creates a pipe, passes the read end to the worker as file descriptor N,
//! writes the 64 hex characters of the key and closes its end. The worker is started with
//! `CITRATE_TRAINING_KEY_FD=N` and nothing else about the key.
//!
//! The worker reads the key once, before any thread exists, then closes the descriptor and
//! removes the variable. The key is never in a file, an argument or the environment, and lives
//! only in `Zeroizing` buffers until it is a [`Wallet`].
//!
//! Refused:
//! - a descriptor that is not a pipe (a regular file would mean the key sat on disk);
//! - a descriptor below 3 (stdin, stdout and stderr are never a key);
//! - more than one key source at once (the pipe together with a keystore path or a raw key):
//!   which key the device signs with must never be ambiguous;
//! - anything but exactly one 32-byte key in hex, with optional `0x` and a trailing newline.
//!
//! Unix only. On other platforms the variable is refused with a reason.

use std::io::Read;

use zeroize::Zeroizing;

use crate::wallet::Wallet;

/// The variable naming the inherited descriptor.
pub const ENV_KEY_FD: &str = "CITRATE_TRAINING_KEY_FD";
/// The other key sources, which must not be set beside the pipe.
const OTHER_KEY_ENV: [&str; 3] = [
    "CITRATE_TRAINING_KEYSTORE_PATH",
    "CITRATE_TRAINING_KEYSTORE_PASSPHRASE",
    "CITRATE_TRAINING_PRIVATE_KEY_HEX",
];
/// Most bytes read from the pipe: `0x`, 64 hex characters and a line ending, with room to spare.
const MAX_READ: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HandoffError {
    #[error("{ENV_KEY_FD} must be a file descriptor number of 3 or more")]
    BadFd,
    #[error("{ENV_KEY_FD} is set together with another key source ({0}); unset it")]
    Ambiguous(String),
    #[error("the key descriptor is not a pipe")]
    NotAPipe,
    #[error("the key descriptor could not be read: {0}")]
    Io(String),
    #[error("the key on the descriptor is not one 32-byte key in hex")]
    BadKey,
    #[error("a key descriptor is supported on Unix only")]
    Unsupported,
}

/// Parse the descriptor number. Pure.
pub fn parse_fd(value: &str) -> Result<i32, HandoffError> {
    match value.trim().parse::<i32>() {
        Ok(n) if n >= 3 => Ok(n),
        _ => Err(HandoffError::BadFd),
    }
}

/// The key bytes read from the pipe as a wallet. Pure over the bytes.
fn wallet_from_bytes(raw: &[u8]) -> Result<Wallet, HandoffError> {
    let text = std::str::from_utf8(raw).map_err(|_| HandoffError::BadKey)?;
    let text = text.strip_suffix('\n').unwrap_or(text);
    let text = text.strip_suffix('\r').unwrap_or(text);
    let hex = text.strip_prefix("0x").unwrap_or(text);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HandoffError::BadKey);
    }
    Wallet::from_hex(hex).map_err(|_| HandoffError::BadKey)
}

/// Read the key from an owned pipe read end, then close it.
#[cfg(unix)]
pub fn wallet_from_pipe(fd: std::os::fd::OwnedFd) -> Result<Wallet, HandoffError> {
    use std::os::unix::fs::FileTypeExt;
    let mut file = std::fs::File::from(fd);
    let kind = file
        .metadata()
        .map_err(|e| HandoffError::Io(e.kind().to_string()))?
        .file_type();
    if !kind.is_fifo() {
        return Err(HandoffError::NotAPipe);
    }
    let mut buf = Zeroizing::new(vec![0u8; MAX_READ + 1]);
    let mut got = 0usize;
    loop {
        let n = file
            .read(&mut buf[got..])
            .map_err(|e| HandoffError::Io(e.kind().to_string()))?;
        if n == 0 {
            break;
        }
        got += n;
        if got > MAX_READ {
            return Err(HandoffError::BadKey);
        }
    }
    wallet_from_bytes(&buf[..got])
    // `file` drops here and closes the descriptor.
}

/// The other key sources that are set, by name. `is_set` reads one variable.
pub fn conflicting_sources(is_set: impl Fn(&str) -> bool) -> Vec<&'static str> {
    OTHER_KEY_ENV
        .iter()
        .copied()
        .filter(|k| is_set(k))
        .collect()
}

/// The worker key from the pipe named by [`ENV_KEY_FD`], or `None` when the variable is not set.
///
/// Removes the variable, so call it while the process is single-threaded (before any runtime),
/// as for `Wallet::from_env`.
pub fn from_env() -> Option<Result<Wallet, HandoffError>> {
    let value = std::env::var(ENV_KEY_FD).ok()?;
    std::env::remove_var(ENV_KEY_FD);
    let others = conflicting_sources(|k| std::env::var_os(k).is_some());
    if !others.is_empty() {
        // Never leave a raw key or a passphrase behind in the environment.
        for k in OTHER_KEY_ENV {
            std::env::remove_var(k);
        }
        // Nor a descriptor with an unread key in it.
        discard_fd(&value);
        return Some(Err(HandoffError::Ambiguous(others.join(", "))));
    }
    Some(open_fd(&value))
}

/// Close the descriptor `value` names, if it is one this process has open (3 or more), without
/// reading it: a refused start never keeps a descriptor with a key in it.
#[cfg(unix)]
fn discard_fd(value: &str) {
    use std::os::fd::FromRawFd;
    let Ok(n) = parse_fd(value) else {
        return;
    };
    // SAFETY: fcntl(F_GETFD) only queries the descriptor table.
    if unsafe { libc::fcntl(n, libc::F_GETFD) } == -1 {
        return;
    }
    // SAFETY: the descriptor is open (checked above) and was passed to this process for the key
    // handoff only; nothing else uses it. Taking it and dropping it closes it.
    drop(unsafe { std::os::fd::OwnedFd::from_raw_fd(n) });
}

#[cfg(not(unix))]
fn discard_fd(_value: &str) {}

#[cfg(unix)]
fn open_fd(value: &str) -> Result<Wallet, HandoffError> {
    use std::os::fd::FromRawFd;
    let n = parse_fd(value)?;
    // SAFETY: fcntl(F_GETFD) only queries the descriptor table; it fails with EBADF for a number
    // that is not open, which is refused before anything takes ownership of it.
    if unsafe { libc::fcntl(n, libc::F_GETFD) } == -1 {
        return Err(HandoffError::BadFd);
    }
    // SAFETY: the descriptor is open (checked above), the parent passed it to us for this purpose
    // and nothing else in the process uses it. We take ownership once, at startup, before any
    // thread exists, and the read end is closed when the wallet has been read.
    let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(n) };
    wallet_from_pipe(fd)
}

#[cfg(not(unix))]
fn open_fd(_value: &str) -> Result<Wallet, HandoffError> {
    Err(HandoffError::Unsupported)
}

#[cfg(test)]
mod tests {
    include!("key_pipe_tests.rs");
}
