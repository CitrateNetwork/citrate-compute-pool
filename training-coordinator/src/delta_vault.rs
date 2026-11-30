//! Where accepted deltas live: sealed at rest and deleted 30 days after their round closes
//! (SEC6-05, lead decision 2026-11-30, owner rule: at rest like chain storage).
//!
//! Every delta is stored as one CPS-1 value (citrate-pqc `sym`, profile P-SYM: a per-value
//! HKDF-SHA-256 key from a fresh salt under one 32-byte store key, AES-256-GCM) at
//! `<dir>/<round hex>-<worker hex>-<sha256 hex>.fld.cps1`. The AAD binds the same round id,
//! member worker address and object id (the artifact's sha256), so a sealed file opens only as
//! the delta it was stored as, and one member's upload never stands in for another's.
//! No plaintext delta is written to disk: the upload is held in memory, checked, sealed, then
//! written (0600, atomic rename).
//!
//! The store key is a 32-byte file the operator creates on the host (owner-only, `0600` or
//! `0400`), named by `CITRATE_COORDINATOR_FL_DELTA_KEY_FILE`. It is never read from the
//! environment, argv or a log.
//!
//! Retention: [`DeltaStore::sweep`] deletes a delta [`RETENTION_SECS`] after its round's
//! `closesAt`. A delta whose round the coordinator no longer lists goes [`RETENTION_SECS`] after
//! it was stored (an upload is always before its round's close). Sealing temp files a crash left
//! behind (sealed bytes only) are removed after an hour.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use citrate_pqc::sym::{open_value, seal_value, SymKey};
use citrate_training_worker::fl::{sha256, Addr, B32};
use zeroize::Zeroizing;

/// Domain of the AAD every sealed delta carries.
pub const AAD_DOMAIN: &[u8] = b"citrate-fl-delta-at-rest/1";
/// Sealed deltas are deleted this long after their round closes.
pub const RETENTION_SECS: u64 = 30 * 86_400;
/// The file extension of a sealed delta.
pub const SEALED_EXT: &str = "fld.cps1";

/// `AAD_DOMAIN ‖ round_id ‖ worker ‖ sha256`.
pub fn aad(round: &B32, worker: &Addr, sha: &B32) -> Vec<u8> {
    let mut a = Vec::with_capacity(AAD_DOMAIN.len() + 32 + 20 + 32);
    a.extend_from_slice(AAD_DOMAIN);
    a.extend_from_slice(round);
    a.extend_from_slice(worker);
    a.extend_from_slice(sha);
    a
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The store key. `Debug` is redacted by [`SymKey`]; wiped on drop.
#[derive(Debug)]
pub struct DeltaKey(SymKey);

impl DeltaKey {
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        SymKey::from_bytes(b)
            .map(Self)
            .map_err(|_| "the delta store key must be exactly 32 bytes".to_string())
    }

    /// Read the key file: exactly 32 bytes, and (on Unix) not readable by group or others.
    pub fn load(path: &Path) -> Result<Self, String> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("the delta store key file cannot be read: {}", e.kind()))?;
            if meta.permissions().mode() & 0o077 != 0 {
                return Err(
                    "the delta store key file must be owner-only (0600 or 0400)".to_string()
                );
            }
        }
        let bytes = Zeroizing::new(
            std::fs::read(path)
                .map_err(|e| format!("the delta store key file cannot be read: {}", e.kind()))?,
        );
        Self::from_bytes(&bytes)
    }
}

/// Where accepted deltas live, sealed, and the operator's per-artifact cap.
#[derive(Debug, Clone)]
pub struct DeltaStore {
    dir: PathBuf,
    pub(crate) max_bytes: u64,
    key: Arc<DeltaKey>,
}

impl DeltaStore {
    pub fn new(dir: impl Into<PathBuf>, max_bytes: u64, key: DeltaKey) -> std::io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            max_bytes,
            key: Arc::new(key),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// `<dir>/<round hex>-<worker hex>-<sha256 hex>.fld.cps1`.
    pub fn path_of(&self, round: &B32, worker: &Addr, sha: &B32) -> PathBuf {
        self.dir.join(format!(
            "{}-{}-{}.{SEALED_EXT}",
            hex::encode(round),
            hex::encode(worker),
            hex::encode(sha)
        ))
    }

    pub fn contains(&self, round: &B32, worker: &Addr, sha: &B32) -> bool {
        self.path_of(round, worker, sha).is_file()
    }

    /// Seal `bytes` (which must hash to `sha`) for `round` and `worker` and store it atomically,
    /// owner-only.
    pub fn put(&self, round: &B32, worker: &Addr, sha: &B32, bytes: &[u8]) -> Result<(), String> {
        if sha256(bytes) != *sha {
            return Err("the delta does not hash to its address".into());
        }
        let sealed = seal_value(&self.key.0, &aad(round, worker, sha), bytes)
            .map_err(|e| format!("the delta could not be sealed: {e}"))?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(
            ".{}.{}.{n}.sealing",
            hex::encode(sha),
            std::process::id()
        ));
        let write = || -> std::io::Result<()> {
            use std::io::Write;
            let mut o = std::fs::OpenOptions::new();
            o.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600);
            }
            let mut f = o.open(&tmp)?;
            f.write_all(&sealed)?;
            f.sync_all()?;
            std::fs::rename(&tmp, self.path_of(round, worker, sha))?;
            if let Ok(d) = std::fs::File::open(&self.dir) {
                let _ = d.sync_all();
            }
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("the sealed delta could not be stored: {}", e.kind())
        })
    }

    /// Open the delta stored as `sha` for `round` and `worker`. Any other round, worker, object,
    /// key or a changed byte fails; the opened bytes must hash to `sha`.
    pub fn get(&self, round: &B32, worker: &Addr, sha: &B32) -> Result<Zeroizing<Vec<u8>>, String> {
        let p = self.path_of(round, worker, sha);
        let sealed = std::fs::read(&p).map_err(|e| {
            format!(
                "sealed delta {} unavailable: {}",
                hex::encode(sha),
                e.kind()
            )
        })?;
        let pt = open_value(&self.key.0, &aad(round, worker, sha), &sealed).map_err(|_| {
            format!(
                "sealed delta {} does not open for this round and worker",
                hex::encode(sha)
            )
        })?;
        if sha256(&pt) != *sha {
            return Err(format!("sealed delta {} does not hash", hex::encode(sha)));
        }
        Ok(pt)
    }

    /// Delete every sealed delta past retention at `now`: [`RETENTION_SECS`] after its round's
    /// close (`closes_at`, from the operator's round file), or after it was stored when the round
    /// is not listed. A file whose store time cannot be read is kept (never deleted on a guess).
    /// Also removes sealing temp files older than an hour. Returns the deleted deltas' sha256.
    pub fn sweep(&self, closes_at: impl Fn(&B32) -> Option<u64>, now: u64) -> Vec<B32> {
        let mut gone = Vec::new();
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return gone;
        };
        for e in rd.flatten() {
            let Some(stored) = e
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
            else {
                continue;
            };
            let name = e.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.starts_with('.') && name.ends_with(".sealing") {
                if now >= stored.saturating_add(3600) {
                    let _ = std::fs::remove_file(e.path());
                }
                continue;
            }
            let Some((round, sha)) = parse_name(name) else {
                continue;
            };
            let close = closes_at(&round).unwrap_or(stored);
            if now >= close.saturating_add(RETENTION_SECS) && std::fs::remove_file(e.path()).is_ok()
            {
                gone.push(sha);
            }
        }
        gone.sort();
        gone
    }
}

/// `(round, sha)` from `<round hex>-<worker hex>-<sha hex>.fld.cps1`.
fn parse_name(name: &str) -> Option<(B32, B32)> {
    let stem = name.strip_suffix(&format!(".{SEALED_EXT}"))?;
    let mut parts = stem.split('-');
    let round = <B32>::try_from(hex::decode(parts.next()?).ok()?.as_slice()).ok()?;
    let _worker = <Addr>::try_from(hex::decode(parts.next()?).ok()?.as_slice()).ok()?;
    let sha = <B32>::try_from(hex::decode(parts.next()?).ok()?.as_slice()).ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((round, sha))
}

#[cfg(test)]
mod tests {
    include!("delta_vault_tests.rs");
}
