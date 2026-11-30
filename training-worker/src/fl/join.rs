//! Device join requests and the round roster built from them (L8-WP05).
//!
//! A round's [`RoundConfig::roster`](super::round::RoundConfig) is a fixed list of device worker
//! keys. A device asks to be on it with one signed join file:
//!
//! ```json
//! {"v":1,"chain_id":40204,"ledger":"0x…","cluster_id":"0x…","device":"0x…",
//!  "label":"studio-mac","issued_at":1764470000,"signature":"0x…"}
//! ```
//!
//! `signature` is the device key's recoverable secp256k1 signature (65 bytes, `r || s || v` with
//! `v` 0 or 1, the same form as every other worker signature) over [`join_digest`]. It proves the
//! device holds the key whose address goes on the roster, and it binds the chain, the ledger and
//! the cluster, so a join file for one cluster is refused by every other.
//!
//! The operator builds the roster with [`build_roster`] (`citrate-fl-round roster`): every file
//! must verify, name the round's chain, ledger and cluster, and come from a different device. The
//! roster comes out strictly ascending, so the round config's own rules hold for it. Who is
//! admitted is the operator's choice; this module only makes sure every admitted address is a
//! real device key that asked to join this cluster.
//!
//! Data source: the join files the devices produced (`citrate-fl-join`, or citrate-core's device
//! worker key). Nothing here reads a network or a chain.

use serde::{Deserialize, Serialize};

use super::belnap::MAX_N;
use super::round::{RoundConfig, MIN_PARTICIPANTS_FLOOR};
use super::{hexser, keccak, parse_hex, Addr, B32};
use crate::wallet::Wallet;

/// Domain tag of the join digest.
pub const JOIN_DOMAIN: &[u8] = b"citrate-fl-join/1";
/// The only join file version.
pub const JOIN_VERSION: u32 = 1;
/// Longest device label, in bytes.
pub const MAX_LABEL_BYTES: usize = 64;
/// Largest join file the operator tool reads.
pub const MAX_JOIN_FILE_BYTES: u64 = 4096;
/// How far in the future a join file's `issued_at` may be (clock skew), in seconds.
pub const MAX_FUTURE_SKEW_SECS: u64 = 300;

/// One device's signed request to be on a cluster's roster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinRequest {
    pub v: u32,
    pub chain_id: u64,
    #[serde(with = "hexser")]
    pub ledger: Addr,
    #[serde(with = "hexser")]
    pub cluster_id: B32,
    /// The device worker key's address: what goes on the roster.
    #[serde(with = "hexser")]
    pub device: Addr,
    /// A name the member gave the device, shown to the operator.
    pub label: String,
    /// Unix seconds when the device signed.
    pub issued_at: u64,
    /// `0x` hex of the 65-byte recoverable signature over [`join_digest`].
    pub signature: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JoinError {
    #[error("join file version {0} is not 1")]
    Version(u32),
    #[error("the device label must be 1 to {MAX_LABEL_BYTES} bytes of printable text")]
    Label,
    #[error("the device address is zero")]
    ZeroDevice,
    #[error("the signature is not 65 bytes of hex")]
    SignatureShape,
    #[error("the signature does not recover to the device it names")]
    Signature,
    #[error("signed {secs} s in the future")]
    Future { secs: u64 },
    #[error("the join file is for another chain, ledger or cluster")]
    Scope,
    #[error("device {0} asked to join more than once")]
    Duplicate(String),
    #[error("{got} devices; the round needs at least {need}")]
    TooFew { got: usize, need: usize },
    #[error("{0} devices; a round aggregates at most {MAX_N}")]
    TooMany(usize),
    #[error("signing: {0}")]
    Sign(String),
}

/// Printable text, no control characters, within the length bound.
pub fn valid_label(label: &str) -> bool {
    !label.trim().is_empty()
        && label.len() <= MAX_LABEL_BYTES
        && !label.chars().any(char::is_control)
}

/// The digest a device signs: `keccak256(JOIN_DOMAIN || v || chain_id || ledger || cluster_id ||
/// device || keccak256(label) || issued_at)`, integers big-endian (`v` 4 bytes, the others 8).
pub fn join_digest(
    v: u32,
    chain_id: u64,
    ledger: &Addr,
    cluster_id: &B32,
    device: &Addr,
    label: &str,
    issued_at: u64,
) -> B32 {
    keccak(&[
        JOIN_DOMAIN,
        &v.to_be_bytes(),
        &chain_id.to_be_bytes(),
        ledger,
        cluster_id,
        device,
        &keccak(&[label.as_bytes()]),
        &issued_at.to_be_bytes(),
    ])
}

impl JoinRequest {
    /// A join request for `cluster_id`, signed by the device key `wallet`.
    pub fn sign(
        wallet: &Wallet,
        chain_id: u64,
        ledger: Addr,
        cluster_id: B32,
        label: &str,
        issued_at: u64,
    ) -> Result<Self, JoinError> {
        if !valid_label(label) {
            return Err(JoinError::Label);
        }
        let device: Addr = wallet.address().0;
        let digest = join_digest(
            JOIN_VERSION,
            chain_id,
            &ledger,
            &cluster_id,
            &device,
            label,
            issued_at,
        );
        let sig = wallet
            .sign_digest_recoverable(&digest)
            .map_err(|e| JoinError::Sign(e.to_string()))?;
        Ok(Self {
            v: JOIN_VERSION,
            chain_id,
            ledger,
            cluster_id,
            device,
            label: label.to_string(),
            issued_at,
            signature: super::hex0x(&sig),
        })
    }

    pub fn digest(&self) -> B32 {
        join_digest(
            self.v,
            self.chain_id,
            &self.ledger,
            &self.cluster_id,
            &self.device,
            &self.label,
            self.issued_at,
        )
    }

    /// The checks that need nothing but the file and the clock (`now`, unix seconds).
    pub fn verify(&self, now: u64) -> Result<(), JoinError> {
        if self.v != JOIN_VERSION {
            return Err(JoinError::Version(self.v));
        }
        if !valid_label(&self.label) {
            return Err(JoinError::Label);
        }
        if self.device == [0u8; 20] {
            return Err(JoinError::ZeroDevice);
        }
        if self.issued_at > now.saturating_add(MAX_FUTURE_SKEW_SECS) {
            return Err(JoinError::Future {
                secs: self.issued_at - now,
            });
        }
        let sig = parse_hex::<65>(&self.signature).map_err(|_| JoinError::SignatureShape)?;
        let who =
            Wallet::recover_address(&self.digest(), &sig).map_err(|_| JoinError::Signature)?;
        if who.0 != self.device {
            return Err(JoinError::Signature);
        }
        Ok(())
    }
}

/// The roster for `config`'s chain, ledger and cluster from the devices' join requests: every
/// request verified, in scope and from a distinct device; strictly ascending; at least
/// `max(config.min_participants, 3)` and at most [`MAX_N`] devices.
pub fn build_roster(
    config: &RoundConfig,
    requests: &[JoinRequest],
    now: u64,
) -> Result<Vec<Addr>, JoinError> {
    let mut roster: Vec<Addr> = Vec::with_capacity(requests.len());
    for r in requests {
        r.verify(now)?;
        if r.chain_id != config.chain_id
            || r.ledger != config.ledger
            || r.cluster_id != config.cluster_id
        {
            return Err(JoinError::Scope);
        }
        roster.push(r.device);
    }
    roster.sort_unstable();
    if let Some(w) = roster.windows(2).find(|w| w[0] == w[1]) {
        return Err(JoinError::Duplicate(super::hex0x(&w[0])));
    }
    let need = usize::from(config.min_participants.max(MIN_PARTICIPANTS_FLOOR));
    if roster.len() < need {
        return Err(JoinError::TooFew {
            got: roster.len(),
            need,
        });
    }
    if roster.len() > MAX_N {
        return Err(JoinError::TooMany(roster.len()));
    }
    Ok(roster)
}

#[cfg(test)]
mod tests {
    include!("join_tests.rs");
}
