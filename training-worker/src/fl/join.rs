//! Device join requests and the round roster built from them (L8-WP05).
//!
//! A round's [`RoundConfig::roster`](super::round::RoundConfig) is a fixed list of device worker
//! keys. A device asks to be on it with one join file, signed twice:
//!
//! ```json
//! {"v":1,"chain_id":40204,"ledger":"0x…","cluster_id":"0x…","device":"0x…",
//!  "label":"studio-mac","issued_at":1764470000,
//!  "binding":{"wallet":"0x…","market":"0x…","signature":"0x…"},
//!  "signature":"0x…"}
//! ```
//!
//! - **`binding`** is the one-time link from the member wallet to this device worker key (owner
//!   decision 2026-11-30): the record `citrate-fl-worker-binding/1`. The member wallet signs, with
//!   `personal_sign` (EIP-191 over the 32-byte digest), [`binding_digest`] =
//!   `keccak256(abi.encode(keccak256("citrate-fl-worker-binding/1"), chainid, market, worker,
//!   wallet))`, where `market` is the network's WorkMarket and `worker` is the device key. The
//!   wallet signature is low-`s`, `v` 27/28 or 0/1. The same record serves the worker's later use
//!   of the binding; one binding per chain, market and device key.
//! - **`signature`** is the device key's own recoverable signature (65 bytes, low `s`), EIP-191
//!   over [`join_digest`] like the worker's other off-chain signatures (the key also signs
//!   transactions, so it never signs a raw 32-byte value); the digest covers the chain, ledger,
//!   cluster, device, label, time, and the wallet and market of the binding. It proves the device
//!   holds the key whose address goes on the roster, and that the device accepts the binding.
//!
//! The operator builds the roster with [`build_roster`] (`citrate-fl-round roster`): every file
//! must verify (both signatures), be at most [`MAX_AGE_SECS`] old, name the round's chain, ledger and cluster and the network's
//! market, and come from a different device. The roster comes out strictly ascending, so the round
//! config's own rules hold for it. Which members are admitted is the operator's choice: the
//! operator sees each file's wallet and label, and this module only makes sure every admitted
//! address is a real device key linked to the member wallet that signed for it.
//!
//! Data source: the join files the devices produced (citrate-core's device worker key, or
//! `citrate-fl-join` for an operator-run worker). Nothing here reads a network or a chain.

use k256::ecdsa::Signature;
use serde::{Deserialize, Serialize};

use super::belnap::MAX_N;
use super::round::{RoundConfig, MIN_PARTICIPANTS_FLOOR};
use super::{hexser, keccak, parse_hex, Addr, B32};
use crate::wallet::Wallet;

/// Domain tag of the device's join digest.
pub const JOIN_DOMAIN: &[u8] = b"citrate-fl-join/1";
/// Tag of the member wallet's binding record.
pub const BINDING_TAG: &[u8] = b"citrate-fl-worker-binding/1";
/// The only join file version.
pub const JOIN_VERSION: u32 = 1;
/// Longest device label, in bytes.
pub const MAX_LABEL_BYTES: usize = 64;
/// Largest join file the operator tool reads.
pub const MAX_JOIN_FILE_BYTES: u64 = 4096;
/// How far in the future a join file's `issued_at` may be (clock skew), in seconds.
pub const MAX_FUTURE_SKEW_SECS: u64 = 300;
/// How old a join file may be when the roster is built: re-admission needs a fresh file.
pub const MAX_AGE_SECS: u64 = 30 * 86_400;

/// The member wallet's one-time binding to a device worker key (`citrate-fl-worker-binding/1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalletBinding {
    /// The member wallet.
    #[serde(with = "hexser")]
    pub wallet: Addr,
    /// The network's WorkMarket.
    #[serde(with = "hexser")]
    pub market: Addr,
    /// `0x` hex of the wallet's 65-byte `personal_sign` over [`binding_digest`].
    pub signature: String,
}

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
    pub binding: WalletBinding,
    /// `0x` hex of the device key's 65-byte recoverable signature over [`join_digest`].
    pub signature: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JoinError {
    #[error("join file version {0} is not 1")]
    Version(u32),
    #[error("the device label must be 1 to {MAX_LABEL_BYTES} bytes of printable text")]
    Label,
    #[error("the device, wallet or market address is zero")]
    ZeroAddress,
    #[error("a signature is not 65 bytes of hex")]
    SignatureShape,
    #[error("the device signature does not recover to the device it names")]
    Signature,
    #[error("the wallet binding is not signed by the wallet it names (or not low-s)")]
    Binding,
    #[error("signed {secs} s in the future")]
    Future { secs: u64 },
    #[error("signed {secs} s ago; a join file is good for {MAX_AGE_SECS} s, ask the device for a new one")]
    Stale { secs: u64 },
    #[error("the join file is for another chain, ledger, cluster or market")]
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

/// Unicode format characters that can make text render differently from its bytes (bidi
/// overrides and isolates, zero-width characters, the BOM, soft hyphen).
fn is_format_char(c: char) -> bool {
    matches!(c,
        '\u{00AD}' | '\u{061C}' | '\u{180E}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}'
        | '\u{2060}'..='\u{206F}' | '\u{FEFF}' | '\u{FFF9}'..='\u{FFFB}')
}

/// Printable text, no control or format characters, within the length bound.
pub fn valid_label(label: &str) -> bool {
    !label.trim().is_empty()
        && label.len() <= MAX_LABEL_BYTES
        && !label.chars().any(|c| c.is_control() || is_format_char(c))
}

fn word_u64(v: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..].copy_from_slice(&v.to_be_bytes());
    w
}

fn word_addr(a: &Addr) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..].copy_from_slice(a);
    w
}

/// `keccak256(abi.encode(keccak256("citrate-fl-worker-binding/1"), chainid, market, worker,
/// wallet))`: what the member wallet signs, once per chain, market and device key.
pub fn binding_digest(chain_id: u64, market: &Addr, worker: &Addr, wallet: &Addr) -> B32 {
    keccak(&[
        &keccak(&[BINDING_TAG]),
        &word_u64(chain_id),
        &word_addr(market),
        &word_addr(worker),
        &word_addr(wallet),
    ])
}

/// The EIP-191 (`personal_sign`) hash of a 32-byte message: what a wallet's signature covers.
pub fn eip191_hash(message: &B32) -> B32 {
    keccak(&[b"\x19Ethereum Signed Message:\n32", message])
}

/// The address a wallet's `personal_sign` signature over `message` recovers to. `v` may be 27/28
/// or 0/1; a high-`s` signature is refused, as the market and the chain refuse it.
pub fn recover_personal(message: &B32, sig_hex: &str) -> Result<Addr, JoinError> {
    let mut sig = parse_hex::<65>(sig_hex).map_err(|_| JoinError::SignatureShape)?;
    sig[64] = match sig[64] {
        0 | 27 => 0,
        1 | 28 => 1,
        _ => return Err(JoinError::Binding),
    };
    let s = Signature::from_slice(&sig[..64]).map_err(|_| JoinError::Binding)?;
    if s.normalize_s().is_some() {
        return Err(JoinError::Binding);
    }
    Wallet::recover_address(&eip191_hash(message), &sig)
        .map(|a| a.0)
        .map_err(|_| JoinError::Binding)
}

/// The digest the device signs: `keccak256(JOIN_DOMAIN || v || chain_id || ledger || cluster_id
/// || device || keccak256(label) || issued_at || wallet || market)`, integers big-endian (`v` 4
/// bytes, the others 8).
#[allow(clippy::too_many_arguments)]
pub fn join_digest(
    v: u32,
    chain_id: u64,
    ledger: &Addr,
    cluster_id: &B32,
    device: &Addr,
    label: &str,
    issued_at: u64,
    wallet: &Addr,
    market: &Addr,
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
        wallet,
        market,
    ])
}

impl JoinRequest {
    /// A join request for `cluster_id`, signed by the device key `device`, carrying the member
    /// wallet's `binding` to that key.
    pub fn sign(
        device: &Wallet,
        chain_id: u64,
        ledger: Addr,
        cluster_id: B32,
        label: &str,
        issued_at: u64,
        binding: WalletBinding,
    ) -> Result<Self, JoinError> {
        if !valid_label(label) {
            return Err(JoinError::Label);
        }
        let mut r = Self {
            v: JOIN_VERSION,
            chain_id,
            ledger,
            cluster_id,
            device: device.address().0,
            label: label.to_string(),
            issued_at,
            binding,
            signature: String::new(),
        };
        let sig = device
            .sign_digest_recoverable(&eip191_hash(&r.digest()))
            .map_err(|e| JoinError::Sign(e.to_string()))?;
        r.signature = super::hex0x(&sig);
        Ok(r)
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
            &self.binding.wallet,
            &self.binding.market,
        )
    }

    /// The binding digest this file's wallet signed.
    pub fn binding_digest(&self) -> B32 {
        binding_digest(
            self.chain_id,
            &self.binding.market,
            &self.device,
            &self.binding.wallet,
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
        let zero = [0u8; 20];
        if self.device == zero || self.binding.wallet == zero || self.binding.market == zero {
            return Err(JoinError::ZeroAddress);
        }
        if self.issued_at > now.saturating_add(MAX_FUTURE_SKEW_SECS) {
            return Err(JoinError::Future {
                secs: self.issued_at - now,
            });
        }
        parse_hex::<65>(&self.signature).map_err(|_| JoinError::SignatureShape)?;
        match recover_personal(&self.digest(), &self.signature) {
            Ok(who) if who == self.device => {}
            Ok(_) | Err(JoinError::Binding) => return Err(JoinError::Signature),
            Err(e) => return Err(e),
        }
        if recover_personal(&self.binding_digest(), &self.binding.signature)? != self.binding.wallet
        {
            return Err(JoinError::Binding);
        }
        Ok(())
    }
}

/// [`JoinRequest::verify`] plus the age bound: what the roster step checks.
fn verify_fresh(r: &JoinRequest, now: u64) -> Result<(), JoinError> {
    r.verify(now)?;
    if now > r.issued_at.saturating_add(MAX_AGE_SECS) {
        return Err(JoinError::Stale {
            secs: now - r.issued_at,
        });
    }
    Ok(())
}

/// The roster for `config`'s chain, ledger and cluster, on the network whose WorkMarket is
/// `market`, from the devices' join requests: every request verified, in scope and from a
/// distinct device; strictly ascending; at least `max(config.min_participants, 3)` and at most
/// [`MAX_N`] devices. One bad file refuses the whole roster.
pub fn build_roster(
    config: &RoundConfig,
    market: &Addr,
    requests: &[JoinRequest],
    now: u64,
) -> Result<Vec<Addr>, JoinError> {
    let mut roster: Vec<Addr> = Vec::with_capacity(requests.len());
    for r in requests {
        verify_fresh(r, now)?;
        if r.chain_id != config.chain_id
            || r.ledger != config.ledger
            || r.cluster_id != config.cluster_id
            || r.binding.market != *market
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
