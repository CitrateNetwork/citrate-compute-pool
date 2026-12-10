//! The federated round catalogue (L8-WP20): `GET /v1/rounds`,
//! `GET /v1/rounds/{id}` and `GET /v1/rounds/{id}/adapter`.
//!
//! Off unless the operator configures it (`CITRATE_COORDINATOR_FL_ROUNDS`, see
//! `main.rs`); a coordinator without a catalogue serves none of these routes.
//!
//! **Data sources.** A catalogue entry is a join, never a free-standing claim:
//!
//! * the operator's round file (`CITRATE_COORDINATOR_FL_ROUNDS`) supplies only
//!   what the round config does not carry: title, kind, group hash, data class,
//!   LoRA rank and the open/close window;
//! * everything else comes from the `lora_delta` jobs in the coordinator's state
//!   (loaded from `CITRATE_COORDINATOR_JOBS`): base model, start adapter,
//!   minimum participants, lease hours, FRL cluster id, ordinal, config hash.
//!   A round file entry with no matching jobs refuses the boot;
//! * the detail counts come from a snapshot of the state store
//!   (`CITRATE_COORDINATOR_STATE`) and, once published, the round bundle that
//!   `citrate-fl-round aggregate` wrote (`fl_round::Bundle`);
//! * the adapter is the merged adapter beside that bundle, under
//!   `<CITRATE_COORDINATOR_FL_DELTA_DIR>/rounds/<round id hex>/`.
//!
//! **Every route is a true read** (as CP-B-009 made `/v1/status`): lease expiry
//! for the counts runs on a clone, and nothing here writes the state or the
//! store.
//!
//! **Signatures (hybrid).** The catalogue and the detail carry two signatures over the
//! same body, the canonical JSON without `sig` and `sigMldsa65`; a consumer requires both:
//! - `sig`: the operator key, EIP-191 (`personal_sign`) over `keccak256(canonical JSON)`,
//!   65 bytes `r ‖ s ‖ v` with `v` 27 or 28, `0x` hex (checked against
//!   `flCoordinator.operatorAddress`);
//! - `sigMldsa65`: the catalogue's ML-DSA-65 key (FIPS 204 pure, context
//!   [`CATALOGUE_MLDSA_CTX`]) over that same 32-byte `keccak256(canonical JSON)`, 3309 bytes,
//!   `0x` hex (checked against the pinned `flCoordinator.operatorMldsaPub`).
//!
//! The ML-DSA key is generated once on the FL host (`citrate-training-coordinator pq-keygen`),
//! never leaves it and is never any PQAccount's signer (CUTOVER CUT-187); a signer without it
//! refuses to sign (lead decision 2026-12-09: classical only as half of a hybrid).
//!
//! Canonical JSON: object keys sorted by byte order at every depth, no
//! whitespace, strings escaped as `serde_json` does, integers only.
//!
//! **"Committed" means published.** The adapter is served only for a round
//! whose bundle is in the rounds directory, whose roots and record digest follow
//! from its leaves (`check_bundle_roots`), which names this round and config,
//! and whose merged adapter hashes to the bundle's `adapter_sha256`. Whether
//! `FederatedRoundLedger` accepted that record on chain is checked by the
//! consumer (core reads FRL on r1007 before it loads an adapter); this crate
//! has no chain read and does not claim one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Path as UrlPath, State as AxumState};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use citrate_training_worker::fl::manifest_v1::valid_data_class;
use citrate_training_worker::fl::round::LoraDeltaPayload;
use citrate_training_worker::fl::{hex0x, keccak, sha256, Addr, B32};
use citrate_training_worker::wallet::Wallet;
use ethereum_types::H160;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::{Coordinator, ErrorBody};
use crate::fl_round::{check_bundle_roots, Bundle};
use crate::state::{JobStatus, State};

/// The catalogue wire version (`"v"`).
pub const CATALOG_VERSION: u64 = 1;
/// Header carrying the served adapter's SHA-256 (64 lowercase hex, no `0x`).
pub const ADAPTER_SHA_HEADER: &str = "x-citrate-sha256";
/// Header carrying the bundle's FRL record digest (`0x` hex).
pub const RECORD_DIGEST_HEADER: &str = "x-citrate-record-digest";
/// Largest round file accepted at boot.
pub const MAX_ROUNDS_FILE_BYTES: u64 = 1 << 20;
/// Largest bundle read from the rounds directory.
pub const MAX_BUNDLE_BYTES: u64 = 64 << 20;
/// Largest merged adapter served.
pub const MAX_ADAPTER_BYTES: u64 = 1 << 30;
/// Bytes of verified adapters kept in memory (oldest dropped first).
const ADAPTER_CACHE_BYTES: usize = 1 << 30;
/// SEC6-02: a group round's adapter fetch carries these two headers: a unix-seconds timestamp and
/// a recoverable signature, by a roster device key, over [`adapter_fetch_digest`].
pub const FETCH_TS_HEADER: &str = "x-citrate-timestamp";
pub const FETCH_SIG_HEADER: &str = "x-citrate-signature";
/// How far a fetch's timestamp may be from the coordinator's clock, either way.
pub const FETCH_WINDOW_SECS: u64 = 300;
const ADAPTER_FETCH_DOMAIN: &[u8] = b"citrate-fl-adapter-fetch/1";

/// `keccak256("citrate-fl-adapter-fetch/1" ‖ round_id ‖ be64(timestamp))`: what a roster device
/// key signs to download a group round's merged adapter (SEC6-02).
pub fn adapter_fetch_digest(round: &B32, timestamp: u64) -> B32 {
    keccak(&[ADAPTER_FETCH_DOMAIN, round, &timestamp.to_be_bytes()])
}
const EIP191_PREFIX: &[u8] = b"\x19Ethereum Signed Message:\n32";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoundKind {
    Group,
    Cooperative,
    Open,
}

/// One round in the operator's round file: only what the round config lacks.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct RoundMeta {
    pub round_id: String,
    pub title: String,
    pub kind: RoundKind,
    pub group_hash: Option<String>,
    pub data_class: String,
    pub lora_rank: u32,
    /// Unix seconds.
    pub opens_at: u64,
    /// Unix seconds.
    pub closes_at: u64,
    /// The round's published terms, once the owner publishes them; absent or
    /// `null` until then (core shows "terms not published yet").
    #[serde(default)]
    pub terms: Option<RoundTerms>,
}

/// A hash-pinned reference to a round's published terms document. The
/// catalogue never carries the terms themselves: no amount, schedule or pool
/// is in this repo or on this wire, only where the document is and the
/// SHA-256 a reader checks it against.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundTerms {
    /// See [`valid_terms_url`].
    pub url: String,
    /// `0x` + 64 hex (served lowercase).
    pub sha256: String,
}

/// Longest terms URL accepted.
pub const MAX_TERMS_URL: usize = 512;

/// The terms link a member may be shown: `https`, a host, no user, password or port, no `\` or
/// `%` anywhere, printable ASCII, at most [`MAX_TERMS_URL`] bytes, and already in the form a URL
/// parser (`url::Url`, as browsers read it) gives back, so the host in the signed string is the
/// host a reader opens.
fn valid_terms_url(u: &str) -> bool {
    if u.len() > MAX_TERMS_URL
        || !u.bytes().all(|b| b.is_ascii_graphic())
        || u.contains('\\')
        || u.contains('%')
    {
        return false;
    }
    let Ok(p) = url::Url::parse(u) else {
        return false;
    };
    p.scheme() == "https"
        && p.host_str().is_some_and(|h| !h.is_empty())
        && p.username().is_empty()
        && p.password().is_none()
        && p.port().is_none()
        && p.as_str() == u
}

/// Parse `CITRATE_COORDINATOR_CHAIN_ID`: a positive decimal integer, nothing
/// else (no sign, hex, exponent or spaces).
pub fn parse_chain_id(s: &str) -> Result<u64, String> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("the chain id must be a positive decimal integer".into());
    }
    match s.parse::<u64>() {
        Ok(0) | Err(_) => Err("the chain id must be a positive decimal integer".into()),
        Ok(n) => Ok(n),
    }
}

/// A catalogue entry (lane L8 §3.1 `RoundCatalogEntry`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoundCatalogEntry {
    pub round_id: String,
    pub title: String,
    pub kind: RoundKind,
    pub group_hash: Option<String>,
    pub base_model_sha256: String,
    pub start_adapter_sha256: String,
    pub data_class: String,
    pub lora_rank: u32,
    pub min_participants: u16,
    pub opens_at: u64,
    pub closes_at: u64,
    pub lease_hours: u64,
    pub frl_cluster_id: String,
    pub ordinal: u64,
    pub config_hash: String,
    /// Always on the wire: `null` until the owner publishes the terms.
    pub terms: Option<RoundTerms>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CatalogError {
    #[error("round {0}: {1}")]
    Round(String, String),
    #[error("round {0} is listed twice")]
    Duplicate(String),
}

/// The rounds this coordinator offers, fixed at boot.
#[derive(Debug, Clone, Default)]
pub struct Catalog {
    entries: BTreeMap<B32, RoundCatalogEntry>,
    /// Each round's roster (from its jobs' config), for the group-round fetch check (SEC6-02).
    /// Not on the wire.
    rosters: BTreeMap<B32, Vec<Addr>>,
}

/// Parse a `0x` + 64-hex value strictly (one spelling per round id).
pub fn parse_b32(s: &str) -> Option<B32> {
    let h = s.strip_prefix("0x")?;
    if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    hex::decode(h).ok()?.try_into().ok()
}

/// Parse a `0x` + 40-hex address strictly.
pub fn parse_address(s: &str) -> Option<H160> {
    let h = s.trim().strip_prefix("0x")?;
    if h.len() != 40 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(H160::from_slice(&hex::decode(h).ok()?))
}

fn valid_title(t: &str) -> bool {
    let n = t.chars().count();
    (1..=120).contains(&n) && !t.chars().any(char::is_control) && t.trim() == t
}

impl Catalog {
    /// Join the round file with the `lora_delta` jobs in `state`. Refuses
    /// (rather than skips) anything it cannot stand behind, so a bad round file
    /// stops the boot instead of publishing a partial or wrong catalogue.
    pub fn build(metas: &[RoundMeta], state: &State) -> Result<Self, CatalogError> {
        let mut entries = BTreeMap::new();
        let mut rosters = BTreeMap::new();
        for m in metas {
            let bad = |why: &str| CatalogError::Round(m.round_id.clone(), why.to_string());
            let id = parse_b32(&m.round_id).ok_or_else(|| bad("roundId is not 0x + 64 hex"))?;
            if entries.contains_key(&id) {
                return Err(CatalogError::Duplicate(m.round_id.clone()));
            }
            if !valid_title(&m.title) {
                return Err(bad(
                    "title must be 1 to 120 characters, no control characters or edge spaces",
                ));
            }
            if !valid_data_class(&m.data_class) {
                return Err(bad(
                    "dataClass must be 1 to 48 of a-z, 0-9 and -, not starting or ending with -",
                ));
            }
            if !(1..=256).contains(&m.lora_rank) {
                return Err(bad("loraRank must be 1 to 256"));
            }
            if m.opens_at >= m.closes_at {
                return Err(bad("opensAt must be before closesAt"));
            }
            let group_hash = match (m.kind, &m.group_hash) {
                (RoundKind::Group, Some(g)) => Some(hex0x(
                    &parse_b32(g).ok_or_else(|| bad("groupHash is not 0x + 64 hex"))?,
                )),
                (RoundKind::Group, None) => return Err(bad("a group round needs a groupHash")),
                (_, Some(_)) => return Err(bad("only a group round carries a groupHash")),
                (_, None) => None,
            };
            let terms = match &m.terms {
                None => None,
                Some(t) => {
                    if !valid_terms_url(&t.url) {
                        return Err(bad(
                            "terms.url must be an https URL with a host, no credentials, \
                             no spaces, at most 512 bytes",
                        ));
                    }
                    let sha = parse_b32(&t.sha256)
                        .ok_or_else(|| bad("terms.sha256 is not 0x + 64 hex"))?;
                    Some(RoundTerms {
                        url: t.url.clone(),
                        sha256: hex0x(&sha),
                    })
                }
            };
            let mut found: Option<(LoraDeltaPayload, u64)> = None;
            for rec in state.jobs.values() {
                let Ok(p) = serde_json::from_value::<LoraDeltaPayload>(rec.spec.payload.clone())
                else {
                    continue;
                };
                if p.round_id != id || p.validate().is_err() {
                    continue;
                }
                // The catalogue signs the round file's class, and a managed worker enforces the
                // leased job's class: the two must be the same class, stated by every job. A
                // classless job (as `citrate-fl-round jobs` wrote before `--data-class`) is
                // declined by managed workers, so it cannot back a catalogue round.
                if p.data_class.as_deref() != Some(m.data_class.as_str()) {
                    return Err(bad(
                        "a lora_delta job's data_class is missing or differs from the round \
                         file's dataClass",
                    ));
                }
                match &found {
                    None => found = Some((p, rec.spec.lease_secs)),
                    Some((q, lease)) => {
                        if q.config != p.config {
                            return Err(bad("its jobs carry different round configs"));
                        }
                        if *lease != rec.spec.lease_secs {
                            return Err(bad("its jobs carry different lease_secs"));
                        }
                    }
                }
            }
            let (p, lease_secs) =
                found.ok_or_else(|| bad("no valid lora_delta job in the coordinator state"))?;
            let cfg = &p.config;
            rosters.insert(id, cfg.roster.clone());
            entries.insert(
                id,
                RoundCatalogEntry {
                    round_id: hex0x(&id),
                    title: m.title.clone(),
                    kind: m.kind,
                    group_hash,
                    base_model_sha256: hex0x(&cfg.base_model_sha256),
                    start_adapter_sha256: hex0x(&cfg.start_adapter_sha256),
                    data_class: m.data_class.clone(),
                    lora_rank: m.lora_rank,
                    min_participants: cfg.min_participants,
                    opens_at: m.opens_at,
                    closes_at: m.closes_at,
                    lease_hours: lease_secs.div_ceil(3600),
                    frl_cluster_id: hex0x(&cfg.cluster_id),
                    ordinal: p.ordinal,
                    config_hash: hex0x(&cfg.config_hash()),
                    terms,
                },
            );
        }
        Ok(Self { entries, rosters })
    }

    pub fn get(&self, id: &B32) -> Option<&RoundCatalogEntry> {
        self.entries.get(id)
    }

    /// The round's roster (device keys, ascending).
    pub fn roster(&self, id: &B32) -> Option<&[Addr]> {
        self.rosters.get(id).map(Vec::as_slice)
    }

    /// Entries in ascending round id order.
    pub fn entries(&self) -> Vec<&RoundCatalogEntry> {
        self.entries.values().collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Canonical JSON of `v` (see the module header). Refuses non-integer numbers,
/// which have no single spelling across implementations.
pub fn canonical_json(v: &Value) -> Result<String, String> {
    let mut out = String::new();
    write_canonical(v, &mut out)?;
    Ok(out)
}

fn write_canonical(v: &Value, out: &mut String) -> Result<(), String> {
    match v {
        Value::Null | Value::Bool(_) | Value::String(_) => {
            out.push_str(&serde_json::to_string(v).map_err(|e| e.to_string())?)
        }
        Value::Number(n) => {
            if !(n.is_u64() || n.is_i64()) {
                return Err(format!("{n} is not an integer"));
            }
            out.push_str(&n.to_string());
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out)?;
            }
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).map_err(|e| e.to_string())?);
                out.push(':');
                write_canonical(&o[k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// The digest the operator signs for `body` (which must not contain `sig`).
pub fn envelope_digest(body: &Value) -> Result<B32, String> {
    let inner = envelope_inner_digest(body)?;
    Ok(keccak(&[EIP191_PREFIX, &inner]))
}

/// `keccak256(canonical JSON of body)`: what the ML-DSA-65 half signs (and what the EIP-191
/// half wraps). `body` must contain neither signature field.
pub fn envelope_inner_digest(body: &Value) -> Result<B32, String> {
    Ok(keccak(&[canonical_json(body)?.as_bytes()]))
}

/// The envelope field of the ML-DSA-65 half.
pub const SIG_MLDSA_FIELD: &str = "sigMldsa65";
/// FIPS 204 context of the catalogue's ML-DSA-65 signatures.
pub const CATALOGUE_MLDSA_CTX: &[u8] = b"citrate-fl-catalogue/v1";
const MLDSA65_PK_LEN: usize = 1952;
const MLDSA65_SIG_LEN: usize = 3309;

/// ML-DSA-65 verify of `sig` over a 32-byte digest under `ctx`.
pub fn mldsa65_verify_ctx(pk: &[u8], ctx: &[u8], digest: &B32, sig: &[u8]) -> bool {
    use libcrux_ml_dsa::ml_dsa_65::{verify, MLDSA65Signature, MLDSA65VerificationKey};
    let (Ok(pk), Ok(sig)) = (
        <[u8; MLDSA65_PK_LEN]>::try_from(pk),
        <[u8; MLDSA65_SIG_LEN]>::try_from(sig),
    ) else {
        return false;
    };
    verify(
        &MLDSA65VerificationKey::new(pk),
        digest,
        ctx,
        &MLDSA65Signature::new(sig),
    )
    .is_ok()
}

/// The catalogue's ML-DSA-65 key: a 32-byte FIPS 204 seed generated once on the FL host
/// ([`catalogue_keygen`]), held zeroizing on the heap (a move copies only the pointer, so no
/// unzeroed copy is left behind); the expanded key exists only during one signature.
pub struct CatalogueMldsaKey {
    seed: Box<zeroize::Zeroizing<[u8; 32]>>,
    pk: Vec<u8>,
}

impl std::fmt::Debug for CatalogueMldsaKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CatalogueMldsaKey({})", hex0x(&self.public_key_keccak()))
    }
}

/// A zeroed, heap-held seed buffer for a secret to be written into in place.
fn zero_seed() -> Box<zeroize::Zeroizing<[u8; 32]>> {
    Box::new(zeroize::Zeroizing::new([0u8; 32]))
}

fn mldsa_expand(seed: &[u8; 32]) -> (zeroize::Zeroizing<[u8; 4032]>, [u8; MLDSA65_PK_LEN]) {
    let mut sk = zeroize::Zeroizing::new([0u8; 4032]);
    let mut pk = [0u8; MLDSA65_PK_LEN];
    // libcrux-ml-dsa 0.0.12 takes the key-generation randomness by value; that one argument copy
    // is the API's and is outside this crate's reach.
    libcrux_ml_dsa::ml_dsa_65::portable::generate_key_pair_mut(*seed, &mut sk, &mut pk);
    (sk, pk)
}

/// The `pq-keygen` seed file line (64 lowercase hex characters and `\n`), encoded straight into a
/// zeroizing heap buffer: no plain `String` temporary holds the seed.
pub fn seed_file_line(seed: &[u8; 32]) -> Box<zeroize::Zeroizing<[u8; 65]>> {
    let mut line = Box::new(zeroize::Zeroizing::new([0u8; 65]));
    // 32 bytes always fit 64 hex characters, so this cannot fail.
    let _ = hex::encode_to_slice(seed, &mut line[..64]);
    line[64] = b'\n';
    line
}

impl CatalogueMldsaKey {
    /// From a borrowed seed: the caller keeps (and zeroizes) its own; the key copies it once into
    /// its own zeroizing heap buffer.
    pub fn from_seed(seed: &[u8; 32]) -> Result<Self, String> {
        let mut own = zero_seed();
        own.copy_from_slice(seed);
        Self::from_owned_seed(own)
    }

    fn from_owned_seed(seed: Box<zeroize::Zeroizing<[u8; 32]>>) -> Result<Self, String> {
        if seed.iter().all(|b| *b == 0) {
            return Err("an all-zero catalogue seed is refused".into());
        }
        let (_sk, pk) = mldsa_expand(&seed);
        Ok(Self {
            seed,
            pk: pk.to_vec(),
        })
    }

    /// Load the seed file: a regular file, not a symlink (lstat, open, then fstat with a dev/inode
    /// compare, so a path swapped in between is refused too), owned by this process's user, mode
    /// 0400/0600, 64 hex characters; its public key must hash to `declared_keccak` (0x hex), so a
    /// wrong file on the host refuses the boot.
    pub fn load(path: &Path, declared_keccak: &str) -> Result<Self, String> {
        use std::io::Read;
        use std::os::unix::fs::MetadataExt;
        // lstat, open, then fstat: the opened file must be the same inode lstat saw, so a symlink
        // swapped in between is refused too.
        let link = std::fs::symlink_metadata(path)
            .map_err(|_| format!("{}: cannot be read", path.display()))?;
        if !link.file_type().is_file() {
            return Err(format!(
                "{}: must be a regular file (not a symlink)",
                path.display()
            ));
        }
        let mut f = std::fs::File::open(path)
            .map_err(|_| format!("{}: cannot be opened", path.display()))?;
        let md = f.metadata().map_err(|e| e.to_string())?;
        if !md.is_file() || md.dev() != link.dev() || md.ino() != link.ino() {
            return Err(format!("{}: changed while it was opened", path.display()));
        }
        if md.mode() & 0o077 != 0 {
            return Err(format!(
                "{}: must be owner-only (0400 or 0600)",
                path.display()
            ));
        }
        if md.uid() != effective_uid() {
            return Err(format!(
                "{}: must be owned by the coordinator's user",
                path.display()
            ));
        }
        let mut raw = zeroize::Zeroizing::new(Vec::with_capacity(67));
        f.by_ref()
            .take(67)
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
        let text = std::str::from_utf8(&raw).map_err(|_| "the catalogue seed is not text")?;
        let t = text.trim_end_matches(['\n', '\r']);
        let mut seed = zero_seed();
        if t.len() != 64 || hex::decode_to_slice(t, &mut seed[..]).is_err() {
            return Err("the catalogue seed file must hold exactly 64 hex characters".into());
        }
        let key = Self::from_owned_seed(seed)?;
        let want = declared_keccak.trim().to_ascii_lowercase();
        if hex0x(&key.public_key_keccak()) != want {
            return Err("the catalogue key is not the declared one (CITRATE_COORDINATOR_OPERATOR_MLDSA_PUB_KECCAK)".into());
        }
        Ok(key)
    }

    pub fn public_key(&self) -> &[u8] {
        &self.pk
    }

    pub fn public_key_keccak(&self) -> B32 {
        keccak(&[&self.pk])
    }

    /// ML-DSA-65 over a 32-byte digest under [`CATALOGUE_MLDSA_CTX`], hedged, verified locally.
    pub fn sign_digest(&self, digest: &B32) -> Result<Vec<u8>, String> {
        let mut rnd = zeroize::Zeroizing::new([0u8; 32]);
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, rnd.as_mut());
        let (sk, _pk) = mldsa_expand(&self.seed);
        let mut sig = [0u8; MLDSA65_SIG_LEN];
        libcrux_ml_dsa::ml_dsa_65::portable::sign_mut(
            &sk,
            digest,
            CATALOGUE_MLDSA_CTX,
            *rnd,
            &mut sig,
        )
        .map_err(|_| "ML-DSA-65 catalogue signing failed".to_string())?;
        if !mldsa65_verify_ctx(&self.pk, CATALOGUE_MLDSA_CTX, digest, &sig) {
            return Err("an ML-DSA-65 catalogue signature failed its local verification".into());
        }
        Ok(sig.to_vec())
    }
}

/// The effective uid, from `/proc/self/status` on Linux; elsewhere the owner of a fresh file.
fn effective_uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
        if let Some(uid) = st
            .lines()
            .find(|l| l.starts_with("Uid:"))
            .and_then(|l| l.split_whitespace().nth(2))
            .and_then(|v| v.parse().ok())
        {
            return uid;
        }
    }
    let p = std::env::temp_dir().join(format!("cp-uid-probe-{}", std::process::id()));
    let uid = std::fs::write(&p, b"")
        .ok()
        .and_then(|_| std::fs::metadata(&p).ok())
        .map(|m| m.uid())
        .unwrap_or(u32::MAX);
    let _ = std::fs::remove_file(&p);
    uid
}

/// `citrate-training-coordinator pq-keygen --out FILE`: generate the catalogue's ML-DSA-65 seed
/// ONCE on the FL host into a new owner-only (0400) file (never overwrites), returning the public
/// key. Only the public key (and its keccak) is ever printed or published.
pub fn catalogue_keygen(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut seed = zero_seed();
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut seed[..]);
    let key = CatalogueMldsaKey::from_seed(&seed)?;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true) // O_CREAT|O_EXCL: never follows or replaces anything at `path`
        .mode(0o400)
        .open(path)
        .map_err(|e| {
            format!(
                "{}: {} (pq-keygen never overwrites a key)",
                path.display(),
                e.kind()
            )
        })?;
    let line = seed_file_line(&seed);
    f.write_all(&line[..]).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(key.public_key().to_vec())
}

/// Check BOTH halves of a signed envelope: `sig` recovers to `operator` and `sigMldsa65`
/// verifies under `mldsa_pub`, both over the body without either field. Fails closed.
pub fn verify_envelope_hybrid(env: &Value, operator: H160, mldsa_pub: &[u8]) -> Result<(), String> {
    let mut body = env.clone();
    let obj = body
        .as_object_mut()
        .ok_or("the envelope is not an object")?;
    let pq = obj
        .remove(SIG_MLDSA_FIELD)
        .and_then(|s| s.as_str().map(str::to_owned))
        .ok_or("the envelope has no ML-DSA-65 signature")?;
    let pq = hex::decode(pq.strip_prefix("0x").ok_or("sigMldsa65 is not 0x hex")?)
        .map_err(|_| "sigMldsa65 is not hex")?;
    let classical = recover_envelope(&body)?;
    if classical != operator {
        return Err("the classical signature is not the operator's".into());
    }
    obj_remove_sig(&mut body);
    if !mldsa65_verify_ctx(
        mldsa_pub,
        CATALOGUE_MLDSA_CTX,
        &envelope_inner_digest(&body)?,
        &pq,
    ) {
        return Err("the ML-DSA-65 signature does not verify under the pinned key".into());
    }
    Ok(())
}

fn obj_remove_sig(body: &mut Value) {
    if let Some(o) = body.as_object_mut() {
        o.remove("sig");
    }
}

/// Recover the signer of a signed envelope. A consumer compares the result
/// with the operator address it already trusts (the network profile's
/// `flCoordinator.operatorAddress`).
pub fn recover_envelope(env: &Value) -> Result<H160, String> {
    let mut body = env.clone();
    let obj = body
        .as_object_mut()
        .ok_or("the envelope is not an object")?;
    let sig = obj
        .remove("sig")
        .and_then(|s| s.as_str().map(str::to_owned))
        .ok_or("the envelope has no sig")?;
    // Both halves sign the body without either signature field.
    obj.remove(SIG_MLDSA_FIELD);
    let mut raw = hex::decode(sig.strip_prefix("0x").ok_or("sig is not 0x hex")?)
        .map_err(|_| "sig is not hex")?;
    if raw.len() != 65 || !(raw[64] == 27 || raw[64] == 28) {
        return Err("sig must be 65 bytes with v 27 or 28".into());
    }
    raw[64] -= 27;
    Wallet::recover_address(&envelope_digest(&body)?, &raw).map_err(|e| e.to_string())
}

/// The operator key that signs the catalogue. Holds the key only through
/// [`Wallet`], whose `Debug` never prints it.
pub struct OperatorSigner {
    wallet: Wallet,
    /// The ML-DSA-65 half. Without it [`OperatorSigner::sign`] refuses (hybrid only).
    mldsa: Option<CatalogueMldsaKey>,
}

impl OperatorSigner {
    /// The key must be the one the operator declared, so a wrong keystore on
    /// the host refuses the boot instead of signing as an unknown address.
    pub fn new(wallet: Wallet, declared: H160) -> Result<Self, String> {
        wallet.verify_address(declared).map_err(|e| e.to_string())?;
        Ok(Self {
            wallet,
            mldsa: None,
        })
    }

    /// Attach the catalogue's ML-DSA-65 key (required before anything is signed).
    pub fn with_catalogue_key(mut self, key: CatalogueMldsaKey) -> Self {
        self.mldsa = Some(key);
        self
    }

    /// The ML-DSA-65 public key, once attached (published in the network profile).
    pub fn mldsa_public_key(&self) -> Option<&[u8]> {
        self.mldsa.as_ref().map(CatalogueMldsaKey::public_key)
    }

    pub fn address(&self) -> H160 {
        self.wallet.address()
    }

    /// `body` plus `sigMldsa65` and `sig`, both over `body` as given. Refuses without the
    /// ML-DSA-65 key: a classical-only signature is never produced.
    pub fn sign(&self, mut body: Value) -> Result<Value, String> {
        let mldsa = self
            .mldsa
            .as_ref()
            .ok_or("no ML-DSA-65 catalogue key: a classical-only signature is refused")?;
        let inner = envelope_inner_digest(&body)?;
        let pq = mldsa.sign_digest(&inner)?;
        let d = envelope_digest(&body)?;
        let mut sig = self
            .wallet
            .sign_digest_recoverable(&d)
            .map_err(|e| e.to_string())?;
        sig[64] += 27;
        body.as_object_mut()
            .ok_or("the body is not an object")?
            .insert("sig".into(), Value::String(hex0x(&sig)));
        body.as_object_mut()
            .ok_or("the body is not an object")?
            .insert(SIG_MLDSA_FIELD.into(), Value::String(hex0x(&pq)));
        Ok(body)
    }
}

/// Read the operator's round file (a JSON array of [`RoundMeta`]).
pub fn load_round_file(path: &Path) -> Result<Vec<RoundMeta>, String> {
    let raw = read_capped(path, MAX_ROUNDS_FILE_BYTES).map_err(|e| format!("read: {e}"))?;
    serde_json::from_slice(&raw).map_err(|e| format!("parse: {e}"))
}

/// Read the operator keystore passphrase from a file only the service can read
/// (systemd `LoadCredential`, never the environment or argv). One trailing
/// newline is dropped.
pub fn read_passphrase_file(path: &Path) -> Result<zeroize::Zeroizing<String>, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .map_err(|e| format!("passphrase file: {e}"))?
            .permissions()
            .mode();
        if mode & 0o077 != 0 {
            return Err("the passphrase file must not be readable by group or others".into());
        }
    }
    let raw = read_capped(path, 4096).map_err(|e| format!("passphrase file: {e}"))?;
    let mut text = zeroize::Zeroizing::new(
        String::from_utf8(raw).map_err(|_| "the passphrase is not UTF-8".to_string())?,
    );
    if text.ends_with('\n') {
        text.pop();
        if text.ends_with('\r') {
            text.pop();
        }
    }
    if text.is_empty() {
        return Err("the passphrase file is empty".into());
    }
    Ok(text)
}

/// Load the operator key: a Web3 v3 keystore, its passphrase from
/// [`read_passphrase_file`], and the address the operator declared for it.
pub fn load_operator(
    keystore: &Path,
    passphrase_file: &Path,
    declared: &str,
) -> Result<OperatorSigner, String> {
    let declared = parse_address(declared).ok_or("the operator address is not 0x + 40 hex")?;
    let pass = read_passphrase_file(passphrase_file)?;
    let keystore = keystore.to_str().ok_or("the keystore path is not UTF-8")?;
    let wallet = Wallet::from_keystore(keystore, &pass).map_err(|e| e.to_string())?;
    wallet.log_load_warnings();
    OperatorSigner::new(wallet, declared)
}

/// The environment variable `op run` fills with the operator's raw key (L8-WP25, the lead's
/// 2026-11-29 destination decision: `citrate-fl-coordinator.service` under `op run`). It is an
/// alternative to the keystore and passphrase file, never in addition to them.
pub const OPERATOR_KEY_ENV: &str = "CITRATE_COORDINATOR_OPERATOR_KEY";

/// Read `name` once, trimmed, and remove it from this process's environment, so no later reader
/// and no child process sees it. `None` when unset or blank.
///
/// Call it before any other thread starts: the coordinator's `main` takes the key before it
/// builds the async runtime. Removing a variable rewrites the environment list only; the bytes
/// `exec` placed in the initial environment block stay readable through `/proc/<pid>/environ` by
/// root and by this service's own user, which is why the deploy runs it as a dedicated user on a
/// host with nothing else on it (`deploy/coordinator/FL_COORDINATOR_DEPLOY.md`).
pub fn take_secret_env(name: &str) -> Option<zeroize::Zeroizing<String>> {
    let raw = zeroize::Zeroizing::new(std::env::var(name).ok()?);
    std::env::remove_var(name);
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| zeroize::Zeroizing::new(trimmed.to_string()))
}

/// The operator signer from a raw `0x` + 64 hex key, refused unless its address is `declared`.
pub fn operator_from_raw_key(
    key: zeroize::Zeroizing<String>,
    declared: &str,
) -> Result<OperatorSigner, String> {
    let declared = parse_address(declared).ok_or("the operator address is not 0x + 40 hex")?;
    let wallet = Wallet::from_hex(&key).map_err(|e| e.to_string())?;
    OperatorSigner::new(wallet, declared)
}

/// Per-round counts for the detail route.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoundCounts {
    pub jobs: usize,
    pub pending: usize,
    pub leased: usize,
    /// Jobs with an accepted signed result.
    pub submitted: usize,
    pub quarantined: usize,
    /// Contributions in the published bundle (0 before it is published).
    pub verified: usize,
    /// Results the aggregator excluded, with reasons in the bundle.
    pub rejected: usize,
    pub bundle_published: bool,
}

/// Count `round`'s jobs in `state` as of `now`. Expiry runs on a clone, so the
/// caller's state is never touched.
pub fn round_counts(state: &State, round: &B32, now: u64) -> RoundCounts {
    let mut view = state.clone();
    view.expire_leases(now);
    let mut c = RoundCounts::default();
    for rec in view.jobs.values() {
        let Ok(p) = serde_json::from_value::<LoraDeltaPayload>(rec.spec.payload.clone()) else {
            continue;
        };
        if p.round_id != *round {
            continue;
        }
        c.jobs += 1;
        match rec.status {
            JobStatus::Pending => c.pending += 1,
            JobStatus::Leased { .. } => c.leased += 1,
            JobStatus::Done { .. } => c.submitted += 1,
            JobStatus::Quarantined { .. } => c.quarantined += 1,
        }
    }
    c
}

/// A published round, verified.
#[derive(Debug, Clone)]
pub struct Published {
    pub participants: usize,
    pub excluded: usize,
    pub adapter_sha256: B32,
    pub record_digest: B32,
    pub adapter_path: PathBuf,
}

fn read_capped(path: &Path, cap: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    f.take(cap + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > cap {
        return Err(std::io::Error::other(format!("larger than {cap} bytes")));
    }
    Ok(buf)
}

/// `<rounds>/<round id hex>/`.
pub fn round_dir(rounds: &Path, round: &B32) -> PathBuf {
    rounds.join(hex::encode(round))
}

/// Read and verify `entry`'s bundle. `Ok(None)`: not published yet.
pub fn load_published(
    rounds: &Path,
    entry: &RoundCatalogEntry,
) -> Result<Option<Published>, String> {
    let id = parse_b32(&entry.round_id).ok_or("bad catalogue round id")?;
    let dir = round_dir(rounds, &id);
    let raw = match read_capped(&dir.join("bundle.json"), MAX_BUNDLE_BYTES) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("bundle unreadable: {e}")),
    };
    let b: Bundle = serde_json::from_slice(&raw).map_err(|e| format!("bundle: {e}"))?;
    if b.round_id != id
        || b.ordinal != entry.ordinal
        || hex0x(&b.config_hash) != entry.config_hash
        || hex0x(&b.config.config_hash()) != entry.config_hash
    {
        return Err("the bundle is for another round or config".into());
    }
    check_bundle_roots(&b).map_err(|e| e.to_string())?;
    Ok(Some(Published {
        participants: b.participants.len(),
        excluded: b.excluded.len(),
        adapter_sha256: b.adapter_sha256,
        record_digest: b.record_digest,
        adapter_path: dir.join(format!("merged-{}.gguf", hex::encode(b.adapter_sha256))),
    }))
}

struct CatalogApp {
    /// The chain this coordinator serves, signed into every body so a list or
    /// detail for one network never verifies as another's.
    chain_id: u64,
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
    /// Bundle verdicts by round, valid while the bundle file's stamp is
    /// unchanged, so a GET flood re-reads nothing and logs a bad bundle once.
    verdicts: Mutex<BTreeMap<B32, (Stamp, Verdict)>>,
    /// One bundle verification at a time, across all rounds, so a burst of
    /// cold requests reads and hashes each bundle generation once rather than
    /// once per request.
    /// Owned guards move into the blocking task, so a cancelled request
    /// does not free the slot while its read is still running.
    verify_load: Arc<tokio::sync::Mutex<()>>,
    /// Bundle reads-and-verifies done (cache fills), for the coalescing tests.
    verifications: std::sync::atomic::AtomicU64,
    /// Verified adapters, at most [`ADAPTER_CACHE_BYTES`]: SHA-256, the file
    /// they were read from and that file's stamp at the read.
    adapters: Mutex<Vec<CachedAdapter>>,
    /// One cold adapter read at a time, so concurrent first requests do not
    /// each hold a copy of the file.
    adapter_load: Arc<tokio::sync::Mutex<()>>,
    /// [`DEFAULT_RACY_GRACE`] in production; tests that count cache hits set zero.
    racy_grace: std::time::Duration,
}

struct CachedAdapter {
    sha: B32,
    path: PathBuf,
    stamp: Stamp,
    bytes: Bytes,
}

/// A file's generation: length, modification time and, on unix, device,
/// inode and change time. An atomic replace gets a new inode and any in-place
/// write moves the change time, which no caller can set back, so a replaced
/// file never matches its old stamp even with its size and mtime preserved,
/// provided the write lands in a later clock tick than the stamp. Within one
/// tick it may not, which is why only a [`Stamp::settled`] stamp is cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    file: (u64, u64, i64, i64),
}

impl Stamp {
    /// True when the file's last change (the later of its mtime and, on unix,
    /// its change time) is at least `grace` before `now`, the moment the stamp
    /// was taken. A file time after `now` (a clock set back) is never settled.
    fn settled(&self, now: std::time::SystemTime, grace: std::time::Duration) -> bool {
        if grace.is_zero() {
            return true;
        }
        #[cfg(unix)]
        let changed = {
            let (_, _, secs, nsec) = self.file;
            match (u64::try_from(secs), u32::try_from(nsec)) {
                (Ok(s), Ok(n)) => {
                    Some(std::time::UNIX_EPOCH + std::time::Duration::new(s, n.min(999_999_999)))
                }
                _ => None,
            }
        };
        #[cfg(not(unix))]
        let changed: Option<std::time::SystemTime> = None;
        let last = match (self.modified, changed) {
            (Some(m), Some(c)) => m.max(c),
            (Some(t), None) | (None, Some(t)) => t,
            (None, None) => return false,
        };
        now.duration_since(last).is_ok_and(|age| age >= grace)
    }

    fn of(m: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::MetadataExt;
            (m.dev(), m.ino(), m.ctime(), m.ctime_nsec())
        };
        #[cfg(not(unix))]
        let file = (0, 0, 0, 0);
        Self {
            len: m.len(),
            modified: m.modified().ok(),
            file,
        }
    }
}

/// The current stamp of `path`; `Ok(None)` when it does not exist.
fn stamp_of(path: &Path) -> std::io::Result<Option<Stamp>> {
    match std::fs::metadata(path) {
        Ok(m) => Ok(Some(Stamp::of(&m))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}
/// A bundle's verification result.
type Verdict = Result<Published, String>;

type Shared = Arc<CatalogApp>;

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(ErrorBody { error: msg.into() })).into_response()
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn signed(app: &CatalogApp, body: Value) -> Response {
    match app.signer.sign(body) {
        Ok(v) => Json(v).into_response(),
        Err(e) => {
            tracing::error!(error = %e, "catalogue signing failed");
            err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "catalogue signing failed",
            )
        }
    }
}

/// Why a round id in a path was refused (kept small; turned into a response
/// by the handler).
type Miss = (StatusCode, &'static str);

fn entry_of<'a>(app: &'a CatalogApp, id: &str) -> Result<(B32, &'a RoundCatalogEntry), Miss> {
    let key = parse_b32(id).ok_or((StatusCode::BAD_REQUEST, "round id must be 0x + 64 hex"))?;
    let e = app
        .catalog
        .get(&key)
        .ok_or((StatusCode::NOT_FOUND, "no such round in this catalogue"))?;
    Ok((key, e))
}

/// What a bundle lookup found without verifying anything.
enum Lookup {
    Done(Result<Option<Published>, String>),
    /// The bundle exists and has no verdict for its current stamp.
    Cold,
}

/// Stat the bundle and answer from the verdict cache; with `verify`, compute
/// (and cache) the verdict on a miss instead of answering [`Lookup::Cold`].
fn lookup_published(
    app: &CatalogApp,
    rounds: &Path,
    key: B32,
    e: &RoundCatalogEntry,
    verify: bool,
) -> Lookup {
    let path = round_dir(rounds, &key).join("bundle.json");
    let taken = std::time::SystemTime::now();
    let stamp = match stamp_of(&path) {
        Ok(Some(s)) => s,
        Ok(None) => {
            app.verdicts.lock().remove(&key);
            return Lookup::Done(Ok(None));
        }
        Err(err) => return Lookup::Done(Err(format!("bundle unreadable: {err}"))),
    };
    if let Some((s, v)) = app.verdicts.lock().get(&key) {
        if *s == stamp {
            return Lookup::Done(v.clone().map(Some));
        }
    }
    if !verify {
        return Lookup::Cold;
    }
    // The stamp is taken before the read: a change during the read leaves a
    // stamp that no longer matches, so the next request verifies again.
    app.verifications
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let v = match load_published(rounds, e) {
        Ok(None) => return Lookup::Done(Ok(None)),
        Ok(Some(p)) => Ok(p),
        Err(err) => {
            tracing::warn!(round = %e.round_id, error = %err, "published bundle does not verify");
            Err(err)
        }
    };
    if stamp.settled(taken, app.racy_grace) {
        app.verdicts.lock().insert(key, (stamp, v.clone()));
    } else {
        // Racy: judged afresh next time, and no older verdict may answer for it.
        app.verdicts.lock().remove(&key);
    }
    Lookup::Done(v.map(Some))
}

/// The verified publication of `e`, from the verdict cache while the bundle
/// file is unchanged. `Ok(None)`: not published (or no rounds directory).
///
/// A cache miss waits for [`CatalogApp::verify_load`] and looks again before
/// verifying, so concurrent first requests for a bundle generation verify it
/// once, and at most one bundle is read and hashed at a time.
async fn published_off_runtime(
    app: &Shared,
    key: B32,
    e: &RoundCatalogEntry,
) -> Result<Option<Published>, String> {
    let Some(rounds) = app.rounds.clone() else {
        return Ok(None);
    };
    // With a guard, verify on a miss; the guard lives as long as the blocking
    // task, not the request, so cancelling a request never frees the slot
    // while its read runs.
    let run = |guard: Option<tokio::sync::OwnedMutexGuard<()>>| {
        let (app, e, rounds) = (Arc::clone(app), e.clone(), rounds.clone());
        tokio::task::spawn_blocking(move || {
            let held = guard;
            lookup_published(&app, &rounds, key, &e, held.is_some())
        })
    };
    match run(None).await.map_err(|e| e.to_string())? {
        Lookup::Done(v) => return v,
        Lookup::Cold => {}
    }
    let guard = Arc::clone(&app.verify_load).lock_owned().await;
    match run(Some(guard)).await.map_err(|e| e.to_string())? {
        Lookup::Done(v) => v,
        Lookup::Cold => Err("bundle verification did not run".into()),
    }
}

/// Why a published adapter is not served.
enum AdapterMiss {
    Unreadable(std::io::Error),
    Mismatch,
}

/// The verified bytes of the adapter at `path`: from the cache when they were
/// read from `path` and `path` is still that same file generation, otherwise,
/// with `read`, read, hashed against `want` and cached. `Ok(None)`: not cached
/// and `read` is false. A file that is gone or unreadable is a miss, so a
/// published round never answers 200 for an adapter it no longer has.
fn load_adapter(
    app: &CatalogApp,
    want: &B32,
    path: &Path,
    read: bool,
) -> Result<Option<Bytes>, AdapterMiss> {
    let gone = || {
        AdapterMiss::Unreadable(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "the merged adapter is gone",
        ))
    };
    // Stamp before the read, as for the bundle.
    let taken = std::time::SystemTime::now();
    let stamp = stamp_of(path)
        .map_err(AdapterMiss::Unreadable)?
        .ok_or_else(gone)?;
    let hit = app
        .adapters
        .lock()
        .iter()
        .find(|c| c.sha == *want && c.path == path && c.stamp == stamp)
        .map(|c| c.bytes.clone());
    if hit.is_some() || !read {
        return Ok(hit);
    }
    let raw = read_capped(path, MAX_ADAPTER_BYTES).map_err(AdapterMiss::Unreadable)?;
    if sha256(&raw) != *want {
        return Err(AdapterMiss::Mismatch);
    }
    let bytes = Bytes::from(raw);
    if stamp.settled(taken, app.racy_grace) {
        cache_adapter(
            app,
            CachedAdapter {
                sha: *want,
                path: path.to_path_buf(),
                stamp,
                bytes: bytes.clone(),
            },
        );
    } else {
        // Racy: served after the full check above, never kept.
        app.adapters.lock().retain(|c| c.path != path);
    }
    Ok(Some(bytes))
}

fn cache_adapter(app: &CatalogApp, entry: CachedAdapter) {
    if entry.bytes.len() > ADAPTER_CACHE_BYTES {
        return;
    }
    let mut cache = app.adapters.lock();
    cache.retain(|c| c.path != entry.path);
    while cache.iter().map(|c| c.bytes.len()).sum::<usize>() + entry.bytes.len()
        > ADAPTER_CACHE_BYTES
    {
        cache.remove(0);
    }
    cache.push(entry);
}

async fn list(AxumState(app): AxumState<Shared>) -> Response {
    let rounds: Vec<&RoundCatalogEntry> = app.catalog.entries();
    signed(
        &app,
        serde_json::json!({
            "v": CATALOG_VERSION,
            "chainId": app.chain_id,
            "rounds": rounds,
            "issuedAt": unix_now(),
        }),
    )
}

async fn detail(AxumState(app): AxumState<Shared>, UrlPath(id): UrlPath<String>) -> Response {
    let (key, entry) = match entry_of(&app, &id) {
        Ok(x) => x,
        Err((code, msg)) => return err(code, msg),
    };
    let now = unix_now();
    let mut counts = round_counts(&app.coord.snapshot(), &key, now);
    // A bundle that does not verify counts as unpublished (and was logged
    // when its verdict was computed).
    if let Ok(Some(p)) = published_off_runtime(&app, key, entry).await {
        counts.verified = p.participants;
        counts.rejected = p.excluded;
        counts.bundle_published = true;
    }
    signed(
        &app,
        serde_json::json!({
            "v": CATALOG_VERSION,
            "chainId": app.chain_id,
            "round": entry,
            "counts": counts,
            "issuedAt": now,
        }),
    )
}

/// SEC6-02: a group round's result goes only to its roster. The fetch must carry a timestamp
/// within [`FETCH_WINDOW_SECS`] of now and a signature over [`adapter_fetch_digest`] that recovers
/// to a device key on the round's roster.
fn roster_fetch_check(app: &CatalogApp, round: &B32, headers: &HeaderMap) -> Result<(), Miss> {
    const ASK: &str = "a group round's result is served only to its roster: sign the fetch with this computer's device key";
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let ts: u64 = text(FETCH_TS_HEADER)
        .and_then(|t| t.trim().parse().ok())
        .ok_or((StatusCode::UNAUTHORIZED, ASK))?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if ts.abs_diff(now) > FETCH_WINDOW_SECS {
        return Err((
            StatusCode::UNAUTHORIZED,
            "the fetch's timestamp is not current",
        ));
    }
    let sig = text(FETCH_SIG_HEADER)
        .and_then(|s| hex::decode(s.trim().trim_start_matches("0x")).ok())
        .ok_or((StatusCode::UNAUTHORIZED, ASK))?;
    let who = Wallet::recover_address(&adapter_fetch_digest(round, ts), &sig)
        .map_err(|_| (StatusCode::UNAUTHORIZED, ASK))?;
    let on_roster = app
        .catalog
        .roster(round)
        .is_some_and(|r| r.binary_search(&who.to_fixed_bytes()).is_ok());
    if on_roster {
        Ok(())
    } else {
        Err((
            StatusCode::FORBIDDEN,
            "this key is not on the round's roster",
        ))
    }
}

async fn adapter(
    AxumState(app): AxumState<Shared>,
    UrlPath(id): UrlPath<String>,
    headers: HeaderMap,
) -> Response {
    let (key, entry) = match entry_of(&app, &id) {
        Ok(x) => x,
        Err((code, msg)) => return err(code, msg),
    };
    if entry.kind == RoundKind::Group {
        if let Err((code, msg)) = roster_fetch_check(&app, &key, &headers) {
            return err(code, msg);
        }
    }
    let p = match published_off_runtime(&app, key, entry).await {
        Ok(Some(p)) => p,
        Ok(None) => {
            return err(
                StatusCode::NOT_FOUND,
                "this round has no published bundle yet",
            )
        }
        // Logged once, when the verdict was computed.
        Err(_) => return err(StatusCode::CONFLICT, "the published round does not verify"),
    };
    // Keyed by content, file and file generation: a re-published round with
    // a new adapter never meets the old bytes, and a deleted or replaced file
    // is never answered from the cache.
    let want = p.adapter_sha256;
    // One cold read at a time; the owned guard lives as long as the blocking
    // read, so a cancelled request does not let another read start beside it.
    let fetch = |guard: Option<tokio::sync::OwnedMutexGuard<()>>| {
        let (app, path) = (Arc::clone(&app), p.adapter_path.clone());
        async move {
            tokio::task::spawn_blocking(move || {
                let held = guard;
                load_adapter(&app, &want, &path, held.is_some())
            })
            .await
            .map_err(|e| AdapterMiss::Unreadable(std::io::Error::other(e.to_string())))
            .and_then(|r| r)
        }
    };
    let got = match fetch(None).await {
        Ok(None) => {
            let guard = Arc::clone(&app.adapter_load).lock_owned().await;
            fetch(Some(guard)).await
        }
        other => other,
    };
    let bytes = match got {
        Ok(Some(b)) => b,
        Ok(None) => {
            return err(
                StatusCode::CONFLICT,
                "the published round has no readable adapter",
            )
        }
        Err(AdapterMiss::Unreadable(e)) => {
            tracing::warn!(round = %entry.round_id, error = %e, "merged adapter unreadable");
            return err(
                StatusCode::CONFLICT,
                "the published round has no readable adapter",
            );
        }
        Err(AdapterMiss::Mismatch) => {
            tracing::warn!(round = %entry.round_id, "merged adapter does not hash to the bundle");
            return err(
                StatusCode::CONFLICT,
                "the merged adapter does not match its bundle",
            );
        }
    };
    let mut r = Response::new(Body::from(bytes));
    let h = r.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    for (name, value) in [
        (ADAPTER_SHA_HEADER, hex::encode(p.adapter_sha256)),
        (RECORD_DIGEST_HEADER, hex0x(&p.record_digest)),
    ] {
        if let Ok(v) = HeaderValue::from_str(&value) {
            h.insert(name, v);
        }
    }
    r
}

/// How long after its last change a file's stamp is trusted for caching (the racy-stamp rule, as
/// git uses for its index): file times come from a coarse clock, one kernel tick on Linux, so two
/// same-size in-place writes inside one tick leave the same stamp. A file changed within this
/// grace of the moment it was stamped is served after a full check but never cached.
pub const DEFAULT_RACY_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

fn new_app(
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
    chain_id: u64,
) -> Shared {
    new_app_with_grace(coord, catalog, signer, rounds, chain_id, DEFAULT_RACY_GRACE)
}

fn new_app_with_grace(
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
    chain_id: u64,
    racy_grace: std::time::Duration,
) -> Shared {
    Arc::new(CatalogApp {
        chain_id,
        racy_grace,
        coord,
        catalog,
        signer,
        rounds,
        verdicts: Mutex::new(BTreeMap::new()),
        verify_load: Arc::new(tokio::sync::Mutex::new(())),
        verifications: std::sync::atomic::AtomicU64::new(0),
        adapters: Mutex::new(Vec::new()),
        adapter_load: Arc::new(tokio::sync::Mutex::new(())),
    })
}

/// The catalogue routes, to be merged into the coordinator's router. The
/// adapter route exists only when `rounds` (the published rounds directory) is
/// configured.
pub fn catalog_router(
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
    chain_id: u64,
) -> Router {
    let with_adapter = rounds.is_some();
    let app = new_app(coord, catalog, signer, rounds, chain_id);
    let mut r = Router::new()
        .route("/v1/rounds", get(list))
        .route("/v1/rounds/:id", get(detail));
    if with_adapter {
        r = r.route("/v1/rounds/:id/adapter", get(adapter));
    }
    r.with_state(app)
}

#[cfg(test)]
mod tests {
    include!("fl_catalog_tests.rs");
}

#[cfg(test)]
mod hybrid_tests {
    include!("fl_catalog_hybrid_tests.rs");
}
