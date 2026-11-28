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
//! **Signatures.** The catalogue and the detail are signed by the operator key:
//! `sig` is EIP-191 (`personal_sign`) over `keccak256(canonical JSON of the
//! body without sig)`, 65 bytes `r ‖ s ‖ v` with `v` 27 or 28, `0x` hex.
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
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use citrate_training_worker::fl::round::LoraDeltaPayload;
use citrate_training_worker::fl::{hex0x, keccak, sha256, B32};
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

fn valid_data_class(d: &str) -> bool {
    (1..=64).contains(&d.len())
        && d.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

impl Catalog {
    /// Join the round file with the `lora_delta` jobs in `state`. Refuses
    /// (rather than skips) anything it cannot stand behind, so a bad round file
    /// stops the boot instead of publishing a partial or wrong catalogue.
    pub fn build(metas: &[RoundMeta], state: &State) -> Result<Self, CatalogError> {
        let mut entries = BTreeMap::new();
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
                return Err(bad("dataClass must be 1 to 64 of a-z, 0-9 and -"));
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
            let mut found: Option<(LoraDeltaPayload, u64)> = None;
            for rec in state.jobs.values() {
                let Ok(p) = serde_json::from_value::<LoraDeltaPayload>(rec.spec.payload.clone())
                else {
                    continue;
                };
                if p.round_id != id || p.validate().is_err() {
                    continue;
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
                },
            );
        }
        Ok(Self { entries })
    }

    pub fn get(&self, id: &B32) -> Option<&RoundCatalogEntry> {
        self.entries.get(id)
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
    let inner = keccak(&[canonical_json(body)?.as_bytes()]);
    Ok(keccak(&[EIP191_PREFIX, &inner]))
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
}

impl OperatorSigner {
    /// The key must be the one the operator declared, so a wrong keystore on
    /// the host refuses the boot instead of signing as an unknown address.
    pub fn new(wallet: Wallet, declared: H160) -> Result<Self, String> {
        wallet.verify_address(declared).map_err(|e| e.to_string())?;
        Ok(Self { wallet })
    }

    pub fn address(&self) -> H160 {
        self.wallet.address()
    }

    /// `body` plus its `sig`.
    pub fn sign(&self, mut body: Value) -> Result<Value, String> {
        let d = envelope_digest(&body)?;
        let mut sig = self
            .wallet
            .sign_digest_recoverable(&d)
            .map_err(|e| e.to_string())?;
        sig[64] += 27;
        body.as_object_mut()
            .ok_or("the body is not an object")?
            .insert("sig".into(), Value::String(hex0x(&sig)));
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
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
    /// Bundle verdicts by round, valid while the bundle file's stamp is
    /// unchanged, so a GET flood re-reads nothing and logs a bad bundle once.
    verdicts: Mutex<BTreeMap<B32, (Stamp, Verdict)>>,
    /// Verified adapters by SHA-256, at most [`ADAPTER_CACHE_BYTES`].
    adapters: Mutex<Vec<(B32, Bytes)>>,
    /// One cold adapter read at a time, so concurrent first requests do not
    /// each hold a copy of the file.
    adapter_load: tokio::sync::Mutex<()>,
}

/// A file's length and modification time.
type Stamp = (u64, Option<std::time::SystemTime>);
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

/// The verified publication of `e`, from the verdict cache while the bundle
/// file is unchanged. `Ok(None)`: not published (or no rounds directory).
async fn published_off_runtime(
    app: &Shared,
    key: B32,
    e: &RoundCatalogEntry,
) -> Result<Option<Published>, String> {
    let Some(rounds) = app.rounds.clone() else {
        return Ok(None);
    };
    let (app, e) = (Arc::clone(app), e.clone());
    tokio::task::spawn_blocking(move || {
        let path = round_dir(&rounds, &key).join("bundle.json");
        let stamp: Stamp = match std::fs::metadata(&path) {
            Ok(m) => (m.len(), m.modified().ok()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                app.verdicts.lock().remove(&key);
                return Ok(None);
            }
            Err(err) => return Err(format!("bundle unreadable: {err}")),
        };
        if let Some((s, v)) = app.verdicts.lock().get(&key) {
            if *s == stamp {
                return v.clone().map(Some);
            }
        }
        let v = match load_published(&rounds, &e) {
            Ok(None) => return Ok(None),
            Ok(Some(p)) => Ok(p),
            Err(err) => {
                tracing::warn!(round = %e.round_id, error = %err, "published bundle does not verify");
                Err(err)
            }
        };
        app.verdicts.lock().insert(key, (stamp, v.clone()));
        v.map(Some)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn cached_adapter(app: &CatalogApp, sha: &B32) -> Option<Bytes> {
    app.adapters
        .lock()
        .iter()
        .find(|(k, _)| k == sha)
        .map(|(_, b)| b.clone())
}

fn cache_adapter(app: &CatalogApp, sha: B32, b: &Bytes) {
    if b.len() > ADAPTER_CACHE_BYTES {
        return;
    }
    let mut cache = app.adapters.lock();
    while cache.iter().map(|(_, x)| x.len()).sum::<usize>() + b.len() > ADAPTER_CACHE_BYTES {
        cache.remove(0);
    }
    cache.push((sha, b.clone()));
}

async fn list(AxumState(app): AxumState<Shared>) -> Response {
    let rounds: Vec<&RoundCatalogEntry> = app.catalog.entries();
    signed(
        &app,
        serde_json::json!({"v": CATALOG_VERSION, "rounds": rounds, "issuedAt": unix_now()}),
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
        serde_json::json!({"v": CATALOG_VERSION, "round": entry, "counts": counts, "issuedAt": now}),
    )
}

async fn adapter(AxumState(app): AxumState<Shared>, UrlPath(id): UrlPath<String>) -> Response {
    let (key, entry) = match entry_of(&app, &id) {
        Ok(x) => x,
        Err((code, msg)) => return err(code, msg),
    };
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
    // Keyed by content: a re-published round with a new adapter never meets
    // the old bytes.
    let want = p.adapter_sha256;
    let bytes = match cached_adapter(&app, &want) {
        Some(b) => b,
        None => {
            let _one = app.adapter_load.lock().await;
            match cached_adapter(&app, &want) {
                Some(b) => b,
                None => {
                    let path = p.adapter_path.clone();
                    let read =
                        tokio::task::spawn_blocking(move || read_capped(&path, MAX_ADAPTER_BYTES))
                            .await
                            .map_err(|e| std::io::Error::other(e.to_string()))
                            .and_then(|r| r);
                    let raw = match read {
                        Ok(b) => b,
                        Err(e) => {
                            tracing::warn!(round = %entry.round_id, error = %e, "merged adapter unreadable");
                            return err(
                                StatusCode::CONFLICT,
                                "the published round has no readable adapter",
                            );
                        }
                    };
                    if sha256(&raw) != want {
                        tracing::warn!(round = %entry.round_id, "merged adapter does not hash to the bundle");
                        return err(
                            StatusCode::CONFLICT,
                            "the merged adapter does not match its bundle",
                        );
                    }
                    let b = Bytes::from(raw);
                    cache_adapter(&app, want, &b);
                    b
                }
            }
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

/// The catalogue routes, to be merged into the coordinator's router. The
/// adapter route exists only when `rounds` (the published rounds directory) is
/// configured.
pub fn catalog_router(
    coord: Arc<Coordinator>,
    catalog: Arc<Catalog>,
    signer: Arc<OperatorSigner>,
    rounds: Option<PathBuf>,
) -> Router {
    let with_adapter = rounds.is_some();
    let app = Arc::new(CatalogApp {
        coord,
        catalog,
        signer,
        rounds,
        verdicts: Mutex::new(BTreeMap::new()),
        adapters: Mutex::new(Vec::new()),
        adapter_load: tokio::sync::Mutex::new(()),
    });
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
