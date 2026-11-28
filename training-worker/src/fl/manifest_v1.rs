//! Dataset input in managed mode: one version of a member's dataset, exported by citrate-core.
//!
//! citrate-core keeps a member's datasets sealed in its own store (`fl_datasets.rs`). For a
//! round the member consented to, core writes exactly one version into the worker's dataset
//! mount, in plaintext, owner-only, and deletes it when the round ends or consent is withdrawn
//! (L8-WP07). The mount holds one of two layouts, never both and never anything else:
//!
//! ```text
//! <mount>/manifest.json     the version's manifest: the exact bytes manifestHash covers
//! <mount>/rows.jsonl        the version's rows, one {"source","data"} object per line
//! ```
//!
//! or
//!
//! ```text
//! <mount>/trajectories.jsonl   a verified trajectory export (data class `hermes-conversations`)
//! ```
//!
//! The manifest is `citrate.dataset.manifest.v1` (core `fl_datasets.rs` `MANIFEST_SCHEMA`). It is
//! mirrored here field for field, in core's field order, so that a manifest has one form only:
//! the bytes must re-serialize to themselves, as core requires on its own read. What this module
//! checks before a trainer sees a byte:
//!
//! - the manifest parses strictly (unknown or duplicate fields are refused) and is canonical;
//! - its schema, dataset id, version, data class and hashes are well formed;
//! - the rows file hashes (SHA-256) to the manifest's `contentHash`;
//! - every row parses, names a source the manifest lists, and the count equals `rows`.
//!
//! Shared test vectors live in `tests/fixtures/fl/manifest-v1/`; core commits the same vector,
//! so a schema change on either side fails a test on both.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{keccak, sha256, B32};

/// The manifest schema id; a manifest with any other value is refused.
pub const MANIFEST_SCHEMA: &str = "citrate.dataset.manifest.v1";
/// The manifest file inside the mount.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The rows file inside the mount.
pub const ROWS_FILE: &str = "rows.jsonl";
/// The trajectory export file inside the mount.
pub const TRAJECTORIES_FILE: &str = "trajectories.jsonl";
/// The data class of a verified trajectory export: core's one allowed class for verified Hermes
/// conversations (`src/fl/workerTerms.ts` `ALLOWED_DATA_CLASSES`).
pub const TRAJECTORY_DATA_CLASS: &str = "hermes-conversations";
/// The largest manifest read. Core allows 10,000 source records of a few hundred bytes each.
pub const MAX_MANIFEST_BYTES: u64 = 8 << 20;

/// What a mount holds, by layout.
pub const FORMAT_MANIFEST_V1: &str = MANIFEST_SCHEMA;
/// The trajectory-export layout.
pub const FORMAT_TRAJECTORY_EXPORT: &str = "citrate-agent-trajectory";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceKind {
    Folder,
    Conversations,
    Web,
    Licensed,
    ConnectedAgent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RobotsVerdict {
    Allowed,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TosClass {
    Allowlisted,
    MemberApproved,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LicenseBasis {
    Found,
    MemberAttested,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LicenseRecord {
    pub id: Option<String>,
    pub basis: LicenseBasis,
    pub evidence: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceRecord {
    pub id: String,
    pub kind: SourceKind,
    pub locator: String,
    pub fetched_at_ms: u64,
    pub content_sha256: String,
    pub license: LicenseRecord,
    pub robots: RobotsVerdict,
    pub tos_class: TosClass,
    pub consent_ref: String,
    pub collector_version: String,
    pub untrusted: bool,
    pub rows: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrivacyLabel {
    Private,
    Public,
    Members,
    Group,
    IndexOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PiiScanRecord {
    pub scanner: String,
    pub scanned_at_ms: u64,
    pub content_hash: String,
    pub pass: bool,
    pub counts: BTreeMap<String, u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DerivedOp {
    pub op: String,
    pub detail: String,
    pub removed: u32,
    pub changed: u32,
    pub added: u32,
}

/// One version's manifest, in core's field order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub dataset: String,
    pub name: String,
    pub data_class: String,
    pub version: u32,
    pub prev: String,
    pub created_at_ms: u64,
    pub privacy_label: PrivacyLabel,
    pub contains_personal_data: bool,
    pub license: Option<String>,
    pub sources: Vec<SourceRecord>,
    pub rows: u32,
    pub content_hash: String,
    pub pii_scan: Option<PiiScanRecord>,
    pub derived_by: Vec<DerivedOp>,
    pub consent: Vec<String>,
    pub untrusted: bool,
    pub published_prev: Option<String>,
    pub written_by: String,
}

/// One row: the source it came from and its data.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    source: String,
    #[allow(dead_code)]
    data: serde_json::Value,
}

/// A version that passed every check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedVersion {
    pub dataset: String,
    pub version: u32,
    pub data_class: String,
    pub rows: u32,
    /// SHA-256 of the rows file, equal to the manifest's `contentHash`.
    pub content_hash: B32,
    /// `keccak256` of the manifest bytes (DatasetRegistry's `manifestHash`).
    pub manifest_hash: B32,
}

/// `0x` + 64 lowercase hex, as core writes every hash.
pub fn is_hash(s: &str) -> bool {
    s.len() == 66
        && s.starts_with("0x")
        && s[2..]
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A dataset id core mints: `ds-` + 16 lowercase hex.
pub fn valid_dataset_id(id: &str) -> bool {
    id.len() == 19
        && id.starts_with("ds-")
        && id[3..]
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A data class: 1 to 48 of `[a-z0-9-]`, not starting or ending with `-` (core's rule).
pub fn valid_data_class(c: &str) -> bool {
    !c.is_empty()
        && c.len() <= 48
        && !c.starts_with('-')
        && !c.ends_with('-')
        && c.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Parse a manifest strictly and check it is in its one canonical form.
pub fn parse_manifest(bytes: &[u8]) -> Result<Manifest, String> {
    let m: Manifest = serde_json::from_slice(bytes)
        .map_err(|e| format!("the manifest does not parse as {MANIFEST_SCHEMA}: {e}"))?;
    let again = serde_json::to_vec(&m).map_err(|e| e.to_string())?;
    if again != bytes {
        return Err("the manifest is not in its one canonical form".into());
    }
    if m.schema != MANIFEST_SCHEMA {
        return Err(format!(
            "the manifest schema is {:?}, not {MANIFEST_SCHEMA}",
            m.schema
        ));
    }
    if !valid_dataset_id(&m.dataset) {
        return Err(format!("the manifest names dataset {:?}", m.dataset));
    }
    if m.version == 0 {
        return Err("the manifest's version is 0".into());
    }
    if !valid_data_class(&m.data_class) {
        return Err(format!("the manifest's data class {:?}", m.data_class));
    }
    if !is_hash(&m.prev) || !is_hash(&m.content_hash) {
        return Err("the manifest's prev or contentHash is not a 0x hash".into());
    }
    Ok(m)
}

/// Verify one exported version: the manifest, then the rows against it.
pub fn verify(manifest_bytes: &[u8], rows: &[u8]) -> Result<VerifiedVersion, String> {
    let m = parse_manifest(manifest_bytes)?;
    let content = sha256(rows);
    if super::hex0x(&content) != m.content_hash {
        return Err(format!(
            "the rows do not match the manifest's contentHash (rows hash to {}, the manifest \
             names {})",
            super::hex0x(&content),
            m.content_hash
        ));
    }
    let text = std::str::from_utf8(rows).map_err(|_| "the rows are not UTF-8".to_string())?;
    let mut n: u64 = 0;
    for (i, line) in text.split_terminator('\n').enumerate() {
        let row: Row = serde_json::from_str(line)
            .map_err(|e| format!("row {}: not a dataset row: {e}", i + 1))?;
        if !m.sources.iter().any(|s| s.id == row.source) {
            return Err(format!(
                "row {}: source {:?} is not in the manifest",
                i + 1,
                row.source
            ));
        }
        n += 1;
    }
    if n != u64::from(m.rows) {
        return Err(format!(
            "the rows file has {n} rows, the manifest names {}",
            m.rows
        ));
    }
    if n == 0 {
        return Err("the version has no rows".into());
    }
    Ok(VerifiedVersion {
        dataset: m.dataset,
        version: m.version,
        data_class: m.data_class,
        rows: m.rows,
        content_hash: content,
        manifest_hash: keccak(&[manifest_bytes]),
    })
}

#[cfg(test)]
mod tests {
    include!("manifest_v1_tests.rs");
}
