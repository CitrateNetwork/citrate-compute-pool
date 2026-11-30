//! Managed mode: the device worker as citrate-core runs it (L8-WP22).
//!
//! In operator mode (the `coop_worker.rs` header) a member configures the worker through
//! environment variables. In managed mode citrate-core does: it writes one config file and
//! starts the worker with `CITRATE_FL_MANAGED_CONFIG` naming it, inside the `fl-worker` sandbox.
//! The file is `<app data>/fl-worker/config.json`:
//!
//! ```json
//! {"v":1,"coordinatorUrl":"https://…","consentFile":"/…/fl_consent.json",
//!  "datasetMount":"/…/fl-worker/mount","store":"/…/fl-worker/store",
//!  "eventsFile":"/…/fl-worker/events.jsonl","trainer":"/…/lora-trainer","maxHoursPerDay":4}
//! ```
//!
//! It is parsed strictly: an unknown, missing or repeated field, another version, a coordinator
//! URL that is not `https` (plain `http` only to a loopback proxy), carries a user name,
//! password, query or fragment, a relative path or one with `..`, or a dataset mount that
//! overlaps another path, is refused with the reason, and the worker does not start. So is any
//! operator-mode variable set beside it: one source of settings, never a mix.
//!
//! What the worker does differently in managed mode:
//!
//! - step 7 of the runner reads the dataset mount ([`super::manifest_v1`]) and requires the job's
//!   data class;
//! - every step is appended to the events file ([`crate::events::WorkerEventLog`]), which core
//!   reads for `fl_worker_events`;
//! - SIGTERM stops it at once: a job in flight is dropped (its trainer killed), nothing is
//!   submitted, the lease is left for the coordinator to reassign, and a `stopped` event names it;
//! - one training run is bounded by `maxHoursPerDay` (and the trainer's default ceiling).
//!
//! The signing key still comes from the keystore variables (`CITRATE_TRAINING_KEYSTORE_*`), which
//! the trainer never sees.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

use super::hex0x;
use super::round::{LoraDeltaResult, TASK_LORA_DELTA};
use super::runner::{DatasetKind, DeviceConfig, LoraDeltaRunner};
use super::trainer::{CommandTrainer, LoraTrainer, DEFAULT_TIMEOUT};
use crate::coordinator_client::{CoordinatorClient, PollStep};
use crate::coordinator_protocol::JobSpec;
use crate::events::{WorkerEventKind, WorkerEventLog};
use crate::wallet::Wallet;

pub use super::trainer::MANAGED_CONFIG_ENV;

/// The config version this worker reads.
pub const MANAGED_CONFIG_VERSION: u32 = 1;
/// The largest config file read.
pub const MAX_CONFIG_BYTES: u64 = 64 * 1024;

/// Operator-mode variables. None may be set beside a managed config.
pub const OPERATOR_ENV: &[&str] = &[
    "CITRATE_COORDINATOR_URL",
    "CITRATE_FL_DATASET",
    "CITRATE_FL_CONSENT_FILE",
    "CITRATE_FL_STORE",
    "CITRATE_LORA_TRAINER",
    "CITRATE_LORA_TRAINER_TIMEOUT_SECS",
];

/// `<app data>/fl-worker/config.json`, as core writes it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ManagedConfig {
    pub v: u32,
    pub coordinator_url: String,
    pub consent_file: PathBuf,
    pub dataset_mount: PathBuf,
    pub store: PathBuf,
    pub events_file: PathBuf,
    pub trainer: PathBuf,
    pub max_hours_per_day: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum ManagedConfigError {
    #[error("the managed config could not be read at {path}: {detail}")]
    Read { path: String, detail: String },
    #[error("the managed config is larger than {MAX_CONFIG_BYTES} bytes")]
    TooLarge,
    #[error("the managed config does not parse: {0}")]
    Parse(String),
    #[error(
        "the managed config is version {0}; this worker reads version {MANAGED_CONFIG_VERSION}"
    )]
    Version(u32),
    #[error("coordinatorUrl: {0}")]
    Url(String),
    #[error("{field}: {detail}")]
    Path { field: &'static str, detail: String },
    #[error("maxHoursPerDay {0} must be 1 to 24")]
    Hours(u32),
}

fn check_url(raw: &str) -> Result<(), ManagedConfigError> {
    let bad = |d: &str| ManagedConfigError::Url(d.to_string());
    if raw.is_empty() || raw.trim() != raw {
        return Err(bad("empty, or has surrounding spaces"));
    }
    let u = reqwest::Url::parse(raw).map_err(|e| bad(&format!("{raw:?} is not a URL: {e}")))?;
    let host = u.host_str().ok_or_else(|| bad("names no host"))?;
    let loopback = matches!(host, "localhost" | "127.0.0.1" | "[::1]");
    match u.scheme() {
        "https" => {}
        "http" if loopback => {}
        "http" => {
            return Err(bad(
                "plain http is allowed only to a loopback proxy; use https",
            ))
        }
        s => return Err(bad(&format!("scheme {s:?} is not https"))),
    }
    if !u.username().is_empty() || u.password().is_some() {
        return Err(bad("carries a user name or password"));
    }
    if u.query().is_some() || u.fragment().is_some() {
        return Err(bad("carries a query or fragment"));
    }
    Ok(())
}

fn check_path(field: &'static str, p: &Path) -> Result<(), ManagedConfigError> {
    let bad = |d: &str| ManagedConfigError::Path {
        field,
        detail: d.to_string(),
    };
    if p.as_os_str().is_empty() {
        return Err(bad("is empty"));
    }
    if !p.is_absolute() {
        return Err(bad(&format!("{} is not an absolute path", p.display())));
    }
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(bad(&format!("{} contains ..", p.display())));
    }
    Ok(())
}

impl ManagedConfig {
    /// Parse and check a config. Every refusal names the field and the reason.
    pub fn parse(bytes: &[u8]) -> Result<Self, ManagedConfigError> {
        if bytes.len() as u64 > MAX_CONFIG_BYTES {
            return Err(ManagedConfigError::TooLarge);
        }
        let c: Self =
            serde_json::from_slice(bytes).map_err(|e| ManagedConfigError::Parse(e.to_string()))?;
        if c.v != MANAGED_CONFIG_VERSION {
            return Err(ManagedConfigError::Version(c.v));
        }
        check_url(&c.coordinator_url)?;
        let paths: [(&'static str, &Path); 5] = [
            ("consentFile", &c.consent_file),
            ("datasetMount", &c.dataset_mount),
            ("store", &c.store),
            ("eventsFile", &c.events_file),
            ("trainer", &c.trainer),
        ];
        for (field, p) in paths {
            check_path(field, p)?;
        }
        // The worker appends to the events file; it must never be the consent file or the
        // trainer, which it only reads.
        for (i, &(field, p)) in paths.iter().enumerate() {
            if let Some(&(other, _)) = paths[i + 1..].iter().find(|&&(_, q)| q == p) {
                return Err(ManagedConfigError::Path {
                    field,
                    detail: format!("{} is also {other}", p.display()),
                });
            }
        }
        // The mount holds the one dataset version and nothing else; no other path may be in it,
        // and it may not be in the store the worker writes to.
        for (field, p) in [
            ("consentFile", &c.consent_file),
            ("store", &c.store),
            ("eventsFile", &c.events_file),
            ("trainer", &c.trainer),
        ] {
            if p.starts_with(&c.dataset_mount) || c.dataset_mount.starts_with(p) {
                return Err(ManagedConfigError::Path {
                    field,
                    detail: format!(
                        "{} overlaps the dataset mount {}",
                        p.display(),
                        c.dataset_mount.display()
                    ),
                });
            }
        }
        if !(1..=24).contains(&c.max_hours_per_day) {
            return Err(ManagedConfigError::Hours(c.max_hours_per_day));
        }
        Ok(c)
    }

    /// Read and parse the config file at `path`.
    pub fn load(path: &Path) -> Result<Self, ManagedConfigError> {
        let read = |e: std::io::Error| ManagedConfigError::Read {
            path: path.display().to_string(),
            detail: e.to_string(),
        };
        let meta = std::fs::metadata(path).map_err(read)?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ManagedConfigError::TooLarge);
        }
        Self::parse(&std::fs::read(path).map_err(read)?)
    }

    /// The runner's device configuration: the store, the consent file and the dataset mount.
    pub fn device(&self) -> DeviceConfig {
        DeviceConfig {
            store: self.store.clone(),
            dataset: self.dataset_mount.clone(),
            dataset_kind: DatasetKind::Mount,
            consent_file: Some(self.consent_file.clone()),
        }
    }

    /// One training run's ceiling: `maxHoursPerDay`, and never more than the default.
    pub fn trainer_timeout(&self) -> Duration {
        Duration::from_secs(u64::from(self.max_hours_per_day) * 3600).min(DEFAULT_TIMEOUT)
    }
}

/// The operator-mode variables set in this environment (`present` says whether one is set).
pub fn operator_env_conflicts(present: impl Fn(&str) -> bool) -> Vec<&'static str> {
    OPERATOR_ENV
        .iter()
        .copied()
        .filter(|k| present(k))
        .collect()
}

/// The managed worker: runs `lora_delta` jobs and writes each step to the events file.
pub struct ManagedWorker {
    runner: Option<LoraDeltaRunner>,
    unavailable: String,
    uploader: CoordinatorClient,
    events: Arc<WorkerEventLog>,
    /// The lease in flight and its round, for the steps that name only the job.
    current: parking_lot::Mutex<Option<(String, Option<String>)>>,
    stop_recorded: std::sync::atomic::AtomicBool,
    /// SEC6-11: local paths replaced by a label in every event detail (core reads the events
    /// file into the app): the dataset mount and the worker store.
    private_paths: Vec<(String, &'static str)>,
}

fn round_of(job: &JobSpec) -> Option<String> {
    (job.payload.get("task").and_then(|t| t.as_str()) == Some(TASK_LORA_DELTA))
        .then(|| job.payload.get("round_id").and_then(|r| r.as_str()))
        .flatten()
        .map(str::to_string)
}

impl ManagedWorker {
    pub fn new(cfg: &ManagedConfig, wallet: Wallet, events: Arc<WorkerEventLog>) -> Self {
        let uploader = CoordinatorClient::new(&cfg.coordinator_url, wallet.clone());
        let (runner, unavailable) = match CommandTrainer::new(&cfg.trainer, cfg.trainer_timeout()) {
            Ok(t) => {
                let t: Box<dyn LoraTrainer> = Box::new(t);
                (
                    Some(LoraDeltaRunner::new(cfg.device(), Some(t), wallet)),
                    String::new(),
                )
            }
            Err(e) => (
                None,
                format!(
                    "the training program at {} is unusable: {e}",
                    cfg.trainer.display()
                ),
            ),
        };
        Self {
            runner,
            unavailable,
            uploader,
            events,
            current: parking_lot::Mutex::new(None),
            stop_recorded: std::sync::atomic::AtomicBool::new(false),
            private_paths: [
                (&cfg.dataset_mount, "<dataset mount>"),
                (&cfg.store, "<worker store>"),
            ]
            .into_iter()
            .map(|(p, label)| (p.display().to_string(), label))
            .filter(|(p, _)| !p.is_empty())
            .collect(),
        }
    }

    /// `detail` with every private path replaced by its label (SEC6-11).
    fn scrub(&self, detail: &str) -> String {
        self.private_paths
            .iter()
            .fold(detail.to_string(), |d, (p, label)| {
                d.replace(p.as_str(), label)
            })
    }

    fn emit(
        &self,
        kind: WorkerEventKind,
        round: Option<String>,
        detail: &str,
        lease: Option<&str>,
        delta: Option<String>,
    ) {
        let detail = self.scrub(detail);
        if let Err(e) = self.events.emit(kind, round, &detail, lease, delta) {
            tracing::warn!(error = %e, events = %self.events.path().display(), "could not write a worker event");
        }
    }

    fn current(&self) -> (Option<String>, Option<String>) {
        match self.current.lock().clone() {
            Some((lease, round)) => (Some(lease), round),
            None => (None, None),
        }
    }

    /// After a successful registration.
    pub fn registered(&self, detail: &str) {
        self.emit(WorkerEventKind::Registered, None, detail, None, None);
    }

    /// Run one job. Only federated LoRA rounds run in managed mode.
    pub async fn run(&self, job: JobSpec) -> anyhow::Result<String> {
        if !LoraDeltaRunner::handles(&job) {
            anyhow::bail!(
                "declining job {}: a managed worker takes part in federated LoRA rounds only",
                job.id
            );
        }
        let Some(runner) = &self.runner else {
            anyhow::bail!("declining job {}: {}", job.id, self.unavailable);
        };
        let out = runner.run(&job).await?;
        self.emit(
            WorkerEventKind::Trained,
            Some(hex0x(&out.result.round_id)),
            &format!(
                "trained on {} examples in {:.0} s",
                out.result.examples, out.result.seconds
            ),
            Some(job.id.0.as_str()),
            Some(hex0x(&out.artifact_sha256)),
        );
        // Upload first: a result whose artifact the coordinator does not hold cannot be
        // aggregated, so submitting it would only waste the lease.
        self.uploader
            .upload_fl_delta(&job.id, &out.artifact_sha256, out.artifact)
            .await?;
        runner.mark_contributed(&out.result.round_id)?;
        Ok(out.result_json)
    }

    /// Record one poll-loop step.
    pub fn observe(&self, step: PollStep<'_>) {
        match step {
            PollStep::Leased(job) => {
                let round = round_of(job);
                *self.current.lock() = Some((job.id.0.clone(), round.clone()));
                self.emit(
                    WorkerEventKind::Leased,
                    round,
                    "leased a job from the coordinator",
                    Some(job.id.0.as_str()),
                    None,
                );
            }
            PollStep::Submitted { job, payload } => {
                let (_, round) = self.current();
                let delta = serde_json::from_str::<LoraDeltaResult>(payload)
                    .ok()
                    .map(|r| hex0x(&r.delta_sha256));
                self.emit(
                    WorkerEventKind::Submitted,
                    round,
                    "submitted the signed delta",
                    Some(job.0.as_str()),
                    delta,
                );
                *self.current.lock() = None;
            }
            PollStep::SubmitFailed { job, error } => {
                let (_, round) = self.current();
                self.emit(
                    WorkerEventKind::Rejected,
                    round,
                    &format!("the coordinator refused the result: {error}"),
                    Some(job.0.as_str()),
                    None,
                );
                *self.current.lock() = None;
            }
            PollStep::Failed { job, error } => {
                let (_, round) = self.current();
                self.emit(
                    WorkerEventKind::Declined,
                    round,
                    &format!("{error:#}"),
                    Some(job.0.as_str()),
                    None,
                );
                *self.current.lock() = None;
            }
            PollStep::Abandoned(job) => {
                let (_, round) = self.current();
                self.stopped_with(
                    round,
                    "stopped; the lease is left for the coordinator to reassign",
                    Some(job.0.as_str()),
                );
                *self.current.lock() = None;
            }
        }
    }

    fn stopped_with(&self, round: Option<String>, detail: &str, lease: Option<&str>) {
        self.stop_recorded
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.emit(WorkerEventKind::Stopped, round, detail, lease, None);
    }

    /// When the worker exits: one `stopped` event, unless a stop mid-job already wrote it.
    pub fn stopped(&self, detail: &str) {
        if !self.stop_recorded.load(std::sync::atomic::Ordering::SeqCst) {
            self.stopped_with(None, detail, None);
        }
    }
}

#[cfg(test)]
mod tests {
    include!("managed_tests.rs");
}
