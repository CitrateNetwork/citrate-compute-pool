//! The worker's client for the training coordinator.
//!
//! This is what turns a member's machine from a thing that *can* train into a
//! thing that *does*: register once, then poll for work, run it, return a signed
//! result, repeat.
//!
//! ## No credentials
//!
//! There is nothing to configure but a URL and the keystore the worker already
//! loads. Every request proves who is asking by signing a domain-separated digest
//! from [`crate::coordinator_protocol`], and the coordinator recovers the address.
//! A member never receives, stores or rotates an API key, which matters when the
//! members are volunteers rather than an ops team.
//!
//! ## Failure is the normal case
//!
//! A volunteer machine is on domestic wifi, behind a router that reboots, running
//! next to a game. So:
//!
//!   * **204 is not an error.** Having nothing to do is the steady state of a
//!     fleet with more machines than queued work.
//!   * **Network failures back off and retry rather than exiting.** A worker that
//!     dies when the coordinator restarts is a worker a member has to babysit,
//!     and they will not.
//!   * **Backoff is bounded and deterministic** (no jitter, no RNG) so it is
//!     testable, and resets the moment work arrives.
//!
//! ## Heartbeats
//!
//! A lease lives only `LEASE_RENEW_WINDOW_SECS` unless renewed (PBA-L3b-001), so
//! while a job runs the poll loop heartbeats it every `HEARTBEAT_INTERVAL_SECS`.
//! `JobSpec::lease_secs` is now the job's hard deadline rather than how long a
//! silent machine keeps the work: a machine switched off mid-job releases it
//! within minutes, not days. A failed heartbeat is logged and retried on the
//! next tick; one miss does not lose the lease.

use std::time::Duration;

use crate::coordinator_protocol::{
    attestation_digest, heartbeat_digest, lease_digest, submission_digest, Attestation,
    HeartbeatRequest, HeartbeatResponse, JobId, JobSpec, LeaseRequest, RegisterResponse,
    SignedSubmission, HEARTBEAT_INTERVAL_SECS,
};
use crate::wallet::Wallet;

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("could not reach the coordinator: {0}")]
    Transport(String),
    #[error("coordinator rejected the request ({status}): {body}")]
    Rejected { status: u16, body: String },
    #[error("could not sign: {0}")]
    Signing(String),
    #[error("unexpected response from the coordinator: {0}")]
    Malformed(String),
    #[error(
        "the coordinator registered a different address ({got}) than this worker signs as \
         ({expected}); the worker and coordinator disagree on the registration format \
         (a coordinator older than this worker?). Upgrade the coordinator."
    )]
    IdentityMismatch { expected: String, got: String },
}

/// Polling cadence. Starts eager and backs off to a cap so an idle fleet does not
/// hammer the coordinator, while a busy one picks work up promptly.
#[derive(Clone, Copy, Debug)]
pub struct Backoff {
    pub initial: Duration,
    pub max: Duration,
}

impl Default for Backoff {
    fn default() -> Self {
        Self {
            initial: Duration::from_secs(5),
            max: Duration::from_secs(300),
        }
    }
}

impl Backoff {
    /// Doubling, capped. Deterministic on purpose — the alternative is jitter,
    /// which would be better for thundering herds and worse for tests, and with a
    /// fleet this size the herd does not exist yet.
    pub fn next(&self, current: Duration) -> Duration {
        std::cmp::min(current.saturating_mul(2), self.max)
    }
}

/// Registration attempts on 429 before giving up.
pub const REGISTER_ATTEMPTS: u32 = 3;

/// A throttled registration: wait this long, then retry.
struct RetryAfter(Duration, ClientError);

pub struct CoordinatorClient {
    base: String,
    http: reqwest::Client,
    wallet: Wallet,
    backoff: Backoff,
    heartbeat_every: Duration,
}

/// Percent-encode everything outside the RFC 3986 unreserved set.
fn url_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

impl CoordinatorClient {
    pub fn new(base_url: impl Into<String>, wallet: Wallet) -> Self {
        Self {
            // Trailing slash would produce `//v1/...`, which some proxies treat
            // as a different path.
            base: base_url.into().trim_end_matches('/').to_string(),
            // CP-B-006: a bare `Client::new()` has NO timeout (a wedged
            // coordinator hangs the poll loop forever) and follows
            // redirects (a 3xx could re-POST a signed body off-gate).
            // Use the redirect-safe, timeout-bounded builder.
            // SEC6-05: member data, so X25519MLKEM768 only (no classical fallback).
            http: crate::outbound::member_data_client(Duration::from_secs(30)),
            wallet,
            backoff: Backoff::default(),
            heartbeat_every: Duration::from_secs(HEARTBEAT_INTERVAL_SECS),
        }
    }

    /// Override the heartbeat cadence (tests; an operator never needs to).
    pub fn with_heartbeat_every(mut self, every: Duration) -> Self {
        self.heartbeat_every = every;
        self
    }

    pub fn with_backoff(mut self, b: Backoff) -> Self {
        self.backoff = b;
        self
    }

    /// The address this worker is known by. Recovered from its own key, so it is
    /// the same identity the coordinator will derive.
    pub fn worker_id(&self) -> ethereum_types::H160 {
        self.wallet.address()
    }

    fn sign(&self, digest: &[u8; 32]) -> Result<Vec<u8>, ClientError> {
        self.wallet
            .sign_digest_recoverable(digest)
            .map(|s| s.to_vec())
            .map_err(|e| ClientError::Signing(e.to_string()))
    }

    async fn post<T: serde::Serialize>(
        &self,
        path: &str,
        body: &T,
    ) -> Result<reqwest::Response, ClientError> {
        self.http
            .post(format!("{}{path}", self.base))
            .json(body)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))
    }

    /// Present a measured probe and be told what this machine may do.
    ///
    /// `probe_json` must be the bytes as produced by nat's `divergence_probe` —
    /// passed through unmodified, because the signature covers them verbatim.
    ///
    /// A `429` (the coordinator asks this key to slow down) is retried up to
    /// [`REGISTER_ATTEMPTS`] times in total, waiting the `Retry-After` it gave
    /// (capped at 60 s, default 1 s); anything else is returned at once.
    pub async fn register(&self, probe_json: &str) -> Result<RegisterResponse, ClientError> {
        let mut attempt = 1;
        loop {
            match self.register_once(probe_json).await {
                Err(RetryAfter(wait, e)) if attempt < REGISTER_ATTEMPTS => {
                    tracing::warn!(?wait, error = %e, "registration throttled; retrying");
                    tokio::time::sleep(wait).await;
                    attempt += 1;
                }
                Err(RetryAfter(_, e)) => return Err(e),
                Ok(r) => return r,
            }
        }
    }

    async fn register_once(
        &self,
        probe_json: &str,
    ) -> Result<Result<RegisterResponse, ClientError>, RetryAfter> {
        match self.register_attempt(probe_json).await {
            Err((Some(wait), e)) => Err(RetryAfter(wait, e)),
            Err((None, e)) => Ok(Err(e)),
            Ok(r) => Ok(Ok(r)),
        }
    }

    async fn register_attempt(
        &self,
        probe_json: &str,
    ) -> Result<RegisterResponse, (Option<Duration>, ClientError)> {
        let plain = |e| (None, e);
        let timestamp = unix_nanos();
        let att = Attestation {
            probe_json: probe_json.to_string(),
            timestamp,
            signature: self
                .sign(&attestation_digest(probe_json, timestamp))
                .map_err(plain)?,
        };
        let res = self.post("/v1/register", &att).await.map_err(plain)?;
        let status = res.status();
        if !status.is_success() {
            let wait = (status == reqwest::StatusCode::TOO_MANY_REQUESTS).then(|| {
                let secs = res
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(1)
                    .min(60);
                Duration::from_secs(secs)
            });
            return Err((
                wait,
                ClientError::Rejected {
                    status: status.as_u16(),
                    body: res.text().await.unwrap_or_default(),
                },
            ));
        }
        let reg = res
            .json::<RegisterResponse>()
            .await
            .map_err(|e| plain(ClientError::Malformed(e.to_string())))?;
        // The coordinator must have registered the address this key signs as;
        // anything else means the two sides disagree on the registration
        // format and every later request would be refused.
        let expected = self.wallet.address();
        let got = hex::decode(reg.worker.trim().trim_start_matches("0x"))
            .ok()
            .filter(|b| b.len() == 20)
            .map(|b| ethereum_types::H160::from_slice(&b));
        if got != Some(expected) {
            return Err(plain(ClientError::IdentityMismatch {
                expected: format!("{expected:?}"),
                got: reg.worker,
            }));
        }
        Ok(reg)
    }

    /// Ask for work. `Ok(None)` means there is none — which is a normal answer,
    /// not a failure.
    pub async fn lease(&self) -> Result<Option<JobSpec>, ClientError> {
        // CP-B-002: bind the request to the current time so a captured lease body
        // is not a forever-replayable bearer credential.
        let timestamp = unix_nanos();
        let req = LeaseRequest {
            timestamp,
            signature: self.sign(&lease_digest(timestamp))?,
        };
        let res = self.post("/v1/lease", &req).await?;
        let status = res.status();
        if status == reqwest::StatusCode::NO_CONTENT {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(ClientError::Rejected {
                status: status.as_u16(),
                body: res.text().await.unwrap_or_default(),
            });
        }
        // A 200 with a null body would mean the coordinator changed its mind about
        // how "nothing" is spelled; treat it as nothing rather than as malformed.
        match res.json::<Option<JobSpec>>().await {
            Ok(j) => Ok(j),
            Err(e) => Err(ClientError::Malformed(e.to_string())),
        }
    }

    /// Keep a leased job's lease alive (PBA-L3b-001). Returns the new expiry
    /// (unix seconds) the coordinator granted.
    pub async fn heartbeat(&self, job: &JobId) -> Result<u64, ClientError> {
        let timestamp = unix_nanos();
        let req = HeartbeatRequest {
            job: job.clone(),
            timestamp,
            signature: self.sign(&heartbeat_digest(job, timestamp))?,
        };
        let res = self.post("/v1/heartbeat", &req).await?;
        let status = res.status();
        if !status.is_success() {
            return Err(ClientError::Rejected {
                status: status.as_u16(),
                body: res.text().await.unwrap_or_default(),
            });
        }
        res.json::<HeartbeatResponse>()
            .await
            .map(|r| r.expires_at)
            .map_err(|e| ClientError::Malformed(e.to_string()))
    }

    /// Return a result, signed so the coordinator can recover who produced it.
    pub async fn submit(&self, job: &JobId, payload: &str) -> Result<(), ClientError> {
        let sub = SignedSubmission {
            job: job.clone(),
            payload: payload.to_string(),
            signature: self.sign(&submission_digest(job, payload))?,
        };
        let res = self.post("/v1/submit", &sub).await?;
        let status = res.status();
        if !status.is_success() {
            return Err(ClientError::Rejected {
                status: status.as_u16(),
                body: res.text().await.unwrap_or_default(),
            });
        }
        Ok(())
    }

    /// Upload a federated LoRA delta artifact for a job this worker holds.
    ///
    /// The coordinator stores it under its SHA-256 only after checking the
    /// signature recovers to the job's leaseholder and the bytes hash to the
    /// address in the path, so a retry of the same bytes is harmless.
    pub async fn upload_fl_delta(
        &self,
        job: &JobId,
        sha256: &[u8; 32],
        bytes: Vec<u8>,
    ) -> Result<(), ClientError> {
        let sig = self.sign(&crate::coordinator_protocol::fl_delta_upload_digest(
            job, sha256,
        ))?;
        let res = self
            .http
            .put(format!(
                "{}/v1/fl/delta/{}?job={}",
                self.base,
                hex::encode(sha256),
                url_component(&job.0)
            ))
            .header(
                crate::coordinator_protocol::FL_DELTA_SIGNATURE_HEADER,
                format!("0x{}", hex::encode(sig)),
            )
            .body(bytes)
            // A delta can be tens of megabytes; the client-wide 30 s budget is
            // for small JSON calls.
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        let status = res.status();
        if !status.is_success() {
            return Err(ClientError::Rejected {
                status: status.as_u16(),
                body: res.text().await.unwrap_or_default(),
            });
        }
        Ok(())
    }

    /// Poll until `should_continue` says otherwise, running each job through
    /// `run`.
    ///
    /// `run` returns the payload to submit. An `Err` from it is logged and the
    /// job is *not* submitted, so the lease expires and the coordinator hands the
    /// work to someone else — which is the correct outcome for a machine that
    /// cannot do it, and is why the coordinator tracks `failed_by`.
    ///
    /// The job runs on a blocking-pool thread, not in this task. Real jobs are
    /// synchronous CPU work (candle training) with no await point, so running
    /// them in the same task as the heartbeat timer would starve the heartbeat
    /// until the job finished and every long job would lose its lease
    /// (PBA-L3b-001 verifier finding). Must be called from a Tokio runtime.
    pub async fn poll_loop<F, Fut>(
        &self,
        run: F,
        should_continue: impl Fn() -> bool,
    ) -> Result<(), ClientError>
    where
        F: FnMut(JobSpec) -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<String>> + Send + 'static,
    {
        // A stop that never fires and an observer that records nothing: exactly the loop
        // operator mode has always run.
        let (_never, stop) = tokio::sync::watch::channel(false);
        self.poll_loop_until(run, should_continue, stop, |_| {})
            .await
    }

    /// [`Self::poll_loop`], plus two things managed mode needs (L8-WP22):
    ///
    /// - `stop`: when it turns `true` (core sent SIGTERM), the loop ends at once. A job in
    ///   flight is dropped on its thread, which kills a trainer child it started, and is never
    ///   submitted: its lease is left for the coordinator to reassign. The loop waits at most
    ///   [`STOP_GRACE`] for the job to let go.
    /// - `observe`: told each step ([`PollStep`]), so the caller can write the events file.
    pub async fn poll_loop_until<F, Fut>(
        &self,
        mut run: F,
        should_continue: impl Fn() -> bool,
        mut stop: tokio::sync::watch::Receiver<bool>,
        observe: impl Fn(PollStep<'_>),
    ) -> Result<(), ClientError>
    where
        F: FnMut(JobSpec) -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<String>> + Send + 'static,
    {
        let mut wait = self.backoff.initial;
        loop {
            let halt = !should_continue() || *stop.borrow();
            if halt {
                break;
            }
            match self.lease().await {
                Ok(Some(job)) => {
                    // Work arrived, so the next idle wait starts eager again.
                    wait = self.backoff.initial;
                    let id = job.id.clone();
                    tracing::info!(job = %id, "leased");
                    observe(PollStep::Leased(&job));
                    // Run the job while heartbeating its lease. The first tick
                    // of `interval` fires immediately; skip it, the lease is
                    // fresh.
                    let (cancel, cancelled) = tokio::sync::watch::channel(false);
                    let work = run_off_the_async_threads(run(job), cancelled);
                    tokio::pin!(work);
                    let mut beat = tokio::time::interval(self.heartbeat_every);
                    beat.tick().await;
                    let outcome = loop {
                        tokio::select! {
                            r = &mut work => break Some(r),
                            _ = beat.tick() => {
                                if let Err(e) = self.heartbeat(&id).await {
                                    tracing::warn!(job = %id, error = %e, "heartbeat failed; will retry");
                                }
                            }
                            _ = stopped(&mut stop) => {
                                let _ = cancel.send(true);
                                if tokio::time::timeout(STOP_GRACE, &mut work).await.is_err() {
                                    tracing::warn!(job = %id, "the job did not stop within the grace period");
                                }
                                break None;
                            }
                        }
                    };
                    match outcome {
                        None => {
                            tracing::info!(job = %id, "stopped mid-job; the lease is left to expire");
                            observe(PollStep::Abandoned(&id));
                            return Ok(());
                        }
                        Some(Ok(payload)) => match self.submit(&id, &payload).await {
                            Ok(()) => {
                                tracing::info!(job = %id, "submitted");
                                observe(PollStep::Submitted {
                                    job: &id,
                                    payload: &payload,
                                });
                            }
                            // Nothing to retry against: the lease is either gone
                            // or was never ours. Let it expire and move on.
                            Err(e) => {
                                tracing::error!(job = %id, error = %e, "submit failed");
                                observe(PollStep::SubmitFailed {
                                    job: &id,
                                    error: &e,
                                });
                            }
                        },
                        Some(Err(e)) => {
                            tracing::error!(job = %id, error = %e, "job failed; letting the lease expire");
                            observe(PollStep::Failed {
                                job: &id,
                                error: &e,
                            });
                        }
                    }
                }
                Ok(None) => {
                    tracing::debug!(?wait, "no work");
                    sleep_unless_stopped(wait, &mut stop).await;
                    wait = self.backoff.next(wait);
                }
                // A coordinator restart or a flaky link must not end the worker.
                Err(e) => {
                    tracing::warn!(error = %e, ?wait, "coordinator unreachable; will retry");
                    sleep_unless_stopped(wait, &mut stop).await;
                    wait = self.backoff.next(wait);
                }
            }
        }
        Ok(())
    }
}

/// How long a stopped poll loop waits for an in-flight job to let go.
pub const STOP_GRACE: Duration = Duration::from_secs(10);

/// One step of [`CoordinatorClient::poll_loop_until`].
#[derive(Debug)]
pub enum PollStep<'a> {
    /// A job was leased and is about to run.
    Leased(&'a JobSpec),
    /// The job's result was submitted.
    Submitted { job: &'a JobId, payload: &'a str },
    /// The coordinator refused the result.
    SubmitFailed {
        job: &'a JobId,
        error: &'a ClientError,
    },
    /// The job declined or failed; it was not submitted.
    Failed {
        job: &'a JobId,
        error: &'a anyhow::Error,
    },
    /// The loop was stopped mid-job; nothing was submitted.
    Abandoned(&'a JobId),
}

/// Resolves once `stop` is `true`; never, if its sender is gone without that.
async fn stopped(stop: &mut tokio::sync::watch::Receiver<bool>) {
    let sender_gone = stop.wait_for(|s| *s).await.is_err();
    if sender_gone {
        std::future::pending::<()>().await;
    }
}

async fn sleep_unless_stopped(wait: Duration, stop: &mut tokio::sync::watch::Receiver<bool>) {
    tokio::select! {
        _ = tokio::time::sleep(wait) => {}
        _ = stopped(stop) => {}
    }
}

/// Drive `fut` to completion on a blocking-pool thread, so a job that blocks
/// its thread (synchronous training) cannot starve the caller's task. The
/// future still has the runtime's timers and I/O through the handle. A panic
/// in the job becomes an `Err`, so the lease simply lapses.
///
/// When `cancel` turns `true`, the job's future is dropped on that thread at its next await
/// point (a trainer child it started is killed on drop) and this returns an `Err`.
async fn run_off_the_async_threads<Fut>(
    fut: Fut,
    mut cancel: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<String>
where
    Fut: std::future::Future<Output = anyhow::Result<String>> + Send + 'static,
{
    let handle = tokio::runtime::Handle::current();
    let job = async move {
        tokio::select! {
            r = fut => r,
            _ = stopped(&mut cancel) => Err(anyhow::anyhow!("stopped before the job finished")),
        }
    };
    match tokio::task::spawn_blocking(move || handle.block_on(job)).await {
        Ok(r) => r,
        Err(e) => Err(anyhow::anyhow!("job task failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    include!("coordinator_client_tests.rs");
}
