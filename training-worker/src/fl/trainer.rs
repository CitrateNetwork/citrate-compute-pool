//! The LoRA trainer seam.
//!
//! Training a LoRA on a GGUF base model is not something this crate does
//! itself: the device runs whatever trainer its operator installed (a PEFT
//! script on a CUDA box, an MLX script on Apple silicon) as an external program.
//! The worker's job is to hand it verified inputs and to verify what comes back.
//!
//! The program is configured by the operator (`CITRATE_LORA_TRAINER`), never by
//! the job: a coordinator cannot make a member's machine run a program of its
//! choosing. Inputs are passed as environment variables, not interpolated into
//! a command line, so no path or value can be read as a flag or a shell word:
//!
//! | Variable | Meaning |
//! |---|---|
//! | `CITRATE_LORA_BASE_MODEL` | base model GGUF (SHA-256 verified) |
//! | `CITRATE_LORA_START_ADAPTER` | adapter to start from (SHA-256 verified) |
//! | `CITRATE_LORA_DATASET` | the dataset, JSONL: a verified trajectory export, or in managed mode the rows of one core dataset version |
//! | `CITRATE_LORA_DATASET_FORMAT` | `citrate-agent-trajectory` or `citrate.dataset.manifest.v1` (rows are `{"source","data"}`) |
//! | `CITRATE_LORA_OUT` | where the trained adapter must be written |
//! | `CITRATE_LORA_ROUND_ID` | the round, `0x` hex (a seed source) |
//!
//! Every path is passed absolute, resolved against the worker's working directory: the
//! operator-mode store defaults to the relative `./fl`, and the bundled trainer
//! (`citrate-lora-trainer`) refuses a relative path.
//!
//! No `CITRATE_TRAINING_*` variable (the worker key, its keystore passphrase or path) reaches the
//! program, nor `CITRATE_FL_MANAGED_CONFIG` (which names the consent and events files). The program must write a GGUF LoRA adapter with the same tensors as the start
//! adapter to `CITRATE_LORA_OUT` and exit 0 within the timeout.

use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct TrainRequest {
    pub base_model: PathBuf,
    pub start_adapter: PathBuf,
    pub dataset: PathBuf,
    /// What `dataset` is (`CITRATE_LORA_DATASET_FORMAT`).
    pub dataset_format: String,
    pub out: PathBuf,
    pub round_id_hex: String,
}

#[derive(Debug, thiserror::Error)]
pub enum TrainError {
    #[error("could not start the trainer {program}: {source}")]
    Spawn {
        program: String,
        source: std::io::Error,
    },
    #[error("the trainer ran past its {0:?} timeout and was stopped")]
    Timeout(Duration),
    #[error("the trainer exited with {status}; stderr tail: {stderr}")]
    Failed { status: String, stderr: String },
    #[error("the trainer exited 0 but wrote no adapter at {0}")]
    NoOutput(PathBuf),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Something that turns a start adapter and a dataset into a trained adapter.
#[async_trait::async_trait]
pub trait LoraTrainer: Send + Sync {
    /// Provenance string recorded in the signed result.
    fn id(&self) -> String;
    async fn train(&self, req: &TrainRequest) -> Result<(), TrainError>;
}

/// Runs the operator's trainer program.
#[derive(Debug, Clone)]
pub struct CommandTrainer {
    program: PathBuf,
    timeout: Duration,
    /// SHA-256 of the program file at configuration time, for provenance.
    program_sha256: String,
}

/// Default ceiling on one training run (placeholder, pending owner sign-off).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(6 * 3600);
const STDERR_TAIL: usize = 2048;
/// Prefix of the worker's own configuration variables, its key among them; none reach the trainer.
const WORKER_ENV_PREFIX: &str = "CITRATE_TRAINING_";
/// The managed-mode config variable; it names the consent and events files, so it is withheld too.
pub const MANAGED_CONFIG_ENV: &str = "CITRATE_FL_MANAGED_CONFIG";

impl CommandTrainer {
    pub fn new(program: impl Into<PathBuf>, timeout: Duration) -> std::io::Result<Self> {
        let program = program.into();
        let meta = std::fs::metadata(&program)?;
        if !meta.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} is not a file", program.display()),
            ));
        }
        let program_sha256 = hex::encode(super::sha256_file(&program)?);
        Ok(Self {
            program,
            timeout,
            program_sha256,
        })
    }

    /// From `CITRATE_LORA_TRAINER` (and `CITRATE_LORA_TRAINER_TIMEOUT_SECS`).
    /// `Ok(None)` when no trainer is configured: the device then declines
    /// federated LoRA work with that reason.
    pub fn from_env() -> std::io::Result<Option<Self>> {
        let Ok(p) = std::env::var("CITRATE_LORA_TRAINER") else {
            return Ok(None);
        };
        if p.trim().is_empty() {
            return Ok(None);
        }
        let timeout = match std::env::var("CITRATE_LORA_TRAINER_TIMEOUT_SECS") {
            Ok(s) => Duration::from_secs(s.trim().parse().map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("CITRATE_LORA_TRAINER_TIMEOUT_SECS={s:?}: {e}"),
                )
            })?),
            Err(_) => DEFAULT_TIMEOUT,
        };
        Self::new(PathBuf::from(p.trim()), timeout).map(Some)
    }

    pub fn program(&self) -> &Path {
        &self.program
    }
}

#[async_trait::async_trait]
impl LoraTrainer for CommandTrainer {
    fn id(&self) -> String {
        let name = self
            .program
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        format!("{name}@sha256:{}", self.program_sha256)
    }

    async fn train(&self, req: &TrainRequest) -> Result<(), TrainError> {
        if req.out.exists() {
            std::fs::remove_file(&req.out)?;
        }
        let mut cmd = tokio::process::Command::new(&self.program);
        cmd.env(
            "CITRATE_LORA_BASE_MODEL",
            std::path::absolute(&req.base_model)?,
        )
        .env(
            "CITRATE_LORA_START_ADAPTER",
            std::path::absolute(&req.start_adapter)?,
        )
        .env("CITRATE_LORA_DATASET", std::path::absolute(&req.dataset)?)
        .env("CITRATE_LORA_DATASET_FORMAT", &req.dataset_format)
        .env("CITRATE_LORA_OUT", std::path::absolute(&req.out)?)
        .env("CITRATE_LORA_ROUND_ID", &req.round_id_hex)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
        // The trainer never sees the worker's key material, nor where it lives: every
        // `CITRATE_TRAINING_*` variable (key, keystore passphrase, keystore path, ...) is withheld.
        for (name, _) in std::env::vars_os() {
            if name
                .to_str()
                .is_some_and(|n| n.starts_with(WORKER_ENV_PREFIX) || n == MANAGED_CONFIG_ENV)
            {
                cmd.env_remove(&name);
            }
        }
        let child = cmd.spawn().map_err(|source| TrainError::Spawn {
            program: self.program.display().to_string(),
            source,
        })?;
        let out = match tokio::time::timeout(self.timeout, child.wait_with_output()).await {
            Ok(r) => r?,
            Err(_) => return Err(TrainError::Timeout(self.timeout)),
        };
        if !out.status.success() {
            let s = String::from_utf8_lossy(&out.stderr);
            let tail: String = s
                .chars()
                .rev()
                .take(STDERR_TAIL)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            return Err(TrainError::Failed {
                status: out.status.to_string(),
                stderr: tail,
            });
        }
        if !req.out.is_file() {
            return Err(TrainError::NoOutput(req.out.clone()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stand-in trainer script, written by a `/bin/sh` child that exits before the script
    /// runs. Written from this process, the script's write descriptor would be inherited by any
    /// child another test thread forks during the write, and running the script while that
    /// descriptor is open fails with ETXTBSY (the flake core #1086 fixed the same way).
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        std::fs::create_dir_all(dir).expect("dir");
        let p = dir.join(name);
        let status = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                "printf '%s' \"$1\" > \"$2\" && chmod 755 \"$2\"",
                "sh",
            ])
            .arg(format!("#!/bin/sh\n{body}\n"))
            .arg(&p)
            .status()
            .expect("sh");
        assert!(status.success(), "writing {} failed", p.display());
        p
    }

    fn req(dir: &Path) -> TrainRequest {
        TrainRequest {
            base_model: dir.join("base.gguf"),
            start_adapter: dir.join("start.gguf"),
            dataset: dir.join("data.jsonl"),
            dataset_format: "citrate-agent-trajectory".into(),
            out: dir.join("out.gguf"),
            round_id_hex: "0xabc".into(),
        }
    }

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("fl-trainer-{tag}-{}", std::process::id()))
    }

    #[tokio::test]
    async fn inputs_arrive_as_environment_and_the_output_is_checked() {
        let dir = tmp("env");
        let p = script(
            &dir,
            "t.sh",
            "printf '%s|%s|%s|%s' \"$CITRATE_LORA_BASE_MODEL\" \"$CITRATE_LORA_START_ADAPTER\" \
             \"$CITRATE_LORA_DATASET\" \"$CITRATE_LORA_ROUND_ID\" > \"$CITRATE_LORA_OUT\"",
        );
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        let r = req(&dir);
        t.train(&r).await.expect("train");
        let got = std::fs::read_to_string(&r.out).expect("out");
        assert_eq!(
            got,
            format!(
                "{}|{}|{}|0xabc",
                r.base_model.display(),
                r.start_adapter.display(),
                r.dataset.display()
            )
        );
        assert!(t.id().starts_with("t.sh@sha256:"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn relative_store_paths_reach_the_trainer_absolute() {
        // Operator mode defaults the store to `./fl`, so the runner's paths can be relative.
        let dir = tmp("rel");
        let p = script(
            &dir,
            "t.sh",
            "printf '%s|%s|%s' \"$CITRATE_LORA_BASE_MODEL\" \"$CITRATE_LORA_START_ADAPTER\" \
             \"$CITRATE_LORA_DATASET\" > \"$CITRATE_LORA_OUT\"",
        );
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        let mut r = req(&dir);
        r.base_model = PathBuf::from("fl/models/base.gguf");
        r.start_adapter = PathBuf::from("./fl/adapters/start.gguf");
        r.dataset = PathBuf::from("fl/data.jsonl");
        t.train(&r).await.expect("train");
        let got = std::fs::read_to_string(&r.out).expect("out");
        let cwd = std::env::current_dir().expect("cwd");
        let want = [
            cwd.join("fl/models/base.gguf"),
            cwd.join("fl/adapters/start.gguf"),
            cwd.join("fl/data.jsonl"),
        ];
        let got: Vec<PathBuf> = got.split('|').map(PathBuf::from).collect();
        assert_eq!(got, want);
        assert!(got.iter().all(|p| p.is_absolute()));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_failing_trainer_reports_its_stderr() {
        let dir = tmp("fail");
        let p = script(&dir, "t.sh", "echo 'out of memory' >&2; exit 3");
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        match t.train(&req(&dir)).await {
            Err(TrainError::Failed { stderr, .. }) => assert!(stderr.contains("out of memory")),
            other => panic!("expected Failed, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn exiting_zero_without_an_adapter_is_a_failure() {
        let dir = tmp("noout");
        let p = script(&dir, "t.sh", "exit 0");
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        let got = t.train(&req(&dir)).await;
        assert!(matches!(got, Err(TrainError::NoOutput(_))), "{got:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_stale_output_from_an_earlier_run_does_not_count() {
        let dir = tmp("stale");
        let p = script(&dir, "t.sh", "exit 0");
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        let r = req(&dir);
        std::fs::write(&r.out, b"old").expect("stale");
        let got = t.train(&r).await;
        assert!(matches!(got, Err(TrainError::NoOutput(_))), "{got:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_hung_trainer_is_stopped_at_the_timeout() {
        let dir = tmp("hang");
        let p = script(&dir, "t.sh", "sleep 30");
        let t = CommandTrainer::new(&p, Duration::from_millis(300)).expect("trainer");
        let got = t.train(&req(&dir)).await;
        assert!(matches!(got, Err(TrainError::Timeout(_))), "{got:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The trainer is the operator's program, but it still never learns where the worker's key
    /// lives: every `CITRATE_TRAINING_*` variable (the key, the keystore passphrase and the
    /// keystore path among them) is withheld from it.
    #[test]
    fn the_trainer_sees_no_worker_key_variable_at_all() {
        let _env = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tmp("scrub");
        let p = script(
            &dir,
            "t.sh",
            "printf '%s|%s' \"${CITRATE_TRAINING_KEYSTORE_PATH:-unset}\" \
             \"${CITRATE_TRAINING_FL_CANARY:-unset}\" > \"$CITRATE_LORA_OUT\"",
        );
        std::env::set_var("CITRATE_TRAINING_KEYSTORE_PATH", "/canary/keystore.json");
        std::env::set_var("CITRATE_TRAINING_FL_CANARY", "visible");
        let t = CommandTrainer::new(&p, Duration::from_secs(30)).expect("trainer");
        let r = req(&dir);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let ran = rt.block_on(t.train(&r));
        std::env::remove_var("CITRATE_TRAINING_KEYSTORE_PATH");
        std::env::remove_var("CITRATE_TRAINING_FL_CANARY");
        ran.expect("train");
        assert_eq!(std::fs::read_to_string(&r.out).expect("out"), "unset|unset");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_missing_program_is_a_configuration_error() {
        assert!(CommandTrainer::new("/nonexistent/trainer", DEFAULT_TIMEOUT).is_err());
    }
}
