//! The `CITRATE_LORA_*` contract between the device worker and the trainer.
//!
//! The worker (`citrate-training-worker`, `fl::trainer::CommandTrainer`) starts the trainer
//! with its inputs as environment variables, never on a command line:
//!
//! | Variable | Meaning |
//! |---|---|
//! | `CITRATE_LORA_BASE_MODEL` | base model GGUF (SHA-256 verified by the worker) |
//! | `CITRATE_LORA_START_ADAPTER` | adapter to start from (SHA-256 verified by the worker) |
//! | `CITRATE_LORA_DATASET` | verified trajectory export, JSONL |
//! | `CITRATE_LORA_OUT` | where the trained adapter must be written |
//! | `CITRATE_LORA_ROUND_ID` | the round, `0x` and 64 hex digits (a seed source) |
//!
//! Reading is strict. Every path must be absolute; the three inputs must be files; the output's
//! directory must exist; the round id must be exactly 32 bytes of hex. Any `CITRATE_TRAINING_*`
//! variable (the worker's key, its keystore passphrase or path) in the trainer's environment is
//! refused by name, never by value: the worker withholds them, so seeing one means the trainer
//! was started some other way, and it does not run with key material beside it.
//!
//! The functions take the environment as a list of pairs rather than reading the process
//! environment, so the caller decides what is read and tests need no global state.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub const ENV_BASE_MODEL: &str = "CITRATE_LORA_BASE_MODEL";
pub const ENV_START_ADAPTER: &str = "CITRATE_LORA_START_ADAPTER";
pub const ENV_DATASET: &str = "CITRATE_LORA_DATASET";
pub const ENV_OUT: &str = "CITRATE_LORA_OUT";
pub const ENV_ROUND_ID: &str = "CITRATE_LORA_ROUND_ID";
/// Prefix of the worker's own variables; none may reach the trainer.
pub const WORKER_ENV_PREFIX: &str = "CITRATE_TRAINING_";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ContractError {
    #[error("{0} is not set")]
    Missing(&'static str),
    #[error("{0} is empty")]
    Empty(&'static str),
    #[error("{var} must be an absolute path, got {path}")]
    NotAbsolute { var: &'static str, path: String },
    #[error("{var} names {path}, which is not a readable file: {detail}")]
    NotAFile {
        var: &'static str,
        path: String,
        detail: String,
    },
    #[error("{var} names {path}, whose directory does not exist")]
    NoOutputDir { var: &'static str, path: String },
    #[error("{ENV_ROUND_ID} must be 0x and 64 hex digits, got {0:?}")]
    BadRoundId(String),
    #[error(
        "{0} is set in the trainer's environment; the worker never passes its own variables to \
         the trainer, so this trainer will not run beside them"
    )]
    WorkerEnvPresent(String),
}

/// The inputs a probe needs: the base model and the start adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeInputs {
    pub base_model: PathBuf,
    pub start_adapter: PathBuf,
}

/// Every input of one training run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainInputs {
    pub base_model: PathBuf,
    pub start_adapter: PathBuf,
    pub dataset: PathBuf,
    pub out: PathBuf,
    pub round_id: [u8; 32],
}

impl TrainInputs {
    pub fn probe_inputs(&self) -> ProbeInputs {
        ProbeInputs {
            base_model: self.base_model.clone(),
            start_adapter: self.start_adapter.clone(),
        }
    }
}

/// The inputs of a probe: the base model and the start adapter, both files.
pub fn probe_inputs<I>(vars: I) -> Result<ProbeInputs, ContractError>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let env = Env::read(vars)?;
    Ok(ProbeInputs {
        base_model: env.file(ENV_BASE_MODEL)?,
        start_adapter: env.file(ENV_START_ADAPTER)?,
    })
}

/// The inputs of a training run: all five variables.
pub fn train_inputs<I>(vars: I) -> Result<TrainInputs, ContractError>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let env = Env::read(vars)?;
    let base_model = env.file(ENV_BASE_MODEL)?;
    let start_adapter = env.file(ENV_START_ADAPTER)?;
    let dataset = env.file(ENV_DATASET)?;
    let out = env.path(ENV_OUT)?;
    let dir_ok = out
        .parent()
        .is_some_and(|d| !d.as_os_str().is_empty() && d.is_dir());
    if !dir_ok {
        return Err(ContractError::NoOutputDir {
            var: ENV_OUT,
            path: out.display().to_string(),
        });
    }
    let round_id = parse_round_id(&env.value(ENV_ROUND_ID)?.to_string_lossy())?;
    Ok(TrainInputs {
        base_model,
        start_adapter,
        dataset,
        out,
        round_id,
    })
}

/// `0x` and exactly 64 hex digits, either case.
pub fn parse_round_id(s: &str) -> Result<[u8; 32], ContractError> {
    let bad = || ContractError::BadRoundId(s.to_string());
    let hex = s.strip_prefix("0x").ok_or_else(bad)?;
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(out)
}

/// The `CITRATE_LORA_*` variables, after the worker-variable check.
struct Env {
    vars: Vec<(String, OsString)>,
}

impl Env {
    fn read<I>(vars: I) -> Result<Self, ContractError>
    where
        I: IntoIterator<Item = (OsString, OsString)>,
    {
        let mut kept = Vec::new();
        for (name, value) in vars {
            // A name that is not UTF-8 cannot be one of ours, nor the worker's.
            let Some(name) = name.to_str() else { continue };
            if name.starts_with(WORKER_ENV_PREFIX) {
                return Err(ContractError::WorkerEnvPresent(name.to_string()));
            }
            if name.starts_with("CITRATE_LORA_") {
                kept.push((name.to_string(), value));
            }
        }
        Ok(Self { vars: kept })
    }

    fn value(&self, var: &'static str) -> Result<&OsString, ContractError> {
        let v = self
            .vars
            .iter()
            .find(|(n, _)| n == var)
            .map(|(_, v)| v)
            .ok_or(ContractError::Missing(var))?;
        if v.to_string_lossy().trim().is_empty() {
            return Err(ContractError::Empty(var));
        }
        Ok(v)
    }

    fn path(&self, var: &'static str) -> Result<PathBuf, ContractError> {
        let p = PathBuf::from(self.value(var)?);
        if !p.is_absolute() {
            return Err(ContractError::NotAbsolute {
                var,
                path: p.display().to_string(),
            });
        }
        Ok(p)
    }

    fn file(&self, var: &'static str) -> Result<PathBuf, ContractError> {
        let p = self.path(var)?;
        check_file(var, &p)?;
        Ok(p)
    }
}

fn check_file(var: &'static str, p: &Path) -> Result<(), ContractError> {
    let not_a_file = |detail: String| ContractError::NotAFile {
        var,
        path: p.display().to_string(),
        detail,
    };
    let meta = std::fs::metadata(p).map_err(|e| not_a_file(e.to_string()))?;
    if !meta.is_file() {
        return Err(not_a_file("not a regular file".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    include!("contract_tests.rs");
}
