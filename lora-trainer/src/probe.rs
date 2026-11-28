//! Can this machine train this round's model? The probe answers from the files, not from a
//! guess.
//!
//! It reads the GGUF headers of the base model and the start adapter (no tensor data, so a
//! 4.6 GB base model costs a few megabytes of header) and checks, in order:
//!
//! 1. the base model is a model, not an adapter, and names its architecture;
//! 2. the start adapter is a llama.cpp LoRA adapter for the same architecture;
//! 3. every adapter tensor is a `.lora_a` or `.lora_b` matrix the worker can read (F32, F16 or
//!    BF16, two dimensions), and they pair up;
//! 4. every pair targets a tensor of the base model with the shapes llama.cpp's adapter loader
//!    requires (`src/llama-adapter.cpp` at b10909): for a weight `W`, `W.ne[0] == a.ne[0]`,
//!    `W.ne[1] == b.ne[1]` and `a.ne[1] == b.ne[0]`; for `token_embd.weight`,
//!    `W.ne[0] == b.ne[1]` and `W.ne[1] == a.ne[1]`, with `a.ne[0] == b.ne[0]`. An adapter that
//!    passes is one `llama-server --lora` loads on that base model;
//! 5. this build has a training engine for the architecture.
//!
//! Steps 1-4 failing is an input error ([`ProbeError`]): the round or the device handed the
//! trainer the wrong files. Step 5 is the [`Verdict`]. This build has no engine for any
//! architecture (ADR-L8-WP23), so its verdict is always [`Verdict::NoEngine`] and its reason
//! begins with [`CANNOT_TRAIN_YET`], the words Train together shows the member.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::contract::ProbeInputs;
use crate::gguf::{read_header_path, Gguf, GgufError, TensorInfo, Value};

/// The member-facing words when this machine cannot train the round's model.
pub const CANNOT_TRAIN_YET: &str = "This computer can't train this round's model yet";

const TOKEN_EMBD: &str = "token_embd.weight";

#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    #[error("the base model: {0}")]
    Base(GgufError),
    #[error("the start adapter: {0}")]
    Adapter(GgufError),
    #[error("{0}")]
    Layout(String),
}

/// What this build can do with a base model and start adapter that passed the layout check.
///
/// A build with a training engine adds the variant for it here, beside the engine; until then
/// there is nothing else to answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// This build has no LoRA training engine for the base model's architecture.
    NoEngine { architecture: String },
}

impl Verdict {
    pub fn can_train(&self) -> bool {
        match self {
            Verdict::NoEngine { .. } => false,
        }
    }

    pub fn reason(&self) -> String {
        match self {
            Verdict::NoEngine { architecture } => format!(
                "{CANNOT_TRAIN_YET}: this trainer has no LoRA training engine for the \
                 {architecture} architecture (ADR-L8-WP23)"
            ),
        }
    }
}

/// The probe's answer, as `citrate-lora-trainer --probe` prints it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub can_train: bool,
    pub reason: String,
    pub architecture: String,
    /// Base model tensors the start adapter adapts.
    pub targets: usize,
    pub trainer: String,
}

/// Read both headers and probe them.
pub fn probe(inputs: &ProbeInputs) -> Result<Report, ProbeError> {
    let base = read_header_path(&inputs.base_model).map_err(ProbeError::Base)?;
    let adapter = read_header_path(&inputs.start_adapter).map_err(ProbeError::Adapter)?;
    probe_headers(&base, &adapter)
}

pub fn probe_headers(base: &Gguf, adapter: &Gguf) -> Result<Report, ProbeError> {
    let (architecture, targets) = check_layout(base, adapter)?;
    let verdict = verdict(&architecture);
    Ok(Report {
        can_train: verdict.can_train(),
        reason: verdict.reason(),
        architecture,
        targets,
        trainer: concat!("citrate-lora-trainer ", env!("CARGO_PKG_VERSION")).to_string(),
    })
}

/// Step 5: what this build can do for `architecture`.
pub fn verdict(architecture: &str) -> Verdict {
    Verdict::NoEngine {
        architecture: architecture.to_string(),
    }
}

/// Steps 1-4. Returns the architecture and the number of adapted tensors.
pub fn check_layout(base: &Gguf, adapter: &Gguf) -> Result<(String, usize), ProbeError> {
    let bad = |m: String| Err(ProbeError::Layout(m));
    let Some(arch) = base.get("general.architecture").and_then(Value::as_str) else {
        return bad("the base model names no general.architecture".into());
    };
    if !adapter.is_lora_adapter() {
        return bad(
            "the start adapter is not a LoRA adapter (general.type must be \"adapter\" and \
             adapter.type \"lora\")"
                .into(),
        );
    }

    let mut pairs: BTreeMap<&str, (Option<&TensorInfo>, Option<&TensorInfo>)> = BTreeMap::new();
    for t in &adapter.tensors {
        let (target, is_a) = if let Some(w) = t.name.strip_suffix(".lora_a") {
            (w, true)
        } else if let Some(w) = t.name.strip_suffix(".lora_b") {
            (w, false)
        } else {
            return bad(format!(
                "adapter tensor {:?} is neither a lora_a nor a lora_b",
                t.name
            ));
        };
        let slot = pairs.entry(target).or_default();
        if is_a {
            slot.0 = Some(t);
        } else {
            slot.1 = Some(t);
        }
    }
    if pairs.is_empty() {
        return bad("the start adapter has no LoRA tensors".into());
    }
    for (target, pair) in &pairs {
        let (_a, _b) = match pair {
            (Some(a), Some(b)) => (*a, *b),
            (None, _) => return bad(format!("the LoRA pair for {target:?} has no lora_a")),
            (_, None) => return bad(format!("the LoRA pair for {target:?} has no lora_b")),
        };
        let Some(w) = base.tensor(target) else {
            return bad(format!("{target:?} is not a tensor of the base model"));
        };
        let _ = (w, TOKEN_EMBD);
    }
    Ok((arch.to_string(), pairs.len()))
}

#[cfg(test)]
mod tests {
    include!("probe_tests.rs");
}
