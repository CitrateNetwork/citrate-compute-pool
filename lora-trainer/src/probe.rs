//! Can this machine train this round's model? The probe answers from the files, not from a
//! guess.
//!
//! It reads the GGUF headers of the base model and the start adapter (no tensor data, so a
//! 4.6 GB base model costs a few megabytes of header) and checks, in order:
//!
//! 1. the base model is a model, not an adapter, and names its architecture as a short
//!    identifier (it is repeated in the reason the member sees);
//! 2. the start adapter is a llama.cpp LoRA adapter for the same architecture;
//! 3. every adapter tensor is a `.lora_a` or `.lora_b` matrix the worker can read (F32, F16 or
//!    BF16, two dimensions), and they pair up;
//! 4. every pair targets a tensor of the base model with the shapes llama.cpp's adapter loader
//!    requires (`src/llama-adapter.cpp` at b10909): for a weight `W`, `W.ne[0] == a.ne[0]`,
//!    `W.ne[1] == b.ne[1]` and `a.ne[1] == b.ne[0]`; for `token_embd.weight`,
//!    `W.ne[0] == b.ne[1]` and `W.ne[1] == a.ne[1]`, with `a.ne[0] == b.ne[0]`. The embedding
//!    rule applies to any name ending in `token_embd.weight` (Gemma 4's `per_layer_token_embd`
//!    too), as llama.cpp's `str_endswith` does. An adapter that passes has the shapes
//!    `llama-server --lora` accepts on that base model;
//! 5. this build has a training engine for the architecture.
//!
//! Steps 1-4 failing is an input error ([`ProbeError`]): the round or the device handed the
//! trainer the wrong files. Step 5 is the [`Verdict`]. This build has no engine for any
//! architecture (ADR-L8-WP23), so its verdict is always [`Verdict::NoEngine`] and its reason
//! begins with [`CANNOT_TRAIN_YET`], the words Train together shows the member.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::contract::ProbeInputs;
use crate::gguf::{
    read_header_path, Gguf, GgufError, TensorInfo, Value, GGML_TYPE_BF16, GGML_TYPE_F16,
    GGML_TYPE_F32,
};

/// The member-facing words when this machine cannot train the round's model.
pub const CANNOT_TRAIN_YET: &str = "This computer can't train this round's model yet";

const TOKEN_EMBD: &str = "token_embd.weight";
/// Longest architecture name the probe repeats (llama.cpp's are a few characters).
const MAX_ARCH_LEN: usize = 32;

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
    // The name reaches the member's screen in the reason; hold it to a short identifier.
    if !is_short_identifier(arch) {
        return bad(format!(
            "the base model's general.architecture is not a short identifier (a-z, 0-9, _ . -, at \
             most {MAX_ARCH_LEN} characters)"
        ));
    }
    if base.is_lora_adapter() {
        return bad("the base model is a LoRA adapter, not a model".into());
    }
    if !adapter.is_lora_adapter() {
        return bad(
            "the start adapter is not a LoRA adapter (general.type must be \"adapter\" and \
             adapter.type \"lora\")"
                .into(),
        );
    }
    let adapter_arch = adapter.get("general.architecture").and_then(Value::as_str);
    if adapter_arch != Some(arch) {
        // Repeated only when it is a short identifier too: the adapter's header is as untrusted
        // as the base model's, and this message reaches stderr and the worker's error.
        let named = match adapter_arch {
            None => "no architecture",
            Some(a) if is_short_identifier(a) => a,
            Some(_) => "an architecture that is not a short identifier",
        };
        return bad(format!(
            "the start adapter is for {named}, the base model is {arch}"
        ));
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
        if !matches!(t.ggml_type, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16) {
            return bad(format!(
                "adapter tensor {:?} has type {}; only F32, F16 and BF16 adapters can be trained",
                t.name, t.ggml_type
            ));
        }
        if t.dims.len() != 2 {
            return bad(format!(
                "adapter tensor {:?} has {} dimensions, a LoRA matrix has 2",
                t.name,
                t.dims.len()
            ));
        }
        // Header only, but the data must be there: the worker's `Adapter::load` refuses a
        // truncated file, so the probe must not call one layout-compatible.
        adapter.tensor_range(t).map_err(ProbeError::Adapter)?;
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
        let (a, b) = match pair {
            (Some(a), Some(b)) => (*a, *b),
            (None, _) => return bad(format!("the LoRA pair for {target:?} has no lora_a")),
            (_, None) => return bad(format!("the LoRA pair for {target:?} has no lora_b")),
        };
        let Some(w) = base.tensor(target) else {
            return bad(format!("{target:?} is not a tensor of the base model"));
        };
        if w.dims.len() != 2 {
            return bad(format!(
                "{target:?} has {} dimensions in the base model; LoRA adapts matrices",
                w.dims.len()
            ));
        }
        let shapes_fit = if target.ends_with(TOKEN_EMBD) {
            w.dims[0] == b.dims[1] && w.dims[1] == a.dims[1] && a.dims[0] == b.dims[0]
        } else {
            w.dims[0] == a.dims[0] && w.dims[1] == b.dims[1] && a.dims[1] == b.dims[0]
        };
        if !shapes_fit {
            return bad(format!(
                "the LoRA pair for {target:?} (lora_a {:?}, lora_b {:?}) does not fit the base \
                 model's {:?}",
                a.dims, b.dims, w.dims
            ));
        }
    }
    Ok((arch.to_string(), pairs.len()))
}

/// `a-z`, `0-9`, `_ . -`, 1 to [`MAX_ARCH_LEN`] characters: safe to repeat to the member.
fn is_short_identifier(s: &str) -> bool {
    let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || "_.-".contains(c);
    !s.is_empty() && s.len() <= MAX_ARCH_LEN && s.chars().all(plain)
}

#[cfg(test)]
mod tests {
    include!("probe_tests.rs");
}
