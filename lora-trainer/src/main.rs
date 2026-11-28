//! `citrate-lora-trainer`: the trainer program the device worker runs (L8-WP23).
//!
//! ```text
//! citrate-lora-trainer            train: inputs from CITRATE_LORA_*, see `contract`
//! citrate-lora-trainer --probe    print one JSON report: can this machine train this model?
//! ```
//!
//! Exit codes:
//!
//! | Code | Meaning |
//! |---|---|
//! | 0 | `--probe` printed its report (which may say the machine cannot train) |
//! | 2 | usage error, or the inputs break the contract or the adapter layout; reason on stderr |
//! | 3 | training was asked for and this machine cannot train this model; reason on stderr, no adapter written |
//!
//! This build has no training engine (ADR-L8-WP23), so a training run always ends with code 3
//! and the probe's reason. The worker reports that as the trainer's failure and declines the
//! job; it never sees an adapter that was not trained.

use std::process::ExitCode;

use citrate_lora_trainer::{contract, probe};

const EXIT_INPUT: u8 = 2;
const EXIT_CANNOT_TRAIN: u8 = 3;
const USAGE: &str = "usage: citrate-lora-trainer [--probe]\n\
    Inputs come from CITRATE_LORA_BASE_MODEL, CITRATE_LORA_START_ADAPTER, CITRATE_LORA_DATASET,\n\
    CITRATE_LORA_OUT and CITRATE_LORA_ROUND_ID (--probe reads only the first two).";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => train(),
        [flag] if flag == "--probe" => run_probe(),
        _ => fail(EXIT_INPUT, USAGE),
    }
}

fn fail(code: u8, msg: &str) -> ExitCode {
    eprintln!("citrate-lora-trainer: {msg}");
    ExitCode::from(code)
}

fn run_probe() -> ExitCode {
    let inputs = match contract::probe_inputs(std::env::vars_os()) {
        Ok(i) => i,
        Err(e) => return fail(EXIT_INPUT, &e.to_string()),
    };
    let report = match probe::probe(&inputs) {
        Ok(r) => r,
        Err(e) => return fail(EXIT_INPUT, &e.to_string()),
    };
    match serde_json::to_string(&report) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => fail(EXIT_INPUT, &format!("could not encode the report: {e}")),
    }
}

fn train() -> ExitCode {
    let inputs = match contract::train_inputs(std::env::vars_os()) {
        Ok(i) => i,
        Err(e) => return fail(EXIT_INPUT, &e.to_string()),
    };
    let report = match probe::probe(&inputs.probe_inputs()) {
        Ok(r) => r,
        Err(e) => return fail(EXIT_INPUT, &e.to_string()),
    };
    // Exhaustive on purpose: the engine work package that adds a trainable verdict must add
    // the training arm here, beside it.
    let verdict = probe::verdict(&report.architecture);
    match &verdict {
        probe::Verdict::NoEngine { .. } => fail(EXIT_CANNOT_TRAIN, &verdict.reason()),
    }
}
