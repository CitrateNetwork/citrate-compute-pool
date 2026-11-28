use super::*;
use std::ffi::OsString;

const ROUND: &str = "0x00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "lora-trainer-contract-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        for f in ["base.gguf", "start.gguf", "data.jsonl"] {
            std::fs::write(dir.join(f), b"x").expect("write");
        }
        Self { dir }
    }

    fn vars(&self) -> Vec<(OsString, OsString)> {
        let p = |f: &str| self.dir.join(f).into_os_string();
        vec![
            (ENV_BASE_MODEL.into(), p("base.gguf")),
            (ENV_START_ADAPTER.into(), p("start.gguf")),
            (ENV_DATASET.into(), p("data.jsonl")),
            (ENV_OUT.into(), p("out.gguf")),
            (ENV_ROUND_ID.into(), ROUND.into()),
            ("PATH".into(), "/usr/bin".into()),
        ]
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn set(vars: &mut Vec<(OsString, OsString)>, name: &str, value: impl Into<OsString>) {
    vars.retain(|(n, _)| n != name);
    vars.push((name.into(), value.into()));
}

fn unset(vars: &mut Vec<(OsString, OsString)>, name: &str) {
    vars.retain(|(n, _)| n != name);
}

#[test]
fn contract_env_parsed_strictly() {
    let fx = Fixture::new("strict");
    let got = train_inputs(fx.vars()).expect("a complete contract parses");
    assert_eq!(got.base_model, fx.dir.join("base.gguf"));
    assert_eq!(got.start_adapter, fx.dir.join("start.gguf"));
    assert_eq!(got.dataset, fx.dir.join("data.jsonl"));
    assert_eq!(got.out, fx.dir.join("out.gguf"));
    assert_eq!(got.round_id[0], 0x00);
    assert_eq!(got.round_id[1], 0x11);
    assert_eq!(got.round_id[31], 0xff);

    for var in [
        ENV_BASE_MODEL,
        ENV_START_ADAPTER,
        ENV_DATASET,
        ENV_OUT,
        ENV_ROUND_ID,
    ] {
        let mut v = fx.vars();
        unset(&mut v, var);
        assert_eq!(train_inputs(v), Err(ContractError::Missing(var)), "{var}");

        let mut v = fx.vars();
        set(&mut v, var, "  ");
        assert_eq!(train_inputs(v), Err(ContractError::Empty(var)), "{var}");
    }

    for var in [ENV_BASE_MODEL, ENV_START_ADAPTER, ENV_DATASET, ENV_OUT] {
        let mut v = fx.vars();
        set(&mut v, var, "relative/file");
        assert!(
            matches!(train_inputs(v), Err(ContractError::NotAbsolute { var: got, .. }) if got == var),
            "{var} relative"
        );
    }

    for var in [ENV_BASE_MODEL, ENV_START_ADAPTER, ENV_DATASET] {
        let mut v = fx.vars();
        set(&mut v, var, fx.dir.join("absent"));
        assert!(
            matches!(train_inputs(v), Err(ContractError::NotAFile { var: got, .. }) if got == var),
            "{var} absent"
        );
        let mut v = fx.vars();
        set(&mut v, var, fx.dir.clone());
        assert!(
            matches!(train_inputs(v), Err(ContractError::NotAFile { var: got, .. }) if got == var),
            "{var} a directory"
        );
    }

    let mut v = fx.vars();
    set(&mut v, ENV_OUT, fx.dir.join("no-such-dir").join("out.gguf"));
    assert!(matches!(
        train_inputs(v),
        Err(ContractError::NoOutputDir { var: ENV_OUT, .. })
    ));

    for bad in [
        &ROUND[2..],                               // no 0x
        &ROUND[..65],                              // 63 digits
        "0x00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff0", // 65
        "0X00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",  // 0X
        "0xzz112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",  // not hex
        "0x+0112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",  // sign
    ] {
        let mut v = fx.vars();
        set(&mut v, ENV_ROUND_ID, bad);
        assert_eq!(
            train_inputs(v),
            Err(ContractError::BadRoundId(bad.to_string())),
            "{bad}"
        );
    }
}

#[test]
fn round_id_accepts_either_hex_case() {
    let upper = format!("0x{}", ROUND[2..].to_uppercase());
    assert_eq!(parse_round_id(&upper), parse_round_id(ROUND));
}

#[test]
fn worker_env_present_is_refused_by_name_only() {
    let fx = Fixture::new("worker-env");
    for name in [
        "CITRATE_TRAINING_KEY",
        "CITRATE_TRAINING_KEYSTORE_PASSPHRASE",
        "CITRATE_TRAINING_KEYSTORE",
    ] {
        let mut v = fx.vars();
        set(&mut v, name, "0xsecretvalue");
        let err = train_inputs(v.clone()).expect_err("refused");
        assert_eq!(err, ContractError::WorkerEnvPresent(name.to_string()));
        assert!(!err.to_string().contains("secretvalue"), "{err}");
        assert_eq!(
            probe_inputs(v),
            Err(ContractError::WorkerEnvPresent(name.to_string()))
        );
    }
}

#[test]
fn unrelated_variables_are_ignored() {
    let fx = Fixture::new("unrelated");
    let mut v = fx.vars();
    set(&mut v, "HOME", "/home/member");
    set(&mut v, "CITRATE_FL_CONSENT_FILE", "relative");
    set(&mut v, "CITRATE_LORA_TRAINER", "relative");
    assert!(train_inputs(v).is_ok());
}

#[test]
fn probe_needs_only_the_base_model_and_the_start_adapter() {
    let fx = Fixture::new("probe");
    let mut v = fx.vars();
    for var in [ENV_DATASET, ENV_OUT, ENV_ROUND_ID] {
        unset(&mut v, var);
    }
    let got = probe_inputs(v.clone()).expect("probe inputs");
    assert_eq!(got.base_model, fx.dir.join("base.gguf"));
    assert_eq!(got.start_adapter, fx.dir.join("start.gguf"));
    unset(&mut v, ENV_START_ADAPTER);
    assert_eq!(
        probe_inputs(v),
        Err(ContractError::Missing(ENV_START_ADAPTER))
    );
}

/// `no_socket_opened`, by construction: the trainer links nothing that can open a socket. The
/// runtime half (no socket under the `fl-trainer` sandbox) runs with the engine (ADR-L8-WP23).
#[test]
fn trainer_links_no_network_crate() {
    const ALLOWED: &[&str] = &["thiserror", "serde", "serde_json"];
    let manifest = include_str!("../Cargo.toml");
    let mut section = String::new();
    let mut deps = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line.to_string();
            assert!(
                !line.starts_with("[target."),
                "no platform-specific dependency tables in the trainer: {line}"
            );
            assert!(
                !line.starts_with("[dependencies."),
                "dependencies are listed inline: {line}"
            );
            continue;
        }
        if section == "[dependencies]" && !line.is_empty() && !line.starts_with('#') {
            let name = line.split('=').next().unwrap_or_default().trim();
            deps.push(name.to_string());
        }
    }
    assert!(!deps.is_empty(), "the [dependencies] table was found");
    for d in &deps {
        assert!(
            ALLOWED.contains(&d.as_str()),
            "{d} is not on the trainer's dependency allowlist; a trainer dependency needs a \
             supply-chain review and must not reach the network"
        );
    }
}

/// Property, enumerated: 256 pseudo-random round ids (a fixed xorshift stream) and every byte
/// value in every position read back exactly, in either case.
#[test]
fn property_round_id_roundtrips() {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut ids: Vec<[u8; 32]> = (0..256)
        .map(|_| {
            let mut b = [0u8; 32];
            for chunk in b.chunks_mut(8) {
                chunk.copy_from_slice(&next().to_le_bytes());
            }
            b
        })
        .collect();
    for v in 0..=255u8 {
        let mut b = [0u8; 32];
        b[usize::from(v) % 32] = v;
        ids.push(b);
    }
    for bytes in ids {
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(parse_round_id(&format!("0x{hex}")), Ok(bytes));
        assert_eq!(parse_round_id(&format!("0x{}", hex.to_uppercase())), Ok(bytes));
    }
}

/// Property, enumerated: every hex length but 64 is refused.
#[test]
fn property_round_id_of_any_other_length_is_refused() {
    for len in (0..130).filter(|&l| l != 64) {
        let s = format!("0x{}", "a".repeat(len));
        assert_eq!(parse_round_id(&s), Err(ContractError::BadRoundId(s.clone())), "{len}");
    }
}
