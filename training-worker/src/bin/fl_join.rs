//! `citrate-fl-join`: a device asks to be on a federated round's roster (L8-WP05).
//!
//! ```text
//! # 1. the binding digest the member wallet signs (personal_sign over these 32 bytes), once
//! citrate-fl-join --chain-id 40204 --market <WorkMarket 0x…> --wallet <member wallet 0x…>
//! # 2. the join file, with that signature
//! citrate-fl-join --chain-id 40204 --market 0x… --wallet 0x… --binding-signature 0x…
//!                 --ledger 0x… --cluster-id 0x… --label <device name> --out <join.json>
//! ```
//!
//! The device key is this device's worker key, the same key the worker signs its deltas with
//! (`CITRATE_TRAINING_KEYSTORE_PATH` and `CITRATE_TRAINING_KEYSTORE_PASSPHRASE`, see
//! `citrate-coop-worker`); it never leaves the device. Step 1 prints the device address and the
//! `citrate-fl-worker-binding/1` digest. Step 2 checks the wallet's signature over it, signs the
//! join file with the device key and writes it new (an existing file is never overwritten). The
//! file holds no secret: send it to the round's operator, who builds the roster with
//! `citrate-fl-round roster`. Nothing is sent anywhere.

use std::collections::BTreeMap;
use std::io::Write;

use citrate_training_worker::fl::join::{
    binding_digest, recover_personal, JoinRequest, WalletBinding,
};
use citrate_training_worker::fl::{hex0x, parse_hex};
use citrate_training_worker::wallet::Wallet;

fn usage() -> String {
    "usage: citrate-fl-join --chain-id <id> --market <0x address> --wallet <0x address> \
     [--binding-signature <0x sig> --ledger <0x address> --cluster-id <0x bytes32> \
     --label <device name> --out <join.json>]"
        .into()
}

fn args() -> Result<BTreeMap<String, String>, String> {
    let mut m = BTreeMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let key = k
            .strip_prefix("--")
            .ok_or_else(|| format!("unexpected argument {k:?}\n{}", usage()))?;
        if !matches!(
            key,
            "chain-id"
                | "market"
                | "wallet"
                | "binding-signature"
                | "ledger"
                | "cluster-id"
                | "label"
                | "out"
        ) {
            return Err(format!("unknown option --{key}\n{}", usage()));
        }
        let v = it
            .next()
            .ok_or_else(|| format!("--{key} needs a value\n{}", usage()))?;
        if m.insert(key.to_string(), v).is_some() {
            return Err(format!("--{key} given twice"));
        }
    }
    Ok(m)
}

fn need<'a>(m: &'a BTreeMap<String, String>, k: &str) -> Result<&'a str, String> {
    m.get(k)
        .map(String::as_str)
        .ok_or_else(|| format!("--{k} is required\n{}", usage()))
}

fn run() -> Result<(), String> {
    let m = args()?;
    let chain_id: u64 = need(&m, "chain-id")?
        .parse()
        .map_err(|e| format!("--chain-id: {e}"))?;
    let market = parse_hex::<20>(need(&m, "market")?).map_err(|e| format!("--market: {e}"))?;
    let wallet_addr = parse_hex::<20>(need(&m, "wallet")?).map_err(|e| format!("--wallet: {e}"))?;
    // The error text of a key that does not load can quote what it failed to parse; keep it out.
    let device = Wallet::from_env().map_err(|_| {
        "could not load this device's worker key (see citrate-coop-worker)".to_string()
    })?;
    let worker = device.address().0;
    let digest = binding_digest(chain_id, &market, &worker, &wallet_addr);
    let Some(binding_sig) = m.get("binding-signature") else {
        println!("device {}", hex0x(&worker));
        println!("binding digest {}", hex0x(&digest));
        eprintln!(
            "have the member wallet {} personal_sign the 32-byte binding digest, then run again \
             with --binding-signature",
            hex0x(&wallet_addr)
        );
        return Ok(());
    };
    if recover_personal(&digest, binding_sig).map_err(|e| e.to_string())? != wallet_addr {
        return Err("the binding signature is not the member wallet's for this device".into());
    }
    let ledger = parse_hex::<20>(need(&m, "ledger")?).map_err(|e| format!("--ledger: {e}"))?;
    let cluster_id =
        parse_hex::<32>(need(&m, "cluster-id")?).map_err(|e| format!("--cluster-id: {e}"))?;
    let label = need(&m, "label")?;
    let out = need(&m, "out")?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs();
    let binding = WalletBinding {
        wallet: wallet_addr,
        market,
        signature: binding_sig.clone(),
    };
    let req = JoinRequest::sign(&device, chain_id, ledger, cluster_id, label, now, binding)
        .map_err(|e| e.to_string())?;
    req.verify(now).map_err(|e| e.to_string())?;
    let body = serde_json::to_string_pretty(&req).map_err(|e| e.to_string())? + "\n";
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out)
        .map_err(|e| format!("{out}: {e}"))?;
    f.write_all(body.as_bytes())
        .map_err(|e| format!("{out}: {e}"))?;
    eprintln!(
        "device {} (wallet {}) asks to join cluster {}; wrote {out}",
        hex0x(&req.device),
        hex0x(&wallet_addr),
        hex0x(&cluster_id)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("citrate-fl-join: {e}");
        std::process::exit(1);
    }
}
