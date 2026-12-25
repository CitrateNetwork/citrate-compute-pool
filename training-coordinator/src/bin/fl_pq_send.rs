//! citrate-fl-pq-send: the FL coordinator's chain writes as ERC-4337 v0.7 UserOps from its
//! hybrid PQAccounts (owner round 8 item 4, CUTOVER G-16). The TOK1B chain refuses the plain EOA
//! transactions `frl-send.py` sends; this tool sends the same calls through the bundler, from
//! `role:FLCommitter` (ledger) or `role:FLCoordinator` (WorkMarket), optionally sponsored by the
//! block-0 paymaster. Dry run unless `--send`.
//!
//! ```text
//! (as user citrate-fl-commit or citrate-fl-coord, from its systemd unit; deploy doc 4c)
//! op run --env-file fl-pq-<committer|coordinator>.env -- env -u OP_SERVICE_ACCOUNT_TOKEN citrate-fl-pq-send <cmd> \
//!   --rpc https://rpc.citrate.ai --bundler https://bundler.citrate.ai/rpc \
//!   [--paymaster https://bundler.citrate.ai/paymaster --paymaster-address 0x<book paymaster> \
//!    --creation-file committer.factoryData] [--max-self-paid-gas N] \
//!   --chain-id 40204 --entry-point 0x... --account 0x<role PQAccount> --signers 0[,1,2] [--send]
//!
//!   register --ledger 0x... --salt-label citrate-public-round/1 --rules 3,4,8,32768,-32768,1,1,3600
//!   intent   --ledger 0x... --file commit-intent.json
//!   post-payout --market 0x... --offer N --root 0x<32> --units N --depth N --bond-wei N
//!   claim-bond  --market 0x... --offer N
//!   withdraw    --market 0x...
//!   transfer    --to 0x<member PQAccount> --value-wei N
//! ```
//!
//! `transfer` is a plain SALT send, `execute(to, value, "")`, from a holder PQAccount (a reserve,
//! 3 of 5: `--signers a,b,c`). It is run by the key holders on their own machine, not on a
//! coordinator host. Sponsored, it passes only when the sponsor's allow rules name the account in
//! the `senders` of a native-transfer rule with a `maxValueWei` at or above the amount, and the
//! recipient is a block-0-factory PQAccount. Before anything else it checks each loaded key
//! against the account's on-chain `signers()` at its index and prints the recipient's balance.
//!
//! Secrets (references in fl-pq-committer.env / fl-pq-coordinator.env, one file per account, by
//! 1Password item ID from vault citrate-soak-fl; `op run` resolves them):
//! `FL_PQ_SIGNER_<i>_MLDSA65_SEED`, `FL_PQ_SIGNER_<i>_SECP256K1_SEED` for each `--signers` index,
//! and `BUNDLER_API_KEY` (the gate's bk_ key). Each is removed from the environment on read.
//!
//! `--unsimulated-call-gas N`: explicit opt-in for a node that refuses eth_call from a contract
//! address (EIP-3607 applied to simulations, Citrate today): skips only the pre-simulation from
//! the account and uses N as the inner call gas. Without it such a node refuses the send.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Context};
use ethereum_types::{H160, U256};
use zeroize::Zeroizing;

use citrate_training_coordinator::pq_userop::{
    check_dedicated_user, check_signers_on_chain, commit_intent_call, current_effective_uid,
    format_address, parse_address, parse_signer_list, parse_value_wei, payout_calldata,
    register_cluster_call, send_call, transfer_call, CallPlan, HttpRpc, PayoutCall, Rpc,
    SendOptions, SignerPair, DEFAULT_MAX_SELF_PAID_GAS,
};

fn args() -> anyhow::Result<(String, BTreeMap<String, String>, bool, bool)> {
    let mut it = std::env::args().skip(1);
    let cmd = it
        .next()
        .ok_or_else(|| anyhow!("missing subcommand (see the source header)"))?;
    let (mut map, mut send, mut plaintext) = (BTreeMap::new(), false, false);
    while let Some(k) = it.next() {
        let key = k
            .strip_prefix("--")
            .ok_or_else(|| anyhow!("expected --flag, got {k:?}"))?
            .to_string();
        match key.as_str() {
            "send" => send = true,
            "allow-plaintext-local" => plaintext = true,
            _ => {
                let v = it.next().ok_or_else(|| anyhow!("--{key} needs a value"))?;
                if map.insert(key.clone(), v).is_some() {
                    bail!("--{key} given twice");
                }
            }
        }
    }
    Ok((cmd, map, send, plaintext))
}

fn need<'a>(m: &'a BTreeMap<String, String>, k: &str) -> anyhow::Result<&'a str> {
    m.get(k)
        .map(String::as_str)
        .ok_or_else(|| anyhow!("--{k} is required"))
}

fn addr(m: &BTreeMap<String, String>, k: &str) -> anyhow::Result<H160> {
    parse_address(need(m, k)?).ok_or_else(|| anyhow!("--{k} is not 0x + 40 hex"))
}

fn uint(m: &BTreeMap<String, String>, k: &str) -> anyhow::Result<U256> {
    U256::from_dec_str(need(m, k)?).map_err(|_| anyhow!("--{k} is not a decimal integer"))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    // Never as root (the env seeds are readable in /proc/<pid>/environ by root and the same uid).
    let euid = current_effective_uid().map_err(|e| anyhow!(e))?;
    check_dedicated_user(euid).map_err(|e| anyhow!(e))?;
    // Take every secret before anything else runs.
    let (cmd, m, send, plaintext) = args()?;
    let signer_ids = parse_signer_list(need(&m, "signers")?).map_err(|e| anyhow!(e))?;
    let signers = signer_ids
        .iter()
        .map(|i| SignerPair::from_env(*i).map_err(|e| anyhow!(e)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let api_key = std::env::var("BUNDLER_API_KEY").ok().map(Zeroizing::new);
    std::env::remove_var("BUNDLER_API_KEY");

    let chain_id: u64 = need(&m, "chain-id")?.parse().context("--chain-id")?;
    let account = addr(&m, "account")?;
    let (target, value, data) = match cmd.as_str() {
        "register" => {
            let ledger = addr(&m, "ledger")?;
            let (salt, data) = register_cluster_call(need(&m, "salt-label")?, need(&m, "rules")?)
                .map_err(|e| anyhow!(e))?;
            println!(
                "salt          0x{} (keccak256 of {:?})",
                hex::encode(salt),
                need(&m, "salt-label")?
            );
            (ledger, U256::zero(), data)
        }
        "intent" => {
            let ledger = addr(&m, "ledger")?;
            let raw = std::fs::read(need(&m, "file")?).context("--file")?;
            let it: serde_json::Value =
                serde_json::from_slice(&raw).context("--file is not JSON")?;
            (
                ledger,
                U256::zero(),
                commit_intent_call(&it, chain_id, ledger).map_err(|e| anyhow!(e))?,
            )
        }
        "post-payout" => {
            let root_hex = need(&m, "root")?.trim_start_matches("0x").to_string();
            let mut root = [0u8; 32];
            hex::decode_to_slice(&root_hex, &mut root)
                .map_err(|_| anyhow!("--root is not 32 bytes of hex"))?;
            let c = PayoutCall::Post {
                offer: uint(&m, "offer")?,
                root,
                units: need(&m, "units")?.parse().context("--units")?,
                depth: need(&m, "depth")?.parse().context("--depth")?,
            };
            (
                addr(&m, "market")?,
                uint(&m, "bond-wei")?,
                payout_calldata(&c),
            )
        }
        "claim-bond" => (
            addr(&m, "market")?,
            U256::zero(),
            payout_calldata(&PayoutCall::ClaimBond {
                offer: uint(&m, "offer")?,
            }),
        ),
        "withdraw" => (
            addr(&m, "market")?,
            U256::zero(),
            payout_calldata(&PayoutCall::Withdraw),
        ),
        "transfer" => transfer_call(
            account,
            addr(&m, "to")?,
            parse_value_wei(need(&m, "value-wei")?).map_err(|e| anyhow!(e))?,
        )
        .map_err(|e| anyhow!(e))?,
        other => bail!("unknown subcommand {other:?}"),
    };
    let creation_factory_data = match m.get("creation-file") {
        Some(p) => {
            let t = std::fs::read_to_string(p).context("--creation-file")?;
            Some(
                hex::decode(t.trim().trim_start_matches("0x"))
                    .map_err(|_| anyhow!("--creation-file is not hex"))?,
            )
        }
        None => None,
    };
    if m.contains_key("paymaster") && creation_factory_data.is_none() {
        bail!("--paymaster needs --creation-file (the account's createAccount data from the ceremony book)");
    }
    let plan = CallPlan {
        chain_id,
        entry_point: addr(&m, "entry-point")?,
        account,
        target,
        value,
        data,
        creation_factory_data,
        expected_paymaster: match m.get("paymaster-address") {
            Some(a) => Some(
                parse_address(a)
                    .ok_or_else(|| anyhow!("--paymaster-address is not 0x + 40 hex"))?,
            ),
            None => None,
        },
    };
    let node = HttpRpc::new(need(&m, "rpc")?, None, plaintext).map_err(|e| anyhow!(e))?;
    let mut bundler =
        HttpRpc::new(need(&m, "bundler")?, api_key, plaintext).map_err(|e| anyhow!(e))?;
    if let Some(fd) = &plan.creation_factory_data {
        // Without an API key the gate admits a sponsored op from a deployed account only with
        // this proof; with a key it is ignored.
        bundler = bundler.with_creation_proof(fd);
    }
    let pm = match m.get("paymaster") {
        Some(u) => Some(HttpRpc::new(u, None, plaintext).map_err(|e| anyhow!(e))?),
        None => None,
    };
    if cmd == "transfer" {
        // Value leaves a holder account: name a key loaded under the wrong index now, not as a
        // signature error from the bundler, and show where the SALT is going.
        check_signers_on_chain(&node, account, &signers)
            .await
            .map_err(|e| anyhow!("refused: {e}"))?;
        for (label, who) in [("account", account), ("recipient", target)] {
            let bal = node
                .call(
                    "eth_getBalance",
                    serde_json::json!([format_address(who), "latest"]),
                )
                .await
                .map_err(|e| anyhow!("eth_getBalance: {e}"))?;
            println!(
                "{label:<13} {} balance {} wei",
                format_address(who),
                U256::from_str_radix(
                    bal.as_str().unwrap_or_default().trim_start_matches("0x"),
                    16
                )
                .map_err(|_| anyhow!("eth_getBalance answered {bal}"))?
            );
        }
    }
    println!(
        "call          {cmd} -> {} value {} wei from {}",
        format_address(target),
        value,
        format_address(account)
    );
    println!(
        "signers       {:?} ({})",
        signer_ids,
        if pm.is_some() {
            "sponsored"
        } else {
            "self-paid"
        }
    );
    let out = send_call(
        &node,
        &bundler,
        pm.as_ref().map(|p| p as &dyn Rpc),
        &plan,
        &signers,
        SendOptions {
            send,
            receipt_poll_ms: 2_000,
            receipt_timeout_ms: 120_000,
            unsimulated_call_gas: match m.get("unsimulated-call-gas") {
                Some(v) => Some(v.parse().context("--unsimulated-call-gas")?),
                None => None,
            },
            max_self_paid_gas: match m.get("max-self-paid-gas") {
                Some(v) => v.parse().context("--max-self-paid-gas")?,
                None => DEFAULT_MAX_SELF_PAID_GAS,
            },
        },
    )
    .await
    .map_err(|e| anyhow!("refused: {e}"))?;
    println!(
        "gas           call {} verification {} preVerification {}",
        out.call_gas, out.verification_gas, out.pre_verification_gas
    );
    if !out.simulated {
        println!("WARNING       the node could not simulate the call from the account (EIP-3607); --unsimulated-call-gas was used");
    }
    if !out.sent {
        println!("dry run: nothing signed or sent, no sponsorship requested (add --send after the owner's go)");
        return Ok(());
    }
    println!("userOpHash    0x{}", hex::encode(out.user_op_hash));
    println!(
        "receipt       success {:?} tx {}",
        out.success,
        out.tx_hash.unwrap_or_default()
    );
    Ok(())
}
