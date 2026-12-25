// Tests for `pq_userop` (included from pq_userop.rs). Test keys only: every seed here is a fixed
// pattern, never a real key.
use super::*;

fn h32(s: &str) -> [u8; 32] {
    let v = hex::decode(s).expect("hex");
    v.try_into().expect("32")
}

fn addr(s: &str) -> H160 {
    parse_address(s).expect("address")
}

/// PQAccountGolden.t.sol: the real EntryPoint v0.7 `getUserOpHash` for this op.
#[test]
fn user_op_hash_matches_the_entry_point_golden() {
    let op = PackedUserOp {
        sender: addr("0xAcc0000000000000000000000000000000000001"),
        nonce: U256::from(5u64),
        init_code: vec![0xaa, 0xbb],
        call_data: hex::decode("b61d27f6").unwrap(),
        account_gas_limits: pack_u128_pair(2_000_000, 500_000),
        pre_verification_gas: U256::from(100_000u64),
        gas_fees: pack_u128_pair(1_000_000_000, 2_000_000_000),
        paymaster_and_data: vec![],
        signature: vec![],
    };
    let ep = addr("0x0000000071727De22E5E9d8BAf0edAc6f37da032");
    assert_eq!(
        hex::encode(user_op_hash(&op, ep, 40204)),
        "e5b26d710d79216df9dbbebb6ab998c262432cffe76fc12d494fbfd270973fdf"
    );
}

/// PQAccountGolden.t.sol: `abi.encode(PQSig[] parts, bytes[] ecs)` with short parts.
#[test]
fn signature_encoding_matches_the_contract_golden() {
    let pq = vec![
        PqSigPart { index: 0, pk: vec![1, 2, 3, 4], sig: vec![0x0a, 0x0b] },
        PqSigPart { index: 1, pk: vec![0u8; 33], sig: vec![0xff] },
    ];
    let ecdsa = vec![vec![0xc0, 0xc0, 0xc0], vec![0xd1]];
    let enc = encode_account_signature(&pq, &ecdsa);
    assert_eq!(enc.len(), 864);
    assert_eq!(
        hex::encode(keccak(&enc)),
        "79d6a00a1d619335a5c2984b2ec29989b1faa198199df4c03edc78f6c33b4f5d"
    );
}

#[test]
fn selectors_match_the_contracts() {
    assert_eq!(hex::encode(selector(EXECUTE_SIG)), "b61d27f6");
    assert_eq!(hex::encode(selector(GET_NONCE_SIG)), "35567e1a");
    assert_eq!(hex::encode(selector(REGISTER_CLUSTER_SIG)), hex::encode(register_cluster_selector()));
}

#[test]
fn execute_calldata_is_abi_encoded() {
    let target = addr("0x1111111111111111111111111111111111111111");
    let data = execute_calldata(target, U256::from(7u64), &[0xde, 0xad]);
    assert_eq!(&data[..4], &selector(EXECUTE_SIG));
    // dest | value | offset(0x60) | len 2 | data padded
    assert_eq!(data.len(), 4 + 32 * 5);
    assert_eq!(data[4 + 12..4 + 32], target.as_bytes()[..]);
    assert_eq!(data[4 + 63], 7);
    assert_eq!(data[4 + 95], 0x60);
    assert_eq!(data[4 + 127], 2);
    assert_eq!(&data[4 + 128..4 + 130], &[0xde, 0xad]);
}

#[test]
fn signer_pair_signs_both_halves_and_verifies_locally() {
    let pair = SignerPair::from_seeds(1, &[3u8; 32], &[5u8; 32]).expect("pair");
    let digest = [0x42u8; 32];
    let (pq, ecdsa) = pair.sign(&digest).expect("sign");
    assert_eq!(pq.index, 1);
    assert_eq!(pq.pk.len(), MLDSA65_PK_LEN);
    assert_eq!(pq.sig.len(), MLDSA65_SIG_LEN);
    assert!(mldsa65_verify(&pq.pk, CTX_USEROP, &digest, &pq.sig));
    assert!(!mldsa65_verify(&pq.pk, b"citrate-pq-account/v1/1271", &digest, &pq.sig));
    // The classical half is EIP-191 over the 32-byte digest, v in {27, 28}, low-s.
    assert_eq!(ecdsa.len(), 65);
    assert!(ecdsa[64] == 27 || ecdsa[64] == 28);
    let mut rs = [0u8; 65];
    rs.copy_from_slice(&ecdsa);
    rs[64] -= 27;
    let who = Wallet::recover_address(&eip191_digest(&digest), &rs).expect("recover");
    assert_eq!(who, pair.cosigner());
    let s = U256::from_big_endian(&ecdsa[32..64]);
    assert!(s <= U256::from_big_endian(&SECP256K1_HALF_N));
}

#[test]
fn seeds_come_from_the_environment_once_and_are_removed() {
    let i = 7;
    let pq = format!("FL_PQ_SIGNER_{i}_MLDSA65_SEED");
    let ec = format!("FL_PQ_SIGNER_{i}_SECP256K1_SEED");
    std::env::set_var(&pq, "03".repeat(32));
    std::env::set_var(&ec, "05".repeat(32));
    let p = SignerPair::from_env(i).expect("pair");
    assert!(std::env::var_os(&pq).is_none(), "the ML-DSA seed is removed from the environment");
    assert!(std::env::var_os(&ec).is_none(), "the secp256k1 key is removed from the environment");
    assert_eq!(p.pq_public_key_hash(), SignerPair::from_seeds(i, &[3u8; 32], &[5u8; 32]).unwrap().pq_public_key_hash());
    // Missing or malformed values are refused, and the message never echoes a value.
    std::env::set_var(&pq, "zz");
    std::env::set_var(&ec, "05".repeat(32));
    let Err(e) = SignerPair::from_env(i) else { panic!("refused") };
    assert!(!e.contains("zz"));
    assert!(SignerPair::from_env(i).is_err(), "variables were consumed by the failed read");
}

#[test]
fn signer_list_parses_strictly() {
    assert_eq!(parse_signer_list("0").unwrap(), vec![0]);
    assert_eq!(parse_signer_list("0,2,4").unwrap(), vec![0, 2, 4]);
    assert!(parse_signer_list("2,0").is_err(), "strictly increasing, as the contract requires");
    assert!(parse_signer_list("0,0").is_err());
    assert!(parse_signer_list("").is_err());
    assert!(parse_signer_list("16").is_err());
}

#[test]
fn plain_http_only_for_a_private_devnet_with_the_flag() {
    assert!(check_url("https://bundler.citrate.ai/rpc", false).is_ok());
    assert!(check_url("http://127.0.0.1:3000/rpc", true).is_ok());
    assert!(check_url("http://10.0.0.2:3000/rpc", true).is_ok());
    assert!(check_url("http://127.0.0.1:3000/rpc", false).is_err());
    assert!(check_url("http://bundler.citrate.ai/rpc", true).is_err());
    assert!(check_url("ftp://x", true).is_err());
}

// ---------------------------------------------------------------------------------------------
// The send flow against in-memory RPC doubles (test fixtures; the devnet run is the real proof).
// ---------------------------------------------------------------------------------------------

use std::collections::VecDeque;
use std::sync::Mutex;

type Answers = Vec<(String, String, VecDeque<Result<Value, String>>)>;

#[derive(Default)]
struct Script {
    calls: Mutex<Vec<(String, String, Value)>>,
    answers: Mutex<Answers>,
}

impl Script {
    fn on(&self, endpoint: &str, method: &str, v: Result<Value, String>) {
        let mut a = self.answers.lock().unwrap();
        if let Some(e) = a.iter_mut().find(|(e, m, _)| e == endpoint && m == method) {
            e.2.push_back(v);
        } else {
            a.push((endpoint.into(), method.into(), VecDeque::from(vec![v])));
        }
    }
    fn methods(&self, endpoint: &str) -> Vec<String> {
        self.calls.lock().unwrap().iter().filter(|c| c.0 == endpoint).map(|c| c.1.clone()).collect()
    }
    fn params(&self, endpoint: &str, method: &str) -> Vec<Value> {
        self.calls.lock().unwrap().iter().filter(|c| c.0 == endpoint && c.1 == method).map(|c| c.2.clone()).collect()
    }
}

#[async_trait::async_trait]
impl Rpc for (std::sync::Arc<Script>, &'static str) {
    async fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        self.0.calls.lock().unwrap().push((self.1.into(), method.into(), params.clone()));
        if self.1 == "bundler" && method == "eth_sendUserOperation" {
            // A bundler answers with the EntryPoint's userOpHash of what it received.
            let op = unpacked_to_packed(&params[0])?;
            let ep = parse_address(params[1].as_str().unwrap_or_default()).ok_or("bad ep")?;
            return Ok(json!(format!("0x{}", hex::encode(user_op_hash(&op, ep, 40204)))));
        }
        let mut a = self.0.answers.lock().unwrap();
        let q = a.iter_mut().find(|(e, m, _)| e == self.1 && m == method).ok_or_else(|| format!("unscripted {} {method}", self.1))?;
        if q.2.len() > 1 {
            q.2.pop_front().unwrap()
        } else {
            q.2.front().cloned().unwrap()
        }
    }
}

const ACCOUNT: &str = "0xAcc0000000000000000000000000000000000001";
const LEDGER: &str = "0x25fc02fbfad9589d0dde84f858d0962bfa0253c5";
const EP: &str = "0x0000000071727De22E5E9d8BAf0edAc6f37da032";
const PM: &str = "0x9a70000000000000000000000000000000000001";

fn word_hex(v: u64) -> String {
    format!("0x{:064x}", v)
}

fn scripted(paymaster: bool, receipt_success: bool) -> std::sync::Arc<Script> {
    let s = std::sync::Arc::new(Script::default());
    s.on("node", "eth_chainId", Ok(json!("0x9d0c")));
    s.on("node", "eth_getCode", Ok(json!("0x3d3d3d3d363d3d37363d73")));
    s.on("node", "eth_call", Ok(json!(word_hex(0)))); // simulation from the account
    s.on("node", "eth_call", Ok(json!(word_hex(3)))); // EntryPoint.getNonce
    s.on("node", "eth_estimateGas", Ok(json!("0x186a0")));
    s.on("node", "eth_gasPrice", Ok(json!("0x3b9aca00")));
    s.on(
        "bundler",
        "eth_estimateUserOperationGas",
        Ok(json!({"preVerificationGas": "0x20000", "verificationGasLimit": "0x40000", "callGasLimit": "0x30000"})),
    );
    if paymaster {
        let stub = format!("0x{}", "00".repeat(5273));
        s.on(
            "paymaster",
            "pm_getPaymasterStubData",
            Ok(json!({"paymaster": PM, "paymasterData": stub, "paymasterVerificationGasLimit": "0x249f0", "paymasterPostOpGasLimit": "0x0"})),
        );
        let data = format!("0x{}", "11".repeat(5273));
        s.on(
            "paymaster",
            "pm_getPaymasterData",
            Ok(json!({"paymaster": PM, "paymasterData": data, "paymasterVerificationGasLimit": "0x249f0", "paymasterPostOpGasLimit": "0x0"})),
        );
    }
    s.on("bundler", "eth_getUserOperationReceipt", Ok(Value::Null));
    s.on(
        "bundler",
        "eth_getUserOperationReceipt",
        Ok(json!({"success": receipt_success, "receipt": {"transactionHash": "0xabc", "blockNumber": "0x10"}})),
    );
    s
}

fn plan(value: u64) -> CallPlan {
    CallPlan {
        chain_id: 40204,
        entry_point: addr(EP),
        account: addr(ACCOUNT),
        target: addr(LEDGER),
        value: U256::from(value),
        data: {
            let mut d = register_cluster_selector().to_vec();
            d.extend_from_slice(&[0u8; 32 * 9]);
            d
        },
        creation_factory_data: Some(vec![0x4e, 0x81, 0xf6, 0x50]),
        expected_paymaster: Some(addr(PM)),
    }
}

fn signers() -> Vec<SignerPair> {
    vec![SignerPair::from_seeds(0, &[3u8; 32], &[5u8; 32]).unwrap()]
}

fn run(s: &std::sync::Arc<Script>, paymaster: bool, p: &CallPlan, send: bool) -> Result<SendOutcome, String> {
    let node = (s.clone(), "node");
    let bundler = (s.clone(), "bundler");
    let pm = (s.clone(), "paymaster");
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(send_call(
        &node,
        &bundler,
        if paymaster { Some(&pm as &dyn Rpc) } else { None },
        p,
        &signers(),
        SendOptions { send, receipt_poll_ms: 1, receipt_timeout_ms: 2_000, unsimulated_call_gas: None, max_self_paid_gas: DEFAULT_MAX_SELF_PAID_GAS },
    ))
}

#[test]
fn sponsored_send_builds_signs_and_waits_for_success() {
    let s = scripted(true, true);
    let out = run(&s, true, &plan(0), true).expect("sent");
    assert!(out.sent);
    assert_eq!(out.success, Some(true));
    let sent = s.params("bundler", "eth_sendUserOperation");
    assert_eq!(sent.len(), 1);
    let op = &sent[0][0];
    assert_eq!(sent[0][1], json!(format_address(addr(EP))));
    assert_eq!(op["sender"], json!(format_address(addr(ACCOUNT))));
    assert_eq!(op["nonce"], json!("0x3"));
    assert_eq!(op["paymaster"], json!(format_address(addr(PM))));
    assert!(op.get("factory").is_none(), "a deployed account carries no initCode");
    // The signature is abi.encode(PQSig[], bytes[]) with one pair that verifies over the
    // locally computed userOpHash.
    let sig = hex::decode(op["signature"].as_str().unwrap().trim_start_matches("0x")).unwrap();
    let (pq, ec) = decode_account_signature(&sig).expect("decodes");
    assert_eq!((pq.len(), ec.len()), (1, 1));
    assert!(mldsa65_verify(&pq[0].pk, CTX_USEROP, &out.user_op_hash, &pq[0].sig));
    // ERC-7677: the stub and the data request both name the account's creation (the sponsor's
    // proof that it is a block-0-factory PQAccount) and our entry point and chain.
    let pmreq = s.params("paymaster", "pm_getPaymasterData");
    assert_eq!(pmreq[0][1], json!(format_address(addr(EP))));
    assert_eq!(pmreq[0][2], json!("0x9d0c"));
    assert_eq!(pmreq[0][3]["pqAccount"]["factoryData"], json!("0x4e81f650"));
}

#[test]
fn self_paid_send_has_no_paymaster_fields() {
    let s = scripted(false, true);
    let out = run(&s, false, &plan(0), true).expect("sent");
    assert_eq!(out.success, Some(true));
    let op = &s.params("bundler", "eth_sendUserOperation")[0][0];
    assert!(op.get("paymaster").is_none());
    assert!(s.methods("paymaster").is_empty());
}

#[test]
fn dry_run_signs_and_sends_nothing() {
    let s = scripted(true, true);
    let out = run(&s, true, &plan(0), false).expect("dry run");
    assert!(!out.sent);
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());
    assert!(s.params("paymaster", "pm_getPaymasterData").is_empty(), "no sponsorship is spent on a dry run");
}

#[test]
fn a_reverted_user_op_is_an_error() {
    let s = scripted(true, false);
    let e = run(&s, true, &plan(0), true).expect_err("refused");
    assert!(e.contains("reverted"), "{e}");
}

#[test]
fn refuses_before_signing_on_wrong_chain_codeless_account_or_failed_simulation() {
    let s = scripted(true, true);
    let mut p = plan(0);
    p.chain_id = 1;
    assert!(run(&s, true, &p, true).err().unwrap().contains("chain id"));
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());

    let s = std::sync::Arc::new(Script::default());
    s.on("node", "eth_chainId", Ok(json!("0x9d0c")));
    s.on("node", "eth_getCode", Ok(json!("0x")));
    assert!(run(&s, true, &plan(0), true).err().unwrap().contains("no code"));

    let s = std::sync::Arc::new(Script::default());
    s.on("node", "eth_chainId", Ok(json!("0x9d0c")));
    s.on("node", "eth_getCode", Ok(json!("0x3d3d")));
    s.on("node", "eth_call", Err("execution reverted".into()));
    assert!(run(&s, true, &plan(0), true).err().unwrap().contains("simulation"));
}

#[test]
fn refuses_a_paymaster_answer_for_another_contract_or_with_the_wrong_length() {
    let s = scripted(false, true);
    s.on(
        "paymaster",
        "pm_getPaymasterStubData",
        Ok(json!({"paymaster": PM, "paymasterData": "0x00", "paymasterVerificationGasLimit": "0x1", "paymasterPostOpGasLimit": "0x0"})),
    );
    let e = run(&s, true, &plan(0), true).expect_err("refused");
    assert!(e.contains("paymasterData"), "{e}");
}

#[test]
fn register_call_matches_frl_send() {
    // frl-send.py's encoding for the public round 1 rules.
    let (salt, data) = register_cluster_call("citrate-public-round/1", "3,4,8,32768,-32768,1,1,3600").unwrap();
    assert_eq!(salt, keccak(b"citrate-public-round/1"));
    assert_eq!(data.len(), 4 + 32 * 9);
    assert_eq!(&data[4 + 32 * 5..4 + 32 * 6], &[0xffu8; 30].iter().chain(&[0x80u8, 0x00]).copied().collect::<Vec<u8>>()[..]);
    assert!(register_cluster_call("x", "3,4,8,32768,-32768,1,1,0").is_err());
    assert!(register_cluster_call("x", "70000,4,8,1,1,1,1,1").is_err());
    assert!(register_cluster_call("x", "1,2,3").is_err());
}

#[test]
fn commit_intents_are_checked() {
    let ledger = addr(LEDGER);
    let mut data = selector(COMMIT_ROUND_SIG).to_vec();
    data.extend_from_slice(&[0u8; 320]);
    let ok = json!({"kind": "flCommitRound", "chain_id": 40204, "to": LEDGER, "data": format!("0x{}", hex::encode(&data))});
    assert_eq!(commit_intent_call(&ok, 40204, ledger).unwrap(), data);
    let mut bad = ok.clone();
    bad["chain_id"] = json!(1);
    assert!(commit_intent_call(&bad, 40204, ledger).is_err());
    let mut bad = ok.clone();
    bad["to"] = json!(PM);
    assert!(commit_intent_call(&bad, 40204, ledger).is_err());
    let mut bad = ok.clone();
    bad["data"] = json!(format!("0x{}", hex::encode(register_cluster_selector())));
    assert!(commit_intent_call(&bad, 40204, ledger).is_err());
    let mut bad = ok;
    bad["kind"] = json!("other");
    assert!(commit_intent_call(&bad, 40204, ledger).is_err());
}

#[test]
fn payout_calls_encode_the_work_market_abi() {
    let d = payout_calldata(&PayoutCall::Post { offer: U256::from(9u64), root: [7u8; 32], units: 4, depth: 2 });
    assert_eq!(&d[..4], &selector(POST_PAYOUT_SIG));
    assert_eq!(d.len(), 4 + 128);
    assert_eq!(d[4 + 31], 9);
    assert_eq!(&d[36..68], &[7u8; 32]);
    assert_eq!(payout_calldata(&PayoutCall::Withdraw), selector(WITHDRAW_SIG).to_vec());
    assert_eq!(payout_calldata(&PayoutCall::ClaimBond { offer: U256::one() }).len(), 36);
}

/// The same NIST ACVP ML-DSA-65 keyGen tcId 26 known answer wallet-core and the 0x0123
/// precompile pin: the seed derives the public key whose keccak256 the account stores.
#[test]
fn ml_dsa_keygen_matches_acvp_tc26() {
    let xi = h32("a991fd42b071d49c48ae3e75c647459e0daad1e1ba356a04801912d3294bcff8");
    let pair = SignerPair::from_seeds(0, &xi, &[5u8; 32]).unwrap();
    assert_eq!(hex::encode(&pair.public_key()[..16]), "36db0b5dce98bd190cb139e80b71b49c");
    assert_eq!(hex::encode(pair.pq_public_key_hash()), "65e76553456f2ea9a44b190ecfa22c2bc317ca2c1112a4b33b9100b990e29176");
}

/// A node that applies EIP-3607 to eth_call / eth_estimateGas (Citrate today) cannot simulate a
/// call FROM the account. Without an explicit opt-in the tool refuses, naming the cause; with
/// `unsimulated_call_gas` it skips only that pre-simulation and uses the given call gas.
#[test]
fn a_node_refusing_contract_callers_needs_an_explicit_opt_in() {
    let reject = "execution reverted: revm execution failed: Transaction(RejectCallerWithCode)";
    let s = std::sync::Arc::new(Script::default());
    s.on("node", "eth_chainId", Ok(json!("0x9d0c")));
    s.on("node", "eth_getCode", Ok(json!("0x3d3d")));
    s.on("node", "eth_call", Err(reject.into()));
    let e = run(&s, true, &plan(0), true).expect_err("refused");
    assert!(e.contains("EIP-3607"), "{e}");
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());

    let s = scripted(true, true);
    // First eth_call (simulation) is refused by the node; getNonce still answers.
    s.answers.lock().unwrap().retain(|(e, m, _)| !(e == "node" && (m == "eth_call" || m == "eth_estimateGas")));
    s.on("node", "eth_call", Err(reject.into()));
    s.on("node", "eth_call", Ok(json!(word_hex(3))));
    s.on("node", "eth_estimateGas", Err(reject.into()));
    let node = (s.clone(), "node");
    let bundler = (s.clone(), "bundler");
    let pm = (s.clone(), "paymaster");
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let out = rt
        .block_on(send_call(
            &node,
            &bundler,
            Some(&pm as &dyn Rpc),
            &plan(0),
            &signers(),
            SendOptions { send: true, receipt_poll_ms: 1, receipt_timeout_ms: 2_000, unsimulated_call_gas: Some(400_000), max_self_paid_gas: DEFAULT_MAX_SELF_PAID_GAS },
        ))
        .expect("sent with the opt-in");
    assert_eq!(out.success, Some(true));
    assert!(!out.simulated);
    assert!(out.call_gas >= U256::from(400_000u64));
}

// ---- REVIEWER-C2 notes on #80 ----

/// The sponsor's answer must name the book's block-0 paymaster: a compromised or misconfigured
/// sponsor endpoint must not get the account to sign an op paid (and policed) by another contract.
#[test]
fn the_paymaster_must_be_the_books() {
    let s = scripted(true, true);
    let mut p = plan(0);
    p.expected_paymaster = Some(addr("0x00000000000000000000000000000000000000f0"));
    let e = run(&s, true, &p, true).expect_err("refused");
    assert!(e.contains("not the book's paymaster"), "{e}");
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());

    let s = scripted(true, true);
    let mut p = plan(0);
    p.expected_paymaster = None;
    let e = run(&s, true, &p, true).expect_err("refused");
    assert!(e.contains("--paymaster-address"), "{e}");
}

/// A self-paid op spends the account's own SALT: the gas the bundler estimates is capped.
#[test]
fn self_paid_gas_is_capped() {
    let s = scripted(false, true);
    let node = (s.clone(), "node");
    let bundler = (s.clone(), "bundler");
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let opts = |cap| SendOptions { send: true, receipt_poll_ms: 1, receipt_timeout_ms: 2_000, unsimulated_call_gas: None, max_self_paid_gas: cap };
    let e = rt
        .block_on(send_call(&node, &bundler, None, &plan(0), &signers(), opts(500_000)))
        .expect_err("over the cap");
    assert!(e.contains("self-paid gas"), "{e}");
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());
    let ok = rt.block_on(send_call(&node, &bundler, None, &plan(0), &signers(), opts(DEFAULT_MAX_SELF_PAID_GAS)));
    assert_eq!(ok.expect("under the cap").success, Some(true));
}

/// The env seeds stay readable in /proc/<pid>/environ by root and the same uid, so the tool
/// refuses to run as root (the deploy runs it as a dedicated user with nothing else on it).
#[test]
fn refuses_to_run_as_root() {
    assert!(check_dedicated_user(0).is_err());
    assert!(check_dedicated_user(997).is_ok());
    assert_eq!(effective_uid_from_status("Name:\tx\nUid:\t1001\t1001\t1001\t1001\n"), Some(1001));
    assert_eq!(effective_uid_from_status("Name:\tx\n"), None);
}

// ---- transfer (a plain SALT send from a holder PQAccount) --------------------------------------

const MEMBER: &str = "0x853cce4d7f3b9e014123f945f1cdc65d9095b542";

#[test]
fn transfer_call_is_a_plain_value_send() {
    let (target, value, data) =
        transfer_call(addr(ACCOUNT), addr(MEMBER), U256::from(10_000u64)).expect("a transfer");
    assert_eq!(target, addr(MEMBER));
    assert_eq!(value, U256::from(10_000u64));
    assert!(data.is_empty(), "a transfer carries no calldata");
}

#[test]
fn transfer_call_refuses_zero_value_the_zero_address_and_the_account_itself() {
    let e = transfer_call(addr(ACCOUNT), addr(MEMBER), U256::zero()).unwrap_err();
    assert!(e.contains("value"), "{e}");
    let e = transfer_call(addr(ACCOUNT), H160::zero(), U256::one()).unwrap_err();
    assert!(e.contains("zero address"), "{e}");
    let e = transfer_call(addr(ACCOUNT), addr(ACCOUNT), U256::one()).unwrap_err();
    assert!(e.contains("itself"), "{e}");
}

#[test]
fn value_wei_parses_whole_decimal_wei_only() {
    assert_eq!(
        parse_value_wei("10000000000000000000000"),
        Ok(U256::from_dec_str("10000000000000000000000").unwrap())
    );
    for bad in ["", "0x10", "1.5", "10 000", "-1", "1e22", "+5"] {
        assert!(parse_value_wei(bad).is_err(), "{bad:?} must be refused");
    }
}

#[test]
fn sponsored_transfer_sends_execute_with_the_value_and_empty_data() {
    let s = scripted(true, true);
    let value = U256::from_dec_str("10000000000000000000000").unwrap();
    let (target, v, data) = transfer_call(addr(ACCOUNT), addr(MEMBER), value).unwrap();
    let p = CallPlan { target, value: v, data, ..plan(0) };
    let out = run(&s, true, &p, true).expect("sent");
    assert_eq!(out.success, Some(true));
    // The account simulates the same plain send it will make: value set, no data.
    let sim = &s.params("node", "eth_call")[0][0];
    assert_eq!(sim["to"], json!(format_address(addr(MEMBER))));
    assert_eq!(sim["value"], json!("0x21e19e0c9bab2400000"));
    assert_eq!(sim["data"], json!("0x"));
    let op = &s.params("bundler", "eth_sendUserOperation")[0][0];
    let want = format!("0x{}", hex::encode(execute_calldata(addr(MEMBER), value, &[])));
    assert_eq!(op["callData"], json!(want));
    assert_eq!(op["paymaster"], json!(format_address(addr(PM))));
}

#[test]
fn a_transfer_dry_run_asks_the_sponsor_for_a_stub_only() {
    let s = scripted(true, true);
    let (target, v, data) = transfer_call(addr(ACCOUNT), addr(MEMBER), U256::one()).unwrap();
    let out = run(&s, true, &CallPlan { target, value: v, data, ..plan(0) }, false).expect("dry run");
    assert!(!out.sent);
    assert_eq!(s.params("paymaster", "pm_getPaymasterStubData").len(), 1);
    assert!(s.params("paymaster", "pm_getPaymasterData").is_empty());
    assert!(s.params("bundler", "eth_sendUserOperation").is_empty());
}

#[test]
fn signer_pairs_are_checked_against_the_accounts_stored_signers() {
    let pair = SignerPair::from_seeds(1, &[3u8; 32], &[5u8; 32]).unwrap();
    let other = [0x11u8; 32];
    // signers() answers abi.encode(bytes32[]): offset, length, then the key hashes.
    let encode = |hs: &[[u8; 32]]| {
        let mut b = Vec::new();
        b.extend_from_slice(&word_u256(U256::from(32u64)));
        b.extend_from_slice(&word_u256(U256::from(hs.len())));
        for h in hs {
            b.extend_from_slice(h);
        }
        b
    };
    let good = encode(&[other, pair.pq_public_key_hash()]);
    assert_eq!(check_signer_hashes(&good, std::slice::from_ref(&pair)), Ok(()));
    let swapped = encode(&[pair.pq_public_key_hash(), other]);
    let e = check_signer_hashes(&swapped, std::slice::from_ref(&pair)).unwrap_err();
    assert!(e.contains("signer 1"), "{e}");
    let short = encode(&[other]);
    let e = check_signer_hashes(&short, std::slice::from_ref(&pair)).unwrap_err();
    assert!(e.contains("1 signers"), "{e}");
    assert!(check_signer_hashes(&[0u8; 7], std::slice::from_ref(&pair)).is_err());
}

#[test]
fn the_effective_uid_is_read_on_this_platform() {
    // Linux reads /proc/self/status; other unix asks the OS. Either way a number comes back.
    assert!(current_effective_uid().is_ok());
}


#[test]
fn the_bundler_client_carries_the_creation_proof_header() {
    // The gate admits a keyless sponsored op from a deployed account only with the account's
    // createAccount data in this header (citrate-bundler gate/src/anon-sponsored.ts).
    let plain = HttpRpc::new("https://bundler.example/rpc", None, false).unwrap();
    assert!(plain.extra_headers().is_empty());
    let with = plain.with_creation_proof(&[0xab, 0x01]);
    assert_eq!(
        with.extra_headers(),
        &[("x-citrate-pq-account-creation".to_string(), "0xab01".to_string())]
    );
}

#[test]
fn pre_verification_gas_covers_the_real_signatures_the_estimate_did_not_see() {
    // The estimate is made over zero-filled signature placeholders (4 gas a byte); the op that is
    // sent carries real signatures (16 gas a byte). The bundler refuses a preVerificationGas that
    // does not pay for the difference, so it is added: 12 gas for every placeholder zero byte.
    let s = scripted(true, true);
    let (target, v, data) = transfer_call(addr(ACCOUNT), addr(MEMBER), U256::one()).unwrap();
    run(&s, true, &CallPlan { target, value: v, data, ..plan(0) }, true).expect("sent");
    let est = &s.params("bundler", "eth_estimateUserOperationGas")[0][0];
    let placeholder_zeros = |k: &str| {
        parse_hex_bytes(&est[k], k).unwrap().iter().filter(|b| **b == 0).count() as u64
    };
    let zeros = placeholder_zeros("signature") + placeholder_zeros("paymasterData");
    assert!(zeros >= MLDSA65_SIG_LEN as u64);
    let sent = &s.params("bundler", "eth_sendUserOperation")[0][0];
    let got = parse_qty(&sent["preVerificationGas"], "preVerificationGas").unwrap();
    // The scripted estimate answers 0x20000.
    assert_eq!(got, U256::from(0x20000u64 * 11 / 10 + 12 * zeros));
}
