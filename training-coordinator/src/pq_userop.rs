//! Sending one contract call as an ERC-4337 v0.7 UserOperation from a hybrid PQAccount
//! (owner round 8 item 4, CUTOVER G-16).
//!
//! On the TOK1B chain a plain EOA may only call the PQAccount factory or the EntryPoint, so the
//! FL coordinator's chain writes (FederatedRoundLedger `registerCluster` / `commitRound`,
//! WorkMarket `postPayout` / `claimBond` / `withdraw`) leave from the block-0 PQAccounts
//! `role:FLCommitter` and `role:FLCoordinator` as `PQAccount.execute(target, value, data)`
//! UserOps, submitted through the bundler and, when a paymaster service is named, sponsored by
//! the block-0 Tok1bVerifyingPaymaster (ERC-7677 `pm_getPaymasterStubData` /
//! `pm_getPaymasterData`, citrate-bundler `sponsor/`).
//!
//! The account signature is what `PQAccount.validateUserOp` checks (citrate-chain
//! `contracts/src/aa/pq/PQAccount.sol`, ADR_PQ_ACCOUNTS 13.1): `abi.encode(PQSig[] pq,
//! bytes[] ecdsa)`, one hybrid PAIR per signer: an ML-DSA-65 signature (FIPS 204, context
//! `citrate-pq-account/v1/userop`, libcrux-ml-dsa =0.0.12 portable, the chain's 0x0123 backend
//! and pin) AND that signer's own secp256k1 EIP-191 signature over the userOpHash. Each ML-DSA
//! signature is verified locally before anything is sent.
//!
//! Keys arrive only through `op run` (references by item ID, never values): per signer index i,
//! `FL_PQ_SIGNER_<i>_MLDSA65_SEED` and `FL_PQ_SIGNER_<i>_SECP256K1_SEED` (64 hex each: the
//! ceremony kit's `signer_<i>_ml_dsa_65_seed` / `signer_<i>_secp256k1_seed`). Each is read once,
//! removed from the environment and held in zeroizing buffers; no value is ever printed.
//!
//! # Data sources (Rule 7)
//! | Read | Source |
//! |---|---|
//! | chain id, account code, simulation, gas price, call gas | the Citrate node (`eth_chainId`, `eth_getCode`, `eth_call` from the account, `eth_gasPrice`, `eth_estimateGas`) |
//! | account nonce | `EntryPoint.getNonce(account, 0)` by `eth_call` |
//! | verification / pre-verification gas | the bundler (`eth_estimateUserOperationGas`) |
//! | paymaster fields | the sponsor service (ERC-7677) |
//! | inclusion and success | the bundler (`eth_getUserOperationReceipt`) |

use std::time::Duration;

use async_trait::async_trait;
use ethereum_types::{H160, U256};
use serde_json::{json, Value};
use sha3::{Digest, Keccak256};
use zeroize::Zeroizing;

use citrate_training_worker::wallet::Wallet;

/// PQAccount CTX_USEROP.
pub const CTX_USEROP: &[u8] = b"citrate-pq-account/v1/userop";
pub const MLDSA65_PK_LEN: usize = 1952;
pub const MLDSA65_SIG_LEN: usize = 3309;
/// Tok1bVerifyingPaymaster paymasterData after the 52-byte head (window + pk + signature).
pub const PAYMASTER_DATA_LEN: usize = 12 + MLDSA65_PK_LEN + MLDSA65_SIG_LEN;
/// PQAccount.MAX_SIGNERS.
pub const MAX_SIGNERS: usize = 16;

pub const EXECUTE_SIG: &str = "execute(address,uint256,bytes)";
pub const GET_NONCE_SIG: &str = "getNonce(address,uint192)";
pub const REGISTER_CLUSTER_SIG: &str =
    "registerCluster(bytes32,(uint16,uint32,uint8,int64,int64,uint8,uint8,uint64))";
pub const COMMIT_ROUND_SIG: &str =
    "commitRound((bytes32,uint64,bytes32,bytes32,uint16,uint64,bytes32,bytes32,uint32,bytes32))";
pub const POST_PAYOUT_SIG: &str = "postPayout(uint256,bytes32,uint64,uint8)";
pub const CLAIM_BOND_SIG: &str = "claimBond(uint256)";
pub const WITHDRAW_SIG: &str = "withdraw()";

/// secp256k1 n / 2 (big-endian): a co-signature with a larger s is refused by PQAccount.
pub const SECP256K1_HALF_N: [u8; 32] = [
    0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x5d, 0x57, 0x6e, 0x73, 0x57, 0xa4, 0x50, 0x1d, 0xdf, 0xe9, 0x2f, 0x46, 0x68, 0x1b, 0x20, 0xa0,
];

/// Gas the `execute` wrapper adds around the inner call.
const EXECUTE_OVERHEAD_GAS: u64 = 50_000;
/// Calldata gas a real signature byte costs over a zero placeholder byte (16 - 4, EIP-2028).
const PLACEHOLDER_ZERO_BYTE_GAS: u64 = 12;
/// Floor for the account's verification gas per signer pair (0x0123 + calldata + ecrecover).
const VERIFICATION_GAS_PER_SIGNER: u64 = 150_000;

pub fn keccak(data: &[u8]) -> [u8; 32] {
    Keccak256::digest(data).into()
}

pub fn selector(sig: &str) -> [u8; 4] {
    let h = keccak(sig.as_bytes());
    [h[0], h[1], h[2], h[3]]
}

pub fn register_cluster_selector() -> [u8; 4] {
    selector(REGISTER_CLUSTER_SIG)
}

// ------------------------------------------------------------------------------------------------
// Minimal ABI encoding (static words, bytes, arrays, tuples): enough for execute, the UserOp hash
// and the account signature, pinned by the contract goldens in the tests.
// ------------------------------------------------------------------------------------------------

#[derive(Clone)]
enum Tok {
    Word([u8; 32]),
    Bytes(Vec<u8>),
    Array(Vec<Tok>),
    Tuple(Vec<Tok>),
}

impl Tok {
    fn is_dynamic(&self) -> bool {
        match self {
            Tok::Word(_) => false,
            Tok::Bytes(_) | Tok::Array(_) => true,
            Tok::Tuple(ts) => ts.iter().any(Tok::is_dynamic),
        }
    }
}

fn word_u256(v: U256) -> [u8; 32] {
    let mut w = [0u8; 32];
    v.to_big_endian(&mut w);
    w
}

fn word_addr(a: H160) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..].copy_from_slice(a.as_bytes());
    w
}

fn encode_seq(ts: &[Tok]) -> Vec<u8> {
    let head_len: usize = ts
        .iter()
        .map(|t| if t.is_dynamic() { 32 } else { static_len(t) })
        .sum();
    let mut head = Vec::with_capacity(head_len);
    let mut tail = Vec::new();
    for t in ts {
        if t.is_dynamic() {
            head.extend_from_slice(&word_u256(U256::from(head_len + tail.len())));
            tail.extend(encode_one(t));
        } else {
            head.extend(encode_one(t));
        }
    }
    head.extend(tail);
    head
}

fn static_len(t: &Tok) -> usize {
    match t {
        Tok::Word(_) => 32,
        Tok::Tuple(ts) => ts.iter().map(static_len).sum(),
        _ => 32,
    }
}

fn encode_one(t: &Tok) -> Vec<u8> {
    match t {
        Tok::Word(w) => w.to_vec(),
        Tok::Bytes(b) => {
            let mut out = word_u256(U256::from(b.len())).to_vec();
            out.extend_from_slice(b);
            out.resize(32 + b.len().div_ceil(32) * 32, 0);
            out
        }
        Tok::Array(ts) => {
            let mut out = word_u256(U256::from(ts.len())).to_vec();
            out.extend(encode_seq(ts));
            out
        }
        Tok::Tuple(ts) => encode_seq(ts),
    }
}

/// `PQAccount.execute(dest, value, data)` calldata.
pub fn execute_calldata(dest: H160, value: U256, data: &[u8]) -> Vec<u8> {
    let mut out = selector(EXECUTE_SIG).to_vec();
    out.extend(encode_seq(&[
        Tok::Word(word_addr(dest)),
        Tok::Word(word_u256(value)),
        Tok::Bytes(data.to_vec()),
    ]));
    out
}

/// `EntryPoint.getNonce(account, 0)` calldata.
pub fn get_nonce_calldata(account: H160) -> Vec<u8> {
    let mut out = selector(GET_NONCE_SIG).to_vec();
    out.extend_from_slice(&word_addr(account));
    out.extend_from_slice(&[0u8; 32]);
    out
}

// ------------------------------------------------------------------------------------------------
// The UserOperation and its hash (EntryPoint v0.7 UserOperationLib).
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedUserOp {
    pub sender: H160,
    pub nonce: U256,
    pub init_code: Vec<u8>,
    pub call_data: Vec<u8>,
    pub account_gas_limits: [u8; 32],
    pub pre_verification_gas: U256,
    pub gas_fees: [u8; 32],
    pub paymaster_and_data: Vec<u8>,
    pub signature: Vec<u8>,
}

/// `hi << 128 | lo` as a 32-byte word (accountGasLimits = verification|call, gasFees =
/// priority|max).
pub fn pack_u128_pair(hi: u128, lo: u128) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[..16].copy_from_slice(&hi.to_be_bytes());
    w[16..].copy_from_slice(&lo.to_be_bytes());
    w
}

/// `EntryPoint.getUserOpHash(op)` for `entry_point` on `chain_id`.
pub fn user_op_hash(op: &PackedUserOp, entry_point: H160, chain_id: u64) -> [u8; 32] {
    let inner = encode_seq(&[
        Tok::Word(word_addr(op.sender)),
        Tok::Word(word_u256(op.nonce)),
        Tok::Word(keccak(&op.init_code)),
        Tok::Word(keccak(&op.call_data)),
        Tok::Word(op.account_gas_limits),
        Tok::Word(word_u256(op.pre_verification_gas)),
        Tok::Word(op.gas_fees),
        Tok::Word(keccak(&op.paymaster_and_data)),
    ]);
    keccak(&encode_seq(&[
        Tok::Word(keccak(&inner)),
        Tok::Word(word_addr(entry_point)),
        Tok::Word(word_u256(U256::from(chain_id))),
    ]))
}

// ------------------------------------------------------------------------------------------------
// The account signature.
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqSigPart {
    pub index: u8,
    pub pk: Vec<u8>,
    pub sig: Vec<u8>,
}

/// `abi.encode(PQSig[] pq, bytes[] ecdsa)`, `ecdsa[k]` belonging to `pq[k]`.
pub fn encode_account_signature(pq: &[PqSigPart], ecdsa: &[Vec<u8>]) -> Vec<u8> {
    let parts = pq
        .iter()
        .map(|p| {
            Tok::Tuple(vec![
                Tok::Word(word_u256(U256::from(p.index))),
                Tok::Bytes(p.pk.clone()),
                Tok::Bytes(p.sig.clone()),
            ])
        })
        .collect();
    let ecs = ecdsa.iter().map(|e| Tok::Bytes(e.clone())).collect();
    encode_seq(&[Tok::Array(parts), Tok::Array(ecs)])
}

fn read_word(b: &[u8], at: usize) -> Option<U256> {
    b.get(at..at + 32).map(U256::from_big_endian)
}

fn read_usize(b: &[u8], at: usize) -> Option<usize> {
    let v = read_word(b, at)?;
    (v <= U256::from(u32::MAX)).then(|| v.as_usize())
}

fn read_bytes(b: &[u8], at: usize) -> Option<Vec<u8>> {
    let len = read_usize(b, at)?;
    b.get(at + 32..at + 32 + len).map(|s| s.to_vec())
}

/// Decodes [`encode_account_signature`] (a sanity check of what is about to be sent).
pub fn decode_account_signature(b: &[u8]) -> Option<(Vec<PqSigPart>, Vec<Vec<u8>>)> {
    let pq_at = read_usize(b, 0)?;
    let ec_at = read_usize(b, 32)?;
    let n = read_usize(b, pq_at)?;
    let base = pq_at + 32;
    let mut pq = Vec::with_capacity(n.min(MAX_SIGNERS));
    for k in 0..n {
        let t = base + read_usize(b, base + 32 * k)?;
        let index = read_usize(b, t)?;
        pq.push(PqSigPart {
            index: u8::try_from(index).ok()?,
            pk: read_bytes(b, t + read_usize(b, t + 32)?)?,
            sig: read_bytes(b, t + read_usize(b, t + 64)?)?,
        });
    }
    let m = read_usize(b, ec_at)?;
    let ebase = ec_at + 32;
    let mut ecs = Vec::with_capacity(m.min(MAX_SIGNERS));
    for k in 0..m {
        ecs.push(read_bytes(b, ebase + read_usize(b, ebase + 32 * k)?)?);
    }
    Some((pq, ecs))
}

/// keccak256("\x19Ethereum Signed Message:\n32" || digest): what each classical co-signer signs.
pub fn eip191_digest(digest: &[u8; 32]) -> [u8; 32] {
    let mut m = b"\x19Ethereum Signed Message:\n32".to_vec();
    m.extend_from_slice(digest);
    keccak(&m)
}

/// ML-DSA-65 verify of `sig` over a 32-byte digest under `ctx` (what 0x0123 decides).
pub fn mldsa65_verify(pk: &[u8], ctx: &[u8], digest: &[u8; 32], sig: &[u8]) -> bool {
    use libcrux_ml_dsa::ml_dsa_65::{verify, MLDSA65Signature, MLDSA65VerificationKey};
    let (Ok(pk), Ok(sig)) = (
        <[u8; MLDSA65_PK_LEN]>::try_from(pk),
        <[u8; MLDSA65_SIG_LEN]>::try_from(sig),
    ) else {
        return false;
    };
    verify(
        &MLDSA65VerificationKey::new(pk),
        digest,
        ctx,
        &MLDSA65Signature::new(sig),
    )
    .is_ok()
}

/// Expand a seed into a zeroizing ML-DSA-65 signing key and its public key.
fn expand(seed: &Zeroizing<[u8; 32]>) -> (Zeroizing<[u8; 4032]>, [u8; MLDSA65_PK_LEN]) {
    let mut sk = Zeroizing::new([0u8; 4032]);
    let mut pk = [0u8; MLDSA65_PK_LEN];
    libcrux_ml_dsa::ml_dsa_65::portable::generate_key_pair_mut(**seed, &mut sk, &mut pk);
    (sk, pk)
}

/// One hybrid signer pair of the account (its index in the account's signer list).
pub struct SignerPair {
    index: u8,
    mldsa_seed: Zeroizing<[u8; 32]>,
    pk: Vec<u8>,
    ecdsa: Wallet,
}

fn hex32(raw: &str) -> Option<Zeroizing<[u8; 32]>> {
    let t = raw.trim().trim_start_matches("0x");
    if t.len() != 64 || !t.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(t, out.as_mut()).ok()?;
    Some(out)
}

impl SignerPair {
    pub fn from_seeds(
        index: u8,
        mldsa_seed: &[u8; 32],
        secp256k1_key: &[u8; 32],
    ) -> Result<Self, String> {
        if usize::from(index) >= MAX_SIGNERS {
            return Err(format!(
                "signer index {index} is past the account's {MAX_SIGNERS} signers"
            ));
        }
        if mldsa_seed.iter().all(|b| *b == 0) || secp256k1_key.iter().all(|b| *b == 0) {
            return Err(format!("signer {index}: an all-zero seed is refused"));
        }
        let seed = Zeroizing::new(*mldsa_seed);
        let (_sk, pk) = expand(&seed);
        let pk = pk.to_vec();
        let key_hex = Zeroizing::new(format!("0x{}", hex::encode(secp256k1_key)));
        let ecdsa = Wallet::from_hex(&key_hex)
            .map_err(|_| format!("signer {index}: the secp256k1 key is not valid"))?;
        Ok(Self {
            index,
            mldsa_seed: seed,
            pk,
            ecdsa,
        })
    }

    /// Reads `FL_PQ_SIGNER_<i>_MLDSA65_SEED` and `FL_PQ_SIGNER_<i>_SECP256K1_SEED` once, removes
    /// both from the environment, and never echoes a value in an error.
    pub fn from_env(index: u8) -> Result<Self, String> {
        let pq_name = format!("FL_PQ_SIGNER_{index}_MLDSA65_SEED");
        let ec_name = format!("FL_PQ_SIGNER_{index}_SECP256K1_SEED");
        let pq = std::env::var(&pq_name).ok().map(Zeroizing::new);
        let ec = std::env::var(&ec_name).ok().map(Zeroizing::new);
        std::env::remove_var(&pq_name);
        std::env::remove_var(&ec_name);
        let pq = pq
            .and_then(|v| hex32(&v))
            .ok_or_else(|| format!("{pq_name} is missing or not 64 hex"))?;
        let ec = ec
            .and_then(|v| hex32(&v))
            .ok_or_else(|| format!("{ec_name} is missing or not 64 hex"))?;
        Self::from_seeds(index, &pq, &ec)
    }

    pub fn index(&self) -> u8 {
        self.index
    }

    pub fn public_key(&self) -> &[u8] {
        &self.pk
    }

    /// keccak256 of the ML-DSA-65 public key (the account's `signers[index]`).
    pub fn pq_public_key_hash(&self) -> [u8; 32] {
        keccak(&self.pk)
    }

    /// The classical co-signer address (the account's `signerCosigners[index]`).
    pub fn cosigner(&self) -> H160 {
        self.ecdsa.address()
    }

    /// The pair's two halves over `user_op_hash`: ML-DSA-65 under CTX_USEROP (verified locally)
    /// and the EIP-191 secp256k1 signature (v = 27/28, low-s).
    pub fn sign(&self, user_op_hash: &[u8; 32]) -> Result<(PqSigPart, Vec<u8>), String> {
        let mut rnd = Zeroizing::new([0u8; 32]);
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, rnd.as_mut());
        // The expanded key lives in a zeroizing buffer for this one call (as in citrate-chain
        // wallet-sdk): generate_key_pair_mut / sign_mut write into caller-owned memory.
        let (sk, _pk) = expand(&self.mldsa_seed);
        let mut sig = [0u8; MLDSA65_SIG_LEN];
        libcrux_ml_dsa::ml_dsa_65::portable::sign_mut(
            &sk,
            user_op_hash,
            CTX_USEROP,
            *rnd,
            &mut sig,
        )
        .map_err(|_| format!("signer {}: ML-DSA-65 signing failed", self.index))?;
        let sig = sig.to_vec();
        if !mldsa65_verify(&self.pk, CTX_USEROP, user_op_hash, &sig) {
            return Err(format!(
                "signer {}: the ML-DSA-65 signature failed its local verification",
                self.index
            ));
        }
        let mut ec = self
            .ecdsa
            .sign_digest_recoverable(&eip191_digest(user_op_hash))
            .map_err(|_| format!("signer {}: secp256k1 signing failed", self.index))?;
        if U256::from_big_endian(&ec[32..64]) > U256::from_big_endian(&SECP256K1_HALF_N) {
            return Err(format!("signer {}: high-s co-signature", self.index));
        }
        ec[64] += 27;
        Ok((
            PqSigPart {
                index: self.index,
                pk: self.pk.clone(),
                sig,
            },
            ec.to_vec(),
        ))
    }
}

/// `--signers 0,2,4`: strictly increasing indices below MAX_SIGNERS (the contract's order rule).
pub fn parse_signer_list(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for p in s.split(',') {
        let i: u8 = p
            .trim()
            .parse()
            .map_err(|_| format!("signer index {p:?} is not a number"))?;
        if usize::from(i) >= MAX_SIGNERS {
            return Err(format!("signer index {i} is past {MAX_SIGNERS}"));
        }
        if out.last().is_some_and(|l| *l >= i) {
            return Err("signer indices must be strictly increasing".into());
        }
        out.push(i);
    }
    if out.is_empty() {
        return Err("at least one signer index".into());
    }
    Ok(out)
}

pub fn parse_address(s: &str) -> Option<H160> {
    let t = s.trim().strip_prefix("0x")?;
    if t.len() != 40 {
        return None;
    }
    let mut a = [0u8; 20];
    hex::decode_to_slice(t, &mut a).ok()?;
    Some(H160::from(a))
}

pub fn format_address(a: H160) -> String {
    format!("0x{}", hex::encode(a.as_bytes()))
}

fn qty(v: U256) -> String {
    format!("0x{v:x}")
}

fn parse_qty(v: &Value, name: &str) -> Result<U256, String> {
    let s = v
        .as_str()
        .ok_or_else(|| format!("{name} is not a hex quantity"))?;
    U256::from_str_radix(s.trim_start_matches("0x"), 16)
        .map_err(|_| format!("{name} is not a hex quantity"))
}

fn parse_hex_bytes(v: &Value, name: &str) -> Result<Vec<u8>, String> {
    let s = v.as_str().ok_or_else(|| format!("{name} is not hex"))?;
    hex::decode(s.trim_start_matches("0x")).map_err(|_| format!("{name} is not hex"))
}

/// https always; plain http only for a loopback/private devnet address with the explicit flag.
pub fn check_url(url: &str, allow_plaintext_local: bool) -> Result<(), String> {
    let u = url::Url::parse(url).map_err(|_| format!("{url} is not a URL"))?;
    match u.scheme() {
        "https" => Ok(()),
        "http" => {
            let private = match u.host() {
                Some(url::Host::Ipv4(ip)) => ip.is_loopback() || ip.is_private(),
                Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
                Some(url::Host::Domain(d)) => d == "localhost",
                None => false,
            };
            if allow_plaintext_local && private {
                Ok(())
            } else {
                Err(format!("{url}: plain http only for a private devnet address with --allow-plaintext-local"))
            }
        }
        _ => Err(format!("{url}: https only")),
    }
}

// ------------------------------------------------------------------------------------------------
// JSON-RPC.
// ------------------------------------------------------------------------------------------------

#[async_trait]
pub trait Rpc: Send + Sync {
    async fn call(&self, method: &str, params: Value) -> Result<Value, String>;
}

/// JSON-RPC over the workspace TLS policy (`citrate-pq-tls`): X25519MLKEM768 only for https.
pub struct HttpRpc {
    url: String,
    bearer: Option<Zeroizing<String>>,
    headers: Vec<(String, String)>,
    client: reqwest::Client,
}

/// The bundler gate's header for a deployed account's `createAccount` data: its proof that a
/// keyless sponsored op comes from a block-0-factory PQAccount (citrate-bundler
/// `gate/src/anon-sponsored.ts`). The gate ignores it for a caller with an API key.
pub const CREATION_PROOF_HEADER: &str = "x-citrate-pq-account-creation";

impl HttpRpc {
    pub fn new(
        url: &str,
        bearer: Option<Zeroizing<String>>,
        allow_plaintext_local: bool,
    ) -> Result<Self, String> {
        check_url(url, allow_plaintext_local)?;
        let tls = citrate_pq_tls::client_config(citrate_pq_tls::KxPolicy::HybridOnly)
            .map_err(|e| e.to_string())?;
        let client = citrate_pq_tls::client_with_tls(Duration::from_secs(30), tls);
        Ok(Self {
            url: url.to_string(),
            bearer,
            headers: Vec::new(),
            client,
        })
    }

    /// Send the account's `createAccount` factoryData with every call (see
    /// [`CREATION_PROOF_HEADER`]). It is public data from the ceremony book.
    pub fn with_creation_proof(mut self, factory_data: &[u8]) -> Self {
        self.headers.push((
            CREATION_PROOF_HEADER.to_string(),
            format!("0x{}", hex::encode(factory_data)),
        ));
        self
    }

    /// The extra headers every call carries.
    pub fn extra_headers(&self) -> &[(String, String)] {
        &self.headers
    }
}

#[async_trait]
impl Rpc for HttpRpc {
    async fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let mut req = self
            .client
            .post(&self.url)
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}));
        if let Some(b) = &self.bearer {
            req = req.bearer_auth(b.as_str());
        }
        for (k, v) in &self.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let r = req
            .send()
            .await
            .map_err(|e| format!("{method}: {}", e.without_url()))?;
        let v: Value = r
            .json()
            .await
            .map_err(|_| format!("{method}: the answer is not JSON"))?;
        if let Some(e) = v.get("error") {
            return Err(format!("{method}: {e}"));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }
}

// ------------------------------------------------------------------------------------------------
// v0.7 unpacked (RPC) form.
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OpFields {
    sender: H160,
    nonce: U256,
    call_data: Vec<u8>,
    call_gas: U256,
    verification_gas: U256,
    pre_verification_gas: U256,
    max_fee: U256,
    max_priority: U256,
    paymaster: Option<(H160, U256, U256, Vec<u8>)>,
    signature: Vec<u8>,
}

impl OpFields {
    fn unpacked(&self) -> Value {
        let mut v = json!({
            "sender": format_address(self.sender),
            "nonce": qty(self.nonce),
            "callData": format!("0x{}", hex::encode(&self.call_data)),
            "callGasLimit": qty(self.call_gas),
            "verificationGasLimit": qty(self.verification_gas),
            "preVerificationGas": qty(self.pre_verification_gas),
            "maxFeePerGas": qty(self.max_fee),
            "maxPriorityFeePerGas": qty(self.max_priority),
            "signature": format!("0x{}", hex::encode(&self.signature)),
        });
        if let Some((pm, vg, pg, data)) = &self.paymaster {
            v["paymaster"] = json!(format_address(*pm));
            v["paymasterVerificationGasLimit"] = json!(qty(*vg));
            v["paymasterPostOpGasLimit"] = json!(qty(*pg));
            v["paymasterData"] = json!(format!("0x{}", hex::encode(data)));
        }
        v
    }
}

fn u128_of(v: U256, name: &str) -> Result<u128, String> {
    (v <= U256::from(u128::MAX))
        .then(|| v.as_u128())
        .ok_or_else(|| format!("{name} exceeds uint128"))
}

/// The packed form of a v0.7 unpacked op (what the EntryPoint hashes).
pub fn unpacked_to_packed(v: &Value) -> Result<PackedUserOp, String> {
    let sender = parse_address(v["sender"].as_str().unwrap_or_default())
        .ok_or("sender is not an address")?;
    let mut init_code = Vec::new();
    if let Some(f) = v.get("factory").and_then(Value::as_str) {
        init_code.extend_from_slice(
            parse_address(f)
                .ok_or("factory is not an address")?
                .as_bytes(),
        );
        init_code.extend(parse_hex_bytes(&v["factoryData"], "factoryData")?);
    }
    let mut pmd = Vec::new();
    if let Some(p) = v.get("paymaster").and_then(Value::as_str) {
        pmd.extend_from_slice(
            parse_address(p)
                .ok_or("paymaster is not an address")?
                .as_bytes(),
        );
        pmd.extend_from_slice(
            &u128_of(
                parse_qty(&v["paymasterVerificationGasLimit"], "pmv")?,
                "pmv",
            )?
            .to_be_bytes(),
        );
        pmd.extend_from_slice(
            &u128_of(parse_qty(&v["paymasterPostOpGasLimit"], "pmp")?, "pmp")?.to_be_bytes(),
        );
        pmd.extend(parse_hex_bytes(&v["paymasterData"], "paymasterData")?);
    }
    Ok(PackedUserOp {
        sender,
        nonce: parse_qty(&v["nonce"], "nonce")?,
        init_code,
        call_data: parse_hex_bytes(&v["callData"], "callData")?,
        account_gas_limits: pack_u128_pair(
            u128_of(
                parse_qty(&v["verificationGasLimit"], "verificationGasLimit")?,
                "vgl",
            )?,
            u128_of(parse_qty(&v["callGasLimit"], "callGasLimit")?, "cgl")?,
        ),
        pre_verification_gas: parse_qty(&v["preVerificationGas"], "preVerificationGas")?,
        gas_fees: pack_u128_pair(
            u128_of(
                parse_qty(&v["maxPriorityFeePerGas"], "maxPriorityFeePerGas")?,
                "prio",
            )?,
            u128_of(parse_qty(&v["maxFeePerGas"], "maxFeePerGas")?, "fee")?,
        ),
        paymaster_and_data: pmd,
        signature: parse_hex_bytes(&v["signature"], "signature")?,
    })
}

// ------------------------------------------------------------------------------------------------
// The send.
// ------------------------------------------------------------------------------------------------

/// One call the account makes: `execute(target, value, data)`.
#[derive(Debug, Clone)]
pub struct CallPlan {
    pub chain_id: u64,
    pub entry_point: H160,
    /// The role PQAccount (`role:FLCommitter` / `role:FLCoordinator`).
    pub account: H160,
    pub target: H160,
    pub value: U256,
    pub data: Vec<u8>,
    /// The account's `createAccount` factoryData from the ceremony book (the sponsor's proof
    /// that the sender is a block-0-factory PQAccount). Needed only for sponsorship.
    pub creation_factory_data: Option<Vec<u8>>,
    /// The book's block-0 paymaster. Required with a sponsor: its answer must name exactly this
    /// contract, so a wrong or compromised sponsor endpoint cannot have the account sign an op
    /// paid and policed by another paymaster.
    pub expected_paymaster: Option<H160>,
}

#[derive(Debug, Clone, Copy)]
pub struct SendOptions {
    /// false = dry run: simulate and estimate, sign and send nothing, spend no sponsorship.
    pub send: bool,
    pub receipt_poll_ms: u64,
    pub receipt_timeout_ms: u64,
    /// Explicit opt-in for a node that refuses eth_call from a contract (EIP-3607 on
    /// simulations): skip only the account pre-simulation and use this inner call gas.
    pub unsimulated_call_gas: Option<u64>,
    /// Self-paid ops only: refuse when verification + call + pre-verification gas exceeds this
    /// (the account's own SALT pays; a bad estimate must not drain it).
    pub max_self_paid_gas: u64,
}

/// Default self-paid gas cap: ample for one FL call from a 3-of-5 account (~2.8M on the devnet).
pub const DEFAULT_MAX_SELF_PAID_GAS: u64 = 4_000_000;

/// The env seeds stay readable in /proc/<pid>/environ by root and by the same uid, so the tool
/// never runs as root; the deploy runs it as a dedicated user with nothing else on the host
/// (deploy/coordinator/FL_COORDINATOR_DEPLOY.md 4c).
pub fn check_dedicated_user(euid: u32) -> Result<(), String> {
    if euid == 0 {
        return Err("refusing to run as root: run citrate-fl-pq-send as its dedicated service user \
                    (the signer seeds would be readable in /proc/<pid>/environ by every root process)"
            .into());
    }
    Ok(())
}

/// The effective uid from /proc/self/status text (`Uid: real effective saved fs`).
pub fn effective_uid_from_status(status: &str) -> Option<u32> {
    let line = status.lines().find(|l| l.starts_with("Uid:"))?;
    line.split_whitespace().nth(2)?.parse().ok()
}

/// The effective uid of this process: `/proc/self/status` on Linux (the deploy hosts), the OS
/// call elsewhere on unix (an owner's workstation). Refused where neither exists.
pub fn current_effective_uid() -> Result<u32, String> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status")
            .map_err(|e| format!("/proc/self/status: {e}"))?;
        effective_uid_from_status(&status)
            .ok_or_else(|| "no Uid line in /proc/self/status".to_string())
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        Ok(rustix::process::geteuid().as_raw())
    }
    #[cfg(not(unix))]
    {
        Err("citrate-fl-pq-send runs on unix only (it must know its effective uid)".into())
    }
}

// ------------------------------------------------------------------------------------------------
// A plain SALT transfer from a holder PQAccount (`transfer`). The sponsor admits it only under a
// native-transfer rule that names the account in `senders` with a `maxValueWei`, and only to
// another block-0-factory PQAccount (citrate-bundler sponsor/src/calldata-policy.ts).
// ------------------------------------------------------------------------------------------------

pub const SIGNERS_SIG: &str = "signers()";

/// `--value-wei`: whole wei in decimal digits only (no sign, no hex, no exponent, no spaces), so
/// an amount is never read in another unit or base than the one typed.
pub fn parse_value_wei(s: &str) -> Result<U256, String> {
    if s.is_empty() || s.len() > 78 || !s.bytes().all(|c| c.is_ascii_digit()) {
        return Err("--value-wei is not a whole number of wei in decimal digits".into());
    }
    U256::from_dec_str(s).map_err(|_| "--value-wei does not fit 256 bits".to_string())
}

/// `execute(to, value, "")`: the (target, value, data) of a plain transfer. Refuses a zero
/// value, the zero address and a send to the account itself before anything else runs.
pub fn transfer_call(
    account: H160,
    to: H160,
    value: U256,
) -> Result<(H160, U256, Vec<u8>), String> {
    if value.is_zero() {
        return Err("a transfer must move a value above zero".into());
    }
    if to == H160::zero() {
        return Err("refusing to transfer to the zero address".into());
    }
    if to == account {
        return Err("refusing to transfer from the account to itself".into());
    }
    Ok((to, value, Vec::new()))
}

/// The account's `signers()` answer (`abi.encode(bytes32[])`) against the loaded pairs: each
/// pair's ML-DSA-65 public key must hash to the entry at its `--signers` index. A pair loaded
/// under the wrong index would only fail later, inside the bundler, as an opaque signature
/// error; this names the index before anything is signed.
pub fn check_signer_hashes(signers_return: &[u8], pairs: &[SignerPair]) -> Result<(), String> {
    let bad = || "the account's signers() answer is not an ABI bytes32[]".to_string();
    if read_usize(signers_return, 0) != Some(32) {
        return Err(bad());
    }
    let n = read_usize(signers_return, 32).ok_or_else(bad)?;
    if n > MAX_SIGNERS || signers_return.len() != 64 + 32 * n {
        return Err(bad());
    }
    for p in pairs {
        let i = usize::from(p.index());
        if i >= n {
            return Err(format!(
                "signer {i} does not exist: the account has {n} signers"
            ));
        }
        if signers_return[64 + 32 * i..96 + 32 * i] != p.pq_public_key_hash() {
            return Err(format!(
                "signer {i}: the loaded ML-DSA-65 key is not the account's signer at that index \
                 (key hash 0x{})",
                hex::encode(p.pq_public_key_hash())
            ));
        }
    }
    Ok(())
}

/// Read the account's `signers()` from the node and check the loaded pairs against it.
pub async fn check_signers_on_chain(
    node: &dyn Rpc,
    account: H160,
    pairs: &[SignerPair],
) -> Result<(), String> {
    let raw = node
        .call(
            "eth_call",
            json!([{"to": format_address(account), "data": format!("0x{}", hex::encode(selector(SIGNERS_SIG)))}, "latest"]),
        )
        .await?;
    check_signer_hashes(&parse_hex_bytes(&raw, "signers()")?, pairs)
}

#[derive(Debug, Clone)]
pub struct SendOutcome {
    pub sent: bool,
    /// false when the node could not simulate the call from the account (see SendOptions).
    pub simulated: bool,
    pub user_op_hash: [u8; 32],
    pub success: Option<bool>,
    pub tx_hash: Option<String>,
    pub call_gas: U256,
    pub verification_gas: U256,
    pub pre_verification_gas: U256,
    pub sponsored: bool,
}

fn chain_hex(id: u64) -> String {
    format!("0x{id:x}")
}

fn paymaster_fields(v: &Value) -> Result<(H160, U256, U256, Vec<u8>), String> {
    let pm = parse_address(v["paymaster"].as_str().unwrap_or_default())
        .ok_or("the sponsor named no paymaster")?;
    let data = parse_hex_bytes(&v["paymasterData"], "paymasterData")?;
    if data.len() != PAYMASTER_DATA_LEN {
        return Err(format!(
            "paymasterData is {} bytes, not {PAYMASTER_DATA_LEN}",
            data.len()
        ));
    }
    Ok((
        pm,
        parse_qty(
            &v["paymasterVerificationGasLimit"],
            "paymasterVerificationGasLimit",
        )?,
        parse_qty(&v["paymasterPostOpGasLimit"], "paymasterPostOpGasLimit")?,
        data,
    ))
}

/// Simulate, estimate, (sponsor,) sign and submit `plan` as a UserOp; wait for its receipt.
/// Every refusal happens before anything is signed.
pub async fn send_call(
    node: &dyn Rpc,
    bundler: &dyn Rpc,
    paymaster: Option<&dyn Rpc>,
    plan: &CallPlan,
    signers: &[SignerPair],
    opts: SendOptions,
) -> Result<SendOutcome, String> {
    if signers.is_empty() {
        return Err("at least one signer pair".into());
    }
    let got = parse_qty(&node.call("eth_chainId", json!([])).await?, "eth_chainId")?;
    if got != U256::from(plan.chain_id) {
        return Err(format!("node chain id {got} is not {}", plan.chain_id));
    }
    let acct = format_address(plan.account);
    let code = node.call("eth_getCode", json!([acct, "latest"])).await?;
    if matches!(code.as_str(), None | Some("0x") | Some("0x0")) {
        return Err(format!(
            "no code at the account {acct} (not a deployed PQAccount)"
        ));
    }
    let inner = json!({"from": acct, "to": format_address(plan.target), "value": qty(plan.value), "data": format!("0x{}", hex::encode(&plan.data))});
    // Citrate nodes apply EIP-3607 to eth_call / eth_estimateGas, so a call FROM a contract
    // (the account) cannot be simulated there. Refuse unless the operator opted in explicitly.
    let mut simulated = true;
    match node.call("eth_call", json!([inner, "latest"])).await {
        Ok(_) => {}
        Err(e) if e.contains("RejectCallerWithCode") => match opts.unsimulated_call_gas {
            Some(_) => simulated = false,
            None => {
                return Err(format!(
                    "the node refuses eth_call from a contract address (EIP-3607 applied to \
                     simulations), so the call cannot be simulated from the account; fix the node \
                     or pass --unsimulated-call-gas N to skip only this pre-simulation ({e})"
                ))
            }
        },
        Err(e) => return Err(format!("simulation from the account failed: {e}")),
    }
    let nonce_raw = node
        .call("eth_call", json!([{"to": format_address(plan.entry_point), "data": format!("0x{}", hex::encode(get_nonce_calldata(plan.account)))}, "latest"]))
        .await?;
    let nonce = U256::from_big_endian(&parse_hex_bytes(&nonce_raw, "getNonce")?);
    let inner_gas = match (simulated, opts.unsimulated_call_gas) {
        (false, Some(g)) => U256::from(g),
        _ => parse_qty(
            &node.call("eth_estimateGas", json!([inner])).await?,
            "eth_estimateGas",
        )?,
    };
    let gas_price = parse_qty(&node.call("eth_gasPrice", json!([])).await?, "eth_gasPrice")?;

    let n = signers.len() as u64;
    let dummy_sig = encode_account_signature(
        &signers
            .iter()
            .map(|s| PqSigPart {
                index: s.index(),
                pk: s.public_key().to_vec(),
                sig: vec![0u8; MLDSA65_SIG_LEN],
            })
            .collect::<Vec<_>>(),
        &signers
            .iter()
            .map(|_| {
                let mut e = vec![0u8; 65];
                e[64] = 27;
                e
            })
            .collect::<Vec<_>>(),
    );
    let mut op = OpFields {
        sender: plan.account,
        nonce,
        call_data: execute_calldata(plan.target, plan.value, &plan.data),
        call_gas: inner_gas * U256::from(6u64) / U256::from(5u64)
            + U256::from(EXECUTE_OVERHEAD_GAS),
        verification_gas: U256::from(VERIFICATION_GAS_PER_SIGNER * n),
        pre_verification_gas: U256::from(100_000u64),
        max_fee: gas_price * U256::from(2u64),
        max_priority: gas_price,
        paymaster: None,
        signature: dummy_sig,
    };
    let ep = format_address(plan.entry_point);
    let context = match &plan.creation_factory_data {
        Some(fd) => json!({"pqAccount": {"factoryData": format!("0x{}", hex::encode(fd))}}),
        None => json!({}),
    };
    if paymaster.is_some() && plan.expected_paymaster.is_none() {
        return Err("a sponsored send needs the book's paymaster (--paymaster-address)".into());
    }
    let check_pm = |f: (H160, U256, U256, Vec<u8>)| -> Result<(H160, U256, U256, Vec<u8>), String> {
        match plan.expected_paymaster {
            Some(want) if f.0 != want => Err(format!(
                "the sponsor named paymaster {}, not the book's paymaster {}",
                format_address(f.0),
                format_address(want)
            )),
            _ => Ok(f),
        }
    };
    if let Some(pm) = paymaster {
        let stub = pm
            .call(
                "pm_getPaymasterStubData",
                json!([op.unpacked(), ep, chain_hex(plan.chain_id), context]),
            )
            .await?;
        op.paymaster = Some(check_pm(paymaster_fields(&stub)?)?);
    }
    let est = bundler
        .call("eth_estimateUserOperationGas", json!([op.unpacked(), ep]))
        .await?;
    let est_v = parse_qty(&est["verificationGasLimit"], "verificationGasLimit")?;
    let est_p = parse_qty(&est["preVerificationGas"], "preVerificationGas")?;
    let est_c = parse_qty(&est["callGasLimit"], "callGasLimit")?;
    op.verification_gas = (est_v * U256::from(13u64) / U256::from(10u64)).max(op.verification_gas);
    // The estimate saw zero-filled placeholders for the account signature and the sponsor's
    // signature (4 gas a calldata byte); the op that is sent carries real ones (16 gas a byte),
    // and the bundler refuses a preVerificationGas that does not pay for the difference.
    let zeros = |b: &[u8]| b.iter().filter(|x| **x == 0).count() as u64;
    let placeholder_zeros = zeros(&op.signature) + op.paymaster.as_ref().map_or(0, |f| zeros(&f.3));
    op.pre_verification_gas = est_p * U256::from(11u64) / U256::from(10u64)
        + U256::from(PLACEHOLDER_ZERO_BYTE_GAS * placeholder_zeros);
    op.call_gas = op.call_gas.max(est_c);
    if paymaster.is_none() {
        let total = op.verification_gas + op.call_gas + op.pre_verification_gas;
        if total > U256::from(opts.max_self_paid_gas) {
            return Err(format!(
                "self-paid gas {total} (verification + call + pre-verification) is over the cap {} \
                 (--max-self-paid-gas)",
                opts.max_self_paid_gas
            ));
        }
    }
    let mut out = SendOutcome {
        sent: false,
        simulated,
        user_op_hash: [0u8; 32],
        success: None,
        tx_hash: None,
        call_gas: op.call_gas,
        verification_gas: op.verification_gas,
        pre_verification_gas: op.pre_verification_gas,
        sponsored: paymaster.is_some(),
    };
    if !opts.send {
        let packed = unpacked_to_packed(&op.unpacked())?;
        out.user_op_hash = user_op_hash(&packed, plan.entry_point, plan.chain_id);
        return Ok(out);
    }
    if let Some(pm) = paymaster {
        let mut req = op.clone();
        req.paymaster = None;
        let data = pm
            .call(
                "pm_getPaymasterData",
                json!([req.unpacked(), ep, chain_hex(plan.chain_id), context]),
            )
            .await?;
        op.paymaster = Some(check_pm(paymaster_fields(&data)?)?);
    }
    let packed = unpacked_to_packed(&op.unpacked())?;
    let hash = user_op_hash(&packed, plan.entry_point, plan.chain_id);
    let mut pq = Vec::with_capacity(signers.len());
    let mut ecs = Vec::with_capacity(signers.len());
    for s in signers {
        let (p, e) = s.sign(&hash)?;
        pq.push(p);
        ecs.push(e);
    }
    op.signature = encode_account_signature(&pq, &ecs);
    let returned = bundler
        .call("eth_sendUserOperation", json!([op.unpacked(), ep]))
        .await?;
    let local = format!("0x{}", hex::encode(hash));
    if returned.as_str().map(str::to_lowercase) != Some(local.clone()) {
        return Err(format!(
            "the bundler answered userOpHash {returned}, not {local}"
        ));
    }
    out.sent = true;
    out.user_op_hash = hash;
    let deadline = std::time::Instant::now() + Duration::from_millis(opts.receipt_timeout_ms);
    loop {
        let rc = bundler
            .call("eth_getUserOperationReceipt", json!([local]))
            .await?;
        if !rc.is_null() {
            let ok = rc["success"].as_bool().unwrap_or(false);
            out.success = Some(ok);
            out.tx_hash = rc["receipt"]["transactionHash"]
                .as_str()
                .map(str::to_string);
            if !ok {
                return Err(format!(
                    "the UserOp {local} was included but reverted (tx {:?})",
                    out.tx_hash
                ));
            }
            return Ok(out);
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "no receipt for {local} yet; check it before any resend"
            ));
        }
        tokio::time::sleep(Duration::from_millis(opts.receipt_poll_ms)).await;
    }
}

// ------------------------------------------------------------------------------------------------
// The FL calls (the only ones the sender tool builds). Same guards as deploy/coordinator/frl-send.py.
// ------------------------------------------------------------------------------------------------

/// ClusterRules (FederatedRoundLedger.sol): (name, bits, signed).
const RULES: [(&str, u32, bool); 8] = [
    ("minParticipants", 16, false),
    ("chunkDim", 32, false),
    ("valueScaleLog2", 8, false),
    ("thresholdPos", 64, true),
    ("thresholdNeg", 64, true),
    ("confidenceRule", 8, false),
    ("weightRule", 8, false),
    ("challengeWindow", 64, false),
];

fn word_i128(v: i128) -> [u8; 32] {
    let mut w = if v < 0 { [0xffu8; 32] } else { [0u8; 32] };
    w[16..].copy_from_slice(&v.to_be_bytes());
    w
}

/// `registerCluster(keccak256(salt_label), rules)` calldata; returns (salt, data).
pub fn register_cluster_call(
    salt_label: &str,
    rules_csv: &str,
) -> Result<([u8; 32], Vec<u8>), String> {
    let parts: Vec<&str> = rules_csv.split(',').map(str::trim).collect();
    if parts.len() != RULES.len() {
        return Err(format!("--rules needs {} values", RULES.len()));
    }
    let salt = keccak(salt_label.as_bytes());
    let mut data = register_cluster_selector().to_vec();
    data.extend_from_slice(&salt);
    for ((name, bits, signed), p) in RULES.iter().zip(parts) {
        let v: i128 = p
            .parse()
            .map_err(|_| format!("{name}={p:?} is not an integer"))?;
        let (lo, hi) = if *signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        if v < lo || v > hi {
            return Err(format!(
                "{name}={v} does not fit {}{bits}",
                if *signed { "int" } else { "uint" }
            ));
        }
        if *name == "challengeWindow" && v == 0 {
            return Err("challengeWindow must be > 0 (it is in blocks)".into());
        }
        data.extend_from_slice(&word_i128(v));
    }
    Ok((salt, data))
}

/// The `commitRound` calldata of a `citrate-fl-round intent` file, refused unless it is an
/// flCommitRound intent for this chain and ledger.
pub fn commit_intent_call(intent: &Value, chain_id: u64, ledger: H160) -> Result<Vec<u8>, String> {
    if intent["kind"].as_str() != Some("flCommitRound") {
        return Err("the intent is not an flCommitRound intent".into());
    }
    let cid = intent["chain_id"]
        .as_u64()
        .or_else(|| intent["chain_id"].as_str().and_then(|s| s.parse().ok()));
    if cid != Some(chain_id) {
        return Err("the intent is for another chain".into());
    }
    let to = parse_address(intent["to"].as_str().unwrap_or_default())
        .ok_or("the intent has no target")?;
    if to != ledger {
        return Err(format!(
            "the intent targets {}, not the ledger {}",
            format_address(to),
            format_address(ledger)
        ));
    }
    let data = parse_hex_bytes(&intent["data"], "intent data")?;
    if data.get(..4) != Some(&selector(COMMIT_ROUND_SIG)[..]) {
        return Err("the intent's data is not a commitRound call".into());
    }
    Ok(data)
}

/// WorkMarket coordinator calls: `postPayout(id, root, units, depth)` (value = the offer's
/// coordinatorBond, checked by simulation), `claimBond(id)`, `withdraw()`.
pub enum PayoutCall {
    Post {
        offer: U256,
        root: [u8; 32],
        units: u64,
        depth: u8,
    },
    ClaimBond {
        offer: U256,
    },
    Withdraw,
}

pub fn payout_calldata(c: &PayoutCall) -> Vec<u8> {
    match c {
        PayoutCall::Post {
            offer,
            root,
            units,
            depth,
        } => {
            let mut d = selector(POST_PAYOUT_SIG).to_vec();
            d.extend_from_slice(&word_u256(*offer));
            d.extend_from_slice(root);
            d.extend_from_slice(&word_u256(U256::from(*units)));
            d.extend_from_slice(&word_u256(U256::from(*depth)));
            d
        }
        PayoutCall::ClaimBond { offer } => {
            let mut d = selector(CLAIM_BOND_SIG).to_vec();
            d.extend_from_slice(&word_u256(*offer));
            d
        }
        PayoutCall::Withdraw => selector(WITHDRAW_SIG).to_vec(),
    }
}

#[cfg(test)]
mod tests {
    include!("pq_userop_tests.rs");
}
