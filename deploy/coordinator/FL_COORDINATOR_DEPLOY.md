---
created: 2026-11-29T22:40:00Z
branch: docs/v60-l8-wp25-fl-coordinator-deploy-proposal
author: Larry Klosowski (L8 lane, Claude Opus 5.5)
status: infra live 2026-11-30 (droplet, firewall, DNS, Full strict rule, Origin CA cert, Caddy running); the coordinator unit stays disabled until the first-start conditions in PUBLIC_ROUND_1_DRAFT.md
wp: L8-WP25 (AR-E11.2, F-18)
decision: Claude lead, codex/LOG.md 2026-11-29T21:56Z (fl.citrate.ai on a new dedicated droplet)
supersedes: the AWS and KMS custody note of L8-Q1 (owner, 2026-11-29: DigitalOcean + Cloudflare, key in 1Password)
---

# fl.citrate.ai: the FL round coordinator deploy

This document covers the public Citrate round's coordinator: the host, its firewall, the
Cloudflare record, the systemd unit, a health check and the rollback. The owner runs every step.
Nothing here deploys, mints, funds or opens anything.

**What stays off:**

- No funding of the operator address (the WorkMarket/payout key `0xd76A...398c`). The separate
  FRL commit key below holds r1007 testnet gas only (owner decision 2026-11-30).
- `payoutsOpen` stays false.
- Settlement stays `shadow`.

All three remain off until the contracts freeze tag (0.6.1 or 0.6.2) and the G-SEC re-review. The
existing coordinator on `citrate-alf-gateway` (`coordinator.citrate.ai`) keeps serving unpaid group
rounds on its current keystore until the paid cutover in 0.6.1. Nothing on that host changes.

## Inputs

| Item | Value |
|---|---|
| Operator address | `0xd76A68A7d491FdE6404B5F2CE596382f146b398c` (no code on 40204): signs the round catalogue; the WorkMarket/payout key, stays unfunded |
| Key reference | `op://citrate-fl-coordinator/fl-coordinator.workmarket/COORDINATOR_PRIVATE_KEY` (a reference, not a secret) |
| FRL commit address | `0x87837B667118432D88d7cc646e44fE15B2B890F6`: sends `registerCluster` and `commitRound` on FederatedRoundLedger only (section 4b); r1007 testnet gas only |
| FRL commit key reference | `op://citrate-fl-coordinator/fl-coordinator.frl-commit/FRL_COMMIT_PRIVATE_KEY` (a reference, not a secret) |
| 1Password reader | service account `sa-fl-coordinator`, read-only on vault `citrate-fl-coordinator`, which holds only these two items |
| Token location | `/etc/citrate-fl-coordinator/op.env` on the new droplet only (`root:root`, `0600`, one line `OP_SERVICE_ACCOUNT_TOKEN=...`). Never in a repo, an image, droplet user-data, shell history or chat. |
| Chain id | the network profile's chain id (40204 on r1007) |

## 0. Pre-check: the droplet limit (OPS-DOLIMIT)

```sh
doctl account get --format DropletLimit
doctl compute droplet list --format Name --no-header | wc -l
```

If the count already equals the limit, **stop and tell the owner**. Do not co-locate this
coordinator on another droplet.

## 1. The droplet

| Setting | Value |
|---|---|
| Name | `citrate-fl-coordinator` |
| Size | `s-1vcpu-2gb` (the lead's choice; the adapter cache holds up to 1 GiB, so resize to `s-2vcpu-4gb` if memory runs short) |
| Region | the same region as `citrate-alf-gateway` |
| Image | Ubuntu 24.04 LTS, with unattended security upgrades |
| Access | the ops allowlist's SSH keys only, no password login. No other service and no other user's workload on this host. |
| Users | `citrate-fl` (system user, no shell, home `/var/lib/citrate-fl-coordinator`) |
| Software | `citrate-training-coordinator` (built from citrate-compute-pool at the reviewed commit), Caddy, and the 1Password CLI `op` from 1Password's signed apt repository |

## 1b. The coordinator's own Citrate node (SEC6-01, lead decision 2026-11-30)

Aggregation sends every member's rows to a Citrate node's `0x0110` precompile, so the
coordinator aggregates only through its OWN node on this droplet: `citrate-fl-round aggregate`
refuses any `--rpc` that is not loopback, and checks that the node is on the round's chain and
has the round's ledger before it sends a row (compute-pool #66). A challenge runs the same
precompile, so the result replays byte for byte.

- **Size.** A Citrate node needs at least 4 vCPU, 8 GiB and 100 GiB of persistent SSD
  (citrate-chain `docs/ops/PRODUCER_OPERATOR_RUNBOOK.md` section 1). Resize the droplet to at
  least `s-4vcpu-8gb` with a 100 GiB volume before the node is installed.
- **Role.** A plain full node of the TOK1B chain: no mining or producing, no validator key, no
  wallet. RPC stays on its default `127.0.0.1:8545` (citrate-chain `node/src/config.rs`); never
  on a public address and never behind Caddy.
- **Network.** It syncs over outbound P2P (the firewall's outbound rule already allows it). No
  inbound rule is added: a non-producing node does not need inbound TCP 30303.
- **When.** Installed with the 0.6.0 release on the TOK1B genesis (reroll day), never against
  r1007. The aggregation step in section 7 waits until it has synced.
- **Check before the first aggregation:**

  ```sh
  curl -fsS -H 'content-type: application/json' \
    -d '{"jsonrpc":"2.0","id":1,"method":"eth_syncing","params":[]}' http://127.0.0.1:8545
  # then: citrate-fl-round aggregate ... --rpc http://127.0.0.1:8545
  # (it refuses a node on another chain or without the round's ledger before sending any row)
  ```

## 2. DigitalOcean cloud firewall `fl-coordinator`

**Inbound:**

- TCP 443 from Cloudflare's published ranges only, taken at deploy time from
  `https://www.cloudflare.com/ips-v4` and `https://www.cloudflare.com/ips-v6`.
- TCP 22 from the ops allowlist only.
- Nothing else. Port 80 is closed: Cloudflare connects on 443 in Full (strict).

**Outbound:** all. `op` reaches 1Password, and the host fetches package updates.
ICMP outbound is allowed too (path MTU discovery and ping from the host; lead decision 2026-11-30).

```sh
CF=$( (curl -fsS https://www.cloudflare.com/ips-v4; curl -fsS https://www.cloudflare.com/ips-v6) \
      | sed 's/^/address:/' | paste -sd, -)
doctl compute firewall create --name fl-coordinator \
  --droplet-ids <droplet id> \
  --inbound-rules "protocol:tcp,ports:443,${CF} protocol:tcp,ports:22,address:<ops allowlist>" \
  --outbound-rules "protocol:tcp,ports:all,address:0.0.0.0/0,address:::/0 protocol:udp,ports:all,address:0.0.0.0/0,address:::/0 protocol:icmp,address:0.0.0.0/0,address:::/0"
```

Cloudflare's ranges change rarely. Re-run this when they do.

## 3. Cloudflare

| type | name | content | proxy |
|---|---|---|---|
| A | `fl` | the droplet's IPv4 | **proxied (orange)** |

- **TLS: Full (strict)**, set for this host only with a Configuration Rule on `fl.citrate.ai`. Do
  not change the zone-wide mode. The other Citrate records are DNS only.
- **Origin certificate:** a Cloudflare Origin CA certificate for `fl.citrate.ai`, placed on the
  droplet as `/etc/caddy/origin/fl.citrate.ai.pem` and `/etc/caddy/origin/fl.citrate.ai.key`
  (`root:caddy`, `0640`). The key is `0640`, not `0600`: Caddy runs as the unprivileged `caddy`
  user and must read it (lead decision 2026-11-30). Generate the key on the droplet and send only the
  CSR to Cloudflare, so the key never leaves the host.

Done 2026-11-30 (L8-WP25): Configuration Rule `93b8e8b1e55948cc8c3770e9f425d67e` in the zone's
`http_config_settings` entrypoint ruleset `87a16cbe41f342e3842f3be2360e1918`
(`(http.host eq "fl.citrate.ai")`, `ssl: strict`), and Origin CA certificate
`70126949431057949397311864246710281126675680779` (`origin-ecc`, SAN `fl.citrate.ai` only, expires
2029-11-29; renew before then). The API token needs Zone > Config Rules: Edit and Zone > SSL and
Certificates: Edit, and is passed only as `op read ... | sed 's/^/Authorization: Bearer /' | curl -H @-`.

Caddy site block (`/etc/caddy/Caddyfile`):

```caddyfile
fl.citrate.ai {
    tls /etc/caddy/origin/fl.citrate.ai.pem /etc/caddy/origin/fl.citrate.ai.key {
        protocols tls1.3
        curves x25519mlkem768
    }
    reverse_proxy 127.0.0.1:8088
}
```

**After the owner provisions a custom, Citrate-specific Authenticated Origin
Pulls client certificate for `fl.citrate.ai` in the `citrate.ai` zone:**
replace only this dedicated site's block with the reviewed
[`Caddyfile.fl-aop`](Caddyfile.fl-aop). The custom client certificate must be
signed by a dedicated CA for this host and enabled only for this hostname;
place **only that CA's public certificate** at
`/etc/caddy/origin/fl.citrate.ai.client-ca.pem`. Keep the CA private key and
Cloudflare client private key out of the repo and host Caddy configuration.
Do not use Cloudflare's shared/global Origin Pull CA here: it can authenticate
Cloudflare traffic for other zones, while the coordinator treats the marker
as Citrate-zone proof. The block adds `client_auth` against that dedicated CA
and sets `X-Citrate-Verified-Proxy: cloudflare-aop`
for the loopback coordinator only after the client certificate verifies. The
older [`Caddyfile.fragment`](Caddyfile.fragment) is for
`coordinator.citrate.ai` on the gateway host; do not paste it into this host or
change that gateway as part of this step. Do not leave both a `header_up` set
line and a `header_up -X-Citrate-Verified-Proxy` delete line on the FL site.
Before reload, verify the installed public CA matches the certificate
provisioned for this hostname, verify its restricted ownership, and run
`caddy validate --config /etc/caddy/Caddyfile`. After reload, verify a proxied
request succeeds, a direct-origin TLS connection without a client certificate
fails, and a client certificate from another zone's CA also fails. The TLS-group checks below
remain separate. Keep the coordinator unit disabled until its first-start
approval; this TLS change does not open a round or payouts. The source-shape
regression can be run with `python3 -m unittest
deploy/coordinator/test_fl_aop_caddy.py` on a host with Caddy and OpenSSL;
it adapts a temporary copy with generated test certificates and never contacts
the origin. It does not replace the live negative handshake checks.

**Post-quantum TLS (SEC6-05, lead decision 2026-11-30).** Two hops, both hybrid-only:

1. Worker to Cloudflare's edge: the worker dials with rustls on aws-lc-rs, TLS 1.3 only, and
   offers ONLY the hybrid group X25519MLKEM768 (`training-worker/src/tls.rs`,
   `KxPolicy::HybridOnly`). A peer without it fails the handshake.
2. Cloudflare's edge to the origin: the edge decrypts and re-encrypts. The origin (Caddy 2.10 or
   later, Go's crypto/tls) is TLS 1.3 only and offers ONLY `x25519mlkem768`, so Cloudflare's
   origin pull is hybrid or fails. Rollback, if the origin pull fails: add `x25519` back to
   `curves` (one line), and record the classical hop as a residual with the owner.

Reroll-day checks (owner list), with OpenSSL 3.5 or later, all before the first round:

- From any machine: `openssl s_client -connect fl.citrate.ai:443 -tls1_3 -groups X25519MLKEM768 </dev/null`
  completes and prints `Negotiated TLS1.3 group: X25519MLKEM768`.
- On the droplet: `openssl s_client -connect 127.0.0.1:443 -servername fl.citrate.ai -tls1_3 -groups X25519MLKEM768 </dev/null`
  succeeds, and the same with `-groups X25519` FAILS (the origin refuses classical).
- `curl -fsS https://fl.citrate.ai/v1/status` succeeds (Cloudflare's origin pull negotiated the
  hybrid group, since the origin offers nothing else).

Until these pass, the edge-to-origin hop is a named residual (LOG.md, SEC6-05, owner).

## 4. The unit: `citrate-fl-coordinator.service`

`/etc/citrate-fl-coordinator/secrets.env` (`root:citrate-fl`, `0640`) holds references only, no
secret values:

```sh
CITRATE_COORDINATOR_OPERATOR_KEY=op://citrate-fl-coordinator/fl-coordinator.workmarket/COORDINATOR_PRIVATE_KEY
```

```ini
# Once, before the first start (SEC6-05): the delta store key, owner-only, made on the host.
#   install -o citrate-fl -g citrate-fl -m 0400 /dev/null /etc/citrate-fl-coordinator/delta.key
#   head -c 32 /dev/urandom > /etc/citrate-fl-coordinator/delta.key
# Losing it makes the stored deltas unreadable (they are deleted after 30 days anyway); back it
# up to 1Password as a file attachment only if the owner wants challenge proofs to survive a
# rebuilt host.

# /etc/systemd/system/citrate-fl-coordinator.service
[Unit]
Description=Citrate FL round coordinator (fl.citrate.ai)
Wants=network-online.target
After=network-online.target

[Service]
User=citrate-fl
Group=citrate-fl
# The 1Password service account token: root-only file, read by systemd for this unit.
EnvironmentFile=/etc/citrate-fl-coordinator/op.env
Environment=CITRATE_COORDINATOR_BIND=127.0.0.1:8088
Environment=CITRATE_COORDINATOR_STATE=/var/lib/citrate-fl-coordinator/state.json
Environment=CITRATE_COORDINATOR_JOBS=/var/lib/citrate-fl-coordinator/jobs.json
Environment=CITRATE_COORDINATOR_FL_ROUNDS=/var/lib/citrate-fl-coordinator/rounds.json
Environment=CITRATE_COORDINATOR_FL_DELTA_DIR=/var/lib/citrate-fl-coordinator/deltas
# SEC6-05: deltas are sealed at rest (CPS-1) under this 32-byte key and deleted 30 days after
# their round closes. Created once on the droplet (below); the key never leaves the host.
Environment=CITRATE_COORDINATOR_FL_DELTA_KEY_FILE=/etc/citrate-fl-coordinator/delta.key
Environment=CITRATE_COORDINATOR_OPERATOR_ADDRESS=0xd76A68A7d491FdE6404B5F2CE596382f146b398c
Environment=CITRATE_COORDINATOR_CHAIN_ID=40204
# op run resolves the reference into CITRATE_COORDINATOR_OPERATOR_KEY, and `env -u` keeps the
# token itself away from the coordinator. The coordinator takes the key once and removes it from
# its environment before its runtime starts (citrate-compute-pool L8-WP25).
ExecStart=/usr/bin/op run --env-file=/etc/citrate-fl-coordinator/secrets.env -- \
  /usr/bin/env -u OP_SERVICE_ACCOUNT_TOKEN /usr/local/bin/citrate-training-coordinator
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=true
CapabilityBoundingSet=
ProtectSystem=strict
ReadWritePaths=/var/lib/citrate-fl-coordinator
ProtectHome=true
PrivateTmp=true
PrivateDevices=true
ProtectProc=invisible
ProcSubset=pid
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictNamespaces=true
LockPersonality=true
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
MemoryDenyWriteExecute=true
SystemCallFilter=@system-service
SystemCallArchitectures=native

[Install]
WantedBy=multi-user.target
```

**What the key is exposed to.**

- The token is in the environment of `op` only. The key is in the environment of the coordinator
  only, until it is taken at start.
- Removing a variable does not erase the bytes `exec` placed in the process's initial environment
  block. Root and the `citrate-fl` user can still read them through `/proc/<pid>/environ`.
- That is why the host runs nothing else, and why `citrate-fl` is a dedicated user with no shell
  and no other process.
- `ProtectProc=invisible` hides the processes from other users, not from the same user. `op run`
  stays alive as the coordinator's parent, as `citrate-fl`, with the token in its environment.
  A compromised coordinator could therefore read the token from `/proc/<ppid>/environ`. The token
  can read only this one item, which the coordinator already holds, but it outlives a key
  rotation. So after any suspected compromise, revoke the token together with the key (see
  Rollback).
- The coordinator logs the operator address at start, never the key.

The binary refuses to boot when:

- the key's address is not `CITRATE_COORDINATOR_OPERATOR_ADDRESS`;
- a keystore is also configured;
- the chain id is missing or malformed;
- the round file has a placeholder value.

## 4a. The catalogue's ML-DSA-65 key (hybrid catalogue signing, lead decision 2026-12-09)

The round catalogue and the round detail are signed by TWO keys over the same body: the
operator's secp256k1 key (`sig`, above) and the catalogue's ML-DSA-65 key (`sigMldsa65`, FIPS 204
context `citrate-fl-catalogue/v1`). Citrate Core requires both, against the network profile's
`flCoordinator.operatorAddress` and the pinned `flCoordinator.operatorMldsaPub`; a list with only
the classical half is refused. The coordinator refuses to sign with the classical key alone.

The ML-DSA-65 key is made **once, on the FL host**, never in 1Password, and is never a PQAccount's
signer (CUTOVER CUT-187: `op.fl_coordinator_operator*` are `role:FLCoordinator`'s UserOp keys, not
this):

```bash
sudo -u <coordinator service user> /opt/citrate-fl/bin/citrate-training-coordinator pq-keygen \
  --out /etc/citrate-fl-coordinator/catalogue-mldsa65.seed
# prints only OPERATOR_MLDSA_PUB=0x... (1952 bytes) and OPERATOR_MLDSA_PUB_KECCAK=0x...
# the file is new (never overwritten), 0400, owned by that user; back it up only to the owner's
# offline media if wanted (losing it = a new key + a new profile pin = an app release)
```

Then:
- unit environment: `CITRATE_COORDINATOR_CATALOGUE_MLDSA_SEED_FILE=/etc/citrate-fl-coordinator/catalogue-mldsa65.seed`
  and `CITRATE_COORDINATOR_OPERATOR_MLDSA_PUB_KECCAK=<the printed keccak>` (public); the
  coordinator refuses to start when the file is missing, not owner-only, not owned by its user, or
  does not match the keccak;
- the printed `OPERATOR_MLDSA_PUB` goes into the core network profile as
  `flCoordinator.operatorMldsaPub` (CUTOVER row; a core release carries it). Rotation = a new key,
  a new profile pin and an app release.

## 4b. The FRL commit key and its two sends

The coordinator never signs a chain transaction: `citrate-fl-round intent` prints an unsigned
`commitRound` intent, and the cluster is registered once. The operator sends both with
`frl-send.py` (this directory), signed by the **FRL commit key**, a key of its own (owner decision
2026-11-30), distinct from the WorkMarket/payout key above. `FederatedRoundLedger.commitRound`
accepts only the address that registered the cluster, so this one key does both.

- **Made on the droplet** (2026-11-30): `openssl ecparam -name secp256k1 -genkey` into a root-only
  tmpfs file, piped from the droplet straight into `op item create --vault citrate-fl-coordinator -`
  on the Mac (the owner approved Touch ID), checked through `sa-fl-coordinator` to equal the local
  copy, then the local copy was overwritten and removed. The key was never displayed.
- **Funding:** r1007 testnet gas only, from the public faucet (`https://faucet.citrate.ai/faucet`),
  never from an owner-held key without the owner's own transfer. One `registerCluster` estimates at
  195,890 gas, about 0.0002 SALT at the 1 gwei floor.
- **Read the same way as the coordinator's key**, by `op run`, from its own reference file, and never
  loaded into the long-running coordinator:

```sh
# /etc/citrate-fl-coordinator/frl.env (root:root, 0600): a reference only.
FRL_COMMIT_PRIVATE_KEY=op://citrate-fl-coordinator/fl-coordinator.frl-commit/FRL_COMMIT_PRIVATE_KEY
```

- **The sender tool:** `frl-send.py` in a venv built with
  `pip install --require-hashes --no-deps --only-binary=:all: -r frl-send.requirements.txt`. It
  refuses any target other than the ledger, any selector other than `registerCluster` or
  `commitRound`, any value, a key whose address is not `--from`, another chain id, and a call that
  reverts in simulation. Without `--send` it is a dry run.

```sh
set -a; . /etc/citrate-fl-coordinator/op.env; set +a
op run --env-file=/etc/citrate-fl-coordinator/frl.env -- \
  /opt/frl-send/bin/python /opt/frl-send/frl-send.py --rpc https://rpc.citrate.ai --chain-id 40204 \
  --ledger 0x25fc02fbfad9589d0dde84f858d0962bfa0253c5 \
  --from 0x87837B667118432D88d7cc646e44fE15B2B890F6 \
  register --salt-label citrate-public-round/1 --rules 3,4,8,32768,-32768,1,1,3600   # add --send after the owner's go
```

`PUBLIC_ROUND_1_DRAFT.md` has the exact call, its calldata and the cluster id it returns.

## 4c. On the TOK1B chain: the sends leave from PQ accounts (owner round 8 item 4, CUTOVER G-16)

The TOK1B chain (the soak and the final genesis) refuses the plain EOA transactions of section 4b:
an EOA may only call the PQAccount factory or the EntryPoint, and it cannot hold SALT. The two FL
keys become two block-0 hybrid PQAccounts from the ceremony kit, and every chain write is a UserOp
sent by `citrate-fl-pq-send` (training-coordinator) through the bundler:

| Role | Block-0 PQAccount | Calls (nothing else) |
|---|---|---|
| FRL committer | `role:FLCommitter` | `FederatedRoundLedger.registerCluster`, `commitRound` (value 0) |
| FL coordinator | `role:FLCoordinator` | `WorkMarket.postPayout` (value = the offer's coordinator bond), `claimBond`, `withdraw` |

- **Signature:** each signer is a hybrid pair: ML-DSA-65 (context `citrate-pq-account/v1/userop`)
  AND its own secp256k1 EIP-191 co-signature over the userOpHash. The soak kit (citrate-pqc#31)
  makes both FL accounts **1-of-1 hybrid** (one signer pair each, 3 hybrid guardians 2-of-3, 14 days,
  unfunded at genesis), so every send uses `--signers 0`. Each ML-DSA signature is verified locally
  before the op leaves. (The tool also handles M-of-N accounts; the kit does not use that for FL.)
- **Secrets: two accounts, two users, two env files** (CUTOVER G-20). Each FL account runs as its
  own system user, so the two signer pairs are separated per user, not just per process:

  | Account | User | Reference file (op:// by item ID, vault `citrate-soak-fl`) | Unit |
  |---|---|---|---|
  | `role:FLCommitter` | `citrate-fl-commit` | `/etc/citrate-fl-commit/fl-pq-committer.env` (kit item `soak-fl-committer-signer`) | `citrate-fl-commit-send.service` |
  | `role:FLCoordinator` | `citrate-fl-coord` | `/etc/citrate-fl-coord/fl-pq-coordinator.env` (kit item `soak-fl-coordinator-signer`) | `citrate-fl-coord-send.service` |

  Both items have fields `ml_dsa_65_seed` / `secp256k1_seed` (cutover `op.frl_commit*` /
  `op.fl_coordinator_operator*`). `op run` resolves them into `FL_PQ_SIGNER_0_MLDSA65_SEED` /
  `FL_PQ_SIGNER_0_SECP256K1_SEED` and `BUNDLER_API_KEY`; the tool removes each from its environment
  on read and zeroizes it. Examples: `fl-pq-committer.env.example`, `fl-pq-coordinator.env.example`.
- **The 1Password token (how each user reaches `op`):**
  - a **separate service account `citrate-fl-host-soak`**, **read-only on `citrate-soak-fl` and on
    no other vault**. Never `sa-fl-coordinator` (the coordinator unit's account, section 4), and never
    one account that can read both `citrate-soak-fl` and any other vault;
  - its token is installed once per user, as `OP_SERVICE_ACCOUNT_TOKEN=...` in
    `/etc/citrate-fl-commit/op-token.env` and `/etc/citrate-fl-coord/op-token.env`, each **mode 0600,
    owned by that user**, written by the owner (`op read` of the token item piped over ssh into the
    file, never on a command line);
  - systemd loads it (`EnvironmentFile=`), never `sudo` or a login shell; `op run` drops it from the
    child (`env -u OP_SERVICE_ACCOUNT_TOKEN`), so `citrate-fl-pq-send` never holds the token;
  - residual: 1Password scopes a service account by vault, so both users' tokens can read both FL
    items. A per-item split needs two vaults and two service accounts (owner option:
    `citrate-soak-fl-commit` / `citrate-soak-fl-coord`); the per-user split above still keeps each
    process to its own reference file.
- **Key separation (CUTOVER CUT-187, lead decision 2026-12-09):** the FL coordinator PQAccount's
  signer seeds (`op.fl_coordinator_operator*`) are used ONLY by `citrate-fl-pq-send` for the
  coordinator's UserOps. They are never the round catalogue's signing key
  (`CITRATE_COORDINATOR_OPERATOR_KEY` / `_KEYSTORE`, section 4) and never any other message key. The
  catalogue key is a separate key: today the coordinator signs the catalogue with a secp256k1
  EIP-191 key (`fl_catalog.rs`, verified by consumers against `flCoordinator.operatorAddress`). On
  the TOK1B soak that signature is classical-only, a named PQ gap; the PQ catalogue key is a
  separate ML-DSA-65 key generated once on the FL host (like the validator `pq-keygen`), with only
  its public key published to the consumers. Until that ships, check the separation before the
  first start: `cast call <role:FLCoordinator> 'signerCosigners()(address[])'` must not contain the
  catalogue operator address, and the operator address must not be the PQAccount itself.
- **Gas:** `--paymaster https://bundler.citrate.ai/paymaster --creation-file <account>.factoryData`
  asks the block-0 verifying paymaster (citrate-bundler `sponsor/`, rules `fl-commit`,
  `fl-post-payout` and `fl-coordinator-claims` in its DEPLOY.md); the creation file is the account's `createAccount` data from the ceremony book
  (the sponsor's proof that it is a block-0-factory account). Without `--paymaster` the account
  pays its own gas.
- **Transport:** TLS 1.3 offering only X25519MLKEM768 (the workspace `pq-tls` policy); plain http
  only for a loopback devnet with `--allow-plaintext-local`.
- **Dedicated users (enforced):** the signer seeds sit in the process environment, readable through
  `/proc/<pid>/environ` by root and by the same uid. The binary refuses to run as root; each account
  runs as its own system user (`useradd --system --no-create-home citrate-fl-commit`, same for
  `citrate-fl-coord`) that owns its directory, reference file and token file (0700 / 0600 / 0600) and
  runs nothing else.
- **Paymaster pin:** `--paymaster-address <book Tok1bVerifyingPaymaster>` is required with
  `--paymaster`; the tool refuses a sponsor answer that names any other paymaster.
- **Self-paid gas cap:** without a paymaster the account pays; the tool refuses when verification +
  call + pre-verification gas exceeds `--max-self-paid-gas` (default 4,000,000).
- Dry run unless `--send` (simulates from the account, estimates, asks for no sponsorship, signs
  nothing).
- **Known node gap (2026-12-09, reported to the lead):** Citrate nodes apply EIP-3607 to `eth_call` /
  `eth_estimateGas` (a call FROM a contract is refused) and ignore `eth_call` state overrides. The
  tool then refuses unless `--unsimulated-call-gas N` is given (skips only the account
  pre-simulation), and the stock v0.7 bundler cannot simulate at all until the node RPC is fixed.

One oneshot unit per account. The send's arguments are a NON-secret root-owned file
(`/etc/citrate-fl-commit/send.args`, 0644: `SEND_ARGS=register --ledger ... --send`), so the owner
changes what is sent without touching the token or the reference file:

```ini
# /etc/systemd/system/citrate-fl-commit-send.service  (citrate-fl-coord-send.service: same with
# User=citrate-fl-coord, /etc/citrate-fl-coord/..., fl-pq-coordinator.env, --account <role:FLCoordinator>)
[Unit]
Description=FL committer UserOp send (role:FLCommitter)
[Service]
Type=oneshot
User=citrate-fl-commit
Group=citrate-fl-commit
EnvironmentFile=/etc/citrate-fl-commit/op-token.env
EnvironmentFile=/etc/citrate-fl-commit/send.args
ExecStartPre=/opt/citrate-fl/bin/fl-op-scope-check citrate-soak-fl soak-fl-committer-signer
ExecStart=/usr/bin/op run --env-file /etc/citrate-fl-commit/fl-pq-committer.env -- \
  /usr/bin/env -u OP_SERVICE_ACCOUNT_TOKEN /opt/citrate-fl/bin/citrate-fl-pq-send $SEND_ARGS \
  --rpc https://rpc.citrate.ai --bundler https://bundler.citrate.ai/rpc \
  --paymaster https://bundler.citrate.ai/paymaster --paymaster-address <book Tok1bVerifyingPaymaster> \
  --creation-file /etc/citrate-fl-commit/committer.factoryData \
  --chain-id 40204 --entry-point <book EntryPoint> --account <book role:FLCommitter> --signers 0
NoNewPrivileges=yes
ProtectProc=invisible
ProcSubset=pid
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadOnlyPaths=/etc/citrate-fl-commit
```

```bash
# send.args examples (one line each; dry run first, then the same with --send after the owner's go)
SEND_ARGS=register --ledger <book FederatedRoundLedger> --salt-label citrate-public-round/1 --rules 3,4,8,32768,-32768,1,1,3600
SEND_ARGS=claim-bond --market <book WorkMarket> --offer <id>        # in /etc/citrate-fl-coord/send.args
systemctl start citrate-fl-commit-send.service && journalctl -u citrate-fl-commit-send.service -n 40
```

**Pre-start scope check (`ExecStartPre`, `fl-op-scope-check <vault> <item>`, a 10-line script on
the host):** with the unit's token it runs `op vault list --format json` and refuses unless the
token sees exactly one vault, `citrate-soak-fl`; then the unit's own signer item must be visible in
it. A token that sees any other vault (or none), or a missing item, stops the send before any seed
is read:

```bash
#!/usr/bin/env bash
# /opt/citrate-fl/bin/fl-op-scope-check <vault> <item-title>: refuse unless this token sees exactly <vault>
set -euo pipefail
v=$(op vault list --format json | python3 -c 'import json,sys; print(" ".join(sorted(x["name"] for x in json.load(sys.stdin))))')
[ "$v" = "$1" ] || { echo "refusing: this token sees vaults [$v], not exactly [$1]" >&2; exit 1; }
op item list --vault "$1" --format json | python3 -c 'import json,sys; t={x["title"] for x in json.load(sys.stdin)}; sys.exit(0 if sys.argv[1] in t else "refusing: item "+sys.argv[1]+" not visible")' "$2"
```

`frl-send.py` (section 4b) stays for r1007 only.

## 5. Health check

Run after start and after every change:

```sh
systemctl is-active citrate-fl-coordinator                         # active
curl -fsS https://fl.citrate.ai/v1/status | jq -e '.settlement == "shadow"'
curl -fsS https://fl.citrate.ai/v1/rounds -o /tmp/rounds.json
jq -e '.v == 1 and .chainId == 40204' /tmp/rounds.json
jq -e '[.rounds[] | select(.kind == "open")] | length >= 1' /tmp/rounds.json   # the public round
jq -e '[.rounds[] | .terms] | all(. == null)' /tmp/rounds.json                 # stage 1: no terms
# No secret in the logs: this fails if a reference, a 64-hex key or the token name appears.
! journalctl -u citrate-fl-coordinator -n 500 | grep -Eiq 'op://|0x[0-9a-f]{64}|OP_SERVICE_ACCOUNT_TOKEN'
```

**Signature check:** run the shared golden-vector verifier the same way core does, against the
operator address above. Core refuses any list whose `sig` does not recover to that address, so
Train together showing "the coordinator's list is not signed by Citrate's key for this network"
is the same check failing in the app. The scripted check is `scripts/fl/check-default-coordinator.sh` (L8-WP25's
named test): https only, a shadow status that two reads agree on, catalogue v 1 for the chain,
the operator signature recovered, and no terms in stage 1. Run it with a Python that has
`deploy/coordinator/frl-send.requirements.txt` (`PYTHON=/opt/frl-send/bin/python` on the droplet).

## 6. Rollback

| Step | Effect |
|---|---|
| `systemctl stop citrate-fl-coordinator` | the routes go away; core shows the coordinator as unreachable |
| Remove the Cloudflare record | `fl.citrate.ai` stops resolving |
| Revoke the `sa-fl-coordinator` token in 1Password | neither key can be read at the next start or send, even with the host intact. **Always do this together with any key rotation after a suspected compromise**, then mint a new token straight into `op.env`. |
| Set the profile's `flCoordinator` to `null` (L0 release) | every member is back to "coordinator not published for this network yet" |
| Destroy the droplet | nothing of the key is on its disk; the token file goes with it |

The existing `citrate-alf-gateway` coordinator is not touched by any step above.

## 7. Reroll day: the first round's start (owner, 2026-11-30)

The first `fl.citrate.ai` round starts on the new chain after the 0.6.0 release on the TOK1B
genesis. Until then the coordinator unit stays **disabled** on r1007 and no interim round runs.

**Before reroll day, on r1007:** nothing is sent from the FRL commit key. Its nonce stays 0, so no
transaction signed for r1007 can be replayed onto the new genesis if the chain id stays 40204.

Run in this order. Each step names who does it; nothing starts on a guess.

1. **The ledger address (TOK1B, crosswalk X12).** TOK-GEN's plan (codex/LOG.md 2026-11-30 03:16Z,
   X2/X3): FederatedRoundLedger stays a library-phase CREATE2 deploy (P4 `DeployDormantLedgers`),
   but the TOK1B salt namespace moves from `citrate.v1.` to `citrate.v2.`, so **its address
   changes** and `0x25fc02fbfad9589d0dde84f858d0962bfa0253c5` is r1007's only. WorkMarket moves
   the same way. Read both from the ceremony's merged address book (`contracts/addresses/40204.json`
   changes only at the ceremony, N2-1; the N1-6 rehearsal book is a different file and is never
   used here), never from a literal, and `eth_getCode` each on the new RPC. Also read the chain
   id. Because the address changes, the cluster id changes too (`clusterIdOf` hashes the chain id
   and the ledger address), so nothing from the r1007 rehearsal is reused except the salt label
   and the rules.
2. **Core's pin (L8 with L0).** `src-tauri/addresses/<chain id>.json` and the network profile name
   the new FRL; the profile's `flCoordinator` stays `https://fl.citrate.ai` with operator
   `0xd76A68A7d491FdE6404B5F2CE596382f146b398c` (the catalogue key, still unfunded).
3. **Gas for the FRL commit key (L8).** New-chain testnet gas only, to
   `0x87837B667118432D88d7cc646e44fE15B2B890F6`, from the new chain's faucet. If that needs an
   owner-held key, L8 gives the owner the exact one-line transfer and waits. Never fund `0xd76A...`.
4. **Dry run (L8).** `frl-send.py ... register --salt-label citrate-public-round/1 --rules
   3,4,8,32768,-32768,1,1,3600` without `--send`, with the new `--ledger` and `--chain-id`. It
   prints the new cluster id. `chunk_dim` is final only after L8-WP19's measurement; a different
   value means different `--rules`.
5. **The owner's go (relayed by the lead), then the send (L8).** The same line with `--send`. The
   tool checks the `ClusterRegistered` id equals the simulated one. Record the tx hash and the
   cluster id in `PUBLIC_ROUND_1_DRAFT.md`.
6. **The roster (owner + L8-WP05, private).** The owner's three devices' worker keys, strictly
   ascending, `min_participants` 3. Each device enrolls itself in Core (L8-WP11d, core #1345:
   Settings > Work > This computer: set up this computer, link your wallet, make my join file),
   **after step 5** and **with the 0.6.0 build that carries the new book**: the wallet binding
   names the chain id and the new WorkMarket, and the join file names the new ledger and cluster
   id, so a binding or join file made on an r1007 build is refused. While the coordinator lists no
   round, the cluster id from step 5 is pasted into the join step. The operator then runs
   `citrate-fl-round roster --config <draft> --joins a.json,b.json,c.json` (compute-pool #59),
   which checks every signature and prints the sorted roster.
7. **The round files (L8).** `citrate-fl-round config-hash` and `citrate-fl-round jobs` with the new
   ledger, chain id, cluster id and roster produce `rounds.json` and `jobs.json`; `opensAt` is the
   start time and `closesAt` is 7 days later. Install them under `/var/lib/citrate-fl-coordinator`.
   The binary refuses a placeholder.
8. **The owner's start approval, then the first start (L8).** `systemctl enable --now
   citrate-fl-coordinator`, then the section 5 health check, the signature check, and a Train
   together read from one of the three devices.
9. **The coordinator's own node (ops + L8), before the round closes.** Section 1b: the droplet
   resized, the node installed on the new chain and synced (`eth_syncing` false). Aggregation
   runs only against it (`--rpc http://127.0.0.1:8545`).

Payouts, `payoutsOpen` and settlement stay off throughout.
