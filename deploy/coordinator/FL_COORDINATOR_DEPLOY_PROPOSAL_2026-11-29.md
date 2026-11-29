---
created: 2026-11-29T22:10:00Z
branch: docs/v60-l8-wp25-fl-coordinator-deploy-proposal
author: Larry Klosowski (L8 lane, Claude Opus 5.5)
status: proposal (owner approves the deploy; nothing here is deployed)
wp: L8-WP25 (AR-E11.2, F-18)
supersedes: the AWS/KMS custody note of L8-Q1 (owner decision 2026-11-29: DigitalOcean + Cloudflare, key in 1Password)
---

# FL coordinator for the public Citrate round: deploy proposal

This is a proposal only. Nothing has been deployed, no DNS record exists, no token has been minted,
and nothing is funded. The owner approves and runs the deploy. Payouts stay dark: settlement stays
`shadow`, and payouts open only through core's existing payouts gate after `v060-contracts-freeze`
and the G-SEC re-review.

## What is known

| Item | Value | Source |
|---|---|---|
| Operator address | `0xd76A68A7d491FdE6404B5F2CE596382f146b398c` (no code on 40204) | owner, 2026-11-29 |
| Operator key | `op://citrate-fl-coordinator/fl-coordinator.workmarket/COORDINATOR_PRIVATE_KEY`, in its own vault | owner, 2026-11-29 |
| 1Password reader | service account `sa-fl-coordinator`, pending; no token is minted until the destination below is approved | PM log, 21:50Z and 21:52Z |
| Stack | DigitalOcean droplets, Cloudflare DNS | owner, 2026-11-29 (supersedes AWS and KMS) |
| `fl.citrate.ai` | NXDOMAIN | PM log, 21:52Z |
| Existing coordinator | `citrate-alf-gateway`, `coordinator.citrate.ai` and `mirror.citrate.ai` (NAT jobs and the artifact mirror; it holds no secrets by design) | `deploy/coordinator/README.md` |
| DO inventory | not re-read for this doc: `doctl` on the lead's Mac has no token (`doctl auth init` is an owner step) | this session |

## 1. Workload: a new, dedicated droplet

**Proposal:** one new droplet, `citrate-fl-coordinator`, that runs only the FL round coordinator and
Caddy.

Why a dedicated host rather than `citrate-alf-gateway`:

- The gateway was designed to hold no secrets ("The coordinator holds no secrets" in the README).
  The public round's coordinator holds the operator key that signs every round list. The item is
  named for WorkMarket too, so it may later sign money-path transactions. A key like that belongs
  on a host that runs nothing else.
- Separate state. The FL catalogue coordinator keeps its own `state.json`, `jobs.json`, round file
  and delta directory. NAT jobs on the gateway stay unchanged.
- Rule CV-10 is met: this is not a block producer.

| Setting | Proposal |
|---|---|
| Name | `citrate-fl-coordinator` |
| Size | `s-2vcpu-4gb` (4 GB RAM, 80 GB disk). The adapter cache holds up to 1 GiB of verified adapters in memory, so 2 GB is too tight. |
| Region | the gateway's region, so operators work with both in the same way |
| Image | Ubuntu 24.04 LTS, unattended security upgrades on |
| Access | owner SSH keys only; no agent keys; no password login |
| DO cloud firewall | inbound 443 and 80 (80 only for the ACME HTTP-01 challenge) from anywhere; 22 from the owner's admin addresses only; everything else denied. Outbound open, because `op` must reach 1Password and Caddy must reach Let's Encrypt. |
| Services | `citrate-training-coordinator` on `127.0.0.1:8088` (the default bind), Caddy in front; nothing else |
| Backups | DO weekly backups of the droplet. The key is not on its disk (see 3), so a backup holds no key. |

## 2. Cloudflare route

| type | name | content | proxy |
|---|---|---|---|
| A | `fl` | the new droplet's IPv4 | **DNS only (grey)** |

This follows the existing records (`coordinator`, `mirror`, `auth`, `comms`, `rpc` are all DNS only).
A proxied record would break Caddy's HTTP-01 certificate challenge, and the adapter downloads would
pass through the CDN. Caddy site block:

```caddyfile
fl.citrate.ai {
    reverse_proxy 127.0.0.1:8088
}
```

The network profile's `flCoordinator` then names `https://fl.citrate.ai`, operator `Citrate` and
the operator address above. That is an L0 release change after the deploy check passes.

## 3. The 1Password token and the key: where they live

The coordinator binary reads its operator key only as a Web3 v3 keystore plus a passphrase file,
by design (`CITRATE_COORDINATOR_OPERATOR_KEYSTORE`, `CITRATE_COORDINATOR_OPERATOR_PASSPHRASE_FILE`;
there is no raw-key path). Nothing secret goes in the repo, an image, a unit file or the
coordinator's environment.

**Token target:** `/etc/citrate-fl-coordinator/op.env`, owner `root:root`, mode `0600`, holding only
`OP_SERVICE_ACCOUNT_TOKEN=...`. It is read only by the oneshot unit below, never by the coordinator.

```ini
# /etc/systemd/system/citrate-fl-coordinator-credentials.service
[Unit]
Description=Fetch the FL coordinator's operator credentials into tmpfs (1Password)
Before=citrate-training-coordinator.service

[Service]
Type=oneshot
RemainAfterExit=yes
User=root
EnvironmentFile=/etc/citrate-fl-coordinator/op.env
UMask=0077
ExecStart=/usr/local/sbin/citrate-fl-coordinator-credentials
```

`/usr/local/sbin/citrate-fl-coordinator-credentials` (root, `0700`) creates
`/run/citrate-fl-coordinator/` (tmpfs, never on disk), owned by `citrate` with mode `0700`. It runs
`op read` for two fields of the item and writes them there as `operator.keystore.json` and
`operator.passphrase`, owned by `citrate` with mode `0400`. The token stays in this unit's
environment only. The coordinator unit (still `User=citrate`, with no `EnvironmentFile`) then
gains:

```ini
Requires=citrate-fl-coordinator-credentials.service
After=citrate-fl-coordinator-credentials.service
Environment=CITRATE_COORDINATOR_OPERATOR_KEYSTORE=/run/citrate-fl-coordinator/operator.keystore.json
Environment=CITRATE_COORDINATOR_OPERATOR_PASSPHRASE_FILE=/run/citrate-fl-coordinator/operator.passphrase
Environment=CITRATE_COORDINATOR_OPERATOR_ADDRESS=0xd76A68A7d491FdE6404B5F2CE596382f146b398c
Environment=CITRATE_COORDINATOR_CHAIN_ID=<the network profile's chain id>
Environment=CITRATE_COORDINATOR_FL_ROUNDS=/var/lib/citrate-coordinator/rounds.json
```

The binary already refuses to boot on a passphrase file that group or others can read, and on a key
whose address differs from the declared one.

**One owner choice about the key's form.** The item today holds `COORDINATOR_PRIVATE_KEY` (raw).

- **A (recommended, no code change):** the owner adds two fields to the same item, the key as a
  Web3 v3 keystore (`OPERATOR_KEYSTORE_JSON`) and its passphrase (`OPERATOR_KEYSTORE_PASSPHRASE`),
  made offline on the owner's machine. The raw field can then be removed.
- **B:** L8 adds a read path for a raw key from a `0400` credential file. It would be a small PR with
  the same file checks as the passphrase. This reverses the binary's "no raw-key fallback" rule,
  so it needs the owner's explicit OK.

## 4. Order of the owner's steps

1. Approve this proposal, choose A or B, and approve the deploy.
2. Mint the `sa-fl-coordinator` token with read access to that one vault only, and write it straight
   to `/etc/citrate-fl-coordinator/op.env` on the new droplet (never in chat, a ticket or a log).
3. Create the droplet and firewall, then run stage 1 of the public round runbook
   (`deploy/coordinator/README.md`, "The public Citrate round"), with `terms: null`.
4. Add the Cloudflare record. Check `GET https://fl.citrate.ai/v1/rounds`: the list names the
   network's `chainId`, `terms` is `null`, and `sig` recovers to the operator address.
5. L0 sets `flCoordinator` in the shipped profile. Core then shows the public round first in Train
   together. Core says that the round's terms are not published yet and that payouts are not open
   yet.

Stage 2 (the funded round) waits for `v060-contracts-freeze` and G-SEC, and is the runbook's
one-step opening.

## Rollback

- Stop both units and remove the DNS record. Core then shows that the coordinator is unreachable.
- Revoking the service account token makes the key unreadable at the next start.
- The profile's `flCoordinator: null` returns every member to "not published for this network yet".
