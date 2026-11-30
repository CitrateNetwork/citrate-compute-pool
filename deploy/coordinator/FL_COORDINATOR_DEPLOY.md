---
created: 2026-11-29T22:40:00Z
branch: docs/v60-l8-wp25-fl-coordinator-deploy-proposal
author: Larry Klosowski (L8 lane, Claude Opus 5.5)
status: for review; the owner approves and runs the deploy (nothing here is deployed)
wp: L8-WP25 (AR-E11.2, F-18)
decision: Claude lead, codex/LOG.md 2026-11-29T21:56Z (fl.citrate.ai on a new dedicated droplet)
supersedes: the AWS and KMS custody note of L8-Q1 (owner, 2026-11-29: DigitalOcean + Cloudflare, key in 1Password)
---

# fl.citrate.ai: the FL round coordinator deploy

This document covers the public Citrate round's coordinator: the host, its firewall, the
Cloudflare record, the systemd unit, a health check and the rollback. The owner runs every step.
Nothing here deploys, mints, funds or opens anything.

**What stays off:**

- No funding of the operator address.
- `payoutsOpen` stays false.
- Settlement stays `shadow`.

All three remain off until the contracts freeze tag (0.6.1 or 0.6.2) and the G-SEC re-review. The
existing coordinator on `citrate-alf-gateway` (`coordinator.citrate.ai`) keeps serving unpaid group
rounds on its current keystore until the paid cutover in 0.6.1. Nothing on that host changes.

## Inputs

| Item | Value |
|---|---|
| Operator address | `0xd76A68A7d491FdE6404B5F2CE596382f146b398c` (no code on 40204) |
| Key reference | `op://citrate-fl-coordinator/fl-coordinator.workmarket/COORDINATOR_PRIVATE_KEY` (a reference, not a secret) |
| 1Password reader | service account `sa-fl-coordinator`, read-only on vault `citrate-fl-coordinator`, which holds only this item |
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

Caddy site block (`/etc/caddy/Caddyfile`):

```caddyfile
fl.citrate.ai {
    tls /etc/caddy/origin/fl.citrate.ai.pem /etc/caddy/origin/fl.citrate.ai.key
    reverse_proxy 127.0.0.1:8088
}
```

## 4. The unit: `citrate-fl-coordinator.service`

`/etc/citrate-fl-coordinator/secrets.env` (`root:citrate-fl`, `0640`) holds references only, no
secret values:

```sh
CITRATE_COORDINATOR_OPERATOR_KEY=op://citrate-fl-coordinator/fl-coordinator.workmarket/COORDINATOR_PRIVATE_KEY
```

```ini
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
is the same check failing in the app. The scripted check (`scripts/fl/check-default-coordinator.sh`,
L8-WP25's named test) is a follow-up PR. It will run this list plus the signature recovery.

## 6. Rollback

| Step | Effect |
|---|---|
| `systemctl stop citrate-fl-coordinator` | the routes go away; core shows the coordinator as unreachable |
| Remove the Cloudflare record | `fl.citrate.ai` stops resolving |
| Revoke the `sa-fl-coordinator` token in 1Password | the key cannot be read at the next start, even with the host intact. **Always do this together with any key rotation after a suspected compromise**, then mint a new token straight into `op.env`. |
| Set the profile's `flCoordinator` to `null` (L0 release) | every member is back to "coordinator not published for this network yet" |
| Destroy the droplet | nothing of the key is on its disk; the token file goes with it |

The existing `citrate-alf-gateway` coordinator is not touched by any step above.
