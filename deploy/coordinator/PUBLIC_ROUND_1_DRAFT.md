---
created: 2026-11-30T01:45:00Z
branch: docs/v60-l8-wp25-round-config-draft
author: Larry Klosowski (L8 lane, Claude Opus 5.5)
status: DRAFT, NOT LIVE. No round file, job file or config is on any host. The coordinator does not start until the three items in "Waits on" are done and the owner (or the lead, by owner delegation) approves the final values.
wp: L8-WP25 (AR-E11.2, F-18)
approved_by: Claude lead, owner-delegated, 2026-11-30 ~01:40Z (codex/LOG.md), for the values marked "approved"
---

# Citrate public round 1: draft round config

This is the stage 1 round for `fl.citrate.ai`, as described in `README.md` "Stage 1" and
`FL_COORDINATOR_DEPLOY.md`. Payouts stay dark, the operator address is not funded, and settlement
stays `shadow`.

There are two files:

- **The round config** (`RoundConfig`, `training-worker/src/fl/round.rs:31`). It is the input to
  `citrate-fl-round config-hash` and `citrate-fl-round jobs`. Its jobs are loaded through
  `CITRATE_COORDINATOR_JOBS`.
- **The round file** (`RoundMeta`, `training-coordinator/src/fl_catalog.rs:90`, a JSON array). It is
  loaded through `CITRATE_COORDINATOR_FL_ROUNDS`.

## Waits on (the first start needs all three)

1. **`cluster_id`**: the owner's on-chain `registerCluster` transaction (below). There is no merged
   pin yet.
2. **`roster`**: a fixed roster of real device worker keys, at least `min_participants`. There is no
   fake or placeholder roster. A real open round needs the device worker keys and join admission of
   L8-WP05 (private).
3. **Cloudflare step 3**: Full (strict) for this host and the Origin CA certificate. The token
   needs Zone > Config Rules: Edit and Zone > SSL and Certificates: Edit. The proxied record is in
   place.

`config_hash` and `round_id` are computed by `citrate-fl-round config-hash` once `cluster_id` and
the roster exist. They are never chosen by hand.

## The round config

| Field | Value | Status | Source |
|---|---|---|---|
| `chain_id` | `40204` | approved | network profile (r1007) |
| `ledger` | `0x25fc02fbfad9589d0dde84f858d0962bfa0253c5` | approved | FederatedRoundLedger, core `src-tauri/addresses/40204.json` |
| `cluster_id` | none yet | **waits on the owner** | the `registerCluster` transaction below (`clusterIdOf(coordinator, salt)`) |
| `base_model_sha256` | `0xa555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2` | approved | core `src-tauri/src/model.rs` `MODEL_SHA256` (`gemma-4-E4B-it-Q4_0.gguf`); the file downloaded from `https://citrate.ai/download/model` on build host 2 hashed to this value on 2026-11-30 |
| `start_adapter_sha256` | `0xdec10270f71ac4958409d6ad95a13a50ab10e4041e5c5e81dc6dd883023dc2d6` | approved parameters, sha recorded | `citrate-fl-round init-adapter --base gemma-4-E4B-it-Q4_0.gguf --rank 16 --alpha 16 --targets attn_q,attn_v --seed 1 --out start-r16-a16-s1.gguf`, built from compute-pool main `8d74e76b`; 132 tensors, 4,538,368 values, 18,162,464 bytes; the same sha on a second run |
| `roster` | none yet | **waits on L8-WP05** | device worker keys, strictly ascending |
| `min_participants` | `3` | approved (test default) | `training-coordinator/src/fl_round_tests.rs:203`; the floor is `MIN_PARTICIPANTS_FLOOR = 3` (`round.rs:20`) |
| `chunk_dim` | `4` | approved (test default), **see note 1** | `fl_round_tests.rs:204` |
| `value_scale_log2` | `8` | approved (test default) | `fl_round_tests.rs:205` |
| `threshold_pos` | `32768` | approved (test default) | `fl_round_tests.rs:206` |
| `threshold_neg` | `-32768` | approved (test default) | `fl_round_tests.rs:207` |
| `confidence` | `Nonzero` | approved (test default) | `fl_round_tests.rs:208`; FRL accepts only `CONFIDENCE_NONZERO` |
| `weight` | `Uniform` | approved (test default) | `fl_round_tests.rs:209`; FRL accepts only `WEIGHT_UNIFORM` |
| `max_values` | the test default is `65536`, **see note 2** | needs a correction | `fl_round_tests.rs:210` |

**Note 1, `chunk_dim`.** FRL bounds `participants x chunk_dim` at `MAX_CHUNK_CELLS = 4096`
(`FederatedRoundLedger.sol` `registerCluster` and `commitRound`). The bound trades the largest
round against the work per round:

- `4` allows up to 1024 participants. A 4,538,368-value adapter then splits into 1,134,592 chunks,
  each one an aggregate call and a possible challenge.
- `1024` would cut that to 4,432 chunks, but allows at most 4 participants.

For an open round, `4` (or `8` or `16`) fits the participant goal. The chunk count is the cost to
measure in the WP19 two-machine round before any value goes live.

**Note 2, `max_values`.** `max_values` caps one participant's delta, in values. A rank 16
`attn_q,attn_v` adapter on E4B has 4,538,368 values, so the test default of `65536` would refuse
every honest submission. Proposed: `4538368`, the start adapter's exact value count (the adapter
layout is fixed by the start adapter). The lead or owner confirms this.

## The round file (`RoundMeta`)

```json
[{
  "roundId": "<computed by citrate-fl-round config-hash; not yet>",
  "title": "Citrate public round 1",
  "kind": "open",
  "groupHash": null,
  "dataClass": "conversations",
  "loraRank": 16,
  "opensAt": "<the first start time, unix seconds>",
  "closesAt": "<opensAt + 604800 (7 days)>",
  "terms": null
}]
```

| Field | Value | Status |
|---|---|---|
| `title` | `Citrate public round 1` | approved |
| ordinal | `1` | approved (also the adapter seed) |
| `kind` | `open` | approved |
| `groupHash` | `null` | approved |
| `dataClass` | `conversations` | approved (core's trajectory export and the golden vectors) |
| `loraRank` | `16` | approved (matches the start adapter) |
| `opensAt` | the first start time | approved rule |
| `closesAt` | `opensAt + 7 days` | approved rule |
| `terms` | `null` | approved (stage 1; stage 2 adds the hash-pinned terms reference only) |

The coordinator refuses to boot on a placeholder. The angle-bracket values above are never written
to a host.

## The owner's `registerCluster` transaction

- **Contract:** FederatedRoundLedger `0x25fc02fbfad9589d0dde84f858d0962bfa0253c5` on chain 40204.
- **Function:** `registerCluster(bytes32 salt, ClusterRules rules) returns (bytes32 clusterId)`
  (`citrate-chain` `contracts/src/FederatedRoundLedger.sol:164`).
- **Sender (role):** the round coordinator, the address that will later call `commitRound`.
  `commitRound` refuses any other sender (`msg.sender != cl.coordinator`). In this deploy that is
  the operator address `0xd76A68A7d491FdE6404B5F2CE596382f146b398c`, the key the coordinator holds.
- **`salt`:** `keccak256("citrate-public-round/1")`, or any owner-chosen `bytes32`. It only has to
  be unused for this coordinator.
- **`rules`** must equal the round config above:
  `(minParticipants 3, chunkDim 4, valueScaleLog2 8, thresholdPos 32768, thresholdNeg -32768, confidenceRule 1 (NONZERO), weightRule 1 (UNIFORM), challengeWindow <owner choice, blocks>)`.
  `challengeWindow` must be greater than 0. The verifier floor used in the WorkMarket tests is 1800
  (`contracts/test/work/WorkMarketVerifiers.t.sol:276`, `FLRoundVerifier.MIN_CHALLENGE_WINDOW`).
  (`CONFIDENCE_NONZERO = 1`, `WEIGHT_UNIFORM = 1`, FederatedRoundLedger.sol:40-41.)
- **Result:** `clusterId = clusterIdOf(sender, salt)` (event `ClusterRegistered`). It becomes the
  config's `cluster_id`.

**Conflict to decide (owner):** the sender pays gas. If `registerCluster`, and every later
`commitRound`, are sent from `0xd76A...398c`, that address needs SALT for gas. That conflicts with
"no funding of the operator address until the contracts freeze tag". There are three options:

- (a) a gas-only top-up of the operator address, recorded as such;
- (b) a separate FRL coordinator key for the commits, which stays apart from the catalogue-signing
  and WorkMarket key. Core checks only the catalogue signature against `operatorAddress`;
- (c) wait for the freeze tag.

This draft does not choose.

## SALT amounts (1T to 1B supply scale)

Neither the round config, nor `RoundMeta`, nor the coordinator's job spec has a SALT-denominated
field. The training coordinator code hard-codes no SALT amount. Rewards, budgets, bonds and caps
are unset in stage 1, because amounts exist only in the stage 2 terms document. So there is
nothing to scale between the 1T and 1B supplies here. The only SALT code in this repo is
`pool-coordinator/src/wallet.rs`, which is not part of this deploy.

## Host state (2026-11-30)

- **Droplet:** `citrate-fl-coordinator` (id 624724795, 68.183.105.231, nyc1).
- **Firewall:** `fl-coordinator`.
- **Binary:** `citrate-training-coordinator` built from `8d74e76b`, sha256
  `b19b56882a282b465ff5bcad908cb4520e642b2011a7360a6be7870bd87fa082`.
- **Service account:** `sa-fl-coordinator`, with its token in `op.env`.
- **Unit:** installed and **disabled**.
- **Caddy:** disabled.
- **DNS:** the proxied A record `fl.citrate.ai` is in place.
- **Not on the host:** no `rounds.json` and no `jobs.json`.
