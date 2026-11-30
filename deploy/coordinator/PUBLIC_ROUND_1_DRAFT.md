---
created: 2026-11-30T01:45:00Z
branch: docs/v60-l8-wp25-round-config-draft
author: Larry Klosowski (L8 lane, Claude Opus 5.5)
status: DRAFT, NOT LIVE. Round 1 starts on the new (TOK1B) chain after the 0.6.0 reroll, not on r1007. No round file, job file or config is on any host. The coordinator does not start until the three items in "Waits on" are done and the owner (or the lead, by owner delegation) approves the final values.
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

## Where round 1 runs (owner, 2026-11-30)

Round 1 starts on the **new chain**, after the 0.6.0 release on the TOK1B genesis, not on r1007.
The owner's three devices are its roster. On r1007 the coordinator stays disabled and no interim
round runs. The start sequence is the reroll-day checklist in `FL_COORDINATOR_DEPLOY.md` section 7.

The r1007 values below (ledger address, cluster id, simulation) are a rehearsal: they show the
call is well formed and the rules pass `registerCluster`. The new chain's values replace them on
reroll day.

## Waits on (the first start needs all three)

1. **`cluster_id`**: the `registerCluster` transaction below, sent on the new chain from the FRL
   commit key after the owner's go (relayed by the lead). It is **not** sent on r1007.
2. **`roster`**: the owner's three devices' worker keys (L8-WP05, private), strictly ascending. No
   fake or placeholder roster.
3. ~~Cloudflare step 3~~: done 2026-11-30 (Full strict rule for this host, Origin CA certificate,
   Caddy running; see `FL_COORDINATOR_DEPLOY.md` step 3).

`config_hash` and `round_id` are computed by `citrate-fl-round config-hash` once `cluster_id` and
the roster exist. They are never chosen by hand.

## The round config

| Field | Value | Status | Source |
|---|---|---|---|
| `chain_id` | `40204` | approved | network profile (r1007) |
| `ledger` | `0x25fc02fbfad9589d0dde84f858d0962bfa0253c5` | approved | FederatedRoundLedger, core `src-tauri/addresses/40204.json` |
| `cluster_id` | `0x397c2359c0daeb9b337a0341b7d4c447ca657f89d5ef712692418ac36280a08f` once sent | **waits on the owner's go** | the `registerCluster` call below; `clusterIdOf(0x8783...90F6, salt)` read on r1007 2026-11-30 |
| `base_model_sha256` | `0xa555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2` | approved | core `src-tauri/src/model.rs` `MODEL_SHA256` (`gemma-4-E4B-it-Q4_0.gguf`); the file downloaded from `https://citrate.ai/download/model` on build host 2 hashed to this value on 2026-11-30 |
| `start_adapter_sha256` | `0xdec10270f71ac4958409d6ad95a13a50ab10e4041e5c5e81dc6dd883023dc2d6` | approved parameters, sha recorded | `citrate-fl-round init-adapter --base gemma-4-E4B-it-Q4_0.gguf --rank 16 --alpha 16 --targets attn_q,attn_v --seed 1 --out start-r16-a16-s1.gguf`, built from compute-pool main `8d74e76b`; 132 tensors, 4,538,368 values, 18,162,464 bytes; the same sha on a second run |
| `roster` | none yet | **waits on L8-WP05** | device worker keys, strictly ascending |
| `min_participants` | `3` | approved (test default) | `training-coordinator/src/fl_round_tests.rs:203`; the floor is `MIN_PARTICIPANTS_FLOOR = 3` (`round.rs:20`) |
| `chunk_dim` | `4` | **draft** until L8-WP19 measures it (lead, 2026-11-30), **see note 1** | `fl_round_tests.rs:204` |
| `value_scale_log2` | `8` | approved (test default) | `fl_round_tests.rs:205` |
| `threshold_pos` | `32768` | approved (test default) | `fl_round_tests.rs:206` |
| `threshold_neg` | `-32768` | approved (test default) | `fl_round_tests.rs:207` |
| `confidence` | `Nonzero` | approved (test default) | `fl_round_tests.rs:208`; FRL accepts only `CONFIDENCE_NONZERO` |
| `weight` | `Uniform` | approved (test default) | `fl_round_tests.rs:209`; FRL accepts only `WEIGHT_UNIFORM` |
| `max_values` | `4538368` | approved (lead, owner-delegated, 2026-11-30), **see note 2** | the start adapter's exact value count |
| `clip_l2` | `268435456` (2^28) | **draft** until L8-WP19 measures honest update norms, **see note 3** | FL_ROUND_V2 (citrate-chain `docs/fl/FL_ROUND_V2.md`), SEC6-01 lead decision 2026-11-30 |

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
layout is fixed by the start adapter). Approved 2026-11-30.

**Note 3, `clip_l2`.** Round configs are FL_ROUND_V2: each member's delta is clipped on the
device to this L2 norm (on the Q16 grid, after the `2^value_scale_log2` scaling) and the
coordinator excludes any delta above it; a v1 config (no `clip_l2`) is refused. With
`value_scale_log2 = 8` one adapter unit is `2^24` on the grid, so `2^28` is an L2 norm of 16 in
the adapter's own units over all 4,538,368 values. An honest rank 16 update with a typical
per-value change near `1e-3` has a norm near `2^25`, eight times below the bound, so the bound
only bites on an outlier. WP19 measures real norms on the two-machine round before the value is
approved.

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
- **Sender:** the FRL commit key `0x87837B667118432D88d7cc646e44fE15B2B890F6`
  (`op://citrate-fl-coordinator/fl-coordinator.frl-commit/FRL_COMMIT_PRIVATE_KEY`). `commitRound`
  refuses any other sender (`msg.sender != cl.coordinator`), so this key sends every later commit
  too. Owner decision 2026-11-30: a separate key, so the WorkMarket/payout key
  `0xd76A68A7d491FdE6404B5F2CE596382f146b398c` stays unfunded; the FRL key holds r1007 testnet gas
  only. Core checks only the catalogue signature against `operatorAddress`, which stays `0xd76A...`.
- **`salt`:** `keccak256("citrate-public-round/1")` =
  `0x94f6732dd4700e5dd0a50e28ad0496e24400beee33855c1982d873866fc39fd8`.
- **`rules`**, equal to the round config above:
  `(minParticipants 3, chunkDim 4, valueScaleLog2 8, thresholdPos 32768, thresholdNeg -32768, confidenceRule 1 (NONZERO), weightRule 1 (UNIFORM), challengeWindow 3600)`.
  (`CONFIDENCE_NONZERO = 1`, `WEIGHT_UNIFORM = 1`, FederatedRoundLedger.sol:40-41.)
- **`challengeWindow` is in blocks, not seconds** (`deadline = block.number + challengeWindow`,
  FederatedRoundLedger.sol:197). The owner chose 3600 (2026-11-30) with the verifier floor of 1800
  in mind (`FLRoundVerifier.MIN_CHALLENGE_WINDOW`, also blocks). r1007 measured 2.01 s per block
  over 36,000 blocks on 2026-11-30, so 3600 blocks is about 2.0 hours, and one hour (about 1790
  blocks) would fall under the floor. **The owner confirms 3600 blocks with the go.**
- **Rules are fixed for the life of the cluster.** If L8-WP19 changes `chunk_dim`, the round needs a
  new cluster (a new salt, for example `citrate-public-round/2`), not an edit.
- **Calldata** (selector `0x0d036b39`, checked by `frl_send_test.py` as a golden vector):

```
0x0d036b3994f6732dd4700e5dd0a50e28ad0496e24400beee33855c1982d873866fc39fd8
  0000000000000000000000000000000000000000000000000000000000000003
  0000000000000000000000000000000000000000000000000000000000000004
  0000000000000000000000000000000000000000000000000000000000000008
  0000000000000000000000000000000000000000000000000000000000008000
  ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff8000
  0000000000000000000000000000000000000000000000000000000000000001
  0000000000000000000000000000000000000000000000000000000000000001
  0000000000000000000000000000000000000000000000000000000000000e10
```

- **Simulated on r1007** (2026-11-30, `eth_call` from the FRL commit address): no revert, returns
  `clusterId 0x397c2359c0daeb9b337a0341b7d4c447ca657f89d5ef712692418ac36280a08f`, equal to
  `clusterIdOf(0x8783...90F6, salt)`. `eth_estimateGas` 195,890.
- **The send** (after the owner's go; the dry run is the same line without `--send`):

```sh
set -a; . /etc/citrate-fl-coordinator/op.env; set +a
op run --env-file=/etc/citrate-fl-coordinator/frl.env -- \
  /opt/frl-send/bin/python /opt/frl-send/frl-send.py --rpc https://rpc.citrate.ai --chain-id 40204 \
  --ledger 0x25fc02fbfad9589d0dde84f858d0962bfa0253c5 \
  --from 0x87837B667118432D88d7cc646e44fE15B2B890F6 \
  register --salt-label citrate-public-round/1 --rules 3,4,8,32768,-32768,1,1,3600 --send
```

- **Result:** the tool checks the receipt's `ClusterRegistered` cluster id equals the simulated one.
  It becomes the config's `cluster_id`.

## SALT amounts (1T to 1B supply scale)

Neither the round config, nor `RoundMeta`, nor the coordinator's job spec has a SALT-denominated
field. The training coordinator code hard-codes no SALT amount. Rewards, budgets, bonds and caps
are unset in stage 1, because amounts exist only in the stage 2 terms document. So there is
nothing to scale between the 1T and 1B supplies here. The only SALT code in this repo is
`pool-coordinator/src/wallet.rs`, which is not part of this deploy.

## Host state (2026-11-30)

- **Droplet:** `citrate-fl-coordinator` (id 624724795, nyc1). Its origin IP is not published (the
  firewall takes 443 from Cloudflare only); read it with `doctl compute droplet get 624724795
  --format PublicIPv4 --no-header`.
- **Firewall:** `fl-coordinator`.
- **Binary:** `citrate-training-coordinator` built from `8d74e76b`, sha256
  `b19b56882a282b465ff5bcad908cb4520e642b2011a7360a6be7870bd87fa082`.
- **Service account:** `sa-fl-coordinator`, with its token in `op.env`.
- **Unit:** installed and **disabled**.
- **Caddy:** disabled.
- **DNS:** the proxied A record `fl.citrate.ai` is in place.
- **Not on the host:** no `rounds.json` and no `jobs.json`.
