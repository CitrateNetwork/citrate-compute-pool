#!/usr/bin/env python3
"""frl-send: send the FRL coordinator's two transactions, and nothing else (L8-WP25).

The FL round coordinator never signs a chain transaction itself: `citrate-fl-round intent`
prints an unsigned `commitRound` intent, and the cluster is registered once with
`registerCluster`. This tool is the operator's send step for exactly those two calls on
FederatedRoundLedger, signed by the separate FRL commit key (owner decision 2026-11-30; it is
not the WorkMarket/payout key, which stays unfunded).

The key arrives only through `op run` as FRL_COMMIT_PRIVATE_KEY (see FL_COORDINATOR_DEPLOY.md
"FRL commit key"). It is never an argument, never printed, and is removed from the environment
as soon as it is read.

Refuses, before anything is signed, when:
  - the node's chain id is not --chain-id, or the ledger has no code;
  - the target is not --ledger, the value is not zero, or the selector is not registerCluster
    or commitRound;
  - the key's address is not --from;
  - the call reverts in simulation (eth_call from --from).
Without --send it is a dry run: it simulates, prices and prints, and signs nothing.

  frl-send.py --rpc URL --chain-id 40204 --ledger 0x25fc... --from 0x8783... \
      register --salt-label citrate-public-round/1 --rules 3,4,8,32768,-32768,1,1,3600 [--send]
  frl-send.py --rpc URL --chain-id 40204 --ledger 0x25fc... --from 0x8783... \
      intent --file intent.json [--send]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

from eth_account import Account
from eth_utils import keccak, to_checksum_address

KEY_ENV = "FRL_COMMIT_PRIVATE_KEY"
REGISTER_SIG = "registerCluster(bytes32,(uint16,uint32,uint8,int64,int64,uint8,uint8,uint64))"
COMMIT_SIG = "commitRound((bytes32,uint64,bytes32,bytes32,uint16,uint64,bytes32,bytes32,uint32,bytes32))"
CLUSTER_REGISTERED_SIG = (
    "ClusterRegistered(bytes32,address,(uint16,uint32,uint8,int64,int64,uint8,uint8,uint64))"
)
SELECTORS = {keccak(text=REGISTER_SIG)[:4]: "registerCluster", keccak(text=COMMIT_SIG)[:4]: "commitRound"}
# (name, bits, signed) in ClusterRules order (FederatedRoundLedger.sol `struct ClusterRules`).
RULES = [("minParticipants", 16, False), ("chunkDim", 32, False), ("valueScaleLog2", 8, False),
         ("thresholdPos", 64, True), ("thresholdNeg", 64, True), ("confidenceRule", 8, False),
         ("weightRule", 8, False), ("challengeWindow", 64, False)]
GAS_MARGIN_NUM, GAS_MARGIN_DEN = 6, 5  # 20% over the node's estimate
RECEIPT_WAIT_S = 120


class Refused(Exception):
    pass


def word(v: int) -> bytes:
    return (v % (1 << 256)).to_bytes(32, "big")


def register_calldata(salt_label: str, rules_csv: str) -> tuple[bytes, bytes]:
    parts = [p.strip() for p in rules_csv.split(",")]
    if len(parts) != len(RULES):
        raise Refused(f"--rules needs {len(RULES)} values: {', '.join(n for n, _, _ in RULES)}")
    vals = []
    for (name, bits, signed), p in zip(RULES, parts):
        v = int(p, 10)
        lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
        if not lo <= v <= hi:
            raise Refused(f"{name}={v} does not fit {'int' if signed else 'uint'}{bits}")
        vals.append(v)
    if vals[7] == 0:
        raise Refused("challengeWindow must be > 0 (it is in blocks)")
    salt = keccak(text=salt_label)
    data = keccak(text=REGISTER_SIG)[:4] + salt + b"".join(word(v) for v in vals)
    return salt, data


class Rpc:
    def __init__(self, url: str):
        self.url = url
        self.n = 0

    def __call__(self, method: str, params: list):
        self.n += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read())
        if out.get("error"):
            raise Refused(f"{method}: {out['error']}")
        return out["result"]


def checks(rpc: Rpc, chain_id: int, ledger: str, sender: str, to: str, data: bytes, value: int):
    if to.lower() != ledger.lower():
        raise Refused(f"target {to} is not the ledger {ledger}")
    if value != 0:
        raise Refused("the FRL sends carry no value")
    fn = SELECTORS.get(data[:4])
    if fn is None:
        raise Refused(f"selector 0x{data[:4].hex()} is neither registerCluster nor commitRound")
    got = int(rpc("eth_chainId", []), 16)
    if got != chain_id:
        raise Refused(f"node chain id {got} is not {chain_id}")
    if rpc("eth_getCode", [ledger, "latest"]) in ("0x", "0x0", None):
        raise Refused(f"no code at the ledger {ledger}")
    call = {"from": sender, "to": ledger, "data": "0x" + data.hex()}
    sim = rpc("eth_call", [call, "latest"])  # a revert comes back as an RPC error -> Refused
    gas = int(rpc("eth_estimateGas", [call]), 16) * GAS_MARGIN_NUM // GAS_MARGIN_DEN
    price = int(rpc("eth_gasPrice", []), 16)
    nonce = int(rpc("eth_getTransactionCount", [sender, "pending"]), 16)
    bal = int(rpc("eth_getBalance", [sender, "latest"]), 16)
    return fn, sim, gas, price, nonce, bal


def take_key(sender: str):
    raw = os.environ.pop(KEY_ENV, None)
    if not raw:
        raise Refused(f"{KEY_ENV} is not set (run under op run with the frl.env reference)")
    acct = Account.from_key(raw.strip())
    del raw
    if acct.address.lower() != sender.lower():
        raise Refused(f"the key's address {acct.address} is not --from {sender}")
    return acct


def run(argv, rpc_factory=Rpc, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpc", required=True)
    ap.add_argument("--chain-id", type=int, required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--from", dest="sender", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--salt-label", required=True)
    r.add_argument("--rules", required=True)
    r.add_argument("--send", action="store_true")
    i = sub.add_parser("intent")
    i.add_argument("--file", required=True)
    i.add_argument("--send", action="store_true")
    a = ap.parse_args(argv)
    ledger, sender = to_checksum_address(a.ledger), to_checksum_address(a.sender)
    rpc = rpc_factory(a.rpc)
    try:
        if a.cmd == "register":
            salt, data = register_calldata(a.salt_label, a.rules)
            to = ledger
            print(f"salt          0x{salt.hex()} (keccak256 of {a.salt_label!r})", file=out)
        else:
            with open(a.file) as f:
                it = json.load(f)
            if it.get("kind") != "flCommitRound" or int(it.get("chain_id", -1)) != a.chain_id:
                raise Refused("the intent is not an flCommitRound intent for this chain")
            to, data = it["to"], bytes.fromhex(it["data"].removeprefix("0x"))
            if SELECTORS.get(data[:4]) != "commitRound":
                raise Refused("the intent's data is not a commitRound call")
        fn, sim, gas, price, nonce, bal = checks(rpc, a.chain_id, ledger, sender, to, data, 0)
        cost = gas * price
        print(f"function      {fn} on {ledger} (chain {a.chain_id})", file=out)
        print(f"from          {sender} nonce {nonce} balance {bal} wei", file=out)
        print(f"gas           {gas} at {price} wei = at most {cost} wei", file=out)
        print(f"simulated     {sim}", file=out)
        print(f"calldata      0x{data.hex()}", file=out)
        acct = take_key(sender) if (a.send or os.environ.get(KEY_ENV)) else None
        if acct is not None:
            print(f"key address   {acct.address} (matches --from)", file=out)
        if bal < cost:
            raise Refused(f"balance {bal} wei is under the most this send can cost ({cost} wei)")
        if not a.send:
            print("dry run: nothing signed or sent (add --send after the owner's go)", file=out)
            return 0
        tx = {"chainId": a.chain_id, "nonce": nonce, "to": ledger, "value": 0, "gas": gas,
              "gasPrice": price, "data": data}
        signed = acct.sign_transaction(tx)
        del acct
        h = rpc("eth_sendRawTransaction", ["0x" + signed.raw_transaction.hex().removeprefix("0x")])
        print(f"sent          {h}", file=out)
        deadline = time.monotonic() + RECEIPT_WAIT_S
        rc = None
        while rc is None and time.monotonic() < deadline:
            rc = rpc("eth_getTransactionReceipt", [h])
            if rc is None:
                time.sleep(2)
        if rc is None:
            raise Refused(f"no receipt for {h} after {RECEIPT_WAIT_S} s; check it before any resend")
        status = int(rc["status"], 16)
        print(f"receipt       block {int(rc['blockNumber'], 16)} status {status} gasUsed {int(rc['gasUsed'], 16)}", file=out)
        if status != 1:
            raise Refused(f"{h} reverted")
        if fn == "registerCluster":
            topic = "0x" + keccak(text=CLUSTER_REGISTERED_SIG).hex()
            ids = [lg["topics"][1] for lg in rc["logs"]
                   if lg["address"].lower() == ledger.lower() and lg["topics"][0] == topic]
            if ids != [sim]:
                raise Refused(f"ClusterRegistered {ids} does not match the simulated cluster id {sim}")
            print(f"clusterId     {sim}", file=out)
        return 0
    except Refused as e:
        print(f"refused: {e}", file=out)
        return 2


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
