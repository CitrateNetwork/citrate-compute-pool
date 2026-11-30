"""Tests for frl-send.py (L8-WP25). Run: python3 -m unittest deploy/coordinator/frl_send_test.py
in a venv with deploy/coordinator/frl-send.requirements.txt installed (--require-hashes).

The RPC here is a test fixture (Rule 1): it answers like a node and records what was sent.
"""
import importlib.util
import io
import json
import os
import pathlib
import tempfile
import unittest

from eth_account import Account
from eth_utils import keccak

HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("frl_send", HERE / "frl-send.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

LEDGER = "0x25fc02fbfad9589d0dde84f858d0962bfa0253c5"
# A throwaway test key derived from a public label; never a real key. Distinct bytes, so the
# "never printed" check cannot match an ordinary calldata word.
TEST_KEY = "0x" + keccak(text="frl-send test key, not a secret").hex()
TEST_ADDR = Account.from_key(TEST_KEY).address
CLUSTER = "0x397c2359c0daeb9b337a0341b7d4c447ca657f89d5ef712692418ac36280a08f"
RULES = "3,4,8,32768,-32768,1,1,3600"
# Golden calldata: the exact registerCluster call in PUBLIC_ROUND_1_DRAFT.md (salt
# keccak256("citrate-public-round/1")), simulated against r1007 on 2026-11-30.
GOLDEN = (
    "0x0d036b39"
    "94f6732dd4700e5dd0a50e28ad0496e24400beee33855c1982d873866fc39fd8"
    + "".join(format(v % (1 << 256), "064x") for v in [3, 4, 8, 32768, -32768, 1, 1, 3600])
)


class FakeRpc:
    def __init__(self, chain=40204, balance=10**18, revert=False, log_cluster=CLUSTER, code="0x6080", status="0x1"):
        self.chain, self.balance, self.revert, self.sent, self.calls = chain, balance, revert, [], []
        self.log_cluster, self.code, self.status = log_cluster, code, status

    def __call__(self, url):
        return self.rpc

    def rpc(self, method, params):
        self.calls.append(method)
        if method == "eth_chainId":
            return hex(self.chain)
        if method == "eth_getCode":
            return self.code
        if method == "eth_call":
            if self.revert:
                raise fs.Refused("eth_call: execution reverted")
            return CLUSTER
        if method == "eth_estimateGas":
            return hex(195890)
        if method == "eth_gasPrice":
            return hex(10**9)
        if method == "eth_getTransactionCount":
            return "0x0"
        if method == "eth_getBalance":
            return hex(self.balance)
        if method == "eth_sendRawTransaction":
            self.sent.append(params[0])
            return "0x" + "ab" * 32
        if method == "eth_getTransactionReceipt":
            topic = "0x" + keccak(text=fs.CLUSTER_REGISTERED_SIG).hex()
            return {"status": self.status, "blockNumber": "0x10", "gasUsed": "0x2fd32",
                    "logs": [{"address": LEDGER, "topics": [topic, self.log_cluster, "0x" + "00" * 32]}]}
        raise AssertionError(method)


def base(sender=TEST_ADDR):
    return ["--rpc", "http://fixture", "--chain-id", "40204", "--ledger", LEDGER, "--from", sender]


class FrlSend(unittest.TestCase):
    def setUp(self):
        os.environ.pop(fs.KEY_ENV, None)

    def go(self, argv, rpc):
        out = io.StringIO()
        code = fs.run(argv, rpc_factory=rpc, out=out)
        return code, out.getvalue()

    def test_register_calldata_is_the_documented_golden_call(self):
        salt, data = fs.register_calldata("citrate-public-round/1", RULES)
        self.assertEqual("0x" + data.hex(), GOLDEN)
        self.assertEqual("0x" + salt.hex(), "0x94f6732dd4700e5dd0a50e28ad0496e24400beee33855c1982d873866fc39fd8")

    def test_dry_run_signs_nothing_and_needs_no_key(self):
        rpc = FakeRpc()
        code, out = self.go(base() + ["register", "--salt-label", "citrate-public-round/1", "--rules", RULES], rpc)
        self.assertEqual(code, 0, out)
        self.assertIn("dry run", out)
        self.assertEqual(rpc.sent, [])

    def test_send_signs_exactly_the_call_with_the_key_and_reads_the_cluster_id(self):
        rpc = FakeRpc()
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "citrate-public-round/1", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 0, out)
        self.assertNotIn(fs.KEY_ENV, os.environ, "the key leaves the environment once read")
        self.assertNotIn(TEST_KEY[2:], out, "the key is never printed")
        self.assertEqual(len(rpc.sent), 1)
        import rlp
        fields = rlp.decode(bytes.fromhex(rpc.sent[0][2:]))
        nonce, price, gas, to, value, data = fields[:6]
        self.assertEqual("0x" + to.hex(), LEDGER)
        self.assertEqual(value, b"")
        self.assertEqual("0x" + data.hex(), GOLDEN)
        self.assertEqual(int.from_bytes(gas, "big"), 195890 * 6 // 5)
        self.assertEqual(Account.recover_transaction(rpc.sent[0]), TEST_ADDR)
        v = int.from_bytes(fields[6], "big")
        self.assertIn(v, (40204 * 2 + 35, 40204 * 2 + 36), "EIP-155 replay protection for 40204")
        self.assertIn(f"clusterId     {CLUSTER}", out)

    def test_a_receipt_whose_cluster_id_differs_from_the_simulation_fails(self):
        rpc = FakeRpc(log_cluster="0x" + "22" * 32)
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "citrate-public-round/1", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("does not match the simulated cluster id", out)

    def test_a_ledger_with_no_code_is_refused_before_signing(self):
        rpc = FakeRpc(code="0x")
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("no code at the ledger", out)
        self.assertEqual(rpc.sent, [])

    def test_a_reverted_receipt_is_a_failure(self):
        rpc = FakeRpc(status="0x0")
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "citrate-public-round/1", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("reverted", out)
        self.assertNotIn("clusterId", out)

    def test_a_key_for_another_address_is_refused_before_signing(self):
        rpc = FakeRpc()
        os.environ[fs.KEY_ENV] = "0x" + keccak(text="another test key").hex()
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("is not --from", out)
        self.assertEqual(rpc.sent, [])

    def test_send_without_the_key_is_refused(self):
        rpc = FakeRpc()
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("is not set", out)
        self.assertEqual(rpc.sent, [])

    def test_wrong_chain_is_refused(self):
        rpc = FakeRpc(chain=1)
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("chain id 1", out)
        self.assertEqual(rpc.sent, [])

    def test_a_reverting_call_is_refused(self):
        rpc = FakeRpc(revert=True)
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertEqual(rpc.sent, [])

    def test_too_little_gas_money_is_refused(self):
        rpc = FakeRpc(balance=1)
        os.environ[fs.KEY_ENV] = TEST_KEY
        code, out = self.go(base() + ["register", "--salt-label", "x", "--rules", RULES, "--send"], rpc)
        self.assertEqual(code, 2)
        self.assertIn("balance", out)
        self.assertEqual(rpc.sent, [])

    def test_rules_out_of_range_or_zero_window_are_refused(self):
        for rules in ["3,4,8,32768,-32768,1,1,0", "70000,4,8,1,-1,1,1,1", "3,4,8,1,-1,1,1"]:
            with self.assertRaises(fs.Refused):
                fs.register_calldata("x", rules)

    def test_intent_must_be_a_commit_to_the_ledger(self):
        commit_sel = keccak(text=fs.COMMIT_SIG)[:4].hex()
        cases = [
            ({"kind": "flCommitRound", "chain_id": 40204, "to": "0x" + "11" * 20, "data": "0x" + commit_sel}, "is not the ledger"),
            ({"kind": "flCommitRound", "chain_id": 40204, "to": LEDGER, "data": "0xa9059cbb"}, "not a commitRound"),
            ({"kind": "other", "chain_id": 40204, "to": LEDGER, "data": "0x" + commit_sel}, "not an flCommitRound"),
            ({"kind": "flCommitRound", "chain_id": 1, "to": LEDGER, "data": "0x" + commit_sel}, "not an flCommitRound"),
        ]
        for intent, why in cases:
            rpc = FakeRpc()
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(intent, f)
            os.environ[fs.KEY_ENV] = TEST_KEY
            code, out = self.go(base() + ["intent", "--file", f.name, "--send"], rpc)
            os.unlink(f.name)
            self.assertEqual(code, 2, intent)
            self.assertIn(why, out)
            self.assertEqual(rpc.sent, [])


if __name__ == "__main__":
    unittest.main()
