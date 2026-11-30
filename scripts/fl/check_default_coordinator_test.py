"""Tests for check_default_coordinator.py (L8-WP25). The coordinator here is a test fixture
(Rule 1): a function that answers like /v1/status and /v1/rounds, signed with a throwaway key.
Run: python -m unittest scripts/fl/check_default_coordinator_test.py (deps:
deploy/coordinator/frl-send.requirements.txt)."""
import importlib.util
import io
import pathlib
import unittest

from eth_account import Account
from eth_account.messages import encode_defunct
from eth_utils import keccak

spec = importlib.util.spec_from_file_location(
    "cdc", pathlib.Path(__file__).parent / "check_default_coordinator.py")
cdc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cdc)

KEY = "0x" + keccak(text="check-default-coordinator test key, not a secret").hex()
OPERATOR = Account.from_key(KEY).address
URL = "https://fl.citrate.example"


def signed(body, key=KEY):
    inner = keccak(cdc.canonical_json(body).encode())
    sig = Account.sign_message(encode_defunct(primitive=inner), private_key=key).signature
    return {**body, "sig": "0x" + bytes(sig).hex()}


def fixture(status=None, cat=None, flaky=False):
    n = {"status": 0}
    status = status or {"settlement": "shadow", "pending": 0, "leased": 0}
    cat = cat if cat is not None else signed({"v": 1, "chainId": 40204, "issuedAt": 5,
                                              "rounds": [{"roundId": "0x01", "terms": None}]})

    def fetch(url):
        if url.endswith("/v1/status"):
            n["status"] += 1
            return {**status, "pending": n["status"]} if flaky else status
        if url.endswith("/v1/rounds"):
            return cat
        raise AssertionError(url)
    return fetch


class Check(unittest.TestCase):
    def run_check(self, fetch, url=URL, operator=OPERATOR, chain=40204):
        out = io.StringIO()
        return cdc.check(url, operator, chain, fetch=fetch, out=out), out.getvalue()

    def test_canonical_json_matches_the_coordinators_golden_vector(self):
        # training-coordinator/src/fl_catalog_tests.rs canonical_json_sorts_keys_at_every_depth
        import json
        v = json.loads('{"b":1,"a":{"d":[2,{"z":0,"y":-1}],"c":"x\\n\\"é"},"A":null}')
        self.assertEqual(cdc.canonical_json(v), '{"A":null,"a":{"c":"x\\n\\"é","d":[2,{"y":-1,"z":0}]},"b":1}')
        with self.assertRaises(cdc.Failed):
            cdc.canonical_json({"x": 1.5})

    def test_integers_wider_than_64_bits_are_refused(self):
        self.assertEqual(cdc.canonical_json([(1 << 64) - 1, -(1 << 63)]), "[18446744073709551615,-9223372036854775808]")
        for v in (1 << 64, -(1 << 63) - 1):
            with self.assertRaises(cdc.Failed):
                cdc.canonical_json({"n": v})

    def test_a_redirect_is_refused(self):
        import urllib.request
        h = cdc._NoRedirect()
        req = urllib.request.Request("https://fl.citrate.example/v1/rounds")
        with self.assertRaises(cdc.Failed) as e:
            h.redirect_request(req, None, 302, "Found", {}, "http://evil.example/v1/rounds")
        self.assertIn("follows no redirect", str(e.exception))

    def test_a_signed_shadow_catalogue_passes(self):
        code, out = self.run_check(fixture())
        self.assertEqual(code, 0, out)
        self.assertIn(f"signed by the operator {OPERATOR}", out)

    def test_another_signer_fails(self):
        other = "0x" + keccak(text="another key").hex()
        cat = signed({"v": 1, "chainId": 40204, "issuedAt": 5, "rounds": []}, key=other)
        code, out = self.run_check(fixture(cat=cat))
        self.assertEqual(code, 1)
        self.assertIn("not the operator", out)

    def test_a_changed_body_fails_the_signature(self):
        cat = signed({"v": 1, "chainId": 40204, "issuedAt": 5, "rounds": []})
        cat["issuedAt"] = 6
        code, out = self.run_check(fixture(cat=cat))
        self.assertEqual(code, 1)

    def test_live_settlement_wrong_chain_terms_http_or_a_writing_status_fail(self):
        cases = [
            (fixture(status={"settlement": "live"}), URL, 40204, "not 'shadow'"),
            (fixture(), URL, 1, "chainId=40204"),
            (fixture(cat=signed({"v": 1, "chainId": 40204, "issuedAt": 5,
                                 "rounds": [{"terms": {"url": "u", "sha256": "0x"}}]})), URL, 40204, "terms"),
            (fixture(), "http://fl.citrate.example", 40204, "must be https"),
            (fixture(flaky=True), URL, 40204, "not a true read"),
        ]
        for fetch, url, chain, why in cases:
            code, out = self.run_check(fetch, url=url, chain=chain)
            self.assertEqual(code, 1, why)
            self.assertIn(why, out)


if __name__ == "__main__":
    unittest.main()
