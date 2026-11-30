#!/usr/bin/env python3
"""Check a network's default FL coordinator the way core does (L8-WP25's named check).

  check_default_coordinator.py --url https://fl.citrate.ai --operator 0xd76A... --chain-id 40204

Passes only when:
  - the URL is https (the TLS certificate is verified by urllib's default context);
  - GET /v1/status answers, says settlement "shadow", and two reads in a row return the same
    counts (the status route is a true read, CP-B-009);
  - GET /v1/rounds is `{"v": 1, "chainId": <chain id>, "rounds": [...], "issuedAt": n, "sig": ...}`
    and `sig` (EIP-191 over keccak256 of the canonical JSON of the body without `sig`) recovers
    to --operator, the address core trusts (`flCoordinator.operatorAddress`);
  - every round's `terms` is null (stage 1: no terms published).
Canonical JSON (training-coordinator/src/fl_catalog.rs): keys sorted at every depth, no
whitespace, strings escaped as serde_json does, integers only. Prints one line per check.
"""
import argparse
import json
import sys
import urllib.request

from eth_account import Account
from eth_account.messages import encode_defunct
from eth_utils import keccak, to_checksum_address

CATALOG_VERSION = 1


class Failed(Exception):
    pass


def canonical_json(v) -> str:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, int):
        # serde_json's integers are i64 or u64; anything wider has no single spelling.
        if not -(1 << 63) <= v < (1 << 64):
            raise Failed(f"{v} does not fit a 64-bit integer")
        return str(v)
    if isinstance(v, float):
        raise Failed(f"{v} is not an integer")
    if isinstance(v, list):
        return "[" + ",".join(canonical_json(x) for x in v) + "]"
    if isinstance(v, dict):
        # Rust sorts String keys by bytes; UTF-8 byte order equals code point order.
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + canonical_json(v[k])
                              for k in sorted(v)) + "}"
    raise Failed(f"unexpected JSON value {v!r}")


def recover(envelope: dict) -> str:
    body = dict(envelope)
    sig = body.pop("sig", None)
    if not isinstance(sig, str) or not sig.startswith("0x"):
        raise Failed("the envelope has no 0x sig")
    raw = bytes.fromhex(sig[2:])
    if len(raw) != 65 or raw[64] not in (27, 28):
        raise Failed("sig must be 65 bytes with v 27 or 28")
    inner = keccak(canonical_json(body).encode())
    return Account.recover_message(encode_defunct(primitive=inner), signature=raw)


# Cloudflare refuses Python's default user agent (403); core's own reads use ureq's.
USER_AGENT = "citrate-check-default-coordinator/1"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is refused: it could leave https or the coordinator's host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Failed(f"{req.full_url} redirects to {newurl}; the check follows no redirect")


_OPENER = urllib.request.build_opener(_NoRedirect)


def get_json(url: str):
    req = urllib.request.Request(url, headers={"user-agent": USER_AGENT, "accept": "application/json"})
    with _OPENER.open(req, timeout=20) as r:
        if r.status != 200:
            raise Failed(f"{url} answered {r.status}")
        return json.loads(r.read())


def check(url: str, operator: str, chain_id: int, fetch=get_json, out=sys.stdout) -> int:
    try:
        if not url.startswith("https://"):
            raise Failed("the coordinator URL must be https")
        base = url.rstrip("/")
        s1, s2 = fetch(base + "/v1/status"), fetch(base + "/v1/status")
        if s1.get("settlement") != "shadow":
            raise Failed(f"settlement is {s1.get('settlement')!r}, not 'shadow'")
        print("ok   status: settlement shadow", file=out)
        if s1 != s2:
            raise Failed("two status reads in a row differ: the status route is not a true read")
        print("ok   status: two reads agree (read-only)", file=out)
        cat = fetch(base + "/v1/rounds")
        if cat.get("v") != CATALOG_VERSION or cat.get("chainId") != chain_id:
            raise Failed(f"catalogue v={cat.get('v')} chainId={cat.get('chainId')}, want v=1 chainId={chain_id}")
        print(f"ok   catalogue: v 1, chain {chain_id}", file=out)
        signer = recover(cat)
        if signer.lower() != operator.lower():
            raise Failed(f"the catalogue is signed by {signer}, not the operator {to_checksum_address(operator)}")
        print(f"ok   catalogue: signed by the operator {signer}", file=out)
        rounds = cat.get("rounds")
        if not isinstance(rounds, list):
            raise Failed("rounds is not a list")
        if any(r.get("terms") is not None for r in rounds):
            raise Failed("a round names terms: stage 1 publishes none")
        print(f"ok   catalogue: {len(rounds)} round(s), no terms", file=out)
        return 0
    except Failed as e:
        print(f"FAIL {e}", file=out)
        return 1
    except Exception as e:  # network, TLS, JSON: the check failed, say why
        print(f"FAIL {type(e).__name__}: {e}", file=out)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--operator", required=True)
    ap.add_argument("--chain-id", type=int, required=True)
    a = ap.parse_args()
    return check(a.url, a.operator, a.chain_id)


if __name__ == "__main__":
    sys.exit(main())
