"""Fail closed when the dedicated FL Caddy example loses origin authentication."""

import json
import os
import shutil
import base64
import subprocess
import tempfile
import unittest
from pathlib import Path


SOURCE = Path(__file__).with_name("Caddyfile.fl-aop")
CA_PATH = "/etc/caddy/origin/fl.citrate.ai.client-ca.pem"


class FlAopCaddyTest(unittest.TestCase):
    def test_dedicated_host_template_has_no_gateway_host_or_header_delete(self):
        source = SOURCE.read_text()
        self.assertIn("fl.citrate.ai {", source)
        self.assertNotIn("coordinator.citrate.ai {", source)
        self.assertNotIn("header_up -X-Citrate-Verified-Proxy", source)
        self.assertIn("trusted_ca_cert_file " + CA_PATH, source)
        self.assertNotIn("cloudflare-origin-pull-ca.pem", source)

    def test_adapted_route_requires_client_auth_before_proxy_marker(self):
        caddy = shutil.which("caddy")
        openssl = shutil.which("openssl")
        if not caddy or not openssl:
            if os.environ.get("CITRATE_REQUIRE_CADDY") == "1":
                self.fail("hosted AOP check requires Caddy and OpenSSL")
            self.skipTest("Caddy adapter and OpenSSL are needed")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            zone_ca = root / "zone-client-ca.pem"
            wrong_zone_ca = root / "wrong-zone-client-ca.pem"
            for name, cert in (("fl.citrate.ai", zone_ca), ("other.example", wrong_zone_ca)):
                key = root / (name + ".key")
                make = subprocess.run(
                    [openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                     "-nodes", "-days", "1", "-subj", "/CN=" + name,
                     "-keyout", str(key), "-out", str(cert)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(make.returncode, 0, make.stderr)
            path = root / "Caddyfile"
            path.write_text(SOURCE.read_text().replace(CA_PATH, str(zone_ca)))
            run = subprocess.run(
                [caddy, "adapt", "--config", str(path), "--adapter", "caddyfile"],
                capture_output=True,
                text=True,
                check=False,
            )
            zone_der = subprocess.check_output([openssl, "x509", "-in", str(zone_ca), "-outform", "DER"])
            wrong_zone_der = subprocess.check_output([openssl, "x509", "-in", str(wrong_zone_ca), "-outform", "DER"])
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads(run.stdout)
        servers = data["apps"]["http"]["servers"].values()
        matching = [
            (server, route)
            for server in servers
            for route in server.get("routes", [])
            if any("fl.citrate.ai" in m.get("host", []) for m in route.get("match", []))
        ]
        self.assertEqual(len(matching), 1)
        server, route = matching[0]
        policies = [
            policy for policy in server["tls_connection_policies"]
            if "fl.citrate.ai" in policy.get("match", {}).get("sni", [])
        ]
        self.assertEqual(len(policies), 1)
        policy = policies[0]
        self.assertEqual(policy["protocol_min"], "tls1.3")
        self.assertEqual(policy["curves"], ["x25519mlkem768"])
        auth = policy["client_authentication"]
        self.assertEqual(auth["mode"], "require_and_verify")
        trusted = auth["ca"]["trusted_ca_certs"]
        self.assertEqual(trusted, [base64.b64encode(zone_der).decode()])
        self.assertNotIn(base64.b64encode(wrong_zone_der).decode(), trusted)
        proxy = route["handle"][0]["routes"][0]["handle"][0]
        self.assertEqual(proxy["handler"], "reverse_proxy")
        self.assertEqual(proxy["upstreams"], [{"dial": "127.0.0.1:8088"}])
        self.assertEqual(
            proxy["headers"]["request"]["set"]["X-Citrate-Verified-Proxy"],
            ["cloudflare-aop"],
        )


if __name__ == "__main__":
    unittest.main()
