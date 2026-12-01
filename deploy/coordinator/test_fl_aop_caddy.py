"""Fail closed when the dedicated FL Caddy example loses origin authentication."""

import json
import shutil
import ssl
import subprocess
import tempfile
import unittest
from pathlib import Path


SOURCE = Path(__file__).with_name("Caddyfile.fl-aop")
CA_PATH = "/etc/caddy/cloudflare-origin-pull-ca.pem"


class FlAopCaddyTest(unittest.TestCase):
    def test_dedicated_host_template_has_no_gateway_host_or_header_delete(self):
        source = SOURCE.read_text()
        self.assertIn("fl.citrate.ai {", source)
        self.assertNotIn("coordinator.citrate.ai {", source)
        self.assertNotIn("header_up -X-Citrate-Verified-Proxy", source)
        self.assertIn("trusted_ca_cert_file " + CA_PATH, source)

    def test_adapted_route_requires_client_auth_before_proxy_marker(self):
        caddy = shutil.which("caddy")
        ca = ssl.get_default_verify_paths().cafile
        if not caddy or not ca:
            self.skipTest("Caddy adapter and local public CA bundle are needed")
        source = SOURCE.read_text().replace(CA_PATH, ca)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "Caddyfile"
            path.write_text(source)
            run = subprocess.run(
                [caddy, "adapt", "--config", str(path), "--adapter", "caddyfile"],
                capture_output=True,
                text=True,
                check=False,
            )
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
        self.assertTrue(auth["ca"]["trusted_ca_certs"])
        proxy = route["handle"][0]["routes"][0]["handle"][0]
        self.assertEqual(proxy["handler"], "reverse_proxy")
        self.assertEqual(proxy["upstreams"], [{"dial": "127.0.0.1:8088"}])
        self.assertEqual(
            proxy["headers"]["request"]["set"]["X-Citrate-Verified-Proxy"],
            ["cloudflare-aop"],
        )


if __name__ == "__main__":
    unittest.main()
