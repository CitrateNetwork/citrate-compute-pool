"""Tests for pcap_check.py (L8-WP19a). The captures here are test fixtures (Rule 1): built in the
test from synthetic frames, never a real capture. Stdlib only.
Run: python3 -m unittest scripts/fl/pcap_check_test.py"""
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import struct
import tempfile
import unittest
from contextlib import redirect_stdout

spec = importlib.util.spec_from_file_location("pc", pathlib.Path(__file__).parent / "pcap_check.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

LOCAL = "10.0.0.5"
COORD = "198.51.100.7"  # RFC 5737 documentation address standing in for the coordinator host
OTHER = "203.0.113.9"
DATA = (b"member notes: the quick brown fox jumps over the lazy dog, then files a report "
        b"about federated rounds and LoRA rank eight adapters; line two of the private set\n") * 4


def ip4(a):
    return bytes(int(x) for x in a.split("."))


def tcp_frame(src, dst, payload, sport=50000, dport=443, seq=1):
    tcp = struct.pack("!HHIIBBHHH", sport, dport, seq, 0, 5 << 4, 0x18, 65535, 0, 0)
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp) + len(payload), 1, 0, 64, 6, 0, ip4(src), ip4(dst))
    eth = b"\x02" * 6 + b"\x04" * 6 + b"\x08\x00"
    return eth + ip + tcp + payload


def udp6_frame(src16, dst16, payload, sport=5353, dport=53):
    udp = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0)
    ip = struct.pack("!IHBB16s16s", 6 << 28, len(udp) + len(payload), 17, 64, src16, dst16)
    eth = b"\x02" * 6 + b"\x04" * 6 + b"\x86\xdd"
    return eth + ip + udp + payload


def pcap(frames, linktype=1, magic=0xA1B2C3D4, snap=None):
    out = struct.pack("<IHHiIII", magic, 2, 4, 0, 0, snap or 65535, linktype)
    for i, f in enumerate(frames):
        kept = f[:snap] if snap else f
        out += struct.pack("<IIII", 1700000000 + i, 0, len(kept), len(f)) + kept
    return out


class Fixture:
    def __init__(self, tc, frames, **kw):
        self.dir = tempfile.TemporaryDirectory()
        tc.addCleanup(self.dir.cleanup)
        d = pathlib.Path(self.dir.name)
        (d / "data").mkdir()
        (d / "data" / "notes.txt").write_bytes(DATA)
        self.data = d / "data"
        self.pcap = d / "worker.pcap"
        self.pcap.write_bytes(pcap(frames, **kw))

    def run(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = pc.main(["--pcap", str(self.pcap), "--dataset", str(self.data), "--local", LOCAL, "--allow", COORD, *extra])
        return code, json.loads(buf.getvalue())


def tls_like(n, seed):
    return hashlib.sha256(seed).digest() * (n // 32 + 1)


class PcapCheck(unittest.TestCase):
    def test_clean_capture_passes(self):
        f = Fixture(self, [tcp_frame(LOCAL, COORD, tls_like(600, b"a")), tcp_frame(COORD, LOCAL, tls_like(300, b"b"), sport=443, dport=50000)])
        code, out = f.run()
        self.assertEqual(code, 0, out)
        self.assertEqual(out["dataset_hits"], [])
        self.assertEqual(out["other_hosts"], [])
        self.assertEqual(out["packets"], 2)

    def test_assert_no_dataset_bytes_in_pcap_catches_a_plain_copy_split_across_segments(self):
        leak = DATA[40:140]
        f = Fixture(self, [tcp_frame(LOCAL, COORD, b"POST /x HTTP/1.1\r\n\r\n" + leak[:30], seq=1),
                     tcp_frame(LOCAL, COORD, leak[30:], seq=51)])
        code, out = f.run()
        self.assertEqual(code, 1)
        self.assertTrue(out["dataset_hits"], out)
        self.assertEqual(out["dataset_hits"][0]["flow"], f"{LOCAL}:50000>{COORD}:443/tcp")

    def test_the_datasets_content_hash_in_the_clear_is_a_hit(self):
        h = hashlib.sha256(DATA).hexdigest().encode()
        f = Fixture(self, [tcp_frame(LOCAL, COORD, b"{\"sha\":\"" + h + b"\"}")])
        code, out = f.run()
        self.assertEqual(code, 1)
        self.assertEqual(out["dataset_hits"][0]["kind"], "content-hash")

    def test_assert_only_coordinator_host(self):
        f = Fixture(self, [tcp_frame(LOCAL, COORD, tls_like(64, b"a")), tcp_frame(LOCAL, OTHER, tls_like(64, b"c"))])
        code, out = f.run()
        self.assertEqual(code, 1)
        self.assertEqual(out["other_hosts"], [OTHER])

    def test_ipv6_peers_are_checked_too(self):
        v6 = bytes.fromhex("20010db8000000000000000000000053")  # 2001:db8::53
        f = Fixture(self, [udp6_frame(bytes.fromhex("fd00" + "00" * 13 + "05"), v6, b"q")])
        code, out = f.run("--local", "fd00::5")
        self.assertEqual(code, 1)
        self.assertEqual(out["other_hosts"], ["2001:db8::53"])

    def test_linux_cooked_capture(self):
        frame = tcp_frame(LOCAL, OTHER, b"x")[14:]
        sll = struct.pack("!HHH8sH", 0, 1, 6, b"\x02" * 8, 0x0800) + frame
        f = Fixture(self, [sll], linktype=113)
        code, out = f.run()
        self.assertEqual(out["other_hosts"], [OTHER])

    def test_low_variety_runs_are_not_shingles(self):
        self.assertEqual(pc.shingles(b" " * 400), set())
        self.assertTrue(pc.shingles(DATA))

    def test_unreadable_input_fails_closed(self):
        for body in [b"\x0a\x0d\x0d\x0a" + b"\x00" * 40, b"\xd4\xc3", b"not a capture at all, just words"]:
            f = Fixture(self, [])
            f.pcap.write_bytes(body)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = pc.main(["--pcap", str(f.pcap), "--dataset", str(f.data), "--local", LOCAL, "--allow", COORD])
            self.assertEqual(code, 2, body)

    def test_an_empty_dataset_or_capture_is_refused(self):
        f = Fixture(self, [])
        code, out = f.run()
        self.assertEqual(code, 2)
        f2 = Fixture(self, [tcp_frame(LOCAL, COORD, b"x")])
        for p in f2.data.iterdir():
            os.remove(p)
        code, out = f2.run()
        self.assertEqual(code, 2)

    def test_a_truncated_packet_record_fails_closed(self):
        f = Fixture(self, [tcp_frame(LOCAL, COORD, b"x" * 50)])
        f.pcap.write_bytes(f.pcap.read_bytes()[:-10])
        code, out = f.run()
        self.assertEqual(code, 2)

    def test_a_snaplen_cut_capture_is_refused_not_clean(self):
        f = Fixture(self, [tcp_frame(LOCAL, COORD, DATA, dport=80)], snap=64)
        code, out = f.run()
        self.assertEqual(code, 2, out)
        self.assertIn("tcpdump -s 0", out["error"])

    def test_a_base64_copy_in_a_json_body_is_a_hit(self):
        import base64
        for k in range(3):
            body = b'{"rows":"' + base64.b64encode(DATA[k:]) + b'"}'
            f = Fixture(self, [tcp_frame(LOCAL, COORD, body)])
            code, out = f.run()
            self.assertEqual(code, 1, k)


if __name__ == "__main__":
    unittest.main()
