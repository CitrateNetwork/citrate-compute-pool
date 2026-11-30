#!/usr/bin/env python3
"""pcap_check.py (L8-WP19a): the evidence check for a live round's packet captures.

For each worker's capture (planset v060 L8-WP19, gates gfl-data / gfl-group):
  assert_no_dataset_bytes_in_pcap  no plaintext copy of the member's dataset leaves the machine:
                                   every TCP/UDP flow, reassembled in capture order, is searched
                                   for 32-byte shingles of the dataset files (taken every 16
                                   bytes, so any copy of 48 or more contiguous bytes is found)
                                   and for each file's SHA-256 hex.
  assert_only_coordinator_host     every IP peer is this machine (--local) or an allowed host
                                   (--allow: the coordinator host's addresses, resolved by the
                                   operator at run time; add the resolver if DNS is captured).

TLS ciphertext never matches a shingle, so a pass means "only encrypted bytes to the allowed
hosts", which is what the gate claims; it does not inspect inside TLS. Base64 copies of each
dataset file are searched too (at all three alignments). Other encodings and compressed copies
are NOT detected. Flows are joined in capture order with no TCP sequence handling, so a copy
spread over many tiny out-of-order or retransmitted segments can be missed; a copy of 48 or more
contiguous bytes inside one segment is always found. A capture cut by its snap length is refused.

Input: classic pcap (tcpdump -w), Ethernet, Linux cooked (SLL, SLL2), BSD loopback or raw IP.
pcapng is refused with how to convert it (editcap -F pcap). Anything unreadable fails closed.
Output: one JSON object on stdout. Exit 0 pass, 1 a dataset hit or another host, 2 unusable input.
Stdlib only. Never run on the owner's Mac against real app data (L8-WP19 non-regression).
"""
import argparse
import base64
import hashlib
import ipaddress
import json
import pathlib
import struct
import sys

WINDOW = 32
STRIDE = 16
MIN_DISTINCT = 8
MAX_SHINGLES = 2_000_000
LINK_ETHERNET, LINK_NULL, LINK_RAW, LINK_SLL, LINK_SLL2, LINK_RAW_ALT = 1, 0, 101, 113, 276, 12


class Unusable(Exception):
    pass


def shingles(data: bytes) -> set:
    """32-byte windows every 16 bytes; runs with fewer than 8 distinct bytes are skipped (padding,
    whitespace) so they cannot match by chance."""
    out = set()
    for i in range(0, max(len(data) - WINDOW + 1, 0), STRIDE):
        w = data[i:i + WINDOW]
        if len(set(w)) >= MIN_DISTINCT:
            out.add(w)
    return out


def dataset_markers(root: pathlib.Path):
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else ([root] if root.is_file() else [])
    if not files:
        raise Unusable(f"no dataset files under {root}")
    sh, hashes = set(), {}
    for p in files:
        b = p.read_bytes()
        sh |= shingles(b)
        for k in range(3):  # base64 of the file at each of the three byte alignments
            sh |= shingles(base64.b64encode(b[k:]))
        hashes[hashlib.sha256(b).hexdigest().encode()] = str(p)
        if len(sh) > MAX_SHINGLES:
            raise Unusable(f"dataset too large for one check ({MAX_SHINGLES} shingles); check a sample folder")
    if not sh:
        raise Unusable("the dataset has no searchable content (every window is low-variety)")
    return sh, hashes


def read_pcap(path: pathlib.Path):
    raw = path.read_bytes()
    if len(raw) < 24:
        raise Unusable("not a pcap file (too short)")
    magic = raw[:4]
    if magic == b"\x0a\x0d\x0d\x0a":
        raise Unusable("pcapng is not read here; convert with: editcap -F pcap in.pcapng out.pcap")
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        e = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        e = ">"
    else:
        raise Unusable("not a pcap file (unknown magic)")
    snaplen = struct.unpack(e + "I", raw[16:20])[0]
    linktype = struct.unpack(e + "I", raw[20:24])[0] & 0x0FFFFFFF
    if linktype not in (LINK_ETHERNET, LINK_NULL, LINK_RAW, LINK_SLL, LINK_SLL2, LINK_RAW_ALT):
        raise Unusable(f"link type {linktype} is not read here")
    off, frames = 24, []
    while off < len(raw):
        if off + 16 > len(raw):
            raise Unusable("truncated packet header")
        _, _, incl, orig = struct.unpack(e + "IIII", raw[off:off + 16])
        off += 16
        # A packet cut by the snap length hides its payload, so a leak in it would read as clean.
        if incl < orig or (snaplen and orig > snaplen):
            raise Unusable(f"a packet was cut by the snap length ({incl} of {orig} bytes kept); capture with tcpdump -s 0")
        if off + incl > len(raw):
            raise Unusable("truncated packet")
        frames.append(raw[off:off + incl])
        off += incl
    return linktype, frames


def l3(linktype, frame):
    """(ethertype-ish family, ip bytes) or None for a frame with no IP packet."""
    if linktype == LINK_ETHERNET:
        if len(frame) < 14:
            return None
        et, body = struct.unpack("!H", frame[12:14])[0], frame[14:]
        while et == 0x8100 and len(body) >= 4:  # VLAN
            et, body = struct.unpack("!H", body[2:4])[0], body[4:]
        return et, body
    if linktype == LINK_SLL:
        return (struct.unpack("!H", frame[14:16])[0], frame[16:]) if len(frame) >= 16 else None
    if linktype == LINK_SLL2:
        return (struct.unpack("!H", frame[0:2])[0], frame[20:]) if len(frame) >= 20 else None
    if linktype == LINK_NULL:
        if len(frame) < 4:
            return None
        fam = struct.unpack("<I", frame[:4])[0]
        return (0x0800 if fam == 2 else 0x86DD, frame[4:])
    if not frame:
        return None
    return (0x0800 if frame[0] >> 4 == 4 else 0x86DD, frame)


def parse(linktype, frame):
    """(src, dst, proto, sport, dport, payload) or None."""
    got = l3(linktype, frame)
    if not got:
        return None
    et, b = got
    if et == 0x0800 and len(b) >= 20 and b[0] >> 4 == 4:
        ihl = (b[0] & 15) * 4
        total = struct.unpack("!H", b[2:4])[0] or len(b)
        proto, src, dst, body = b[9], ipaddress.ip_address(b[12:16]), ipaddress.ip_address(b[16:20]), b[ihl:total]
    elif et == 0x86DD and len(b) >= 40 and b[0] >> 4 == 6:
        plen = struct.unpack("!H", b[4:6])[0]
        proto, src, dst, body = b[6], ipaddress.ip_address(b[8:24]), ipaddress.ip_address(b[24:40]), b[40:40 + plen]
    else:
        return None
    sport = dport = 0
    payload = b""
    if proto == 6 and len(body) >= 20:
        sport, dport = struct.unpack("!HH", body[:4])
        payload = body[(body[12] >> 4) * 4:]
    elif proto == 17 and len(body) >= 8:
        sport, dport = struct.unpack("!HH", body[:4])
        payload = body[8:]
    else:
        payload = body
    return str(src), str(dst), {6: "tcp", 17: "udp"}.get(proto, f"ip{proto}"), sport, dport, payload


def check(pcap_path, dataset, local, allow):
    sh, hashes = dataset_markers(pathlib.Path(dataset))
    linktype, frames = read_pcap(pathlib.Path(pcap_path))
    if not frames:
        raise Unusable("the capture holds no packets")
    known = {str(ipaddress.ip_address(a)) for a in [*local, *allow]}
    flows, others, n_ip = {}, set(), 0
    for fr in frames:
        p = parse(linktype, fr)
        if not p:
            continue
        n_ip += 1
        src, dst, proto, sport, dport, payload = p
        for peer in (src, dst):
            if peer not in known:
                others.add(peer)
        if payload:
            flows.setdefault(f"{src}:{sport}>{dst}:{dport}/{proto}", bytearray()).extend(payload)
    hits = []
    for flow, data in flows.items():
        data = bytes(data)
        for h, name in hashes.items():
            if h in data.lower():
                hits.append({"flow": flow, "kind": "content-hash", "file": name})
        for i in range(0, max(len(data) - WINDOW + 1, 0)):
            if data[i:i + WINDOW] in sh:
                hits.append({"flow": flow, "kind": "dataset-bytes", "offset": i})
                break
    return {"ok": not hits and not others, "packets": len(frames), "ip_packets": n_ip, "flows": len(flows),
            "dataset_hits": hits, "other_hosts": sorted(others)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--dataset", required=True, help="the dataset folder (or one file) the worker trained on")
    ap.add_argument("--local", action="append", default=[], help="this machine's addresses (repeat)")
    ap.add_argument("--allow", action="append", default=[], help="an allowed peer address (repeat)")
    a = ap.parse_args(argv)
    try:
        if not a.local or not a.allow:
            raise Unusable("--local and --allow are both required (no default host is assumed)")
        out = check(a.pcap, a.dataset, a.local, a.allow)
    except (Unusable, ValueError, OSError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 2
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
