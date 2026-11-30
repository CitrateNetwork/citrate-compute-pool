//! No public IPv4 literal in this repo's public docs and scripts (L8-WP25 follow-up, 2026-11-30).
//!
//! The FL coordinator sits behind Cloudflare and its firewall takes 443 from Cloudflare only, so
//! its origin IP is not published; the same goes for any other droplet. A doc or script names the
//! host and how to read its address (`doctl compute droplet get <id> --format PublicIPv4`), never
//! the address. Loopback, private (RFC 1918), shared (RFC 6598), link-local, unspecified,
//! broadcast, multicast and documentation (RFC 5737) addresses are allowed.
//!
//! Scope: `deploy/`, `docs/`, `scripts/` and the top-level `*.md` files. Test code may use any
//! literal it needs (it is not a host).

use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate sits in the workspace root")
        .to_path_buf()
}

/// True for an address that may be written down: nothing routable on the public internet.
fn allowed(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    let shared = o[0] == 100 && (64..=127).contains(&o[1]); // RFC 6598
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        || shared
}

/// Every dotted-quad IPv4 literal in `text` (not part of a longer dotted number such as a version
/// `1.2.3.4.5`), with its 1-based line.
fn ipv4_literals(text: &str) -> Vec<(usize, Ipv4Addr)> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let starts = b[i].is_ascii_digit()
                && (i == 0 || !(b[i - 1].is_ascii_digit() || b[i - 1] == b'.'));
            if !starts {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') {
                j += 1;
            }
            let token = line[i..j].trim_end_matches('.');
            if token.split('.').count() == 4 {
                if let Ok(ip) = token.parse::<Ipv4Addr>() {
                    out.push((n + 1, ip));
                }
            }
            i = j.max(i + 1);
        }
    }
    out
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn scoped_files() -> Vec<PathBuf> {
    let root = repo_root();
    let mut files = Vec::new();
    for d in ["deploy", "docs", "scripts"] {
        walk(&root.join(d), &mut files);
    }
    if let Ok(rd) = std::fs::read_dir(&root) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && p.extension().is_some_and(|x| x == "md") {
                files.push(p);
            }
        }
    }
    files.sort();
    files
}

#[test]
fn no_public_ipv4_literal_in_public_docs_and_scripts() {
    let root = repo_root();
    let mut found = Vec::new();
    for f in scoped_files() {
        // Binary or non-UTF-8 files are not docs or scripts.
        let Ok(text) = std::fs::read_to_string(&f) else {
            continue;
        };
        for (line, ip) in ipv4_literals(&text) {
            if !allowed(ip) {
                let rel = f.strip_prefix(&root).unwrap_or(&f).display().to_string();
                found.push(format!("{rel}:{line}: {ip}"));
            }
        }
    }
    assert!(
        found.is_empty(),
        "a public IPv4 address is written in a public doc or script; name the host and how to read \
         its address instead (doctl), never the address:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_scan_covers_the_coordinator_deploy_docs() {
    let files = scoped_files();
    for want in [
        "deploy/coordinator/README.md",
        "deploy/coordinator/PUBLIC_ROUND_1_DRAFT.md",
        "deploy/coordinator/deploy.sh",
    ] {
        assert!(
            files.iter().any(|f| f.ends_with(want)),
            "{want} is not scanned"
        );
    }
}

#[test]
fn the_matcher_finds_public_addresses_and_allows_the_rest() {
    // A made-up routable address, built at run time so this file holds no literal of one.
    let public = format!("{}.{}.{}.{}", 64, 233, 160, 9);
    let text = format!(
        "ssh root@{public}\nlocal 127.0.0.1 and 10.1.2.3 and 192.168.1.1 and 172.20.0.5\n\
         docs 192.0.2.7 198.51.100.9 203.0.113.1 and 100.64.0.1 and 0.0.0.0\nversion 1.2.3.4.5 is not an address"
    );
    let hits: Vec<_> = ipv4_literals(&text)
        .into_iter()
        .filter(|(_, ip)| !allowed(*ip))
        .collect();
    assert_eq!(hits, vec![(1, public.parse::<Ipv4Addr>().unwrap())]);
    assert!(ipv4_literals("v1.2.3.4.5").is_empty());
    assert_eq!(ipv4_literals("(x, 8.8.8.8, y)").len(), 1);
    assert!(!allowed("8.8.8.8".parse().unwrap()));
}
