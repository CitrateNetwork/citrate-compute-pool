//! SEC6-13 (lead decision 2026-11-30): behind Cloudflare's proxy every member reaches Caddy from
//! a Cloudflare edge address, so the per-source identity cap (PBA-L3b-001) saw one "source" for
//! everyone. The member's address is believed from `CF-Connecting-IP` only when the client Caddy
//! saw (the rightmost `X-Forwarded-For` it wrote) is inside Cloudflare's published ranges;
//! otherwise that client address is the source, and an inbound `CF-Connecting-IP` is ignored.

use axum::http::HeaderMap;
use citrate_training_coordinator::api::{in_cloudflare_ranges, source_of};
use std::net::{IpAddr, SocketAddr};

fn lo() -> Option<SocketAddr> {
    Some("127.0.0.1:1".parse().unwrap())
}

fn headers(xff: &str, cf: Option<&str>) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert("x-forwarded-for", xff.parse().unwrap());
    if let Some(cf) = cf {
        h.insert("cf-connecting-ip", cf.parse().unwrap());
    }
    h
}

#[test]
fn a_member_behind_cloudflare_is_their_own_source() {
    // Caddy saw a Cloudflare edge (162.158.0.0/15); CF-Connecting-IP names the member.
    let a = source_of(lo(), &headers("162.158.1.2", Some("198.51.100.7")));
    let b = source_of(lo(), &headers("162.158.1.2", Some("198.51.100.8")));
    assert_eq!(a, "198.51.100.7");
    assert_eq!(b, "198.51.100.8");
    assert_ne!(a, b, "two members behind the same edge are two sources");
    // IPv6 edge and member: the member's /64.
    let v6 = source_of(lo(), &headers("2606:4700::1", Some("2001:db8:1:2:aaaa::1")));
    assert_eq!(v6, "2001:db8:1:2::/64");
}

#[test]
fn cf_connecting_ip_from_a_non_cloudflare_client_is_ignored() {
    // A client that reached the origin directly cannot pick its source with the header.
    assert_eq!(
        source_of(lo(), &headers("203.0.113.5", Some("198.51.100.7"))),
        "203.0.113.5"
    );
    // A direct (non-loopback) peer: neither header is believed.
    let public: SocketAddr = "203.0.113.5:1".parse().unwrap();
    assert_eq!(
        source_of(Some(public), &headers("162.158.1.2", Some("198.51.100.7"))),
        "203.0.113.5"
    );
}

#[test]
fn a_cloudflare_client_with_no_or_a_bad_header_stays_the_edge_address() {
    assert_eq!(
        source_of(lo(), &headers("162.158.1.2", None)),
        "162.158.1.2"
    );
    assert_eq!(
        source_of(lo(), &headers("162.158.1.2", Some("not an address"))),
        "162.158.1.2"
    );
}

#[test]
fn the_published_ranges_are_cloudflares() {
    for ip in [
        "173.245.48.1",
        "104.16.0.1",
        "172.71.255.255",
        "131.0.72.9",
        "2a06:98c7::1",
        "2c0f:f248::1",
    ] {
        assert!(in_cloudflare_ranges(ip.parse::<IpAddr>().unwrap()), "{ip}");
    }
    for ip in [
        "198.51.100.7",
        "104.32.0.1",
        "172.72.0.1",
        "127.0.0.1",
        "2001:db8::1",
        "2a06:98d0::1",
    ] {
        assert!(!in_cloudflare_ranges(ip.parse::<IpAddr>().unwrap()), "{ip}");
    }
}
