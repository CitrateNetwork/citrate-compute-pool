//! SEC6-05 (lead decision 2026-11-30, owner PQ rule): the worker's and the coordinator's TLS is
//! rustls on aws-lc-rs, TLS 1.3 only, with the hybrid post-quantum group X25519MLKEM768 first.
//! These tests prove NEGOTIATION, not configuration: a loopback rustls server with a throwaway
//! self-signed certificate, the real client config (through reqwest, as production dials), and
//! the group both sides agreed. Test fixtures only (Rule 1): no production endpoint is touched.

use std::sync::Arc;

use citrate_training_worker::outbound::client_with_tls;
use citrate_training_worker::tls::{client_config_with_roots, provider, KxPolicy};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{NamedGroup, RootCertStore, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

struct Cert {
    der: CertificateDer<'static>,
    key: Vec<u8>,
}

fn cert() -> Cert {
    let c = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).expect("cert");
    Cert {
        der: c.cert.der().clone(),
        key: c.key_pair.serialize_der(),
    }
}

fn roots(c: &Cert) -> RootCertStore {
    let mut r = RootCertStore::empty();
    r.add(c.der.clone()).expect("root");
    r
}

/// A server config: aws-lc-rs with `groups` (in order) and `versions`.
fn server(
    c: &Cert,
    groups: &[NamedGroup],
    versions: &[&'static rustls::SupportedProtocolVersion],
) -> ServerConfig {
    let mut p = rustls::crypto::aws_lc_rs::default_provider();
    p.kx_groups.retain(|g| groups.contains(&g.name()));
    p.kx_groups
        .sort_by_key(|g| groups.iter().position(|n| *n == g.name()));
    ServerConfig::builder_with_provider(Arc::new(p))
        .with_protocol_versions(versions)
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(
            vec![c.der.clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(c.key.clone())),
        )
        .expect("server config")
}

/// Serve one HTTPS request on loopback; report the group the server negotiated (None when the
/// handshake failed).
async fn serve_once(cfg: ServerConfig) -> (String, oneshot::Receiver<Option<NamedGroup>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let (tx, rx) = oneshot::channel();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(cfg));
    tokio::spawn(async move {
        let Ok((tcp, _)) = listener.accept().await else {
            let _ = tx.send(None);
            return;
        };
        match acceptor.accept(tcp).await {
            Ok(mut tls) => {
                let g = tls
                    .get_ref()
                    .1
                    .negotiated_key_exchange_group()
                    .map(|g| g.name());
                let _ = tx.send(g);
                let mut buf = [0u8; 4096];
                let _ = tls.read(&mut buf).await;
                let _ = tls
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                    )
                    .await;
                let _ = tls.shutdown().await;
            }
            Err(_) => {
                let _ = tx.send(None);
            }
        }
    });
    (format!("https://localhost:{port}/"), rx)
}

async fn client_group(
    c: &Cert,
    policy: KxPolicy,
    url_port: &str,
) -> Result<Option<NamedGroup>, String> {
    // A raw rustls client with the same config, to read the CLIENT side's negotiated group.
    let cfg = client_config_with_roots(policy, roots(c)).map_err(|e| e.to_string())?;
    let port: u16 = url_port.parse().map_err(|_| "port".to_string())?;
    let tcp = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| e.to_string())?;
    let name = rustls::pki_types::ServerName::try_from("localhost").map_err(|e| e.to_string())?;
    let tls = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(name, tcp)
        .await
        .map_err(|e| e.to_string())?;
    Ok(tls
        .get_ref()
        .1
        .negotiated_key_exchange_group()
        .map(|g| g.name()))
}

fn port_of(url: &str) -> String {
    url.trim_start_matches("https://localhost:")
        .trim_end_matches('/')
        .to_string()
}

#[tokio::test]
async fn the_worker_client_negotiates_x25519mlkem768_on_both_sides() {
    let c = cert();
    let pq_server = || {
        server(
            &c,
            &[NamedGroup::X25519MLKEM768, NamedGroup::X25519],
            &[&rustls::version::TLS13],
        )
    };
    for policy in [KxPolicy::HybridOnly, KxPolicy::PreferHybrid] {
        // Through reqwest, as the worker dials.
        let (url, got) = serve_once(pq_server()).await;
        let http = client_with_tls(
            std::time::Duration::from_secs(10),
            client_config_with_roots(policy, roots(&c)).expect("client config"),
        );
        let res = http.get(&url).send().await.expect("request");
        assert_eq!(res.status(), 200);
        assert_eq!(
            got.await.expect("server"),
            Some(NamedGroup::X25519MLKEM768),
            "{policy:?}: server side"
        );
        // The client side agrees.
        let (url, got) = serve_once(pq_server()).await;
        let g = client_group(&c, policy, &port_of(&url))
            .await
            .expect("handshake");
        assert_eq!(
            g,
            Some(NamedGroup::X25519MLKEM768),
            "{policy:?}: client side"
        );
        assert_eq!(got.await.expect("server"), Some(NamedGroup::X25519MLKEM768));
    }
}

#[tokio::test]
async fn a_classical_only_peer_is_refused_on_the_coordinator_path() {
    let c = cert();
    let (url, got) = serve_once(server(
        &c,
        &[NamedGroup::X25519],
        &[&rustls::version::TLS13],
    ))
    .await;
    let http = client_with_tls(
        std::time::Duration::from_secs(10),
        client_config_with_roots(KxPolicy::HybridOnly, roots(&c)).expect("client config"),
    );
    assert!(
        http.get(&url).send().await.is_err(),
        "no classical fallback for member data"
    );
    assert_eq!(got.await.expect("server"), None);
}

#[tokio::test]
async fn public_reads_fall_back_to_x25519_against_a_classical_peer() {
    let c = cert();
    let (url, got) = serve_once(server(
        &c,
        &[NamedGroup::X25519],
        &[&rustls::version::TLS13],
    ))
    .await;
    let g = client_group(&c, KxPolicy::PreferHybrid, &port_of(&url))
        .await
        .expect("handshake");
    assert_eq!(g, Some(NamedGroup::X25519));
    assert_eq!(got.await.expect("server"), Some(NamedGroup::X25519));
}

#[tokio::test]
async fn a_tls_1_2_only_peer_is_refused_under_both_policies() {
    let c = cert();
    for policy in [KxPolicy::HybridOnly, KxPolicy::PreferHybrid] {
        let (url, got) = serve_once(server(
            &c,
            &[NamedGroup::X25519MLKEM768, NamedGroup::X25519],
            &[&rustls::version::TLS12],
        ))
        .await;
        assert!(
            client_group(&c, policy, &port_of(&url)).await.is_err(),
            "{policy:?}"
        );
        assert_eq!(got.await.expect("server"), None);
    }
}

#[test]
fn the_provider_puts_the_hybrid_group_first_and_offers_only_tls_1_3_suites() {
    let p = provider(KxPolicy::PreferHybrid);
    assert_eq!(
        p.kx_groups.first().map(|g| g.name()),
        Some(NamedGroup::X25519MLKEM768)
    );
    assert!(p
        .cipher_suites
        .iter()
        .all(|s| s.version() == &rustls::version::TLS13));
    let h = provider(KxPolicy::HybridOnly);
    let names: Vec<NamedGroup> = h.kx_groups.iter().map(|g| g.name()).collect();
    assert_eq!(names, vec![NamedGroup::X25519MLKEM768]);
}
