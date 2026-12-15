//! SEC6-05 / P-TLS: the coordinator's chain-event WebSocket (`ws_chain`) dials `wss://` with the
//! workspace TLS policy (aws-lc-rs, TLS 1.3, X25519MLKEM768 only), like every member-data
//! client in this workspace: a server that offers only classical key exchange is refused, never
//! dialed classically. Before this, the dial went through tokio-tungstenite's own
//! `ClientConfig::builder()`, which needs a process-default provider; this binary compiles both
//! ring and aws-lc-rs and installs none, so a `wss://` URL could not be dialed at all. Loopback
//! server, throwaway self-signed certificate (test fixtures only).

use std::sync::Arc;

use citrate_pool_coordinator::ws_chain::{WsChainSubscriber, WS_CHAIN_KX};
use citrate_pq_tls::KxPolicy;
use ethereum_types::H160;
use futures_util::{SinkExt, StreamExt};
use rustls::crypto::{aws_lc_rs, CryptoProvider, SupportedKxGroup};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{NamedGroup, RootCertStore, ServerConfig};
use tokio::sync::oneshot;
use tokio_tungstenite::tungstenite::Message;

/// A one-connection `wss://` JSON-RPC server that offers only `groups`, answers the first
/// `eth_subscribe` with a subscription id, and reports the negotiated group (None on a failed
/// handshake).
async fn serve_wss_once(
    groups: Vec<&'static dyn SupportedKxGroup>,
) -> (String, RootCertStore, oneshot::Receiver<Option<NamedGroup>>) {
    let c = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).expect("cert");
    let der: CertificateDer<'static> = c.cert.der().clone();
    let mut roots = RootCertStore::empty();
    roots.add(der.clone()).expect("root");
    let provider = CryptoProvider {
        kx_groups: groups,
        ..aws_lc_rs::default_provider()
    };
    let cfg = ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(
            vec![der],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(c.key_pair.serialize_der())),
        )
        .expect("server");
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
        let tls = match acceptor.accept(tcp).await {
            Ok(tls) => tls,
            Err(_) => {
                let _ = tx.send(None);
                return;
            }
        };
        let _ = tx.send(
            tls.get_ref()
                .1
                .negotiated_key_exchange_group()
                .map(|g| g.name()),
        );
        let Ok(mut ws) = tokio_tungstenite::accept_async(tls).await else {
            return;
        };
        if let Some(Ok(Message::Text(_subscribe))) = ws.next().await {
            let ack = r#"{"jsonrpc":"2.0","id":1,"result":"0xfeed"}"#;
            let _ = ws.send(Message::Text(ack.into())).await;
        }
        // Hold the socket open until the client goes away.
        while let Some(Ok(_)) = ws.next().await {}
    });
    (format!("wss://localhost:{port}/"), roots, rx)
}

fn hybrid() -> &'static dyn SupportedKxGroup {
    aws_lc_rs::kx_group::X25519MLKEM768
}

#[tokio::test]
async fn ws_chain_dials_wss_with_the_hybrid_group() {
    let (url, roots, seen) = serve_wss_once(vec![hybrid()]).await;
    let stream = WsChainSubscriber::new(url, H160::zero())
        .connect_with_roots(roots)
        .await;
    assert!(stream.is_ok(), "wss dial failed: {:?}", stream.err());
    assert_eq!(
        seen.await.expect("server"),
        Some(NamedGroup::X25519MLKEM768)
    );
}

#[tokio::test]
async fn ws_chain_refuses_a_classical_only_server() {
    let classical: Vec<&'static dyn SupportedKxGroup> = vec![
        aws_lc_rs::kx_group::X25519,
        aws_lc_rs::kx_group::SECP256R1,
        aws_lc_rs::kx_group::SECP384R1,
    ];
    let (url, roots, seen) = serve_wss_once(classical).await;
    let stream = WsChainSubscriber::new(url, H160::zero())
        .connect_with_roots(roots)
        .await;
    assert!(
        stream.is_err(),
        "a classical-only wss server was accepted (classical key exchange on the chain leg)"
    );
    assert_eq!(
        seen.await.expect("server"),
        None,
        "the server completed a classical handshake"
    );
}

#[test]
fn ws_chain_key_exchange_is_hybrid_only() {
    assert_eq!(WS_CHAIN_KX, KxPolicy::HybridOnly);
}

/// Characterization of the dial this replaces: tokio-tungstenite's default `wss://` path builds
/// its config with `ClientConfig::builder()`. Here that path is given the loopback certificate
/// as a trusted root and a server that offers both the hybrid and a classical group, so the
/// only thing missing is a process-default provider: this binary compiles ring and aws-lc-rs
/// and installs neither, so building the config panics and the server is never reached.
#[tokio::test]
async fn characterize_the_old_default_dial_has_no_provider() {
    let (url, roots, seen) = serve_wss_once(vec![hybrid(), aws_lc_rs::kx_group::X25519]).await;
    let old = tokio::spawn(async move {
        let cfg = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        tokio_tungstenite::connect_async_tls_with_config(
            url.as_str(),
            None,
            false,
            Some(tokio_tungstenite::Connector::Rustls(Arc::new(cfg))),
        )
        .await
        .map(|_| ())
    })
    .await;
    match old {
        Err(e) => assert!(
            e.is_panic(),
            "the old dial task failed without a panic: {e}"
        ),
        Ok(r) => panic!("the old dial built a config without a provider: {r:?}"),
    }
    let group = tokio::time::timeout(std::time::Duration::from_secs(2), seen)
        .await
        .ok()
        .and_then(|r| r.ok())
        .flatten();
    assert_eq!(group, None);
}
