//! SEC6-05 / P-TLS: the coordinator's chain-event WebSocket (`ws_chain`) dials `wss://` with the
//! workspace TLS policy (aws-lc-rs, TLS 1.3, X25519MLKEM768 first), like every reqwest client in
//! this workspace. Before this, the dial went through tokio-tungstenite's own
//! `ClientConfig::builder()`, which needs a process-default provider; this binary compiles both
//! ring and aws-lc-rs and installs none, so a `wss://` URL could not be dialed at all, and with a
//! ring default it would have been classical. Loopback server, throwaway self-signed certificate
//! (test fixtures only).

use std::sync::Arc;

use citrate_pool_coordinator::ws_chain::WsChainSubscriber;
use citrate_pq_tls::{client_config_with_roots, KxPolicy};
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
    let tls = client_config_with_roots(KxPolicy::PreferHybrid, roots).expect("config");
    let stream = WsChainSubscriber::new(url, H160::zero())
        .connect_with_tls(tls)
        .await;
    assert!(stream.is_ok(), "wss dial failed: {:?}", stream.err());
    assert_eq!(
        seen.await.expect("server"),
        Some(NamedGroup::X25519MLKEM768)
    );
}

#[tokio::test]
async fn ws_chain_falls_back_to_x25519_for_a_classical_only_server() {
    let (url, roots, seen) = serve_wss_once(vec![aws_lc_rs::kx_group::X25519]).await;
    let tls = client_config_with_roots(KxPolicy::PreferHybrid, roots).expect("config");
    let stream = WsChainSubscriber::new(url, H160::zero())
        .connect_with_tls(tls)
        .await;
    assert!(stream.is_ok(), "wss dial failed: {:?}", stream.err());
    assert_eq!(seen.await.expect("server"), Some(NamedGroup::X25519));
}

/// Characterization of the dial this replaces: tokio-tungstenite's default `wss://` path builds
/// its config with `ClientConfig::builder()`, which has no provider to use in this binary, so it
/// never reaches the server (it panics inside the task, or errors).
#[tokio::test]
async fn characterize_the_old_default_dial_cannot_reach_the_server() {
    let (url, _roots, seen) = serve_wss_once(vec![hybrid()]).await;
    let old = tokio::spawn(async move {
        tokio_tungstenite::connect_async(url.as_str())
            .await
            .map(|_| ())
    })
    .await;
    let reached = matches!(old, Ok(Ok(())));
    assert!(!reached, "the old default dial negotiated a session");
    // The server saw either no connection or a failed handshake.
    let group = tokio::time::timeout(std::time::Duration::from_secs(5), seen)
        .await
        .ok()
        .and_then(|r| r.ok())
        .flatten();
    assert_eq!(group, None);
}
