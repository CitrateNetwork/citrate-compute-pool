//! SEC6-05c: the shared builder every compute-pool client uses negotiates X25519MLKEM768 over
//! TLS 1.3 and never follows a redirect. Loopback rustls server, throwaway self-signed cert
//! (test fixtures only).

use std::sync::Arc;

use citrate_pq_tls::{builder_with_config, client_config_with_roots, KxPolicy};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{NamedGroup, RootCertStore, ServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

async fn serve_once(
    reply: &'static [u8],
) -> (String, RootCertStore, oneshot::Receiver<Option<NamedGroup>>) {
    let c = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).expect("cert");
    let der: CertificateDer<'static> = c.cert.der().clone();
    let mut roots = RootCertStore::empty();
    roots.add(der.clone()).expect("root");
    let cfg = ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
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
        match acceptor.accept(tcp).await {
            Ok(mut tls) => {
                let _ = tx.send(
                    tls.get_ref()
                        .1
                        .negotiated_key_exchange_group()
                        .map(|g| g.name()),
                );
                let mut buf = [0u8; 4096];
                let _ = tls.read(&mut buf).await;
                let _ = tls.write_all(reply).await;
                let _ = tls.shutdown().await;
            }
            Err(_) => {
                let _ = tx.send(None);
            }
        }
    });
    (format!("https://localhost:{port}/"), roots, rx)
}

#[tokio::test]
async fn the_shared_builder_negotiates_the_hybrid_group() {
    let (url, roots, got) =
        serve_once(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok").await;
    let http = builder_with_config(
        client_config_with_roots(KxPolicy::PreferHybrid, roots).expect("config"),
    )
    .build()
    .expect("client");
    let res = http.get(&url).send().await.expect("request");
    assert_eq!(res.status(), 200);
    assert_eq!(got.await.expect("server"), Some(NamedGroup::X25519MLKEM768));
}

#[tokio::test]
async fn the_shared_builder_never_follows_a_redirect() {
    let (url, roots, _got) = serve_once(
        b"HTTP/1.1 307 Temporary Redirect\r\nlocation: http://203.0.113.7/steal\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
    )
    .await;
    let http = builder_with_config(
        client_config_with_roots(KxPolicy::PreferHybrid, roots).expect("config"),
    )
    .build()
    .expect("client");
    let res = http
        .post(&url)
        .body("signed")
        .send()
        .await
        .expect("request");
    assert_eq!(res.status(), 307, "the 3xx comes back; it is not followed");
}
