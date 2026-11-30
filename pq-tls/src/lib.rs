//! TLS for every outbound dial in citrate-compute-pool (SEC6-05, lead decision 2026-11-30,
//! owner rule: post-quantum in transit like the chain).
//!
//! rustls on the aws-lc-rs provider, TLS 1.3 suites and version only, with the hybrid
//! post-quantum group **X25519MLKEM768** (ML-KEM-768, FIPS 203, with X25519) first. The config is
//! built here and handed to reqwest as a preconfigured TLS config ([`builder_with_config`]), so
//! the process-wide default provider (ring, through reqwest's `rustls-tls`) is never what decides.
//!
//! Two policies:
//! - [`KxPolicy::HybridOnly`]: the coordinator path (registration, leases, the delta upload).
//!   The worker-to-edge hop never uses a classical key exchange: a peer without X25519MLKEM768
//!   fails the handshake. fl.citrate.ai is served by Cloudflare's edge, which offers the hybrid
//!   group. The edge decrypts and re-encrypts to the origin; that hop is hybrid only when the
//!   origin offers X25519MLKEM768 alone (deploy doc, `FL_COORDINATOR_DEPLOY.md`), which the
//!   reroll-day checks verify before the first round (until then it is a named residual).
//! - [`KxPolicy::PreferHybrid`]: public reads (chain RPC, hash-verified artifact downloads),
//!   which carry no member data. X25519MLKEM768 first; a classical-only server still works
//!   through X25519.
//!
//! Certificate verification is unchanged: the webpki roots.

use std::sync::Arc;

use rustls::crypto::{aws_lc_rs, CryptoProvider};
use rustls::{ClientConfig, NamedGroup, RootCertStore};

/// Which key exchanges a dial may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KxPolicy {
    /// X25519MLKEM768 only: no classical fallback (member data).
    HybridOnly,
    /// X25519MLKEM768 first, classical groups after it (public reads).
    PreferHybrid,
}

/// The aws-lc-rs provider for `policy`: TLS 1.3 suites only, X25519MLKEM768 first (and alone for
/// [`KxPolicy::HybridOnly`]).
pub fn provider(policy: KxPolicy) -> CryptoProvider {
    let mut p = aws_lc_rs::default_provider();
    p.cipher_suites
        .retain(|s| s.version() == &rustls::version::TLS13);
    p.kx_groups
        .sort_by_key(|g| g.name() != NamedGroup::X25519MLKEM768);
    if policy == KxPolicy::HybridOnly {
        p.kx_groups
            .retain(|g| g.name() == NamedGroup::X25519MLKEM768);
    }
    p
}

/// A client config for `policy` trusting `roots`, TLS 1.3 only.
pub fn client_config_with_roots(
    policy: KxPolicy,
    roots: RootCertStore,
) -> Result<ClientConfig, rustls::Error> {
    let p = provider(policy);
    if p.kx_groups.first().map(|g| g.name()) != Some(NamedGroup::X25519MLKEM768) {
        // aws-lc-rs always ships the hybrid group; refuse rather than dial classical silently.
        return Err(rustls::Error::General(
            "the TLS provider offers no X25519MLKEM768".into(),
        ));
    }
    Ok(ClientConfig::builder_with_provider(Arc::new(p))
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_no_client_auth())
}

/// [`client_config_with_roots`] over the webpki roots.
pub fn client_config(policy: KxPolicy) -> Result<ClientConfig, rustls::Error> {
    let roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    client_config_with_roots(policy, roots)
}

/// A redirect-free reqwest builder over `tls` (a config from this crate). Callers add their
/// timeout. Redirects are never followed: a 3xx is returned, so a signed body is never re-sent
/// to a `Location:` past the caller's outbound gate (CP-B-012).
pub fn builder_with_config(tls: ClientConfig) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .use_preconfigured_tls(tls)
}

/// [`builder_with_config`] over the webpki roots for `policy`.
pub fn builder(policy: KxPolicy) -> Result<reqwest::ClientBuilder, rustls::Error> {
    Ok(builder_with_config(client_config(policy)?))
}

/// A redirect-free, timeout-bounded client over `tls`.
pub fn client_with_tls(timeout: std::time::Duration, tls: ClientConfig) -> reqwest::Client {
    builder_with_config(tls)
        .timeout(timeout)
        .build()
        .expect("failed to build redirect-safe outbound HTTP client")
}
