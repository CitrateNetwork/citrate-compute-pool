//! The worker's TLS policy is the workspace's one TLS policy (SEC6-05): see `citrate-pq-tls`
//! (`pq-tls/src/lib.rs`). Re-exported here so worker code and tests keep one import path.

pub use citrate_pq_tls::{client_config, client_config_with_roots, provider, KxPolicy};
