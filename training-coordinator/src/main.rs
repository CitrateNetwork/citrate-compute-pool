//! The coordinator daemon.
//!
//! ```sh
//! CITRATE_COORDINATOR_STATE=/var/lib/citrate/coordinator.json \
//! CITRATE_COORDINATOR_BIND=0.0.0.0:8088 \
//!   citrate-training-coordinator
//! ```
//!
//! Jobs are loaded from a catalogue file at boot (`CITRATE_COORDINATOR_JOBS`), a
//! JSON array of `JobSpec`. Adding work is editing that file and restarting —
//! deliberately, for now: a fleet of five machines does not need a job-authoring
//! API, and not having one means there is no privileged write path to secure.
//! Jobs already recorded keep their state; only unseen ids are added.
//!
//! Admission policy (PBA-L3b-001):
//!
//! - `CITRATE_COORDINATOR_H01_WORKERS` — comma-separated worker addresses the
//!   operator has vetted for H-01 (ladder) work. A self-reported H-01 probe from
//!   any other key is granted `federated`. Unset means nobody is granted H-01.
//! - `CITRATE_COORDINATOR_OPEN_TIER` — highest tier granted to unvouched
//!   workers: `probe` (default) or `federated`. `CITRATE_COORDINATOR_H01_WORKERS`
//!   lists the vouched addresses, which may take any tier.
//! - `CITRATE_COORDINATOR_MAX_WORKERS_PER_SOURCE` — distinct unvouched keys one
//!   client address may register (default 16).
//! - `CITRATE_COORDINATOR_MAX_LEASES_PER_SOURCE` — live leases unvouched
//!   workers of one source group (IPv4 address, IPv6 /48) may hold (default 4).
//!
//! Federated LoRA rounds (HUP-S9.2), off unless set:
//!
//! - `CITRATE_COORDINATOR_FL_DELTA_DIR` — where workers' delta artifacts are
//!   stored. Setting it serves `PUT /v1/fl/delta/{sha256}`; unset, the route
//!   does not exist.
//! - `CITRATE_COORDINATOR_FL_MAX_DELTA_BYTES` — operator cap per artifact
//!   (default 256 MiB; the round's own `max_values` bound applies too).
//! - `CITRATE_COORDINATOR_FL_DELTA_KEY_FILE` — required with the delta dir: a
//!   32-byte owner-only key file. Deltas are sealed at rest under it (CPS-1) and
//!   deleted 30 days after their round closes, by an hourly sweep (SEC6-05).
//!
//! Round catalogue (L8-WP20), off unless `CITRATE_COORDINATOR_FL_ROUNDS` is set:
//!
//! - `CITRATE_COORDINATOR_FL_ROUNDS` — the operator's round file, a JSON array
//!   of `fl_catalog::RoundMeta`. Setting it serves `GET /v1/rounds` and
//!   `GET /v1/rounds/{id}`; with `CITRATE_COORDINATOR_FL_DELTA_DIR` also set,
//!   `GET /v1/rounds/{id}/adapter` serves published rounds from
//!   `<delta dir>/rounds/<round id hex>/`. Every entry must match the
//!   `lora_delta` jobs in the state, or the coordinator refuses to start.
//! - `CITRATE_COORDINATOR_OPERATOR_KEYSTORE` — Web3 v3 keystore of the key that
//!   signs the catalogue.
//! - `CITRATE_COORDINATOR_OPERATOR_PASSPHRASE_FILE` — a file holding its
//!   passphrase, readable by the service only (systemd `LoadCredential`).
//! - `CITRATE_COORDINATOR_OPERATOR_ADDRESS` — the address the key must have.
//!   All three are required when the catalogue is on; there is no unsigned
//!   catalogue and no raw-key fallback.
//! - `CITRATE_COORDINATOR_CATALOGUE_MLDSA_SEED_FILE` — the catalogue's ML-DSA-65
//!   seed (made once on the FL host by `citrate-training-coordinator pq-keygen
//!   --out FILE`; 0400, owned by the service user, never in 1Password), and
//!   `CITRATE_COORDINATOR_OPERATOR_MLDSA_PUB_KECCAK` — keccak256 of its public
//!   key, which must match. Both are required with the catalogue: every list is
//!   signed by BOTH keys (hybrid), never by the classical key alone.
//!
//! `citrate-training-coordinator pq-keygen --out FILE` writes a new catalogue
//! seed (refusing an existing file) and prints only the public key (0x hex, for
//! the network profile's `flCoordinator.operatorMldsaPub`) and its keccak256.

use std::net::SocketAddr;
use std::sync::Arc;

use citrate_training_coordinator::api::{router, Coordinator};
use citrate_training_coordinator::job::JobSpec;
use citrate_training_coordinator::state::Policy;
use citrate_training_coordinator::store::Store;

fn main() -> anyhow::Result<()> {
    // `pq-keygen --out FILE`: the catalogue's ML-DSA-65 key, made once on the FL host.
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("pq-keygen") {
        let out = match (argv.get(2).map(String::as_str), argv.get(3), argv.len()) {
            (Some("--out"), Some(p), 4) => p.clone(),
            _ => anyhow::bail!("usage: citrate-training-coordinator pq-keygen --out FILE"),
        };
        let pk =
            citrate_training_coordinator::fl_catalog::catalogue_keygen(std::path::Path::new(&out))
                .map_err(|e| anyhow::anyhow!(e))?;
        println!("OPERATOR_MLDSA_PUB=0x{}", hex::encode(&pk));
        println!(
            "OPERATOR_MLDSA_PUB_KECCAK=0x{}",
            hex::encode(citrate_training_worker::fl::keccak(&[&pk]))
        );
        return Ok(());
    }
    // L8-WP25: under `op run` the operator key arrives in the environment. Take it and remove it
    // before the async runtime starts any thread, so no other thread can read the environment
    // while it changes and nothing started later inherits the key.
    let operator_key = citrate_training_coordinator::fl_catalog::take_secret_env(
        citrate_training_coordinator::fl_catalog::OPERATOR_KEY_ENV,
    );
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(run(operator_key))
}

async fn run(operator_key: Option<zeroize::Zeroizing<String>>) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let state_path = std::env::var("CITRATE_COORDINATOR_STATE")
        .unwrap_or_else(|_| "./coordinator-state.json".into());
    let bind =
        std::env::var("CITRATE_COORDINATOR_BIND").unwrap_or_else(|_| "127.0.0.1:8088".into());

    let policy = policy_from_env()?;
    if policy.trusted_h01.is_empty() {
        tracing::warn!(
            "CITRATE_COORDINATOR_H01_WORKERS is unset: no worker will be granted H-01 \
             (self-reported probes are not trusted for the ladder, PBA-L3b-001)"
        );
    }
    tracing::info!(
        h01_workers = policy.trusted_h01.len(),
        open_tier = ?policy.open_tier,
        max_workers_per_source = policy.max_workers_per_source,
        lease_window_secs = policy.lease_window_secs,
        max_leases_per_source = policy.max_leases_per_source,
        "admission policy"
    );
    let coord = Arc::new(Coordinator::open_with(Store::new(&state_path), policy)?);

    if let Ok(jobs_path) = std::env::var("CITRATE_COORDINATOR_JOBS") {
        let raw = std::fs::read_to_string(&jobs_path)?;
        let specs: Vec<JobSpec> = serde_json::from_str(&raw)?;
        let known = coord.snapshot();
        let mut added = 0usize;
        for s in specs {
            // Never clobber a job that is mid-flight or finished.
            if known.jobs.contains_key(&s.id) {
                continue;
            }
            coord.add_job(s)?;
            added += 1;
        }
        tracing::info!(catalogue = %jobs_path, added, "job catalogue loaded");
    }

    let counts = coord.snapshot().counts();
    tracing::info!(
        pending = counts.pending,
        leased = counts.leased,
        done = counts.done,
        quarantined = counts.quarantined,
        workers = counts.workers,
        settlement = "shadow",
        "coordinator starting"
    );

    let mut app = router(coord.clone());
    let delta_dir = std::env::var("CITRATE_COORDINATOR_FL_DELTA_DIR").ok();
    if let Some(catalog) = catalog_from_env(&coord, delta_dir.as_deref(), operator_key)? {
        app = app.merge(catalog);
    }
    if let Some(dir) = delta_dir {
        let max = match std::env::var("CITRATE_COORDINATOR_FL_MAX_DELTA_BYTES") {
            Ok(raw) => raw.trim().parse::<u64>().map_err(|e| {
                anyhow::anyhow!("CITRATE_COORDINATOR_FL_MAX_DELTA_BYTES={raw:?}: {e}")
            })?,
            Err(_) => citrate_training_coordinator::fl_upload::DEFAULT_MAX_DELTA_BYTES,
        };
        // Fail closed: no delta is ever stored in the clear (SEC6-05).
        let key_file = std::env::var("CITRATE_COORDINATOR_FL_DELTA_KEY_FILE").map_err(|_| {
            anyhow::anyhow!(
                "CITRATE_COORDINATOR_FL_DELTA_DIR is set, so CITRATE_COORDINATOR_FL_DELTA_KEY_FILE is required"
            )
        })?;
        let key = citrate_training_coordinator::delta_vault::DeltaKey::load(std::path::Path::new(
            &key_file,
        ))
        .map_err(|e| anyhow::anyhow!("CITRATE_COORDINATOR_FL_DELTA_KEY_FILE: {e}"))?;
        let store = citrate_training_coordinator::fl_upload::DeltaStore::new(&dir, max, key)?;
        spawn_retention_sweep(store.clone())?;
        tracing::info!(%dir, max_bytes = max, "federated LoRA delta uploads enabled (sealed at rest)");
        app = app.merge(citrate_training_coordinator::fl_upload::fl_router(
            coord, store,
        ));
    }

    let listener = tokio::net::TcpListener::bind(&bind).await?;
    tracing::info!(%bind, "listening");
    // Connect info feeds the per-source identity cap (PBA-L3b-001).
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

/// Every hour, delete sealed deltas 30 days after their round closes (SEC6-05). Close times come
/// from the operator's round file when one is configured; a delta of a round it does not list
/// goes 30 days after it was stored.
fn spawn_retention_sweep(
    store: citrate_training_coordinator::fl_upload::DeltaStore,
) -> anyhow::Result<()> {
    use citrate_training_coordinator::fl_catalog;
    let mut closes: std::collections::BTreeMap<[u8; 32], u64> = Default::default();
    if let Ok(rounds_file) = std::env::var("CITRATE_COORDINATOR_FL_ROUNDS") {
        let metas = fl_catalog::load_round_file(std::path::Path::new(&rounds_file))
            .map_err(|e| anyhow::anyhow!("{rounds_file}: {e}"))?;
        for m in metas {
            if let Some(id) = fl_catalog::parse_b32(&m.round_id) {
                closes.insert(id, m.closes_at);
            }
        }
    }
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(3600));
        loop {
            tick.tick().await;
            let st = store.clone();
            let closes = closes.clone();
            let gone = tokio::task::spawn_blocking(move || {
                st.sweep(
                    |r| closes.get(r).copied(),
                    citrate_training_coordinator::delta_vault::now_secs(),
                )
            })
            .await
            .unwrap_or_default();
            if !gone.is_empty() {
                tracing::info!(deleted = gone.len(), "fl deltas past retention deleted");
            }
        }
    });
    Ok(())
}

/// The round catalogue routes, when `CITRATE_COORDINATOR_FL_ROUNDS` is set.
/// Fails closed: a round file without a loadable operator key, or with an
/// entry that does not match the job state, stops the boot.
fn catalog_from_env(
    coord: &Arc<Coordinator>,
    delta_dir: Option<&str>,
    operator_key: Option<zeroize::Zeroizing<String>>,
) -> anyhow::Result<Option<axum::Router>> {
    use citrate_training_coordinator::fl_catalog;
    let Ok(rounds_file) = std::env::var("CITRATE_COORDINATOR_FL_ROUNDS") else {
        if operator_key.is_some()
            || std::env::var_os("CITRATE_COORDINATOR_OPERATOR_KEYSTORE").is_some()
        {
            tracing::warn!(
                "an operator key is configured but CITRATE_COORDINATOR_FL_ROUNDS is not: the \
                 round catalogue is off and the key is not loaded"
            );
        }
        return Ok(None);
    };
    let need = |k: &str| {
        std::env::var(k).map_err(|_| {
            anyhow::anyhow!("CITRATE_COORDINATOR_FL_ROUNDS is set, so {k} is required")
        })
    };
    let declared = need("CITRATE_COORDINATOR_OPERATOR_ADDRESS")?;
    // Signed into every catalogue body (core refuses a list for another chain).
    let chain_id = fl_catalog::parse_chain_id(&need("CITRATE_COORDINATOR_CHAIN_ID")?)
        .map_err(|e| anyhow::anyhow!("CITRATE_COORDINATOR_CHAIN_ID: {e}"))?;
    let keystore_set = std::env::var_os("CITRATE_COORDINATOR_OPERATOR_KEYSTORE").is_some()
        || std::env::var_os("CITRATE_COORDINATOR_OPERATOR_PASSPHRASE_FILE").is_some();
    let signer = match operator_key {
        // One source of the key, never two: a stray keystore beside an op-run key is a mistake.
        Some(_) if keystore_set => anyhow::bail!(
            "{} and a keystore are both configured; use one",
            fl_catalog::OPERATOR_KEY_ENV
        ),
        Some(key) => fl_catalog::operator_from_raw_key(key, &declared),
        None => {
            let keystore = need("CITRATE_COORDINATOR_OPERATOR_KEYSTORE")?;
            let pass_file = need("CITRATE_COORDINATOR_OPERATOR_PASSPHRASE_FILE")?;
            fl_catalog::load_operator(
                std::path::Path::new(&keystore),
                std::path::Path::new(&pass_file),
                &declared,
            )
        }
    }
    .map_err(|e| anyhow::anyhow!("operator key: {e}"))?;
    // Hybrid only: the catalogue's ML-DSA-65 key is required beside the classical one.
    let mldsa = fl_catalog::CatalogueMldsaKey::load(
        std::path::Path::new(&need("CITRATE_COORDINATOR_CATALOGUE_MLDSA_SEED_FILE")?),
        &need("CITRATE_COORDINATOR_OPERATOR_MLDSA_PUB_KECCAK")?,
    )
    .map_err(|e| anyhow::anyhow!("catalogue ML-DSA-65 key: {e}"))?;
    let signer = signer.with_catalogue_key(mldsa);
    let metas = fl_catalog::load_round_file(std::path::Path::new(&rounds_file))
        .map_err(|e| anyhow::anyhow!("{rounds_file}: {e}"))?;
    let catalog = fl_catalog::Catalog::build(&metas, &coord.snapshot())
        .map_err(|e| anyhow::anyhow!("{rounds_file}: {e}"))?;
    let published = delta_dir.map(|d| std::path::Path::new(d).join("rounds"));
    tracing::info!(
        rounds = catalog.len(),
        operator = ?signer.address(),
        chain_id,
        adapters = published.is_some(),
        "federated round catalogue enabled"
    );
    Ok(Some(fl_catalog::catalog_router(
        coord.clone(),
        Arc::new(catalog),
        Arc::new(signer),
        published,
        chain_id,
    )))
}

fn policy_from_env() -> anyhow::Result<Policy> {
    let mut policy = Policy::default();
    if let Ok(raw) = std::env::var("CITRATE_COORDINATOR_H01_WORKERS") {
        policy.trusted_h01 = citrate_training_coordinator::state::parse_address_list(&raw)
            .map_err(|e| anyhow::anyhow!("CITRATE_COORDINATOR_H01_WORKERS: {e}"))?;
    }
    if let Ok(raw) = std::env::var("CITRATE_COORDINATOR_OPEN_TIER") {
        policy.open_tier = match raw.trim() {
            "probe" => citrate_training_coordinator::Capability::Probe,
            "federated" => citrate_training_coordinator::Capability::Federated,
            other => anyhow::bail!(
                "CITRATE_COORDINATOR_OPEN_TIER={other:?}: expected \"probe\" or \"federated\""
            ),
        };
    }
    if let Ok(raw) = std::env::var("CITRATE_COORDINATOR_MAX_WORKERS_PER_SOURCE") {
        let n: usize = raw.trim().parse().map_err(|e| {
            anyhow::anyhow!("CITRATE_COORDINATOR_MAX_WORKERS_PER_SOURCE={raw:?}: {e}")
        })?;
        anyhow::ensure!(
            n > 0,
            "CITRATE_COORDINATOR_MAX_WORKERS_PER_SOURCE must be > 0"
        );
        policy.max_workers_per_source = n;
    }
    if let Ok(raw) = std::env::var("CITRATE_COORDINATOR_MAX_LEASES_PER_SOURCE") {
        let n: usize = raw.trim().parse().map_err(|e| {
            anyhow::anyhow!("CITRATE_COORDINATOR_MAX_LEASES_PER_SOURCE={raw:?}: {e}")
        })?;
        anyhow::ensure!(
            n > 0,
            "CITRATE_COORDINATOR_MAX_LEASES_PER_SOURCE must be > 0"
        );
        policy.max_leases_per_source = n;
    }
    Ok(policy)
}
