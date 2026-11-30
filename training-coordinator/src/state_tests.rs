// The coordinator's operational contract.
//
// These are the properties that decide whether a volunteer fleet works or wastes
// everyone's GPU. The expensive failures are all quiet ones: a job leased twice
// produces two results and nobody notices which is authoritative; a lease that
// never expires strands work on a machine that was switched off; a submission
// accepted from a non-leaseholder lets any registered worker overwrite any
// result.

use super::*;
use crate::attestation::RegisteredWorker;
use crate::job::{Capability, JobSpec};

fn addr(b: u8) -> H160 {
    H160::repeat_byte(b)
}

fn worker(b: u8, capability: Capability) -> RegisteredWorker {
    RegisteredWorker {
        id: addr(b),
        capability,
        backend: "candle-cuda".into(),
        dtype: "bf16".into(),
        tokens_per_second: 71_098.0,
    }
}

fn job(id: &str, requires: Capability) -> JobSpec {
    JobSpec::new(id, requires, serde_json::json!({})).with_lease_secs(100)
}

fn with(jobs: &[(&str, Capability)], workers: &[(u8, Capability)]) -> State {
    let mut s = State::default();
    for (id, c) in jobs {
        s.add_job(job(id, *c));
    }
    for (b, c) in workers {
        // A machine these tests treat as H-01 is one the operator vouched for:
        // a self-reported H-01 is only `Federated` (PBA-L3b-001).
        if *c == Capability::H01 {
            s.policy.trusted_h01.insert(addr(*b));
        }
        // One network per machine, so the source-group rules (PBA-L3b-001)
        // only bite in the tests written for them.
        s.register(&worker(*b, *c), &format!("src-{b}"), 0).unwrap();
    }
    s
}

// ── Assignment ─────────────────────────────────────────────────────────

#[test]
fn a_worker_is_given_a_job_it_can_do() {
    let mut s = with(&[("a", Capability::Probe)], &[(1, Capability::Probe)]);
    assert_eq!(s.lease(addr(1), 10).unwrap().id.0, "a");
}

#[test]
fn an_unregistered_worker_gets_nothing() {
    let mut s = with(&[("a", Capability::Probe)], &[]);
    assert_eq!(s.lease(addr(9), 10), Err(LeaseError::UnknownWorker));
}

/// The gate the whole capability system exists for: an underpowered machine must
/// never be handed ablation work, because its numerics would confound the result
/// rather than merely being slow.
#[test]
fn a_machine_is_never_given_work_above_its_capability() {
    let mut s = with(&[("ladder", Capability::H01)], &[(1, Capability::Federated)]);
    assert_eq!(s.lease(addr(1), 10), Err(LeaseError::NothingAvailable));
}

/// Capable machines are the scarce resource. An H-01 box taking a probe job while
/// an H-01 job waits stalls the ladder behind work any laptop could have done.
#[test]
fn a_capable_machine_takes_the_most_demanding_job_available() {
    let mut s = with(
        &[("z-probe", Capability::Probe), ("a-ladder", Capability::H01)],
        &[(1, Capability::H01)],
    );
    assert_eq!(s.lease(addr(1), 10).unwrap().id.0, "a-ladder");
}

#[test]
fn assignment_is_reproducible_across_equal_candidates() {
    for _ in 0..8 {
        let mut s = with(
            &[("b", Capability::Probe), ("a", Capability::Probe), ("c", Capability::Probe)],
            &[(1, Capability::Probe)],
        );
        assert_eq!(s.lease(addr(1), 10).unwrap().id.0, "a");
    }
}

/// The single most important safety property. Two workers on one job produce two
/// results and no rule for which is authoritative.
#[test]
fn a_job_is_never_leased_to_two_workers_at_once() {
    let mut s = with(
        &[("only", Capability::Probe)],
        &[(1, Capability::Probe), (2, Capability::Probe)],
    );
    assert_eq!(s.lease(addr(1), 10).unwrap().id.0, "only");
    assert_eq!(s.lease(addr(2), 11), Err(LeaseError::NothingAvailable));
}

// ── Expiry ─────────────────────────────────────────────────────────────

/// Volunteer machines get rebooted, thermally throttled and closed. Without this
/// the job is stranded on a machine that will never report.
#[test]
fn an_expired_lease_returns_the_job_to_the_pool() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe), (2, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    // lease_secs is 100, so at 101 it is gone.
    assert_eq!(s.expire_leases(101), vec![JobId("j".into())]);
    // After the lapsed-job hold (PBA-L3b-001) anyone may take it again.
    assert_eq!(s.lease(addr(2), 101 + LAPSE_HOLD_SECS).unwrap().id.0, "j");
}

#[test]
fn a_live_lease_is_not_expired_early() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    assert!(s.expire_leases(99).is_empty());
}

/// A job that OOMs on an 8 GB card will OOM on the same card tomorrow. Re-leasing
/// it there burns the fleet's time proving that twice.
#[test]
fn a_worker_is_not_offered_a_job_its_lease_already_expired_on() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    s.expire_leases(101);
    // Asked once its no-show cool-down (PBA-L3b-001) is over, so what refuses it
    // here is `failed_by`, not the cool-down.
    assert_eq!(
        s.lease(addr(1), 101 + NOSHOW_BACKOFF_BASE_SECS),
        Err(LeaseError::NothingAvailable)
    );
}

/// CP-B-001 (RC-8 inversion of `a_job_that_keeps_expiring_is_quarantined_...`):
/// a job that keeps being leased and expired must NOT be driven terminal.
/// Registration is unauthenticated, so terminal quarantine on no-shows is a
/// permanent, unrecoverable DoS lever; an expired lease returns the job to the
/// pool instead. A distinct worker that never failed it is still offered it.
#[test]
fn a_job_that_keeps_expiring_returns_to_the_pool_rather_than_quarantining() {
    let mut s = State::default();
    s.add_job(job("bad", Capability::Probe).with_max_attempts(2));
    for b in 1..=3u8 {
        s.register(&worker(b, Capability::Probe), &format!("src-{b}"), 0)
            .unwrap();
    }
    let mut t = 0u64;
    for b in 1..=2u8 {
        s.lease(addr(b), t).unwrap();
        t += 101;
        s.expire_leases(t);
        t += LAPSE_HOLD_SECS;
    }
    assert_eq!(
        s.jobs[&JobId("bad".into())].status,
        JobStatus::Pending,
        "no-shows must requeue, not permanently quarantine"
    );
    // A fresh, capable worker that never failed it IS still offered it.
    assert_eq!(s.lease(addr(3), t + 1).unwrap().id.0, "bad");
}

/// CP-B-001: registration is unauthenticated, so an attacker can lease a job
/// with a fresh throwaway key and let the lease expire, over and over. No number
/// of such no-shows may drive a job into a terminal `Quarantined` state — that
/// would be a permanent, unrecoverable denial of service on the catalogue by
/// anyone who can reach the coordinator. An expired lease returns the job to the
/// pool.
#[test]
fn distinct_fresh_keys_cannot_quarantine_a_job_by_leasing_and_expiring() {
    let mut s = State::default();
    s.add_job(job("target", Capability::Probe).with_max_attempts(3));

    let mut t = 0u64;
    for i in 0..20u64 {
        // A fresh, never-seen key each round — `failed_by` never bites. job()
        // sets lease_secs to 100, so +200 then expire is always past expiry.
        let fresh = H160::from_low_u64_be(0xF000 + i);
        // A distinct source each round, so the per-source cap (PBA-L3b-001)
        // does not end the loop early: this test is about quarantine.
        s.register(&worker_probe(fresh), &format!("10.0.{i}.1"), t)
            .unwrap();
        s.lease(fresh, t).unwrap();
        t += 200;
        s.expire_leases(t);
        t += LAPSE_HOLD_SECS;
    }

    // The job must never become terminal, and must still be leasable.
    assert!(
        !matches!(
            s.jobs[&JobId("target".into())].status,
            JobStatus::Quarantined { .. }
        ),
        "unauthenticated no-shows must not permanently quarantine a job"
    );
    let honest = H160::from_low_u64_be(1);
    s.register(&worker_probe(honest), "honest", t + 1).unwrap();
    assert_eq!(s.lease(honest, t + 1).unwrap().id.0, "target");
}

fn worker_probe(id: H160) -> RegisteredWorker {
    RegisteredWorker {
        id,
        capability: Capability::Probe,
        backend: "candle-cpu".into(),
        dtype: "f32".into(),
        tokens_per_second: 1.0,
    }
}

// ── Submission ─────────────────────────────────────────────────────────

#[test]
fn the_leaseholder_can_submit() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    assert_eq!(s.submit(addr(1), &JobId("j".into()), "result".into(), 10), Ok(()));
    assert!(matches!(s.jobs[&JobId("j".into())].status, JobStatus::Done { .. }));
}

/// A valid signature is not authorisation. Worker 2 may be perfectly honest and
/// perfectly authenticated and still have no business submitting job j.
#[test]
fn a_non_leaseholder_cannot_submit_even_when_registered() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe), (2, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    assert_eq!(
        s.submit(addr(2), &JobId("j".into()), "forged".into(), 10),
        Err(SubmitError::NotLeaseholder)
    );
}

#[test]
fn a_submission_after_the_lease_expired_is_refused() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    assert_eq!(
        s.submit(addr(1), &JobId("j".into()), "late".into(), 101),
        Err(SubmitError::LeaseExpired { expired_at: 100, now: 101 })
    );
}

#[test]
fn a_pending_job_cannot_be_submitted_against() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    assert_eq!(
        s.submit(addr(1), &JobId("j".into()), "x".into(), 1),
        Err(SubmitError::NotLeased)
    );
}

#[test]
fn submitting_an_unknown_job_is_an_error_not_a_new_job() {
    let mut s = with(&[], &[(1, Capability::Probe)]);
    assert_eq!(
        s.submit(addr(1), &JobId("ghost".into()), "x".into(), 1),
        Err(SubmitError::UnknownJob)
    );
    assert!(s.jobs.is_empty());
}

/// Re-submitting must not resurrect a finished job or overwrite its result.
#[test]
fn a_completed_job_cannot_be_submitted_against_again() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    s.submit(addr(1), &JobId("j".into()), "first".into(), 10).unwrap();
    assert_eq!(
        s.submit(addr(1), &JobId("j".into()), "second".into(), 11),
        Err(SubmitError::NotLeased)
    );
    assert_eq!(s.jobs[&JobId("j".into())].result.as_deref(), Some("first"));
}

/// Expiry must not touch finished work: a `Done` job whose old lease window has
/// passed is not a candidate for re-leasing.
#[test]
fn expiry_never_reopens_a_completed_job() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    s.submit(addr(1), &JobId("j".into()), "done".into(), 10).unwrap();
    assert!(s.expire_leases(10_000).is_empty());
    assert!(matches!(s.jobs[&JobId("j".into())].status, JobStatus::Done { .. }));
}

// ── Registration ───────────────────────────────────────────────────────

/// A member who upgrades a GPU re-probes; the new measurement must replace the
/// old rather than being ignored or duplicating the worker.
#[test]
fn re_registering_updates_the_capability_and_keeps_the_join_date() {
    let mut s = State::default();
    s.register(&worker(1, Capability::Probe), "src", 100).unwrap();
    s.register(&worker(1, Capability::H01), "src", 500).unwrap();
    assert_eq!(s.workers.len(), 1);
    let w = &s.workers[&addr(1)];
    assert_eq!(w.capability, Capability::H01);
    assert_eq!(w.registered_at, 100);
    assert_eq!(w.last_seen, 500);
}

/// CP-B-003: `/v1/register` is unauthenticated and free, and each distinct key
/// became a permanent `WorkerRecord` that was never evicted — a script could grow
/// `state.json` without bound and turn every request into an O(state) fsync. The
/// worker map must be capped: N distinct registrations leave at most
/// `MAX_WORKERS` records, not N.
#[test]
fn the_worker_map_is_bounded_regardless_of_how_many_keys_register() {
    let mut s = State::default();
    let n = MAX_WORKERS + 500;
    for i in 0..n as u64 {
        s.register(
            &RegisteredWorker {
                id: H160::from_low_u64_be(i + 1),
                capability: Capability::Probe,
                backend: "candle-cpu".into(),
                dtype: "f32".into(),
                tokens_per_second: 1.0,
            },
            // One key per source: this test is about the global cap.
            &format!("src-{i}"),
            i, // last_seen advances, so LRU eviction is well-defined
        )
        .unwrap();
    }
    assert!(
        s.workers.len() <= MAX_WORKERS,
        "worker map grew to {} for {n} registrations; must be capped at {MAX_WORKERS}",
        s.workers.len(),
    );
}

#[test]
fn counts_report_the_whole_fleet() {
    let mut s = with(
        &[("a", Capability::Probe), ("b", Capability::Probe)],
        &[(1, Capability::Probe)],
    );
    s.lease(addr(1), 0).unwrap();
    let c = s.counts();
    assert_eq!((c.pending, c.leased, c.done, c.workers), (1, 1, 0, 1));
}

// ── Why a forged registration buys nothing ─────────────────────────────

/// The companion to `attestation::a_key_cannot_be_made_to_vouch_for_a_better_machine`.
///
/// Editing a captured probe registers a worker id derived from the tampered bytes
/// — an identity whose private key nobody holds. This pins why that is harmless:
/// leasing requires signing as that identity, so the junk registration can never
/// be used. Registration is unprivileged on purpose (there is no roster), and the
/// safety comes from every subsequent step requiring key possession, not from
/// registration being hard.
#[test]
fn a_registration_you_cannot_sign_for_can_never_take_work() {
    let mut s = State::default();
    s.add_job(job("ladder", Capability::H01));

    // The forged identity: registered, H01, and completely unusable because the
    // lease call below is reached only by whoever can sign as `forged`.
    let forged = addr(0xEE);
    s.register(
        &RegisteredWorker {
            id: forged,
            capability: Capability::H01,
            backend: "candle-cuda".into(),
            dtype: "bf16".into(),
            tokens_per_second: 71_098.0,
        },
        "src",
        0,
    )
    .unwrap();

    // An attacker holding a DIFFERENT key gets nothing from the forged entry:
    // they can only ever present their own recovered address.
    let attacker = addr(0xAA);
    assert_eq!(s.lease(attacker, 1), Err(LeaseError::UnknownWorker));

    // And the job is still there, untouched, for a machine that can prove itself.
    assert_eq!(s.jobs[&JobId("ladder".into())].status, JobStatus::Pending);
}

// ── PBA-L3b-001: lease squatting with throwaway keys ───────────────────
//
// Keys are free and registration is unauthenticated, so the attack is: mint a
// fresh key, claim a top-tier probe, lease the best job, never submit, and when
// the lease lapses do it again with the next key. `failed_by` never bites
// because every key is new. These tests pin each layer of the defence and,
// together, the tripwire: an honest worker gets work within a bounded number of
// cycles while a fresh-key squatter is active.

fn h01_claim(id: H160) -> RegisteredWorker {
    RegisteredWorker {
        id,
        capability: Capability::H01,
        backend: "candle-cuda".into(),
        dtype: "f32".into(),
        tokens_per_second: 1000.0,
    }
}

/// Tripwire (ported from the audit PoC `pba_l3b_lease_squat.rs`, inverted). The
/// PoC ran 50 cycles of a fresh H-01-claiming key taking the 48-hour rung the
/// moment it came free; the vouched honest worker got it 0 times. It must now get
/// it within the first cycle, because a self-reported H-01 no longer earns the
/// ladder.
#[test]
fn pba_l3b_001_honest_worker_gets_the_ladder_while_a_fresh_key_squatter_rotates() {
    let mut s = State::default();
    s.add_job(
        JobSpec::new("rung-64M", Capability::H01, serde_json::json!({})).with_lease_secs(172_800),
    );
    let honest = H160::from_low_u64_be(1);
    s.policy.trusted_h01.insert(honest);
    let mut now = 1_000u64;
    let mut first_honest_cycle = None;
    for round in 0..50u64 {
        let attacker = H160::from_low_u64_be(10_000 + round);
        let _ = s.register(&h01_claim(attacker), "203.0.113.7", now);
        // The attacker polls first, the instant anything could be free.
        let _ = s.lease(attacker, now);
        s.register(&h01_claim(honest), "198.51.100.1", now).unwrap();
        if s.lease(honest, now).is_ok() && first_honest_cycle.is_none() {
            first_honest_cycle = Some(round);
        }
        now += 172_800 + 1;
    }
    assert_eq!(
        first_honest_cycle,
        Some(0),
        "a vouched worker must win the ladder on the first cycle against a fresh-key squatter"
    );
}

/// Time-stepped (300 s) simulation of a squatter that always acts first: it
/// heartbeats its lease while it can, and the moment the lease is gone it
/// registers a fresh key from `source_of(n)` and polls before anyone else. An
/// honest worker polls every step (300 s is the client's maximum idle
/// interval). Returns how long, in seconds, the honest worker waited for its
/// first lease, or `None` if it never got one within `steps`.
fn heartbeating_squatter_sim(
    s: &mut State,
    honest: H160,
    source_of: impl Fn(u64) -> String,
    steps: u64,
) -> Option<u64> {
    let job = JobId("co-train".into());
    let start = 1_000u64;
    let mut now = start;
    let mut current: Option<H160> = None;
    let mut next_key = 0u64;
    s.register(&h01_claim(honest), "198.51.100.1", now).unwrap();
    for _ in 0..steps {
        let holding = matches!(current, Some(a) if s.renew(a, &job, now).is_ok());
        if !holding {
            next_key += 1;
            let a = H160::from_low_u64_be(10_000 + next_key);
            current = None;
            if s.register(&h01_claim(a), &source_of(next_key), now).is_ok()
                && s.lease(a, now).is_ok()
            {
                current = Some(a);
            }
        }
        if s.lease(honest, now).is_ok() {
            return Some(now - start);
        }
        now += 300;
    }
    None
}

/// One lease deadline plus the lapsed-job hold plus one poll interval.
const SQUAT_BOUND_SECS: u64 = 172_800 + LAPSE_HOLD_SECS + 300;

/// Tripwire (verifier PoC `bypass_single_host_heartbeating_squatter_federated`,
/// inverted). One host, a fresh key every cycle, heartbeating each lease to the
/// 48 h deadline. Before: 60 cycles (120 days), honest 0 leases. Now the lapse
/// excludes that host's source group from the job and puts the group on a
/// cool-down no fresh key escapes, so the honest worker gets it at the first
/// lapse: within one deadline plus the hold.
#[test]
fn pba_l3b_001_heartbeating_single_host_squatter_holds_a_job_at_most_one_deadline() {
    let mut s = State::default();
    // An operator who has opened federated work to unvouched workers.
    s.policy.open_tier = Capability::Federated;
    s.add_job(
        JobSpec::new("co-train", Capability::Federated, serde_json::json!({}))
            .with_lease_secs(172_800),
    );
    let honest = H160::from_low_u64_be(1);
    // 120 days of 300 s steps.
    let got = heartbeating_squatter_sim(&mut s, honest, |_| "203.0.113.7".into(), 34_560);
    assert!(
        matches!(got, Some(w) if w <= SQUAT_BOUND_SECS),
        "honest worker must get the job at the first lapse, waited {got:?}"
    );
}

/// The same squatter spread over distinct IPv6 /64s inside one /48 is one
/// source group, so it is bounded the same way.
#[test]
fn pba_l3b_001_rotating_ipv6_64s_inside_one_48_is_one_group() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(
        JobSpec::new("co-train", Capability::Federated, serde_json::json!({}))
            .with_lease_secs(172_800),
    );
    let honest = H160::from_low_u64_be(1);
    let got = heartbeating_squatter_sim(
        &mut s,
        honest,
        |r| format!("2001:db8:1:{:x}::/64", r & 0xffff),
        34_560,
    );
    assert!(matches!(got, Some(w) if w <= SQUAT_BOUND_SECS), "waited {got:?}");
}

/// A different network each cycle (alternating IPv6 /48s and IPv4 addresses),
/// for the simulations of the lease tier policy.
fn multi_network(r: u64) -> String {
    if r.is_multiple_of(2) {
        format!("2001:db8:{:x}:0::/64", 0x100 + r)
    } else {
        format!("10.{}.{}.{}", r / 65_536, (r / 256) % 256, r % 256)
    }
}

/// Default policy: federated work is vetted-only, so an unvetted key never
/// holds it and the vetted worker gets it on its first poll.
#[test]
fn tier_open_pool_cannot_take_vetted_only_work() {
    let mut s = State::default();
    s.add_job(
        JobSpec::new("co-train", Capability::Federated, serde_json::json!({}))
            .with_lease_secs(172_800),
    );
    let honest = H160::from_low_u64_be(1);
    s.policy.trusted_h01.insert(honest);
    let got = heartbeating_squatter_sim(&mut s, honest, multi_network, 34_560);
    assert_eq!(got, Some(0), "the vouched worker gets the job at once");
    assert_eq!(s.policy.effective_capability(&addr(9), Capability::H01), Capability::Probe);
}

/// Federated work opened to unvouched workers: a lapsed job is held for
/// vouched workers only, so a vouched worker that has never delivered
/// anything still gets it at the first lapse.
#[test]
fn tier_vetted_worker_gets_a_lapsed_job_first() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(
        JobSpec::new("co-train", Capability::Federated, serde_json::json!({}))
            .with_lease_secs(172_800),
    );
    let honest = H160::from_low_u64_be(1);
    s.policy.trusted_h01.insert(honest);
    // The simulated squatter polls before the vouched worker every step, so it
    // takes the job first; the question is who gets it after the lapse.
    let got = heartbeating_squatter_sim(&mut s, honest, multi_network, 34_560);
    assert!(matches!(got, Some(w) if w <= SQUAT_BOUND_SECS), "waited {got:?}");
}

/// An accepted (unverified) submission earns no scheduling priority: a key
/// that delivers an unchecked result on a probe job is still held back from a lapsed job.
#[test]
fn tier_delivery_by_an_unvetted_key_earns_no_priority() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(JobSpec::new("warm-up", Capability::Probe, serde_json::json!({})));
    s.add_job(job("co-train", Capability::Federated));
    let squatter = addr(0xA1);
    s.register(&worker_probe(squatter), "203.0.113.50", 0).unwrap();
    let warm = s.lease(squatter, 0).unwrap();
    s.submit(squatter, &warm.id, "unchecked".into(), 1).unwrap();
    assert_eq!(s.workers[&squatter].delivered, 1);
    // Another key lets co-train lapse.
    let other = addr(0xA2);
    s.register(&h01_claim(other), "198.51.100.77", 2).unwrap();
    assert_eq!(s.lease(other, 2).unwrap().id.0, "co-train");
    let lapse = 2 + 100;
    s.expire_leases(lapse);
    let held = s.jobs[&JobId("co-train".into())].held_until;
    // Upgrade the squatter's claim and try inside the hold: refused.
    s.register(&h01_claim(squatter), "203.0.113.50", lapse).unwrap();
    assert_eq!(s.lease(squatter, lapse), Err(LeaseError::NothingAvailable));
    // A vouched worker inside the hold: granted.
    let vouched = addr(0xA3);
    s.policy.trusted_h01.insert(vouched);
    s.register(&h01_claim(vouched), "192.0.2.1", lapse).unwrap();
    assert!(lapse < held);
    assert_eq!(s.lease(vouched, lapse).unwrap().id.0, "co-train");
}

/// Rotation matrix: {one IPv4, a new /48 per cycle, a new IPv4 per
/// cycle} x {honest has delivered, has not}. With the honest worker vouched,
/// it wins within one deadline + hold in every cell; the squatter holds the
/// job at most once.
#[test]
fn tier_rotation_matrix() {
    let sources: [fn(u64) -> String; 3] = [
        |_| "203.0.113.7".to_string(),
        |r| format!("2001:db8:{:x}:0::/64", r + 1),
        |r| format!("10.{}.{}.{}", r / 65_536, (r / 256) % 256, r % 256),
    ];
    for (i, src) in sources.iter().enumerate() {
        for delivered in [false, true] {
            let mut s = State::default();
            s.policy.open_tier = Capability::Federated;
            let honest = H160::from_low_u64_be(1);
            s.policy.trusted_h01.insert(honest);
            if delivered {
                s.add_job(JobSpec::new("warm", Capability::Probe, serde_json::json!({})));
                s.register(&h01_claim(honest), "198.51.100.1", 0).unwrap();
                let j = s.lease(honest, 0).unwrap();
                s.submit(honest, &j.id, "{}".into(), 1).unwrap();
            }
            s.add_job(
                JobSpec::new("co-train", Capability::Federated, serde_json::json!({}))
                    .with_lease_secs(172_800),
            );
            let got = heartbeating_squatter_sim(&mut s, honest, src, 34_560);
            assert!(
                matches!(got, Some(w) if w <= SQUAT_BOUND_SECS),
                "source mode {i}, delivered {delivered}: waited {got:?}"
            );
        }
    }
}

#[test]
fn pba_l3b_001_source_groups_fold_ipv6_to_the_48() {
    assert_eq!(source_group("2001:db8:1:2::/64"), "2001:db8:1::/48");
    assert_eq!(source_group("203.0.113.7"), "203.0.113.7");
    assert_eq!(source_group("unknown"), "unknown");
    assert_eq!(source_group("bad::/64"), "bad::/64");
}

/// A lapsed job is held for established workers; a fresh key waits out the hold.
#[test]
fn pba_l3b_001_a_lapsed_job_is_held_for_established_workers() {
    let mut s = State::default();
    s.add_job(job("j", Capability::Probe));
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    s.register(&worker_probe(addr(2)), "b", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    s.expire_leases(100);
    let held = s.jobs[&JobId("j".into())].held_until;
    assert_eq!(held, 100 + LAPSE_HOLD_SECS);
    assert_eq!(s.lease(addr(2), held - 1), Err(LeaseError::NothingAvailable));
    assert_eq!(s.lease(addr(2), held).unwrap().id.0, "j");
    // A vouched worker is established and is not held back.
    let mut v = State::default();
    v.add_job(job("j", Capability::Probe));
    v.register(&worker_probe(addr(1)), "a", 0).unwrap();
    v.policy.trusted_h01.insert(addr(3));
    v.register(&worker_probe(addr(3)), "c", 0).unwrap();
    v.lease(addr(1), 0).unwrap();
    assert_eq!(v.lease(addr(3), 101).unwrap().id.0, "j");
}

/// One source group holds at most `max_leases_per_source` live leases however
/// many keys it has; vouched workers do not count against it.
#[test]
fn pba_l3b_001_one_source_group_cannot_take_the_whole_queue() {
    let mut s = State::default();
    s.policy.max_leases_per_source = 2;
    for i in 0..5 {
        s.add_job(job(&format!("j{i}"), Capability::Probe));
    }
    for i in 1..=3u8 {
        s.register(&worker_probe(addr(i)), "2001:db8:9:1::/64", 0).unwrap();
    }
    s.lease(addr(1), 0).unwrap();
    s.lease(addr(2), 0).unwrap();
    assert_eq!(s.lease(addr(3), 0), Err(LeaseError::AtLeaseCap));
    // Another /64 in the same /48 is the same group.
    s.register(&worker_probe(addr(4)), "2001:db8:9:2::/64", 0).unwrap();
    assert_eq!(s.lease(addr(4), 0), Err(LeaseError::AtLeaseCap));
    s.policy.trusted_h01.insert(addr(5));
    s.register(&worker_probe(addr(5)), "2001:db8:9:3::/64", 0).unwrap();
    assert!(s.lease(addr(5), 0).is_ok());
    // A different network is unaffected.
    s.register(&worker_probe(addr(6)), "203.0.113.9", 0).unwrap();
    assert!(s.lease(addr(6), 0).is_ok());
}

/// A lapse puts the whole source group on a doubling cool-down. Only a
/// vouched worker's delivery resets the group's count (results are not
/// verified); an unvouched delivery leaves it.
#[test]
fn pba_l3b_001_a_lapse_cools_down_the_source_group() {
    let mut s = State::default();
    s.add_job(job("a", Capability::Probe));
    s.add_job(job("b", Capability::Probe));
    s.register(&worker_probe(addr(1)), "203.0.113.7", 0).unwrap();
    s.register(&worker_probe(addr(2)), "203.0.113.7", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    let until = 101 + NOSHOW_BACKOFF_BASE_SECS;
    s.expire_leases(101);
    assert_eq!(s.sources["203.0.113.7"].noshows, 1);
    assert_eq!(s.lease(addr(2), 102), Err(LeaseError::CoolingDown { until }));
    let t = until + LAPSE_HOLD_SECS;
    let b = s.lease(addr(2), t).unwrap();
    assert_eq!(b.id.0, "b", "the group is excluded from the job it lapsed on");
    s.submit(addr(2), &b.id, "ok".into(), t + 1).unwrap();
    assert_eq!(s.sources["203.0.113.7"].noshows, 1, "unvouched: unchanged");
    // A vouched worker on the same network clears it.
    s.add_job(job("c", Capability::Probe));
    s.policy.trusted_h01.insert(addr(3));
    s.register(&worker_probe(addr(3)), "203.0.113.7", t + 2).unwrap();
    let c = s.lease(addr(3), t + 2).unwrap();
    s.submit(addr(3), &c.id, "ok".into(), t + 3).unwrap();
    assert_eq!(s.sources["203.0.113.7"].noshows, 0);
}

/// Verifier PoC `noshow_history_reset_via_stale_reclaim`, inverted: a key
/// whose stale slot was reclaimed gets its no-show history back when it
/// registers again.
#[test]
fn pba_l3b_001_no_show_history_survives_slot_reclaim() {
    let mut s = State::default();
    s.policy.max_workers_per_source = 1;
    s.add_job(job("a", Capability::Probe));
    let k = addr(5);
    s.register(&worker_probe(k), "9.9.9.9", 0).unwrap();
    s.workers.get_mut(&k).unwrap().noshows = 6;
    s.workers.get_mut(&k).unwrap().cooldown_until = 500_000;
    let now = SOURCE_SLOT_STALE_SECS + 1;
    s.register(&worker_probe(addr(6)), "9.9.9.9", now).unwrap();
    assert!(!s.workers.contains_key(&k), "stale slot reclaimed");
    s.register(&worker_probe(k), "9.9.9.10", now).unwrap();
    assert_eq!(s.workers[&k].noshows, 6);
    assert_eq!(s.workers[&k].cooldown_until, 500_000);
    // A clean key leaves no penalty entry behind.
    let mut c = State::default();
    c.policy.max_workers_per_source = 1;
    c.register(&worker_probe(addr(7)), "x", 0).unwrap();
    c.register(&worker_probe(addr(8)), "x", SOURCE_SLOT_STALE_SECS).unwrap();
    assert!(c.penalties.is_empty());
}

/// `admits_new` agrees with `register` and does not mutate.
#[test]
fn pba_l3b_001_admits_new_matches_register() {
    let mut s = State::default();
    s.policy.max_workers_per_source = 1;
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    assert_eq!(s.admits_new(&addr(2), "a", 1), Err(RegisterError::SourceFull));
    assert_eq!(s.admits_new(&addr(2), "b", 1), Ok(()));
    assert_eq!(s.admits_new(&addr(2), "a", SOURCE_SLOT_STALE_SECS), Ok(()));
    assert!(s.workers.contains_key(&addr(1)), "admits_new must not reclaim");
    s.policy.trusted_h01.insert(addr(3));
    assert_eq!(s.admits_new(&addr(3), "a", 1), Ok(()));
}

/// One key used to be able to lease every job in the queue by polling in a loop.
#[test]
fn pba_l3b_001_one_key_cannot_hold_more_than_one_lease() {
    let mut s = with(
        &[("a", Capability::Probe), ("b", Capability::Probe)],
        &[(1, Capability::Probe), (2, Capability::Probe)],
    );
    assert_eq!(s.lease(addr(1), 10).unwrap().id.0, "a");
    assert_eq!(s.lease(addr(1), 11), Err(LeaseError::AtLeaseCap));
    // The second job is still there for someone else.
    assert_eq!(s.lease(addr(2), 12).unwrap().id.0, "b");
}

/// An authenticated poll is proof of life even when there is no work. Before,
/// only a successful lease refreshed `last_seen`, so an idle honest worker was
/// the least-recently-seen entry and the first evicted by a registration flood.
#[test]
fn pba_l3b_001_an_empty_poll_refreshes_last_seen() {
    let mut s = with(&[], &[(1, Capability::Probe)]);
    assert_eq!(s.lease(addr(1), 500), Err(LeaseError::NothingAvailable));
    assert_eq!(s.workers[&addr(1)].last_seen, 500);
}

/// ...which is what keeps a polling worker alive through a flood of fresh keys.
#[test]
fn pba_l3b_001_a_polling_worker_survives_a_registration_flood() {
    let mut s = with(&[], &[(1, Capability::Probe)]);
    for i in 0..(MAX_WORKERS as u64 + 50) {
        // The honest worker polls between every few registrations.
        if i % 64 == 0 {
            let _ = s.lease(addr(1), 10 + i);
        }
        let _ = s.register(
            &worker_probe(H160::from_low_u64_be(0x10_0000 + i)),
            &format!("flood-{i}"),
            10 + i,
        );
    }
    assert!(
        s.workers.contains_key(&addr(1)),
        "a worker that keeps polling must not be evicted"
    );
}

/// A key that leases and walks away cannot immediately lease the next job.
#[test]
fn pba_l3b_001_a_lapsed_lease_starts_a_doubling_cool_down() {
    let mut s = with(
        &[("a", Capability::Probe), ("b", Capability::Probe), ("c", Capability::Probe)],
        &[(1, Capability::Probe)],
    );
    s.lease(addr(1), 0).unwrap(); // "a", lapses at 100
    let first = 101 + NOSHOW_BACKOFF_BASE_SECS;
    assert_eq!(
        s.lease(addr(1), 101),
        Err(LeaseError::CoolingDown { until: first })
    );
    assert_eq!(s.lease(addr(1), first - 1), Err(LeaseError::CoolingDown { until: first }));
    // Cool-down over: it may lease again (not "a", which it already failed).
    assert_eq!(s.lease(addr(1), first).unwrap().id.0, "b");
    // A second consecutive no-show doubles the wait.
    let lapse = first + 100;
    assert_eq!(
        s.lease(addr(1), lapse),
        Err(LeaseError::CoolingDown {
            until: lapse + 2 * NOSHOW_BACKOFF_BASE_SECS
        })
    );
}

/// A vouched worker's delivered result clears its no-show count, so a
/// machine that once lost power is not penalised forever.
#[test]
fn pba_l3b_001_a_submission_clears_the_no_show_count() {
    let mut s = with(
        &[("a", Capability::Probe), ("b", Capability::Probe), ("c", Capability::Probe)],
        &[(1, Capability::Probe)],
    );
    s.policy.trusted_h01.insert(addr(1));
    s.lease(addr(1), 0).unwrap();
    let t = 101 + NOSHOW_BACKOFF_BASE_SECS;
    assert!(s.lease(addr(1), 101).is_err());
    let b = s.lease(addr(1), t).unwrap();
    s.submit(addr(1), &b.id, "ok".into(), t + 1).unwrap();
    assert_eq!(s.workers[&addr(1)].noshows, 0);
}

#[test]
fn pba_l3b_001_noshow_backoff_doubles_and_is_capped() {
    assert_eq!(noshow_backoff(1), NOSHOW_BACKOFF_BASE_SECS);
    assert_eq!(noshow_backoff(2), 2 * NOSHOW_BACKOFF_BASE_SECS);
    assert_eq!(noshow_backoff(3), 4 * NOSHOW_BACKOFF_BASE_SECS);
    assert_eq!(noshow_backoff(40), NOSHOW_BACKOFF_MAX_SECS);
    assert_eq!(noshow_backoff(u32::MAX), NOSHOW_BACKOFF_MAX_SECS);
}

/// A lease lives one renewal window unless heartbeated, not the job's whole
/// `lease_secs` (which is 50 hours for the big rungs).
#[test]
fn pba_l3b_001_an_unrenewed_lease_lapses_after_one_window() {
    let mut s = State::default();
    s.add_job(JobSpec::new("long", Capability::Probe, serde_json::json!({})).with_lease_secs(172_800));
    s.register(&worker_probe(addr(1)), "src", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    let window = s.policy.lease_window_secs;
    assert!(s.expire_leases(window - 1).is_empty());
    assert_eq!(s.expire_leases(window), vec![JobId("long".into())]);
}

/// Heartbeats extend a lease one window at a time, up to the job's deadline and
/// never past it; after the lease lapses a heartbeat cannot resurrect it.
#[test]
fn pba_l3b_001_heartbeats_extend_up_to_the_deadline_and_no_further() {
    let mut s = State::default();
    s.policy.lease_window_secs = 900;
    s.add_job(JobSpec::new("j", Capability::Probe, serde_json::json!({})).with_lease_secs(2_000));
    s.register(&worker_probe(addr(1)), "src", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    let j = JobId("j".into());
    assert_eq!(s.renew(addr(1), &j, 800), Ok(1_700));
    assert_eq!(s.renew(addr(1), &j, 1_600), Ok(2_000));
    assert_eq!(s.renew(addr(1), &j, 1_990), Ok(2_000));
    assert_eq!(
        s.renew(addr(1), &j, 2_000),
        Err(SubmitError::LeaseExpired { expired_at: 2_000, now: 2_000 })
    );
    // A renewal that lands before the lease's current expiry never shortens it.
    let mut s2 = State::default();
    s2.policy.lease_window_secs = 10;
    s2.add_job(JobSpec::new("j", Capability::Probe, serde_json::json!({})).with_lease_secs(100));
    s2.register(&worker_probe(addr(1)), "src", 0).unwrap();
    s2.lease(addr(1), 0).unwrap();
    assert_eq!(s2.renew(addr(1), &j, 5), Ok(15));
    assert_eq!(s2.renew(addr(1), &j, 1), Ok(15));
}

#[test]
fn pba_l3b_001_only_the_leaseholder_can_renew() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe), (2, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    let j = JobId("j".into());
    assert_eq!(s.renew(addr(2), &j, 10), Err(SubmitError::NotLeaseholder));
    assert_eq!(s.renew(addr(1), &JobId("ghost".into()), 10), Err(SubmitError::UnknownJob));
    let mut p = with(&[("p", Capability::Probe)], &[(1, Capability::Probe)]);
    assert_eq!(p.renew(addr(1), &JobId("p".into()), 10), Err(SubmitError::NotLeased));
}

/// A lease record written before `deadline` existed (deadline == 0) can be
/// renewed only up to its recorded expiry, never indefinitely.
#[test]
fn pba_l3b_001_a_legacy_lease_record_is_not_extended() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    let j = JobId("j".into());
    s.jobs.get_mut(&j).unwrap().status = JobStatus::Leased {
        worker: addr(1),
        expires_at: 50,
        deadline: 0,
    };
    assert_eq!(s.renew(addr(1), &j, 10), Ok(50));
}

/// The probe is written by the machine itself, so a self-reported H-01 is a
/// claim. Only a vouched address gets the ladder.
#[test]
fn pba_l3b_001_a_self_reported_h01_is_not_trusted_for_the_ladder() {
    let mut s = State::default();
    s.add_job(job("ladder", Capability::H01));
    s.add_job(job("co-train", Capability::Federated));
    let stranger = addr(0xAA);
    // Default: unvouched workers get probe work only.
    assert_eq!(s.register(&h01_claim(stranger), "a", 0), Ok(Capability::Probe));
    assert_eq!(s.lease(stranger, 1), Err(LeaseError::NothingAvailable));
    // An operator may open federated work; never the ladder.
    s.policy.open_tier = Capability::Federated;
    assert_eq!(s.register(&h01_claim(stranger), "a", 2), Ok(Capability::Federated));
    assert_eq!(s.lease(stranger, 3).unwrap().id.0, "co-train");
    s.policy.open_tier = Capability::H01;
    assert_eq!(
        s.policy.effective_capability(&stranger, Capability::H01),
        Capability::Federated,
        "H-01 is never open"
    );

    let vouched = addr(0xBB);
    s.policy.trusted_h01.insert(vouched);
    assert_eq!(s.register(&h01_claim(vouched), "b", 0), Ok(Capability::H01));
    assert_eq!(s.lease(vouched, 1).unwrap().id.0, "ladder");
    // Vouching does not upgrade a lesser claim.
    assert_eq!(
        s.policy.effective_capability(&vouched, Capability::Probe),
        Capability::Probe
    );
}

/// Removing an address from the vouched list takes effect at the next lease,
/// even though its stored registration still says H-01.
#[test]
fn pba_l3b_001_the_trust_decision_is_made_at_lease_time() {
    let mut s = with(&[("ladder", Capability::H01)], &[(1, Capability::H01)]);
    s.policy.trusted_h01.clear();
    assert_eq!(s.lease(addr(1), 1), Err(LeaseError::NothingAvailable));
}

#[test]
fn pba_l3b_001_one_source_cannot_register_unbounded_identities() {
    let mut s = State::default();
    let cap = s.policy.max_workers_per_source as u64;
    for i in 0..cap {
        s.register(&worker_probe(H160::from_low_u64_be(100 + i)), "a", 0)
            .unwrap();
    }
    let extra = worker_probe(H160::from_low_u64_be(999));
    assert_eq!(s.register(&extra, "a", 1), Err(RegisterError::SourceFull));
    // A refresh from a full source is always fine.
    assert_eq!(
        s.register(&worker_probe(H160::from_low_u64_be(100)), "a", 2),
        Ok(Capability::Probe)
    );
    // Another source is unaffected.
    assert!(s.register(&extra, "b", 3).is_ok());
    // A vouched machine is never capped by its source.
    let lab = H160::from_low_u64_be(4242);
    s.policy.trusted_h01.insert(lab);
    assert!(s.register(&worker_probe(lab), "a", 4).is_ok());
}

/// A slot whose worker has gone quiet for a day, and holds no lease, is
/// reclaimed, so a member who re-keys is not locked out forever.
#[test]
fn pba_l3b_001_a_stale_source_slot_is_reclaimed() {
    let mut s = State::default();
    s.policy.max_workers_per_source = 2;
    s.add_job(job("j", Capability::Probe).with_lease_secs(10 * SOURCE_SLOT_STALE_SECS));
    s.policy.lease_window_secs = 10 * SOURCE_SLOT_STALE_SECS;
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    s.register(&worker_probe(addr(2)), "a", 10).unwrap();
    // addr(1) is mid-job: its slot is not reclaimable even when stale.
    s.lease(addr(1), 10).unwrap();
    let later = 10 + SOURCE_SLOT_STALE_SECS;
    assert_eq!(
        s.register(&worker_probe(addr(3)), "a", later - 1),
        Err(RegisterError::SourceFull)
    );
    s.register(&worker_probe(addr(3)), "a", later).unwrap();
    assert!(s.workers.contains_key(&addr(1)), "a leaseholder keeps its slot");
    assert!(!s.workers.contains_key(&addr(2)), "the stale idle slot is reclaimed");
}

/// The global cap never evicts a vouched machine or one that is mid-job; when
/// only such workers remain, a new registration is refused instead.
#[test]
fn pba_l3b_001_the_global_cap_never_evicts_a_vouched_or_busy_worker() {
    let mut s = State::default();
    for i in 0..MAX_WORKERS as u64 {
        let id = H160::from_low_u64_be(i + 1);
        s.policy.trusted_h01.insert(id);
        s.register(&worker_probe(id), &format!("s{i}"), i).unwrap();
    }
    assert_eq!(
        s.register(&worker_probe(addr(0xEE)), "x", 99_999),
        Err(RegisterError::RegistryFull)
    );
    // Make the oldest one untrusted: it becomes the eviction victim.
    s.policy.trusted_h01.remove(&H160::from_low_u64_be(1));
    s.register(&worker_probe(addr(0xEE)), "x", 99_999).unwrap();
    assert!(!s.workers.contains_key(&H160::from_low_u64_be(1)));

    // A busy (leaseholding) untrusted worker is skipped in favour of an idle one.
    let mut b = State::default();
    b.add_job(job("j", Capability::Probe));
    for i in 0..MAX_WORKERS as u64 {
        b.register(&worker_probe(H160::from_low_u64_be(i + 1)), &format!("s{i}"), i)
            .unwrap();
    }
    let oldest = H160::from_low_u64_be(1);
    b.lease(oldest, 0).unwrap(); // does not refresh ordering past others: last_seen = 0
    b.register(&worker_probe(addr(0xEE)), "x", 50).unwrap();
    assert!(b.workers.contains_key(&oldest), "the leaseholder is not evicted");
    assert!(!b.workers.contains_key(&H160::from_low_u64_be(2)));
}

#[test]
fn pba_l3b_001_the_vouched_list_parses_strictly() {
    let a = "0x00000000000000000000000000000000000000aa";
    let b = "00000000000000000000000000000000000000Bb";
    let set = parse_address_list(&format!(" {a}, ,{b} ")).unwrap();
    assert_eq!(set.len(), 2);
    assert!(set.contains(&H160::from_low_u64_be(0xaa)));
    assert!(set.contains(&H160::from_low_u64_be(0xbb)));
    assert!(parse_address_list("").unwrap().is_empty());
    assert!(parse_address_list("0x1234").is_err());
    assert!(parse_address_list("0xzz00000000000000000000000000000000000000").is_err());
}

/// Kills cargo-mutants survivors: a lease that has already lapsed (expiry ==
/// now) does not protect its holder's source slot, and `attempts` counts leases.
#[test]
fn pba_l3b_001_a_lapsed_lease_does_not_protect_a_source_slot() {
    let mut s = State::default();
    s.policy.max_workers_per_source = 1;
    s.add_job(job("j", Capability::Probe));
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    let later = SOURCE_SLOT_STALE_SECS;
    s.jobs.get_mut(&JobId("j".into())).unwrap().status = JobStatus::Leased {
        worker: addr(1),
        expires_at: later,
        deadline: later,
    };
    s.register(&worker_probe(addr(2)), "a", later).unwrap();
    assert!(!s.workers.contains_key(&addr(1)));
}

#[test]
fn pba_l3b_001_each_lease_counts_one_attempt() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.lease(addr(1), 0).unwrap();
    assert_eq!(s.jobs[&JobId("j".into())].attempts, 1);
}

/// A forgotten key keeps its history if it has either no-shows or a live
/// cool-down; a clean key leaves nothing behind.
#[test]
fn pba_l3b_001_forget_keeps_any_live_penalty() {
    let mut s = State::default();
    for (i, (noshows, until)) in [(0u32, 500u64), (2, 0), (0, 0)].into_iter().enumerate() {
        let id = H160::from_low_u64_be(i as u64 + 1);
        s.register(&worker_probe(id), "a", 0).unwrap();
        let w = s.workers.get_mut(&id).unwrap();
        w.noshows = noshows;
        w.cooldown_until = until;
        s.forget_worker(&id, 100);
    }
    assert!(s.penalties.contains_key(&H160::from_low_u64_be(1)), "live cool-down kept");
    assert!(s.penalties.contains_key(&H160::from_low_u64_be(2)), "no-shows kept");
    assert!(!s.penalties.contains_key(&H160::from_low_u64_be(3)), "clean key dropped");
    // An expired cool-down with no no-shows is clean too.
    s.register(&worker_probe(addr(9)), "a", 0).unwrap();
    s.workers.get_mut(&addr(9)).unwrap().cooldown_until = 100;
    s.forget_worker(&addr(9), 100);
    assert!(!s.penalties.contains_key(&addr(9)));
}

/// The penalty map is bounded; at the bound the entry whose cool-down ends
/// first is dropped, and re-recording a key already present evicts nothing.
#[test]
fn pba_l3b_001_the_penalty_map_is_bounded() {
    let mut s = State::default();
    // A registered key that also already has a penalty entry (e.g. recorded
    // while it was away), plus MAX_WORKERS - 1 others: the map is at its bound.
    let known = addr(0xAB);
    s.register(&worker_probe(known), "a", 0).unwrap();
    s.penalties.insert(known, Penalty { noshows: 1, cooldown_until: 9_999 });
    for i in 0..(MAX_WORKERS as u64 - 1) {
        s.penalties.insert(
            H160::from_low_u64_be(i + 1),
            Penalty { noshows: 1, cooldown_until: 1_000 + i },
        );
    }
    assert_eq!(s.penalties.len(), MAX_WORKERS);
    // Re-recording a key already present evicts nothing.
    s.workers.get_mut(&known).unwrap().noshows = 3;
    s.workers.get_mut(&known).unwrap().cooldown_until = 9_999;
    s.forget_worker(&known, 0);
    assert_eq!(s.penalties.len(), MAX_WORKERS);
    assert_eq!(s.penalties[&known].noshows, 3);
    assert!(s.penalties.contains_key(&H160::from_low_u64_be(1)));
    // A new key at the bound evicts the soonest-ending cool-down (key 1).
    let fresh = addr(0xEE);
    s.register(&worker_probe(fresh), "b", 0).unwrap();
    s.workers.get_mut(&fresh).unwrap().noshows = 1;
    s.forget_worker(&fresh, 0);
    assert_eq!(s.penalties.len(), MAX_WORKERS);
    assert!(s.penalties.contains_key(&fresh));
    assert!(!s.penalties.contains_key(&H160::from_low_u64_be(1)));
    assert!(s.penalties.contains_key(&H160::from_low_u64_be(2)));
}

/// The source map is bounded; at the bound a group not cooling down (oldest
/// first) is dropped before any group that is, and charging a group already
/// present evicts nothing.
#[test]
fn pba_l3b_001_the_source_map_is_bounded() {
    let mut s = State::default();
    let now = 10_000u64;
    for i in 0..MAX_SOURCES as u64 {
        s.sources.insert(
            format!("g{i}"),
            SourceRecord {
                noshows: 1,
                // g0 is the oldest but still cooling down; g1 is the oldest idle one.
                cooldown_until: if i == 0 { now + 1 } else { now },
                last_seen: i,
            },
        );
    }
    s.charge_source("g5", now);
    assert_eq!(s.sources.len(), MAX_SOURCES);
    assert_eq!(s.sources["g5"].noshows, 2);
    assert_eq!(s.sources["g5"].cooldown_until, now + 2 * NOSHOW_BACKOFF_BASE_SECS);
    assert_eq!(s.sources["g5"].last_seen, now);
    s.charge_source("new", now);
    assert_eq!(s.sources.len(), MAX_SOURCES);
    assert!(s.sources.contains_key("new"));
    assert!(s.sources.contains_key("g0"), "a cooling group is kept");
    assert!(!s.sources.contains_key("g1"), "the oldest idle group goes");
}

// ── Lease tier policy follow-ups ───────────────────────────────────────

fn fed_job(id: &str) -> JobSpec {
    JobSpec::new(id, Capability::Federated, serde_json::json!({})).with_lease_secs(172_800)
}

/// An unverified delivery from an unvouched key does not reset the key's or
/// its network's no-show back-off: the second lapse still doubles.
#[test]
fn tier_unvouched_delivery_does_not_reset_the_back_off() {
    fn second_lapse_cooldown(deliver_in_between: bool) -> (u64, u32) {
        let mut s = State::default();
        s.policy.open_tier = Capability::Federated;
        s.add_job(job("f1", Capability::Federated));
        s.add_job(job("f2", Capability::Federated));
        s.add_job(JobSpec::new("p", Capability::Probe, serde_json::json!({})));
        let a = addr(0xD1);
        let src = "203.0.113.77";
        s.register(&h01_claim(a), src, 0).unwrap();
        assert_eq!(s.lease(a, 0).unwrap().requires, Capability::Federated);
        s.expire_leases(100);
        let mut now = 100 + noshow_backoff(1) + LAPSE_HOLD_SECS + 1;
        if deliver_in_between {
            s.register(&worker_probe(a), src, now).unwrap();
            let p = s.lease(a, now).unwrap();
            assert_eq!(p.id.0, "p");
            s.submit(a, &p.id, "unchecked".into(), now + 1).unwrap();
            s.register(&h01_claim(a), src, now + 2).unwrap();
            now += 2;
        }
        let j2 = s.lease(a, now).unwrap();
        assert_eq!(j2.id.0, "f2");
        let lapse = now + 100;
        s.expire_leases(lapse);
        (s.workers[&a].cooldown_until - lapse, s.sources[src].noshows)
    }
    let without = second_lapse_cooldown(false);
    assert_eq!(without, (2 * NOSHOW_BACKOFF_BASE_SECS, 2));
    assert_eq!(second_lapse_cooldown(true), without, "an unvetted delivery reset the back-off");
}

/// A vouched worker's delivery still clears its own and its network's count.
#[test]
fn tier_vouched_delivery_resets_the_back_off() {
    let mut s = State::default();
    s.add_job(job("a", Capability::Probe));
    s.add_job(job("b", Capability::Probe));
    let v = addr(0xE1);
    s.policy.trusted_h01.insert(v);
    s.register(&worker_probe(v), "192.0.2.9", 0).unwrap();
    s.lease(v, 0).unwrap();
    s.expire_leases(101);
    assert_eq!(s.workers[&v].noshows, 1);
    s.sources.insert(
        "192.0.2.9".into(),
        SourceRecord { noshows: 3, cooldown_until: 0, last_seen: 0 },
    );
    let t = 101 + NOSHOW_BACKOFF_BASE_SECS;
    let b = s.lease(v, t).unwrap();
    s.submit(v, &b.id, "ok".into(), t + 1).unwrap();
    assert_eq!(s.workers[&v].noshows, 0);
    assert_eq!(s.sources["192.0.2.9"].noshows, 0);
}

/// Tightening the policy takes effect on existing leases: a heartbeat or a
/// submission for a lease whose tier the worker may no longer take revokes the
/// lease and requeues the job, without charging a no-show.
#[test]
fn tier_policy_is_rechecked_on_heartbeat_and_submit() {
    for via_submit in [false, true] {
        let mut s = State::default();
        s.policy.open_tier = Capability::Federated;
        s.add_job(fed_job("f"));
        let a = addr(0xC1);
        s.register(&h01_claim(a), "203.0.113.5", 0).unwrap();
        assert_eq!(s.lease(a, 0).unwrap().id.0, "f");
        s.policy.open_tier = Capability::Probe;
        let f = JobId("f".into());
        let r = if via_submit {
            s.submit(a, &f, "x".into(), 10)
        } else {
            s.renew(a, &f, 10).map(|_| ())
        };
        assert_eq!(r, Err(SubmitError::TierRevoked), "via_submit={via_submit}");
        assert_eq!(s.jobs[&f].status, JobStatus::Pending);
        assert_eq!(s.workers[&a].noshows, 0, "a policy change is not a no-show");
        assert!(!s.jobs[&f].failed_by.contains(&a));
    }
    // Still allowed: unaffected.
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(fed_job("f"));
    s.register(&h01_claim(addr(0xC2)), "203.0.113.6", 0).unwrap();
    s.lease(addr(0xC2), 0).unwrap();
    assert!(s.renew(addr(0xC2), &JobId("f".into()), 10).is_ok());
}

/// At boot, leases the current policy no longer allows are revoked.
#[test]
fn tier_revoke_out_of_policy_leases() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(fed_job("f"));
    s.add_job(JobSpec::new("p", Capability::Probe, serde_json::json!({})));
    s.register(&h01_claim(addr(1)), "a", 0).unwrap();
    s.register(&worker_probe(addr(2)), "b", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    s.lease(addr(2), 0).unwrap();
    s.policy.open_tier = Capability::Probe;
    assert_eq!(s.revoke_out_of_policy(), vec![JobId("f".into())]);
    assert_eq!(s.jobs[&JobId("f".into())].status, JobStatus::Pending);
    assert!(matches!(s.jobs[&JobId("p".into())].status, JobStatus::Leased { .. }));
    assert!(s.revoke_out_of_policy().is_empty());
}

/// Open federated tier: while a vetted worker is engaged (even busy on a long
/// job), a lapsed job stays reserved for vetted workers for up to
/// `reservation_cap(lease_secs)` instead of the hold expiring after 15 minutes,
/// so a fresh-network key holds the job at most one lease in every
/// `lease_secs + reservation_cap` window.
#[test]
fn tier_lapsed_job_waits_for_an_active_vouched_worker() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    let honest = H160::from_low_u64_be(1);
    s.policy.trusted_h01.insert(honest);
    s.add_job(JobSpec::new("a-x", Capability::Federated, serde_json::json!({})).with_lease_secs(20 * 86_400));
    s.register(&h01_claim(honest), "198.51.100.1", 0).unwrap();
    assert_eq!(s.lease(honest, 0).unwrap().id.0, "a-x");
    s.add_job(fed_job("b-y"));
    let y = JobId("b-y".into());
    let (mut now, mut k, mut open_key_leases) = (0u64, 0u64, 0u32);
    let mut cur: Option<H160> = None;
    while now < 20 * 86_400 - 600 {
        let _ = s.renew(honest, &JobId("a-x".into()), now);
        let holding = matches!(cur, Some(a) if s.renew(a, &y, now).is_ok());
        if !holding {
            k += 1;
            let a = H160::from_low_u64_be(90_000 + k);
            cur = None;
            if s.register(&h01_claim(a), &multi_network(k), now).is_ok() && s.lease(a, now).is_ok()
            {
                cur = Some(a);
                open_key_leases += 1;
            }
        }
        now += 300;
    }
    let cycle = 172_800 + reservation_cap(172_800);
    let bound = 1 + (20 * 86_400) / cycle as u32;
    assert!(
        open_key_leases <= bound,
        "{open_key_leases} leases, bound {bound} (one per lease+reservation cycle)"
    );
    assert!(open_key_leases >= 2, "the reservation is bounded, not permanent");
}

/// Boundaries: a lapsed lease is reported as expired even when the policy
/// has also changed, and a vouched worker last seen exactly
/// VOUCHED_ACTIVE_SECS ago no longer counts as active.
#[test]
fn tier_boundaries() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.policy.lease_window_secs = 100;
    s.add_job(fed_job("f"));
    let a = addr(0xC5);
    s.register(&h01_claim(a), "203.0.113.8", 0).unwrap();
    s.lease(a, 0).unwrap();
    s.policy.open_tier = Capability::Probe;
    assert_eq!(
        s.submit(a, &JobId("f".into()), "x".into(), 100),
        Err(SubmitError::LeaseExpired { expired_at: 100, now: 100 })
    );

    let mut v = State::default();
    v.policy.open_tier = Capability::Federated;
    let vouched = addr(0xC6);
    v.policy.trusted_h01.insert(vouched);
    v.register(&h01_claim(vouched), "192.0.2.1", 0).unwrap();
    // The vetted worker asks for work at 0 (nothing yet): it is engaged.
    assert_eq!(v.lease(vouched, 0), Err(LeaseError::NothingAvailable));
    v.add_job(fed_job("g"));
    let other = addr(0xC7);
    v.register(&h01_claim(other), "198.51.100.3", 0).unwrap();
    v.lease(other, 0).unwrap();
    v.jobs.get_mut(&JobId("g".into())).unwrap().status = JobStatus::Leased {
        worker: other,
        expires_at: 100,
        deadline: 100,
    };
    v.expire_leases(100);
    let t = VOUCHED_ACTIVE_SECS; // vouched last seen at 0: exactly the window ago
    let fresh = addr(0xC8);
    v.register(&h01_claim(fresh), "198.51.100.4", t).unwrap();
    assert_eq!(
        v.lease(fresh, t - 1),
        Err(LeaseError::NothingAvailable),
        "vouched still active one second earlier"
    );
    assert_eq!(v.lease(fresh, t).unwrap().id.0, "g");
}

// ── Lease accounting ───────────────────────────────────────────────────

/// A worker changing its own claimed capability does not release its lease:
/// only an operator policy change requeues work for free. The lease runs to
/// its deadline and a lapse is charged as usual, so the job goes to the
/// vetted worker.
#[test]
fn accounting_own_claim_change_does_not_release_the_lease() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    let v = addr(0x77);
    s.policy.trusted_h01.insert(v);
    s.add_job(JobSpec::new("co", Capability::Federated, serde_json::json!({})).with_lease_secs(172_800));
    let id = JobId("co".into());
    let a = addr(0xF1);
    let src = "203.0.113.200";
    s.register(&h01_claim(a), src, 0).unwrap();
    assert_eq!(s.lease(a, 0).unwrap().id.0, "co");
    s.register(&h01_claim(v), "198.51.100.77", 0).unwrap();
    let mut now = 0u64;
    let mut vetted_got_it_at = None;
    while now < 120 * 86_400 {
        now += 300;
        if s.lease(v, now).is_ok() {
            vetted_got_it_at = Some(now);
            break;
        }
        if let JobStatus::Leased { deadline, worker, .. } = s.jobs[&id].status {
            if worker == a && deadline.saturating_sub(now) <= 600 {
                // Near the deadline, the key lowers its own claim and heartbeats.
                s.register(&worker_probe(a), src, now).unwrap();
                assert!(s.renew(a, &id, now).is_ok(), "own claim change must not revoke");
                s.register(&h01_claim(a), src, now).unwrap();
                let _ = s.lease(a, now);
            } else if worker == a {
                let _ = s.renew(a, &id, now);
            }
        } else {
            let _ = s.lease(a, now);
        }
    }
    let got = vetted_got_it_at.expect("the vetted worker never got the job");
    assert!(got <= 172_800 + LAPSE_HOLD_SECS + 300, "waited {got}");
    assert_eq!(s.workers[&a].noshows, 1, "the lapse was charged");
}

/// An operator policy change still requeues without a charge (unchanged).
#[test]
fn accounting_policy_change_still_requeues_free() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    s.add_job(fed_job("f"));
    let a = addr(0xF2);
    s.register(&h01_claim(a), "203.0.113.201", 0).unwrap();
    s.lease(a, 0).unwrap();
    s.policy.open_tier = Capability::Probe;
    assert_eq!(s.renew(a, &JobId("f".into()), 10), Err(SubmitError::TierRevoked));
    assert_eq!(s.workers[&a].noshows, 0);
    // A vetted worker losing its vetting is also a policy change.
    let mut t = State::default();
    let v = addr(0xF3);
    t.policy.trusted_h01.insert(v);
    t.add_job(job("ladder", Capability::H01));
    t.register(&h01_claim(v), "198.51.100.8", 0).unwrap();
    t.lease(v, 0).unwrap();
    t.policy.trusted_h01.clear();
    assert_eq!(t.renew(v, &JobId("ladder".into()), 10), Err(SubmitError::TierRevoked));
}

/// A vetted worker already in a job's failed_by, or one whose claim cannot
/// take the job, does not keep the job reserved: the open worker gets it once
/// the plain hold ends.
#[test]
fn accounting_only_eligible_vetted_workers_extend_a_reservation() {
    // (a) the only vetted worker lapsed this job itself.
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    let v = addr(0x55);
    s.policy.trusted_h01.insert(v);
    s.add_job(JobSpec::new("f", Capability::Federated, serde_json::json!({})).with_lease_secs(100));
    s.register(&h01_claim(v), "198.51.100.55", 0).unwrap();
    assert_eq!(s.lease(v, 0).unwrap().id.0, "f");
    s.expire_leases(1_000);
    let open = addr(0x56);
    s.register(&h01_claim(open), "203.0.113.56", 1_000).unwrap();
    let t = 1_000 + LAPSE_HOLD_SECS;
    let _ = s.lease(v, t); // still polling, still active
    assert_eq!(s.lease(open, t).unwrap().id.0, "f");

    // (b) the only vetted worker claims a tier below the job.
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    let v = addr(0x65);
    s.policy.trusted_h01.insert(v);
    s.add_job(job("f", Capability::Federated));
    let q = addr(0x66);
    s.register(&h01_claim(q), "203.0.113.66", 0).unwrap();
    s.lease(q, 0).unwrap();
    s.expire_leases(200);
    s.register(&worker_probe(v), "198.51.100.65", 200).unwrap();
    let open = addr(0x67);
    s.register(&h01_claim(open), "192.0.2.67", 200).unwrap();
    let t = 200 + LAPSE_HOLD_SECS;
    let _ = s.lease(v, t);
    assert_eq!(s.lease(open, t).unwrap().id.0, "f");
}

/// Default policy: a probe job lapsed by an open worker goes back to the open
/// pool after the plain hold, even while a vetted worker is busy elsewhere.
#[test]
fn accounting_probe_jobs_return_to_the_open_pool_after_the_hold() {
    let mut s = State::default();
    let v = addr(0x45);
    s.policy.trusted_h01.insert(v);
    s.add_job(JobSpec::new("long", Capability::Federated, serde_json::json!({})).with_lease_secs(20 * 86_400));
    s.register(&h01_claim(v), "198.51.100.45", 0).unwrap();
    assert_eq!(s.lease(v, 0).unwrap().id.0, "long");
    s.add_job(JobSpec::new("p", Capability::Probe, serde_json::json!({})).with_lease_secs(3_600));
    let a = addr(0x46);
    s.register(&worker_probe(a), "203.0.113.46", 0).unwrap();
    assert_eq!(s.lease(a, 0).unwrap().id.0, "p");
    let honest = addr(0x47);
    s.register(&worker_probe(honest), "192.0.2.47", 0).unwrap();
    let mut now = 0;
    let mut got = None;
    while now < 20 * 86_400 - 600 {
        now += 300;
        let _ = s.renew(v, &JobId("long".into()), now);
        if s.lease(honest, now).is_ok() {
            got = Some(now);
            break;
        }
    }
    let got = got.expect("the probe job never returned to the open pool");
    assert!(got <= 900 + LAPSE_HOLD_SECS + 300, "waited {got}");
}

/// The extended reservation is bounded: `reservation_cap(lease_secs)` after
/// the lapse the job is open again even with an eligible vetted worker busy.
#[test]
fn accounting_the_extended_reservation_is_bounded() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    // Long renewal window so the vetted worker's sparse heartbeats below keep
    // its own long lease live (it stays active and eligible throughout).
    s.policy.lease_window_secs = 90 * 86_400;
    let v = addr(0x35);
    s.policy.trusted_h01.insert(v);
    s.add_job(JobSpec::new("busy", Capability::Federated, serde_json::json!({})).with_lease_secs(90 * 86_400));
    s.register(&h01_claim(v), "198.51.100.35", 0).unwrap();
    s.lease(v, 0).unwrap();
    s.add_job(fed_job("f"));
    let q = addr(0x36);
    s.register(&h01_claim(q), "203.0.113.36", 0).unwrap();
    s.lease(q, 0).unwrap();
    s.jobs.get_mut(&JobId("f".into())).unwrap().status = JobStatus::Leased {
        worker: q,
        expires_at: 100,
        deadline: 100,
    };
    s.expire_leases(100);
    let open = addr(0x37);
    s.register(&h01_claim(open), "192.0.2.37", 100).unwrap();
    let edge = 100 + reservation_cap(172_800);
    let _ = s.renew(v, &JobId("busy".into()), edge - 1);
    assert_eq!(s.lease(open, edge - 1), Err(LeaseError::NothingAvailable));
    let _ = s.renew(v, &JobId("busy".into()), edge);
    assert_eq!(s.lease(open, edge).unwrap().id.0, "f");
}

/// Bookkeeping-only changes (a poll refreshing last_seen, a refused request)
/// do not mark the state dirty; real changes do.
#[test]
fn accounting_only_real_changes_mark_the_state_dirty() {
    let mut s = with(&[("j", Capability::Probe)], &[(1, Capability::Probe)]);
    s.take_dirty();
    assert_eq!(s.lease(addr(9), 1), Err(LeaseError::UnknownWorker));
    assert!(!s.take_dirty(), "unknown worker");
    let mut e = with(&[], &[(1, Capability::Probe)]);
    e.take_dirty();
    assert_eq!(e.lease(addr(1), 5), Err(LeaseError::NothingAvailable));
    assert!(!e.take_dirty(), "empty poll");
    assert_eq!(s.lease(addr(1), 2).unwrap().id.0, "j");
    assert!(s.take_dirty(), "a granted lease");
    assert!(s.renew(addr(1), &JobId("j".into()), 3).is_ok());
    // (job() leases for 100 s, so this renewal is already at the deadline
    // that was just saved: nothing new to persist.)
    assert!(!s.take_dirty(), "a renewal that moves nothing");
    assert_eq!(s.renew(addr(9), &JobId("j".into()), 3), Err(SubmitError::NotLeaseholder));
    assert!(!s.take_dirty(), "a refused renewal");
    s.submit(addr(1), &JobId("j".into()), "r".into(), 4).unwrap();
    assert!(s.take_dirty(), "a submission");
    s.add_job(job("k", Capability::Probe));
    assert!(s.take_dirty(), "a new job");
    s.register(&worker_probe(addr(2)), "z", 5).unwrap();
    assert!(s.take_dirty(), "a new worker");
    s.register(&worker_probe(addr(2)), "z", 6).unwrap();
    assert!(!s.take_dirty(), "a refresh with nothing changed but last_seen");
    s.register(&h01_claim(addr(2)), "z", 7).unwrap();
    assert!(s.take_dirty(), "a claim change");
    s.lease(addr(2), 8).unwrap();
    s.take_dirty();
    s.expire_leases(8 + 200);
    assert!(s.take_dirty(), "an expiry");
}

/// A capability change marks the state dirty, and a refresh on top of an
/// already-dirty state keeps it dirty.
#[test]
fn accounting_each_registration_field_marks_dirty() {
    // Only the claimed capability decides scheduling, so only it forces a save.
    let base = worker_probe(addr(3));
    let mut s = State::default();
    s.register(&base, "z", 0).unwrap();
    s.take_dirty();
    s.register(&RegisteredWorker { capability: Capability::Federated, ..base.clone() }, "z", 1)
        .unwrap();
    assert!(s.take_dirty());
    let mut s = State::default();
    s.register(&base, "z", 0).unwrap();
    s.take_dirty();
    s.add_job(job("j", Capability::Probe)); // dirty, not yet taken
    s.register(&base, "z", 1).unwrap();
    assert!(s.take_dirty(), "a no-op refresh must not clear the flag");
}

// ── Registration and reservation lifecycle ─────────────────────────────

/// Accepted registrations are remembered across a save/load, and entries
/// outside the freshness window are pruned.
#[test]
fn lifecycle_registration_set_is_persisted_and_pruned() {
    let w = LEASE_FRESHNESS_FOR_TESTS;
    let mut s = State::default();
    assert!(s.note_registration(addr(1), 1_000 * w, 1_000 * w));
    assert!(!s.note_registration(addr(1), 1_000 * w, 1_000 * w + 1), "repeat");
    assert!(s.take_dirty(), "an accepted registration is persisted");
    let reloaded: State = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    let mut r = reloaded;
    assert!(!r.note_registration(addr(1), 1_000 * w, 1_000 * w + 2), "repeat after reload");
    // Much later, the old entry falls out of the window and is pruned.
    assert!(r.note_registration(addr(2), 2_000 * w, 2_000 * w));
    assert_eq!(r.recent_registrations.len(), 1);
}

const LEASE_FRESHNESS_FOR_TESTS: u64 =
    citrate_training_worker::coordinator_protocol::LEASE_FRESHNESS_NANOS;

#[test]
fn lifecycle_reservation_cap_follows_the_lease_length() {
    assert_eq!(reservation_cap(100), LAPSE_HOLD_SECS);
    assert_eq!(reservation_cap(172_800), 2 * 172_800);
    assert_eq!(reservation_cap(30 * 86_400), 7 * 86_400);
    assert_eq!(reservation_cap(0), LAPSE_HOLD_SECS);
}

/// A vetted worker that only registers (never asks for work or heartbeats)
/// does not keep a lapsed job reserved.
#[test]
fn lifecycle_registration_alone_does_not_keep_a_reservation() {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    let v = addr(0x91);
    s.policy.trusted_h01.insert(v);
    s.add_job(fed_job("f"));
    let q = addr(0x92);
    s.register(&h01_claim(q), "203.0.113.92", 0).unwrap();
    s.lease(q, 0).unwrap();
    s.jobs.get_mut(&JobId("f".into())).unwrap().status = JobStatus::Leased {
        worker: q,
        expires_at: 100,
        deadline: 100,
    };
    s.expire_leases(100);
    let open = addr(0x93);
    s.register(&h01_claim(open), "192.0.2.93", 100).unwrap();
    let t = 100 + LAPSE_HOLD_SECS;
    // The vetted key re-registers right up to t but never polls for work.
    s.register(&h01_claim(v), "198.51.100.91", t).unwrap();
    assert_eq!(s.lease(open, t).unwrap().id.0, "f");
}

#[test]
fn lifecycle_mark_dirty_sets_the_flag() {
    let mut s = State::default();
    assert!(!s.take_dirty());
    s.mark_dirty();
    assert!(s.take_dirty());
    assert!(!s.take_dirty());
}

/// A capability change is persisted; a throughput-only change is not.
#[test]
fn lifecycle_only_capability_changes_force_a_save() {
    let base = worker_probe(addr(4));
    let mut s = State::default();
    s.register(&base, "z", 0).unwrap();
    s.take_dirty();
    s.register(&RegisteredWorker { tokens_per_second: 5.0, ..base.clone() }, "z", 100)
        .unwrap();
    assert!(!s.take_dirty(), "throughput-only change");
    assert_eq!(s.workers[&addr(4)].tokens_per_second, 5.0, "kept in memory");
    s.register(&RegisteredWorker { capability: Capability::Federated, ..base }, "z", 200)
        .unwrap();
    assert!(s.take_dirty(), "capability change");
    assert_eq!(s.workers[&addr(4)].last_registration, 200);
}

/// A change recorded on top of pending unsaved changes keeps them pending.
#[test]
fn lifecycle_changes_on_a_dirty_state_stay_dirty() {
    let base = worker_probe(addr(5));
    let mut s = State::default();
    s.register(&base, "z", 0).unwrap();
    s.take_dirty();
    s.mark_dirty();
    s.register(&RegisteredWorker { capability: Capability::Federated, ..base }, "z", 100)
        .unwrap();
    assert!(s.take_dirty(), "a capability change on a dirty state");
    s.mark_dirty();
    let w = LEASE_FRESHNESS_FOR_TESTS;
    assert!(s.note_registration(addr(5), 10 * w, 10 * w));
    assert!(s.take_dirty(), "an accepted registration on a dirty state");
}

// ── Save coalescing and restart grace ──────────────────────────────────

/// Heartbeats are persisted at most once per HEARTBEAT_PERSIST_STEP_SECS of
/// expiry movement (and always when the deadline is reached), not per call.
#[test]
fn coalesce_heartbeat_saves() {
    let mut s = State::default();
    s.add_job(fed_job("j").with_lease_secs(10_000));
    s.policy.open_tier = Capability::Federated;
    s.register(&h01_claim(addr(1)), "a", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    assert!(s.take_dirty(), "the grant is saved");
    let j = JobId("j".into());
    let mut saves = 0;
    for _ in 0..50 {
        s.renew(addr(1), &j, 10).unwrap();
        if s.take_dirty() {
            saves += 1;
        }
    }
    assert_eq!(saves, 0, "50 heartbeats at one moment: nothing new to persist");
    s.renew(addr(1), &j, HEARTBEAT_PERSIST_STEP_SECS - 1).unwrap();
    assert!(!s.take_dirty(), "moved less than the step");
    s.renew(addr(1), &j, HEARTBEAT_PERSIST_STEP_SECS).unwrap();
    assert!(s.take_dirty(), "moved by the step");
    // Heartbeat every 240 s up to the deadline: saves happen about every
    // other heartbeat, and the one that first reaches the deadline is saved.
    let (mut t, mut saves, mut heartbeats) = (HEARTBEAT_PERSIST_STEP_SECS, 0, 0);
    let mut deadline_saved = false;
    while t + 240 < 10_000 {
        t += 240;
        let e = s.renew(addr(1), &j, t).unwrap();
        heartbeats += 1;
        if s.take_dirty() {
            saves += 1;
            deadline_saved |= e == 10_000;
        }
    }
    assert!(saves * 2 <= heartbeats + 1, "{saves} saves for {heartbeats} heartbeats");
    assert!(deadline_saved, "reaching the deadline is persisted");
    s.renew(addr(1), &j, t).unwrap();
    assert!(!s.take_dirty(), "already at the deadline and persisted");
}

/// On restart, a lease still inside its deadline gets a fresh renewal window,
/// so the worker is not charged for the coordinator's downtime or for a
/// heartbeat that was accepted but not yet persisted.
#[test]
fn coalesce_restart_grace_for_live_leases() {
    let mut s = State::default();
    s.add_job(job("live", Capability::Probe).with_lease_secs(10_000));
    s.add_job(job("done-deadline", Capability::Probe).with_lease_secs(100));
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    s.register(&worker_probe(addr(2)), "b", 0).unwrap();
    // addr(2) takes "done-deadline" (first by id), addr(1) then "live".
    assert_eq!(s.lease(addr(2), 0).unwrap().id.0, "done-deadline");
    assert_eq!(s.lease(addr(1), 0).unwrap().id.0, "live");
    let window = s.policy.lease_window_secs;
    // Coordinator comes back at t=1_000: "live" (expired at 900, deadline
    // 10_000) is renewed; "done-deadline" (deadline 100) is not.
    s.grace_live_leases(1_000);
    assert_eq!(
        s.jobs[&JobId("live".into())].status,
        JobStatus::Leased { worker: addr(1), expires_at: 1_000 + window, deadline: 10_000 }
    );
    assert!(matches!(
        s.jobs[&JobId("done-deadline".into())].status,
        JobStatus::Leased { expires_at: 100, .. }
    ));
    // Never past the deadline.
    s.grace_live_leases(9_900);
    assert!(matches!(
        s.jobs[&JobId("live".into())].status,
        JobStatus::Leased { expires_at: 10_000, .. }
    ));
}

/// A lease whose deadline is exactly now is not "live": the restart grace
/// leaves it (and the dirty flag) alone.
#[test]
fn coalesce_restart_grace_skips_a_lease_at_its_deadline() {
    let mut s = State::default();
    s.add_job(job("j", Capability::Probe).with_lease_secs(10_000));
    s.register(&worker_probe(addr(1)), "a", 0).unwrap();
    s.lease(addr(1), 0).unwrap();
    s.take_dirty();
    s.grace_live_leases(10_000);
    assert!(matches!(
        s.jobs[&JobId("j".into())].status,
        JobStatus::Leased { expires_at: 900, deadline: 10_000, .. }
    ));
    assert!(!s.take_dirty());
}

// ── Federated LoRA rounds (HUP-S9.2) ───────────────────────────────────

fn lora_round(roster: &[u8], ordinal: u64) -> citrate_training_worker::fl::round::LoraDeltaPayload {
    use citrate_training_worker::fl::belnap::{ConfidenceRule, WeightRule};
    use citrate_training_worker::fl::round::{LoraDeltaPayload, RoundConfig};
    LoraDeltaPayload::new(
        RoundConfig {
            chain_id: 1337,
            ledger: [0x11; 20],
            cluster_id: [0x22; 32],
            base_model_sha256: [0x33; 32],
            start_adapter_sha256: [0x44; 32],
            roster: roster.iter().map(|b| [*b; 20]).collect(),
            min_participants: 3,
            chunk_dim: 16,
            value_scale_log2: 8,
            threshold_pos: 32768,
            threshold_neg: -32768,
            confidence: ConfidenceRule::Nonzero,
            weight: WeightRule::Uniform,
            max_values: 1 << 20,
            clip_l2: 1 << 40,
        },
        ordinal,
    )
}

/// Pool workers as a federated-tier coordinator sees them (`open_tier = Federated`, as a
/// coordinator that runs LoRA rounds is configured).
fn federated_pool(workers: &[u8]) -> State {
    let mut s = State::default();
    s.policy.open_tier = Capability::Federated;
    for b in workers {
        s.register(&worker(*b, Capability::Federated), &format!("src-{b}"), 0)
            .unwrap();
    }
    s
}

fn lora_job(id: &str, payload: &citrate_training_worker::fl::round::LoraDeltaPayload) -> JobSpec {
    JobSpec::new(
        id,
        Capability::Federated,
        serde_json::to_value(payload).expect("payload"),
    )
    .with_lease_secs(100)
}

/// A cluster's round job is for the devices on its roster. Handing it to any other pool
/// worker only makes that worker decline it, charges it a no-show and delays the round.
#[test]
fn a_lora_round_job_is_offered_only_to_devices_on_its_roster() {
    let mut s = federated_pool(&[1, 9]);
    s.add_job(lora_job("fl-0", &lora_round(&[1, 2, 3], 0)));
    assert_eq!(s.lease(addr(9), 10), Err(LeaseError::NothingAvailable));
    assert_eq!(s.lease(addr(1), 10).expect("roster device").id.0, "fl-0");
}

/// One contribution per device per round: once a device holds or finished a job of a round,
/// the round's other jobs are left for the rest of its roster.
#[test]
fn a_device_is_offered_at_most_one_job_per_round() {
    let mut s = federated_pool(&[1, 2]);
    let round0 = lora_round(&[1, 2, 3], 0);
    s.add_job(lora_job("fl-0-a", &round0));
    s.add_job(lora_job("fl-0-b", &round0));
    s.add_job(lora_job("fl-1-a", &lora_round(&[1, 2, 3], 1)));
    let first = s.lease(addr(1), 10).expect("lease").id;
    s.submit(addr(1), &first, "{}".into(), 11).expect("submit");
    let next = s.lease(addr(1), 12).expect("another round").id;
    assert_eq!(next.0, "fl-1-a", "the second job of round 0 is not offered again");
    s.submit(addr(1), &next, "{}".into(), 13).expect("submit");
    assert_eq!(s.lease(addr(1), 14), Err(LeaseError::NothingAvailable));
    // The round's other job is still there for another roster device.
    assert!(s.lease(addr(2), 15).expect("roster device").id.0.starts_with("fl-0-"));
}

/// A job that says it is a LoRA round but whose payload does not parse is offered to nobody.
#[test]
fn a_malformed_lora_round_job_is_offered_to_nobody() {
    let mut s = federated_pool(&[1]);
    s.add_job(
        JobSpec::new(
            "fl-bad",
            Capability::Federated,
            serde_json::json!({"task": "lora_delta", "ordinal": 0}),
        )
        .with_lease_secs(100),
    );
    assert_eq!(s.lease(addr(1), 10), Err(LeaseError::NothingAvailable));
}

/// A key whose lease lapsed is not offered that same job again, even once its
/// no-show cool-down has passed and it is vouched (so the source-group rules do
/// not apply). The job stays available to every other worker.
#[test]
fn a_lapsed_job_is_not_reoffered_to_the_key_that_let_it_lapse() {
    let mut s = with(&[("a", Capability::Probe)], &[(1, Capability::Probe)]);
    s.policy.trusted_h01.insert(addr(1));
    s.register(&worker(2, Capability::Probe), "src-2", 0).unwrap();
    s.policy.trusted_h01.insert(addr(2));

    assert_eq!(s.lease(addr(1), 0).unwrap().id.0, "a");
    assert_eq!(s.expire_leases(101), vec![JobId("a".into())]);
    // Past the first no-show cool-down.
    let t = 101 + NOSHOW_BACKOFF_BASE_SECS;
    assert_eq!(
        s.lease(addr(1), t),
        Err(LeaseError::NothingAvailable),
        "the key that let the lease lapse must not be handed the same job again"
    );
    assert_eq!(
        s.lease(addr(2), t).unwrap().id.0,
        "a",
        "the lapsed job must still go to another worker"
    );
}
