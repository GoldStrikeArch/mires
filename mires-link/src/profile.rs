//! Opt-in compile-cost instrumentation: `MIRES_COST_PROFILE=1`.
//!
//! Observation only. Nothing here is read by a decision, so the emitted program is the same with
//! the variable set or unset, and when it is unset every hook is one cached `bool` test.
//! Counters use relaxed atomics and phase totals accumulate into per-thread buckets registered
//! once per thread in a global registry (uncontended during execution and aggregated
//! deterministically at [`json`]/[`dump`] time, including persistent worker threads that never
//! exit).
//!
//! At the end of a link, [`dump`] writes one `mires-cost-profile: key=value` line per figure to
//! stderr. The lane sidecar carries the same keys as a flat `cost_profile` object ([`json`]),
//! snapshotted when the sidecar is written (before `phase.link.total` closes).
//!
//! * `phase.<name>.ms` / `phase.<name>.calls`: time summed over every entry of a [`scope`]
//!   (wall time for serial outer scopes, cumulative thread-time for inner parallel scopes).
//!   Scopes nest, so an outer phase includes its inner ones.
//! * [`Counter`] keys: plain event counts and byte totals.
//! * `rss_peak_kb` (Linux, `VmHWM`) or `rss_end_kb` (elsewhere, `ps` at the time of the call):
//!   resident memory. A true peak elsewhere needs `getrusage`, which is `unsafe`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Tri-state cache for `MIRES_COST_PROFILE`: `0` = uninitialized, `1` = off, `2` = on.
///
/// Refreshed at the start of every link ([`begin_link`]) and when daemon request env guards drop
/// ([`refresh_from_env`]) so `MIRES_COST_PROFILE` behaves as [`mires_config::EnvScope::PerLink`]
/// while keeping hot-path checks to one relaxed atomic load.
static ENABLED_STATE: AtomicU8 = AtomicU8::new(0);

/// Refreshes the cached `MIRES_COST_PROFILE` flag from the current process environment.
pub(crate) fn refresh_from_env() -> bool {
    let on = crate::env::read_bool_knob(crate::env::EnvKnob::CostProfile) == Some(true);
    ENABLED_STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether `MIRES_COST_PROFILE=1` is currently active.
#[inline]
pub(crate) fn enabled() -> bool {
    match ENABLED_STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => refresh_from_env(),
    }
}

/// Baseline snapshot taken at the start of a profiled link so per-link reports emit exact deltas
/// across consecutive daemon links without clearing shared thread registries.
pub(crate) struct LinkProfileSession {
    baseline: Option<ProfileSnapshot>,
}

struct ProfileSnapshot {
    phases: BTreeMap<&'static str, (u64, u64)>,
    counts: [u64; KEYS.len()],
    shim_members: u64,
    shim_closures: u64,
}

/// Refreshes `MIRES_COST_PROFILE` from the environment and captures a per-link baseline snapshot
/// when profiling is active.
pub(crate) fn begin_link() -> LinkProfileSession {
    if !refresh_from_env() {
        return LinkProfileSession { baseline: None };
    }
    let phases = aggregate_phases();
    let mut counts = [0u64; KEYS.len()];
    for (slot, counter) in counts.iter_mut().zip(&COUNTS) {
        *slot = counter.load(Ordering::Relaxed);
    }
    let (shim_members, shim_closures) = crate::runtime_shim::shim_counts();
    LinkProfileSession {
        baseline: Some(ProfileSnapshot {
            phases,
            counts,
            shim_members,
            shim_closures,
        }),
    }
}

impl LinkProfileSession {
    /// Formats this link's delta profile as `mires-cost-profile: key=value\n` lines, or an empty
    /// string when profiling was disabled at [`begin_link`].
    pub(crate) fn finish_report(self) -> String {
        let Some(baseline) = self.baseline else {
            return String::new();
        };
        let mut out = String::new();
        for (key, value) in figures_since(&baseline) {
            let _ = writeln!(out, "mires-cost-profile: {key}={value}");
        }
        out
    }

    /// Writes this link's delta profile to stderr when profiling was active at [`begin_link`].
    pub(crate) fn finish_and_dump(self) {
        let report = self.finish_report();
        if !report.is_empty() {
            eprint!("{report}");
        }
    }
}

macro_rules! counters {
    ($($variant:ident => $key:literal,)*) => {
        /// One event count or byte total, named by its output key.
        #[derive(Clone, Copy)]
        pub(crate) enum Counter {
            $($variant,)*
        }
        const KEYS: &[&str] = &[$($key,)*];
    };
}

counters! {
    // Phase C's final lowerings (`lane::lower_all`).
    LowerFinal => "lower.final",
    // Physical ABI local-delta group screening trials.
    TrialPhysical => "trial.physical",
    // `lower::fuse::plan`'s catch-binding reservation of every interned string.
    CatchReserveCalls => "catch_reserve.calls",
    CatchReserveStrings => "catch_reserve.strings",
}

static COUNTS: [AtomicU64; KEYS.len()] = [const { AtomicU64::new(0) }; KEYS.len()];

type PhaseEntries = Vec<(&'static str, u64, u64)>;

/// Cache-line-padded per-thread phase accumulator so concurrent workers never false-share locks.
#[repr(align(64))]
struct ThreadPhaseSlot(Mutex<PhaseEntries>);

static THREAD_PHASES: Mutex<Vec<Arc<ThreadPhaseSlot>>> = Mutex::new(Vec::new());

thread_local! {
    static LOCAL_PHASES: Arc<ThreadPhaseSlot> = {
        let slot = Arc::new(ThreadPhaseSlot(Mutex::new(Vec::new())));
        if let Ok(mut registry) = THREAD_PHASES.lock() {
            registry.push(Arc::clone(&slot));
        }
        slot
    };
}

fn record_phase_into(slot: &ThreadPhaseSlot, name: &'static str, nanos: u64) {
    if let Ok(mut phases) = slot.0.lock() {
        match phases.iter_mut().find(|(phase, _, _)| *phase == name) {
            Some((_, total, entries)) => {
                *total = total.saturating_add(nanos);
                *entries = entries.saturating_add(1);
            }
            None => phases.push((name, nanos, 1)),
        }
    }
}

fn record_phase(name: &'static str, nanos: u64) {
    if let Err(_tls_destroyed) = LOCAL_PHASES.try_with(|slot| record_phase_into(slot, name, nanos))
    {
        // Ignore scopes dropped during TLS teardown on thread exit.
    }
}

fn aggregate_slots(slots: &[Arc<ThreadPhaseSlot>]) -> BTreeMap<&'static str, (u64, u64)> {
    let mut merged: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for slot in slots {
        if let Ok(phases) = slot.0.lock() {
            for &(name, nanos, entries) in phases.iter() {
                let total = merged.entry(name).or_insert((0, 0));
                total.0 = total.0.saturating_add(nanos);
                total.1 = total.1.saturating_add(entries);
            }
        }
    }
    merged
}

fn aggregate_phases() -> BTreeMap<&'static str, (u64, u64)> {
    // Snapshot the registry first so `THREAD_PHASES` and per-thread locks are never nested.
    let slots = THREAD_PHASES
        .lock()
        .map(|registry| registry.clone())
        .unwrap_or_default();
    aggregate_slots(&slots)
}

/// Adds one to `counter`.
pub(crate) fn bump(counter: Counter) {
    add(counter, 1);
}

/// Adds `amount` to `counter`.
pub(crate) fn add(counter: Counter, amount: usize) {
    if enabled() {
        COUNTS[counter as usize].fetch_add(amount as u64, Ordering::Relaxed);
    }
}

/// A running phase timer; its elapsed time is recorded under its name when it is dropped.
pub(crate) struct Scope(Option<(&'static str, Instant)>);

/// Starts timing `name` until the returned guard drops.
pub(crate) fn scope(name: &'static str) -> Scope {
    Scope(enabled().then(|| (name, Instant::now())))
}

/// Runs `f` inside a [`scope`] named `name`.
pub(crate) fn time<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    let _scope = scope(name);
    f()
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some((name, start)) = self.0.take() else {
            return;
        };
        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        record_phase(name, nanos);
    }
}

/// Every figure as `(key, value)`, the value already a JSON number.
fn figures() -> Vec<(String, String)> {
    let mut figures = Vec::new();
    for (name, (nanos, entries)) in aggregate_phases() {
        figures.push((
            format!("phase.{name}.ms"),
            format!("{:.3}", nanos as f64 / 1e6),
        ));
        figures.push((format!("phase.{name}.calls"), entries.to_string()));
    }
    for (key, count) in KEYS.iter().zip(&COUNTS) {
        figures.push(((*key).to_owned(), count.load(Ordering::Relaxed).to_string()));
    }
    let (shim_members, shim_closures) = crate::runtime_shim::shim_counts();
    figures.push(("shim.members_parses".to_owned(), shim_members.to_string()));
    figures.push(("shim.closure_calls".to_owned(), shim_closures.to_string()));
    if let Some((key, kib)) = resident_kib() {
        figures.push((key.to_owned(), kib.to_string()));
    }
    figures
}

/// Per-link delta figures relative to `baseline`.
fn figures_since(baseline: &ProfileSnapshot) -> Vec<(String, String)> {
    let mut figures = Vec::new();
    for (name, (nanos, entries)) in aggregate_phases() {
        let (base_nanos, base_entries) = baseline.phases.get(name).copied().unwrap_or((0, 0));
        let delta_entries = entries.saturating_sub(base_entries);
        if delta_entries == 0 {
            continue;
        }
        let delta_nanos = nanos.saturating_sub(base_nanos);
        figures.push((
            format!("phase.{name}.ms"),
            format!("{:.3}", delta_nanos as f64 / 1e6),
        ));
        figures.push((format!("phase.{name}.calls"), delta_entries.to_string()));
    }
    for ((key, count), &base) in KEYS.iter().zip(&COUNTS).zip(&baseline.counts) {
        let delta = count.load(Ordering::Relaxed).saturating_sub(base);
        figures.push(((*key).to_owned(), delta.to_string()));
    }
    let (shim_members, shim_closures) = crate::runtime_shim::shim_counts();
    figures.push((
        "shim.members_parses".to_owned(),
        shim_members
            .saturating_sub(baseline.shim_members)
            .to_string(),
    ));
    figures.push((
        "shim.closure_calls".to_owned(),
        shim_closures
            .saturating_sub(baseline.shim_closures)
            .to_string(),
    ));
    if let Some((key, kib)) = resident_kib() {
        figures.push((key.to_owned(), kib.to_string()));
    }
    figures
}

/// Peak resident memory where the OS reports it without `unsafe` (Linux), else the current
/// resident size from `ps`. `None` when neither is available.
fn resident_kib() -> Option<(&'static str, u64)> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let peak = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .and_then(|rest| rest.trim().trim_end_matches("kB").trim().parse().ok());
        if let Some(peak) = peak {
            return Some(("rss_peak_kb", peak));
        }
    }
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let rss = String::from_utf8(output.stdout).ok()?.trim().parse().ok()?;
    Some(("rss_end_kb", rss))
}

/// The figures as one flat JSON object, for the lane sidecar's `cost_profile`.
pub(crate) fn json() -> String {
    let mut out = String::from("{");
    for (index, (key, value)) in figures().into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{key}\":{value}");
    }
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn active_scope(name: &'static str) -> Scope {
        Scope(Some((name, Instant::now())))
    }

    fn time_active<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
        let _scope = active_scope(name);
        f()
    }

    #[test]
    fn aggregate_slots_sums_nanos_and_calls_deterministically() {
        let slot_a = Arc::new(ThreadPhaseSlot(Mutex::new(Vec::new())));
        let slot_b = Arc::new(ThreadPhaseSlot(Mutex::new(Vec::new())));

        record_phase_into(&slot_a, "zeta", 1_500_000);
        record_phase_into(&slot_a, "alpha", 250_000);
        record_phase_into(&slot_a, "zeta", 500_000);

        record_phase_into(&slot_b, "beta", 3_000_000);
        record_phase_into(&slot_b, "alpha", 750_000);
        record_phase_into(&slot_b, "zeta", 1_000_000);

        // Order of slots in registry must not change aggregated values or key ordering.
        let forward = aggregate_slots(&[Arc::clone(&slot_a), Arc::clone(&slot_b)]);
        let reverse = aggregate_slots(&[slot_b, slot_a]);
        assert_eq!(forward, reverse);

        let entries: Vec<_> = forward.into_iter().collect();
        assert_eq!(
            entries,
            vec![
                ("alpha", (1_000_000, 2)),
                ("beta", (3_000_000, 1)),
                ("zeta", (3_000_000, 3)),
            ]
        );
    }

    #[test]
    fn multithreaded_exiting_threads_aggregate_exact_counts_and_totals() {
        const PHASE_A: &str = "profile_test.mt_exiting.a";
        const PHASE_B: &str = "profile_test.mt_exiting.b";
        const THREADS: usize = 6;
        const ITERS: usize = 200;

        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..ITERS {
                        let _s = active_scope(PHASE_A);
                    }
                    let out = time_active(PHASE_B, || {
                        std::thread::sleep(Duration::from_millis(2));
                        7_usize
                    });
                    assert_eq!(out, 7);
                });
            }
        });

        let aggregated = aggregate_phases();
        let (_, calls_a) = aggregated
            .get(PHASE_A)
            .copied()
            .expect("exiting threads' phase A must remain aggregated");
        let (nanos_b, calls_b) = aggregated
            .get(PHASE_B)
            .copied()
            .expect("exiting threads' phase B must remain aggregated");
        assert_eq!(calls_a, (THREADS * ITERS) as u64);
        assert_eq!(calls_b, THREADS as u64);
        assert!(
            nanos_b >= (THREADS as u64) * 1_000_000,
            "expected cumulative thread-time >= {} ms, got {nanos_b} ns",
            THREADS
        );

        let rendered = json();
        assert!(
            rendered.contains(&format!("\"phase.{PHASE_A}.calls\":{}", THREADS * ITERS)),
            "json output missing phase A call count: {rendered}"
        );
        assert!(
            rendered.contains(&format!("\"phase.{PHASE_B}.calls\":{THREADS}")),
            "json output missing phase B call count: {rendered}"
        );
        let pos_a = rendered
            .find(&format!("\"phase.{PHASE_A}.ms\":"))
            .expect("phase A ms key present");
        let pos_b = rendered
            .find(&format!("\"phase.{PHASE_B}.ms\":"))
            .expect("phase B ms key present");
        assert!(pos_a < pos_b, "phase keys must be deterministically sorted");
    }

    #[test]
    fn persistent_pool_workers_aggregate_without_exiting() {
        const PHASE: &str = "profile_test.persistent_pool.item";
        let inputs: Vec<usize> = (0..128).collect();
        let outputs = crate::par::map(&inputs, |&x| {
            time_active(PHASE, || {
                if x < 4 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                x * 2
            })
        });
        assert_eq!(outputs.len(), inputs.len());

        let aggregated = aggregate_phases();
        let (nanos, calls) = aggregated
            .get(PHASE)
            .copied()
            .expect("persistent worker scopes must be visible before workers exit");
        assert_eq!(calls, inputs.len() as u64);
        assert!(nanos > 0);
    }

    #[test]
    fn disabled_scope_and_time_are_noops() {
        if enabled() {
            return;
        }
        const PHASE: &str = "profile_test.disabled.noop";
        {
            let _scope = scope(PHASE);
        }
        let value = time(PHASE, || 123);
        assert_eq!(value, 123);
        assert!(!aggregate_phases().contains_key(PHASE));
    }
}
