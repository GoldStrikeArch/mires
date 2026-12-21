//! Zero-dependency deterministic scoped work-stealing parallelism for `mires-link`.
//!
//! Respects `MIRES_THREADS=<n>` (`1` stays sequential without spawning any worker threads).
//! Reuses a single persistent worker pool (`num_threads() - 1` background threads plus the calling
//! thread as worker 0) so parallel passes pay zero per-call thread spawn/join overhead, falls back
//! sequentially on nested/reentrant or concurrent calls so parallelism can never deadlock, and
//! preserves exact input order across every combinator.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Effective worker thread count for `mires-link` parallel passes.
///
/// Honors `MIRES_THREADS=<n>` when set to a positive integer; otherwise defaults to
/// [`std::thread::available_parallelism`] (falling back to `1`).
pub(crate) fn num_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Some(raw) = crate::env::read_knob(crate::env::EnvKnob::Threads) {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 1 {
                    return parsed;
                }
            }
        }
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    })
}

/// Stack size for parallel worker threads (8 MiB, matching the typical main-thread stack limit on
/// macOS/Linux so multi-threaded linking never has less stack headroom than `MIRES_THREADS=1`).
const WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

#[expect(
    unsafe_code,
    reason = "persistent scoped worker pool erases closure lifetime for one synchronized wave while WaveGuard::drop guarantees every background worker finishes before the borrow can end"
)]
#[deny(unsafe_op_in_unsafe_fn)]
mod pool {
    use std::any::Any;
    use std::cell::Cell;
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
    use std::thread::JoinHandle;

    use super::WORKER_STACK_SIZE;

    thread_local! {
        static IN_POOL: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn is_in_pool() -> bool {
        IN_POOL.with(Cell::get)
    }

    /// Marks the calling thread as executing inside the pool while worker 0 runs, resetting on drop.
    struct InPoolGuard;

    impl InPoolGuard {
        fn enter() -> Self {
            IN_POOL.with(|flag| flag.set(true));
            Self
        }
    }

    impl Drop for InPoolGuard {
        fn drop(&mut self) {
            IN_POOL.with(|flag| flag.set(false));
        }
    }

    #[derive(Clone, Copy)]
    struct ErasedTask {
        data: *const (),
        invoke: unsafe fn(*const (), usize),
    }

    // SAFETY: `ErasedTask` is constructed exclusively from `&F` where `F: Fn(usize) + Sync`.
    // `WaveGuard::drop` synchronizes-with every background worker's completion before the calling
    // thread can return, unwind, or invalidate the borrowed `F`.
    unsafe impl Send for ErasedTask {}

    impl ErasedTask {
        /// # Safety
        ///
        /// Every call to [`Self::run`] on any thread must finish and synchronize-with the caller
        /// before `task` is dropped or mutably aliased.
        unsafe fn from_ref<F: Fn(usize) + Sync>(task: &F) -> Self {
            unsafe fn invoke<F: Fn(usize) + Sync>(data: *const (), worker_id: usize) {
                // SAFETY: Caller of `ErasedTask::from_ref` guarantees `data` points to a live,
                // immutably borrowed `F` for the entire duration of this call, and `F: Sync`
                // allows concurrent shared references across worker threads.
                let task = unsafe { &*data.cast::<F>() };
                task(worker_id);
            }
            Self {
                data: std::ptr::from_ref(task).cast::<()>(),
                invoke: invoke::<F>,
            }
        }

        /// # Safety
        ///
        /// The `&F` originally passed to [`Self::from_ref`] must remain valid and immutably
        /// borrowed for the entire duration of this call.
        unsafe fn run(self, worker_id: usize) {
            // SAFETY: Caller (`worker_loop`) only invokes `run` while `WaveGuard` pins the wave.
            unsafe { (self.invoke)(self.data, worker_id) };
        }
    }

    struct WaveState {
        generation: u64,
        task: Option<ErasedTask>,
        active_bg: usize,
        remaining_bg: usize,
        worker_panic: Option<Box<dyn Any + Send + 'static>>,
        shutdown: bool,
    }

    struct PoolShared {
        state: Mutex<WaveState>,
        work_ready: Condvar,
        wave_done: Condvar,
    }

    fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_unpoisoned<'a, T>(cvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
        cvar.wait(guard).unwrap_or_else(PoisonError::into_inner)
    }

    /// Ensures the caller always waits until every active background worker has finished and
    /// clears the borrowed task pointer before returning or unwinding.
    struct WaveGuard<'a> {
        shared: &'a PoolShared,
        completed: bool,
    }

    impl WaveGuard<'_> {
        fn wait_and_take_panic(&mut self) -> Option<Box<dyn Any + Send + 'static>> {
            let mut state = lock_unpoisoned(&self.shared.state);
            while state.remaining_bg > 0 {
                state = wait_unpoisoned(&self.shared.wave_done, state);
            }
            state.task = None;
            state.active_bg = 0;
            self.completed = true;
            state.worker_panic.take()
        }
    }

    impl Drop for WaveGuard<'_> {
        fn drop(&mut self) {
            if !self.completed {
                drop(self.wait_and_take_panic());
            }
        }
    }

    pub(super) struct ThreadPool {
        total_threads: usize,
        dispatch_lock: Mutex<()>,
        shared: Arc<PoolShared>,
        handles: Vec<JoinHandle<()>>,
    }

    /// Move-consumed exclusive dispatch lease guaranteeing at most one active wave on the pool.
    pub(super) struct PoolLease<'a> {
        pool: &'a ThreadPool,
        _dispatch_guard: MutexGuard<'a, ()>,
    }

    impl ThreadPool {
        pub(super) fn new(total_threads: usize) -> Self {
            let total_threads = total_threads.max(1);
            let bg_workers = total_threads - 1;
            let shared = Arc::new(PoolShared {
                state: Mutex::new(WaveState {
                    generation: 0,
                    task: None,
                    active_bg: 0,
                    remaining_bg: 0,
                    worker_panic: None,
                    shutdown: false,
                }),
                work_ready: Condvar::new(),
                wave_done: Condvar::new(),
            });
            let mut handles = Vec::with_capacity(bg_workers);
            for worker_id in 1..=bg_workers {
                let worker_shared = Arc::clone(&shared);
                let handle = std::thread::Builder::new()
                    .name(format!("mires-link-worker-{worker_id}"))
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn(move || worker_loop(&worker_shared, worker_id))
                    .expect("spawn mires-link worker thread");
                handles.push(handle);
            }
            Self {
                total_threads,
                dispatch_lock: Mutex::new(()),
                shared,
                handles,
            }
        }

        pub(super) fn try_acquire(&self) -> Option<PoolLease<'_>> {
            if is_in_pool() {
                return None;
            }
            let guard = match self.dispatch_lock.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(poisoned)) => {
                    // `WaveGuard::drop` always finishes before `_dispatch_guard` drops on unwind,
                    // so `PoolShared` is guaranteed idle and clean even after a caller panic.
                    self.dispatch_lock.clear_poison();
                    poisoned.into_inner()
                }
                Err(TryLockError::WouldBlock) => return None,
            };
            Some(PoolLease {
                pool: self,
                _dispatch_guard: guard,
            })
        }
    }

    impl Drop for ThreadPool {
        fn drop(&mut self) {
            {
                let mut state = lock_unpoisoned(&self.shared.state);
                state.shutdown = true;
                state.generation = state.generation.wrapping_add(1);
            }
            self.shared.work_ready.notify_all();
            for handle in self.handles.drain(..) {
                drop(handle.join());
            }
        }
    }

    impl PoolLease<'_> {
        pub(super) fn execute<F: Fn(usize) + Sync>(self, workers: usize, task: F) {
            let active_workers = workers.min(self.pool.total_threads);
            if active_workers <= 1 {
                let _in_pool = InPoolGuard::enter();
                task(0);
                return;
            }
            let active_bg = active_workers - 1;
            // SAFETY: `wave_guard` is declared strictly after `task` and waits until every active
            // background worker finishes executing `erased` before returning or unwinding, so
            // `task` strictly outlives all background worker accesses.
            let erased = unsafe { ErasedTask::from_ref(&task) };
            let mut wave_guard = {
                let mut state = lock_unpoisoned(&self.pool.shared.state);
                state.task = Some(erased);
                state.active_bg = active_bg;
                state.remaining_bg = active_bg;
                state.worker_panic = None;
                state.generation = state.generation.wrapping_add(1);
                WaveGuard {
                    shared: &self.pool.shared,
                    completed: false,
                }
            };
            self.pool.shared.work_ready.notify_all();

            {
                let _in_pool = InPoolGuard::enter();
                task(0);
            }

            let worker_panic = wave_guard.wait_and_take_panic();
            drop(wave_guard);
            drop(self);
            if let Some(payload) = worker_panic {
                std::panic::resume_unwind(payload);
            }
        }
    }

    fn worker_loop(shared: &PoolShared, worker_id: usize) {
        IN_POOL.with(|flag| flag.set(true));
        let mut last_gen: u64 = 0;
        loop {
            let task = {
                let mut state = lock_unpoisoned(&shared.state);
                loop {
                    if state.shutdown {
                        return;
                    }
                    if state.generation != last_gen {
                        last_gen = state.generation;
                        if worker_id <= state.active_bg {
                            break state.task;
                        }
                    }
                    state = wait_unpoisoned(&shared.work_ready, state);
                }
            };

            let Some(task) = task else {
                continue;
            };

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: `WaveGuard` on the calling thread blocks until `remaining_bg == 0`,
                // which is decremented strictly after `task.run` finishes (or unwinds here).
                unsafe { task.run(worker_id) };
            }));

            let mut discarded_panic = None;
            let notify_done = {
                let mut state = lock_unpoisoned(&shared.state);
                if let Err(payload) = result {
                    if state.worker_panic.is_none() {
                        state.worker_panic = Some(payload);
                    } else {
                        discarded_panic = Some(payload);
                    }
                }
                state.remaining_bg -= 1;
                state.remaining_bg == 0
            };
            if notify_done {
                shared.wave_done.notify_one();
            }
            drop(discarded_panic);
        }
    }
}

fn global_pool() -> &'static pool::ThreadPool {
    static POOL: OnceLock<pool::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| pool::ThreadPool::new(num_threads()))
}

fn try_acquire_pool(workers: usize) -> Option<pool::PoolLease<'static>> {
    if workers <= 1 || pool::is_in_pool() {
        return None;
    }
    global_pool().try_acquire()
}

/// Applies `f` to every element of `items` in parallel using dynamic work-stealing and returns
/// results in the exact input index order.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    let workers = num_threads().min(n);
    let Some(lease) = try_acquire_pool(workers) else {
        return items.iter().map(&f).collect();
    };
    let next = AtomicUsize::new(0);
    let buckets: Vec<Mutex<Vec<(usize, R)>>> =
        (0..workers).map(|_| Mutex::new(Vec::new())).collect();
    let f = &f;
    lease.execute(workers, |worker_id| {
        let mut local = Vec::new();
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            local.push((idx, f(&items[idx])));
        }
        *buckets[worker_id]
            .lock()
            .expect("result bucket lock poisoned") = local;
    });
    let buckets = buckets
        .into_iter()
        .map(|slot| slot.into_inner().expect("result bucket lock poisoned"))
        .collect();
    reassemble(n, buckets)
}

enum OwnedChunkSlot<T, R> {
    Pending(Vec<T>),
    Claimed,
    Done(Vec<R>),
}

/// Applies `f` to every owned element of `items` in parallel using chunked dynamic work-stealing
/// and returns results in the exact input index order without cloning inputs.
pub(crate) fn map_owned<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    let workers = num_threads().min(n);
    let Some(lease) = try_acquire_pool(workers) else {
        return items.into_iter().map(&f).collect();
    };
    let n_chunks = (workers * 8).clamp(1, n);
    let base = n / n_chunks;
    let rem = n % n_chunks;
    let mut slots: Vec<Mutex<OwnedChunkSlot<T, R>>> = Vec::with_capacity(n_chunks);
    let mut iter = items.into_iter();
    for chunk_idx in 0..n_chunks {
        let len = base + usize::from(chunk_idx < rem);
        let chunk: Vec<T> = iter.by_ref().take(len).collect();
        slots.push(Mutex::new(OwnedChunkSlot::Pending(chunk)));
    }
    let next = AtomicUsize::new(0);
    let f = &f;
    lease.execute(workers, |_| loop {
        let slot_idx = next.fetch_add(1, Ordering::Relaxed);
        if slot_idx >= n_chunks {
            break;
        }
        let chunk = match std::mem::replace(
            &mut *slots[slot_idx].lock().expect("chunk slot lock poisoned"),
            OwnedChunkSlot::Claimed,
        ) {
            OwnedChunkSlot::Pending(chunk) => chunk,
            OwnedChunkSlot::Claimed | OwnedChunkSlot::Done(_) => {
                unreachable!("invariant: each chunk slot is claimed at most once");
            }
        };
        let done: Vec<R> = chunk.into_iter().map(f).collect();
        *slots[slot_idx].lock().expect("chunk slot lock poisoned") = OwnedChunkSlot::Done(done);
    });
    let mut out = Vec::with_capacity(n);
    for slot in slots {
        match slot.into_inner().expect("chunk slot lock poisoned") {
            OwnedChunkSlot::Done(chunk) => out.extend(chunk),
            OwnedChunkSlot::Pending(_) | OwnedChunkSlot::Claimed => {
                unreachable!("invariant: every chunk completes before lease.execute returns");
            }
        }
    }
    out
}

/// Applies `f` in-place to every element of `items` in parallel using scoped work-stealing over
/// disjoint mutable chunks (respecting `MIRES_THREADS`).
pub(crate) fn for_each_mut<T: Send>(items: &mut [T], f: impl Fn(&mut T) + Sync) {
    let n = items.len();
    let workers = num_threads().min(n);
    let Some(lease) = try_acquire_pool(workers) else {
        for item in items {
            f(item);
        }
        return;
    };
    let n_chunks = (workers * 8).clamp(1, n);
    let chunk_size = n.div_ceil(n_chunks).max(1);
    let slots: Vec<Mutex<Option<&mut [T]>>> = items
        .chunks_mut(chunk_size)
        .map(|chunk| Mutex::new(Some(chunk)))
        .collect();
    let next = AtomicUsize::new(0);
    let total = slots.len();
    let f = &f;
    lease.execute(workers, |_| loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        let chunk = slots[idx]
            .lock()
            .expect("chunk slot lock poisoned")
            .take()
            .expect("each chunk is claimed at most once");
        for item in chunk {
            f(item);
        }
    });
}

fn reassemble<R>(n: usize, buckets: Vec<Vec<(usize, R)>>) -> Vec<R> {
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for bucket in buckets {
        for (idx, value) in bucket {
            out[idx] = Some(value);
        }
    }
    out.into_iter()
        .map(|slot| slot.expect("every input index produced a result"))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Barrier;
    use std::time::Duration;

    use super::*;

    #[test]
    fn map_preserves_exact_order() {
        let input: Vec<usize> = (0..128).collect();
        let output = map(&input, |&x| x * x + 1);
        let expected: Vec<usize> = input.iter().map(|&x| x * x + 1).collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn map_owned_preserves_exact_order() {
        let input: Vec<String> = (0..1024).map(|i| format!("item-{i}")).collect();
        let output = map_owned(input.clone(), |s| s.len());
        let expected: Vec<usize> = input.iter().map(String::len).collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn map_owned_handles_non_clone_items_across_chunk_boundaries() {
        struct NonClone(usize);
        for len in [2, 3, 7, 17, 63, 64, 65, 257] {
            let input: Vec<NonClone> = (0..len).map(NonClone).collect();
            let output = map_owned(input, |item| item.0 * 5 + 3);
            let expected: Vec<usize> = (0..len).map(|i| i * 5 + 3).collect();
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn empty_and_singleton_inputs_work() {
        assert!(map::<i32, i32>(&[], |&x| x).is_empty());
        assert_eq!(map(&[42], |&x| x + 1), vec![43]);
        assert!(map_owned::<i32, i32>(Vec::new(), |x| x).is_empty());
        assert_eq!(map_owned(vec![42], |x| x + 1), vec![43]);

        let mut empty: Vec<i32> = Vec::new();
        for_each_mut(&mut empty, |x| *x += 1);
        assert!(empty.is_empty());

        let mut single = vec![42];
        for_each_mut(&mut single, |x| *x += 1);
        assert_eq!(single, vec![43]);
    }

    #[test]
    fn for_each_mut_updates_every_element_in_place() {
        let mut values: Vec<usize> = (0..512).collect();
        for_each_mut(&mut values, |x| *x = *x * 3 + 7);
        let expected: Vec<usize> = (0..512).map(|x| x * 3 + 7).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn nested_par_calls_do_not_deadlock() {
        let outer: Vec<usize> = (0..32).collect();
        let nested_map = map(&outer, |&row| {
            let inner: Vec<usize> = (0..16).map(|col| row * 100 + col).collect();
            let mapped = map(&inner, |&v| v + 1);
            let mut owned = map_owned(mapped, |v| v * 2);
            for_each_mut(&mut owned, |v| *v += 3);
            owned
        });
        for (row, cols) in nested_map.iter().enumerate() {
            let expected: Vec<usize> = (0..16).map(|col| (row * 100 + col + 1) * 2 + 3).collect();
            assert_eq!(cols, &expected);
        }
    }

    #[test]
    fn repeated_pool_reuse_preserves_threads_and_results() {
        let pool = pool::ThreadPool::new(4);
        let seen_threads = Mutex::new(BTreeSet::new());
        for wave in 0..40_usize {
            let active = (wave % 4) + 1;
            let counter = AtomicUsize::new(0);
            let lease = pool.try_acquire().expect("exclusive test pool lease");
            lease.execute(active, |worker_id| {
                // Verify reentrant acquisition inside a worker cleanly declines without deadlocking.
                assert!(pool.try_acquire().is_none());
                let tid = format!("{:?}", std::thread::current().id());
                seen_threads.lock().expect("tid set lock").insert(tid);
                counter.fetch_add(worker_id + 1, Ordering::Relaxed);
            });
            let expected_sum: usize = (0..active).map(|id| id + 1).sum();
            assert_eq!(counter.load(Ordering::Relaxed), expected_sum);
        }
        // Only the 1 caller thread + 3 persistent background threads should ever participate.
        assert!(seen_threads.into_inner().expect("tid set lock").len() <= 4);

        // Also stress repeated global combinator calls.
        for round in 0..25_usize {
            let input: Vec<usize> = (0..64).map(|i| i + round).collect();
            let got = map(&input, |&x| x * 2);
            let expected: Vec<usize> = input.iter().map(|&x| x * 2).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    #[should_panic(expected = "boom from worker")]
    fn map_propagates_worker_panic() {
        let input: Vec<usize> = (0..64).collect();
        let _ = map(&input, |&x| {
            assert!(x != 37, "boom from worker");
            x
        });
    }

    #[test]
    fn background_worker_panic_propagates_after_all_workers_finish_and_pool_recovers() {
        let pool = pool::ThreadPool::new(4);
        let finished = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let lease = pool.try_acquire().expect("exclusive test pool lease");
            lease.execute(4, |worker_id| {
                if worker_id == 2 {
                    panic!("background worker failure");
                }
                std::thread::sleep(Duration::from_millis(5));
                finished.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(result.is_err(), "worker panic must propagate to caller");
        // All 3 non-panicking workers (0, 1, 3) must have finished before unwind completed.
        assert_eq!(finished.load(Ordering::SeqCst), 3);

        // The pool must remain healthy and reusable for subsequent waves.
        let sum = AtomicUsize::new(0);
        let lease = pool
            .try_acquire()
            .expect("pool must recover after worker panic");
        lease.execute(4, |worker_id| {
            sum.fetch_add(worker_id + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn caller_panic_waits_for_background_workers_before_unwinding_and_pool_recovers() {
        let pool = pool::ThreadPool::new(4);
        let bg_finished = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let lease = pool.try_acquire().expect("exclusive test pool lease");
            lease.execute(4, |worker_id| {
                if worker_id == 0 {
                    panic!("worker 0 failure");
                }
                std::thread::sleep(Duration::from_millis(10));
                bg_finished.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(result.is_err(), "worker 0 panic must unwind caller");
        // `WaveGuard::drop` must join all 3 background workers before unwinding `bg_finished`.
        assert_eq!(bg_finished.load(Ordering::SeqCst), 3);

        let sum = AtomicUsize::new(0);
        let lease = pool
            .try_acquire()
            .expect("pool must clear dispatch poison and recover after caller panic");
        lease.execute(4, |worker_id| {
            sum.fetch_add(worker_id + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn concurrent_callers_decline_cleanly_without_deadlock() {
        let pool = pool::ThreadPool::new(4);
        let entered = Barrier::new(2);
        let release = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                let lease = pool.try_acquire().expect("first caller acquires pool");
                lease.execute(4, |worker_id| {
                    if worker_id == 0 {
                        entered.wait();
                        release.wait();
                    }
                });
            });
            entered.wait();
            assert!(
                pool.try_acquire().is_none(),
                "second concurrent caller must fall back instead of blocking"
            );
            release.wait();
        });
    }
}
