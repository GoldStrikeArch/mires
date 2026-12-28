//! Zero-dependency deterministic scoped work-stealing parallelism for `mires-link`.
//!
//! Respects `MIRES_THREADS=<n>` (`1` stays sequential without spawning any worker threads).
//! Reuses a single persistent worker pool (`num_threads() - 1` background threads plus calling
//! threads) with cooperative depth-ordered nested work-stealing:
//! - Idle pool workers (`depth == -1`) steal from any active frame (`depth >= 0`), preferring the
//!   deepest frames first so inner parallel work drains rapidly.
//! - A frame owner waiting for its own frame at `depth = d` helps ONLY frames with strictly
//!   greater depth (`frame.depth > d`), making wait-for cycles impossible even across arbitrary
//!   nesting and concurrent external callers.
//! - Every combinator (`map`, `map_owned`, `for_each_mut`) steals 1 item at a time via atomic
//!   index claiming so LPT-sorted workloads never pack heavy leading items onto a single chunk,
//!   and preserves exact input order and full panic/drop safety.

use std::sync::OnceLock;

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
    reason = "persistent cooperative work-stealing pool erases stack-pinned frame and closure lifetimes while FrameGuard/HelperDetachGuard guarantee every helper detaches before any frame or slice borrow ends, and per-slot guards ensure disjoint 1-item-at-a-time access with panic-safe drops"
)]
#[deny(unsafe_op_in_unsafe_fn)]
mod pool {
    use std::any::Any;
    use std::cell::Cell;
    use std::cmp::Reverse;
    use std::mem::{ManuallyDrop, MaybeUninit};
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
    use std::thread::JoinHandle;

    use super::WORKER_STACK_SIZE;

    const IDLE_DEPTH: i32 = -1;

    const SLOT_PENDING: u8 = 0;
    const SLOT_TAKEN: u8 = 1;
    const SLOT_DONE: u8 = 2;

    thread_local! {
        /// Current frame nesting depth on this thread (`-1` when outside any active frame).
        static CURRENT_DEPTH: Cell<i32> = const { Cell::new(IDLE_DEPTH) };
    }

    /// Raw pointer wrapper to a caller's stack-pinned [`WorkFrame`].
    #[derive(Clone, Copy)]
    struct FramePtr(*const WorkFrame);

    // SAFETY: `FramePtr` is only dereferenced while its entry is registered in
    // `PoolState::active_frames` (under `PoolShared::state`) or while the dereferencing thread
    // holds an incremented `helpers` count on that entry. `FrameGuard` never removes the entry or
    // returns/unwinds until `helpers == 0` under `PoolShared::state`, so the pointed-to
    // `WorkFrame` strictly outlives every helper access.
    unsafe impl Send for FramePtr {}

    /// Raw mutable pointer wrapper for disjoint per-index worker access (`0..len`).
    struct DisjointPtr<T>(*mut T);

    impl<T> DisjointPtr<T> {
        #[inline]
        fn ptr(&self) -> *mut T {
            self.0
        }
    }

    impl<T> Clone for DisjointPtr<T> {
        fn clone(&self) -> Self {
            *self
        }
    }

    impl<T> Copy for DisjointPtr<T> {}

    // SAFETY: Callers guarantee each index `0..len` is accessed by at most one thread at a time
    // and all workers join before the backing storage is read or dropped, so moving/mutating one
    // `T` per index only requires `T: Send`.
    unsafe impl<T: Send> Send for DisjointPtr<T> {}
    // SAFETY: Same disjoint per-index ownership invariant as `Send` above; no two threads ever
    // alias the same element index concurrently.
    unsafe impl<T: Send> Sync for DisjointPtr<T> {}

    struct WorkFrame {
        len: usize,
        next: AtomicUsize,
        /// Advisory mirror of `ActiveFrame::helpers`, updated under `PoolShared::state` so a
        /// waiting owner helping an unrelated deeper frame can stop early once its own frame
        /// finishes.
        helpers_count: AtomicUsize,
        panicked: AtomicBool,
        data: *const (),
        invoke: unsafe fn(*const (), usize),
        panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    }

    struct ActiveFrame {
        ptr: FramePtr,
        depth: i32,
        seq: u64,
        helpers: usize,
        closing: bool,
    }

    struct PoolState {
        active_frames: Vec<ActiveFrame>,
        next_seq: u64,
        shutdown: bool,
    }

    struct PoolShared {
        state: Mutex<PoolState>,
        wakeup: Condvar,
    }

    struct StolenFrame {
        ptr: FramePtr,
        seq: u64,
        depth: i32,
        first_idx: usize,
    }

    fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_unpoisoned<'a, T>(cvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
        cvar.wait(guard).unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    fn try_claim_item(frame: &WorkFrame) -> Option<usize> {
        if frame.panicked.load(Ordering::Relaxed) || frame.next.load(Ordering::Relaxed) >= frame.len
        {
            return None;
        }
        let idx = frame.next.fetch_add(1, Ordering::Relaxed);
        (idx < frame.len).then_some(idx)
    }

    /// Selects the highest-priority active frame strictly deeper than `min_depth`, atomically
    /// claims one item index from it, and increments `entry.helpers` before releasing the lock.
    fn pick_stealable_frame(state: &mut PoolState, min_depth: i32) -> Option<StolenFrame> {
        loop {
            let mut best_pos: Option<usize> = None;
            let mut best_key: (i32, Reverse<usize>, Reverse<u64>) =
                (i32::MIN, Reverse(usize::MAX), Reverse(u64::MAX));
            for (pos, entry) in state.active_frames.iter().enumerate() {
                if entry.closing || entry.depth <= min_depth {
                    continue;
                }
                // SAFETY: `entry` is registered in `state.active_frames` while we hold
                // `PoolShared::state`, so its owner cannot unregister or drop `WorkFrame`.
                let frame = unsafe { &*entry.ptr.0 };
                if frame.panicked.load(Ordering::Relaxed)
                    || frame.next.load(Ordering::Relaxed) >= frame.len
                {
                    continue;
                }
                let key = (entry.depth, Reverse(entry.helpers), Reverse(entry.seq));
                if best_pos.is_none() || key > best_key {
                    best_pos = Some(pos);
                    best_key = key;
                }
            }
            let pos = best_pos?;
            let entry = &mut state.active_frames[pos];
            // SAFETY: Same lock-guarded lifetime invariant as above.
            let frame = unsafe { &*entry.ptr.0 };
            if let Some(first_idx) = try_claim_item(frame) {
                entry.helpers += 1;
                frame.helpers_count.store(entry.helpers, Ordering::Relaxed);
                return Some(StolenFrame {
                    ptr: entry.ptr,
                    seq: entry.seq,
                    depth: entry.depth,
                    first_idx,
                });
            }
            // Another thread claimed the last remaining item between the pre-check and fetch_add;
            // `frame.next >= frame.len` is now true so re-scanning makes strict progress.
        }
    }

    /// RAII guard restoring `CURRENT_DEPTH` and detaching a helper from `seq` on exit or unwind.
    struct HelperDetachGuard<'a> {
        shared: &'a PoolShared,
        seq: u64,
        prev_depth: i32,
    }

    impl Drop for HelperDetachGuard<'_> {
        fn drop(&mut self) {
            CURRENT_DEPTH.with(|cell| cell.set(self.prev_depth));
            let wake = {
                let mut state = lock_unpoisoned(&self.shared.state);
                let pos = state
                    .active_frames
                    .iter()
                    .position(|entry| entry.seq == self.seq)
                    .expect("invariant: active frame remains registered while helper is attached");
                let entry = &mut state.active_frames[pos];
                entry.helpers -= 1;
                let wake = entry.helpers == 0 && entry.closing;
                // SAFETY: We still hold `PoolShared::state`, so the owner cannot observe
                // `entry.helpers == 0`, unregister `entry`, or drop `WorkFrame` yet.
                let frame = unsafe { &*entry.ptr.0 };
                frame.helpers_count.store(entry.helpers, Ordering::Relaxed);
                wake
            };
            if wake {
                self.shared.wakeup.notify_all();
            }
        }
    }

    /// Executes `stolen.first_idx` and subsequent claimed items from `stolen`, then detaches.
    fn help_frame(
        shared: &PoolShared,
        stolen: StolenFrame,
        prev_depth: i32,
        stop_when_zero: Option<&AtomicUsize>,
    ) {
        let mut discarded_panic = None;
        {
            CURRENT_DEPTH.with(|cell| cell.set(stolen.depth));
            let _detach = HelperDetachGuard {
                shared,
                seq: stolen.seq,
                prev_depth,
            };
            // SAFETY: `_detach` keeps `entry.helpers >= 1` for the entire block, guaranteeing the
            // owner's stack-pinned `WorkFrame` remains live until after `_detach` drops.
            let frame = unsafe { &*stolen.ptr.0 };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut idx = stolen.first_idx;
                loop {
                    // SAFETY: `idx < frame.len` was uniquely claimed by `try_claim_item` and
                    // `frame` stays live while `_detach` is held.
                    unsafe { (frame.invoke)(frame.data, idx) };
                    if stop_when_zero.is_some_and(|c| c.load(Ordering::Relaxed) == 0) {
                        break;
                    }
                    match try_claim_item(frame) {
                        Some(next_idx) => idx = next_idx,
                        None => break,
                    }
                }
            }));
            if let Err(payload) = result {
                frame.panicked.store(true, Ordering::Relaxed);
                let mut slot = lock_unpoisoned(&frame.panic);
                if slot.is_none() {
                    *slot = Some(payload);
                } else {
                    discarded_panic = Some(payload);
                }
            }
        }
        // Drop any secondary panic payload strictly after releasing all locks and detaching.
        drop(discarded_panic);
    }

    /// Ensures the owner always marks its frame closing, waits for every attached helper to detach
    /// (cooperatively helping strictly deeper frames while waiting), removes the frame from
    /// `active_frames`, and restores `CURRENT_DEPTH` before `WorkFrame` can drop.
    struct FrameGuard<'a> {
        shared: &'a PoolShared,
        seq: u64,
        depth: i32,
        prev_depth: i32,
        completed: bool,
    }

    impl FrameGuard<'_> {
        fn wait_and_remove(&mut self, frame: &WorkFrame, allow_help: bool) {
            let mut state = lock_unpoisoned(&self.shared.state);
            loop {
                let pos = state
                    .active_frames
                    .iter()
                    .position(|entry| entry.seq == self.seq)
                    .expect("invariant: owner frame remains registered until removed by owner");
                state.active_frames[pos].closing = true;
                if state.active_frames[pos].helpers == 0 {
                    state.active_frames.swap_remove(pos);
                    drop(state);
                    CURRENT_DEPTH.with(|cell| cell.set(self.prev_depth));
                    self.completed = true;
                    return;
                }
                if allow_help {
                    if let Some(stolen) = pick_stealable_frame(&mut state, self.depth) {
                        drop(state);
                        help_frame(self.shared, stolen, self.depth, Some(&frame.helpers_count));
                        state = lock_unpoisoned(&self.shared.state);
                        continue;
                    }
                }
                state = wait_unpoisoned(&self.shared.wakeup, state);
            }
        }
    }

    impl Drop for FrameGuard<'_> {
        fn drop(&mut self) {
            if !self.completed {
                let mut state = lock_unpoisoned(&self.shared.state);
                loop {
                    let pos = state
                        .active_frames
                        .iter()
                        .position(|entry| entry.seq == self.seq)
                        .expect("invariant: owner frame remains registered until FrameGuard drops");
                    state.active_frames[pos].closing = true;
                    if state.active_frames[pos].helpers == 0 {
                        state.active_frames.swap_remove(pos);
                        break;
                    }
                    state = wait_unpoisoned(&self.shared.wakeup, state);
                }
                CURRENT_DEPTH.with(|cell| cell.set(self.prev_depth));
                self.completed = true;
            }
        }
    }

    fn worker_loop(shared: &PoolShared) {
        CURRENT_DEPTH.with(|cell| cell.set(IDLE_DEPTH));
        loop {
            let stolen = {
                let mut state = lock_unpoisoned(&shared.state);
                loop {
                    if let Some(stolen) = pick_stealable_frame(&mut state, IDLE_DEPTH) {
                        break stolen;
                    }
                    if state.shutdown {
                        return;
                    }
                    state = wait_unpoisoned(&shared.wakeup, state);
                }
            };
            help_frame(shared, stolen, IDLE_DEPTH, None);
        }
    }

    /// Panic-safe output buffer guard for [`ThreadPool::map`].
    struct MapOutputGuard<R> {
        buf: Vec<MaybeUninit<R>>,
        written: Box<[AtomicBool]>,
        armed: bool,
    }

    impl<R> MapOutputGuard<R> {
        fn new(n: usize) -> Self {
            let mut buf = Vec::with_capacity(n);
            buf.resize_with(n, MaybeUninit::uninit);
            let written: Box<[AtomicBool]> = (0..n).map(|_| AtomicBool::new(false)).collect();
            Self {
                buf,
                written,
                armed: true,
            }
        }

        fn into_vec(mut self) -> Vec<R> {
            debug_assert!(self.written.iter_mut().all(|w| *w.get_mut()));
            self.armed = false;
            let mut buf = ManuallyDrop::new(std::mem::take(&mut self.buf));
            let ptr = buf.as_mut_ptr().cast::<R>();
            let len = buf.len();
            let cap = buf.capacity();
            // SAFETY: Every index `0..len` completed without panic and wrote a valid `R` into
            // `buf`. `MaybeUninit<R>` is `#[repr(transparent)]` with identical layout to `R`, and
            // `ManuallyDrop` transfers ownership of the allocation into the returned `Vec<R>`.
            unsafe { Vec::from_raw_parts(ptr, len, cap) }
        }
    }

    impl<R> Drop for MapOutputGuard<R> {
        fn drop(&mut self) {
            if self.armed {
                for (slot, flag) in self.buf.iter_mut().zip(self.written.iter_mut()) {
                    if *flag.get_mut() {
                        *flag.get_mut() = false;
                        // SAFETY: `*flag` was set true only after writing a valid `R` into `slot`,
                        // and `FrameGuard` joined all workers before `self` is dropped.
                        unsafe { slot.assume_init_drop() };
                    }
                }
            }
        }
    }

    /// Panic-safe input/output slot guard for [`ThreadPool::map_owned`].
    struct MapOwnedGuard<T, R> {
        in_buf: Vec<MaybeUninit<T>>,
        out_buf: Vec<MaybeUninit<R>>,
        states: Box<[AtomicU8]>,
        armed: bool,
    }

    impl<T, R> MapOwnedGuard<T, R> {
        fn new(items: Vec<T>) -> Self {
            let n = items.len();
            // Allocate output and state buffers BEFORE taking ownership of `items`' raw parts so
            // any allocation panic drops `items` normally.
            let mut out_buf = Vec::with_capacity(n);
            out_buf.resize_with(n, MaybeUninit::uninit);
            let states: Box<[AtomicU8]> = (0..n).map(|_| AtomicU8::new(SLOT_PENDING)).collect();

            let mut items = ManuallyDrop::new(items);
            let ptr = items.as_mut_ptr().cast::<MaybeUninit<T>>();
            let len = items.len();
            let cap = items.capacity();
            // SAFETY: `MaybeUninit<T>` is `#[repr(transparent)]` with identical layout to `T`;
            // `ManuallyDrop` transfers ownership of `items`' allocation into `in_buf`, and every
            // element starts initialized with state `SLOT_PENDING`.
            let in_buf = unsafe { Vec::from_raw_parts(ptr, len, cap) };

            Self {
                in_buf,
                out_buf,
                states,
                armed: true,
            }
        }

        fn into_vec(mut self) -> Vec<R> {
            debug_assert!(self.states.iter_mut().all(|s| *s.get_mut() == SLOT_DONE));
            self.armed = false;
            let mut out_buf = ManuallyDrop::new(std::mem::take(&mut self.out_buf));
            let ptr = out_buf.as_mut_ptr().cast::<R>();
            let len = out_buf.len();
            let cap = out_buf.capacity();
            // SAFETY: Every index `0..len` completed without panic, moving out every `in_buf[idx]`
            // and initializing every `out_buf[idx]`. `MaybeUninit<R>` is `#[repr(transparent)]`,
            // and `ManuallyDrop` transfers ownership into the returned `Vec<R>`. `in_buf` drops as
            // `Vec<MaybeUninit<T>>`, freeing only the moved-from buffer.
            unsafe { Vec::from_raw_parts(ptr, len, cap) }
        }
    }

    impl<T, R> Drop for MapOwnedGuard<T, R> {
        fn drop(&mut self) {
            if self.armed {
                for ((in_slot, out_slot), state) in self
                    .in_buf
                    .iter_mut()
                    .zip(self.out_buf.iter_mut())
                    .zip(self.states.iter_mut())
                {
                    let st = std::mem::replace(state.get_mut(), SLOT_TAKEN);
                    match st {
                        SLOT_PENDING => {
                            // SAFETY: No worker ever claimed this slot, so `in_slot` still holds
                            // an initialized `T`, and all workers have already joined.
                            unsafe { in_slot.assume_init_drop() };
                        }
                        SLOT_TAKEN => {
                            // The claiming worker took ownership of `T` onto its stack (dropping
                            // it during unwind) and never wrote `out_slot`.
                        }
                        SLOT_DONE => {
                            // SAFETY: The claiming worker wrote a valid `R` into `out_slot`, and
                            // all workers have already joined.
                            unsafe { out_slot.assume_init_drop() };
                        }
                        _ => unreachable!("invariant: MapOwnedGuard slot state is 0, 1, or 2"),
                    }
                }
            }
        }
    }

    pub(super) struct ThreadPool {
        total_threads: usize,
        shared: Arc<PoolShared>,
        handles: Vec<JoinHandle<()>>,
    }

    impl ThreadPool {
        pub(super) fn new(total_threads: usize) -> Self {
            let total_threads = total_threads.max(1);
            let bg_workers = total_threads - 1;
            let shared = Arc::new(PoolShared {
                state: Mutex::new(PoolState {
                    active_frames: Vec::new(),
                    next_seq: 0,
                    shutdown: false,
                }),
                wakeup: Condvar::new(),
            });
            let mut handles = Vec::with_capacity(bg_workers);
            for worker_id in 1..=bg_workers {
                let worker_shared = Arc::clone(&shared);
                let handle = std::thread::Builder::new()
                    .name(format!("mires-link-worker-{worker_id}"))
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn(move || worker_loop(&worker_shared))
                    .expect("spawn mires-link worker thread");
                handles.push(handle);
            }
            Self {
                total_threads,
                shared,
                handles,
            }
        }

        /// Executes `task(idx)` for every `idx` in `0..len` using 1-item-at-a-time atomic
        /// stealing and depth-ordered cooperative nested work-stealing.
        ///
        /// Guarantees every `idx` in `0..len` is invoked at most once, all participating threads
        /// finish before this function returns or unwinds, and on panic the first captured panic
        /// payload is propagated cleanly.
        pub(super) fn execute_indexed<F: Fn(usize) + Sync>(&self, len: usize, task: F) {
            if len == 0 {
                return;
            }
            if len == 1 || self.total_threads <= 1 {
                for idx in 0..len {
                    task(idx);
                }
                return;
            }

            unsafe fn invoke_task<F: Fn(usize) + Sync>(data: *const (), idx: usize) {
                // SAFETY: `execute_indexed` keeps `task` alive and immutably borrowed on its stack
                // until `FrameGuard` removes the frame and joins every helper, and `F: Sync`
                // allows concurrent shared references across threads.
                let task = unsafe { &*data.cast::<F>() };
                task(idx);
            }

            let prev_depth = CURRENT_DEPTH.with(Cell::get);
            let my_depth = prev_depth + 1;
            let frame = WorkFrame {
                len,
                next: AtomicUsize::new(0),
                helpers_count: AtomicUsize::new(0),
                panicked: AtomicBool::new(false),
                data: std::ptr::from_ref(&task).cast::<()>(),
                invoke: invoke_task::<F>,
                panic: Mutex::new(None),
            };
            let seq = {
                let mut state = lock_unpoisoned(&self.shared.state);
                let seq = state.next_seq;
                state.next_seq = seq.wrapping_add(1);
                state.active_frames.push(ActiveFrame {
                    ptr: FramePtr(std::ptr::from_ref(&frame)),
                    depth: my_depth,
                    seq,
                    helpers: 0,
                    closing: false,
                });
                seq
            };
            CURRENT_DEPTH.with(|cell| cell.set(my_depth));
            let mut guard = FrameGuard {
                shared: &self.shared,
                seq,
                depth: my_depth,
                prev_depth,
                completed: false,
            };
            self.shared.wakeup.notify_all();

            let owner_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while let Some(idx) = try_claim_item(&frame) {
                    // SAFETY: `frame` is live on this stack, `idx < frame.len` was uniquely
                    // claimed, and `task` stays immutably borrowed throughout `execute_indexed`.
                    unsafe { (frame.invoke)(frame.data, idx) };
                }
            }))
            .err();
            if owner_panic.is_some() {
                frame.panicked.store(true, Ordering::Relaxed);
            }

            guard.wait_and_remove(&frame, owner_panic.is_none());
            drop(guard);

            let worker_panic = frame
                .panic
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(payload) = owner_panic.or(worker_panic) {
                std::panic::resume_unwind(payload);
            }
        }

        pub(super) fn map<T: Sync, R: Send>(
            &self,
            items: &[T],
            f: impl Fn(&T) -> R + Sync,
        ) -> Vec<R> {
            let n = items.len();
            if n <= 1 || self.total_threads <= 1 {
                return items.iter().map(f).collect();
            }
            let mut guard = MapOutputGuard::new(n);
            let out_ptr = DisjointPtr(guard.buf.as_mut_ptr());
            let written: &[AtomicBool] = &guard.written;
            let f = &f;
            self.execute_indexed(n, |idx| {
                let val = f(&items[idx]);
                // SAFETY: `execute_indexed` invokes each `idx` in `0..n` at most once, so no
                // sibling thread accesses `out_ptr.ptr().add(idx)`. `guard` stays untouched until
                // `execute_indexed` joins every worker.
                unsafe { out_ptr.ptr().add(idx).write(MaybeUninit::new(val)) };
                written[idx].store(true, Ordering::Relaxed);
            });
            guard.into_vec()
        }

        pub(super) fn map_owned<T: Send, R: Send>(
            &self,
            items: Vec<T>,
            f: impl Fn(T) -> R + Sync,
        ) -> Vec<R> {
            let n = items.len();
            if n <= 1 || self.total_threads <= 1 {
                return items.into_iter().map(f).collect();
            }
            let mut guard = MapOwnedGuard::new(items);
            let in_ptr = DisjointPtr(guard.in_buf.as_mut_ptr());
            let out_ptr = DisjointPtr(guard.out_buf.as_mut_ptr());
            let states: &[AtomicU8] = &guard.states;
            let f = &f;
            self.execute_indexed(n, |idx| {
                states[idx].store(SLOT_TAKEN, Ordering::Relaxed);
                // SAFETY: `execute_indexed` invokes each `idx` in `0..n` at most once;
                // `in_buf[idx]` holds an initialized `T`, and `SLOT_TAKEN` prevents
                // `MapOwnedGuard::drop` from double-dropping it if `f(item)` panics.
                let item = unsafe { in_ptr.ptr().add(idx).read().assume_init() };
                let res = f(item);
                // SAFETY: `idx` is uniquely owned by this invocation, so `out_ptr.ptr().add(idx)`
                // has exclusive write access.
                unsafe { out_ptr.ptr().add(idx).write(MaybeUninit::new(res)) };
                states[idx].store(SLOT_DONE, Ordering::Relaxed);
            });
            guard.into_vec()
        }

        pub(super) fn for_each_mut<T: Send>(&self, items: &mut [T], f: impl Fn(&mut T) + Sync) {
            let n = items.len();
            if n <= 1 || self.total_threads <= 1 {
                for item in items {
                    f(item);
                }
                return;
            }
            let base_ptr = DisjointPtr(items.as_mut_ptr());
            let f = &f;
            self.execute_indexed(n, |idx| {
                // SAFETY: `execute_indexed` invokes each `idx` in `0..n` at most once and joins
                // all workers before returning or unwinding, giving exclusive `&mut T` access to
                // `items[idx]` while `items` is otherwise untouched.
                let item = unsafe { &mut *base_ptr.ptr().add(idx) };
                f(item);
            });
        }
    }

    impl Drop for ThreadPool {
        fn drop(&mut self) {
            {
                let mut state = lock_unpoisoned(&self.shared.state);
                state.shutdown = true;
            }
            self.shared.wakeup.notify_all();
            for handle in self.handles.drain(..) {
                drop(handle.join());
            }
        }
    }
}

fn global_pool() -> &'static pool::ThreadPool {
    static POOL: OnceLock<pool::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| pool::ThreadPool::new(num_threads()))
}

/// Applies `f` to every element of `items` in parallel using 1-item-at-a-time atomic work-stealing
/// (with cooperative nested stealing) and returns results in the exact input index order.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    if items.len() <= 1 || num_threads() <= 1 {
        return items.iter().map(f).collect();
    }
    global_pool().map(items, f)
}

/// Applies `f` to every owned element of `items` in parallel using 1-item-at-a-time atomic
/// work-stealing (with cooperative nested stealing) and returns results in the exact input index
/// order without cloning inputs.
pub(crate) fn map_owned<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    if items.len() <= 1 || num_threads() <= 1 {
        return items.into_iter().map(f).collect();
    }
    global_pool().map_owned(items, f)
}

/// Applies `f` in-place to every element of `items` in parallel using 1-item-at-a-time atomic
/// work-stealing (with cooperative nested stealing, respecting `MIRES_THREADS`).
pub(crate) fn for_each_mut<T: Send>(items: &mut [T], f: impl Fn(&mut T) + Sync) {
    if items.len() <= 1 || num_threads() <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    global_pool().for_each_mut(items, f);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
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
    fn map_owned_handles_non_clone_items_across_sizes() {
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
    fn nested_two_and_three_level_stealing_runs_concurrently_with_exact_order() {
        let pool = pool::ThreadPool::new(4);

        // 2-level nesting: outer has 2 items; item 0 runs an inner parallel map whose items
        // synchronize via an active-count barrier check to prove multiple pool threads execute
        // inner items concurrently.
        let inner_tids = Mutex::new(BTreeSet::new());
        let active_inner = AtomicUsize::new(0);
        let max_inner_concurrency = AtomicUsize::new(0);
        let outer_two: Vec<usize> = (0..2).collect();
        let two_level = pool.map(&outer_two, |&row| {
            if row == 0 {
                let inner: Vec<usize> = (0..16).collect();
                pool.map(&inner, |&col| {
                    let cur = active_inner.fetch_add(1, Ordering::SeqCst) + 1;
                    max_inner_concurrency.fetch_max(cur, Ordering::SeqCst);
                    inner_tids
                        .lock()
                        .expect("tid set lock")
                        .insert(format!("{:?}", std::thread::current().id()));
                    std::thread::sleep(Duration::from_millis(8));
                    active_inner.fetch_sub(1, Ordering::SeqCst);
                    row * 100 + col * 3 + 1
                })
            } else {
                vec![999]
            }
        });
        assert_eq!(
            two_level[0],
            (0..16).map(|col| col * 3 + 1).collect::<Vec<_>>()
        );
        assert_eq!(two_level[1], vec![999]);
        assert!(
            max_inner_concurrency.load(Ordering::SeqCst) >= 2,
            "expected nested depth-1 map to run concurrently across multiple threads"
        );
        assert!(
            inner_tids.into_inner().expect("tid set lock").len() >= 2,
            "expected >= 2 distinct threads to participate in nested depth-1 map"
        );

        // 3-level nesting: depth 0 -> depth 1 -> depth 2.
        let d2_tids = Mutex::new(BTreeSet::new());
        let d2_active = AtomicUsize::new(0);
        let d2_max = AtomicUsize::new(0);
        let d0: Vec<usize> = (0..2).collect();
        let three_level = pool.map(&d0, |&i| {
            let d1: Vec<usize> = (0..2).collect();
            pool.map(&d1, |&j| {
                let d2: Vec<usize> = (0..8).collect();
                pool.map(&d2, |&k| {
                    let cur = d2_active.fetch_add(1, Ordering::SeqCst) + 1;
                    d2_max.fetch_max(cur, Ordering::SeqCst);
                    d2_tids
                        .lock()
                        .expect("d2 tid lock")
                        .insert(format!("{:?}", std::thread::current().id()));
                    std::thread::sleep(Duration::from_millis(5));
                    d2_active.fetch_sub(1, Ordering::SeqCst);
                    i * 100 + j * 10 + k
                })
            })
        });
        for (i, mid) in three_level.iter().enumerate() {
            for (j, leaf) in mid.iter().enumerate() {
                let expected: Vec<usize> = (0..8).map(|k| i * 100 + j * 10 + k).collect();
                assert_eq!(leaf, &expected);
            }
        }
        assert!(
            d2_max.load(Ordering::SeqCst) >= 2,
            "expected depth-2 nested map to run concurrently across multiple threads"
        );
        assert!(
            d2_tids.into_inner().expect("d2 tid lock").len() >= 2,
            "expected >= 2 distinct threads in depth-2 nested map"
        );
    }

    #[test]
    fn map_owned_and_for_each_mut_steal_single_items_not_contiguous_chunks() {
        let pool = pool::ThreadPool::new(4);

        // With 1-item stealing, leading heavy items 0 and 1 run concurrently on distinct threads
        // (contiguous chunking would pack items 0 and 1 into chunk 0 on a single worker).
        let owned_barrier = Barrier::new(2);
        let items: Vec<usize> = (0..64).collect();
        let out = pool.map_owned(items, |x| {
            if x < 2 {
                owned_barrier.wait();
            }
            x * 2 + 1
        });
        assert_eq!(out, (0..64).map(|x| x * 2 + 1).collect::<Vec<_>>());

        let mut_barrier = Barrier::new(2);
        let mut values: Vec<usize> = (0..64).collect();
        pool.for_each_mut(&mut values, |x| {
            if *x < 2 {
                mut_barrier.wait();
            }
            *x = *x * 3 + 5;
        });
        assert_eq!(values, (0..64).map(|x| x * 3 + 5).collect::<Vec<_>>());
    }

    #[test]
    fn map_owned_panic_drops_every_input_and_output_exactly_once() {
        struct TrackedInput {
            id: usize,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedInput {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct TrackedOutput {
            _id: usize,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedOutput {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let pool = pool::ThreadPool::new(4);
        for panic_at in [0usize, 1, 17, 63] {
            let n = 64usize;
            let in_drops = Arc::new(AtomicUsize::new(0));
            let out_created = Arc::new(AtomicUsize::new(0));
            let out_drops = Arc::new(AtomicUsize::new(0));
            let inputs: Vec<TrackedInput> = (0..n)
                .map(|id| TrackedInput {
                    id,
                    drops: Arc::clone(&in_drops),
                })
                .collect();

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = pool.map_owned(inputs, |item| {
                    let id = item.id;
                    if id == panic_at {
                        panic!("map_owned boom at {panic_at}");
                    }
                    if id % 4 == 0 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    drop(item);
                    out_created.fetch_add(1, Ordering::SeqCst);
                    TrackedOutput {
                        _id: id,
                        drops: Arc::clone(&out_drops),
                    }
                });
            }));
            assert!(res.is_err(), "panic at {panic_at} must propagate");
            assert_eq!(
                in_drops.load(Ordering::SeqCst),
                n,
                "every input item must be dropped exactly once (panic_at={panic_at})"
            );
            assert_eq!(
                out_drops.load(Ordering::SeqCst),
                out_created.load(Ordering::SeqCst),
                "every constructed output item must be dropped exactly once (panic_at={panic_at})"
            );
        }

        // Pool must remain healthy after panics.
        let recovered = pool.map_owned((0..32).collect::<Vec<_>>(), |x| x + 1);
        assert_eq!(recovered, (1..=32).collect::<Vec<_>>());
    }

    #[test]
    fn for_each_mut_panic_joins_workers_and_recovers() {
        let pool = pool::ThreadPool::new(4);
        let completed_slow = AtomicUsize::new(0);
        let mut values: Vec<usize> = (0..32).collect();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.for_each_mut(&mut values, |x| {
                if *x == 1 {
                    std::thread::sleep(Duration::from_millis(2));
                    panic!("for_each_mut boom");
                }
                if *x == 0 {
                    std::thread::sleep(Duration::from_millis(10));
                    *x = 777;
                    completed_slow.fetch_add(1, Ordering::SeqCst);
                } else {
                    *x += 100;
                }
            });
        }));
        assert!(res.is_err(), "for_each_mut panic must propagate");
        assert_eq!(
            completed_slow.load(Ordering::SeqCst),
            1,
            "in-flight slow worker must finish before for_each_mut unwinds"
        );
        assert_eq!(values[0], 777);

        let mut after: Vec<usize> = (0..16).collect();
        pool.for_each_mut(&mut after, |x| *x *= 2);
        assert_eq!(after, (0..16).map(|x| x * 2).collect::<Vec<_>>());
    }

    #[test]
    fn repeated_pool_reuse_preserves_threads_and_results() {
        let pool = pool::ThreadPool::new(4);
        let seen_threads = Mutex::new(BTreeSet::new());
        for wave in 0..40_usize {
            let count = (wave % 16) + 1;
            let counter = AtomicUsize::new(0);
            pool.execute_indexed(count, |idx| {
                let tid = format!("{:?}", std::thread::current().id());
                seen_threads.lock().expect("tid set lock").insert(tid);
                counter.fetch_add(idx + 1, Ordering::Relaxed);
            });
            let expected_sum: usize = (0..count).map(|id| id + 1).sum();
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
    fn map_owned_zst_and_panic_drop_accounting() {
        static ZST_IN_DROPS: AtomicUsize = AtomicUsize::new(0);
        static ZST_OUT_DROPS: AtomicUsize = AtomicUsize::new(0);

        struct ZstIn;
        impl Drop for ZstIn {
            fn drop(&mut self) {
                ZST_IN_DROPS.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct ZstOut;
        impl Drop for ZstOut {
            fn drop(&mut self) {
                ZST_OUT_DROPS.fetch_add(1, Ordering::SeqCst);
            }
        }

        let pool = pool::ThreadPool::new(4);
        let n = 32usize;

        // Happy path: all inputs consumed, all outputs returned and then dropped.
        ZST_IN_DROPS.store(0, Ordering::SeqCst);
        ZST_OUT_DROPS.store(0, Ordering::SeqCst);
        let outs = pool.map_owned((0..n).map(|_| ZstIn).collect(), |z| {
            drop(z);
            ZstOut
        });
        assert_eq!(outs.len(), n);
        assert_eq!(ZST_IN_DROPS.load(Ordering::SeqCst), n);
        assert_eq!(ZST_OUT_DROPS.load(Ordering::SeqCst), 0);
        drop(outs);
        assert_eq!(ZST_OUT_DROPS.load(Ordering::SeqCst), n);

        // Panic path: every ZST input and every constructed ZST output is dropped exactly once.
        ZST_IN_DROPS.store(0, Ordering::SeqCst);
        ZST_OUT_DROPS.store(0, Ordering::SeqCst);
        let seen = AtomicUsize::new(0);
        let created = AtomicUsize::new(0);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.map_owned((0..n).map(|_| ZstIn).collect(), |z| {
                let k = seen.fetch_add(1, Ordering::SeqCst);
                if k == 5 {
                    panic!("zst boom");
                }
                drop(z);
                created.fetch_add(1, Ordering::SeqCst);
                ZstOut
            });
        }));
        assert!(res.is_err());
        assert_eq!(ZST_IN_DROPS.load(Ordering::SeqCst), n);
        assert_eq!(
            ZST_OUT_DROPS.load(Ordering::SeqCst),
            created.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn background_worker_panic_propagates_after_all_workers_finish_and_pool_recovers() {
        let pool = pool::ThreadPool::new(4);
        let caller_tid = std::thread::current().id();
        let started = Barrier::new(4);
        let bg_panicked = std::sync::atomic::AtomicBool::new(false);
        let finished = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute_indexed(4, |_idx| {
                started.wait();
                if std::thread::current().id() != caller_tid
                    && !bg_panicked.swap(true, Ordering::SeqCst)
                {
                    panic!("background worker failure");
                }
                std::thread::sleep(Duration::from_millis(8));
                finished.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(result.is_err(), "worker panic must propagate to caller");
        // All 3 non-panicking workers must have finished before unwind completed.
        assert_eq!(finished.load(Ordering::SeqCst), 3);

        // The pool must remain healthy and reusable for subsequent waves.
        let sum = AtomicUsize::new(0);
        pool.execute_indexed(4, |idx| {
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn caller_panic_waits_for_background_workers_before_unwinding_and_pool_recovers() {
        let pool = pool::ThreadPool::new(4);
        let caller_tid = std::thread::current().id();
        let started = Barrier::new(4);
        let bg_finished = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute_indexed(4, |_idx| {
                started.wait();
                if std::thread::current().id() == caller_tid {
                    panic!("caller worker failure");
                }
                std::thread::sleep(Duration::from_millis(10));
                bg_finished.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(result.is_err(), "caller panic must unwind caller");
        // `FrameGuard` must join all 3 sibling workers before unwinding `bg_finished`.
        assert_eq!(bg_finished.load(Ordering::SeqCst), 3);

        let sum = AtomicUsize::new(0);
        pool.execute_indexed(4, |idx| {
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn nested_panic_propagates_cleanly_and_pool_recovers() {
        let pool = pool::ThreadPool::new(4);
        let outer: Vec<usize> = (0..2).collect();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.map(&outer, |&row| {
                let inner: Vec<usize> = (0..16).collect();
                pool.map(&inner, |&col| {
                    if row == 1 && col == 7 {
                        panic!("nested depth-1 boom");
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    row * 100 + col
                })
            });
        }));
        assert!(res.is_err(), "nested panic must propagate to outer caller");

        let ok = pool.map(&[1usize, 2, 3, 4], |&x| x * 10);
        assert_eq!(ok, vec![10, 20, 30, 40]);
    }

    #[test]
    fn waiting_owner_cooperatively_helps_strictly_deeper_frame() {
        // With exactly 2 threads (caller T0 + 1 bg worker T1), once both enter outer depth-0
        // items and T0 finishes first, T0 is waiting in `FrameGuard::wait_and_remove`. The ONLY
        // thread that can unblock T1's depth-1 inner barrier is T0 cooperatively stealing a
        // strictly deeper frame (`depth 1 > depth 0`).
        let pool = pool::ThreadPool::new(2);
        let caller_tid = std::thread::current().id();
        let outer_started = Barrier::new(2);
        let inner_both = Barrier::new(2);
        let caller_helped = AtomicUsize::new(0);

        let outer = [0usize, 1];
        let results = pool.map(&outer, |&slot| {
            outer_started.wait();
            if std::thread::current().id() == caller_tid {
                return vec![slot];
            }
            let inner: Vec<usize> = (0..8).collect();
            pool.map(&inner, |&k| {
                if k < 2 {
                    inner_both.wait();
                }
                if std::thread::current().id() == caller_tid {
                    caller_helped.fetch_add(1, Ordering::SeqCst);
                }
                slot * 100 + k
            })
        });

        assert!(
            caller_helped.load(Ordering::SeqCst) >= 1,
            "waiting depth-0 owner must cooperatively help depth-1 frame"
        );
        // Exactly one outer slot ran on T0 (len 1) and the other ran on T1 (len 8).
        let mut lens: Vec<usize> = results.iter().map(Vec::len).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![1, 8]);
        for (slot, vec) in results.iter().enumerate() {
            if vec.len() == 1 {
                assert_eq!(vec, &vec![slot]);
            } else {
                let expected: Vec<usize> = (0..8).map(|k| slot * 100 + k).collect();
                assert_eq!(vec, &expected);
            }
        }
    }

    #[test]
    fn concurrent_external_callers_succeed_without_deadlock() {
        let pool = pool::ThreadPool::new(4);
        let start = Barrier::new(3);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for caller_id in 0..3_usize {
                let pool_ref = &pool;
                let start_ref = &start;
                handles.push(s.spawn(move || {
                    start_ref.wait();
                    for round in 0..8_usize {
                        let outer: Vec<usize> =
                            (0..8).map(|i| caller_id * 1000 + round * 10 + i).collect();
                        let got = pool_ref.map(&outer, |&v| {
                            let inner: Vec<usize> = (0..6).map(|k| v * 10 + k).collect();
                            let mapped = pool_ref.map(&inner, |&x| x + 1);
                            let mut owned = pool_ref.map_owned(mapped, |x| x * 2);
                            pool_ref.for_each_mut(&mut owned, |x| *x += 3);
                            owned
                        });
                        for (idx, &v) in outer.iter().enumerate() {
                            let expected: Vec<usize> =
                                (0..6).map(|k| (v * 10 + k + 1) * 2 + 3).collect();
                            assert_eq!(got[idx], expected);
                        }
                    }
                }));
            }
            for handle in handles {
                handle
                    .join()
                    .expect("concurrent external caller must not panic");
            }
        });
    }
}
