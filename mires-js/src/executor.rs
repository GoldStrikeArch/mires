//! A single-threaded executor for host-driven local futures.

use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::{Cell, RefCell};
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use crate::{local_waker, microtask, JsFn, JsValue};

/// Whether [`spawn_local_scoped`] runs the future's first poll synchronously or defers it to a
/// microtask.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InitialPoll {
    /// Poll the future synchronously when spawned, matching a JavaScript `async` function.
    #[default]
    Sync,
    /// Defer the first poll to a queued microtask.
    Microtask,
}

impl InitialPoll {
    /// Returns `true` when the initial poll is deferred to a microtask.
    #[must_use]
    pub const fn is_deferred(self) -> bool {
        matches!(self, Self::Microtask)
    }
}

/// Reactive framework owner hooks paired for [`SpawnScope`] construction.
///
/// Groups the coupled `owner`, `run_with_owner`, and optional `on_cleanup` hooks so callers can
/// build a [`SpawnScope`] with an explicit [`InitialPoll`] instead of raw boolean flags.
#[derive(Clone, Copy)]
pub struct ReactiveOwner {
    /// Opaque reactive owner handle (for example, the value returned by SolidJS `getOwner()`).
    pub owner: JsValue,
    /// Restores `owner` while invoking a zero-argument callback (for example, SolidJS
    /// `runWithOwner`).
    pub run_with_owner: JsFn<(JsValue, JsFn<(), ()>), ()>,
    /// Optional disposal registration hook (for example, SolidJS `onCleanup`).
    pub on_cleanup: Option<JsFn<(JsFn<(), ()>,), ()>>,
}

impl ReactiveOwner {
    /// Creates a [`ReactiveOwner`] with no cleanup hook.
    #[must_use]
    pub const fn new(owner: JsValue, run_with_owner: JsFn<(JsValue, JsFn<(), ()>), ()>) -> Self {
        Self {
            owner,
            run_with_owner,
            on_cleanup: None,
        }
    }

    /// Attaches a disposal hook (`onCleanup`) to cancel and drop spawned futures when the reactive
    /// owner disposes.
    #[must_use]
    pub const fn with_cleanup(mut self, on_cleanup: JsFn<(JsFn<(), ()>,), ()>) -> Self {
        self.on_cleanup = Some(on_cleanup);
        self
    }

    /// Converts these owner hooks into a [`SpawnScope`] with the chosen [`InitialPoll`] policy.
    #[must_use]
    pub const fn into_scope(self, initial_poll: InitialPoll) -> SpawnScope {
        SpawnScope {
            owner: self.owner,
            run_with_owner: self.run_with_owner,
            on_cleanup: self.on_cleanup,
            defer: initial_poll.is_deferred(),
        }
    }
}

/// Execution scope hooks for [`spawn_local_scoped`], enabling reactive frameworks
/// (such as SolidJS `getOwner`/`runWithOwner`/`onCleanup`) to preserve owner context
/// across `.await` points and automatically cancel/drop the future on scope disposal.
#[derive(Clone, Copy)]
pub struct SpawnScope {
    /// Opaque reactive owner handle (for example, the value returned by SolidJS `getOwner()`).
    pub owner: JsValue,
    /// Restores `owner` while invoking a zero-argument callback (for example, SolidJS
    /// `runWithOwner`).
    pub run_with_owner: JsFn<(JsValue, JsFn<(), ()>), ()>,
    /// Optional disposal registration hook (for example, SolidJS `onCleanup`). When `Some` and
    /// `owner` is neither `null` nor `undefined`, the spawned future is cancelled and dropped on
    /// scope disposal.
    pub on_cleanup: Option<JsFn<(JsFn<(), ()>,), ()>>,
    /// When `true`, defers the initial poll to a microtask instead of polling synchronously.
    pub defer: bool,
}

impl SpawnScope {
    /// Constructs a [`SpawnScope`] from a [`ReactiveOwner`] and an explicit [`InitialPoll`] mode.
    #[must_use]
    pub const fn from_owner(owner: ReactiveOwner, initial_poll: InitialPoll) -> Self {
        owner.into_scope(initial_poll)
    }

    /// Returns the configured [`InitialPoll`] scheduling mode.
    #[must_use]
    pub const fn initial_poll(&self) -> InitialPoll {
        if self.defer {
            InitialPoll::Microtask
        } else {
            InitialPoll::Sync
        }
    }

    /// Returns a copy of this scope with the specified [`InitialPoll`] scheduling mode.
    #[must_use]
    pub const fn with_initial_poll(mut self, initial_poll: InitialPoll) -> Self {
        self.defer = initial_poll.is_deferred();
        self
    }

    /// Extracts the underlying [`ReactiveOwner`] hooks from this scope.
    #[must_use]
    pub const fn reactive_owner(&self) -> ReactiveOwner {
        ReactiveOwner {
            owner: self.owner,
            run_with_owner: self.run_with_owner,
            on_cleanup: self.on_cleanup,
        }
    }
}

/// Combined future storage and scheduling lifecycle of one [`Task`].
///
/// Storing the pinned future inside the active variants makes impossible states — such as
/// `Scheduled` without a future or `Done` still retaining a future — unrepresentable.
enum TaskSlot<F> {
    Idle(Pin<Box<F>>),
    Scheduled(Pin<Box<F>>),
    Polling { woken: bool },
    Done,
}

/// How a [`Task`] polls its concrete future and delivers its terminal outcome.
trait Settle<T> {
    fn poll<F: Future<Output = T>>(future: Pin<&mut F>, waker: Waker) -> Poll<T>;

    fn settle(&self, outcome: Result<T, JsValue>);
}

/// Settlement for [`spawn_local`]: rethrows a poll or drop exception on the host.
#[cfg(mires)]
struct Spawn;

#[cfg(mires)]
impl Settle<()> for Spawn {
    fn poll<F: Future<Output = ()>>(future: Pin<&mut F>, waker: Waker) -> Poll<()> {
        if poll_once(future, waker) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }

    fn settle(&self, outcome: Result<(), JsValue>) {
        if let Err(error) = outcome {
            crate::throw_value(error);
        }
    }
}

/// Settlement for [`promise_from_future`]: resolves or rejects the host Promise.
struct PromiseSettle {
    resolve: JsValue,
    reject: JsValue,
}

impl Settle<Result<JsValue, JsValue>> for PromiseSettle {
    fn poll<F: Future<Output = Result<JsValue, JsValue>>>(
        future: Pin<&mut F>,
        waker: Waker,
    ) -> Poll<Result<JsValue, JsValue>> {
        poll_result(future, waker)
    }

    fn settle(&self, outcome: Result<Result<JsValue, JsValue>, JsValue>) {
        let (settle, value) = match outcome.and_then(|result| result) {
            Ok(value) => (self.resolve, value),
            Err(value) => (self.reject, value),
        };
        let _ = crate::invoke(settle, JsValue::undefined(), &[value]);
    }
}

/// One local future, its scheduling state, and its terminal settlement handler.
struct Task<F, S> {
    slot: RefCell<TaskSlot<F>>,
    settle: S,
}

impl<F, S> Task<F, S>
where
    F: Future + 'static,
    S: Settle<F::Output> + 'static,
{
    fn new(future: F, settle: S) -> Rc<Self> {
        Rc::new(Self {
            slot: RefCell::new(TaskSlot::Idle(Box::pin(future))),
            settle,
        })
    }

    /// Queues one poll, coalescing repeated wakes.
    fn schedule(self: &Rc<Self>) {
        let mut slot = self.slot.borrow_mut();
        match core::mem::replace(&mut *slot, TaskSlot::Done) {
            TaskSlot::Idle(future) => {
                *slot = TaskSlot::Scheduled(future);
                drop(slot);
                let task = Rc::clone(self);
                microtask(move || task.poll());
            }
            TaskSlot::Polling { .. } => {
                *slot = TaskSlot::Polling { woken: true };
            }
            other => {
                *slot = other;
            }
        }
    }

    /// Polls once, dropping the future before settling or propagating a host exception.
    fn poll(self: &Rc<Self>) {
        let future = {
            let Ok(mut slot) = self.slot.try_borrow_mut() else {
                return;
            };
            match core::mem::replace(&mut *slot, TaskSlot::Polling { woken: false }) {
                TaskSlot::Idle(future) | TaskSlot::Scheduled(future) => future,
                other => {
                    *slot = other;
                    return;
                }
            }
        };
        let task = Rc::clone(self);
        let waker = local_waker(move || task.schedule());
        let polled = Cell::new(Poll::Pending);
        let future_cell = RefCell::new(Some(future));
        let outcome = match crate::try_host(|| {
            let mut guard = future_cell.borrow_mut();
            let Some(fut) = guard.as_mut() else {
                return JsValue::undefined();
            };
            polled.set(S::poll(fut.as_mut(), waker.clone()));
            JsValue::undefined()
        }) {
            Err(error) => Err(error),
            Ok(_) => match polled.replace(Poll::Pending) {
                Poll::Pending => {
                    let future = future_cell.into_inner();
                    let reschedule = {
                        let mut slot = self.slot.borrow_mut();
                        let woken = matches!(*slot, TaskSlot::Polling { woken: true });
                        if let Some(future) = future {
                            *slot = if woken {
                                TaskSlot::Scheduled(future)
                            } else {
                                TaskSlot::Idle(future)
                            };
                            woken
                        } else {
                            *slot = TaskSlot::Done;
                            false
                        }
                    };
                    if reschedule {
                        let task = Rc::clone(self);
                        microtask(move || task.poll());
                    }
                    return;
                }
                Poll::Ready(output) => Ok(output),
            },
        };
        *self.slot.borrow_mut() = TaskSlot::Done;
        // Remove the frame before calling drop: a throwing destructor must not leave it
        // available to a later wake. This protects the driver boundary, not Rust unwinding.
        let future = Cell::new(future_cell.into_inner());
        let dropped = crate::try_host(|| {
            drop(future.take());
            JsValue::undefined()
        });
        self.settle.settle(dropped.and(outcome));
    }
}

/// Polls one concrete future. The backend passes this function directly to the host driver.
#[cfg(mires)]
fn poll_once<F>(mut future: Pin<&mut F>, waker: Waker) -> bool
where
    F: Future<Output = ()>,
{
    matches!(
        future.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Ready(())
    )
}

/// Polls one concrete result future. Its enum value is passed straight to the host driver.
fn poll_result<F>(mut future: Pin<&mut F>, waker: Waker) -> Poll<F::Output>
where
    F: Future,
{
    future.as_mut().poll(&mut Context::from_waker(&waker))
}

/// Runs a local future to completion.
///
/// The first poll is synchronous, matching a JavaScript async function and a `Promise` executor.
/// Later wakes are coalesced into microtasks. A host exception from polling stops the task
/// and drops its future before propagating. A drop exception takes precedence. This protects
/// the driver boundary; it does not unwind locals inside the future's poll method.
pub fn spawn_local<F>(future: F)
where
    F: Future<Output = ()> + 'static,
{
    #[cfg(mires)]
    {
        host_spawn(future);
    }
    #[cfg(not(mires))]
    {
        let mut future = Box::pin(future);
        let mut cx = Context::from_waker(Waker::noop());
        let _ = future.as_mut().poll(&mut cx);
    }
}

/// Runs a fallible local future to completion, forwarding any `Err(error)` to `on_err`.
///
/// This is a convenience wrapper around [`spawn_local`] for UI event handlers and RPC tasks that
/// use `?` inside an `async move` block.
pub fn spawn_local_catch<F, E, H>(future: F, on_err: H)
where
    F: Future<Output = Result<(), E>> + 'static,
    H: FnOnce(E) + 'static,
{
    spawn_local(async move {
        if let Err(err) = future.await {
            on_err(err);
        }
    });
}

/// Runs a local future to completion within a reactive execution [`SpawnScope`].
///
/// Preserves the framework owner across `.await` points by invoking `scope.run_with_owner` around
/// each poll and drop, and cancels/drops the future when `scope.on_cleanup` triggers before
/// completion. When `scope.defer` is `true`, the initial poll is queued in a microtask instead of
/// running synchronously.
///
/// On non-`mires` targets (such as native host `cargo test`), polls once synchronously like
/// [`spawn_local`] and ignores `scope`.
pub fn spawn_local_scoped<F>(future: F, scope: SpawnScope)
where
    F: Future<Output = ()> + 'static,
{
    #[cfg(mires)]
    {
        host_spawn_scoped(
            future,
            scope.defer,
            scope.owner,
            scope.run_with_owner.as_value(),
            scope
                .on_cleanup
                .map_or_else(JsValue::undefined, JsFn::as_value),
        );
    }
    #[cfg(not(mires))]
    {
        let _ = scope;
        spawn_local(future);
    }
}

/// Runs a fallible local future to completion within a reactive execution [`SpawnScope`],
/// forwarding any `Err(error)` to `on_err`.
///
/// This is a convenience wrapper around [`spawn_local_scoped`] for reactive UI tasks and RPC
/// handlers that use `?` inside an `async move` block.
pub fn spawn_local_scoped_catch<F, E, H>(future: F, scope: SpawnScope, on_err: H)
where
    F: Future<Output = Result<(), E>> + 'static,
    H: FnOnce(E) + 'static,
{
    spawn_local_scoped(
        async move {
            if let Err(err) = future.await {
                on_err(err);
            }
        },
        scope,
    );
}

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "host executor marker link_section lowered by rustc_codegen_js"
)]
#[unsafe(link_section = "rcgjs.host.spawn")]
#[inline(never)]
fn host_spawn<F>(future: F)
where
    F: Future<Output = ()> + 'static,
{
    Task::new(future, Spawn).poll();
}

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "host executor marker link_section lowered by rustc_codegen_js"
)]
#[unsafe(link_section = "rcgjs.host.spawnscoped")]
#[inline(never)]
fn host_spawn_scoped<F>(
    future: F,
    defer: bool,
    owner: JsValue,
    run_with_owner: JsValue,
    on_cleanup: JsValue,
) where
    F: Future<Output = ()> + 'static,
{
    let _ = (defer, owner, run_with_owner, on_cleanup);
    Task::new(future, Spawn).poll();
}

/// Converts one concrete future into a host Promise without an adapter future when optimized.
#[must_use]
pub(crate) fn promise_from_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    host_promise_future(future)
}

/// The opt-in native-async continuation trial behind [`crate::future_to_native_promise`].
pub(crate) fn native_promise_from_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    host_native_promise_future(future)
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host executor marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.futurepromise"))]
#[inline(never)]
fn host_promise_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    crate::promise_new(move |resolve, reject| {
        Task::new(future, PromiseSettle { resolve, reject }).poll();
    })
}

#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "host executor marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.futurenativepromise"))]
#[inline(never)]
fn host_native_promise_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    // The ordinary Rust executor is the exact fallback whenever the compiler trial is disabled.
    host_promise_future(future)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_poll_and_reactive_owner_build_spawn_scope() {
        assert_eq!(InitialPoll::default(), InitialPoll::Sync);
        assert!(!InitialPoll::Sync.is_deferred());
        assert!(InitialPoll::Microtask.is_deferred());

        type RunWithOwnerFn = JsFn<(JsValue, JsFn<(), ()>), ()>;
        type OnCleanupFn = JsFn<(JsFn<(), ()>,), ()>;

        fn check_owner_builders(
            owner: JsValue,
            run_with_owner: RunWithOwnerFn,
            on_cleanup: OnCleanupFn,
        ) {
            let ro = ReactiveOwner::new(owner, run_with_owner).with_cleanup(on_cleanup);
            let sync_scope = SpawnScope::from_owner(ro, InitialPoll::Sync);
            assert_eq!(sync_scope.initial_poll(), InitialPoll::Sync);
            assert!(!sync_scope.defer);

            let micro_scope = sync_scope.with_initial_poll(InitialPoll::Microtask);
            assert_eq!(micro_scope.initial_poll(), InitialPoll::Microtask);
            assert!(micro_scope.defer);
            let _extracted: ReactiveOwner = micro_scope.reactive_owner();
        }
        let _keep: fn(JsValue, RunWithOwnerFn, OnCleanupFn) = check_owner_builders;
    }
}
