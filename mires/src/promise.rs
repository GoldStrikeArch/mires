//! Promise and browser-task futures.

use alloc::rc::Rc;
use core::cell::Cell;
use core::future::{Future, IntoFuture};
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use crate::{
    js_bindings, on_settled, promise_from_future, task, HostCallReturn, HostHandle, HostReturn,
    HostValue, JsError, JsValue,
};

/// A native JavaScript `Promise`.
///
/// Wraps an opaque host `Promise` object as one transparent handle word. Implements
/// [`IntoFuture`] so a `Promise` can be `.await`ed directly inside Rust `async` functions, and
/// [`Promise::from_future`] converts a Rust `Future` into a host `Promise`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Promise {
    handle: HostHandle,
}

impl crate::host::sealed::Sealed for Promise {}
impl HostValue for Promise {
    fn accepts(value: JsValue) -> bool {
        value.is_object() && is_prototype_of(promise_prototype(), value)
    }
}

impl Promise {
    /// Creates a `Promise` resolved with `value` (`Promise.resolve(value)`).
    #[must_use]
    pub fn resolve(value: JsValue) -> Self {
        promise_resolve(value)
    }

    /// Creates a `Promise` rejected with `reason` (`Promise.reject(reason)`).
    #[must_use]
    pub fn reject(reason: JsValue) -> Self {
        promise_reject(reason)
    }

    /// Converts a Rust future into a native JavaScript `Promise`.
    #[must_use]
    pub fn from_future<F>(future: F) -> Self
    where
        F: Future<Output = Result<JsValue, JsValue>> + 'static,
    {
        future_to_promise(future).read()
    }

    /// Converts a fallible Rust future producing `Result<T, JsError>` into a native JavaScript
    /// `Promise`, marshaling `T` via [`marshal_to_js`](crate::marshal_to_js) (no
    /// `#[derive(ToJs)]` required) and rejecting with a JavaScript `Error` on `Err`.
    #[must_use]
    pub fn from_rust_future<T, F>(future: F) -> Self
    where
        T: 'static,
        F: Future<Output = Result<T, JsError>> + 'static,
    {
        Self::from_future(async move {
            match future.await {
                Ok(value) => Ok(crate::marshal_to_js(&value)),
                Err(err) => Err(err.to_js_value()),
            }
        })
    }

    /// Awaits this `Promise` and decodes its resolved value into `T` via
    /// [`marshal_from_js`](crate::marshal_from_js) (no `#[derive(FromJs)]` required).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the promise rejects or if decoding the resolved value into `T`
    /// fails.
    pub async fn await_rust<T>(self) -> Result<T, JsError> {
        let raw = self.await.map_err(JsError::from_js_value)?;
        crate::marshal_from_js(raw)
    }

    /// Awaits this `Promise` and decodes its JSON-parsed resolved value into `T` via
    /// [`marshal_from_js_json`](crate::marshal_from_js_json) (no `#[derive(FromJs)]` required).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the promise rejects or if decoding the resolved value into `T`
    /// fails.
    pub async fn await_rust_json<T>(self) -> Result<T, JsError> {
        let raw = self.await.map_err(JsError::from_js_value)?;
        crate::marshal_from_js_json(raw)
    }

    /// Erases this `Promise` handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl From<Promise> for JsValue {
    fn from(value: Promise) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for Promise {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

impl IntoFuture for Promise {
    type Output = Result<JsValue, JsValue>;
    type IntoFuture = PromiseFuture;

    fn into_future(self) -> Self::IntoFuture {
        await_promise(self.as_value())
    }
}

#[cfg(test)]
impl Promise {
    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self {
            handle: HostHandle::from_raw(raw),
        }
    }

    pub(crate) const fn raw(self) -> u32 {
        self.handle.raw()
    }
}

/// A native JavaScript `Promise` whose settled value carries a static Rust type `T`.
///
/// At run time this is `#[repr(transparent)]` over [`Promise`] (zero runtime overhead — it is the
/// host `Promise` object itself). The compiler's `.d.ts` generator inspects `T` to emit
/// `Promise<T>` (unwrapping `Result<OkT, ErrT>` to `Promise<OkT>` with `@throws {ErrT}`, and `()`
/// to `Promise<void>`).
#[repr(transparent)]
pub struct TypedPromise<T> {
    inner: Promise,
    _marker: core::marker::PhantomData<T>,
}

impl<T> Clone for TypedPromise<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedPromise<T> {}

impl<T> crate::host::sealed::Sealed for TypedPromise<T> {}

impl<T> HostValue for TypedPromise<T> {
    #[inline(always)]
    fn accepts(value: JsValue) -> bool {
        Promise::accepts(value)
    }
}

impl<T> TypedPromise<T> {
    /// Wraps an untyped host [`Promise`] as a [`TypedPromise<T>`].
    #[must_use]
    pub const fn from_promise(promise: Promise) -> Self {
        Self {
            inner: promise,
            _marker: core::marker::PhantomData,
        }
    }

    /// Unwraps this typed promise into its underlying [`Promise`].
    #[must_use]
    pub const fn into_promise(self) -> Promise {
        self.inner
    }

    /// Erases the static resolved type parameter `T`, viewing this promise as
    /// `TypedPromise<JsValue>`.
    #[inline(always)]
    #[must_use]
    pub const fn as_untyped(self) -> TypedPromise<JsValue> {
        TypedPromise::from_promise(self.inner)
    }

    /// Creates a [`TypedPromise<T>`] resolved with `value` (`Promise.resolve(value)`).
    #[must_use]
    pub fn resolve(value: T) -> Self
    where
        T: HostReturn,
    {
        Self::from_promise(Promise::resolve(value.into_js_value()))
    }

    /// Creates a [`TypedPromise<T>`] resolved with `value`, marshaled via
    /// [`marshal_to_js`](crate::marshal_to_js) (no `#[derive(ToJs)]` required).
    #[must_use]
    pub fn resolve_rust(value: &T) -> Self {
        Self::from_promise(Promise::resolve(crate::marshal_to_js(value)))
    }

    /// Creates a [`TypedPromise<T>`] rejected with `reason` (`Promise.reject(reason)`).
    ///
    /// To reject with a [`JsError`], pass `err.to_js_value()`.
    #[must_use]
    pub fn reject(reason: impl Into<JsValue>) -> Self {
        Self::from_promise(Promise::reject(reason.into()))
    }

    /// Converts a Rust future producing `Result<T, JsValue>` into a [`TypedPromise<T>`].
    ///
    /// Unlike [`from_raw_future`](Self::from_raw_future), this enforces at compile time that the
    /// resolved Rust value matches `T` (`()` or any [`HostValue`]).
    ///
    /// ```compile_fail
    /// use mires::{JsValue, TypedPromise};
    ///
    /// // Mismatched future output (`JsValue` instead of `i32`) is rejected at compile time.
    /// let _bad: TypedPromise<i32> =
    ///     TypedPromise::from_future(async { Ok(JsValue::undefined()) });
    /// ```
    #[must_use]
    pub fn from_future<F>(future: F) -> Self
    where
        T: HostReturn,
        F: Future<Output = Result<T, JsValue>> + 'static,
    {
        Self::from_promise(Promise::from_future(async move {
            future.await.map(HostReturn::into_js_value)
        }))
    }

    /// Converts a fallible Rust future producing `Result<T, JsError>` into a [`TypedPromise<T>`],
    /// marshaling `T` via [`marshal_to_js`](crate::marshal_to_js) (no `#[derive(ToJs)]` or
    /// `serde` required) and rejecting with a JavaScript `Error` on `Err`.
    ///
    /// Unlike [`from_future`](Self::from_future), `T` may be any Rust struct, enum, `String`, or
    /// `Vec<U>`. Call [`as_untyped`](Self::as_untyped) if a host hook expects
    /// `TypedPromise<JsValue>`.
    ///
    /// ```no_run
    /// use mires::prelude::*;
    ///
    /// struct User {
    ///     id: u32,
    ///     name: String,
    /// }
    ///
    /// let query_fn: JsFn<(), TypedPromise<User>> = JsFn::new(|| {
    ///     TypedPromise::from_rust_future(async move {
    ///         Ok(User {
    ///             id: 1,
    ///             name: String::from("Ada"),
    ///         })
    ///     })
    /// });
    /// let _ = query_fn;
    /// ```
    ///
    /// ```compile_fail
    /// use mires::{JsError, TypedPromise};
    ///
    /// struct User {
    ///     id: u32,
    /// }
    ///
    /// // Mismatched future output (`i32` instead of `User`) is rejected at compile time.
    /// let _bad: TypedPromise<User> =
    ///     TypedPromise::from_rust_future(async { Ok::<i32, JsError>(42) });
    /// ```
    #[must_use]
    pub fn from_rust_future<F>(future: F) -> Self
    where
        T: 'static,
        F: Future<Output = Result<T, JsError>> + 'static,
    {
        Self::from_promise(Promise::from_rust_future(future))
    }

    /// Converts an already-erased Rust future producing `Result<JsValue, JsValue>` into a
    /// [`TypedPromise<T>`] without checking that the resolved value matches `T`.
    ///
    /// Prefer [`from_future`](Self::from_future) or [`from_rust_future`](Self::from_rust_future)
    /// in application code. This escape hatch exists for macro-generated export wrappers that
    /// marshal `T` to a host [`JsValue`] before resolving the promise.
    #[must_use]
    pub fn from_raw_future<F>(future: F) -> Self
    where
        F: Future<Output = Result<JsValue, JsValue>> + 'static,
    {
        Self::from_promise(Promise::from_future(future))
    }

    /// Awaits this [`TypedPromise<T>`] and decodes its resolved value into `T` via
    /// [`marshal_from_js`](crate::marshal_from_js) (no `#[derive(FromJs)]` or `serde` required).
    ///
    /// Unlike `.await` ([`IntoFuture`]), which requires `T: HostCallReturn`, this works for
    /// arbitrary Rust structs, enums, `String`, `Vec<U>`, etc.
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the promise rejects or if decoding the resolved value into `T`
    /// fails.
    pub async fn await_rust(self) -> Result<T, JsError> {
        self.inner.await_rust::<T>().await
    }

    /// Awaits this [`TypedPromise<T>`] and decodes its JSON-parsed resolved value into `T` via
    /// [`marshal_from_js_json`](crate::marshal_from_js_json) (no `#[derive(FromJs)]` or `serde`
    /// required).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the promise rejects or if decoding the resolved value into `T`
    /// fails.
    pub async fn await_rust_json(self) -> Result<T, JsError> {
        self.inner.await_rust_json::<T>().await
    }

    /// Erases this `TypedPromise` handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.inner.as_value()
    }
}

/// A typed host Promise or thenable as a Rust future, returned by [`TypedPromise::into_future`].
pub struct TypedPromiseFuture<T> {
    inner: PromiseFuture,
    _marker: core::marker::PhantomData<fn() -> T>,
}

impl<T: HostCallReturn> Future for TypedPromiseFuture<T> {
    type Output = Result<T, JsValue>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        match Pin::new(&mut self.get_mut().inner).poll(context) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Ok(value)) => Poll::Ready(T::try_from_js_value(value)),
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
        }
    }
}

impl<T: HostCallReturn> IntoFuture for TypedPromise<T> {
    type Output = Result<T, JsValue>;
    type IntoFuture = TypedPromiseFuture<T>;

    fn into_future(self) -> Self::IntoFuture {
        TypedPromiseFuture {
            inner: await_promise(self.as_value()),
            _marker: core::marker::PhantomData,
        }
    }
}

impl<T> From<TypedPromise<T>> for Promise {
    fn from(value: TypedPromise<T>) -> Self {
        value.into_promise()
    }
}

impl<T> From<TypedPromise<T>> for JsValue {
    fn from(value: TypedPromise<T>) -> Self {
        value.as_value()
    }
}

impl<T> TryFrom<JsValue> for TypedPromise<T> {
    type Error = JsValue;

    #[inline(always)]
    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

js_bindings! {
    #[js(call = "Promise.resolve")]
    fn promise_resolve(value: JsValue) -> Promise;

    #[js(call = "Promise.reject")]
    fn promise_reject(reason: JsValue) -> Promise;

    #[js(global, get = "Promise.prototype")]
    fn promise_prototype() -> JsValue;

    #[js(method = "isPrototypeOf")]
    fn is_prototype_of(prototype: JsValue, value: JsValue) -> bool;
}

/// How far a host value has settled.
enum PromiseState {
    Fresh(JsValue),
    Waiting(Waker),
    Settled(Result<JsValue, JsValue>),
    Done,
}

/// A host Promise or thenable as a Rust future.
pub struct PromiseFuture {
    state: Rc<Cell<PromiseState>>,
}

#[inline]
fn settle_promise_state(state_cell: &Cell<PromiseState>, outcome: Result<JsValue, JsValue>) {
    match state_cell.replace(PromiseState::Done) {
        PromiseState::Waiting(waker) => {
            state_cell.set(PromiseState::Settled(outcome));
            waker.wake();
        }
        other => state_cell.set(other),
    }
}

#[inline]
fn poll_promise_state<S>(
    state_cell: &Rc<Cell<PromiseState>>,
    context: &mut Context<'_>,
    subscribe: S,
) -> Poll<Result<JsValue, JsValue>>
where
    S: FnOnce(JsValue, Rc<Cell<PromiseState>>) -> Result<(), JsValue>,
{
    match state_cell.replace(PromiseState::Done) {
        PromiseState::Fresh(value) => {
            state_cell.set(PromiseState::Waiting(context.waker().clone()));
            if let Err(error) = subscribe(value, Rc::clone(state_cell)) {
                state_cell.set(PromiseState::Done);
                return Poll::Ready(Err(error));
            }
            Poll::Pending
        }
        PromiseState::Waiting(mut waker) => {
            waker.clone_from(context.waker());
            state_cell.set(PromiseState::Waiting(waker));
            Poll::Pending
        }
        PromiseState::Settled(outcome) => Poll::Ready(outcome),
        PromiseState::Done => panic!("PromiseFuture polled after completion"),
    }
}

impl Future for PromiseFuture {
    type Output = Result<JsValue, JsValue>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let me = self.get_mut();
        poll_promise_state(&me.state, context, |value, shared| {
            crate::try_host(|| {
                let shared = Rc::clone(&shared);
                on_settled(value, move |settled, ok| {
                    let outcome = if ok { Ok(settled) } else { Err(settled) };
                    settle_promise_state(&shared, outcome);
                });
                JsValue::undefined()
            })
            .map(|_| ())
        })
    }
}

/// Awaits a Promise, thenable, or plain host value.
///
/// An exception thrown while subscribing is returned as `Err` by the first poll, including
/// when a thenable calls a settlement callback before throwing. Normal settlement resumes on
/// a later poll. Catching subscription errors lets the awaiting Rust future run its cleanup.
#[must_use]
pub fn await_promise(value: JsValue) -> PromiseFuture {
    PromiseFuture {
        state: Rc::new(Cell::new(PromiseState::Fresh(value))),
    }
}

/// Converts a Rust future into a host Promise.
///
/// Host exceptions at the driver's poll or drop boundary reject this Promise with the thrown
/// value. The driver removes the future before dropping it and ignores later wakes. This does
/// not provide Rust unwinding or reconstruct locals lost when an exception exits a poll.
#[must_use]
pub fn future_to_promise<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    promise_from_future(future)
}

/// Shared completion state between a [`YieldTask`] and its scheduled browser task.
enum YieldSlot {
    Waiting(Waker),
    Fired,
}

/// Lifecycle of a [`YieldTask`].
enum YieldState {
    Fresh,
    Waiting(Rc<Cell<YieldSlot>>),
    Done,
}

/// A future that yields to one browser task.
pub struct YieldTask {
    state: YieldState,
}

#[inline]
fn fire_yield_slot(slot: &Cell<YieldSlot>) {
    if let YieldSlot::Waiting(waker) = slot.replace(YieldSlot::Fired) {
        waker.wake();
    }
}

#[inline]
fn poll_yield_state<S>(state: &mut YieldState, context: &mut Context<'_>, schedule: S) -> Poll<()>
where
    S: FnOnce(Rc<Cell<YieldSlot>>),
{
    match state {
        YieldState::Fresh => {
            let slot = Rc::new(Cell::new(YieldSlot::Waiting(context.waker().clone())));
            *state = YieldState::Waiting(Rc::clone(&slot));
            schedule(slot);
            Poll::Pending
        }
        YieldState::Waiting(slot) => match slot.replace(YieldSlot::Fired) {
            YieldSlot::Waiting(mut waker) => {
                waker.clone_from(context.waker());
                slot.set(YieldSlot::Waiting(waker));
                Poll::Pending
            }
            YieldSlot::Fired => {
                *state = YieldState::Done;
                Poll::Ready(())
            }
        },
        YieldState::Done => panic!("YieldTask polled after completion"),
    }
}

impl Future for YieldTask {
    type Output = ();

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        poll_yield_state(&mut self.get_mut().state, context, |slot| {
            task(move || fire_yield_slot(&slot));
        })
    }
}

/// Yields once through a fresh `MessageChannel` task.
#[must_use]
pub fn yield_task() -> YieldTask {
    YieldTask {
        state: YieldState::Fresh,
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::task::Wake;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct CountWake {
        wakes: AtomicUsize,
    }

    impl CountWake {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                wakes: AtomicUsize::new(0),
            })
        }

        fn count(&self) -> usize {
            self.wakes.load(Ordering::Relaxed)
        }
    }

    impl Wake for CountWake {
        fn wake(self: Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::Relaxed);
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.wakes.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn with_local_context<R>(wake: &Arc<CountWake>, f: impl FnOnce(&mut Context<'_>) -> R) -> R {
        let waker = Waker::from(Arc::clone(wake));
        let mut context = Context::from_waker(&waker);
        f(&mut context)
    }

    #[test]
    fn yield_task_ignores_spurious_repolls_and_updates_waker() {
        let mut state = YieldState::Fresh;
        let scheduled = Cell::new(0usize);
        let mut captured_slot = None;

        let w1 = CountWake::new();
        let w2 = CountWake::new();
        let w3 = CountWake::new();

        // First poll schedules once and stays Pending.
        let poll1 = with_local_context(&w1, |cx| {
            poll_yield_state(&mut state, cx, |slot| {
                scheduled.set(scheduled.get() + 1);
                captured_slot = Some(slot);
            })
        });
        assert!(poll1.is_pending());
        assert_eq!(scheduled.get(), 1);

        // Spurious re-polls before the task fires stay Pending, do not re-schedule, and swap waker.
        let poll2 = with_local_context(&w2, |cx| {
            poll_yield_state(&mut state, cx, |_| unreachable!("must not reschedule"))
        });
        assert!(poll2.is_pending());

        let poll3 = with_local_context(&w3, |cx| {
            poll_yield_state(&mut state, cx, |_| unreachable!("must not reschedule"))
        });
        assert!(poll3.is_pending());
        assert_eq!(w1.count(), 0);
        assert_eq!(w2.count(), 0);
        assert_eq!(w3.count(), 0);

        // Firing the scheduled task wakes only the latest registered waker.
        let slot = captured_slot.expect("task must have been scheduled");
        fire_yield_slot(&slot);
        assert_eq!(w1.count(), 0);
        assert_eq!(w2.count(), 0);
        assert_eq!(w3.count(), 1);

        // Duplicate fires are ignored.
        fire_yield_slot(&slot);
        assert_eq!(w3.count(), 1);

        // Next poll resolves Ready(()).
        let poll4 = with_local_context(&w3, |cx| {
            poll_yield_state(&mut state, cx, |_| unreachable!("must not reschedule"))
        });
        assert_eq!(poll4, Poll::Ready(()));
    }

    #[test]
    #[should_panic(expected = "YieldTask polled after completion")]
    fn yield_task_panics_when_polled_after_ready() {
        let mut state = YieldState::Fresh;
        let wake = CountWake::new();
        let mut captured_slot = None;

        let _ = with_local_context(&wake, |cx| {
            poll_yield_state(&mut state, cx, |slot| captured_slot = Some(slot))
        });
        fire_yield_slot(&captured_slot.unwrap());

        assert_eq!(
            with_local_context(&wake, |cx| poll_yield_state(&mut state, cx, |_| {})),
            Poll::Ready(())
        );
        let _ = with_local_context(&wake, |cx| poll_yield_state(&mut state, cx, |_| {}));
    }

    #[test]
    fn promise_future_updates_waker_and_resolves_once() {
        let state = Rc::new(Cell::new(PromiseState::Fresh(JsValue::from_raw(5))));
        let w1 = CountWake::new();
        let w2 = CountWake::new();
        let mut subscribed = None;
        let mut seen_value = None;

        let poll1 = with_local_context(&w1, |cx| {
            poll_promise_state(&state, cx, |value, shared| {
                seen_value = Some(value.raw());
                subscribed = Some(shared);
                Ok(())
            })
        });
        assert!(poll1.is_pending());
        assert_eq!(seen_value, Some(5));

        // Re-poll with a new waker before settlement replaces the stored waker.
        let poll2 = with_local_context(&w2, |cx| {
            poll_promise_state(&state, cx, |_, _| unreachable!("must not resubscribe"))
        });
        assert!(poll2.is_pending());

        let shared = subscribed.expect("subscription must run on first poll");
        settle_promise_state(&shared, Ok(JsValue::from_raw(42)));
        assert_eq!(w1.count(), 0);
        assert_eq!(w2.count(), 1);

        // A buggy thenable calling settlement a second time is ignored.
        settle_promise_state(&shared, Err(JsValue::from_raw(99)));
        assert_eq!(w2.count(), 1);

        let poll3 = with_local_context(&w2, |cx| {
            poll_promise_state(&state, cx, |_, _| unreachable!("must not resubscribe"))
        });
        match poll3 {
            Poll::Ready(Ok(value)) => assert_eq!(value.raw(), 42),
            _ => panic!("expected Poll::Ready(Ok(42))"),
        }
    }

    #[test]
    fn promise_future_delivers_rejection() {
        let state = Rc::new(Cell::new(PromiseState::Fresh(JsValue::from_raw(3))));
        let wake = CountWake::new();
        let mut subscribed = None;

        assert!(with_local_context(&wake, |cx| {
            poll_promise_state(&state, cx, |_, shared| {
                subscribed = Some(shared);
                Ok(())
            })
        })
        .is_pending());

        settle_promise_state(&subscribed.unwrap(), Err(JsValue::from_raw(7)));
        assert_eq!(wake.count(), 1);

        let poll2 = with_local_context(&wake, |cx| {
            poll_promise_state(&state, cx, |_, _| unreachable!("must not resubscribe"))
        });
        match poll2 {
            Poll::Ready(Err(error)) => assert_eq!(error.raw(), 7),
            _ => panic!("expected Poll::Ready(Err(7))"),
        }
    }

    #[test]
    #[should_panic(expected = "PromiseFuture polled after completion")]
    fn promise_future_panics_when_polled_after_ready() {
        let state = Rc::new(Cell::new(PromiseState::Fresh(JsValue::from_raw(1))));
        let wake = CountWake::new();
        let mut subscribed = None;

        let _ = with_local_context(&wake, |cx| {
            poll_promise_state(&state, cx, |_, shared| {
                subscribed = Some(shared);
                Ok(())
            })
        });
        settle_promise_state(&subscribed.unwrap(), Ok(JsValue::from_raw(1)));

        assert!(
            with_local_context(&wake, |cx| poll_promise_state(&state, cx, |_, _| Ok(())))
                .is_ready()
        );
        let _ = with_local_context(&wake, |cx| poll_promise_state(&state, cx, |_, _| Ok(())));
    }

    #[test]
    #[should_panic(expected = "PromiseFuture polled after completion")]
    fn promise_future_subscription_error_transitions_to_done() {
        let state = Rc::new(Cell::new(PromiseState::Fresh(JsValue::from_raw(2))));
        let wake = CountWake::new();
        let mut subscribed = None;

        // Simulate a thenable that invokes settlement synchronously and then throws.
        let poll1 = with_local_context(&wake, |cx| {
            poll_promise_state(&state, cx, |_, shared| {
                settle_promise_state(&shared, Ok(JsValue::from_raw(10)));
                subscribed = Some(shared);
                Err(JsValue::from_raw(55))
            })
        });
        match poll1 {
            Poll::Ready(Err(error)) => assert_eq!(error.raw(), 55),
            _ => panic!("expected Poll::Ready(Err(55))"),
        }

        // Late callbacks after Done are ignored.
        settle_promise_state(&subscribed.unwrap(), Ok(JsValue::from_raw(11)));
        assert_eq!(wake.count(), 1);

        // Polling again after subscription error must panic as poll-after-completion.
        let _ = with_local_context(&wake, |cx| poll_promise_state(&state, cx, |_, _| Ok(())));
    }

    #[test]
    fn promise_has_same_layout_as_js_value() {
        assert_eq!(
            core::mem::size_of::<Promise>(),
            core::mem::size_of::<JsValue>()
        );
        assert_eq!(
            core::mem::align_of::<Promise>(),
            core::mem::align_of::<JsValue>()
        );
        fn assert_host_value<T: HostValue + Copy>() {}
        assert_host_value::<Promise>();
    }

    #[test]
    fn typed_promise_is_transparent_over_promise() {
        use alloc::string::String;

        assert_eq!(
            core::mem::size_of::<TypedPromise<()>>(),
            core::mem::size_of::<Promise>()
        );
        assert_eq!(
            core::mem::size_of::<TypedPromise<String>>(),
            core::mem::size_of::<Promise>()
        );
        assert_eq!(
            core::mem::align_of::<TypedPromise<Result<String, u64>>>(),
            core::mem::align_of::<Promise>()
        );

        let raw = Promise::from_raw(123);
        let typed: TypedPromise<String> = TypedPromise::from_promise(raw);
        let copied = typed;
        #[expect(
            clippy::clone_on_copy,
            reason = "explicitly verify Clone impl on Copy TypedPromise<T>"
        )]
        let cloned = Clone::clone(&copied);
        assert_eq!(typed.into_promise().raw(), 123);
        assert_eq!(typed.as_untyped().into_promise().raw(), 123);
        let as_promise: Promise = cloned.into();
        assert_eq!(as_promise.raw(), 123);

        // `PromiseFuture` holds only its shared state pointer once `Fresh(JsValue)` owns the value.
        assert_eq!(
            core::mem::size_of::<PromiseFuture>(),
            core::mem::size_of::<Rc<Cell<PromiseState>>>()
        );

        fn check_typed_promise_futures(
            p_unit: TypedPromise<()>,
            p_i32: TypedPromise<i32>,
            p_str: TypedPromise<crate::JsString>,
            p_raw: Promise,
        ) {
            struct PlainUser {
                #[expect(dead_code, reason = "zero-derive promise payload test fixture")]
                id: u32,
                #[expect(dead_code, reason = "zero-derive promise payload test fixture")]
                name: String,
            }

            fn assert_host_value<T: HostValue + Copy>() {}
            assert_host_value::<TypedPromise<()>>();
            assert_host_value::<TypedPromise<JsValue>>();
            assert_host_value::<TypedPromise<PlainUser>>();

            let _: TypedPromise<()> = TypedPromise::from_future(async { Ok(()) });
            let _: TypedPromise<i32> = TypedPromise::from_future(async { Ok(42_i32) });
            let _: TypedPromise<String> =
                TypedPromise::from_raw_future(async { Ok(JsValue::undefined()) });
            let _f_unit: TypedPromiseFuture<()> = p_unit.into_future();
            let _f_i32: TypedPromiseFuture<i32> = p_i32.into_future();
            let _f_str: TypedPromiseFuture<crate::JsString> = p_str.into_future();

            // `TypedPromise` zero-derive Rust future / resolve / reject / untyped / JsFn helpers.
            let _resolved_i32: TypedPromise<i32> = TypedPromise::resolve(7);
            let _resolved_unit: TypedPromise<()> = TypedPromise::resolve(());
            let _resolved_rust: TypedPromise<PlainUser> = TypedPromise::resolve_rust(&PlainUser {
                id: 1,
                name: String::from("Ada"),
            });
            let _rejected: TypedPromise<PlainUser> = TypedPromise::reject("denied");

            let p_user: TypedPromise<PlainUser> = TypedPromise::from_rust_future(async move {
                let raw_val = p_raw.await?;
                let _ = raw_val;
                Ok(PlainUser {
                    id: 1,
                    name: String::from("Ada"),
                })
            });
            let p_untyped: TypedPromise<JsValue> = p_user.as_untyped();
            let _ = p_untyped;

            // `TypedPromise<T>: HostValue` enables `JsFn<(), TypedPromise<T>>` (e.g. `useQuery`'s `queryFn`).
            let _query_fn_typed: crate::JsFn<(), TypedPromise<PlainUser>> =
                crate::JsFn::new(|| {
                    TypedPromise::from_rust_future(async {
                        Ok(PlainUser {
                            id: 2,
                            name: String::from("Grace"),
                        })
                    })
                });
            let _query_fn_untyped: crate::JsFn<(), TypedPromise<JsValue>> =
                crate::JsFn::new(|| {
                    TypedPromise::from_rust_future(async {
                        Ok(PlainUser {
                            id: 3,
                            name: String::from("Linus"),
                        })
                    })
                    .as_untyped()
                });

            let _try_from: Result<TypedPromise<PlainUser>, JsValue> =
                TypedPromise::try_from(JsValue::undefined());

            let _await_user = async move {
                let _u1: PlainUser = p_user.await_rust().await?;
                let _u2: PlainUser = p_user.await_rust_json().await?;
                let _u3: PlainUser = p_raw.await_rust::<PlainUser>().await?;
                let _u4: PlainUser = p_raw.await_rust_json::<PlainUser>().await?;
                Ok::<(), JsError>(())
            };
        }
        let _keep: fn(TypedPromise<()>, TypedPromise<i32>, TypedPromise<crate::JsString>, Promise) =
            check_typed_promise_futures;
    }
}
