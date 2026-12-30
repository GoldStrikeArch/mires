//! Direct JavaScript-heap-owned boxes (`HostBox<T>`) for storing arbitrary Rust values
//! inside JS runtimes (such as SolidJS signals or React state) with zero boundary serialization.
//!
//! # Semantics
//!
//! A [`HostBox<T>`] is a shared, dynamically borrow-checked cell holding `Option<T>`:
//!
//! - On the `mires` JavaScript target (`cfg(mires)`), `HostBox<T>` is `#[repr(transparent)]`
//!   over a [`HostHandle`](crate::HostHandle) pointing directly to a GC-managed JS cell
//!   `{ $v: val, $b: 0, $d: drop }`. Cloning a `HostBox<T>` copies the JS reference; when `T` has
//!   an observable `Drop` implementation, the cell is registered with a `FinalizationRegistry` so
//!   JS garbage collection releases `T` if [`drop_now`](HostBox::drop_now) or
//!   [`take`](HostBox::take) is never called.
//! - On native targets (`cfg(not(mires))`), `HostBox<T>` is backed by
//!   `alloc::rc::Rc<core::cell::RefCell<Option<T>>>`, preserving identical shared-handle,
//!   dynamic borrow-checking, and deterministic drop semantics under `cargo test`.

#[cfg(not(mires))]
use alloc::rc::Rc;
#[cfg(not(mires))]
use core::cell::RefCell;
#[cfg(mires)]
use core::marker::PhantomData;

#[cfg(mires)]
use crate::HostHandle;
use crate::JsValue;

/// Error returned by [`HostBox::try_with_ref`] and [`HostBox::try_with_mut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostBoxError {
    /// The box currently has an incompatible active borrow.
    Borrowed,
    /// The contained value has already been taken or dropped.
    Empty,
}

impl core::fmt::Display for HostBoxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Borrowed => f.write_str("mires HostBox is currently borrowed"),
            Self::Empty => f.write_str("mires HostBox value was already taken or dropped"),
        }
    }
}

impl core::error::Error for HostBoxError {}

/// A shared, dynamically borrow-checked box owning a Rust value `T` directly on the JavaScript
/// heap (or in an `Rc<RefCell<Option<T>>>` on native host targets).
///
/// Cloning a `HostBox<T>` creates another handle to the same underlying cell without cloning `T`.
/// Access to the inner value is checked dynamically: multiple concurrent [`with_ref`](Self::with_ref)
/// borrows are allowed, while [`with_mut`](Self::with_mut), [`take`](Self::take), and
/// [`drop_now`](Self::drop_now) require exclusive access and panic / throw if the cell is currently
/// borrowed.
#[cfg(mires)]
#[repr(transparent)]
pub struct HostBox<T> {
    handle: HostHandle,
    _marker: PhantomData<T>,
}

/// A shared, dynamically borrow-checked box owning a Rust value `T` directly on the JavaScript
/// heap (or in an `Rc<RefCell<Option<T>>>` on native host targets).
///
/// Cloning a `HostBox<T>` creates another handle to the same underlying cell without cloning `T`.
/// Access to the inner value is checked dynamically: multiple concurrent [`with_ref`](Self::with_ref)
/// borrows are allowed, while [`with_mut`](Self::with_mut), [`take`](Self::take), and
/// [`drop_now`](Self::drop_now) require exclusive access and panic / throw if the cell is currently
/// borrowed.
#[cfg(not(mires))]
pub struct HostBox<T> {
    inner: Rc<RefCell<Option<T>>>,
}

impl<T> Clone for HostBox<T> {
    fn clone(&self) -> Self {
        #[cfg(mires)]
        {
            Self {
                handle: self.handle,
                _marker: PhantomData,
            }
        }
        #[cfg(not(mires))]
        {
            Self {
                inner: Rc::clone(&self.inner),
            }
        }
    }
}

impl<T: Default> Default for HostBox<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> HostBox<T> {
    /// Moves `value` into a fresh JS-heap-owned cell.
    ///
    /// On the `mires` target, when `T` needs dropping, the cell is registered with a
    /// `FinalizationRegistry` so `Drop` runs if the cell is garbage-collected without an explicit
    /// [`drop_now`](Self::drop_now) or [`take`](Self::take).
    #[must_use]
    pub fn new(value: T) -> Self {
        #[cfg(mires)]
        {
            host_box_new(value)
        }
        #[cfg(not(mires))]
        {
            Self {
                inner: Rc::new(RefCell::new(Some(value))),
            }
        }
    }

    /// Borrows the contained value immutably for the duration of `f` without wrapping `f` in an
    /// `Option` state machine.
    ///
    /// Prefer this over [`with_ref`](Self::with_ref) when `f` implements `Fn(&T) -> R` (such as
    /// `Clone::clone` or stateless property readers).
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is currently mutably
    /// borrowed, or if its value has already been taken or dropped.
    #[inline(always)]
    pub fn with_ref_fn<R>(&self, f: impl Fn(&T) -> R) -> R {
        #[cfg(mires)]
        {
            host_box_ref(self.clone(), |val: &T| f(val))
        }
        #[cfg(not(mires))]
        {
            let guard = self
                .inner
                .try_borrow()
                .expect("mires HostBox is already mutably borrowed");
            let value = guard
                .as_ref()
                .expect("mires HostBox value was already taken or dropped");
            f(value)
        }
    }

    /// Borrows the contained value mutably for the duration of `f` without wrapping `f` in an
    /// `Option` state machine.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is already borrowed
    /// (immutably or mutably), or if its value has already been taken or dropped.
    #[inline(always)]
    pub fn with_mut_fn<R>(&self, mut f: impl FnMut(&mut T) -> R) -> R {
        #[cfg(mires)]
        {
            host_box_mut(self.clone(), |val: &mut T| f(val))
        }
        #[cfg(not(mires))]
        {
            let mut guard = self
                .inner
                .try_borrow_mut()
                .expect("mires HostBox is already borrowed");
            let value = guard
                .as_mut()
                .expect("mires HostBox value was already taken or dropped");
            f(value)
        }
    }

    /// Borrows the contained value immutably for the duration of `f`.
    ///
    /// Multiple nested or concurrent `with_ref` calls are permitted.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is currently mutably
    /// borrowed, or if its value has already been taken or dropped.
    #[inline(always)]
    pub fn with_ref<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(mires)]
        {
            host_box_ref(self.clone(), move |val: &T| f(val))
        }
        #[cfg(not(mires))]
        {
            let guard = self
                .inner
                .try_borrow()
                .expect("mires HostBox is already mutably borrowed");
            let value = guard
                .as_ref()
                .expect("mires HostBox value was already taken or dropped");
            f(value)
        }
    }

    /// Borrows the contained value mutably for the duration of `f`.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is already borrowed
    /// (immutably or mutably), or if its value has already been taken or dropped.
    #[inline(always)]
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(mires)]
        {
            host_box_mut(self.clone(), move |val: &mut T| f(val))
        }
        #[cfg(not(mires))]
        {
            let mut guard = self
                .inner
                .try_borrow_mut()
                .expect("mires HostBox is already borrowed");
            let value = guard
                .as_mut()
                .expect("mires HostBox value was already taken or dropped");
            f(value)
        }
    }

    /// Attempts to borrow the contained value immutably for the duration of `f`, returning a typed
    /// [`HostBoxError`] instead of panicking or throwing when the box is mutably borrowed or empty.
    pub fn try_with_ref<R>(&self, f: impl FnOnce(&T) -> R) -> Result<R, HostBoxError> {
        #[cfg(mires)]
        {
            let raw_state = crate::js_prop_get(self.as_value(), "$b");
            if let Ok(state) = raw_state.try_read::<i32>() {
                if state == -2 {
                    return Err(HostBoxError::Empty);
                }
                if state < 0 {
                    return Err(HostBoxError::Borrowed);
                }
            }
            Ok(self.with_ref(f))
        }
        #[cfg(not(mires))]
        {
            let guard = self
                .inner
                .try_borrow()
                .map_err(|_| HostBoxError::Borrowed)?;
            let value = guard.as_ref().ok_or(HostBoxError::Empty)?;
            Ok(f(value))
        }
    }

    /// Attempts to borrow the contained value mutably for the duration of `f`, returning a typed
    /// [`HostBoxError`] instead of panicking or throwing when the box is already borrowed or empty.
    pub fn try_with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R, HostBoxError> {
        #[cfg(mires)]
        {
            let raw_state = crate::js_prop_get(self.as_value(), "$b");
            if let Ok(state) = raw_state.try_read::<i32>() {
                if state == -2 {
                    return Err(HostBoxError::Empty);
                }
                if state != 0 {
                    return Err(HostBoxError::Borrowed);
                }
            }
            Ok(self.with_mut(f))
        }
        #[cfg(not(mires))]
        {
            let mut guard = self
                .inner
                .try_borrow_mut()
                .map_err(|_| HostBoxError::Borrowed)?;
            let value = guard.as_mut().ok_or(HostBoxError::Empty)?;
            Ok(f(value))
        }
    }

    /// Takes ownership of the contained value, leaving the box empty.
    ///
    /// Returns `None` if the value was already taken or dropped. On the `mires` target, taking
    /// unregisters the cell from the `FinalizationRegistry` so the caller now owns `T`'s drop
    /// lifecycle.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is currently borrowed.
    #[must_use]
    pub fn take(&self) -> Option<T> {
        #[cfg(mires)]
        {
            host_box_take(self.clone())
        }
        #[cfg(not(mires))]
        {
            self.inner
                .try_borrow_mut()
                .expect("mires HostBox cannot be taken while borrowed")
                .take()
        }
    }

    /// Consumes this handle and returns the contained value.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is currently borrowed or
    /// its value was already taken or dropped.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.take()
            .expect("mires HostBox value was already taken or dropped")
    }

    /// Deterministically runs `Drop` for the contained value if the box is still alive.
    ///
    /// This operation is idempotent: calling `drop_now` on an already taken or dropped box is a
    /// no-op.
    ///
    /// # Panics
    ///
    /// Panics (or throws a JS `Error` on the `mires` target) if the box is currently borrowed.
    pub fn drop_now(&self) {
        #[cfg(mires)]
        {
            host_box_drop(self.clone());
        }
        #[cfg(not(mires))]
        {
            // Release the `RefMut` guard before running `Drop` so `is_alive()` inside `T::drop`
            // observes `false` rather than a borrow panic, matching `__rt.box_drop`.
            let value = self
                .inner
                .try_borrow_mut()
                .expect("mires HostBox cannot be dropped while borrowed")
                .take();
            drop(value);
        }
    }

    /// Returns `true` if this box still holds a value (has neither been taken nor dropped).
    #[must_use]
    pub fn is_alive(&self) -> bool {
        #[cfg(mires)]
        {
            host_box_alive(self.clone())
        }
        #[cfg(not(mires))]
        {
            match self.inner.try_borrow() {
                Ok(guard) => guard.is_some(),
                // An active mutable borrow can only exist while the box holds a value.
                Err(_) => true,
            }
        }
    }

    /// Clones and returns the contained value without taking ownership from the box.
    ///
    /// # Panics
    ///
    /// Panics if the box is mutably borrowed or no longer alive.
    #[inline(always)]
    #[must_use]
    pub fn get_cloned(&self) -> T
    where
        T: Clone,
    {
        #[cfg(mires)]
        {
            host_box_val(self.clone())
        }
        #[cfg(not(mires))]
        {
            self.with_ref_fn(Clone::clone)
        }
    }

    /// Replaces the contained value with `value`, returning the previous value.
    ///
    /// # Panics
    ///
    /// Panics if the box is currently borrowed or no longer alive.
    pub fn set(&self, value: T) -> T {
        self.with_mut(|slot| core::mem::replace(slot, value))
    }

    /// Erases this box handle to an opaque [`JsValue`] suitable for passing into JS frameworks
    /// (such as SolidJS signals or React state).
    ///
    /// # Panics
    ///
    /// Always panics on native (`cfg(not(mires))`) targets.
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            self.handle.as_value()
        }
        #[cfg(not(mires))]
        {
            panic!("HostBox::as_value is only available on the mires JS target")
        }
    }

    /// Re-wraps an opaque [`JsValue`] previously obtained from [`HostBox::as_value`] without
    /// runtime type verification.
    ///
    /// # Panics
    ///
    /// Always panics on native (`cfg(not(mires))`) targets.
    #[must_use]
    pub fn from_value_unchecked(value: JsValue) -> Self {
        #[cfg(mires)]
        {
            Self {
                handle: HostHandle::from_value(value),
                _marker: PhantomData,
            }
        }
        #[cfg(not(mires))]
        {
            let _ = value;
            panic!("HostBox::from_value_unchecked is only available on the mires JS target")
        }
    }
}

impl<T> From<HostBox<T>> for JsValue {
    fn from(value: HostBox<T>) -> Self {
        value.as_value()
    }
}

#[doc(hidden)]
#[must_use]
#[cfg_attr(
    mires,
    allow(unsafe_code, reason = "host box marker link_section lowered by mires")
)]
#[cfg_attr(mires, unsafe(link_section = "mires.host.rawtojs"))]
#[cfg_attr(mires, inline(never))]
pub fn raw_into_js<T: 'static>(value: T) -> JsValue {
    #[cfg(mires)]
    {
        core::mem::forget(value);
        unreachable!("mires raw_into_js marker is only meaningful to mires")
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::raw_into_js is only available on the mires JS target")
    }
}

#[doc(hidden)]
#[must_use]
#[cfg_attr(
    mires,
    allow(unsafe_code, reason = "host box marker link_section lowered by mires")
)]
#[cfg_attr(mires, unsafe(link_section = "mires.host.rawfromjs"))]
#[cfg_attr(mires, inline(never))]
pub fn raw_from_js<T: 'static>(raw: JsValue) -> core::mem::ManuallyDrop<T> {
    #[cfg(mires)]
    {
        let _ = raw;
        unreachable!("mires raw_from_js marker is only meaningful to mires")
    }
    #[cfg(not(mires))]
    {
        let _ = raw;
        panic!("mires::raw_from_js is only available on the mires JS target")
    }
}

/// Type-directed shallow capture identity check used by React subscriber caching: compares
/// closure upvars (and single-field transparent wrappers) via strict `Object.is` for host/opaque
/// handles and scalars (never probing properties or triggering `Proxy` traps) while comparing
/// statically typed `Rc<T>` / `Arc<T>` captures by allocation identity in both dev and release
/// builds.
#[doc(hidden)]
#[must_use]
#[cfg_attr(
    mires,
    allow(unsafe_code, reason = "host marker link_section lowered by mires")
)]
#[cfg_attr(mires, unsafe(link_section = "mires.host.samecaptureidentity"))]
#[cfg_attr(mires, inline(never))]
pub fn same_capture_identity<T: 'static>(a: &T, b: &T) -> bool {
    #[cfg(mires)]
    {
        let _ = (a, b);
        unreachable!("mires same_capture_identity marker is only meaningful to mires")
    }
    #[cfg(not(mires))]
    {
        core::ptr::eq(a, b)
    }
}

/// Representation-opaque Rust-to-Rust carrier passing `value` through a `JsValue` envelope
/// (e.g. React component props `{ __p }`). Unlike [`raw_into_js`], JavaScript must NEVER inspect
/// the representation of the returned `JsValue`; it may only pass it back to [`opaque_from_js`]
/// with the exact same `T`.
#[doc(hidden)]
#[must_use]
#[cfg_attr(
    mires,
    allow(unsafe_code, reason = "host box marker link_section lowered by mires")
)]
#[cfg_attr(mires, unsafe(link_section = "mires.host.opaquetojs"))]
#[cfg_attr(mires, inline(never))]
pub fn opaque_into_js<T: 'static>(value: T) -> JsValue {
    #[cfg(mires)]
    {
        core::mem::forget(value);
        unreachable!("mires opaque_into_js marker is only meaningful to mires")
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::opaque_into_js is only available on the mires JS target")
    }
}

/// Recovers a value previously wrapped by [`opaque_into_js`] without pinning `T`'s internal
/// compiler representation to a JS boundary shape.
#[doc(hidden)]
#[must_use]
#[cfg_attr(
    mires,
    allow(unsafe_code, reason = "host box marker link_section lowered by mires")
)]
#[cfg_attr(mires, unsafe(link_section = "mires.host.opaquefromjs"))]
#[cfg_attr(mires, inline(never))]
pub fn opaque_from_js<T: 'static>(raw: JsValue) -> core::mem::ManuallyDrop<T> {
    #[cfg(mires)]
    {
        let _ = raw;
        unreachable!("mires opaque_from_js marker is only meaningful to mires")
    }
    #[cfg(not(mires))]
    {
        let _ = raw;
        panic!("mires::opaque_from_js is only available on the mires JS target")
    }
}

// ---------------------------------------------------------------------------------------------
// `mires` target markers lowered by `mires-link/src/lower/js/host_box.rs`
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxval")]
#[inline(never)]
fn host_box_val<T: Clone>(cell: HostBox<T>) -> T {
    cell.with_ref_fn(Clone::clone)
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxnew")]
#[inline(never)]
fn host_box_new<T>(value: T) -> HostBox<T> {
    // Calling `drop(value)` before `unreachable!` forces rustc's monomorphization collector to
    // emit `drop_in_place::<T>` even if `T` is never dropped on the Rust stack.
    drop(value);
    unreachable!("mires HostBox markers are only meaningful to mires")
}

#[cfg(mires)]
#[inline(never)]
fn dummy_ref<'a, T: 'a>(_witness: &'a ()) -> &'a T {
    unreachable!("mires HostBox markers are only meaningful to mires")
}

#[cfg(mires)]
#[inline(never)]
fn dummy_mut<'a, T: 'a>(_witness: &'a mut ()) -> &'a mut T {
    unreachable!("mires HostBox markers are only meaningful to mires")
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxref")]
#[inline(never)]
fn host_box_ref<T, R, F>(cell: HostBox<T>, f: F) -> R
where
    F: FnOnce(&T) -> R,
{
    // Keeping a live `drop(f)` branch behind the `#[inline(never)]` marker `host_box_alive`
    // forces rustc's monomorphizer to emit `drop_in_place::<F>` even under `panic = abort`
    // (needed when `box_ref` rejects a dead/mutably-borrowed box before invoking `f`).
    if host_box_alive(cell) {
        let witness = ();
        f(dummy_ref(&witness))
    } else {
        drop(f);
        unreachable!("mires HostBox markers are only meaningful to mires")
    }
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxmut")]
#[inline(never)]
fn host_box_mut<T, R, F>(cell: HostBox<T>, f: F) -> R
where
    F: FnOnce(&mut T) -> R,
{
    if host_box_alive(cell) {
        let mut witness = ();
        f(dummy_mut(&mut witness))
    } else {
        drop(f);
        unreachable!("mires HostBox markers are only meaningful to mires")
    }
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxtake")]
#[inline(never)]
fn host_box_take<T>(cell: HostBox<T>) -> Option<T> {
    let _ = cell;
    None
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxdrop")]
#[inline(never)]
fn host_box_drop<T>(cell: HostBox<T>) {
    let _ = cell;
}

#[cfg(mires)]
#[allow(unsafe_code, reason = "host box marker link_section lowered by mires")]
#[unsafe(link_section = "mires.host.boxalive")]
#[inline(never)]
fn host_box_alive<T>(cell: HostBox<T>) -> bool {
    let _ = cell;
    false
}

#[cfg(all(not(mires), test))]
mod tests {
    use alloc::rc::Rc;
    use alloc::string::String;
    use alloc::vec;
    use core::cell::Cell;

    use super::{HostBox, HostBoxError};

    struct DropCounter {
        id: u32,
        drops: Rc<Cell<usize>>,
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn basic_lifecycle_clone_ref_mut_set_get_cloned_and_take() {
        let b1 = HostBox::new(vec![1_i32, 2, 3]);
        let b2 = b1.clone();
        assert!(b1.is_alive());
        assert!(b2.is_alive());

        // Shared borrows can nest across cloned handles.
        let sum = b1.with_ref(|v1| b2.with_ref(|v2| v1.iter().sum::<i32>() + v2.len() as i32));
        assert_eq!(sum, 9);

        // Mutation through one handle is visible through all clones.
        b2.with_mut(|v| {
            assert!(b1.is_alive());
            v.push(4);
        });
        assert_eq!(b1.get_cloned(), vec![1, 2, 3, 4]);

        let prev = b1.set(vec![10, 20]);
        assert_eq!(prev, vec![1, 2, 3, 4]);
        assert_eq!(b2.get_cloned(), vec![10, 20]);

        // Taking empties the cell for every clone; subsequent take returns None.
        let taken = b2.take();
        assert_eq!(taken, Some(vec![10, 20]));
        assert!(!b1.is_alive());
        assert!(!b2.is_alive());
        assert_eq!(b1.take(), None);
        assert_eq!(b2.take(), None);
    }

    #[test]
    fn into_inner_and_default_work() {
        let d: HostBox<String> = HostBox::default();
        assert_eq!(d.get_cloned(), "");
        let _ = d.set(String::from("hello"));
        assert_eq!(d.into_inner(), "hello");
    }

    #[test]
    fn drop_now_is_idempotent_and_runs_drop_once() {
        let drops = Rc::new(Cell::new(0));
        let b1 = HostBox::new(DropCounter {
            id: 7,
            drops: Rc::clone(&drops),
        });
        let b2 = b1.clone();
        assert_eq!(b1.with_ref(|d| d.id), 7);
        assert_eq!(drops.get(), 0);

        b1.drop_now();
        assert_eq!(drops.get(), 1);
        assert!(!b1.is_alive());
        assert!(!b2.is_alive());

        // Second drop_now and dropping handles must not run Drop again.
        b2.drop_now();
        drop(b1);
        drop(b2);
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn drop_now_marks_box_dead_before_running_destructor() {
        use core::cell::RefCell;

        struct SelfObservingDrop {
            drops: Rc<Cell<usize>>,
            self_box: Rc<RefCell<Option<HostBox<SelfObservingDrop>>>>,
            observed_alive: Rc<Cell<Option<bool>>>,
        }

        impl Drop for SelfObservingDrop {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
                if let Some(handle) = self.self_box.borrow().as_ref() {
                    self.observed_alive.set(Some(handle.is_alive()));
                }
            }
        }

        let drops = Rc::new(Cell::new(0));
        let observed = Rc::new(Cell::new(None));
        let self_box = Rc::new(RefCell::new(None));
        let b = HostBox::new(SelfObservingDrop {
            drops: Rc::clone(&drops),
            self_box: Rc::clone(&self_box),
            observed_alive: Rc::clone(&observed),
        });
        *self_box.borrow_mut() = Some(b.clone());
        assert!(b.is_alive());
        b.drop_now();
        // Break the test cycle after drop_now so Rc refcounts clean up cleanly.
        *self_box.borrow_mut() = None;
        assert_eq!(drops.get(), 1);
        assert_eq!(observed.get(), Some(false));
        assert!(!b.is_alive());
    }

    #[test]
    fn drop_runs_when_last_host_handle_drops_without_take_or_drop_now() {
        let drops = Rc::new(Cell::new(0));
        {
            let b1 = HostBox::new(DropCounter {
                id: 9,
                drops: Rc::clone(&drops),
            });
            let b2 = b1.clone();
            drop(b1);
            assert_eq!(drops.get(), 0);
            drop(b2);
        }
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn zst_host_box_tracks_alive_and_taken_state() {
        let z = HostBox::new(());
        assert!(z.is_alive());
        z.with_ref(|()| {});
        z.with_mut(|()| {});
        assert_eq!(z.take(), Some(()));
        assert!(!z.is_alive());
        assert_eq!(z.take(), None);
        z.drop_now();
    }

    #[test]
    #[should_panic(expected = "already borrowed")]
    fn reentrant_with_mut_inside_with_ref_panics() {
        let b = HostBox::new(1_i32);
        b.with_ref(|_| {
            b.with_mut(|x| *x += 1);
        });
    }

    #[test]
    #[should_panic(expected = "already mutably borrowed")]
    fn reentrant_with_ref_inside_with_mut_panics() {
        let b = HostBox::new(1_i32);
        b.with_mut(|_| {
            let _ = b.with_ref(|x| *x);
        });
    }

    #[test]
    #[should_panic(expected = "already borrowed")]
    fn reentrant_with_mut_inside_with_mut_panics() {
        let b = HostBox::new(1_i32);
        b.with_mut(|_| {
            b.with_mut(|x| *x += 1);
        });
    }

    #[test]
    #[should_panic(expected = "cannot be taken while borrowed")]
    fn take_while_borrowed_panics() {
        let b = HostBox::new(1_i32);
        b.with_ref(|_| {
            let _ = b.take();
        });
    }

    #[test]
    #[should_panic(expected = "cannot be dropped while borrowed")]
    fn drop_now_while_borrowed_panics() {
        let b = HostBox::new(1_i32);
        b.with_mut(|_| {
            b.drop_now();
        });
    }

    #[test]
    #[should_panic(expected = "already taken or dropped")]
    fn with_ref_after_take_panics() {
        let b = HostBox::new(1_i32);
        assert_eq!(b.take(), Some(1));
        let _ = b.with_ref(|x| *x);
    }

    #[test]
    #[should_panic(expected = "already taken or dropped")]
    fn into_inner_after_drop_now_panics() {
        let b = HostBox::new(1_i32);
        b.drop_now();
        let _ = b.into_inner();
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn as_value_panics_on_native_host() {
        let b = HostBox::new(1_i32);
        let _ = b.as_value();
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn from_value_unchecked_panics_on_native_host() {
        let _b: HostBox<i32> = HostBox::from_value_unchecked(crate::JsValue::from_raw(0));
    }

    #[test]
    fn non_static_closures_and_fn_once_captures_work() {
        let b = HostBox::new(10_i32);
        let mut outside = 5_i32;
        b.with_ref(|x| outside += *x);
        assert_eq!(outside, 15);

        let owned = String::from("moved");
        let len = b.with_mut(move |x| {
            *x += owned.len() as i32;
            drop(owned);
            *x
        });
        assert_eq!(len, 15);

        fn add_one(x: &i32) -> i32 {
            *x + 1
        }
        let fp: fn(&i32) -> i32 = add_one;
        assert_eq!(b.with_ref(fp), 16);
        assert_eq!(b.with_ref_fn(fp), 16);
        assert_eq!(b.with_ref_fn(|x| *x + 2), 17);
        let after_mut = b.with_mut_fn(|x| {
            *x += 5;
            *x
        });
        assert_eq!(after_mut, 20);
        assert_eq!(b.get_cloned(), 20);
    }

    #[test]
    fn try_with_ref_and_try_with_mut_distinguish_borrowed_and_empty() {
        let b = HostBox::new(10_i32);
        assert_eq!(b.try_with_ref(|x| *x + 1), Ok(11));
        assert_eq!(
            b.try_with_mut(|x| {
                *x += 5;
                *x
            }),
            Ok(15)
        );

        // Shared borrow permits nested `try_with_ref`, rejects `try_with_mut` as `Borrowed`.
        b.with_ref(|_| {
            assert_eq!(b.try_with_ref(|x| *x), Ok(15));
            assert_eq!(b.try_with_mut(|x| *x), Err(HostBoxError::Borrowed));
        });

        // Mutable borrow rejects both `try_with_ref` and `try_with_mut` as `Borrowed`.
        b.with_mut(|_| {
            assert_eq!(b.try_with_ref(|x| *x), Err(HostBoxError::Borrowed));
            assert_eq!(b.try_with_mut(|x| *x), Err(HostBoxError::Borrowed));
        });

        // Empty box returns `Empty` for both.
        assert_eq!(b.take(), Some(15));
        assert_eq!(b.try_with_ref(|x| *x), Err(HostBoxError::Empty));
        assert_eq!(b.try_with_mut(|x| *x), Err(HostBoxError::Empty));
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn raw_into_js_panics_on_native_host() {
        let _ = super::raw_into_js(42_i32);
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn raw_from_js_panics_on_native_host() {
        let _ = super::raw_from_js::<i32>(crate::JsValue::from_raw(0));
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn opaque_into_js_panics_on_native_host() {
        let _ = super::opaque_into_js(42_i32);
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn opaque_from_js_panics_on_native_host() {
        let _ = super::opaque_from_js::<i32>(crate::JsValue::from_raw(0));
    }
}
