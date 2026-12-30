//! One-time initialization primitives: `Once`, `OnceState`, `OnceLock`, and `LazyLock`.

use crate::cell::UnsafeCell;
use crate::fmt;
use crate::ops::Deref;

// Non-transparent single-field wrapper so `&self.state` stays a thin indirect JS object
// reference (`PointerForm::Thin`) instead of allocating a `{ $b, $o }` field slot on every
// read/write (matching `patches/0029-native-refcell.patch`).
struct FlagCell<T> {
    value: UnsafeCell<T>,
}

impl<T: Copy> FlagCell<T> {
    #[inline(always)]
    const fn new(value: T) -> Self {
        Self {
            value: UnsafeCell::new(value),
        }
    }

    #[inline(always)]
    fn get(&self) -> T {
        // SAFETY: `mires` targets single-threaded JS (`singlethread = true`), so no
        // cross-thread data race can occur; `T: Copy` ensures reading does not move out.
        unsafe { *UnsafeCell::raw_get(&raw const self.value) }
    }

    #[inline(always)]
    fn set(&self, val: T) {
        // SAFETY: `mires` targets single-threaded JS (`singlethread = true`), and no
        // references into `self.value` are ever handed out.
        unsafe {
            *UnsafeCell::raw_get(&raw const self.value) = val;
        }
    }
}

/// State yielded to [`Once::call_once_force`].
#[derive(Debug)]
pub struct OnceState {
    poisoned: bool,
}

impl OnceState {
    /// Returns `true` if the associated [`Once`] was poisoned prior to this invocation.
    #[must_use]
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum OncePhase {
    Incomplete,
    Running,
    Complete,
    Poisoned,
}

/// A synchronization primitive for running a one-time global initialization.
pub struct Once {
    state: FlagCell<OncePhase>,
}

/// Initialization value for static [`Once`] values.
#[deprecated(since = "1.38.0", note = "the `Once::new()` function is now preferred")]
pub const ONCE_INIT: Once = Once::new();

// SAFETY: `mires` targets single-threaded JS execution (`singlethread = true`).
unsafe impl Sync for Once {}
// SAFETY: `mires` targets single-threaded JS execution (`singlethread = true`).
unsafe impl Send for Once {}

impl Once {
    /// Creates a new `Once` value.
    #[must_use]
    #[inline]
    pub const fn new() -> Once {
        Once {
            state: FlagCell::new(OncePhase::Incomplete),
        }
    }

    /// Performs an initialization routine once and only once.
    #[inline]
    pub fn call_once<F>(&self, f: F)
    where
        F: FnOnce(),
    {
        if self.state.get() == OncePhase::Complete {
            return;
        }
        self.call_once_slow(false, |_| f());
    }

    /// Performs the same function as [`call_once`](Once::call_once) except ignores poisoning.
    #[inline]
    pub fn call_once_force<F>(&self, f: F)
    where
        F: FnOnce(&OnceState),
    {
        if self.state.get() == OncePhase::Complete {
            return;
        }
        self.call_once_slow(true, f);
    }

    #[cold]
    fn call_once_slow<F>(&self, ignore_poisoning: bool, f: F)
    where
        F: FnOnce(&OnceState),
    {
        let poisoned = match self.state.get() {
            OncePhase::Running => panic!("Once instance cannot be re-entered recursively"),
            OncePhase::Poisoned if !ignore_poisoning => {
                panic!("Once instance has previously been poisoned")
            }
            OncePhase::Poisoned => true,
            OncePhase::Incomplete | OncePhase::Complete => false,
        };
        struct FinishGuard<'a> {
            state: &'a FlagCell<OncePhase>,
            done: bool,
        }
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                if !self.done {
                    self.state.set(OncePhase::Poisoned);
                }
            }
        }
        self.state.set(OncePhase::Running);
        let mut guard = FinishGuard {
            state: &self.state,
            done: false,
        };
        let once_state = OnceState { poisoned };
        f(&once_state);
        guard.done = true;
        self.state.set(OncePhase::Complete);
    }

    /// Returns `true` if some `call_once` call has completed successfully.
    #[must_use]
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.state.get() == OncePhase::Complete
    }

    /// Blocks until initialization has completed (panics if incomplete/poisoned on single-threaded JS).
    #[inline]
    pub fn wait(&self) {
        match self.state.get() {
            OncePhase::Complete => {}
            OncePhase::Poisoned => panic!("Once instance has previously been poisoned"),
            OncePhase::Incomplete | OncePhase::Running => {
                panic!("Once::wait would deadlock on single-threaded JavaScript target")
            }
        }
    }

    /// Blocks until initialization has completed, ignoring poisoning.
    #[inline]
    pub fn wait_force(&self) {
        if self.state.get() != OncePhase::Complete {
            panic!("Once::wait_force would deadlock on single-threaded JavaScript target");
        }
    }
}

impl Default for Once {
    #[inline]
    fn default() -> Once {
        Once::new()
    }
}

impl fmt::Debug for Once {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Once").finish_non_exhaustive()
    }
}

enum OnceLockState<T> {
    Uninit,
    Initializing,
    Init(T),
}

/// A synchronization primitive which can nominally be written to only once.
pub struct OnceLock<T> {
    state: UnsafeCell<OnceLockState<T>>,
}

// SAFETY: `mires` targets single-threaded JS (`singlethread = true`); `OnceLock`
// only hands out shared `&T` once initialized and never mutates afterward.
unsafe impl<T: Send> Send for OnceLock<T> {}
// SAFETY: Same single-threaded guarantee.
unsafe impl<T: Sync + Send> Sync for OnceLock<T> {}

impl<T> OnceLock<T> {
    /// Creates a new empty cell.
    #[must_use]
    #[inline]
    pub const fn new() -> OnceLock<T> {
        OnceLock {
            state: UnsafeCell::new(OnceLockState::Uninit),
        }
    }

    /// Gets a reference to the underlying value, if initialized.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        // SAFETY: Single-threaded; once initialized the `OnceLockState::Init` payload is never
        // mutated through `&self`, and no mutable reference exists during reads.
        unsafe {
            match &*UnsafeCell::raw_get(&raw const self.state) {
                OnceLockState::Init(val) => Some(val),
                OnceLockState::Uninit | OnceLockState::Initializing => None,
            }
        }
    }

    /// Gets a mutable reference to the underlying value, if initialized.
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        match self.state.get_mut() {
            OnceLockState::Init(val) => Some(val),
            OnceLockState::Uninit | OnceLockState::Initializing => None,
        }
    }

    /// Blocks the current thread until the cell is initialized, then returns a reference.
    #[inline]
    pub fn wait(&self) -> &T {
        match self.get() {
            Some(val) => val,
            None => panic!("OnceLock::wait would deadlock on single-threaded JavaScript target"),
        }
    }

    /// Sets the contents of this cell to `value`.
    #[inline]
    pub fn set(&self, value: T) -> Result<(), T> {
        let mut value = Some(value);
        self.get_or_init(|| value.take().unwrap());
        match value {
            None => Ok(()),
            Some(v) => Err(v),
        }
    }

    /// Gets the contents of the cell, initializing it with `f` if empty.
    #[inline]
    pub fn get_or_init<F>(&self, f: F) -> &T
    where
        F: FnOnce() -> T,
    {
        self.get_or_init_with_msg(f, "re-entrant initialization of OnceLock")
    }

    /// Gets the contents of the cell, initializing it with `f` if empty, and panicking with
    /// `reentry_msg` if initialization is re-entered recursively.
    #[inline]
    pub(crate) fn get_or_init_with_msg<F>(&self, f: F, reentry_msg: &'static str) -> &T
    where
        F: FnOnce() -> T,
    {
        if let Some(val) = self.get() {
            return val;
        }
        self.init_slow(f, reentry_msg)
    }

    /// Gets the contents of the cell if already initialized; otherwise, if `init` carries a
    /// direct value, moves that value into the cell without running `f`, else initializes with `f`.
    #[inline]
    pub(crate) fn get_or_init_or_insert<F>(
        &self,
        init: Option<&mut Option<T>>,
        f: F,
        reentry_msg: &'static str,
    ) -> &T
    where
        F: FnOnce() -> T,
    {
        if let Some(val) = self.get() {
            return val;
        }
        if let Some(slot) = init {
            if let Some(val) = slot.take() {
                return self.init_slow(|| val, reentry_msg);
            }
        }
        self.init_slow(f, reentry_msg)
    }

    #[cold]
    fn init_slow<F>(&self, f: F, reentry_msg: &'static str) -> &T
    where
        F: FnOnce() -> T,
    {
        // SAFETY: Single-threaded execution; no live references into `state` exist before
        // `OnceLockState::Init` is entered.
        unsafe {
            match &*UnsafeCell::raw_get(&raw const self.state) {
                OnceLockState::Initializing => {
                    crate::panicking::panic_with_static_str(reentry_msg);
                }
                OnceLockState::Init(val) => return val,
                OnceLockState::Uninit => {}
            }
            *UnsafeCell::raw_get(&raw const self.state) = OnceLockState::Initializing;
        }
        struct ResetGuard<'a, T>(&'a OnceLock<T>);
        impl<T> Drop for ResetGuard<'_, T> {
            fn drop(&mut self) {
                // SAFETY: Single-threaded; only runs if `f()` unwinds before completion, resetting
                // `Initializing` back to `Uninit` so initialization can be retried.
                unsafe {
                    *UnsafeCell::raw_get(&raw const self.0.state) = OnceLockState::Uninit;
                }
            }
        }
        let guard = ResetGuard(self);
        let val = f();
        crate::mem::forget(guard);
        // SAFETY: Single-threaded and guarded against re-entry (`Initializing`); no reference into
        // `state` exists yet.
        unsafe {
            *UnsafeCell::raw_get(&raw const self.state) = OnceLockState::Init(val);
            match &*UnsafeCell::raw_get(&raw const self.state) {
                OnceLockState::Init(val) => val,
                OnceLockState::Uninit | OnceLockState::Initializing => unreachable!(),
            }
        }
    }

    /// Takes the value out of this `OnceLock`, moving it back to an uninitialized state.
    #[inline]
    pub fn take(&mut self) -> Option<T> {
        match crate::mem::replace(self.state.get_mut(), OnceLockState::Uninit) {
            OnceLockState::Init(val) => Some(val),
            OnceLockState::Uninit | OnceLockState::Initializing => None,
        }
    }

    /// Consumes the `OnceLock`, returning the wrapped value.
    #[inline]
    pub fn into_inner(self) -> Option<T> {
        match self.state.into_inner() {
            OnceLockState::Init(val) => Some(val),
            OnceLockState::Uninit | OnceLockState::Initializing => None,
        }
    }
}

impl<T> Default for OnceLock<T> {
    #[inline]
    fn default() -> OnceLock<T> {
        OnceLock::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for OnceLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_tuple("OnceLock");
        match self.get() {
            Some(v) => d.field(v),
            None => d.field(&format_args!("<uninit>")),
        };
        d.finish()
    }
}

impl<T: Clone> Clone for OnceLock<T> {
    #[inline]
    fn clone(&self) -> OnceLock<T> {
        let cell = OnceLock::new();
        if let Some(value) = self.get() {
            let _ = cell.set(value.clone());
        }
        cell
    }
}

impl<T> From<T> for OnceLock<T> {
    #[inline]
    fn from(value: T) -> Self {
        OnceLock {
            state: UnsafeCell::new(OnceLockState::Init(value)),
        }
    }
}

impl<T: PartialEq> PartialEq for OnceLock<T> {
    #[inline]
    fn eq(&self, other: &OnceLock<T>) -> bool {
        self.get() == other.get()
    }
}

impl<T: Eq> Eq for OnceLock<T> {}

enum LazyState<T, F> {
    Uninit(F),
    Poisoned,
    Init(T),
}

/// A value which is initialized on the first access.
pub struct LazyLock<T, F = fn() -> T> {
    state: UnsafeCell<LazyState<T, F>>,
}

// SAFETY: `mires` targets single-threaded JS (`singlethread = true`); initialization
// transitions through `Poisoned` so re-entrancy panics instead of aliasing.
unsafe impl<T: Send + Sync, F: Send> Sync for LazyLock<T, F> {}
// SAFETY: Matches upstream `std` `Send` bound.
unsafe impl<T: Send, F: Send> Send for LazyLock<T, F> {}

impl<T, F> LazyLock<T, F> {
    /// Creates a new lazy value with the given initializing function.
    #[inline]
    pub const fn new(f: F) -> LazyLock<T, F> {
        LazyLock {
            state: UnsafeCell::new(LazyState::Uninit(f)),
        }
    }
}

impl<T, F: FnOnce() -> T> LazyLock<T, F> {
    /// Forces the evaluation of this lazy value and returns a reference to the result.
    #[inline]
    pub fn force(this: &LazyLock<T, F>) -> &T {
        // SAFETY: Single-threaded execution; we check the tag and only mutate
        // when transitioning from `Uninit` to `Poisoned` to `Init`.
        unsafe {
            match &*UnsafeCell::raw_get(&raw const this.state) {
                LazyState::Init(val) => val,
                LazyState::Poisoned => {
                    panic!("LazyLock instance has previously been poisoned")
                }
                LazyState::Uninit(_) => Self::force_slow(this),
            }
        }
    }

    #[cold]
    fn force_slow(this: &LazyLock<T, F>) -> &T {
        // SAFETY: Single-threaded; no live references into `state` exist when `Uninit`.
        let f = unsafe {
            match crate::mem::replace(
                &mut *UnsafeCell::raw_get(&raw const this.state),
                LazyState::Poisoned,
            ) {
                LazyState::Uninit(f) => f,
                LazyState::Poisoned => panic!("LazyLock instance has previously been poisoned"),
                LazyState::Init(_) => unreachable!(),
            }
        };
        let value = f();
        // SAFETY: Single-threaded; `state` is `Poisoned` with no references into it.
        unsafe {
            *UnsafeCell::raw_get(&raw const this.state) = LazyState::Init(value);
            match &*UnsafeCell::raw_get(&raw const this.state) {
                LazyState::Init(val) => val,
                _ => unreachable!(),
            }
        }
    }

    /// Forces the evaluation of this lazy value and returns a mutable reference.
    #[inline]
    pub fn force_mut(this: &mut LazyLock<T, F>) -> &mut T {
        let _ = Self::force(this);
        match this.state.get_mut() {
            LazyState::Init(val) => val,
            _ => unreachable!(),
        }
    }
}

impl<T, F: FnOnce() -> T> Deref for LazyLock<T, F> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        LazyLock::force(self)
    }
}

impl<T: Default> Default for LazyLock<T> {
    #[inline]
    fn default() -> LazyLock<T> {
        LazyLock::new(T::default)
    }
}

impl<T: fmt::Debug, F> fmt::Debug for LazyLock<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_tuple("LazyLock");
        // SAFETY: Single-threaded read of the state tag.
        let val = unsafe {
            match &*UnsafeCell::raw_get(&raw const self.state) {
                LazyState::Init(v) => Some(v),
                _ => None,
            }
        };
        match val {
            Some(v) => d.field(v),
            None => d.field(&format_args!("<uninit>")),
        };
        d.finish()
    }
}
