//! Panic support in the standard library.

use crate::any::Any;
use crate::boxed::Box;
use crate::fmt;
use crate::string::String;
use crate::thread::Result;

pub use core_crate::panic::{AssertUnwindSafe, Location, RefUnwindSafe, UnwindSafe};
#[doc(hidden)]
pub use core_crate::panic::{panic_2015, panic_2021};

/// Information about a panic passed to a panic hook.
#[derive(Debug)]
pub struct PanicHookInfo<'a> {
    payload: &'a (dyn Any + Send),
    location: &'static Location<'static>,
    can_unwind: bool,
}

/// Deprecated alias for [`PanicHookInfo`].
#[deprecated(since = "1.82.0", note = "use `PanicHookInfo` instead")]
pub type PanicInfo<'a> = PanicHookInfo<'a>;

impl<'a> PanicHookInfo<'a> {
    #[inline]
    pub(crate) fn new(
        payload: &'a (dyn Any + Send),
        location: &'static Location<'static>,
        can_unwind: bool,
    ) -> Self {
        PanicHookInfo {
            payload,
            location,
            can_unwind,
        }
    }

    /// Returns the payload associated with the panic.
    #[must_use]
    #[inline]
    pub fn payload(&self) -> &(dyn Any + Send) {
        self.payload
    }

    /// Returns the payload as a `&str` if it is a `&'static str` or `String`.
    #[must_use]
    #[inline]
    pub fn payload_as_str(&self) -> Option<&str> {
        if let Some(s) = self.payload.downcast_ref::<&str>() {
            Some(s)
        } else if let Some(s) = self.payload.downcast_ref::<String>() {
            Some(s.as_str())
        } else {
            None
        }
    }

    /// Returns the source location where the panic originated.
    #[must_use]
    #[inline]
    pub fn location(&self) -> Option<&'static Location<'static>> {
        Some(self.location)
    }

    /// Returns whether unwinding is permitted from this panic.
    #[must_use]
    #[inline]
    pub fn can_unwind(&self) -> bool {
        self.can_unwind
    }
}

impl fmt::Display for PanicHookInfo<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("panicked at ")?;
        self.location.fmt(f)?;
        if let Some(msg) = self.payload_as_str() {
            f.write_str(":\n")?;
            f.write_str(msg)?;
        }
        Ok(())
    }
}

/// Registers a custom panic hook, replacing the previously registered hook.
///
/// # Panics
///
/// Panics if called from a panicking thread.
pub fn set_hook(hook: Box<dyn Fn(&PanicHookInfo<'_>) + 'static + Sync + Send>) {
    crate::panicking::set_hook(hook);
}

/// Unregisters the current panic hook and returns it, registering the default hook in its place.
///
/// # Panics
///
/// Panics if called from a panicking thread.
#[must_use]
pub fn take_hook() -> Box<dyn Fn(&PanicHookInfo<'_>) + 'static + Sync + Send> {
    crate::panicking::take_hook()
}

/// Replaces the current panic hook with a new hook that receives the previous hook and the
/// [`PanicHookInfo`].
///
/// # Panics
///
/// Panics if called from a panicking thread.
pub fn update_hook<F>(hook_fn: F)
where
    F: Fn(&(dyn Fn(&PanicHookInfo<'_>) + Send + Sync + 'static), &PanicHookInfo<'_>)
        + Sync
        + Send
        + 'static,
{
    crate::panicking::update_hook(hook_fn);
}

/// Invokes a closure, capturing the cause of an unwinding panic if one occurs.
pub fn catch_unwind<F: FnOnce() -> R + UnwindSafe, R>(f: F) -> Result<R> {
    crate::panicking::catch_unwind(f)
}

/// Triggers a panic with the given payload without invoking a panic hook.
pub fn resume_unwind(payload: Box<dyn Any + Send>) -> ! {
    crate::panicking::resume_unwind(payload)
}

/// Panics the current thread with an arbitrary `Any + Send` payload.
#[inline]
#[track_caller]
pub fn panic_any<M: 'static + Any + Send>(msg: M) -> ! {
    crate::panicking::begin_panic(msg)
}

impl<T: ?Sized> UnwindSafe for crate::sync::Mutex<T> {}
impl<T: ?Sized> RefUnwindSafe for crate::sync::Mutex<T> {}
impl<T: ?Sized> UnwindSafe for crate::sync::RwLock<T> {}
impl<T: ?Sized> RefUnwindSafe for crate::sync::RwLock<T> {}
impl UnwindSafe for crate::sync::Once {}
impl RefUnwindSafe for crate::sync::Once {}
impl<T: UnwindSafe> UnwindSafe for crate::sync::OnceLock<T> {}
impl<T: RefUnwindSafe + UnwindSafe> RefUnwindSafe for crate::sync::OnceLock<T> {}
impl<T: UnwindSafe, F: UnwindSafe> UnwindSafe for crate::sync::LazyLock<T, F> {}
impl<T: RefUnwindSafe + UnwindSafe, F: UnwindSafe> RefUnwindSafe for crate::sync::LazyLock<T, F> {}
impl<K, V, S> UnwindSafe for crate::collections::HashMap<K, V, S>
where
    K: UnwindSafe,
    V: UnwindSafe,
    S: UnwindSafe,
{
}
impl<K, V, S> RefUnwindSafe for crate::collections::HashMap<K, V, S>
where
    K: RefUnwindSafe,
    V: RefUnwindSafe,
    S: RefUnwindSafe,
{
}
