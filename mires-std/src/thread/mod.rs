//! Thread support for single-threaded JavaScript targets.
//!
//! Provides working [`LocalKey`], [`panicking`], [`current`], [`Thread`],
//! [`ThreadId`], [`yield_now`], and [`available_parallelism`], while
//! [`spawn`] and [`Builder::spawn`] honestly report unsupported errors just
//! like upstream `wasm32-unknown-unknown`.

mod local;

use crate::any::Any;
use crate::boxed::Box;
use crate::io;
use crate::marker::PhantomData;
use crate::num::{NonZeroU64, NonZeroUsize};
use crate::string::String;
use crate::sync::atomic::{AtomicBool, Ordering};
use crate::time::Duration;

pub use local::{__ConstLocalStorage, __LazyLocalStorage, AccessError, LocalKey};

/// Single-permit parking token for the sole JS main thread.
///
/// Matches Rust's `std::thread::park` / `Thread::unpark` token contract: `unpark` makes the
/// permit available, and a subsequent `park` consumes it and returns immediately (enabling
/// self-waking single-threaded `block_on` executors). Only parking without an available permit
/// would genuinely deadlock on single-threaded JS.
static MAIN_PARK_TOKEN: AtomicBool = AtomicBool::new(false);

/// A specialized [`core::result::Result`] type for threads and [`crate::panic::catch_unwind`].
pub type Result<T> = core_crate::result::Result<T, Box<dyn Any + Send + 'static>>;

/// A unique identifier for a running thread.
#[derive(Eq, PartialEq, Clone, Copy, Hash, Debug)]
pub struct ThreadId(NonZeroU64);

/// A handle to a thread.
#[derive(Clone, Debug)]
pub struct Thread {
    id: ThreadId,
}

impl Thread {
    /// Atomically makes the handle's token available.
    #[inline]
    pub fn unpark(&self) {
        MAIN_PARK_TOKEN.store(true, Ordering::Release);
    }

    /// Gets the thread's unique identifier.
    #[must_use]
    #[inline]
    pub fn id(&self) -> ThreadId {
        self.id
    }

    /// Gets the thread's name (`Some("main")` on the single JS thread).
    #[must_use]
    #[inline]
    pub fn name(&self) -> Option<&str> {
        Some("main")
    }
}

/// An owned permission to join on a thread (cannot be created on single-threaded JS).
#[derive(Debug)]
pub struct JoinHandle<T> {
    _marker: PhantomData<T>,
}

impl<T> JoinHandle<T> {
    /// Extracts a handle to the underlying thread.
    #[must_use]
    pub fn thread(&self) -> &Thread {
        unreachable!("JoinHandle cannot be constructed on single-threaded JavaScript")
    }

    /// Waits for the associated thread to finish.
    pub fn join(self) -> Result<T> {
        unreachable!("JoinHandle cannot be constructed on single-threaded JavaScript")
    }

    /// Checks if the associated thread has finished running.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        unreachable!("JoinHandle cannot be constructed on single-threaded JavaScript")
    }
}

/// Thread factory, which can be used to configure the properties of a new thread.
#[derive(Debug, Default)]
pub struct Builder {
    name: Option<String>,
    stack_size: Option<usize>,
}

impl Builder {
    /// Generates the base configuration for spawning a thread.
    #[must_use]
    #[inline]
    pub fn new() -> Builder {
        Builder {
            name: None,
            stack_size: None,
        }
    }

    /// Names the thread-to-be.
    #[must_use]
    #[inline]
    pub fn name(mut self, name: String) -> Builder {
        self.name = Some(name);
        self
    }

    /// Sets the size of the stack (in bytes) for the new thread.
    #[must_use]
    #[inline]
    pub fn stack_size(mut self, size: usize) -> Builder {
        self.stack_size = Some(size);
        self
    }

    /// Spawns a new thread — always returns [`io::ErrorKind::Unsupported`] on JS.
    pub fn spawn<F, T>(self, _f: F) -> io::Result<JoinHandle<T>>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "spawning threads is not supported on JavaScript targets",
        ))
    }

    /// Spawns a new scoped thread — always returns [`io::ErrorKind::Unsupported`] on JS.
    pub fn spawn_scoped<'scope, 'env, F, T>(
        self,
        _scope: &'scope Scope<'scope, 'env>,
        _f: F,
    ) -> io::Result<ScopedJoinHandle<'scope, T>>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "spawning threads is not supported on JavaScript targets",
        ))
    }
}

/// A scope to spawn scoped threads in (single-threaded stub matching `wasm32-unknown-unknown`).
#[derive(Debug)]
pub struct Scope<'scope, 'env: 'scope> {
    _scope: PhantomData<&'scope mut &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}

impl<'scope, 'env> Scope<'scope, 'env> {
    /// Spawns a new thread within a scope — panics with unsupported error on JS.
    pub fn spawn<F, T>(&'scope self, f: F) -> ScopedJoinHandle<'scope, T>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        Builder::new()
            .spawn_scoped(self, f)
            .expect("failed to spawn thread")
    }
}

/// An owned permission to join on a scoped thread (cannot be created on single-threaded JS).
#[derive(Debug)]
pub struct ScopedJoinHandle<'scope, T> {
    _marker: PhantomData<(&'scope (), T)>,
}

impl<'scope, T> ScopedJoinHandle<'scope, T> {
    /// Extracts a handle to the underlying thread.
    #[must_use]
    pub fn thread(&self) -> &Thread {
        unreachable!("ScopedJoinHandle cannot be constructed on single-threaded JavaScript")
    }

    /// Waits for the associated thread to finish.
    pub fn join(self) -> Result<T> {
        unreachable!("ScopedJoinHandle cannot be constructed on single-threaded JavaScript")
    }

    /// Checks if the associated thread has finished running.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        unreachable!("ScopedJoinHandle cannot be constructed on single-threaded JavaScript")
    }
}

/// Creates a scope for spawning scoped threads.
pub fn scope<'env, F, T>(f: F) -> T
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
{
    let scope = Scope {
        _scope: PhantomData,
        _env: PhantomData,
    };
    f(&scope)
}

/// Spawns a new thread — panics with unsupported error matching `wasm32-unknown-unknown`.
pub fn spawn<F, T>(f: F) -> JoinHandle<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    Builder::new().spawn(f).expect("failed to spawn thread")
}

/// Gets a handle to the thread that invokes it.
#[must_use]
#[inline]
pub fn current() -> Thread {
    Thread {
        id: ThreadId(NonZeroU64::MIN),
    }
}

/// Cooperatively gives up a timeslice (no-op on single-threaded JS).
#[inline]
pub fn yield_now() {}

/// Determines whether the current thread is unwinding because of panic.
#[must_use]
#[inline]
pub fn panicking() -> bool {
    crate::panicking::panicking()
}

/// Puts the current thread to sleep (no-op for `Duration::ZERO`, unsupported blocking sleep on JS).
pub fn sleep(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    panic!("thread::sleep is not supported on single-threaded JavaScript targets")
}

/// Blocks unless or until the current thread's token is made available.
pub fn park() {
    if MAIN_PARK_TOKEN.swap(false, Ordering::AcqRel) {
        return;
    }
    panic!("thread::park would deadlock on single-threaded JavaScript targets")
}

/// Blocks unless or until the current thread's token is made available or `dur` elapses.
pub fn park_timeout(dur: Duration) {
    if MAIN_PARK_TOKEN.swap(false, Ordering::AcqRel) || dur.is_zero() {
        return;
    }
    panic!("thread::park_timeout is not supported on single-threaded JavaScript targets")
}

/// Returns an estimate of the default amount of parallelism a program should use (`1`).
#[inline]
pub fn available_parallelism() -> io::Result<NonZeroUsize> {
    Ok(NonZeroUsize::MIN)
}
