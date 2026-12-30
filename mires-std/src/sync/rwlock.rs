//! Single-threaded `RwLock`, `RwLockReadGuard`, and `RwLockWriteGuard`.

use crate::cell::UnsafeCell;
use crate::fmt;
use crate::ops::{Deref, DerefMut};
#[cfg(not(panic = "abort"))]
use crate::sync::PoisonError;
use crate::sync::{LockResult, TryLockError, TryLockResult};

const UNLOCKED: isize = 0;
const WRITING: isize = -1;

// Non-transparent single-field wrapper so `&self.state` / `&self.poisoned` stay thin
// indirect JS object references instead of allocating `{ $b, $o }` field slots.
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

/// A reader-writer lock allowing multiple readers or a single writer.
pub struct RwLock<T: ?Sized> {
    /// `0` = unlocked, `> 0` = active reader count, `-1` = write-locked.
    state: FlagCell<isize>,
    #[cfg(not(panic = "abort"))]
    poisoned: FlagCell<bool>,
    data: UnsafeCell<T>,
}

// SAFETY: `mires` targets single-threaded JS (`singlethread = true`); dynamic
// aliasing is checked by `state`.
unsafe impl<T: ?Sized + Send> Send for RwLock<T> {}
// SAFETY: Same single-threaded guarantee; `state` prevents aliasing `&mut T`.
unsafe impl<T: ?Sized + Send + Sync> Sync for RwLock<T> {}

/// RAII structure used to release the shared read access of a lock when dropped.
#[must_use = "if unused the RwLock will immediately unlock"]
pub struct RwLockReadGuard<'a, T: ?Sized + 'a> {
    lock: &'a RwLock<T>,
    _not_send: crate::marker::PhantomData<*const ()>,
}

/// RAII structure used to release the exclusive write access of a lock when dropped.
#[must_use = "if unused the RwLock will immediately unlock"]
pub struct RwLockWriteGuard<'a, T: ?Sized + 'a> {
    lock: &'a RwLock<T>,
    #[cfg(not(panic = "abort"))]
    was_panicking: bool,
    _not_send: crate::marker::PhantomData<*const ()>,
}

// SAFETY: Matches upstream `std` trait bounds.
unsafe impl<T: ?Sized + Sync> Sync for RwLockReadGuard<'_, T> {}
// SAFETY: Matches upstream `std` trait bounds.
unsafe impl<T: ?Sized + Sync> Sync for RwLockWriteGuard<'_, T> {}

impl<T> RwLock<T> {
    /// Creates a new instance of an `RwLock<T>` which is unlocked.
    #[inline]
    pub const fn new(t: T) -> RwLock<T> {
        RwLock {
            state: FlagCell::new(UNLOCKED),
            #[cfg(not(panic = "abort"))]
            poisoned: FlagCell::new(false),
            data: UnsafeCell::new(t),
        }
    }

    /// Consumes this `RwLock`, returning the underlying data.
    #[inline]
    pub fn into_inner(self) -> LockResult<T> {
        #[cfg(panic = "abort")]
        {
            Ok(self.data.into_inner())
        }
        #[cfg(not(panic = "abort"))]
        {
            let poisoned = self.poisoned.get();
            let data = self.data.into_inner();
            if poisoned {
                Err(PoisonError::new(data))
            } else {
                Ok(data)
            }
        }
    }
}

impl<T: ?Sized> RwLock<T> {
    /// Locks this `RwLock` with shared read access.
    #[inline]
    pub fn read(&self) -> LockResult<RwLockReadGuard<'_, T>> {
        let cur = self.state.get();
        if cur < 0 {
            panic!(
                "cannot acquire RwLock read lock while write-locked on a single-threaded target"
            );
        }
        let next = cur.checked_add(1).expect("RwLock reader count overflow");
        self.state.set(next);
        let guard = RwLockReadGuard {
            lock: self,
            _not_send: crate::marker::PhantomData,
        };
        #[cfg(panic = "abort")]
        {
            Ok(guard)
        }
        #[cfg(not(panic = "abort"))]
        {
            if self.poisoned.get() {
                Err(PoisonError::new(guard))
            } else {
                Ok(guard)
            }
        }
    }

    /// Attempts to acquire this `RwLock` with shared read access.
    #[inline]
    pub fn try_read(&self) -> TryLockResult<RwLockReadGuard<'_, T>> {
        let cur = self.state.get();
        if cur < 0 {
            return Err(TryLockError::WouldBlock);
        }
        let next = cur.checked_add(1).expect("RwLock reader count overflow");
        self.state.set(next);
        let guard = RwLockReadGuard {
            lock: self,
            _not_send: crate::marker::PhantomData,
        };
        #[cfg(panic = "abort")]
        {
            Ok(guard)
        }
        #[cfg(not(panic = "abort"))]
        {
            if self.poisoned.get() {
                Err(TryLockError::Poisoned(PoisonError::new(guard)))
            } else {
                Ok(guard)
            }
        }
    }

    /// Locks this `RwLock` with exclusive write access.
    #[inline]
    pub fn write(&self) -> LockResult<RwLockWriteGuard<'_, T>> {
        if self.state.get() != UNLOCKED {
            panic!(
                "cannot acquire RwLock write lock while already locked on a single-threaded target"
            );
        }
        self.state.set(WRITING);
        let guard = RwLockWriteGuard {
            lock: self,
            #[cfg(not(panic = "abort"))]
            was_panicking: crate::panicking::panicking(),
            _not_send: crate::marker::PhantomData,
        };
        #[cfg(panic = "abort")]
        {
            Ok(guard)
        }
        #[cfg(not(panic = "abort"))]
        {
            if self.poisoned.get() {
                Err(PoisonError::new(guard))
            } else {
                Ok(guard)
            }
        }
    }

    /// Attempts to lock this `RwLock` with exclusive write access.
    #[inline]
    pub fn try_write(&self) -> TryLockResult<RwLockWriteGuard<'_, T>> {
        if self.state.get() != UNLOCKED {
            return Err(TryLockError::WouldBlock);
        }
        self.state.set(WRITING);
        let guard = RwLockWriteGuard {
            lock: self,
            #[cfg(not(panic = "abort"))]
            was_panicking: crate::panicking::panicking(),
            _not_send: crate::marker::PhantomData,
        };
        #[cfg(panic = "abort")]
        {
            Ok(guard)
        }
        #[cfg(not(panic = "abort"))]
        {
            if self.poisoned.get() {
                Err(TryLockError::Poisoned(PoisonError::new(guard)))
            } else {
                Ok(guard)
            }
        }
    }

    /// Determines whether the lock is poisoned.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        #[cfg(panic = "abort")]
        {
            false
        }
        #[cfg(not(panic = "abort"))]
        {
            self.poisoned.get()
        }
    }

    /// Clears the poisoned state from a lock.
    #[inline]
    pub fn clear_poison(&self) {
        #[cfg(not(panic = "abort"))]
        self.poisoned.set(false);
    }

    /// Returns a mutable reference to the underlying data.
    #[inline]
    pub fn get_mut(&mut self) -> LockResult<&mut T> {
        #[cfg(panic = "abort")]
        {
            Ok(self.data.get_mut())
        }
        #[cfg(not(panic = "abort"))]
        {
            let poisoned = self.poisoned.get();
            let data = self.data.get_mut();
            if poisoned {
                Err(PoisonError::new(data))
            } else {
                Ok(data)
            }
        }
    }
}

impl<T> From<T> for RwLock<T> {
    #[inline]
    fn from(t: T) -> Self {
        RwLock::new(t)
    }
}

impl<T: ?Sized + Default> Default for RwLock<T> {
    #[inline]
    fn default() -> RwLock<T> {
        RwLock::new(Default::default())
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for RwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("RwLock");
        match self.try_read() {
            Ok(guard) => {
                d.field("data", &&*guard);
            }
            Err(TryLockError::Poisoned(err)) => {
                d.field("data", &&**err.get_ref());
            }
            Err(TryLockError::WouldBlock) => {
                d.field("data", &format_args!("<locked>"));
            }
        }
        d.field("poisoned", &self.is_poisoned());
        d.finish_non_exhaustive()
    }
}

impl<T: ?Sized> Deref for RwLockReadGuard<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: Active read guard ensures no writer holds `self.lock.data`.
        unsafe { &*UnsafeCell::raw_get(&raw const self.lock.data) }
    }
}

impl<T: ?Sized> Drop for RwLockReadGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        let cur = self.lock.state.get();
        if cur <= 0 {
            unreachable!("RwLockReadGuard dropped while not read-locked");
        }
        self.lock.state.set(cur - 1);
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for RwLockReadGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + fmt::Display> fmt::Display for RwLockReadGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: ?Sized> Deref for RwLockWriteGuard<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: Active write guard guarantees exclusive access to `self.lock.data`.
        unsafe { &*UnsafeCell::raw_get(&raw const self.lock.data) }
    }
}

impl<T: ?Sized> DerefMut for RwLockWriteGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: Active write guard guarantees exclusive mutable access to `self.lock.data`.
        unsafe { &mut *UnsafeCell::raw_get(&raw const self.lock.data) }
    }
}

impl<T: ?Sized> Drop for RwLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        #[cfg(not(panic = "abort"))]
        if !self.was_panicking && crate::panicking::panicking() {
            self.lock.poisoned.set(true);
        }
        self.lock.state.set(UNLOCKED);
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for RwLockWriteGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + fmt::Display> fmt::Display for RwLockWriteGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
