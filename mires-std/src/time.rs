//! Temporal quantification: `Duration`, monotonic `Instant`, and wall-clock `SystemTime`.

use crate::cell::Cell;
use crate::error::Error;
use crate::fmt;
use crate::ops::{Add, AddAssign, Sub, SubAssign};

pub use core_crate::time::{Duration, TryFromFloatSecsError};

struct MonotonicClock {
    last_secs: Cell<i64>,
    last_nanos: Cell<u32>,
}

// SAFETY: `mires` targets single-threaded JS execution (`singlethread = true`).
unsafe impl Sync for MonotonicClock {}

static LAST_INSTANT: MonotonicClock = MonotonicClock {
    last_secs: Cell::new(0),
    last_nanos: Cell::new(0),
};

const NANOS_PER_SEC: u32 = 1_000_000_000;

#[inline]
fn u128_nanos_to_duration(nanos: u128) -> Duration {
    let secs = nanos / 1_000_000_000;
    match u64::try_from(secs) {
        Ok(s) => Duration::new(s, (nanos % 1_000_000_000) as u32),
        Err(_) => Duration::MAX,
    }
}

#[inline]
fn ms_to_duration(ms: f64) -> Duration {
    if !ms.is_finite() || ms <= 0.0 {
        return Duration::ZERO;
    }
    let whole_ms = ms.trunc();
    let secs = (whole_ms / 1000.0).trunc() as u64;
    let rem_ms = ms - (secs as f64) * 1000.0;
    let nanos = (rem_ms * 1_000_000.0).max(0.0).min(999_999_999.0) as u32;
    Duration::new(secs, nanos)
}

/// A measurement of a monotonically nondecreasing clock, backed by JS `performance.now()`.
///
/// Stored as normalized signed `(secs, nanos)` (`0 <= nanos < 1_000_000_000`) so
/// `Instant::now() - Duration::from_secs(1)` remains representable even immediately
/// after process startup when `performance.now() < 1000ms`, while extreme `Duration`
/// additions still overflow cleanly.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Instant {
    secs: i64,
    nanos: u32,
}

impl Instant {
    /// Returns an instant corresponding to "now", clamped monotonically so it never moves backwards.
    #[must_use]
    #[inline]
    pub fn now() -> Instant {
        let dur = ms_to_duration(crate::sys::now_ms());
        let now = Instant {
            secs: i64::try_from(dur.as_secs()).unwrap_or(i64::MAX),
            nanos: dur.subsec_nanos(),
        };
        let prev = Instant {
            secs: LAST_INSTANT.last_secs.get(),
            nanos: LAST_INSTANT.last_nanos.get(),
        };
        let clamped = if now < prev { prev } else { now };
        LAST_INSTANT.last_secs.set(clamped.secs);
        LAST_INSTANT.last_nanos.set(clamped.nanos);
        clamped
    }

    /// Returns the amount of time elapsed from another instant to this one,
    /// or zero duration if `earlier` is later than `self`.
    #[must_use]
    #[inline]
    pub fn duration_since(&self, earlier: Instant) -> Duration {
        self.saturating_duration_since(earlier)
    }

    /// Returns the amount of time elapsed from another instant to this one,
    /// or `None` if `earlier` is later than `self`.
    #[must_use]
    #[inline]
    pub fn checked_duration_since(&self, earlier: Instant) -> Option<Duration> {
        if *self < earlier {
            return None;
        }
        let (secs_u128, nanos) = if self.nanos >= earlier.nanos {
            (
                i128::from(self.secs) - i128::from(earlier.secs),
                self.nanos - earlier.nanos,
            )
        } else {
            (
                i128::from(self.secs) - i128::from(earlier.secs) - 1,
                self.nanos + NANOS_PER_SEC - earlier.nanos,
            )
        };
        let secs = u64::try_from(secs_u128).ok()?;
        Some(Duration::new(secs, nanos))
    }

    /// Returns the amount of time elapsed from another instant to this one,
    /// saturating at zero.
    #[must_use]
    #[inline]
    pub fn saturating_duration_since(&self, earlier: Instant) -> Duration {
        self.checked_duration_since(earlier)
            .unwrap_or(Duration::ZERO)
    }

    /// Returns the amount of time elapsed since this instant was created.
    #[must_use]
    #[inline]
    pub fn elapsed(&self) -> Duration {
        Instant::now().saturating_duration_since(*self)
    }

    /// Returns `Some(t)` where `t` is the time `self + duration`, if representable.
    #[must_use]
    #[inline]
    pub fn checked_add(&self, duration: Duration) -> Option<Instant> {
        let add_secs = i64::try_from(duration.as_secs()).ok()?;
        let mut secs = self.secs.checked_add(add_secs)?;
        let mut nanos = self.nanos + duration.subsec_nanos();
        if nanos >= NANOS_PER_SEC {
            nanos -= NANOS_PER_SEC;
            secs = secs.checked_add(1)?;
        }
        Some(Instant { secs, nanos })
    }

    /// Returns `Some(t)` where `t` is the time `self - duration`, if representable.
    #[must_use]
    #[inline]
    pub fn checked_sub(&self, duration: Duration) -> Option<Instant> {
        let sub_secs = i64::try_from(duration.as_secs()).ok()?;
        let mut secs = self.secs.checked_sub(sub_secs)?;
        let sub_nanos = duration.subsec_nanos();
        let nanos = if self.nanos >= sub_nanos {
            self.nanos - sub_nanos
        } else {
            secs = secs.checked_sub(1)?;
            self.nanos + NANOS_PER_SEC - sub_nanos
        };
        Some(Instant { secs, nanos })
    }
}

impl Add<Duration> for Instant {
    type Output = Instant;

    #[inline]
    fn add(self, other: Duration) -> Instant {
        self.checked_add(other)
            .expect("overflow when adding duration to instant")
    }
}

impl AddAssign<Duration> for Instant {
    #[inline]
    fn add_assign(&mut self, other: Duration) {
        *self = *self + other;
    }
}

impl Sub<Duration> for Instant {
    type Output = Instant;

    #[inline]
    fn sub(self, other: Duration) -> Instant {
        self.checked_sub(other)
            .expect("overflow when subtracting duration from instant")
    }
}

impl SubAssign<Duration> for Instant {
    #[inline]
    fn sub_assign(&mut self, other: Duration) {
        *self = *self - other;
    }
}

impl Sub<Instant> for Instant {
    type Output = Duration;

    #[inline]
    fn sub(self, other: Instant) -> Duration {
        self.duration_since(other)
    }
}

/// An error returned from the `duration_since` and `elapsed` methods on [`SystemTime`].
#[derive(Clone, Debug)]
pub struct SystemTimeError(Duration);

impl SystemTimeError {
    /// Returns the positive duration representing how far forward the second system time was.
    #[must_use]
    #[inline]
    pub fn duration(&self) -> Duration {
        self.0
    }
}

impl fmt::Display for SystemTimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "second time provided was later than self")
    }
}

impl Error for SystemTimeError {}

/// A measurement of the system clock, backed by JS `Date.now()`.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SystemTime {
    /// Signed nanoseconds relative to `UNIX_EPOCH`.
    nanos: i128,
}

/// An anchor in time corresponding to `1970-01-01 00:00:00 UTC`.
pub const UNIX_EPOCH: SystemTime = SystemTime { nanos: 0 };

impl SystemTime {
    /// The Unix epoch constant (`1970-01-01 00:00:00 UTC`).
    pub const UNIX_EPOCH: SystemTime = UNIX_EPOCH;

    /// Returns the system time corresponding to "now".
    #[must_use]
    #[inline]
    pub fn now() -> SystemTime {
        let dur = ms_to_duration(crate::sys::epoch_ms());
        SystemTime {
            nanos: dur.as_nanos() as i128,
        }
    }

    /// Returns the amount of time elapsed from `earlier` to `self`, or an error if `earlier` is later.
    pub fn duration_since(&self, earlier: SystemTime) -> Result<Duration, SystemTimeError> {
        if self.nanos >= earlier.nanos {
            let diff = self.nanos.abs_diff(earlier.nanos);
            Ok(u128_nanos_to_duration(diff))
        } else {
            let diff = earlier.nanos.abs_diff(self.nanos);
            Err(SystemTimeError(u128_nanos_to_duration(diff)))
        }
    }

    /// Returns the difference from this time to the current clock time.
    #[inline]
    pub fn elapsed(&self) -> Result<Duration, SystemTimeError> {
        SystemTime::now().duration_since(*self)
    }

    /// Returns `Some(t)` where `t` is the time `self + duration`, if representable.
    #[must_use]
    #[inline]
    pub fn checked_add(&self, duration: Duration) -> Option<SystemTime> {
        let delta = i128::try_from(duration.as_nanos()).ok()?;
        self.nanos
            .checked_add(delta)
            .map(|nanos| SystemTime { nanos })
    }

    /// Returns `Some(t)` where `t` is the time `self - duration`, if representable.
    #[must_use]
    #[inline]
    pub fn checked_sub(&self, duration: Duration) -> Option<SystemTime> {
        let delta = i128::try_from(duration.as_nanos()).ok()?;
        self.nanos
            .checked_sub(delta)
            .map(|nanos| SystemTime { nanos })
    }
}

impl Add<Duration> for SystemTime {
    type Output = SystemTime;

    #[inline]
    fn add(self, dur: Duration) -> SystemTime {
        self.checked_add(dur)
            .expect("overflow when adding duration to SystemTime")
    }
}

impl AddAssign<Duration> for SystemTime {
    #[inline]
    fn add_assign(&mut self, other: Duration) {
        *self = *self + other;
    }
}

impl Sub<Duration> for SystemTime {
    type Output = SystemTime;

    #[inline]
    fn sub(self, dur: Duration) -> SystemTime {
        self.checked_sub(dur)
            .expect("overflow when subtracting duration from SystemTime")
    }
}

impl SubAssign<Duration> for SystemTime {
    #[inline]
    fn sub_assign(&mut self, other: Duration) {
        *self = *self - other;
    }
}
