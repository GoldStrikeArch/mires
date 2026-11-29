//! Sound generational handle slab for `#[js_export]` stateful JavaScript classes.
//!
//! Macro-generated class wrappers call these helpers so user crates compiled with
//! `#![forbid(unsafe_code)]` can export stateful `impl` blocks without emitting any `unsafe`
//! blocks in user code, while rejecting null, forged, stale, type-mismatched, or re-entrantly
//! aliased handles safely via panics rather than undefined behavior.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::RefCell;

/// Number of low bits reserved for the 1-based slot index (`1..=1_048_575`).
const INDEX_BITS: u32 = 20;

/// Bitmask covering the 1-based slot index field.
const INDEX_MASK: u32 = (1 << INDEX_BITS) - 1;

/// Number of high bits reserved for the non-zero generation counter (`1..=4095`).
const GEN_BITS: u32 = 32 - INDEX_BITS;

/// Maximum generation value before wrapping back to `1`.
const GEN_MASK: u16 = ((1u32 << GEN_BITS) - 1) as u16;

/// Maximum number of simultaneously allocated slab slots (`1_048_575`).
const MAX_SLOTS: usize = INDEX_MASK as usize;

/// Panic message emitted when a JavaScript wrapper invokes a method on a freed, null, or invalid
/// class handle.
const FREED_HANDLE_MSG: &str = "mires class handle was already freed";

/// Panic message emitted when a live handle is accessed with the wrong concrete Rust type.
const TYPE_MISMATCH_MSG: &str = "mires class handle type mismatch";

/// Per-instance ref-counted cell so slab borrows are released before invoking user methods and
/// same-handle re-entrant borrows are dynamically checked by `RefCell`.
type Entry = Rc<RefCell<Option<Box<dyn Any>>>>;

struct Slot {
    generation: u16,
    entry: Option<Entry>,
}

struct Slab {
    slots: Vec<Slot>,
    free_list: Vec<usize>,
}

#[cfg(any(mires, test))]
impl Slab {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
        }
    }
}

#[cfg(mires)]
mod storage {
    use core::cell::RefCell;

    use super::Slab;

    struct SyncSlab(RefCell<Option<Slab>>);

    #[allow(
        unsafe_code,
        reason = "mires compiles to single-threaded JavaScript runtimes without OS threads"
    )]
    // SAFETY: mires targets single-threaded JavaScript runtimes, so `SLAB` is never accessed
    // concurrently across threads; same-thread re-entrancy is checked dynamically by `RefCell`.
    unsafe impl Sync for SyncSlab {}

    static SLAB: SyncSlab = SyncSlab(RefCell::new(None));

    pub(super) fn with_slab<R>(f: impl FnOnce(Option<&Slab>) -> R) -> R {
        f(SLAB.0.borrow().as_ref())
    }

    pub(super) fn with_slab_mut<R>(f: impl FnOnce(&mut Slab) -> R) -> R {
        let mut guard = SLAB.0.borrow_mut();
        let slab = guard.get_or_insert_with(Slab::new);
        f(slab)
    }
}

#[cfg(all(not(mires), test))]
mod storage {
    use core::cell::RefCell;

    use super::Slab;

    std::thread_local! {
        static SLAB: RefCell<Option<Slab>> = const { RefCell::new(None) };
    }

    pub(super) fn with_slab<R>(f: impl FnOnce(Option<&Slab>) -> R) -> R {
        SLAB.with(|cell| f(cell.borrow().as_ref()))
    }

    pub(super) fn with_slab_mut<R>(f: impl FnOnce(&mut Slab) -> R) -> R {
        SLAB.with(|cell| {
            let mut guard = cell.borrow_mut();
            let slab = guard.get_or_insert_with(Slab::new);
            f(slab)
        })
    }
}

#[cfg(all(not(mires), not(test)))]
mod storage {
    use super::Slab;

    const HOST_ONLY_MSG: &str = "mires::class_handle is only available on mires targets";

    pub(super) fn with_slab<R>(_f: impl FnOnce(Option<&Slab>) -> R) -> R {
        panic!("{HOST_ONLY_MSG}");
    }

    pub(super) fn with_slab_mut<R>(_f: impl FnOnce(&mut Slab) -> R) -> R {
        panic!("{HOST_ONLY_MSG}");
    }
}

fn next_generation(generation: u16) -> u16 {
    let next = generation.wrapping_add(1) & GEN_MASK;
    if next == 0 {
        1
    } else {
        next
    }
}

fn encode_handle(slot_idx: usize, generation: u16) -> u32 {
    debug_assert!(slot_idx < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= GEN_MASK);
    let slot_part = u32::try_from(slot_idx).expect("slot index fits in u32") + 1;
    (u32::from(generation) << INDEX_BITS) | slot_part
}

fn decode_handle(handle: u32) -> Option<(usize, u16)> {
    let raw_idx = handle & INDEX_MASK;
    let generation = (handle >> INDEX_BITS) as u16;
    if raw_idx == 0 || generation == 0 {
        return None;
    }
    Some(((raw_idx - 1) as usize, generation))
}

fn get_entry(handle: u32) -> Option<Entry> {
    storage::with_slab(|slab| {
        let (slot_idx, generation) = decode_handle(handle)?;
        let slot = slab?.slots.get(slot_idx)?;
        if slot.generation == generation {
            slot.entry.clone()
        } else {
            None
        }
    })
}

fn remove_slot(handle: u32) {
    let Some((slot_idx, generation)) = decode_handle(handle) else {
        return;
    };
    storage::with_slab_mut(|slab| {
        if let Some(slot) = slab.slots.get_mut(slot_idx) {
            if slot.generation == generation && slot.entry.is_some() {
                slot.entry = None;
                slot.generation = next_generation(slot.generation);
                slab.free_list.push(slot_idx);
            }
        }
    });
}

/// Moves `value` into the class handle slab and returns an opaque non-zero generational handle.
///
/// # Panics
///
/// Panics if more than `1_048_575` class instances are simultaneously live, or if called on a
/// non-`mires` target outside unit tests.
#[must_use]
pub fn into_raw<T: 'static>(value: T) -> u32 {
    let boxed: Box<dyn Any> = Box::new(value);
    let cell = Rc::new(RefCell::new(Some(boxed)));
    storage::with_slab_mut(|slab| {
        if let Some(slot_idx) = slab.free_list.pop() {
            let slot = &mut slab.slots[slot_idx];
            debug_assert!(slot.entry.is_none());
            slot.entry = Some(cell);
            encode_handle(slot_idx, slot.generation)
        } else {
            let slot_idx = slab.slots.len();
            assert!(slot_idx < MAX_SLOTS, "mires class handle table exhausted");
            let generation = 1;
            slab.slots.push(Slot {
                generation,
                entry: Some(cell),
            });
            encode_handle(slot_idx, generation)
        }
    })
}

/// Borrows the heap-allocated class instance behind `handle` immutably and runs `f`.
///
/// The slab borrow is released before `f` runs, so `f` may re-entrantly access or allocate other
/// class handles (or immutably borrow the same handle).
///
/// # Panics
///
/// Panics with `"mires class handle was already freed"` if `handle` is `0`, forged, or stale,
/// panics with `"mires class handle type mismatch"` if `T` does not match the stored type, and
/// panics if the same handle is already mutably borrowed.
pub fn with_ref<T: 'static, R>(handle: u32, f: impl FnOnce(&T) -> R) -> R {
    let cell = get_entry(handle).expect(FREED_HANDLE_MSG);
    let guard = cell.borrow();
    let inner = guard.as_ref().expect(FREED_HANDLE_MSG);
    let value = inner.downcast_ref::<T>().expect(TYPE_MISMATCH_MSG);
    f(value)
}

/// Borrows the heap-allocated class instance behind `handle` mutably and runs `f`.
///
/// The slab borrow is released before `f` runs, so `f` may re-entrantly access or allocate other
/// class handles while same-handle re-entrant borrows are caught dynamically by `RefCell`.
///
/// # Panics
///
/// Panics with `"mires class handle was already freed"` if `handle` is `0`, forged, or stale,
/// panics with `"mires class handle type mismatch"` if `T` does not match the stored type, and
/// panics if the same handle is already borrowed.
pub fn with_mut<T: 'static, R>(handle: u32, f: impl FnOnce(&mut T) -> R) -> R {
    let cell = get_entry(handle).expect(FREED_HANDLE_MSG);
    let mut guard = cell.borrow_mut();
    let inner = guard.as_mut().expect(FREED_HANDLE_MSG);
    let value = inner.downcast_mut::<T>().expect(TYPE_MISMATCH_MSG);
    f(value)
}

/// Reclaims ownership of the heap-allocated class instance behind `handle`, freeing its slot.
///
/// # Panics
///
/// Panics with `"mires class handle was already freed"` if `handle` is `0`, forged, or stale,
/// panics with `"mires class handle type mismatch"` if `T` does not match the stored type, and
/// panics if the handle is currently borrowed.
#[must_use]
pub fn into_owned<T: 'static>(handle: u32) -> T {
    let cell = get_entry(handle).expect(FREED_HANDLE_MSG);
    let boxed = {
        let mut guard = cell.borrow_mut();
        let Some(inner) = guard.as_ref() else {
            panic!("{FREED_HANDLE_MSG}");
        };
        assert!(inner.is::<T>(), "{TYPE_MISMATCH_MSG}");
        guard.take().expect(FREED_HANDLE_MSG)
    };
    remove_slot(handle);
    *boxed.downcast::<T>().expect(TYPE_MISMATCH_MSG)
}

/// Drops the heap-allocated class instance behind `handle`, ignoring `0` and already-freed or
/// stale handles.
///
/// The slot is freed before running `T::drop`, so destructors may safely interact with the handle
/// slab.
///
/// # Panics
///
/// Panics with `"mires class handle type mismatch"` if `handle` is live with a different concrete
/// type than `T`, or if `handle` is currently borrowed.
pub fn drop_raw<T: 'static>(handle: u32) {
    let Some(cell) = get_entry(handle) else {
        return;
    };
    let boxed = {
        let mut guard = cell.borrow_mut();
        let Some(inner) = guard.as_ref() else {
            return;
        };
        assert!(inner.is::<T>(), "{TYPE_MISMATCH_MSG}");
        guard.take()
    };
    remove_slot(handle);
    drop(boxed);
}

#[cfg(test)]
mod tests {
    use alloc::rc::Rc;
    use alloc::string::String;
    use core::cell::Cell;

    use super::*;

    struct Counter {
        value: i32,
        label: String,
    }

    struct DropTracker {
        drops: Rc<Cell<usize>>,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn lifecycle_into_raw_ref_mut_and_into_owned() {
        let handle = into_raw(Counter {
            value: 10,
            label: String::from("clicks"),
        });
        assert_ne!(handle, 0);

        let initial = with_ref::<Counter, _>(handle, |c| (c.value, c.label.len()));
        assert_eq!(initial, (10, 6));

        let updated = with_mut::<Counter, _>(handle, |c| {
            c.value += 5;
            c.label.push('!');
            c.value
        });
        assert_eq!(updated, 15);

        let owned = into_owned::<Counter>(handle);
        assert_eq!(owned.value, 15);
        assert_eq!(owned.label, "clicks!");
    }

    #[test]
    fn drop_raw_runs_drop_and_ignores_null_and_double_drop() {
        let drops = Rc::new(Cell::new(0usize));
        let handle = into_raw(DropTracker {
            drops: Rc::clone(&drops),
        });
        assert_eq!(drops.get(), 0);

        drop_raw::<DropTracker>(handle);
        assert_eq!(drops.get(), 1);

        // Double-drop of the same handle and dropping `0` are safe no-ops.
        drop_raw::<DropTracker>(handle);
        drop_raw::<DropTracker>(0);
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn stale_handle_after_slot_reuse_is_rejected_and_does_not_drop_replacement() {
        let drops_a = Rc::new(Cell::new(0usize));
        let drops_b = Rc::new(Cell::new(0usize));

        let handle_a = into_raw(DropTracker {
            drops: Rc::clone(&drops_a),
        });
        drop_raw::<DropTracker>(handle_a);
        assert_eq!(drops_a.get(), 1);

        let handle_b = into_raw(DropTracker {
            drops: Rc::clone(&drops_b),
        });
        assert_ne!(handle_a, handle_b, "generation must advance on slot reuse");

        // Stale drop must NOT touch the newly allocated value occupying the reused slot.
        drop_raw::<DropTracker>(handle_a);
        assert_eq!(drops_b.get(), 0);

        let ref_panic = std::panic::catch_unwind(|| with_ref::<DropTracker, _>(handle_a, |_| ()));
        assert!(ref_panic.is_err());

        let mut_panic = std::panic::catch_unwind(|| with_mut::<DropTracker, _>(handle_a, |_| ()));
        assert!(mut_panic.is_err());

        let owned_panic = std::panic::catch_unwind(|| into_owned::<DropTracker>(handle_a));
        assert!(owned_panic.is_err());

        // Replacement handle remains intact and drops cleanly once.
        drop_raw::<DropTracker>(handle_b);
        assert_eq!(drops_b.get(), 1);
    }

    #[test]
    fn forged_handles_are_rejected_safely() {
        for forged in [0u32, 1, 1 << INDEX_BITS, u32::MAX, (999 << INDEX_BITS) | 7] {
            let r = std::panic::catch_unwind(|| with_ref::<i32, _>(forged, |v| *v));
            assert!(r.is_err(), "forged handle {forged:#x} must be rejected");
            drop_raw::<i32>(forged);
        }
    }

    #[test]
    #[should_panic(expected = "mires class handle was already freed")]
    fn with_ref_panics_on_null() {
        let _ = with_ref::<i32, _>(0, |v| *v);
    }

    #[test]
    #[should_panic(expected = "mires class handle was already freed")]
    fn with_mut_panics_on_null() {
        with_mut::<i32, _>(0, |v| *v += 1);
    }

    #[test]
    #[should_panic(expected = "mires class handle was already freed")]
    fn into_owned_panics_on_null() {
        let _ = into_owned::<i32>(0);
    }

    #[test]
    fn reentrant_access_across_distinct_handles_and_shared_ref_succeeds() {
        let a = into_raw(Counter {
            value: 10,
            label: String::from("a"),
        });
        let b = into_raw(Counter {
            value: 20,
            label: String::from("b"),
        });

        // Mutably borrowing `a` can re-entrantly mutate `b`, read `b`, and allocate/drop `c`.
        let sum = with_mut::<Counter, _>(a, |ca| {
            let inner = with_mut::<Counter, _>(b, |cb| {
                cb.value += ca.value;
                let c = into_raw(100i32);
                let c_val = with_ref::<i32, _>(c, |v| *v);
                drop_raw::<i32>(c);
                cb.value + c_val
            });
            ca.value += 1;
            ca.value + inner
        });
        assert_eq!(sum, 11 + 30 + 100);

        // Nested shared immutable borrows on the same handle are sound and permitted.
        let doubled = with_ref::<Counter, _>(a, |ca1| {
            with_ref::<Counter, _>(a, |ca2| ca1.value + ca2.value)
        });
        assert_eq!(doubled, 22);

        drop_raw::<Counter>(a);
        drop_raw::<Counter>(b);
    }

    #[test]
    fn reentrant_mut_on_same_handle_panics_instead_of_aliasing() {
        let handle = into_raw(1i32);

        let double_mut = std::panic::catch_unwind(|| {
            with_mut::<i32, _>(handle, |outer| {
                *outer += 1;
                with_mut::<i32, _>(handle, |inner| *inner += 1);
            });
        });
        assert!(double_mut.is_err());

        let ref_then_mut = std::panic::catch_unwind(|| {
            with_ref::<i32, _>(handle, |_| {
                with_mut::<i32, _>(handle, |inner| *inner += 1);
            });
        });
        assert!(ref_then_mut.is_err());

        let mut_then_drop = std::panic::catch_unwind(|| {
            with_mut::<i32, _>(handle, |_| {
                drop_raw::<i32>(handle);
            });
        });
        assert!(mut_then_drop.is_err());

        // Handle is still live and holds the updated value after unwinding from re-entrant panics.
        assert_eq!(into_owned::<i32>(handle), 2);
    }

    #[test]
    fn type_mismatch_panics_without_corrupting_live_handle() {
        let handle = into_raw(String::from("hello"));

        let ref_err = std::panic::catch_unwind(|| with_ref::<i32, _>(handle, |v| *v));
        assert!(ref_err.is_err());

        let mut_err = std::panic::catch_unwind(|| with_mut::<i32, _>(handle, |v| *v += 1));
        assert!(mut_err.is_err());

        let owned_err = std::panic::catch_unwind(|| into_owned::<i32>(handle));
        assert!(owned_err.is_err());

        let drop_err = std::panic::catch_unwind(|| drop_raw::<i32>(handle));
        assert!(drop_err.is_err());

        // Original value is completely unharmed and still retrievable with the right type.
        assert_eq!(into_owned::<String>(handle), "hello");
    }

    #[test]
    fn destructor_reentering_slab_is_safe() {
        struct ReentrantDrop {
            self_handle: Rc<Cell<u32>>,
            sibling_created: Rc<Cell<bool>>,
        }

        impl Drop for ReentrantDrop {
            fn drop(&mut self) {
                // Slot is already freed before drop runs, so re-dropping self is a no-op and
                // allocating another handle does not hit a slab RefCell conflict.
                drop_raw::<ReentrantDrop>(self.self_handle.get());
                let sibling = into_raw(77u32);
                assert_eq!(into_owned::<u32>(sibling), 77);
                self.sibling_created.set(true);
            }
        }

        let self_handle = Rc::new(Cell::new(0u32));
        let sibling_created = Rc::new(Cell::new(false));
        let handle = into_raw(ReentrantDrop {
            self_handle: Rc::clone(&self_handle),
            sibling_created: Rc::clone(&sibling_created),
        });
        self_handle.set(handle);

        drop_raw::<ReentrantDrop>(handle);
        assert!(sibling_created.get());
    }

    #[test]
    fn handle_encoding_and_generation_wraparound_boundaries() {
        assert_eq!(decode_handle(0), None);
        assert_eq!(decode_handle(1), None);
        assert_eq!(decode_handle(1 << INDEX_BITS), None);

        let min_h = encode_handle(0, 1);
        assert_eq!(decode_handle(min_h), Some((0, 1)));

        let max_h = encode_handle(MAX_SLOTS - 1, GEN_MASK);
        assert_eq!(max_h, u32::MAX);
        assert_eq!(decode_handle(max_h), Some((MAX_SLOTS - 1, GEN_MASK)));

        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(GEN_MASK), 1);
    }
}
