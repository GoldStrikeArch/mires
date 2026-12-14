//! Safe, zero-`unsafe` thread-local handle arena used only on native host targets
//! (`cfg(not(mires))`) so [`State`](crate::State), [`Memo`](crate::Memo), [`Ref`](crate::Ref),
//! and [`Callback`](crate::Callback) implement [`Copy`] identically on both native `cargo test`
//! and the `mires` JavaScript target.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::RefCell;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArenaKey(u32);

std::thread_local! {
    static ARENA: RefCell<Vec<Box<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn insert<V: 'static>(value: V) -> ArenaKey {
    ARENA.with(|arena| {
        let mut slots = arena.borrow_mut();
        let id = u32::try_from(slots.len()).expect("native test arena capacity exceeded");
        slots.push(Box::new(value));
        ArenaKey(id)
    })
}

/// Clones the lightweight handle (`HostBox<T>` or `Rc<dyn Fn(T)>`) stored at `key` and releases
/// the arena borrow immediately so nested or reentrant calls never conflict.
pub(crate) fn get_cloned<V: Clone + 'static>(key: ArenaKey) -> V {
    ARENA.with(|arena| {
        let slots = arena.borrow();
        slots[key.0 as usize]
            .downcast_ref::<V>()
            .expect("invariant: native arena handle type mismatch")
            .clone()
    })
}

pub(crate) fn replace<V: 'static>(key: ArenaKey, value: V) {
    ARENA.with(|arena| {
        let mut slots = arena.borrow_mut();
        slots[key.0 as usize] = Box::new(value);
    });
}
