//! Zod's `defineLazyInternal`: a fact about a schema, computed on first read and then kept.

use std::cell::{Cell, RefCell};

thread_local! {
    /// Whether the computation in progress read a fact that is itself being computed.
    static BROKE: Cell<bool> = const { Cell::new(false) };
}

enum State<T> {
    Unread,
    Reading,
    Known(T),
}

pub struct LazyProp<T>(RefCell<State<T>>);

impl<T: Clone + Default> LazyProp<T> {
    pub fn new() -> Self {
        Self(RefCell::new(State::Unread))
    }

    /// A recursive read gives the default, and what was computed from it is not kept.
    pub fn read(&self, compute: impl FnOnce() -> T) -> T {
        match &*self.0.borrow() {
            State::Known(value) => return value.clone(),
            State::Reading => {
                BROKE.set(true);
                return T::default();
            }
            State::Unread => {}
        }
        self.0.replace(State::Reading);
        let outer = BROKE.replace(false);
        let value = compute();
        self.0.replace(if BROKE.get() {
            State::Unread
        } else {
            State::Known(value.clone())
        });
        BROKE.set(BROKE.get() || outer);
        value
    }
}
