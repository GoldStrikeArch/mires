//! The effects, lifecycles and refs that the driver reports.

use std::cell::RefCell;

thread_local! {
    static JOURNAL: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

pub fn record(entry: impl Into<String>) {
    JOURNAL.with_borrow_mut(|journal| journal.push(entry.into()));
}

pub fn length() -> usize {
    JOURNAL.with_borrow(Vec::len)
}

pub fn take() -> Vec<String> {
    JOURNAL.take()
}
