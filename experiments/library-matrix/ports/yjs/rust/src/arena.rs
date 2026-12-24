//! Items and shared types point at each other in Yjs (neighbours, parent, first child). Here both
//! live in arenas and refer to each other by typed handle. Freed slots are reused, as the host's
//! garbage collector would do it for the original.

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use core::ops::{Index, IndexMut};

pub struct Handle<T> {
    slot: NonZeroU32,
    marker: PhantomData<T>,
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot
    }
}

impl<T> Eq for Handle<T> {}

impl<T> Handle<T> {
    /// The handle as a key of a set or a map.
    pub fn key(self) -> u32 {
        self.slot.get()
    }

    fn index(self) -> usize {
        self.slot.get() as usize - 1
    }
}

pub struct Arena<T> {
    slots: Vec<T>,
    free: Vec<Handle<T>>,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub fn add(&mut self, value: T) -> Handle<T> {
        if let Some(handle) = self.free.pop() {
            self.slots[handle.index()] = value;
            return handle;
        }
        self.slots.push(value);
        let slot = NonZeroU32::new(self.slots.len() as u32).expect("a value was pushed");
        Handle {
            slot,
            marker: PhantomData,
        }
    }

    /// Lets the slot be reused. No handle to it may be used after that.
    pub fn free(&mut self, handle: Handle<T>) {
        self.free.push(handle);
    }
}

impl<T> Index<Handle<T>> for Arena<T> {
    type Output = T;

    fn index(&self, handle: Handle<T>) -> &T {
        &self.slots[handle.index()]
    }
}

impl<T> IndexMut<Handle<T>> for Arena<T> {
    fn index_mut(&mut self, handle: Handle<T>) -> &mut T {
        &mut self.slots[handle.index()]
    }
}
