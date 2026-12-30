//! A list with a maximum length that drops items at the start when it overflows.

/// Told about every change that moves items to other indexes.
pub trait Observer {
    fn on_trim(&mut self, amount: usize);
    fn on_insert(&mut self, index: usize, amount: usize);
    fn on_delete(&mut self, index: usize, amount: usize);
}

pub struct CircularList<T, O> {
    slots: Vec<Option<T>>,
    start: usize,
    length: usize,
    pub observer: O,
}

impl<T, O: Observer> CircularList<T, O> {
    pub fn new(max_length: usize, observer: O) -> Self {
        Self {
            slots: empty_slots(max_length),
            start: 0,
            length: 0,
            observer,
        }
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn max_length(&self) -> usize {
        self.slots.len()
    }

    pub fn is_full(&self) -> bool {
        self.length == self.slots.len()
    }

    fn slot(&self, index: usize) -> usize {
        (self.start + index) % self.slots.len()
    }

    pub fn set_max_length(&mut self, max_length: usize) {
        if max_length == self.slots.len() {
            return;
        }
        let mut slots = empty_slots(max_length);
        for (index, slot) in slots.iter_mut().enumerate().take(self.length) {
            *slot = self.take(index);
        }
        self.slots = slots;
        self.start = 0;
    }

    /// New items start out missing and must be set.
    pub fn set_len(&mut self, length: usize) {
        self.length = length;
    }

    pub fn get(&self, index: usize) -> Option<&T> {
        self.slots[self.slot(index)].as_ref()
    }

    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        let slot = self.slot(index);
        self.slots[slot].as_mut()
    }

    pub fn take(&mut self, index: usize) -> Option<T> {
        let slot = self.slot(index);
        self.slots[slot].take()
    }

    pub fn set(&mut self, index: usize, value: Option<T>) {
        let slot = self.slot(index);
        self.slots[slot] = value;
    }

    /// Sets a slot by an index that may lie before the first item. As in the original, which has no
    /// bounds check either, such an item lands on the end of the ring once the ring has turned.
    pub fn set_unchecked(&mut self, index: i32, value: T) {
        let slot = (self.start as i32 + index) % self.slots.len() as i32;
        if slot >= 0 {
            self.slots[slot as usize] = Some(value);
        }
    }

    pub fn push(&mut self, value: T) {
        self.set(self.length, Some(value));
        if self.is_full() {
            self.start = (self.start + 1) % self.slots.len();
            self.observer.on_trim(1);
        } else {
            self.length += 1;
        }
    }

    /// Drops the first item of a full list and returns its slot, now the last one, for reuse.
    pub fn recycle(&mut self) -> Option<&mut T> {
        self.start = (self.start + 1) % self.slots.len();
        self.observer.on_trim(1);
        self.get_mut(self.length - 1)
    }

    /// Shortens the list by one. The item stays readable past the end until its slot is reused.
    pub fn pop(&mut self) {
        self.length -= 1;
    }

    pub fn remove(&mut self, start: usize, count: usize) {
        for index in start..self.length - count {
            let value = self.take(index + count);
            self.set(index, value);
        }
        self.length -= count;
        self.observer.on_delete(start, count);
    }

    pub fn insert(&mut self, start: usize, value: T) {
        for index in (start..self.length).rev() {
            let moved = self.take(index);
            self.set(index + 1, moved);
        }
        self.set(start, Some(value));
        self.observer.on_insert(start, 1);
        if self.is_full() {
            self.start += 1;
            self.observer.on_trim(1);
        } else {
            self.length += 1;
        }
    }

    pub fn trim_start(&mut self, count: usize) {
        let count = count.min(self.length);
        self.start += count;
        self.length -= count;
        self.observer.on_trim(count);
    }

    /// Moves `count` items one index down, over the item before them.
    pub fn shift_down(&mut self, start: usize, count: usize) {
        for index in start..start + count {
            let value = self.take(index);
            self.set(index - 1, value);
        }
    }

    /// Moves `count` items one index up, over the item after them.
    pub fn shift_up(&mut self, start: usize, count: usize) {
        for index in (start..start + count).rev() {
            let value = self.take(index);
            self.set(index + 1, value);
        }
    }
}

fn empty_slots<T>(length: usize) -> Vec<Option<T>> {
    let mut slots = Vec::with_capacity(length);
    slots.resize_with(length, || None);
    slots
}
