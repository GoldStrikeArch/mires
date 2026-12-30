use std::collections::HashMap;

/// Values for some columns of a line, by column. Most lines have none.
#[derive(Clone)]
pub struct Sparse<T>(HashMap<usize, T>);

impl<T> Default for Sparse<T> {
    fn default() -> Self {
        Self(HashMap::new())
    }
}

impl<T> Sparse<T> {
    pub fn get(&self, col: usize) -> Option<&T> {
        self.0.get(&col)
    }

    pub fn get_mut(&mut self, col: usize) -> Option<&mut T> {
        self.0.get_mut(&col)
    }

    pub fn insert(&mut self, col: usize, value: T) {
        self.0.insert(col, value);
    }

    pub fn truncate(&mut self, cols: usize) {
        self.0.retain(|&col, _| col < cols);
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// The columns from `start` on that have a value, in ascending order.
    pub fn cols_from(&self, start: usize) -> Vec<usize> {
        let mut cols: Vec<usize> = self.0.keys().copied().filter(|&col| col >= start).collect();
        cols.sort_unstable();
        cols
    }
}
