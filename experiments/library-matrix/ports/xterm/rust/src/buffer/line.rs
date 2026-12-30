use super::attributes::{bg, content, to_char, Attributes, Cell, ExtendedAttrs};
use super::sparse::Sparse;

/// 32-bit words per cell: content, foreground, background.
const CELL_SIZE: usize = 3;
const FG: usize = 1;
const BG: usize = 2;

/// One row of cells. Combined text and extended attributes live beside the packed words and are
/// only meaningful where a cell's flags say so.
#[derive(Clone, Default)]
pub struct BufferLine {
    data: Vec<u32>,
    combined: Sparse<String>,
    extended: Sparse<ExtendedAttrs>,
    length: usize,
    pub is_wrapped: bool,
}

impl BufferLine {
    pub fn new(cols: usize, fill: &Cell, is_wrapped: bool) -> Self {
        let mut line = Self {
            data: vec![0; cols * CELL_SIZE],
            length: cols,
            is_wrapped,
            ..Self::default()
        };
        for index in 0..cols {
            line.set_cell(index, fill);
        }
        line
    }

    pub fn len(&self) -> usize {
        self.length
    }

    /// Reads outside of the line are 0: a wide character cut off at the end of a line reports a
    /// trimmed length one past the line, and the cursor may stand past the last column.
    fn word(&self, index: usize, member: usize) -> u32 {
        self.data
            .get(index * CELL_SIZE + member)
            .copied()
            .unwrap_or(0)
    }

    /// Writes outside of the line are dropped, for the same reasons.
    fn write(&mut self, index: usize, content: u32, fg: u32, bg: u32) {
        let start = index * CELL_SIZE;
        if let Some(cell) = self.data.get_mut(start..start + CELL_SIZE) {
            cell[0] = content;
            cell[FG] = fg;
            cell[BG] = bg;
        }
    }

    pub fn width(&self, index: usize) -> u32 {
        self.word(index, 0) >> content::WIDTH_SHIFT
    }

    pub fn has_width(&self, index: usize) -> bool {
        self.word(index, 0) & content::WIDTH_MASK != 0
    }

    pub fn has_content(&self, index: usize) -> bool {
        self.word(index, 0) & content::HAS_CONTENT != 0
    }

    pub fn fg(&self, index: usize) -> u32 {
        self.word(index, FG)
    }

    pub fn bg(&self, index: usize) -> u32 {
        self.word(index, BG)
    }

    fn is_protected(&self, index: usize) -> bool {
        self.word(index, BG) & bg::PROTECTED != 0
    }

    /// The text of a cell, empty for an empty cell.
    pub fn text(&self, index: usize) -> String {
        let word = self.word(index, 0);
        if word & content::IS_COMBINED != 0 {
            return self.combined.get(index).cloned().unwrap_or_default();
        }
        match word & content::CODEPOINT_MASK {
            0 => String::new(),
            codepoint => to_char(codepoint).to_string(),
        }
    }

    pub fn load_cell(&self, index: usize, cell: &mut Cell) {
        cell.content = self.word(index, 0);
        cell.attributes.fg = self.word(index, FG);
        cell.attributes.bg = self.word(index, BG);
        if cell.is_combined() {
            cell.combined = self.combined.get(index).cloned().unwrap_or_default();
        }
        if cell.attributes.has_extended() {
            cell.attributes.extended = self.extended.get(index).copied().unwrap_or_default();
        }
    }

    pub fn set_cell(&mut self, index: usize, cell: &Cell) {
        if cell.is_combined() {
            self.combined.insert(index, cell.combined.clone());
        }
        if cell.attributes.has_extended() {
            self.extended.insert(index, cell.attributes.extended);
        }
        self.write(index, cell.content, cell.attributes.fg, cell.attributes.bg);
    }

    pub fn set_codepoint(
        &mut self,
        index: usize,
        codepoint: u32,
        width: u32,
        attributes: &Attributes,
    ) {
        if attributes.has_extended() {
            self.extended.insert(index, attributes.extended);
        }
        self.write(
            index,
            codepoint | (width << content::WIDTH_SHIFT),
            attributes.fg,
            attributes.bg,
        );
    }

    /// Stacks a combining character onto a cell. A width of 0 keeps the cell's width.
    pub fn add_codepoint(&mut self, index: usize, codepoint: u32, width: u32) {
        let mut word = self.word(index, 0);
        if word & content::IS_COMBINED != 0 {
            if let Some(text) = self.combined.get_mut(index) {
                text.push(to_char(codepoint));
            }
        } else if word & content::CODEPOINT_MASK != 0 {
            let text =
                String::from_iter([to_char(word & content::CODEPOINT_MASK), to_char(codepoint)]);
            self.combined.insert(index, text);
            word = (word & !content::CODEPOINT_MASK) | content::IS_COMBINED;
        } else {
            word = codepoint | (1 << content::WIDTH_SHIFT);
        }
        if width != 0 {
            word = (word & !content::WIDTH_MASK) | (width << content::WIDTH_SHIFT);
        }
        if let Some(slot) = self.data.get_mut(index * CELL_SIZE) {
            *slot = word;
        }
    }

    /// Replaces one half of a wide character by an empty cell.
    fn clear_half(&mut self, index: usize, fill: &Cell) {
        self.set_codepoint(index, 0, 1, &fill.attributes);
    }

    pub fn insert_cells(&mut self, position: usize, count: usize, fill: &Cell) {
        let position = position % self.length;
        if position > 0 && self.width(position - 1) == 2 {
            self.clear_half(position - 1, fill);
        }
        if count < self.length - position {
            let mut cell = Cell::default();
            for offset in (0..self.length - position - count).rev() {
                self.load_cell(position + offset, &mut cell);
                self.set_cell(position + count + offset, &cell);
            }
            for offset in 0..count {
                self.set_cell(position + offset, fill);
            }
        } else {
            for index in position..self.length {
                self.set_cell(index, fill);
            }
        }
        if self.width(self.length - 1) == 2 {
            self.clear_half(self.length - 1, fill);
        }
    }

    pub fn delete_cells(&mut self, position: usize, count: usize, fill: &Cell) {
        let position = position % self.length;
        if count < self.length - position {
            let mut cell = Cell::default();
            for offset in 0..self.length - position - count {
                self.load_cell(position + count + offset, &mut cell);
                self.set_cell(position + offset, &cell);
            }
            for index in self.length - count..self.length {
                self.set_cell(index, fill);
            }
        } else {
            for index in position..self.length {
                self.set_cell(index, fill);
            }
        }
        if position > 0 && self.width(position - 1) == 2 {
            self.clear_half(position - 1, fill);
        }
        if self.width(position) == 0 && !self.has_content(position) {
            self.clear_half(position, fill);
        }
    }

    pub fn replace_cells(&mut self, start: usize, end: usize, fill: &Cell, respect_protect: bool) {
        let open = |line: &Self, index: usize| !respect_protect || !line.is_protected(index);
        if start > 0 && self.width(start - 1) == 2 && open(self, start - 1) {
            self.clear_half(start - 1, fill);
        }
        if end < self.length && self.width(end - 1) == 2 && open(self, end) {
            self.clear_half(end, fill);
        }
        for index in start..end.min(self.length) {
            if open(self, index) {
                self.set_cell(index, fill);
            }
        }
    }

    /// Shrinking keeps the allocation, so growing back is free of copies.
    pub fn resize(&mut self, cols: usize, fill: &Cell) {
        if cols > self.length {
            self.data.resize(cols * CELL_SIZE, 0);
            for index in self.length..cols {
                self.set_cell(index, fill);
            }
        } else if cols < self.length {
            self.data.truncate(cols * CELL_SIZE);
            self.combined.truncate(cols);
            self.extended.truncate(cols);
        }
        self.length = cols;
    }

    pub fn fill(&mut self, fill: &Cell, respect_protect: bool) {
        if respect_protect {
            for index in 0..self.length {
                if !self.is_protected(index) {
                    self.set_cell(index, fill);
                }
            }
            return;
        }
        self.combined.clear();
        self.extended.clear();
        for index in 0..self.length {
            self.set_cell(index, fill);
        }
    }

    pub fn copy_from(&mut self, line: &Self) {
        if self.length == line.length {
            self.data.copy_from_slice(&line.data);
        } else {
            self.data = line.data.clone();
        }
        self.length = line.length;
        self.combined = line.combined.clone();
        self.extended = line.extended.clone();
        self.is_wrapped = line.is_wrapped;
    }

    pub fn trimmed_length(&self) -> usize {
        for index in (0..self.length).rev() {
            if self.has_content(index) {
                return index + self.width(index) as usize;
            }
        }
        0
    }

    fn copy_cell(
        &mut self,
        index: usize,
        words: [u32; CELL_SIZE],
        extended: Option<ExtendedAttrs>,
    ) {
        self.write(index, words[0], words[FG], words[BG]);
        if let Some(extended) = extended {
            self.extended.insert(index, extended);
        }
    }

    fn cell_words(&self, index: usize) -> ([u32; CELL_SIZE], Option<ExtendedAttrs>) {
        let words = [
            self.word(index, 0),
            self.word(index, FG),
            self.word(index, BG),
        ];
        let extended = (words[BG] & bg::HAS_EXTENDED != 0)
            .then(|| self.extended.get(index).copied().unwrap_or_default());
        (words, extended)
    }

    /// Copies cells of another line, and with them all combined text from `source_col` on.
    pub fn copy_cells_from(
        &mut self,
        source: &Self,
        source_col: usize,
        col: usize,
        count: usize,
        reverse: bool,
    ) {
        for step in 0..count {
            let cell = if reverse { count - 1 - step } else { step };
            let (words, extended) = source.cell_words(source_col + cell);
            self.copy_cell(col + cell, words, extended);
        }
        for index in source.combined.cols_from(source_col) {
            if let Some(text) = source.combined.get(index) {
                self.combined.insert(index - source_col + col, text.clone());
            }
        }
    }

    /// The same within one line. Combined text moves in ascending order and may be overwritten
    /// before it is read, as in the original, but text that arrives does not move again.
    pub fn copy_cells_within(
        &mut self,
        source_col: usize,
        col: usize,
        count: usize,
        reverse: bool,
    ) {
        for step in 0..count {
            let cell = if reverse { count - 1 - step } else { step };
            let (words, extended) = self.cell_words(source_col + cell);
            self.copy_cell(col + cell, words, extended);
        }
        let texts = self.combined.cols_from(source_col);
        for index in texts {
            if let Some(text) = self.combined.get(index).cloned() {
                self.combined.insert(index - source_col + col, text);
            }
        }
    }

    /// The text of the line up to its last cell with content.
    pub fn to_text(&self) -> String {
        let end = self.length.min(self.trimmed_length());
        let mut text = String::new();
        let mut col = 0;
        while col < end {
            let cell = self.text(col);
            text.push_str(if cell.is_empty() { " " } else { &cell });
            col += (self.width(col) as usize).max(1);
        }
        text
    }

    /// Whether a blank line kept for scrolling still fits the width and the erase colour.
    pub fn is_blank_for(&self, cols: usize, attributes: &Attributes) -> bool {
        self.length == cols && self.fg(0) == attributes.fg && self.bg(0) == attributes.bg
    }
}
