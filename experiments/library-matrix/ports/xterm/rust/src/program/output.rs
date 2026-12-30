use std::ops::Deref;

/// The bytes generated so far, as a pty would hold them.
#[derive(Default)]
pub struct Output(Vec<u8>);

impl Output {
    pub fn byte(&mut self, value: u8) {
        self.0.push(value);
    }

    pub fn text(&mut self, text: &str) {
        self.0.extend_from_slice(text.as_bytes());
    }

    pub fn number(&mut self, value: i32) {
        if value >= 10 {
            self.number(value / 10);
        }
        self.byte(b'0' + (value % 10) as u8);
    }

    /// CSI with one or two numbers and whatever follows them.
    pub fn csi(&mut self, value: i32, end: &str) {
        self.text("\x1b[");
        self.number(value);
        self.text(end);
    }

    pub fn csi2(&mut self, first: i32, second: i32, end: &str) {
        self.text("\x1b[");
        self.number(first);
        self.byte(b';');
        self.number(second);
        self.text(end);
    }

    pub fn drop_front(&mut self, count: usize) {
        self.0.drain(..count);
    }
}

impl Deref for Output {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}
