//! The random part of the corpus: any sequence, valid or not.

use super::generator::Generator;
use super::vocabulary::UNICODE;

const FINALS: [&str; 48] = [
    "@", " @", "A", " A", "B", "C", "D", "E", "F", "G", "H", "H", "I", "J", "?J", "K", "?K", "L",
    "M", "P", "S", "T", "X", "Z", "`", "a", "b", "c", ">c", "d", "e", "f", "g", "n", "?n", "!p",
    " q", "r", "r", "s", "u", "t", "'}", "'~", "\"q", "y", "=z", "#%x",
];

const COLORS: [&str; 17] = [
    "38;5;200",
    "48;5;17",
    "38;2;1;2;3",
    "48;2;250;128;7",
    "38:5:99",
    "48:2::9:8:7",
    "38:2:9:8:7",
    "58:5:130",
    "58:2::1:2:3",
    "58;5;44",
    "38",
    "48;5",
    "38;7",
    "59",
    "39",
    "49",
    "58;2;5",
];

const MODES: [i32; 29] = [
    1, 2, 3, 6, 6, 7, 9, 12, 25, 45, 45, 47, 66, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016,
    1047, 1048, 1049, 2004, 2026, 8, 67, 77,
];

const CONTROLS: [u8; 14] = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127];

const ESCAPES: [&str; 42] = [
    "\x1b7", "\x1b8", "\x1bD", "\x1bE", "\x1bH", "\x1bM", "\x1b=", "\x1b>", "\x1bc", "\x1bn",
    "\x1bo", "\x1b|", "\x1b}", "\x1b~", "\x1b%@", "\x1b%G", "\x1b(0", "\x1b(B", "\x1b)0", "\x1b)A",
    "\x1b*4", "\x1b+5", "\x1b-C", "\x1b.R", "\x1b/Q", "\x1b(K", "\x1b(Y", "\x1b(E", "\x1b(6",
    "\x1b(Z", "\x1b(H", "\x1b(7", "\x1b(=", "\x1b(<", "\x1b#8", "\x1b#3", "\x1b\\", "\x1bz",
    "\u{9b}2C", "\u{84}", "\u{85}", "\u{88}",
];

const STRINGS: [&str; 27] = [
    "\x1b]0;both\x07",
    "\x1b]1;icon\x1b\\",
    "\x1b]2;títle 端\x07",
    "\x1b]2;aborted\x18",
    "\x1b]2\x07",
    "\x1b]7;file://host/dir\x07",
    "\x1b]x;y\x07",
    "\x1b]8;;https://a.test\x07",
    "\x1b]8;id=7;https://b.test/x;y\x07",
    "\x1b]8;k=v:id=;https://c.test\x07",
    "\x1b]8;;\x07",
    "\x1b]8;x;\x07",
    "\x1b]8\x07",
    "\u{9d}2;c1\u{9c}",
    "\x1bP$qm\x1b\\",
    "\x1bP$qr\x1b\\",
    "\x1bP$q\"q\x1b\\",
    "\x1bP$q\"p\x1b\\",
    "\x1bP$q q\x1b\\",
    "\x1bP$qz\x1b\\",
    "\x1bP$qr\x18",
    "\x1bP1;2|x\x1b\\",
    "\x1bP>q\x1b\\",
    "\x1bPq#0é\u{9c}",
    "\x1b_apc\x1b\\",
    "\x1b^pm\u{9c}",
    "\x1bXsos\x1b\\",
];

impl Generator {
    /// Twenty random sequences, malformed ones and invalid UTF-8 included.
    pub fn fuzz(&mut self, cols: i32, rows: i32) {
        for _ in 0..20 {
            match self.random.below(16) {
                0..5 => self.fuzz_control(cols, rows),
                5..7 => self.fuzz_rendition(),
                7 => self.out.text(self.random.pick(&ESCAPES)),
                8 => self.out.byte(self.random.pick(&CONTROLS)),
                9 => self.out.text(self.random.pick(&STRINGS)),
                10 => self.fuzz_mode(),
                11 => {
                    for _ in 0..=self.random.below(4) {
                        self.out.byte(self.random.below(256) as u8);
                    }
                }
                12 => self.out.text(self.random.pick(&UNICODE)),
                _ => self.words_up_to(2),
            }
        }
    }

    fn parameter(&mut self, cols: i32, rows: i32) {
        let value = match self.random.below(7) {
            0 => return,
            1 => 0,
            2 => self.random.below(cols + 3),
            3 => self.random.below(rows + 3),
            4 => 999,
            _ => 1 + self.random.below(5),
        };
        self.out.number(value);
    }

    fn fuzz_control(&mut self, cols: i32, rows: i32) {
        let sequence = self.random.pick(&FINALS);
        let erase = matches!(sequence, "J" | "?J");
        // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
        if erase {
            self.out.text("\x1b[1G");
        }
        self.out.text("\x1b[");
        let intermediates = match sequence.as_bytes() {
            [prefix @ b'<'..=b'?', _, ..] => {
                self.out.byte(*prefix);
                &sequence[1..]
            }
            _ => sequence,
        };
        if erase || matches!(sequence, "K" | "?K" | "g") {
            self.out.number(self.random.below(5));
        } else {
            for i in 0..self.random.below(4) {
                if i > 0 {
                    self.out.byte(b';');
                }
                self.parameter(cols, rows);
            }
        }
        self.out.text(intermediates);
    }

    fn fuzz_rendition(&mut self) {
        self.out.text("\x1b[");
        for count in (0..=self.random.below(5)).rev() {
            match self.random.below(8) {
                0 => self.out.text(self.random.pick(&COLORS)),
                1 => {
                    self.out.text("4:");
                    self.out.number(self.random.below(8));
                }
                2 => self.out.number(90 + self.random.below(20)),
                _ => self.out.number(self.random.below(60)),
            }
            if count > 0 {
                self.out.byte(b';');
            }
        }
        self.out.byte(b'm');
    }

    fn fuzz_mode(&mut self) {
        let query = self.random.below(4) == 0;
        if self.random.below(5) == 0 {
            self.out.text("\x1b[");
            self.out.number(self.random.pick(&[2, 4, 12, 20, 99]));
        } else {
            self.out.text("\x1b[?");
            self.out.number(self.random.pick(&MODES));
            if self.random.below(4) == 0 && !query {
                self.out.byte(b';');
                self.out.number(self.random.pick(&MODES));
            }
        }
        let end = match query {
            true => "$p",
            false if self.random.below(2) == 0 => "h",
            false => "l",
        };
        self.out.text(end);
    }
}
