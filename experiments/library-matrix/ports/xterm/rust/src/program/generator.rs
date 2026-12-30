use super::output::Output;
use super::random::Random;
use super::vocabulary::{KEYS, LEVELS, UNICODE, WORDS};

/// Realistic terminal output, one operation at a time.
pub struct Generator {
    pub random: Random,
    pub out: Output,
    full_screen: bool,
}

impl Generator {
    pub fn new(seed: i32) -> Self {
        Self {
            random: Random::new(seed),
            out: Output::default(),
            full_screen: false,
        }
    }

    pub fn words(&mut self, count: i32) {
        for i in 0..count {
            if i > 0 {
                self.out.byte(b' ');
            }
            self.out.text(self.random.pick(&WORDS));
        }
    }

    pub fn words_up_to(&mut self, limit: i32) {
        let count = 1 + self.random.below(limit);
        self.words(count);
    }

    /// Leaves the alternate screen before anything that belongs to the shell.
    fn shell(&mut self) {
        if self.full_screen {
            self.full_screen = false;
            self.out.text(
                "\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>",
            );
        }
    }

    /// Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
    pub fn log(&mut self) {
        self.shell();
        for _ in 0..8 {
            self.log_line();
        }
    }

    fn log_line(&mut self) {
        let Self { random, out, .. } = self;
        out.text("\x1b[90m2026-01-");
        out.number(10 + random.below(20));
        out.byte(b'T');
        out.number(10 + random.below(14));
        out.byte(b':');
        out.number(10 + random.below(50));
        out.text("Z\x1b[39m ");
        let (color, name) = random.pick(&LEVELS);
        out.text("\x1b[1;");
        out.number(color);
        out.byte(b'm');
        out.text(name);
        out.text("\x1b[0m ");
        out.csi2(38, 5, ";");
        out.number(random.below(256));
        out.byte(b'm');
        out.text(random.pick(&WORDS));
        out.text("\x1b[m ");
        self.words_up_to(4);

        let Self { random, out, .. } = self;
        match random.below(8) {
            0 => {
                out.text(" \x1b]8;id=");
                out.number(random.below(20));
                out.text(";https://example.test/");
                out.text(random.pick(&WORDS));
                out.text("\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\");
            }
            1 => {
                for _ in 0..3 {
                    out.text("\r\x1b[K\x1b[32m[");
                    out.csi(1 + random.below(20), "C");
                    out.text("] ");
                    out.number(random.below(100));
                    out.text("%\x1b[0m");
                }
            }
            _ => {
                for _ in 0..random.below(3) {
                    out.text(" \x1b[3;38;2;");
                    out.number(random.below(256));
                    out.byte(b';');
                    out.number(random.below(256));
                    out.byte(b';');
                    out.number(random.below(256));
                    out.byte(b'm');
                    out.text(random.pick(&KEYS));
                    out.text("\x1b[23;39m=");
                    out.number(random.below(100_000));
                }
            }
        }
        out.text("\r\n");
    }

    /// One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
    /// repeated characters, a scroll region, inserted and deleted lines and characters.
    pub fn frame(&mut self, cols: i32, rows: i32) {
        if !self.full_screen {
            self.full_screen = true;
            self.out.text(
                "\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;",
            );
            self.out.text(self.random.pick(&WORDS));
            self.out.text(" - monitor\x07");
        }
        self.out.text("\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ");
        self.words(2);
        self.out.text("\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq");
        self.out.csi((cols - 3).max(1), "bk\x1b(B");
        for row in 3..rows - 1 {
            self.table_row(row, cols);
        }
        if rows > 6 {
            self.out.csi2(4, rows - 2, "r");
            self.out.csi2(rows - 2, 2, "H\n");
            self.words(1);
            self.out.csi2(5, 3, "H");
            self.out.csi(1 + self.random.below(2), "M");
            self.out.csi(1 + self.random.below(2), "L");
            self.words(1);
            self.out.text("\x1b[4;1H\x1bM\x1b[r");
        }
        self.out.csi2((rows - 1).max(1), 1, "H\x1b7");
        self.words(1);
        self.out.text("\x1b8\x1b[4h> \x1b[4l");
        self.out.csi(1 + self.random.below(4), "@");
        self.out.csi(1 + self.random.below(4), "P");
        self.out.csi2(rows, 1, "H\x1b[48;2;");
        self.out.number(self.random.below(256));
        self.out.text(";40;80;97m\t");
        self.words(1);
        self.out.text("\x1b[K\x1b[m\x1b[?2026l");
    }

    fn table_row(&mut self, row: i32, cols: i32) {
        let Self { random, out, .. } = self;
        out.csi2(row, 1, "H\x1b(0x\x1b(B");
        out.csi2(38, 5, ";");
        out.number(random.below(256));
        out.byte(b'm');
        out.number(1000 + random.below(60_000));
        out.text("\x1b[39m");
        out.csi(12, "G");
        out.text(random.pick(&WORDS));
        out.csi(4, "X");
        out.csi(2 + random.below(6), "C");
        out.csi2(48, 5, ";");
        out.number(16 + random.below(216));
        out.text("m ");
        out.csi(1 + random.below(12), "b\x1b[49m ");
        self.words_up_to(2);
        self.out.text("\x1b[K");
        self.out.csi2(row, cols, "H\x1b(0x\x1b(B");
    }

    /// Three lines of mixed scripts with extended underline attributes.
    pub fn unicode(&mut self) {
        self.shell();
        let Self { random, out, .. } = self;
        for _ in 0..3 {
            match random.below(4) {
                0 => {
                    out.csi(4, ":3;58:5:");
                    out.number(random.below(256));
                    out.byte(b'm');
                }
                1 => {
                    out.text("\x1b[9;53;58:2::");
                    out.number(random.below(256));
                    out.text(":20:30m");
                }
                _ => {}
            }
            for _ in 0..6 + random.below(20) {
                out.text(random.pick(&UNICODE));
                if random.below(3) > 0 {
                    out.byte(b' ');
                }
            }
            out.text("\x1b[0m\r\n");
        }
    }

    /// One logical line that wraps over many rows, plain or with wide characters.
    pub fn long(&mut self) {
        self.shell();
        let Self { random, out, .. } = self;
        let wide = random.below(3) == 0;
        for _ in 0..10 + random.below(40) {
            let vocabulary: &[&str] = if wide && random.below(4) == 0 {
                &UNICODE
            } else {
                &WORDS
            };
            out.text(random.pick(vocabulary));
            out.byte(b' ');
        }
        out.text("\r\n");
    }
}
