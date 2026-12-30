//! The benchmark program: scripted and generated output written into a terminal.

mod fuzz;
mod generator;
mod output;
mod random;
mod session;
mod vocabulary;

use mires::{FromJs, JsString};

use self::generator::Generator;
use self::session::Session;
use crate::terminal::Data;

pub use self::session::Output;

#[derive(FromJs)]
#[js(rename_all = "camelCase")]
pub struct Input {
    cols: i32,
    rows: i32,
    scrollback: usize,
    reflow_cursor_line: bool,
    encoding: String,
    writes: Vec<JsString>,
    split: usize,
    repeat: u32,
    sizes: Vec<(i32, i32)>,
    salt: i32,
    schedule: Vec<String>,
    bytes: usize,
    chunk: i32,
    resize_every: usize,
    detail: bool,
}

/// Writes the scripted strings: UTF-16 as it is, or one byte per code unit as UTF-8.
fn script(session: &mut Session, input: &Input) {
    let writes: Vec<Vec<u16>> = input
        .writes
        .iter()
        .map(|text| {
            (0..text.len())
                .filter_map(|index| text.code_unit_at(index))
                .collect()
        })
        .collect();
    for _ in 0..input.repeat {
        for text in &writes {
            let size = if input.split > 0 {
                input.split
            } else {
                text.len().max(1)
            };
            for part in text.chunks(size) {
                if input.encoding == "utf16" {
                    session.write(&Data::Utf16(part));
                } else {
                    let bytes: Vec<u8> = part.iter().map(|&unit| unit as u8).collect();
                    session.write(&Data::Utf8(&bytes));
                }
            }
        }
        for &(cols, rows) in &input.sizes {
            session.resize(cols, rows);
        }
    }
}

/// Generates operations in the order of the schedule until `bytes` are produced, and writes them
/// in chunks of random size that ignore sequence and character boundaries. Resizes fall between
/// chunks, wherever the output happens to be cut.
fn generate(session: &mut Session, input: &Input) {
    if input.schedule.is_empty() {
        return;
    }
    let mut generator = Generator::new(input.salt);
    let mut produced = 0;
    let mut size = 1 + generator.random.below(input.chunk);
    for (step, operation) in input.schedule.iter().cycle().enumerate() {
        if produced >= input.bytes {
            break;
        }
        let before = generator.out.len();
        let (cols, rows) = (
            session.terminal.input.service.cols,
            session.terminal.input.service.rows,
        );
        match operation.as_str() {
            "log" => generator.log(),
            "frame" => generator.frame(cols, rows),
            "unicode" => generator.unicode(),
            "long" => generator.long(),
            "fuzz" => generator.fuzz(cols, rows),
            _ => {}
        }
        produced += generator.out.len() - before;
        let mut start = 0;
        while generator.out.len() - start >= size as usize {
            let end = start + size as usize;
            session.write(&Data::Utf8(&generator.out[start..end]));
            start = end;
            size = 1 + generator.random.below(input.chunk);
        }
        generator.out.drop_front(start);
        if input.resize_every > 0 && step % input.resize_every == input.resize_every - 1 {
            // Widths in steps of 4: widening by one or two columns can throw in the reference
            // (CONTRACT.md).
            let cols = 4 + 4 * ((input.cols >> 3) + generator.random.below(input.cols >> 2));
            let rows = (input.rows >> 1).max(1) + generator.random.below(input.rows + 1);
            session.resize(cols, rows);
        }
    }
    if !generator.out.is_empty() {
        session.write(&Data::Utf8(&generator.out));
    }
}

pub fn run(input: &Input) -> Output {
    let mut session = Session::new(input);
    script(&mut session, input);
    generate(&mut session, input);
    session.finish()
}
