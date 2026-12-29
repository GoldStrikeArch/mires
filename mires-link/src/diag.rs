//! The diagnostics sink.
//!
//! The link step used to report through the compiler's `DiagCtxt`. It runs in its own process now,
//! so it reports the same messages on stderr and hands the count back through the exit status; the
//! dylib streams the text through unchanged and turns a non-zero status into one rustc error. The
//! rendering is deliberately plain — `error: …` / `warning: …`, one indented `= note:` per note —
//! because every test that reads these messages greps for a substring of the message itself.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::io::Write;

/// Output wire format for link diagnostics (`MIRES_DIAG_FORMAT=json` vs plain text).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagFormat {
    Plain,
    Json,
}

impl DiagFormat {
    fn from_env() -> Self {
        match crate::env::read_knob(crate::env::EnvKnob::DiagFormat) {
            Some(val) if val.trim().eq_ignore_ascii_case("json") => Self::Json,
            _ => Self::Plain,
        }
    }
}

/// Where the link step's errors and warnings go.
#[derive(Default)]
pub struct Sink {
    errors: Cell<u32>,
    #[cfg(test)]
    warnings: RefCell<Vec<String>>,
    /// When `Some`, captures formatted diagnostics and raw report output in-memory instead of
    /// writing directly to process stderr (used by `mires-link --daemon` to forward diagnostics
    /// back in `DaemonResponse::LinkResult.stderr`).
    captured: Option<RefCell<String>>,
}

impl Sink {
    pub fn new() -> Sink {
        Sink::default()
    }

    /// Creates a sink that buffers diagnostics and report output in-memory for daemon forwarding.
    pub(crate) fn new_capturing() -> Sink {
        Sink {
            errors: Cell::new(0),
            #[cfg(test)]
            warnings: RefCell::new(Vec::new()),
            captured: Some(RefCell::new(String::new())),
        }
    }

    /// How many errors have been reported. A non-zero count fails the link.
    pub fn errors(&self) -> u32 {
        self.errors.get()
    }

    #[cfg(test)]
    pub(crate) fn warning_messages(&self) -> Vec<String> {
        self.warnings.borrow().clone()
    }

    pub fn err(&self, message: impl Into<String>) {
        self.struct_err(message).emit();
    }

    pub fn warn(&self, message: impl Into<String>) {
        let msg = message.into();
        #[cfg(test)]
        self.warnings.borrow_mut().push(msg.clone());
        self.emit_formatted("warning", &msg, &[]);
    }

    /// Writes raw diagnostic/report text directly to stderr (or the daemon capture buffer).
    pub(crate) fn write_stderr(&self, text: &str) {
        if let Some(buf) = &self.captured {
            buf.borrow_mut().push_str(text);
        } else {
            let _ = std::io::stderr().write_all(text.as_bytes());
        }
    }

    /// Writes a single diagnostic/report line directly to stderr (or the daemon capture buffer).
    pub(crate) fn write_stderr_line(&self, line: &str) {
        if let Some(buf) = &self.captured {
            let mut out = buf.borrow_mut();
            out.push_str(line);
            out.push('\n');
        } else {
            let mut stderr = std::io::stderr().lock();
            let _ = stderr.write_all(line.as_bytes());
            let _ = stderr.write_all(b"\n");
        }
    }

    /// Drains all captured diagnostic/report text (empty when not capturing).
    pub(crate) fn take_captured(&self) -> String {
        self.captured
            .as_ref()
            .map(|buf| std::mem::take(&mut *buf.borrow_mut()))
            .unwrap_or_default()
    }

    fn emit_formatted(&self, level: &str, message: &str, notes: &[String]) {
        let out = format_diag(DiagFormat::from_env(), level, message, notes);
        self.write_stderr(&out);
    }

    /// An error a caller attaches notes to before emitting, so that the note lines stay with their
    /// message when several links write to one stderr.
    pub fn struct_err(&self, message: impl Into<String>) -> Diag<'_> {
        Diag {
            sink: self,
            message: message.into(),
            notes: Vec::new(),
        }
    }
}

/// A `mires_object::opts::Diagnostics` sink, so the option parser and the lane warning report the
/// same way here as they do inside the compiler.
impl mires_object::opts::Diagnostics for Sink {
    fn err(&self, message: &str) {
        Sink::err(self, message);
    }

    fn warn(&self, message: &str) {
        Sink::warn(self, message);
    }
}

/// An error under construction.
#[must_use = "a diagnostic is only reported once `emit` is called"]
pub struct Diag<'a> {
    sink: &'a Sink,
    message: String,
    notes: Vec<String>,
}

impl Diag<'_> {
    pub fn note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    pub fn emit(self) {
        self.sink.errors.set(self.sink.errors.get() + 1);
        self.sink
            .emit_formatted("error", &self.message, &self.notes);
    }
}

fn push_json_str(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

/// Formats one diagnostic record in either human-readable plain text or NDJSON.
pub fn format_diag(format: DiagFormat, level: &str, message: &str, notes: &[String]) -> String {
    match format {
        DiagFormat::Plain => {
            let mut out = format!("{level}: {message}\n");
            for note in notes {
                let _ = writeln!(out, "  = note: {note}");
            }
            out
        }
        DiagFormat::Json => {
            let mut out = String::from("{\"level\":");
            push_json_str(&mut out, level);
            out.push_str(",\"message\":");
            push_json_str(&mut out, message);
            out.push_str(",\"notes\":[");
            for (idx, note) in notes.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, note);
            }
            out.push_str("]}\n");
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_diag_renders_plain_and_escaped_json_lines() {
        let notes = vec![
            "at src/lib.rs:42:5".to_owned(),
            "required by `app::run` (\"quoted\" \\ slash)\nline2".to_owned(),
        ];
        let plain = format_diag(DiagFormat::Plain, "error", "link failed", &notes);
        assert_eq!(
            plain,
            "error: link failed\n  = note: at src/lib.rs:42:5\n  = note: required by `app::run` (\"quoted\" \\ slash)\nline2\n"
        );

        let json = format_diag(DiagFormat::Json, "error", "bad \"msg\"\t\x01", &notes);
        assert_eq!(
            json,
            "{\"level\":\"error\",\"message\":\"bad \\\"msg\\\"\\t\\u0001\",\"notes\":[\"at src/lib.rs:42:5\",\"required by `app::run` (\\\"quoted\\\" \\\\ slash)\\nline2\"]}\n"
        );
    }
}
