//! Core I/O traits, error types, adapters, and streams.
//!
//! Re-exports upstream `alloc::io` (matching upstream `std::io` on `wasm32`)
//! and adds standard streams (`Stdout`, `Stderr`, `Stdin`), [`IsTerminal`],
//! OS-error constructors, and anonymous [`pipe`] stubs.

mod pipe;
pub(crate) mod stdio;

use crate::fmt;
use alloc_crate::io::OsFunctions;

pub use alloc_crate::io::{
    BorrowedBuf, BorrowedCursor, BufRead, BufReader, BufWriter, Bytes, Chain, Cursor, Empty, Error,
    ErrorKind, IntoInnerError, IoSlice, IoSliceMut, LineWriter, Lines, RawOsError, Read, Repeat,
    Result, Seek, SeekFrom, SimpleMessage, Sink, Split, Take, Write, WriterPanicked, const_error,
    copy, empty, read_to_string, repeat, sink,
};
pub use pipe::{PipeReader, PipeWriter, pipe};
pub use stdio::{
    _eprint, _eprintln, _print, _println, Stderr, StderrLock, Stdin, StdinLock, Stdout, StdoutLock,
    stderr, stdin, stdout,
};

impl Error {
    /// Returns an error representing the last OS error (unsupported on JS).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn last_os_error() -> Error {
        Error::from(ErrorKind::Unsupported)
    }

    /// Creates a new instance of an [`Error`] from a particular OS error code.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn from_raw_os_error(code: RawOsError) -> Error {
        const FUNCTIONS: &'static OsFunctions = &OsFunctions {
            format_os_error: |_code, f: &mut fmt::Formatter<'_>| {
                f.write_str("operation successful")
            },
            decode_error_kind: |_code| ErrorKind::Uncategorized,
            is_interrupted: |_code| false,
        };

        // SAFETY: `FUNCTIONS` is a static constant and never created at runtime.
        unsafe { Error::from_raw_os_error_with_functions(code, FUNCTIONS) }
    }
}

/// Trait to determine if a descriptor/handle refers to a terminal/tty.
pub trait IsTerminal {
    /// Returns `true` if the descriptor/handle refers to a terminal/tty.
    fn is_terminal(&self) -> bool;
}

impl<T: IsTerminal + ?Sized> IsTerminal for &T {
    #[inline]
    fn is_terminal(&self) -> bool {
        (**self).is_terminal()
    }
}

macro_rules! impl_is_terminal_false {
    ($($t:ty),* $(,)?) => {
        $(
            impl IsTerminal for $t {
                #[inline]
                fn is_terminal(&self) -> bool {
                    false
                }
            }
        )*
    };
}

impl_is_terminal_false!(
    Stdin,
    StdinLock<'_>,
    Stdout,
    StdoutLock<'_>,
    Stderr,
    StderrLock<'_>,
    crate::fs::File,
    PipeReader,
    PipeWriter,
);

/// The I/O prelude (`Read`, `Write`, `BufRead`, `Seek`).
pub mod prelude {
    pub use super::{BufRead, Read, Seek, Write};
}
