//! Anonymous pipe stubs returning [`io::ErrorKind::Unsupported`] on JS targets.

use crate::io::{self, ErrorKind, const_error};

/// Creates an anonymous pipe (`Unsupported` on JS targets).
#[inline]
pub fn pipe() -> io::Result<(PipeReader, PipeWriter)> {
    Err(const_error!(
        ErrorKind::Unsupported,
        "anonymous pipes are not supported on JavaScript targets",
    ))
}

/// Read end of an anonymous pipe (cannot be constructed on JS targets).
#[derive(Debug)]
pub struct PipeReader {
    _private: (),
}

/// Write end of an anonymous pipe (cannot be constructed on JS targets).
#[derive(Debug)]
pub struct PipeWriter {
    _private: (),
}

impl PipeReader {
    /// Creates a new [`PipeReader`] sharing the same underlying pipe (`Unsupported`).
    pub fn try_clone(&self) -> io::Result<Self> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }
}

impl PipeWriter {
    /// Creates a new [`PipeWriter`] sharing the same underlying pipe (`Unsupported`).
    pub fn try_clone(&self) -> io::Result<Self> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }
}

impl io::Read for PipeReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }
}

impl io::Read for &PipeReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }
}

impl io::Write for PipeWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl io::Write for &PipeWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(const_error!(
            ErrorKind::Unsupported,
            "anonymous pipes are not supported on JavaScript targets",
        ))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl From<PipeReader> for crate::process::Stdio {
    #[inline]
    fn from(_pipe: PipeReader) -> crate::process::Stdio {
        crate::process::Stdio::piped()
    }
}

impl From<PipeWriter> for crate::process::Stdio {
    #[inline]
    fn from(_pipe: PipeWriter) -> crate::process::Stdio {
        crate::process::Stdio::piped()
    }
}
