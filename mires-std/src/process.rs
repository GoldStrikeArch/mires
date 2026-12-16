//! Process termination, exit codes, and aborting.

use crate::ffi::OsStr;
use crate::fmt;
use crate::io;
use crate::path::Path;
use crate::vec::Vec;

/// The status code returned by `main` or `process::exit`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[must_use]
pub struct ExitCode(u8);

impl ExitCode {
    /// Successful program termination (`0`).
    pub const SUCCESS: ExitCode = ExitCode(0);

    /// Unsuccessful program termination (`1`).
    pub const FAILURE: ExitCode = ExitCode(1);

    #[inline]
    pub(crate) const fn to_isize(self) -> isize {
        self.0 as isize
    }
}

impl Default for ExitCode {
    #[inline]
    fn default() -> Self {
        ExitCode::SUCCESS
    }
}

impl From<u8> for ExitCode {
    #[inline]
    fn from(code: u8) -> Self {
        ExitCode(code)
    }
}

/// Trait for types that can be returned from `fn main()`.
#[lang = "termination"]
pub trait Termination {
    /// Converts this value into an [`ExitCode`].
    fn report(self) -> ExitCode;
}

impl Termination for () {
    #[inline]
    fn report(self) -> ExitCode {
        ExitCode::SUCCESS
    }
}

impl Termination for ! {
    #[inline]
    fn report(self) -> ExitCode {
        self
    }
}

impl Termination for ExitCode {
    #[inline]
    fn report(self) -> ExitCode {
        self
    }
}

impl<T: Termination, E: fmt::Debug> Termination for Result<T, E> {
    fn report(self) -> ExitCode {
        match self {
            Ok(val) => val.report(),
            Err(err) => {
                crate::eprintln!("Error: {err:?}");
                ExitCode::FAILURE
            }
        }
    }
}

/// Aborts the current program immediately without running destructors.
pub fn abort() -> ! {
    crate::sys::abort("process::abort")
}

/// Terminates the current program with the given exit code.
///
/// On JavaScript hosts without a process exit primitive, flushes standard
/// streams and aborts the execution.
pub fn exit(code: i32) -> ! {
    crate::io::stdio::flush_stdio();
    if code == 0 {
        crate::sys::abort("process::exit(0)")
    } else {
        crate::sys::abort("process::exit(non-zero)")
    }
}

/// Returns a synthetic process identifier (`1` in single-process JS hosts).
#[inline]
pub fn id() -> u32 {
    1
}

/// Describes the result of a process after it has terminated.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ExitStatus(i32);

impl ExitStatus {
    /// Was termination successful?
    #[must_use]
    #[inline]
    pub fn success(&self) -> bool {
        self.0 == 0
    }

    /// Returns the exit code of the process, if any.
    #[must_use]
    #[inline]
    pub fn code(&self) -> Option<i32> {
        Some(self.0)
    }
}

impl fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exit status: {}", self.0)
    }
}

/// The output of a finished process.
#[derive(PartialEq, Eq, Clone)]
pub struct Output {
    /// The status (exit code) of the process.
    pub status: ExitStatus,
    /// The data that the process wrote to stdout.
    pub stdout: Vec<u8>,
    /// The data that the process wrote to stderr.
    pub stderr: Vec<u8>,
}

impl fmt::Debug for Output {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Output")
            .field("status", &self.status)
            .field("stdout", &self.stdout)
            .field("stderr", &self.stderr)
            .finish()
    }
}

/// Describes what to do with a standard I/O stream for a child process.
#[derive(Debug)]
pub struct Stdio(());

impl Stdio {
    #[must_use]
    #[inline]
    pub fn piped() -> Stdio {
        Stdio(())
    }

    #[must_use]
    #[inline]
    pub fn inherit() -> Stdio {
        Stdio(())
    }

    #[must_use]
    #[inline]
    pub fn null() -> Stdio {
        Stdio(())
    }
}

/// A handle to a child process's standard input (stdin).
pub struct ChildStdin {
    _private: (),
}

impl fmt::Debug for ChildStdin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildStdin").finish_non_exhaustive()
    }
}

impl io::Write for ChildStdin {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl io::Write for &ChildStdin {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl io::IsTerminal for ChildStdin {
    #[inline]
    fn is_terminal(&self) -> bool {
        false
    }
}

impl From<ChildStdin> for Stdio {
    #[inline]
    fn from(_child: ChildStdin) -> Stdio {
        Stdio(())
    }
}

/// A handle to a child process's standard output (stdout).
pub struct ChildStdout {
    _private: (),
}

impl fmt::Debug for ChildStdout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildStdout").finish_non_exhaustive()
    }
}

impl io::Read for ChildStdout {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }
}

impl io::IsTerminal for ChildStdout {
    #[inline]
    fn is_terminal(&self) -> bool {
        false
    }
}

impl From<ChildStdout> for Stdio {
    #[inline]
    fn from(_child: ChildStdout) -> Stdio {
        Stdio(())
    }
}

/// A handle to a child process's standard error (stderr).
pub struct ChildStderr {
    _private: (),
}

impl fmt::Debug for ChildStderr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildStderr").finish_non_exhaustive()
    }
}

impl io::Read for ChildStderr {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }
}

impl io::IsTerminal for ChildStderr {
    #[inline]
    fn is_terminal(&self) -> bool {
        false
    }
}

impl From<ChildStderr> for Stdio {
    #[inline]
    fn from(_child: ChildStderr) -> Stdio {
        Stdio(())
    }
}

/// Representation of a running or exited child process (unsupported on JS targets).
#[derive(Debug)]
pub struct Child {
    /// The handle for writing to the child's standard input (stdin), if captured.
    pub stdin: Option<ChildStdin>,
    /// The handle for reading from the child's standard output (stdout), if captured.
    pub stdout: Option<ChildStdout>,
    /// The handle for reading from the child's standard error (stderr), if captured.
    pub stderr: Option<ChildStderr>,
    _private: (),
}

impl Child {
    pub fn kill(&mut self) -> io::Result<()> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    #[must_use]
    pub fn id(&self) -> u32 {
        0
    }

    pub fn wait(&mut self) -> io::Result<ExitStatus> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    pub fn wait_with_output(self) -> io::Result<Output> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }
}

/// A process builder (spawning always returns [`io::ErrorKind::Unsupported`] on JS targets).
#[derive(Debug)]
pub struct Command {
    _private: (),
}

impl Command {
    #[must_use]
    pub fn new<S: AsRef<OsStr>>(_program: S) -> Command {
        Command { _private: () }
    }

    pub fn arg<S: AsRef<OsStr>>(&mut self, _arg: S) -> &mut Command {
        self
    }

    pub fn args<I, S>(&mut self, _args: I) -> &mut Command
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self
    }

    pub fn env<K, V>(&mut self, _key: K, _val: V) -> &mut Command
    where
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self
    }

    pub fn envs<I, K, V>(&mut self, _vars: I) -> &mut Command
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self
    }

    pub fn env_remove<K: AsRef<OsStr>>(&mut self, _key: K) -> &mut Command {
        self
    }

    pub fn env_clear(&mut self) -> &mut Command {
        self
    }

    pub fn current_dir<P: AsRef<Path>>(&mut self, _dir: P) -> &mut Command {
        self
    }

    pub fn stdin<T: Into<Stdio>>(&mut self, _cfg: T) -> &mut Command {
        self
    }

    pub fn stdout<T: Into<Stdio>>(&mut self, _cfg: T) -> &mut Command {
        self
    }

    pub fn stderr<T: Into<Stdio>>(&mut self, _cfg: T) -> &mut Command {
        self
    }

    pub fn spawn(&mut self) -> io::Result<Child> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    pub fn output(&mut self) -> io::Result<Output> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }

    pub fn status(&mut self) -> io::Result<ExitStatus> {
        Err(io::const_error!(
            io::ErrorKind::Unsupported,
            "process spawning is not supported on JavaScript targets",
        ))
    }
}
