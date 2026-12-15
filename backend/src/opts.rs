//! The `-Cllvm-args` options, as this compilation parsed them.
//!
//! The options themselves — the [`Opts`] struct, the enums, and the parser — live in
//! [`mires_object::opts`], because `mires-link` runs the whole link step off the very same values and
//! must not depend on rustc to read them. What is left here is the seam to the compiler: turning a
//! [`Session`] into a [`Diagnostics`] sink, parsing `sess.opts.cg.llvm_args` once at
//! `CodegenBackend::init`, and storing the parsed [`Opts`] for this single-crate rustc process.

use std::sync::OnceLock;

use rustc_session::EarlySession;

pub(crate) use mires_object::opts::*;

static OPTS: OnceLock<Opts> = OnceLock::new();

/// An [`EarlySession`] as a [`Diagnostics`] sink. A newtype because neither the trait nor
/// `EarlySession` is this crate's.
pub(crate) struct SessionDiagnostics<'a>(pub(crate) &'a EarlySession);

impl Diagnostics for SessionDiagnostics<'_> {
    fn err(&self, message: &str) {
        self.0.dcx().err(message.to_owned());
    }

    fn warn(&self, message: &str) {
        self.0.dcx().warn(message.to_owned());
    }
}

/// Parses `-Cllvm-args` and installs the result. Reports bad options on `sess`.
pub(crate) fn init(sess: &EarlySession) {
    let _ = OPTS.set(parse_args(
        &sess.opts.cg.llvm_args,
        &SessionDiagnostics(sess),
    ));
}

/// The options this compilation runs with.
///
/// # Panics
///
/// Panics if called before [`init`] installs the parsed session options.
pub(crate) fn get() -> &'static Opts {
    OPTS.get().expect("backend opts initialized")
}
