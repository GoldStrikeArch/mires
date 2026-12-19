//! Internal panic machinery: panic depth counter, payload stack, panic hooks, and unwind catching.

use crate::any::Any;
use crate::boxed::Box;
use crate::cell::{Cell, UnsafeCell};
use crate::panic::{Location, PanicHookInfo};
use crate::string::String;
use crate::vec::Vec;

type HookFn = Box<dyn Fn(&PanicHookInfo<'_>) + 'static + Sync + Send>;

/// Stored payload for an in-flight unwinding panic.
///
/// Keeping static strings and formatted `String`s unboxed in dedicated variants
/// avoids instantiating `dyn Any` vtables in programs that never call
/// `catch_unwind` or `panic_any`, while preserving the exact payload type
/// (`&'static str`, `String`, or arbitrary `Box<dyn Any + Send>`) when caught.
enum PanicPayload {
    StaticStr(&'static str),
    OwnedString(String),
    Any(Box<dyn Any + Send>),
}

impl PanicPayload {
    fn into_any(self) -> Box<dyn Any + Send> {
        match self {
            Self::StaticStr(s) => Box::new(s),
            Self::OwnedString(s) => Box::new(s),
            Self::Any(b) => b,
        }
    }

    fn into_message(self) -> String {
        match self {
            Self::StaticStr(s) => String::from(s),
            Self::OwnedString(s) => s,
            Self::Any(b) => payload_message(&*b),
        }
    }
}

fn payload_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        String::from(*s)
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("Box<dyn Any>")
    }
}

/// Single-threaded global panic state.
///
/// Tracks `catch_base_depth` (the active landing-pad unwind depth at entry to the
/// innermost active `catch_unwind`, distinguishing a legal nested `catch_unwind`
/// inside `Drop` from an uncaught double-panic during cleanup), `catch_depth`
/// (number of enclosing `catch_unwind` frames, so uncaught panics escaping to JS
/// never leak boxed payloads), and a stack of payloads so nested `catch_unwind`
/// calls inside destructors never clobber an outer in-flight panic's payload.
///
/// Active unwind depth itself lives in the JS runtime's realm-shared unwind
/// counter (`__rt.unwind_enter` / `__rt.unwind_exit` bracketing every emitted
/// Rust cleanup landing pad), so a panic that unwinds past all Rust frames into
/// JavaScript automatically leaves unwind depth at `0`.
///
/// Sound on single-threaded JavaScript targets (`singlethread = true`).
/// Single-threaded global panic depth/catch counters (primitive-only so
/// `str_provenance` never treats flag reads as `&str`-carrying static access).
struct PanicDepthState {
    catch_base_depth: Cell<usize>,
    catch_depth: Cell<usize>,
}

// SAFETY: `mires` targets single-threaded JavaScript execution (`singlethread = true`),
// so no concurrent thread can access `PanicDepthState`.
unsafe impl Sync for PanicDepthState {}

static PANIC_DEPTH: PanicDepthState = PanicDepthState {
    catch_base_depth: Cell::new(0),
    catch_depth: Cell::new(0),
};

/// Single-threaded global panic payload stack (separate from `PANIC_DEPTH` so
/// `panic = "abort"` and `R`/`!R` region-scoped `fat_str` code never pull
/// `&str`/`dyn Any` static references through depth checks).
struct PanicPayloads {
    payloads: UnsafeCell<Vec<PanicPayload>>,
}

// SAFETY: `mires` targets single-threaded JavaScript execution (`singlethread = true`),
// so no concurrent thread can access `PanicPayloads`.
unsafe impl Sync for PanicPayloads {}

static PANIC_PAYLOADS: PanicPayloads = PanicPayloads {
    payloads: UnsafeCell::new(Vec::new()),
};

/// Primitive-only flags for the global panic hook (kept separate from
/// `PANIC_HOOK_CUSTOM` so `panicking()` and fast checks never reference a
/// `dyn Fn(&PanicHookInfo<'_>)` static across `fat_str` region boundaries).
struct PanicHookFlags {
    has_custom: Cell<bool>,
    in_hook: Cell<bool>,
}

// SAFETY: `mires` targets single-threaded JavaScript execution (`singlethread = true`).
unsafe impl Sync for PanicHookFlags {}

static PANIC_HOOK_FLAGS: PanicHookFlags = PanicHookFlags {
    has_custom: Cell::new(false),
    in_hook: Cell::new(false),
};

/// Single-threaded global custom panic hook closure storage.
struct PanicHookCustom {
    custom: UnsafeCell<Option<HookFn>>,
}

// SAFETY: `mires` targets single-threaded JavaScript execution (`singlethread = true`).
unsafe impl Sync for PanicHookCustom {}

static PANIC_HOOK_CUSTOM: PanicHookCustom = PanicHookCustom {
    custom: UnsafeCell::new(None),
};

fn default_hook(info: &PanicHookInfo<'_>) {
    #[cfg(mires_panic_fmt_minimal)]
    {
        crate::sys::eprint_str(info.payload_as_str().unwrap_or("panicked"));
    }
    #[cfg(not(mires_panic_fmt_minimal))]
    {
        let text = alloc_crate::fmt::format(format_args!("thread 'main' {info}"));
        crate::sys::eprint_str(&text);
    }
}

/// Returns whether a custom panic hook has been registered via `std::panic::set_hook`.
///
/// Kept `#[inline(never)]` so `mires-link` can fold calls to `false` (and DCE
/// `invoke_custom_hook`, `PANIC_HOOK_CUSTOM`, `PanicHookInfo`, and `<&str as Any>`)
/// whenever `std::panicking::set_hook` is unreachable in the whole-program call graph.
#[inline(never)]
pub(crate) fn has_custom_hook() -> bool {
    PANIC_HOOK_FLAGS.has_custom.get()
}

/// Registers a custom panic hook, replacing the previously registered hook.
#[inline(never)]
pub(crate) fn set_hook(hook: HookFn) {
    if panicking() || PANIC_HOOK_FLAGS.in_hook.get() {
        panic!("cannot modify the panic hook from a panicking thread");
    }
    // Replace before dropping the previous hook so a panicking Drop leaves the new hook installed.
    // SAFETY: Single-threaded execution; `in_hook` is false so no borrow of `PANIC_HOOK_CUSTOM` is active.
    let old = unsafe { (*PANIC_HOOK_CUSTOM.custom.get()).replace(hook) };
    PANIC_HOOK_FLAGS.has_custom.set(true);
    drop(old);
}

/// Unregisters the current panic hook and returns it, registering the default hook in its place.
pub(crate) fn take_hook() -> HookFn {
    if panicking() || PANIC_HOOK_FLAGS.in_hook.get() {
        panic!("cannot modify the panic hook from a panicking thread");
    }
    PANIC_HOOK_FLAGS.has_custom.set(false);
    // SAFETY: Single-threaded execution; `in_hook` is false so no borrow of `PANIC_HOOK_CUSTOM` is active.
    let prev = unsafe { (*PANIC_HOOK_CUSTOM.custom.get()).take() };
    prev.unwrap_or_else(|| Box::new(default_hook))
}

/// Replaces the current panic hook with a wrapper receiving the previous hook and `PanicHookInfo`.
pub(crate) fn update_hook<F>(hook_fn: F)
where
    F: Fn(&(dyn Fn(&PanicHookInfo<'_>) + Send + Sync + 'static), &PanicHookInfo<'_>)
        + Sync
        + Send
        + 'static,
{
    let prev = take_hook();
    set_hook(Box::new(move |info| hook_fn(&*prev, info)));
}

#[cold]
#[inline(never)]
fn invoke_custom_hook(
    payload: &(dyn Any + Send),
    location: &'static Location<'static>,
    can_unwind: bool,
) {
    if !PANIC_HOOK_FLAGS.has_custom.get() || PANIC_HOOK_FLAGS.in_hook.get() {
        return;
    }
    struct HookGuard;
    impl Drop for HookGuard {
        fn drop(&mut self) {
            PANIC_HOOK_FLAGS.in_hook.set(false);
        }
    }
    PANIC_HOOK_FLAGS.in_hook.set(true);
    let _guard = HookGuard;
    // SAFETY: Single-threaded execution; `in_hook` is true so `set_hook`/`take_hook`/`update_hook`
    // cannot mutate `PANIC_HOOK_CUSTOM.custom` while this reference is alive.
    unsafe {
        if let Some(ref hook) = *PANIC_HOOK_CUSTOM.custom.get() {
            let info = PanicHookInfo::new(payload, location, can_unwind);
            hook(&info);
        }
    }
}

/// Returns `true` if the current execution is unwinding due to a panic.
#[inline]
pub(crate) fn panicking() -> bool {
    crate::sys::unwind_depth() > 0 || (has_custom_hook() && PANIC_HOOK_FLAGS.in_hook.get())
}

/// Returns the current panic nesting depth (internal hook for `mires-test`).
#[doc(hidden)]
#[inline]
pub fn panic_depth() -> usize {
    crate::sys::unwind_depth()
}

/// Restores the active unwind depth and takes any stored panic payload left behind
/// by a non-unwinding abort boundary (internal hook for `mires-test`).
#[doc(hidden)]
pub fn take_panic_payload(restore_depth: usize) -> Option<Box<dyn Any + Send>> {
    crate::sys::set_unwind_depth(restore_depth);
    PANIC_DEPTH.catch_base_depth.set(restore_depth);
    if PANIC_DEPTH.catch_depth.get() > restore_depth {
        PANIC_DEPTH.catch_depth.set(restore_depth);
    }
    pop_payload_above(restore_depth).map(PanicPayload::into_any)
}

#[inline]
fn payload_stack_len() -> usize {
    // SAFETY: Single-threaded execution; no overlapping borrows of `PANIC_PAYLOADS.payloads`.
    unsafe { (*PANIC_PAYLOADS.payloads.get()).len() }
}

#[inline]
fn push_payload(payload: PanicPayload) {
    if PANIC_DEPTH.catch_depth.get() == 0 {
        return;
    }
    // SAFETY: Single-threaded execution; no overlapping borrows of `PANIC_PAYLOADS.payloads`.
    unsafe {
        (*PANIC_PAYLOADS.payloads.get()).push(payload);
    }
}

#[inline]
fn pop_payload_above(prev_len: usize) -> Option<PanicPayload> {
    // SAFETY: Single-threaded execution; no overlapping borrows of `PANIC_PAYLOADS.payloads`.
    unsafe {
        let stack = &mut *PANIC_PAYLOADS.payloads.get();
        if stack.len() > prev_len {
            let last = stack.pop();
            stack.truncate(prev_len);
            last
        } else {
            None
        }
    }
}

#[inline]
fn truncate_payloads(len: usize) {
    // SAFETY: Single-threaded execution; no overlapping borrows of `PANIC_PAYLOADS.payloads`.
    unsafe {
        (*PANIC_PAYLOADS.payloads.get()).truncate(len);
    }
}

#[inline]
fn is_double_panic() -> bool {
    (cfg!(panic = "unwind") && crate::sys::unwind_depth() > PANIC_DEPTH.catch_base_depth.get())
        || (has_custom_hook() && PANIC_HOOK_FLAGS.in_hook.get())
}

/// Dispatches a `#[panic_handler]` invocation when a custom panic hook is installed.
#[cold]
#[inline(never)]
pub(crate) fn panic_handler_with_hook(info: &core_crate::panic::PanicInfo<'_>) -> ! {
    let location = info
        .location()
        .unwrap_or_else(core_crate::panic::Location::caller);
    let can_unwind = info.can_unwind();
    if let Some(msg) = info.message().as_str() {
        panic_with_static_str_at(msg, location, can_unwind)
    } else {
        #[cfg(mires_panic_fmt_minimal)]
        {
            panic_with_static_str_at("panicked", location, can_unwind)
        }
        #[cfg(not(mires_panic_fmt_minimal))]
        {
            panic_with_fmt_at(
                core_crate::format_args!("{}", info.message()),
                location,
                can_unwind,
            )
        }
    }
}

/// Raises a panic with a static message `&'static str` when no custom panic hook is active.
///
/// Takes a single `&str` parameter so region-scoped `fat_str` can bridge this exit
/// cleanly without pulling panic internals into a fat-str region.
#[cold]
#[inline(never)]
pub(crate) fn panic_with_static_str_no_hook(msg: &'static str, can_unwind: bool) -> ! {
    finish_static_str_panic(msg, can_unwind)
}

/// Raises a panic with a static message `&'static str`.
///
/// Always kept `#[cold] #[inline(never)]` so panic sites stay compact and
/// region-scoped `fat_str` can bridge this single-`&str` exit cleanly without
/// pulling `PANIC_HOOK_CUSTOM` / `PANIC_PAYLOADS` into a fat-str region.
#[cfg_attr(not(mires_panic_fmt_minimal), track_caller)]
#[inline(never)]
#[cold]
pub(crate) fn panic_with_static_str(msg: &'static str) -> ! {
    if has_custom_hook() {
        panic_with_static_str_at(msg, Location::caller(), true)
    } else {
        finish_static_str_panic(msg, true)
    }
}

#[cold]
#[inline(never)]
pub(crate) fn panic_with_static_str_at(
    msg: &'static str,
    location: &'static Location<'static>,
    can_unwind: bool,
) -> ! {
    let is_double = is_double_panic();
    let allow_unwind = cfg!(panic = "unwind") && can_unwind && !is_double;
    if has_custom_hook() {
        invoke_custom_hook(&msg, location, allow_unwind);
    }
    if allow_unwind {
        push_payload(PanicPayload::StaticStr(msg));
        crate::sys::panic_error(msg)
    } else if is_double {
        crate::sys::abort("panic in a destructor during cleanup")
    } else {
        crate::sys::abort(msg)
    }
}

#[inline]
fn finish_static_str_panic(msg: &'static str, can_unwind: bool) -> ! {
    let is_double = is_double_panic();
    let allow_unwind = cfg!(panic = "unwind") && can_unwind && !is_double;
    if allow_unwind {
        push_payload(PanicPayload::StaticStr(msg));
        crate::sys::panic_error(msg)
    } else if is_double {
        crate::sys::abort("panic in a destructor during cleanup")
    } else {
        crate::sys::abort(msg)
    }
}

/// Raises a panic with a formatted message `fmt::Arguments`.
///
/// Under `cfg(mires_panic_fmt_minimal)`, preserves static literal messages
/// (`panic!("day must be non-zero")`, `assert!(cond, "msg")`) via `args.as_str()`
/// while falling back to `"panicked"` for dynamic format strings (`panic!("{x}")`).
/// `mires-link`'s aligned-pointer `BitAnd` fold evaluates `args.as_str()` to `None`
/// at compile time for runtime `Arguments::new(...)`, so `<T as Display>::fmt` and
/// `core::fmt::Formatter` are completely eliminated by DCE.
#[cfg(mires_panic_fmt_minimal)]
#[inline(always)]
pub(crate) fn panic_with_fmt(args: crate::fmt::Arguments<'_>) -> ! {
    if let Some(s) = args.as_str() {
        panic_with_static_str(s)
    } else {
        panic_with_static_str("panicked")
    }
}

/// Raises a panic with a formatted message `fmt::Arguments`.
///
/// Uses the static-string fast path when no runtime formatting is needed.
#[cfg(not(mires_panic_fmt_minimal))]
#[track_caller]
#[inline(never)]
#[cold]
pub(crate) fn panic_with_fmt(args: crate::fmt::Arguments<'_>) -> ! {
    panic_with_fmt_at(args, Location::caller(), true)
}

#[cfg(not(mires_panic_fmt_minimal))]
#[inline(never)]
#[cold]
pub(crate) fn panic_with_fmt_no_hook(args: crate::fmt::Arguments<'_>, can_unwind: bool) -> ! {
    if let Some(s) = args.as_str() {
        finish_static_str_panic(s, can_unwind)
    } else {
        let text = alloc_crate::fmt::format(args);
        let is_double = is_double_panic();
        let allow_unwind = cfg!(panic = "unwind") && can_unwind && !is_double;
        if allow_unwind {
            if PANIC_DEPTH.catch_depth.get() > 0 {
                let msg_copy = text.clone();
                push_payload(PanicPayload::OwnedString(msg_copy));
            }
            crate::sys::panic_error(&text)
        } else if is_double {
            crate::sys::abort("panic in a destructor during cleanup")
        } else {
            crate::sys::abort(&text)
        }
    }
}

#[cfg(not(mires_panic_fmt_minimal))]
#[inline(never)]
#[cold]
pub(crate) fn panic_with_fmt_at(
    args: crate::fmt::Arguments<'_>,
    location: &'static Location<'static>,
    can_unwind: bool,
) -> ! {
    if let Some(s) = args.as_str() {
        panic_with_static_str_at(s, location, can_unwind)
    } else {
        let text = alloc_crate::fmt::format(args);
        let is_double = is_double_panic();
        let allow_unwind = cfg!(panic = "unwind") && can_unwind && !is_double;
        if has_custom_hook() {
            invoke_custom_hook(&text, location, allow_unwind);
        }
        if allow_unwind {
            if PANIC_DEPTH.catch_depth.get() > 0 {
                let msg_copy = text.clone();
                push_payload(PanicPayload::OwnedString(msg_copy));
            }
            crate::sys::panic_error(&text)
        } else if is_double {
            crate::sys::abort("panic in a destructor during cleanup")
        } else {
            crate::sys::abort(&text)
        }
    }
}

/// Raises a panic with a `Display`-formatted value (single `"{}"` argument).
///
/// Under `cfg(mires_panic_fmt_minimal)`, ignores the value and panics with a
/// static string so `<T as Display>::fmt` and `core::fmt::Formatter` are never
/// instantiated.
#[cfg(mires_panic_fmt_minimal)]
#[inline(always)]
pub(crate) fn panic_with_display<T: core_crate::fmt::Display>(_x: &T) -> ! {
    panic_with_static_str("panicked")
}

/// Raises a panic with a `Display`-formatted value (single `"{}"` argument).
#[cfg(not(mires_panic_fmt_minimal))]
#[track_caller]
#[inline(never)]
#[cold]
pub(crate) fn panic_with_display<T: core_crate::fmt::Display>(x: &T) -> ! {
    panic_with_fmt_at(core_crate::format_args!("{}", *x), Location::caller(), true)
}

/// Entry point for panicking with an arbitrary payload (`panic_any`).
#[track_caller]
#[inline(never)]
#[cold]
pub fn begin_panic<M: Any + Send>(msg: M) -> ! {
    let location = Location::caller();
    let boxed: Box<dyn Any + Send> = Box::new(msg);
    let text = payload_message(&*boxed);
    let is_double = is_double_panic();
    let allow_unwind = cfg!(panic = "unwind") && !is_double;
    if has_custom_hook() {
        invoke_custom_hook(&*boxed, location, allow_unwind);
    }
    if allow_unwind {
        push_payload(PanicPayload::Any(boxed));
        crate::sys::panic_error(&text)
    } else if is_double {
        crate::sys::abort("panic in a destructor during cleanup")
    } else {
        crate::sys::abort(&text)
    }
}

/// Resumes unwinding with a boxed panic payload without invoking the panic hook.
#[inline(never)]
#[cold]
pub(crate) fn resume_unwind(payload: Box<dyn Any + Send>) -> ! {
    let text = payload_message(&*payload);
    let is_double = is_double_panic();
    if cfg!(panic = "unwind") && !is_double {
        push_payload(PanicPayload::Any(payload));
        crate::sys::panic_error(&text)
    } else if is_double {
        crate::sys::abort("panic in a destructor during cleanup")
    } else {
        crate::sys::abort(&text)
    }
}

fn catch_unwind_payload<F, R>(f: F) -> Result<R, Option<PanicPayload>>
where
    F: FnOnce() -> R,
{
    if cfg!(panic = "abort") {
        return Ok(f());
    }
    struct CatchData<F, R> {
        f: Option<F>,
        out: Option<R>,
    }

    extern "C-unwind" fn trampoline<F: FnOnce() -> R, R>(raw: *mut u8) -> i32 {
        // SAFETY: `raw` is a valid pointer to `CatchData<F, R>` passed by
        // `catch_unwind_payload` below, alive for the synchronous JS `try` call.
        let data = unsafe { &mut *(raw as *mut CatchData<F, R>) };
        if let Some(func) = data.f.take() {
            data.out = Some(func());
        }
        0
    }

    let prev_depth = crate::sys::unwind_depth();
    let prev_base = PANIC_DEPTH.catch_base_depth.get();
    let prev_catch = PANIC_DEPTH.catch_depth.get();
    let prev_payload_len = payload_stack_len();
    PANIC_DEPTH.catch_base_depth.set(prev_depth);
    PANIC_DEPTH.catch_depth.set(prev_catch.saturating_add(1));
    let mut data = CatchData {
        f: Some(f),
        out: None,
    };
    let raw = (&mut data as *mut CatchData<F, R>).cast::<u8>();
    let res = crate::sys::catch_unwind_raw(trampoline::<F, R>, raw);
    PANIC_DEPTH.catch_base_depth.set(prev_base);
    PANIC_DEPTH.catch_depth.set(prev_catch);
    crate::sys::set_unwind_depth(prev_depth);
    if res.ok {
        truncate_payloads(prev_payload_len);
        match data.out {
            Some(val) => Ok(val),
            None => crate::sys::abort("catch_unwind trampoline returned without output"),
        }
    } else {
        Err(pop_payload_above(prev_payload_len))
    }
}

/// Invokes `f`, catching a Rust panic when compiled in unwind mode.
pub(crate) fn catch_unwind<F, R>(f: F) -> Result<R, Box<dyn Any + Send>>
where
    F: FnOnce() -> R,
{
    match catch_unwind_payload(f) {
        Ok(val) => Ok(val),
        Err(Some(payload)) => Err(payload.into_any()),
        Err(None) => Err(Box::new("panicked")),
    }
}

/// Invokes `f`, catching a Rust panic and returning its message without requiring `dyn Any`.
#[doc(hidden)]
pub fn catch_unwind_message<F, R>(f: F) -> Result<R, String>
where
    F: FnOnce() -> R,
{
    match catch_unwind_payload(f) {
        Ok(val) => Ok(val),
        Err(Some(payload)) => Err(payload.into_message()),
        Err(None) => Err(String::from("panicked")),
    }
}
