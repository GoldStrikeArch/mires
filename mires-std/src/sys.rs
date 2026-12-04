//! Bridge to the JavaScript runtime shim (`runtime/shim.js`).
//!
//! All foreign declarations use the `"C-unwind"` ABI so under `-Cpanic=unwind`
//! host exceptions thrown by `js_panic_error` or inside `js_catch_unwind`
//! unwind cleanly through Rust `Drop` frames without triggering unwind-check
//! errors.

/// Return object produced by `__rt.js_catch_unwind(fn, arg)`.
///
/// Two non-ZST fields guarantee `mires` represents this as a JS object
/// `{ ok, value }` rather than peeling it as a single-field transparent wrapper.
#[repr(C)]
pub(crate) struct JsCatchResult {
    pub(crate) ok: bool,
    pub(crate) value: i32,
}

#[allow(improper_ctypes)]
unsafe extern "C-unwind" {
    fn js_log_str(s: &str);
    fn js_eprint_str(s: &str);
    fn js_abort(msg: &str) -> !;
    fn js_panic_error(msg: &str) -> !;
    fn js_now_ms() -> f64;
    fn js_epoch_ms() -> f64;
    fn js_getrandom_bytes(ptr: *mut u8, len: usize) -> u32;
    fn js_catch_unwind(f: extern "C-unwind" fn(*mut u8) -> i32, arg: *mut u8) -> JsCatchResult;
    fn js_unwind_depth() -> usize;
    fn js_set_unwind_depth(depth: usize);
}

#[inline]
pub(crate) fn log_str(s: &str) {
    // SAFETY: `__rt.js_log_str` accepts a JS string and prints it via `console.log`.
    unsafe { js_log_str(s) }
}

#[inline]
pub(crate) fn eprint_str(s: &str) {
    // SAFETY: `__rt.js_eprint_str` accepts a JS string and prints it via `console.error`.
    unsafe { js_eprint_str(s) }
}

#[inline]
pub(crate) fn abort(msg: &str) -> ! {
    // SAFETY: `__rt.js_abort` throws a non-catchable abort error and never returns.
    unsafe { js_abort(msg) }
}

#[inline]
pub(crate) fn panic_error(msg: &str) -> ! {
    // SAFETY: `__rt.js_panic_error` throws a catchable JS Error and never returns.
    unsafe { js_panic_error(msg) }
}

#[inline]
pub(crate) fn now_ms() -> f64 {
    // SAFETY: `__rt.js_now_ms` returns a monotonic JS number in milliseconds.
    unsafe { js_now_ms() }
}

#[inline]
pub(crate) fn epoch_ms() -> f64 {
    // SAFETY: `__rt.js_epoch_ms` returns Unix epoch milliseconds as a JS number.
    unsafe { js_epoch_ms() }
}

/// Fills `len` bytes starting at `ptr` using the host WebCrypto CSPRNG.
///
/// Returns `0` on success or a non-zero error code if WebCrypto is unavailable.
///
/// # Safety
///
/// `ptr` must be valid for writing `len` bytes (or `len == 0`).
#[inline]
pub(crate) unsafe fn getrandom_bytes(ptr: *mut u8, len: usize) -> u32 {
    // SAFETY: Caller guarantees `ptr` is valid for writing `len` bytes (or `len == 0`).
    unsafe { js_getrandom_bytes(ptr, len) }
}

/// Safe slice wrapper around [`getrandom_bytes`], returning `true` on success.
#[inline]
pub(crate) fn fill_random_bytes(dest: &mut [u8]) -> bool {
    // SAFETY: `dest` is a valid mutable byte slice of length `dest.len()`.
    unsafe { getrandom_bytes(dest.as_mut_ptr(), dest.len()) == 0 }
}

mod rt_alloc {
    unsafe extern "C-unwind" {
        pub(super) fn alloc(size: usize, align: usize) -> *mut u8;
        pub(super) fn alloc_zeroed(size: usize, align: usize) -> *mut u8;
        pub(super) fn dealloc(ptr: *mut u8, size: usize, align: usize);
        pub(super) fn realloc(
            ptr: *mut u8,
            old_size: usize,
            align: usize,
            new_size: usize,
        ) -> *mut u8;
    }
}

#[inline]
pub(crate) unsafe fn rt_alloc(size: usize, align: usize) -> *mut u8 {
    // SAFETY: Caller guarantees non-zero `size` and valid power-of-two `align`.
    unsafe { rt_alloc::alloc(size, align) }
}

#[inline]
pub(crate) unsafe fn rt_alloc_zeroed(size: usize, align: usize) -> *mut u8 {
    // SAFETY: Caller guarantees non-zero `size` and valid power-of-two `align`.
    unsafe { rt_alloc::alloc_zeroed(size, align) }
}

#[inline]
pub(crate) unsafe fn rt_dealloc(ptr: *mut u8, size: usize, align: usize) {
    // SAFETY: Caller guarantees `ptr` came from `rt_alloc`/`rt_alloc_zeroed`/`rt_realloc`.
    unsafe { rt_alloc::dealloc(ptr, size, align) }
}

#[inline]
pub(crate) unsafe fn rt_realloc(
    ptr: *mut u8,
    old_size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `ptr` is live and `new_size` is non-zero.
    unsafe { rt_alloc::realloc(ptr, old_size, align, new_size) }
}

#[inline]
pub(crate) fn catch_unwind_raw(
    f: extern "C-unwind" fn(*mut u8) -> i32,
    arg: *mut u8,
) -> JsCatchResult {
    // SAFETY: `__rt.js_catch_unwind` invokes `f(arg)` inside JS `try/catch`,
    // rethrowing abort errors and returning `{ ok: true, value }` or `{ ok: false, error }`.
    unsafe { js_catch_unwind(f, arg) }
}

#[inline]
pub(crate) fn unwind_depth() -> usize {
    // SAFETY: `__rt.js_unwind_depth` reads the host unwind landing-pad depth counter.
    unsafe { js_unwind_depth() }
}

#[inline]
pub(crate) fn set_unwind_depth(depth: usize) {
    // SAFETY: `__rt.js_set_unwind_depth` restores the host unwind landing-pad depth counter.
    unsafe { js_set_unwind_depth(depth) }
}
