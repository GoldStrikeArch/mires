//! Regression for `patches/unwind/0002-stdlib-cold-nounwind.patch`:
//! Under `-Cpanic=unwind` with a catching `#[panic_handler]` (`js_panic_error`),
//! core panics (`Option::unwrap`, `Option::expect`, `Result::unwrap`, `assert_eq!`,
//! slice/Vec OOB indexing, and `str` OOB slicing) MUST unwind and execute every live
//! `Drop` guard in LIFO order before `catch_unwind` resumes.

#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::hint::black_box;

#[repr(C)]
struct JsCatchResult {
    ok: bool,
    value: i32,
}

#[allow(improper_ctypes)]
unsafe extern "C-unwind" {
    fn js_log_bool(x: bool);
    fn js_log_i32(x: i32);
    fn js_panic_error(msg: &str) -> !;
    fn js_catch_unwind(f: extern "C-unwind" fn(*mut u8) -> i32, arg: *mut u8) -> JsCatchResult;
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: mirrors `mires-std`'s unwind-mode panic handler.
    unsafe { js_panic_error("core-panic") }
}

fn catch<F: FnOnce() -> i32>(f: F) -> Result<i32, ()> {
    struct State<F> {
        f: Option<F>,
    }
    extern "C-unwind" fn trampoline<F: FnOnce() -> i32>(raw: *mut u8) -> i32 {
        // SAFETY: `raw` points to a live `State<F>` on the caller stack.
        let state = unsafe { &mut *(raw.cast::<State<F>>()) };
        if let Some(func) = state.f.take() {
            func()
        } else {
            0
        }
    }
    let mut state = State { f: Some(f) };
    let res =
        unsafe { js_catch_unwind(trampoline::<F>, (&mut state as *mut State<F>).cast::<u8>()) };
    if res.ok {
        Ok(res.value)
    } else {
        Err(())
    }
}

struct DropLog<'a> {
    log: &'a RefCell<Vec<i32>>,
    id: i32,
}

impl Drop for DropLog<'_> {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

#[inline(never)]
fn unwrap_none_with_guards(log: &RefCell<Vec<i32>>) -> i32 {
    let _g1 = DropLog { log, id: 10 };
    let _g2 = DropLog { log, id: 11 };
    let opt: Option<i32> = black_box(None);
    opt.unwrap()
}

#[inline(never)]
fn expect_none_with_guard(log: &RefCell<Vec<i32>>) -> i32 {
    let _g = DropLog { log, id: 20 };
    let opt: Option<i32> = black_box(None);
    opt.expect("expected a value")
}

#[inline(never)]
fn result_unwrap_err_with_guard(log: &RefCell<Vec<i32>>) -> i32 {
    let _g = DropLog { log, id: 30 };
    let res: Result<i32, i32> = black_box(Err(7));
    res.unwrap()
}

#[inline(never)]
fn assert_eq_fail_with_guard(log: &RefCell<Vec<i32>>) -> i32 {
    let _g = DropLog { log, id: 40 };
    assert_eq!(black_box(1_i32), black_box(2_i32));
    0
}

#[inline(never)]
fn vec_oob_with_guard(log: &RefCell<Vec<i32>>) -> i32 {
    let _g = DropLog { log, id: 50 };
    let v = vec![1_i32, 2, 3];
    v[black_box(99)]
}

#[inline(never)]
fn str_oob_with_guard(log: &RefCell<Vec<i32>>) -> i32 {
    let _g = DropLog { log, id: 60 };
    let s = black_box("abc");
    s[0..black_box(99)].len() as i32
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let log = RefCell::new(Vec::new());

    let r1 = catch(|| unwrap_none_with_guards(&log));
    let r2 = catch(|| expect_none_with_guard(&log));
    let r3 = catch(|| result_unwrap_err_with_guard(&log));
    let r4 = catch(|| assert_eq_fail_with_guard(&log));
    let r5 = catch(|| vec_oob_with_guard(&log));
    let r6 = catch(|| str_oob_with_guard(&log));

    let entries = log.borrow();
    unsafe {
        js_log_bool(r1.is_err());
        js_log_bool(r2.is_err());
        js_log_bool(r3.is_err());
        js_log_bool(r4.is_err());
        js_log_bool(r5.is_err());
        js_log_bool(r6.is_err());
        js_log_i32(entries.len() as i32);
        for &id in entries.iter() {
            js_log_i32(id);
        }
    }
}
