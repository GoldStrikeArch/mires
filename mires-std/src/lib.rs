//! Thin `std` sysroot crate for the `mires` (Rust-to-JavaScript) compiler.
//!
//! Provides everyday Rust standard library APIs over `core`, `alloc`, and the
//! minimal JavaScript runtime shim (`runtime/shim.js`), without requiring
//! `#![no_std]`, `extern crate alloc`, or a manual `#[panic_handler]` in user
//! crates.

#![no_std]
#![allow(internal_features)]
#![feature(
    alloc_error_handler,
    alloc_io,
    allocator_ext,
    allow_internal_unstable,
    clone_to_uninit,
    const_default,
    const_eval_select,
    const_format_args,
    const_trait_impl,
    core_intrinsics,
    core_io_borrowed_buf,
    core_io_internals,
    custom_test_frameworks,
    edition_panic,
    hasher_prefixfree_extras,
    io_const_error,
    io_const_error_internals,
    io_error_uncategorized,
    lang_items,
    panic_can_unwind,
    panic_internals,
    raw_os_error_ty,
    rustc_attrs,
    test,
    try_reserve_kind
)]
// Allow unused items across std APIs that exist for compatibility with upstream `std`.
#![allow(dead_code)]

#[doc(hidden)]
pub extern crate alloc as alloc_crate;
#[doc(hidden)]
pub extern crate core as core_crate;

mod macros;
mod num_float;
mod panicking;
mod sys;

pub mod ascii;
pub mod backtrace;
pub mod collections;
pub mod env;
pub mod ffi;
pub mod fs;
pub mod io;
pub mod net;
pub mod os;
pub mod panic;
pub mod path;
pub mod prelude;
pub mod process;
pub mod rt;
pub mod sync;
pub mod thread;
pub mod time;

// Re-export `core` modules.
pub use core_crate::any;
pub use core_crate::array;
pub use core_crate::cell;
pub use core_crate::char;
pub use core_crate::clone;
pub use core_crate::cmp;
pub use core_crate::convert;
pub use core_crate::default;
pub use core_crate::error;
pub use core_crate::future;
pub use core_crate::hint;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::i8;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::i16;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::i32;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::i64;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::i128;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::isize;
pub use core_crate::iter;
pub use core_crate::marker;
pub use core_crate::mem;
pub use core_crate::num;
pub use core_crate::ops;
pub use core_crate::option;
pub use core_crate::pin;
pub use core_crate::primitive;
pub use core_crate::ptr;
pub use core_crate::result;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::u8;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::u16;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::u32;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::u64;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::u128;
#[expect(deprecated, reason = "re-exported for upstream std compatibility")]
pub use core_crate::usize;

// Re-export `alloc` modules.
pub use alloc_crate::borrow;
pub use alloc_crate::boxed;
pub use alloc_crate::fmt;
pub use alloc_crate::format;
pub use alloc_crate::rc;
pub use alloc_crate::slice;
pub use alloc_crate::str;
pub use alloc_crate::string;
pub use alloc_crate::vec;

/// Memory allocation APIs, extending `alloc::alloc` with [`System`].
pub mod alloc {
    pub use alloc_crate::alloc::*;

    use core_crate::ptr::NonNull;

    /// The default system allocator backed directly by the Mires JS runtime heap.
    ///
    /// Calls the runtime allocator primitives directly rather than `alloc::alloc::{alloc, ...}`
    /// so custom `#[global_allocator]` wrappers that delegate to `std::alloc::System` never
    /// recurse back into `__rust_alloc`.
    #[derive(Debug, Default, Copy, Clone)]
    pub struct System;

    // SAFETY: `System` is a ZST handle to the single process-wide JS runtime heap, so all
    // clones/copies are equivalent and never unwind when cloned.
    unsafe impl AllocatorClone for System {}

    // SAFETY: Allocations from `System` live on the global runtime heap until explicitly
    // deallocated and are never invalidated by dropping a `System` handle.
    unsafe impl StaticAllocator for System {}

    unsafe impl GlobalAlloc for System {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            unsafe { crate::sys::rt_alloc(layout.size(), layout.align()) }
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            unsafe { crate::sys::rt_alloc_zeroed(layout.size(), layout.align()) }
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { crate::sys::rt_dealloc(ptr, layout.size(), layout.align()) }
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            unsafe { crate::sys::rt_realloc(ptr, layout.size(), layout.align(), new_size) }
        }
    }

    impl System {
        #[inline]
        fn alloc_impl(&self, layout: Layout, zeroed: bool) -> Result<NonNull<[u8]>, AllocError> {
            match layout.size() {
                0 => Ok(NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0)),
                size => unsafe {
                    let raw = if zeroed {
                        GlobalAlloc::alloc_zeroed(self, layout)
                    } else {
                        GlobalAlloc::alloc(self, layout)
                    };
                    let ptr = NonNull::new(raw).ok_or(AllocError)?;
                    Ok(NonNull::slice_from_raw_parts(ptr, size))
                },
            }
        }

        #[inline]
        unsafe fn grow_impl(
            &self,
            ptr: NonNull<u8>,
            old_layout: Layout,
            new_layout: Layout,
            zeroed: bool,
        ) -> Result<NonNull<[u8]>, AllocError> {
            debug_assert!(new_layout.size() >= old_layout.size());
            match old_layout.size() {
                0 => self.alloc_impl(new_layout, zeroed),
                old_size if old_layout.align() == new_layout.align() => unsafe {
                    let new_size = new_layout.size();
                    let raw = GlobalAlloc::realloc(self, ptr.as_ptr(), old_layout, new_size);
                    let new_ptr = NonNull::new(raw).ok_or(AllocError)?;
                    if zeroed {
                        core_crate::ptr::write_bytes(
                            new_ptr.as_ptr().add(old_size),
                            0,
                            new_size - old_size,
                        );
                    }
                    Ok(NonNull::slice_from_raw_parts(new_ptr, new_size))
                },
                old_size => unsafe {
                    let new_ptr = self.alloc_impl(new_layout, zeroed)?;
                    core_crate::ptr::copy_nonoverlapping(
                        ptr.as_ptr(),
                        new_ptr.as_ptr() as *mut u8,
                        old_size,
                    );
                    self.deallocate(ptr, old_layout);
                    Ok(new_ptr)
                },
            }
        }
    }

    unsafe impl Allocator for System {
        #[inline]
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            self.alloc_impl(layout, false)
        }

        #[inline]
        fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            self.alloc_impl(layout, true)
        }

        #[inline]
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            if layout.size() != 0 {
                unsafe { GlobalAlloc::dealloc(self, ptr.as_ptr(), layout) };
            }
        }

        #[inline]
        unsafe fn grow(
            &self,
            ptr: NonNull<u8>,
            old_layout: Layout,
            new_layout: Layout,
        ) -> Result<NonNull<[u8]>, AllocError> {
            unsafe { self.grow_impl(ptr, old_layout, new_layout, false) }
        }

        #[inline]
        unsafe fn grow_zeroed(
            &self,
            ptr: NonNull<u8>,
            old_layout: Layout,
            new_layout: Layout,
        ) -> Result<NonNull<[u8]>, AllocError> {
            unsafe { self.grow_impl(ptr, old_layout, new_layout, true) }
        }

        #[inline]
        unsafe fn shrink(
            &self,
            ptr: NonNull<u8>,
            old_layout: Layout,
            new_layout: Layout,
        ) -> Result<NonNull<[u8]>, AllocError> {
            debug_assert!(new_layout.size() <= old_layout.size());
            match new_layout.size() {
                0 => {
                    unsafe { self.deallocate(ptr, old_layout) };
                    Ok(NonNull::slice_from_raw_parts(new_layout.dangling_ptr(), 0))
                }
                new_size if old_layout.align() == new_layout.align() => unsafe {
                    let raw = GlobalAlloc::realloc(self, ptr.as_ptr(), old_layout, new_size);
                    let new_ptr = NonNull::new(raw).ok_or(AllocError)?;
                    Ok(NonNull::slice_from_raw_parts(new_ptr, new_size))
                },
                new_size => unsafe {
                    let new_ptr = self.allocate(new_layout)?;
                    core_crate::ptr::copy_nonoverlapping(
                        ptr.as_ptr(),
                        new_ptr.as_ptr() as *mut u8,
                        new_size,
                    );
                    self.deallocate(ptr, old_layout);
                    Ok(new_ptr)
                },
            }
        }
    }
}

/// Constants and math methods for `f32`.
pub mod f32 {
    pub use core_crate::f32::*;
}

/// Constants and math methods for `f64`.
pub mod f64 {
    pub use core_crate::f64::*;
}

/// Hashing traits plus the default `HashMap` / `HashSet` hasher.
pub mod hash {
    pub use crate::collections::hash_map::{DefaultHasher, RandomState};
    pub use core_crate::hash::*;
}

/// Types and traits for working with asynchronous tasks.
pub mod task {
    pub use alloc_crate::task::*;
    pub use core_crate::task::*;
}

// Re-export standard macros at the crate root.
pub use core_crate::{
    assert, assert_eq, assert_matches, assert_ne, cfg, cfg_select, column, compile_error, concat,
    debug_assert, debug_assert_eq, debug_assert_matches, debug_assert_ne, env, file, format_args,
    include, include_bytes, include_str, line, matches, module_path, option_env, stringify, todo,
    unimplemented, unreachable, write, writeln,
};

/// Default panic handler for `std` crates compiled by `mires`.
///
/// Uses the static-string fast path when available. Under
/// `cfg(mires_panic_fmt_minimal)` (default in release profiles), dynamic panic
/// messages fall back to `"panicked"` so `core::fmt::Formatter` is never
/// pulled into programs that do not otherwise format. Otherwise, dynamic panic
/// messages (such as `assert_eq!` or `panic!("{x}")`) are formatted so
/// `catch_unwind` and `#[should_panic(expected = "...")]` observe the exact
/// message.
#[panic_handler]
fn panic_handler(info: &core_crate::panic::PanicInfo<'_>) -> ! {
    if panicking::has_custom_hook() {
        panicking::panic_handler_with_hook(info)
    } else {
        let can_unwind = info.can_unwind();
        if let Some(msg) = info.message().as_str() {
            panicking::panic_with_static_str_no_hook(msg, can_unwind)
        } else {
            #[cfg(mires_panic_fmt_minimal)]
            {
                panicking::panic_with_static_str_no_hook("panicked", can_unwind)
            }
            #[cfg(not(mires_panic_fmt_minimal))]
            {
                panicking::panic_with_fmt_no_hook(format_args!("{}", info.message()), can_unwind)
            }
        }
    }
}

/// Direct static-string panic hook called by `core::panicking::panic` under
/// `cfg(all(mires_panic_fmt_minimal, panic = "unwind"))` to avoid packing and
/// unpacking `&'static str` through `fmt::Arguments::from_str`.
#[cfg(all(mires_panic_fmt_minimal, panic = "unwind"))]
#[unsafe(no_mangle)]
fn __mires_panic_str(msg: &'static str) -> ! {
    panicking::panic_with_static_str(msg)
}
