//! Module-level JS constant hoisting (`js_init` / `js_once`) and dynamic chunk loading
//! (`import_chunk` / `import_chunk_typed`).
//!
//! # Module Constants
//!
//! - [`js_init`] evaluates a capture-free initializer once at JavaScript module load time and
//!   returns the hoisted `const` binding on every call with zero runtime branch.
//! - [`js_once`] lazily evaluates a capture-free initializer at most once on first call, caches
//!   any value (including `undefined` or falsy values), and leaves the cell uninitialized if the
//!   first call throws.
//!
//! # Dynamic Chunk Loading
//!
//! - [`import_chunk`] and [`import_chunk_typed`] lower to native ES dynamic `import(...)`
//!   expressions targeting code-split chunks (respecting `js-chunk-ext`).

/// Evaluates `init` once at JavaScript module load time and returns the hoisted constant value
/// on every call with zero runtime initialization branch.
///
/// On the `mires` JavaScript target (`cfg(mires)`), the linker hoists the initializer call to a
/// module-level `const` binding (`const $mires_init_<hash> = init_fn(undefined);`) and lowers
/// every call site directly to that binding.
///
/// On native targets (`cfg(not(mires))`), `init()` is invoked directly.
///
/// # Compile-time requirements
///
/// `init` must not capture local variables (`core::mem::size_of::<F>() == 0`). Capturing locals
/// fails at compile time via a `const` assertion.
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "module_ops marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.init"))]
#[cfg_attr(mires, inline(never))]
pub fn js_init<T: Copy, F: Fn() -> T + 'static>(init: F) -> T {
    const {
        assert!(
            core::mem::size_of::<F>() == 0,
            "mires::js_init initializer must not capture local variables"
        );
    }
    #[cfg(mires)]
    {
        host_init(init)
    }
    #[cfg(not(mires))]
    {
        init()
    }
}

/// Lazily evaluates `init` at most once per JavaScript module and caches its result for all
/// subsequent calls.
///
/// On the `mires` JavaScript target (`cfg(mires)`), the linker hoists a lightweight module-level
/// cell (`const $mires_once_<hash> = { i: 0, v: undefined };`) and lowers each call site to check
/// `cell.i` before calling `init`. Initialization state is tracked separately from the cached
/// value so `undefined`, `null`, `false`, `0`, and `""` are cached without re-invoking `init`,
/// and an exception thrown during initialization does not poison the cache.
///
/// On native targets (`cfg(not(mires))`), `init()` is invoked directly.
///
/// # Compile-time requirements
///
/// `init` must not capture local variables (`core::mem::size_of::<F>() == 0`). Capturing locals
/// fails at compile time via a `const` assertion.
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "module_ops marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.once"))]
#[cfg_attr(mires, inline(never))]
pub fn js_once<T: Copy, F: Fn() -> T + 'static>(init: F) -> T {
    const {
        assert!(
            core::mem::size_of::<F>() == 0,
            "mires::js_once initializer must not capture local variables"
        );
    }
    #[cfg(mires)]
    {
        host_once(init)
    }
    #[cfg(not(mires))]
    {
        init()
    }
}

/// Dynamically loads a code-split chunk by name via JavaScript `import("./<chunk>.<ext>")`.
///
/// On the `mires` JavaScript target (`cfg(mires)`), a string literal chunk name lowers to a
/// static dynamic `import("./<chunk_name>.<ext>")` expression (using the configured
/// `js-chunk-ext`, `.mjs` or `.js`) so bundlers and `ArtifactManifest` bind the chunk statically.
///
/// # Panics
///
/// Always panics on native (`cfg(not(mires))`) targets.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "module_ops marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.importchunk"))]
#[cfg_attr(mires, inline(never))]
pub fn import_chunk(chunk_name: &'static str) -> crate::Promise {
    #[cfg(mires)]
    {
        host_import_chunk(chunk_name)
    }
    #[cfg(not(mires))]
    {
        let _ = chunk_name;
        panic!("mires::import_chunk is only available on the mires JS target")
    }
}

/// Dynamically loads a code-split chunk by name and wraps the returned [`Promise`](crate::Promise)
/// as a [`TypedPromise<T>`](crate::TypedPromise).
///
/// # Panics
///
/// Always panics on native (`cfg(not(mires))`) targets.
#[must_use]
#[cfg_attr(
    mires,
    allow(
        unsafe_code,
        reason = "module_ops marker link_section lowered by rustc_codegen_js"
    )
)]
#[cfg_attr(mires, unsafe(link_section = "rcgjs.host.importchunk"))]
#[cfg_attr(mires, inline(never))]
pub fn import_chunk_typed<T: crate::HostValue>(chunk_name: &'static str) -> crate::TypedPromise<T> {
    crate::TypedPromise::from_promise(import_chunk(chunk_name))
}

// ---------------------------------------------------------------------------------------------
// `mires` target markers lowered by `jsc-link/src/lower/js/module_ops.rs`
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "module_ops marker link_section lowered by rustc_codegen_js"
)]
#[unsafe(link_section = "rcgjs.host.init")]
#[inline(never)]
fn host_init<T, F: Fn() -> T>(init: F) -> T {
    init()
}

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "module_ops marker link_section lowered by rustc_codegen_js"
)]
#[unsafe(link_section = "rcgjs.host.once")]
#[inline(never)]
fn host_once<T, F: Fn() -> T>(init: F) -> T {
    init()
}

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "module_ops marker link_section lowered by rustc_codegen_js"
)]
#[unsafe(link_section = "rcgjs.host.importchunk")]
#[inline(never)]
fn host_import_chunk(chunk_name: &str) -> crate::Promise {
    let _ = chunk_name;
    unreachable!("mires-js module_ops markers are only meaningful to rustc_codegen_js")
}

#[cfg(all(not(mires), test))]
#[forbid(unsafe_code)]
mod tests {
    use core::marker::PhantomData;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use super::{import_chunk, import_chunk_typed, js_init, js_once};

    fn make_answer() -> u32 {
        42
    }

    #[test]
    fn js_init_and_js_once_work_with_closures_and_fn_items_on_host() {
        assert_eq!(js_init(|| 123_i32), 123);
        assert_eq!(js_init(make_answer), 42);
        assert!(js_once(|| true));
        assert_eq!(js_once(make_answer), 42);
        js_once(|| {});
    }

    #[test]
    fn js_init_and_js_once_accept_zst_captures_and_copy_types() {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        struct Pair(u32, bool);

        let tag: PhantomData<u64> = PhantomData;
        let pair = js_init(move || {
            let _ = tag;
            Pair(7, true)
        });
        assert_eq!(pair, Pair(7, true));

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let value = js_once(move || {
            let _ = tag;
            CALLS.fetch_add(1, Ordering::Relaxed) + 10
        });
        assert_eq!(value, 10);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[should_panic(expected = "mires::import_chunk is only available on the mires JS target")]
    fn import_chunk_panics_cleanly_on_native_host() {
        let _ = import_chunk("counter");
    }

    #[test]
    #[should_panic(expected = "mires::import_chunk is only available on the mires JS target")]
    fn import_chunk_typed_panics_cleanly_on_native_host() {
        let _ = import_chunk_typed::<crate::JsValue>("counter");
    }

    #[test]
    fn import_chunk_typed_signature_accepts_host_values() {
        fn check_types() {
            let _: crate::Promise = import_chunk("counter");
            let _: crate::TypedPromise<crate::JsValue> = import_chunk_typed("counter");
            let _: crate::TypedPromise<crate::HostHandle> = import_chunk_typed("widget");
        }
        let _keep: fn() = check_types;
    }
}
