//! React 19 `react/compiler-runtime` (`c(N)` / `useMemoCache`) runtime anchor and sentinel helper
//! consumed by `mires-link`'s whole-program SSA React memoizer.

use mires::{js_bindings, JsValue};

use crate::__private::symbol_for;

js_bindings! {
    module = "react/compiler-runtime";

    #[js(call = "c")]
    fn raw_use_memo_cache(size: u32) -> JsValue;
}

/// Returns React 19's `Symbol.for("react.memo_cache_sentinel")`, hoisted once at module load via
/// `mires::js_init` without `Expr::Raw`.
#[inline(always)]
#[must_use]
pub fn memo_sentinel() -> JsValue {
    mires::js_init(|| symbol_for("react.memo_cache_sentinel"))
}

/// Wrapper around the slot array returned by `react/compiler-runtime`'s `c(size)` (`useMemoCache`).
#[derive(Clone, Copy)]
pub struct MemoCache(JsValue);

impl MemoCache {
    /// Allocates or retrieves the `size`-slot React memo cache array for the current component.
    #[inline(always)]
    #[must_use]
    pub fn new(size: u32) -> Self {
        Self(raw_use_memo_cache(size))
    }

    /// Returns the raw underlying JS slot array value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(&self) -> JsValue {
        self.0
    }
}

/// Compile-time opt-out marker emitted by `#[component(no_memo)]`,
/// `#[component(export, no_memo)]`, and compiled direct-to-HTML SSR paths.
///
/// Recognized and stripped to zero JS statements by `mires-link`'s `react_memo` pass so neither
/// explicit `c(0)` anchoring nor synthetic hook/hookless memoization injects a dispatcher-dependent
/// `useMemoCache` call into the marked function.
#[inline(always)]
pub fn mark_no_memo() {
    #[cfg(mires)]
    {
        let _ = mires::js!(r#"(void "__mires_react_no_memo_v1")"#);
    }
}
