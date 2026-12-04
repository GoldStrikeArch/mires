//! Ergonomic user-facing facade crate for `mires` Rust-to-JavaScript programs.
//!
//! `mires` re-exports the export/binding macros, inline `js!{}` macro, host value handles,
//! host-backed collections, web APIs, and [`JsError`] from a single dependency that works in both
//! `#![no_std]` + `alloc` crates and `std` crates (via `mires-std`), as well as native host
//! `cargo test` runs.
//!
//! # Example
//!
//! ```
//! use mires::prelude::*;
//!
//! #[js_export(name = "greetUser")]
//! pub fn greet_user(name: &str) -> Result<String, JsError> {
//!     if name.is_empty() {
//!         return Err(JsError::new("name must not be empty"));
//!     }
//!     Ok(format!("hello, {name}!"))
//! }
//!
//! assert_eq!(greet_user("mires").unwrap(), "hello, mires!");
//! assert_eq!(greet_user("").unwrap_err().message(), "name must not be empty");
//! ```

#![no_std]

extern crate alloc;

mod error;
pub mod prelude;
#[forbid(unsafe_code)]
pub mod random;

pub use error::JsError;
#[doc(hidden)]
pub use js_macro::__js_checked;
/// Raw, unchecked inline JavaScript macro escape hatch.
///
/// Prefer [`js!`] for safe application code: [`js!`] enforces `Into<JsValue>` on every `#{expr}`
/// hole and infers a [`JsValue`] return type.
pub use js_macro::js as js_raw;

/// Embeds a JavaScript expression with explicit `#{expr}` Rust interpolation holes.
///
/// Identifiers outside `#{...}` stay verbatim JavaScript (`document`, `console`, `Math`, `class`,
/// `default`, `obj.#priv`, etc.). Every `#{expr}` hole must implement
/// [`core::convert::Into`]`<`[`JsValue`]`>` (primitives, `&str`, and host handles such as
/// [`JsString`], [`JsFn`], [`JsObject`], [`HostBox`], [`Promise`], `#[js_opaque]`, and
/// `#[js_interface]`), and the macro evaluates to [`JsValue`].
///
/// ```no_run
/// use mires::prelude::*;
///
/// fn demo(cb: JsFn<(), ()>, cls: &str, n: i32) -> JsValue {
///     js!(console.log(#{"ready"}));
///     js!({ onClick: #{cb}, class: #{cls}, count: #{n + 1} })
/// }
/// ```
///
/// Owning Rust types such as `String` or `Vec<T>` do not implement `Into<JsValue>` and are
/// rejected at compile time:
///
/// ```compile_fail
/// use mires::prelude::*;
///
/// let owned = String::from("nope");
/// let _ = js!(console.log(#{owned}));
/// ```
#[macro_export]
macro_rules! js {
    ($($tt:tt)*) => {
        $crate::__js_checked!($crate::__export; $($tt)*)
    };
}
pub use mires_js::{
    abort, await_promise, callback, callback0, callback1, callback2, callback3, callback4,
    callback_mut, callback_once, collections, construct, from_json_js, from_json_str,
    future_to_promise, import_chunk, import_chunk_typed, invoke, js_bindings, js_exception_message,
    js_export, js_extern, js_init, js_interface, js_once, js_opaque, json_parse, json_parse_js,
    json_stringify, marshal_from_js, marshal_from_js_unchecked, marshal_from_json,
    marshal_from_json_js, marshal_to_js, marshal_to_json, marshal_to_json_js, spawn_local,
    spawn_local_catch, spawn_local_scoped, spawn_local_scoped_catch, throw_value, to_json_js,
    to_json_string, try_host, web, with_scoped_fn, with_scoped_fn_mut, with_scoped_fn_once,
    yield_task, DisposableCallback, FromJs, HostBox, HostCallReturn, HostHandle, HostReturn,
    HostValue, IntoJsCallback, IntoJsMutCallback, IntoJsOnceCallback, IntoScopedJsCallback,
    IntoScopedJsMutCallback, IntoScopedJsOnceCallback, JsArray, JsBTreeMapEntries,
    JsBTreeSetEntries, JsDecodeError, JsFn, JsFnArgs, JsMapEntries, JsObject, JsSetEntries,
    JsString, JsUint8Array, JsValue, Promise, PromiseFuture, SpawnScope, ToJs, TypedPromise,
    YieldTask,
};

/// Fast pure-AST JS object/array/slot/property and zero-box props primitives lowered directly by
/// `jsc-link` without `Expr::Raw`.
#[doc(hidden)]
pub use mires_js::{
    js_arr0, js_arr1, js_arr10, js_arr11, js_arr12, js_arr13, js_arr14, js_arr15, js_arr16,
    js_arr2, js_arr3, js_arr4, js_arr5, js_arr6, js_arr7, js_arr8, js_arr9, js_obj0, js_obj1,
    js_obj10, js_obj11, js_obj12, js_obj2, js_obj3, js_obj4, js_obj5, js_obj6, js_obj7, js_obj8,
    js_obj9, js_prop_get, js_prop_set, js_slot_get, js_slot_set, raw_pack_props, raw_unpack_props,
    ssr_escape_html, ssr_join_vec, vec_into_js_array,
};

/// Internal handle slab backing `#[js_export] impl` JavaScript classes.
#[doc(hidden)]
pub use mires_js::class_handle;

/// Internal runtime support items referenced by `#[js_export]` and `#[js_opaque]` macro expansions.
#[doc(hidden)]
pub use mires_js::__export;

#[cfg(test)]
extern crate self as mires;

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::format;
    use alloc::string::String;
    use core::fmt::Write as _;
    use core::future::Future;
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    use crate::prelude::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[js_export]
    fn add_points(a: Point, b: Point) -> Point {
        Point {
            x: a.x + b.x,
            y: a.y + b.y,
        }
    }

    #[js_export(name = "parseMarkdown")]
    fn parse_markdown(input: &str) -> Option<String> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(format!("<p>{trimmed}</p>"))
        }
    }

    #[js_export(raw)]
    fn raw_double(x: u32) -> u32 {
        x * 2
    }

    #[js_export(name = "rawSum", raw)]
    fn raw_sum(a: i32, b: i32) -> i32 {
        a + b
    }

    #[js_export(raw, name = "rawDiff")]
    fn raw_diff(a: i32, b: i32) -> i32 {
        a - b
    }

    #[js_export(name = "divideChecked")]
    fn divide_checked(a: i32, b: i32) -> Result<i32, JsError> {
        if b == 0 {
            return Err("division by zero".into());
        }
        Ok(a / b)
    }

    #[js_export(name = "asyncGreet")]
    async fn async_greet(name: &str) -> Result<String, JsError> {
        if name.is_empty() {
            return Err(JsError::new("empty name"));
        }
        Ok(format!("hello async, {name}!"))
    }

    #[js_export]
    async fn async_unit_ping() {}

    #[js_export(name = "sumBTreeScores")]
    fn sum_btree_scores(scores: BTreeMap<String, i32>, bonus: i32) -> i32 {
        scores.values().copied().sum::<i32>() + bonus
    }

    #[js_export(name = "sumHostMap")]
    fn sum_host_map(scores: crate::collections::HashMap<String, i32>) -> i32 {
        scores.iter().map(|(_, v)| *v).sum()
    }

    #[js_export]
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Counter {
        value: i32,
        label: String,
    }

    #[js_export]
    impl Counter {
        pub fn new(start: i32, label: &str) -> Self {
            Self {
                value: start,
                label: String::from(label),
            }
        }

        pub fn try_positive(start: i32) -> Result<Self, JsError> {
            if start < 0 {
                return Err(JsError::new("negative start"));
            }
            Ok(Self::new(start, "positive"))
        }

        #[js_export(name = "getValue")]
        pub fn value(&self) -> i32 {
            self.value
        }

        pub fn add(&mut self, delta: i32) -> i32 {
            self.value += delta;
            self.value
        }

        pub fn add_all(&mut self, deltas: BTreeMap<String, i32>) -> i32 {
            for delta in deltas.values() {
                self.value += *delta;
            }
            self.value
        }

        pub fn into_summary(self) -> String {
            format!("{}: {}", self.label, self.value)
        }

        pub fn default_step() -> i32 {
            1
        }

        fn helper_double(&self) -> i32 {
            self.value * 2
        }
    }

    // Two separate modules exporting identical symbol names verify that native host `cargo test`
    // builds emit no `no_mangle` / `export_name` attributes and therefore never collide.
    #[cfg(not(mires))]
    mod first_module {
        use crate::js_export;

        #[js_export]
        pub fn collide() -> u32 {
            1
        }

        #[js_export(name = "sharedExportName")]
        pub fn named_collide() -> u32 {
            10
        }
    }

    #[cfg(not(mires))]
    mod second_module {
        use crate::js_export;

        #[js_export]
        pub fn collide() -> u32 {
            2
        }

        #[js_export(name = "sharedExportName")]
        pub fn named_collide() -> u32 {
            20
        }
    }

    js_bindings! {
        #[js(call = "Math.max")]
        fn host_only_max(a: f64, b: f64) -> f64;
    }

    #[js_extern]
    unsafe extern "C" {
        #[js(call = "Math.min")]
        fn host_only_min(a: f64, b: f64) -> f64;
    }

    #[test]
    fn js_error_construction_display_and_conversions() {
        let from_new = JsError::new("something went wrong");
        assert_eq!(from_new.message(), "something went wrong");
        assert_eq!(format!("{from_new}"), "something went wrong");

        let from_str: JsError = "bad input".into();
        assert_eq!(from_str.message(), "bad input");

        let owned = String::from("owned error");
        let from_string: JsError = owned.into();
        assert_eq!(from_string.message(), "owned error");

        let as_dyn_error: &dyn core::error::Error = &from_string;
        assert_eq!(format!("{as_dyn_error}"), "owned error");

        let cloned = from_string.clone();
        assert_eq!(cloned, from_string);
        assert_eq!(String::from(cloned), "owned error");

        struct FailWriter;
        impl core::fmt::Write for FailWriter {
            fn write_str(&mut self, _: &str) -> core::fmt::Result {
                Err(core::fmt::Error)
            }
        }
        let fmt_err: Result<(), JsError> = write!(FailWriter, "x").map_err(JsError::from);
        let err = fmt_err.unwrap_err();
        assert!(!err.message().is_empty());
    }

    #[test]
    #[should_panic(expected = "thrown from host test")]
    fn js_error_throw_panics_with_message_on_host() {
        JsError::new("thrown from host test").throw();
    }

    #[test]
    fn js_export_functions_run_natively_in_cargo_test() {
        assert_eq!(
            add_points(Point { x: 1, y: 2 }, Point { x: 3, y: 4 }),
            Point { x: 4, y: 6 }
        );
        assert_eq!(parse_markdown("  hi  "), Some(String::from("<p>hi</p>")));
        assert_eq!(parse_markdown("   "), None);
        assert_eq!(raw_double(21), 42);
        assert_eq!(raw_sum(10, 5), 15);
        assert_eq!(raw_diff(10, 5), 5);
        assert_eq!(divide_checked(10, 2), Ok(5));
        assert_eq!(divide_checked(10, 0), Err(JsError::new("division by zero")));
        #[cfg(not(mires))]
        {
            assert_eq!(first_module::collide(), 1);
            assert_eq!(second_module::collide(), 2);
            assert_eq!(first_module::named_collide(), 10);
            assert_eq!(second_module::named_collide(), 20);
        }
    }

    #[test]
    #[should_panic(
        expected = "mires JS binding 'host_only_max' is only available on the mires JS target"
    )]
    fn js_bindings_panic_cleanly_when_called_on_host() {
        let _ = host_only_max(1.0, 2.0);
    }

    #[test]
    #[should_panic(
        expected = "mires JS binding 'host_only_min' is only available on the mires JS target"
    )]
    fn js_extern_panics_cleanly_when_called_on_host() {
        let _ = host_only_min(1.0, 2.0);
    }

    fn poll_ready<F: Future>(future: F) -> F::Output {
        let mut future = pin!(future);
        let mut cx = Context::from_waker(Waker::noop());
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("expected test future to resolve immediately"),
        }
    }

    #[test]
    fn js_export_v3_async_map_and_class_run_natively_on_host() {
        assert_eq!(
            poll_ready(async_greet("mires")),
            Ok(String::from("hello async, mires!"))
        );
        assert_eq!(poll_ready(async_greet("")), Err(JsError::new("empty name")));
        poll_ready(async_unit_ping());

        let mut scores = BTreeMap::new();
        scores.insert(String::from("alice"), 10);
        scores.insert(String::from("bob"), 25);
        assert_eq!(sum_btree_scores(scores, 5), 40);

        let mut counter = Counter::new(10, "hits");
        assert_eq!(counter.value(), 10);
        assert_eq!(counter.helper_double(), 20);
        assert_eq!(counter.add(5), 15);
        let mut deltas = BTreeMap::new();
        deltas.insert(String::from("bonus"), 7);
        assert_eq!(counter.add_all(deltas), 22);
        assert_eq!(Counter::default_step(), 1);
        assert_eq!(counter.into_summary(), "hits: 22");

        assert!(Counter::try_positive(-1).is_err());
        assert_eq!(Counter::try_positive(3).unwrap().value(), 3);

        // Keep `sum_host_map` referenced as a type-checked function item on host.
        let _check_fn: fn(crate::collections::HashMap<String, i32>) -> i32 = sum_host_map;

        let mut safe_box = forbid_unsafe_v3::SafeBox::new(42);
        assert_eq!(safe_box.get(), 42);
        safe_box.set(99);
        assert_eq!(safe_box.take(), 99);
        assert_eq!(
            poll_ready(forbid_unsafe_v3::forbid_unsafe_async("hi", BTreeMap::new())),
            2
        );
    }

    #[forbid(unsafe_code)]
    mod forbid_unsafe_v3 {
        use alloc::collections::BTreeMap;
        use alloc::string::String;

        use crate::js_export;

        #[js_export]
        pub struct SafeBox {
            inner: i32,
        }

        #[js_export]
        impl SafeBox {
            pub fn new(inner: i32) -> Self {
                Self { inner }
            }

            pub fn get(&self) -> i32 {
                self.inner
            }

            pub fn set(&mut self, next: i32) {
                self.inner = next;
            }

            pub fn take(self) -> i32 {
                self.inner
            }
        }

        #[js_export(name = "forbidUnsafeAsync")]
        pub async fn forbid_unsafe_async(msg: &str, tags: BTreeMap<String, u32>) -> usize {
            msg.len() + tags.len()
        }

        #[js_export(chunk = "counter", role = "island", rename_all = "camelCase")]
        pub fn render_island(count: i32) -> i32 {
            count + 1
        }

        #[js_export(raw, chunk = "worker-a", role = "worker")]
        pub fn worker_tick(n: u32) -> u32 {
            n * 3
        }

        #[js_export(chunk = "rpc", role = "procedure", rename_all = "camelCase")]
        pub async fn fetch_score(name: &str) -> usize {
            name.len()
        }

        #[js_export]
        pub struct AsyncSession {
            seed: u32,
        }

        #[js_export(rename_all = "camelCase")]
        impl AsyncSession {
            pub fn new(seed: u32) -> Self {
                Self { seed }
            }

            #[js_export(skip)]
            pub fn generic_helper<T>(&self, value: T) -> T {
                value
            }

            pub async fn static_fetch(tag: &str) -> usize {
                tag.len()
            }

            pub async fn consume_into(self, bonus: u32) -> u32 {
                self.seed + bonus
            }
        }

        #[crate::js_opaque]
        #[derive(Clone, Copy)]
        pub struct BrandedHandle(crate::HostHandle);

        #[crate::js_opaque(ts = "JSX.Element")]
        #[derive(Clone, Copy)]
        pub struct Node(crate::HostHandle);

        #[crate::js_opaque(ts = "Signal<T>")]
        pub struct Signal<T>(crate::HostHandle, core::marker::PhantomData<T>);

        #[crate::js_opaque(ts = "Element", extends = Node)]
        #[derive(Clone, Copy)]
        pub struct Element(crate::HostHandle);

        #[js_export(tag = "kind", rename_all = "camelCase")]
        #[derive(Debug, PartialEq, Eq)]
        pub enum TaggedAction {
            Reset,
            UpdateValue { next_value: i32 },
        }

        #[js_export]
        pub struct Wave2Store {
            count: i32,
        }

        #[js_export(rename_all = "camelCase")]
        impl Wave2Store {
            pub fn new(count: i32) -> Self {
                Self { count }
            }

            #[js_export(getter)]
            pub fn count(&self) -> i32 {
                self.count
            }

            #[js_export(setter)]
            pub fn set_count(&mut self, next: i32) {
                self.count = next;
            }
        }

        #[test]
        fn wave2_apis_compile_and_run_under_forbid_unsafe() {
            use crate::prelude::*;

            // `HostBox<T>` native host behavior
            let boxed = HostBox::new(String::from("mires"));
            assert!(boxed.is_alive());
            assert_eq!(boxed.with_ref(String::len), 5);
            boxed.with_mut(|s| s.push('!'));
            assert_eq!(boxed.get_cloned(), "mires!");
            assert_eq!(boxed.take(), Some(String::from("mires!")));
            assert!(!boxed.is_alive());

            // `#[js_export(getter)]` / `#[js_export(setter)]` and `#[js_export(tag = "kind")]`
            let mut store = Wave2Store::new(10);
            assert_eq!(store.count(), 10);
            store.set_count(42);
            assert_eq!(store.count(), 42);
            assert_eq!(TaggedAction::__MIRES_EXPORT_TAG, "kind");

            // `#[js_opaque(extends = Node)]` safe conversion
            fn upcast(el: Element) -> Node {
                el.into()
            }
            let _keep_upcast: fn(Element) -> Node = upcast;

            // Closure bridge + MarshalPool intrinsics type-check cleanly under `forbid(unsafe_code)`
            fn check_wave2_surfaces(raw: JsValue) {
                let _once_val: JsValue = callback_once(|x: i32| x + 1);
                let _once_fn: JsFn<(i32,), i32> = JsFn::new_once(|x: i32| x + 1);
                let _disp: DisposableCallback<(i32,), ()> = DisposableCallback::new(|_x: i32| {});
                let mut local = 0i32;
                with_scoped_fn_mut(
                    |delta: i32| {
                        local += delta;
                    },
                    |_f: JsFn<(i32,), ()>| {},
                );
                let _ = local;
                let _ = marshal_to_js(&TaggedAction::UpdateValue { next_value: 7 });
                let _ = marshal_from_js::<TaggedAction>(raw);
                let _ = marshal_to_json(&TaggedAction::Reset);
                let _ = marshal_from_json::<TaggedAction>("{\"kind\":\"Reset\"}");
            }
            let _keep_surfaces: fn(JsValue) = check_wave2_surfaces;
        }

        #[crate::js_interface(rename_all = "camelCase")]
        pub struct Wave3Props {
            pub count: i32,
            pub label: Option<crate::JsString>,
            #[js(rename = "data-id")]
            pub data_id: crate::JsString,
            #[js(mutable)]
            pub step: i32,
        }

        #[test]
        fn wave3_apis_compile_and_run_under_forbid_unsafe() {
            use crate::prelude::*;

            // `js_init` and `js_once` run directly on native host
            assert_eq!(js_init(|| 123_i32), 123);
            assert_eq!(js_once(|| 456_u64), 456);

            // `#[js_interface]` emits TypeScript interface shape automatically
            assert!(Wave3Props::__MIRES_TS_TYPE.contains("readonly count: number"));
            assert!(Wave3Props::__MIRES_TS_TYPE.contains("readonly label?: string"));
            assert!(Wave3Props::__MIRES_TS_TYPE.contains("readonly \"data-id\": string"));
            assert!(Wave3Props::__MIRES_TS_TYPE.contains("step: number"));

            js_bindings! {
                #[js(call = "Math.max", variadic)]
                fn variadic_max(nums: &[f64]) -> f64;
            }

            // Type-check `Wave3Props`, builder + getters, variadic binding, and `import_chunk*`
            fn check_wave3_surfaces(props: Wave3Props) {
                let _c: i32 = props.count();
                let _l: Option<JsString> = props.label();
                let _id: JsString = props.data_id();
                props.set_step(2);
                let _built: Wave3Props = Wave3Props::builder()
                    .count_getter(|| 1)
                    .label_getter(|| None)
                    .data_id(JsString::new("a"))
                    .step(3)
                    .build();
                let _obj = JsObject::new()
                    .with_prop("a", JsValue::erase(1_i32))
                    .with_getter("b", || 2_i32);
                let _m: f64 = variadic_max(&[1.0, 2.0, 3.0]);
                let _p: Promise = import_chunk("counter");
                let _tp: TypedPromise<JsValue> = import_chunk_typed("counter");
            }
            let _keep_wave3: fn(Wave3Props) = check_wave3_surfaces;
        }

        #[derive(crate::ToJs, crate::FromJs, Debug, PartialEq, Eq)]
        #[js(rename_all = "camelCase")]
        pub struct RpcOrder<T> {
            pub item_name: String,
            #[js(rename = "qty")]
            pub quantity: u32,
            #[js(default, skip_serializing_if_none)]
            pub coupon_code: Option<String>,
            #[js(skip)]
            pub local_tag: usize,
            pub payload: T,
        }

        #[derive(crate::ToJs, crate::FromJs, Debug, PartialEq, Eq)]
        #[js(tag = "kind", rename_all = "kebab-case")]
        pub enum RpcEvent {
            PingPong,
            #[js(rename_all = "camelCase")]
            Submitted {
                order_id: u64,
            },
        }

        #[derive(crate::ToJs, crate::FromJs, Debug, PartialEq, Eq)]
        pub struct UserId(pub u64);

        #[derive(crate::ToJs, crate::FromJs, Debug, PartialEq, Eq)]
        pub struct Pair(pub i32, pub String);

        #[derive(crate::ToJs, crate::FromJs, Debug, PartialEq, Eq)]
        pub struct EmptyMarker;

        #[test]
        fn spawn_scope_and_spawn_local_scoped_compile_and_run_under_forbid_unsafe() {
            use alloc::rc::Rc;
            use core::cell::Cell;

            use crate::prelude::*;

            fn assert_copy<T: Copy>() {}
            assert_copy::<SpawnScope>();
            assert!(core::mem::size_of::<SpawnScope>() > 0);

            type RunWithOwnerFn = JsFn<(JsValue, JsFn<(), ()>), ()>;
            type OnCleanupFn = JsFn<(JsFn<(), ()>,), ()>;

            // Type-check `SpawnScope`, `spawn_local_scoped`, and `spawn_local_scoped_catch`
            // (both via `crate::prelude::*` and crate root) under `#[forbid(unsafe_code)]`.
            fn check_scoped(
                owner: JsValue,
                run_with_owner: RunWithOwnerFn,
                on_cleanup: Option<OnCleanupFn>,
            ) {
                let scope = SpawnScope {
                    owner,
                    run_with_owner,
                    on_cleanup,
                    defer: false,
                };
                let deferred = crate::SpawnScope {
                    on_cleanup: None,
                    defer: true,
                    ..scope
                };
                spawn_local_scoped(async {}, scope);
                crate::spawn_local_scoped(async {}, deferred);
                spawn_local_scoped_catch(
                    async { Err::<(), JsError>(JsError::new("scoped failure")) },
                    scope,
                    |_err| {},
                );
                crate::spawn_local_scoped_catch(
                    async { Ok::<(), JsError>(()) },
                    deferred,
                    |_err| {},
                );
            }
            let _keep: fn(JsValue, RunWithOwnerFn, Option<OnCleanupFn>) = check_scoped;

            // Exercise the native host synchronous fallback that `spawn_local_scoped` delegates to.
            let polled = Rc::new(Cell::new(false));
            let polled_clone = Rc::clone(&polled);
            spawn_local(async move {
                polled_clone.set(true);
            });
            assert!(polled.get());
        }

        #[test]
        fn js_explicit_holes_compile_and_infer_js_value_under_forbid_unsafe() {
            use crate::prelude::*;

            fn expect_js_value(_: JsValue) {}

            fn check_js_blocks(
                cb: JsFn<(), ()>,
                cls: &str,
                a: i32,
                b: i32,
                node: Node,
                raw: JsValue,
            ) {
                let x = js!({ class: #{cls}, count: #{a + b}, ok: #{true} });
                expect_js_value(x);

                let obj = js!({ onClick: #{cb}, node: #{node}, raw: #{raw}, priv_val: x.#priv });
                expect_js_value(obj);

                // Statement position needs no `let _: () =`.
                js!(console.log(#{"hello"}));

                // Raw-string template literal with explicit `#{...}` holes inside `${...}`.
                let templ = js!(r#"`${#{a}} + ${#{b}}`"#);
                expect_js_value(templ);

                // Nested `js!` expression inside a `#{...}` hole.
                let nested = js!({ inner: #{js!({ val: #{a} })} });
                expect_js_value(nested);

                // Escape hatch raw macro remains available.
                let _: i32 = crate::js_raw!(1 + 1);
            }
            let _keep: fn(JsFn<(), ()>, &str, i32, i32, Node, JsValue) = check_js_blocks;
        }

        #[test]
        #[should_panic(expected = "a `js!` block is only available on the mires JS target")]
        fn js_block_panics_cleanly_on_host() {
            let _ = crate::prelude::js!(1 + 1);
        }
    }

    #[test]
    fn spawn_local_catch_and_derived_codec_compile_under_forbid_unsafe() {
        use alloc::rc::Rc;
        use core::cell::RefCell;

        let caught: Rc<RefCell<Option<JsError>>> = Rc::new(RefCell::new(None));
        let caught_clone = Rc::clone(&caught);
        crate::spawn_local_catch(
            async { Err(JsError::from(crate::JsDecodeError::new("bad payload"))) },
            move |err| {
                *caught_clone.borrow_mut() = Some(err);
            },
        );
        assert_eq!(
            caught.borrow().as_ref().map(JsError::message),
            Some("bad payload")
        );

        fn assert_codec<T: crate::ToJs + crate::FromJs>() {}
        assert_codec::<forbid_unsafe_v3::RpcOrder<u32>>();
        assert_codec::<forbid_unsafe_v3::RpcEvent>();
        assert_codec::<forbid_unsafe_v3::UserId>();
        assert_codec::<forbid_unsafe_v3::Pair>();
        assert_codec::<forbid_unsafe_v3::EmptyMarker>();
    }

    #[test]
    fn framework_sdk_features_work_natively_under_forbid_unsafe() {
        assert_eq!(forbid_unsafe_v3::render_island(41), 42);
        assert_eq!(forbid_unsafe_v3::worker_tick(7), 21);
        assert_eq!(poll_ready(forbid_unsafe_v3::fetch_score("mires")), 5);

        let session = forbid_unsafe_v3::AsyncSession::new(10);
        assert_eq!(session.generic_helper("kept"), "kept");
        assert_eq!(
            poll_ready(forbid_unsafe_v3::AsyncSession::static_fetch("ping")),
            4
        );
        assert_eq!(poll_ready(session.consume_into(5)), 15);

        assert_eq!(forbid_unsafe_v3::BrandedHandle::__MIRES_TS_TYPE, "");
        assert_eq!(forbid_unsafe_v3::Node::__MIRES_TS_TYPE, "JSX.Element");
        assert_eq!(
            forbid_unsafe_v3::Signal::<i32>::__MIRES_TS_TYPE,
            "Signal<T>"
        );
        assert_eq!(
            core::mem::size_of::<forbid_unsafe_v3::Node>(),
            core::mem::size_of::<crate::HostHandle>()
        );
        assert_eq!(
            core::mem::size_of::<forbid_unsafe_v3::Signal<i32>>(),
            core::mem::size_of::<crate::HostHandle>()
        );

        // Compile-time type inference check for ergonomic `callback` helper across 0..=4 args.
        fn check_callbacks() {
            let _ = crate::callback(|| {});
            let _ = crate::callback(|x: i32| x + 1);
            let _ = crate::callback(|ev: JsValue| {
                let _ = ev;
            });
            let _ = crate::callback(|a: f64, b: f64| a + b);
            let _ =
                crate::callback(|a: i32, b: bool, c: &str| if b { a + c.len() as i32 } else { 0 });
            let _ = crate::callback(|a: i32, b: i32, c: i32, d: i32| a + b + c + d);
            let _ = crate::callback(|h: crate::HostHandle| h);
            let _ = crate::callback(|v: JsValue| {
                let node = forbid_unsafe_v3::Node::from_value_unchecked(v);
                JsValue::from(node)
            });
        }
        let _keep: fn() = check_callbacks;
    }
}
