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

pub use error::JsError;
pub use js_macro::js;
pub use mires_js::{
    abort, await_promise, callback, callback0, callback1, callback2, callback3, callback4,
    callback_mut, collections, construct, from_json_js, from_json_str, future_to_promise, invoke,
    js_bindings, js_exception_message, js_export, js_extern, js_opaque, json_parse, json_parse_js,
    json_stringify, spawn_local, spawn_local_catch, throw_value, to_json_js, to_json_string,
    try_host, web, yield_task, FromJs, HostCallReturn, HostHandle, HostReturn, HostValue,
    IntoJsCallback, IntoJsMutCallback, JsArray, JsBTreeMapEntries, JsBTreeSetEntries,
    JsDecodeError, JsFn, JsFnArgs, JsMapEntries, JsObject, JsSetEntries, JsString, JsUint8Array,
    JsValue, Promise, PromiseFuture, ToJs, TypedPromise, YieldTask,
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
