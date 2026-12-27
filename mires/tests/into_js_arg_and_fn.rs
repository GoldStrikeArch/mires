//! Tests for `IntoJsArg`, `IntoOptionalJsArg`, `IntoJsFn`, `IntoOptionalJsFn`, and
//! `#[js_interface]` builder callback ergonomics.

#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_interface(rename_all = "camelCase")]
pub struct ToastOptions {
    pub duration: Option<f64>,
    pub on_done: Option<JsFn<(), ()>>,
    pub on_item: JsFn<(JsObject,), JsValue>,
    pub on_submit: Option<JsFn<(JsObject, JsValue), JsValue>>,
}

#[js_interface(rename_all = "camelCase")]
pub struct FormData {
    pub email: JsString,
}

#[js_interface(rename_all = "camelCase")]
pub struct QueryAndMutationOpts {
    pub query_key: JsArray<JsValue>,
    pub mutation_fn: Option<JsFn<(JsObject, JsValue), Promise>>,
    #[js(no_getter)]
    pub refetch: JsFn<(), Promise>,
}

mires::js_bindings! {
    impl QueryAndMutationOpts {
        #[js(method = "refetch")]
        pub fn refetch(&self) -> Promise;
    }
}

#[inline]
fn toast_success<M>(msg: impl IntoJsArg<M>) -> JsValue {
    msg.into_js_arg()
}

#[inline]
fn opt_arg<M>(val: impl IntoOptionalJsArg<M>) -> Option<JsValue> {
    val.into_optional_js_arg()
}

#[inline]
fn handle_submit_1<M>(cb: impl IntoJsFn<(JsObject,), JsValue, M>) -> JsFn<(JsObject,), JsValue> {
    cb.into_js_fn()
}

#[inline]
fn handle_submit_2<M>(
    cb: impl IntoJsFn<(JsObject, JsValue), JsValue, M>,
) -> JsFn<(JsObject, JsValue), JsValue> {
    cb.into_js_fn()
}

#[inline]
fn handle_submit_opt<M>(
    cb: impl IntoOptionalJsFn<(JsObject,), (), M>,
) -> Option<JsFn<(JsObject,), ()>> {
    cb.into_optional_js_fn()
}

#[test]
fn into_js_arg_and_optional_arg_compile_for_primitives_strings_and_handles() {
    fn check(
        js_val: JsValue,
        js_str: JsString,
        js_obj: JsObject,
        js_arr: JsArray<JsString>,
        js_fn: JsFn<(), ()>,
        form: FormData,
    ) {
        let _: JsValue = toast_success("Saved!");
        let _: JsValue = toast_success(String::from("Saved!"));
        let owned = String::from("Borrowed!");
        let _: JsValue = toast_success(&owned);
        let _: JsValue = toast_success(false);
        let _: JsValue = toast_success(42_i32);
        let _: JsValue = toast_success(1.5_f64);
        let _: JsValue = toast_success(js_val);
        let _: JsValue = toast_success(&js_val);
        let _: JsValue = toast_success(js_str);
        let _: JsValue = toast_success(&js_str);
        let _: JsValue = toast_success(js_obj);
        let _: JsValue = toast_success(&js_obj);
        let _: JsValue = toast_success(js_arr);
        let _: JsValue = toast_success(&js_arr);
        let _: JsValue = toast_success(js_fn);
        let _: JsValue = toast_success(form);

        let _: Option<JsValue> = opt_arg(None);
        let _: Option<JsValue> = opt_arg(Some(js_val));
        let _: Option<JsValue> = opt_arg(Some("hi".into()));
        let _: Option<JsValue> = opt_arg("hi");
        let _: Option<JsValue> = opt_arg(String::from("hi"));
        let _: Option<JsValue> = opt_arg(&owned);
        let _: Option<JsValue> = opt_arg(false);
        let _: Option<JsValue> = opt_arg(42_i32);
        let _: Option<JsValue> = opt_arg(js_obj);
        let _: Option<JsValue> = opt_arg(&js_obj);
        let _: Option<JsValue> = opt_arg(&js_arr);
    }

    let _keep = check;

    // Bare `None` executes cleanly on native host without touching host markers.
    assert!(opt_arg(None).is_none());
    let stub = mires::HostHandle::__host_stub(7).as_value();
    assert!(opt_arg(stub).is_some());
    assert!(opt_arg(&stub).is_some());
    assert!(opt_arg(Some(stub)).is_some());
}

fn consume_obj(_obj: JsObject) {}

#[test]
fn into_js_fn_and_builder_setters_accept_closures_and_handles() {
    fn check(
        fn1: JsFn<(JsObject,), JsValue>,
        fn2: JsFn<(JsObject, JsValue), JsValue>,
        fn_done: JsFn<(), ()>,
        fn_opt: JsFn<(JsObject,), ()>,
    ) {
        // Exact-arity handle (`JsFn::new(...)` and existing handle) and void/value closures.
        let _ = handle_submit_1(fn1);
        let _ = handle_submit_1(JsFn::new(|data: JsObject| data.as_value()));
        let _ = handle_submit_1(|data| {
            let _ = data;
        });
        let _ = handle_submit_1(|data| {
            consume_obj(data);
        });
        let _ = handle_submit_1(|data: JsObject| {
            let _ = data.get("email");
        });
        let _ = handle_submit_1(|data: JsObject| data.get("email"));
        let _ = handle_submit_1(|_data: JsObject| 42_i32);
        let _ = handle_submit_1(|_data: JsObject| true);
        let _ = handle_submit_1(|_data: JsObject| "ok");
        let _ = handle_submit_1(|_data: JsObject| String::from("ok"));
        let _ = handle_submit_1(|data: JsObject| data);
        let _ = handle_submit_1(|_data: JsObject| mires::TypedPromise::<()>::resolve(()));
        let _ = handle_submit_1(|| {});

        // 2-arg JsFn: exact-arity handle, exact-arity closure, and prefix-arity closures.
        let _ = handle_submit_2(fn2);
        let _ = handle_submit_2(|data, _ev| {
            consume_obj(data);
        });
        let _ = handle_submit_2(|data| {
            consume_obj(data);
        });
        let _ = handle_submit_2(|data| {
            let _ = data;
        });
        let _ = handle_submit_2(|data: JsObject| {
            let _ = data.get("email");
        });
        let _ = handle_submit_2(|| {});

        // Optional JsFn: bare None, Some(JsFn), bare JsFn, and bare closure.
        let _ = handle_submit_opt(None);
        let _ = handle_submit_opt(Some(fn_opt));
        let _ = handle_submit_opt(fn_opt);
        let _ = handle_submit_opt(|data| {
            consume_obj(data);
        });
        let _ = handle_submit_opt(|data: JsObject| {
            let _ = data.get("email");
        });
        let _ = handle_submit_opt(|| {});

        // `#[js_interface]` builder setters for `JsFn` and `Option<JsFn>` fields.
        let _ = ToastOptions::builder()
            .on_done(|| {})
            .on_item(|data| {
                consume_obj(data);
            })
            .on_submit(|data| {
                consume_obj(data);
            })
            .build();

        let _ = ToastOptions::builder()
            .on_done(None)
            .on_item(fn1)
            .on_submit(Some(fn2))
            .build();

        let _ = ToastOptions::builder()
            .on_done(Some(fn_done))
            .on_item(|data: JsObject| data.get("email"))
            .on_submit(None)
            .build();
    }

    let _keep = check;

    assert!(handle_submit_opt(None).is_none());
}

#[test]
fn js_array_construction_mutation_fn_typed_promise_and_no_getter_compile() {
    fn check(existing: JsArray<JsValue>, raw_val: JsValue, nums_slice: &[f64]) {
        // JsArray iterator / From construction ergonomics (including default `JsArray` = `JsArray<JsValue>`).
        let _collected: JsArray = ["users"].into_iter().collect();
        let _from_iter: JsArray<JsValue> = JsArray::from_iter(["users", "42"]);
        let _from_arr: JsArray<JsValue> = JsArray::from(["users"]);
        let _from_vec: JsArray<JsValue> = JsArray::from(vec!["users", "posts"]);
        let _from_nums: JsArray<f64> = JsArray::from(nums_slice);
        let _from_strings: JsArray<JsString> =
            [String::from("a"), String::from("b")].into_iter().collect();
        let _from_args: JsArray<JsValue> = JsArray::from_args([String::from("users")]);

        // Builder keeps concrete `JsArray<T>` expected-type inference (`.into()`, `.read()`,
        // `Default::default()`), `mutation_fn` accepts closures returning `TypedPromise<T>`,
        // and `#[js(no_getter)]` exposes BOTH builder setter AND `this`-preserving method!
        let opts = QueryAndMutationOpts::builder()
            .query_key(["users"].into())
            .mutation_fn(|_vars: JsObject| {
                TypedPromise::<String>::from_rust_future(async move { Ok(String::from("saved")) })
            })
            .refetch(|| TypedPromise::<()>::resolve(()))
            .build();
        let _promise: Promise = opts.refetch();

        let _opts2 = QueryAndMutationOpts::builder()
            .query_key(JsArray::from_iter(["users"]))
            .mutation_fn(|_vars: JsObject, _ctx: JsValue| TypedPromise::<f64>::resolve(1.0))
            .build();

        let _opts3 = QueryAndMutationOpts::builder().query_key(existing).build();
        let _opts4 = QueryAndMutationOpts::builder()
            .query_key(raw_val.read())
            .build();
        let _opts5 = QueryAndMutationOpts::builder()
            .query_key(Default::default())
            .build();
    }

    let _keep = check;
}
