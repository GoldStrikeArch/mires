//! Regression tests verifying `JsInterfaceExt` provides `decode`, `decode_or_default`, and
//! `from_rust` for `#[js_interface]` / `HostValue` types without colliding with user inherent
//! `impl` blocks or `js_bindings!` methods.

#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_interface]
pub struct Foo {
    pub id: i32,
}

impl Foo {
    pub fn decode(&self) -> i32 {
        42
    }

    pub fn decode_or_default(&self) -> i32 {
        99
    }

    pub fn from_rust() -> i32 {
        7
    }
}

#[js_interface]
pub struct DecoderBinding {
    pub label: JsString,
}

js_bindings! {
    impl DecoderBinding {
        #[js(method = "decode")]
        pub fn decode(&self) -> i32;

        #[js(method = "decodeOrDefault")]
        pub fn decode_or_default(&self) -> i32;

        #[js(static_method = "fromRust")]
        pub fn from_rust() -> i32;
    }
}

#[js_interface]
pub struct PlainView {
    pub count: i32,
}

#[js_opaque]
#[derive(Clone, Copy)]
pub struct OpaqueView(mires::HostHandle);

#[derive(Default)]
struct MyRust {
    _count: i32,
}

#[test]
fn inherent_decode_and_from_rust_methods_take_priority_without_e0592() {
    let foo = Foo::from_value_unchecked(mires::HostHandle::__host_stub(1).as_value());
    assert_eq!(foo.decode(), 42);
    assert_eq!(foo.decode_or_default(), 99);
    assert_eq!(Foo::from_rust(), 7);

    // Explicit UFCS still reaches `JsInterfaceExt` when needed.
    let _ufcs_decode: fn(&Foo) -> Result<MyRust, JsDecodeError> =
        <Foo as JsInterfaceExt>::decode::<MyRust>;
    let _ufcs_default: fn(&Foo) -> MyRust = <Foo as JsInterfaceExt>::decode_or_default::<MyRust>;
    let _ufcs_from_rust: fn(&MyRust) -> Foo = <Foo as JsInterfaceExt>::from_rust::<MyRust>;

    // `js_bindings!` methods named `decode` / `decode_or_default` / `from_rust` compile cleanly.
    let _binding_decode: fn(&DecoderBinding) -> i32 = DecoderBinding::decode;
    let _binding_default: fn(&DecoderBinding) -> i32 = DecoderBinding::decode_or_default;
    let _binding_from_rust: fn() -> i32 = DecoderBinding::from_rust;
}

#[test]
fn js_interface_ext_works_via_prelude_on_interfaces_opaques_and_js_value() {
    fn check_ext_surface(view: PlainView, opaque: OpaqueView, raw: JsValue, rust_val: &MyRust) {
        let _: Result<MyRust, JsDecodeError> = view.decode::<MyRust>();
        let _: MyRust = view.decode_or_default::<MyRust>();
        let _: PlainView = PlainView::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = opaque.decode::<MyRust>();
        let _: MyRust = opaque.decode_or_default::<MyRust>();
        let _: OpaqueView = OpaqueView::from_rust(rust_val);

        // `JsValue` inherent `decode` / `decode_or_default` remain unambiguous with prelude in scope.
        let _: Result<MyRust, JsDecodeError> = raw.decode::<MyRust>();
        let _: MyRust = raw.decode_or_default::<MyRust>();
    }

    let _keep: fn(PlainView, OpaqueView, JsValue, &MyRust) = check_ext_surface;
}
