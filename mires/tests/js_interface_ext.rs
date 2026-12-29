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

#[js_interface]
pub struct GenericView<T> {
    pub value: T,
}

#[js_opaque]
#[derive(Clone, Copy)]
pub struct OpaqueView(mires::HostHandle);

#[js_opaque]
pub struct GenericOpaque<T>(mires::HostHandle, core::marker::PhantomData<T>);

impl<T> Clone for GenericOpaque<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for GenericOpaque<T> {}

js_bindings! {
    pub type BoundHandle;
}

#[derive(Default)]
struct MyRust {
    _count: i32,
}

trait MyDecode {
    fn decode(&self) -> u64;
}

impl MyDecode for u32 {
    fn decode(&self) -> u64 {
        u64::from(*self) + 1
    }
}

impl MyDecode for i32 {
    fn decode(&self) -> u64 {
        (*self).unsigned_abs() as u64
    }
}

impl MyDecode for f64 {
    fn decode(&self) -> u64 {
        *self as u64
    }
}

impl MyDecode for bool {
    fn decode(&self) -> u64 {
        u64::from(*self)
    }
}

impl MyDecode for &str {
    fn decode(&self) -> u64 {
        self.len() as u64
    }
}

#[test]
fn primitives_do_not_implement_js_interface_ext_avoiding_e0034() {
    // With `use mires::prelude::*;` in scope, user extension traits named `decode` on Rust
    // primitives must resolve unambiguously without E0034 against `JsInterfaceExt::decode`.
    assert_eq!(42u32.decode(), 43);
    assert_eq!((-7i32).decode(), 7);
    assert_eq!(3.5f64.decode(), 3);
    assert_eq!(true.decode(), 1);
    assert_eq!("hello".decode(), 5);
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
fn js_interface_ext_works_via_prelude_on_interfaces_opaques_and_host_handles() {
    fn assert_ext<T: JsInterfaceExt>() {}

    assert_ext::<PlainView>();
    assert_ext::<GenericView<i32>>();
    assert_ext::<OpaqueView>();
    assert_ext::<GenericOpaque<String>>();
    assert_ext::<BoundHandle>();
    assert_ext::<mires::HostHandle>();
    assert_ext::<JsValue>();
    assert_ext::<JsObject>();
    assert_ext::<JsString>();
    assert_ext::<JsArray<JsValue>>();
    assert_ext::<Promise>();
    assert_ext::<TypedPromise<i32>>();
    assert_ext::<JsFn<(), ()>>();
    assert_ext::<JsUint8Array>();
    assert_ext::<JsArrayBuffer>();

    struct ExtSurface {
        view: PlainView,
        generic_view: GenericView<i32>,
        opaque: OpaqueView,
        generic_opaque: GenericOpaque<String>,
        raw: JsValue,
        obj: JsObject,
        s: JsString,
    }

    fn check_ext_surface(surface: ExtSurface, rust_val: &MyRust) {
        let _: Result<MyRust, JsDecodeError> = surface.view.decode::<MyRust>();
        let _: MyRust = surface.view.decode_or_default::<MyRust>();
        let _: PlainView = PlainView::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = surface.generic_view.decode::<MyRust>();
        let _: MyRust = surface.generic_view.decode_or_default::<MyRust>();
        let _: GenericView<i32> = GenericView::<i32>::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = surface.opaque.decode::<MyRust>();
        let _: MyRust = surface.opaque.decode_or_default::<MyRust>();
        let _: OpaqueView = OpaqueView::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = surface.generic_opaque.decode::<MyRust>();
        let _: MyRust = surface.generic_opaque.decode_or_default::<MyRust>();
        let _: GenericOpaque<String> = GenericOpaque::<String>::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = surface.obj.decode::<MyRust>();
        let _: MyRust = surface.obj.decode_or_default::<MyRust>();
        let _: JsObject = JsObject::from_rust(rust_val);

        let _: Result<MyRust, JsDecodeError> = surface.s.decode::<MyRust>();
        let _: MyRust = surface.s.decode_or_default::<MyRust>();
        let _: JsString = JsString::from_rust(rust_val);

        // `JsValue` inherent `decode` / `decode_or_default` remain unambiguous with prelude in scope.
        let _: Result<MyRust, JsDecodeError> = surface.raw.decode::<MyRust>();
        let _: MyRust = surface.raw.decode_or_default::<MyRust>();
        let _: JsValue = <JsValue as JsInterfaceExt>::from_rust(rust_val);
    }

    let _keep: fn(ExtSurface, &MyRust) = check_ext_surface;
}
