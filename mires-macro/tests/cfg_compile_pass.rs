//! Compile-pass integration tests proving `#[cfg]` / `#[cfg_attr]` propagation and branded-opaque
//! `.d.mts` defaults across `js_bindings!`, `#[js_opaque]`, `#[js_interface]`, and `#[js_export]`.

#![forbid(unsafe_code)]

use mires_macro::{js_bindings, js_export, js_interface, js_opaque};

/// Minimal mock support module matching `mires::__export` so these compile-pass tests exercise real
/// proc-macro expansions through `rustc` without adding a cyclic dependency to `mires-macro`.
mod mock_rt {
    #[expect(
        dead_code,
        reason = "mock runtime items exist for macro expansion type-checking"
    )]
    pub mod __export {
        #[derive(Clone, Debug)]
        pub struct JsDecodeError;

        #[derive(Clone, Copy, Debug)]
        pub struct JsValue(pub u32);

        impl JsValue {
            pub fn undefined() -> Self {
                Self(0)
            }

            pub fn is_object(self) -> bool {
                true
            }

            pub fn erase<T: HostValue>(_: T) -> Self {
                Self(0)
            }

            pub fn encode<T: ?Sized>(_: &T) -> Self {
                Self(0)
            }

            pub fn decode<T>(self) -> ::core::result::Result<T, JsDecodeError> {
                Err(JsDecodeError)
            }

            pub fn decode_or_default<T: Default>(self) -> T {
                T::default()
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub struct HostHandle(pub u32);

        impl HostHandle {
            pub fn as_value(self) -> JsValue {
                JsValue(self.0)
            }

            pub fn from_value(value: JsValue) -> Self {
                Self(value.0)
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub struct JsObject(HostHandle);

        impl JsObject {
            pub fn new() -> Self {
                Self(HostHandle(0))
            }

            pub fn as_value(self) -> JsValue {
                self.0.as_value()
            }

            pub fn from_value_unchecked(value: JsValue) -> Self {
                Self(HostHandle::from_value(value))
            }

            pub fn set(self, _key: &str, _val: JsValue) -> bool {
                true
            }
        }

        pub trait HostSealed {}
        pub trait HostValue: HostSealed + Copy {
            fn accepts(value: JsValue) -> bool;
        }
        pub trait JsInterfaceExt: HostValue {}

        impl HostSealed for i32 {}
        impl HostValue for i32 {
            fn accepts(_: JsValue) -> bool {
                true
            }
        }

        impl HostSealed for JsValue {}
        impl HostValue for JsValue {
            fn accepts(_: JsValue) -> bool {
                true
            }
        }
    }
}

use mock_rt::__export::{HostHandle, JsValue};

mod opaque_cfg_fixtures {
    use super::*;

    #[js_opaque(crate = mock_rt)]
    #[cfg(not(target_os = "none"))]
    #[cfg_attr(not(target_os = "none"), derive(Clone, Copy, Debug))]
    pub struct EnabledOpaque(HostHandle);

    #[js_opaque(crate = mock_rt, extends = EnabledOpaque)]
    #[cfg(not(target_os = "none"))]
    #[derive(Clone, Copy)]
    pub struct EnabledSubOpaque(HostHandle);

    #[js_opaque(crate = mock_rt)]
    #[cfg(target_os = "none")]
    pub struct DisabledOpaque(HostHandle);

    #[js_opaque(crate = mock_rt, extends = NonExistentBase)]
    #[cfg(target_os = "none")]
    pub struct DisabledOpaqueWithMissingBase(HostHandle);

    #[js_opaque(crate = mock_rt)]
    #[cfg_attr(
        not(target_os = "none"),
        cfg(target_os = "none"),
        derive(Clone, Copy, Debug)
    )]
    pub struct DisabledOpaqueCfgAttr(HostHandle);

    #[js_opaque(crate = mock_rt)]
    #[cfg_attr(target_os = "none", cfg(target_os = "none"))]
    #[derive(Clone, Copy)]
    pub struct KeptOpaqueCfgAttr(HostHandle);

    #[js_opaque(crate = mock_rt)]
    #[cfg(target_os = "none")]
    pub struct DisabledGenericOpaque<T>(HostHandle, ::core::marker::PhantomData<T>)
    where
        T: NonExistentTrait;
}

mod interface_cfg_fixtures {
    use super::*;

    #[js_interface(crate = mock_rt)]
    #[cfg(not(target_os = "none"))]
    #[cfg_attr(not(target_os = "none"), derive(Debug))]
    pub struct EnabledProps {
        pub count: i32,
    }

    #[js_interface(crate = mock_rt, extends = NonExistentBase)]
    #[cfg(target_os = "none")]
    pub struct DisabledProps {
        pub missing: NonExistentType,
    }

    #[js_interface(crate = mock_rt)]
    #[cfg(target_os = "none")]
    pub struct DisabledGenericProps<T>
    where
        T: NonExistentTrait,
    {
        pub item: T,
    }

    #[js_interface(crate = mock_rt)]
    #[cfg_attr(not(target_os = "none"), cfg(target_os = "none"), derive(Debug))]
    pub struct DisabledPropsCfgAttr {
        pub count: i32,
    }

    #[js_interface(crate = mock_rt, mutable)]
    pub struct InterfaceWithCfgFields {
        pub count: i32,
        #[cfg(target_os = "none")]
        pub missing: NonExistentType,
        #[cfg(target_arch = "wasm32")]
        #[js(rename = "dualField")]
        pub dual_a: NonExistentType,
        #[cfg(not(target_arch = "wasm32"))]
        #[js(rename = "dualField")]
        pub dual_b: i32,
    }
}

mod export_cfg_fixtures {
    use super::*;

    #[js_export(crate = mock_rt)]
    #[cfg(not(target_os = "none"))]
    pub fn enabled_export(x: i32) -> i32 {
        x + 1
    }

    #[js_export(crate = mock_rt)]
    #[cfg(target_os = "none")]
    pub fn disabled_export(x: NonExistentType) -> NonExistentType {
        x
    }

    #[js_export(crate = mock_rt)]
    #[cfg(target_os = "none")]
    pub async fn disabled_async_export(x: NonExistentType) -> NonExistentType {
        x
    }

    #[js_export(rename_all = "camelCase")]
    #[cfg(target_os = "none")]
    pub struct DisabledExportStruct {
        #[js(default)]
        pub value: NonExistentType,
    }

    #[js_export]
    #[cfg(target_os = "none")]
    #[js(tag = "kind")]
    pub enum DisabledExportEnum {
        One {
            #[js(default)]
            value: NonExistentType,
        },
    }

    #[js_export(rename_all = "camelCase")]
    pub struct ExportStructWithCfgFields {
        pub keep_me: u32,
        #[cfg(target_os = "none")]
        #[js(default)]
        pub missing: NonExistentType,
        #[cfg(target_arch = "wasm32")]
        #[js(rename = "dualProp", default)]
        pub dual_a: NonExistentType,
        #[cfg(not(target_arch = "wasm32"))]
        #[js(rename = "dualProp", default)]
        pub dual_b: u32,
    }

    #[js_export]
    #[js(tag = "kind")]
    pub enum ExportEnumWithCfgFields {
        Active {
            ok: u32,
            #[cfg(target_os = "none")]
            #[js(default)]
            missing: NonExistentType,
        },
        #[cfg(target_os = "none")]
        DisabledVariant {
            #[js(default)]
            gone: NonExistentType,
        },
        #[cfg(target_arch = "wasm32")]
        #[js(rename = "dualVar")]
        DualA(#[js(default)] NonExistentType),
        #[cfg(not(target_arch = "wasm32"))]
        #[js(rename = "dualVar")]
        DualB(#[js(default)] u32),
    }

    #[js_export(crate = mock_rt)]
    #[cfg(target_os = "none")]
    impl DisabledExportStruct {
        pub fn new() -> Self {
            unreachable!()
        }
    }

    pub struct EnabledClass(i32);

    #[js_export(crate = mock_rt)]
    impl EnabledClass {
        pub fn new(v: i32) -> Self {
            Self(v)
        }

        #[cfg(target_os = "none")]
        pub fn disabled_method(&self, _x: NonExistentType) -> i32 {
            self.0
        }

        #[cfg(not(target_os = "none"))]
        pub fn enabled_method(&self) -> i32 {
            self.0
        }

        #[cfg(target_arch = "wasm32")]
        pub fn dual_value(&self) -> i32 {
            self.0 * 2
        }

        #[cfg(not(target_arch = "wasm32"))]
        pub fn dual_value(&self) -> i32 {
            self.0 + 1
        }
    }
}

mod bindings_cfg_fixtures {
    use super::*;

    js_bindings! {
        crate = mock_rt;
        module = "demo-pkg";

        // 1. Free functions: enabled, disabled (referencing missing type), cfg_attr variants,
        //    and mutually-exclusive duplicate names.
        #[cfg(not(target_os = "none"))]
        #[cfg_attr(not(target_os = "none"), doc = "enabled free binding")]
        #[js(call = "enabledFn")]
        pub fn enabled_free_fn(x: i32) -> i32;

        #[cfg(target_os = "none")]
        #[js(call = "disabledFn")]
        pub fn disabled_free_fn(x: NonExistentType) -> NonExistentType;

        #[cfg(target_os = "none")]
        #[js(call = "disabledPrivFn")]
        fn disabled_private_fn(x: NonExistentType);

        #[cfg_attr(not(target_os = "none"), cfg(target_os = "none"), doc = "stripped")]
        #[js(call = "disabledCfgAttrFn")]
        pub fn disabled_cfg_attr_fn(x: NonExistentType);

        #[cfg_attr(
            not(target_os = "none"),
            cfg_attr(not(target_os = "none"), cfg(target_os = "none"))
        )]
        #[js(call = "disabledNestedCfgAttrFn")]
        pub fn disabled_nested_cfg_attr_fn();

        #[cfg_attr(target_os = "none", cfg(target_os = "none"))]
        #[js(call = "keptCfgAttrFn")]
        pub fn kept_cfg_attr_fn() -> i32;

        #[cfg(target_arch = "wasm32")]
        #[js(call = "wasmDual")]
        pub fn dual_free_fn() -> i32;

        #[cfg(not(target_arch = "wasm32"))]
        #[js(call = "hostDual")]
        pub fn dual_free_fn() -> i32;

        // 2. Opaque types: default branded, generic default branded, explicit ts, ts + ts_import,
        //    explicit ts = "", cfg-enabled, cfg-disabled, cfg_attr derive, mutually-exclusive dupes.
        pub type DefaultBranded;

        pub type DefaultGeneric<T>;

        #[js(ts = "HTMLElement")]
        pub type ExplicitGlobal;

        #[js(ts = "Chart", ts_import = "{ Chart } from \"chart.js\"")]
        pub type ImportedChart;

        #[js(ts = "")]
        pub type ExplicitBranded;

        #[cfg(not(target_os = "none"))]
        #[cfg_attr(not(target_os = "none"), derive(Debug))]
        pub type EnabledHandle;

        #[cfg(target_os = "none")]
        #[js(extends = NonExistentBase)]
        pub type DisabledHandle;

        #[cfg(target_os = "none")]
        pub type DisabledGenericHandle<T> where T: NonExistentTrait;

        #[cfg_attr(not(target_os = "none"), cfg(target_os = "none"), derive(Debug))]
        pub type DisabledCfgAttrHandle;

        #[cfg(target_arch = "wasm32")]
        #[js(module = "wasm-pkg", js_name = "WasmDual")]
        pub type DualHandle<T>;

        #[cfg(not(target_arch = "wasm32"))]
        #[js(module = "host-pkg", js_name = "HostDual")]
        pub type DualHandle<T>;

        // 3. Impl blocks and individual methods with cfg & mutually-exclusive duplicate methods.
        #[cfg(target_os = "none")]
        impl DisabledHandle {
            #[js(constructor)]
            pub fn new(x: NonExistentType) -> Self;
        }

        #[cfg(target_arch = "wasm32")]
        impl<T> DualHandle<T> {
            #[js(constructor)]
            pub fn new() -> Self;
        }

        #[cfg(not(target_arch = "wasm32"))]
        impl<T> DualHandle<T> {
            #[js(constructor)]
            pub fn new() -> Self;
        }

        #[cfg(all(not(target_arch = "wasm32"), not(target_os = "none")))]
        impl<T> DualHandle<T> {
            #[js(static_method = "extra")]
            pub fn extra() -> i32;
        }

        impl EnabledHandle {
            #[cfg(not(target_os = "none"))]
            pub fn active_method(&self) -> i32;

            #[cfg(target_os = "none")]
            pub fn disabled_method(&self, x: NonExistentType) -> NonExistentType;

            #[cfg_attr(not(target_os = "none"), cfg(target_os = "none"))]
            pub fn disabled_cfg_attr_method(&self);

            #[cfg(target_arch = "wasm32")]
            #[js(method = "wasmPing")]
            pub fn dual_method(&self) -> i32;

            #[cfg(not(target_arch = "wasm32"))]
            #[js(method = "hostPing")]
            pub fn dual_method(&self) -> i32;
        }
    }
}

#[test]
fn cfg_gated_bindings_and_branded_opaque_defaults_compile_cleanly() {
    use bindings_cfg_fixtures::*;

    // Default `pub type` and generic `pub type<T>` emit empty `__MIRES_TS_TYPE` (branded opaque).
    assert_eq!(DefaultBranded::__MIRES_TS_TYPE, "");
    assert_eq!(DefaultGeneric::<i32>::__MIRES_TS_TYPE, "");
    assert_eq!(ExplicitBranded::__MIRES_TS_TYPE, "");

    // Explicit `ts` and `ts_import` are forwarded cleanly.
    assert_eq!(ExplicitGlobal::__MIRES_TS_TYPE, "HTMLElement");
    assert_eq!(ImportedChart::__MIRES_TS_TYPE, "Chart");
    assert_eq!(
        ImportedChart::__MIRES_TS_IMPORT,
        "{ Chart } from \"chart.js\""
    );

    // Enabled cfg items exist and type-check cleanly.
    let _f1: fn(i32) -> i32 = enabled_free_fn;
    let _f2: fn() -> i32 = kept_cfg_attr_fn;
    let _f3: fn() -> i32 = dual_free_fn;
    let handle = EnabledHandle::from_value_unchecked(JsValue(7));
    let _copy = handle;
    let _m1: fn(&EnabledHandle) -> i32 = EnabledHandle::active_method;
    let _m2: fn(&EnabledHandle) -> i32 = EnabledHandle::dual_method;
    let _dual_ctor: fn() -> DualHandle<i32> = DualHandle::<i32>::new;

    // Enabled standalone `#[js_opaque]`, `#[js_interface]`, and `#[js_export]` items work.
    let op = opaque_cfg_fixtures::EnabledSubOpaque::from_value_unchecked(JsValue(3));
    let _base: opaque_cfg_fixtures::EnabledOpaque = op.into();
    let _kept = opaque_cfg_fixtures::KeptOpaqueCfgAttr::from_value_unchecked(JsValue(4));
    let _props = interface_cfg_fixtures::EnabledProps::builder()
        .count(10)
        .build();
    let _count_getter: fn(&interface_cfg_fixtures::EnabledProps) -> i32 =
        interface_cfg_fixtures::EnabledProps::count;
    assert_eq!(export_cfg_fixtures::enabled_export(41), 42);
    assert_eq!(
        export_cfg_fixtures::EnabledClass::new(9).enabled_method(),
        9
    );
    assert_eq!(export_cfg_fixtures::EnabledClass::new(9).dual_value(), 10);
    let _dual_extra: fn() -> i32 = DualHandle::<i32>::extra;

    // Field-level cfg propagation on `#[js_interface]` and `#[js_export]` struct/enum.
    let _if_cfg = interface_cfg_fixtures::InterfaceWithCfgFields::builder()
        .count(1)
        .dual_b(2)
        .build();
    let _if_get: fn(&interface_cfg_fixtures::InterfaceWithCfgFields) -> i32 =
        interface_cfg_fixtures::InterfaceWithCfgFields::count;
    let _if_set: fn(&interface_cfg_fixtures::InterfaceWithCfgFields, i32) =
        interface_cfg_fixtures::InterfaceWithCfgFields::set_dual_b;
    assert_eq!(
        interface_cfg_fixtures::InterfaceWithCfgFields::__MIRES_TS_TYPE,
        "{ count: number; dualField: number }"
    );
    let s_cfg = export_cfg_fixtures::ExportStructWithCfgFields {
        keep_me: 1,
        dual_b: 2,
    };
    assert_eq!(s_cfg.keep_me + s_cfg.dual_b, 3);
    assert!(
        !export_cfg_fixtures::ExportStructWithCfgFields::__MIRES_EXPORT_SCHEMA.contains("missing")
    );
    assert!(
        export_cfg_fixtures::ExportStructWithCfgFields::__MIRES_EXPORT_SCHEMA.contains("dual_b")
    );
    let e_cfg = export_cfg_fixtures::ExportEnumWithCfgFields::DualB(5);
    let export_cfg_fixtures::ExportEnumWithCfgFields::DualB(v) = e_cfg else {
        panic!("expected DualB");
    };
    assert_eq!(v, 5);
    let e_act = export_cfg_fixtures::ExportEnumWithCfgFields::Active { ok: 7 };
    let export_cfg_fixtures::ExportEnumWithCfgFields::Active { ok } = e_act else {
        panic!("expected Active");
    };
    assert_eq!(ok, 7);
    assert!(
        !export_cfg_fixtures::ExportEnumWithCfgFields::__MIRES_EXPORT_SCHEMA.contains("missing")
    );
    assert!(
        !export_cfg_fixtures::ExportEnumWithCfgFields::__MIRES_EXPORT_SCHEMA
            .contains("DisabledVariant")
    );
}
