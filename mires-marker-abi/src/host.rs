//! Canonical typed vocabulary for `mires.host.*` and `mires.map.*` marker `link_section`s.
//!
//! This module is the single source of truth for the marker section names shared across
//! `mires-js`, the rustc backend (`backend`), `mires-object`, and `mires-link`. Defining every
//! recognized host and collection intrinsic in one zero-dependency enum eliminates scattered
//! stringly-typed `strip_prefix("mires.host.")` / `strip_prefix("mires.map.")` dispatch tables
//! and lets downstream compiler passes match exhaustively.
//!
//! Framework-specific markers (such as React SSR or component props markers) are intentionally
//! excluded so the core compiler ABI stays framework-agnostic; unrecognized sections yield `None`
//! from [`HostIntrinsic::from_section`].

use std::fmt;

/// The `link_section` prefix carried by every core host intrinsic marker.
pub const HOST_PREFIX: &str = "mires.host.";

/// The `link_section` prefix carried by every `mires-js` host `Map` collection marker.
pub const MAP_PREFIX: &str = "mires.map.";

macro_rules! define_map_intrinsics {
    ($( $(#[$meta:meta])* $variant:ident => $suffix:literal ),* $(,)?) => {
        /// Canonical identity of a `mires.map.*` host JavaScript `Map` collection intrinsic.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum MapIntrinsic {
            $( $(#[$meta])* $variant, )*
        }

        impl MapIntrinsic {
            /// Every [`MapIntrinsic`] variant in declaration order.
            pub const ALL: &'static [Self] = &[$( Self::$variant, )*];

            /// The full `link_section` name including [`MAP_PREFIX`].
            #[must_use]
            pub const fn section_name(self) -> &'static str {
                match self {
                    $( Self::$variant => concat!("mires.map.", $suffix), )*
                }
            }

            /// The short marker suffix after [`MAP_PREFIX`].
            #[must_use]
            pub const fn marker_name(self) -> &'static str {
                match self {
                    $( Self::$variant => $suffix, )*
                }
            }

            /// Decodes a short marker name (with [`MAP_PREFIX`] already stripped).
            #[must_use]
            pub fn from_marker(marker: &str) -> Option<Self> {
                Some(match marker {
                    $( $suffix => Self::$variant, )*
                    _ => return None,
                })
            }

            /// Decodes a full `mires.map.*` `link_section` name.
            #[must_use]
            pub fn from_section(section: &str) -> Option<Self> {
                section.strip_prefix(MAP_PREFIX).and_then(Self::from_marker)
            }
        }
    };
}

define_map_intrinsics! {
    /// `mires.map.new`: allocate a fresh host `new Map()`.
    New => "new",
    /// `mires.map.len`: read `map.size`.
    Len => "len",
    /// `mires.map.clear`: clear all entries (`map.clear()`).
    Clear => "clear",
    /// `mires.map.has`: test key membership (`map.has(key)`).
    Has => "has",
    /// `mires.map.set`: insert or overwrite an entry (`map.set(key, value)`).
    Set => "set",
    /// `mires.map.del`: delete a key (`map.delete(key)`).
    Del => "del",
    /// `mires.map.try_get`: checked shared entry lookup returning `Option<&V>`.
    TryGet => "try_get",
    /// `mires.map.try_getmut`: checked mutable entry lookup returning `Option<&mut V>`.
    TryGetMut => "try_getmut",
    /// `mires.map.keys`: snapshot `[...map.keys()]`.
    Keys => "keys",
    /// `mires.map.values`: snapshot `[...map.values()]`.
    Values => "values",
}

impl fmt::Display for MapIntrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.section_name())
    }
}

macro_rules! define_host_intrinsics {
    (
        host: {
            $( $(#[$meta:meta])* $variant:ident => $suffix:literal ),* $(,)?
        },
        map: [ $( $map_variant:ident ),* $(,)? ] $(,)?
    ) => {
        /// Canonical identity of a `mires.host.*` or `mires.map.*` compiler-lowered intrinsic
        /// marker.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum HostIntrinsic {
            $( $(#[$meta])* $variant, )*
            /// A `mires.map.*` host JavaScript `Map` collection intrinsic.
            Map(MapIntrinsic),
        }

        impl HostIntrinsic {
            /// Every [`HostIntrinsic`] variant (including every [`MapIntrinsic`]) in declaration
            /// order.
            pub const ALL: &'static [Self] = &[
                $( Self::$variant, )*
                $( Self::Map(MapIntrinsic::$map_variant), )*
            ];

            /// The full `link_section` name including [`HOST_PREFIX`] or [`MAP_PREFIX`].
            #[must_use]
            pub const fn section_name(self) -> &'static str {
                match self {
                    $( Self::$variant => concat!("mires.host.", $suffix), )*
                    Self::Map(map) => map.section_name(),
                }
            }

            /// The short marker suffix after [`HOST_PREFIX`] or [`MAP_PREFIX`].
            #[must_use]
            pub const fn marker_name(self) -> &'static str {
                match self {
                    $( Self::$variant => $suffix, )*
                    Self::Map(map) => map.marker_name(),
                }
            }

            /// Decodes a short `mires.host.*` marker suffix (with [`HOST_PREFIX`] already
            /// stripped).
            #[must_use]
            pub fn from_host_marker(marker: &str) -> Option<Self> {
                Some(match marker {
                    $( $suffix => Self::$variant, )*
                    _ => return None,
                })
            }
        }
    };
}

define_host_intrinsics! {
    host: {
        // Host value primitives and type predicates
        /// `mires.host.undefined`: JavaScript `undefined`.
        Undefined => "undefined",
        /// `mires.host.null`: JavaScript `null`.
        Null => "null",
        /// `mires.host.isundefined`: `x === undefined`.
        IsUndefined => "isundefined",
        /// `mires.host.isnull`: `x === null`.
        IsNull => "isnull",
        /// `mires.host.truthy`: `!!x`.
        Truthy => "truthy",
        /// `mires.host.stricteq`: `a === b`.
        StrictEq => "stricteq",
        /// `mires.host.samecaptureidentity`: type-directed shallow capture equality (`Object.is`
        /// on opaque/host values and scalars, allocation identity on `Rc`/`Arc` captures).
        SameCaptureIdentity => "samecaptureidentity",
        /// `mires.host.add`: JavaScript `+` operator (`__rt.host_add(a, b)`).
        Add => "add",
        /// `mires.host.isboolean`: `typeof x === "boolean"`.
        IsBoolean => "isboolean",
        /// `mires.host.isnumber`: `typeof x === "number"`.
        IsNumber => "isnumber",
        /// `mires.host.isbigint`: `typeof x === "bigint"`.
        IsBigInt => "isbigint",
        /// `mires.host.isstring`: `typeof x === "string"`.
        IsString => "isstring",
        /// `mires.host.isfunction`: `typeof x === "function"`.
        IsFunction => "isfunction",
        /// `mires.host.isobject`: `x !== null && typeof x === "object"`.
        IsObject => "isobject",
        /// `mires.host.iserror`: host `Error` predicate (`__rt.host_is_error(x)`).
        IsError => "iserror",
        /// `mires.host.isinteger`: `Number.isInteger(x)`.
        IsInteger => "isinteger",
        /// `mires.host.bigintrange`: inclusive `BigInt` range test `x >= lo && x <= hi`.
        BigIntRange => "bigintrange",
        /// `mires.host.erase`: zero-cost type erasure to `JsValue`.
        Erase => "erase",

        // Boundary reads, dynamic calls, exceptions, and aborts
        /// `mires.host.read`: typed boundary read (including `f32` rounding).
        Read => "read",
        /// `mires.host.badread`: throw a `TypeError` for a mismatched host representation.
        BadRead => "badread",
        /// `mires.host.invoke`: `Reflect.apply(fn, receiver, args)`.
        Invoke => "invoke",
        /// `mires.host.construct`: `Reflect.construct(ctor, args)`.
        Construct => "construct",
        /// `mires.host.try`: run a Rust closure inside a JavaScript `try`/`catch`.
        Try => "try",
        /// `mires.host.throw`: throw a `JsValue` as a JavaScript exception.
        Throw => "throw",
        /// `mires.host.abort`: terminate execution with a registered compiler abort.
        Abort => "abort",

        // Byte array crossings
        /// `mires.host.u8arrayfrombytes`: copy a Rust byte slice into a fresh `Uint8Array`.
        Uint8ArrayFromBytes => "u8arrayfrombytes",
        /// `mires.host.u8arraylength`: read a `Uint8Array`'s internal byte length.
        Uint8ArrayLength => "u8arraylength",
        /// `mires.host.u8arrayintobytes`: copy a `Uint8Array`'s bytes into a Rust byte slice.
        Uint8ArrayIntoBytes => "u8arrayintobytes",

        // Object, array, property, and Vec-to-Array structural operations
        /// `mires.host.objlit`: construct a plain JavaScript object literal `{ k: v, ... }`.
        ObjLit => "objlit",
        /// `mires.host.arrlit`: construct a JavaScript array literal `[v0, v1, ...]`.
        ArrLit => "arrlit",
        /// `mires.host.slotget`: read `arr[idx]`.
        SlotGet => "slotget",
        /// `mires.host.slotset`: write `arr[idx] = val`.
        SlotSet => "slotset",
        /// `mires.host.propget`: read `obj.key` or `obj[key]`.
        PropGet => "propget",
        /// `mires.host.propset`: write `obj.key = val` or `obj[key] = val`.
        PropSet => "propset",
        /// `mires.host.vecarr`: zero-copy `NativeVec<T>`-to-JS-Array conversion.
        VecArr => "vecarr",

        // Rust-to-JS callbacks
        /// `mires.host.callback0`: wrap a 0-arg `Fn` closure as a JS function.
        Callback0 => "callback0",
        /// `mires.host.callback1`: wrap a 1-arg `Fn` closure as a JS function.
        Callback1 => "callback1",
        /// `mires.host.callback2`: wrap a 2-arg `Fn` closure as a JS function.
        Callback2 => "callback2",
        /// `mires.host.callback3`: wrap a 3-arg `Fn` closure as a JS function.
        Callback3 => "callback3",
        /// `mires.host.callback4`: wrap a 4-arg `Fn` closure as a JS function.
        Callback4 => "callback4",
        /// `mires.host.callbackmut`: wrap an `FnMut` closure with re-entrancy guard.
        CallbackMut => "callbackmut",
        /// `mires.host.callbackonce`: wrap an `FnOnce` closure with drop-on-call/GC semantics.
        CallbackOnce => "callbackonce",
        /// `mires.host.callbackdisposable`: wrap a closure returning a disposable JS handle.
        CallbackDisposable => "callbackdisposable",
        /// `mires.host.callbackscoped`: scoped borrowed `Fn` callback.
        CallbackScoped => "callbackscoped",
        /// `mires.host.callbackscopedmut`: scoped borrowed `FnMut` callback.
        CallbackScopedMut => "callbackscopedmut",
        /// `mires.host.callbackscopedonce`: scoped borrowed `FnOnce` callback.
        CallbackScopedOnce => "callbackscopedonce",

        // Async runtime, promises, and future drivers
        /// `mires.host.settled`: attach a settlement handler to a promise/thenable.
        Settled => "settled",
        /// `mires.host.task`: schedule a browser task via `MessageChannel`.
        Task => "task",
        /// `mires.host.spawn`: spawn a Rust `Future` onto the host microtask queue.
        Spawn => "spawn",
        /// `mires.host.futurepromise`: drive a Rust `Future` into a `JsPromise`.
        FuturePromise => "futurepromise",

        // GC-managed `HostBox<T>` cells
        /// `mires.host.boxnew`: allocate a GC-managed `HostBox<T>` cell.
        BoxNew => "boxnew",
        /// `mires.host.boxref`: borrow `&T` inside a `HostBox<T>` cell.
        BoxRef => "boxref",
        /// `mires.host.boxmut`: mutably borrow `&mut T` inside a `HostBox<T>` cell.
        BoxMut => "boxmut",
        /// `mires.host.boxval`: directly read a copyable/native-string `HostBox<T>` value.
        BoxVal => "boxval",
        /// `mires.host.boxtake`: move the value out of a `HostBox<T>` cell as `Option<T>`.
        BoxTake => "boxtake",
        /// `mires.host.boxdrop`: eagerly drop the value inside a `HostBox<T>` cell.
        BoxDrop => "boxdrop",
        /// `mires.host.boxalive`: test whether a `HostBox<T>` cell still holds a live value.
        BoxAlive => "boxalive",
        /// `mires.host.rawtojs`: zero-overhead raw Rust-value-to-`JsValue` identity carrier
        /// (non-opaque: pins representation for JS inspection).
        RawToJs => "rawtojs",
        /// `mires.host.rawfromjs`: zero-overhead `JsValue`-to-`ManuallyDrop<T>` raw carrier
        /// (non-opaque: pins representation for JS inspection).
        RawFromJs => "rawfromjs",
        /// `mires.host.opaquetojs`: zero-overhead representation-opaque Rust-to-Rust carrier
        /// through a `JsValue` (JS must never inspect its internal representation).
        OpaqueToJs => "opaquetojs",
        /// `mires.host.opaquefromjs`: zero-overhead representation-opaque `JsValue`-to-`ManuallyDrop<T>`
        /// recovery paired with [`OpaqueToJs`](Self::OpaqueToJs).
        OpaqueFromJs => "opaquefromjs",

        // Module-level initialization and dynamic chunk loading
        /// `mires.host.init`: hoist a zero-capture initializer to an eager module-level `const`.
        Init => "init",
        /// `mires.host.once`: hoist a zero-capture initializer to a lazy module-level cell.
        Once => "once",
        /// `mires.host.importchunk`: emit a typed dynamic `import("./<chunk>.<ext>")`.
        ImportChunk => "importchunk",
        /// `mires.host.nomemo`: compile-time memoization opt-out marker (lowers to a no-op).
        NoMemo => "nomemo",
    },
    map: [New, Len, Clear, Has, Set, Del, TryGet, TryGetMut, Keys, Values],
}

impl HostIntrinsic {
    /// Decodes a full `mires.host.*` or `mires.map.*` `link_section` name.
    #[must_use]
    pub fn from_section(section: &str) -> Option<Self> {
        if let Some(marker) = section.strip_prefix(HOST_PREFIX) {
            Self::from_host_marker(marker)
        } else {
            MapIntrinsic::from_section(section).map(Self::Map)
        }
    }

    /// Returns `true` for async future-driver markers (`spawn`, `futurepromise`).
    #[must_use]
    pub const fn is_async_driver(self) -> bool {
        matches!(self, Self::Spawn | Self::FuturePromise)
    }

    /// Returns `true` for GC-managed `HostBox<T>` cell markers (`box*`).
    #[must_use]
    pub const fn is_host_box(self) -> bool {
        matches!(
            self,
            Self::BoxNew
                | Self::BoxRef
                | Self::BoxMut
                | Self::BoxVal
                | Self::BoxTake
                | Self::BoxDrop
                | Self::BoxAlive
                | Self::RawToJs
                | Self::RawFromJs
                | Self::OpaqueToJs
                | Self::OpaqueFromJs
        )
    }

    /// Returns `true` for module-level constant hoisting and dynamic chunk-loading markers
    /// (`init`, `once`, `importchunk`).
    #[must_use]
    pub const fn is_module_op(self) -> bool {
        matches!(self, Self::Init | Self::Once | Self::ImportChunk)
    }

    /// Returns `true` for `mires.map.*` collection markers.
    #[must_use]
    pub const fn is_map(self) -> bool {
        matches!(self, Self::Map(_))
    }
}

impl From<MapIntrinsic> for HostIntrinsic {
    fn from(map: MapIntrinsic) -> Self {
        Self::Map(map)
    }
}

impl fmt::Display for HostIntrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.section_name())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn round_trip_and_injectivity_for_every_host_intrinsic() {
        let mut seen_sections = BTreeSet::new();
        let mut seen_variants = BTreeSet::new();

        for &intrinsic in HostIntrinsic::ALL {
            assert!(
                seen_variants.insert(intrinsic),
                "duplicate variant in HostIntrinsic::ALL: {intrinsic:?}"
            );

            let section = intrinsic.section_name();
            assert!(
                seen_sections.insert(section),
                "duplicate section_name `{section}` for {intrinsic:?}"
            );
            assert_eq!(
                HostIntrinsic::from_section(section),
                Some(intrinsic),
                "round-trip failed for `{section}`"
            );
            assert_eq!(intrinsic.to_string(), section);

            let prefix = if intrinsic.is_map() {
                MAP_PREFIX
            } else {
                HOST_PREFIX
            };
            assert_eq!(
                section,
                format!("{prefix}{}", intrinsic.marker_name()),
                "prefix/marker mismatch for {intrinsic:?}"
            );

            match intrinsic {
                HostIntrinsic::Map(map) => {
                    assert_eq!(MapIntrinsic::from_marker(map.marker_name()), Some(map));
                    assert_eq!(MapIntrinsic::from_section(section), Some(map));
                    assert_eq!(map.to_string(), section);
                    assert_eq!(HostIntrinsic::from(map), intrinsic);
                }
                non_map => {
                    assert_eq!(
                        HostIntrinsic::from_host_marker(non_map.marker_name()),
                        Some(non_map)
                    );
                    assert_eq!(MapIntrinsic::from_section(section), None);
                }
            }
        }

        // Every MapIntrinsic variant appears in both MapIntrinsic::ALL and HostIntrinsic::ALL.
        for &map in MapIntrinsic::ALL {
            assert!(
                seen_variants.contains(&HostIntrinsic::Map(map)),
                "MapIntrinsic::{map:?} missing from HostIntrinsic::ALL"
            );
        }
    }

    #[test]
    fn rejects_unknown_malformed_and_framework_specific_sections() {
        for rejected in [
            "",
            "mires.host.",
            "mires.map.",
            "mires.host.unknown",
            "mires.host.custom",
            "mires.map.unknown",
            "mires.ext.3.gng.-.0",
            "mires.js.1.0.1",
            "mires.export.v1",
            "undefined",
            "new",
            // Framework-specific markers are intentionally excluded from core HostIntrinsic.
            "mires.host.ssresc",
            "mires.host.ssrjoin",
            "mires.host.rawpack",
            "mires.host.rawunpack",
            // Wrong prefix for a valid suffix.
            "mires.map.undefined",
            "mires.host.try_get",
        ] {
            assert_eq!(
                HostIntrinsic::from_section(rejected),
                None,
                "unexpectedly accepted `{rejected}`"
            );
        }
    }

    #[test]
    fn classification_predicates_match_expected_groups() {
        let async_drivers: Vec<_> = HostIntrinsic::ALL
            .iter()
            .copied()
            .filter(|h| h.is_async_driver())
            .collect();
        assert_eq!(
            async_drivers,
            [HostIntrinsic::Spawn, HostIntrinsic::FuturePromise]
        );

        let host_boxes: Vec<_> = HostIntrinsic::ALL
            .iter()
            .copied()
            .filter(|h| h.is_host_box())
            .collect();
        assert_eq!(
            host_boxes,
            [
                HostIntrinsic::BoxNew,
                HostIntrinsic::BoxRef,
                HostIntrinsic::BoxMut,
                HostIntrinsic::BoxVal,
                HostIntrinsic::BoxTake,
                HostIntrinsic::BoxDrop,
                HostIntrinsic::BoxAlive,
                HostIntrinsic::RawToJs,
                HostIntrinsic::RawFromJs,
                HostIntrinsic::OpaqueToJs,
                HostIntrinsic::OpaqueFromJs,
            ]
        );

        let module_ops: Vec<_> = HostIntrinsic::ALL
            .iter()
            .copied()
            .filter(|h| h.is_module_op())
            .collect();
        assert_eq!(
            module_ops,
            [
                HostIntrinsic::Init,
                HostIntrinsic::Once,
                HostIntrinsic::ImportChunk,
            ]
        );

        let maps: Vec<_> = HostIntrinsic::ALL
            .iter()
            .copied()
            .filter(|h| h.is_map())
            .collect();
        assert_eq!(maps.len(), MapIntrinsic::ALL.len());
    }
}
