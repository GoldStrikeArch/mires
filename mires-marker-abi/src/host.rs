//! Canonical typed vocabulary for `rcgjs.host.*` and `rcgjs.map.*` marker `link_section`s.
//!
//! This module is the single source of truth for the marker section names shared across
//! `mires-js`, the rustc backend (`backend`), `rcgjs-object`, and `jsc-link`. Defining every
//! recognized host and collection intrinsic in one zero-dependency enum eliminates scattered
//! stringly-typed `strip_prefix("rcgjs.host.")` / `strip_prefix("rcgjs.map.")` dispatch tables
//! and lets downstream compiler passes match exhaustively.
//!
//! Framework-specific markers (such as React SSR or component props markers) are intentionally
//! excluded so the core compiler ABI stays framework-agnostic; unrecognized sections yield `None`
//! from [`HostIntrinsic::from_section`].

use std::fmt;

/// The `link_section` prefix carried by every core host intrinsic marker.
pub const HOST_PREFIX: &str = "rcgjs.host.";

/// The `link_section` prefix carried by every `mires-js` host `Map` collection marker.
pub const MAP_PREFIX: &str = "rcgjs.map.";

macro_rules! define_map_intrinsics {
    ($( $(#[$meta:meta])* $variant:ident => $suffix:literal ),* $(,)?) => {
        /// Canonical identity of a `rcgjs.map.*` host JavaScript `Map` collection intrinsic.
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
                    $( Self::$variant => concat!("rcgjs.map.", $suffix), )*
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

            /// Decodes a full `rcgjs.map.*` `link_section` name.
            #[must_use]
            pub fn from_section(section: &str) -> Option<Self> {
                section.strip_prefix(MAP_PREFIX).and_then(Self::from_marker)
            }
        }
    };
}

define_map_intrinsics! {
    /// `rcgjs.map.new`: allocate a fresh host `new Map()`.
    New => "new",
    /// `rcgjs.map.len`: read `map.size`.
    Len => "len",
    /// `rcgjs.map.clear`: clear all entries (`map.clear()`).
    Clear => "clear",
    /// `rcgjs.map.has`: test key membership (`map.has(key)`).
    Has => "has",
    /// `rcgjs.map.set`: insert or overwrite an entry (`map.set(key, value)`).
    Set => "set",
    /// `rcgjs.map.del`: delete a key (`map.delete(key)`).
    Del => "del",
    /// `rcgjs.map.get`: unchecked shared entry lookup (`map.get(key)`).
    Get => "get",
    /// `rcgjs.map.getmut`: unchecked mutable entry lookup (`map.get(key)`).
    GetMut => "getmut",
    /// `rcgjs.map.try_get`: checked shared entry lookup returning `Option<&V>`.
    TryGet => "try_get",
    /// `rcgjs.map.try_getmut`: checked mutable entry lookup returning `Option<&mut V>`.
    TryGetMut => "try_getmut",
    /// `rcgjs.map.keys`: snapshot `[...map.keys()]`.
    Keys => "keys",
    /// `rcgjs.map.values`: snapshot `[...map.values()]`.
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
        /// Canonical identity of a `rcgjs.host.*` or `rcgjs.map.*` compiler-lowered intrinsic
        /// marker.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum HostIntrinsic {
            $( $(#[$meta])* $variant, )*
            /// A `rcgjs.map.*` host JavaScript `Map` collection intrinsic.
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
                    $( Self::$variant => concat!("rcgjs.host.", $suffix), )*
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

            /// Decodes a short `rcgjs.host.*` marker suffix (with [`HOST_PREFIX`] already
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
        /// `rcgjs.host.undefined`: JavaScript `undefined`.
        Undefined => "undefined",
        /// `rcgjs.host.null`: JavaScript `null`.
        Null => "null",
        /// `rcgjs.host.isundefined`: `x === undefined`.
        IsUndefined => "isundefined",
        /// `rcgjs.host.isnull`: `x === null`.
        IsNull => "isnull",
        /// `rcgjs.host.truthy`: `!!x`.
        Truthy => "truthy",
        /// `rcgjs.host.stricteq`: `a === b`.
        StrictEq => "stricteq",
        /// `rcgjs.host.add`: JavaScript `+` operator (`__rt.host_add(a, b)`).
        Add => "add",
        /// `rcgjs.host.isboolean`: `typeof x === "boolean"`.
        IsBoolean => "isboolean",
        /// `rcgjs.host.isnumber`: `typeof x === "number"`.
        IsNumber => "isnumber",
        /// `rcgjs.host.isbigint`: `typeof x === "bigint"`.
        IsBigInt => "isbigint",
        /// `rcgjs.host.isstring`: `typeof x === "string"`.
        IsString => "isstring",
        /// `rcgjs.host.isfunction`: `typeof x === "function"`.
        IsFunction => "isfunction",
        /// `rcgjs.host.isobject`: `x !== null && typeof x === "object"`.
        IsObject => "isobject",
        /// `rcgjs.host.iserror`: host `Error` predicate (`__rt.host_is_error(x)`).
        IsError => "iserror",
        /// `rcgjs.host.isinteger`: `Number.isInteger(x)`.
        IsInteger => "isinteger",
        /// `rcgjs.host.bigintrange`: inclusive `BigInt` range test `x >= lo && x <= hi`.
        BigIntRange => "bigintrange",
        /// `rcgjs.host.erase`: zero-cost type erasure to `JsValue`.
        Erase => "erase",

        // Boundary reads, dynamic calls, exceptions, and aborts
        /// `rcgjs.host.read`: typed boundary read (including `f32` rounding).
        Read => "read",
        /// `rcgjs.host.badread`: throw a `TypeError` for a mismatched host representation.
        BadRead => "badread",
        /// `rcgjs.host.invoke`: `Reflect.apply(fn, receiver, args)`.
        Invoke => "invoke",
        /// `rcgjs.host.construct`: `Reflect.construct(ctor, args)`.
        Construct => "construct",
        /// `rcgjs.host.try`: run a Rust closure inside a JavaScript `try`/`catch`.
        Try => "try",
        /// `rcgjs.host.throw`: throw a `JsValue` as a JavaScript exception.
        Throw => "throw",
        /// `rcgjs.host.abort`: terminate execution with a registered compiler abort.
        Abort => "abort",

        // Byte array and base64url crossings
        /// `rcgjs.host.u8arrayfrombytes`: copy a Rust byte slice into a fresh `Uint8Array`.
        Uint8ArrayFromBytes => "u8arrayfrombytes",
        /// `rcgjs.host.u8arraylength`: read a `Uint8Array`'s internal byte length.
        Uint8ArrayLength => "u8arraylength",
        /// `rcgjs.host.u8arrayintobytes`: copy a `Uint8Array`'s bytes into a Rust byte slice.
        Uint8ArrayIntoBytes => "u8arrayintobytes",
        /// `rcgjs.host.base64url`: encode bytes as unpadded base64url via runtime helper.
        Base64Url => "base64url",
        /// `rcgjs.host.base64urlnative`: encode a `Uint8Array` via native `toBase64`.
        Base64UrlNative => "base64urlnative",
        /// `rcgjs.host.base64urlsupported`: feature-detect `Uint8Array.prototype.toBase64`.
        Base64UrlSupported => "base64urlsupported",

        // Object, array, property, and Vec-to-Array structural operations
        /// `rcgjs.host.objlit`: construct a plain JavaScript object literal `{ k: v, ... }`.
        ObjLit => "objlit",
        /// `rcgjs.host.arrlit`: construct a JavaScript array literal `[v0, v1, ...]`.
        ArrLit => "arrlit",
        /// `rcgjs.host.slotget`: read `arr[idx]`.
        SlotGet => "slotget",
        /// `rcgjs.host.slotset`: write `arr[idx] = val`.
        SlotSet => "slotset",
        /// `rcgjs.host.propget`: read `obj.key` or `obj[key]`.
        PropGet => "propget",
        /// `rcgjs.host.propset`: write `obj.key = val` or `obj[key] = val`.
        PropSet => "propset",
        /// `rcgjs.host.vecarr`: zero-copy `NativeVec<T>`-to-JS-Array conversion.
        VecArr => "vecarr",

        // Rust-to-JS callbacks
        /// `rcgjs.host.callback0`: wrap a 0-arg `Fn` closure as a JS function.
        Callback0 => "callback0",
        /// `rcgjs.host.callback1`: wrap a 1-arg `Fn` closure as a JS function.
        Callback1 => "callback1",
        /// `rcgjs.host.callback2`: wrap a 2-arg `Fn` closure as a JS function.
        Callback2 => "callback2",
        /// `rcgjs.host.callback3`: wrap a 3-arg `Fn` closure as a JS function.
        Callback3 => "callback3",
        /// `rcgjs.host.callback4`: wrap a 4-arg `Fn` closure as a JS function.
        Callback4 => "callback4",
        /// `rcgjs.host.callbackmut`: wrap an `FnMut` closure with re-entrancy guard.
        CallbackMut => "callbackmut",
        /// `rcgjs.host.callbackonce`: wrap an `FnOnce` closure with drop-on-call/GC semantics.
        CallbackOnce => "callbackonce",
        /// `rcgjs.host.callbackdisposable`: wrap a closure returning a disposable JS handle.
        CallbackDisposable => "callbackdisposable",
        /// `rcgjs.host.callbackscoped`: scoped borrowed `Fn` callback.
        CallbackScoped => "callbackscoped",
        /// `rcgjs.host.callbackscopedmut`: scoped borrowed `FnMut` callback.
        CallbackScopedMut => "callbackscopedmut",
        /// `rcgjs.host.callbackscopedonce`: scoped borrowed `FnOnce` callback.
        CallbackScopedOnce => "callbackscopedonce",

        // Async runtime, promises, wakers, and future drivers
        /// `rcgjs.host.localwaker`: construct a local task waker wrapping a closure.
        LocalWaker => "localwaker",
        /// `rcgjs.host.microtask`: schedule a closure via `queueMicrotask`.
        Microtask => "microtask",
        /// `rcgjs.host.settled`: attach a settlement handler to a promise/thenable.
        Settled => "settled",
        /// `rcgjs.host.promise`: construct `new Promise(executor)`.
        Promise => "promise",
        /// `rcgjs.host.task`: construct a host executor task handle.
        Task => "task",
        /// `rcgjs.host.spawn`: spawn a Rust `Future` onto the host microtask queue.
        Spawn => "spawn",
        /// `rcgjs.host.spawnscoped`: spawn a cancellable scoped Rust `Future`.
        SpawnScoped => "spawnscoped",
        /// `rcgjs.host.futurepromise`: drive a Rust `Future` into a `JsPromise`.
        FuturePromise => "futurepromise",
        /// `rcgjs.host.futurenativepromise`: drive a Rust `Future` into a native JS `Promise`.
        FutureNativePromise => "futurenativepromise",

        // GC-managed `HostBox<T>` cells
        /// `rcgjs.host.boxnew`: allocate a GC-managed `HostBox<T>` cell.
        BoxNew => "boxnew",
        /// `rcgjs.host.boxref`: borrow `&T` inside a `HostBox<T>` cell.
        BoxRef => "boxref",
        /// `rcgjs.host.boxmut`: mutably borrow `&mut T` inside a `HostBox<T>` cell.
        BoxMut => "boxmut",
        /// `rcgjs.host.boxval`: directly read a copyable/native-string `HostBox<T>` value.
        BoxVal => "boxval",
        /// `rcgjs.host.boxtake`: move the value out of a `HostBox<T>` cell as `Option<T>`.
        BoxTake => "boxtake",
        /// `rcgjs.host.boxdrop`: eagerly drop the value inside a `HostBox<T>` cell.
        BoxDrop => "boxdrop",
        /// `rcgjs.host.boxalive`: test whether a `HostBox<T>` cell still holds a live value.
        BoxAlive => "boxalive",
        /// `rcgjs.host.rawtojs`: zero-overhead opaque Rust-value-to-`JsValue` identity carrier.
        RawToJs => "rawtojs",
        /// `rcgjs.host.rawfromjs`: zero-overhead `JsValue`-to-`ManuallyDrop<T>` opaque carrier.
        RawFromJs => "rawfromjs",

        // Module-level initialization and dynamic chunk loading
        /// `rcgjs.host.init`: hoist a zero-capture initializer to an eager module-level `const`.
        Init => "init",
        /// `rcgjs.host.once`: hoist a zero-capture initializer to a lazy module-level cell.
        Once => "once",
        /// `rcgjs.host.importchunk`: emit a typed dynamic `import("./<chunk>.<ext>")`.
        ImportChunk => "importchunk",
    },
    map: [New, Len, Clear, Has, Set, Del, Get, GetMut, TryGet, TryGetMut, Keys, Values],
}

impl HostIntrinsic {
    /// Decodes a full `rcgjs.host.*` or `rcgjs.map.*` `link_section` name.
    #[must_use]
    pub fn from_section(section: &str) -> Option<Self> {
        if let Some(marker) = section.strip_prefix(HOST_PREFIX) {
            Self::from_host_marker(marker)
        } else {
            MapIntrinsic::from_section(section).map(Self::Map)
        }
    }

    /// Returns `true` for async future-driver markers whose safe Rust bodies optimizer modes may
    /// replace (`spawn`, `spawnscoped`, `futurepromise`, `futurenativepromise`).
    #[must_use]
    pub const fn is_async_driver(self) -> bool {
        matches!(
            self,
            Self::Spawn | Self::SpawnScoped | Self::FuturePromise | Self::FutureNativePromise
        )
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
        )
    }

    /// Returns `true` for module-level constant hoisting and dynamic chunk-loading markers
    /// (`init`, `once`, `importchunk`).
    #[must_use]
    pub const fn is_module_op(self) -> bool {
        matches!(self, Self::Init | Self::Once | Self::ImportChunk)
    }

    /// Returns `true` for `rcgjs.map.*` collection markers.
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
            "rcgjs.host.",
            "rcgjs.map.",
            "rcgjs.host.unknown",
            "rcgjs.host.custom",
            "rcgjs.map.unknown",
            "rcgjs.ext.3.gng.-.0",
            "rcgjs.js.1.0.1",
            "rcgjs.export.v1",
            "undefined",
            "new",
            // Framework-specific markers are intentionally excluded from core HostIntrinsic.
            "rcgjs.host.ssresc",
            "rcgjs.host.ssrjoin",
            "rcgjs.host.rawpack",
            "rcgjs.host.rawunpack",
            // Wrong prefix for a valid suffix.
            "rcgjs.map.undefined",
            "rcgjs.host.try_get",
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
            [
                HostIntrinsic::Spawn,
                HostIntrinsic::SpawnScoped,
                HostIntrinsic::FuturePromise,
                HostIntrinsic::FutureNativePromise,
            ]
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
