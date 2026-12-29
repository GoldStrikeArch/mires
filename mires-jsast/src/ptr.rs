//! The shape of a JavaScript pointer value: the field names and the constructors that build one.
//!
//! The rustc-free half of the backend's `ptr.rs` — the part that only builds JavaScript. Every
//! reader and writer that has to consult a `tcx` layout stays there; what lives here is the record
//! shape itself, which the link-time lowerings in `mires-link` also have to build.

use std::fmt;

use crate::jsast::{self, Expr};

/// Canonical `$`-prefixed property tag on JavaScript pointer, slice, trait-object, field-backtrack,
/// and `HostBox` records shared between the compiler and `runtime/shim.js`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PtrProp {
    /// `"$b"`: buffer half of a slot (or borrow counter on a `HostBox` cell).
    Buf,
    /// `"$o"`: offset half of a slot, counted in units of the pointee type.
    Off,
    /// `"$s"`: element size a scaled slot's byte offset is measured against.
    Scale,
    /// `"$w"`: element count a window slot spans.
    Window,
    /// `"$l"`: length of a fat slice pointer.
    Len,
    /// `"$p"`: data half of a fat trait object pointer.
    Ptr,
    /// `"$m"`: vtable half of a fat trait object pointer.
    Meta,
    /// `"$f"`: marker on an owned indirect struct/tuple/enum field slot (`$f: 1`).
    FieldOwned,
    /// `"$pr"`: parent slot provenance carried by a zero-offset prefix projection (`__rt.prefix`).
    Provenance,
    /// `"$es"`: erased-pointer element size carried by `__rt.erase`.
    ElemSize,
    /// `"$sk"`: erased-pointer scalar kind tag carried by `__rt.erase`.
    ScalarKind,
    /// `"$pv"`: original prefix-projected slot preserved across byte scaling/offsetting/erasure.
    PrefixView,
    /// `"$ps"`: parent aggregate stride/size carried alongside [`Self::Provenance`].
    PrefixStride,
    /// `"$po"`: original byte offset paired with [`Self::PrefixView`].
    PrefixOff,
    /// `"$fp"`: parent aggregate object carried by field-backtracking pointers
    /// (`_extract_field_back` / `unproject_field`).
    FieldParent,
    /// `"$fk"`: field property key paired with [`Self::FieldParent`] in field-backtracking
    /// pointers.
    FieldKey,
    /// `"$bo"`: signed byte offset paired with [`Self::FieldParent`] and [`Self::FieldKey`].
    ByteOff,
    /// `"$se"`: single-element split-block wrapper tag used by `read_array` / `write_array`.
    SplitElem,
    /// `"$v"`: stored value slot on a `HostBox` cell (`box_new` / `box_val` / `box_take`).
    BoxVal,
    /// `"$d"`: drop-callback slot on a `HostBox` cell (`box_new` / `box_take` / `box_drop`).
    BoxDrop,
    /// `"$rc"`: strong reference count on a GC-native `Rc`/`Arc`/`Weak` cell.
    RcStrong,
    /// `"$wc"`: weak reference count on a GC-native `Rc`/`Arc`/`Weak` cell.
    RcWeak,
    /// `"$rp"`: cached stable raw-pointer slot on a GC-native `Rc`/`Arc`/`Weak` cell.
    RcRawPtr,
    /// `"$tp"`: tombstoned unsized payload or ZST address token on a GC-native `Rc`/`Arc`/`Weak` cell.
    RcTombstone,
    /// `"$u"`: uninitialized object-shell factory carrier on a non-zeroable `_retype` / `t_alloc_z` `mk` object.
    UninitFactory,
}

impl PtrProp {
    /// Every canonical [`PtrProp`] tag in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Buf,
        Self::Off,
        Self::Scale,
        Self::Window,
        Self::Len,
        Self::Ptr,
        Self::Meta,
        Self::FieldOwned,
        Self::Provenance,
        Self::ElemSize,
        Self::ScalarKind,
        Self::PrefixView,
        Self::PrefixStride,
        Self::PrefixOff,
        Self::FieldParent,
        Self::FieldKey,
        Self::ByteOff,
        Self::SplitElem,
        Self::BoxVal,
        Self::BoxDrop,
        Self::RcStrong,
        Self::RcWeak,
        Self::RcRawPtr,
        Self::RcTombstone,
        Self::UninitFactory,
    ];

    /// Returns the JavaScript property name for this tag (e.g. `"$b"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Buf => "$b",
            Self::Off => "$o",
            Self::Scale => "$s",
            Self::Window => "$w",
            Self::Len => "$l",
            Self::Ptr => "$p",
            Self::Meta => "$m",
            Self::FieldOwned => "$f",
            Self::Provenance => "$pr",
            Self::ElemSize => "$es",
            Self::ScalarKind => "$sk",
            Self::PrefixView => "$pv",
            Self::PrefixStride => "$ps",
            Self::PrefixOff => "$po",
            Self::FieldParent => "$fp",
            Self::FieldKey => "$fk",
            Self::ByteOff => "$bo",
            Self::SplitElem => "$se",
            Self::BoxVal => "$v",
            Self::BoxDrop => "$d",
            Self::RcStrong => "$rc",
            Self::RcWeak => "$wc",
            Self::RcRawPtr => "$rp",
            Self::RcTombstone => "$tp",
            Self::UninitFactory => "$u",
        }
    }

    /// Decodes a JavaScript property name into its canonical [`PtrProp`], if recognized.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "$b" => Self::Buf,
            "$o" => Self::Off,
            "$s" => Self::Scale,
            "$w" => Self::Window,
            "$l" => Self::Len,
            "$p" => Self::Ptr,
            "$m" => Self::Meta,
            "$f" => Self::FieldOwned,
            "$pr" => Self::Provenance,
            "$es" => Self::ElemSize,
            "$sk" => Self::ScalarKind,
            "$pv" => Self::PrefixView,
            "$ps" => Self::PrefixStride,
            "$po" => Self::PrefixOff,
            "$fp" => Self::FieldParent,
            "$fk" => Self::FieldKey,
            "$bo" => Self::ByteOff,
            "$se" => Self::SplitElem,
            "$v" => Self::BoxVal,
            "$d" => Self::BoxDrop,
            "$rc" => Self::RcStrong,
            "$wc" => Self::RcWeak,
            "$rp" => Self::RcRawPtr,
            "$tp" => Self::RcTombstone,
            "$u" => Self::UninitFactory,
            _ => return None,
        })
    }
}

impl AsRef<str> for PtrProp {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for PtrProp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The buffer half of a slot (`"$b"`).
pub const BUF: &str = PtrProp::Buf.as_str();
/// The offset half of a slot, counted in units of the pointee type (`"$o"`).
pub const OFF: &str = PtrProp::Off.as_str();
/// The element size a scaled slot's byte offset is measured against (`"$s"`).
pub const SCALE: &str = PtrProp::Scale.as_str();
/// The element count a window slot spans (`"$w"`).
pub const WINDOW: &str = PtrProp::Window.as_str();
/// The length of a fat slice pointer (`"$l"`).
pub const LEN: &str = PtrProp::Len.as_str();
/// The data half of a fat trait object pointer (`"$p"`).
pub const PTR: &str = PtrProp::Ptr.as_str();
/// The vtable half of a fat trait object pointer (`"$m"`).
pub const META: &str = PtrProp::Meta.as_str();
/// Marker on a struct/tuple/enum field slot whose pointee is an owned indirect aggregate (not a
/// reference field), allowing `ptr_eq` and `addr` to reconcile `&raw const s.field` with
/// `&s.field as *const Field` (`__rt.box(s.field)`) while keeping the slot live across overwrites
/// (`"$f"`).
pub const FIELD_OWNED: &str = PtrProp::FieldOwned.as_str();

// ---------------------------------------------------------------------------------------------
// Building and taking apart the records
// ---------------------------------------------------------------------------------------------

/// `object.<prop>` for a canonical [`PtrProp`].
pub fn prop(object: Expr, prop: PtrProp) -> Expr {
    jsast::member(object, prop.as_str())
}

/// `{ $b, $o }`: a pointer to `$b[$o]`.
pub fn slot(buf: Expr, off: Expr) -> Expr {
    jsast::object_of(vec![(BUF, buf), (OFF, off)])
}

/// `{ $b, $o, $f: 1 }`: a raw pointer to an owned indirect struct/tuple/enum field `$b[$o]`.
pub fn owned_field_slot(buf: Expr, off: Expr) -> Expr {
    jsast::object_of(vec![(BUF, buf), (OFF, off), (FIELD_OWNED, jsast::num(1))])
}

/// `{ $b, $o, $s }`: a byte offset view of a buffer whose elements are `scale` bytes wide.
///
/// This is what `p as *const u8` produces for a pointee larger than a byte. `$o` is a *byte*
/// offset, so the element it names is `$b[$o / $s]` and only an offset that is a multiple of
/// `$s` names one at all. A scaled slot is not dereferenceable: it is meant to be offset and then
/// cast back, which is what the `__rt.unscale` helper does.
pub fn scaled_slot(buf: Expr, off: Expr, scale: u64) -> Expr {
    jsast::object_of(vec![
        (BUF, buf),
        (OFF, off),
        (SCALE, jsast::num(scale as f64)),
    ])
}

/// `{ $b, $o, $w }`: a pointer to the `width` elements starting at `$b[$o]`.
///
/// This is what `p as *const [E; N]` produces. The window is how a pointer to an array of
/// elements stays inside the buffer those elements live in, rather than copying them out.
pub fn window_slot(buf: Expr, off: Expr, width: u64) -> Expr {
    jsast::object_of(vec![
        (BUF, buf),
        (OFF, off),
        (WINDOW, jsast::num(width as f64)),
    ])
}

/// `{ $b, $o, $l }`: a fat pointer to `$l` elements starting at `$b[$o]`.
pub fn fat_slice(buf: Expr, off: Expr, len: Expr) -> Expr {
    jsast::object_of(vec![(BUF, buf), (OFF, off), (LEN, len)])
}

/// `{ $p, $m }`: a fat pointer to a trait object.
pub fn fat_dyn(data: Expr, meta: Expr) -> Expr {
    jsast::object_of(vec![(PTR, data), (META, meta)])
}

/// `p.$b`.
pub fn slot_buf(pointer: Expr) -> Expr {
    prop(pointer, PtrProp::Buf)
}

/// `p.$o`.
pub fn slot_off(pointer: Expr) -> Expr {
    prop(pointer, PtrProp::Off)
}

/// `p.$s`, the element size a scaled slot's offset is measured against.
pub fn slot_scale(pointer: Expr) -> Expr {
    prop(pointer, PtrProp::Scale)
}

/// `p.$w`, the element count a window slot spans.
pub fn slot_window(pointer: Expr) -> Expr {
    prop(pointer, PtrProp::Window)
}

/// `p.$l`, the length of a fat slice pointer.
pub fn slot_len(pointer: Expr) -> Expr {
    prop(pointer, PtrProp::Len)
}

/// `p.$b[p.$o]`: the place a slot points at, as a readable JavaScript expression.
///
/// `pointer` is evaluated twice, so a caller holding anything but a local or a field hoists it
/// into a temporary first (the producer's `FnCx::temp`).
pub fn slot_element(pointer: Expr) -> Expr {
    jsast::index(slot_buf(pointer.clone()), slot_off(pointer))
}

/// `p.$b[p.$o]`: the place a slot points at, as a typed JavaScript assignment target.
///
/// `pointer` is evaluated twice, so a caller holding anything but a local or a field hoists it
/// into a temporary first.
pub fn slot_element_target(pointer: Expr) -> jsast::AssignTarget {
    jsast::AssignTarget::index(slot_buf(pointer.clone()), slot_off(pointer))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn ptr_prop_all_is_unique_dollar_prefixed_and_round_trips() {
        let mut seen_variants = BTreeSet::new();
        let mut seen_tags = BTreeSet::new();
        for &prop in PtrProp::ALL {
            assert!(
                seen_variants.insert(prop),
                "duplicate PtrProp variant: {prop:?}"
            );
            let tag = prop.as_str();
            assert!(
                tag.starts_with('$') && tag.len() >= 2,
                "invalid PtrProp tag `{tag}` for {prop:?}"
            );
            assert!(
                seen_tags.insert(tag),
                "duplicate PtrProp tag `{tag}` for {prop:?}"
            );
            assert_eq!(PtrProp::from_name(tag), Some(prop));
            assert_eq!(prop.to_string(), tag);
            assert_eq!(prop.as_ref(), tag);
        }
        assert_eq!(PtrProp::from_name(""), None);
        assert_eq!(PtrProp::from_name("buf"), None);
        assert_eq!(BUF, PtrProp::Buf.as_str());
        assert_eq!(OFF, PtrProp::Off.as_str());
        assert_eq!(SCALE, PtrProp::Scale.as_str());
        assert_eq!(WINDOW, PtrProp::Window.as_str());
        assert_eq!(LEN, PtrProp::Len.as_str());
        assert_eq!(PTR, PtrProp::Ptr.as_str());
        assert_eq!(META, PtrProp::Meta.as_str());
        assert_eq!(FIELD_OWNED, PtrProp::FieldOwned.as_str());
    }
}
