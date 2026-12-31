//! Representation classification (`DirectRepr`, `PtrOptionInfo`), live writeback proxies,
//! POD view arrow combinators, and type fingerprint helpers.

use std::collections::BTreeSet;

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, IntRepr, SpecializedEnumRepr, TypeId, TypeKind,
    TypeTable, VariantIdx, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::shim_call;
use super::super::super::value::{self, is_slot_pointee, size_of};
use super::super::cast_aggregate::has_distinct_indirect_field_shape_at;
use super::super::prop_access;

/// Whether one side is an object-shaped ADT/coroutine and the other is an
/// Array/Tuple/Closure/`PodFlat` (JS array / TypedArray), so equal byte size and `is_indirect`
/// do NOT imply an identical JS container representation.
pub(super) fn is_struct_vs_array_pair(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
) -> bool {
    let is_flat = |ty: TypeId| {
        pod_flat.is_some_and(|pf| pf.contains(table, ty))
            || super::super::super::byte_layout_union::byte_layout_union_size_table(table, ty)
                .is_some()
    };
    let is_obj = |ty: TypeId| {
        !is_flat(ty)
            && matches!(
                value::kind(table, ty),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. } | AdtKind::Union { .. },
                        ..
                    } | TypeKind::Coroutine(_)
                )
            )
    };
    let is_arr = |ty: TypeId| {
        is_flat(ty)
            || matches!(
                value::kind(table, ty),
                Some(
                    TypeKind::Array { .. }
                        | TypeKind::Tuple(_)
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. }
                )
            )
    };
    (is_obj(a) && is_arr(b)) || (is_arr(a) && is_obj(b))
}

/// Direct (`!is_indirect`) JS value representation class used for same-width pointer casts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DirectRepr {
    /// Integer, `char` (`u32`), or fieldless `EnumRepr::Number`.
    Int { signed: bool, bits: u32 },
    /// `bool`: JS `boolean`.
    Bool,
    /// `f32` or `f64`: JS IEEE-754 `number`.
    Float(u32),
    /// Thin raw pointer (`*const T` / `*mut T` where `T` is sized or foreign).
    ThinRawPtr { pointee: TypeId },
    /// Thin reference (`&T` / `&mut T` where `T` is sized or foreign).
    ThinRef { pointee: TypeId },
    /// Function pointer (`fn(...) -> ...`): JS `Function`.
    FnPtr,
    /// Wide pointer (`&[T]`, `*const [T]`, `&str`, `&dyn Trait`, unsized tail).
    WidePtr { ty: TypeId, pointee: TypeId },
    /// Any other direct type (`EnumRepr::Tag`, `IntTag`, `NullNiche`, `SentinelNiche`, `ErrBox`).
    Other,
}

impl DirectRepr {
    pub(super) fn of(table: &TypeTable, ty: TypeId) -> Self {
        let peeled = table.peeled(ty);
        match value::kind(table, peeled) {
            Some(TypeKind::Integer { signed, width }) => Self::Int {
                signed: *signed,
                bits: width.bits(),
            },
            Some(TypeKind::Char) => Self::Int {
                signed: false,
                bits: 32,
            },
            Some(TypeKind::Bool) => Self::Bool,
            Some(TypeKind::Float(width)) => Self::Float(width.bits()),
            Some(TypeKind::FnPtr { .. }) => Self::FnPtr,
            Some(TypeKind::RawPointer { pointee, .. }) => {
                if table
                    .get(table.peeled(*pointee))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
                {
                    Self::ThinRawPtr { pointee: *pointee }
                } else {
                    Self::WidePtr {
                        ty: peeled,
                        pointee: *pointee,
                    }
                }
            }
            Some(TypeKind::Reference { pointee, .. }) => {
                if table
                    .get(table.peeled(*pointee))
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
                {
                    Self::ThinRef { pointee: *pointee }
                } else {
                    Self::WidePtr {
                        ty: peeled,
                        pointee: *pointee,
                    }
                }
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }) => match table.enum_repr(peeled) {
                Some(EnumRepr::Wire(WireEnumRepr::Number { signed, width })) => Self::Int {
                    signed,
                    bits: width.bits(),
                },
                _ => Self::Other,
            },
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum PtrOptionRepr {
    NullNiche,
    SentinelNiche { none_expr: Expr },
    Tagged { none_tag: Expr, some_tag: Expr },
}

pub(super) struct PtrOptionInfo {
    pub(super) some_field_key: Option<String>,
    pub(super) repr: PtrOptionRepr,
    pub(super) payload: DirectRepr,
}

impl PtrOptionInfo {
    pub(super) fn none_expr(&self) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche => jsast::null(),
            PtrOptionRepr::SentinelNiche { none_expr } => none_expr.clone(),
            PtrOptionRepr::Tagged { none_tag, .. } => {
                jsast::object(vec![(value::TAG.to_owned(), none_tag.clone())])
            }
        }
    }

    pub(super) fn some_expr(&self, payload: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => payload,
            PtrOptionRepr::Tagged { some_tag, .. } => {
                let key = self
                    .some_field_key
                    .clone()
                    .expect("tagged PtrOptionInfo carries payload field key");
                jsast::object(vec![
                    (value::TAG.to_owned(), some_tag.clone()),
                    (key, payload),
                ])
            }
        }
    }

    pub(super) fn is_none_cond(&self, v: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche => jsast::binary(BinOp::StrictEq, v, jsast::null()),
            PtrOptionRepr::SentinelNiche { none_expr } => {
                jsast::binary(BinOp::StrictEq, v, none_expr.clone())
            }
            PtrOptionRepr::Tagged { none_tag, .. } => jsast::binary(
                BinOp::StrictEq,
                jsast::member(v, value::TAG),
                none_tag.clone(),
            ),
        }
    }

    pub(super) fn extract_payload(&self, v: Expr) -> Expr {
        match &self.repr {
            PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => v,
            PtrOptionRepr::Tagged { .. } => {
                let key = self
                    .some_field_key
                    .as_deref()
                    .expect("tagged PtrOptionInfo carries payload field key");
                prop_access(v, key)
            }
        }
    }

    /// Guard expression over `$t` ensuring `__rt.overwrite` only writes back once a tagged
    /// `Option` is in a coherent `None` state or a `Some` state with its payload own-property
    /// populated (avoiding half-written `{ TAG: some_tag }` / `{ TAG: none_tag, _0: ... }` states).
    pub(super) fn tagged_writeback_guard(&self) -> Option<Expr> {
        let PtrOptionRepr::Tagged { none_tag, .. } = &self.repr else {
            return None;
        };
        let key = self
            .some_field_key
            .as_deref()
            .expect("tagged PtrOptionInfo carries payload field key");
        let t = jsast::id("$t");
        let is_none = jsast::binary(
            BinOp::StrictEq,
            jsast::member(t.clone(), value::TAG),
            none_tag.clone(),
        );
        let has_own = jsast::method_call(
            jsast::member(
                jsast::member(jsast::id("Object"), "prototype"),
                "hasOwnProperty",
            ),
            "call",
            vec![t.clone(), jsast::string(key)],
        );
        let has_payload = jsast::binary(
            BinOp::And,
            has_own,
            jsast::binary(BinOp::StrictNe, prop_access(t, key), jsast::undefined()),
        );
        Some(jsast::binary(BinOp::Or, is_none, has_payload))
    }

    pub(super) fn wrap_read_arrow_if_tagged(&self, body: Expr) -> Expr {
        let Some(guard) = self.tagged_writeback_guard() else {
            return undef_guarded_expr_arrow(body);
        };
        let v = jsast::id("$v");
        let wb = jsast::id("$wb");
        let o = jsast::id("$o");
        let proxied = live_writeback_proxy_with_action(
            o,
            Some(guard),
            jsast::call(wb, vec![jsast::id("$t")]),
            false,
        );
        let stmts = vec![
            jsast::if_(
                jsast::binary(BinOp::StrictEq, v, jsast::undefined()),
                vec![jsast::ret(jsast::undefined())],
            ),
            jsast::const_("$o", body),
            jsast::ret(proxied),
        ];
        jsast::arrow_block(vec!["$v".to_owned(), "$wb".to_owned()], stmts)
    }
}

pub(super) fn other_is_none_cond(other: DirectRepr, v: Expr) -> Expr {
    if matches!(other, DirectRepr::Float(32)) {
        // Distinguish `+0.0f32` (all-zero bits -> `None`) from `-0.0f32` (`0x8000_0000` -> `Some`).
        jsast::method_call(jsast::id("Object"), "is", vec![v, jsast::num(0)])
    } else {
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, v.clone(), jsast::num(0)),
            jsast::binary(BinOp::StrictEq, v, jsast::null()),
        )
    }
}

/// Wraps an indirect JS object or array expression `$o` in a live write-back `Proxy` that
/// invokes `on_write_expr` (e.g. `$wb($t)` or `$cb()`) whenever a property is mutated or deleted.
pub(in super::super) fn live_writeback_proxy_with_action(
    target: Expr,
    guard_over_t: Option<Expr>,
    on_write_expr: Expr,
    is_array: bool,
) -> Expr {
    let t = jsast::id("$t");
    let k = jsast::id("$k");
    let x = jsast::id("$x");
    let write_stmt = if is_array {
        jsast::expr_stmt(jsast::assign(
            jsast::AssignTarget::index(t.clone(), k.clone()),
            x,
        ))
    } else {
        jsast::expr_stmt(jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![
                t.clone(),
                k.clone(),
                jsast::object(vec![
                    ("value".to_owned(), x),
                    ("writable".to_owned(), Expr::Bool(true)),
                    ("enumerable".to_owned(), Expr::Bool(true)),
                    ("configurable".to_owned(), Expr::Bool(true)),
                ]),
            ],
        ))
    };
    let effective_guard = if is_array {
        let not_len = jsast::binary(BinOp::StrictNe, k.clone(), jsast::string("length"));
        Some(match guard_over_t.clone() {
            Some(g) => jsast::binary(BinOp::And, not_len, g),
            None => not_len,
        })
    } else {
        guard_over_t.clone()
    };
    let notify_set = match effective_guard {
        Some(cond) => jsast::if_(cond, vec![jsast::expr_stmt(on_write_expr.clone())]),
        None => jsast::expr_stmt(on_write_expr.clone()),
    };
    let notify_del = match guard_over_t {
        Some(cond) => jsast::if_(cond, vec![jsast::expr_stmt(on_write_expr)]),
        None => jsast::expr_stmt(on_write_expr),
    };
    let set_fn = jsast::arrow_block(
        vec!["$t".to_owned(), "$k".to_owned(), "$x".to_owned()],
        vec![write_stmt, notify_set, jsast::ret(Expr::Bool(true))],
    );
    let del_fn = jsast::arrow_block(
        vec!["$t".to_owned(), "$k".to_owned()],
        vec![
            jsast::expr_stmt(jsast::method_call(
                jsast::id("Reflect"),
                "deleteProperty",
                vec![t, k],
            )),
            notify_del,
            jsast::ret(Expr::Bool(true)),
        ],
    );
    jsast::new(
        jsast::id("Proxy"),
        vec![
            target,
            jsast::object(vec![
                ("set".to_owned(), set_fn),
                ("deleteProperty".to_owned(), del_fn),
            ]),
        ],
    )
}

/// Wraps a 1-arg `pod_transmute_arrow` into a 2-arg `($v, $wb)` `pod_view` read arrow whose
/// returned indirect object/array propagates `&mut *p` mutations back through `$wb`.
pub(in super::super) fn wrap_read_arrow_live_writeback(read_arrow: Expr, is_array: bool) -> Expr {
    let v = jsast::id("$v");
    let wb = jsast::id("$wb");
    let o = jsast::id("$o");
    let call_read = jsast::call(read_arrow, vec![v.clone()]);
    let is_obj = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, o.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, o.clone()),
                jsast::string("object"),
            ),
        ),
        jsast::unary(
            UnOp::Not,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![o.clone()]),
        ),
    );
    let proxied = live_writeback_proxy_with_action(
        o.clone(),
        None,
        jsast::call(wb, vec![jsast::id("$t")]),
        is_array,
    );
    let stmts = vec![
        jsast::if_(
            jsast::binary(BinOp::StrictEq, v, jsast::undefined()),
            vec![jsast::ret(jsast::undefined())],
        ),
        jsast::const_("$o", call_read),
        jsast::ret(jsast::cond(is_obj, proxied, o)),
    ];
    jsast::arrow_block(vec!["$v".to_owned(), "$wb".to_owned()], stmts)
}

/// Whether two direct (`!is_indirect`) types have distinct JS value representations and therefore
/// cannot share an identity pointer cast when nested inside equal-size indirect structs, tuples,
/// closures, arrays, or enums.
pub(super) fn direct_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    direct_reprs_differ_at(table, interns, pod_flat, a, b, 0, &mut visited)
}

pub(in super::super) fn direct_reprs_differ_at(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let a = table.peeled(a);
    let b = table.peeled(b);
    if a == b || (table.is_zst(a) && table.is_zst(b)) {
        return false;
    }
    if depth > 32 {
        return true;
    }
    let ra = DirectRepr::of(table, a);
    let rb = DirectRepr::of(table, b);
    match (ra, rb) {
        (DirectRepr::Other, DirectRepr::Other) => {
            direct_enum_reprs_differ_at(table, interns, pod_flat, a, b, depth, visited)
        }
        _ => direct_repr_pair_differs(table, interns, pod_flat, ra, rb, depth, visited),
    }
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum FieldShapeKey {
    Name(String),
    Index(u32),
}

fn field_shape_key(interns: &Interns, key: FieldKey) -> Option<FieldShapeKey> {
    match key {
        FieldKey::Name(id) => Some(FieldShapeKey::Name(interns.str(id)?.to_owned())),
        FieldKey::Index(idx) => Some(FieldShapeKey::Index(idx)),
        FieldKey::Transparent => None,
    }
}

fn unique_non_zst_variant_field<'a>(
    table: &TypeTable,
    variant: &'a mires_object::jir::types::VariantDescriptor,
) -> Option<(
    mires_object::jir::types::FieldIdx,
    &'a mires_object::jir::types::FieldDescriptor,
)> {
    let mut found = None;
    for (idx, field) in variant.fields.iter_enumerated() {
        if table.is_zst(field.ty) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some((idx, field));
    }
    found
}

fn direct_enum_payload_differs(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    f1: &mires_object::jir::types::FieldDescriptor,
    f2: &mires_object::jir::types::FieldDescriptor,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    if f1.offset != f2.offset {
        return true;
    }
    let (Some(s1), Some(s2)) = (size_of(table, f1.ty), size_of(table, f2.ty)) else {
        return true;
    };
    if s1 == 0 || s1 != s2 {
        return true;
    }
    let p1 = table.peeled(f1.ty);
    let p2 = table.peeled(f2.ty);
    if p1 == p2 {
        return false;
    }
    let ind1 = table.is_indirect(p1);
    if ind1 != table.is_indirect(p2) {
        return true;
    }
    if !ind1 {
        direct_reprs_differ_at(table, interns, pod_flat, p1, p2, depth + 1, visited)
    } else {
        is_struct_vs_array_pair(table, pod_flat, p1, p2)
            || has_distinct_indirect_field_shape_at(
                table,
                interns,
                pod_flat,
                p1,
                p2,
                depth + 1,
                visited,
            )
    }
}

/// Whether two direct (`!is_indirect`) enums classified as `DirectRepr::Other`
/// (`NullNiche`, `SentinelNiche`, `ErrBox`, or fieldless `Tag`/`IntTag`) have distinct JS value
/// representations.
fn direct_enum_reprs_differ_at(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let (
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants: va, .. },
            ..
        }),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants: vb, .. },
            ..
        }),
    ) = (value::kind(table, a), value::kind(table, b))
    else {
        return true;
    };
    let (Some(ra), Some(rb)) = (table.enum_repr(a), table.enum_repr(b)) else {
        return true;
    };
    if !visited.insert((a, b)) {
        return false;
    }
    match (ra, rb) {
        (
            EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                none_variant: n1,
                some_variant: s1,
            }),
            EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                none_variant: n2,
                some_variant: s2,
            }),
        ) => {
            if va.len() != 2 || vb.len() != 2 || n1 != n2 || s1 != s2 || n1 == s1 {
                return true;
            }
            let (Some(nv1), Some(nv2), Some(sv1), Some(sv2)) =
                (va.get(n1), vb.get(n2), va.get(s1), vb.get(s2))
            else {
                return true;
            };
            if nv1.fields.iter().any(|f| !table.is_zst(f.ty))
                || nv2.fields.iter().any(|f| !table.is_zst(f.ty))
            {
                return true;
            }
            let (Some((_, f1)), Some((_, f2))) = (
                unique_non_zst_variant_field(table, sv1),
                unique_non_zst_variant_field(table, sv2),
            ) else {
                return true;
            };
            direct_enum_payload_differs(table, interns, pod_flat, f1, f2, depth, visited)
        }
        (
            EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                none_variant: n1,
                some_variant: s1,
                some_field: sf1,
            }),
            EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                none_variant: n2,
                some_variant: s2,
                some_field: sf2,
            }),
        )
        | (
            EnumRepr::Specialized(SpecializedEnumRepr::ZeroNicheU32 {
                none_variant: n1,
                some_variant: s1,
                some_field: sf1,
            }),
            EnumRepr::Specialized(SpecializedEnumRepr::ZeroNicheU32 {
                none_variant: n2,
                some_variant: s2,
                some_field: sf2,
            }),
        ) => {
            if va.len() != 2 || vb.len() != 2 || n1 != n2 || s1 != s2 || n1 == s1 {
                return true;
            }
            let none1 = value::niche_none_expr(table, ra);
            if none1.is_none() || none1 != value::niche_none_expr(table, rb) {
                return true;
            }
            let (Some(nv1), Some(nv2), Some(sv1), Some(sv2)) =
                (va.get(n1), vb.get(n2), va.get(s1), vb.get(s2))
            else {
                return true;
            };
            if nv1.fields.iter().any(|f| !table.is_zst(f.ty))
                || nv2.fields.iter().any(|f| !table.is_zst(f.ty))
            {
                return true;
            }
            let (Some((i1, f1)), Some((i2, f2))) = (
                unique_non_zst_variant_field(table, sv1),
                unique_non_zst_variant_field(table, sv2),
            ) else {
                return true;
            };
            if i1 != sf1 || i2 != sf2 {
                return true;
            }
            direct_enum_payload_differs(table, interns, pod_flat, f1, f2, depth, visited)
        }
        (
            EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                ok_variant: o1,
                ok_field: of1,
                err_variant: e1,
                err_field: ef1,
            }),
            EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                ok_variant: o2,
                ok_field: of2,
                err_variant: e2,
                err_field: ef2,
            }),
        ) => {
            if va.len() != 2
                || vb.len() != 2
                || o1 != o2
                || e1 != e2
                || o1 == e1
                || table.err_box_ctor().is_none()
            {
                return true;
            }
            let (Some(ov1), Some(ov2), Some(ev1), Some(ev2)) =
                (va.get(o1), vb.get(o2), va.get(e1), vb.get(e2))
            else {
                return true;
            };
            let (Some((oi1, ofd1)), Some((oi2, ofd2)), Some((ei1, efd1)), Some((ei2, efd2))) = (
                unique_non_zst_variant_field(table, ov1),
                unique_non_zst_variant_field(table, ov2),
                unique_non_zst_variant_field(table, ev1),
                unique_non_zst_variant_field(table, ev2),
            ) else {
                return true;
            };
            if oi1 != of1 || oi2 != of2 || ei1 != ef1 || ei2 != ef2 {
                return true;
            }
            direct_enum_payload_differs(table, interns, pod_flat, ofd1, ofd2, depth, visited)
                || direct_enum_payload_differs(table, interns, pod_flat, efd1, efd2, depth, visited)
        }
        (
            EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(u1)),
            EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(u2)),
        ) => {
            if u1 != u2 || va.len() != u1.len() || vb.len() != u2.len() {
                return true;
            }
            for (vi, tv) in u1.variants().iter().enumerate() {
                let idx = mires_object::jir::types::VariantIdx(vi as u32);
                let (Some(v1), Some(v2)) = (va.get(idx), vb.get(idx)) else {
                    return true;
                };
                match tv.field_idx() {
                    None => {
                        if v1.fields.iter().any(|f| !table.is_zst(f.ty))
                            || v2.fields.iter().any(|f| !table.is_zst(f.ty))
                        {
                            return true;
                        }
                    }
                    Some(fi) => {
                        let (Some((i1, f1)), Some((i2, f2))) = (
                            unique_non_zst_variant_field(table, v1),
                            unique_non_zst_variant_field(table, v2),
                        ) else {
                            return true;
                        };
                        if i1 != fi || i2 != fi {
                            return true;
                        }
                        if direct_enum_payload_differs(
                            table, interns, pod_flat, f1, f2, depth, visited,
                        ) {
                            return true;
                        }
                    }
                }
            }
            false
        }
        (
            EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(t1)),
            EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(t2)),
        ) => {
            if t1 != t2 || va.len() != t1.len() || vb.len() != t2.len() {
                return true;
            }
            for (vi, tv) in t1.variants().iter().enumerate() {
                let idx = mires_object::jir::types::VariantIdx(vi as u32);
                let (Some(v1), Some(v2)) = (va.get(idx), vb.get(idx)) else {
                    return true;
                };
                match tv.field_idx() {
                    None => {
                        if v1.fields.iter().any(|f| !table.is_zst(f.ty))
                            || v2.fields.iter().any(|f| !table.is_zst(f.ty))
                        {
                            return true;
                        }
                    }
                    Some(fi) => {
                        let (Some((i1, f1)), Some((i2, f2))) = (
                            unique_non_zst_variant_field(table, v1),
                            unique_non_zst_variant_field(table, v2),
                        ) else {
                            return true;
                        };
                        if i1 != fi || i2 != fi {
                            return true;
                        }
                        if direct_enum_payload_differs(
                            table, interns, pod_flat, f1, f2, depth, visited,
                        ) {
                            return true;
                        }
                    }
                }
            }
            false
        }
        (
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }),
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }),
        )
        | (
            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
        ) => {
            if va.len() != vb.len() {
                return true;
            }
            for (vi, (v1, v2)) in va.iter().zip(vb.iter()).enumerate() {
                if v1.logical_discr != v2.logical_discr {
                    return true;
                }
                let t1 = value::variant_tag(table, interns, a, vi as u32);
                if t1.is_none() || t1 != value::variant_tag(table, interns, b, vi as u32) {
                    return true;
                }
            }
            false
        }
        _ => true,
    }
}

pub(in super::super) fn pointee_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    p1: TypeId,
    p2: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let k1 = table.peeled(p1);
    let k2 = table.peeled(p2);
    if k1 == k2 || (table.is_zst(k1) && table.is_zst(k2)) {
        return false;
    }
    if depth > 32 {
        return true;
    }
    if matches!(
        (value::kind(table, k1), value::kind(table, k2)),
        (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_)))
    ) {
        return false;
    }
    if same_array_repr(table, pod_flat, k1, k2, 0) {
        return false;
    }
    let (Some(s1), Some(s2)) = (size_of(table, k1), size_of(table, k2)) else {
        return true;
    };
    if s1 != s2 {
        return true;
    }
    let ind1 = table.is_indirect(k1);
    let ind2 = table.is_indirect(k2);
    if ind1 != ind2 {
        return true;
    }
    if !ind1 {
        if !visited.insert((k1, k2)) {
            return false;
        }
        direct_reprs_differ_at(table, interns, pod_flat, k1, k2, depth + 1, visited)
    } else {
        is_struct_vs_array_pair(table, pod_flat, k1, k2)
            || has_distinct_indirect_field_shape_at(
                table,
                interns,
                pod_flat,
                k1,
                k2,
                depth + 1,
                visited,
            )
    }
}

pub(super) fn wide_pointee_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    wide1: (TypeId, TypeId),
    wide2: (TypeId, TypeId),
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let ty1 = table.peeled(wide1.0);
    let ty2 = table.peeled(wide2.0);
    if ty1 == ty2 {
        return false;
    }
    if depth > 32 {
        return true;
    }
    let k1 = table.peeled(wide1.1);
    let k2 = table.peeled(wide2.1);
    match (value::kind(table, k1), value::kind(table, k2)) {
        (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
            pointee_reprs_differ(table, interns, pod_flat, *e1, *e2, depth + 1, visited)
        }
        (Some(TypeKind::Str), Some(TypeKind::Str)) => {
            value::is_mut_str_ptr(table, ty1) != value::is_mut_str_ptr(table, ty2)
        }
        (
            Some(TypeKind::Dynamic { principal: pr1, .. }),
            Some(TypeKind::Dynamic { principal: pr2, .. }),
        ) => {
            value::is_raw(table, ty1) != value::is_raw(table, ty2)
                || pr1.is_none()
                || pr1.map(mires_object::jir::semantic::TraitRefKey::def)
                    != pr2.map(mires_object::jir::semantic::TraitRefKey::def)
        }
        _ => {
            value::is_raw(table, ty1) != value::is_raw(table, ty2)
                || unsized_tail_struct_reprs_differ(
                    table,
                    interns,
                    pod_flat,
                    k1,
                    k2,
                    depth + 1,
                    visited,
                )
        }
    }
}

fn unsized_tail_leaf_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    t1: TypeId,
    t2: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let k1 = table.peeled(t1);
    let k2 = table.peeled(t2);
    if k1 == k2 {
        return false;
    }
    if depth > 32 {
        return true;
    }
    match (value::kind(table, k1), value::kind(table, k2)) {
        (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
            pointee_reprs_differ(table, interns, pod_flat, *e1, *e2, depth + 1, visited)
        }
        (Some(TypeKind::Str), Some(TypeKind::Str)) => false,
        (
            Some(TypeKind::Dynamic { principal: pr1, .. }),
            Some(TypeKind::Dynamic { principal: pr2, .. }),
        ) => {
            pr1.is_none()
                || pr1.map(mires_object::jir::semantic::TraitRefKey::def)
                    != pr2.map(mires_object::jir::semantic::TraitRefKey::def)
        }
        _ => unsized_tail_struct_reprs_differ(table, interns, pod_flat, k1, k2, depth + 1, visited),
    }
}

/// Whether two unsized-tail structs (e.g. `ArcInner<dyn Fn(...)>` / `RcInner<[T]>`) differ in
/// their sized prefix field layout/representations or their unsized tail representation.
fn unsized_tail_struct_reprs_differ(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    k1: TypeId,
    k2: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let k1 = table.peeled(k1);
    let k2 = table.peeled(k2);
    if k1 == k2 {
        return false;
    }
    if depth > 32 {
        return true;
    }
    let (Some(tail1), Some(tail2)) = (table.unsized_tail(k1), table.unsized_tail(k2)) else {
        return true;
    };
    if !visited.insert((k1, k2)) {
        return false;
    }
    let (Some(d1), Some(d2)) = (table.get(k1), table.get(k2)) else {
        return true;
    };
    if (d1.candidate().is_special_repr() || d2.candidate().is_special_repr())
        && d1.candidate() != d2.candidate()
    {
        return true;
    }
    let (
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: f1, .. },
            ..
        },
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: f2, .. },
            ..
        },
    ) = (&d1.kind, &d2.kind)
    else {
        return true;
    };
    let (Some(tf1), Some(tf2)) = (f1.get(tail1.field), f2.get(tail2.field)) else {
        return true;
    };
    let Some(tk1) = field_shape_key(interns, tf1.key) else {
        return true;
    };
    if tf1.offset != tf2.offset || Some(tk1) != field_shape_key(interns, tf2.key) {
        return true;
    }
    let collect_prefix = |fields: &mires_object::index_vec::IndexVec<
        mires_object::jir::types::FieldIdx,
        mires_object::jir::types::FieldDescriptor,
    >,
                          tail_idx: mires_object::jir::types::FieldIdx|
     -> Option<Vec<(u64, FieldShapeKey, TypeId, u64)>> {
        let mut live = Vec::new();
        for (idx, f) in fields.iter_enumerated() {
            if idx == tail_idx || table.is_zst(f.ty) {
                continue;
            }
            let key = field_shape_key(interns, f.key)?;
            let size = size_of(table, f.ty)?;
            live.push((f.offset, key, table.peeled(f.ty), size));
        }
        live.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Some(live)
    };
    let (Some(p1), Some(p2)) = (
        collect_prefix(f1, tail1.field),
        collect_prefix(f2, tail2.field),
    ) else {
        return true;
    };
    if p1.len() != p2.len() {
        return true;
    }
    for ((off1, key1, ty1, sz1), (off2, key2, ty2, sz2)) in p1.iter().zip(p2.iter()) {
        if off1 != off2 || key1 != key2 || sz1 != sz2 {
            return true;
        }
        let ind1 = table.is_indirect(*ty1);
        if ind1 != table.is_indirect(*ty2) {
            return true;
        }
        let differs = if !ind1 {
            direct_reprs_differ_at(table, interns, pod_flat, *ty1, *ty2, depth + 1, visited)
        } else {
            has_distinct_indirect_field_shape_at(
                table,
                interns,
                pod_flat,
                *ty1,
                *ty2,
                depth + 1,
                visited,
            )
        };
        if differs {
            return true;
        }
    }
    unsized_tail_leaf_reprs_differ(
        table,
        interns,
        pod_flat,
        tail1.ty,
        tail2.ty,
        depth + 1,
        visited,
    )
}

fn direct_repr_pair_differs(
    table: &TypeTable,
    interns: &Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ra: DirectRepr,
    rb: DirectRepr,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    match (ra, rb) {
        (
            DirectRepr::Int {
                signed: s1,
                bits: b1,
            },
            DirectRepr::Int {
                signed: s2,
                bits: b2,
            },
        ) => s1 != s2 || b1 != b2,
        (DirectRepr::Bool, DirectRepr::Bool) => false,
        (DirectRepr::Float(b1), DirectRepr::Float(b2)) => b1 != b2,
        (DirectRepr::FnPtr, DirectRepr::FnPtr) => false,
        (
            DirectRepr::WidePtr {
                ty: ty1,
                pointee: p1,
            },
            DirectRepr::WidePtr {
                ty: ty2,
                pointee: p2,
            },
        ) => wide_pointee_reprs_differ(
            table,
            interns,
            pod_flat,
            (ty1, p1),
            (ty2, p2),
            depth,
            visited,
        ),
        (DirectRepr::ThinRawPtr { pointee: p1 }, DirectRepr::ThinRawPtr { pointee: p2 }) => {
            pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        (DirectRepr::ThinRef { pointee: p1 }, DirectRepr::ThinRef { pointee: p2 }) => {
            let ref1 = is_slot_pointee(table, p1) && table.is_indirect(p1);
            let ref2 = is_slot_pointee(table, p2) && table.is_indirect(p2);
            ref1 != ref2
                || pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        (DirectRepr::ThinRef { pointee: p1 }, DirectRepr::ThinRawPtr { pointee: p2 })
        | (DirectRepr::ThinRawPtr { pointee: p2 }, DirectRepr::ThinRef { pointee: p1 }) => {
            (is_slot_pointee(table, p1) && table.is_indirect(p1))
                || pointee_reprs_differ(table, interns, pod_flat, p1, p2, depth + 1, visited)
        }
        _ => true,
    }
}

pub(super) fn ptr_option_info(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<PtrOptionInfo> {
    let peeled = table.peeled(ty);
    if size_of(table, peeled) != Some(4) {
        return None;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    }) = value::kind(table, peeled)
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let enum_repr = table.enum_repr(peeled)?;
    let (none_variant, some_variant, repr) = match enum_repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
            ..
        }) => (none_variant, some_variant, PtrOptionRepr::NullNiche),
        EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            ..
        }) => (
            none_variant,
            some_variant,
            PtrOptionRepr::SentinelNiche {
                none_expr: value::niche_none_expr(table, enum_repr)?,
            },
        ),
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            let EnumTagLayout::Niche(niche) = tag_layout else {
                return None;
            };
            if value::niche_width(table, variants.as_slice(), niche) != Some(32) {
                return None;
            }
            let tags = value::niche_variant_tags(table, variants.as_slice(), niche, 32)?;
            let [(none_variant, 0)] = tags.as_slice() else {
                return None;
            };
            let some_variant = niche.untagged_variant;
            let none_tag = value::variant_tag(table, interns, peeled, *none_variant)?;
            let some_tag = value::variant_tag(table, interns, peeled, some_variant.as_u32())?;
            (
                VariantIdx(*none_variant),
                some_variant,
                PtrOptionRepr::Tagged { none_tag, some_tag },
            )
        }
        _ => return None,
    };
    if none_variant == some_variant {
        return None;
    }
    if variants
        .get(none_variant)?
        .fields
        .iter()
        .any(|f| !table.is_zst(f.ty))
    {
        return None;
    }
    let mut payload_field = None;
    for field in &variants.get(some_variant)?.fields {
        if table.is_zst(field.ty) {
            continue;
        }
        if payload_field.is_some() || field.offset != 0 {
            return None;
        }
        payload_field = Some(field);
    }
    let payload_field = payload_field?;
    let payload = DirectRepr::of(table, payload_field.ty);
    if !matches!(
        payload,
        DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::FnPtr
    ) {
        return None;
    }
    let some_field_key = match &repr {
        PtrOptionRepr::Tagged { .. } => Some(value::field_key_name(interns, payload_field.key)?),
        PtrOptionRepr::NullNiche | PtrOptionRepr::SentinelNiche { .. } => None,
    };
    Some(PtrOptionInfo {
        some_field_key,
        repr,
        payload,
    })
}

pub(super) fn undef_guarded_arrow(body: impl FnOnce(Expr) -> Expr) -> Expr {
    let v = jsast::id("$v");
    undef_guarded_expr_arrow(body(v))
}

pub(super) fn undef_guarded_expr_arrow(body: Expr) -> Expr {
    jsast::arrow(
        vec!["$v".to_owned()],
        jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("$v"), jsast::undefined()),
            jsast::undefined(),
            body,
        ),
    )
}

pub(super) fn pod_view_maybe_direct(value: Expr, rd: Expr, wr: Expr, direct: bool) -> Expr {
    if direct {
        pod_view_direct(value, rd, wr)
    } else {
        shim_call(ShimHelper::PodView, vec![value, rd, wr])
    }
}

pub(super) fn pod_view_direct(value: Expr, rd: Expr, wr: Expr) -> Expr {
    shim_call(ShimHelper::PodView, vec![value, rd, wr, Expr::Bool(true)])
}

pub(super) fn pod_view_direct_tagged(
    value: Expr,
    rd: Expr,
    wr: Expr,
    tag: &'static str,
    unwrap_tag: &'static str,
) -> Expr {
    shim_call(
        ShimHelper::PodView,
        vec![
            value,
            rd,
            wr,
            Expr::Bool(true),
            jsast::string(tag),
            jsast::string(unwrap_tag),
        ],
    )
}

pub(super) fn int_mask_arrow(signed: bool, bits: u32) -> Expr {
    let repr = if bits >= 64 {
        IntRepr::BigInt
    } else {
        IntRepr::Number
    };
    undef_guarded_arrow(|v| value::mask(repr, signed, bits, v))
}

pub(super) fn bool_to_byte_arrow() -> Expr {
    undef_guarded_arrow(|v| jsast::cond(v, jsast::num(1), jsast::num(0)))
}

pub(super) fn byte_to_bool_arrow() -> Expr {
    undef_guarded_arrow(|v| jsast::unary(UnOp::Not, jsast::unary(UnOp::Not, v)))
}

pub(super) fn fn_to_int32_arrow(to_signed: bool) -> Expr {
    undef_guarded_arrow(|v| {
        value::mask(
            IntRepr::Number,
            to_signed,
            32,
            shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]),
        )
    })
}

pub(super) fn int32_to_fn_arrow(from_signed: bool) -> Expr {
    undef_guarded_arrow(|v| {
        let u = if from_signed { jsast::u32_wrap(v) } else { v };
        shim_call(ShimHelper::ResolveAddr, vec![u, jsast::num(1)])
    })
}

pub(super) fn raw_to_fn_arrow() -> Expr {
    undef_guarded_arrow(|v| shim_call(ShimHelper::ResolveAddr, vec![v, jsast::num(1)]))
}

pub(super) fn identity_arrow() -> Expr {
    jsast::arrow(vec!["$v".to_owned()], jsast::id("$v"))
}

pub(super) fn f32_from_u32_expr(u: Expr) -> Expr {
    let src = jsast::new(jsast::id("Uint32Array"), vec![jsast::array(vec![u])]);
    let view = jsast::new(
        jsast::id("Float32Array"),
        vec![jsast::member(src, "buffer")],
    );
    jsast::index(view, jsast::num(0))
}

pub(super) fn u32_from_f32_expr(f: Expr) -> Expr {
    let src = jsast::new(jsast::id("Float32Array"), vec![jsast::array(vec![f])]);
    let view = jsast::new(jsast::id("Uint32Array"), vec![jsast::member(src, "buffer")]);
    jsast::index(view, jsast::num(0))
}

pub(super) fn wrap_pod_arrow_undef(arrow: Expr) -> Expr {
    undef_guarded_arrow(|v| jsast::call(arrow, vec![v]))
}

/// Whether `agg` is a struct, tuple, or closure carrying a zero-length alignment-marker array
/// `[target; 0]` (such as `core::slice::rotate`'s `([usize; 32], [T; 0])`).
pub(super) fn has_zero_len_array_of(table: &TypeTable, agg: TypeId, target: TypeId) -> bool {
    let target = table.peeled(target);
    let Some(desc) = table.get(table.peeled(agg)) else {
        return false;
    };
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. }
            if desc.js.positional_fields().len() == elems.len() =>
        {
            desc.js.positional_fields()
        }
        _ => return false,
    };
    fields.iter().any(|f| {
        matches!(
            value::kind(table, table.peeled(f.ty)),
            Some(TypeKind::Array { element, length: 0 }) if table.peeled(*element) == target
        )
    })
}

/// Whether `a` and `b` have identical JS array representation after peeling transparent wrappers
/// (e.g. `[[MaybeUninit<f64>; 3]; 3]` vs `[[f64; 3]; 3]`, or `PodFlat(u8, N)` vs `[u8; N]`).
pub(super) fn same_array_repr(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    a: TypeId,
    b: TypeId,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let a = table.peeled(a);
    let b = table.peeled(b);
    if a == b {
        return true;
    }
    let u8_buf_len = |ty: TypeId| -> Option<u64> {
        if let Some(size) =
            super::super::super::byte_layout_union::byte_layout_union_size_table(table, ty)
        {
            return Some(size);
        }
        let (elem, len) =
            crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, ty)?;
        (super::super::super::byte_layout_union::one_byte_int_signedness(table, elem)
            == Some(false))
        .then_some(len)
    };
    if let (Some(la), Some(lb)) = (u8_buf_len(a), u8_buf_len(b)) {
        if la == lb {
            return true;
        }
    }
    match (
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, a),
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, b),
    ) {
        (Some((ea, la)), Some((eb, lb))) if la == lb => {
            same_array_repr(table, pod_flat, ea, eb, depth + 1)
        }
        _ => false,
    }
}

/// Peels nested `TypeKind::Array` layers (outermost-first), returning `(leaf_peeled, dims)` when
/// `ty` is at least one array layer deep.
pub(super) fn peel_nested_arrays(table: &TypeTable, ty: TypeId) -> Option<(TypeId, Vec<u64>)> {
    let mut cur = table.peeled(ty);
    let mut dims = Vec::new();
    while let Some(TypeKind::Array { element, length }) = value::kind(table, cur) {
        dims.push(*length);
        cur = table.peeled(*element);
        if dims.len() > 8 {
            return None;
        }
    }
    (!dims.is_empty()).then_some((cur, dims))
}

/// Stable 32-bit fingerprint of `table.peeled(ty)` used to match equal-size tagged-enum payload
/// fields (`Option<String>` vs `String`) during `unscale` / `pod_field_unwrap`.
pub(in super::super) fn type_fp(table: &TypeTable, ty: TypeId) -> u32 {
    (table.peeled(ty).0 & 0xFFFF_FFFF) as u32
}

/// If `from` is a tagged enum (`Tag` / `IntTag`) that has an offset-0 variant field whose peeled
/// type equals `to` (e.g. `Option<String>` -> `String`), returns that field's JS property key.
pub(super) fn equal_size_tagged_enum_payload_key(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<FieldKey> {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if !matches!(
        table.enum_repr(from),
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
        )
    ) {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &table.get(from)?.kind
    else {
        return None;
    };
    for variant in variants {
        for field in &variant.fields {
            if field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == to {
                return Some(field.key);
            }
        }
    }
    None
}
