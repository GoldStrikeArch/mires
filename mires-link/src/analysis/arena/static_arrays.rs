//! Part 1: Immutable static unsigned scalar array element bounds and exact lengths.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::semantic::{Body, ConstTree};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::{mask_bits, width_max, ProgramBoundsFacts};

pub(super) fn collect_static_array_bounds(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    facts: &mut ProgramBoundsFacts,
) {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Static {
            continue;
        }
        let (Some(static_body), Some(interns)) = (
            item.jir.body().and_then(Body::as_static),
            item.jir.interns(),
        ) else {
            continue;
        };
        if static_body.mutable {
            continue;
        }
        let Some(StaticArrayInfo {
            len,
            bounds,
            small_elems,
        }) = extract_static_array_info(&interns.types, static_body.ty, &static_body.init)
        else {
            continue;
        };
        facts
            .static_array_lens
            .insert(static_body.item.definition, len);
        if let Some(interval) = bounds {
            facts
                .static_array_bounds
                .insert(static_body.item.definition, interval);
        }
        if let Some(elems) = small_elems {
            facts
                .static_array_small_elems
                .insert(static_body.item.definition, elems);
        }
    }
}

struct StaticArrayInfo {
    len: u128,
    bounds: Option<(u128, u128)>,
    small_elems: Option<Vec<u128>>,
}

fn extract_static_array_info(
    types: &TypeTable,
    result_ty: TypeId,
    init: &ConstTree,
) -> Option<StaticArrayInfo> {
    let mut ty = types.peeled(result_ty);
    let mut tree = init;
    while let ConstTree::Reference(inner) = tree {
        tree = inner.as_ref();
        if let Some(pt) = value::pointee_of(types, ty) {
            ty = types.peeled(pt);
        }
    }
    let elem_ty = match types.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
        _ => return None,
    };
    let items = match tree {
        ConstTree::Aggregate(items) | ConstTree::Slice(items) => items,
        _ => return None,
    };
    let len = items.len() as u128;
    let (bounds, small_elems) = scalar_items_bounds(types, elem_ty, items);
    Some(StaticArrayInfo {
        len,
        bounds,
        small_elems,
    })
}

fn scalar_items_bounds(
    types: &TypeTable,
    elem_ty: TypeId,
    items: &[ConstTree],
) -> (Option<(u128, u128)>, Option<Vec<u128>>) {
    let Some((false, bits)) = types.int_info(types.peeled(elem_ty)) else {
        return (None, None);
    };
    if items.is_empty() {
        return (None, None);
    }
    let max_val = width_max(bits);
    let mut lo = u128::MAX;
    let mut hi = 0u128;
    let mut small = (items.len() <= 512).then(|| Vec::with_capacity(items.len()));
    for elem in items {
        let ConstTree::Scalar { bits: raw, bytes } = elem else {
            return (None, None);
        };
        let v = mask_bits(*raw, *bytes).min(max_val);
        lo = lo.min(v);
        hi = hi.max(v);
        if let Some(ref mut vec) = small {
            vec.push(v);
        }
    }
    (Some((lo, hi)), small)
}
