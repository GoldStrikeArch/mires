//! The pointer ABI over the type table: reading and writing through a pointer, offsets,
//! comparisons, addresses, the pointer cast matrix, and the `str` hybrid (the record shape itself
//! is `mires_jsast::ptr`).
//!
//! Decomposed into cohesive submodules:
//! - [`carriers`]: zero-cost JS pointer representation carrier newtypes;
//! - [`read_write`]: pointer dereference, overwrite fast paths, and LE byte load/store helpers;
//! - [`offset`]: pointer arithmetic, comparison, copy, ref/raw conversion, and fat-slice builders;
//! - [`cast`] & [`cast_aggregate`]: the pointer cast matrix, unscaling, POD/prefix/tail casts;
//! - [`str_hybrid`]: hybrid/fat/native `str` pointer lowering and casts;
//! - [`use_index`]: lazily-built per-function SSA pointer-use index and cast-use analyses;
//! - [`window`]: slot-literal parsing, windowed chunk-slice, and identity-free array-ref analyses;
//! - [`ptr_to_int`]: typed SSA `PtrToInt` analysis and address-diff / align-mask / zero-eq lowering.

mod carriers;
mod cast;
pub(crate) mod cast_aggregate;
pub(crate) mod cast_partition_facts;
mod offset;
mod ptr_to_int;
mod read_write;
mod scalar_cmp;
mod str_hybrid;
#[cfg(test)]
mod tests;
mod use_index;
mod window;

pub use ptr_to_int::{
    simplify_addr_align_mask, simplify_addr_dynamic_align_mask, simplify_addr_zero_eq,
};

#[cfg(test)]
pub(crate) use cast::compute_erased_cast_targets;
pub(crate) use cast::{compute_erased_cast_facts, ErasedCastFacts};

pub(super) use carriers::{
    FatSliceExpr, PtrForm, PtrOperand, RawPtrExpr, RefExpr, ScaledSlotExpr, SlotExpr, SlotParts,
    WindowSlotExpr,
};
pub use carriers::{IndirectDest, SlotKey};
pub(super) use offset::is_deeply_freeze_and_uninit_free;
pub(super) use ptr_to_int::{
    analyze_ptr_to_int, ptr_addr_stride, AddrDiffLowering, AddrZeroEqLowering, PtrToIntAnalysis,
    PtrToIntInputs, PtrToIntRootPlan, PtrToIntSource,
};
pub(super) use read_write::{
    flat_byte_buf_guard, le_byte_load_32, le_byte_load_64_pair, le_byte_store_stmts, offset_plus,
    scalar_int_le_spec,
};
pub(super) use scalar_cmp::{
    analyze_scalar_compare_eq, ScalarCompareEqAnalysis, ScalarCompareEqInputs, ScalarCompareEqPlan,
    ScalarCompareLen,
};
pub(super) use use_index::PtrUseIndex;
pub(super) use window::{parse_slice_literal, parse_slot_literal, SlotLiteralKind};
#[expect(
    unused_imports,
    reason = "re-exported return types of parse_slot_literal / parse_slice_literal preserving lower::js::ptr API surface"
)]
pub(super) use window::{SliceLiteral, SlotLiteral};

use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, BUF, META, OFF};
use mires_object::jir::types::{TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::{match_shim_member, value, JsCx};

impl<'a> JsCx<'a> {
    /// Human-readable Rust type name for zombie diagnostics, falling back to the stable type hash
    /// when the producer did not record a printed path.
    pub(crate) fn type_display(&self, ty: TypeId) -> String {
        if let Some(name) = self
            .table
            .get(ty)
            .and_then(|descriptor| descriptor.name)
            .and_then(|id| self.interns.str(id))
        {
            return name.to_owned();
        }
        if matches!(value::kind(self.table, ty), Some(TypeKind::Str)) {
            return "str".to_owned();
        }
        format!("{:032x}", ty.0)
    }

    /// Hoists a pure constant metadata array (`note_prefix` chain, `unproject_field` pairs, or
    /// `scale` field map) into a shared module-level `const` when linking a full program, avoiding
    /// per-call array allocations and enabling reference-equality fast paths in `note_prefix`.
    pub(in crate::lower::js) fn hoist_ptr_const(&mut self, prefix: &str, expr: Expr) -> Expr {
        if self.plans.items.is_empty() || !self.opts.is_optimized() {
            return expr;
        }
        let key = jsast::expr_to_string(&expr);
        let name = super::constant::hoisted_name(prefix, &key);
        self.state
            .hoisted_consts
            .entry(mires_object::item::JsName::new(name.clone()))
            .or_insert(expr);
        jsast::id(name)
    }

    /// Resolves an `Expr::Ident` to its unique SSA JIR `ValueId` in O(1) (via a lazily-built
    /// reverse index on `LowerEnv`) when it is not shared across multiple SSA values, cell locals,
    /// or copy temps.
    pub(super) fn unique_ssa_ident_value(
        &self,
        ident: &str,
    ) -> Option<mires_jir_ssa::repr::ValueId> {
        let map = self.env.unique_ssa_idents.get_or_init(|| {
            let mut by_name: std::collections::HashMap<
                &'a str,
                Option<mires_jir_ssa::repr::ValueId>,
            > = std::collections::HashMap::with_capacity(self.env.plan.names.len());
            for (&val, name) in &self.env.plan.names {
                by_name
                    .entry(name.as_str())
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(val));
            }
            for name in self.env.plan.cell_names.values() {
                by_name.remove(name.as_str());
            }
            for name in &self.env.plan.copy_temps {
                by_name.remove(name.as_str());
            }
            by_name
                .into_iter()
                .filter_map(|(name, val)| val.map(|v| (name, v)))
                .collect()
        });
        map.get(ident).copied()
    }

    /// An expression the caller reads `reads` off once each, and the assignment that makes that
    /// safe (`ptr.rs::reread`).
    pub fn reread(&mut self, value: Expr, reads: &[&str]) -> (Option<Expr>, Expr) {
        if duplicable(&value, reads) {
            return (None, value);
        }
        let name = self.alloc_temp();
        (
            Some(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                value,
            )),
            jsast::id(name),
        )
    }
}

/// `value`, preceded by the assignment `reread` asked for.
pub fn sequenced(setup: Option<Expr>, value: Expr) -> Expr {
    match setup {
        Some(setup) => jsast::seq(vec![setup, value]),
        None => value,
    }
}

/// Collapses a zero-offset guard `c === 0 ? p : { buf: p.buf, off: p.off + c }` emitted by
/// [`JsCx::ptr_add`] when the pointer is immediately dereferenced (a dereferenced pointer cannot
/// be dangling, so both arms evaluate to `p.buf[p.off + c]` with zero slot allocation).
pub(super) fn unwrap_offset_cond(expr: Expr) -> Expr {
    match expr {
        Expr::Cond(cond, _then_expr, else_expr)
            if matches!(
                cond.as_ref(),
                Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
            ) && matches!(else_expr.as_ref(), Expr::Object(_)) =>
        {
            *else_expr
        }
        Expr::Seq(mut items) if !items.is_empty() => {
            let last = items.pop().expect("non-empty seq");
            items.push(unwrap_offset_cond(last));
            Expr::Seq(items)
        }
        other => other,
    }
}

/// If `expr` (optionally after a `Seq` setup) is `__rt.box(inner)`, returns `Ok((prefix, inner))`.
pub(super) fn unwrap_rt_box(expr: Expr) -> Result<(Vec<Expr>, Expr), Expr> {
    let (prefix, tail) = peel_seq(expr);
    match tail {
        Expr::Call(callee, mut args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                && match_shim_member(&callee) == Some(ShimHelper::Box) =>
        {
            Ok((
                prefix,
                args.pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1 value arg"),
            ))
        }
        other => Err(sequenced_vec(prefix, other)),
    }
}

/// Lowers `pointer.buf[pointer.off]` for a read-only slot dereference or `raw_to_ref`, collapsing
/// ephemeral `__rt.box(x)` calls directly to `x` (since `__rt.box(x)` guarantees
/// `slot.buf[slot.off] === x`) before falling back to [`slot_element_unwrapped`].
pub(super) fn slot_element_read(cx: &mut JsCx<'_>, pointer: Expr) -> Expr {
    match unwrap_rt_box(unwrap_offset_cond(pointer)) {
        Ok((prefix, inner)) => sequenced_vec(prefix, inner),
        Err(pointer) => slot_element_unwrapped(cx, pointer),
    }
}

/// Lowers `pointer.buf[pointer.off]` for a dereferenced slot, collapsing any `ptr_add` zero-guard
/// and folding `{ buf, off }` object literals (including after a `Seq` setup) directly to
/// `buf[off]` without allocating a temporary slot object.
pub(super) fn slot_element_unwrapped(cx: &mut JsCx<'_>, pointer: Expr) -> Expr {
    let (prefix, target) = slot_element_target_parts(cx, pointer);
    sequenced_vec(prefix, target.into_expr())
}

pub(super) fn slot_element_target_parts(
    cx: &mut JsCx<'_>,
    pointer: Expr,
) -> (Vec<Expr>, jsast::AssignTarget) {
    let pointer = unwrap_offset_cond(pointer);
    let (prefix, tail) = peel_seq(pointer);
    if let Some(slot) = parse_slot_literal(&tail) {
        return (
            Vec::new(),
            jsast::AssignTarget::index(sequenced_vec(prefix, slot.buf.clone()), slot.off.clone()),
        );
    }
    let rebuilt = sequenced_vec(prefix, tail);
    let (setup, slot) = cx.reread(rebuilt, &[BUF, OFF]);
    (setup.into_iter().collect(), ptr::slot_element_target(slot))
}

/// Splits a comma sequence into `(prefix_exprs, tail_expr)`, leaving non-sequences untouched.
pub(super) fn peel_seq(expr: Expr) -> (Vec<Expr>, Expr) {
    match expr {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    }
}

/// Borrowed counterpart to [`peel_seq`].
pub(super) fn peel_seq_ref(expr: &Expr) -> (&[Expr], &Expr) {
    match expr {
        Expr::Seq(items) => match items.split_last() {
            Some((tail, prefix)) => (prefix, tail),
            None => (&[], expr),
        },
        other => (&[], other),
    }
}

/// Prepends `pre` expressions before `tail` as a comma sequence when `pre` is non-empty.
pub(super) fn sequenced_vec(mut pre: Vec<Expr>, tail: Expr) -> Expr {
    if pre.is_empty() {
        tail
    } else {
        pre.push(tail);
        jsast::seq(pre)
    }
}

fn is_non_object_literal(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Null
            | Expr::Undefined
            | Expr::Num(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::BigInt(_)
    )
}

fn is_valid_js_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn prop_access(obj: Expr, key: &str) -> Expr {
    if is_valid_js_ident(key) {
        jsast::member(obj, key)
    } else {
        jsast::index(obj, jsast::string(key))
    }
}

/// Whether `value` is a cheap, side-effect-free pointer expression safe to read multiple times.
pub(super) fn is_duplicable_ptr(value: &Expr) -> bool {
    duplicable(value, &[])
}

/// Whether reading `reads` off `value` several times costs no more than reading it once.
fn duplicable(value: &Expr, reads: &[&str]) -> bool {
    match value {
        Expr::Ident(_) => true,
        Expr::Member(object, _) => duplicable(object, reads),
        Expr::Index(object, index) => {
            duplicable(object, reads)
                && matches!(&**index, Expr::Num(_) | Expr::Str(_) | Expr::Ident(_))
        }
        Expr::Object(entries) => {
            !reads.is_empty()
                && reads
                    .iter()
                    .all(|name| jsast::folds_property(entries, name))
                && (reads.len() == 1 || entries.iter().all(|(_, v)| jsast::is_droppable(v)))
        }
        Expr::Array(items) => {
            !reads.is_empty()
                && items
                    .iter()
                    .all(|item| item.as_value().is_some_and(jsast::is_droppable))
                && reads
                    .iter()
                    .all(|name| name.parse::<usize>().is_ok_and(|idx| idx < items.len()))
        }
        _ => false,
    }
}

/// `p.meta`, the metadata half of a fat pointer.
pub fn meta(pointer: Expr) -> Expr {
    jsast::member(pointer, META)
}
