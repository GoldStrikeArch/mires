//! The pointer ABI over the type table: reading and writing through a pointer, offsets,
//! comparisons, addresses, the pointer cast matrix, and the `str` hybrid (v1 `backend/src/ptr.rs`;
//! the record shape itself is `rcgjs_object::ptr`).

use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::types::{
    EnumRepr, FieldKey, NominalForm, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp};
use rcgjs_object::ptr::{self, BUF, LEN, META, OFF, PTR};

use super::ast_util::{is_one_num, is_zero_num, rt_member};
use super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::{decline, JsCx, Res};

/// The depth at which a cast stops peeling and reports (`ptr.rs::CAST_DEPTH`).
const CAST_DEPTH: u32 = 16;

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
}

/// Representation and mutability of one side of a `str`-involving pointer cast.
///
/// Mutable pointers (`&mut T`, `*mut T`) are always fat slices for `str`, so an immutable-style
/// non-fat mutable representation is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrPtrRepr {
    /// Immutable non-raw reference (`&str` as JS string, or `&[u8]` / `&u8`).
    RefConst,
    /// Immutable raw/fat pointer (`*const str` / `NonNull<str>` / `Box<str>`, or `*const [u8]`).
    FatConst,
    /// Mutable reference or raw pointer (`&mut str` / `*mut str`, or `&mut [u8]` / `*mut [u8]`).
    FatMut,
}

impl StrPtrRepr {
    fn from_ptr_ty(table: &TypeTable, ty: TypeId, fat_str: bool) -> Self {
        if value::is_mutable_ptr(table, ty) {
            Self::FatMut
        } else if value::is_raw(table, ty) || (fat_str && value::is_const_str_ptr(table, ty)) {
            Self::FatConst
        } else {
            Self::RefConst
        }
    }

    const fn is_fat(self) -> bool {
        matches!(self, Self::FatConst | Self::FatMut)
    }

    const fn is_mut(self) -> bool {
        matches!(self, Self::FatMut)
    }
}

// The read/write/offset/copy helpers below are the seams W8's intrinsics (`read_via_copy`,
// `offset`, `arith_offset`, `ptr_offset_from`, `copy_nonoverlapping`) lower through.
#[allow(
    dead_code,
    reason = "raw pointer lowering helpers exposed for unit tests and intrinsic callers"
)]
impl<'a> JsCx<'a> {
    /// The value behind `pointer`, a **raw** pointer to `pointee` (`ptr.rs::deref_read`).
    pub fn deref_read(&mut self, pointee: TypeId, pointer: Expr) -> Expr {
        let table = self.table;
        if table.is_zst(pointee) {
            return jsast::undefined();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_deref_read(layout, pointer);
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, pointee) {
            if is_slot_pointee(table, pointee) {
                if let Some(inlined) = self.try_inline_read_array(*element, *length, &pointer) {
                    return inlined;
                }
                return jsast::rt_call("read_array", vec![pointer, jsast::num(*length as f64)]);
            }
        }
        if is_slot_pointee(table, pointee) {
            if self.byte_views.raw_byte_derefs {
                if let Some(TypeKind::Integer { signed, bits: 8 }) =
                    value::kind(table, table.peeled(pointee))
                {
                    let mut args = vec![pointer];
                    if *signed {
                        args.push(Expr::Bool(true));
                    }
                    return jsast::rt_call("read_byte", args);
                }
            }
            slot_element_read(self, pointer)
        } else {
            pointer
        }
    }

    /// The statements that store `value` through `pointer`, a **raw** pointer to `pointee`
    /// (`ptr.rs::deref_write`).
    pub fn deref_write(&mut self, pointee: TypeId, pointer: Expr, value: Expr) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_deref_write(layout, pointer, value);
        }
        if !is_slot_pointee(table, pointee) {
            return self.write_indirect(pointee, pointer, value);
        }
        if let Some(TypeKind::Array { element, .. }) = value::kind(table, pointee) {
            let mut args = vec![pointer, value];
            if table.is_indirect(*element) {
                args.push(Expr::Bool(true));
                if self.can_direct_plain_store(*element) {
                    args.push(Expr::Bool(true));
                }
            }
            return Ok(vec![jsast::expr_stmt(jsast::rt_call("write_array", args))]);
        }
        if self.byte_views.raw_byte_derefs
            && matches!(
                value::kind(table, table.peeled(pointee)),
                Some(TypeKind::Integer { bits: 8, .. })
            )
        {
            return Ok(vec![jsast::expr_stmt(jsast::rt_call(
                "write_byte",
                vec![pointer, value],
            ))]);
        }
        if table.is_indirect(pointee) {
            match unwrap_rt_box(pointer) {
                Ok((prefix, inner)) => {
                    let mut stmts: Vec<Stmt> = prefix.into_iter().map(jsast::expr_stmt).collect();
                    stmts.extend(self.overwrite_indirect(pointee, inner, value)?);
                    return Ok(stmts);
                }
                Err(pointer) => {
                    let (mut stmts, element) =
                        peel_seq_stmts(slot_element_unwrapped(self, pointer));
                    stmts.extend(self.write_indirect(pointee, element, value)?);
                    return Ok(stmts);
                }
            }
        }
        let (mut stmts, element) = peel_seq_stmts(slot_element_unwrapped(self, pointer));
        stmts.push(jsast::assign_stmt(element, value));
        Ok(stmts)
    }

    /// Whether storing an element of type `pointee` into a slot container (`buf[off]`) can use
    /// a direct `buf[off] = value` assignment (or pass `plain = true` to `write_array` /
    /// `copy` / `copy_nonoverlapping`) instead of `__rt._put` / `__rt._put_tracked`.
    ///
    /// Sound even when `heap.non_rc_raw_alloc_reachable == true` (and `typed_heap_enabled == false`),
    /// because `HeapPlan::analyze_reachable_with_fat_str` still scans all reachable functions for
    /// box/unsize/raw-view sites and merges both `copy_one_boxed` and `tail_adts` into `boxed`.
    /// Guards:
    /// - `self.opts.is_optimized()`: preserves conservative unoptimized/dev codegen.
    /// - `!heap.needs_box_tracking(self.table, pointee)`: `pointee` never participates in
    ///   `_boxes` tracking or `__rt.box` local boxing.
    /// - `!heap.any_boxed || !matches!(value::kind(self.table, pointee), Some(TypeKind::Array { .. }))`:
    ///   `BoxedSet::record` skips `TypeKind::Array`, so `needs_box_tracking` returns `false` for
    ///   arrays even under `DEFAULT_HEAP_PLAN` or when an array was boxed.
    /// - `!self.interns.contains_str("__proto__")`: keeps `Object.defineProperty` protection via
    ///   `_put` when a `"__proto__"` field name exists (`static_proto_field`).
    pub(super) fn can_direct_plain_store(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.opts.is_optimized()
            && !heap.needs_box_tracking(self.table, pointee)
            && !heap.needs_in_place_overwrite(self.table, pointee)
            && (!heap.any_boxed
                || !matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Array { .. })
                ))
            && !self.interns.contains_str("__proto__")
    }

    /// Overwrites an indirect object value in place without rebinding any parent property/slot.
    pub(super) fn overwrite_indirect(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by rustc_codegen_js".to_owned(),
            ))]);
        }
        if self.opts.is_optimized() {
            match self.try_inline_overwrite(pointee, target, value) {
                Ok(stmts) => Ok(stmts),
                Err((target, value)) => Ok(vec![jsast::expr_stmt(jsast::rt_call(
                    "overwrite",
                    vec![target, value],
                ))]),
            }
        } else {
            Ok(vec![jsast::expr_stmt(jsast::rt_call(
                "overwrite",
                vec![target, value],
            ))])
        }
    }

    /// The statements that store `value` into `target`, the pointee's own JS value
    /// (`ptr.rs::write_indirect`).
    pub fn write_indirect(&mut self, pointee: TypeId, target: Expr, value: Expr) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by rustc_codegen_js".to_owned(),
            ))]);
        }
        let heap = self.heap();
        let direct_plain_store = self.can_direct_plain_store(pointee);
        let put_helper = if heap.typed_heap_enabled && !heap.non_rc_raw_alloc_reachable {
            "_put_tracked"
        } else {
            "_put"
        };
        let call = match target {
            Expr::Index(base, key) => {
                if direct_plain_store {
                    return Ok(vec![jsast::assign_stmt(Expr::Index(base, key), value)]);
                }
                jsast::rt_call(put_helper, vec![*base, *key, value])
            }
            Expr::Member(base, name) => {
                jsast::rt_call(put_helper, vec![*base, jsast::string(name), value])
            }
            target => {
                if self.opts.is_optimized() {
                    match self.try_inline_overwrite(pointee, target, value) {
                        Ok(stmts) => return Ok(stmts),
                        Err((target, value)) => jsast::rt_call("overwrite", vec![target, value]),
                    }
                } else {
                    jsast::rt_call("overwrite", vec![target, value])
                }
            }
        };
        Ok(vec![jsast::expr_stmt(call)])
    }

    /// Lowers `*target = value` on a bare indirect reference (`&mut T`) to direct field/element
    /// assignments without calling `__rt.overwrite` (avoiding `for..in`, `delete`, V8 dictionary
    /// mode transitions, and temporary object literal allocations).
    fn try_inline_overwrite(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        let Some(desc) = table.get(peeled) else {
            return Err((target, value));
        };
        let mut stmts = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => {
                let flat_keys: Option<Vec<String>> = if self.heap().native_string_enabled
                    && desc.meta.candidate == RepresentationCandidate::String
                {
                    Some(vec!["s".to_owned(), "cap".to_owned()])
                } else if self.heap().native_vec_enabled
                    && crate::analysis::heap::is_direct_global_vec_ty(self.table, peeled)
                {
                    Some(vec!["buf".to_owned(), "len".to_owned()])
                } else {
                    None
                };
                if let Some(keys) = flat_keys {
                    if let Expr::Object(ref entries) = value {
                        let mut unique = std::collections::HashSet::with_capacity(entries.len());
                        let matches_exact = entries.len() == keys.len()
                            && entries
                                .iter()
                                .all(|(k, _)| keys.contains(k) && unique.insert(k.as_str()));
                        if matches_exact {
                            let Expr::Object(entries) = value else {
                                unreachable!()
                            };
                            let t = self.bind_temp_if_needed(target, &mut stmts);
                            let any_effect = entries
                                .iter()
                                .any(|(_, v)| super::ast_util::expr_has_side_effect(v));
                            let mut evaluated = Vec::with_capacity(entries.len());
                            for (k, v) in entries {
                                let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                                evaluated.push((k, val));
                            }
                            for (k, v) in evaluated {
                                stmts.push(jsast::assign_stmt(jsast::member(t.clone(), k), v));
                            }
                            return Ok(stmts);
                        }
                    }
                    let t = self.bind_temp_if_needed(target, &mut stmts);
                    let v = self.bind_temp_if_needed(value, &mut stmts);
                    for k in keys {
                        stmts.push(jsast::assign_stmt(
                            jsast::member(t.clone(), k.clone()),
                            jsast::member(v.clone(), k),
                        ));
                    }
                    return Ok(stmts);
                }
                let candidate_safe = match desc.meta.candidate {
                    RepresentationCandidate::None => true,
                    RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::Box => self.all_baseline_carriers(),
                    RepresentationCandidate::BTreeMap => {
                        !self.nested_clone.map && self.all_baseline_carriers()
                    }
                };
                let [variant] = variants.as_slice() else {
                    return Err((target, value));
                };
                if !candidate_safe || variant.fields.is_empty() || variant.fields.len() > 12 {
                    return Err((target, value));
                }
                let mut keys = Vec::with_capacity(variant.fields.len());
                for field in &variant.fields {
                    let Some(k) = value::key_name(self.interns, field.key) else {
                        return Err((target, value));
                    };
                    if k == "__proto__" {
                        return Err((target, value));
                    }
                    keys.push(k);
                }
                if let Expr::Object(ref entries) = value {
                    let mut unique = std::collections::HashSet::with_capacity(entries.len());
                    let matches_exact = entries.len() == keys.len()
                        && entries
                            .iter()
                            .all(|(k, _)| keys.contains(k) && unique.insert(k.as_str()));
                    if matches_exact {
                        let Expr::Object(entries) = value else {
                            unreachable!()
                        };
                        let t = self.bind_temp_if_needed(target, &mut stmts);
                        let any_effect = entries
                            .iter()
                            .any(|(_, v)| super::ast_util::expr_has_side_effect(v));
                        let mut evaluated = Vec::with_capacity(entries.len());
                        for (k, v) in entries {
                            let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                            evaluated.push((k, val));
                        }
                        for (k, v) in evaluated {
                            stmts.push(jsast::assign_stmt(jsast::member(t.clone(), k), v));
                        }
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for k in keys {
                    stmts.push(jsast::assign_stmt(
                        jsast::member(t.clone(), k.clone()),
                        jsast::member(v.clone(), k),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                let mut keys: Vec<String> = vec![value::TAG.to_owned()];
                for variant in variants {
                    for field in &variant.fields {
                        let Some(k) = value::key_name(self.interns, field.key) else {
                            return Err((target, value));
                        };
                        if k == "__proto__" {
                            return Err((target, value));
                        }
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
                if keys.len() <= 1 || keys.len() > 12 {
                    return Err((target, value));
                }
                if let Expr::Object(ref entries) = value {
                    let mut unique = std::collections::HashSet::with_capacity(entries.len());
                    let all_known = entries
                        .iter()
                        .all(|(k, _)| keys.contains(k) && unique.insert(k.as_str()));
                    if all_known {
                        let Expr::Object(entries) = value else {
                            unreachable!()
                        };
                        let t = self.bind_temp_if_needed(target, &mut stmts);
                        let any_effect = entries
                            .iter()
                            .any(|(_, v)| super::ast_util::expr_has_side_effect(v));
                        let mut by_key = std::collections::HashMap::with_capacity(entries.len());
                        for (k, v) in entries {
                            let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                            by_key.insert(k, val);
                        }
                        for k in keys {
                            let rhs = by_key.remove(&k).unwrap_or_else(jsast::undefined);
                            stmts.push(jsast::assign_stmt(jsast::member(t.clone(), k), rhs));
                        }
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for k in keys {
                    stmts.push(jsast::assign_stmt(
                        jsast::member(t.clone(), k.clone()),
                        jsast::member(v.clone(), k),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 8 => {
                let len = elems.len();
                if let Expr::Array(ref items) = value {
                    if items.len() == len {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        self.inline_overwrite_array_literal(target, items, &mut stmts);
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for i in 0..len {
                    let idx = jsast::num(i as f64);
                    stmts.push(jsast::assign_stmt(
                        jsast::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Array { element, length }
                if (1..=16).contains(length) && !self.table.needs_clone(*element) =>
            {
                let len = *length as usize;
                if let Expr::Array(ref items) = value {
                    if items.len() == len {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        self.inline_overwrite_array_literal(target, items, &mut stmts);
                        return Ok(stmts);
                    }
                }
                Err((target, value))
            }
            _ => Err((target, value)),
        }
    }

    /// Evaluates `target` then all `items` left-to-right into atoms and writes `t[0..len]`
    /// directly without allocating a temporary JS array literal.
    fn inline_overwrite_array_literal(
        &mut self,
        target: Expr,
        items: Vec<Expr>,
        stmts: &mut Vec<Stmt>,
    ) {
        let t = self.bind_temp_if_needed(target, stmts);
        let any_effect = items.iter().any(super::ast_util::expr_has_side_effect);
        let mut evaluated = Vec::with_capacity(items.len());
        for item in items {
            let val = self.bind_overwrite_field(item, any_effect, stmts);
            evaluated.push(val);
        }
        for (i, val) in evaluated.into_iter().enumerate() {
            stmts.push(jsast::assign_stmt(
                jsast::index(t.clone(), jsast::num(i as f64)),
                val,
            ));
        }
    }

    /// Binds an overwrite field/element value into a temporary unless all sibling fields are
    /// side-effect-free and `expr` only performs pure local scalar ops (cannot alias `target`).
    fn bind_overwrite_field(
        &mut self,
        expr: Expr,
        any_effect: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if !any_effect && is_pure_local_scalar_expr(&expr) {
            expr
        } else {
            self.bind_atom(expr, stmts)
        }
    }

    /// Inlines `__rt.read_array(window_slot, N)` for small scalar arrays (`1 <= N <= 4`) when
    /// neither lazy byte views (`_bv`) nor raw-alloc split blocks (`_split_of`) can be active.
    /// Returning a bare `[B[O], B[O + 1], ...]` array literal lets `rcgjs_object::sroa` strip the
    /// downstream `.slice()` clone and fold `(b => (b[0] | b[1] << 8))(...)` into direct scalar
    /// loads with zero allocations and zero runtime calls.
    fn try_inline_read_array(
        &mut self,
        element: TypeId,
        length: u64,
        pointer: &Expr,
    ) -> Option<Expr> {
        if !self.opts.is_optimized()
            || self.byte_views.raw_byte_derefs
            || self.heap().non_rc_raw_alloc_reachable
            || !(1..=4).contains(&length)
            || self.table.is_indirect(element)
            || self.table.is_zst(element)
        {
            return None;
        }
        if let Expr::Ident(name) = pointer {
            if self.is_proven_window_slot_ident(name, element) {
                let buf = ptr::slot_buf(pointer.clone());
                let off = ptr::slot_off(pointer.clone());
                let items = (0..length)
                    .map(|i| jsast::index(buf.clone(), add_const_offset(&off, i)))
                    .collect();
                return Some(jsast::array(items));
            }
        }
        let (prefix, buf, off) = match_window_slot_parts(pointer)?;
        if length == 1 {
            let arr = jsast::array(vec![jsast::index(buf.clone(), off.clone())]);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        if is_cheap_pure_slot_expr(buf) && is_cheap_pure_slot_expr(off) {
            let items = (0..length)
                .map(|i| jsast::index(buf.clone(), add_const_offset(off, i)))
                .collect();
            let arr = jsast::array(items);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        let mut seq = prefix.to_vec();
        let buf_expr =
            if matches!(buf, Expr::Ident(_)) && !super::ast_util::expr_has_side_effect(off) {
                buf.clone()
            } else {
                let id = jsast::id(self.alloc_temp());
                seq.push(jsast::assign(id.clone(), buf.clone()));
                id
            };
        let off_expr = if matches!(off, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
            off.clone()
        } else {
            let id = jsast::id(self.alloc_temp());
            seq.push(jsast::assign(id.clone(), off.clone()));
            id
        };
        let items = (0..length)
            .map(|i| jsast::index(buf_expr.clone(), add_const_offset(&off_expr, i)))
            .collect();
        seq.push(jsast::array(items));
        Some(if seq.len() == 1 {
            seq.pop().expect("non-empty sequence")
        } else {
            jsast::seq(seq)
        })
    }

    /// Whether `ident` is a unique SSA local whose defining op is a `PtrToPtr` cast from
    /// `*const/mut E` (or `*const/mut [E]`) to `*const/mut [E; N]` (`N >= 2`), which
    /// `cast_pointer_to_array` always lowers to `{ $b, $o, $w: N }`.
    fn is_proven_window_slot_ident(&self, ident: &str, expected_elem: TypeId) -> bool {
        let mut found: Option<rcgjs_object::jir::repr::ValueId> = None;
        for (&val, name) in &self.plan.names {
            if name == ident {
                if found.is_some() {
                    return false;
                }
                found = Some(val);
            }
        }
        let Some(val) = found else {
            return false;
        };
        if self.plan.cell_names.values().any(|n| n == ident)
            || self.plan.copy_temps.iter().any(|n| n == ident)
        {
            return false;
        }
        let Some((blk, idx)) = self.defs.get(val).and_then(|d| *d) else {
            return false;
        };
        let Some(op) = self
            .func
            .blocks
            .get(rcgjs_object::jir::repr::RBlockId(blk))
            .and_then(|b| b.op(idx as usize))
        else {
            return false;
        };
        let rcgjs_object::jir::repr::OpKind::Cast {
            kind: rcgjs_object::jir::semantic::CastKind::PtrToPtr,
            v,
            from,
            to,
        } = &op.kind
        else {
            return false;
        };
        if self.byte_view(*v).is_some() {
            return false;
        }
        let table = self.table;
        let (Some(from_pointee), Some(to_pointee)) = (table.pointee(*from), table.pointee(*to))
        else {
            return false;
        };
        if value::is_str(table, from_pointee) || value::is_str(table, to_pointee) {
            return false;
        }
        let from_peeled = table.peeled(from_pointee);
        let to_peeled = table.peeled(to_pointee);
        if from_peeled == to_peeled
            || table.is_zst(from_peeled)
            || table.is_zst(to_peeled)
            || table.unsized_tail(from_peeled).is_some()
            || table.unsized_tail(to_peeled).is_some()
        {
            return false;
        }
        let src_elem = match value::kind(table, from_peeled) {
            Some(TypeKind::Slice(el)) => {
                let el_peeled = table.peeled(*el);
                if value::is_str(table, *el)
                    || table.is_zst(el_peeled)
                    || table.unsized_tail(el_peeled).is_some()
                {
                    return false;
                }
                el_peeled
            }
            _ => from_peeled,
        };
        let Some(TypeKind::Array { element, length }) = value::kind(table, to_peeled) else {
            return false;
        };
        *length >= 2
            && table.peeled(*element) == src_elem
            && src_elem == table.peeled(expected_elem)
            && size_of(table, src_elem).is_some()
            && size_of(table, to_peeled).is_some()
    }

    /// `pointer.add(count)` (`ptr.rs::add`).
    pub fn ptr_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee);
        if size == Some(0) {
            return pointer;
        }
        let count_nonzero_const = matches!(count, Expr::Num(n) if n != 0.0);
        let is_array = matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Array { .. })
        );
        let keep_scale = size == Some(1) && !self.byte_views.elide_scale_scalar;
        let reads: &[&str] = if is_array {
            &[BUF, OFF, ptr::WINDOW]
        } else if keep_scale {
            &[BUF, OFF, ptr::SCALE]
        } else {
            &[BUF, OFF]
        };
        let (p_setup, pointer) = self.reread(pointer, reads);
        let (c_setup, count) = if count_nonzero_const {
            (None, count)
        } else {
            self.reread(count, &[])
        };
        let off = jsast::binary(BinOp::Add, ptr::slot_off(pointer.clone()), count.clone());
        let slot = if is_array {
            let plain = ptr::slot(ptr::slot_buf(pointer.clone()), off);
            let win_step =
                jsast::binary(BinOp::Mul, count.clone(), ptr::slot_window(pointer.clone()));
            let win_off = jsast::binary(BinOp::Add, ptr::slot_off(pointer.clone()), win_step);
            let win = jsast::object_of(vec![
                (BUF, ptr::slot_buf(pointer.clone())),
                (OFF, win_off),
                (ptr::WINDOW, ptr::slot_window(pointer.clone())),
            ]);
            jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(pointer.clone()),
                    jsast::undefined(),
                ),
                win,
                plain,
            )
        } else if keep_scale {
            jsast::object_of(vec![
                (BUF, ptr::slot_buf(pointer.clone())),
                (OFF, off),
                (ptr::SCALE, ptr::slot_scale(pointer.clone())),
            ])
        } else {
            ptr::slot(ptr::slot_buf(pointer.clone()), off)
        };
        let result = if count_nonzero_const {
            slot
        } else {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, count, jsast::num(0)),
                pointer,
                slot,
            )
        };
        let mut seq = Vec::new();
        if let Some(s) = p_setup {
            seq.push(s);
        }
        if let Some(s) = c_setup {
            seq.push(s);
        }
        if seq.is_empty() {
            result
        } else {
            seq.push(result);
            jsast::seq(seq)
        }
    }

    /// `pointer.wrapping_add(count)` (`ptr.rs::wrapping_add`).
    pub fn ptr_wrapping_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee).unwrap_or(1);
        if size > 0
            && matches!(
                value::kind(self.table, self.table.peeled(pointee)),
                Some(TypeKind::Array { .. })
            )
        {
            let (p_setup, p) = self.reread(pointer, &[BUF, OFF, ptr::WINDOW]);
            let (c_setup, c) = self.reread(count, &[]);
            let is_win = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, p.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(p.clone()),
                    jsast::undefined(),
                ),
            );
            let win_slot = jsast::object_of(vec![
                (BUF, ptr::slot_buf(p.clone())),
                (
                    OFF,
                    jsast::binary(
                        BinOp::Add,
                        ptr::slot_off(p.clone()),
                        jsast::binary(BinOp::Mul, c.clone(), ptr::slot_window(p.clone())),
                    ),
                ),
                (ptr::WINDOW, ptr::slot_window(p.clone())),
            ]);
            let fallback = jsast::rt_call("offset", vec![p, c, jsast::num(size as f64)]);
            let mut seq = Vec::new();
            if let Some(s) = p_setup {
                seq.push(s);
            }
            if let Some(s) = c_setup {
                seq.push(s);
            }
            let res = jsast::cond(is_win, win_slot, fallback);
            return sequenced_vec(seq, res);
        }
        jsast::rt_call("offset", vec![pointer, count, jsast::num(size as f64)])
    }

    /// `a.offset_from(b)` (`ptr.rs::offset_from`).
    pub fn ptr_offset_from(&self, pointee: TypeId, lhs: Expr, rhs: Expr) -> Expr {
        if size_of(self.table, pointee) == Some(0) {
            return jsast::binary(BinOp::Sub, lhs, rhs);
        }
        jsast::rt_call("offset_from", vec![lhs, rhs])
    }

    /// `lhs == rhs` on two pointers (`ptr.rs::eq`).
    pub fn ptr_eq(&self, pointer_ty: TypeId, lhs: Expr, rhs: Expr) -> Expr {
        let helper = match value::pointee_of(self.table, pointer_ty) {
            Some(pointee)
                if matches!(value::kind(self.table, pointee), Some(TypeKind::Slice(_)))
                    || self.is_fat_str_ptr(pointer_ty) =>
            {
                "slice_ptr_eq"
            }
            Some(pointee)
                if matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Dynamic { .. })
                ) || self.table.unsized_tail(pointee).is_some() =>
            {
                "fat_ptr_eq"
            }
            _ => "ptr_eq",
        };
        jsast::rt_call(helper, vec![lhs, rhs])
    }

    /// `lhs < rhs` and its siblings on two pointers (`ptr.rs::cmp`).
    pub fn ptr_cmp(&self, pointer_ty: TypeId, op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
        let (helper, size) = match value::pointee_of(self.table, pointer_ty) {
            Some(pointee)
                if matches!(value::kind(self.table, pointee), Some(TypeKind::Slice(_)))
                    || self.is_fat_str_ptr(pointer_ty) =>
            {
                let elem_size = match value::kind(self.table, pointee) {
                    Some(TypeKind::Slice(elem)) => size_of(self.table, *elem).unwrap_or(1),
                    _ => 1,
                };
                ("slice_ptr_cmp", elem_size)
            }
            Some(pointee)
                if matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Dynamic { .. })
                ) || self.table.unsized_tail(pointee).is_some() =>
            {
                ("fat_ptr_cmp", 1)
            }
            Some(pointee) => ("ptr_cmp", size_of(self.table, pointee).unwrap_or(1)),
            None => ("ptr_cmp", 1),
        };
        jsast::binary(
            op,
            jsast::rt_call(helper, vec![lhs, rhs, jsast::num(size as f64)]),
            jsast::num(0),
        )
    }

    /// The address of `pointer` (`ptr.rs::addr`).
    pub fn ptr_addr(&self, pointee: TypeId, pointer: Expr) -> Expr {
        let elem = match value::kind(self.table, self.table.peeled(pointee)) {
            Some(TypeKind::Slice(el)) => *el,
            _ => pointee,
        };
        let size = size_of(self.table, elem).unwrap_or(1).max(1);
        jsast::rt_call("addr", vec![pointer, jsast::num(size as f64)])
    }

    /// Whether a single-element `copy`/`copy_nonoverlapping` for `pointee` can lower directly to
    /// an inline slot load/store (zero shim calls, zero slot-record allocations).
    pub(super) fn can_inline_copy_one(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        heap.typed_heap_enabled
            && !heap.non_rc_raw_alloc_reachable
            && !self.byte_views.raw_byte_derefs
            && self.byte_views.elide_scale_scalar
            && !heap.needs_box_tracking(self.table, pointee)
            && !self.interns.contains_str("__proto__")
            && self.soa_layout(pointee).is_none()
            && is_slot_pointee(self.table, pointee)
            && !matches!(
                value::kind(self.table, pointee),
                Some(TypeKind::Array { .. })
            )
    }

    /// Lowers a single-element `copy`/`copy_nonoverlapping` whose `src` is a bare indirect
    /// reference (eliding `__rt.box`) directly into a clone + `deref_write` into `dst`.
    pub fn ptr_copy_one_from_ref(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src_ref: Expr,
    ) -> Res<Vec<Stmt>> {
        if self.table.is_zst(pointee) {
            return Ok(Vec::new());
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return Ok(self.soa_ptr_copy(layout, dst, src_ref, jsast::num(1), true));
        }
        let mut stmts = Vec::new();
        let src_val = if self.table.needs_clone(pointee) {
            let (bind, tmp) = self.temp(src_ref);
            stmts.push(bind);
            value::clone_expr_with(self.table, self.interns, pointee, tmp, self.nested_clone)
        } else {
            src_ref
        };
        let dst_expr = if matches!(dst, Expr::Ident(_))
            || matches!(unwrap_offset_cond(dst.clone()), Expr::Object(_))
        {
            dst
        } else {
            let (bind, id) = self.temp(dst);
            stmts.push(bind);
            id
        };
        stmts.extend(self.deref_write(pointee, dst_expr, src_val)?);
        Ok(stmts)
    }

    /// `ptr::copy`/`copy_nonoverlapping` as a statement (`ptr.rs::copy`).
    pub fn ptr_copy(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        count: Expr,
        overlapping: bool,
        count_is_one: bool,
    ) -> Vec<Stmt> {
        if self.table.is_zst(pointee) {
            return Vec::new();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_ptr_copy(layout, dst, src, count, count_is_one);
        }
        if (count_is_one || count == jsast::num(1)) && self.can_inline_copy_one(pointee) {
            let src_elem = slot_element_read(self, src);
            let dst_elem = slot_element_unwrapped(self, dst);
            if self.table.needs_clone(pointee) {
                let (bind, val) = self.temp(src_elem);
                let cloned = value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    val,
                    self.nested_clone,
                );
                return vec![bind, jsast::assign_stmt(dst_elem, cloned)];
            }
            return vec![jsast::assign_stmt(dst_elem, src_elem)];
        }
        let name = if overlapping {
            "copy"
        } else {
            "copy_nonoverlapping"
        };
        let mut args = vec![dst, src, count];
        if self.table.needs_clone(pointee) {
            args.push(jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    jsast::id(CLONE_PARAM),
                    self.nested_clone,
                ),
            ));
            if self.can_direct_plain_store(pointee) {
                args.push(Expr::Bool(true));
            }
        }
        vec![jsast::expr_stmt(jsast::rt_call(name, args))]
    }

    /// `&value as *const T` (`ptr.rs::ref_to_raw`).
    pub fn ref_to_raw(&self, pointee: TypeId, reference: Expr) -> Expr {
        if self.soa_layout(pointee).is_some() {
            return reference;
        }
        if self.table.unsized_tail(pointee).is_some() {
            return jsast::rt_call("tail_raw", vec![reference]);
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return reference;
        }
        match reference {
            Expr::Index(base, key) => ptr::slot(*base, *key),
            Expr::Member(base, name) => ptr::slot(*base, jsast::string(name)),
            reference => jsast::rt_call("box", vec![reference]),
        }
    }

    /// `&*raw` (`ptr.rs::raw_to_ref`).
    pub fn raw_to_ref(&mut self, pointee: TypeId, raw: Expr) -> Expr {
        if self.soa_layout(pointee).is_some() {
            return raw;
        }
        if self.table.unsized_tail(pointee).is_some() {
            let heap = self.heap();
            if heap.typed_heap_enabled
                && !heap.raw_alloc_reachable
                && !heap.needs_box_tracking(self.table, pointee)
            {
                let (setup, raw_ref) = self.reread(raw, &[PTR, META]);
                let ptr_slot = jsast::member(raw_ref.clone(), PTR);
                let record = jsast::index(ptr::slot_buf(ptr_slot.clone()), ptr::slot_off(ptr_slot));
                let fat =
                    jsast::object_of(vec![(PTR, record), (META, jsast::member(raw_ref, META))]);
                return sequenced(setup, fat);
            }
            return jsast::rt_call("tail_ref", vec![raw]);
        }
        if self.needs_byte_slice_ref() {
            if let Some(TypeKind::Slice(element)) =
                value::kind(self.table, self.table.peeled(pointee))
            {
                if let Some(TypeKind::Integer { bits: 8, signed }) =
                    value::kind(self.table, self.table.peeled(*element))
                {
                    let mut args = vec![raw];
                    if *signed {
                        args.push(Expr::Bool(true));
                    }
                    return jsast::rt_call("byte_slice_ref", args);
                }
            }
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return raw;
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(self.table, pointee) {
            let mut args = vec![raw, jsast::num(*length as f64)];
            if let Some(elem_size) = size_of(self.table, *element).filter(|&s| s > 0) {
                args.push(jsast::num(elem_size as f64));
            }
            return jsast::rt_call("array_ref", args);
        }
        // Homogeneous-byte indirect aggregates (e.g. `generic_array::GenericArray<u8, N>`) may
        // be dereferenced through `&mut *MaybeUninit<Self>::uninit().as_mut_ptr()` before their
        // bytes are written (`ArrayBuilder::iter_position`). Lazily materialize the aggregate
        // skeleton in the slot when reading `undefined` so downstream `box`/`pod_byte_view`
        // aliases the slot in place.
        if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
            super::pod_codec::classify_pod_byte_dag(self.table, self.interns, pointee)
        {
            match unwrap_rt_box(unwrap_offset_cond(raw)) {
                Ok((prefix, inner)) => return sequenced_vec(prefix, inner),
                Err(raw) => return jsast::rt_call("pod_init_ref", vec![raw, dag]),
            }
        }
        if let Some((_, _, dag)) =
            super::pod_codec::classify_pod_elem_dag_auto(self.table, self.interns, pointee)
        {
            match unwrap_rt_box(unwrap_offset_cond(raw)) {
                Ok((prefix, inner)) => return sequenced_vec(prefix, inner),
                Err(raw) => return jsast::rt_call("pod_init_ref", vec![raw, dag]),
            }
        }
        slot_element_read(self, raw)
    }

    /// The zero element factory `__rt.unscale`/`retype` take (`alloc_support.rs::zero_factory`).
    pub(super) fn zero_factory(&self, ty: TypeId) -> Expr {
        match value::zero_value_for_heap(
            self.table,
            self.interns,
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        ) {
            Some(value) => jsast::arrow(Vec::new(), value),
            None => jsast::null(),
        }
    }

    /// The header factory `__rt.retype_rc` takes (`alloc_support.rs::header_factory`).
    fn header_factory(&self, ty: TypeId) -> Expr {
        let table = self.table;
        let Some(tail) = table.unsized_tail(ty) else {
            return jsast::null();
        };
        let peeled = table.peeled(ty);
        let Some(TypeKind::Adt { variants, .. }) = table.get(peeled).map(|d| &d.kind) else {
            return jsast::null();
        };
        let Some(variant) = variants.first() else {
            return jsast::null();
        };
        let mut entries = Vec::new();
        for (index, field) in variant.fields.iter().enumerate() {
            if index as u32 == tail.field || table.is_zst(field.ty) {
                continue;
            }
            let (Some(zero), Some(key)) = (
                value::zero_value_for_heap(
                    table,
                    self.interns,
                    field.ty,
                    self.heap().native_string_enabled,
                    self.heap().native_vec_enabled,
                ),
                value::key_name(self.interns, field.key),
            ) else {
                return jsast::null();
            };
            entries.push((key, zero));
        }
        jsast::arrow(Vec::new(), jsast::object(entries))
    }

    /// A fat pointer built from its two halves (`ptr.rs::build_fat`).
    ///
    /// `AggregateKind::RawPtr` accepts any thin pointer as its data operand, so rustc's MIR
    /// optimizer routinely folds away intermediate `PtrToPtr` casts such as
    /// `*mut MaybeUninit<[T; N]> -> *mut MaybeUninit<T>` before building `*mut [MaybeUninit<T>]`.
    /// When `data_ty` is known, convert `data` from its actual pointee to the target data pointer's
    /// pointee through [`Self::cast_pointer`] before wrapping it in a slice, `str`, or thin result.
    pub fn build_fat(
        &mut self,
        pointee: TypeId,
        mutable: bool,
        data_ty: Option<TypeId>,
        data: Expr,
        meta: Expr,
    ) -> Res<Expr> {
        let table = self.table;
        let data_is_mut_str = data_ty.is_some_and(|dt| self.is_fat_str_ptr(dt));
        let (from_pointee, data) = if data_is_mut_str {
            let (setup, s) = self.reread(data, &[BUF, OFF]);
            let u8_ty = table
                .descriptors()
                .iter()
                .find(|d| {
                    matches!(
                        d.kind,
                        TypeKind::Integer {
                            signed: false,
                            bits: 8
                        }
                    )
                })
                .map(|d| d.id);
            (
                u8_ty,
                sequenced(setup, ptr::slot(ptr::slot_buf(s.clone()), ptr::slot_off(s))),
            )
        } else {
            (data_ty.and_then(|ty| value::pointee_of(table, ty)), data)
        };
        let raw_data = |data: Expr| -> Expr {
            if let (Some(dt), Some(fp)) = (data_ty, from_pointee) {
                if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. }))
                    && !matches!(
                        value::kind(table, fp),
                        Some(TypeKind::Array { .. } | TypeKind::Slice(_) | TypeKind::Str)
                    )
                {
                    return self.ref_to_raw(fp, data);
                }
            }
            data
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
            Some(TypeKind::Slice(element)) => match value::kind(table, *element) {
                // Zero-sized elements are stored nowhere, so the record keeps the data pointer
                // itself as its `buf`: what `as_ptr` and every element pointer answer, exactly as
                // a `SliceView` over a thin pointer spells it. Nothing is normalized or asked.
                _ if table.is_zst(*element) => Ok(ptr::fat_slice(data, jsast::num(0), meta)),
                Some(TypeKind::Array { length, .. }) => {
                    let data = match from_pointee {
                        Some(fp)
                            if table.peeled(fp) != table.peeled(*element)
                                && matches!(
                                    value::kind(table, fp),
                                    Some(TypeKind::Array { .. })
                                ) =>
                        {
                            self.cast_pointer(fp, *element, data)?
                        }
                        _ => data,
                    };
                    Ok(jsast::rt_call(
                        "chunk_slice",
                        vec![data, meta, jsast::num(*length as f64)],
                    ))
                }
                _ => {
                    let byte_tag = match value::kind(table, *element) {
                        Some(TypeKind::Integer {
                            signed: false,
                            bits: 8,
                        }) => Some(1.0),
                        Some(TypeKind::Integer {
                            signed: true,
                            bits: 8,
                        }) => Some(-1.0),
                        _ => None,
                    };
                    let data = match from_pointee {
                        Some(fp) => self.cast_slice_data(fp, *element, raw_data(data))?,
                        None if data_is_mut_str => {
                            let size = size_of(table, *element).unwrap_or(1);
                            let mut thin_args = vec![data, jsast::num(size as f64)];
                            if matches!(
                                value::kind(table, table.peeled(*element)),
                                Some(TypeKind::Integer {
                                    signed: true,
                                    bits: 8
                                })
                            ) {
                                thin_args.push(jsast::boolean(true));
                            }
                            jsast::rt_call("thin", thin_args)
                        }
                        None => data,
                    };
                    let use_sfp = self.heap().typed_heap_enabled
                        && self.byte_views.elide_scale_scalar
                        && !self.byte_views.raw_byte_derefs;
                    if use_sfp {
                        Ok(jsast::rt_call("sfp", vec![data, meta]))
                    } else {
                        let (setup, meta_ref) = if byte_tag.is_some()
                            && self.byte_views.raw_byte_derefs
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            self.reread(meta, &[])
                        } else {
                            (None, meta)
                        };
                        let data = if byte_tag.is_some()
                            && self.byte_views.raw_byte_derefs
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            jsast::rt_call("pod_field_byte", vec![data, meta_ref.clone()])
                        } else {
                            data
                        };
                        let mut arguments = vec![data, meta_ref];
                        if let Some(tag) = byte_tag {
                            arguments.push(jsast::num(tag));
                        }
                        Ok(sequenced(
                            setup,
                            jsast::rt_call("slice_from_parts", arguments),
                        ))
                    }
                }
            },
            Some(TypeKind::Str) => {
                let data = match from_pointee {
                    Some(fp) => self.cast_to_byte_ptr(fp, raw_data(data), 0)?,
                    None => data,
                };
                if mutable {
                    let use_sfp = self.heap().typed_heap_enabled
                        && self.byte_views.elide_scale_scalar
                        && !self.byte_views.raw_byte_derefs;
                    if use_sfp {
                        Ok(jsast::rt_call("sfp", vec![data, meta]))
                    } else {
                        Ok(jsast::rt_call(
                            "slice_from_parts",
                            vec![data, meta, jsast::num(1.0)],
                        ))
                    }
                } else {
                    let (setup, data) = self.reread(data, &[BUF, OFF]);
                    let decoded = jsast::rt_call(
                        "bytes_str",
                        vec![ptr::slot_buf(data.clone()), ptr::slot_off(data), meta],
                    );
                    Ok(sequenced(setup, decoded))
                }
            }
            _ if table.get(pointee).is_some_and(|d| d.layout.sized) => match from_pointee {
                Some(fp) => self.cast_pointer(fp, pointee, raw_data(data)),
                None => {
                    let size = size_of(table, pointee).unwrap_or(0);
                    let mut args = vec![data, jsast::num(size as f64)];
                    if matches!(
                        value::kind(table, table.peeled(pointee)),
                        Some(TypeKind::Integer {
                            signed: true,
                            bits: 8
                        })
                    ) {
                        args.push(Expr::Bool(true));
                    }
                    Ok(jsast::rt_call("thin", args))
                }
            },
            _ => {
                let tail_kind = table
                    .unsized_tail(pointee)
                    .and_then(|tail| value::kind(table, tail.ty).cloned());
                match tail_kind {
                    Some(TypeKind::Slice(element)) => match size_of(table, element) {
                        Some(element_size) => Ok(jsast::rt_call(
                            "retype_rc",
                            vec![
                                data,
                                self.header_factory(pointee),
                                jsast::num(element_size as f64),
                                meta,
                            ],
                        )),
                        None => Err(decline(
                            OpClass::Rvalue,
                            "a fat pointer to a struct whose slice tail element has no size cannot be rebuilt from a thin data pointer",
                        )),
                    },
                    Some(TypeKind::Str) => Ok(jsast::rt_call(
                        "retype_rc",
                        vec![
                            data,
                            self.header_factory(pointee),
                            jsast::num(1.0),
                            meta,
                        ],
                    )),
                    Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
                    _ => Err(decline(
                        OpClass::Rvalue,
                        "a fat pointer to a struct without a slice, `str`, or `dyn` tail cannot be rebuilt from a thin data pointer",
                    )),
                }
            }
        }
    }

    /// Converts the thin data operand of a `Slice(element)` fat-pointer build from `from_pointee`
    /// to `element`.
    ///
    /// A 1-byte source pointer (`*mut u8` from `Global::allocate` / `Rc::allocate_for_slice` or a
    /// folded byte offset) uses `__rt.thin` rather than `__rt.unscale*` so a fresh heap block is
    /// not prematurely retyped or zero-filled before a subsequent `__rt.retype_rc` reshapes it,
    /// while scaled byte views (`p.sc !== undefined`) are still unscaled to element units.
    fn cast_slice_data(&mut self, from_pointee: TypeId, element: TypeId, data: Expr) -> Res<Expr> {
        let table = self.table;
        let mut from = table.peeled(from_pointee);
        let mut depth = 0;
        while let Some(TypeKind::Slice(inner)) = value::kind(table, from) {
            from = table.peeled(*inner);
            depth += 1;
            if depth >= CAST_DEPTH {
                break;
            }
        }
        let to = table.peeled(element);
        if from == to {
            return Ok(data);
        }
        if size_of(table, from) == Some(1) && !table.is_indirect(from) {
            if let Some(size) = size_of(table, to) {
                if size > 1 {
                    let data = if !self.byte_views.elide_scale_scalar {
                        jsast::rt_call(
                            "pod_field_unwrap",
                            vec![
                                data,
                                jsast::num(size as f64),
                                jsast::num(type_fp(table, to) as f64),
                            ],
                        )
                    } else {
                        data
                    };
                    return Ok(jsast::rt_call("thin", vec![data, jsast::num(size as f64)]));
                }
            }
        }
        self.cast_pointer(from_pointee, element, data)
    }

    /// Converts a raw pointer with pointee `from_pointee` into a byte-element pointer for `str`
    /// reconstruction (`build_fat` on `TypeKind::Str`), without needing a standalone `u8`
    /// [`TypeId`] in the type table.
    fn cast_to_byte_ptr(&mut self, from_pointee: TypeId, value: Expr, depth: u32) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Err(decline(
                OpClass::Cast,
                format!(
                    "a pointer cast from pointee {:032x} to `u8` exceeded cast depth",
                    from_pointee.0
                ),
            ));
        }
        let from = table.peeled(from_pointee);
        if table.byte_element(from) {
            return Ok(value);
        }
        if table.is_zst(from) {
            return Ok(jsast::rt_call("thin", vec![value, jsast::num(1.0)]));
        }
        match value::kind(table, from) {
            Some(TypeKind::Str) => {
                if self.fat_str {
                    let (setup, sb) = self.reread(value, &[BUF, OFF]);
                    Ok(sequenced(
                        setup,
                        ptr::slot(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)),
                    ))
                } else {
                    Ok(self.str_to_byte_ptr(value))
                }
            }
            Some(TypeKind::Slice(element)) => self.cast_to_byte_ptr(*element, value, depth + 1),
            Some(TypeKind::Array { element, length }) => {
                let unwindowed = Self::lower_unwindow(value, *length);
                self.cast_to_byte_ptr(*element, unwindowed, depth + 1)
            }
            _ => {
                if let Some((field_ty, key)) = self.sole_field(from) {
                    let projected = self.project_field(value, key);
                    return self.cast_to_byte_ptr(field_ty, projected, depth + 1);
                }
                if let Some(size) = size_of(table, from) {
                    if size > 1 {
                        return Ok(jsast::rt_call(
                            "scale",
                            vec![value, jsast::num(size as f64)],
                        ));
                    }
                }
                Ok(value)
            }
        }
    }

    /// `s.as_bytes()` (`ptr.rs::str_to_bytes`).
    ///
    /// When folding `__rt.bytes_str(buf, off, len)` straight back into a byte slice, wrap it in
    /// `__rt.byte_slice_ref(...)` so a fresh 1-byte heap allocation (`Box::<str>::from`) commits
    /// `block.fresh = false` before any downstream `__rt.unscale_scalar` (e.g. `is_ascii::runtime`).
    pub fn str_to_bytes(&self, string: Expr) -> Expr {
        let (pre, tail) = peel_seq(string);
        match bytes_str_args(tail) {
            Ok((buf, off, len)) => {
                let slice = ptr::fat_slice(buf, off, len);
                let slice = if self.needs_byte_slice_ref() {
                    jsast::rt_call("byte_slice_ref", vec![slice])
                } else {
                    slice
                };
                sequenced_vec(pre, slice)
            }
            Err(tail) => jsast::rt_call("str_bytes", vec![sequenced_vec(pre, tail)]),
        }
    }

    /// `s.as_ptr()` (`ptr.rs::str_to_byte_ptr`).
    pub fn str_to_byte_ptr(&mut self, string: Expr) -> Expr {
        let bytes = self.str_to_bytes(string);
        let (setup, sb) = self.reread(bytes, &[BUF, OFF]);
        sequenced(
            setup,
            ptr::slot(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)),
        )
    }

    /// Fresh unmemoized byte view (`ptr.rs::str_to_bytes_mut`) for casting an immutable `&str` /
    /// `*const str` into a mutable byte or `str` pointer, so any write through the detached copy
    /// cannot surface in the memoized view of an equal string.
    pub fn str_to_bytes_mut(&self, string: Expr) -> Expr {
        jsast::rt_call("str_bytes_mut", vec![string])
    }

    /// `str::from_utf8_unchecked(v)` (`ptr.rs::bytes_to_str`).
    pub fn bytes_to_str(&mut self, bytes: Expr) -> Expr {
        let (setup, bytes) = self.reread(bytes, &[BUF, OFF, LEN]);
        let decoded = jsast::rt_call(
            "bytes_str",
            vec![
                ptr::slot_buf(bytes.clone()),
                ptr::slot_off(bytes.clone()),
                ptr::slot_len(bytes),
            ],
        );
        sequenced(setup, decoded)
    }

    /// `__rt.str_len(s)` (`ptr.rs::str_len`).
    pub fn str_len(&self, string: Expr) -> Expr {
        let (mut pre, tail) = peel_seq(string);
        match tail {
            Expr::Str(s) => sequenced_vec(
                pre,
                jsast::num(crate::lower::bstr::literal_len_for(&s, self.bstr_enabled()) as f64),
            ),
            other => match bytes_str_args(other) {
                Ok((buf, off, len)) => {
                    if !jsast::is_droppable(&buf) {
                        pre.push(buf);
                    }
                    if !jsast::is_droppable(&off) {
                        pre.push(off);
                    }
                    sequenced_vec(pre, len)
                }
                Err(tail) => jsast::rt_call("str_len", vec![sequenced_vec(pre, tail)]),
            },
        }
    }

    /// The length of a fat slice (`ptr.rs::slice_len`): `slice.len`, except over a `&str`'s byte
    /// view, where `__rt.str_bytes(s).len` is `__rt.str_len(s)`. `str::len` is
    /// `self.as_bytes().len()`, and a length needs no bytes.
    pub fn slice_len(&self, slice: Expr) -> Expr {
        let (pre, tail) = peel_seq(slice);
        if !self.byte_views.raw_byte_derefs {
            if let Expr::Call(ref callee, ref args) = tail {
                if matches!(rt_member(callee), Some("sfp" | "slice_from_parts"))
                    && (args.len() == 2 || args.len() == 3)
                    && jsast::is_droppable(&args[0])
                    && args.get(2).is_none_or(jsast::is_droppable)
                {
                    let len = args[1].clone();
                    return sequenced_vec(pre, len);
                }
            }
        }
        match str_bytes_operand(tail) {
            Ok(string) => self.str_len(sequenced_vec(pre, string)),
            Err(Expr::Object(entries)) if jsast::folds_property(&entries, LEN) => {
                sequenced_vec(pre, ptr::slot_len(Expr::Object(entries)))
            }
            Err(tail) => ptr::slot_len(sequenced_vec(pre, tail)),
        }
    }

    /// The `str` arms of the pointer cast matrix over two pointee types (`ptr.rs::cast_str`);
    /// `None` when neither side is a `str`.
    pub fn cast_str(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Option<Res<Expr>> {
        let default_repr = if self.fat_str {
            StrPtrRepr::FatConst
        } else {
            StrPtrRepr::RefConst
        };
        self.cast_str_as(
            from_pointee,
            to_pointee,
            value,
            (default_repr, default_repr),
        )
    }

    /// [`Self::cast_str`], told the representation and mutability of both pointer types:
    /// - `&str` (`RefConst`) is a JavaScript string;
    /// - `&mut str`, `*const str`, `*mut str`, `NonNull<str>`, `Unique<str>`, `Box<str>`
    ///   (`FatConst` / `FatMut`) are live `{ buf, off, len }` UTF-8 byte slices.
    ///
    /// Crossing from an immutable `FatSlice` (`*const str` / `NonNull<str>` / `Box<str>`) to a
    /// mutable target (`*mut str` / `&mut str` / `*mut [u8]` / `&mut [u8]` / `*mut u8`) routes
    /// through `__rt.detach_str_memo`: live heap/stack buffers pass through unchanged, while
    /// memoized views from `__rt.str_bytes`/`__rt.bstr_bytes` detach so writes cannot corrupt the
    /// global memo for unrelated string uses.
    fn cast_str_as(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        (from_repr, to_repr): (StrPtrRepr, StrPtrRepr),
    ) -> Option<Res<Expr>> {
        let table = self.table;
        let (from_str, to_str) = (
            value::is_str(table, from_pointee),
            value::is_str(table, to_pointee),
        );
        if !from_str && !to_str {
            return None;
        }
        let detach_if_const_to_mut = |v: Expr| {
            if !from_repr.is_mut() && to_repr.is_mut() {
                jsast::rt_call("detach_str_memo", vec![v])
            } else {
                v
            }
        };
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: a `str` \
                 is a JavaScript string, whose only byte view is the UTF-8 one `as_bytes` produces",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        Some(match (from_str, to_str) {
            (true, true) => Ok(match (from_repr, to_repr) {
                (StrPtrRepr::RefConst, StrPtrRepr::RefConst) => value,
                (StrPtrRepr::FatConst, StrPtrRepr::FatMut) => {
                    jsast::rt_call("detach_str_memo", vec![value])
                }
                (
                    StrPtrRepr::FatConst | StrPtrRepr::FatMut,
                    StrPtrRepr::FatConst | StrPtrRepr::FatMut,
                ) => value,
                (StrPtrRepr::FatConst | StrPtrRepr::FatMut, StrPtrRepr::RefConst) => {
                    self.bytes_to_str(value)
                }
                (StrPtrRepr::RefConst, StrPtrRepr::FatMut) => self.str_to_bytes_mut(value),
                (StrPtrRepr::RefConst, StrPtrRepr::FatConst) => self.str_to_bytes(value),
            }),
            (true, false) if from_repr.is_fat() => match value::kind(table, to_pointee) {
                Some(TypeKind::Slice(element)) if value::is_u8(table, *element) => {
                    Ok(detach_if_const_to_mut(value))
                }
                _ if value::is_u8(table, to_pointee) || table.is_zst(to_pointee) => {
                    let (setup, sb) = self.reread(detach_if_const_to_mut(value), &[BUF, OFF]);
                    Ok(sequenced(
                        setup,
                        ptr::slot(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)),
                    ))
                }
                _ => unsupported(self),
            },
            (true, false) => match value::kind(table, to_pointee) {
                Some(TypeKind::Slice(element)) if value::is_u8(table, *element) => {
                    Ok(if to_repr.is_mut() {
                        self.str_to_bytes_mut(value)
                    } else {
                        self.str_to_bytes(value)
                    })
                }
                _ if value::is_u8(table, to_pointee) => Ok(if to_repr.is_mut() {
                    let bytes = self.str_to_bytes_mut(value);
                    let (setup, sb) = self.reread(bytes, &[BUF, OFF]);
                    sequenced(
                        setup,
                        ptr::slot(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)),
                    )
                } else {
                    self.str_to_byte_ptr(value)
                }),
                _ => unsupported(self),
            },
            (false, true) => match value::kind(table, from_pointee) {
                Some(TypeKind::Slice(element)) if table.byte_element(*element) => {
                    Ok(if to_repr.is_fat() {
                        detach_if_const_to_mut(value)
                    } else {
                        self.bytes_to_str(value)
                    })
                }
                _ => unsupported(self),
            },
            (false, false) => Ok(value),
        })
    }

    /// [`Self::cast_str`] over two **pointer** types (`ptr.rs::cast_str_ptr`), plus lazy
    /// live-address provenance recovery for integer -> sized raw pointer casts.
    pub fn cast_str_ptr(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
    ) -> Option<Res<Expr>> {
        if self
            .table
            .int_info(self.table.peeled(from_ty))
            .is_some_and(|(signed, bits)| !signed && bits == 32)
            && value::is_raw(self.table, to_ty)
        {
            if let Some(to_pointee) = value::pointee_of(self.table, to_ty) {
                if let Some(size) = size_of(self.table, self.table.peeled(to_pointee)) {
                    if size > 0 && !matches!(value, Expr::Num(n) if (0.0..4096.0).contains(&n)) {
                        return Some(Ok(jsast::rt_call(
                            "resolve_addr",
                            vec![value, jsast::num(size as f64)],
                        )));
                    }
                }
            }
        }
        let from_pointee = value::pointee_of(self.table, from_ty)?;
        let to_pointee = value::pointee_of(self.table, to_ty)?;
        let from_repr = StrPtrRepr::from_ptr_ty(self.table, from_ty, self.fat_str);
        let to_repr = StrPtrRepr::from_ptr_ty(self.table, to_ty, self.fat_str);
        self.cast_str_as(from_pointee, to_pointee, value, (from_repr, to_repr))
    }

    /// `value as *const to_pointee` (`ptr.rs::cast_pointer`).
    pub fn cast_pointer(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        if let Some(converted) = self.cast_str(from_pointee, to_pointee, value.clone()) {
            return converted;
        }
        self.cast_pointer_at(from_pointee, to_pointee, value, 0)
    }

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

    fn cast_pointer_at(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pointee),
                self.type_display(to_pointee),
            )));
        }
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        if from == to {
            if table.crosses_transparent_union(from_pointee)
                && !table.crosses_transparent_union(to_pointee)
            {
                if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
                {
                    return Ok(jsast::rt_call("pod_init_slot", vec![value, dag]));
                }
                if let Some((_, _, dag)) =
                    super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, to)
                {
                    return Ok(jsast::rt_call("pod_init_slot", vec![value, dag]));
                }
            }
            return Ok(value);
        }
        if table.is_zst(to) {
            // A slice of zero-sized elements holds them nowhere: its `buf` is the data pointer it
            // was built from, which is the one address every element has (`place.rs`,
            // `JsPlace::Unit`). `as_ptr`, `cast::<()>` and `addr_eq` all answer it.
            if let Some(TypeKind::Slice(element)) = value::kind(table, from) {
                if table.is_zst(*element) {
                    return Ok(ptr::slot_buf(value));
                }
            }
            // Casting a raw pointer to `*const ()` / `*mut ()` is not a dereference: a raw pointer
            // to an indirect aggregate or array may be null (`0`), dangling (`4`/`8`, e.g. empty
            // `Vec::as_mut_ptr()` passed into `NonNull::new_unchecked::precondition_check` under
            // `-Cdebug-assertions=on`), or point to uninitialized/one-past-the-end storage. Keep
            // the zero-cost `unwrap_rt_box` fast path for `&x as *const T as *const ()`, and route
            // general raw pointers through `__rt.erase_indirect` / `__rt.erase_array`.
            let reference = if self.soa_layout(from).is_none()
                && table.unsized_tail(from).is_none()
                && is_slot_pointee(table, from)
                && table.is_indirect(from)
            {
                match unwrap_rt_box(unwrap_offset_cond(value)) {
                    Ok((prefix, inner)) => sequenced_vec(prefix, inner),
                    Err(raw) => {
                        if let Some(TypeKind::Array { element, length }) = value::kind(table, from)
                        {
                            let mut args = vec![
                                raw,
                                jsast::num(*length as f64),
                                jsast::num(size_of(table, *element).unwrap_or(0) as f64),
                            ];
                            if let Some(total) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(total as f64));
                            }
                            jsast::rt_call("erase_array", args)
                        } else {
                            let mut args = vec![raw];
                            if let Some(size) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(size as f64));
                            }
                            jsast::rt_call("erase_indirect", args)
                        }
                    }
                }
            } else {
                self.raw_to_ref(from, value)
            };
            let reference = if table.unsized_tail(from).is_some()
                || matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
            {
                jsast::member(reference, PTR)
            } else {
                reference
            };
            let (erase_ty, erase_pointee, is_slice_src) = match value::kind(table, from) {
                Some(TypeKind::Slice(element)) => (table.peeled(*element), *element, true),
                _ => (from, from_pointee, false),
            };
            if !is_slice_src && table.is_indirect(erase_ty) {
                if let Some(chain) = self.offset0_strict_prefix_chain(erase_ty) {
                    return Ok(jsast::rt_call("note_prefix", vec![reference, chain]));
                }
            }
            return Ok(match size_of(table, erase_ty) {
                Some(size) if size > 1 && (is_slice_src || !table.is_indirect(erase_ty)) => {
                    let mut arguments = vec![reference, jsast::num(size as f64)];
                    if !table.is_indirect(erase_ty) {
                        if let Some(kind) = self.scalar_view_kind(erase_pointee) {
                            arguments.push(kind);
                        }
                    }
                    jsast::rt_call("erase", arguments)
                }
                _ => reference,
            });
        }
        if table.is_zst(from) {
            // Erasure can carry a scaled byte view or element size (`es`) through `*const ()`.
            // Restore its units just as a sized `aggregate_raw_ptr` does, rather than treating it as a reference.
            return Ok(match size_of(table, to) {
                Some(size) => {
                    let mut args = vec![value, jsast::num(size as f64)];
                    if matches!(
                        value::kind(table, to),
                        Some(TypeKind::Integer {
                            signed: true,
                            bits: 8
                        })
                    ) {
                        args.push(Expr::Bool(true));
                    }
                    jsast::rt_call("thin", args)
                }
                None => self.ref_to_raw(to, value),
            });
        }
        self.cast_pointer_sized(PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
        })
    }

    fn cast_pointer_sized(&mut self, cast: PointerCast) -> Res<Expr> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
        } = cast;
        let table = self.table;
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        if table.unsized_tail(to).is_some() {
            return self.reshape_to_tail(from, to, value);
        }
        if table.unsized_tail(from).is_some() {
            return Ok(jsast::member(value, PTR));
        }
        match (value::kind(table, from), value::kind(table, to)) {
            (Some(TypeKind::Slice(from_element)), Some(TypeKind::Slice(to_element))) => {
                let from_el = table.peeled(*from_element);
                let to_el = table.peeled(*to_element);
                return if size_of(table, from_el) == size_of(table, to_el) {
                    if let Some(converted) = self.cast_equal_size_slice(from_el, to_el, &value) {
                        return Ok(converted);
                    }
                    match (value::kind(table, from_el), value::kind(table, to_el)) {
                        (
                            Some(TypeKind::Integer {
                                signed: false,
                                bits: 8,
                            }),
                            Some(TypeKind::Integer {
                                signed: true,
                                bits: 8,
                            }),
                        ) => Ok(jsast::rt_call("byte_sign", vec![value, Expr::Bool(true)])),
                        (
                            Some(TypeKind::Integer {
                                signed: true,
                                bits: 8,
                            }),
                            Some(TypeKind::Integer {
                                signed: false,
                                bits: 8,
                            }),
                        ) => Ok(jsast::rt_call("byte_sign", vec![value, Expr::Bool(false)])),
                        _ => Ok(value),
                    }
                } else {
                    unsupported(self)
                };
            }
            (Some(TypeKind::Slice(element)), _) => {
                return self.cast_pointer_at(*element, to, value, depth + 1);
            }
            (Some(TypeKind::Dynamic { .. }), _) => {
                return Ok(jsast::rt_call("unref", vec![jsast::member(value, PTR)]));
            }
            (_, Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })) => return unsupported(self),
            (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_))) => {
                // `extern type` pointers are thin opaque pointers with no layout in Rust; casting
                // to/from another thin pointer preserves the raw pointer representation as-is.
                return Ok(value);
            }
            _ => {}
        }
        let (Some(from_size), Some(to_size)) = (size_of(table, from), size_of(table, to)) else {
            return unsupported(self);
        };
        let is_vec_alloc_hook = matches!(
            self.items.get(&self.func.item).and_then(|e| e.standard),
            Some(
                rcgjs_object::jir::semantic::StandardOperation::TypedAlloc
                    | rcgjs_object::jir::semantic::StandardOperation::TypedRealloc
                    | rcgjs_object::jir::semantic::StandardOperation::TypedDealloc
            )
        );
        if let Some(windowed) = self.cast_pointer_to_array(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            &value,
            is_vec_alloc_hook,
        ) {
            return Ok(windowed);
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, from) {
            // Check container-of / `Arc::from_raw` (`*const [T; N] -> *mut ArcInner<[T; N]>`)
            // BEFORE unwindowing the array down to its element type.
            let rev_fields = self.nonzero_offset_fields(to, Some(from));
            if !rev_fields.is_empty() {
                return Ok(jsast::rt_call(
                    "unproject_field",
                    vec![value, self.field_offset_pairs_expr(&rev_fields)],
                ));
            }
            if !(is_vec_alloc_hook && !table.crosses_transparent_union(from_pointee)) {
                let element = *element;
                let unwindowed = Self::lower_unwindow(value, *length);
                return self.cast_pointer_at(element, to, unwindowed, depth + 1);
            }
        }
        if from_size == 1 && to_size == 1 && !table.is_indirect(from) && !table.is_indirect(to) {
            if let Some(zero) = self.non_byte_zero_factory(to_pointee) {
                return Ok(jsast::rt_call("retype", vec![value, jsast::num(1), zero]));
            }
            match (byte_signedness(table, from), byte_signedness(table, to)) {
                (Some(false), Some(true)) => {
                    return Ok(jsast::rt_call("byte_sign", vec![value, Expr::Bool(true)]));
                }
                (Some(true), Some(false)) => {
                    return Ok(jsast::rt_call("byte_sign", vec![value, Expr::Bool(false)]));
                }
                _ => {}
            }
        }
        // Pointer-to-reference cast where the inner referents have distinct JS representations
        // (e.g. `generic_array::transmute::<&GenericArray<u8, N>, &[u8; N]>` casting
        // `*const (&GenericArray<u8, N>) -> *const (&[u8; N])`).
        if from_size == to_size && from_size == 4 {
            if let Some(view) = self.cast_ref_to_pod_byte_array(from, to, &value) {
                return Ok(view);
            }
        }
        if from_size == to_size
            && table.is_indirect(from) == table.is_indirect(to)
            && !is_struct_vs_array_pair(table, from, to)
            && equal_size_tagged_enum_payload_key(table, from, to).is_none()
            && !is_distinct_homogeneous_bytes_pair(table, self.interns, from, to)
            && !is_distinct_homogeneous_elems_pair(table, self.interns, from, to)
        {
            return Ok(value);
        }
        // Equal-size tagged-enum -> offset-0 payload pointer cast (e.g. `Option<String>::as_slice`
        // under `-O`, where rustc folds `(self as *const Option<String>).byte_add(0).cast::<String>()`
        // into a direct `*const Option<String> -> *const String` cast).
        if from_size == to_size {
            if let Some(key) = equal_size_tagged_enum_payload_key(table, from, to) {
                return Ok(jsast::rt_call(
                    "pod_enum_payload",
                    vec![value, self.field_key_expr(key)],
                ));
            }
        }
        // Uninitialized stack scratch buffer cast (e.g. `core::slice::rotate`'s
        // `MaybeUninit::<([usize; 32], [T; 0])>::uninit().as_mut_ptr() as *mut T`): when the
        // aggregate carries a `[T; 0]` alignment marker, check for uninitialized storage BEFORE
        // projecting offset-0 fields (otherwise `T = usize` would dereference `undefined[0]`) and
        // BEFORE byte-scaling (`T = u8`). Initialized values fall through to the exact normal cast.
        if table.is_indirect(from) && has_zero_len_array_of(table, from, to) {
            let p_id = jsast::id("$p");
            let fallback = self
                .cast_initialized_aggregate_ptr(
                    from_pointee,
                    to_pointee,
                    from,
                    to,
                    from_size,
                    to_size,
                    p_id,
                    depth,
                    false,
                )
                .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                .unwrap_or_else(jsast::null);
            return Ok(jsast::rt_call(
                "uninit_cast",
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    fallback,
                ],
            ));
        }
        if let Some(expr) = self.cast_initialized_aggregate_ptr(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            to_size,
            value.clone(),
            depth,
            true,
        ) {
            // For `MaybeUninit<Agg> -> *mut T` with no offset-0 prefix or equal-size POD view
            // (where `cast_initialized_aggregate_ptr` only matched byte-scaling), still allow
            // uninitialized scratch allocation while keeping initialized values on `scale`.
            if table.is_indirect(from)
                && table.crosses_transparent_union(from_pointee)
                && to_size == 1
                && !table.is_indirect(to)
                && !matches!(
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                    Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && self.reproject_to_field(from, to, &value, depth).is_none()
                && self.zero_offset_field(from, to).is_none()
            {
                let fallback = self
                    .cast_initialized_aggregate_ptr(
                        from_pointee,
                        to_pointee,
                        from,
                        to,
                        from_size,
                        to_size,
                        jsast::id("$p"),
                        depth,
                        false,
                    )
                    .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                    .unwrap_or_else(jsast::null);
                return Ok(jsast::rt_call(
                    "uninit_cast",
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        fallback,
                    ],
                ));
            }
            return Ok(expr);
        }
        if table.is_indirect(from) && table.crosses_transparent_union(from_pointee) {
            return Ok(jsast::rt_call(
                "uninit_cast",
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    jsast::null(),
                ],
            ));
        }
        unsupported(self)
    }

    /// Lowers `__rt.unwindow(value, length)` directly to `{ $b: x.f, $o: 0 }` when `value` is a
    /// statically-known field slot `{ $b: x, $o: "f" }` or owned field slot `{ $b: x, $o: k, $f: 1 }`
    /// for a fixed-size `[T; N]` field (never a slice of arrays), or `{ $b: buf, $o: off }` for a
    /// window slot `{ $b: buf, $o: off, $w: N }`.
    fn lower_unwindow(value: Expr, length: u64) -> Expr {
        let (prefix, tail) = peel_seq(value);
        if let Expr::Object(entries) = &tail {
            // 1. Window slot `{ $b: buf, $o: off, $w: N }` -> `{ $b: buf, $o: off }`.
            if let [(k0, buf), (k1, off), (k2, win)] = entries.as_slice() {
                if k0 == BUF
                    && k1 == OFF
                    && k2 == ptr::WINDOW
                    && matches!(win, Expr::Num(_) | Expr::RawNum(_))
                {
                    return sequenced_vec(prefix, ptr::slot(buf.clone(), off.clone()));
                }
                // 2. Owned field slot `{ $b: x, $o: k, $f: 1 }` (struct/tuple/enum owned `[T; N]`
                //    field, never a slice of arrays) -> `{ $b: x.f, $o: 0 }` / `{ $b: x[k], $o: 0 }`.
                if k0 == BUF && k1 == OFF && k2 == ptr::FIELD_OWNED && !is_non_object_literal(buf) {
                    if let Expr::Str(name) = off {
                        let arr = prop_access(buf.clone(), name);
                        return sequenced_vec(prefix, ptr::slot(arr, jsast::num(0.0)));
                    }
                    if matches!(off, Expr::Num(_) | Expr::RawNum(_)) {
                        let arr = jsast::index(buf.clone(), off.clone());
                        return sequenced_vec(prefix, ptr::slot(arr, jsast::num(0.0)));
                    }
                }
            }
            // 3. String-keyed field slot `{ $b: x, $o: "f" }` (from `&x.f as *const [T; N]` or
            //    `project_field`) -> `{ $b: x.f, $o: 0 }`.
            if let [(k0, buf), (k1, Expr::Str(name))] = entries.as_slice() {
                if k0 == BUF && k1 == OFF && !is_non_object_literal(buf) {
                    let arr = prop_access(buf.clone(), name);
                    return sequenced_vec(prefix, ptr::slot(arr, jsast::num(0.0)));
                }
            }
        }
        let orig = sequenced_vec(prefix, tail);
        let args = if length > 0 {
            vec![orig, jsast::num(length as f64)]
        } else {
            vec![orig]
        };
        jsast::rt_call("unwindow", args)
    }

    /// Compile-time fast path for `count == 1` single-field struct chains (`UnsafeCell<usize>`,
    /// `AtomicUsize`, `AtomicPtr`, `Cell<usize>`): emits inline field-chain dereferencing with
    /// `$pr` provenance preservation and lazy fallback to `__rt.pod_elem_view` for uninitialized
    /// slots (`MaybeUninit`) or numeric/non-string pointers.
    fn fold_single_field_pod_elem_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        dag: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        fold_single_field_pod_elem_view_with(table, interns, from, to, value, dag, &mut || {
            self.alloc_temp()
        })
    }

    /// Homogeneous-element aggregate <-> element pointer (`GenericArray<i32, U4> <-> *const i32`)
    /// and equal-or-shrinking aggregate -> aggregate over the same homogeneous leaf type
    /// (`from_size >= to_size`, keeping size-growing struct puns like `Pair -> Triple` a zombie).
    fn cast_pod_elem_aggregate_ptr(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        if !(to_size == 1 && !table.is_indirect(to)) {
            if let Some((count, dag)) =
                super::pod_codec::classify_pod_elem_dag(table, self.interns, from, to, true)
            {
                if count == 1 && allow_temp {
                    if let Some(folded) =
                        self.fold_single_field_pod_elem_view(from, to, value, &dag)
                    {
                        return Some(folded);
                    }
                }
                return Some(jsast::rt_call(
                    "pod_elem_view",
                    vec![value.clone(), jsast::num(count as f64), dag],
                ));
            }
        }
        if !(from_size == 1 && !table.is_indirect(from)) {
            if let Some((count, dag)) =
                super::pod_codec::classify_pod_elem_dag(table, self.interns, to, from, true)
            {
                let view_call = |p: Expr| {
                    jsast::rt_call("pod_unelem_view", vec![p, jsast::num(count as f64), dag])
                };
                if let Some(key) = self.zero_offset_field(to, from) {
                    return Some(jsast::rt_call(
                        "pod_unproject_or",
                        vec![
                            value.clone(),
                            self.field_key_expr(key),
                            jsast::arrow(vec!["$p".to_owned()], view_call(jsast::id("$p"))),
                        ],
                    ));
                }
                return Some(view_call(value.clone()));
            }
        }
        if from != to && from_size >= to_size {
            if let Some((leaf_ty, from_cnt, from_dag)) =
                super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, from)
            {
                if let Some((to_cnt, to_dag)) =
                    super::pod_codec::classify_pod_elem_dag(table, self.interns, to, leaf_ty, true)
                {
                    let elems = jsast::rt_call(
                        "pod_elem_view",
                        vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                    );
                    return Some(jsast::rt_call(
                        "pod_unelem_view",
                        vec![elems, jsast::num(to_cnt as f64), to_dag],
                    ));
                }
            }
        }
        None
    }

    /// The initialized sized-pointer cast rows after array windowing and 1-byte identity checks:
    /// sole-field reprojection, single- and multi-level offset-0 layout-prefix casts, equal-size
    /// POD pointer views (`*const Identifier -> *const NonZero<u64>`), and byte scale/unscale.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee sizes"
    )]
    fn cast_initialized_aggregate_ptr(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: Expr,
        depth: u32,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        // Null/sentinel-niche enum (e.g. `Option<String>`, `Option<Vec<T>>`) stores its `Some`
        // payload directly in the same slot, so casting between `*const Option<T>` and `*const T`
        // at offset 0 is an identity pointer cast (`Option::as_slice`).
        if from_size == to_size
            && (is_niche_payload_pair(table, from, to) || is_niche_payload_pair(table, to, from))
        {
            return Some(value);
        }
        // Homogeneous-byte aggregate -> homogeneous-byte aggregate of distinct layout (e.g.
        // `inout::InOutBuf::into_chunks` casting `*mut GenericArray<u8, U64>` ->
        // `*mut GenericArray<GenericArray<u8, U64>, U1>` or `ParBlocks`): route through
        // `pod_byte_view` + `pod_unbyte_view`, which O(1)-unwraps existing byte-backed views
        // and keeps full bidirectional byte aliasing.
        if from != to && !self.byte_views.elide_scale_scalar {
            if let (
                Some((super::pod_codec::PodByteKind::HomogeneousBytes, from_sz, from_dag)),
                Some((super::pod_codec::PodByteKind::HomogeneousBytes, to_sz, to_dag)),
            ) = (
                super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to),
            ) {
                let bytes = jsast::rt_call(
                    "pod_byte_view",
                    vec![value, jsast::num(from_sz as f64), from_dag],
                );
                return Some(jsast::rt_call(
                    "pod_unbyte_view",
                    vec![bytes, jsast::num(to_sz as f64), to_dag],
                ));
            }
        }
        // Homogeneous-byte aggregate -> byte pointer (`GenericArray<u8, N> -> *const/mut u8`,
        // `#[repr(C)] struct Bytes { a: u8, b: u8 } -> *const/mut u8`) must precede
        // `reproject_to_field` / `zero_offset_field` so 1-byte and multi-byte homogeneous structs
        // expose a contiguous numeric-offset byte view rather than a single string-keyed field.
        if to_size == 1 && !table.is_indirect(to) && !self.byte_views.elide_scale_scalar {
            if let Some(TypeKind::Integer { signed, bits: 8 }) = value::kind(table, to) {
                if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                {
                    let mut arguments = vec![value, jsast::num(size as f64), dag];
                    if *signed {
                        arguments.push(Expr::Bool(true));
                    }
                    return Some(jsast::rt_call("pod_byte_view", arguments));
                }
            }
        }
        if let Some(elem_cast) =
            self.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &value, allow_temp)
        {
            return Some(elem_cast);
        }
        if let Some(reprojected) = self.reproject_to_field(from, to, &value, depth) {
            return Some(reprojected);
        }
        if to_size > 1 || table.is_indirect(to) {
            if let Some(key) = self.zero_offset_field(from, to) {
                return Some(jsast::rt_call(
                    "prefix",
                    vec![
                        value,
                        self.field_key_expr(key),
                        jsast::num(from_size as f64),
                    ],
                ));
            }
        }
        if let Some(key) = self.zero_offset_field(to, from) {
            if from_size == 1 && !table.is_indirect(from) && to_size > 1 {
                let fallback = self.unscale_byte_ptr_to(
                    from_pointee,
                    to_pointee,
                    to,
                    to_size,
                    jsast::id("$p"),
                );
                return Some(jsast::rt_call(
                    "pod_unproject_or",
                    vec![
                        value,
                        self.field_key_expr(key),
                        jsast::arrow(vec!["$p".to_owned()], fallback),
                    ],
                ));
            }
            return Some(jsast::rt_call(
                "unproject",
                vec![value, self.field_key_expr(key)],
            ));
        }
        // Multi-level offset-0 layout-prefix cast (structs/tuples and nested arrays) for non-byte
        // or indirect targets, keeping `*mut StructWithByteArray -> *mut u8` on `__rt.scale` so
        // allocator/dealloc provenance on heap blocks stays intact.
        if to_size > 1 || table.is_indirect(to) {
            if let Some(projected) = self.cast_offset0_prefix(from, to, &value, depth) {
                return Some(projected);
            }
        }
        // Homogeneous-byte or homogeneous-element struct -> `[T; N]` of equal size (e.g.
        // `sha2::compress256` casting `*const GenericArray<u8, U64> -> *const [u8; 64]`, or
        // `generic-array` casting `*const GenericArray<i32, U4> -> *const [i32; 4]`).
        if from_size == to_size && from_size > 0 {
            if let Some(TypeKind::Array { element, length }) = value::kind(table, to) {
                let elem_ty = table.peeled(*element);
                if let Some(TypeKind::Integer { signed, bits: 8 }) = value::kind(table, elem_ty) {
                    if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                    {
                        let mut arguments = vec![value, jsast::num(size as f64), dag];
                        if *signed {
                            arguments.push(Expr::Bool(true));
                        }
                        return Some(jsast::rt_call("pod_byte_array_view", arguments));
                    }
                }
                if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
                    table,
                    self.interns,
                    from,
                    elem_ty,
                    false,
                ) {
                    if count == *length {
                        return Some(jsast::rt_call(
                            "pod_elem_array_view",
                            vec![value, jsast::num(count as f64), dag],
                        ));
                    }
                }
            }
        }
        // Equal-size POD pointer view when JS indirection shapes differ (e.g. `*const Identifier`
        // -> `*const NonZero<u64>` or `*const Pair` -> `*const u32`).
        if from_size == to_size && from_size > 0 {
            if let Some(read_arrow) = super::pod_codec::pod_transmute_arrow(self, from, to, true) {
                let write_arrow = super::pod_codec::pod_transmute_arrow(self, to, from, true)
                    .unwrap_or_else(jsast::null);
                return Some(jsast::rt_call(
                    "pod_view",
                    vec![value, read_arrow, write_arrow],
                ));
            }
        }
        if to_size == 1 && !table.is_indirect(to) {
            if !self.byte_views.elide_scale_scalar {
                if let Some(TypeKind::Integer { signed, bits: 8 }) = value::kind(table, to) {
                    if let Some(kind) = self.scalar_view_kind(from_pointee) {
                        let mut arguments = vec![value, jsast::num(from_size as f64), kind];
                        if *signed {
                            arguments.push(Expr::Bool(true));
                        }
                        return Some(jsast::rt_call("scale_scalar", arguments));
                    }
                    if let Some((super::pod_codec::PodByteKind::MixedBytePtr, size, dag)) =
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                    {
                        let mut arguments = vec![value, jsast::num(size as f64), dag];
                        if *signed {
                            arguments.push(Expr::Bool(true));
                        }
                        return Some(jsast::rt_call("pod_byte_view", arguments));
                    }
                }
            }
            let mut arguments = vec![value, jsast::num(from_size as f64)];
            let clone_arg = self.non_scalar_clone_arg(from_pointee);
            let field_map = if !self.byte_views.elide_scale_scalar {
                self.aggregate_field_layout(from)
            } else {
                None
            };
            if let Some(fm) = field_map {
                arguments.push(clone_arg.unwrap_or_else(jsast::undefined));
                arguments.push(fm);
            } else if let Some(clone) = clone_arg {
                arguments.push(clone);
            }
            return Some(jsast::rt_call("scale", arguments));
        }
        if from_size == 1 && !table.is_indirect(from) {
            let unscaled =
                self.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, value.clone());
            // Pass `None` so `-O`-folded `(ptr as *const u8).sub(offset) as *mut Container`
            // (where the intermediate `*const Field` cast was folded away) still recovers the
            // enclosing container when `_extract_field_back` matches a live field-offset pointer.
            let rev_fields = self.nonzero_offset_fields(to, None);
            if !rev_fields.is_empty() {
                let fallback = self.unscale_byte_ptr_to(
                    from_pointee,
                    to_pointee,
                    to,
                    to_size,
                    jsast::id("$p"),
                );
                return Some(jsast::rt_call(
                    "unproject_field_or",
                    vec![
                        value,
                        self.field_offset_pairs_expr(&rev_fields),
                        jsast::arrow(vec!["$p".to_owned()], fallback),
                    ],
                ));
            }
            return Some(unscaled);
        }
        // Container-of / `Arc::from_raw` / `Rc::from_raw` / `Weak::from_raw`: casting a pointer
        // backed off by `byte_sub(offset_of!(To, field))` from `*const Field` to `*mut To`.
        let rev_fields = self.nonzero_offset_fields(to, Some(from));
        if !rev_fields.is_empty() {
            return Some(jsast::rt_call(
                "unproject_field",
                vec![value, self.field_offset_pairs_expr(&rev_fields)],
            ));
        }
        // Distinct-size multi-byte POD re-striding inside `core::slice::align_to` / `align_to_mut`
        // (e.g. `*const U64 -> *const U64U64U32`). Scoped to `core/src/slice/mod.rs` origins so
        // arbitrary user size-changing struct pointer puns (`Pair -> Triple` in `zombie_reachable`)
        // remain compile-time zombies and all byte-view / `as_chunks` guards stay unchanged.
        if from_size > 1
            && to_size > 1
            && from_size != to_size
            && self.is_slice_align_to_origin()
            && !matches!(value::kind(table, from), Some(TypeKind::Array { .. }))
            && !matches!(value::kind(table, to), Some(TypeKind::Array { .. }))
        {
            if let (Some((pack_from, unpack_from)), Some((pack_to, unpack_to))) = (
                super::pod_codec::pod_pack_unpack_arrows(self, from),
                super::pod_codec::pod_pack_unpack_arrows(self, to),
            ) {
                return Some(jsast::rt_call(
                    "pod_stride_view",
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        pack_from,
                        unpack_to,
                        pack_to,
                        unpack_from,
                    ],
                ));
            }
        }
        None
    }

    /// Whether the current cast originates in `core/src/slice/mod.rs` (`align_to` /
    /// `align_to_mut`), which validates alignment and whole-element bounds before casting.
    fn is_slice_align_to_origin(&self) -> bool {
        self.current_fact()
            .and_then(|fact| self.interns.str(fact.file))
            .is_some_and(|file| file.ends_with("core/src/slice/mod.rs"))
    }

    /// Windows a thin pointer into a `*const/mut [E; N]` slot when `from` matches `E` or is a
    /// 1-byte pointer re-keyed to `E` (`ptr.rs::cast_pointer_to_array`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee size and hook flag"
    )]
    fn cast_pointer_to_array(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        value: &Expr,
        is_vec_alloc_hook: bool,
    ) -> Option<Expr> {
        let table = self.table;
        let TypeKind::Array { element, length } = value::kind(table, to)? else {
            return None;
        };
        let to_element = *element;
        let element = table.peeled(to_element);
        let width = *length;
        let element_size = size_of(table, element);
        let keyed = if element == from {
            Some(value.clone())
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size == Some(1)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(zero) = self.non_byte_zero_factory(to_element) {
                Some(jsast::rt_call(
                    "retype",
                    vec![value.clone(), jsast::num(1), zero],
                ))
            } else {
                match (
                    byte_signedness(table, from),
                    byte_signedness(table, element),
                ) {
                    (Some(false), Some(true)) => Some(jsast::rt_call(
                        "byte_sign",
                        vec![value.clone(), Expr::Bool(true)],
                    )),
                    (Some(true), Some(false)) => Some(jsast::rt_call(
                        "byte_sign",
                        vec![value.clone(), Expr::Bool(false)],
                    )),
                    _ => Some(value.clone()),
                }
            }
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size.is_some()
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            let mut arguments = vec![
                value.clone(),
                jsast::num(element_size.unwrap_or(1) as f64),
                self.zero_factory(element),
            ];
            let member = if table.crosses_transparent_union(from_pointee) {
                if let Some(clone) = self.non_scalar_clone_arg(to_element) {
                    arguments.push(clone);
                }
                "unscale_uninit"
            } else if let Some(kind) = self.scalar_view_kind(element) {
                arguments.push(kind);
                "unscale_scalar"
            } else {
                if let Some(clone) = self.non_scalar_clone_arg(to_element) {
                    arguments.push(clone);
                }
                "unscale"
            };
            Some(jsast::rt_call(member, arguments))
        } else {
            None
        }?;
        if width == 1 && element == from {
            return Some(jsast::rt_call("pod_window_slot", vec![keyed]));
        }
        if element != from {
            return Some(jsast::rt_call(
                "pod_window_slot",
                vec![keyed, jsast::num(width as f64)],
            ));
        }
        let (setup, pointer) = self.reread(keyed, &[BUF, OFF]);
        let window = ptr::window_slot(
            ptr::slot_buf(pointer.clone()),
            ptr::slot_off(pointer),
            width,
        );
        Some(sequenced(setup, window))
    }

    /// Equal-size slice pointer conversion when element JS representations differ (e.g.
    /// `*const [GenericArray<u8, U64>] -> *const [[u8; 64]]` in `sha1::compress` or
    /// `*const [GenericArray<i32, U4>] -> *const [[i32; 4]]`).
    fn cast_equal_size_slice(&self, from_el: TypeId, to_el: TypeId, value: &Expr) -> Option<Expr> {
        if from_el == to_el {
            return None;
        }
        let table = self.table;
        if let Some(TypeKind::Array { element, length }) = value::kind(table, to_el) {
            let elem_ty = table.peeled(*element);
            if !self.byte_views.elide_scale_scalar {
                if let Some(TypeKind::Integer { signed, bits: 8 }) = value::kind(table, elem_ty) {
                    if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from_el)
                    {
                        let mut args = vec![value.clone(), jsast::num(size as f64), dag];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Some(jsast::rt_call("pod_byte_array_slice", args));
                    }
                }
            }
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                from_el,
                elem_ty,
                false,
            ) {
                if count == *length {
                    return Some(jsast::rt_call(
                        "pod_elem_array_slice",
                        vec![value.clone(), jsast::num(count as f64), dag],
                    ));
                }
            }
        }
        None
    }

    /// Equal-size pointer-to-reference conversion when the pointed-to references name a
    /// homogeneous-byte or homogeneous-element aggregate vs an equal-size array (e.g.
    /// `generic_array::transmute::<&GenericArray<u8, U16>, &[u8; 16]>` or
    /// `generic_array::transmute::<&GenericArray<i32, U4>, &[i32; 4]>`).
    fn cast_ref_to_pod_byte_array(&self, from: TypeId, to: TypeId, value: &Expr) -> Option<Expr> {
        let table = self.table;
        let from_inner = table.peeled(value::pointee_of(table, from)?);
        let to_inner = table.peeled(value::pointee_of(table, to)?);
        if from_inner == to_inner || size_of(table, from_inner) != size_of(table, to_inner) {
            return None;
        }
        let is_byte_array = |ty: TypeId| -> Option<bool> {
            let TypeKind::Array { element, .. } = value::kind(table, ty)? else {
                return None;
            };
            let TypeKind::Integer { signed, bits: 8 } = value::kind(table, table.peeled(*element))?
            else {
                return None;
            };
            Some(*signed)
        };
        if let Some(signed) = is_byte_array(to_inner) {
            if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::pod_codec::classify_pod_byte_dag(table, self.interns, from_inner)
            {
                let mut args = vec![jsast::id("$v"), jsast::num(size as f64), dag];
                if signed {
                    args.push(Expr::Bool(true));
                }
                let read = jsast::arrow(
                    vec!["$v".to_owned()],
                    jsast::rt_call("pod_byte_array_ref", args),
                );
                return Some(jsast::rt_call(
                    "pod_view",
                    vec![value.clone(), read, jsast::null()],
                ));
            }
        }
        if is_byte_array(from_inner).is_some() {
            if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to_inner)
            {
                let read = jsast::arrow(
                    vec!["$v".to_owned()],
                    jsast::rt_call(
                        "pod_unbyte_ref",
                        vec![jsast::id("$v"), jsast::num(size as f64), dag],
                    ),
                );
                return Some(jsast::rt_call(
                    "pod_view",
                    vec![value.clone(), read, jsast::null()],
                ));
            }
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, to_inner) {
            let elem_ty = table.peeled(*element);
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                from_inner,
                elem_ty,
                false,
            ) {
                if count == *length {
                    let read = jsast::arrow(
                        vec!["$v".to_owned()],
                        jsast::rt_call(
                            "pod_elem_array_ref",
                            vec![jsast::id("$v"), jsast::num(count as f64), dag],
                        ),
                    );
                    return Some(jsast::rt_call(
                        "pod_view",
                        vec![value.clone(), read, jsast::null()],
                    ));
                }
            }
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, from_inner) {
            let elem_ty = table.peeled(*element);
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                to_inner,
                elem_ty,
                false,
            ) {
                if count == *length {
                    let read = jsast::arrow(
                        vec!["$v".to_owned()],
                        jsast::rt_call(
                            "pod_unelem_ref",
                            vec![jsast::id("$v"), jsast::num(count as f64), dag],
                        ),
                    );
                    return Some(jsast::rt_call(
                        "pod_view",
                        vec![value.clone(), read, jsast::null()],
                    ));
                }
            }
        }
        None
    }

    /// Lowers a 1-byte pointer cast (`*const/mut u8|i8 -> *const/mut To`) to `pod_unbyte_view`,
    /// `unscale_uninit`, `unscale_scalar`, or `unscale`.
    fn unscale_byte_ptr_to(
        &self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: Expr,
    ) -> Expr {
        let table = self.table;
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
        {
            if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
            {
                return jsast::rt_call(
                    "pod_unbyte_view",
                    vec![value, jsast::num(size as f64), dag],
                );
            }
        }
        let mut arguments = vec![
            value,
            jsast::num(to_size as f64),
            self.zero_factory(to_pointee),
        ];
        let member = if table.crosses_transparent_union(from_pointee) {
            if let Some(clone) = self.non_scalar_clone_arg(to_pointee) {
                arguments.push(clone);
            }
            "unscale_uninit"
        } else if let Some(kind) = self.scalar_view_kind(to_pointee) {
            arguments.push(kind);
            if !self.byte_views.elide_scale_scalar {
                arguments.push(jsast::num(type_fp(table, to) as f64));
            }
            "unscale_scalar"
        } else {
            let clone = self.non_scalar_clone_arg(to_pointee);
            if !self.byte_views.elide_scale_scalar {
                arguments.push(clone.unwrap_or_else(jsast::undefined));
                arguments.push(jsast::num(type_fp(table, to) as f64));
            } else if let Some(clone) = clone {
                arguments.push(clone);
            }
            "unscale"
        };
        jsast::rt_call(member, arguments)
    }

    /// Compact `[offset, key, field_size, tag?, field_ty_fp?]` field-layout metadata for tagged
    /// enums, structs, and tuples so `(p as *const Agg).byte_add(offset_of!(...)).cast::<Field>()`
    /// (e.g. `Option::as_slice` / `Option::as_mut_slice`) resolves to an aliasing field slot
    /// instead of failing with a byte-view width mismatch.
    fn aggregate_field_layout(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let peeled = table.peeled(ty);
        let desc = table.get(peeled)?;
        if desc.meta.candidate != RepresentationCandidate::None {
            return None;
        }
        let parent_size = size_of(table, peeled).unwrap_or(0);
        // Link-time `NullNiche`/`SentinelNiche` enums (e.g. `Option<i32>`, `Option<u8>`,
        // `Option<String>` under `release-speed`) store their single non-ZST payload directly in
        // `buf[elemIdx]` without a wrapper object; record `key = null` so `_resolve_fm` returns
        // `{ $b: buf, $o: elemIdx }` directly.
        if let Some((_, some_variant, _)) =
            table.enum_repr(peeled).and_then(EnumRepr::niche_variants)
        {
            if let TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } = &desc.kind
            {
                if let Some(variant) = variants.get(some_variant as usize) {
                    let non_zst: Vec<_> = variant
                        .fields
                        .iter()
                        .filter(|f| !table.is_zst(f.ty))
                        .collect();
                    if let [field] = non_zst.as_slice() {
                        if let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) {
                            let mut row = vec![
                                jsast::num(field.offset as f64),
                                jsast::null(),
                                jsast::num(fsize as f64),
                            ];
                            if fsize == parent_size {
                                row.push(jsast::null());
                                row.push(jsast::num(type_fp(table, field.ty) as f64));
                            }
                            return Some(jsast::array(vec![jsast::array(row)]));
                        }
                    }
                }
            }
        }
        if !table.is_indirect(peeled) {
            return None;
        }
        let mut entries: Vec<Expr> = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                for (vi, variant) in variants.iter().enumerate() {
                    let Some(tag_lit) = value::variant_tag(table, self.interns, peeled, vi as u32)
                    else {
                        continue;
                    };
                    for field in &variant.fields {
                        if table.is_zst(field.ty) {
                            continue;
                        }
                        let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                            continue;
                        };
                        let key_expr = self.field_key_expr(field.key);
                        let mut row = vec![
                            jsast::num(field.offset as f64),
                            key_expr,
                            jsast::num(fsize as f64),
                            tag_lit.clone(),
                        ];
                        if fsize == parent_size {
                            row.push(jsast::num(type_fp(table, field.ty) as f64));
                        }
                        entries.push(jsast::array(row));
                    }
                }
            }
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => {
                let variant = variants.first()?;
                for field in &variant.fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            TypeKind::Tuple(_) => {
                for field in &desc.js.fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            _ => return None,
        }
        (!entries.is_empty() && entries.len() <= 32).then(|| jsast::array(entries))
    }

    /// Recursively descends through offset-0 non-ZST struct/tuple fields and arrays from `from`
    /// until reaching `to`, preserving `__rt.prefix` / `project_field` / `__rt.unwindow` aliasing.
    fn cast_offset0_prefix(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to);
        let mut current = table.peeled(from);
        let mut pointer = value.clone();
        let mut steps = 0u32;
        for _ in depth..CAST_DEPTH {
            if let Some(TypeKind::Array { element, length }) = value::kind(table, current) {
                let elem = table.peeled(*element);
                if table.is_zst(elem) {
                    return None;
                }
                pointer = Self::lower_unwindow(pointer, *length);
                current = elem;
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let cur_size = size_of(table, current)?;
            if let Some((sole_ty, sole_key)) = self.sole_field(current) {
                pointer = self.project_field(pointer, sole_key);
                current = table.peeled(sole_ty);
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let desc = table.get(current)?;
            let fields = match &desc.kind {
                TypeKind::Adt {
                    form: NominalForm::Struct,
                    variants,
                    ..
                } => &variants.first()?.fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => return None,
            };
            let first = fields
                .iter()
                .find(|f| f.offset == 0 && !table.is_zst(f.ty))?;
            pointer = jsast::rt_call(
                "prefix",
                vec![
                    pointer,
                    self.field_key_expr(first.key),
                    jsast::num(cur_size as f64),
                ],
            );
            current = table.peeled(first.ty);
            steps += 1;
            if current == to {
                return Some(pointer);
            }
        }
        let _ = steps;
        None
    }

    /// Offset-0 strict-prefix field chain `[outer_size, key0, size0, ...]` for an indirect
    /// struct/tuple erased to `*const/mut ()`, so `thin` can recover a smaller offset-0 field
    /// (e.g. `Bytes::from_owner` casting `*mut Owned<T>` -> `*mut ()` -> `*mut AtomicUsize`)
    /// without altering the erased object's identity for full-struct recovery.
    fn offset0_strict_prefix_chain(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let outer = table.peeled(ty);
        let outer_size = size_of(table, outer)?;
        let mut current = outer;
        let mut items = vec![jsast::num(outer_size as f64)];
        for _ in 0..CAST_DEPTH {
            let desc = table.get(current)?;
            if desc.meta.candidate != RepresentationCandidate::None {
                break;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    form: NominalForm::Struct,
                    variants,
                    ..
                } => &variants.first()?.fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => break,
            };
            let first = fields.iter().find(|f| {
                f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent)
            })?;
            let fty = table.peeled(first.ty);
            let fsize = size_of(table, fty)?;
            if fsize == 0 || fsize >= outer_size {
                break;
            }
            items.push(self.field_key_expr(first.key));
            items.push(jsast::num(fsize as f64));
            if !table.is_indirect(fty) {
                break;
            }
            current = fty;
        }
        (items.len() > 1).then(|| jsast::array(items))
    }

    /// The optional clone argument handed to `__rt.scale` / `__rt.unscale` / `__rt.unscale_uninit`
    /// for non-scalar element types (`ptr.rs::non_scalar_clone_arg`).
    fn non_scalar_clone_arg(&self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            Some(jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    jsast::id(CLONE_PARAM),
                    self.nested_clone,
                ),
            ))
        } else if self.table.is_indirect(pointee) {
            Some(Expr::Bool(true))
        } else {
            None
        }
    }

    /// A zero factory for a type whose zero is not the byte zero
    /// (`alloc_support.rs::non_byte_zero_factory`).
    fn non_byte_zero_factory(&self, ty: TypeId) -> Option<Expr> {
        let value = value::zero_value_for_heap(
            self.table,
            self.interns,
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        )?;
        (jsast::expr_to_string(&value) != "0").then(|| jsast::arrow(Vec::new(), value))
    }

    /// The exact scalar representation an aliasing byte-storage view may decode.
    ///
    /// A missing kind keeps aggregates, pointers, enums, and other semantic values on the precise
    /// refusal path in `__rt.unscale`; their size alone does not describe a JavaScript value.
    fn scalar_view_kind(&self, ty: TypeId) -> Option<Expr> {
        let kind = match value::kind(self.table, self.table.peeled(ty)) {
            Some(TypeKind::Integer { signed, bits }) if *bits > 8 => {
                Some(format!("{}{bits}", if *signed { 'i' } else { 'u' }))
            }
            Some(TypeKind::Float { bits: 32 }) => Some("f32".to_owned()),
            Some(TypeKind::Float { bits: 64 }) => Some("f64".to_owned()),
            Some(TypeKind::Char) => Some("u32".to_owned()),
            _ => None,
        };
        kind.map(jsast::string)
    }

    /// The reshape of a heap block into a header plus an unsized tail (`ptr.rs::reshape_to_tail`).
    fn reshape_to_tail(&mut self, from: TypeId, to: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let Some(tail) = table.unsized_tail(to) else {
            return Err(decline(OpClass::Cast, "reshape to a struct without a tail"));
        };
        let tail_kind = value::kind(table, tail.ty);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            if matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. })) {
                return Ok(value);
            }
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 vtable metadata of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        let element_size = match tail_kind {
            Some(TypeKind::Slice(element)) => match size_of(table, *element) {
                Some(size) => size,
                None => {
                    return Ok(self.zombie(format!(
                        "the elements of `{}` have no size here",
                        self.type_display(tail.ty),
                    )));
                }
            },
            Some(TypeKind::Str) => 1,
            _ => {
                return Ok(self.zombie(format!(
                    "a struct with a `{}` tail is not supported by rustc_codegen_js; only a slice, \
                     `str`, or `dyn` tail is supported",
                    self.type_display(tail.ty),
                )));
            }
        };
        // Casting between two unsized-tail structs with equal sized prefix whose tails are both
        // 1-byte/UTF-8 tails (e.g. `RcInner<[u8]> -> RcInner<str>`, `ArcInner<[u8]> ->
        // ArcInner<str>`, `Pair<bool, [u8]> -> Pair<bool, str>`) is a zero-cost identity: both
        // carry `{ $p: [header, b0, b1, ...], $m: byte_len }`.
        let is_byte_tail = |ty: TypeId| match value::kind(table, ty) {
            Some(TypeKind::Str) => true,
            Some(TypeKind::Slice(el)) => size_of(table, *el) == Some(1) && !table.is_indirect(*el),
            _ => false,
        };
        if let Some(from_tail) = table.unsized_tail(from) {
            let from_prefix = table.get(from).and_then(|d| d.layout.unsized_prefix);
            let to_prefix = table.get(to).and_then(|d| d.layout.unsized_prefix);
            if from_prefix.is_some()
                && from_prefix == to_prefix
                && is_byte_tail(from_tail.ty)
                && is_byte_tail(tail.ty)
            {
                return Ok(value);
            }
        }
        if !matches!(
            value::kind(table, from),
            Some(TypeKind::Slice(_) | TypeKind::Str)
        ) {
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 length of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        // Fresh unwritten heap allocations (e.g. `Rc::allocate_for_slice`) and already-reshaped
        // `RcInner` blocks (`Rc::from_raw`) go through `__rt.retype_rc`. Source pointers cast only
        // for `PtrMetadata` (such as `ptr as *const RcInner<T>` inside `Rc::allocate_for_ptr_in`,
        // where `ptr` may be a string literal, stack slice, or already-written `Vec` buffer) keep
        // their metadata in `{ $p, $m }` without attempting an invalid reshape.
        let p_id = jsast::id("$p");
        let b_id = jsast::id("$b");
        let blk_id = jsast::id("$blk");
        let a_id = jsast::id("$a");
        let rt_id = jsast::id("__rt");
        let str_len_expr = if self.bstr_enabled() {
            jsast::member(p_id.clone(), "length")
        } else {
            ptr::slot_len(jsast::rt_call("str_bytes", vec![p_id.clone()]))
        };
        let header_size = table.get(to).and_then(|d| d.layout.size).unwrap_or(0);
        let unwrap_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                ptr::slot_buf(p_id.clone()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(rt_id.clone(), "_bv"),
                    jsast::null(),
                ),
            ),
            jsast::method_call(
                jsast::member(rt_id, "_bv"),
                "unwrap_buf",
                vec![ptr::slot_buf(p_id.clone())],
            ),
            ptr::slot_buf(p_id.clone()),
        );
        let extract_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                p_id.clone(),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                    jsast::string("object"),
                ),
            ),
            unwrap_buf,
            jsast::null(),
        );
        let lookup_blk = jsast::cond(
            jsast::binary(BinOp::Ne, b_id.clone(), jsast::null()),
            jsast::rt_call("_heap_block", vec![b_id.clone()]),
            jsast::undefined(),
        );
        let active_expr = jsast::cond(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "typed"),
                jsast::undefined(),
            ),
            jsast::member(blk_id.clone(), "typed"),
            b_id,
        );
        let is_unwritten = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, ptr::slot_off(p_id.clone()), jsast::num(0)),
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(blk_id.clone(), "bytes"),
                    jsast::num(header_size as f64),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("Array"), "isArray", vec![a_id.clone()]),
                jsast::method_call(
                    a_id,
                    "every",
                    vec![jsast::arrow(
                        vec!["$e".to_owned()],
                        jsast::binary(BinOp::StrictEq, jsast::id("$e"), jsast::undefined()),
                    )],
                ),
            ),
        );
        let can_reshape = jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "hdr"),
                jsast::undefined(),
            ),
            is_unwritten,
        );
        let stmts = vec![
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                    jsast::string("string"),
                ),
                vec![jsast::ret(ptr::fat_dyn(p_id.clone(), str_len_expr))],
            ),
            jsast::const_("$b", extract_buf),
            jsast::const_("$blk", lookup_blk),
            jsast::if_(
                jsast::binary(BinOp::StrictNe, blk_id, jsast::undefined()),
                vec![
                    jsast::const_("$a", active_expr),
                    jsast::if_(
                        can_reshape,
                        vec![jsast::ret(jsast::rt_call(
                            "retype_rc",
                            vec![
                                p_id.clone(),
                                self.header_factory(to),
                                jsast::num(element_size as f64),
                                ptr::slot_len(p_id.clone()),
                            ],
                        ))],
                    ),
                ],
            ),
            jsast::ret(ptr::fat_dyn(p_id.clone(), ptr::slot_len(p_id))),
        ];
        Ok(jsast::call(
            jsast::arrow_block(vec!["$p".to_owned()], stmts),
            vec![value],
        ))
    }

    /// The reprojection row of the cast matrix (`ptr.rs::reproject_to_field`).
    fn reproject_to_field(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let mut chain = Vec::new();
        let mut current = from;
        for _ in depth..CAST_DEPTH {
            let (field_ty, key) = self.sole_field(current)?;
            chain.push(key);
            current = table.peeled(field_ty);
            if current != to {
                continue;
            }
            let mut pointer = value.clone();
            for key in chain {
                pointer = self.project_field(pointer, key);
            }
            return Some(pointer);
        }
        None
    }

    /// The non-zero-sized zero-offset field of a larger `aggregate` whose peeled type is `target`.
    /// A same-size one-field newtype is not a prefix: its standalone allocation has no containing
    /// pointer for `unproject` to recover.
    fn zero_offset_field(&self, aggregate: TypeId, target: TypeId) -> Option<FieldKey> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = table.peeled(target);
        let descriptor = table.get(aggregate)?;
        if descriptor.layout.size? <= table.get(target)?.layout.size? {
            return None;
        }
        match descriptor.kind {
            TypeKind::Adt {
                form: rcgjs_object::jir::types::NominalForm::Struct,
                ..
            }
            | TypeKind::Tuple(_) => descriptor
                .js
                .fields
                .iter()
                .find(|field| {
                    field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == target
                })
                .map(|field| field.key),
            _ => None,
        }
    }

    /// All non-zero-sized fields of `aggregate` at non-zero byte offsets (`field.offset > 0`)
    /// matching `target` (when `Some`), used for container-of / `Arc::from_raw` / `Rc::from_raw`.
    fn nonzero_offset_fields(
        &self,
        aggregate: TypeId,
        target: Option<TypeId>,
    ) -> Vec<(FieldKey, u64)> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = target.map(|t| table.peeled(t));
        let Some(descriptor) = table.get(aggregate) else {
            return Vec::new();
        };
        if let Some(target_ty) = target {
            if descriptor
                .layout
                .size
                .zip(table.get(target_ty).and_then(|d| d.layout.size))
                .is_none_or(|(agg_sz, tgt_sz)| agg_sz <= tgt_sz)
            {
                return Vec::new();
            }
        }
        let fields: &[rcgjs_object::jir::types::FieldDescriptor] = match &descriptor.kind {
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => match variants.first() {
                Some(v) => v.fields.as_slice(),
                None => return Vec::new(),
            },
            TypeKind::Tuple(_) => descriptor.js.fields.as_slice(),
            _ => return Vec::new(),
        };
        fields
            .iter()
            .filter(|field| {
                field.offset > 0
                    && !table.is_zst(field.ty)
                    && !matches!(field.key, FieldKey::Transparent)
                    && target.is_none_or(|tgt| table.peeled(field.ty) == tgt)
            })
            .map(|field| (field.key, field.offset))
            .collect()
    }

    fn field_offset_pairs_expr(&self, pairs: &[(FieldKey, u64)]) -> Expr {
        let mut items = Vec::with_capacity(pairs.len() * 2);
        for &(key, offset) in pairs {
            items.push(self.field_key_expr(key));
            items.push(jsast::num(offset as f64));
        }
        jsast::array(items)
    }

    fn project_field(&self, pointer: Expr, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => ptr::slot(
                ptr::slot_element(pointer),
                jsast::string(self.interns.str(name).unwrap_or("")),
            ),
            FieldKey::Index(index) => {
                ptr::slot(ptr::slot_element(pointer), jsast::num(index as f64))
            }
            FieldKey::Transparent => pointer,
        }
    }

    fn field_key_expr(&self, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => jsast::string(self.interns.str(name).unwrap_or("")),
            FieldKey::Index(index) => jsast::num(index as f64),
            FieldKey::Transparent => jsast::undefined(),
        }
    }

    /// Like [`Self::sole_field`], also returning the total field count (arity) of the wrapper
    /// aggregate so indexed containers (tuples, 1-element arrays, closures) preserve their exact
    /// length and slot position when rebuilt.
    pub fn sole_field_with_arity(&self, ty: TypeId) -> Option<(TypeId, FieldKey, usize)> {
        let table = self.table;
        let descriptor = table.get(table.peeled(ty))?;
        let (fields, arity): (&[rcgjs_object::jir::types::FieldDescriptor], usize) =
            match &descriptor.kind {
                TypeKind::Adt {
                    form: rcgjs_object::jir::types::NominalForm::Struct,
                    variants,
                    ..
                } => {
                    let fields = &variants.first()?.fields;
                    (fields, fields.len())
                }
                TypeKind::Tuple(elems) => (
                    &descriptor.js.fields,
                    elems.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Closure { upvars, .. } => (
                    &descriptor.js.fields,
                    upvars.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Array { element, length: 1 }
                    if !table.is_zst(*element) && !table.is_indirect(table.peeled(*element)) =>
                {
                    return Some((*element, FieldKey::Index(0), 1));
                }
                _ => return None,
            };
        let mut live = fields.iter().filter(|field| !table.is_zst(field.ty));
        let field = live.next()?;
        if live.next().is_some() {
            return None;
        }
        Some((field.ty, field.key, arity))
    }

    /// The one non-zero-sized field of an aggregate with exactly one, with its key
    /// (`intrinsics.rs::sole_field`).
    pub fn sole_field(&self, ty: TypeId) -> Option<(TypeId, FieldKey)> {
        self.sole_field_with_arity(ty).map(|(ty, key, _)| (ty, key))
    }

    /// An expression the caller reads `reads` off once each, and the assignment that makes that
    /// safe (`ptr.rs::reread`).
    pub fn reread(&mut self, value: Expr, reads: &[&str]) -> (Option<Expr>, Expr) {
        if duplicable(&value, reads) {
            return (None, value);
        }
        let (_, name) = self.temp(value.clone());
        (Some(jsast::assign(name.clone(), value)), name)
    }
}

/// Whether one side is an ADT (JS object) and the other is an Array/Tuple (JS array), so equal
/// byte size and `is_indirect` do NOT imply an identical JS container representation.
fn is_struct_vs_array_pair(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let is_obj = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Adt {
                form: NominalForm::Struct | NominalForm::Enum,
                ..
            })
        )
    };
    let is_arr = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Array { .. } | TypeKind::Tuple(_))
        )
    };
    (is_obj(a) && is_arr(b)) || (is_arr(a) && is_obj(b))
}

/// Whether `enum_ty` is a `NullNiche` / `SentinelNiche` enum whose `some_variant` holds a single
/// non-ZST payload field whose peeled type equals `payload_ty` at offset 0.
fn is_niche_payload_pair(table: &TypeTable, enum_ty: TypeId, payload_ty: TypeId) -> bool {
    let peeled_enum = table.peeled(enum_ty);
    let Some(repr) = table.enum_repr(peeled_enum) else {
        return false;
    };
    let Some((_, some_variant, some_field)) = repr.niche_variants() else {
        return false;
    };
    let Some(variant) = table.variants(peeled_enum).get(some_variant as usize) else {
        return false;
    };
    let Some(field) = variant.fields.get(some_field as usize) else {
        return false;
    };
    field.offset == 0 && table.peeled(field.ty) == table.peeled(payload_ty)
}

/// Whether `agg` is a struct or tuple carrying a zero-length alignment-marker array `[target; 0]`
/// (such as `core::slice::rotate`'s `([usize; 32], [T; 0])`).
fn has_zero_len_array_of(table: &TypeTable, agg: TypeId, target: TypeId) -> bool {
    let target = table.peeled(target);
    let Some(desc) = table.get(table.peeled(agg)) else {
        return false;
    };
    let fields = match &desc.kind {
        TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        } => match variants.first() {
            Some(v) => v.fields.as_slice(),
            None => return false,
        },
        TypeKind::Tuple(_) => desc.js.fields.as_slice(),
        _ => return false,
    };
    fields.iter().any(|f| {
        matches!(
            value::kind(table, table.peeled(f.ty)),
            Some(TypeKind::Array { element, length: 0 }) if table.peeled(*element) == target
        )
    })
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
fn unwrap_rt_box(expr: Expr) -> Result<(Vec<Expr>, Expr), Expr> {
    let (prefix, tail) = peel_seq(expr);
    match tail {
        Expr::Call(callee, mut args) if args.len() == 1 && rt_member(&callee) == Some("box") => {
            Ok((prefix, args.pop().expect("1 arg")))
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
    let pointer = unwrap_offset_cond(pointer);
    let (mut prefix, tail) = peel_seq(pointer);
    if let Expr::Object(fields) = &tail {
        let buf = fields
            .iter()
            .find(|(k, _)| k == BUF)
            .map(|(_, v)| v.clone());
        let off = fields
            .iter()
            .find(|(k, _)| k == OFF)
            .map(|(_, v)| v.clone());
        if let (Some(buf), Some(off)) = (buf, off) {
            let buf_expr = if prefix.is_empty() {
                buf
            } else {
                prefix.push(buf);
                jsast::seq(prefix)
            };
            return jsast::index(buf_expr, off);
        }
    }
    let rebuilt = if prefix.is_empty() {
        tail
    } else {
        prefix.push(tail);
        jsast::seq(prefix)
    };
    let (setup, slot) = cx.reread(rebuilt, &[BUF, OFF]);
    sequenced(setup, ptr::slot_element(slot))
}

fn peel_seq(expr: Expr) -> (Vec<Expr>, Expr) {
    match expr {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    }
}

fn peel_seq_stmts(mut expr: Expr) -> (Vec<Stmt>, Expr) {
    let mut stmts = Vec::new();
    loop {
        match expr {
            Expr::Seq(mut items) => {
                if let Some(tail) = items.pop() {
                    for setup in items {
                        stmts.push(jsast::expr_stmt(setup));
                    }
                    expr = tail;
                } else {
                    expr = Expr::Seq(items);
                    break;
                }
            }
            other => return (stmts, other),
        }
    }
    (stmts, expr)
}

fn sequenced_vec(mut pre: Vec<Expr>, tail: Expr) -> Expr {
    if pre.is_empty() {
        tail
    } else {
        pre.push(tail);
        jsast::seq(pre)
    }
}

/// If `expr` is `__rt.bytes_str(b, o, l)`, returns `Ok((b, o, l))`.
pub(super) fn bytes_str_args(expr: Expr) -> Result<(Expr, Expr, Expr), Expr> {
    match expr {
        Expr::Call(callee, mut args)
            if args.len() == 3 && rt_member(&callee) == Some("bytes_str") =>
        {
            let len = args.pop().expect("3 args");
            let off = args.pop().expect("3 args");
            let buf = args.pop().expect("3 args");
            Ok((buf, off, len))
        }
        other => Err(other),
    }
}

/// Walks a chain of 1-field `#[repr(Rust/C)]` structs (e.g. `UnsafeCell<usize>`,
/// `AtomicUsize`, `AtomicPtr<T>`, `Cell<usize>`) from `from` down to `to` where every step
/// has a single non-ZST named field at offset 0 of matching byte size.
fn single_field_struct_chain_for(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> Option<Vec<String>> {
    let to = table.peeled(to);
    let target_size = size_of(table, to)?;
    if target_size == 0 {
        return None;
    }
    let mut current = table.peeled(from);
    if current == to {
        return None;
    }
    let mut keys = Vec::new();
    for _ in 0..4 {
        let desc = table.get(current)?;
        if !desc.layout.sized
            || desc.layout.zst
            || !table.is_indirect(current)
            || desc.meta.candidate != RepresentationCandidate::None
            || desc.layout.size != Some(target_size)
        {
            return None;
        }
        let TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        } = &desc.kind
        else {
            return None;
        };
        let [variant] = variants.as_slice() else {
            return None;
        };
        let mut live = variant.fields.iter().filter(|f| !table.is_zst(f.ty));
        let field = live.next()?;
        if live.next().is_some() || field.offset != 0 {
            return None;
        }
        let FieldKey::Name(name_id) = field.key else {
            return None;
        };
        let key = interns.str(name_id)?;
        if key == "__proto__" {
            return None;
        }
        keys.push(key.to_owned());
        current = table.peeled(field.ty);
        if current == to {
            return Some(keys);
        }
    }
    None
}

fn fold_single_field_pod_elem_view_with(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
    value: &Expr,
    dag: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Expr> {
    let keys = single_field_struct_chain_for(table, interns, from, to)?;
    let is_obj_expr = |e: &Expr| {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
        )
    };
    let build_chain_cond_and_result = |alloc_t: &mut dyn FnMut() -> String,
                                       mut cond: Expr,
                                       first_read: Expr,
                                       initial_pr: Expr|
     -> (Expr, Expr) {
        let t0 = jsast::id(alloc_t());
        let step0 = jsast::seq(vec![
            jsast::assign(t0.clone(), first_read),
            is_obj_expr(&t0),
        ]);
        cond = jsast::binary(BinOp::And, cond, step0);
        let mut cur = t0;
        let mut prev_pr = initial_pr;
        for key in &keys[..keys.len() - 1] {
            prev_pr = jsast::object_of(vec![
                (BUF, cur.clone()),
                (OFF, jsast::string(key.as_str())),
                ("$pr", prev_pr),
            ]);
            let next_id = jsast::id(alloc_t());
            let read = prop_access(cur, key);
            let step = jsast::seq(vec![
                jsast::assign(next_id.clone(), read),
                is_obj_expr(&next_id),
            ]);
            cond = jsast::binary(BinOp::And, cond, step);
            cur = next_id;
        }
        let last_key = keys.last().expect("non-empty chain");
        let result = jsast::object_of(vec![
            (BUF, cur),
            (OFF, jsast::string(last_key.as_str())),
            ("$pr", prev_pr),
        ]);
        (cond, result)
    };

    // Shape A: syntactic field slot `{ $b: base, $o: "field"[, $f: 1] }`.
    let (mut prefix, tail) = peel_seq(value.clone());
    if let Expr::Object(entries) = &tail {
        let field_slot = match entries.as_slice() {
            [(k0, base), (k1, Expr::Str(field))]
                if k0 == BUF && k1 == OFF && !is_non_object_literal(base) =>
            {
                Some((base.clone(), field.clone(), false))
            }
            [(k0, base), (k1, Expr::Str(field)), (k2, flag)]
                if k0 == BUF
                    && k1 == OFF
                    && k2 == ptr::FIELD_OWNED
                    && is_one_num(flag)
                    && !is_non_object_literal(base) =>
            {
                Some((base.clone(), field.clone(), true))
            }
            _ => None,
        };
        if let Some((base, field, has_f)) = field_slot {
            let base_ref = if matches!(&base, Expr::Ident(_)) {
                base
            } else {
                let tb = jsast::id(alloc_temp());
                prefix.push(jsast::assign(tb.clone(), base));
                tb
            };
            let slot = if has_f {
                ptr::owned_field_slot(base_ref.clone(), jsast::string(field.as_str()))
            } else {
                ptr::slot(base_ref.clone(), jsast::string(field.as_str()))
            };
            let first_read = prop_access(base_ref.clone(), &field);
            let (cond, fast) = build_chain_cond_and_result(
                alloc_temp,
                is_obj_expr(&base_ref),
                first_read,
                slot.clone(),
            );
            let fallback =
                jsast::rt_call("pod_elem_view", vec![slot, jsast::num(1.0), dag.clone()]);
            return Some(sequenced_vec(prefix, jsast::cond(cond, fast, fallback)));
        }
    }

    // Shape C: local/parameter pointer `p` — check `typeof p.$o === "string"` (skipping
    // numeric-offset array/view paths cleanly without touching any private WeakMap tables).
    if prefix.is_empty() && matches!(&tail, Expr::Ident(_)) {
        let p = tail;
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        is_obj_expr(&p),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(p.clone(), ptr::SCALE),
                            jsast::undefined(),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::WINDOW),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                    jsast::string("string"),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) =
            build_chain_cond_and_result(alloc_temp, base_guard, first_read, p.clone());
        let fallback = jsast::rt_call("pod_elem_view", vec![p, jsast::num(1.0), dag.clone()]);
        return Some(jsast::cond(cond, fast, fallback));
    }

    None
}

fn is_non_object_literal(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Null
            | Expr::Undefined
            | Expr::Num(_)
            | Expr::RawNum(_)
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AddrWrap {
    Bare,
    U32,
    I32,
}

fn unwrap_addr_ptr_wrapped(expr: &Expr) -> Option<(Expr, Expr, AddrWrap)> {
    let (inner, wrap) = match expr {
        Expr::Binary(BinOp::UShr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::U32),
        Expr::Binary(BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::I32),
        other => (other, AddrWrap::Bare),
    };
    let Expr::Call(callee, args) = inner else {
        return None;
    };
    if args.len() == 2 && rt_member(callee) == Some("addr") && jsast::is_droppable(&args[1]) {
        Some((args[0].clone(), args[1].clone(), wrap))
    } else {
        None
    }
}

fn exact_u32_lit(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
        {
            Some(*n as u32)
        }
        Expr::RawNum(s) => s.parse::<u32>().ok(),
        _ => None,
    }
}

fn exact_i32_lit(expr: &Expr) -> Option<i32> {
    match expr {
        Expr::Num(n)
            if n.is_finite()
                && n.fract() == 0.0
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(i32::MAX) =>
        {
            Some(*n as i32)
        }
        Expr::Unary(UnOp::Neg, inner) => {
            if let Expr::Num(n) = inner.as_ref() {
                let neg = -*n;
                if neg.is_finite()
                    && neg.fract() == 0.0
                    && neg >= f64::from(i32::MIN)
                    && neg <= f64::from(i32::MAX)
                {
                    return Some(neg as i32);
                }
            }
            None
        }
        Expr::RawNum(s) => s.parse::<i32>().ok(),
        _ => None,
    }
}

fn unwrap_addr_ptr_for_mask(expr: &Expr, mask: u32) -> Option<(Expr, Expr)> {
    let mut cur = expr;
    loop {
        match cur {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => {
                cur = lhs.as_ref();
            }
            Expr::Binary(BinOp::BitAnd, lhs, rhs) => {
                if let Some(m) = exact_u32_lit(rhs) {
                    if (m & mask) == mask {
                        cur = lhs.as_ref();
                        continue;
                    }
                }
                if let Some(m) = exact_u32_lit(lhs) {
                    if (m & mask) == mask {
                        cur = rhs.as_ref();
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    let Expr::Call(callee, args) = cur else {
        return None;
    };
    if args.len() == 2 && rt_member(callee) == Some("addr") && jsast::is_droppable(&args[1]) {
        Some((args[0].clone(), args[1].clone()))
    } else {
        None
    }
}

/// Matches a strict comparison between `__rt.addr(ptr, align)` (optionally `>>> 0` or `| 0`) and:
/// - `0`: returns `__rt.ptr_is_null(ptr)` (or `__rt.ptr_is_null(ptr, align)` when `align != 1`);
/// - any non-16-aligned constant `C` (`(C & 15) != 0`, including `4294967295` / `usize::MAX` in
///   `Weak::is_dangling`, `-1` for `| 0`, and `1, 2, 4, 8` dangling alignments): guards `__rt.addr`
///   with `typeof ptr === "number"` and `__rt.ptr_align_mask(ptr, align, 15) === (C & 15)` so live
///   aligned pointers never trigger `_addr_mint` or `FinalizationRegistry.register`;
/// - any 16-aligned dangling constant `16 <= C < 4096`: handles bare integers directly and
///   short-circuits non-empty TypedArray offset-0 slots (`ArrayBuffer.isView(p.$b) && p.$b.byteLength > 0`)
///   without touching private `__rt._*` state or minting a synthetic address.
pub fn simplify_addr_zero_eq(lhs: &Expr, rhs: &Expr) -> Option<Expr> {
    let ((ptr, align, wrap), const_expr) = if let Some(info) = unwrap_addr_ptr_wrapped(lhs) {
        (info, rhs)
    } else {
        (unwrap_addr_ptr_wrapped(rhs)?, lhs)
    };

    if is_zero_num(const_expr) {
        let args = if is_one_num(&align) {
            vec![ptr]
        } else {
            vec![ptr, align]
        };
        return Some(jsast::rt_call("ptr_is_null", args));
    }

    // Non-zero constant fast paths evaluate `ptr` in multiple positions, so require a cheap
    // side-effect-free expression.
    if !duplicable(&ptr, &[]) {
        return None;
    }

    let c_u32 = match wrap {
        AddrWrap::U32 | AddrWrap::Bare => exact_u32_lit(const_expr)?,
        AddrWrap::I32 => exact_i32_lit(const_expr)? as u32,
    };
    if c_u32 == 0 {
        return None;
    }

    let num_val = match wrap {
        AddrWrap::Bare => ptr.clone(),
        AddrWrap::U32 => jsast::u32_wrap(ptr.clone()),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, ptr.clone(), jsast::num(0.0)),
    };
    let num_cmp = jsast::binary(BinOp::StrictEq, num_val, const_expr.clone());

    let addr_call = jsast::rt_call("addr", vec![ptr.clone(), align.clone()]);
    let addr_val = match wrap {
        AddrWrap::Bare => addr_call,
        AddrWrap::U32 => jsast::u32_wrap(addr_call),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, addr_call, jsast::num(0.0)),
    };
    let addr_cmp = jsast::binary(BinOp::StrictEq, addr_val, const_expr.clone());

    let is_num = jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, ptr.clone()),
        jsast::string("number"),
    );
    let non_nullish = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::null()),
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::undefined()),
    );

    let low = c_u32 & 15;
    if low != 0 {
        // Every synthetic base minted by `_addr_mint` is a multiple of at least 16, and
        // `_zst_addr` (`2^29`) is also a multiple of 16, so `ptr_align_mask(ptr, align, 15)`
        // filters out all offset-0 / 16-aligned live pointers without minting.
        let mask_match = jsast::binary(
            BinOp::StrictEq,
            jsast::rt_call("ptr_align_mask", vec![ptr, align, jsast::num(15.0)]),
            jsast::num(f64::from(low)),
        );
        let obj_branch = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, non_nullish, mask_match),
            addr_cmp,
        );
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    if c_u32 < 4096 {
        // 16-aligned dangling constant `16 <= C < 4096`: a live non-empty TypedArray slot at
        // offset 0 with no `$pr`/`$f` cannot be `_dangling(C)` (which uses frozen empty `[]`),
        // `_boxed`, or `_field_view_of`, and its synthetic base is always in `[4096, 2^32 - span]`.
        // Uses only standard JS predicates so InlinePrelude/ESM shim pruning is unaffected.
        let is_live_typed_array_slot0 = [
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, ptr.clone()),
                jsast::string("object"),
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(ptr.clone(), "$pr"),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(ptr.clone(), "$f"),
                jsast::undefined(),
            ),
            jsast::binary(BinOp::StrictEq, ptr::slot_off(ptr.clone()), jsast::num(0.0)),
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![ptr::slot_buf(ptr.clone())],
            ),
            jsast::binary(
                BinOp::Gt,
                jsast::member(ptr::slot_buf(ptr), "byteLength"),
                jsast::num(0.0),
            ),
        ]
        .into_iter()
        .reduce(|acc, item| jsast::binary(BinOp::And, acc, item))
        .expect("non-empty predicate list");

        let obj_branch = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                non_nullish,
                jsast::not(is_live_typed_array_slot0),
            ),
            addr_cmp,
        );
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    None
}

/// Matches `__rt.addr(ptr, size)` (optionally wrapped in `>>> 0`, `| 0`, or a wider bitmask)
/// masked by a power-of-two alignment mask `mask` in `{1, 3, 7, 15}` (via `& mask` or unsigned
/// `% (mask + 1)`), returning `__rt.ptr_align_mask(ptr, size, mask)` so callers avoid `_addr_mint`.
///
/// Sound because every synthetic base minted by `_addr_mint` is a multiple of at least 16
/// (`k >= 4`), and `_zst_addr` (`2^29`) is also a multiple of 16.
pub fn simplify_addr_align_mask(addr_expr: &Expr, mask: u32) -> Option<Expr> {
    if !matches!(mask, 1 | 3 | 7 | 15) {
        return None;
    }
    let (ptr, size) = unwrap_addr_ptr_for_mask(addr_expr, mask)?;
    Some(jsast::rt_call(
        "ptr_align_mask",
        vec![ptr, size, jsast::num(f64::from(mask))],
    ))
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
        Expr::Object(entries) => reads
            .iter()
            .all(|name| jsast::folds_property(entries, name)),
        _ => false,
    }
}

/// Extracts `(prefix_stmts, buf, off)` from a window slot literal `{ $b, $o, $w: N }`
/// (or a comma sequence ending in one) with a statically non-`undefined` numeric `$w`.
fn match_window_slot_parts(expr: &Expr) -> Option<(&[Expr], &Expr, &Expr)> {
    let (prefix, obj) = match expr {
        Expr::Object(entries) => (&[][..], entries),
        Expr::Seq(items) => {
            let (last, head) = items.split_last()?;
            let Expr::Object(entries) = last else {
                return None;
            };
            (head, entries)
        }
        _ => return None,
    };
    let [(k0, buf), (k1, off), (k2, win)] = obj.as_slice() else {
        return None;
    };
    if k0 == BUF && k1 == OFF && k2 == ptr::WINDOW && matches!(win, Expr::Num(_) | Expr::RawNum(_))
    {
        Some((prefix, buf, off))
    } else {
        None
    }
}

/// Whether `expr` is a cheap, side-effect-free slot buffer/offset expression (`x`, `1`, `c.$b`,
/// `c.$o + 1`) safe to re-read up to 4 times without introducing a comma-sequence temp.
fn is_cheap_pure_slot_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_cheap_pure_slot_expr(l) && is_cheap_pure_slot_expr(r)
        }
        _ => false,
    }
}

/// Whether `expr` only reads local/scalar bindings and performs pure scalar ops (no property
/// loads, array indexing, calls, or mutations), so writing fields on `target` cannot change it.
fn is_pure_local_scalar_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Not | jsast::UnOp::BitNot | jsast::UnOp::Neg, inner) => {
            is_pure_local_scalar_expr(inner)
        }
        Expr::Binary(
            BinOp::BitOr
            | BinOp::UShr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            lhs,
            rhs,
        ) => is_pure_local_scalar_expr(lhs) && is_pure_local_scalar_expr(rhs),
        _ => false,
    }
}

/// Simplifies `off + i` for a constant element stride `i`, folding `k + i` and `(base + k) + i`.
fn add_const_offset(off: &Expr, i: u64) -> Expr {
    const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;
    if i == 0 {
        return off.clone();
    }
    if let Expr::Num(base) = off {
        if base.is_finite() && base.fract() == 0.0 && base.abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(base + i as f64);
        }
    }
    if let Expr::Binary(BinOp::Add, base, rhs) = off {
        if let Expr::Num(k) = rhs.as_ref() {
            if k.is_finite() && k.fract() == 0.0 && k.abs() <= SAFE_OFFSET_LIMIT {
                return jsast::binary(BinOp::Add, (**base).clone(), jsast::num(k + i as f64));
            }
        }
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(i as f64))
}

/// Signedness of a 1-byte direct integer or `#[repr(u8|i8)]` fieldless numeric enum
/// (`u8`, `i8`, `tinystr::AsciiByte`, `utf_types::Ascii`).
fn byte_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Integer { signed, bits: 8 }) => Some(*signed),
        Some(TypeKind::Adt {
            form: NominalForm::Enum,
            ..
        }) if !table.is_indirect(peeled) => match table.enum_repr(peeled) {
            Some(EnumRepr::Number { signed, bits: 8 }) => Some(signed),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `from` and `to` are two distinct homogeneous-element aggregates over the same leaf type
/// whose JS field shapes differ even though their Rust byte sizes match.
fn is_distinct_homogeneous_elems_pair(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> bool {
    if from == to {
        return false;
    }
    let Some((leaf_ty, _, _)) = super::pod_codec::classify_pod_elem_dag_auto(table, interns, from)
    else {
        return false;
    };
    super::pod_codec::classify_pod_elem_dag(table, interns, to, leaf_ty, true).is_some()
}

/// Whether `from` and `to` are two distinct homogeneous-byte aggregates (e.g.
/// `GenericArray<u8, U64>` vs `GenericArray<GenericArray<u8, U64>, U1>`) whose JS field shapes
/// differ even though their Rust byte sizes match.
fn is_distinct_homogeneous_bytes_pair(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> bool {
    from != to
        && matches!(
            super::pod_codec::classify_pod_byte_dag(table, interns, from),
            Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
        && matches!(
            super::pod_codec::classify_pod_byte_dag(table, interns, to),
            Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
}

/// Stable 32-bit fingerprint of `table.peeled(ty)` used to match equal-size tagged-enum payload
/// fields (`Option<String>` vs `String`) during `unscale` / `pod_field_unwrap`.
fn type_fp(table: &TypeTable, ty: TypeId) -> u32 {
    (table.peeled(ty).0 & 0xFFFF_FFFF) as u32
}

/// If `from` is a tagged enum (`Tag` / `IntTag`) that has an offset-0 variant field whose peeled
/// type equals `to` (e.g. `Option<String>` -> `String`), returns that field's JS property key.
fn equal_size_tagged_enum_payload_key(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<FieldKey> {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if !matches!(
        table.enum_repr(from),
        Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
    ) {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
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

/// `p.meta`, the metadata half of a fat pointer.
pub fn meta(pointer: Expr) -> Expr {
    jsast::member(pointer, META)
}

/// The string a `__rt.str_bytes(s)` call encodes, or the expression back when it is anything else
/// (`ptr.rs::str_bytes_operand`). `str_bytes` has no effect a program can observe, so a consumer
/// that needs only what the string itself answers may drop the call.
fn str_bytes_operand(expr: Expr) -> Result<Expr, Expr> {
    match expr {
        Expr::Call(callee, mut args)
            if args.len() == 1 && rt_member(&callee) == Some("str_bytes") =>
        {
            Ok(args.pop().expect("one argument"))
        }
        other => Err(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::semantic::DefinitionId;
    use rcgjs_object::jir::types::{
        FieldDescriptor, JsFacts, LayoutFacts, TypeDescriptor, TypeMeta, VariantDescriptor,
    };

    fn make_struct_desc(
        id: u128,
        size: u64,
        fields: Vec<FieldDescriptor>,
        name: rcgjs_object::jir::interns::StrId,
    ) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name,
                    fields: fields.clone(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(size),
                unsized_prefix: None,
                align: Some(size.min(4)),
                sized: true,
                zst: false,
                one_zst: false,
                needs_drop: false,
                has_own_drop: false,
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields,
            },
        }
    }

    fn make_usize_desc(id: u128) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                unsized_prefix: None,
                align: Some(4),
                sized: true,
                zst: false,
                one_zst: false,
                needs_drop: false,
                has_own_drop: false,
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn simplify_addr_zero_eq_handles_null_usize_max_dangling_and_executes_in_node() {
        let addr_u32 =
            |p: Expr, sz: f64| jsast::u32_wrap(jsast::rt_call("addr", vec![p, jsast::num(sz)]));
        let addr_i32 = |p: Expr, sz: f64| {
            jsast::binary(
                BinOp::BitOr,
                jsast::rt_call("addr", vec![p, jsast::num(sz)]),
                jsast::num(0.0),
            )
        };

        // 1. C === 0 -> __rt.ptr_is_null(p)
        let eq0 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(0.0))
            .expect("C=0 must simplify");
        assert_eq!(jsast::expr_to_string(&eq0), "__rt.ptr_is_null(p)");

        // 2. C === 4294967295 (usize::MAX in Weak::is_dangling) -> zero-mint guard
        let eq_max =
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4_294_967_295.0))
                .expect("usize::MAX must simplify");
        let eq_max_js = jsast::expr_to_string(&eq_max);
        assert!(eq_max_js.contains("typeof p === \"number\""), "{eq_max_js}");
        assert!(
            eq_max_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "{eq_max_js}"
        );

        // 3. Signed `| 0` with `-1` -> zero-mint guard
        let eq_neg1 = simplify_addr_zero_eq(
            &addr_i32(jsast::id("p"), 1.0),
            &jsast::unary(UnOp::Neg, jsast::num(1.0)),
        )
        .expect("i32 -1 must simplify");
        let eq_neg1_js = jsast::expr_to_string(&eq_neg1);
        assert!(eq_neg1_js.contains("(p | 0) === -1"), "{eq_neg1_js}");
        assert!(
            eq_neg1_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "{eq_neg1_js}"
        );

        // 4. Dangling alignments C = 4 (non-16-aligned) and C = 16 (16-aligned < 4096)
        let eq4 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 4.0), &jsast::num(4.0))
            .expect("C=4 must simplify");
        let eq4_js = jsast::expr_to_string(&eq4);
        assert!(
            eq4_js.contains("__rt.ptr_align_mask(p, 4, 15) === 4"),
            "{eq4_js}"
        );

        let eq16 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 16.0), &jsast::num(16.0))
            .expect("C=16 must simplify");
        let eq16_js = jsast::expr_to_string(&eq16);
        assert!(eq16_js.contains("ArrayBuffer.isView"), "{eq16_js}");
        assert!(
            !eq16_js.contains("__rt._"),
            "must not reference private __rt._* state: {eq16_js}"
        );

        // 5. Real heap-aligned constants >= 4096 must NOT simplify.
        assert!(
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4096.0)).is_none()
        );
        assert!(
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(8192.0)).is_none()
        );

        // 6. Non-duplicable impure pointer must NOT simplify for non-zero constants.
        assert!(simplify_addr_zero_eq(
            &addr_u32(jsast::call(jsast::id("impure"), Vec::new()), 1.0),
            &jsast::num(4_294_967_295.0),
        )
        .is_none());

        // 7. Execute all generated expressions in Node against runtime/shim.js and verify
        //    exact equivalence AND zero `_addr_mint` on live pointers.
        let script = format!(
            "{shim}\n\
             const checkMax = (p) => {eq_max_js};\n\
             const checkNeg1 = (p) => {eq_neg1_js};\n\
             const check4 = (p) => {eq4_js};\n\
             const check16 = (p) => {eq16_js};\n\
             const rcInner = {{ strong: 1, weak: 1 }};\n\
             const liveSlot = {{ $b: [rcInner], $o: 0 }};\n\
             const live16 = {{ $b: new Uint8Array(32), $o: 0 }};\n\
             if (checkMax(liveSlot) !== false) throw new Error('liveSlot max');\n\
             if (checkMax(rcInner) !== false) throw new Error('rcInner max');\n\
             if (checkNeg1(liveSlot) !== false) throw new Error('liveSlot neg1');\n\
             if (check4(liveSlot) !== false) throw new Error('liveSlot 4');\n\
             if (check16(live16) !== false) throw new Error('live16 16');\n\
             if (__rt._addrs.has(liveSlot.$b) || __rt._addrs.has(rcInner) || __rt._addrs.has(live16.$b)) {{\n\
               throw new Error('live pointer must NOT mint');\n\
             }}\n\
             if (checkMax(4294967295) !== true || checkMax(-1) !== true) throw new Error('num max');\n\
             if (checkMax(null) !== false || checkMax(undefined) !== false) throw new Error('nullish max');\n\
             if (checkMax({{ $b: 4294967295, $o: 0 }}) !== true) throw new Error('num-buf max');\n\
             if (checkMax({{ $pr: 4294967295 }}) !== true) throw new Error('pr max');\n\
             if (checkNeg1(-1) !== true || checkNeg1(4294967295) !== true) throw new Error('num neg1');\n\
             if (check4(4) !== true || check4(__rt._dangling(4)) !== true) throw new Error('dangling 4');\n\
             if (check16(16) !== true || check16(__rt._dangling(16)) !== true) throw new Error('dangling 16');\n\
             if (check16(__rt.box(__rt._dangling(16).$b)) !== true) throw new Error('boxed dangling 16');\n\
             const interior = {{ $b: new Uint8Array(32), $o: 15 }};\n\
             if (checkMax(interior) !== false) throw new Error('interior max');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn lower_unwindow_folds_field_slots_and_windows_and_preserves_array_slices() {
        // 1. Owned field slot `{ $b: x, $o: "buf", $f: 1 }` -> `{ $b: x.buf, $o: 0 }`
        let owned = JsCx::lower_unwindow(
            ptr::owned_field_slot(jsast::id("x"), jsast::string("buf")),
            16,
        );
        assert_eq!(jsast::expr_to_string(&owned), "{ $b: x.buf, $o: 0 }");

        // 2. String-keyed field slot `{ $b: x, $o: "buf" }` -> `{ $b: x.buf, $o: 0 }`
        let field = JsCx::lower_unwindow(ptr::slot(jsast::id("x"), jsast::string("buf")), 16);
        assert_eq!(jsast::expr_to_string(&field), "{ $b: x.buf, $o: 0 }");

        // 3. Owned tuple field slot `{ $b: tup, $o: 0, $f: 1 }` -> `{ $b: tup[0], $o: 0 }`
        let tup_field =
            JsCx::lower_unwindow(ptr::owned_field_slot(jsast::id("tup"), jsast::num(0.0)), 4);
        assert_eq!(jsast::expr_to_string(&tup_field), "{ $b: tup[0], $o: 0 }");

        // 4. Window slot `{ $b: arr, $o: 2, $w: 4 }` -> `{ $b: arr, $o: 2 }`
        let win = JsCx::lower_unwindow(ptr::window_slot(jsast::id("arr"), jsast::num(2.0), 4), 4);
        assert_eq!(jsast::expr_to_string(&win), "{ $b: arr, $o: 2 }");

        // 5. Negative: numeric slice-of-arrays slot `{ $b: mat, $o: 0 }` (no `$f: 1`) MUST keep `__rt.unwindow`.
        let mat = JsCx::lower_unwindow(ptr::slot(jsast::id("mat"), jsast::num(0.0)), 4);
        assert_eq!(
            jsast::expr_to_string(&mat),
            "__rt.unwindow({ $b: mat, $o: 0 }, 4)"
        );

        // 6. Negative: bare identifier `p` MUST keep `__rt.unwindow`.
        let ident = JsCx::lower_unwindow(jsast::id("p"), 4);
        assert_eq!(jsast::expr_to_string(&ident), "__rt.unwindow(p, 4)");
    }

    #[test]
    fn single_field_pod_elem_view_folding_matches_runtime_shim_in_node() {
        let mut interns = Interns::new();
        let usize_id = TypeId(1);
        let cell_id = TypeId(2);
        let atomic_id = TypeId(3);
        let pair_id = TypeId(4);
        let k_zero = interns.intern_str("_0");
        let k_v = interns.intern_str("v");
        let k_a = interns.intern_str("a");
        let k_b = interns.intern_str("b");
        let n_cell = interns.intern_str("UnsafeCell");
        let n_atomic = interns.intern_str("AtomicUsize");
        let n_pair = interns.intern_str("Pair");

        let table = TypeTable::from(vec![
            make_usize_desc(usize_id.0),
            make_struct_desc(
                cell_id.0,
                4,
                vec![FieldDescriptor {
                    key: FieldKey::Name(k_zero),
                    ty: usize_id,
                    offset: 0,
                }],
                n_cell,
            ),
            make_struct_desc(
                atomic_id.0,
                4,
                vec![FieldDescriptor {
                    key: FieldKey::Name(k_v),
                    ty: cell_id,
                    offset: 0,
                }],
                n_atomic,
            ),
            make_struct_desc(
                pair_id.0,
                8,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_a),
                        ty: usize_id,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k_b),
                        ty: usize_id,
                        offset: 4,
                    },
                ],
                n_pair,
            ),
        ]);

        // Verify `classify_pod_elem_dag` recognizes count == 1 for UnsafeCell & AtomicUsize,
        // and count == 2 for Pair.
        let (c_cell, dag_cell) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, cell_id, usize_id, true,
        )
        .expect("UnsafeCell<usize> DAG");
        assert_eq!(c_cell, 1);
        let (c_atomic, dag_atomic) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, atomic_id, usize_id, true,
        )
        .expect("AtomicUsize DAG");
        assert_eq!(c_atomic, 1);
        let (c_pair, _) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, pair_id, usize_id, true,
        )
        .expect("Pair DAG");
        assert_eq!(c_pair, 2);

        // Verify `single_field_struct_chain_for` and `fold_single_field_pod_elem_view` via
        // direct end-to-end execution of the generated AST expressions in Node.
        let mut next_t = 0usize;
        let mut alloc_t = || {
            let n = format!("$t{next_t}");
            next_t += 1;
            n
        };
        let slot_cell = ptr::owned_field_slot(jsast::id("a"), jsast::string("v"));
        let folded_cell = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            cell_id,
            usize_id,
            &slot_cell,
            &dag_cell,
            &mut alloc_t,
        )
        .expect("UnsafeCell field slot must fold");
        let slot_atomic = ptr::owned_field_slot(jsast::id("s"), jsast::string("cnt"));
        let folded_atomic = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            atomic_id,
            usize_id,
            &slot_atomic,
            &dag_atomic,
            &mut alloc_t,
        )
        .expect("AtomicUsize field slot must fold");
        let folded_ident = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            cell_id,
            usize_id,
            &jsast::id("p"),
            &dag_cell,
            &mut alloc_t,
        )
        .expect("Ident pointer must fold");
        assert!(
            fold_single_field_pod_elem_view_with(
                &table,
                &interns,
                pair_id,
                usize_id,
                &jsast::id("p"),
                &dag_cell,
                &mut alloc_t,
            )
            .is_none(),
            "2-field Pair must NOT fold as single-field chain"
        );

        let cell_js = jsast::expr_to_string(&folded_cell);
        let atomic_js = jsast::expr_to_string(&folded_atomic);
        let ident_js = jsast::expr_to_string(&folded_ident);
        let dag_cell_js = jsast::expr_to_string(&dag_cell);
        let dag_atomic_js = jsast::expr_to_string(&dag_atomic);
        let script = format!(
            "{shim}\n\
             let $t0, $t1, $t2, $t3, $t4;\n\
             const foldCell = (a) => {cell_js};\n\
             const foldAtomic = (s) => {atomic_js};\n\
             const foldIdent = (p) => {ident_js};\n\
             const cellU = {{ _0: 7 }};\n\
             const atomicU = {{ v: cellU }};\n\
             const v1 = foldCell(atomicU);\n\
             if (__rt._pod_elem_view_of !== null) throw new Error('must not allocate Proxy');\n\
             if (v1.$b[v1.$o] !== 7) throw new Error('cell read');\n\
             v1.$b[v1.$o] = 99;\n\
             if (cellU._0 !== 99) throw new Error('cell write');\n\
             const pU = {{ $b: atomicU, $o: 'v', $f: 1 }};\n\
             if (!__rt.ptr_eq(v1, pU) || __rt.addr(v1, 4) !== __rt.addr(pU, 4)) throw new Error('cell provenance');\n\
             const shared = {{ cnt: {{ v: {{ _0: 5 }} }} }};\n\
             const v2 = foldAtomic(shared);\n\
             if (__rt._pod_elem_view_of !== null) throw new Error('2-level must not allocate Proxy');\n\
             v2.$b[v2.$o] = 123;\n\
             if (shared.cnt.v._0 !== 123) throw new Error('2-level write');\n\
             if (!__rt.ptr_eq(v2, {{ $b: shared, $o: 'cnt', $f: 1 }})) throw new Error('2-level ptr_eq');\n\
             if (__rt.pod_unelem_view(v2, 1, {dag_atomic_js}).$b !== shared) throw new Error('2-level unelem');\n\
             const v3 = foldIdent(pU);\n\
             if (v3.$b[v3.$o] !== 99 || __rt.pod_unelem_view(v3, 1, {dag_cell_js}) !== pU) throw new Error('ident fold');\n\
             // Uninitialized field falls back cleanly to pod_elem_view.\n\
             const uninit = {{ v: undefined }};\n\
             const vu = foldCell(uninit);\n\
             vu.$b[vu.$o] = 55;\n\
             if (uninit.v._0 !== 55) throw new Error('uninit fallback');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
