//! Reference borrows (`&place` / `&mut place`), raw views (`&raw`), slot construction, and
//! pointer metadata extraction.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, BUF, META, OFF};
use mires_object::jir::interns::StrId;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, DefinitionId, DropGlue, ItemId, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{AdtKind, FieldIdx, FieldKey, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::addr_free::{
    aggregate_track_state, is_ever_intercepted_std_op, is_ref_or_raw_ptr, local_view_is_addr_free,
    std_op_addr_free_arg_mode, ty_may_contain_ptr, AddrTrackState, LocalAddrFreeOracle,
    StdOpArgAddrMode, DEEP_PARAM0_SLOT,
};

use super::super::ptr::cast_aggregate::FieldRawViewMode;
use super::super::value::{self, is_slot_pointee};
use super::super::{decline, shim_call, JsCx, Res};
use super::{
    attach_field_addr_meta, reborrowed, FieldPlaceMeta, JsPlace, PlaceMeta, SlotAccess, StrPlace,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Tier2UnionBorrowKind {
    SharedRef,
    MutRef,
    ConstRaw,
    MutRaw,
}

impl<'a> JsCx<'a> {
    /// `&place` / `&mut place` (`place.rs::codegen_ref`).
    pub fn borrow_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.borrow_view_for(None, root, path, mutable)
    }

    /// Like [`Self::borrow_view`], carrying the defining SSA [`ValueId`] when available so
    /// address-observation analysis inspects only this borrow's uses rather than unioning all
    /// identical-path borrows in the function.
    pub(in crate::lower::js) fn borrow_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if !mutable {
            if let Root::Cell(cell) = root {
                if path.is_empty() && self.is_unboxed_map_key_cell(*cell) {
                    return self.cell_expr(*cell);
                }
            } else if let Root::Value(v) = root {
                if path == [Proj::Deref] && self.unboxed_map_key_cell(*v).is_some() {
                    return self.expr_of(*v);
                }
            }
        }
        let track_addr = match result {
            Some(r) => !path.is_empty() && self.borrow_view_may_observe_addr_for(r, mutable),
            None => self.borrow_view_may_observe_addr(root, path, mutable),
        };
        let walk = self.walk_place_with(root, path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: true,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![value])
                    } else {
                        value
                    }
                }
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    let live = shim_call(ShimHelper::DetachStrMemo, vec![value]);
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![live])
                    } else {
                        live
                    }
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), false) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.is_fat_str() {
                        if self.needs_byte_slice_ref() {
                            shim_call(ShimHelper::ByteSliceRef, vec![value])
                        } else {
                            value
                        }
                    } else {
                        self.bytes_to_str(value)
                    }
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => identity,
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::FatIdentity(identity), false) => identity,
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (_, false) => self.read_place(&walk.place),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            if self.needs_byte_slice_ref() {
                if let Some(TypeKind::Slice(element)) = value::kind(self.table, walk.ty) {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(self.table, *element)
                    {
                        let mut args = vec![identity];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Ok(shim_call(ShimHelper::ByteSliceRef, args));
                    }
                }
            }
            return Ok(identity);
        }
        if let JsPlace::Array {
            pointer,
            length: width,
            ..
        } = &walk.place
        {
            if self.table.is_indirect(walk.ty) {
                if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                    let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                    return Ok(self.raw_array_to_ref_for(
                        walk.ty,
                        element,
                        *width,
                        pointer.clone(),
                        seeds.as_deref(),
                    ));
                }
                return Ok(shim_call(
                    ShimHelper::ArrayRef,
                    vec![pointer.clone(), jsast::num(*width as f64)],
                ));
            }
            return Ok(pointer.clone());
        }
        if let JsPlace::ByteLayoutSub { buf, off, ty } = walk.place {
            return self.borrow_byte_layout_sub(buf, off, ty, false);
        }
        if let JsPlace::ByteLayoutSlot { pointer, size } = walk.place {
            if self.table.is_indirect(walk.ty) {
                let (buf, off) = self.unwrap_byte_layout_slot(pointer, size);
                return self.borrow_byte_layout_sub(buf, off, walk.ty, false);
            }
            return Ok(pointer);
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
            let window =
                super::super::ptr::sequenced_vec(pre, ptr::window_slot(buf_tail, off, width));
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                return Ok(self.raw_array_to_ref_for(
                    walk.ty,
                    element,
                    width,
                    window,
                    seeds.as_deref(),
                ));
            }
            return Ok(shim_call(
                ShimHelper::ArrayRef,
                vec![window, jsast::num(width as f64), jsast::num(1.0)],
            ));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping borrow of SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(OpClass::Place, "escaping borrow of SoA bool field"));
        }
        if matches!(walk.place, JsPlace::FlatI64Elem { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of FlatI64Array element",
            ));
        }
        if matches!(walk.place, JsPlace::SplitI64Field { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of split i64 struct field",
            ));
        }
        if let JsPlace::FlatFieldsSub { base, prefix, ty } = walk.place {
            if result.is_some_and(|r| {
                !self.plan.physical_slots.contains(&r)
                    && crate::plan::flat_fields::is_local_flat_fields_sub_borrow(
                        self.func, self.table, r,
                    )
            }) {
                return Ok(base);
            }
            if !mutable && result.is_some_and(|r| {
                !self.plan.physical_slots.contains(&r)
                    && crate::plan::flat_fields::is_materializable_shared_flat_fields_sub_borrow(
                        self.func, self.table, r,
                    )
            }) {
                return Ok(self.read_flat_fields_sub(base, &prefix, ty, self.flat_fields_plan()));
            }
            return Err(decline(
                OpClass::Place,
                "escaping borrow of FlatFields flattened sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::FlatArrayDynElem { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of dynamically indexed FlatFields array element",
            ));
        }
        if let JsPlace::TaggedIntPayload(expr) = walk.place {
            if mutable {
                return Err(decline(
                    OpClass::Place,
                    "mutable borrow of packed TaggedInt enum payload",
                ));
            }
            return Ok(ptr::slot(jsast::array(vec![expr]), jsast::num(0)));
        }
        if let Some(uf) = walk.meta.union_field() {
            if self.byte_layout_union_size(uf.union_ty).is_none()
                && matches!(walk.place, JsPlace::Field { .. } | JsPlace::Elem { .. })
            {
                let kind = if mutable {
                    Tier2UnionBorrowKind::MutRef
                } else {
                    Tier2UnionBorrowKind::SharedRef
                };
                return self.borrow_tier2_union_field(
                    uf, walk.place, walk.ty, walk.meta, kind, track_addr,
                );
            }
        }
        if self.table.is_indirect(walk.ty) {
            return Ok(self.borrow_indirect_place(
                root, path, mutable, track_addr, walk.place, walk.ty, walk.meta,
            ));
        }
        let slot = self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
        if track_addr {
            if let PlaceMeta::Field(f) = &walk.meta {
                if f.needs_addr_meta() {
                    return Ok(attach_field_addr_meta(slot, f));
                }
            }
        }
        Ok(slot)
    }

    /// Hardens shared (`&u.f`, `&raw const u.f`) and mutable (`&mut u.f`, `&raw mut u.f`) borrows
    /// of Tier-2 object-backed multi-field union fields:
    /// - Shared (`SharedRef` / `ConstRaw`): dynamically puns an inactive field (`u[f] === undefined`)
    ///   via `emit_dynamic_union_field_pun` without mutating `u`.
    /// - Mutable (`MutRef` / `MutRaw`): materializes `u[f]` (via dynamic punning if transmutable,
    ///   else a fresh `{}`/`[]` if indirect) and clears every non-ZST sibling field to `undefined`
    ///   so the single-active-field invariant holds before returning the borrow or raw pointer.
    fn borrow_tier2_union_field(
        &mut self,
        uf: super::UnionFieldAccess,
        place: JsPlace,
        walk_ty: TypeId,
        meta: PlaceMeta,
        kind: Tier2UnionBorrowKind,
        track_addr: bool,
    ) -> Res<Expr> {
        let Some(fd) = self.table.field(uf.union_ty, None, FieldIdx(uf.field_idx)) else {
            return Err(decline(
                OpClass::Place,
                "missing Tier-2 union field descriptor",
            ));
        };
        let (base_expr, key_expr, is_proto) = match place {
            JsPlace::Field { base, name } => {
                let is_p = name == jsast::PROTO_KEY;
                (base, jsast::string(name), is_p)
            }
            JsPlace::Elem { base, index } => {
                let is_p = matches!(&index, Expr::Str(k) if k == jsast::PROTO_KEY);
                (base, index, is_p)
            }
            _ => unreachable!("borrow_tier2_union_field expects Field | Elem"),
        };
        let is_raw = matches!(
            kind,
            Tier2UnionBorrowKind::ConstRaw | Tier2UnionBorrowKind::MutRaw
        );
        let mutable = matches!(
            kind,
            Tier2UnionBorrowKind::MutRef | Tier2UnionBorrowKind::MutRaw
        );
        let u_name = "$u".to_owned();
        let u_id = jsast::id(u_name.clone());
        let read_cur = if is_proto {
            let has_own = jsast::method_call(
                jsast::member(
                    jsast::member(jsast::id("Object"), "prototype"),
                    "hasOwnProperty",
                ),
                "call",
                vec![u_id.clone(), key_expr.clone()],
            );
            jsast::cond(
                has_own,
                jsast::index(u_id.clone(), key_expr.clone()),
                jsast::undefined(),
            )
        } else {
            value::field_expr(self.interns, u_id.clone(), fd.key)
        };
        let pun_expr = self.emit_dynamic_union_field_pun(
            u_id.clone(),
            uf.union_ty,
            uf.field_idx,
            fd.key,
            walk_ty,
        )?;
        let active_result = if is_raw {
            if !is_slot_pointee(self.table, walk_ty) {
                read_cur.clone()
            } else {
                let slot = if self.table.is_indirect(walk_ty) {
                    ptr::owned_field_slot(u_id.clone(), key_expr.clone())
                } else {
                    ptr::slot(u_id.clone(), key_expr.clone())
                };
                if track_addr {
                    if let PlaceMeta::Field(ref f) = meta {
                        if f.needs_addr_meta() {
                            attach_field_addr_meta(slot, f)
                        } else {
                            slot
                        }
                    } else {
                        slot
                    }
                } else {
                    slot
                }
            }
        } else if self.table.is_indirect(walk_ty) {
            if track_addr && self.heap().ty_needs_field_box_tracking(self.table, walk_ty) {
                if let PlaceMeta::Field(ref f) = meta {
                    let mut args = vec![
                        u_id.clone(),
                        key_expr.clone(),
                        jsast::num(f.field_offset as f64),
                        jsast::num(f.parent_size as f64),
                    ];
                    if let Some(ps) = f
                        .track_parent_slot
                        .as_ref()
                        .filter(|e| matches!(e, Expr::Ident(_)))
                        .cloned()
                    {
                        args.push(ps);
                    }
                    shim_call(ShimHelper::TrackField, args)
                } else {
                    read_cur.clone()
                }
            } else {
                read_cur.clone()
            }
        } else {
            let slot = ptr::slot(u_id.clone(), key_expr.clone());
            if track_addr {
                if let PlaceMeta::Field(ref f) = meta {
                    if f.needs_addr_meta() {
                        attach_field_addr_meta(slot, f)
                    } else {
                        slot
                    }
                } else {
                    slot
                }
            } else {
                slot
            }
        };

        if !mutable {
            let Some(punned) = pun_expr else {
                return Ok(jsast::call(
                    jsast::arrow(vec![u_name], active_result),
                    vec![base_expr],
                ));
            };
            let inactive_result = if is_raw {
                if is_slot_pointee(self.table, walk_ty) {
                    ptr::slot(jsast::array(vec![punned]), jsast::num(0.0))
                } else {
                    punned
                }
            } else if self.table.is_indirect(walk_ty) {
                punned
            } else {
                ptr::slot(jsast::array(vec![punned]), jsast::num(0.0))
            };
            let is_active = jsast::binary(BinOp::StrictNe, read_cur, jsast::undefined());
            return Ok(jsast::call(
                jsast::arrow(
                    vec![u_name],
                    jsast::cond(is_active, active_result, inactive_result),
                ),
                vec![base_expr],
            ));
        }

        let mut body = Vec::new();
        let u_atom = super::super::Atom::ident(u_name.clone());
        let fallback_container = if self.table.is_indirect(walk_ty) {
            let fresh = value::fresh_container_for_with_flat_plans(
                self.table,
                self.interns,
                walk_ty,
                self.opts.is_optimized(),
                self.flat_plans(),
            )
            .unwrap_or_else(|| {
                if self.flat_array_shape(walk_ty).is_some()
                    || matches!(
                        value::kind(self.table, self.table.peeled(walk_ty)),
                        Some(
                            TypeKind::Array { .. }
                                | TypeKind::Tuple(_)
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
                        )
                    )
                {
                    jsast::array(Vec::new())
                } else {
                    jsast::object(Vec::new())
                }
            });
            Some(fresh)
        } else {
            None
        };

        let mut init_stmts = Vec::new();
        let mat_var = match (pun_expr, fallback_container) {
            (Some(pun), Some(fresh)) => {
                let v_id = jsast::id("$uv");
                init_stmts.push(jsast::let_("$uv", pun));
                init_stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::undefined()),
                    vec![jsast::assign_stmt(jsast::AssignTarget::ident("$uv"), fresh)],
                ));
                Some(v_id)
            }
            (Some(pun), None) => {
                init_stmts.push(jsast::let_("$uv", pun));
                Some(jsast::id("$uv"))
            }
            (None, Some(fresh)) => {
                init_stmts.push(jsast::let_("$uv", fresh));
                Some(jsast::id("$uv"))
            }
            (None, None) => None,
        };
        self.emit_clear_union_sibling_fields(&mut init_stmts, &u_atom, uf.union_ty, uf.field_idx)?;
        if let Some(v_id) = mat_var {
            let assign = if is_proto {
                jsast::expr_stmt(value::define_proto_prop(u_id, v_id))
            } else {
                jsast::assign_stmt(jsast::AssignTarget::index(u_id, key_expr), v_id)
            };
            init_stmts.push(assign);
        }
        let mut active_clear_stmts = Vec::new();
        self.emit_clear_union_sibling_fields(
            &mut active_clear_stmts,
            &u_atom,
            uf.union_ty,
            uf.field_idx,
        )?;
        body.push(jsast::if_else(
            jsast::binary(BinOp::StrictEq, read_cur, jsast::undefined()),
            init_stmts,
            active_clear_stmts,
        ));
        body.push(jsast::ret(active_result));
        Ok(jsast::call(
            jsast::arrow_block(vec![u_name], body),
            vec![base_expr],
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors borrow_view_for indirect-place state without introducing a one-off carrier struct"
    )]
    fn borrow_indirect_place(
        &mut self,
        root: &Root,
        path: &[Proj],
        mutable: bool,
        track_addr: bool,
        place: JsPlace,
        ty: TypeId,
        meta: PlaceMeta,
    ) -> Expr {
        if let Some(unwrapped) =
            self.try_unwrap_immut_dyn_downcast_slot(root, path, mutable, &place, ty, &meta)
        {
            return unwrapped;
        }
        let elide_pod_init = self.opts.is_optimized()
            && super::super::ptr::is_deeply_freeze_and_uninit_free(self.table, self.interns, ty)
            && !self.path_crosses_union(root, path)
            && ((!mutable && !track_addr) || self.is_initialized_container_slot_origin(root, path));
        if track_addr && !self.is_byte_slice_ref_ty(ty) {
            return self.track_indirect_addr_place(place, ty, meta, elide_pod_init);
        }
        let value = self.read_indirect_borrow_place(&place, ty, elide_pod_init);
        if self.needs_byte_slice_ref() {
            if let Some(TypeKind::Slice(element)) = value::kind(self.table, self.table.peeled(ty)) {
                if let Some(TypeKind::Integer {
                    width: mires_object::jir::types::IntWidth::W8,
                    signed,
                }) = value::kind(self.table, self.table.peeled(*element))
                {
                    let mut args = vec![value];
                    if *signed {
                        args.push(Expr::Bool(true));
                    }
                    return shim_call(ShimHelper::ByteSliceRef, args);
                }
            }
        }
        value
    }

    fn is_byte_slice_ref_ty(&self, ty: TypeId) -> bool {
        self.needs_byte_slice_ref()
            && matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Slice(element))
                    if matches!(
                        value::kind(self.table, self.table.peeled(*element)),
                        Some(TypeKind::Integer {
                            width: mires_object::jir::types::IntWidth::W8,
                            ..
                        })
                    )
            )
    }

    /// Refined per-borrow address-observation check over `view_may_observe_addr`.
    ///
    /// Falls back to fail-closed `true` unless either:
    /// 1. `view_may_observe_addr` already proved `seed` address-free,
    /// 2. `seed` is a shared `&dyn Trait` borrow whose transitive uses are strictly metadata reads
    ///    (`VtableEq` / `PtrMetadata`), address-free `Deref` data-pointer extractions (from SSA
    ///    devirtualization), and `RCallee::Virtual` calls whose complete live vtable targets in
    ///    `vtable_pics` are all `NoAddrNoRet` on receiver param 0, or
    /// 3. every transitive use of `seed` is address-free once `fmt_kernel`-committed formatting
    ///    argument calls (`Carrier != Baseline`) are recognized as pure value reads.
    fn borrow_view_may_observe_addr_for(&mut self, seed: ValueId, mutable: bool) -> bool {
        if !self.view_may_observe_addr(&[seed]) {
            return false;
        }
        if self.local_view_addr_free_refined(seed) {
            return false;
        }
        if !mutable && self.shared_dyn_view_is_addr_free(seed) {
            return false;
        }
        if self.borrow_view_addr_free_with_fmt_kernel(seed) {
            return false;
        }
        true
    }

    fn local_view_addr_free_refined(&self, seed: ValueId) -> bool {
        local_view_is_addr_free(
            self.func,
            self.table,
            self.interns,
            self.env.heap().std_crate_ids(),
            self,
            seed,
        )
    }

    fn dyn_principal_of_ty(&self, ty: TypeId) -> Option<mires_object::jir::semantic::TraitRefKey> {
        let mut cur = self.table.peeled(ty);
        for _ in 0..4 {
            match &self.table.get(cur)?.kind {
                TypeKind::Dynamic { principal, .. } => return *principal,
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    cur = self.table.peeled(*pointee);
                }
                _ => return None,
            }
        }
        None
    }

    fn shared_dyn_principal_of_val(
        &self,
        v: ValueId,
    ) -> Option<mires_object::jir::semantic::TraitRefKey> {
        let ty = self.func.ty(v)?;
        let TypeKind::Reference {
            mutable: false,
            pointee,
        } = value::kind(self.table, self.table.peeled(ty))?
        else {
            return None;
        };
        let TypeKind::Dynamic {
            principal: Some(principal),
            ..
        } = value::kind(self.table, self.table.peeled(*pointee))?
        else {
            return None;
        };
        Some(*principal)
    }

    fn is_dyn_ref_val(&self, v: ValueId) -> bool {
        let Some(ty) = self.func.ty(v) else {
            return true;
        };
        let Some(pointee) = value::pointee_of(self.table, self.table.peeled(ty)) else {
            return false;
        };
        matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Dynamic { .. })
        )
    }

    fn lookup_addr_free_name(&self, name: &str, slot_idx: usize) -> StdOpArgAddrMode {
        let mode = self
            .env
            .heap()
            .addr_free_ref_params()
            .lookup(name, slot_idx);
        if !matches!(mode, StdOpArgAddrMode::MayObserveOrEscape) {
            return mode;
        }
        if let Some(source) = self.env.abi_plan().and_then(|abi| abi.clones().get(name)) {
            return self
                .env
                .heap()
                .addr_free_ref_params()
                .lookup(source.as_str(), slot_idx);
        }
        StdOpArgAddrMode::MayObserveOrEscape
    }

    fn lookup_addr_free_direct(
        &self,
        item: ItemId,
        link_name: StrId,
        slot_idx: usize,
    ) -> StdOpArgAddrMode {
        let primary = match self.env.call_retargets.get(&item) {
            Some(r) => r.as_str(),
            None => match self.env.interns.str(link_name) {
                Some(s) => s,
                None => return StdOpArgAddrMode::MayObserveOrEscape,
            },
        };
        self.lookup_addr_free_name(primary, slot_idx)
    }

    fn pre_abi_arg_index(&self, item: ItemId, arg_idx: usize) -> Option<usize> {
        match self.env.abi_plan().and_then(|abi| abi.call_signature(item)) {
            Some(sig) => sig.pre_abi_param_index(arg_idx),
            None => Some(arg_idx),
        }
    }

    fn virtual_call_receiver_is_addr_free(
        &self,
        principal: mires_object::jir::semantic::TraitRefKey,
        slot: u32,
        receiver_ty: TypeId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> bool {
        if slot < 3 || self.dyn_principal_of_ty(receiver_ty) != Some(principal) {
            return false;
        }
        let Some(entries) = self.env.plans.vtable_pics.get(&principal) else {
            return false;
        };
        if entries.is_empty() {
            return false;
        }
        // Defense in depth: fail closed if `vtables` records any live vtable for `principal`
        // absent from `vtable_pics`.
        for ((_, p), vt_name) in self.env.plans.vtables {
            if *p == Some(principal) && !entries.iter().any(|e| e.vtable == *vt_name) {
                return false;
            }
        }
        let Some(call_arg_tys) = args
            .iter()
            .skip(1)
            .map(|&v| self.ty_of(v).ok().map(|ty| self.table.peeled(ty)))
            .collect::<Option<Vec<TypeId>>>()
        else {
            return false;
        };
        let call_ret_ty: Option<Option<TypeId>> = match result {
            Some(r) => {
                let Ok(rty) = self.ty_of(r) else {
                    return false;
                };
                Some((!self.table.is_zst(rty)).then(|| self.table.peeled(rty)))
            }
            None => None,
        };
        let mut matched = 0usize;
        for entry in entries {
            let Some(method) = entry.methods.get(&slot) else {
                return false;
            };
            if !method.matches_call_site(args.len(), &call_arg_tys, call_ret_ty) {
                continue;
            }
            matched += 1;
            if !matches!(
                self.lookup_addr_free_name(&method.name, 0),
                StdOpArgAddrMode::NoAddrNoRet
            ) {
                return false;
            }
        }
        matched > 0
    }

    /// Verifies that the raw data pointer extracted via `data = OpKind::Deref(fat)` (from SSA
    /// devirtualization of `&dyn Trait`) never observes the address of the pointed-to value.
    fn dyn_data_ptr_is_addr_free(&mut self, data_val: ValueId) -> bool {
        if !self.view_may_observe_addr(&[data_val]) {
            return true;
        }
        let mut queue = vec![data_val];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let block_count = self.func.blocks.len();
            for bi in 0..block_count {
                let block = &self.func.blocks[RBlockId(bi as u32)];
                if term_uses_value_outside_invoke(&block.term, cur) {
                    return false;
                }
                let plain_len = block.plain_ops.len();
                let total_ops = plain_len + usize::from(block.invoke_op().is_some());
                for oi in 0..total_ops {
                    let op = if oi < plain_len {
                        &self.func.blocks[RBlockId(bi as u32)].plain_ops[oi]
                    } else {
                        match self.func.blocks[RBlockId(bi as u32)].invoke_op() {
                            Some(inv) => inv,
                            None => continue,
                        }
                    };
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    let op_res = op.result;
                    enum Step {
                        Safe,
                        Push(ValueId),
                        CheckAddrFree(ValueId),
                        Fail,
                    }
                    let step = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            op_res.map_or(Step::Fail, Step::Push)
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => op_res.map_or(Step::Fail, Step::Push),
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v: s,
                            to,
                            ..
                        } if *s == cur
                            && matches!(
                                value::kind(self.table, self.table.peeled(*to)),
                                Some(TypeKind::Reference { mutable: false, .. })
                            ) =>
                        {
                            op_res.map_or(Step::Fail, Step::CheckAddrFree)
                        }
                        OpKind::Field { base, .. } if *base == cur => match op_res {
                            None => Step::Safe,
                            Some(r) => {
                                if self
                                    .func
                                    .ty(r)
                                    .is_some_and(|t| !ty_may_contain_ptr(self.table, t))
                                {
                                    Step::Safe
                                } else {
                                    Step::CheckAddrFree(r)
                                }
                            }
                        },
                        OpKind::Deref(p) if *p == cur => match op_res {
                            None => Step::Safe,
                            Some(r) => {
                                if self
                                    .func
                                    .ty(r)
                                    .is_some_and(|t| !ty_may_contain_ptr(self.table, t))
                                {
                                    Step::Safe
                                } else {
                                    Step::CheckAddrFree(r)
                                }
                            }
                        },
                        OpKind::BorrowView {
                            root: Root::Value(u),
                            path,
                            mutable: false,
                        } if *u == cur
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            op_res.map_or(Step::Fail, Step::CheckAddrFree)
                        }
                        OpKind::Drop {
                            root: Root::Value(u),
                            path,
                            glue: DropGlue::None,
                        } if *u == cur && path.is_empty() => Step::Safe,
                        OpKind::Call {
                            callee: RCallee::Direct { item, link_name },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } if args.first() == Some(&cur) && !args[1..].contains(&cur) => {
                            match self.pre_abi_arg_index(*item, 0) {
                                Some(pre_idx)
                                    if pre_idx < DEEP_PARAM0_SLOT
                                        && matches!(
                                            self.lookup_addr_free_direct(
                                                *item, *link_name, pre_idx
                                            ),
                                            StdOpArgAddrMode::NoAddrNoRet
                                        ) =>
                                {
                                    Step::Safe
                                }
                                _ => Step::Fail,
                            }
                        }
                        _ => Step::Fail,
                    };
                    match step {
                        Step::Safe => {}
                        Step::Push(r) => queue.push(r),
                        Step::CheckAddrFree(r) => {
                            if self.view_may_observe_addr(&[r]) {
                                return false;
                            }
                        }
                        Step::Fail => return false,
                    }
                }
            }
        }
        true
    }

    fn shared_dyn_view_is_addr_free(&mut self, seed: ValueId) -> bool {
        let Some(principal) = self.shared_dyn_principal_of_val(seed) else {
            return false;
        };
        let mut queue = vec![seed];
        let mut seen = BTreeSet::new();
        let mut deref_data_vals = Vec::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &self.func.blocks {
                let mut check_target = |target: &mires_jir_ssa::repr::BlockTarget| -> bool {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg != cur {
                            continue;
                        }
                        let Some(&param) = self.func.blocks[target.block].params.get(pos) else {
                            return false;
                        };
                        if self.shared_dyn_principal_of_val(param) != Some(principal) {
                            return false;
                        }
                        queue.push(param);
                    }
                    true
                };
                match &block.term {
                    RTerm::Goto(t) => {
                        if !check_target(t) {
                            return false;
                        }
                    }
                    RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } => {
                        if *scrut == cur || !check_target(default) {
                            return false;
                        }
                        for c in cases {
                            if !check_target(&c.target) {
                                return false;
                            }
                        }
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        if !check_target(normal) || !check_target(unwind) {
                            return false;
                        }
                    }
                    RTerm::Return(v) | RTerm::Throw(v) => {
                        if *v == Some(cur) {
                            return false;
                        }
                    }
                    RTerm::Unreachable => {}
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(u),
                            path,
                            mutable: false,
                        } if *u == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(r) = op.result else { return false };
                            if self.shared_dyn_principal_of_val(r) != Some(principal) {
                                return false;
                            }
                            queue.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(u),
                            path,
                            glue: DropGlue::None,
                        } if *u == cur && path.is_empty() => {}
                        OpKind::VtableEq { fat, .. } if *fat == cur => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v,
                            ..
                        } if *v == cur => {}
                        OpKind::Deref(ptr) if *ptr == cur => {
                            if let Some(data_val) = op.result {
                                deref_data_vals.push(data_val);
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Virtual { slot, receiver },
                            args,
                            track_caller,
                            semantic: CallSemantic::Ordinary,
                        } if !track_caller.is_tracked()
                            && args.first() == Some(&cur)
                            && !args[1..].contains(&cur) =>
                        {
                            if !self.virtual_call_receiver_is_addr_free(
                                principal, *slot, *receiver, args, op.result,
                            ) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        for data_val in deref_data_vals {
            if !self.dyn_data_ptr_is_addr_free(data_val) {
                return false;
            }
        }
        true
    }

    fn is_committed_fmt_kernel_arg_call(&self, op: &Op, cur: ValueId) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if args.as_slice() != [cur] {
            return false;
        }
        let Some(res) = op.result else {
            return false;
        };
        if self.func.values[res].carrier == Carrier::Baseline {
            return false;
        }
        let std_op = match semantic {
            CallSemantic::Standard(so) => Some(*so),
            CallSemantic::Ordinary => match callee {
                RCallee::Direct { item, .. } => {
                    self.env.plans.items.get(item).and_then(|s| s.standard)
                }
                _ => None,
            },
            _ => None,
        };
        matches!(
            std_op,
            Some(
                StandardOperation::FormatArgumentNewDisplay
                    | StandardOperation::FormatArgumentNewLowerHex
                    | StandardOperation::FormatArgumentNewUpperHex
            )
        )
    }

    /// True iff `seed` feeds at least one `fmt_kernel`-committed `FormatArgumentNew*` call
    /// (`Carrier != Baseline`) and every transitive use of `seed` is address-free.
    ///
    /// Uncommitted (`Carrier::Baseline`) formatting calls — e.g. custom `Display` impls that may
    /// inspect pointer addresses — fail closed.
    fn borrow_view_addr_free_with_fmt_kernel(&mut self, seed: ValueId) -> bool {
        let mut queue = vec![seed];
        let mut seen = BTreeSet::new();
        let mut saw_fmt_kernel = false;
        let mut extra_addr_free = Vec::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &self.func.blocks {
                if term_uses_value_outside_invoke(&block.term, cur) {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    if self.is_committed_fmt_kernel_arg_call(op, cur) {
                        saw_fmt_kernel = true;
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(u),
                            path,
                            mutable: false,
                        } if *u == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(u),
                            path,
                            glue: DropGlue::None,
                        } if *u == cur && path.is_empty() => {}
                        OpKind::Deref(p) if *p == cur && !self.is_dyn_ref_val(cur) => {}
                        OpKind::Discriminant(base) if *base == cur => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v,
                            ..
                        } if *v == cur => {}
                        OpKind::Aggregate { ty, .. }
                            if aggregate_track_state(
                                self.table,
                                *ty,
                                AddrTrackState::DirectRef,
                            ) == Some(AddrTrackState::WrappedInAgg) =>
                        {
                            if let Some(r) = op.result {
                                extra_addr_free.push(r);
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if matches!(callee, RCallee::Indirect { .. } | RCallee::Virtual { .. })
                            {
                                return false;
                            }
                            let mut may_ret = false;
                            let mut matched = false;
                            for (arg_idx, &arg) in args.iter().enumerate() {
                                if arg != cur {
                                    continue;
                                }
                                matched = true;
                                let mode = match semantic {
                                    CallSemantic::Standard(std_op) => {
                                        let Some(pre_idx) = (match callee {
                                            RCallee::Direct { item, .. } => {
                                                self.pre_abi_arg_index(*item, arg_idx)
                                            }
                                            _ => Some(arg_idx),
                                        }) else {
                                            return false;
                                        };
                                        let sm = std_op_addr_free_arg_mode(*std_op, pre_idx);
                                        match sm {
                                            StdOpArgAddrMode::MayObserveOrEscape
                                                if !is_ever_intercepted_std_op(*std_op) =>
                                            {
                                                let RCallee::Direct { item, link_name } = callee
                                                else {
                                                    return false;
                                                };
                                                if pre_idx >= DEEP_PARAM0_SLOT {
                                                    return false;
                                                }
                                                self.lookup_addr_free_direct(
                                                    *item, *link_name, pre_idx,
                                                )
                                            }
                                            other => other,
                                        }
                                    }
                                    CallSemantic::Ordinary => {
                                        let RCallee::Direct { item, link_name } = callee else {
                                            return false;
                                        };
                                        let Some(pre_idx) = self.pre_abi_arg_index(*item, arg_idx)
                                        else {
                                            return false;
                                        };
                                        if pre_idx >= DEEP_PARAM0_SLOT {
                                            return false;
                                        }
                                        self.lookup_addr_free_direct(*item, *link_name, pre_idx)
                                    }
                                    CallSemantic::GlobalAllocator
                                    | CallSemantic::RawParts
                                    | CallSemantic::Host(_) => StdOpArgAddrMode::MayObserveOrEscape,
                                };
                                match mode {
                                    StdOpArgAddrMode::NoAddrNoRet => {}
                                    StdOpArgAddrMode::NoAddrMayRet => may_ret = true,
                                    StdOpArgAddrMode::MayObserveOrEscape => return false,
                                }
                            }
                            if !matched {
                                return false;
                            }
                            if may_ret {
                                if let Some(res) = op.result {
                                    let Some(res_ty) = self.func.ty(res) else {
                                        return false;
                                    };
                                    if is_ref_or_raw_ptr(self.table, res_ty) {
                                        queue.push(res);
                                    } else if ty_may_contain_ptr(self.table, res_ty) {
                                        extra_addr_free.push(res);
                                    }
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        if !saw_fmt_kernel {
            return false;
        }
        for v in extra_addr_free {
            if self.view_may_observe_addr(&[v]) {
                return false;
            }
        }
        true
    }

    fn path_crosses_union(&self, root: &Root, path: &[Proj]) -> bool {
        let Some(mut cur_ty) = self.func.root_ty(*root) else {
            return true;
        };
        for step in path {
            if self.table.crosses_transparent_union(cur_ty)
                || matches!(
                    value::kind(self.table, self.table.peeled(cur_ty)),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    })
                )
            {
                return true;
            }
            match step {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = pt;
                }
                Proj::Field { ty, .. } => {
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Ok(elem) = self.element_ty(self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = elem;
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        self.table.crosses_transparent_union(cur_ty)
            || matches!(
                value::kind(self.table, self.table.peeled(cur_ty)),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    }

    /// True iff `root` + `path` provably originates from an already-initialized container
    /// (`Static`, `Box::new`, `Const`, initialized `[T; N]`, `Vec::from_elem`/`from_array`, or a
    /// slice of a `packed_arr_vec_types` `Vec<T>` where `set_len`/`as_mut_ptr` are disqualified
    /// program-wide), so even mutable or address-tracked borrows of deeply-`Freeze`,
    /// `MaybeUninit`-free elements never encounter an `undefined` slot.
    fn is_initialized_container_slot_origin(&self, root: &Root, path: &[Proj]) -> bool {
        use mires_object::jir::semantic::{BinaryOp, CallSemantic, StandardOperation as SO};

        if self.path_crosses_union(root, path) {
            return false;
        }
        let mut cur_root = *root;
        let mut seen = BTreeSet::new();
        for _ in 0..16 {
            match cur_root {
                Root::Cell(_) => return false,
                Root::Value(v) => {
                    if !seen.insert(v) {
                        return false;
                    }
                    let Some(def) = self.def_of(v) else {
                        return false;
                    };
                    match &def.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        }
                        | OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: src,
                            ..
                        }
                        | OpKind::SliceView { ptr: src, .. }
                        | OpKind::Field { base: src, .. } => {
                            cur_root = Root::Value(*src);
                        }
                        OpKind::BorrowView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        } => {
                            if self.path_crosses_union(inner_root, inner_path) {
                                return false;
                            }
                            cur_root = *inner_root;
                        }
                        OpKind::Const(_) | OpKind::Repeat { .. } => {
                            return true;
                        }
                        OpKind::Aggregate { ty, fields, .. } => {
                            if matches!(
                                value::kind(self.table, self.table.peeled(*ty)),
                                Some(TypeKind::Array { .. })
                            ) {
                                return true;
                            }
                            let mut non_zst = fields.iter().copied().filter(|&f| {
                                self.func.ty(f).is_some_and(|t| !self.table.is_zst(t))
                            });
                            let Some(sole) = non_zst.next() else {
                                return false;
                            };
                            if non_zst.next().is_some() {
                                return false;
                            }
                            cur_root = Root::Value(sole);
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            args,
                            ..
                        } => match std_op {
                            SO::BoxNew
                            | SO::NativeVecFromElemZeroed
                            | SO::NativeVecFromArray
                            | SO::VecFromElem
                            | SO::VecFromBoxArray
                            | SO::SliceToVec => return true,
                            SO::NativeVecAsSlice
                            | SO::NativeVecAsMutSlice
                            | SO::VecAsSlice
                            | SO::VecAsMutSlice => {
                                let Some(&vec_arg) = args.first() else {
                                    return false;
                                };
                                let Some(arg_ty) = self.func.ty(vec_arg) else {
                                    return false;
                                };
                                let vec_ty =
                                    value::pointee_of(self.table, self.table.peeled(arg_ty))
                                        .unwrap_or(arg_ty);
                                return self.heap().is_packed_arr_vec(self.table, vec_ty);
                            }
                            _ => return false,
                        },
                        OpKind::NativeVec(nv) => match nv.action {
                            mires_jir_ssa::repr::NativeVecAction::FromElemZeroed { .. }
                            | mires_jir_ssa::repr::NativeVecAction::FromArray { .. }
                            | mires_jir_ssa::repr::NativeVecAction::FromElem { .. }
                            | mires_jir_ssa::repr::NativeVecAction::SliceToVec { .. } => {
                                return true;
                            }
                            mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. } => {
                                return nv.meta.storage.is_packed_array();
                            }
                            _ => return false,
                        },
                        OpKind::SoaVec(soa) => match soa.action {
                            mires_jir_ssa::repr::SoaVecAction::FromElemZeroed { .. }
                            | mires_jir_ssa::repr::SoaVecAction::FromArray { .. } => {
                                return true;
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                }
            }
        }
        false
    }

    /// Unwraps `__rt.unref(fat.$p)` (or `__rt.box(inner)`) directly to `fat.$p` for an immutable
    /// `BorrowView([Proj::Deref])` of a verified `dyn Trait -> *const T` downcast onto an unboxed,
    /// indirect, non-ZST, non-union concrete `T` (e.g. `Box<dyn Any>::downcast_ref::<Props>()`).
    ///
    /// Even when an unrelated function in the program triggers `has_int_to_ptr == true` (causing
    /// `ptr/cast/emit.rs` to fall back from `__rt.box(fat.$p)` to `__rt.unref(fat.$p)`), a locally
    /// proven safe `&dyn Trait` / `Box<dyn Trait>` / `Rc<dyn Trait>` source cannot be forged from
    /// an integer or raw allocation, and for indirect `T` `fat.$p` is always the bare JS object
    /// `T`. Fails closed on mutable borrows, boxed/tracked `T`, `raw_alloc_reachable`,
    /// `raw_byte_derefs`, `DynFromRaw` sources, or opaque raw `*const dyn` parameters when
    /// `has_int_to_ptr` is set.
    fn try_unwrap_immut_dyn_downcast_slot(
        &self,
        root: &Root,
        path: &[Proj],
        mutable: bool,
        place: &JsPlace,
        ty: TypeId,
        meta: &PlaceMeta,
    ) -> Option<Expr> {
        if mutable
            || !self.opts.is_optimized()
            || !matches!(meta, PlaceMeta::Plain)
            || path != [Proj::Deref]
            || self.heap().raw_alloc_reachable()
            || self.plans.byte_views.raw_byte_derefs()
        {
            return None;
        }
        let Root::Value(raw_ptr_v) = *root else {
            return None;
        };
        let JsPlace::Slot {
            pointer,
            access: SlotAccess::IndirectAggregate(_),
        } = place
        else {
            return None;
        };
        let table = self.table;
        if !table.is_indirect(ty)
            || table.is_zst(ty)
            || table.crosses_transparent_union(ty)
            || table.unsized_tail(ty).is_some()
            || self.heap().needs_box_tracking(table, ty)
            || self.heap().ty_needs_field_box_tracking(table, ty)
        {
            return None;
        }
        if !self.immut_dyn_downcast_from_safe_source(raw_ptr_v, ty) {
            return None;
        }
        let cleaned = super::super::ptr::unwrap_offset_cond(pointer.clone());
        if let Ok((prefix, inner)) = super::super::ptr::unwrap_rt_box(cleaned.clone()) {
            return Some(super::super::ptr::sequenced_vec(prefix, inner));
        }
        let (prefix, tail) = super::super::ptr::peel_seq(cleaned);
        if let Expr::Call(callee, mut args) = tail {
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                && super::super::ast_util::rt_shim_member(&callee) == Some(ShimHelper::Unref)
            {
                if let Some(arg) = args.pop().and_then(jsast::ArgOrElem::into_value) {
                    if matches!(&arg, Expr::Member(_, prop) if prop == ptr::PTR) {
                        return Some(super::super::ptr::sequenced_vec(prefix, arg));
                    }
                }
            }
        }
        None
    }

    fn immut_dyn_downcast_from_safe_source(
        &self,
        mut raw_ptr_v: ValueId,
        target_ty: TypeId,
    ) -> bool {
        let table = self.table;
        let target_peeled = table.peeled(target_ty);
        let mut dyn_src: Option<ValueId> = None;
        for _ in 0..8 {
            let Some(def) = self.def_of(raw_ptr_v) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(u)
                | OpKind::Move(u)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: u,
                    ..
                } => raw_ptr_v = *u,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v,
                    from,
                    to,
                } => {
                    let from_ok = matches!(
                        value::kind(table, table.peeled(*from)),
                        Some(TypeKind::RawPointer {
                            pointee,
                            mutable: false,
                        }) if matches!(
                            value::kind(table, table.peeled(*pointee)),
                            Some(TypeKind::Dynamic { .. })
                        )
                    );
                    let to_ok = matches!(
                        value::kind(table, table.peeled(*to)),
                        Some(TypeKind::RawPointer {
                            pointee,
                            mutable: false,
                        }) if table.peeled(*pointee) == target_peeled
                    );
                    if from_ok && to_ok {
                        dyn_src = Some(*v);
                    }
                    break;
                }
                _ => break,
            }
        }
        let Some(mut cur) = dyn_src else {
            return false;
        };
        let is_safe_managed_ty = |ty: TypeId| -> bool {
            let peeled = table.peeled(ty);
            if matches!(
                value::kind(table, peeled),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                return true;
            }
            table
                .get(ty)
                .or_else(|| table.get(peeled))
                .is_some_and(|d| {
                    matches!(
                        d.candidate(),
                        mires_object::jir::types::RepresentationCandidate::Box
                            | mires_object::jir::types::RepresentationCandidate::Rc
                            | mires_object::jir::types::RepresentationCandidate::Arc
                    ) && d.allocator() == mires_object::jir::types::AllocatorIdentity::Global
                })
        };
        let mut saw_safe_ref_or_box = self.func.ty(cur).is_some_and(is_safe_managed_ty);
        for _ in 0..10 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(u)
                | OpKind::Move(u)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: u,
                    ..
                } => {
                    cur = *u;
                    saw_safe_ref_or_box |= self.func.ty(cur).is_some_and(is_safe_managed_ty);
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr,
                    v: u,
                    from,
                    ..
                } => {
                    if value::is_mutable_ptr(table, *from) {
                        return false;
                    }
                    saw_safe_ref_or_box |= is_safe_managed_ty(*from);
                    cur = *u;
                }
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(u),
                    path,
                    mutable: false,
                } if path.iter().all(|p| {
                    matches!(p, Proj::Deref | Proj::Field { .. } | Proj::Downcast { .. })
                }) =>
                {
                    if self.func.ty(*u).is_some_and(is_safe_managed_ty) {
                        saw_safe_ref_or_box = true;
                    }
                    cur = *u;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    mutable: false,
                } if path.iter().all(|p| {
                    matches!(p, Proj::Deref | Proj::Field { .. } | Proj::Downcast { .. })
                }) =>
                {
                    if self
                        .func
                        .cells
                        .get(*c)
                        .is_some_and(|cell| is_safe_managed_ty(cell.ty))
                    {
                        saw_safe_ref_or_box = true;
                    }
                    break;
                }
                OpKind::Field { base, .. } => {
                    saw_safe_ref_or_box |= self.func.ty(*base).is_some_and(is_safe_managed_ty);
                    cur = *base;
                }
                OpKind::Deref(u) => {
                    if self.func.ty(*u).is_some_and(is_safe_managed_ty) {
                        saw_safe_ref_or_box = true;
                    }
                    cur = *u;
                }
                OpKind::Call { .. } => {
                    if def
                        .result
                        .and_then(|r| self.func.ty(r))
                        .is_some_and(is_safe_managed_ty)
                    {
                        saw_safe_ref_or_box = true;
                    }
                    break;
                }
                OpKind::SliceView { .. } | OpKind::Aggregate { .. } => return false,
                OpKind::Intrinsic { name, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("aggregate_raw_ptr" | "transmute" | "transmute_unchecked")
                    ) =>
                {
                    return false;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PointerWithExposedProvenance,
                    ..
                } => return false,
                _ => break,
            }
        }
        !self.has_int_to_ptr() || saw_safe_ref_or_box
    }

    fn read_indirect_borrow_place(
        &mut self,
        place: &JsPlace,
        ty: TypeId,
        elide_pod_init: bool,
    ) -> Expr {
        if !elide_pod_init
            && self
                .flat_fields_plan()
                .is_none_or(|p| p.get(self.table, ty).is_none())
        {
            if let JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate(_),
            } = place
            {
                if let Some(dag) = self.pod_init_dag(ty) {
                    return match super::super::ptr::unwrap_rt_box(
                        super::super::ptr::unwrap_offset_cond(pointer.clone()),
                    ) {
                        Ok((prefix, inner)) => super::super::ptr::sequenced_vec(prefix, inner),
                        Err(raw) => self.emit_pod_init_ref_guarded(raw, dag),
                    };
                }
            }
        }
        self.read_place(place)
    }

    fn track_indirect_addr_place(
        &mut self,
        place: JsPlace,
        ty: TypeId,
        meta: PlaceMeta,
        elide_pod_init: bool,
    ) -> Expr {
        if self.flat_i64_array_info(ty).is_some() {
            return self.read_place(&place);
        }
        match meta {
            PlaceMeta::Field(f) => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                let (base, key) = match place {
                    JsPlace::Field { base, name } => (base, jsast::string(name)),
                    JsPlace::Elem { base, index } => (base, index),
                    other => return self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                };
                let mut args = vec![
                    base,
                    key,
                    jsast::num(f.field_offset as f64),
                    jsast::num(f.parent_size as f64),
                ];
                if let Some(ps) = f.track_parent_slot.filter(|e| matches!(e, Expr::Ident(_))) {
                    args.push(ps);
                }
                shim_call(ShimHelper::TrackField, args)
            }
            PlaceMeta::Plain => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                match place {
                    JsPlace::Elem { base, index } => {
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        shim_call(
                            ShimHelper::TrackElem,
                            vec![base, index, jsast::num(elem_size as f64)],
                        )
                    }
                    JsPlace::Slot {
                        pointer,
                        access: SlotAccess::IndirectAggregate(_),
                    } => {
                        if let Ok((prefix, inner)) = super::super::ptr::unwrap_rt_box(
                            super::super::ptr::unwrap_offset_cond(pointer.clone()),
                        ) {
                            return super::super::ptr::sequenced_vec(prefix, inner);
                        }
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        let (setup, slot) = self.reread(pointer, &[BUF, OFF]);
                        let mut seq = Vec::new();
                        if let Some(s) = setup {
                            seq.push(s);
                        }
                        if !elide_pod_init
                            && self
                                .flat_fields_plan()
                                .is_none_or(|p| p.get(self.table, ty).is_none())
                        {
                            if let Some(dag) = self.pod_init_dag(ty) {
                                let init_call =
                                    shim_call(ShimHelper::PodInitSlot, vec![slot.clone(), dag]);
                                if self.opts.is_optimized()
                                    && self.opts.profile()
                                        != Some(mires_object::opts::Profile::ReleaseSize)
                                {
                                    let needs_init = jsast::binary(
                                        BinOp::Or,
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::unary(
                                                jsast::UnOp::TypeOf,
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::string("string"),
                                        ),
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::index(
                                                ptr::slot_buf(slot.clone()),
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::undefined(),
                                        ),
                                    );
                                    seq.push(jsast::binary(BinOp::And, needs_init, init_call));
                                } else {
                                    seq.push(init_call);
                                }
                            }
                        }
                        super::super::ptr::sequenced_vec(
                            seq,
                            shim_call(
                                ShimHelper::TrackElem,
                                vec![
                                    ptr::slot_buf(slot.clone()),
                                    ptr::slot_off(slot),
                                    jsast::num(elem_size as f64),
                                ],
                            ),
                        )
                    }
                    other => self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                }
            }
            _ => self.read_indirect_borrow_place(&place, ty, elide_pod_init),
        }
    }

    /// Detects `&raw const agg.field` / `&agg.field as *const Leaf` where `agg` is a zero-padding
    /// homogeneous POD aggregate over `Leaf` (`count >= 2`, e.g. `&points[idx].x as *const f32` in
    /// `lyon_path::interpolated_attributes`) and lowers it to `__rt.pod_elem_view(agg_slot, count,
    /// dag[, elem_off])` so downstream `slice::from_raw_parts` and pointer arithmetic can walk across
    /// sibling fields and adjacent elements in the enclosing buffer.
    fn try_pod_elem_field_raw_view(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
    ) -> Res<Option<Expr>> {
        // Unfold single-use inlined `BorrowView`/`RawView` chains (e.g. `RawView([Deref])` over
        // `BorrowView([Deref, Index(idx), Field(0)])`), bounded to 8 hops.
        let mut cur_root = *root;
        let mut cur_path: Vec<Proj> = path.to_vec();
        for _ in 0..8 {
            if let (Root::Value(v), Some(Proj::Deref)) = (cur_root, cur_path.first()) {
                if self.is_inline(v) {
                    if let Some(Op {
                        kind:
                            OpKind::BorrowView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            }
                            | OpKind::RawView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            },
                        ..
                    }) = self.def_of(v)
                    {
                        cur_root = *inner_root;
                        let mut combined = inner_path.clone();
                        combined.extend_from_slice(&cur_path[1..]);
                        cur_path = combined;
                        continue;
                    }
                }
            }
            break;
        }
        if cur_path.is_empty() {
            return Ok(None);
        }
        // Bail before emitting any AST if the place lands inside an SoA container.
        if let Root::Value(v) = cur_root {
            if self.state.has_soa_elem_or_sub(v) || self.is_inline_soa_view(v) {
                return Ok(None);
            }
        }
        // Symbolically walk types along `cur_path` to find the trailing pure-`Proj::Field` suffix.
        let Some(mut ty) = self.func.root_ty(cur_root) else {
            return Ok(None);
        };
        // `step_tys[i]` is the type *before* applying `cur_path[i]`; `step_tys[len]` is the leaf type.
        let mut step_tys: Vec<TypeId> = Vec::with_capacity(cur_path.len() + 1);
        let mut field_offsets: Vec<Option<u64>> = Vec::with_capacity(cur_path.len());
        let mut variant: Option<u32> = None;
        for proj in &cur_path {
            step_tys.push(ty);
            match proj {
                Proj::Downcast { variant: v } => {
                    variant = Some(*v);
                    field_offsets.push(None);
                }
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, ty) else {
                        return Ok(None);
                    };
                    if self.soa_layout(pt).is_some() {
                        return Ok(None);
                    }
                    ty = pt;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let peeled = self.table.peeled(ty);
                    let elem = match self.table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            *element
                        }
                        _ => return Ok(None),
                    };
                    if self.soa_layout(elem).is_some() {
                        return Ok(None);
                    }
                    ty = elem;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Subslice { .. } => {
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if variant.is_some() {
                        field_offsets.push(None);
                    } else {
                        let off = self
                            .table
                            .field(ty, None, FieldIdx(*field))
                            .map(|d| d.offset);
                        field_offsets.push(off);
                    }
                    if self.soa_layout(*field_ty).is_some() {
                        return Ok(None);
                    }
                    ty = *field_ty;
                    variant = None;
                }
            }
        }
        let leaf_ty = ty;
        if self.table.is_zst(leaf_ty) || !is_slot_pointee(self.table, leaf_ty) {
            return Ok(None);
        }
        let Some(elem_size) = value::size_of(self.table, leaf_ty).filter(|&s| s > 0) else {
            return Ok(None);
        };
        // Find the start of the contiguous trailing pure-`Proj::Field` suffix.
        let mut suffix_start = cur_path.len();
        while suffix_start > 0
            && matches!(cur_path[suffix_start - 1], Proj::Field { .. })
            && field_offsets[suffix_start - 1].is_some()
        {
            suffix_start -= 1;
        }
        if suffix_start == cur_path.len() {
            return Ok(None);
        }
        // Choose the outermost boundary `k` in `suffix_start..cur_path.len()` whose aggregate type
        // is a zero-padding homogeneous POD aggregate of `>= 2` elements of `leaf_ty`.
        let mut matched: Option<(usize, TypeId, u64, Expr, u64)> = None;
        for k in suffix_start..cur_path.len() {
            let agg_ty = step_tys[k];
            if !self.table.is_indirect(agg_ty)
                || self.soa_layout(agg_ty).is_some()
                || self.pod_flat_layout(agg_ty).is_some()
                || self.byte_layout_union_size(agg_ty).is_some()
                || self
                    .flat_fields_plan()
                    .is_some_and(|p| p.get(self.table, agg_ty).is_some())
            {
                continue;
            }
            let suffix_byte_offset: u64 = field_offsets[k..].iter().flatten().sum();
            if !suffix_byte_offset.is_multiple_of(elem_size) {
                continue;
            }
            // Preserve `field_ptr` (`Arc::as_ptr` / `Rc::as_ptr` / `container_of`) when projecting
            // a non-zero-offset field out of a `Slot` pointer deref (e.g. `ArcInner<usize>::data`).
            if suffix_byte_offset > 0
                && k > 0
                && matches!(cur_path[k - 1], Proj::Deref)
                && value::is_slot(self.table, step_tys[k - 1])
            {
                continue;
            }
            if let Some((count, dag)) = self.classify_pod_elem_dag(agg_ty, leaf_ty, true) {
                if count >= 2 {
                    matched = Some((k, agg_ty, count, dag, suffix_byte_offset / elem_size));
                    break;
                }
            }
        }
        let Some((k, agg_ty, count, dag, elem_off)) = matched else {
            return Ok(None);
        };
        if self.opts.is_optimized()
            && result.is_some_and(|r| {
                matches!(
                    self.field_raw_view_mode(r),
                    FieldRawViewMode::SingleElementOnly { .. }
                )
            })
        {
            return Ok(None);
        }
        let track_addr = result.is_some_and(|r| {
            self.view_may_observe_addr(&[r]) && !self.local_view_addr_free_refined(r)
        });
        let walk_prefix = self.walk_place_with(&cur_root, &cur_path[..k], track_addr)?;
        if matches!(
            walk_prefix.place,
            JsPlace::SoaElem { .. }
                | JsPlace::SoaBool { .. }
                | JsPlace::Unit(_)
                | JsPlace::ByteAt { .. }
                | JsPlace::FlatSub { .. }
                | JsPlace::ByteLayoutSub { .. }
                | JsPlace::ByteLayoutSlot { .. }
                | JsPlace::FlatFieldsSub { .. }
                | JsPlace::FlatArrayDynElem { .. }
                | JsPlace::TaggedIntPayload(_)
        ) {
            return Ok(None);
        }
        let parent_slot = match walk_prefix.meta {
            PlaceMeta::FatIdentity(identity)
            | PlaceMeta::Str(
                StrPlace::Thin { identity }
                | StrPlace::Fat {
                    identity: Some(identity),
                    ..
                },
            ) => self.ref_to_raw(agg_ty, identity),
            PlaceMeta::ObjectValue => {
                let obj = self.read_place(&walk_prefix.place);
                self.ref_to_raw(agg_ty, obj)
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(agg_ty) => {
                let slot = match walk_prefix.place {
                    JsPlace::Field { base, name } => {
                        ptr::owned_field_slot(base, jsast::string(name))
                    }
                    JsPlace::Elem { base, index } => ptr::owned_field_slot(base, index),
                    place => self.slot_of(place, agg_ty)?,
                };
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            PlaceMeta::Field(f) => {
                let slot = self.slot_of(walk_prefix.place, agg_ty)?;
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            _ => self.slot_of(walk_prefix.place, agg_ty)?,
        };
        let mut args = vec![parent_slot, jsast::num(count as f64), dag];
        if elem_off > 0 {
            args.push(jsast::num(elem_off as f64));
        }
        Ok(Some(shim_call(ShimHelper::PodElemView, args)))
    }

    /// `&raw const place` / `&raw mut place` (`place.rs::codegen_raw_ptr`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "conservative raw_view entrypoint preserved for unit tests and direct callers"
        )
    )]
    pub fn raw_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.raw_view_for(None, root, path, mutable)
    }

    /// Like [`Self::raw_view`], carrying the defining SSA [`ValueId`] when available so local
    /// single-element use analysis can skip `pod_elem_view` and safe same-block `field_ptr` calls.
    #[expect(
        clippy::too_many_lines,
        reason = "handles raw-pointer views across POD, SoA, flat-fields, enum reprs, and general projections"
    )]
    pub(in crate::lower::js) fn raw_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if let Some(view) = self.try_pod_elem_field_raw_view(result, root, path)? {
            return Ok(view);
        }
        let track_addr = result.is_some_and(|r| {
            self.view_may_observe_addr(&[r]) && !self.local_view_addr_free_refined(r)
        });
        // When the raw pointer's address/provenance is not observed, unfold single-use inlined
        // `BorrowView`/`RawView` chains (`&raw mut *(&mut slice[i])`, `&raw const *(&s.f)`)
        // targeting sized thin pointees so `raw_view_for` yields the backing `{ $b, $o }` slot
        // instead of eagerly reading an uninitialized indirect element into `__rt.box(arr[i])`
        // (e.g. `ptr::write(&mut maybe_uninit_slice[idx], val)`).
        let mut eff_root = *root;
        let mut eff_path_owned: Option<Vec<Proj>> = None;
        if !track_addr {
            for _ in 0..8 {
                let cur_path = eff_path_owned.as_deref().unwrap_or(path);
                let (Root::Value(v), Some(Proj::Deref)) = (eff_root, cur_path.first()) else {
                    break;
                };
                if !self.is_inline(v)
                    || self.state.has_soa_elem_or_sub(v)
                    || self.is_inline_soa_view(v)
                {
                    break;
                }
                let Ok(v_ty) = self.ty_of(v) else {
                    break;
                };
                let Some(pt) = value::pointee_of(self.table, v_ty) else {
                    break;
                };
                let pt_peeled = self.table.peeled(pt);
                let can_unfold = self.table.get(pt_peeled).is_some_and(|d| {
                    d.layout.is_sized()
                        && !matches!(
                            d.kind,
                            TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str
                        )
                }) && self.table.unsized_tail(pt_peeled).is_none()
                    && self.soa_layout(pt).is_none();
                if !can_unfold {
                    break;
                }
                let Some(Op {
                    kind:
                        OpKind::BorrowView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        }
                        | OpKind::RawView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        },
                    ..
                }) = self.def_of(v)
                else {
                    break;
                };
                let mut combined = inner_path.clone();
                combined.extend_from_slice(&cur_path[1..]);
                eff_root = *inner_root;
                eff_path_owned = Some(combined);
            }
        }
        let eff_path = eff_path_owned.as_deref().unwrap_or(path);
        let walk = self.walk_place_with(&eff_root, eff_path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    shim_call(ShimHelper::DetachStrMemo, vec![value])
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), _) => {
                    identity.unwrap_or_else(|| self.read_place(&walk.place))
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => self.str_to_bytes(identity),
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (PlaceMeta::FatIdentity(identity), false) => self.str_to_bytes(identity),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
                (_, false) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            return Ok(self.ref_to_raw(walk.ty, identity));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA bool field",
            ));
        }
        if matches!(walk.place, JsPlace::FlatFieldsSub { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to FlatFields flattened sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::FlatArrayDynElem { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to dynamically indexed FlatFields array element",
            ));
        }
        if matches!(walk.place, JsPlace::TaggedIntPayload(_)) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to packed TaggedInt enum payload",
            ));
        }
        if let JsPlace::ByteLayoutSub { buf, off, ty } = walk.place {
            return self.borrow_byte_layout_sub(buf, off, ty, true);
        }
        if let JsPlace::ByteLayoutSlot { pointer, .. } = walk.place {
            return Ok(pointer);
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
            return Ok(super::super::ptr::sequenced_vec(
                pre,
                ptr::window_slot(buf_tail, off, width),
            ));
        }
        if let JsPlace::Array {
            pointer, length: 0, ..
        } = walk.place
        {
            let mut args = vec![pointer, jsast::num(0)];
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                if let Some(elem_size) = self
                    .table
                    .get(element)
                    .and_then(|d| d.layout.size())
                    .filter(|&s| s > 0)
                {
                    args.push(jsast::num(elem_size as f64));
                }
            }
            return Ok(shim_call(ShimHelper::ArrayRef, args));
        }
        if let Some(uf) = walk.meta.union_field() {
            if self.byte_layout_union_size(uf.union_ty).is_none()
                && matches!(walk.place, JsPlace::Field { .. } | JsPlace::Elem { .. })
            {
                let kind = if mutable {
                    Tier2UnionBorrowKind::MutRaw
                } else {
                    Tier2UnionBorrowKind::ConstRaw
                };
                return self.borrow_tier2_union_field(
                    uf, walk.place, walk.ty, walk.meta, kind, track_addr,
                );
            }
        }
        if !is_slot_pointee(self.table, walk.ty) {
            return Ok(self.read_place(&walk.place));
        }
        match walk.meta {
            // An aggregate held as a value: its box, whatever expression the value was read with.
            PlaceMeta::ObjectValue => {
                return Ok(shim_call(
                    ShimHelper::Box,
                    vec![self.read_place(&walk.place)],
                ));
            }
            PlaceMeta::Field(FieldPlaceMeta {
                parent_slot: Some((parent_slot, key, offset)),
                ..
            }) => {
                let elide_field_ptr = self.opts.is_optimized()
                    && !self.table.is_indirect(walk.ty)
                    && (value::size_of(self.table, walk.ty) != Some(1)
                        || !self.plans.byte_views.raw_byte_derefs()
                        || result.is_some_and(|r| self.raw_view_only_atomic_uses(r)))
                    && result.is_some_and(|r| {
                        self.field_raw_view_mode(r)
                            == FieldRawViewMode::SingleElementOnly {
                                elide_field_ptr: true,
                            }
                    });
                if !elide_field_ptr {
                    let key_expr = match self.field_key(key, OpClass::Place)? {
                        super::super::ResolvedFieldKey::Name(name) => jsast::string(name),
                        super::super::ResolvedFieldKey::Index(index) => {
                            jsast::num(f64::from(index))
                        }
                        super::super::ResolvedFieldKey::Transparent => jsast::undefined(),
                    };
                    let indirect = self.table.is_indirect(walk.ty);
                    let mode = if indirect {
                        1.0
                    } else if value::size_of(self.table, walk.ty) == Some(1) {
                        2.0
                    } else {
                        0.0
                    };
                    return Ok(shim_call(
                        ShimHelper::FieldPtr,
                        vec![
                            parent_slot,
                            key_expr,
                            jsast::num(mode),
                            jsast::num(offset as f64),
                        ],
                    ));
                }
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(walk.ty) => {
                if !track_addr
                    && result.is_some_and(|r| {
                        self.raw_view_is_proven_init_offset0_cast(r, root, path, walk.ty)
                    })
                {
                    return Ok(shim_call(
                        ShimHelper::Box,
                        vec![self.read_place(&walk.place)],
                    ));
                }
                let slot = match walk.place {
                    JsPlace::Field { base, name } => {
                        ptr::owned_field_slot(base, jsast::string(name))
                    }
                    JsPlace::Elem { base, index } => ptr::owned_field_slot(base, index),
                    place => self.slot_of(place, walk.ty)?,
                };
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            PlaceMeta::Field(f) => {
                let slot =
                    self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            _ => {}
        }
        self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)
    }

    /// Like [`Self::slot_of`], additionally boxing a direct SSA `Root::Value` (e.g. a 1-field
    /// transparent closure or struct rebuilt by `abi_flat` after `box_cells`) into a 1-element
    /// slot `{ $b: [value], $o: 0 }` when aliasing/writeback/address soundness is proven.
    /// `Root::Cell` always fails closed via [`Self::slot_of`].
    fn slot_of_view(
        &self,
        place: JsPlace,
        ty: TypeId,
        result: Option<ValueId>,
        root: &Root,
        mutable: bool,
        track_addr: bool,
    ) -> Res<Expr> {
        match place {
            JsPlace::Local(name) if !self.table.is_indirect(ty) => {
                if let Root::Value(root_v) = *root {
                    if self.can_box_direct_value_view(root_v, result, ty, mutable, track_addr) {
                        return Ok(ptr::slot(
                            jsast::array(vec![jsast::id(name)]),
                            jsast::num(0),
                        ));
                    }
                }
                self.slot_of(JsPlace::Local(name), ty)
            }
            JsPlace::Value(value) if !self.table.is_indirect(ty) => {
                if let Root::Value(root_v) = *root {
                    if self.can_box_direct_value_view(root_v, result, ty, mutable, track_addr) {
                        return Ok(ptr::slot(jsast::array(vec![value]), jsast::num(0)));
                    }
                }
                self.slot_of(JsPlace::Value(value), ty)
            }
            other => self.slot_of(other, ty),
        }
    }

    fn can_box_direct_value_view(
        &self,
        root_v: ValueId,
        result: Option<ValueId>,
        walk_ty: TypeId,
        mutable: bool,
        track_addr: bool,
    ) -> bool {
        // Rule 1: `root_v` is defined in the same block as `res` and has no other uses anywhere
        // (aside from no-op drops), so no alias can observe writes, identity, or interior mutability.
        if let Some(res) = result {
            let root_block = value_def_block(self.func, self.def_loc(root_v), root_v);
            let res_block = self.def_loc(res).map(|(b, _)| RBlockId(b));
            if root_block.is_some()
                && root_block == res_block
                && value_sole_view_use(self.func, root_v, res)
            {
                return true;
            }
        }
        if mutable || track_addr {
            return false;
        }
        // Rule 2: shared, address-unobserved borrow of a provably-`Freeze` direct value.
        if self
            .func
            .ty(root_v)
            .is_some_and(|rt| ty_is_provably_freeze(self.table, rt))
            && ty_is_provably_freeze(self.table, walk_ty)
        {
            return true;
        }
        // Rule 3: shared, address-unobserved view whose transitive uses are strictly local reads.
        result.is_some_and(|res| self.view_uses_are_local_readonly(res))
    }

    fn view_uses_are_local_readonly(&self, res: ValueId) -> bool {
        let mut queue = vec![res];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &self.func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {}
                        OpKind::Field { base, .. } | OpKind::Discriminant(base) if *base == cur => {
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == cur
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == cur && path.is_empty() => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// True iff every transitive leaf use of `result` in the current function is an `atomic_*`
    /// intrinsic on the pointed-to scalar (so a 1-byte `AtomicU8`/`AtomicI8` field slot
    /// `{ $b: obj, $o: "field" }` works directly via `read_byte`/`write_byte` without `_field_view`).
    fn raw_view_only_atomic_uses(&self, result: ValueId) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(res_ty) = func.ty(result) else {
            return false;
        };
        let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(res_ty)) else {
            return false;
        };
        if table.crosses_transparent_union(seed_pt_raw) {
            return false;
        }
        let seed_pt = table.peeled(seed_pt_raw);
        let mut queue = vec![result];
        let mut seen = BTreeSet::new();
        let mut saw_atomic = false;

        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            let peeled_to = table.peeled(*to);
                            if !matches!(
                                value::kind(table, peeled_to),
                                Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                            ) {
                                return false;
                            }
                            let Some(to_pt) = value::pointee_of(table, peeled_to) else {
                                return false;
                            };
                            if table.crosses_transparent_union(to_pt)
                                || table.peeled(to_pt) != seed_pt
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            ty,
                            variant: 0,
                            active_field: None,
                            fields,
                        } if matches!(
                            table.get(*ty).map(|d| &d.kind),
                            Some(
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                        ) && fields
                            .iter()
                            .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
                            .count()
                            == 1 =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                                queue.push(r);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::RawView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(mut cur_ty) = func
                                .ty(cur)
                                .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                            else {
                                return false;
                            };
                            for step in &path[1..] {
                                let Proj::Field { field, ty } = *step else {
                                    return false;
                                };
                                let Some(desc) = table.field(cur_ty, None, FieldIdx(field)) else {
                                    return false;
                                };
                                if !matches!(desc.key, FieldKey::Transparent) {
                                    return false;
                                }
                                cur_ty = ty;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur)
                                && !args[1..].contains(&cur)
                                && self
                                    .interns
                                    .str(*name)
                                    .is_some_and(|n| n.starts_with("atomic_")) =>
                        {
                            saw_atomic = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    }
                }
            }
        }
        saw_atomic
    }

    /// The slot naming a place: the place walk, run backwards (`place.rs::slot_of`).
    pub(super) fn slot_of(&self, place: JsPlace, ty: TypeId) -> Res<Expr> {
        match place {
            JsPlace::Elem { base, index } if reborrowed(&base, &index).is_some() => {
                Ok(reborrowed(&base, &index)
                    .cloned()
                    .unwrap_or_else(jsast::undefined))
            }
            JsPlace::Elem { base, index } => Ok(ptr::slot(base, index)),
            JsPlace::Field { base, name } => Ok(ptr::slot(base, jsast::string(name))),
            JsPlace::Slot { pointer, .. }
            | JsPlace::Array { pointer, .. }
            | JsPlace::ByteLayoutSlot { pointer, .. } => Ok(pointer),
            JsPlace::ByteLayoutSub { .. } => Err(decline(
                OpClass::Place,
                "ByteLayoutSub reached slot_of directly",
            )),
            JsPlace::FlatSub {
                buf, off, width, ..
            } => {
                let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
                Ok(super::super::ptr::sequenced_vec(
                    pre,
                    ptr::window_slot(buf_tail, off, width),
                ))
            }
            JsPlace::ByteAt { buf, off, .. } => Ok(ptr::slot(buf, off)),
            JsPlace::SoaElem {
                buf, off, sub_path, ..
            } => {
                if sub_path.is_empty() {
                    Ok(ptr::slot(buf, off))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "escaping slot pointer to SoA nested sub-aggregate",
                    ))
                }
            }
            JsPlace::SoaBool { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to SoA bool field",
            )),
            JsPlace::FlatI64Elem { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to FlatI64Array element",
            )),
            JsPlace::SplitI64Field { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to split i64 struct field",
            )),
            JsPlace::FlatFieldsSub { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to FlatFields flattened sub-aggregate",
            )),
            JsPlace::FlatArrayDynElem { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to dynamically indexed FlatFields array element",
            )),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => Ok(ptr::slot(str_expr, idx_expr)),
            JsPlace::TaggedIntPayload(_) => Err(decline(
                OpClass::Place,
                "escaping slot pointer to packed TaggedInt enum payload",
            )),
            // No storage, so no slot either: the pointer is the address the run shares.
            JsPlace::Unit(address) => Ok(address),
            JsPlace::Deref(value) if self.table.is_zst(ty) => Ok(value),
            JsPlace::Local(name) => {
                if self.table.is_indirect(ty) {
                    Ok(self.ref_to_raw(ty, jsast::id(name)))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "the address of a direct value that is not in a cell (the place has no container to be the buf of)",
                    ))
                }
            }
            JsPlace::Deref(value) | JsPlace::Value(value) => {
                if self.table.is_indirect(ty) {
                    Ok(self.ref_to_raw(ty, value))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "the address of a direct value that is not in a cell (the place has no container to be the buf of)",
                    ))
                }
            }
        }
    }

    pub fn ptr_metadata(&self, pointer_ty: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, pointer_ty) else {
            return Err(decline(OpClass::Rvalue, "PtrMetadata of a non-pointer"));
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Slice(_)) => {
                if self.is_utf16_str_slice_ty(pointee) {
                    Ok(jsast::member(value, "length"))
                } else {
                    Ok(self.slice_len(value))
                }
            }
            Some(TypeKind::Dynamic { .. }) => Ok(jsast::member(value, META)),
            Some(TypeKind::Str) => Ok(if self.is_fat_str_ptr(pointer_ty) {
                self.slice_len(value)
            } else {
                self.str_len(value)
            }),
            _ if table.get(pointee).is_some_and(|d| d.layout.is_sized()) => Ok(jsast::undefined()),
            _ if table.unsized_tail(pointee).is_some() => Ok(jsast::member(value, META)),
            _ => Err(decline(
                OpClass::Rvalue,
                "PtrMetadata of a pointee whose metadata has no JavaScript form",
            )),
        }
    }
}

fn term_uses_value_outside_invoke(term: &RTerm, cur: ValueId) -> bool {
    match term {
        RTerm::Goto(t) => t.args.contains(&cur),
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            *scrut == cur
                || default.args.contains(&cur)
                || cases.iter().any(|c| c.target.args.contains(&cur))
        }
        RTerm::Return(v) | RTerm::Throw(v) => *v == Some(cur),
        RTerm::Invoke { normal, unwind, .. } => {
            normal.args.contains(&cur) || unwind.args.contains(&cur)
        }
        RTerm::Unreachable => false,
    }
}

fn value_def_block(func: &Func, def_loc: Option<(u32, u32)>, v: ValueId) -> Option<RBlockId> {
    if let Some((b, _)) = def_loc {
        return Some(RBlockId(b));
    }
    func.blocks
        .iter_enumerated()
        .find(|(_, block)| block.params.contains(&v))
        .map(|(bi, _)| bi)
}

fn value_sole_view_use(func: &Func, root_v: ValueId, view_res: ValueId) -> bool {
    let mut view_uses = 0usize;
    for block in &func.blocks {
        let mut used_in_term = false;
        block.term.for_each_use(|u| {
            if u == root_v {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
        for op in block.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|u| {
                if u == root_v {
                    used = true;
                }
            });
            if !used {
                continue;
            }
            if op.result == Some(view_res) {
                let is_direct_view = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        *r == root_v
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == root_v))
                    }
                    _ => false,
                };
                if !is_direct_view {
                    return false;
                }
                view_uses += 1;
            } else if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == root_v && path.is_empty()
            ) {
                continue;
            } else {
                return false;
            }
        }
    }
    view_uses == 1
}

impl LocalAddrFreeOracle for JsCx<'_> {
    fn pre_abi_arg_index(&self, item: ItemId, arg_idx: usize) -> Option<usize> {
        JsCx::pre_abi_arg_index(self, item, arg_idx)
    }

    fn lookup_direct(&self, item: ItemId, link_name: StrId, slot_idx: usize) -> StdOpArgAddrMode {
        self.lookup_addr_free_direct(item, link_name, slot_idx)
    }

    fn lookup_name(&self, name: &str, slot_idx: usize) -> StdOpArgAddrMode {
        self.lookup_addr_free_name(name, slot_idx)
    }

    fn lookup_unsize(
        &self,
        concrete: TypeId,
        peeled: TypeId,
        principal: DefinitionId,
        is_deep: bool,
    ) -> bool {
        self.env
            .heap()
            .lookup_unsize(concrete, peeled, principal, is_deep)
    }

    fn is_committed_fmt_kernel_arg_call(&self, op: &Op, cur: ValueId) -> bool {
        JsCx::is_committed_fmt_kernel_arg_call(self, op, cur)
    }

    fn lookup_box_borrow_closure(&self, closure_ty: TypeId) -> StdOpArgAddrMode {
        let peeled = self.table.peeled(closure_ty);
        let Some(desc) = self.table.get(peeled) else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        if desc.layout.needs_drop() {
            return StdOpArgAddrMode::MayObserveOrEscape;
        }
        let TypeKind::Closure { def, .. } = &desc.kind else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        let item = ItemId {
            definition: *def,
            instantiation: peeled.0,
        };
        let Some(entry) = self.plans.items.get(&item) else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        let (Some(_params), Some(&env_arg_ty)) = (entry.params, entry.arguments.first()) else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        let Some(pre_idx) = self.pre_abi_arg_index(item, 0) else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        let slot_idx = if is_ref_or_raw_ptr(self.table, env_arg_ty) {
            if pre_idx != 0 {
                return StdOpArgAddrMode::MayObserveOrEscape;
            }
            DEEP_PARAM0_SLOT
        } else if pre_idx < DEEP_PARAM0_SLOT {
            pre_idx
        } else {
            return StdOpArgAddrMode::MayObserveOrEscape;
        };
        self.lookup_addr_free_name(&entry.name, slot_idx)
    }
}

fn ty_is_provably_freeze(table: &TypeTable, ty: TypeId) -> bool {
    let mut stack = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if table.is_freeze(cur) {
            continue;
        }
        match value::kind(table, cur) {
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. },
            ) => {}
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
            Some(TypeKind::Array { element, .. }) => stack.push(*element),
            Some(TypeKind::Closure { upvars, .. }) => stack.extend(upvars.iter().copied()),
            Some(TypeKind::Pattern(base)) => stack.push(*base),
            _ => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        BlockTarget, Func, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
    };
    use mires_jsast::jsast;
    use mires_object::ident::JsName;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId,
        TypeKind,
    };
    use mires_object::object::ItemKind;

    use crate::analysis::heap::addr_free::AddrFreeRefParams;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::js::JsCx;
    use crate::lower::{lower_func_final_verified, FinalPhase, LowerInput, WholeProgramPlans};
    use crate::plan::flat_fields::FlatFieldsPlan;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node-executed test covering materialized shared FlatFieldsSub borrows, StandaloneArray Point::nth, and Float64Array.of write unpacking"
    )]
    fn materialized_shared_flat_fields_sub_borrow_and_standalone_array_nth_execute_in_node() {
        let mut interns = Interns::new();
        let f64_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let arr2_ty = TypeId(4);
        let aabb_ty = TypeId(5);
        let bbox_ty = TypeId(6);
        let item_ty = TypeId(7);
        let ref_arr2 = TypeId(8);
        let ref_aabb = TypeId(9);
        let ref_bbox = TypeId(10);
        let ref_item = TypeId(11);
        let ref_f64 = TypeId(12);
        let mut_item = TypeId(13);
        let mut_bbox = TypeId(14);
        let unit_ty = TypeId(15);

        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_min_x = interns.intern_str("min_x");
        let s_min_y = interns.intern_str("min_y");
        let s_id = interns.intern_str("id");
        let s_aabb = interns.intern_str("AABB");
        let s_bbox_name = interns.intern_str("BBox");
        let s_item = interns.intern_str("Item");
        let s_intersects = interns.intern_str("bbox_intersects");
        let s_nth = interns.intern_str("point_nth");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            width: IntWidth::W32,
            signed: false,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_lower),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_upper),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: bbox_ty,
            name: Some(s_bbox_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_bbox_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_min_x),
                            ty: f64_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_min_y),
                            ty: f64_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(bbox_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_bbox),
                            ty: bbox_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: u32_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(item_ty)
            },
        });
        for (rid, pt, mutable, form) in [
            (ref_arr2, arr2_ty, false, PointerForm::Thin),
            (ref_aabb, aabb_ty, false, PointerForm::Thin),
            (ref_bbox, bbox_ty, false, PointerForm::Thin),
            (ref_item, item_ty, false, PointerForm::Thin),
            (ref_f64, f64_ty, false, PointerForm::Slot),
            (mut_item, item_ty, true, PointerForm::Thin),
            (mut_bbox, bbox_ty, true, PointerForm::Thin),
        ] {
            let mut rjs = JsFacts::plain(rid);
            rjs.shape = JsShape::Pointer(form);
            interns.types.insert(TypeDescriptor {
                id: rid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: rjs,
            });
        }

        // 1. `bbox_intersects(a: &BBox, b: &BBox) -> bool`
        let intersects_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let intersects_sig = Signature {
            arguments: vec![ref_bbox, ref_bbox],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut bi = FuncBuilder::new(intersects_id, intersects_sig.clone());
        let p_a = bi.param(ref_bbox, OriginId(0));
        let p_b = bi.param(ref_bbox, OriginId(0));
        let ra_x = bi.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_a),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let ax = bi.op(FuncBuilder::ENTRY, OpKind::Deref(ra_x), f64_ty, OriginId(0));
        let rb_x = bi.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_b),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let bx = bi.op(FuncBuilder::ENTRY, OpKind::Deref(rb_x), f64_ty, OriginId(0));
        let cmp = bi.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Le,
                l: ax,
                r: bx,
                ty: f64_ty,
            },
            bool_ty,
            OriginId(0),
        );
        bi.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
        let fn_intersects = bi.finish();

        // 2. `point_nth(p: &[f64; 2], axis: u32) -> f64` (`p[axis]`)
        let nth_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            instantiation: 0,
        };
        let nth_sig = Signature {
            arguments: vec![ref_arr2, u32_ty],
            result: f64_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut bn = FuncBuilder::new(nth_id, nth_sig.clone());
        let p_arr = bn.param(ref_arr2, OriginId(0));
        let p_idx = bn.param(u32_ty, OriginId(0));
        let r_el = bn.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_arr),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let el = bn.op(FuncBuilder::ENTRY, OpKind::Deref(r_el), f64_ty, OriginId(0));
        bn.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(el)));
        let fn_nth = bn.finish();

        // 3. `eval_all(flag: bool, item: &Item, other: &BBox, aabb: &AABB, axis: u32) -> f64`:
        //    - Goto join block taking either `&item.bbox` (materialized snapshot) or `other`
        //    - Non-inlined `bbox_intersects(&item.bbox, other)`
        //    - Non-inlined `point_nth(&aabb.lower, axis)`
        let eval_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 12,
            },
            instantiation: 0,
        };
        let eval_sig = Signature {
            arguments: vec![bool_ty, ref_item, ref_bbox, ref_aabb, u32_ty],
            result: f64_ty,
            abi: AbiSignature {
                parameters: 5,
                ..AbiSignature::default()
            },
        };
        let mut be = FuncBuilder::new(eval_id, eval_sig.clone());
        let flag = be.param(bool_ty, OriginId(0));
        let item = be.param(ref_item, OriginId(0));
        let other = be.param(ref_bbox, OriginId(0));
        let aabb = be.param(ref_aabb, OriginId(0));
        let axis = be.param(u32_ty, OriginId(0));
        let bb_item = be.block();
        let bb_other = be.block();
        let bb_join = be.block();
        let joined = be.block_param(bb_join, ref_bbox, OriginId(0));
        be.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb_item,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: bb_other,
                    args: Vec::new(),
                },
            },
        );
        let r_item_join = be.op(
            bb_item,
            OpKind::BorrowView {
                root: Root::Value(item),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                ],
                mutable: false,
            },
            ref_bbox,
            OriginId(0),
        );
        be.terminate(
            bb_item,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![r_item_join],
            }),
        );
        be.terminate(
            bb_other,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![other],
            }),
        );
        let r_jx = be.op(
            bb_join,
            OpKind::BorrowView {
                root: Root::Value(joined),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let jx = be.op(bb_join, OpKind::Deref(r_jx), f64_ty, OriginId(0));
        let r_jy = be.op(
            bb_join,
            OpKind::BorrowView {
                root: Root::Value(joined),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let jy = be.op(bb_join, OpKind::Deref(r_jy), f64_ty, OriginId(0));
        let r_item_call = be.op(
            bb_join,
            OpKind::BorrowView {
                root: Root::Value(item),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                ],
                mutable: false,
            },
            ref_bbox,
            OriginId(0),
        );
        let hit = be.op(
            bb_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: intersects_id,
                    link_name: s_intersects,
                },
                args: vec![r_item_call, other],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            bool_ty,
            OriginId(0),
        );
        let r_lower = be.op(
            bb_join,
            OpKind::BorrowView {
                root: Root::Value(aabb),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                ],
                mutable: false,
            },
            ref_arr2,
            OriginId(0),
        );
        let coord = be.op(
            bb_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: nth_id,
                    link_name: s_nth,
                },
                args: vec![r_lower, axis],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            f64_ty,
            OriginId(0),
        );
        let s1 = be.op(
            bb_join,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: jx,
                r: jy,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let s2 = be.op(
            bb_join,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: coord,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let bb_hit = be.block();
        let bb_miss = be.block();
        let hundred = be.op(
            bb_hit,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 100.0f64.to_bits().into(),
                width: IntWidth::W64,
            }),
            f64_ty,
            OriginId(0),
        );
        let s_hit = be.op(
            bb_hit,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s2,
                r: hundred,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        be.terminate(bb_hit, RTerm::Return(Some(s_hit)));
        be.terminate(bb_miss, RTerm::Return(Some(s2)));
        be.terminate(
            bb_join,
            RTerm::Switch {
                scrut: hit,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb_hit,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: bb_miss,
                    args: Vec::new(),
                },
            },
        );
        let fn_eval = be.finish();

        // Run real `FlatFieldsPlan::analyze_with_heap` across all 3 functions!
        let interns_arc = Arc::new(interns);
        let mut af = AddrFreeRefParams::default();
        af.no_addr_no_ret
            .insert(JsName::new("bbox_intersects".to_owned()), 0b11);
        af.no_addr_no_ret
            .insert(JsName::new("point_nth".to_owned()), 0b1);
        let heap = HeapPlan::default()
            .with_no_boxes()
            .with_addr_free_ref_params(af.into());

        let fn_specs = [
            (
                "bbox_intersects",
                intersects_id,
                intersects_sig,
                fn_intersects,
            ),
            ("point_nth", nth_id, nth_sig, fn_nth),
            ("eval_all", eval_id, eval_sig, fn_eval),
        ];
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut items_index: ItemIndex = BTreeMap::new();
        for (name, id, sig, func) in &fn_specs {
            let js_name = JsName::new((*name).to_owned());
            let body = Body::Function(FnBody {
                item: *id,
                signature: sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(*id))
                .with_kind(ItemKind::Fn)
                .with_linkage(crate::item::Linkage::internal());
            let jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns_arc),
            );
            table.insert(
                js_name.clone(),
                crate::item::LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: crate::item::Linkage::internal(),
                    debug_path: (*name).to_owned(),
                    crate_name: "test".to_owned(),
                    synthesized: None,
                    map: crate::item::ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs_map.insert(js_name.clone(), Ok(func));
            live.insert(js_name);
            items_index.insert(
                *id,
                ItemEntry {
                    name: (*name).to_owned(),
                    params: Some(sig.arguments.len()),
                    result: Some(sig.result),
                    arguments: sig.arguments.clone(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let opts = crate::opts::Opts::default().with_optimized();
        let ff_plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &opts,
            None,
            None,
            Some(&heap),
        );
        assert!(ff_plan
            .standalone_array(&interns_arc.types, arr2_ty)
            .is_some());
        assert!(ff_plan.struct_layout(&interns_arc.types, aabb_ty).is_some());
        assert!(ff_plan.struct_layout(&interns_arc.types, item_ty).is_some());

        let drop_glue = DropGlueIndex::default();
        let vtables = VtableIndex::default();
        let plans = WholeProgramPlans {
            items: &items_index,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap: &heap,
            flat_fields: Some(&ff_plan),
            ..WholeProgramPlans::default()
        };
        let origins = OriginTable::empty(mires_object::jir::StrId(0));
        let mut js_parts = Vec::new();
        for (name, id, sig, func) in &fn_specs {
            let js_name = JsName::new((*name).to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(*id))
                .with_kind(ItemKind::Fn)
                .with_linkage(crate::item::Linkage::internal());
            let body = Body::Function(FnBody {
                item: *id,
                signature: sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns_arc.types)
                .expect("verified func")
                .into_abi_rewritten_unchanged();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: Some(&origins),
                origin_object: None,
                interns: &interns_arc,
                table: &interns_arc.types,
                opts: &opts,
                plans: &plans,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = lower_func_final_verified(
                &input,
                &verified,
                FinalPhase {
                    abi: None,
                    bigints: None,
                },
            )
            .expect("lower_func_final_verified succeeds");
            crate::lower::js::verify_ast::verify_decl(
                &lowered.item.decl,
                &crate::lower::js::verify_ast::VerifyConfig::default(),
            )
            .expect("lowered JS AST verifies");
            js_parts.push(jsast::stmt_to_string(&lowered.item.decl));
        }
        let all_js = js_parts.join("\n");
        assert!(
            !all_js.contains("Float64Array") && !all_js.contains(".slice("),
            "flattened lowering must emit ZERO Float64Array / .slice():\n{all_js}"
        );
        assert!(
            all_js.contains("bbox$min_x") && all_js.contains("lower$0"),
            "expected flattened bbox$min_x and lower$0 properties:\n{all_js}"
        );

        // Also verify `write_flat_fields_sub_stmts` unpacks `Float64Array.of(x, y)` directly
        // AND `borrow_view_for` still fails closed on an escaping `&mut item.bbox` borrow!
        let mut bm = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![mut_item],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let p_mut_item = bm.param(mut_item, OriginId(0));
        let r_mut_bbox = bm.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_mut_item),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                ],
                mutable: true,
            },
            mut_bbox,
            OriginId(0),
        );
        bm.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: intersects_id,
                    link_name: s_intersects,
                },
                args: vec![r_mut_bbox, r_mut_bbox],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );
        bm.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_mut_esc = bm.finish();
        let mut_plan = crate::lower::fuse::plan_raw(
            &fn_mut_esc,
            None,
            &interns_arc.types,
            &interns_arc,
            &opts,
        );
        let mut_summary = ItemSummary::synthetic_available(JsName::new("mut_esc".to_owned()), None);
        let mut cx = JsCx::for_test(
            &fn_mut_esc,
            &mut_plan,
            &interns_arc.types,
            &interns_arc,
            &opts,
            &mut_summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let mut_err = cx.borrow_view_for(
            Some(r_mut_bbox),
            &Root::Value(p_mut_item),
            &[
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: bbox_ty,
                },
            ],
            true,
        );
        assert!(
            mut_err.is_err(),
            "escaping &mut FlatFieldsSub borrow must still decline in borrow_view_for"
        );
        let unpacked_stmts = cx
            .write_flat_fields_sub_stmts(
                jsast::id("a"),
                "lower",
                arr2_ty,
                jsast::method_call(
                    jsast::id("Float64Array"),
                    "of",
                    vec![jsast::num(1.5), jsast::num(2.5)],
                ),
                None,
            )
            .expect("write_flat_fields_sub_stmts ok");
        let unpacked_js: String = unpacked_stmts.iter().map(jsast::stmt_to_string).collect();
        assert!(
            !unpacked_js.contains("Float64Array")
                && unpacked_js.contains("a.lower$0 = 1.5")
                && unpacked_js.contains("a.lower$1 = 2.5"),
            "write_flat_fields_sub_stmts must unpack Float64Array.of inline:\n{unpacked_js}"
        );

        // Execute the lowered JS in Node.js!
        let script = format!(
            "{all_js}\n\
             const item = {{ bbox$min_x: 3.5, bbox$min_y: 4.25, id: 7 }};\n\
             const otherHi = {{ min_x: 10.0, min_y: 20.0 }};\n\
             const otherLo = {{ min_x: 1.0, min_y: 2.0 }};\n\
             const aabb = {{ lower$0: 11.5, lower$1: 22.75, upper$0: 30.0, upper$1: 40.0 }};\n\
             // flag=true selects &item.bbox (3.5+4.25), intersects(3.5 <= 10) -> +100, nth(lower, 0)=11.5 => 119.25\n\
             const r1 = eval_all(true, item, otherHi, aabb, 0);\n\
             if (r1 !== 119.25) throw new Error('r1=' + r1);\n\
             // flag=false selects otherLo (1+2), intersects(3.5 <= 1) -> false, nth(lower, 1)=22.75 => 25.75\n\
             const r2 = eval_all(false, item, otherLo, aabb, 1);\n\
             if (r2 !== 25.75) throw new Error('r2=' + r2);\n\
             // StandaloneArray &[f64; 2] direct point_nth call\n\
             const pt = {{ _0: -5.5, _1: 8.25 }};\n\
             if (point_nth(pt, 0) !== -5.5 || point_nth(pt, 1) !== 8.25) throw new Error('point_nth');\n"
        );
        let output = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            output.status.success(),
            "Node verification of materialized FlatFieldsSub + StandaloneArray failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );

        // Regression (`hashbrown` Phase-C GVN CSE): a single shared `&item.bbox` borrow used by
        // BOTH a local `Deref` (reading `.min_x`) AND an escaping `Call` (`bbox_intersects`) MUST
        // materialize cleanly once without `walk.rs` misreading the snapshot as a prefixed parent.
        let mixed_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 14,
            },
            instantiation: 0,
        };
        let mixed_sig = Signature {
            arguments: vec![ref_item, ref_bbox],
            result: f64_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut bx = FuncBuilder::new(mixed_id, mixed_sig.clone());
        let mx_item = bx.param(ref_item, OriginId(0));
        let mx_other = bx.param(ref_bbox, OriginId(0));
        let mx_sub = bx.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(mx_item),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                ],
                mutable: false,
            },
            ref_bbox,
            OriginId(0),
        );
        let mx_deref = bx.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(mx_sub),
            bbox_ty,
            OriginId(0),
        );
        let mx_min_x = bx.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: mx_deref,
                variant: None,
                field: 0,
            },
            f64_ty,
            OriginId(0),
        );
        let mx_hit = bx.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: intersects_id,
                    link_name: s_intersects,
                },
                args: vec![mx_sub, mx_other],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            bool_ty,
            OriginId(0),
        );
        let mx_bb_t = bx.block();
        let mx_bb_f = bx.block();
        let mx_ten = bx.op(
            mx_bb_t,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: u128::from(10.0_f64.to_bits()),
                width: mires_object::jir::types::IntWidth::W64,
            }),
            f64_ty,
            OriginId(0),
        );
        let mx_sum = bx.op(
            mx_bb_t,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: mx_min_x,
                r: mx_ten,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        bx.terminate(mx_bb_t, RTerm::Return(Some(mx_sum)));
        bx.terminate(mx_bb_f, RTerm::Return(Some(mx_min_x)));
        bx.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: mx_hit,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: mx_bb_t,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: mx_bb_f,
                    args: Vec::new(),
                },
            },
        );
        let fn_mixed = bx.finish();
        let mixed_name = JsName::new("eval_mixed_cse".to_owned());
        let mixed_summary = ItemSummary::synthetic_available(mixed_name.clone(), Some(mixed_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(crate::item::Linkage::internal());
        let mixed_body = Body::Function(FnBody {
            item: mixed_id,
            signature: mixed_sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let mixed_verified = fn_mixed
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns_arc.types)
            .expect("verified mixed func")
            .into_abi_rewritten_unchanged();
        let mixed_input = LowerInput {
            name: &mixed_name,
            summary: &mixed_summary,
            body: crate::item::BodyRef::Decoded(&mixed_body),
            origins: Some(&origins),
            origin_object: None,
            interns: &interns_arc,
            table: &interns_arc.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let mixed_lowered = lower_func_final_verified(
            &mixed_input,
            &mixed_verified,
            FinalPhase {
                abi: None,
                bigints: None,
            },
        )
        .expect("mixed local Deref + escaping Call on shared FlatFieldsSub must lower cleanly");
        crate::lower::js::verify_ast::verify_decl(
            &mixed_lowered.item.decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("mixed lowered JS AST verifies");
        let mixed_js = jsast::stmt_to_string(&mixed_lowered.item.decl);
        let mixed_script = format!(
            "{all_js}\n{mixed_js}\n\
             const item = {{ bbox$min_x: 3.5, bbox$min_y: 4.25, id: 7 }};\n\
             if (eval_mixed_cse(item, {{ min_x: 10.0, min_y: 20.0 }}) !== 13.5) throw new Error('hit');\n\
             if (eval_mixed_cse(item, {{ min_x: 1.0, min_y: 2.0 }}) !== 3.5) throw new Error('miss');\n"
        );
        let mixed_out = test_node::run(test_node::Node::Stdin(&mixed_script)).expect("spawn node");
        assert!(
            mixed_out.status.success(),
            "Node verification of mixed local Deref + escaping Call failed:\njs:\n{mixed_js}\nstderr:\n{}",
            String::from_utf8_lossy(&mixed_out.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers positive and negative soundness cases for shared dyn tail provenance elision and committed fmt_kernel borrow elision"
    )]
    fn shared_dyn_tail_and_committed_fmt_kernel_borrow_provenance_elision_and_fail_closed() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams as RawAddrFreeRefParams;
        use crate::analysis::heap::{AddrFreeRefParams as HeapAddrFreeRefParams, TrackedSet};
        use crate::lower::js::unsize::{VtablePicEntry, VtablePicIndex, VtablePicMethod};
        use mires_jir_ssa::repr::{Carrier, ValueId};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::semantic::{CastKind, StandardOperation};
        use mires_object::jir::types::{FieldIdx, TransparentField};

        const O: OriginId = OriginId(0);
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();

        let mut interns = Interns::new();
        let s_rc_inner = interns.intern_str("RcInnerDyn");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_value = interns.intern_str("value");
        let s_edge = interns.intern_str("FlowEdge");
        let s_source = interns.intern_str("source");
        let s_str_struct = interns.intern_str("String");
        let s_vt_fn = interns.intern_str("$vt_fn");
        let s_fn_safe = interns.intern_str("clos_safe");
        let s_fn_unsafe = interns.intern_str("clos_unsafe");
        let s_fmt_disp = interns.intern_str("fmt_arg_new_display");
        let s_str_len = interns.intern_str("str_len");

        let principal_fn = DefinitionId {
            crate_id: 9,
            local_hash: 1,
        };
        let rc_inner_def = DefinitionId {
            crate_id: 9,
            local_hash: 2,
        };
        let edge_def = DefinitionId {
            crate_id: 9,
            local_hash: 3,
        };
        let string_def = DefinitionId {
            crate_id: 9,
            local_hash: 4,
        };

        let u32_ty = TypeId(1);
        let f64_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let unit_ty = TypeId(4);
        let dyn_fn_ty = TypeId(5);
        let ref_dyn_fn = TypeId(6);
        let mut_dyn_fn = TypeId(7);
        let rc_inner_ty = TypeId(8);
        let raw_rc_inner = TypeId(9);
        let string_ty = TypeId(10);
        let ref_string = TypeId(11);
        let edge_ty = TypeId(12);
        let ref_edge = TypeId(13);
        let fmt_arg_ty = TypeId(14);

        let mk_int = |id: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_int(u32_ty));
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts::plain(f64_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: dyn_fn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal_fn,
                )),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(dyn_fn_ty)
            },
        });
        let mk_ptr = |id: TypeId, kind: TypeKind, pf: PointerForm| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                shape: JsShape::Pointer(pf),
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_ptr(
            ref_dyn_fn,
            TypeKind::Reference {
                pointee: dyn_fn_ty,
                mutable: false,
            },
            PointerForm::FatDyn,
        ));
        interns.intern_type(mk_ptr(
            mut_dyn_fn,
            TypeKind::Reference {
                pointee: dyn_fn_ty,
                mutable: true,
            },
            PointerForm::FatDyn,
        ));
        interns.intern_type(TypeDescriptor {
            id: rc_inner_ty,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: rc_inner_def,
                args: vec![dyn_fn_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: dyn_fn_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(8, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::UnsizedTail(TransparentField {
                    field: FieldIdx(2),
                    ty: dyn_fn_ty,
                }),
                ..JsFacts::plain(rc_inner_ty)
            },
        });
        interns.intern_type(mk_ptr(
            raw_rc_inner,
            TypeKind::RawPointer {
                pointee: rc_inner_ty,
                mutable: false,
            },
            PointerForm::FatTail,
        ));
        interns.intern_type(TypeDescriptor {
            id: string_ty,
            name: Some(s_str_struct),
            kind: TypeKind::Adt {
                def: string_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_struct,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(string_ty)
            },
        });
        interns.intern_type(mk_ptr(
            ref_string,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: false,
            },
            PointerForm::Thin,
        ));
        interns.intern_type(TypeDescriptor {
            id: edge_ty,
            name: Some(s_edge),
            kind: TypeKind::Adt {
                def: edge_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_edge,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_source),
                            ty: string_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(edge_ty)
            },
        });
        interns.intern_type(mk_ptr(
            ref_edge,
            TypeKind::Reference {
                pointee: edge_ty,
                mutable: false,
            },
            PointerForm::Thin,
        ));
        interns.intern_type(mk_int(fmt_arg_ty));

        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let dyn_path = vec![
            Proj::Deref,
            Proj::Field {
                field: 2,
                ty: dyn_fn_ty,
            },
        ];

        // Helper building a devirtualized + virtual fallback `Rc<dyn Fn(u32) -> f64>` caller.
        let build_dyn_fn =
            |mutable: bool, direct_sym: StrId, escape_data: bool| -> (Func, ValueId, ValueId) {
                let view_ty = if mutable { mut_dyn_fn } else { ref_dyn_fn };
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 50,
                        },
                        instantiation: 0,
                    },
                    Signature {
                        arguments: vec![raw_rc_inner, u32_ty],
                        result: f64_ty,
                        abi: AbiSignature::default(),
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p_rc = b.param(raw_rc_inner, O);
                let p_idx = b.param(u32_ty, O);
                let q = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(p_rc),
                        path: dyn_path.clone(),
                        mutable,
                    },
                    view_ty,
                    O,
                );
                let data = b.op(e, OpKind::Deref(q), dyn_fn_ty, O);
                if escape_data {
                    let _p2i = b.op(
                        e,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: data,
                            from: dyn_fn_ty,
                            to: u32_ty,
                        },
                        u32_ty,
                        O,
                    );
                }
                let eq = b.op(
                    e,
                    OpKind::VtableEq {
                        fat: q,
                        vtable: s_vt_fn,
                    },
                    bool_ty,
                    O,
                );
                let b_fast = b.block();
                let b_slow = b.block();
                let b_join = b.block();
                let join_res = b.block_param(b_join, f64_ty, O);
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: eq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget::bare(b_fast),
                        }],
                        default: BlockTarget::bare(b_slow),
                    },
                );
                let r_fast = b.op(
                    b_fast,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 51,
                                },
                                instantiation: 0,
                            },
                            link_name: direct_sym,
                        },
                        args: vec![data, p_idx],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    f64_ty,
                    O,
                );
                b.terminate(b_fast, RTerm::Goto(BlockTarget::new(b_join, vec![r_fast])));
                let r_slow = b.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Virtual {
                            slot: 5,
                            receiver: dyn_fn_ty,
                        },
                        args: vec![q, p_idx],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    f64_ty,
                    O,
                );
                b.terminate(b_slow, RTerm::Goto(BlockTarget::new(b_join, vec![r_slow])));
                b.terminate(b_join, RTerm::Return(Some(join_res)));
                (b.finish(), p_rc, q)
            };

        let mut no_addr_no_ret = BTreeMap::new();
        no_addr_no_ret.insert(JsName::from("clos_safe"), 1u64 << 0);
        let addr_free = HeapAddrFreeRefParams::from(RawAddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret: BTreeMap::new(),
        });

        let heap_boxed = HeapPlan::default()
            .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([
                rc_inner_def,
                edge_def,
                string_def,
            ])))
            .with_addr_free_ref_params(addr_free);

        let mk_pics = |method_name: &str| -> VtablePicIndex {
            let mut methods = BTreeMap::new();
            methods.insert(
                5,
                VtablePicMethod {
                    name: method_name.to_owned(),
                    param_count: 2,
                    arg_tys: vec![u32_ty],
                    ret_ty: Some(f64_ty),
                },
            );
            BTreeMap::from([(
                mires_object::jir::semantic::TraitRefKey::non_generic(principal_fn),
                vec![VtablePicEntry {
                    vtable: "$vt_fn".to_owned(),
                    methods,
                }],
            )])
        };

        let lower_dyn =
            |func: &Func, p_rc: ValueId, q: ValueId, mutable: bool, pics: &VtablePicIndex| {
                let plan =
                    crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
                let plans = WholeProgramPlans {
                    heap: &heap_boxed,
                    vtable_pics: pics,
                    ..WholeProgramPlans::default()
                };
                let mut cx = JsCx::for_test(
                    func,
                    &plan,
                    &interns.types,
                    &interns,
                    &opts,
                    &summary,
                    crate::lower::js::TestLowerConfig {
                        plans: &plans,
                        ..crate::lower::js::TestLowerConfig::default()
                    },
                );
                jsast::expr_to_string(
                    &cx.borrow_view_for(Some(q), &Root::Value(p_rc), &dyn_path, mutable)
                        .expect("dyn borrow lowers"),
                )
            };

        // 1a. Positive: shared `&dyn Fn` with all matching `vtable_pics` methods `NoAddrNoRet` and
        //     addr-free `Deref(fat)` -> zero `_track_field`, zero `_boxes`, zero `$bo`, zero IIFE!
        let (fn_ok, p_rc_ok, q_ok) = build_dyn_fn(false, s_fn_safe, false);
        let pics_safe = mk_pics("clos_safe");
        let js_ok = lower_dyn(&fn_ok, p_rc_ok, q_ok, false, &pics_safe);
        assert!(
            !js_ok.contains("_track_field")
                && !js_ok.contains("_boxes")
                && !js_ok.contains("$bo")
                && !js_ok.contains("=>"),
            "addr-free shared &dyn Trait borrow must elide provenance and arrow IIFE: {js_ok}"
        );

        // 1b. Negative soundness: matching vtable method NOT `NoAddrNoRet` -> MUST fail closed!
        let (fn_bad_vt, p_rc_bv, q_bv) = build_dyn_fn(false, s_fn_safe, false);
        let pics_unsafe = mk_pics("clos_unsafe");
        let js_bad_vt = lower_dyn(&fn_bad_vt, p_rc_bv, q_bv, false, &pics_unsafe);
        assert!(
            js_bad_vt.contains("_track_field") && js_bad_vt.contains("_boxes"),
            "non-addr-free vtable method MUST fail closed and keep provenance: {js_bad_vt}"
        );

        // 1c. Negative soundness: empty `vtable_pics` -> MUST fail closed!
        let empty_pics = VtablePicIndex::new();
        let js_empty_pics = lower_dyn(&fn_ok, p_rc_ok, q_ok, false, &empty_pics);
        assert!(
            js_empty_pics.contains("_track_field") && js_empty_pics.contains("_boxes"),
            "empty vtable_pics MUST fail closed and keep provenance: {js_empty_pics}"
        );

        // 1d. Negative soundness: devirtualized `Deref(fat)` data pointer escapes to `PtrToInt` ->
        //     MUST fail closed!
        let (fn_esc, p_rc_esc, q_esc) = build_dyn_fn(false, s_fn_safe, true);
        let js_esc = lower_dyn(&fn_esc, p_rc_esc, q_esc, false, &pics_safe);
        assert!(
            js_esc.contains("_track_field") && js_esc.contains("_boxes"),
            "escaping Deref(fat) data pointer MUST fail closed and keep provenance: {js_esc}"
        );

        // 1e. Negative soundness: devirtualized direct call arm calls non-addr-free `clos_unsafe`
        //     -> MUST fail closed even when `vtable_pics` is safe!
        let (fn_bad_dir, p_rc_bd, q_bd) = build_dyn_fn(false, s_fn_unsafe, false);
        let js_bad_dir = lower_dyn(&fn_bad_dir, p_rc_bd, q_bd, false, &pics_safe);
        assert!(
            js_bad_dir.contains("_track_field") && js_bad_dir.contains("_boxes"),
            "non-addr-free devirtualized direct call MUST fail closed and keep provenance: {js_bad_dir}"
        );

        // 1f. Negative soundness: mutable `&mut dyn Trait` -> MUST fail closed!
        let (fn_mut, p_rc_mut, q_mut) = build_dyn_fn(true, s_fn_safe, false);
        let js_mut = lower_dyn(&fn_mut, p_rc_mut, q_mut, true, &pics_safe);
        assert!(
            js_mut.contains("_track_field") && js_mut.contains("_boxes"),
            "mutable &mut dyn Trait borrow MUST fail closed and keep provenance: {js_mut}"
        );

        // 2. Goal 2: `fmt_kernel`-committed vs uncommitted `FormatArgumentNewDisplay` borrows.
        let field_path = vec![
            Proj::Deref,
            Proj::Field {
                field: 1,
                ty: string_ty,
            },
        ];
        let build_fmt_fn = |committed: bool, also_escape: bool| -> (Func, ValueId, ValueId) {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 60,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_edge],
                    result: if also_escape { ref_string } else { unit_ty },
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_edge = b.param(ref_edge, O);
            let v_src = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_edge),
                    path: field_path.clone(),
                    mutable: false,
                },
                ref_string,
                O,
            );
            let _cl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 61,
                            },
                            instantiation: 0,
                        },
                        link_name: s_str_len,
                    },
                    args: vec![v_src],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StringLen),
                },
                u32_ty,
                O,
            );
            let fmt_res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 62,
                            },
                            instantiation: 0,
                        },
                        link_name: s_fmt_disp,
                    },
                    args: vec![v_src],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
                },
                fmt_arg_ty,
                O,
            );
            b.terminate(e, RTerm::Return(also_escape.then_some(v_src)));
            let mut f = b.finish();
            if committed {
                f.values[fmt_res].carrier = Carrier::FmtKernel;
            }
            (f, p_edge, v_src)
        };

        let lower_fmt = |func: &Func, p_edge: ValueId, v_src: ValueId| {
            let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
            let plans = WholeProgramPlans {
                heap: &heap_boxed,
                ..WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            jsast::expr_to_string(
                &cx.borrow_view_for(Some(v_src), &Root::Value(p_edge), &field_path, false)
                    .expect("fmt field borrow lowers"),
            )
        };

        // 2a. Positive: `Carrier::FmtKernel` + `StringClone` -> elides `_track_field`!
        let (fn_fmt_ok, pe_ok, vs_ok) = build_fmt_fn(true, false);
        let js_fmt_ok = lower_fmt(&fn_fmt_ok, pe_ok, vs_ok);
        assert!(
            !js_fmt_ok.contains("_track_field"),
            "fmt_kernel-committed FormatArgumentNewDisplay borrow must elide _track_field: {js_fmt_ok}"
        );

        // 2b. Negative soundness: uncommitted `Carrier::Baseline` -> MUST fail closed!
        let (fn_fmt_base, pe_base, vs_base) = build_fmt_fn(false, false);
        let js_fmt_base = lower_fmt(&fn_fmt_base, pe_base, vs_base);
        assert!(
            js_fmt_base.contains("_track_field"),
            "uncommitted Baseline FormatArgumentNewDisplay MUST fail closed: {js_fmt_base}"
        );

        // 2c. Negative soundness: `Carrier::FmtKernel` + escaping Return -> MUST fail closed!
        let (fn_fmt_esc, pe_esc, vs_esc) = build_fmt_fn(true, true);
        let js_fmt_esc = lower_fmt(&fn_fmt_esc, pe_esc, vs_esc);
        assert!(
            js_fmt_esc.contains("_track_field"),
            "escaping borrow with fmt_kernel use MUST fail closed: {js_fmt_esc}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies track_indirect_addr_place unwraps __rt.box(inner) and keeps non-box raw slots tracked, with Node execution"
    )]
    fn track_indirect_addr_place_unwraps_rt_box_and_keeps_raw_slot_tracked() {
        use crate::lower::js::JsCx;
        use crate::lower::WholeProgramPlans;
        use crate::opts::{OptimizerConfig, Opts};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::ItemSummary;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, CastKind, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, NominalAbi,
            PinnedBoundary, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        let nz4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::default();
        let s_props = interns.intern_str("Props");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let props_def = DefinitionId {
            crate_id: 9,
            local_hash: 0xE001,
        };
        let any_def = DefinitionId {
            crate_id: 2,
            local_hash: 0xE002,
        };

        let t_u32 = TypeId(10);
        let t_props = TypeId(11);
        let t_ptr_props = TypeId(12);
        let t_ref_props = TypeId(13);
        let t_dyn_any = TypeId(14);
        let t_ptr_dyn = TypeId(15);

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        let mut js_props = JsFacts::plain(t_props);
        js_props.is_indirect = true;
        interns.types.insert(TypeDescriptor {
            id: t_props,
            name: Some(s_props),
            kind: TypeKind::Adt {
                def: props_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_props,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: js_props,
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_props,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_props,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ptr_props),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_props,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_props,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ref_props),
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_any,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    any_def,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_dyn_any),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_dyn_any,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_ptr_dyn),
        });

        let heap_boxed = crate::analysis::heap::HeapPlan::default()
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
            .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(BTreeSet::from([
                props_def,
            ])));
        let heap_unboxed = crate::analysis::heap::HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
            .with_no_boxes();
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let summary =
            ItemSummary::synthetic_available(crate::item::JsName::new("test".to_owned()), None);

        // Positive 1: Even when `Props` IS in `boxed_defs` (`ty_needs_field_box_tracking == true`),
        // `track_indirect_addr_place` unwraps `__rt.box($v0)` straight to `$v0` with zero
        // `_track_elem`, zero `pod_init_slot`, and zero `__rt.box`.
        let fn_ref_box = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: props_def,
                    instantiation: 10,
                },
                Signature {
                    arguments: vec![t_ref_props],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_ref = b.param(t_ref_props, OriginId(0));
            let raw_p = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_ref,
                    from: t_ref_props,
                    to: t_ptr_props,
                },
                t_ptr_props,
                OriginId(0),
            );
            let reborrow = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_p),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(reborrow)));
            b.finish()
        };
        let plan_ref_box =
            crate::lower::fuse::plan_raw(&fn_ref_box, None, &interns.types, &interns, &opts);
        let plans_boxed = WholeProgramPlans {
            heap: &heap_boxed,
            ..WholeProgramPlans::default()
        };
        let mut cx_boxed = JsCx::for_test(
            &fn_ref_box,
            &plan_ref_box,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_boxed,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let raw_ref_val = fn_ref_box.blocks[FuncBuilder::ENTRY].plain_ops[0]
            .result
            .unwrap();
        let reborrow_val = fn_ref_box.blocks[FuncBuilder::ENTRY].plain_ops[1]
            .result
            .unwrap();
        let js_boxed_unwrapped = jsast::expr_to_string(
            &cx_boxed
                .borrow_view_for(
                    Some(reborrow_val),
                    &Root::Value(raw_ref_val),
                    &[Proj::Deref],
                    false,
                )
                .expect("boxed ref-to-raw-to-ref borrow lowers"),
        );
        assert!(
            !js_boxed_unwrapped.contains("_track_elem")
                && !js_boxed_unwrapped.contains("pod_init_slot")
                && !js_boxed_unwrapped.contains("box("),
            "track_indirect_addr_place must unwrap __rt.box even when Props is boxed: {js_boxed_unwrapped}"
        );

        // Positive 2: End-to-end `dyn Any` downcast once `scanner.rs` excludes `dyn Any` from
        // `dyn_unref_principals` (`Props` not boxed): lowers straight to `$v0.$p`!
        let fn_downcast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: props_def,
                    instantiation: 1,
                },
                Signature {
                    arguments: vec![t_ptr_dyn],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(t_ptr_dyn, OriginId(0));
            let raw_p = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_dyn,
                    from: t_ptr_dyn,
                    to: t_ptr_props,
                },
                t_ptr_props,
                OriginId(0),
            );
            let ref_p = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_p),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ref_p)));
            b.finish()
        };
        let plan_downcast =
            crate::lower::fuse::plan_raw(&fn_downcast, None, &interns.types, &interns, &opts);
        let plans_unboxed = WholeProgramPlans {
            heap: &heap_unboxed,
            has_int_to_ptr: false,
            ..WholeProgramPlans::default()
        };
        let mut cx_down = JsCx::for_test(
            &fn_downcast,
            &plan_downcast,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_unboxed,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let raw_p_val = fn_downcast.blocks[FuncBuilder::ENTRY].plain_ops[0]
            .result
            .unwrap();
        let ref_p_val = fn_downcast.blocks[FuncBuilder::ENTRY].plain_ops[1]
            .result
            .unwrap();
        let js_unwrapped = jsast::expr_to_string(
            &cx_down
                .borrow_view_for(
                    Some(ref_p_val),
                    &Root::Value(raw_p_val),
                    &[Proj::Deref],
                    false,
                )
                .expect("downcast borrow lowers"),
        );
        assert!(
            !js_unwrapped.contains("_track_elem")
                && !js_unwrapped.contains("box(")
                && !js_unwrapped.contains("unref("),
            "indirect downcast must unwrap __rt.box directly to fat.$p without _track_elem: {js_unwrapped}"
        );

        // Node execution check: verify reading `x` and `y` from the unwrapped object returns exact fields.
        let script = format!(
            "const $v0 = {{ $p: {{ x: 17, y: 25 }}, $m: [] }};\n\
             const res = ({js_unwrapped});\n\
             if (res.x !== 17 || res.y !== 25) throw new Error('bad props: ' + JSON.stringify(res));\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Negative (fail-closed): opaque `*const Props` parameter (not `__rt.box(...)`) with
        // `Props` in `boxed_defs` MUST still emit `_track_elem`.
        let fn_opaque = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: props_def,
                    instantiation: 2,
                },
                Signature {
                    arguments: vec![t_ptr_props],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_raw = b.param(t_ptr_props, OriginId(0));
            let ref_p = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_raw),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ref_p)));
            b.finish()
        };
        let plan_opaque =
            crate::lower::fuse::plan_raw(&fn_opaque, None, &interns.types, &interns, &opts);
        let mut cx_opaque = JsCx::for_test(
            &fn_opaque,
            &plan_opaque,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_boxed,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let p_raw_val = fn_opaque.params()[0];
        let ref_p2_val = fn_opaque.blocks[FuncBuilder::ENTRY].plain_ops[0]
            .result
            .unwrap();
        let js_tracked = jsast::expr_to_string(
            &cx_opaque
                .borrow_view_for(
                    Some(ref_p2_val),
                    &Root::Value(p_raw_val),
                    &[Proj::Deref],
                    false,
                )
                .expect("opaque raw borrow lowers"),
        );
        assert!(
            js_tracked.contains("_track_elem"),
            "opaque raw slot borrow of boxed indirect struct must stay tracked with _track_elem: {js_tracked}"
        );

        // Positive 3: Local `&dyn Any` / `Box<dyn Any>` downcast unwraps `__rt.unref(fat.$p)`
        // directly to `fat.$p` EVEN when `has_int_to_ptr == true` elsewhere in the program,
        // while an opaque raw `*const dyn Any` parameter fails closed under `has_int_to_ptr == true`.
        let t_ref_dyn = TypeId(7);
        interns.types.insert(TypeDescriptor {
            id: t_ref_dyn,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dyn_any,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_ref_dyn),
        });
        let fn_ref_downcast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: props_def,
                    instantiation: 3,
                },
                Signature {
                    arguments: vec![t_ref_dyn],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r_dyn = b.param(t_ref_dyn, OriginId(0));
            let p_dyn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: r_dyn,
                    from: t_ref_dyn,
                    to: t_ptr_dyn,
                },
                t_ptr_dyn,
                OriginId(0),
            );
            let raw_p = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_dyn,
                    from: t_ptr_dyn,
                    to: t_ptr_props,
                },
                t_ptr_props,
                OriginId(0),
            );
            let ref_p = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_p),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ref_p)));
            b.finish()
        };
        let plans_unboxed_int2ptr = WholeProgramPlans {
            heap: &heap_unboxed,
            has_int_to_ptr: true,
            ..WholeProgramPlans::default()
        };
        let plan_ref_down =
            crate::lower::fuse::plan_raw(&fn_ref_downcast, None, &interns.types, &interns, &opts);
        let mut cx_ref_down = JsCx::for_test(
            &fn_ref_downcast,
            &plan_ref_down,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_unboxed_int2ptr,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let raw_p3 = fn_ref_downcast.blocks[FuncBuilder::ENTRY].plain_ops[1]
            .result
            .unwrap();
        let ref_p3 = fn_ref_downcast.blocks[FuncBuilder::ENTRY].plain_ops[2]
            .result
            .unwrap();
        let js_ref_unwrapped = jsast::expr_to_string(
            &cx_ref_down
                .borrow_view_for(Some(ref_p3), &Root::Value(raw_p3), &[Proj::Deref], false)
                .expect("safe &dyn downcast lowers"),
        );
        assert!(
            !js_ref_unwrapped.contains("unref(")
                && !js_ref_unwrapped.contains("_track_elem")
                && !js_ref_unwrapped.contains("pod_init_ref"),
            "safe &dyn Any downcast must unwrap __rt.unref directly to fat.$p even when has_int_to_ptr=true: {js_ref_unwrapped}"
        );

        // Fail-closed negative: opaque `*const dyn Any` parameter MUST keep `__rt.unref` when
        // `has_int_to_ptr == true`.
        let mut cx_raw_int2ptr = JsCx::for_test(
            &fn_downcast,
            &plan_downcast,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_unboxed_int2ptr,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let js_raw_fail_closed = jsast::expr_to_string(
            &cx_raw_int2ptr
                .borrow_view_for(
                    Some(ref_p_val),
                    &Root::Value(raw_p_val),
                    &[Proj::Deref],
                    false,
                )
                .expect("opaque *const dyn downcast lowers"),
        );
        assert!(
            js_raw_fail_closed.contains("unref("),
            "opaque *const dyn Any param under has_int_to_ptr=true must fail closed and keep __rt.unref: {js_raw_fail_closed}"
        );
    }
}
