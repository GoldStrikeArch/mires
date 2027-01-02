//! Fail-closed backward origin verifier proving per `Vec<T, Global>` type whether every reachable
//! `Vec::from_raw_parts` receives a pointer originating strictly from Tier-A allocations or
//! compile-time `Const`/dangling pointers.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation};
use mires_object::jir::types::TypeId;

use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};

use super::dyn_bytes::is_raw_alloc_producer_shim;
use super::prov::{is_intercepted_tier_a_call, is_single_field_wrapper, FnProvInfo};
use crate::analysis::heap::{item_std_op, ReachOutcome};

const MAX_FIELD_DEPTH: usize = 4;
const MAX_WORKLIST_STATES: usize = 4096;

struct VecFromRawSeedAuditor<'a, F, E> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    direct_callers: &'a BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>>,
    fn_indices: &'a mut BTreeMap<JsName, FnBackwardIndex>,
    is_external: &'a E,
    visited: BTreeSet<(JsName, ValueId, Vec<u32>)>,
    queue: VecDeque<(JsName, ValueId, Vec<u32>)>,
}

impl<'a, F, E> VecFromRawSeedAuditor<'a, F, E>
where
    F: std::borrow::Borrow<Func>,
    E: Fn(&JsName) -> bool,
{
    fn push_state(&mut self, next_fn: JsName, next_val: ValueId, next_path: Vec<u32>) {
        let key = (next_fn, next_val, next_path);
        if self.visited.insert(key.clone()) {
            self.queue.push_back(key);
        }
    }

    fn audit(&mut self, seed_fn: JsName, seed_ptr: ValueId) -> Result<(), String> {
        self.push_state(seed_fn, seed_ptr, Vec::new());
        let mut steps = 0usize;
        while let Some((fname, val, fpath)) = self.queue.pop_front() {
            steps += 1;
            if steps > MAX_WORKLIST_STATES {
                return Err(format!("{fname}: backward audit exceeded state limit"));
            }
            let (Some(info), Some(Ok(func)), Some(interns)) = (
                self.prov_info_map.get(&fname),
                self.funcs.get(&fname),
                self.table.get(&fname).and_then(|i| i.jir.interns()),
            ) else {
                return Err(format!("{fname}: missing JIR body during backward audit"));
            };
            let func: &Func = func.borrow();
            let types = &interns.types;
            if fpath.is_empty() && func.ty(val).is_some_and(|t| types.is_zst(t)) {
                continue;
            }
            let def_site = {
                let idx_entry = self
                    .fn_indices
                    .entry(fname.clone())
                    .or_insert_with(|| FnBackwardIndex::build(func, info, interns));
                let Some(site) = idx_entry.defs.get(val.0 as usize).copied().flatten() else {
                    return Err(format!("{fname}: undefined value v{}", val.0));
                };
                site
            };
            match def_site {
                ValDefSite::Param(p_idx) => self.step_param(&fname, p_idx, &fpath)?,
                ValDefSite::BlockParam(target_b, p_idx) => {
                    self.step_block_param(&fname, func, info, target_b, p_idx, &fpath)?;
                }
                ValDefSite::Op(b_id, op_idx) => {
                    let Some(op) = func.blocks.get(b_id).and_then(|b| b.op(op_idx)) else {
                        return Err(format!("{fname}: missing op {op_idx}"));
                    };
                    self.step_op(fname, func, interns, info, op, fpath)?;
                }
            }
        }
        Ok(())
    }

    fn step_param(&mut self, fname: &JsName, p_idx: usize, fpath: &[u32]) -> Result<(), String> {
        if (self.is_external)(fname) {
            return Err(format!("{fname}: param {p_idx} on external/addr-taken fn"));
        }
        let Some(callers) = self.direct_callers.get(fname) else {
            return Err(format!("{fname}: param {p_idx} has no direct callers"));
        };
        for (caller_name, caller_args) in callers {
            let Some(&arg) = caller_args.get(p_idx) else {
                return Err(format!(
                    "{caller_name}: missing arg {p_idx} calling `{fname}`"
                ));
            };
            self.push_state(caller_name.clone(), arg, fpath.to_vec());
        }
        Ok(())
    }

    fn step_block_param(
        &mut self,
        fname: &JsName,
        func: &Func,
        info: &FnProvInfo,
        target_b: RBlockId,
        p_idx: usize,
        fpath: &[u32],
    ) -> Result<(), String> {
        let mut found_pred = false;
        for &pred_b in &info.rpo_blocks {
            let Some(pblock) = func.blocks.get(pred_b) else {
                continue;
            };
            for (edge_target, edge_args) in pblock.term.edges() {
                if edge_target == target_b {
                    found_pred = true;
                    let Some(&arg) = edge_args.get(p_idx) else {
                        return Err(format!("{fname}: missing block param arg {p_idx}"));
                    };
                    self.push_state(fname.clone(), arg, fpath.to_vec());
                }
            }
        }
        if !found_pred {
            return Err(format!(
                "{fname}: block param with no reachable predecessor"
            ));
        }
        Ok(())
    }

    fn push_cell_writes(
        &mut self,
        fname: &JsName,
        info: &FnProvInfo,
        ci: usize,
        fpath: &[u32],
        label: &str,
    ) -> Result<(), String> {
        let (swapped, writes) = {
            let idx_entry = &self.fn_indices[fname];
            (
                idx_entry.cell_swapped[ci],
                idx_entry.cell_writes[ci].clone(),
            )
        };
        if info.cell_addr_escaped[ci] || swapped {
            return Err(format!("{fname}: {label} of escaped/swapped cell c{ci}"));
        }
        if writes.is_empty() {
            return Err(format!("{fname}: {label} of unwritten cell c{ci}"));
        }
        for wv in writes {
            self.push_state(fname.clone(), wv, fpath.to_vec());
        }
        Ok(())
    }

    fn step_op(
        &mut self,
        fname: JsName,
        func: &Func,
        interns: &Interns,
        info: &FnProvInfo,
        op: &Op,
        mut fpath: Vec<u32>,
    ) -> Result<(), String> {
        let types = &interns.types;
        match &op.kind {
            OpKind::Const(_) => Ok(()),
            OpKind::Copy(v) | OpKind::Move(v) => {
                self.push_state(fname, *v, fpath);
                Ok(())
            }
            OpKind::Cast { kind, v, from, to } => {
                if !matches!(
                    kind,
                    CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype
                ) {
                    return Err(format!("{fname}: unsupported op producing ptr"));
                }
                if fpath.is_empty()
                    || types.peeled(*from) == types.peeled(*to)
                    || (is_single_field_wrapper(types, *from)
                        && is_single_field_wrapper(types, *to))
                {
                    self.push_state(fname, *v, fpath);
                    Ok(())
                } else {
                    Err(format!(
                        "{fname}: cast with non-empty field path ({:?})",
                        op.kind
                    ))
                }
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset && fpath.is_empty() {
                    self.push_state(fname, *l, fpath);
                    Ok(())
                } else {
                    Err(format!("{fname}: unsupported op producing ptr"))
                }
            }
            OpKind::SliceView { ptr, .. } => {
                if fpath.is_empty() {
                    self.push_state(fname, *ptr, fpath);
                    Ok(())
                } else {
                    Err(format!("{fname}: unsupported op producing ptr"))
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                if !fpath.is_empty() {
                    return Err(format!("{fname}: unsupported op producing ptr"));
                }
                if matches!(
                    interns.str(*name),
                    Some("offset" | "arith_offset" | "ptr_mask")
                ) {
                    let Some(&p) = args.first() else {
                        return Err(format!("{fname}: pointer intrinsic missing arg"));
                    };
                    self.push_state(fname, p, fpath);
                    Ok(())
                } else {
                    Err(format!(
                        "{fname}: unsupported intrinsic `{}`",
                        interns.str(*name).unwrap_or("?")
                    ))
                }
            }
            OpKind::Field { base, field, .. } => {
                if fpath.len() >= MAX_FIELD_DEPTH {
                    return Err(format!("{fname}: field path depth limit exceeded"));
                }
                fpath.push(*field);
                self.push_state(fname, *base, fpath);
                Ok(())
            }
            OpKind::Aggregate { ty, fields, .. } => {
                if let Some(f_idx) = fpath.pop() {
                    let Some(&fv) = fields.get(f_idx as usize) else {
                        return Err(format!("{fname}: aggregate missing field {f_idx}"));
                    };
                    self.push_state(fname, fv, fpath);
                    Ok(())
                } else if is_single_field_wrapper(types, *ty) {
                    let mut non_zst = fields
                        .iter()
                        .copied()
                        .filter(|f| func.ty(*f).is_none_or(|t| !types.is_zst(t)));
                    let Some(only) = non_zst.next() else {
                        return Ok(());
                    };
                    if non_zst.next().is_some() {
                        return Err(format!(
                            "{fname}: multi-non-zst aggregate with empty field path"
                        ));
                    }
                    self.push_state(fname, only, fpath);
                    Ok(())
                } else {
                    Err(format!("{fname}: aggregate with empty field path"))
                }
            }
            OpKind::SetField { base, field, v, .. } => {
                if fpath.last() == Some(field) {
                    fpath.pop();
                    self.push_state(fname, *v, fpath);
                    Ok(())
                } else if !fpath.is_empty() {
                    self.push_state(fname, *base, fpath);
                    Ok(())
                } else if func
                    .ty(*base)
                    .is_some_and(|bt| is_single_field_wrapper(types, bt))
                {
                    self.push_state(fname, *v, fpath);
                    Ok(())
                } else {
                    Err(format!("{fname}: SetField with empty field path"))
                }
            }
            OpKind::CellLoad(c) => {
                self.push_cell_writes(&fname, info, c.0 as usize, &fpath, "load")
            }
            OpKind::Deref(ptr) => {
                if let Some(c) = info.cell_alias[ptr.0 as usize] {
                    self.push_cell_writes(&fname, info, c.0 as usize, &fpath, "deref")
                } else if let Some(v) = info.val_alias[ptr.0 as usize] {
                    if info.val_addr_escaped[v.0 as usize] {
                        return Err(format!("{fname}: deref of escaped value v{}", v.0));
                    }
                    self.push_state(fname, v, fpath);
                    Ok(())
                } else {
                    Err(format!("{fname}: deref of non-local pointer"))
                }
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                self.step_borrow_or_raw_view(fname, info, root, path, &fpath)
            }
            OpKind::Call {
                callee, semantic, ..
            } => self.step_call(&fname, interns, callee, semantic, &fpath),
            // Fail closed on any other op producing a pointer for `Vec::from_raw_parts`.
            OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => Err(format!("{fname}: unsupported op producing ptr")),
        }
    }

    fn step_borrow_or_raw_view(
        &mut self,
        fname: JsName,
        info: &FnProvInfo,
        root: &Root,
        path: &[Proj],
        fpath: &[u32],
    ) -> Result<(), String> {
        if !fpath.is_empty() {
            return Err(format!("{fname}: unsupported op producing ptr"));
        }
        // Handle `&raw mut **box_val` / `&(*ptr)[..]` where `path` has a single `Proj::Deref`,
        // preceded only by `Proj::Field` projections (e.g. `ManuallyDrop<Box<[T]>>`), and
        // followed only by slice/index projections.
        let Some(deref_pos) = path.iter().position(|p| matches!(p, Proj::Deref)) else {
            return Err(format!("{fname}: local stack view without Deref"));
        };
        let before_ok = path[..deref_pos]
            .iter()
            .all(|p| matches!(p, Proj::Field { .. }));
        let after_ok = path[deref_pos + 1..].iter().all(|p| {
            matches!(
                p,
                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }
            )
        });
        if !before_ok || !after_ok || deref_pos > MAX_FIELD_DEPTH {
            return Err(format!("{fname}: complex view projection path"));
        }
        let mut next_path: Vec<u32> = Vec::with_capacity(deref_pos);
        for p in path[..deref_pos].iter().rev() {
            if let Proj::Field { field, .. } = p {
                next_path.push(*field);
            }
        }
        match root {
            Root::Value(rv) => {
                if info.val_addr_escaped[rv.0 as usize] {
                    return Err(format!("{fname}: view deref of escaped value v{}", rv.0));
                }
                self.push_state(fname, *rv, next_path);
                Ok(())
            }
            Root::Cell(c) => {
                self.push_cell_writes(&fname, info, c.0 as usize, &next_path, "view deref")
            }
        }
    }

    fn step_call(
        &mut self,
        fname: &JsName,
        interns: &Interns,
        callee: &RCallee,
        semantic: &CallSemantic,
        fpath: &[u32],
    ) -> Result<(), String> {
        let std_op = if let CallSemantic::Standard(sop) = semantic {
            Some(*sop)
        } else if let RCallee::Direct { link_name, .. } = callee {
            item_std_op(interns.str(*link_name).and_then(|s| self.table.get(s)))
        } else {
            None
        };
        if std_op.is_some_and(|sop| is_tier_a_ptr_producer(sop, self.policy)) {
            return Ok(());
        }
        let RCallee::Direct { link_name, .. } = callee else {
            return Err(format!("{fname}: non-direct call produces ptr"));
        };
        let Some(cname) = interns.str(*link_name) else {
            return Err(format!("{fname}: missing callee link name"));
        };
        if is_raw_alloc_producer_shim(cname) {
            return Err(format!("{fname}: reaches raw alloc `{cname}`"));
        }
        let cjs = JsName::new(cname.to_owned());
        let (Some(cinfo), Some(Ok(cfunc))) = (self.prov_info_map.get(&cjs), self.funcs.get(&cjs))
        else {
            return Err(format!("{fname}: opaque callee `{cname}`"));
        };
        let cfunc: &Func = cfunc.borrow();
        for &cb_id in &cinfo.rpo_blocks {
            let Some(cblock) = cfunc.blocks.get(cb_id) else {
                continue;
            };
            if let RTerm::Return(Some(ret_v)) = &cblock.term {
                self.push_state(cjs.clone(), *ret_v, fpath.to_vec());
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn is_tier_a_ptr_producer(op: StandardOperation, policy: InterceptedOpPolicy) -> bool {
    use StandardOperation as S;
    match op {
        S::TypedAlloc | S::TypedRealloc | S::BoxNew => policy.typed_heap(),
        S::RcAllocSlice | S::ArcAllocSlice => policy.rc_alloc_slice(),
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecIntoBoxedSlice => policy.native_vec(),
        S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat => policy.native_string(),
        // All other standard operations do not directly produce a Tier-A heap buffer pointer.
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecAppend
        | S::CellSwap
        | S::SliceCopyFromSlice
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
        | S::NativeRcNew
        | S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcTryTake
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
        | S::NativeRcFromStr
        | S::NativeRcFromString
        | S::NativeRcAsPtr
        | S::NativeRcIntoRaw
        | S::NativeRcFromRaw
        | S::NativeRcIncStrong
        | S::NativeRcDecStrong
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcNewCyclicInit
        | S::NativeRcDowncastUnchecked
        | S::NativeWeakNew
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount
        | S::NativeWeakPtrEq
        | S::NativeWeakAsPtr
        | S::NativeWeakIntoRaw
        | S::NativeWeakFromRaw
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedDealloc
        | S::TypedDeallocRaw
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeVecCapacity
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::RcPtrEq
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => false,
    }
}

#[derive(Clone, Copy)]
enum ValDefSite {
    Param(usize),
    BlockParam(RBlockId, usize),
    Op(RBlockId, usize),
}

struct FnBackwardIndex {
    defs: Vec<Option<ValDefSite>>,
    cell_writes: Vec<Vec<ValueId>>,
    cell_swapped: Vec<bool>,
}

impl FnBackwardIndex {
    fn build(func: &Func, info: &FnProvInfo, interns: &Interns) -> Self {
        let mut defs = vec![None; func.values.len()];
        for (idx, &p) in func.params().iter().enumerate() {
            defs[p.0 as usize] = Some(ValDefSite::Param(idx));
        }
        let mut cell_writes = vec![Vec::new(); func.cells.len()];
        let mut cell_swapped = vec![false; func.cells.len()];
        for &b_id in &info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for (p_idx, &bp) in block.params.iter().enumerate() {
                if defs[bp.0 as usize].is_none() {
                    defs[bp.0 as usize] = Some(ValDefSite::BlockParam(b_id, p_idx));
                }
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res.0 as usize] = Some(ValDefSite::Op(b_id, op_idx));
                }
                if let OpKind::CellStore { cell, v } = &op.kind {
                    cell_writes[cell.0 as usize].push(*v);
                } else if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    if let Some(c) = info.cell_alias[ptr.0 as usize] {
                        cell_writes[c.0 as usize].push(*v);
                    }
                } else if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                    if interns.str(*name) == Some("typed_swap_nonoverlapping") && args.len() >= 2 {
                        if let Some(c) = info.cell_alias[args[0].0 as usize] {
                            cell_swapped[c.0 as usize] = true;
                        }
                        if let Some(c) = info.cell_alias[args[1].0 as usize] {
                            cell_swapped[c.0 as usize] = true;
                        }
                    }
                }
            }
        }
        Self {
            defs,
            cell_writes,
            cell_swapped,
        }
    }
}

pub(super) enum VecFromRawAudit {
    AllClean,
    DisqualifiedTypes {
        types: BTreeSet<TypeId>,
        reason: String,
    },
    DisqualifyAll(String),
}

/// Fail-closed backward origin verifier proving per `Vec<T, Global>` type whether every reachable
/// `Vec::from_raw_parts` (`StandardOperation::NativeVecFromRawParts`) receives a pointer
/// originating strictly from Tier-A heap allocations (`BoxNew` / `TypedAlloc` / `TypedRealloc` /
/// `NativeVec*` / `NativeStr*`) or compile-time `Const`/dangling pointers — never from raw
/// `__rust_alloc` / World-2 blocks.
pub(super) fn verify_vec_from_raw_parts_tier_a_only<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    policy: InterceptedOpPolicy,
    reach: &ReachOutcome,
    prov_info_map: &BTreeMap<JsName, FnProvInfo>,
    is_external: &impl Fn(&JsName) -> bool,
) -> VecFromRawAudit {
    // 1. Collect all reachable `NativeVecFromRawParts` pointer arguments AND build direct-caller map.
    let mut seeds: Vec<(JsName, ValueId, Option<TypeId>)> = Vec::new();
    let mut direct_callers: BTreeMap<JsName, Vec<(JsName, Vec<ValueId>)>> = BTreeMap::new();

    for name in &reach.reachable_non_rc_jir {
        let (Some(info), Some(Ok(func)), Some(interns)) = (
            prov_info_map.get(name),
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let func: &Func = func.borrow();
        let types = &interns.types;
        for &b_id in &info.rpo_blocks {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let std_op = if let CallSemantic::Standard(sop) = semantic {
                    Some(*sop)
                } else if let RCallee::Direct { link_name, .. } = callee {
                    item_std_op(interns.str(*link_name).and_then(|s| table.get(s)))
                } else {
                    None
                };
                if std_op == Some(StandardOperation::NativeVecFromRawParts) {
                    let Some(&ptr_arg) = args.first() else {
                        return VecFromRawAudit::DisqualifyAll(format!(
                            "{name}: NativeVecFromRawParts missing ptr arg"
                        ));
                    };
                    let ret_vec_ty = op
                        .result
                        .and_then(|r| func.ty(r))
                        .filter(|&ty| {
                            crate::analysis::heap::containers::is_global_vec_ty(types, ty)
                        })
                        .map(|ty| types.peeled(ty));
                    seeds.push((name.clone(), ptr_arg, ret_vec_ty));
                    continue;
                }
                if is_intercepted_tier_a_call(semantic, callee, interns, table, policy) {
                    continue;
                }
                if let RCallee::Direct { link_name, .. } = callee {
                    if let Some(cname) = interns.str(*link_name) {
                        direct_callers
                            .entry(JsName::new(cname.to_owned()))
                            .or_default()
                            .push((name.clone(), args.clone()));
                    }
                }
            }
        }
    }

    if seeds.is_empty() {
        return VecFromRawAudit::DisqualifyAll(
            "native_vec_from_raw_parts_reachable set without JIR call site".to_owned(),
        );
    }

    let mut fn_indices: BTreeMap<JsName, FnBackwardIndex> = BTreeMap::new();
    let mut disqualified_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut first_reason: Option<String> = None;

    for (seed_fn, seed_ptr, ret_vec_ty) in seeds {
        let mut auditor = VecFromRawSeedAuditor {
            table,
            funcs,
            policy,
            prov_info_map,
            direct_callers: &direct_callers,
            fn_indices: &mut fn_indices,
            is_external,
            visited: BTreeSet::new(),
            queue: VecDeque::new(),
        };
        if let Err(err) = auditor.audit(seed_fn, seed_ptr) {
            if let Some(vty) = ret_vec_ty {
                disqualified_types.insert(vty);
                if first_reason.is_none() {
                    first_reason = Some(err);
                }
            } else {
                return VecFromRawAudit::DisqualifyAll(err);
            }
        }
    }

    if disqualified_types.is_empty() {
        VecFromRawAudit::AllClean
    } else {
        VecFromRawAudit::DisqualifiedTypes {
            types: disqualified_types,
            reason: first_reason.unwrap_or_default(),
        }
    }
}
