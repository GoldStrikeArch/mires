//! Whole-program wide-byte-view reachability analysis (`MIRES-008` lazy-proxy recovery).
//!
//! Computes two conservative whole-program facts over reachable functions:
//!
//! 1. [`ByteViewPlan::raw_byte_derefs`]: whether a program can ever reach a byte dereference or
//!    byte memory op through a pre-retype plain `raw` allocation array (`block.typed !== undefined`,
//!    `raw.length === 0`) or an escaping non-scalar scaled pointer (`p.sc !== undefined`).
//!    When `false`, the JIR lowerer keeps every 1-byte dereference inline (`p.buf[p.off]`) and
//!    omits `__rt._bv_enable`.
//! 2. [`ByteViewPlan::elide_scale_scalar`]: when `raw_byte_derefs` is `false` and every wider
//!    scalar -> `u8`/`i8` cast (`scale_scalar`) in reachable functions only flows into stdlib
//!    container plumbing (`Vec`/`RawVec`/`Box`/`IntoIter`/`dealloc`/`realloc`/`unscale_scalar`)
//!    or same-type whole-element integer/char equality checks (`compare_bytes(a, b, n) == 0` /
//!    `!= 0`), the JIR lowerer can emit Proxy-free `__rt.scale(p, size)` instead of
//!    `__rt.scale_scalar(p, size, kind)`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::OnceLock;

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, Body, CastKind, ConstTree, DefinitionId, DropGlue, UnaryOp,
};
use rcgjs_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::reach::{self, ReachPolicy};
use crate::analysis::std_index::{
    adt_short_name, visit_const_tree_refs, ConstTreeRef, StdCrateIndex,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// Exhaustive algebraic whole-program lowering policy for lazy byte views (`MIRES-008`).
///
/// Makes the illegal `(raw_byte_derefs: true, elide_scale_scalar: true)` combination
/// unrepresentable by construction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ByteViewPlan {
    /// Neither raw byte dereferences nor escaping scalar byte views: 1-byte derefs stay inline
    /// and non-escaping `scale_scalar` casts lower to Proxy-free `__rt.scale`.
    ProxyFreeElideScalar,
    /// No raw byte dereferences, but scalar byte views are present: 1-byte derefs stay inline
    /// while `scale_scalar` casts retain typed byte-view proxies.
    #[default]
    DirectInline,
    /// Raw byte dereferences or non-scalar byte views exist: emit
    /// `__rt.read_byte*`/`__rt.write_byte*` and retain `__rt._bv_enable`.
    RawByteDerefs,
}

/// Alias kept for callers that spell [`ByteViewPlan`] as `ByteViewMode`.
pub type ByteViewMode = ByteViewPlan;

impl ByteViewPlan {
    /// Neither raw byte dereferences nor escaping scalar byte views.
    #[allow(
        dead_code,
        reason = "ergonomic constructor for ByteViewPlan::ProxyFreeElideScalar used by tests and external callers"
    )]
    pub const fn proxy_free_elide_scalar() -> Self {
        Self::ProxyFreeElideScalar
    }

    /// Direct inline 1-byte derefs with typed scalar byte-view proxies retained.
    #[allow(
        dead_code,
        reason = "ergonomic constructor for ByteViewPlan::DirectInline used by tests and external callers"
    )]
    pub const fn direct_inline() -> Self {
        Self::DirectInline
    }

    /// Full raw byte dereference helpers and `__rt._bv_enable` retained.
    #[allow(
        dead_code,
        reason = "ergonomic constructor for ByteViewPlan::RawByteDerefs"
    )]
    pub const fn raw_byte_derefs_plan() -> Self {
        Self::RawByteDerefs
    }

    /// Returns `true` when 1-byte dereferences must route through `__rt.read_byte*`/`write_byte*`
    /// and `__rt._bv_enable` must be retained.
    pub const fn raw_byte_derefs(self) -> bool {
        matches!(self, Self::RawByteDerefs)
    }

    /// Returns `true` when non-escaping `scale_scalar` casts can be replaced with Proxy-free
    /// `__rt.scale` (implies `!self.raw_byte_derefs()`).
    pub const fn elide_scale_scalar(self) -> bool {
        matches!(self, Self::ProxyFreeElideScalar)
    }

    /// Alias for [`Self::elide_scale_scalar`].
    #[allow(
        dead_code,
        reason = "ergonomic alias matching ByteViewPlan's proxy-elision terminology"
    )]
    pub const fn elide_scalar_proxies(self) -> bool {
        self.elide_scale_scalar()
    }

    /// Returns `true` when neither raw byte dereferences nor scalar byte-view proxies are needed.
    #[allow(
        dead_code,
        reason = "algebraic predicate for proxy-free ByteViewPlan mode"
    )]
    pub const fn proxy_free(self) -> bool {
        matches!(self, Self::ProxyFreeElideScalar)
    }

    /// Builds a [`ByteViewPlan`] from a [`ByteViewMode`] (identity).
    #[allow(
        dead_code,
        reason = "identity compatibility helper for ByteViewMode callers"
    )]
    pub const fn from_mode(mode: ByteViewMode) -> Self {
        mode
    }

    /// Projects this plan onto its exhaustive algebraic [`ByteViewMode`] (identity).
    pub const fn mode(self) -> ByteViewMode {
        self
    }
}

/// Direction of a local-scalar byte reinterpretation via `copy_nonoverlapping` (e.g.
/// `encoding_rs`'s `u16::from_le_bytes` / `u32::to_le_bytes` and `zmij`'s prefix `u64` store).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LocalScalarByteCopyKind {
    /// `copy_nonoverlapping(src_bytes, &mut local_scalar as *mut u8, width)`
    LoadFromBytes,
    /// `copy_nonoverlapping(&local_scalar as *const u8, dst_bytes, copy_count)` (`1 <= copy_count <= width`)
    StoreToBytes,
}

/// Verified non-escaping local-scalar `from_le_bytes` / `to_le_bytes` `copy_nonoverlapping` site.
///
/// Lowered inline by `ptr.rs` + `intrinsics.rs` to direct little-endian bitwise loads/stores
/// without `__rt.scale_scalar` or `__rt.copy_nonoverlapping`, and excluded from
/// `scalar_byte_views`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LocalScalarByteCopy {
    pub(crate) cast_val: ValueId,
    pub(crate) cell: CellId,
    pub(crate) copy_block: RBlockId,
    pub(crate) kind: LocalScalarByteCopyKind,
    pub(crate) bits: u32,
    pub(crate) signed: bool,
    pub(crate) width: u64,
    pub(crate) copy_count: u64,
}

/// Bit/byte width of a wide scalar integer (`16 | 32 | 64 | 128`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WideIntWidth {
    W16,
    W32,
    W64,
    W128,
}

impl WideIntWidth {
    const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            16 => Some(Self::W16),
            32 => Some(Self::W32),
            64 => Some(Self::W64),
            128 => Some(Self::W128),
            _ => None,
        }
    }

    const fn bits(self) -> u32 {
        match self {
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 => 64,
            Self::W128 => 128,
        }
    }

    const fn byte_size(self) -> u64 {
        (self.bits() / 8) as u64
    }
}

/// Scalar element identity for a non-float `scale_scalar` cast.
///
/// Makes contradictory `(is_char: true, bits: 16, signed: true)` states and redundant
/// `(bits, size)` drift unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScalarOrigin {
    Char,
    Int { width: WideIntWidth, signed: bool },
}

impl ScalarOrigin {
    const fn byte_size(self) -> u64 {
        match self {
            Self::Char => 4,
            Self::Int { width, .. } => width.byte_size(),
        }
    }
}

/// Byte-view hazards discovered in one function (or accumulated across the program).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ByteViewHazard {
    raw_byte_derefs: bool,
    scalar_byte_views: bool,
}

impl ByteViewHazard {
    fn merge(&mut self, other: Self) {
        self.raw_byte_derefs |= other.raw_byte_derefs;
        self.scalar_byte_views |= other.scalar_byte_views;
    }

    fn record_cast(&mut self, kind: CastHazardKind) {
        match kind {
            CastHazardKind::RawByteDeref => self.raw_byte_derefs = true,
            CastHazardKind::ScalarByteView => self.scalar_byte_views = true,
        }
    }

    fn into_plan(self) -> ByteViewPlan {
        if self.raw_byte_derefs {
            ByteViewPlan::RawByteDerefs
        } else if self.scalar_byte_views {
            ByteViewPlan::DirectInline
        } else {
            ByteViewPlan::ProxyFreeElideScalar
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CastHazardKind {
    RawByteDeref,
    ScalarByteView,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CastHazard {
    kind: CastHazardKind,
    reason: &'static str,
}

/// Classification of a wide scalar type that lowers to `scale_scalar`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScalarView {
    IntOrChar(ScalarOrigin),
    Float,
}

impl ScalarView {
    fn int_or_char(self) -> Option<ScalarOrigin> {
        match self {
            Self::IntOrChar(origin) => Some(origin),
            Self::Float => None,
        }
    }
}

fn bv_debug_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RCGJS_BV_DEBUG").is_some())
}

/// Computes the conservative whole-program [`ByteViewPlan`] over items reachable from program roots.
pub fn analyze_reachable<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> ByteViewPlan {
    let std_crate_ids = collect_std_crate_ids(table);
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);
    let debug = bv_debug_enabled();
    let mut hazards = ByteViewHazard::default();

    for name in &reachable_items {
        if native_bodies.contains_key(name) {
            continue;
        }
        if table
            .get(name)
            .is_some_and(|item| reach::is_host_delegated_body(item, true))
        {
            continue;
        }
        let Some(entry) = funcs.get(name) else {
            continue;
        };
        let Ok(func) = entry else {
            if debug {
                eprintln!("[bv] declined func: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(item) = table.get(name) else {
            if debug {
                eprintln!("[bv] missing item: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(interns) = item.jir.interns() else {
            if debug {
                eprintln!("[bv] missing interns: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let fn_hazards = analyze_func(item, func.borrow(), interns, table, &std_crate_ids, debug);
        hazards.merge(fn_hazards);
        if hazards.raw_byte_derefs && !debug {
            return ByteViewPlan::RawByteDerefs;
        }
    }

    hazards.into_plan()
}

/// Collects the unforgeable `DefinitionId::crate_id` values belonging to `core` and `alloc`.
pub(crate) fn collect_std_crate_ids(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<u64> {
    StdCrateIndex::discover(table).core_and_alloc
}

fn collect_const_refs<'a>(c: &ConstTree, interns: &'a Interns, out: &mut BTreeSet<&'a str>) {
    let _ = visit_const_tree_refs(c, &mut |r| {
        let str_id = match r {
            ConstTreeRef::Global(target) => target.link_name(),
            ConstTreeRef::StaticAccess(stat) => Some(stat.link_name),
            ConstTreeRef::Vtable(vtable) => Some(vtable),
        };
        if let Some(s) = str_id.and_then(|id| interns.str(id)) {
            out.insert(s);
        }
        ControlFlow::<()>::Continue(())
    });
}

/// Builds `(concrete, principal) -> &JsName` for every [`Body::Vtable`] item in `table`.
pub(crate) fn build_vtable_ref_map(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeMap<(TypeId, Option<DefinitionId>), &JsName> {
    let mut map = BTreeMap::new();
    for (name, item) in table {
        if let Some(vtable) = item.jir.body().and_then(Body::as_vtable) {
            map.insert((vtable.concrete, vtable.trait_ref), name);
        }
    }
    map
}

/// Resolves vtable items referenced by a `CastKind::PointerCoercion` from `src_ty` to `dst_ty`,
/// mirroring `lower::js::rvalue::coerce_unsized` + `lockstep_tails` (direct `&T -> &dyn`,
/// multi-level DST struct/tuple tails, and `CoerceUnsized` wrappers such as `Box`/`Rc`/`Pin`).
pub(crate) fn collect_unsize_vtables_with<'a, F>(
    ty_table: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    lookup: &mut F,
    out: &mut BTreeSet<&'a str>,
    depth: u32,
) where
    F: FnMut(TypeId, Option<DefinitionId>) -> Option<&'a str>,
{
    if depth >= 8 || src_ty == dst_ty {
        return;
    }
    let check_pointee =
        |concrete: TypeId, target: TypeId, lookup: &mut F, out: &mut BTreeSet<&'a str>| {
            let dst_peeled = ty_table.peeled(target);
            if let Some(TypeKind::Dynamic { principal, .. }) =
                ty_table.get(dst_peeled).map(|d| &d.kind)
            {
                let conc_peeled = ty_table.peeled(concrete);
                for conc in [concrete, conc_peeled] {
                    if let Some(vname) = lookup(conc, *principal) {
                        out.insert(vname);
                    }
                }
            }
        };
    if let (Some(src_pt), Some(dst_pt)) = (
        value::pointee_of(ty_table, src_ty),
        value::pointee_of(ty_table, dst_ty),
    ) {
        let (mut source, mut target) = (src_pt, dst_pt);
        for _ in 0..16 {
            check_pointee(source, target, lookup, out);
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (ty_table.get(a_id)?, ty_table.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => Some((fa.last()?.ty, fb.last()?.ty)),
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            if let Some((ns, nt)) = step_pair(source, target) {
                source = ns;
                target = nt;
                continue;
            }
            let (ps, pt) = (ty_table.peeled(source), ty_table.peeled(target));
            if let Some((ns, nt)) = step_pair(ps, pt) {
                source = ns;
                target = nt;
                continue;
            }
            break;
        }
        if let (Some(st), Some(dt)) = (ty_table.unsized_tail(src_pt), ty_table.unsized_tail(dst_pt))
        {
            check_pointee(st.ty, dt.ty, lookup, out);
        }
        return;
    }
    // `CoerceUnsized` wrapper structs (e.g. `Rc<T> -> Rc<dyn Trait>`, `Pin<P>`).
    let s_peeled = ty_table.peeled(src_ty);
    let d_peeled = ty_table.peeled(dst_ty);
    if let (Some(s_fields), Some(d_fields)) = (
        ty_table.struct_fields(s_peeled),
        ty_table.struct_fields(d_peeled),
    ) {
        if s_fields.len() == d_fields.len() {
            for (sf, df) in s_fields.iter().zip(d_fields.iter()) {
                if sf.ty != df.ty {
                    collect_unsize_vtables_with(ty_table, sf.ty, df.ty, lookup, out, depth + 1);
                }
            }
        }
    }
}

struct ByteViewReachPolicy<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &'a BTreeMap<JsName, NativeBody>,
    vtables: BTreeMap<(TypeId, Option<DefinitionId>), &'a JsName>,
}

impl<F: std::borrow::Borrow<Func>> ReachPolicy<JsName> for ByteViewReachPolicy<'_, F> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        if let Some(body) = self.native_bodies.get(name) {
            for ident in reach::native_body_idents(body) {
                if let Some((key, _)) = self.table.get_key_value(ident.as_str()) {
                    enqueue(key.clone());
                }
            }
            return;
        }
        let Some(item) = self.table.get(name) else {
            return;
        };
        if reach::is_host_delegated_body(item, true) {
            return;
        }
        if let (Some(Ok(func)), Some(interns)) = (self.funcs.get(name), item.jir.interns()) {
            let func: &Func = func.borrow();
            let reached = reachable_blocks(func, &interns.types);
            let mut reachable_refs: BTreeSet<&str> = BTreeSet::new();
            let mut has_closure_coercion = false;
            let mut has_host = false;

            for (block_id, block) in func.blocks.iter_enumerated() {
                if !reached.contains(&block_id) {
                    continue;
                }
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Call {
                            callee, semantic, ..
                        } => {
                            if semantic.is_host() {
                                has_host = true;
                            }
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    if let Some(s) = interns.str(*symbol) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                _ => {}
                            }
                        }
                        OpKind::Intrinsic {
                            name,
                            fallback,
                            args,
                            ..
                        } => {
                            let intr_name = interns.str(*name);
                            if intr_name == Some("const_eval_select") {
                                if let Some(rt_arg) = args.get(2) {
                                    let ty = func.values[*rt_arg].ty;
                                    if let Some(TypeKind::FnDef {
                                        instance: Some(d), ..
                                    }) = value::kind(&interns.types, interns.types.peeled(ty))
                                    {
                                        if let Some(s) = interns.str(d.link_name) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                            if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                                if let Some(d) = fallback {
                                    if let Some(s) = interns.str(d.link_name) {
                                        if item.refs.contains(s) {
                                            reachable_refs.insert(s);
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(s) = interns.str(target.link_name) {
                                reachable_refs.insert(s);
                            }
                        }
                        OpKind::Const(c) => {
                            collect_const_refs(c, interns, &mut reachable_refs);
                        }
                        OpKind::Cast { kind, from, to, .. } => {
                            match value::kind(&interns.types, interns.types.peeled(*from)) {
                                Some(TypeKind::FnDef {
                                    instance: Some(d), ..
                                }) => {
                                    if let Some(s) = interns.str(d.link_name) {
                                        reachable_refs.insert(s);
                                    }
                                }
                                Some(TypeKind::Closure { .. }) => {
                                    has_closure_coercion = true;
                                }
                                _ => {}
                            }
                            if *kind == CastKind::PointerCoercion {
                                collect_unsize_vtables_with(
                                    &interns.types,
                                    *from,
                                    *to,
                                    &mut |concrete, principal| {
                                        self.vtables.get(&(concrete, principal)).map(|n| n.as_str())
                                    },
                                    &mut reachable_refs,
                                    0,
                                );
                            }
                        }
                        OpKind::Host { .. } => {
                            has_host = true;
                        }
                        _ => {}
                    }
                }
            }

            // Always follow vtables, statics (non-func items), closure shims when a closure is
            // coerced in a reachable block, and all refs when a host op is reachable — without
            // resurrecting dead direct calls already eliminated by JIR-opt or constant folding.
            for r in &item.refs {
                let s = r.as_str();
                if has_host
                    || s.starts_with("vtable$")
                    || !self.funcs.contains_key(r)
                    || (has_closure_coercion && s.contains("closure"))
                {
                    reachable_refs.insert(s);
                }
            }

            for r in reachable_refs {
                if let Some((key, _)) = self.table.get_key_value(r) {
                    enqueue(key.clone());
                }
            }
        } else {
            for r in &item.refs {
                if self.table.contains_key(r) {
                    enqueue(r.clone());
                }
            }
        }
    }
}

/// Intrinsics that `lower::js::intrinsics` unconditionally lowers natively in both dev and
/// optimized builds without ever emitting a call to their MIR `fallback` body (e.g.
/// `typed_swap_nonoverlapping` -> `typed_swap()`, whose dead libcore fallback is
/// `core::ptr::swap_nonoverlapping` -> `swap_nonoverlapping_bytes`).
fn intrinsic_never_uses_fallback(name: &str) -> bool {
    matches!(
        name,
        "typed_swap_nonoverlapping"
            | "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "write_bytes"
            | "volatile_set_memory"
            | "compare_bytes"
            | "raw_eq"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "aggregate_raw_ptr"
            | "slice_get_unchecked"
            | "transmute"
            | "transmute_unchecked"
    )
}

pub(crate) fn collect_reachable_items<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> BTreeSet<JsName> {
    let seeds = reach::root_seeds(table, extra_roots, false);
    let mut policy = ByteViewReachPolicy {
        table,
        funcs,
        native_bodies,
        vtables: build_vtable_ref_map(table),
    };
    reach::walk_reachable(seeds, &mut policy)
}

/// Computes the set of reachable blocks in `func`, folding constant `Switch` branches such as
/// `if T::IS_ZST` and `if size_of::<T>() > 32` so dead stdlib branches do not pollute analysis.
///
/// Only folds `UnaryOp::Not` on `bool` and comparison ops on `bool` / unsigned integers so
/// integer bitwise `!`, signed integer comparisons, and floating-point comparisons are never
/// mis-folded.
pub(crate) fn reachable_blocks(func: &Func, ty_table: &TypeTable) -> BTreeSet<RBlockId> {
    let mut consts: IndexVec<ValueId, Option<u128>> = IndexVec::from_elem(None, func.values.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    consts[res] = Some(*bits);
                }
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if let Some(c) = consts[*v] {
                        consts[res] = Some(c);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ty,
                } => {
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(*ty)),
                        Some(TypeKind::Bool)
                    ) {
                        if let Some(c) = consts[*v] {
                            if c <= 1 {
                                consts[res] = Some(1 - c);
                            }
                        }
                    }
                }
                OpKind::Binary { op: bop, l, r, ty } => {
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(*ty)),
                        Some(TypeKind::Bool | TypeKind::Integer { signed: false, .. })
                    ) {
                        if let (Some(lv), Some(rv)) = (consts[*l], consts[*r]) {
                            let folded = match bop {
                                BinaryOp::Eq => Some(u128::from(lv == rv)),
                                BinaryOp::Ne => Some(u128::from(lv != rv)),
                                BinaryOp::Lt => Some(u128::from(lv < rv)),
                                BinaryOp::Le => Some(u128::from(lv <= rv)),
                                BinaryOp::Gt => Some(u128::from(lv > rv)),
                                BinaryOp::Ge => Some(u128::from(lv >= rv)),
                                _ => None,
                            };
                            if let Some(c) = folded {
                                consts[res] = Some(c);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut reached = BTreeSet::new();
    if func.blocks.is_empty() {
        return reached;
    }
    let entry = RBlockId(0);
    let mut queue = VecDeque::new();
    reached.insert(entry);
    queue.push_back(entry);

    while let Some(bid) = queue.pop_front() {
        let Some(block) = func.blocks.get(bid) else {
            continue;
        };
        match &block.term {
            RTerm::Goto(target) => {
                if reached.insert(target.block) {
                    queue.push_back(target.block);
                }
            }
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let scrut_ty = func.values[*scrut].ty;
                let can_fold_switch = matches!(
                    value::kind(ty_table, ty_table.peeled(scrut_ty)),
                    Some(TypeKind::Bool | TypeKind::Integer { .. } | TypeKind::Char)
                );
                if can_fold_switch {
                    if let Some(c) = consts[*scrut] {
                        let target = cases
                            .iter()
                            .find(|case| case.value == c)
                            .map_or(default.block, |case| case.target.block);
                        if reached.insert(target) {
                            queue.push_back(target);
                        }
                        continue;
                    }
                }
                for case in cases {
                    if reached.insert(case.target.block) {
                        queue.push_back(case.target.block);
                    }
                }
                if reached.insert(default.block) {
                    queue.push_back(default.block);
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if reached.insert(normal.block) {
                    queue.push_back(normal.block);
                }
                if reached.insert(unwind.block) {
                    queue.push_back(unwind.block);
                }
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }
    reached
}

/// Collected candidate pointer-cast sites in one function that need escape analysis.
#[derive(Default)]
struct CastHits<'a> {
    unscale_uninit_casts: Vec<(ValueId, Option<ValueId>)>,
    non_scalar_scales: Vec<(ValueId, u64, TypeId)>,
    scalar_scales: Vec<(ValueId, u64, TypeId, ScalarView)>,
    direct_alloc_sites: Vec<(ValueId, DirectAllocKind, &'a [ValueId])>,
}

/// Kind of direct raw-allocator call outside `in_stdlib_alloc`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DirectAllocKind {
    Alloc,
    Realloc,
}

/// Per-function context for byte-view escape and alignment checks.
struct ByteViewFuncCx<'a> {
    item: &'a LinkItem,
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    items: &'a BTreeMap<JsName, LinkItem>,
    std_crate_ids: &'a BTreeSet<u64>,
    in_stdlib_alloc: bool,
    reached: BTreeSet<RBlockId>,
    def_map: IndexVec<ValueId, Option<&'a Op>>,
    uses: IndexVec<ValueId, Vec<UseSite<'a>>>,
    cell_reads: IndexVec<CellId, Vec<ValueId>>,
    cell_has_view: IndexVec<CellId, bool>,
    zero_consts: IndexVec<ValueId, bool>,
    u_consts: IndexVec<ValueId, Option<u128>>,
    scalar_origins: IndexVec<ValueId, Option<ScalarOrigin>>,
    debug: bool,
}

/// Computes the [`ByteViewHazard`] flags for a single function.
fn analyze_func(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    debug: bool,
) -> ByteViewHazard {
    let ty_table = &interns.types;
    let in_stdlib_alloc = is_stdlib_alloc_wrapper(item, std_crate_ids);
    let reached = reachable_blocks(func, ty_table);
    let ValueUses {
        uses,
        cell_reads,
        cell_has_view,
    } = collect_value_uses(func, &reached);
    let def_map = collect_def_map(func, &reached);
    let zero_consts = collect_zero_consts(func, &reached);
    let u_consts = collect_unsigned_consts(func, ty_table, &reached);

    let mut hazards = ByteViewHazard::default();
    let mut cast_hits = CastHits::default();
    let mut wide_rawvec_byte_ptrs: Vec<(ValueId, u64)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { .. } => {
                    if let Some(CastHazard { kind, reason }) =
                        classify_cast(ty_table, interns, in_stdlib_alloc, op, &mut cast_hits)
                    {
                        if debug {
                            eprintln!(
                                "[bv] {} ({}): {reason}",
                                item.name.as_str(),
                                item.debug_path
                            );
                        }
                        hazards.record_cast(kind);
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    if let Some(res) = op.result {
                        let res_ty = func.values[res].ty;
                        if is_byte_slice_or_str_ptr(ty_table, res_ty) {
                            let ptr_ty = func.values[*ptr].ty;
                            if ptr_pointee_is_wide_or_erased(ty_table, ptr_ty) {
                                if debug {
                                    eprintln!(
                                        "[bv] {} ({}): slice_view",
                                        item.name.as_str(),
                                        item.debug_path
                                    );
                                }
                                hazards.raw_byte_derefs = true;
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let intr = interns.str(*name).unwrap_or("");
                    if intr == "aggregate_raw_ptr" {
                        if let (Some(res), Some(data)) = (op.result, args.first()) {
                            let res_ty = func.values[res].ty;
                            if is_byte_ptr_or_slice_or_str(ty_table, res_ty) {
                                let data_ty = func.values[*data].ty;
                                if ptr_pointee_is_wide_or_erased(ty_table, data_ty) {
                                    if debug {
                                        eprintln!(
                                            "[bv] {} ({}): aggregate_raw_ptr",
                                            item.name.as_str(),
                                            item.debug_path
                                        );
                                    }
                                    hazards.raw_byte_derefs = true;
                                }
                            }
                        }
                    }
                }
                OpKind::Call { callee, args, .. } => {
                    if !in_stdlib_alloc {
                        if let Some(alloc_kind) = direct_alloc_callee_kind(callee, interns, items) {
                            if let Some(res) = op.result {
                                cast_hits.direct_alloc_sites.push((
                                    res,
                                    alloc_kind,
                                    args.as_slice(),
                                ));
                            } else {
                                if debug {
                                    eprintln!(
                                        "[bv] {} ({}): direct_alloc_no_result",
                                        item.name.as_str(),
                                        item.debug_path
                                    );
                                }
                                hazards.raw_byte_derefs = true;
                            }
                        }
                    }
                }
                OpKind::Field { base, .. } => {
                    if !in_stdlib_alloc {
                        if let Some(res) = op.result {
                            let base_ty = func.values[*base].ty;
                            let res_ty = func.values[res].ty;
                            if let Some(elem_size) = wide_vec_or_rawvec_elem_size(
                                ty_table,
                                interns,
                                base_ty,
                                std_crate_ids,
                            ) {
                                if is_byte_ptr_or_rawvec_inner(
                                    ty_table,
                                    interns,
                                    res_ty,
                                    std_crate_ids,
                                ) {
                                    wide_rawvec_byte_ptrs.push((res, elem_size));
                                }
                            }
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                    if !in_stdlib_alloc =>
                {
                    if let Some(res) = op.result {
                        let res_ty = func.values[res].ty;
                        if is_byte_ptr_or_rawvec_inner(ty_table, interns, res_ty, std_crate_ids) {
                            if let Some(elem_size) = root_wide_vec_elem_size(
                                func,
                                ty_table,
                                interns,
                                root,
                                path,
                                std_crate_ids,
                            ) {
                                wide_rawvec_byte_ptrs.push((res, elem_size));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let scalar_scale_origins: Vec<(ValueId, ScalarView)> = cast_hits
        .scalar_scales
        .iter()
        .map(|&(val, _, _, view)| (val, view))
        .collect();
    let scalar_origins = propagate_scalar_origins(func, &reached, ty_table, &scalar_scale_origins);

    let cx = ByteViewFuncCx {
        item,
        func,
        table: ty_table,
        interns,
        items,
        std_crate_ids,
        in_stdlib_alloc,
        reached,
        def_map,
        uses,
        cell_reads,
        cell_has_view,
        zero_consts,
        u_consts,
        scalar_origins,
        debug,
    };

    cx.check_escape_hazards(cast_hits, wide_rawvec_byte_ptrs, &mut hazards);
    hazards
}

impl<'a> ByteViewFuncCx<'a> {
    fn check_escape_hazards(
        &self,
        cast_hits: CastHits<'_>,
        wide_rawvec_byte_ptrs: Vec<(ValueId, u64)>,
        hazards: &mut ByteViewHazard,
    ) {
        for (res, alloc_kind, args) in cast_hits.direct_alloc_sites {
            if let Some(why) = self.direct_alloc_escapes(res, alloc_kind, args) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): direct_alloc ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.raw_byte_derefs = true;
            }
        }

        for (src, res) in cast_hits.unscale_uninit_casts {
            if !self.unscale_uninit_source_is_private(src, res) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): unscale_uninit_shared_or_escaped",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.raw_byte_derefs = true;
            }
        }

        for (val, elem_size, eff_from) in cast_hits.non_scalar_scales {
            if let Some(why) = self.scale_value_escapes(val, elem_size, eff_from, None) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): non_scalar_scale_escape ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.raw_byte_derefs = true;
            }
        }

        for (val, elem_size, eff_from, view) in cast_hits.scalar_scales {
            if let Some(why) =
                self.scale_value_escapes(val, elem_size, eff_from, view.int_or_char())
            {
                if view
                    .int_or_char()
                    .is_some_and(|orig| self.classify_local_scalar_byte_copy(val, orig).is_some())
                {
                    continue;
                }
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): scalar_scale_escape ({why})",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.scalar_byte_views = true;
            }
        }

        for (val, elem_size) in wide_rawvec_byte_ptrs {
            if self.rawvec_byte_ptr_escapes(val, elem_size) {
                if self.debug {
                    eprintln!(
                        "[bv] {} ({}): rawvec_byte_ptr_escape",
                        self.item.name.as_str(),
                        self.item.debug_path
                    );
                }
                hazards.raw_byte_derefs = true;
            }
        }
    }

    /// Checks whether an `unscale_uninit` cast's source pointer comes from a function-local cell
    /// (`OpKind::CellAlloc`) that is NEVER observed as bytes or escaped outside `unscale_uninit`
    /// casts (e.g., `core::slice::sort`'s local `MaybeUninit<[u8; N]>` scratch buffer).
    fn unscale_uninit_source_is_private(&self, src: ValueId, cast_res: Option<ValueId>) -> bool {
        let Some(cell) = self.trace_to_local_cell(src) else {
            return false;
        };
        // Ensure `cell` is never written to via `CellStore` with a foreign value or read/borrowed
        // for anything other than feeding an `unscale_uninit` cast (or `Drop` of `MaybeUninit`).
        let mut visited = BTreeSet::new();
        let mut queue: Vec<ValueId> = self.cell_reads[cell].clone();
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return | UseSite::OtherTerm => return false,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::Cast { .. } if op.result == cast_res => {
                            // The `unscale_uninit` cast itself.
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            ..
                        } => {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. }
                            if !path.iter().any(|p| matches!(p, Proj::Deref)) =>
                        {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    },
                }
            }
        }
        true
    }

    fn trace_to_local_cell(&self, start: ValueId) -> Option<CellId> {
        let mut cur = start;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            let op = self.def_map[cur]?;
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } if !path.iter().any(|p| matches!(p, Proj::Deref)) => {
                    // Verify `cell` is locally allocated via `CellAlloc` (not a parameter cell).
                    let is_local_alloc = self.func.blocks.iter_enumerated().any(|(bid, b)| {
                        self.reached.contains(&bid)
                            && b.all_ops()
                                .any(|o| matches!(o.kind, OpKind::CellAlloc(c) if c == *cell))
                    });
                    return is_local_alloc.then_some(*cell);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if !path.iter().any(|p| matches!(p, Proj::Deref)) => cur = *v,
                _ => return None,
            }
        }
        None
    }

    /// Recognizes a non-escaping local-scalar `from_le_bytes` / `to_le_bytes` `copy_nonoverlapping`
    /// site (`P[0] = 0; ar = scale_scalar({$b:P,$o:0}, W, kind); copy_nonoverlapping(src, ar, W);
    /// M = P[0];` or the reverse write `copy_nonoverlapping(ar, dst, W)`).
    fn classify_local_scalar_byte_copy(
        &self,
        cast_val: ValueId,
        origin: ScalarOrigin,
    ) -> Option<LocalScalarByteCopy> {
        classify_local_scalar_byte_copy_in(
            self.func,
            self.table,
            self.interns,
            &self.reached,
            &self.def_map,
            &self.uses,
            &self.u_consts,
            &self.scalar_origins,
            cast_val,
            origin,
        )
    }
}

fn trace_to_whole_local_scalar_cell_in(
    func: &Func,
    table: &TypeTable,
    reached: &BTreeSet<RBlockId>,
    def_map: &IndexVec<ValueId, Option<&Op>>,
    start: ValueId,
    origin: ScalarOrigin,
) -> Option<CellId> {
    let mut cur = start;
    let mut seen = BTreeSet::new();
    while seen.insert(cur) {
        let op = def_map[cur]?;
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                path,
                ..
            } if path.is_empty() => {
                let cell_ty = func.cells.get(*cell)?.ty;
                if scalar_view_origin(table, cell_ty) != Some(ScalarView::IntOrChar(origin)) {
                    return None;
                }
                let is_local_alloc = func.blocks.iter_enumerated().any(|(bid, b)| {
                    reached.contains(&bid)
                        && b.all_ops()
                            .any(|o| matches!(o.kind, OpKind::CellAlloc(c) if c == *cell))
                });
                return is_local_alloc.then_some(*cell);
            }
            _ => return None,
        }
    }
    None
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared helper called from both ByteViewFuncCx and standalone Phase-2 detector"
)]
fn classify_local_scalar_byte_copy_in(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    reached: &BTreeSet<RBlockId>,
    def_map: &IndexVec<ValueId, Option<&Op>>,
    uses: &IndexVec<ValueId, Vec<UseSite<'_>>>,
    u_consts: &IndexVec<ValueId, Option<u128>>,
    scalar_origins: &IndexVec<ValueId, Option<ScalarOrigin>>,
    cast_val: ValueId,
    origin: ScalarOrigin,
) -> Option<LocalScalarByteCopy> {
    let ScalarOrigin::Int {
        width: width @ (WideIntWidth::W16 | WideIntWidth::W32 | WideIntWidth::W64),
        signed,
    } = origin
    else {
        return None;
    };
    let byte_width = width.byte_size();
    let cast_op = def_map[cast_val]?;
    let OpKind::Cast { v: cast_src, .. } = cast_op.kind else {
        return None;
    };
    let cell =
        trace_to_whole_local_scalar_cell_in(func, table, reached, def_map, cast_src, origin)?;

    // Ensure `cell` itself has no escaping borrows/raw views besides byte-ptr casts that are ALL
    // verified `LocalScalarByteCopy` sites (plain `CellLoad`/`CellStore`/`Drop(None)` on the
    // scalar are allowed).
    let mut cell_views: Vec<ValueId> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell => {
                    if !path.is_empty() {
                        return None;
                    }
                    let res = op.result?;
                    cell_views.push(res);
                }
                _ => {}
            }
        }
    }
    let mut sibling_casts = BTreeSet::new();
    let mut view_seen = BTreeSet::new();
    while let Some(v) = cell_views.pop() {
        if !view_seen.insert(v) {
            continue;
        }
        for site in &uses[v] {
            match site {
                UseSite::Op(op) if op.result == Some(cast_val) => {
                    sibling_casts.insert(cast_val);
                }
                UseSite::Op(op) => match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        cell_views.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        ..
                    } if op.result.is_some_and(|r| {
                        value::pointee_of(table, func.values[r].ty).is_some_and(|p| {
                            scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(origin))
                        })
                    }) =>
                    {
                        cell_views.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        ..
                    } if op
                        .result
                        .is_some_and(|r| is_byte_ptr(table, func.values[r].ty)) =>
                    {
                        sibling_casts.insert(op.result?);
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    if !sibling_casts.contains(&cast_val) {
        return None;
    }

    let verify_cast = |target_cast: ValueId| -> Option<(RBlockId, LocalScalarByteCopyKind, u64)> {
        // Follow `target_cast` across trivial copies / same-sign byte-ptr casts and verify EVERY
        // terminal use is a single `copy_nonoverlapping` with a non-scaled byte ptr (`count == W`
        // for `LoadFromBytes`, `1 <= count <= W` for `StoreToBytes`).
        let mut visited = BTreeSet::new();
        let mut queue = vec![target_cast];
        let mut found: Option<(RBlockId, LocalScalarByteCopyKind, u64)> = None;
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &uses[v] {
                match site {
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            queue.push(op.result?);
                        }
                        OpKind::Cast { from, to, .. } if same_byte_ptr_sign(table, *from, *to) => {
                            queue.push(op.result?);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if interns.str(*name) == Some("copy_nonoverlapping")
                                && args.len() >= 3 =>
                        {
                            let count = u64::try_from(u_consts[args[2]]?).ok()?;
                            let src = args[0];
                            let dst = args[1];
                            if src == v && dst == v {
                                return None;
                            }
                            let kind = if dst == v {
                                if count != byte_width
                                    || scalar_origins[src].is_some()
                                    || !is_byte_ptr(table, func.values[src].ty)
                                {
                                    return None;
                                }
                                LocalScalarByteCopyKind::LoadFromBytes
                            } else if src == v {
                                if count == 0
                                    || count > byte_width
                                    || scalar_origins[dst].is_some()
                                    || !is_byte_ptr(table, func.values[dst].ty)
                                {
                                    return None;
                                }
                                LocalScalarByteCopyKind::StoreToBytes
                            } else {
                                return None;
                            };
                            if found.is_some() {
                                return None;
                            }
                            let target_ptr = std::ptr::from_ref(*op);
                            let copy_block =
                                func.blocks.iter_enumerated().find_map(|(bid, b)| {
                                    (reached.contains(&bid)
                                        && b.all_ops().any(|o| std::ptr::from_ref(o) == target_ptr))
                                    .then_some(bid)
                                })?;
                            found = Some((copy_block, kind, count));
                        }
                        _ => return None,
                    },
                    _ => return None,
                }
            }
        }
        found
    };

    let mut result_info = None;
    for sibling in sibling_casts {
        let info = verify_cast(sibling)?;
        if sibling == cast_val {
            result_info = Some(info);
        }
    }
    let (copy_block, kind, copy_count) = result_info?;
    Some(LocalScalarByteCopy {
        cast_val,
        cell,
        copy_block,
        kind,
        bits: width.bits(),
        signed,
        width: byte_width,
        copy_count,
    })
}

/// Identifies all verified non-escaping local-scalar `from_le_bytes` / `to_le_bytes`
/// `copy_nonoverlapping` sites in `func`.
pub(crate) fn find_local_scalar_byte_copies(
    func: &Func,
    interns: &Interns,
) -> Vec<LocalScalarByteCopy> {
    let ty_table = &interns.types;
    let reached = reachable_blocks(func, ty_table);
    let uses = collect_value_uses(func, &reached).uses;
    let def_map = collect_def_map(func, &reached);
    let u_consts = collect_unsigned_consts(func, ty_table, &reached);

    let mut cast_hits = CastHits::default();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if matches!(op.kind, OpKind::Cast { .. }) {
                let _ = classify_cast(ty_table, interns, false, op, &mut cast_hits);
            }
        }
    }
    if cast_hits.scalar_scales.is_empty() {
        return Vec::new();
    }
    let scalar_scale_origins: Vec<(ValueId, ScalarView)> = cast_hits
        .scalar_scales
        .iter()
        .map(|&(val, _, _, view)| (val, view))
        .collect();
    let scalar_origins = propagate_scalar_origins(func, &reached, ty_table, &scalar_scale_origins);
    cast_hits
        .scalar_scales
        .into_iter()
        .filter_map(|(val, _, _, view)| {
            let orig = view.int_or_char()?;
            classify_local_scalar_byte_copy_in(
                func,
                ty_table,
                interns,
                &reached,
                &def_map,
                &uses,
                &u_consts,
                &scalar_origins,
                val,
                orig,
            )
        })
        .collect()
}

fn is_stdlib_alloc_wrapper(item: &LinkItem, std_crate_ids: &BTreeSet<u64>) -> bool {
    let path = item.debug_path.as_str();
    if path.starts_with("__rustc::")
        || path.contains("::__rust_alloc")
        || path.contains("::__rust_realloc")
    {
        return true;
    }
    let is_std_def = item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .body()
            .is_some_and(|b| std_crate_ids.contains(&b.item().definition.crate_id));
    if !is_std_def {
        return false;
    }
    path.starts_with("core::alloc::")
        || path.starts_with("alloc::alloc::")
        || path.starts_with("std::alloc::")
        || path.starts_with("alloc::Global::")
        || path.starts_with("<alloc::Global as ")
        || path.starts_with("<alloc::alloc::Global as ")
        || path.starts_with("<std::alloc::Global as ")
        || path.starts_with("alloc::raw_vec::")
        || path.starts_with("std::raw_vec::")
        || path.starts_with("raw_vec::")
        || path.starts_with("alloc::boxed::")
        || path.starts_with("<alloc::boxed::")
        || path.starts_with("std::boxed::")
        || path.starts_with("<std::boxed::")
        || path.starts_with("boxed::")
        || path.starts_with("<boxed::")
        || path.starts_with("alloc::rc::")
        || path.starts_with("<alloc::rc::")
        || path.starts_with("std::rc::")
        || path.starts_with("<std::rc::")
        || path.starts_with("rc::")
        || path.starts_with("<rc::")
        || path.starts_with("alloc::sync::")
        || path.starts_with("<alloc::sync::")
        || path.starts_with("std::sync::")
        || path.starts_with("<std::sync::")
        || path.starts_with("sync::")
        || path.starts_with("<sync::")
        || path.starts_with("alloc::vec::")
        || path.starts_with("<alloc::vec::")
        || path.starts_with("std::vec::")
        || path.starts_with("<std::vec::")
        || path.starts_with("vec::")
        || path.starts_with("<vec::")
        || path.starts_with("alloc::string::")
        || path.starts_with("<alloc::string::")
        || path.starts_with("std::string::")
        || path.starts_with("<std::string::")
        || path.starts_with("string::")
        || path.starts_with("<string::")
        || path.starts_with("alloc::slice::")
        || path.starts_with("std::slice::")
        || path.starts_with("slice::")
        || path.contains(" as alloc::slice::")
        || path.contains(" as std::slice::")
        || path.contains(" as slice::")
}

fn direct_alloc_callee_kind(
    callee: &RCallee,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
) -> Option<DirectAllocKind> {
    match callee {
        RCallee::Runtime { member, .. } => match interns.str(*member).unwrap_or("") {
            "alloc" | "alloc_zeroed" => Some(DirectAllocKind::Alloc),
            "realloc" => Some(DirectAllocKind::Realloc),
            _ => None,
        },
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            if sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler") {
                Some(DirectAllocKind::Alloc)
            } else if sym.contains("__rust_realloc") {
                Some(DirectAllocKind::Realloc)
            } else {
                None
            }
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            if name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler") {
                return Some(DirectAllocKind::Alloc);
            }
            if name.contains("__rust_realloc") {
                return Some(DirectAllocKind::Realloc);
            }
            if let Some(target) = items.get(name) {
                let dp = target.debug_path.as_str();
                if matches!(
                    dp,
                    "alloc::alloc::alloc"
                        | "alloc::alloc::alloc_zeroed"
                        | "std::alloc::alloc"
                        | "std::alloc::alloc_zeroed"
                ) || dp.starts_with("alloc::alloc::Global::alloc_impl")
                    || dp.starts_with("std::alloc::Global::alloc_impl")
                    || dp.starts_with("alloc::Global::alloc_impl")
                    || dp.starts_with("<alloc::alloc::Global as core::alloc::Allocator>::allocate")
                    || dp.starts_with("<std::alloc::Global as core::alloc::Allocator>::allocate")
                    || dp.starts_with("<std::alloc::Global as std::alloc::Allocator>::allocate")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::allocate")
                {
                    return Some(DirectAllocKind::Alloc);
                }
                if matches!(dp, "alloc::alloc::realloc" | "std::alloc::realloc")
                    || dp.starts_with("alloc::alloc::Global::grow_impl")
                    || dp.starts_with("std::alloc::Global::grow_impl")
                    || dp.starts_with("alloc::Global::grow_impl")
                    || dp.starts_with("<alloc::alloc::Global as core::alloc::Allocator>::grow")
                    || dp.starts_with("<std::alloc::Global as core::alloc::Allocator>::grow")
                    || dp.starts_with("<std::alloc::Global as std::alloc::Allocator>::grow")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::grow")
                {
                    return Some(DirectAllocKind::Realloc);
                }
            }
            None
        }
        _ => None,
    }
}

fn is_byte_int(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        })
    )
}

/// Returns [`ScalarView::IntOrChar`] for wide integer/char scalars, [`ScalarView::Float`] for
/// `f32`/`f64`, and `None` for non-scalar types.
fn scalar_view_origin(table: &TypeTable, ty: TypeId) -> Option<ScalarView> {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Integer { signed, width }) => {
            let width = WideIntWidth::from_bits(width.bits())?;
            Some(ScalarView::IntOrChar(ScalarOrigin::Int {
                width,
                signed: *signed,
            }))
        }
        Some(TypeKind::Char) => Some(ScalarView::IntOrChar(ScalarOrigin::Char)),
        Some(TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)) => Some(ScalarView::Float),
        _ => None,
    }
}

fn is_byte_ptr(table: &TypeTable, ty: TypeId) -> bool {
    value::pointee_of(table, ty).is_some_and(|p| is_byte_int(table, p))
}

fn is_byte_slice_or_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let Some(p) = value::pointee_of(table, ty) else {
        return false;
    };
    match value::kind(table, table.peeled(p)) {
        Some(TypeKind::Slice(e)) => is_byte_int(table, *e),
        Some(TypeKind::Str) => true,
        _ => false,
    }
}

fn is_byte_ptr_or_slice_or_str(table: &TypeTable, ty: TypeId) -> bool {
    is_byte_ptr(table, ty) || is_byte_slice_or_str_ptr(table, ty)
}

fn ptr_pointee_is_wide_or_erased(table: &TypeTable, ty: TypeId) -> bool {
    let Some(p) = value::pointee_of(table, ty) else {
        return false;
    };
    let peeled = table.peeled(p);
    match value::kind(table, peeled) {
        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
            value::size_of(table, *e).is_none_or(|s| s != 1)
        }
        Some(TypeKind::Str) => false,
        _ => value::size_of(table, peeled).is_none_or(|s| s != 1),
    }
}

/// Returns `Some(CastHazard)` if the cast immediately requires byte-view machinery.
fn classify_cast(
    table: &TypeTable,
    interns: &Interns,
    in_stdlib_alloc: bool,
    op: &Op,
    hits: &mut CastHits,
) -> Option<CastHazard> {
    let OpKind::Cast { kind, v, from, to } = op.kind else {
        return None;
    };
    let result = op.result;
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        if kind == CastKind::Transmute
            && (is_byte_ptr_or_slice_or_str(table, from) || is_byte_ptr_or_slice_or_str(table, to))
            && (ptr_pointee_is_wide_or_erased(table, from)
                || ptr_pointee_is_wide_or_erased(table, to))
        {
            return Some(CastHazard {
                kind: CastHazardKind::RawByteDeref,
                reason: "transmute_wide_byte",
            });
        }
        return None;
    };

    let from_p = table.peeled(fp);
    let to_p = table.peeled(tp);
    let from_size = value::size_of(table, from_p);
    let to_size = value::size_of(table, to_p);

    if table.crosses_transparent_union(fp) && from_size == Some(1) && to_size.is_some_and(|s| s > 1)
    {
        hits.unscale_uninit_casts.push((v, result));
    }

    // Erased `()` -> 1-byte pointer (`thin(_, 1)`).
    if from_size == Some(0) && is_byte_int(table, to_p) {
        return Some(CastHazard {
            kind: CastHazardKind::ScalarByteView,
            reason: "thin_erased_to_byte",
        });
    }

    // `u8` <-> `i8` (`byte_sign`).
    if let (
        Some(TypeKind::Integer {
            signed: s1,
            width: IntWidth::W8,
        }),
        Some(TypeKind::Integer {
            signed: s2,
            width: IntWidth::W8,
        }),
    ) = (value::kind(table, from_p), value::kind(table, to_p))
    {
        if s1 != s2 {
            return Some(CastHazard {
                kind: CastHazardKind::ScalarByteView,
                reason: "byte_sign",
            });
        }
    }

    // Peel nested Slice/Array layers on the source pointee (e.g. `*const [u32; 64] -> *const [u8; 256]`).
    let mut eff_from = from_p;
    while let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
        value::kind(table, eff_from)
    {
        eff_from = table.peeled(*e);
    }
    let eff_from_size = value::size_of(table, eff_from);

    // Wide scalar (or array of wide scalars) or homogeneous-byte aggregate -> byte-integer array
    // (`[u8; N]` / `[i8; N]` / `[MaybeUninit<u8>; N]`): needs `scale_scalar` / `pod_byte_view`
    // (`elide_scale_scalar = false`) while keeping `raw_byte_derefs = false` and Tier A on.
    if let Some(TypeKind::Array { element, .. }) = value::kind(table, to_p) {
        if is_byte_int(table, table.peeled(*element)) {
            if matches!(
                crate::lower::js::pod_codec::classify_pod_byte_dag(table, interns, from_p),
                Some((
                    crate::lower::js::pod_codec::PodByteKind::HomogeneousBytes,
                    _,
                    _
                ))
            ) {
                return Some(CastHazard {
                    kind: CastHazardKind::ScalarByteView,
                    reason: "pod_byte_to_byte_array",
                });
            }
            if eff_from_size.is_some_and(|s| s > 1) && scalar_view_origin(table, eff_from).is_some()
            {
                return Some(CastHazard {
                    kind: CastHazardKind::ScalarByteView,
                    reason: "scale_scalar_to_byte_array",
                });
            }
        }
    }

    // User/crate 1-byte pointer -> zero-padding POD-scalar struct (`bytemuck::from_bytes` /
    // `cast_slice::<u8, Vertex>`): needs `pod_unbyte_view` (`elide_scale_scalar = false`), while
    // keeping stdlib allocator wrappers (`RawVec`/`Box`/`Vec`) completely free of byte views.
    if !in_stdlib_alloc
        && from_size == Some(1)
        && !table.is_indirect(from_p)
        && is_byte_int(table, from_p)
        && matches!(
            crate::lower::js::pod_codec::classify_pod_byte_dag(table, interns, to_p),
            Some((crate::lower::js::pod_codec::PodByteKind::PodScalars, _, _))
        )
    {
        return Some(CastHazard {
            kind: CastHazardKind::ScalarByteView,
            reason: "byte_to_pod_scalars",
        });
    }

    if to_size == Some(1) && !table.is_indirect(to_p) {
        if let Some(es) = eff_from_size.filter(|&s| s > 1) {
            if is_byte_int(table, to_p) {
                if let Some(view) = scalar_view_origin(table, eff_from) {
                    if let Some(res) = result {
                        hits.scalar_scales.push((res, es, eff_from, view));
                        return None;
                    }
                    return Some(CastHazard {
                        kind: CastHazardKind::ScalarByteView,
                        reason: "scale_scalar_no_result",
                    });
                }
            }
            if let Some(res) = result {
                hits.non_scalar_scales.push((res, es, eff_from));
            } else {
                return Some(CastHazard {
                    kind: CastHazardKind::RawByteDeref,
                    reason: "scale_no_result",
                });
            }
        }
    }

    None
}

fn is_std_adt(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Vec
            | RepresentationCandidate::Box
            | RepresentationCandidate::String
    ) {
        return true;
    }
    matches!(&desc.kind, TypeKind::Adt { def, .. } if std_crate_ids.contains(&def.crate_id))
}

fn wide_vec_or_rawvec_elem_size(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> Option<u64> {
    let mut cur = table.peeled(ty);
    if let Some(p) = value::pointee_of(table, cur) {
        cur = table.peeled(p);
    }
    let desc = table.get(cur)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let is_vec_or_rawvec = matches!(desc.candidate(), RepresentationCandidate::Vec)
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(adt_short_name(table, interns, cur), "Vec" | "RawVec"));
    if !is_vec_or_rawvec {
        return None;
    }
    let elem = *args.first()?;
    let size = value::size_of(table, elem)?;
    (size > 1).then_some(size)
}

fn is_byte_ptr_or_rawvec_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let cur = table.peeled(ty);
    if is_byte_ptr(table, cur) {
        return true;
    }
    let has_byte_ptr_field = |adt_ty: TypeId| -> bool {
        let Some(fields) = table.struct_fields(adt_ty) else {
            return false;
        };
        fields.iter().any(|f| {
            let fty = table.peeled(f.ty);
            if is_byte_ptr(table, fty) {
                return true;
            }
            if is_std_adt(table, fty, std_crate_ids)
                && adt_short_name(table, interns, fty) == "RawVecInner"
            {
                if let Some(inner_fields) = table.struct_fields(fty) {
                    return inner_fields
                        .iter()
                        .any(|ff| is_byte_ptr(table, table.peeled(ff.ty)));
                }
            }
            false
        })
    };
    (is_std_adt(table, ty, std_crate_ids)
        && matches!(adt_short_name(table, interns, ty), "RawVecInner" | "RawVec")
        && has_byte_ptr_field(ty))
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(
                adt_short_name(table, interns, cur),
                "RawVecInner" | "RawVec"
            )
            && has_byte_ptr_field(cur))
}

fn root_wide_vec_elem_size(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    root: &Root,
    path: &[Proj],
    std_crate_ids: &BTreeSet<u64>,
) -> Option<u64> {
    let mut ty = func.root_ty(*root)?;
    if let Some(sz) = wide_vec_or_rawvec_elem_size(table, interns, ty, std_crate_ids) {
        return Some(sz);
    }
    for proj in path {
        match proj {
            Proj::Deref => {
                ty = value::pointee_of(table, ty)?;
            }
            Proj::Field { ty: field_ty, .. } => {
                ty = *field_ty;
            }
            _ => return None,
        }
        if let Some(sz) = wide_vec_or_rawvec_elem_size(table, interns, ty, std_crate_ids) {
            return Some(sz);
        }
    }
    None
}

enum UseSite<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Return,
    OtherTerm,
}

fn collect_def_map<'a>(
    func: &'a Func,
    reached: &BTreeSet<RBlockId>,
) -> IndexVec<ValueId, Option<&'a Op>> {
    let mut map = IndexVec::from_elem(None, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                map[res] = Some(op);
            }
        }
    }
    map
}

fn collect_zero_consts(func: &Func, reached: &BTreeSet<RBlockId>) -> IndexVec<ValueId, bool> {
    let mut zeros = IndexVec::from_elem(false, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => {
                    zeros[res] = true;
                }
                OpKind::Copy(v) | OpKind::Move(v) if zeros[*v] => {
                    zeros[res] = true;
                }
                _ => {}
            }
        }
    }
    zeros
}

fn collect_unsigned_consts(
    func: &Func,
    ty_table: &TypeTable,
    reached: &BTreeSet<RBlockId>,
) -> IndexVec<ValueId, Option<u128>> {
    let mut map = IndexVec::from_elem(None, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let res_ty = func.values[res].ty;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if matches!(
                        value::kind(ty_table, ty_table.peeled(res_ty)),
                        Some(TypeKind::Integer { signed: false, .. })
                    ) =>
                {
                    map[res] = Some(*bits);
                }
                OpKind::Copy(v) | OpKind::Move(v) => {
                    if let Some(c) = map[*v] {
                        map[res] = Some(c);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } => {
                    if let (
                        Some(TypeKind::Integer {
                            signed: false,
                            width: fw,
                        }),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: tw,
                        }),
                    ) = (
                        value::kind(ty_table, ty_table.peeled(*from)),
                        value::kind(ty_table, ty_table.peeled(*to)),
                    ) {
                        if tw >= fw {
                            if let Some(c) = map[*v] {
                                map[res] = Some(c);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    map
}

struct ValueUses<'a> {
    uses: IndexVec<ValueId, Vec<UseSite<'a>>>,
    cell_reads: IndexVec<CellId, Vec<ValueId>>,
    cell_has_view: IndexVec<CellId, bool>,
}

fn collect_value_uses<'a>(func: &'a Func, reached: &BTreeSet<RBlockId>) -> ValueUses<'a> {
    let mut map: IndexVec<ValueId, Vec<UseSite<'a>>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut cell_reads: IndexVec<CellId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.cells.len());
    let mut cell_has_view: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            for used in op.kind.uses() {
                map[used].push(UseSite::Op(op));
            }
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_has_view[*cell] = true;
                }
                _ => {}
            }
            if let Some(res) = op.result {
                match &op.kind {
                    OpKind::CellLoad(cell) => {
                        cell_reads[*cell].push(res);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        cell_reads[*cell].push(res);
                    }
                    _ => {}
                }
            }
        }
        match &block.term {
            RTerm::Return(Some(v)) => {
                map[*v].push(UseSite::Return);
            }
            RTerm::Throw(Some(v)) => {
                map[*v].push(UseSite::OtherTerm);
            }
            RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            RTerm::Switch { scrut, .. } => {
                map[*scrut].push(UseSite::OtherTerm);
                for (target, args) in block.term.edges() {
                    if !reached.contains(&target) {
                        continue;
                    }
                    let params = func
                        .blocks
                        .get(target)
                        .map_or(&[][..], |b| b.params.as_slice());
                    for (idx, arg) in args.iter().enumerate() {
                        if let Some(&param) = params.get(idx) {
                            map[*arg].push(UseSite::EdgeArg(param));
                        } else {
                            map[*arg].push(UseSite::OtherTerm);
                        }
                    }
                }
            }
            RTerm::Goto(_) | RTerm::Invoke { .. } => {
                for (target, args) in block.term.edges() {
                    if !reached.contains(&target) {
                        continue;
                    }
                    let params = func
                        .blocks
                        .get(target)
                        .map_or(&[][..], |b| b.params.as_slice());
                    for (idx, arg) in args.iter().enumerate() {
                        if let Some(&param) = params.get(idx) {
                            map[*arg].push(UseSite::EdgeArg(param));
                        } else {
                            map[*arg].push(UseSite::OtherTerm);
                        }
                    }
                }
            }
        }
    }
    ValueUses {
        uses: map,
        cell_reads,
        cell_has_view,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OriginLattice {
    Bottom,
    Exact(ScalarOrigin),
    Top,
}

impl OriginLattice {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Exact(a), Self::Exact(b)) if a == b => Self::Exact(a),
            (Self::Exact(_), Self::Exact(_)) => Self::Top,
        }
    }
}

/// Must-dataflow propagation of `ScalarOrigin` across simple value copies, block-param phis,
/// private cell stores/loads, and same-sign byte pointer casts.
///
/// Every non-derived value (function params, calls, ordinary `&[u8]` pointers, etc.) starts at
/// `Top`, and every block-param phi or cell takes the must-intersection (`meet`) over ALL
/// reachable incoming edges or stores. Any unknown or conflicting incoming path collapses the
/// target to `Top` (`None`).
fn propagate_scalar_origins(
    func: &Func,
    reached: &BTreeSet<RBlockId>,
    table: &TypeTable,
    scalar_scales: &[(ValueId, ScalarView)],
) -> IndexVec<ValueId, Option<ScalarOrigin>> {
    if func.blocks.is_empty() {
        return IndexVec::from_elem(None, func.values.len());
    }

    let entry_id = RBlockId(0);

    let mut scale_map: BTreeMap<ValueId, OriginLattice> = BTreeMap::new();
    for &(val, view) in scalar_scales {
        let lat = view
            .int_or_char()
            .map_or(OriginLattice::Top, OriginLattice::Exact);
        scale_map
            .entry(val)
            .and_modify(|cur| *cur = cur.meet(lat))
            .or_insert(lat);
    }

    // Collect all reachable incoming edges per block parameter, reachable cell allocations/stores,
    // and cells whose address is taken mutably or raw (which may be written indirectly).
    let mut incoming: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut alloc_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut escaped_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut cell_stores: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();

    #[derive(Clone, Copy)]
    enum DerivedOp {
        CopyOf(ValueId),
        CellLoad(CellId),
    }
    let mut derived_ops: Vec<(ValueId, DerivedOp)> = Vec::new();

    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellAlloc(cell) => {
                    alloc_cells.insert(*cell);
                }
                OpKind::CellStore { cell, v } => {
                    cell_stores.entry(*cell).or_default().push(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    escaped_cells.insert(*cell);
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CopyOf(*src)));
                        }
                    }
                }
                OpKind::Cast { v, from, to, .. } if same_byte_ptr_sign(table, *from, *to) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CopyOf(*v)));
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    if let Some(res) = op.result {
                        if !scale_map.contains_key(&res) {
                            derived_ops.push((res, DerivedOp::CellLoad(*cell)));
                        }
                    }
                }
                _ => {}
            }
        }
        for (target, args) in block.term.edges() {
            if !reached.contains(&target) {
                continue;
            }
            let params = func
                .blocks
                .get(target)
                .map_or(&[][..], |b| b.params.as_slice());
            for (idx, &param) in params.iter().enumerate() {
                if let Some(&arg) = args.get(idx) {
                    incoming.entry(param).or_default().push(arg);
                }
            }
        }
    }

    let mut val_state: IndexVec<ValueId, OriginLattice> =
        IndexVec::from_elem(OriginLattice::Top, func.values.len());
    for (&v, &lat) in &scale_map {
        if let Some(slot) = val_state.get_mut(v) {
            *slot = lat;
        }
    }
    for &(res, _) in &derived_ops {
        if let Some(slot) = val_state.get_mut(res) {
            *slot = OriginLattice::Bottom;
        }
    }
    let mut phi_params: Vec<ValueId> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !reached.contains(&block_id) || block_id == entry_id {
            continue;
        }
        for &param in &block.params {
            if !scale_map.contains_key(&param)
                && incoming.get(&param).is_some_and(|edges| !edges.is_empty())
            {
                if let Some(slot) = val_state.get_mut(param) {
                    *slot = OriginLattice::Bottom;
                    phi_params.push(param);
                }
            }
        }
    }

    let mut cell_state: IndexVec<CellId, OriginLattice> =
        IndexVec::from_elem(OriginLattice::Top, func.cells.len());
    let mut tracked_cells: Vec<CellId> = Vec::new();
    for &cell in &alloc_cells {
        if !escaped_cells.contains(&cell) && cell_stores.get(&cell).is_some_and(|s| !s.is_empty()) {
            if let Some(slot) = cell_state.get_mut(cell) {
                *slot = OriginLattice::Bottom;
                tracked_cells.push(cell);
            }
        }
    }

    loop {
        let mut changed = false;

        for &param in &phi_params {
            let mut joined = OriginLattice::Bottom;
            if let Some(edges) = incoming.get(&param) {
                for &arg in edges {
                    let arg_lat = val_state.get(arg).copied().unwrap_or(OriginLattice::Top);
                    joined = joined.meet(arg_lat);
                }
            } else {
                joined = OriginLattice::Top;
            }
            let slot = &mut val_state[param];
            let next = slot.meet(joined);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        for &cell in &tracked_cells {
            let mut joined = OriginLattice::Bottom;
            if let Some(stores) = cell_stores.get(&cell) {
                for &src in stores {
                    let src_lat = val_state.get(src).copied().unwrap_or(OriginLattice::Top);
                    joined = joined.meet(src_lat);
                }
            } else {
                joined = OriginLattice::Top;
            }
            let slot = &mut cell_state[cell];
            let next = slot.meet(joined);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        for &(res, dop) in &derived_ops {
            let src_lat = match dop {
                DerivedOp::CopyOf(src) => val_state.get(src).copied().unwrap_or(OriginLattice::Top),
                DerivedOp::CellLoad(cell) => {
                    cell_state.get(cell).copied().unwrap_or(OriginLattice::Top)
                }
            };
            let slot = &mut val_state[res];
            let next = slot.meet(src_lat);
            if next != *slot {
                *slot = next;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    val_state
        .into_iter()
        .map(|lat| match lat {
            OriginLattice::Exact(o) => Some(o),
            OriginLattice::Bottom | OriginLattice::Top => None,
        })
        .collect()
}

impl<'a> ByteViewFuncCx<'a> {
    /// Returns `true` if unsigned integer value `val` is statically proven to be a multiple of
    /// `elem_size` (which is always a power of 2 in `{2, 4, 8, 16}` for wide scalars).
    fn is_multiple_of_elem_size(&self, val: ValueId, elem_size: u64) -> bool {
        if elem_size <= 1 || !elem_size.is_power_of_two() {
            return false;
        }
        let mut seen = BTreeSet::new();
        self.is_multiple_of_rec(val, elem_size, &mut seen)
    }

    fn is_multiple_of_rec(
        &self,
        val: ValueId,
        elem_size: u64,
        seen: &mut BTreeSet<ValueId>,
    ) -> bool {
        if !seen.insert(val) {
            return false;
        }
        if let Some(c) = self.u_consts[val] {
            return c % u128::from(elem_size) == 0;
        }
        let Some(op) = self.def_map[val] else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => self.is_multiple_of_rec(*v, elem_size, seen),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                to,
            } => {
                if let (
                    Some(TypeKind::Integer {
                        signed: false,
                        width: fw,
                    }),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: tw,
                    }),
                ) = (
                    value::kind(self.table, self.table.peeled(*from)),
                    value::kind(self.table, self.table.peeled(*to)),
                ) {
                    if tw >= fw {
                        return self.is_multiple_of_rec(*v, elem_size, seen);
                    }
                }
                false
            }
            OpKind::Binary { op: bop, l, r, ty } => {
                let Some(TypeKind::Integer {
                    signed: false,
                    width,
                }) = value::kind(self.table, self.table.peeled(*ty))
                else {
                    return false;
                };
                match bop {
                    BinaryOp::Mul | BinaryOp::MulUnchecked => {
                        self.is_multiple_of_rec(*l, elem_size, seen)
                            || self.is_multiple_of_rec(*r, elem_size, seen)
                    }
                    BinaryOp::Shl | BinaryOp::ShlUnchecked => self.u_consts[*r].is_some_and(|s| {
                        s >= u128::from(elem_size.trailing_zeros()) && s < u128::from(width.bits())
                    }),
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked => {
                        self.is_multiple_of_rec(*l, elem_size, seen)
                            && self.is_multiple_of_rec(*r, elem_size, seen)
                    }
                    _ => false,
                }
            }
            OpKind::Field { base, field: 0, .. } => {
                if let Some(base_op) = self.def_map[*base] {
                    if let OpKind::Binary {
                        op: BinaryOp::MulWithOverflow,
                        l,
                        r,
                        ty,
                    } = &base_op.kind
                    {
                        if matches!(
                            value::kind(self.table, self.table.peeled(*ty)),
                            Some(TypeKind::Integer { signed: false, .. })
                        ) {
                            return self.is_multiple_of_rec(*l, elem_size, seen)
                                || self.is_multiple_of_rec(*r, elem_size, seen);
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// True if every use of `val` (the `i32` result of `compare_bytes`) is `val == 0` or `val != 0`.
    fn only_used_for_zero_equality(&self, val: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = vec![val];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return | UseSite::OtherTerm => return false,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.zero_consts[*r])
                            || (*r == v && self.zero_consts[*l]) => {}
                        _ => return false,
                    },
                }
            }
        }
        true
    }
}

enum CallEffect {
    /// Call consumes pointer safely without dereferencing or returning a tainted pointer.
    Sink,
    /// Call passes the pointer through into its return value (taint MUST propagate to `op.result`).
    PropagateToResult,
    /// Call may dereference or leak the pointer.
    Escape,
}

fn is_safe_std_drop_path(dp: &str) -> bool {
    dp.starts_with("core::ptr::drop_in_place<alloc::raw_vec::RawVec")
        || dp.starts_with("core::ptr::drop_in_place<alloc::vec::Vec<")
        || dp.starts_with("core::ptr::drop_in_place<alloc::vec::into_iter::IntoIter<")
        || dp.starts_with("core::ptr::drop_in_place<alloc::boxed::Box<")
        || dp.starts_with("std::ptr::drop_in_place<std::raw_vec::RawVec")
        || dp.starts_with("std::ptr::drop_in_place<alloc::raw_vec::RawVec")
        || dp.starts_with("std::ptr::drop_in_place<std::vec::Vec<")
        || dp.starts_with("std::ptr::drop_in_place<std::vec::into_iter::IntoIter<")
        || dp.starts_with("std::ptr::drop_in_place<std::boxed::Box<")
}

fn is_std_drop_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if matches!(
            adt_short_name(table, interns, candidate),
            "RawVecInner" | "RawVec" | "Vec" | "IntoIter" | "Box" | "DropGuard"
        ) {
            return true;
        }
        if let Some(desc) = table.get(candidate) {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                return true;
            }
        }
    }
    false
}

fn is_safe_std_drop(
    glue: &DropGlue,
    dropped_ty: TypeId,
    table: &TypeTable,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    match glue {
        DropGlue::None => true,
        DropGlue::Dynamic => false,
        DropGlue::Direct(target) => {
            if is_std_drop_container(table, interns, dropped_ty, std_crate_ids) {
                return true;
            }
            let name = interns.str(target.link_name).unwrap_or("");
            items
                .get(name)
                .is_some_and(|t| is_safe_std_drop_path(t.debug_path.as_str()))
        }
    }
}

fn is_pure_metadata_ret(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table.is_zst(peeled)
        || matches!(
            value::kind(table, peeled),
            Some(TypeKind::Bool | TypeKind::Integer { .. })
        )
}

impl<'a> ByteViewFuncCx<'a> {
    fn is_null_or_zero_const(&self, start: ValueId) -> bool {
        let mut cur = start;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            if self.zero_consts[cur] {
                return true;
            }
            let Some(op) = self.def_map[cur] else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Cast {
                    kind:
                        CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::IntToInt
                        | CastKind::Transmute,
                    v,
                    ..
                } => cur = *v,
                _ => return false,
            }
        }
        false
    }

    fn classify_stdlib_ptr_call(
        &self,
        callee: &RCallee,
        result: Option<ValueId>,
        elem_size: Option<u64>,
        exact_target: Option<TypeId>,
        expected_origin: Option<ScalarOrigin>,
    ) -> CallEffect {
        match callee {
            RCallee::Nop => CallEffect::Sink,
            RCallee::Runtime { member, .. } => match self.interns.str(*member).unwrap_or("") {
                "dealloc" | "ptr_is_null" => CallEffect::Sink,
                "realloc" => CallEffect::PropagateToResult,
                m => {
                    if self.debug {
                        eprintln!("[bv]   escape runtime callee: {m}");
                    }
                    CallEffect::Escape
                }
            },
            RCallee::Foreign { symbol, .. } => {
                let sym = self.interns.str(*symbol).unwrap_or("");
                if sym.contains("__rust_dealloc") {
                    CallEffect::Sink
                } else if sym.contains("__rust_realloc") {
                    CallEffect::PropagateToResult
                } else {
                    if self.debug {
                        eprintln!("[bv]   escape foreign callee: {sym}");
                    }
                    CallEffect::Escape
                }
            }
            RCallee::Direct { link_name, .. } => {
                let name = self.interns.str(*link_name).unwrap_or("");
                if name.contains("__rust_dealloc") {
                    return CallEffect::Sink;
                }
                if name.contains("__rust_realloc") {
                    return CallEffect::PropagateToResult;
                }
                let Some(target) = self.items.get(name) else {
                    if self.debug {
                        eprintln!("[bv]   escape unknown direct callee: {name}");
                    }
                    return CallEffect::Escape;
                };
                let dp = target.debug_path.as_str();
                let target_is_std = target.crate_name == "core"
                    || target.crate_name == "alloc"
                    || target.jir.body().is_some_and(|b| {
                        self.std_crate_ids.contains(&b.item().definition.crate_id)
                    });
                // True sinks (free memory or query nullness/metadata without returning a pointer).
                if dp.starts_with("alloc::alloc::Global::deallocate")
                    || dp.starts_with("alloc::Global::deallocate")
                    || dp
                        .starts_with("<alloc::alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("alloc::alloc::dealloc")
                    || dp.starts_with("core::ptr::const_ptr::<impl *const T>::is_null")
                    || dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::is_null")
                    || is_safe_std_drop_path(dp)
                    || (target_is_std
                        && (dp.starts_with("std::alloc::Global::deallocate")
                            || dp.starts_with("<std::alloc::Global as ")
                                && dp.ends_with("::deallocate")
                            || dp.starts_with("std::alloc::dealloc")
                            || dp.starts_with("std::ptr::const_ptr::<impl *const T>::is_null")
                            || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::is_null")
                            || dp.ends_with("::deallocate")
                            || dp.ends_with("::deallocate_managed")
                            || dp.ends_with("::dealloc_elems")
                            || dp.contains("rcgjs_typed_dealloc")))
                    || matches!(
                        target.jir.body().and_then(Body::semantic),
                        Some(rcgjs_object::jir::semantic::BodySemantic::Standard(
                            rcgjs_object::jir::semantic::StandardOperation::TypedDealloc
                                | rcgjs_object::jir::semantic::StandardOperation::TypedDeallocRaw
                        ))
                    )
                {
                    return CallEffect::Sink;
                }
                // Realloc propagates the pointer (possibly scaled) to its result.
                if dp.starts_with("alloc::alloc::realloc")
                    || dp.starts_with("alloc::alloc::Global::grow_impl")
                    || dp.starts_with("alloc::Global::grow_impl")
                    || dp.starts_with("alloc::alloc::Global::shrink_impl")
                    || dp.starts_with("alloc::Global::shrink_impl")
                    || (target_is_std
                        && (dp.starts_with("std::alloc::realloc")
                            || dp.starts_with("std::alloc::Global::grow_impl")
                            || dp.starts_with("std::alloc::Global::shrink_impl")
                            || dp.ends_with("::realloc_elems")))
                    || matches!(
                        target.jir.body().and_then(Body::semantic),
                        Some(rcgjs_object::jir::semantic::BodySemantic::Standard(
                            rcgjs_object::jir::semantic::StandardOperation::TypedRealloc
                        ))
                    )
                {
                    return CallEffect::PropagateToResult;
                }
                // `core::ptr::{const_ptr,mut_ptr}::cast` (pure pointer cast without deref).
                if target_is_std
                    && (dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                        || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast"))
                {
                    return classify_wrapper_cast_result(
                        self.func,
                        self.table,
                        result,
                        elem_size,
                        exact_target,
                        expected_origin,
                    );
                }
                // NonNull / Unique constructors & pointer accessors ONLY (never read/write/as_ref!).
                if target_is_std
                    && (dp.starts_with("core::ptr::non_null::NonNull")
                        || dp.starts_with("std::ptr::non_null::NonNull")
                        || dp.starts_with("ptr::non_null::NonNull"))
                {
                    if dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_mut_ptr")
                        || dp.ends_with("::as_non_null_ptr")
                    {
                        return CallEffect::PropagateToResult;
                    }
                    if dp.ends_with("::cast") || dp.contains("::cast::<") {
                        return classify_wrapper_cast_result(
                            self.func,
                            self.table,
                            result,
                            elem_size,
                            exact_target,
                            expected_origin,
                        );
                    }
                    if self.debug {
                        eprintln!("[bv]   escape NonNull callee: {dp}");
                    }
                    return CallEffect::Escape;
                }
                if target_is_std
                    && (dp.starts_with("core::ptr::unique::Unique")
                        || dp.starts_with("std::ptr::unique::Unique")
                        || dp.starts_with("ptr::unique::Unique"))
                {
                    if dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_non_null_ptr")
                    {
                        return CallEffect::PropagateToResult;
                    }
                    if dp.ends_with("::cast") || dp.contains("::cast::<") {
                        return classify_wrapper_cast_result(
                            self.func,
                            self.table,
                            result,
                            elem_size,
                            exact_target,
                            expected_origin,
                        );
                    }
                    if self.debug {
                        eprintln!("[bv]   escape Unique callee: {dp}");
                    }
                    return CallEffect::Escape;
                }
                // `alloc::raw_vec` internal plumbing: deallocate/reserve/capacity/grow/etc.
                if target_is_std
                    && (dp.starts_with("alloc::raw_vec::")
                        || dp.starts_with("std::raw_vec::")
                        || dp.starts_with("raw_vec::RawVecInner"))
                {
                    if let Some(res) = result {
                        let res_ty = self.func.values[res].ty;
                        if is_pure_metadata_ret(self.table, res_ty) {
                            return CallEffect::Sink;
                        }
                        // If `RawVec::ptr` / `non_null` casts back to the exact `T` element type/size,
                        // it is equivalent to `unscale` back to `*mut T`.
                        if matches_unscale_target(
                            self.table,
                            self.table.peeled(res_ty),
                            elem_size,
                            expected_origin,
                        ) {
                            return CallEffect::Sink;
                        }
                        return CallEffect::PropagateToResult;
                    }
                    return CallEffect::Sink;
                }
                if self.debug {
                    eprintln!("[bv]   escape direct callee: {dp} ({name})");
                }
                CallEffect::Escape
            }
            _ => CallEffect::Escape,
        }
    }
}

fn matches_unscale_target(
    table: &TypeTable,
    res_ty: TypeId,
    elem_size: Option<u64>,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    let Some(p) = value::pointee_of(table, res_ty) else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(orig));
    }
    elem_size.is_some_and(|sz| value::size_of(table, p) == Some(sz))
}

fn matches_exact_unscale_target(
    table: &TypeTable,
    res_ty: TypeId,
    eff_from: TypeId,
    elem_size: u64,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    let Some(p) = value::pointee_of(table, res_ty) else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(orig));
    }
    table.peeled(p) == eff_from && value::size_of(table, p) == Some(elem_size)
}

fn classify_wrapper_cast_result(
    func: &Func,
    table: &TypeTable,
    result: Option<ValueId>,
    elem_size: Option<u64>,
    exact_target: Option<TypeId>,
    expected_origin: Option<ScalarOrigin>,
) -> CallEffect {
    let Some(res) = result else {
        return CallEffect::Sink;
    };
    let res_ty = table.peeled(func.values[res].ty);
    if is_byte_ptr(table, res_ty) {
        return CallEffect::PropagateToResult;
    }
    let ok = match (exact_target, elem_size) {
        (Some(eff_from), Some(sz)) => {
            matches_exact_unscale_target(table, res_ty, eff_from, sz, expected_origin)
        }
        _ => matches_unscale_target(table, res_ty, elem_size, expected_origin),
    };
    if ok {
        return CallEffect::Sink;
    }
    CallEffect::Escape
}

fn is_alloc_wrapper_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if is_wrapper_aggregate(table, interns, ty, std_crate_ids) {
        return true;
    }
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = table.get(candidate).map(|d| &d.kind)
        {
            if variants.len() == 2
                && variants.iter().any(|v| interns.str(v.name) == Some("Ok"))
                && variants.iter().any(|v| interns.str(v.name) == Some("Err"))
            {
                return true;
            }
        }
    }
    false
}

fn record_wide_typed_alloc_target(
    target_ty: &mut Option<TypeId>,
    table: &TypeTable,
    to_ty: TypeId,
) -> Result<(), &'static str> {
    let Some(to_pt) = value::pointee_of(table, table.peeled(to_ty)) else {
        return Err("alloc_non_ptr_cast");
    };
    let tp = table.peeled(to_pt);
    let Some(sz) = value::size_of(table, tp) else {
        return Err("alloc_unsized_cast");
    };
    if sz <= 1 || table.is_zst(tp) || table.unsized_tail(tp).is_some() || is_byte_int(table, tp) {
        return Err("alloc_non_wide_cast");
    }
    match *target_ty {
        None => {
            *target_ty = Some(tp);
            Ok(())
        }
        Some(prev) if prev == tp => Ok(()),
        Some(_) => Err("alloc_multi_type_cast"),
    }
}

fn same_byte_ptr_or_slice_to_byte_ptr(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if same_byte_ptr_sign(table, from, to) {
        return true;
    }
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let from_elem = match value::kind(table, table.peeled(fp)) {
        Some(TypeKind::Slice(e)) => table.peeled(*e),
        _ => return false,
    };
    matches!(
        (
            value::kind(table, from_elem),
            value::kind(table, table.peeled(tp))
        ),
        (
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s1,
            }),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s2,
            }),
        ) if s1 == s2
    )
}

fn is_wrapper_aggregate(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if matches!(
            adt_short_name(table, interns, candidate),
            "RawVecInner"
                | "RawVec"
                | "Vec"
                | "IntoIter"
                | "Box"
                | "Unique"
                | "NonNull"
                | "ManuallyDrop"
                | "MaybeUninit"
        ) {
            return true;
        }
        if let Some(desc) = table.get(candidate) {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                return true;
            }
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if variants.len() == 2
                    && variants.iter().any(|v| interns.str(v.name) == Some("Some"))
                    && variants.iter().any(|v| interns.str(v.name) == Some("None"))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// True if `ty` is an opaque **wide** stdlib container (`Vec<T>`, `RawVec<T>`, `Box<T>`,
/// `IntoIter<T>` with `size_of::<T>() > 1`) that may safely cross a function return boundary
/// because any caller unpacking its internal buffer pointer is guarded by Rule 5.
///
/// 1-byte containers (`Vec<u8>`, `Box<u8>`) and element-erased `RawVecInner` are intentionally
/// rejected so a scaled wide pointer can never escape disguised as a 1-byte container.
fn is_returnable_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        let Some(desc) = table.get(candidate) else {
            continue;
        };
        let TypeKind::Adt { args, .. } = &desc.kind else {
            continue;
        };
        let is_container = matches!(
            desc.candidate(),
            RepresentationCandidate::Vec | RepresentationCandidate::Box
        ) || matches!(
            adt_short_name(table, interns, candidate),
            "RawVec" | "Vec" | "IntoIter" | "Box"
        );
        if is_container {
            if let Some(&elem) = args.first() {
                if value::size_of(table, elem).is_some_and(|s| s > 1) {
                    return true;
                }
            }
        }
    }
    false
}

/// True if `ty` is a wide stdlib `Vec<T>` or `RawVec<T>` whose element type matches
/// `(elem_size, eff_from, expected_origin)`. Sealing a scaled byte pointer into such a container
/// outside `in_stdlib_alloc` is safe because Rule 5 (`wide_rawvec_byte_ptrs`) guards any
/// later extraction of its internal `RawVecInner` byte pointer, and `classify_cast` guards any
/// later `*const T -> *const u8` cast.
fn is_sealed_wide_vec_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    elem_size: u64,
    eff_from: TypeId,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    if elem_size <= 1 {
        return false;
    }
    let mut cur = table.peeled(ty);
    if let Some(p) = value::pointee_of(table, cur) {
        cur = table.peeled(p);
    }
    let Some(desc) = table.get(cur) else {
        return false;
    };
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let is_vec_or_rawvec = matches!(desc.candidate(), RepresentationCandidate::Vec)
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(adt_short_name(table, interns, cur), "Vec" | "RawVec"));
    if !is_vec_or_rawvec {
        return false;
    }
    let Some(&elem) = args.first() else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, elem) == Some(ScalarView::IntOrChar(orig));
    }
    if let Some(TypeKind::Float(width)) = value::kind(table, eff_from) {
        return matches!(
            value::kind(table, table.peeled(elem)),
            Some(TypeKind::Float(eb)) if eb == width
        );
    }
    scalar_view_origin(table, elem).is_none() && value::size_of(table, elem) == Some(elem_size)
}

impl<'a> ByteViewFuncCx<'a> {
    /// Checks whether a non-stdlib direct allocator call (`alloc`, `alloc_zeroed`, `realloc`,
    /// `Global::allocate`/`grow`) can expose a pre-retype byte pointer, alias bytes with wide
    /// elements, or retype into multiple/unknown element types.
    ///
    /// Returns `None` ONLY when the returned byte pointer never escapes, is never dereferenced,
    /// written, offset, or sliced as bytes, and every non-null-check/non-dealloc use immediately
    /// casts it to ONE concrete wide typed pointer (`size_of::<T>() > 1`, sized, non-ZST), and for
    /// `Realloc`, the reallocated input pointer traces locally to a `*mut T -> *mut u8` cast for
    /// that exact same `T`.
    fn direct_alloc_escapes(
        &self,
        start: ValueId,
        kind: DirectAllocKind,
        alloc_args: &[ValueId],
    ) -> Option<&'static str> {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        let mut target_ty: Option<TypeId> = None;

        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => return Some("return"),
                    UseSite::OtherTerm => return Some("term"),
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            if self.cell_has_view[*cell] {
                                return Some("cell_view");
                            }
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Field { base, .. }
                            if *base == v
                                && is_alloc_wrapper_ty(
                                    self.table,
                                    self.interns,
                                    self.func.values[*base].ty,
                                    self.std_crate_ids,
                                ) =>
                        {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_alloc_wrapper_ty(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.is_null_or_zero_const(*r))
                            || (*r == v && self.is_null_or_zero_const(*l)) => {}
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            ..
                        } if op
                            .result
                            .is_some_and(|r| self.only_used_for_zero_equality(r)) => {}
                        OpKind::Cast { from, to, .. }
                            if same_byte_ptr_or_slice_to_byte_ptr(self.table, *from, *to) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            to,
                            ..
                        } => {
                            if let Err(why) =
                                record_wide_typed_alloc_target(&mut target_ty, self.table, *to)
                            {
                                return Some(why);
                            }
                        }
                        OpKind::Call { callee, .. } => {
                            match self.classify_direct_alloc_helper_call(
                                callee,
                                self.func.values[v].ty,
                                op.result,
                                &mut target_ty,
                            ) {
                                Ok(CallEffect::Sink) => {}
                                Ok(CallEffect::PropagateToResult) => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                Ok(CallEffect::Escape) => return Some("call"),
                                Err(why) => return Some(why),
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return Some("drop");
                            }
                        }
                        OpKind::Deref(_) => return Some("deref"),
                        OpKind::StoreThrough { .. } => return Some("store_through"),
                        OpKind::Binary { .. } => return Some("binary"),
                        OpKind::Aggregate { .. } => return Some("aggregate"),
                        OpKind::Cast { .. } => return Some("cast"),
                        OpKind::Intrinsic { .. } => return Some("intrinsic"),
                        OpKind::SliceView { .. } => return Some("slice_view"),
                        OpKind::BorrowView { .. } | OpKind::RawView { .. } => return Some("view"),
                        _ => return Some("other_op"),
                    },
                }
            }
        }

        if kind == DirectAllocKind::Realloc {
            let Some(tp) = target_ty else {
                return Some("realloc_no_typed_cast");
            };
            if !self.realloc_old_ptr_matches_type(alloc_args, tp) {
                return Some("realloc_old_ptr_mismatch");
            }
        }
        None
    }

    fn classify_direct_alloc_helper_call(
        &self,
        callee: &RCallee,
        src_ty: TypeId,
        result: Option<ValueId>,
        target_ty: &mut Option<TypeId>,
    ) -> Result<CallEffect, &'static str> {
        match callee {
            RCallee::Nop => Ok(CallEffect::Sink),
            RCallee::Runtime { member, .. } => match self.interns.str(*member).unwrap_or("") {
                "dealloc" | "ptr_is_null" => Ok(CallEffect::Sink),
                _ => Ok(CallEffect::Escape),
            },
            RCallee::Foreign { symbol, .. } => {
                let sym = self.interns.str(*symbol).unwrap_or("");
                if sym.contains("__rust_dealloc") {
                    Ok(CallEffect::Sink)
                } else {
                    Ok(CallEffect::Escape)
                }
            }
            RCallee::Direct { link_name, .. } => {
                let name = self.interns.str(*link_name).unwrap_or("");
                if name.contains("__rust_dealloc") {
                    return Ok(CallEffect::Sink);
                }
                let Some(target) = self.items.get(name) else {
                    return Ok(CallEffect::Escape);
                };
                let dp = target.debug_path.as_str();
                let target_is_std = target.crate_name == "core"
                    || target.crate_name == "alloc"
                    || target.jir.body().is_some_and(|b| {
                        self.std_crate_ids.contains(&b.item().definition.crate_id)
                    });
                if dp.starts_with("alloc::alloc::Global::deallocate")
                    || dp.starts_with("alloc::Global::deallocate")
                    || dp
                        .starts_with("<alloc::alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("alloc::alloc::dealloc")
                    || dp.starts_with("core::ptr::const_ptr::<impl *const T>::is_null")
                    || dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::is_null")
                    || is_safe_std_drop_path(dp)
                    || (target_is_std
                        && (dp.starts_with("std::alloc::Global::deallocate")
                            || dp.starts_with("<std::alloc::Global as ")
                                && dp.ends_with("::deallocate")
                            || dp.starts_with("std::alloc::dealloc")
                            || dp.starts_with("std::ptr::const_ptr::<impl *const T>::is_null")
                            || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::is_null")
                            || dp.ends_with("::deallocate")
                            || dp.ends_with("::deallocate_managed")
                            || dp.ends_with("::dealloc_elems")
                            || dp.contains("rcgjs_typed_dealloc")))
                {
                    return Ok(CallEffect::Sink);
                }
                if !target_is_std {
                    return Ok(CallEffect::Escape);
                }
                let is_non_null = dp.starts_with("core::ptr::non_null::NonNull")
                    || dp.starts_with("std::ptr::non_null::NonNull")
                    || dp.starts_with("ptr::non_null::NonNull");
                let is_unique = dp.starts_with("core::ptr::unique::Unique")
                    || dp.starts_with("std::ptr::unique::Unique")
                    || dp.starts_with("ptr::unique::Unique");
                let is_raw_ptr_cast = dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                    || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                    || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                    || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast");
                if is_non_null
                    && (dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_mut_ptr")
                        || dp.ends_with("::as_non_null_ptr"))
                {
                    return Ok(CallEffect::PropagateToResult);
                }
                if is_non_null && dp.ends_with("::len") {
                    if result
                        .is_none_or(|r| is_pure_metadata_ret(self.table, self.func.values[r].ty))
                    {
                        return Ok(CallEffect::Sink);
                    }
                    return Ok(CallEffect::Escape);
                }
                if is_unique
                    && (dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_non_null_ptr"))
                {
                    return Ok(CallEffect::PropagateToResult);
                }
                if is_raw_ptr_cast
                    || ((is_non_null || is_unique)
                        && (dp.ends_with("::cast") || dp.contains("::cast::<")))
                {
                    let Some(res) = result else {
                        return Ok(CallEffect::Sink);
                    };
                    let res_ty = self.table.peeled(self.func.values[res].ty);
                    if same_byte_ptr_or_slice_to_byte_ptr(
                        self.table,
                        self.table.peeled(src_ty),
                        res_ty,
                    ) {
                        return Ok(CallEffect::PropagateToResult);
                    }
                    record_wide_typed_alloc_target(target_ty, self.table, res_ty)?;
                    return Ok(CallEffect::Sink);
                }
                Ok(CallEffect::Escape)
            }
            _ => Ok(CallEffect::Escape),
        }
    }

    fn realloc_old_ptr_matches_type(&self, alloc_args: &[ValueId], target_tp: TypeId) -> bool {
        let Some(&old_ptr) = alloc_args.iter().find(|&&arg| {
            let peeled = self.table.peeled(self.func.values[arg].ty);
            value::pointee_of(self.table, peeled).is_some_and(|p| !self.table.is_zst(p))
        }) else {
            return false;
        };
        let mut cur = old_ptr;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            let Some(op) = self.def_map[cur] else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Field { base, .. }
                    if is_alloc_wrapper_ty(
                        self.table,
                        self.interns,
                        self.func.values[*base].ty,
                        self.std_crate_ids,
                    ) =>
                {
                    cur = *base;
                }
                OpKind::Aggregate { ty, fields, .. }
                    if is_alloc_wrapper_ty(self.table, self.interns, *ty, self.std_crate_ids) =>
                {
                    let mut ptr_fields = fields.iter().copied().filter(|&f| {
                        let ft = self.table.peeled(self.func.values[f].ty);
                        value::pointee_of(self.table, ft).is_some_and(|p| !self.table.is_zst(p))
                    });
                    let Some(first) = ptr_fields.next() else {
                        return false;
                    };
                    if ptr_fields.next().is_some() {
                        return false;
                    }
                    cur = first;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v,
                    from,
                    to,
                } => {
                    if same_byte_ptr_or_slice_to_byte_ptr(self.table, *from, *to) {
                        cur = *v;
                        continue;
                    }
                    return value::pointee_of(self.table, self.table.peeled(*from))
                        .is_some_and(|fp| self.table.peeled(fp) == target_tp);
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    ..
                } => {
                    let Some(&arg0) = args.first() else {
                        return false;
                    };
                    let name = self.interns.str(*link_name).unwrap_or("");
                    let Some(target) = self.items.get(name) else {
                        return false;
                    };
                    let target_is_std = target.crate_name == "core"
                        || target.crate_name == "alloc"
                        || target.jir.body().is_some_and(|b| {
                            self.std_crate_ids.contains(&b.item().definition.crate_id)
                        });
                    if !target_is_std {
                        return false;
                    }
                    let dp = target.debug_path.as_str();
                    let is_nn = dp.starts_with("core::ptr::non_null::NonNull")
                        || dp.starts_with("std::ptr::non_null::NonNull")
                        || dp.starts_with("ptr::non_null::NonNull");
                    let is_uniq = dp.starts_with("core::ptr::unique::Unique")
                        || dp.starts_with("std::ptr::unique::Unique")
                        || dp.starts_with("ptr::unique::Unique");
                    let is_ptr_cast = dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                        || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast");
                    if (is_nn || is_uniq)
                        && (dp.ends_with("::new_unchecked")
                            || dp.ends_with("::new")
                            || dp.ends_with("::as_ptr")
                            || dp.ends_with("::as_mut_ptr")
                            || dp.ends_with("::as_non_null_ptr"))
                    {
                        cur = arg0;
                        continue;
                    }
                    if is_ptr_cast
                        || ((is_nn || is_uniq)
                            && (dp.ends_with("::cast") || dp.contains("::cast::<")))
                    {
                        let arg0_ty = self.table.peeled(self.func.values[arg0].ty);
                        if value::pointee_of(self.table, arg0_ty)
                            .is_some_and(|fp| self.table.peeled(fp) == target_tp)
                        {
                            return true;
                        }
                        if is_byte_ptr(self.table, arg0_ty) {
                            cur = arg0;
                            continue;
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    /// Checks whether a `scale` / `scale_scalar` result escapes outside wide stdlib container
    /// plumbing (`RawVec`/`Vec`/`Box`/`IntoIter`/`dealloc`/`realloc`), or (when `origin` is
    /// `Some(ScalarOrigin)`) same-type whole-element `compare_bytes(a, b, n) == 0 / != 0`.
    /// Returns `Some(reason)` if it escapes.
    fn scale_value_escapes(
        &self,
        start: ValueId,
        elem_size: u64,
        eff_from: TypeId,
        origin: Option<ScalarOrigin>,
    ) -> Option<&'static str> {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => {
                        let ty = self.func.values[v].ty;
                        if !is_returnable_container(
                            self.table,
                            self.interns,
                            ty,
                            self.std_crate_ids,
                        ) {
                            return Some("return");
                        }
                    }
                    UseSite::OtherTerm => return Some("term"),
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.is_null_or_zero_const(*r))
                            || (*r == v && self.is_null_or_zero_const(*l)) => {}
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            ..
                        } if op
                            .result
                            .is_some_and(|r| self.only_used_for_zero_equality(r)) => {}
                        // Mutability cast `*mut u8 -> *const u8` (same signedness byte ptr).
                        OpKind::Cast { from, to, .. }
                            if same_byte_ptr_sign(self.table, *from, *to) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        // Direct `PtrToPtr` cast back to the exact original scalar/element type:
                        // `__rt.unscale_scalar` / `__rt.unscale` unscales `{ $b, $o, $s: elem_size }`
                        // back to `{ $b, $o }` without needing a byte-view Proxy.
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            to,
                            ..
                        } if matches_exact_unscale_target(
                            self.table, *to, eff_from, elem_size, origin,
                        ) => {}
                        OpKind::Aggregate { ty, .. }
                            if !self.in_stdlib_alloc
                                && is_sealed_wide_vec_container(
                                    self.table,
                                    self.interns,
                                    *ty,
                                    self.std_crate_ids,
                                    elem_size,
                                    eff_from,
                                    origin,
                                ) =>
                        {
                            // Sealed inside a matching wide `Vec<T>` / `RawVec<T>`; Rule 5 guards
                            // any subsequent extraction of its internal `RawVecInner` byte pointer.
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_alloc_wrapper_ty(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Field { .. } => {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::Call { callee, .. } => {
                            match self.classify_stdlib_ptr_call(
                                callee,
                                op.result,
                                Some(elem_size),
                                Some(eff_from),
                                origin,
                            ) {
                                CallEffect::Sink => {}
                                CallEffect::PropagateToResult => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                CallEffect::Escape => return Some("call"),
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if origin.is_some()
                                && self.interns.str(*name) == Some("compare_bytes") =>
                        {
                            let Some(res) = op.result else {
                                return Some("compare_bytes_no_res");
                            };
                            if args.len() < 3 {
                                return Some("compare_bytes_args");
                            }
                            let (Some(o0), Some(o1)) =
                                (self.scalar_origins[args[0]], self.scalar_origins[args[1]])
                            else {
                                return Some("compare_bytes_origin");
                            };
                            if o0 != o1 {
                                return Some("compare_bytes_type_mismatch");
                            }
                            if !self.is_multiple_of_elem_size(args[2], o0.byte_size()) {
                                return Some("compare_bytes_unaligned_count");
                            }
                            if !self.only_used_for_zero_equality(res) {
                                return Some("compare_bytes_ord");
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if origin.is_some()
                                && matches!(
                                    self.interns.str(*name),
                                    Some("copy" | "copy_nonoverlapping")
                                ) =>
                        {
                            if args.len() < 3 {
                                return Some("copy_args");
                            }
                            let (Some(o0), Some(o1)) =
                                (self.scalar_origins[args[0]], self.scalar_origins[args[1]])
                            else {
                                return Some("copy_origin");
                            };
                            if o0 != o1 {
                                return Some("copy_type_mismatch");
                            }
                            if !self.is_multiple_of_elem_size(args[2], o0.byte_size()) {
                                return Some("copy_unaligned_count");
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return Some("drop");
                            }
                        }
                        OpKind::Aggregate { .. } => return Some("aggregate"),
                        OpKind::Cast { .. } => return Some("cast"),
                        OpKind::Intrinsic { .. } => return Some("intrinsic"),
                        OpKind::SetField { .. } => return Some("set_field"),
                        OpKind::StoreThrough { .. } => return Some("store_through"),
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            // Taking a whole-container reference/pointer (`&Vec<T>`, `&mut Vec<T>`,
                            // `&RawVec<T>`) does not expose its internal raw byte pointer directly;
                            // any consumer that unpacks the buffer pointer is guarded by Rule 5.
                            if path.is_empty()
                                && matches!(root, Root::Value(rv) if *rv == v)
                                && wide_vec_or_rawvec_elem_size(
                                    self.table,
                                    self.interns,
                                    self.func.values[v].ty,
                                    self.std_crate_ids,
                                )
                                .is_some()
                            {
                                continue;
                            }
                            return Some("view");
                        }
                        _ => return Some("other_op"),
                    },
                }
            }
        }
        None
    }

    /// Checks whether a byte pointer projected out of a wide `Vec<T>` / `RawVec<T>` escapes
    /// into any operation other than re-casting back to `T` (`unscale`/`unscale_scalar`),
    /// rebuilding `RawVec`/`NonNull`, or calling `RawVecInner`/`dealloc`/`realloc`/`ptr_is_null`.
    fn rawvec_byte_ptr_escapes(&self, start: ValueId, elem_size: u64) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => {
                        let ty = self.func.values[v].ty;
                        if !is_returnable_container(
                            self.table,
                            self.interns,
                            ty,
                            self.std_crate_ids,
                        ) {
                            return true;
                        }
                    }
                    UseSite::OtherTerm => return true,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Field { .. } => {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            if path.iter().any(|p| matches!(p, Proj::Deref)) {
                                return true;
                            }
                            if path.is_empty()
                                && matches!(root, Root::Value(rv) if *rv == v)
                                && wide_vec_or_rawvec_elem_size(
                                    self.table,
                                    self.interns,
                                    self.func.values[v].ty,
                                    self.std_crate_ids,
                                )
                                .is_some()
                            {
                                continue;
                            }
                            if let Some(res) = op.result {
                                queue.push(res);
                            } else {
                                return true;
                            }
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_wrapper_aggregate(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast { from, to, .. } => {
                            if same_byte_ptr_sign(self.table, *from, *to) {
                                if let Some(res) = op.result {
                                    queue.push(res);
                                }
                                continue;
                            }
                            let ok = value::pointee_of(self.table, *to)
                                .and_then(|p| value::size_of(self.table, p))
                                .is_some_and(|s| s == elem_size);
                            if !ok {
                                return true;
                            }
                        }
                        OpKind::Call { callee, .. } => {
                            match self.classify_stdlib_ptr_call(
                                callee,
                                op.result,
                                Some(elem_size),
                                None,
                                None,
                            ) {
                                CallEffect::Sink => {}
                                CallEffect::PropagateToResult => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                CallEffect::Escape => return true,
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return true;
                            }
                        }
                        _ => return true,
                    },
                }
            }
        }
        false
    }
}

fn same_byte_ptr_sign(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    matches!(
        (
            value::kind(table, table.peeled(fp)),
            value::kind(table, table.peeled(tp))
        ),
        (
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s1,
            }),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s2,
            }),
        ) if s1 == s2
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, Carrier, RBlock, SwitchCase, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use rcgjs_object::jir::types::{
        IntFacts, JsFacts, LayoutFacts, TypeDescriptor, VariantDescriptor,
    };

    fn make_desc(id: u128, kind: TypeKind, size: u64, int: Option<(bool, u32)>) -> TypeDescriptor {
        let id = TypeId(id);
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int: int.map(|(signed, bits)| IntFacts {
                    signed,
                    width: rcgjs_object::jir::types::IntWidth::from_bits(bits).unwrap(),
                }),
                is_indirect: false,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: matches!(int, Some((_, 8))),
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn make_func(values: Vec<TypeId>, blocks: Vec<RBlock>) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 999,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
            values: values
                .into_iter()
                .map(|ty| ValueDef {
                    ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                })
                .collect(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(blocks),
        }
    }

    fn op(res: Option<u32>, kind: OpKind) -> Op {
        Op {
            result: res.map(ValueId),
            kind,
            origin: OriginId(0),
        }
    }

    #[test]
    fn reachable_blocks_does_not_misfold_int_not_signed_cmp_or_float_cmp() {
        let mut table = TypeTable::new();
        let t_bool = TypeId(0);
        let t_u8 = TypeId(1);
        let t_i32 = TypeId(2);
        let t_f64 = TypeId(3);
        table.insert(make_desc(0, TypeKind::Bool, 1, None));
        table.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        table.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((true, 32)),
        ));
        table.insert(make_desc(
            3,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
            8,
            None,
        ));

        // Case 1: `!0u8 == 255u8` must NOT fold `!0u8` to `1` and kill the true branch (bb1).
        let f_not = make_func(
            vec![t_u8, t_u8, t_u8, t_bool],
            vec![
                RBlock {
                    params: vec![],
                    plain_ops: vec![
                        op(
                            Some(0),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                        ),
                        op(
                            Some(1),
                            OpKind::Unary {
                                op: UnaryOp::Not,
                                v: ValueId(0),
                                ty: t_u8,
                            },
                        ),
                        op(
                            Some(2),
                            OpKind::Const(ConstTree::Scalar {
                                bits: 255,
                                bytes: 1,
                            }),
                        ),
                        op(
                            Some(3),
                            OpKind::Binary {
                                op: BinaryOp::Eq,
                                l: ValueId(1),
                                r: ValueId(2),
                                ty: t_u8,
                            },
                        ),
                    ],
                    term: RTerm::Switch {
                        scrut: ValueId(3),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
            ],
        );
        let r_not = reachable_blocks(&f_not, &table);
        assert!(
            r_not.contains(&RBlockId(1)),
            "!0u8 branch must remain reachable"
        );
        assert!(r_not.contains(&RBlockId(2)));

        // Case 2: `-1i32 < 0i32` must NOT fold unsigned (0xffffffff < 0 => false) and kill bb1.
        let f_signed = make_func(
            vec![t_i32, t_i32, t_bool],
            vec![
                RBlock {
                    params: vec![],
                    plain_ops: vec![
                        op(
                            Some(0),
                            OpKind::Const(ConstTree::Scalar {
                                bits: 0xffff_ffff,
                                bytes: 4,
                            }),
                        ),
                        op(
                            Some(1),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                        ),
                        op(
                            Some(2),
                            OpKind::Binary {
                                op: BinaryOp::Lt,
                                l: ValueId(0),
                                r: ValueId(1),
                                ty: t_i32,
                            },
                        ),
                    ],
                    term: RTerm::Switch {
                        scrut: ValueId(2),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
            ],
        );
        let r_signed = reachable_blocks(&f_signed, &table);
        assert!(
            r_signed.contains(&RBlockId(1)),
            "-1i32 < 0 branch must remain reachable"
        );

        // Case 3: `-1.0f64 < 0.0f64` must NOT fold IEEE bits unsigned and kill bb1.
        let f_float = make_func(
            vec![t_f64, t_f64, t_bool],
            vec![
                RBlock {
                    params: vec![],
                    plain_ops: vec![
                        op(
                            Some(0),
                            OpKind::Const(ConstTree::Scalar {
                                bits: u128::from((-1.0f64).to_bits()),
                                bytes: 8,
                            }),
                        ),
                        op(
                            Some(1),
                            OpKind::Const(ConstTree::Scalar {
                                bits: u128::from(0.0f64.to_bits()),
                                bytes: 8,
                            }),
                        ),
                        op(
                            Some(2),
                            OpKind::Binary {
                                op: BinaryOp::Lt,
                                l: ValueId(0),
                                r: ValueId(1),
                                ty: t_f64,
                            },
                        ),
                    ],
                    term: RTerm::Switch {
                        scrut: ValueId(2),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
            ],
        );
        let r_float = reachable_blocks(&f_float, &table);
        assert!(
            r_float.contains(&RBlockId(1)),
            "-1.0f64 < 0.0 branch must remain reachable"
        );
    }

    #[test]
    fn user_enum_named_some_is_not_treated_as_stdlib_wrapper() {
        let mut interns = Interns::default();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let mut table = TypeTable::new();
        let std_crate = 100u64;
        let user_crate = 999u64;
        let std_crates = BTreeSet::from([std_crate]);

        let make_opt = |id: u128, crate_id: u64| {
            make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id,
                        local_hash: 42,
                    },
                    args: vec![],
                    kind: rcgjs_object::jir::types::AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: vec![],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: vec![],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                8,
                None,
            )
        };
        table.insert(make_opt(0, std_crate));
        table.insert(make_opt(1, user_crate));

        assert!(is_wrapper_aggregate(
            &table,
            &interns,
            TypeId(0),
            &std_crates
        ));
        assert!(!is_wrapper_aggregate(
            &table,
            &interns,
            TypeId(1),
            &std_crates
        ));
    }

    #[test]
    fn propagate_scalar_origins_intersects_phi_and_cell_paths() {
        let mut table = TypeTable::new();
        let t_u8 = TypeId(0);
        let t_u8_ptr = TypeId(1);
        let t_bool = TypeId(2);
        let t_u32 = TypeId(3);
        let t_f32 = TypeId(4);
        let t_f32_ptr = TypeId(5);
        table.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            None,
        ));
        table.insert(make_desc(
            1,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            8,
            None,
        ));
        table.insert(make_desc(2, TypeKind::Bool, 1, None));
        table.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            None,
        ));
        table.insert(make_desc(
            4,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F32),
            4,
            None,
        ));
        table.insert(make_desc(
            5,
            TypeKind::RawPointer {
                pointee: t_f32,
                mutable: false,
            },
            8,
            None,
        ));

        let u32_origin = ScalarOrigin::Int {
            width: WideIntWidth::W32,
            signed: false,
        };

        // bb0 switches to bb1 (passing v1 = scalar_scale(u32)) or bb2 (passing v2 = non-scale ptr)
        // both jumping to bb3(v3: *const u8). Must-intersection collapses v3 to unknown (absent).
        let f_phi = make_func(
            vec![t_bool, t_u8_ptr, t_u8_ptr, t_u8_ptr],
            vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![],
                    term: RTerm::Switch {
                        scrut: ValueId(0),
                        scrut_ty: t_bool,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(1)])),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(2)])),
                },
                RBlock {
                    params: vec![ValueId(3)],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                },
            ],
        );
        let reached = reachable_blocks(&f_phi, &table);
        let origins = propagate_scalar_origins(
            &f_phi,
            &reached,
            &table,
            &[(ValueId(1), ScalarView::IntOrChar(u32_origin))],
        );
        assert_eq!(origins[ValueId(1)], Some(u32_origin));
        assert_eq!(
            origins[ValueId(3)],
            None,
            "phi joining u32-scaled ptr with unknown ptr must collapse to Top"
        );

        // Hardening check: casting a u32-scaled pointer to *const f32 must NOT match u32 origin.
        assert!(!matches_unscale_target(
            &table,
            t_f32_ptr,
            Some(4),
            Some(u32_origin)
        ));
        let t_u32_ptr = TypeId(6);
        table.insert(make_desc(
            6,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            8,
            None,
        ));
        assert!(matches_unscale_target(
            &table,
            t_u32_ptr,
            Some(4),
            Some(u32_origin)
        ));
    }

    #[test]
    fn sealed_wide_vec_container_enforces_std_identity_and_element_match() {
        let mut interns = Interns::default();
        let s_vec = interns.intern_str("Vec");
        let mut table = TypeTable::new();
        let std_crate = 100u64;
        let user_crate = 999u64;
        let std_crates = BTreeSet::from([std_crate]);

        let t_u8 = TypeId(0);
        let t_u16 = TypeId(1);
        let t_i16 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_f32 = TypeId(4);
        let t_f64 = TypeId(5);
        let t_rc_like = TypeId(6);
        table.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        table.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
            Some((false, 16)),
        ));
        table.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
            Some((true, 16)),
        ));
        table.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        table.insert(make_desc(
            4,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F32),
            4,
            None,
        ));
        table.insert(make_desc(
            5,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
            8,
            None,
        ));
        table.insert(make_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 77,
                },
                args: vec![],
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: rcgjs_object::jir::StrId(0),
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            4,
            None,
        ));

        let make_vec = |id: u128, crate_id: u64, elem: TypeId| {
            make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id,
                        local_hash: 10,
                    },
                    args: vec![elem],
                    kind: rcgjs_object::jir::types::AdtKind::Struct {
                        name: s_vec,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                24,
                None,
            )
        };
        let v_u8 = TypeId(10);
        let v_u16 = TypeId(11);
        let v_i16 = TypeId(12);
        let v_u32 = TypeId(13);
        let v_f32 = TypeId(14);
        let v_rc = TypeId(15);
        let v_user_u16 = TypeId(16);
        table.insert(make_vec(10, std_crate, t_u8));
        table.insert(make_vec(11, std_crate, t_u16));
        table.insert(make_vec(12, std_crate, t_i16));
        table.insert(make_vec(13, std_crate, t_u32));
        table.insert(make_vec(14, std_crate, t_f32));
        table.insert(make_vec(15, std_crate, t_rc_like));
        table.insert(make_vec(16, user_crate, t_u16));

        let u16_origin = ScalarOrigin::Int {
            width: WideIntWidth::W16,
            signed: false,
        };
        // Scalar u16 origin only seals into std Vec<u16>.
        assert!(is_sealed_wide_vec_container(
            &table,
            &interns,
            v_u16,
            &std_crates,
            2,
            t_u16,
            Some(u16_origin)
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_i16,
            &std_crates,
            2,
            t_u16,
            Some(u16_origin)
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_u8,
            &std_crates,
            2,
            t_u16,
            Some(u16_origin)
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_user_u16,
            &std_crates,
            2,
            t_u16,
            Some(u16_origin)
        ));
        // Float f32 only seals into std Vec<f32>, never Vec<u32> or Vec<RcLike>.
        assert!(is_sealed_wide_vec_container(
            &table,
            &interns,
            v_f32,
            &std_crates,
            4,
            t_f32,
            None
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_u32,
            &std_crates,
            4,
            t_f32,
            None
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_rc,
            &std_crates,
            4,
            t_f32,
            None
        ));
        // Non-scalar 4-byte Rc-like seals into std Vec<RcLike>, never Vec<u32> or Vec<f32>.
        assert!(is_sealed_wide_vec_container(
            &table,
            &interns,
            v_rc,
            &std_crates,
            4,
            t_rc_like,
            None
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_u32,
            &std_crates,
            4,
            t_rc_like,
            None
        ));
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_f32,
            &std_crates,
            4,
            t_rc_like,
            None
        ));
        // 8-byte float mismatch rejected.
        assert!(!is_sealed_wide_vec_container(
            &table,
            &interns,
            v_f32,
            &std_crates,
            8,
            t_f64,
            None
        ));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "constructs synthetic JIR fixtures for unscale, aligned copy, and local-scalar byte copy"
    )]
    fn same_origin_aligned_copy_and_unscale_cast_do_not_escape_and_local_scalar_byte_copy_detected()
    {
        use mires_jir_ssa::repr::CellDef;

        let mut interns = Interns::default();
        let sym_copy = interns.intern_str("copy_nonoverlapping");
        let t_u8 = TypeId(0);
        let t_u16 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u8_ptr = TypeId(3);
        let t_u8_mut_ptr = TypeId(4);
        let t_u16_ptr = TypeId(5);
        let t_u16_mut_ptr = TypeId(6);
        let t_u32_ptr = TypeId(7);

        interns.types.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
            Some((false, 16)),
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
            None,
        ));
        interns.types.insert(make_desc(
            4,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            4,
            None,
        ));
        interns.types.insert(make_desc(
            5,
            TypeKind::RawPointer {
                pointee: t_u16,
                mutable: false,
            },
            4,
            None,
        ));
        interns.types.insert(make_desc(
            6,
            TypeKind::RawPointer {
                pointee: t_u16,
                mutable: true,
            },
            4,
            None,
        ));
        interns.types.insert(make_desc(
            7,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            4,
            None,
        ));

        // Case 1: encoding_rs-style `u16::from_le_bytes` local-scalar `copy_nonoverlapping(src_u8, &mut local_u16 as *mut u8, 2)`.
        let mut f_le = make_func(
            vec![t_u8_ptr, t_u16, t_u16_mut_ptr, t_u8_mut_ptr, t_u32, t_u16],
            vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 2 }),
                    ),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_u16_mut_ptr,
                            to: t_u8_mut_ptr,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_copy,
                            types: vec![t_u8],
                            args: vec![ValueId(0), ValueId(3), ValueId(4)],
                            fallback: None,
                            track_caller: rcgjs_object::jir::CallerLocation::default(),
                        },
                    ),
                    op(Some(5), OpKind::CellLoad(CellId(0))),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }],
        );
        f_le.cells.push(CellDef {
            ty: t_u16,
            origin: OriginId(0),
            boxed: true,
        });
        let hits = find_local_scalar_byte_copies(&f_le, &interns);
        assert_eq!(hits.len(), 1, "expected 1 local scalar byte copy: {hits:?}");
        assert_eq!(hits[0].cast_val, ValueId(3));
        assert_eq!(hits[0].cell, CellId(0));
        assert_eq!(hits[0].kind, LocalScalarByteCopyKind::LoadFromBytes);
        assert_eq!(hits[0].bits, 16);
        assert!(!hits[0].signed);
        assert_eq!(hits[0].width, 2);

        // Wrong byte count (3 != 2) must be rejected.
        let mut f_bad_count = f_le.clone();
        f_bad_count.blocks[RBlockId(0)].plain_ops[5] = op(
            Some(4),
            OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
        );
        assert!(find_local_scalar_byte_copies(&f_bad_count, &interns).is_empty());

        // Case 2: same-origin aligned `copy_nonoverlapping` (`*const u16 -> *const u8` into
        // `*mut u16 -> *mut u8`, count = 4) and direct `PtrToPtr` cast back to `*const u16`
        // are already lowered cleanly without `scale_scalar` -> must NOT escape.
        let f_same = make_func(
            vec![
                t_u16_ptr,
                t_u16_mut_ptr,
                t_u8_ptr,
                t_u8_mut_ptr,
                t_u32,
                t_u16_ptr,
            ],
            vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_u16_ptr,
                            to: t_u8_ptr,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_u16_mut_ptr,
                            to: t_u8_mut_ptr,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_copy,
                            types: vec![t_u8],
                            args: vec![ValueId(2), ValueId(3), ValueId(4)],
                            fallback: None,
                            track_caller: rcgjs_object::jir::CallerLocation::default(),
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_u8_ptr,
                            to: t_u16_ptr,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }],
        );
        let reached = reachable_blocks(&f_same, &interns.types);
        let ValueUses {
            uses,
            cell_reads,
            cell_has_view,
        } = collect_value_uses(&f_same, &reached);
        let def_map = collect_def_map(&f_same, &reached);
        let zero_consts = collect_zero_consts(&f_same, &reached);
        let u_consts = collect_unsigned_consts(&f_same, &interns.types, &reached);
        let u16_orig = ScalarOrigin::Int {
            width: WideIntWidth::W16,
            signed: false,
        };
        let scalar_origins = propagate_scalar_origins(
            &f_same,
            &reached,
            &interns.types,
            &[
                (ValueId(2), ScalarView::IntOrChar(u16_orig)),
                (ValueId(3), ScalarView::IntOrChar(u16_orig)),
            ],
        );
        let empty_items = BTreeMap::new();
        let empty_std = BTreeSet::new();
        // Verify via `matches_exact_unscale_target` and `copy_nonoverlapping` handling:
        assert!(matches_exact_unscale_target(
            &interns.types,
            t_u16_ptr,
            t_u16,
            2,
            Some(u16_orig)
        ));
        assert!(!matches_exact_unscale_target(
            &interns.types,
            t_u32_ptr,
            t_u16,
            2,
            Some(u16_orig)
        ));
        let dummy_link = LinkItem {
            name: JsName::new("f_same".to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: "demo::f_same".to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: rcgjs_object::object::ItemMap::default(),
            dts: None,
            optimization: rcgjs_object::item::OptimizationInfo::default(),
            allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
            jir: rcgjs_object::item::LinkJir::default(),
        };
        let cx = ByteViewFuncCx {
            item: &dummy_link,
            func: &f_same,
            table: &interns.types,
            interns: &interns,
            items: &empty_items,
            std_crate_ids: &empty_std,
            in_stdlib_alloc: false,
            reached,
            def_map,
            uses,
            cell_reads,
            cell_has_view,
            zero_consts,
            u_consts,
            scalar_origins,
            debug: false,
        };
        assert_eq!(
            cx.scale_value_escapes(ValueId(2), 2, t_u16, Some(u16_orig)),
            None,
            "same-origin aligned copy_nonoverlapping + exact unscale cast must not escape"
        );
        assert_eq!(
            cx.scale_value_escapes(ValueId(3), 2, t_u16, Some(u16_orig)),
            None
        );

        // Phase-2 verified local-scalar byte copy: `f_le` (plain byte ptr -> local u16) is
        // lowered inline to bitwise LE loads/stores by `ptr.rs` + `intrinsics.rs`, so it must be
        // excluded from `scalar_byte_views` and allow `elide_scale_scalar = true`.
        let le_hazards = analyze_func(
            &dummy_link,
            &f_le,
            &interns,
            &empty_items,
            &empty_std,
            false,
        );
        assert!(!le_hazards.raw_byte_derefs);
        assert!(
            !le_hazards.scalar_byte_views,
            "verified local_scalar_byte_copy must be excluded from scalar_byte_views in Phase 2"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained MIR fixture covering positive and fail-closed cases"
    )]
    fn local_scalar_byte_copy_supports_partial_u64_store_multi_cast_and_rejects_escapes() {
        use mires_jir_ssa::repr::CellDef;
        let mut interns = Interns::new();
        let sym_copy = interns.intern_str("copy_nonoverlapping");
        let t_u8 = TypeId(0);
        let t_u64 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u8_mut_ptr = TypeId(3);
        let t_u8_ptr = TypeId(4);
        let t_u64_ptr = TypeId(5);
        let t_u64_mut_ptr = TypeId(6);
        let t_f64 = TypeId(7);
        let t_f64_ptr = TypeId(8);

        interns.types.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            Some((false, 8)),
        ));
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            8,
            Some((false, 64)),
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            Some((false, 32)),
        ));
        for (id, pointee, mutable) in [
            (3, t_u8, true),
            (4, t_u8, false),
            (5, t_u64, false),
            (6, t_u64, true),
            (8, t_f64, false),
        ] {
            interns.types.insert(make_desc(
                id,
                TypeKind::RawPointer { pointee, mutable },
                4,
                None,
            ));
        }
        interns.types.insert(make_desc(
            7,
            TypeKind::Float(rcgjs_object::jir::types::FloatWidth::F64),
            8,
            None,
        ));

        let dummy_link = LinkItem {
            name: JsName::new("zmij_store".to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: "demo::zmij_store".to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: rcgjs_object::object::ItemMap::default(),
            dts: None,
            optimization: rcgjs_object::item::OptimizationInfo::default(),
            allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
            jir: rcgjs_object::item::LinkJir::default(),
        };

        // 1. Partial prefix StoreToBytes (`copy_count = 5` on local `u64`, as in `zmij`).
        let mut f_partial = make_func(
            vec![t_u8_mut_ptr, t_u64, t_u64_ptr, t_u8_ptr, t_u32],
            vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_u64_ptr,
                            to: t_u8_ptr,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_copy,
                            types: vec![t_u8],
                            args: vec![ValueId(3), ValueId(0), ValueId(4)],
                            fallback: None,
                            track_caller: rcgjs_object::jir::CallerLocation::default(),
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }],
        );
        f_partial.cells.push(CellDef {
            ty: t_u64,
            origin: OriginId(0),
            boxed: true,
        });
        let hits = find_local_scalar_byte_copies(&f_partial, &interns);
        assert_eq!(hits.len(), 1, "expected partial u64 store hit: {hits:?}");
        assert_eq!(hits[0].kind, LocalScalarByteCopyKind::StoreToBytes);
        assert_eq!(hits[0].width, 8);
        assert_eq!(hits[0].copy_count, 5);
        assert_eq!(hits[0].bits, 64);
        let partial_hazards = analyze_func(
            &dummy_link,
            &f_partial,
            &interns,
            &BTreeMap::new(),
            &BTreeSet::new(),
            false,
        );
        assert!(!partial_hazards.raw_byte_derefs && !partial_hazards.scalar_byte_views);

        // 2. Fail-closed: `copy_count = 0` or `9` (> width) MUST be rejected.
        for bad in [0u128, 9u128] {
            let mut f_bad = f_partial.clone();
            f_bad.blocks[RBlockId(0)].plain_ops[4] = op(
                Some(4),
                OpKind::Const(ConstTree::Scalar {
                    bits: bad,
                    bytes: 4,
                }),
            );
            assert!(
                find_local_scalar_byte_copies(&f_bad, &interns).is_empty(),
                "count {bad} must fail closed"
            );
        }

        // 3. Fail-closed: partial LoadFromBytes (`5 != 8`) MUST be rejected.
        let mut f_partial_load = make_func(
            vec![t_u8_ptr, t_u64_mut_ptr, t_u8_mut_ptr, t_u32],
            vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        Some(1),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_u64_mut_ptr,
                            to: t_u8_mut_ptr,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_copy,
                            types: vec![t_u8],
                            args: vec![ValueId(0), ValueId(2), ValueId(3)],
                            fallback: None,
                            track_caller: rcgjs_object::jir::CallerLocation::default(),
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }],
        );
        f_partial_load.cells.push(CellDef {
            ty: t_u64,
            origin: OriginId(0),
            boxed: true,
        });
        assert!(find_local_scalar_byte_copies(&f_partial_load, &interns).is_empty());

        // 4. Fail-closed: sibling RawView of the same cell escaping to Return rejects the cell.
        let mut f_escape = f_partial.clone();
        f_escape.values.push(ValueDef {
            ty: t_u64_ptr,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        f_escape.blocks[RBlockId(0)].plain_ops.push(op(
            Some(5),
            OpKind::RawView {
                root: Root::Cell(CellId(0)),
                path: vec![],
                mutable: false,
            },
        ));
        f_escape.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));
        assert!(find_local_scalar_byte_copies(&f_escape, &interns).is_empty());

        // 5. Multi-cast on the same cell (two non-escaping casts, both in StoreToBytes) succeeds.
        let mut f_multi = f_partial.clone();
        f_multi.values.push(ValueDef {
            ty: t_u64_ptr,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        f_multi.values.push(ValueDef {
            ty: t_u8_ptr,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        f_multi.blocks[RBlockId(0)].plain_ops.extend([
            op(
                Some(5),
                OpKind::RawView {
                    root: Root::Cell(CellId(0)),
                    path: vec![],
                    mutable: false,
                },
            ),
            op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(5),
                    from: t_u64_ptr,
                    to: t_u8_ptr,
                },
            ),
            op(
                None,
                OpKind::Intrinsic {
                    name: sym_copy,
                    types: vec![t_u8],
                    args: vec![ValueId(6), ValueId(0), ValueId(4)],
                    fallback: None,
                    track_caller: rcgjs_object::jir::CallerLocation::default(),
                },
            ),
        ]);
        assert_eq!(find_local_scalar_byte_copies(&f_multi, &interns).len(), 2);

        // 6. Fail-closed: float (`f64`) local cell is NOT lowered by integer LE path.
        let mut f_float = make_func(
            vec![t_u8_mut_ptr, t_f64, t_f64_ptr, t_u8_ptr, t_u32],
            vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_f64_ptr,
                            to: t_u8_ptr,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                    ),
                    op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_copy,
                            types: vec![t_u8],
                            args: vec![ValueId(3), ValueId(0), ValueId(4)],
                            fallback: None,
                            track_caller: rcgjs_object::jir::CallerLocation::default(),
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }],
        );
        f_float.cells.push(CellDef {
            ty: t_f64,
            origin: OriginId(0),
            boxed: true,
        });
        assert!(find_local_scalar_byte_copies(&f_float, &interns).is_empty());
    }

    #[test]
    fn dead_typed_swap_fallback_is_not_enqueued_and_std_paths_require_auth() {
        assert!(intrinsic_never_uses_fallback("typed_swap_nonoverlapping"));
        assert!(intrinsic_never_uses_fallback("copy_nonoverlapping"));
        assert!(intrinsic_never_uses_fallback("read_via_copy"));
        assert!(!intrinsic_never_uses_fallback("unknown_fallback_intrinsic"));

        let make_link = |name: &str, crate_name: &str, debug_path: &str, crate_id: u64| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            order: None,
            map: rcgjs_object::object::ItemMap::default(),
            dts: None,
            optimization: rcgjs_object::item::OptimizationInfo::default(),
            allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
            jir: {
                let body = rcgjs_object::jir::semantic::Body::Function(
                    rcgjs_object::jir::semantic::FnBody {
                        item: rcgjs_object::jir::semantic::ItemId {
                            definition: DefinitionId {
                                crate_id,
                                local_hash: 1,
                            },
                            instantiation: 1,
                        },
                        locals: rcgjs_object::index_vec::IndexVec::new(),
                        blocks: rcgjs_object::index_vec::IndexVec::new(),
                        semantic: rcgjs_object::jir::semantic::BodySemantic::Ordinary,
                        signature: Signature {
                            arguments: vec![],
                            result: TypeId(0),
                            abi: AbiSignature::default(),
                        },
                    },
                );
                let summary = rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                );
                rcgjs_object::item::LinkJir::from_decoded(
                    summary,
                    body,
                    rcgjs_object::jir::origin::OriginTable::empty(
                        rcgjs_object::jir::interns::StrId(0),
                    ),
                    std::sync::Arc::new(Interns::default()),
                    crate::opts::StrRepr::Bytes,
                )
            },
        };

        let std_ids = BTreeSet::from([42u64]);
        let std_global = make_link(
            "alloc_global",
            "alloc",
            "<std::alloc::Global as core::alloc::Allocator>::allocate",
            42,
        );
        let user_spoof = make_link(
            "user_global",
            "evil_user",
            "<std::alloc::Global as core::alloc::Allocator>::allocate",
            999,
        );
        assert!(is_stdlib_alloc_wrapper(&std_global, &std_ids));
        assert!(
            !is_stdlib_alloc_wrapper(&user_spoof, &std_ids),
            "unauthenticated user crate must NOT be treated as stdlib alloc wrapper"
        );
        assert!(is_safe_std_drop_path(
            "std::ptr::drop_in_place<std::vec::Vec<u8>>"
        ));
        assert!(!is_safe_std_drop_path(
            "user_crate::ptr::drop_in_place<user_crate::vec::Vec<u8>>"
        ));

        // Verify `ByteViewReachPolicy::expand` skips `fallback` on `typed_swap_nonoverlapping`
        // while still enqueueing `fallback` on an unknown intrinsic.
        let mut interns = Interns::new();
        let sym_typed_swap = interns.intern_str("typed_swap_nonoverlapping");
        let sym_unknown = interns.intern_str("custom_fallback_intrinsic");
        let fb_name_str = "core$ptr$swap_nonoverlapping$h0123456789abcdef";
        let sym_fb = interns.intern_str(fb_name_str);
        let fb_ref = rcgjs_object::jir::semantic::DirectItemRef {
            item: rcgjs_object::jir::semantic::ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            link_name: sym_fb,
        };
        let caller_native_name = JsName::new("caller_native".to_owned());
        let caller_unknown_name = JsName::new("caller_unknown".to_owned());
        let fb_js_name = JsName::new(fb_name_str.to_owned());

        let f_native = make_func(
            vec![],
            vec![RBlock {
                params: vec![],
                plain_ops: vec![op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_typed_swap,
                        types: vec![],
                        args: vec![],
                        fallback: Some(fb_ref),
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                )],
                term: RTerm::Return(None),
            }],
        );
        let f_unknown = make_func(
            vec![],
            vec![RBlock {
                params: vec![],
                plain_ops: vec![op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_unknown,
                        types: vec![],
                        args: vec![],
                        fallback: Some(fb_ref),
                        track_caller: rcgjs_object::jir::CallerLocation::default(),
                    },
                )],
                term: RTerm::Return(None),
            }],
        );

        let shared_interns = std::sync::Arc::new(interns);
        let mut caller_native_item = make_link("caller_native", "demo", "demo::caller_native", 7);
        caller_native_item
            .jir
            .use_shared_interns(std::sync::Arc::clone(&shared_interns));
        caller_native_item.refs.insert(fb_js_name.clone());
        let mut caller_unknown_item =
            make_link("caller_unknown", "demo", "demo::caller_unknown", 7);
        caller_unknown_item
            .jir
            .use_shared_interns(std::sync::Arc::clone(&shared_interns));
        caller_unknown_item.refs.insert(fb_js_name.clone());
        let fb_item = make_link(fb_name_str, "core", "core::ptr::swap_nonoverlapping", 2);

        let mut table = BTreeMap::new();
        table.insert(caller_native_name.clone(), caller_native_item);
        table.insert(caller_unknown_name.clone(), caller_unknown_item);
        table.insert(fb_js_name.clone(), fb_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(caller_native_name.clone(), Ok(f_native));
        funcs.insert(caller_unknown_name.clone(), Ok(f_unknown));
        funcs.insert(
            fb_js_name.clone(),
            Ok(make_func(
                vec![],
                vec![RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(None),
                }],
            )),
        );

        let native_bodies = BTreeMap::new();
        let mut policy = ByteViewReachPolicy {
            table: &table,
            funcs: &funcs,
            native_bodies: &native_bodies,
            vtables: build_vtable_ref_map(&table),
        };

        let mut enqueued_native = Vec::new();
        policy.expand(&caller_native_name, &mut |n| enqueued_native.push(n));
        assert!(
            enqueued_native.is_empty(),
            "dead fallback of natively-lowered typed_swap_nonoverlapping must not be enqueued: {enqueued_native:?}"
        );

        let mut enqueued_unknown = Vec::new();
        policy.expand(&caller_unknown_name, &mut |n| enqueued_unknown.push(n));
        assert_eq!(
            enqueued_unknown,
            vec![fb_js_name],
            "unknown intrinsic fallback MUST still be enqueued fail-closed"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "comprehensive positive and adversarial fixtures for typed custom allocators"
    )]
    fn typed_custom_allocator_stays_proxy_free_and_fails_closed_on_byte_hazards() {
        use mires_jir_ssa::repr::CellDef;
        use rcgjs_object::jir::origin::CallerLocation;
        use rcgjs_object::jir::semantic::CallSemantic;

        #[derive(Clone, Copy, Debug)]
        enum AllocCase {
            // Positive:
            AllocNullCheckAndSingleWideCast,
            AllocViaNonNullCastToWideStruct,
            ReallocSameWideStruct,
            DeallocWideStruct,
            // Adversarial:
            DerefByteAfterWideCast,
            StoreByteBeforeWideCast,
            ByteOffsetBeforeWideCast,
            EscapeViaReturn,
            EscapeViaUserAggregate,
            MultiTypeWideCasts,
            CastToOneByteBool,
            ReallocOpaqueOldPtr,
            ReallocMismatchedType,
            AddressTakenCellEscape,
            UnknownCalleeEscape,
        }

        let run = |case: AllocCase| -> ByteViewHazard {
            let mut interns = Interns::new();
            let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
            let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
            let sym_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
            let sym_nn_new = interns.intern_str("core$ptr$non_null$NonNull$new");
            let sym_nn_cast = interns.intern_str("core$ptr$non_null$NonNull$cast");
            let sym_unknown = interns.intern_str("user$mystery_sink");
            let s_some = interns.intern_str("Some");
            let s_none = interns.intern_str("None");
            let s_nn = interns.intern_str("NonNull");
            let s_wide = interns.intern_str("WideItem");
            let s_raw_table = interns.intern_str("RawTableInner");

            let std_crate = 2u64;
            let user_crate = 77u64;
            let std_crates = BTreeSet::from([std_crate]);

            let t_u8 = TypeId(0);
            let t_u32 = TypeId(1);
            let t_f32 = TypeId(2);
            let t_u64 = TypeId(3);
            let t_bool = TypeId(4);
            let t_usize = TypeId(5);
            let t_ptr_u8 = TypeId(6);
            let t_ptr_u32 = TypeId(7);
            let t_ptr_f32 = TypeId(8);
            let t_ptr_u64 = TypeId(9);
            let t_ptr_bool = TypeId(10);
            let t_wide = TypeId(11);
            let t_ptr_wide = TypeId(12);
            let t_nn_u8 = TypeId(13);
            let t_opt_nn_u8 = TypeId(14);
            let t_nn_wide = TypeId(15);
            let t_raw_table = TypeId(16);
            let t_ptr_ptr_u8 = TypeId(17);

            interns.types.insert(make_desc(
                0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                Some((false, 8)),
            ));
            interns.types.insert(make_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                Some((false, 32)),
            ));
            interns
                .types
                .insert(make_desc(2, TypeKind::Float(FloatWidth::F32), 4, None));
            interns.types.insert(make_desc(
                3,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W64,
                },
                8,
                Some((false, 64)),
            ));
            interns.types.insert(make_desc(4, TypeKind::Bool, 1, None));
            interns.types.insert(make_desc(
                5,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                Some((false, 32)),
            ));
            for (id, pointee) in [
                (6, t_u8),
                (7, t_u32),
                (8, t_f32),
                (9, t_u64),
                (10, t_bool),
                (12, t_wide),
                (17, t_ptr_u8),
            ] {
                interns.types.insert(make_desc(
                    id,
                    TypeKind::RawPointer {
                        pointee,
                        mutable: true,
                    },
                    4,
                    None,
                ));
            }
            let mut wide_desc = make_desc(
                11,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 500,
                    },
                    args: vec![],
                    kind: AdtKind::Struct {
                        name: s_wide,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                16,
                None,
            );
            wide_desc.js.is_indirect = true;
            interns.types.insert(wide_desc);

            let mut nn_u8_desc = make_desc(
                13,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: 600,
                    },
                    args: vec![t_u8],
                    kind: AdtKind::Struct {
                        name: s_nn,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                4,
                None,
            );
            nn_u8_desc.js.peeled = t_ptr_u8;
            interns.types.insert(nn_u8_desc);

            interns.types.insert(make_desc(
                14,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: 601,
                    },
                    args: vec![t_nn_u8],
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: vec![],
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: vec![rcgjs_object::jir::types::FieldDescriptor {
                                    key: rcgjs_object::jir::types::FieldKey::Index(0),
                                    ty: t_nn_u8,
                                    offset: 0,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                4,
                None,
            ));

            let mut nn_wide_desc = make_desc(
                15,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: std_crate,
                        local_hash: 600,
                    },
                    args: vec![t_wide],
                    kind: AdtKind::Struct {
                        name: s_nn,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                4,
                None,
            );
            nn_wide_desc.js.peeled = t_ptr_wide;
            interns.types.insert(nn_wide_desc);

            let mut rt_desc = make_desc(
                16,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 700,
                    },
                    args: vec![],
                    kind: AdtKind::Struct {
                        name: s_raw_table,
                        fields: vec![],
                    },
                    meta: rcgjs_object::jir::types::AdtMeta::default(),
                },
                8,
                None,
            );
            rt_desc.js.is_indirect = true;
            interns.types.insert(rt_desc);

            let mk_item = |name: &str, crate_name: &str, dp: &str| LinkItem {
                name: JsName::new(name.to_owned()),
                kind: rcgjs_object::item::ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: rcgjs_object::item::Linkage::internal(),
                debug_path: dp.to_owned(),
                crate_name: crate_name.to_owned(),
                order: None,
                map: rcgjs_object::object::ItemMap::default(),
                dts: None,
                optimization: rcgjs_object::item::OptimizationInfo::default(),
                allocator_provider: rcgjs_object::item::AllocatorProvider::default(),
                jir: rcgjs_object::item::LinkJir::default(),
            };
            let user_item = mk_item("smallvec$try_grow", "custom_vec", "custom_vec::try_grow");
            let mut items = BTreeMap::new();
            items.insert(
                JsName::new("core$ptr$non_null$NonNull$new".to_owned()),
                mk_item(
                    "core$ptr$non_null$NonNull$new",
                    "core",
                    "core::ptr::non_null::NonNull::<u8>::new",
                ),
            );
            items.insert(
                JsName::new("core$ptr$non_null$NonNull$cast".to_owned()),
                mk_item(
                    "core$ptr$non_null$NonNull$cast",
                    "core",
                    "core::ptr::non_null::NonNull::<u8>::cast::<WideItem>",
                ),
            );
            items.insert(
                JsName::new("user$mystery_sink".to_owned()),
                mk_item(
                    "user$mystery_sink",
                    "custom_vec",
                    "custom_vec::mystery_sink",
                ),
            );

            let foreign_call = |res: Option<u32>, sym, args: Vec<ValueId>| {
                op(
                    res,
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 1,
                            },
                            symbol: sym,
                        },
                        args,
                        track_caller: CallerLocation::default(),
                        semantic: CallSemantic::Ordinary,
                    },
                )
            };
            let direct_call = |res: Option<u32>, sym, args: Vec<ValueId>| {
                op(
                    res,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: std_crate,
                                    local_hash: 1,
                                },
                                instantiation: 1,
                            },
                            link_name: sym,
                        },
                        args,
                        track_caller: CallerLocation::default(),
                        semantic: CallSemantic::Ordinary,
                    },
                )
            };

            let mut cells: IndexVec<CellId, CellDef> = IndexVec::new();
            let (values, params, ops, term) = match case {
                AllocCase::AllocNullCheckAndSingleWideCast => (
                    vec![t_usize, t_ptr_u8, t_usize, t_usize, t_bool, t_ptr_u32],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_usize,
                            },
                        ),
                        op(
                            Some(3),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                        ),
                        op(
                            Some(4),
                            OpKind::Binary {
                                op: BinaryOp::Eq,
                                l: ValueId(2),
                                r: ValueId(3),
                                ty: t_usize,
                            },
                        ),
                        op(
                            Some(5),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(5))),
                ),
                AllocCase::AllocViaNonNullCastToWideStruct => (
                    vec![t_usize, t_ptr_u8, t_opt_nn_u8, t_usize, t_nn_u8, t_nn_wide],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        direct_call(Some(2), sym_nn_new, vec![ValueId(1)]),
                        op(Some(3), OpKind::Discriminant(ValueId(2))),
                        op(
                            Some(4),
                            OpKind::Field {
                                base: ValueId(2),
                                variant: Some(1),
                                field: 0,
                            },
                        ),
                        direct_call(Some(5), sym_nn_cast, vec![ValueId(4)]),
                    ],
                    RTerm::Return(Some(ValueId(5))),
                ),
                AllocCase::ReallocSameWideStruct => (
                    vec![
                        t_ptr_wide, t_usize, t_ptr_u8, t_ptr_u8, t_usize, t_usize, t_bool,
                        t_ptr_wide,
                    ],
                    vec![ValueId(0), ValueId(1)],
                    vec![
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: t_ptr_wide,
                                to: t_ptr_u8,
                            },
                        ),
                        foreign_call(Some(3), sym_realloc, vec![ValueId(2), ValueId(1)]),
                        op(
                            Some(4),
                            OpKind::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                v: ValueId(3),
                                from: t_ptr_u8,
                                to: t_usize,
                            },
                        ),
                        op(
                            Some(5),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                        ),
                        op(
                            Some(6),
                            OpKind::Binary {
                                op: BinaryOp::Eq,
                                l: ValueId(4),
                                r: ValueId(5),
                                ty: t_usize,
                            },
                        ),
                        op(
                            Some(7),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(3),
                                from: t_ptr_u8,
                                to: t_ptr_wide,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(7))),
                ),
                AllocCase::DeallocWideStruct => (
                    vec![t_ptr_wide, t_ptr_u8],
                    vec![ValueId(0)],
                    vec![
                        op(
                            Some(1),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: t_ptr_wide,
                                to: t_ptr_u8,
                            },
                        ),
                        foreign_call(None, sym_dealloc, vec![ValueId(1)]),
                    ],
                    RTerm::Return(None),
                ),
                AllocCase::DerefByteAfterWideCast => (
                    vec![t_usize, t_ptr_u8, t_ptr_u32, t_u8],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                        op(Some(3), OpKind::Deref(ValueId(1))),
                    ],
                    RTerm::Return(Some(ValueId(3))),
                ),
                AllocCase::StoreByteBeforeWideCast => (
                    vec![t_usize, t_ptr_u8, t_u8, t_ptr_u32],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 1 }),
                        ),
                        op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(1),
                                v: ValueId(2),
                            },
                        ),
                        op(
                            Some(3),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(3))),
                ),
                AllocCase::ByteOffsetBeforeWideCast => (
                    vec![t_usize, t_ptr_u8, t_ptr_u8, t_ptr_wide],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(1),
                                r: ValueId(0),
                                ty: t_ptr_u8,
                            },
                        ),
                        op(
                            Some(3),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(2),
                                from: t_ptr_u8,
                                to: t_ptr_wide,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(3))),
                ),
                AllocCase::EscapeViaReturn => (
                    vec![t_usize, t_ptr_u8],
                    vec![ValueId(0)],
                    vec![foreign_call(Some(1), sym_alloc, vec![ValueId(0)])],
                    RTerm::Return(Some(ValueId(1))),
                ),
                AllocCase::EscapeViaUserAggregate => (
                    vec![t_usize, t_ptr_u8, t_raw_table],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Aggregate {
                                ty: t_raw_table,
                                variant: 0,
                                active_field: None,
                                fields: vec![ValueId(1)],
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(2))),
                ),
                AllocCase::MultiTypeWideCasts => (
                    vec![t_usize, t_ptr_u8, t_ptr_u32, t_ptr_f32],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                        op(
                            Some(3),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_f32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(2))),
                ),
                AllocCase::CastToOneByteBool => (
                    vec![t_usize, t_ptr_u8, t_ptr_bool],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_bool,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(2))),
                ),
                AllocCase::ReallocOpaqueOldPtr => (
                    vec![t_ptr_u8, t_usize, t_ptr_u8, t_ptr_u32],
                    vec![ValueId(0), ValueId(1)],
                    vec![
                        foreign_call(Some(2), sym_realloc, vec![ValueId(0), ValueId(1)]),
                        op(
                            Some(3),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(2),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(3))),
                ),
                AllocCase::ReallocMismatchedType => (
                    vec![t_ptr_u64, t_usize, t_ptr_u8, t_ptr_u8, t_ptr_u32],
                    vec![ValueId(0), ValueId(1)],
                    vec![
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: t_ptr_u64,
                                to: t_ptr_u8,
                            },
                        ),
                        foreign_call(Some(3), sym_realloc, vec![ValueId(2), ValueId(1)]),
                        op(
                            Some(4),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(3),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(4))),
                ),
                AllocCase::AddressTakenCellEscape => {
                    cells.push(CellDef {
                        ty: t_ptr_u8,
                        boxed: true,
                        origin: OriginId(0),
                    });
                    (
                        vec![t_usize, t_ptr_u8, t_ptr_ptr_u8, t_ptr_u32],
                        vec![ValueId(0)],
                        vec![
                            op(None, OpKind::CellAlloc(CellId(0))),
                            foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                            op(
                                None,
                                OpKind::CellStore {
                                    cell: CellId(0),
                                    v: ValueId(1),
                                },
                            ),
                            op(
                                Some(2),
                                OpKind::RawView {
                                    root: Root::Cell(CellId(0)),
                                    path: vec![],
                                    mutable: true,
                                },
                            ),
                            op(
                                Some(3),
                                OpKind::Cast {
                                    kind: CastKind::PtrToPtr,
                                    v: ValueId(1),
                                    from: t_ptr_u8,
                                    to: t_ptr_u32,
                                },
                            ),
                        ],
                        RTerm::Return(Some(ValueId(3))),
                    )
                }
                AllocCase::UnknownCalleeEscape => (
                    vec![t_usize, t_ptr_u8, t_ptr_u32],
                    vec![ValueId(0)],
                    vec![
                        foreign_call(Some(1), sym_alloc, vec![ValueId(0)]),
                        direct_call(None, sym_unknown, vec![ValueId(1)]),
                        op(
                            Some(2),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(1),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                    ],
                    RTerm::Return(Some(ValueId(2))),
                ),
            };

            let mut func = make_func(
                values,
                vec![RBlock {
                    params,
                    plain_ops: ops,
                    term,
                }],
            );
            func.cells = cells;
            analyze_func(&user_item, &func, &interns, &items, &std_crates, false)
        };

        for case in [
            AllocCase::AllocNullCheckAndSingleWideCast,
            AllocCase::AllocViaNonNullCastToWideStruct,
            AllocCase::ReallocSameWideStruct,
            AllocCase::DeallocWideStruct,
        ] {
            let h = run(case);
            assert!(
                !h.raw_byte_derefs && !h.scalar_byte_views,
                "clean typed custom allocator {case:?} must stay ProxyFreeElideScalar, got {h:?}"
            );
        }

        for case in [
            AllocCase::DerefByteAfterWideCast,
            AllocCase::StoreByteBeforeWideCast,
            AllocCase::ByteOffsetBeforeWideCast,
            AllocCase::EscapeViaReturn,
            AllocCase::EscapeViaUserAggregate,
            AllocCase::MultiTypeWideCasts,
            AllocCase::CastToOneByteBool,
            AllocCase::ReallocOpaqueOldPtr,
            AllocCase::ReallocMismatchedType,
            AllocCase::AddressTakenCellEscape,
            AllocCase::UnknownCalleeEscape,
        ] {
            let h = run(case);
            assert!(
                h.raw_byte_derefs,
                "adversarial raw allocator case {case:?} MUST force raw_byte_derefs, got {h:?}"
            );
        }
    }
}
