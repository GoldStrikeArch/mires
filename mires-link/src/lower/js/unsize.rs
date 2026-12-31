//! Unsizing coercions to `dyn`, vtable lookup, and `transmute` lowering.
//!
//! # Vtables
//!
//! `&T as &dyn Trait` needs the **name** of the vtable item `T as Trait` is emitted under. Because
//! link-time lowering has no `rustc` namer or printed type paths, the driver supplies an index
//! built from the program's vtable items: every `Body::Vtable` body carries the `concrete` type
//! and the trait it implements, which is the lookup key. See [`VtableIndex`].
//!
//! A `dyn` to `dyn` upcast is declined rather than guessed: supertrait vtable slot indices are
//! not recorded in JIR-S.
//!
//! # `transmute`
//!
//! A transmute reinterprets bytes, and this backend has no byte memory. It handles the cases where
//! the *value* is unchanged or related to the target by a computation: the same representation
//! class on both sides, a single-field wrapper peeled and rebuilt, a float and its bit pattern
//! through a pair of typed array views, `[u8; N]` and the integer its bytes spell, and the niche
//! decode `NonZero::new` is written as. Anything else lowers to a zombie abort.

use std::collections::BTreeMap;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::semantic::TraitRefKey;
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, IntRepr, RepresentationCandidate, TypeId, TypeKind,
    TypeTable, VariantIdx, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use super::ast_util::{call_rt, rt_member_expr};
use super::{decline, value, JsCx, Res};

/// The target's pointer width in bits, which `wasm32-unknown-unknown` makes 32.
pub const POINTER_BITS: u32 = 32;

/// The parameter the byte conversions bind their operand to, so that it is evaluated once.
const BYTES_PARAM: &str = "$b";
/// The parameter the niche decode binds the incoming scalar to.
const NICHE_PARAM: &str = "$n";

/// Every vtable item of the program by the pair it is the vtable of: the concrete type and the
/// principal trait reference including its generic arguments (`None` for a `dyn Send`-shaped
/// object, whose vtable is the three header entries only).
pub type VtableIndex = BTreeMap<(TypeId, Option<TraitRefKey>), String>;

/// The empty index, for a context with no driver behind it (the unit tests).
pub static EMPTY_VTABLES: VtableIndex = BTreeMap::new();

/// Maximum live vtables dispatched via a guarded inline cache in `ReleaseSpeed`.
pub const MAX_VIRTUAL_PIC_TARGETS: usize = 4;

/// Maximum raw vtables retained per principal trait in [`VtablePicIndex`] before per-call-site
/// signature filtering (e.g. `core::ops::Fn` shared across distinct arities/signatures).
pub const MAX_VIRTUAL_PIC_CANDIDATES: usize = 64;

/// One concrete method target stored in a [`VtablePicEntry`], paired with its unpacked
/// non-receiver parameter types and return type so `emit_virtual_call` filters out unrelated
/// generic instantiations sharing the same trait `DefinitionId` (e.g. `Fn() -> u32` vs
/// `Fn(&u32) -> bool`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VtablePicMethod {
    pub name: String,
    /// Total JS parameter count including receiver (`1 + arg_tys.len()`).
    pub param_count: usize,
    /// Peeled non-receiver parameter types in positional order (unpacking `"rust-call"` spread
    /// tuples when `abi.spread.is_some()`).
    pub arg_tys: Vec<TypeId>,
    /// Peeled return type (`None` if ZST / unit).
    pub ret_ty: Option<TypeId>,
}

impl VtablePicMethod {
    /// Whether this vtable slot's method signature is compatible with a call site passing
    /// `call_param_count` JS arguments (receiver + `call_arg_tys`) and expecting `call_ret_ty`
    /// (`None` if return value is unused, `Some(None)` if ZST, `Some(Some(ty))` if non-ZST).
    pub fn matches_call_site(
        &self,
        call_param_count: usize,
        call_arg_tys: &[TypeId],
        call_ret_ty: Option<Option<TypeId>>,
    ) -> bool {
        self.param_count == call_param_count
            && self.arg_tys.as_slice() == call_arg_tys
            && call_ret_ty.is_none_or(|expected| self.ret_ty == expected)
    }
}

/// One vtable entry in a principal trait's guarded polymorphic inline cache.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VtablePicEntry {
    pub vtable: String,
    /// Absolute vtable method slots (`>= 3`, matching `RCallee::Virtual { slot }`) that resolve
    /// to a live direct JavaScript function with signature metadata.
    pub methods: BTreeMap<u32, VtablePicMethod>,
}

/// Live vtables grouped by `dyn` principal [`TraitRefKey`], capped at
/// [`MAX_VIRTUAL_PIC_CANDIDATES`] entries per principal and filtered to
/// [`MAX_VIRTUAL_PIC_TARGETS`] at each call site by signature compatibility.
pub type VtablePicIndex = BTreeMap<TraitRefKey, Vec<VtablePicEntry>>;

/// Empty guarded PIC index used when PIC dispatch is inactive or in unit tests.
pub static EMPTY_VTABLE_PICS: VtablePicIndex = BTreeMap::new();

/// Whether a vtable for `concrete` requires the `$r: 1` marker consumed by `NativeRc` /
/// `NativeWeak` `dyn Trait` deref/drop lowering: true iff `concrete` is stored directly in
/// `cell.$v` (`!is_indirect && !is_zst`) so `&dyn Trait` wraps `{ $b: cell, $o: "$v" }` rather
/// than passing `cell.$v` as a bare indirect object.
#[inline]
pub fn vtable_needs_native_rc_direct_flag(table: &TypeTable, concrete: TypeId) -> bool {
    let peeled = table.peeled(concrete);
    !table.is_indirect(peeled) && !table.is_zst(peeled)
}

/// Builds the JS initializer expression for a `Body::Vtable` item (`[drop, size, align, ...]` or
/// `Object.assign([...], { $r: 1 })` when `native_rc_enabled` and `concrete` is non-ZST direct).
pub fn build_vtable_init_expr(
    table: &TypeTable,
    concrete: TypeId,
    native_rc_enabled: bool,
    slots: Vec<Expr>,
) -> Expr {
    let arr = jsast::array(slots);
    if native_rc_enabled && vtable_needs_native_rc_direct_flag(table, concrete) {
        jsast::method_call(
            jsast::id("Object"),
            "assign",
            vec![arr, jsast::object_of(vec![("$r", jsast::num(1))])],
        )
    } else {
        arr
    }
}

impl JsCx<'_> {
    /// Whether `ty` is an `Rc<T, Global>` / `Arc<T, Global>` committed to `plan::rc_cell`
    /// (`rcfree` or `rc_counted`), which takes precedence over universal `NativeRc`.
    fn is_rc_cell_committed_rc(&self, ty: TypeId) -> bool {
        crate::plan::rc_cell::is_rc_cell_committed_ty(
            self.plans.repr.rc_cell_ops,
            self.plans.items,
            self.table,
            ty,
        )
    }

    /// Whether `ty` is an `Rc<T, Global>` / `Arc<T, Global>` committed strictly to zero-refcount
    /// `rcfree` (never `rc_counted`) in `plan::rc_cell`.
    fn is_rcfree_committed_rc(&self, ty: TypeId) -> bool {
        crate::plan::rc_cell::is_rcfree_committed_ty(
            self.plans.repr.rc_cell_ops,
            self.plans.items,
            self.table,
            ty,
        )
    }

    /// Constant-hoists an immutable, drop-free ZST fat pointer `{ $p: data, $m: vtable }` into a
    /// module-level `$zf$h...` constant when no address/identity observation can distinguish
    /// instances (`!zst_field_needs_addr && !raw_alloc_reachable && !raw_byte_derefs`).
    fn hoist_zst_dyn_fat_ptr(
        &mut self,
        key_tag: &str,
        data: Expr,
        vtable: String,
        discarded_value: Option<Expr>,
    ) -> Expr {
        let const_name = super::constant::hoisted_name("$zf", &format!("{key_tag}:{vtable}"));
        self.state
            .hoisted_consts
            .entry(mires_object::item::JsName::new(const_name.clone()))
            .or_insert_with(|| mires_jsast::ptr::fat_dyn(data, jsast::id(vtable)));
        match discarded_value {
            Some(val) if super::ast_util::expr_has_side_effect(&val) => {
                jsast::seq(vec![val, jsast::id(const_name)])
            }
            _ => jsast::id(const_name),
        }
    }

    /// Whether `expr` is a pure constant ZST pointer representation (`void 0`, a finite numeric
    /// dangling alignment address, or the `{ $b: [void 0], $o: 0 }` slot literal) safe to embed
    /// in a module-level constant, returning its canonical hash key tag and cloned initializer.
    fn const_zst_ptr_key(expr: &Expr) -> Option<(&'static str, String)> {
        match expr {
            Expr::Undefined => Some(("undef", String::new())),
            Expr::Num(n) if n.is_finite() => Some(("num", format!("{:016x}", n.to_bits()))),
            Expr::Object(entries) if entries.len() == 2 => {
                let mut is_undef_buf = false;
                let mut is_zero_off = false;
                for (k, v) in entries {
                    if k == mires_jsast::ptr::BUF {
                        if let Expr::Array(items) = v {
                            if matches!(
                                items.as_slice(),
                                [jsast::ArgOrElem::Value(Expr::Undefined)]
                            ) {
                                is_undef_buf = true;
                            }
                        }
                    } else if k == mires_jsast::ptr::OFF
                        && matches!(v, Expr::Num(n) if *n == 0.0 && n.is_sign_positive())
                    {
                        is_zero_off = true;
                    }
                }
                (is_undef_buf && is_zero_off).then(|| ("slot", String::new()))
            }
            _ => None,
        }
    }

    /// Whether `rc_cell_ops` records any pointer-identity operation (`Rc::ptr_eq` / `same_alloc`)
    /// on `ty` (`Rc<T>` / `Arc<T>`). Hoisting a ZST `rcfree` fat pointer to a shared module
    /// constant would collapse distinct `Rc::new(zst)` allocations to the same reference, so we
    /// must fail closed whenever `ty` participates in `Rc::ptr_eq` / `same_alloc`.
    fn rcfree_ty_has_identity_op(&self, ty: TypeId) -> bool {
        let Some(rc_cell_ops) = self.plans.repr.rc_cell_ops else {
            return false;
        };
        let table = self.table;
        for entry in self.plans.items.values() {
            let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
                continue;
            };
            if !matches!(
                inline.op,
                mires_object::jir::semantic::StandardOperation::RcPtrEq
                    | mires_object::jir::semantic::StandardOperation::RcSameAlloc
            ) {
                continue;
            }
            if entry
                .arguments
                .iter()
                .any(|&arg| arg == ty || value::pointee_of(table, arg) == Some(ty))
            {
                return true;
            }
        }
        false
    }

    /// Lowers `CoerceUnsized` between committed zero-refcount `rcfree` handles
    /// (`Rc<Concrete> -> Rc<dyn Trait>`, `Rc<[T; N]> -> Rc<[T]>`, and `Arc` equivalents), and
    /// constant-hoists safe drop-free ZST unsized fat pointers (`rcfree` `Rc<dyn Trait>`,
    /// `Box<dyn Trait, Global>`, and immutable `&dyn Trait`) into module-level `$zf$h...` constants.
    ///
    /// Because an `rcfree` `Rc<Concrete>` already stores `&Concrete` directly (the bare JS object
    /// for indirect `Concrete` — including non-empty `[T; N]` backing arrays — or `{ $b: [v], $o: 0 }`
    /// for direct/ZST `Concrete`), wrapping it with `vtable` produces `{ $p: inner, $m: vtable }`
    /// (bit-identical to `&dyn Trait`) and wrapping a non-ZST `[T; N]` with `0, N` produces
    /// `{ $b: inner, $o: 0, $l: N }` (bit-identical to `&[T]`).
    pub fn try_coerce_rcfree_unsized(
        &mut self,
        value: Expr,
        from_ty: TypeId,
        to_ty: TypeId,
    ) -> Option<Res<Expr>> {
        let table = self.table;
        let empty_std = std::collections::BTreeSet::new();
        let from_ty = crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
            table, from_ty, &empty_std,
        );
        let to_ty = crate::analysis::heap::native_rc::peel_transparent_to_rc_or_weak(
            table, to_ty, &empty_std,
        );
        if self.is_rcfree_committed_rc(from_ty) && self.is_rcfree_committed_rc(to_ty) {
            let from_parts =
                crate::analysis::heap::native_rc::global_rc_or_arc_parts(table, from_ty)?;
            let to_parts = crate::analysis::heap::native_rc::global_rc_or_arc_parts(table, to_ty)?;
            match value::kind(table, table.peeled(to_parts.pointee_ty))? {
                TypeKind::Dynamic { principal, .. } => {
                    let vtable = match self.vtable_name(from_parts.pointee_ty, *principal) {
                        Ok(name) => name,
                        Err(e) => return Some(Err(e)),
                    };
                    // Soundness for hoisting drop-free ZST `rcfree` `Rc<dyn Trait>` / `Arc<dyn Trait>`:
                    // - `plan::rc_cell` disqualifies `rcfree` on `strong_count`, `get_mut`, `make_mut`,
                    //   `try_unwrap`, `into_raw`, or `downgrade`, and `rcfree_ty_has_identity_op` rejects
                    //   `Rc::ptr_eq` / `same_alloc` on either `from_ty` or `to_ty`.
                    // - `!zst_field_needs_addr(from_parts.pointee_ty)` proves neither `&Zst` nor any `dyn`
                    //   unref of `principal` observes ZST pointer identity (including `ptr::eq` /
                    //   `ptr_to_int`), and `!raw_alloc_reachable && !raw_byte_derefs` prevents raw escapes.
                    // - Note: ZST structs/closures/unit have `table.is_indirect(pointee) == true` in JIR-S,
                    //   so we gate only on the outer handle (`!table.is_indirect(from_ty/to_ty)`) plus
                    //   `table.is_zst(from_parts.pointee_ty)` and drop-freeness.
                    if self.opts.is_optimized()
                        && !self.plans.items.is_empty()
                        && !table.is_indirect(from_ty)
                        && !table.is_indirect(to_ty)
                        && table.is_zst(from_parts.pointee_ty)
                        && table
                            .get(from_parts.pointee_ty)
                            .is_some_and(|d| !d.layout.needs_drop())
                        && principal.is_some()
                        && !self.rcfree_ty_has_identity_op(from_ty)
                        && !self.rcfree_ty_has_identity_op(to_ty)
                        && !self
                            .heap()
                            .zst_field_needs_addr(table, from_parts.pointee_ty)
                        && !self.heap().raw_alloc_reachable()
                        && !self.plans.byte_views.raw_byte_derefs()
                    {
                        let slot = mires_jsast::ptr::slot(
                            jsast::array(vec![jsast::undefined()]),
                            jsast::num(0.0),
                        );
                        return Some(Ok(self.hoist_zst_dyn_fat_ptr(
                            "rcfree_zst",
                            slot,
                            vtable,
                            Some(value),
                        )));
                    }
                    let inner = if table.is_indirect(from_ty) {
                        jsast::member(value, "ptr")
                    } else {
                        value
                    };
                    let fat = mires_jsast::ptr::fat_dyn(inner, jsast::id(vtable));
                    let out = if table.is_indirect(to_ty) {
                        jsast::object_of(vec![("ptr", fat)])
                    } else {
                        fat
                    };
                    return Some(Ok(out));
                }
                TypeKind::Slice(slice_elem) => {
                    let Some(TypeKind::Array { element, length }) =
                        value::kind(table, table.peeled(from_parts.pointee_ty))
                    else {
                        return None;
                    };
                    // Note: `to_ty` (`Rc<[T]>`) may carry `Rc::ptr_eq` / `RcSameAlloc` because
                    // `build_rc_same_alloc_expr` compares `ta === tb || (ta.$l > 0 && ta.$b === tb.$b
                    // && ta.$o === tb.$o && ta.$l === tb.$l)` for non-ZST/non-UTF-16 fat slices,
                    // keeping separately coerced clones of the same non-empty `Rc<[T; N]>` equal.
                    if *length == 0
                        || table.peeled(*element) != table.peeled(*slice_elem)
                        || table.is_zst(*element)
                        || table.is_zst(from_parts.pointee_ty)
                        || !table.is_indirect(table.peeled(from_parts.pointee_ty))
                        || self.rcfree_ty_has_identity_op(from_ty)
                        || self.soa_layout(*element).is_some()
                        || (self.utf16_str_enabled()
                            && crate::analysis::utf16_str::is_u16_ty(table, *slice_elem))
                    {
                        return None;
                    }
                    let inner = if table.is_indirect(from_ty) {
                        jsast::member(value, "ptr")
                    } else {
                        value
                    };
                    let fat = mires_jsast::ptr::fat_slice(
                        inner,
                        jsast::num(0.0),
                        jsast::num(*length as f64),
                    );
                    let out = if table.is_indirect(to_ty) {
                        jsast::object_of(vec![("ptr", fat)])
                    } else {
                        fat
                    };
                    return Some(Ok(out));
                }
                _ => return None,
            }
        }

        // Hoist immutable `&Zst -> &dyn Trait` and drop-free `Box<Zst, Global> -> Box<dyn Trait,
        // Global>` when the concrete ZST address is never observed and the lowered pointer data is
        // already a pure constant ZST carrier (`void 0`, dangling alignment integer, or
        // `{ $b: [void 0], $o: 0 }`). Both share dangling ZST addresses in Rust.
        if !self.opts.is_optimized()
            || self.plans.items.is_empty()
            || table.is_indirect(from_ty)
            || table.is_indirect(to_ty)
            || self.heap().raw_alloc_reachable()
            || self.plans.byte_views.raw_byte_derefs()
        {
            return None;
        }
        let (kind_prefix, src_pointee, dst_pointee) =
            match (value::kind(table, from_ty), value::kind(table, to_ty)) {
                (
                    Some(TypeKind::Reference {
                        pointee: src,
                        mutable: false,
                    }),
                    Some(TypeKind::Reference {
                        pointee: dst,
                        mutable: false,
                    }),
                ) => ("ref_zst", *src, *dst),
                _ => {
                    let from_desc = table.get(from_ty)?;
                    let to_desc = table.get(to_ty)?;
                    if from_desc.candidate() != RepresentationCandidate::Box
                        || to_desc.candidate() != RepresentationCandidate::Box
                        || from_desc.allocator()
                            != mires_object::jir::types::AllocatorIdentity::Global
                        || to_desc.allocator()
                            != mires_object::jir::types::AllocatorIdentity::Global
                    {
                        return None;
                    }
                    let (
                        TypeKind::Adt {
                            args: from_args, ..
                        },
                        TypeKind::Adt { args: to_args, .. },
                    ) = (&from_desc.kind, &to_desc.kind)
                    else {
                        return None;
                    };
                    let (&src, &dst) = (from_args.first()?, to_args.first()?);
                    if table.get(src).is_none_or(|d| d.layout.needs_drop()) {
                        return None;
                    }
                    ("box_zst", src, dst)
                }
            };
        if !table.is_zst(src_pointee) || self.heap().zst_field_needs_addr(table, src_pointee) {
            return None;
        }
        let TypeKind::Dynamic {
            principal: Some(principal),
            ..
        } = value::kind(table, table.peeled(dst_pointee))?
        else {
            return None;
        };
        let (data_kind, data_suffix) = Self::const_zst_ptr_key(&value)?;
        let vtable = match self.vtable_name(src_pointee, Some(*principal)) {
            Ok(name) => name,
            Err(e) => return Some(Err(e)),
        };
        let key_tag = if data_suffix.is_empty() {
            format!("{kind_prefix}:{data_kind}")
        } else {
            format!("{kind_prefix}:{data_kind}:{data_suffix}")
        };
        Some(Ok(self.hoist_zst_dyn_fat_ptr(&key_tag, value, vtable, None)))
    }

    /// Whether `from_ty` and `to_ty` form a matching `NativeRc` (`Rc<A> -> Rc<B>` / `Arc<A> ->
    /// Arc<B>`) or `NativeWeak` (`Weak<A> -> Weak<B>`) pair not claimed by `plan::rc_cell`.
    fn is_native_rc_or_weak_coercion_pair(&self, from_ty: TypeId, to_ty: TypeId) -> bool {
        let heap = self.plans.heap;
        if !heap.native_rc_enabled() {
            return false;
        }
        if heap.is_native_rc_ty(self.table, from_ty) && heap.is_native_rc_ty(self.table, to_ty) {
            return !self.is_rc_cell_committed_rc(from_ty) && !self.is_rc_cell_committed_rc(to_ty);
        }
        heap.is_native_weak_ty(self.table, from_ty) && heap.is_native_weak_ty(self.table, to_ty)
    }

    /// Lowers `CoerceUnsized` between `NativeRc` or `NativeWeak` handles (`Rc<Concrete> ->
    /// Rc<dyn Trait>`, `Rc<[T; N]> -> Rc<[T]>`, and `Arc`/`Weak` equivalents) directly to
    /// `{ $p: cell, $m: vtable | N }` (or `{ ptr: ... }` when the outer handle is indirect).
    ///
    /// Returns `None` when `from_ty -> to_ty` is not an eligible `NativeRc`/`NativeWeak` coercion.
    pub fn try_coerce_native_rc_unsized(
        &mut self,
        value: Expr,
        from_ty: TypeId,
        to_ty: TypeId,
    ) -> Option<Res<Expr>> {
        if !self.is_native_rc_or_weak_coercion_pair(from_ty, to_ty) {
            return None;
        }
        let table = self.table;
        let from_pointee = self.plans.heap.native_rc_or_weak_pointee(table, from_ty)?;
        let to_pointee = self.plans.heap.native_rc_or_weak_pointee(table, to_ty)?;
        let inner = if table.is_indirect(from_ty) {
            jsast::member(value, "ptr")
        } else {
            value
        };
        let fat = match value::kind(table, table.peeled(to_pointee)) {
            Some(TypeKind::Dynamic { principal, .. }) => {
                let vtable = match self.vtable_name(from_pointee, *principal) {
                    Ok(name) => name,
                    Err(e) => return Some(Err(e)),
                };
                mires_jsast::ptr::fat_dyn(inner, jsast::id(vtable))
            }
            Some(TypeKind::Slice(_)) => {
                let Some(TypeKind::Array { length, .. }) =
                    value::kind(table, table.peeled(from_pointee))
                else {
                    return None;
                };
                mires_jsast::ptr::fat_dyn(inner, jsast::num(*length as f64))
            }
            _ => return None,
        };
        let out = if table.is_indirect(to_ty) {
            jsast::object_of(vec![("ptr", fat)])
        } else {
            fat
        };
        Some(Ok(out))
    }

    /// The JavaScript name of the vtable of `concrete as dyn trait_ref` (`vtable.rs`).
    pub fn vtable_name(&self, concrete: TypeId, trait_ref: Option<TraitRefKey>) -> Res<String> {
        // A vtable is keyed on the type it was built for, which is the *peeled* type only when
        // the pointee itself was peeled; both spellings are tried so a `repr(transparent)`
        // wrapper reaching here still finds its own vtable.
        let peeled = self.table.peeled(concrete);
        for key in [(concrete, trait_ref), (peeled, trait_ref)] {
            if let Some(name) = self.plans.vtables.get(&key) {
                return Ok(name.clone());
            }
        }
        Err(decline(
            OpClass::Unsize,
            "an unsizing coercion to `dyn` whose vtable item is not in the program's index",
        ))
    }

    /// Lowers a `CastKind::DynUpcast { slot }` trait-object supertrait upcast, directly on
    /// references/raw pointers/transparent wrappers or through matching `CoerceUnsized` structs
    /// (such as `Rc<dyn Sub> -> Rc<dyn Super>` / `Arc<dyn Sub> -> Arc<dyn Super>`).
    pub fn dyn_upcast(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        slot: Option<u32>,
    ) -> Res<Expr> {
        // Primary-supertrait and auto-trait-only upcasts (`slot == None`) share the exact vtable
        // prefix and runtime representation, so the coercion is an identity move.
        let Some(slot_idx) = slot else {
            return Ok(value);
        };
        self.dyn_upcast_slot_at(from_ty, to_ty, value, slot_idx, 0)
    }

    fn dyn_upcast_slot_at(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        slot_idx: u32,
        depth: u32,
    ) -> Res<Expr> {
        if depth >= 16 {
            return Err(decline(
                OpClass::Unsize,
                "`dyn` upcast wrapper nesting deeper than 16 levels",
            ));
        }
        if self.is_native_rc_or_weak_coercion_pair(from_ty, to_ty)
            || (self.is_rcfree_committed_rc(from_ty) && self.is_rcfree_committed_rc(to_ty))
        {
            let table = self.table;
            let src_fat = if table.is_indirect(from_ty) {
                jsast::member(value, "ptr")
            } else {
                value
            };
            let (setup, fat) =
                self.reread(src_fat, &[mires_jsast::ptr::PTR, mires_jsast::ptr::META]);
            let super_meta = jsast::index(
                jsast::member(fat.clone(), mires_jsast::ptr::META),
                jsast::num(f64::from(slot_idx)),
            );
            let rebuilt =
                mires_jsast::ptr::fat_dyn(jsast::member(fat, mires_jsast::ptr::PTR), super_meta);
            let out = if table.is_indirect(to_ty) {
                jsast::object_of(vec![("ptr", rebuilt)])
            } else {
                rebuilt
            };
            return Ok(super::ptr::sequenced(setup, out));
        }
        let table = self.table;
        let from = table.peeled(from_ty);
        let to = table.peeled(to_ty);
        match (value::kind(table, from), value::kind(table, to)) {
            (
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
            ) => {
                let (setup, fat) =
                    self.reread(value, &[mires_jsast::ptr::PTR, mires_jsast::ptr::META]);
                let super_meta = jsast::index(
                    jsast::member(fat.clone(), mires_jsast::ptr::META),
                    jsast::num(f64::from(slot_idx)),
                );
                let rebuilt = mires_jsast::ptr::fat_dyn(
                    jsast::member(fat, mires_jsast::ptr::PTR),
                    super_meta,
                );
                Ok(super::ptr::sequenced(setup, rebuilt))
            }
            (
                Some(TypeKind::Adt {
                    def: def_a,
                    kind: AdtKind::Struct { fields: fa, .. },
                    ..
                }),
                Some(TypeKind::Adt {
                    def: def_b,
                    kind: AdtKind::Struct { fields: fb, .. },
                    ..
                }),
            ) if def_a == def_b => {
                if fa.len() != fb.len() {
                    return Err(decline(
                        OpClass::Unsize,
                        "`dyn` upcast struct field count mismatch",
                    ));
                }
                let omit_zst = value::can_omit_zst_struct_fields(table, self.interns, to);
                let mut key_names = Vec::with_capacity(fa.len());
                for (fa, fb) in fa.iter().zip(fb) {
                    if omit_zst && table.is_zst(fb.ty) {
                        continue;
                    }
                    if let Some(name) = value::key_name(self.interns, fa.key) {
                        key_names.push(name);
                    }
                }
                let read_refs: Vec<&str> = key_names.iter().map(String::as_str).collect();
                let (setup, src) = self.reread(value, &read_refs);
                let mut entries = Vec::with_capacity(fa.len());
                for (fa, fb) in fa.iter().zip(fb) {
                    if omit_zst && table.is_zst(fb.ty) {
                        continue;
                    }
                    let Some(key) = value::key_name(self.interns, fa.key) else {
                        continue;
                    };
                    let field_val = jsast::member(src.clone(), key.clone());
                    let converted = if fa.ty != fb.ty && !table.is_zst(fa.ty) {
                        self.dyn_upcast_slot_at(fa.ty, fb.ty, field_val, slot_idx, depth + 1)?
                    } else {
                        field_val
                    };
                    entries.push((key, converted));
                }
                Ok(super::ptr::sequenced(setup, jsast::object(entries)))
            }
            _ => Err(decline(
                OpClass::Unsize,
                "unsupported `dyn` upcast source or target type",
            )),
        }
    }

    /// `transmute::<From, To>(value)` (`intrinsics.rs::codegen_transmute`).
    pub fn transmute(&mut self, from_ty: TypeId, to_ty: TypeId, value: Expr) -> Res<Expr> {
        match self.try_transmute(from_ty, to_ty, value, 0)? {
            Some(expr) => Ok(expr),
            None => {
                Ok(self
                    .zombie("`transmute` between these types is not supported by mires".to_owned()))
            }
        }
    }

    /// Recursive transmute helper returning `Ok(None)` instead of emitting a zombie when no
    /// lossless value/structural/POD lowering applies.
    pub(super) fn try_transmute(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        if from_ty == to_ty || table.peeled(from_ty) == table.peeled(to_ty) {
            return Ok(Some(value));
        }
        if depth >= 16 {
            return Ok(None);
        }
        // Check 1-element array wrap/unwrap BEFORE `unwrap_wrappers`: a single-field indirect
        // struct `S` would otherwise be peeled by `unwrap_wrappers` while `[MaybeUninit<S>; 1]`
        // (or nested `[[MaybeUninit<S>; 1]; 1]`) keeps array identity (`sole_field_with_arity`
        // skips indirect elements).
        if !table.is_zst(to_ty) {
            let mut cur_to = to_ty;
            let mut wrap_depth = 0usize;
            while wrap_depth < 8 {
                let Some(TypeKind::Array {
                    element: to_element,
                    length: 1,
                }) = value::kind(table, table.peeled(cur_to))
                else {
                    break;
                };
                wrap_depth += 1;
                cur_to = *to_element;
                if table.peeled(from_ty) == table.peeled(cur_to) {
                    let mut wrapped = value;
                    for _ in 0..wrap_depth {
                        wrapped = jsast::array(vec![wrapped]);
                    }
                    return Ok(Some(wrapped));
                }
            }
            let mut cur_from = from_ty;
            let mut unwrap_depth = 0usize;
            while unwrap_depth < 8 {
                let Some(TypeKind::Array {
                    element: from_element,
                    length: 1,
                }) = value::kind(table, table.peeled(cur_from))
                else {
                    break;
                };
                unwrap_depth += 1;
                cur_from = *from_element;
                if table.peeled(cur_from) == table.peeled(to_ty) {
                    let mut unwrapped = value;
                    for _ in 0..unwrap_depth {
                        unwrapped = jsast::index(unwrapped, jsast::num(0));
                    }
                    return Ok(Some(unwrapped));
                }
            }
        }
        // Peel the single-field wrappers off the source, then rebuild the ones the destination
        // has. Doing it in that order keeps the two sides independent.
        let (inner_from, inner_value) = self.unwrap_wrappers(from_ty, value);
        let (inner_to, wrappers) = self.target_wrappers(to_ty);
        let Some(scalar) = self.try_transmute_scalar(inner_from, inner_to, inner_value, depth)?
        else {
            return Ok(None);
        };
        Ok(Some(self.rebuild(&wrappers, scalar)))
    }

    /// Whether `ty` is proven to contain only normalized `u8` (`0..=255`) elements of length `len`,
    /// allowing byte-pack lowering to omit redundant `& 255` masks.
    pub(super) fn is_known_u8_byte_array(&self, ty: TypeId, len: u64) -> bool {
        self.flat_byte_shape(ty) == Some((false, len))
            && !self.plans.byte_views.raw_byte_derefs()
            && !self.table.crosses_transparent_union(ty)
            && match value::kind(self.table, self.table.peeled(ty)) {
                Some(TypeKind::Array { element, .. }) => {
                    !self.table.crosses_transparent_union(*element)
                }
                _ => self.pod_flat_layout(ty).is_some(),
            }
    }

    fn transmute_to_i64_pair_endian(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
        big_endian: bool,
    ) -> Res<super::i64_pair::FreshPair> {
        use super::i64_pair::{BigIntExpr, FreshPair, I64PairExpr};
        if big_endian {
            if let Some(pair) =
                self.try_fold_byte_splat_to_i64_pair(stmts, from_ty, to_ty, operand)?
            {
                return Ok(FreshPair::settled(pair));
            }
        }
        let table = self.table;
        if !big_endian
            && (from_ty == to_ty
                || table.peeled(from_ty) == table.peeled(to_ty)
                || self.is_i64_ty(from_ty))
        {
            return Ok(FreshPair::settled(self.pair_of(operand)?));
        }
        if !big_endian
            && self.is_null_niche_i64_value(operand)
            && super::i64_pair::is_i64(table, to_ty)
        {
            return Ok(FreshPair::settled(self.null_niche_pair_of(operand)?));
        }
        if !big_endian
            && super::i64_pair::null_niche_i64_info(table, from_ty).is_some()
            && super::i64_pair::is_i64(table, to_ty)
        {
            let src = self.expr_of(operand)?;
            return Ok(FreshPair::settled(
                super::i64_pair::unpack_null_niche_i64_stmts(self, stmts, src),
            ));
        }
        if self.flat_byte_shape(from_ty) == Some((false, 8)) {
            let known_u8 = self.is_known_u8_byte_array(from_ty, 8);
            if self.pod_flat_layout(from_ty).is_none() && self.is_inline(operand) {
                if let Some(op) = self.def_of(operand) {
                    if let OpKind::Aggregate { fields, .. } = &op.kind {
                        if fields.len() == 8 {
                            let mut bytes = Vec::with_capacity(8);
                            for &v in fields {
                                bytes.push(self.expr_of(v)?);
                            }
                            if big_endian && bytes.iter().any(|e| !super::i64_pair::is_trivial(e)) {
                                for byte in &mut bytes {
                                    if !super::i64_pair::is_trivial(byte) {
                                        let taken = std::mem::replace(byte, jsast::num(0.0));
                                        *byte = super::i64_pair::materialize(self, stmts, taken);
                                    }
                                }
                            }
                            let arr: [Expr; 8] = bytes
                                .try_into()
                                .expect("verified 8 elements for [u8; 8] transmute");
                            return Ok(FreshPair::settled(super::i64_pair::pack_8_bytes_with(
                                arr, known_u8, big_endian,
                            )));
                        }
                    }
                }
            }
            let arr = self.expr_of(operand)?;
            return Ok(FreshPair::settled(if big_endian {
                super::i64_pair::bytes_expr_to_i64_pair_be(self, stmts, arr, known_u8)
            } else {
                super::i64_pair::bytes_expr_to_i64_pair_with(self, stmts, arr, known_u8, false)
            }));
        }
        if !big_endian {
            if let Some(info) = self.scalar_array_info(from_ty) {
                if info.count == 2 && info.elem_bits == 32 {
                    if self.is_inline(operand) {
                        if let Some(op) = self.def_of(operand) {
                            if let OpKind::Aggregate { fields, .. } = &op.kind {
                                if fields.len() == 2 {
                                    let f0 = self.expr_of(fields[0])?;
                                    let lo = self.scalar_elem_to_i32(info.elem_kind, f0);
                                    let f1 = self.expr_of(fields[1])?;
                                    let hi = self.scalar_elem_to_i32(info.elem_kind, f1);
                                    return Ok(FreshPair::settled(I64PairExpr::new(lo, hi)));
                                }
                            }
                        }
                    }
                    let arr_expr = self.expr_of(operand)?;
                    let arr = super::i64_pair::materialize(self, stmts, arr_expr);
                    let lo = self.scalar_elem_to_i32(
                        info.elem_kind,
                        jsast::index(arr.clone(), jsast::num(0)),
                    );
                    let hi =
                        self.scalar_elem_to_i32(info.elem_kind, jsast::index(arr, jsast::num(1)));
                    return Ok(FreshPair::settled(I64PairExpr::new(lo, hi)));
                }
            }
            if value::float_bits(table, table.peeled(from_ty)) == Some(64) {
                let val = self.expr_of(operand)?;
                return Ok(super::i64_pair::f64_to_bits_pair(self, stmts, val));
            }
        }
        let op_expr = self.expr_of(operand)?;
        let expr = self.transmute(from_ty, to_ty, op_expr)?;
        let pair = BigIntExpr::from_bigint(expr).materialize_and_unpack(self, stmts);
        Ok(FreshPair::settled(if big_endian {
            super::i64_pair::bit_permute_pair(self, stmts, "bswap", pair)
        } else {
            pair
        }))
    }

    /// Lowers `transmute` whose destination is a 64-bit integer `(lo, hi)` pair.
    pub(super) fn transmute_to_i64_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<super::i64_pair::FreshPair> {
        self.transmute_to_i64_pair_endian(stmts, from_ty, to_ty, operand, false)
    }

    /// Lowers fused `bswap(transmute([u8; 8] -> u64|i64))` directly as a big-endian byte pack.
    pub(super) fn transmute_to_i64_pair_be(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<super::i64_pair::FreshPair> {
        self.transmute_to_i64_pair_endian(stmts, from_ty, to_ty, operand, true)
    }

    /// Lowers fused `transmute(bswap(u64|i64) -> [u8; 8])` directly as a big-endian byte unpack.
    pub(super) fn transmute_from_i64_pair_be(
        &mut self,
        stmts: &mut Vec<Stmt>,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Expr> {
        let pair = self.pair_of(operand)?;
        let bytes = super::i64_pair::i64_pair_to_bytes_expr_be(self, stmts, pair);
        if let Some(layout) = self.pod_flat_layout(to_ty) {
            return Ok(jsast::new(jsast::id(layout.elem.ta_ctor()), vec![bytes]));
        }
        Ok(bytes)
    }

    /// Lowers fused `bswap(transmute([u8; 4] -> u32|i32))` directly as a big-endian 32-bit pack.
    pub(super) fn lower_fused_be_bytes_32(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        src_bytes: ValueId,
        signed: bool,
        norm: super::rvalue::U32Norm,
    ) -> Res<Expr> {
        let known_u8 = self.is_known_u8_byte_array(from_ty, 4);
        let bytes: [Expr; 4] = 'extract: {
            if self.pod_flat_layout(from_ty).is_none() && self.is_inline(src_bytes) {
                if let Some(op) = self.def_of(src_bytes) {
                    if let OpKind::Aggregate { fields, .. } = &op.kind {
                        if fields.len() == 4 {
                            let mut out = Vec::with_capacity(4);
                            for &v in fields {
                                out.push(self.expr_of(v)?);
                            }
                            break 'extract out
                                .try_into()
                                .expect("verified 4 elements for [u8; 4] transmute");
                        }
                    }
                }
            }
            let can_peel = |elems: &[jsast::ArgOrElem]| -> bool {
                elems.len() == 4
                    && elems.iter().all(|e| {
                        e.as_value()
                            .is_some_and(super::ast_util::is_side_effect_free_expr)
                    })
            };
            match self.expr_of(src_bytes)? {
                Expr::Array(elems) if can_peel(&elems) => elems
                    .into_iter()
                    .map(|e| e.into_value().expect("verified non-spread"))
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("verified 4 elements"),
                Expr::Seq(mut items)
                    if items.last().is_some_and(
                        |tail| matches!(tail, Expr::Array(elems) if can_peel(elems)),
                    ) =>
                {
                    let Some(Expr::Array(elems)) = items.pop() else {
                        unreachable!()
                    };
                    for pre in items {
                        stmts.push(jsast::expr_stmt(pre));
                    }
                    elems
                        .into_iter()
                        .map(|e| e.into_value().expect("verified non-spread"))
                        .collect::<Vec<_>>()
                        .try_into()
                        .expect("verified 4 elements")
                }
                other => {
                    let arr = super::i64_pair::materialize(self, stmts, other);
                    let idx = |i: usize| jsast::index(arr.clone(), jsast::num(i as f64));
                    [idx(0), idx(1), idx(2), idx(3)]
                }
            }
        };
        let mask_u8 = |e: Expr| -> Expr {
            if let Some(c) = super::i64_pair::const_i32(&e) {
                jsast::num(f64::from(c & 255))
            } else if known_u8 {
                e
            } else {
                jsast::binary(BinOp::BitAnd, e, jsast::num(255.0))
            }
        };
        let [b0, b1, b2, b3] = bytes;
        let hi2 = jsast::binary(
            BinOp::BitOr,
            jsast::binary(BinOp::Shl, b0, jsast::num(24.0)),
            jsast::binary(BinOp::Shl, mask_u8(b1), jsast::num(16.0)),
        );
        let lo2 = jsast::binary(
            BinOp::BitOr,
            jsast::binary(BinOp::Shl, mask_u8(b2), jsast::num(8.0)),
            mask_u8(b3),
        );
        let packed = jsast::binary(BinOp::BitOr, hi2, lo2);
        Ok(if signed || norm.uses_i32_wrap() {
            packed
        } else {
            value::mask(IntRepr::Number, false, 32, packed)
        })
    }

    /// Lowers fused `transmute(bswap(u32|i32) -> [u8; 4])` directly as a big-endian byte unpack.
    pub(super) fn lower_fused_to_be_bytes_32(
        &mut self,
        stmts: &mut Vec<Stmt>,
        to_ty: TypeId,
        src_val: ValueId,
    ) -> Res<Expr> {
        let raw = value::strip_32bit_wrap(self.expr_of(src_val)?);
        let x = super::i64_pair::materialize(self, stmts, raw);
        let byte = |shift: f64, mask: bool| {
            let shifted = if shift == 0.0 {
                x.clone()
            } else {
                jsast::binary(BinOp::UShr, x.clone(), jsast::num(shift))
            };
            if mask {
                jsast::binary(BinOp::BitAnd, shifted, jsast::num(255.0))
            } else {
                shifted
            }
        };
        let bytes = jsast::array(vec![
            byte(24.0, false),
            byte(16.0, true),
            byte(8.0, true),
            byte(0.0, true),
        ]);
        if let Some(layout) = self.pod_flat_layout(to_ty) {
            return Ok(jsast::new(jsast::id(layout.elem.ta_ctor()), vec![bytes]));
        }
        Ok(bytes)
    }

    /// Lowers `transmute` whose source is a 64-bit integer `(lo, hi)` pair and whose destination is
    /// NOT a 64-bit integer.
    pub(super) fn transmute_from_i64_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Expr> {
        let table = self.table;
        if let Some(info) = super::i64_pair::null_niche_i64_info(table, to_ty) {
            if super::i64_pair::is_i64(table, from_ty) {
                let pair = self.pair_of(operand)?;
                return Ok(super::i64_pair::pack_null_niche_i64_stmts(
                    self,
                    stmts,
                    info.signed,
                    pair,
                ));
            }
        }
        if let Some((signed, 8)) = self.flat_byte_shape(to_ty) {
            if let Some(layout) = self.pod_flat_layout(to_ty) {
                let pair = self.pair_of(operand)?;
                let bytes = super::i64_pair::i64_pair_to_bytes_expr(self, stmts, pair);
                return Ok(jsast::new(jsast::id(layout.elem.ta_ctor()), vec![bytes]));
            }
            if !signed {
                let pair = self.pair_of(operand)?;
                return Ok(super::i64_pair::i64_pair_to_bytes_expr(self, stmts, pair));
            }
        }
        if let Some(info) = self.scalar_array_info(to_ty) {
            if info.count == 2 && info.elem_bits == 32 {
                let pair = self.pair_of(operand)?;
                let elems = if info.elem_signed {
                    vec![pair.lo.into_expr(), pair.hi.into_expr()]
                } else {
                    vec![pair.lo.into_u32_expr(), pair.hi.into_u32_expr()]
                };
                return Ok(jsast::array(elems));
            }
        }
        if value::float_bits(table, table.peeled(to_ty)) == Some(64) {
            let pair = self.pair_of(operand)?;
            return Ok(super::i64_pair::bits_pair_to_f64(pair));
        }
        let op_expr = self.expr_of(operand)?;
        self.transmute(from_ty, to_ty, op_expr)
    }

    /// Lowers `transmute` whose destination is a 128-bit 4-limb integer (`[l0..l3]`).
    pub(super) fn transmute_to_i128_limbs(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<super::i128_limbs::I128LimbsExpr> {
        use super::i128_limbs::I128LimbsExpr;
        use super::i64_pair::BigIntExpr;
        if let Some(limbs) =
            self.try_fold_byte_splat_to_i128_limbs(stmts, from_ty, to_ty, operand)?
        {
            return Ok(limbs);
        }
        let table = self.table;
        if from_ty == to_ty
            || table.peeled(from_ty) == table.peeled(to_ty)
            || self.is_i128_ty(from_ty)
        {
            return self.limbs_of_stmts(stmts, operand);
        }
        if self.flat_byte_shape(from_ty) == Some((false, 16)) {
            let known_u8 = self.is_known_u8_byte_array(from_ty, 16);
            if self.pod_flat_layout(from_ty).is_none() && self.is_inline(operand) {
                if let Some(op) = self.def_of(operand) {
                    if let OpKind::Aggregate { fields, .. } = &op.kind {
                        if fields.len() == 16 {
                            let mut bytes = Vec::with_capacity(16);
                            for &v in fields {
                                bytes.push(self.expr_of(v)?);
                            }
                            let arr: [Expr; 16] = bytes
                                .try_into()
                                .expect("verified 16 elements for [u8; 16] transmute");
                            return Ok(super::i128_limbs::pack_16_bytes_with(arr, known_u8, false));
                        }
                    }
                }
            }
            let arr = self.expr_of(operand)?;
            return Ok(super::i128_limbs::bytes_expr_to_i128_limbs_with(
                self, stmts, arr, known_u8, false,
            ));
        }
        if let Some(info) = self.scalar_array_info(from_ty) {
            if info.count == 4 && info.elem_bits == 32 {
                if self.is_inline(operand) {
                    if let Some(op) = self.def_of(operand) {
                        if let OpKind::Aggregate { fields, .. } = &op.kind {
                            if fields.len() == 4 {
                                let mut out = Vec::with_capacity(4);
                                for &fv in fields {
                                    let e = self.expr_of(fv)?;
                                    out.push(self.scalar_elem_to_i32(info.elem_kind, e));
                                }
                                return Ok(I128LimbsExpr::new(
                                    out.try_into().expect("verified 4 elements"),
                                ));
                            }
                        }
                    }
                }
                let arr_expr = self.expr_of(operand)?;
                let arr = super::i64_pair::materialize(self, stmts, arr_expr);
                return Ok(I128LimbsExpr::new(std::array::from_fn(|i| {
                    self.scalar_elem_to_i32(
                        info.elem_kind,
                        jsast::index(arr.clone(), jsast::num(i as f64)),
                    )
                })));
            }
        }
        let op_expr = self.expr_of(operand)?;
        let expr = self.transmute(from_ty, to_ty, op_expr)?;
        Ok(I128LimbsExpr::unpack_bigint_stmts(
            self,
            stmts,
            BigIntExpr::from_bigint(expr),
        ))
    }

    /// Lowers `transmute` whose source is a 128-bit 4-limb integer and whose destination is NOT
    /// a 128-bit 4-limb integer.
    pub(super) fn transmute_from_i128_limbs(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Expr> {
        if let Some((signed, 16)) = self.flat_byte_shape(to_ty) {
            if let Some(layout) = self.pod_flat_layout(to_ty) {
                let limbs = self.limbs_of_stmts(stmts, operand)?;
                let bytes = super::i128_limbs::i128_limbs_to_bytes_expr(self, stmts, limbs, false);
                return Ok(jsast::new(jsast::id(layout.elem.ta_ctor()), vec![bytes]));
            }
            if !signed {
                let limbs = self.limbs_of_stmts(stmts, operand)?;
                return Ok(super::i128_limbs::i128_limbs_to_bytes_expr(
                    self, stmts, limbs, false,
                ));
            }
        }
        if let Some(info) = self.scalar_array_info(to_ty) {
            if info.count == 4 && info.elem_bits == 32 {
                let [l0, l1, l2, l3] = self.limbs_of_stmts(stmts, operand)?.0;
                let elems = if info.elem_signed {
                    vec![
                        l0.into_expr(),
                        l1.into_expr(),
                        l2.into_expr(),
                        l3.into_expr(),
                    ]
                } else {
                    vec![
                        l0.into_u32_expr(),
                        l1.into_u32_expr(),
                        l2.into_u32_expr(),
                        l3.into_u32_expr(),
                    ]
                };
                return Ok(jsast::array(elems));
            }
        }
        let op_expr = self.expr_of(operand)?;
        self.transmute(from_ty, to_ty, op_expr)
    }

    /// The scalar half of a transmute, once both sides have had their wrappers removed.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all scalar, float, int, ptr, ref, and fn-ptr transmute pairs in one ordered table"
    )]
    fn try_transmute_scalar(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        // Two types with the same *peeled* type have the same JavaScript value, whatever
        // transparent wrappers stand between them (`JsFacts::peeled`), so the transmute is the
        // identity.
        if from == to || table.peeled(from) == table.peeled(to) {
            return Ok(Some(value));
        }
        // A zero sized value carries no bits, and is `undefined`.
        if table.is_zst(to) {
            return Ok(Some(jsast::undefined()));
        }
        // Flat byte buffers (`PodFlat` structs/tuples and `[u8; N]` / `[i8; N]` arrays) of
        // matching length transmute directly without `DataView` pack/unpack.
        if let Some(expr) = self.try_transmute_flat_bytes(from, to, &value) {
            return Ok(Some(expr));
        }
        // Two arrays of the same length whose elements have the same JavaScript representation
        // *are* the same array (`[T; N]` to `[MaybeUninit<T>; N]`, which `array::IntoIter` is
        // written as).
        let from_kind = value::kind(table, table.peeled(from));
        let to_kind = value::kind(table, table.peeled(to));
        if let (
            Some(TypeKind::Array {
                element: from_element,
                length: from_len,
            }),
            Some(TypeKind::Array {
                element: to_element,
                length: to_len,
            }),
        ) = (from_kind, to_kind)
        {
            if from_len == to_len && table.peeled(*from_element) == table.peeled(*to_element) {
                return Ok(Some(value));
            }
        }
        // 1-element arrays over indirect elements (e.g. `Expr` <-> `[MaybeUninit<Expr>; 1]`
        // after MIR optimizes `[root].into_iter()`) are intentionally not stripped by
        // `sole_field_with_arity` so pointer/assume_init casts keep array identity; wrap/unwrap
        // the single slot directly when the element shares the peeled JS representation.
        if let Some(TypeKind::Array {
            element: to_element,
            length: 1,
        }) = to_kind
        {
            if table.peeled(from) == table.peeled(*to_element) {
                return Ok(Some(jsast::array(vec![value])));
            }
        }
        if let Some(TypeKind::Array {
            element: from_element,
            length: 1,
        }) = from_kind
        {
            if table.peeled(*from_element) == table.peeled(to) {
                return Ok(Some(jsast::index(value, jsast::num(0))));
            }
        }
        // `str::as_bytes` and `str::from_utf8_unchecked` are both written as a transmute between
        // two pointers, and neither is one here: a `str` is a JavaScript string.
        if let Some(converted) = self.cast_str_ptr(from, to, value.clone()) {
            return converted.map(Some);
        }

        let from_class = ReprClass::of(table, from);
        let to_class = ReprClass::of(table, to);
        Ok(Some(match (from_class, to_class) {
            (ReprClass::Int(a), ReprClass::Int(b)) if a.bits == b.bits => {
                value::mask(b.repr, b.signed, b.bits, value)
            }
            (ReprClass::Bool, ReprClass::Int(b)) => value::mask(
                b.repr,
                b.signed,
                b.bits,
                jsast::cond(value, jsast::num(1), jsast::num(0)),
            ),
            (ReprClass::Int(_), ReprClass::Bool) => {
                jsast::binary(BinOp::StrictNe, value, jsast::num(0))
            }
            (ReprClass::Char, ReprClass::Int(b)) => value::mask(b.repr, b.signed, b.bits, value),
            (ReprClass::Int(_), ReprClass::Char) => value,
            (ReprClass::Float(bits), ReprClass::Int(b)) if bits == b.bits => bit_cast(
                float_array(bits),
                int_array(b),
                value,
                self.opts.is_optimized(),
            ),
            (ReprClass::Int(a), ReprClass::Float(bits)) if a.bits == bits => bit_cast(
                int_array(a),
                float_array(bits),
                value,
                self.opts.is_optimized(),
            ),
            // Two pointers: the same question `CastKind::PtrToPtr` asks, and the same answer.
            // Crossing between a reference and a raw pointer (including pattern-wrapped raw
            // pointers like `NonNull<T>`) converts aggregate references with `ref_to_raw` /
            // `raw_to_ref`, while keeping bare array references (`&[E; N] -> NonNull<E>`) directly
            // on `__rt.unwindow` and aggregate references erased to `*const ()` / `NonNull<()>` in
            // their reference form.
            (ReprClass::Pointer(_), ReprClass::Pointer(_)) => {
                match (value::pointee_of(table, from), value::pointee_of(table, to)) {
                    (Some(from_pointee), Some(to_pointee)) => {
                        let from_is_ref = !value::is_raw(table, from);
                        let to_is_ref = !value::is_raw(table, to);
                        let from_shape = table.peeled(from_pointee);
                        let to_shape = table.peeled(to_pointee);
                        // Two trait-object pointers with the same principal trait (differing only
                        // in auto-trait bounds like `Send`/`Sync` or lifetimes, e.g.
                        // `Box<dyn Error> -> Box<dyn Error + Send + Sync>` in `alloc`) share the
                        // exact `{ ptr, meta }` representation.
                        if let (
                            Some(TypeKind::Dynamic { principal: a, .. }),
                            Some(TypeKind::Dynamic { principal: b, .. }),
                        ) = (value::kind(table, from_shape), value::kind(table, to_shape))
                        {
                            if a.map(TraitRefKey::def) == b.map(TraitRefKey::def) || b.is_none() {
                                return Ok(Some(value));
                            }
                        }
                        let preserve_ref = from_is_ref
                            && ((to_is_ref && from_shape == to_shape)
                                || (!to_is_ref
                                    && table.is_zst(to_pointee)
                                    && value::is_slot_pointee(table, from_pointee)
                                    && table.is_indirect(from_pointee)));
                        if preserve_ref {
                            value
                        } else {
                            let unwindowing_array_ref = from_is_ref
                                && self.flat_array_shape(from_shape).is_some()
                                && self.flat_array_shape(to_shape).is_none()
                                && !table.is_zst(to_pointee);
                            let raw_in = if from_is_ref && !unwindowing_array_ref {
                                self.ref_value_to_raw(from_pointee, value)
                            } else {
                                value
                            };
                            let raw_out = match self.cast_scalar_reinterp_ptr(
                                from_pointee,
                                to_pointee,
                                raw_in,
                            ) {
                                Ok(converted) => converted,
                                Err(raw_in) => {
                                    self.cast_pointer(from_pointee, to_pointee, raw_in)?
                                }
                            };
                            if depth > 0 && is_zombie_expr(&raw_out) {
                                return Ok(None);
                            }
                            if to_is_ref {
                                self.raw_to_ref(to_pointee, raw_out)
                            } else {
                                raw_out
                            }
                        }
                    }
                    _ => {
                        if matches!(
                            value::kind(table, table.peeled(to)),
                            Some(TypeKind::FnPtr { .. })
                        ) && !matches!(
                            value::kind(table, table.peeled(from)),
                            Some(TypeKind::FnPtr { .. })
                        ) {
                            call_rt(ShimHelper::ResolveAddr, vec![value, jsast::num(1.0)])
                        } else {
                            value
                        }
                    }
                }
            }
            // A thin pointer and a pointer sized integer.
            (ReprClass::Pointer(PtrWidth::Thin), ReprClass::Int(b)) if b.bits == POINTER_BITS => {
                let address = self.thin_ptr_addr(from, value);
                value::mask(b.repr, b.signed, b.bits, address)
            }
            (ReprClass::Int(a), ReprClass::Pointer(PtrWidth::Thin)) if a.bits == POINTER_BITS => {
                self.transmute_int_to_thin_pointer(a, to, value)
            }
            // A thin pointer and a pointer-sized scalar array (`*const () <-> [u8; 4]`, reached
            // when MIR folds `ptr.addr().to_ne_bytes()` in `core::any::TypeId::as_u128`).
            (ReprClass::Pointer(PtrWidth::Thin), ReprClass::Other) => {
                if let Some(info) = self
                    .scalar_array_info(to)
                    .filter(|info| info.count.checked_mul(info.elem_bits) == Some(POINTER_BITS))
                {
                    let addr = jsast::u32_wrap(self.thin_ptr_addr(from, value));
                    int_to_array(
                        Repr {
                            repr: IntRepr::Number,
                            signed: false,
                            bits: POINTER_BITS,
                        },
                        info,
                        addr,
                    )
                } else {
                    return self.try_transmute_fallback(from, to, value, depth);
                }
            }
            (ReprClass::Other, ReprClass::Pointer(PtrWidth::Thin)) => {
                if let Some(info) = self
                    .scalar_array_info(from)
                    .filter(|info| info.count.checked_mul(info.elem_bits) == Some(POINTER_BITS))
                {
                    let u32_repr = Repr {
                        repr: IntRepr::Number,
                        signed: false,
                        bits: POINTER_BITS,
                    };
                    let int_val = self.array_to_int(info, u32_repr, value);
                    self.transmute_int_to_thin_pointer(u32_repr, to, int_val)
                } else if let Some((POINTER_BITS, from_signed)) = direct_tag(table, from) {
                    // A fieldless enum with an integer `repr` seen as a *pointer*
                    // (`NonNull::dangling()` transmutes an `Alignment` straight to a raw pointer
                    // without minting/resolving a live address; `enum -> fn()` / `enum -> &T`
                    // still route through `transmute_int_to_thin_pointer`).
                    if matches!(
                        value::kind(table, table.peeled(to)),
                        Some(TypeKind::RawPointer { .. })
                    ) {
                        if from_signed {
                            value::mask(IntRepr::Number, false, POINTER_BITS, value)
                        } else {
                            value
                        }
                    } else {
                        let enum_repr = Repr {
                            repr: IntRepr::Number,
                            signed: from_signed,
                            bits: POINTER_BITS,
                        };
                        self.transmute_int_to_thin_pointer(enum_repr, to, value)
                    }
                } else {
                    return self.try_transmute_fallback(from, to, value, depth);
                }
            }
            // `[E; N]` / `PodFlat` (little endian, e.g. `[u8; 8] <-> u64`, `[*const (); 4] <-> u128`)
            // or a fieldless enum with an integer `repr`, and an integer of matching width.
            (ReprClass::Other, ReprClass::Int(b)) => {
                if let Some(info) = self.scalar_array_info(from).filter(|info| {
                    (matches!(b.bits, 16 | 32 | 64 | 128)
                        || (b.bits == 8 && info.ta_ctor.is_some()))
                        && info.count.checked_mul(info.elem_bits) == Some(b.bits)
                }) {
                    self.array_to_int(info, b, value)
                } else if let Some((_, from_signed)) =
                    direct_tag(table, from).filter(|&(bits, _)| bits == b.bits)
                {
                    if from_signed == b.signed {
                        value
                    } else {
                        value::mask(b.repr, b.signed, b.bits, value)
                    }
                } else {
                    return self.try_transmute_fallback(from, to, value, depth);
                }
            }
            (ReprClass::Int(a), ReprClass::Other) => {
                if let Some(info) = self.scalar_array_info(to).filter(|info| {
                    (matches!(a.bits, 16 | 32 | 64 | 128)
                        || (a.bits == 8 && info.ta_ctor.is_some()))
                        && info.count.checked_mul(info.elem_bits) == Some(a.bits)
                }) {
                    int_to_array(a, info, value)
                } else if let Some((_, to_signed)) =
                    direct_tag(table, to).filter(|&(bits, _)| bits == a.bits)
                {
                    if a.signed == to_signed {
                        value
                    } else {
                        value::mask(a.repr, to_signed, a.bits, value)
                    }
                } else {
                    return self.try_transmute_fallback(from, to, value, depth);
                }
            }
            // Same-length 32-bit scalar/thin-pointer arrays (e.g. `TypeId`'s `[*const (); 4]`
            // <-> `[u32; 4]` / `[usize; 4]` / `[i32; 4]`), or a 128-bit scalar/thin-pointer array
            // <-> `(u64, u64)` / `(i64, i64)`.
            (ReprClass::Other, ReprClass::Other) => {
                if let Some(expr) = self.transmute_scalar_composites(from, to, &value) {
                    expr
                } else {
                    return self.try_transmute_fallback(from, to, value, depth);
                }
            }
            _ => return self.try_transmute_fallback(from, to, value, depth),
        }))
    }

    /// Converts a pointer-sized integer to a thin pointer (`fn(...)`, `&T`, or `*const T`).
    fn transmute_int_to_thin_pointer(&mut self, from_repr: Repr, to: TypeId, value: Expr) -> Expr {
        let table = self.table;
        let addr = if from_repr.signed {
            value::mask(from_repr.repr, false, from_repr.bits, value)
        } else {
            value
        };
        if matches!(addr, Expr::Num(n) if (0.0..4096.0).contains(&n)) {
            return addr;
        }
        match value::kind(table, table.peeled(to)) {
            Some(TypeKind::FnPtr { .. }) => {
                call_rt(ShimHelper::ResolveAddr, vec![addr, jsast::num(1.0)])
            }
            Some(TypeKind::Reference { pointee, .. }) => {
                self.resolve_int_to_thin_ref(*pointee, addr)
            }
            Some(TypeKind::RawPointer { pointee, .. }) => {
                let size = value::size_of(table, table.peeled(*pointee)).unwrap_or(0);
                if size > 0 {
                    call_rt(ShimHelper::ResolveAddr, vec![addr, jsast::num(size as f64)])
                } else {
                    call_rt(ShimHelper::ResolveAddr, vec![addr])
                }
            }
            _ => addr,
        }
    }

    fn resolve_int_to_thin_ref(&mut self, pointee: TypeId, addr: Expr) -> Expr {
        let table = self.table;
        let size = value::size_of(table, table.peeled(pointee)).unwrap_or(0);
        let resolved = if size > 0 {
            call_rt(ShimHelper::ResolveAddr, vec![addr, jsast::num(size as f64)])
        } else {
            call_rt(ShimHelper::ResolveAddr, vec![addr])
        };
        if value::is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
            let r = jsast::id("$r");
            let is_obj = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, r.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, r.clone()),
                    jsast::string("object"),
                ),
            );
            let as_ref = self.raw_to_ref(pointee, r.clone());
            jsast::call(
                jsast::arrow(vec!["$r".to_owned()], jsast::cond(is_obj, as_ref, r)),
                vec![resolved],
            )
        } else {
            resolved
        }
    }

    /// Direct transmute between equal-length flat byte buffers when at least one side is a
    /// `PodFlat` struct/tuple or a `ByteLayoutUnion` (`Uint8Array(size)`).
    fn try_transmute_flat_bytes(&self, from: TypeId, to: TypeId, value: &Expr) -> Option<Expr> {
        let from_union = self.byte_layout_union_size(from);
        let to_union = self.byte_layout_union_size(to);
        let (from_signed, from_len) = from_union
            .map(|len| (false, len))
            .or_else(|| self.flat_byte_shape(from))?;
        let (to_signed, to_len) = to_union
            .map(|len| (false, len))
            .or_else(|| self.flat_byte_shape(to))?;
        if from_len != to_len {
            return None;
        }
        let from_ta = from_union.is_some() || self.pod_flat_layout(from).is_some();
        let to_ta = to_union.is_some() || self.pod_flat_layout(to).is_some();
        if !from_ta && !to_ta {
            return None;
        }
        let to_ctor = if to_signed { "Int8Array" } else { "Uint8Array" };
        if to_ta {
            if from_ta && from_signed == to_signed {
                return Some(value.clone());
            }
            if from_signed != to_signed {
                return Some(jsast::new(jsast::id(to_ctor), vec![value.clone()]));
            }
            return Some(coerce_to_byte_typed_array(to_ctor, value.clone()));
        }
        if from_signed == to_signed {
            Some(value.clone())
        } else {
            Some(jsast::new(jsast::id(to_ctor), vec![value.clone()]))
        }
    }

    /// Fallback transmute strategies when no direct scalar/array/pointer rule matched.
    fn try_transmute_fallback(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        if let Some(decoded) = self.niche_from_scalar(from, to, value.clone(), depth)? {
            return Ok(Some(decoded));
        }
        if let Some(encoded) = self.niche_to_scalar(from, to, value.clone(), depth)? {
            return Ok(Some(encoded));
        }
        if let Some(mapped) = self.transmute_structural_aggregate(from, to, value.clone(), depth)? {
            return Ok(Some(mapped));
        }
        if let Some(fat) = self.transmute_fat_ptr_aggregate(from, to, value.clone(), depth)? {
            return Ok(Some(fat));
        }
        Ok(super::pod_codec::pod_transmute(self, from, to, value))
    }

    /// Structural field-aligned transmute for equal-size non-native structs, tuples, and
    /// same-length arrays whose fields/elements transmute recursively at matching byte offsets
    /// (e.g. `Box<MaybeUninit<Node<T>>, &Global> -> Box<Node<T>, &Global>` in `LinkedList`).
    fn transmute_structural_aggregate(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let from_p = table.peeled(from);
        let to_p = table.peeled(to);
        let (Some(from_size), Some(to_size)) =
            (value::size_of(table, from_p), value::size_of(table, to_p))
        else {
            return Ok(None);
        };
        if from_size == 0 || from_size != to_size {
            return Ok(None);
        }
        let (Some(from_desc), Some(to_desc)) = (table.get(from_p), table.get(to_p)) else {
            return Ok(None);
        };
        let is_native_carrier = |c: RepresentationCandidate| {
            matches!(
                c,
                RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::BTreeMap
            )
        };
        if is_native_carrier(from_desc.candidate())
            || is_native_carrier(to_desc.candidate())
            || self.pod_flat_layout(from_p).is_some()
            || self.pod_flat_layout(to_p).is_some()
        {
            return Ok(None);
        }

        // Same-length array whose elements transmute recursively (e.g. `[Box<MaybeUninit<T>, &A>; N]`).
        if let (
            TypeKind::Array {
                element: fe,
                length: fl,
            },
            TypeKind::Array {
                element: te,
                length: tl,
            },
        ) = (&from_desc.kind, &to_desc.kind)
        {
            if fl == tl && *fl > 0 {
                let ep = format!("$te{depth}");
                let eid = jsast::id(ep.clone());
                if let Some(mapped) = self.try_transmute(*fe, *te, eid.clone(), depth + 1)? {
                    if mapped == eid {
                        return Ok(Some(value));
                    }
                    return Ok(Some(jsast::method_call(
                        value,
                        "map",
                        vec![jsast::arrow(vec![ep], mapped)],
                    )));
                }
            }
            return Ok(None);
        }

        enum AggShape<'a> {
            Struct {
                fields: &'a [mires_object::jir::types::FieldDescriptor],
            },
            Tuple {
                arity: usize,
                fields: &'a [mires_object::jir::types::FieldDescriptor],
            },
        }
        fn shape_of(desc: &mires_object::jir::types::TypeDescriptor) -> Option<AggShape<'_>> {
            match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => Some(AggShape::Struct {
                    fields: fields.as_slice(),
                }),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                    let fields = desc.js.positional_fields();
                    if fields.len() != elems.len() {
                        return None;
                    }
                    Some(AggShape::Tuple {
                        arity: elems.len(),
                        fields,
                    })
                }
                _ => None,
            }
        }
        let (Some(from_shape), Some(to_shape)) = (shape_of(from_desc), shape_of(to_desc)) else {
            return Ok(None);
        };
        let (from_fields, to_fields) = match (&from_shape, &to_shape) {
            (
                AggShape::Struct { fields: ff } | AggShape::Tuple { fields: ff, .. },
                AggShape::Struct { fields: tf } | AggShape::Tuple { fields: tf, .. },
            ) => (*ff, *tf),
        };
        let mut live_from: Vec<&mires_object::jir::types::FieldDescriptor> =
            from_fields.iter().filter(|f| !table.is_zst(f.ty)).collect();
        let mut live_to: Vec<&mires_object::jir::types::FieldDescriptor> =
            to_fields.iter().filter(|f| !table.is_zst(f.ty)).collect();
        if live_from.is_empty() || live_from.len() != live_to.len() || live_from.len() > 16 {
            return Ok(None);
        }
        live_from.sort_by_key(|f| f.offset);
        live_to.sort_by_key(|f| f.offset);
        for (ff, tf) in live_from.iter().zip(&live_to) {
            if ff.offset != tf.offset {
                return Ok(None);
            }
            let (Some(fs), Some(ts)) = (value::size_of(table, ff.ty), value::size_of(table, tf.ty))
            else {
                return Ok(None);
            };
            if fs != ts {
                return Ok(None);
            }
        }

        let param = format!("$ta{depth}");
        let base = jsast::id(param.clone());
        let mut all_identity = true;
        let mut converted: Vec<(FieldKey, Expr)> = Vec::with_capacity(live_to.len());
        for (ff, tf) in live_from.iter().zip(&live_to) {
            let read = value::field_expr(self.interns, base.clone(), ff.key);
            let Some(next) = self.try_transmute(ff.ty, tf.ty, read.clone(), depth + 1)? else {
                return Ok(None);
            };
            if next != read {
                all_identity = false;
            }
            converted.push((tf.key, next));
        }

        let omit_zst_to = value::can_omit_zst_struct_fields(table, self.interns, to_p);

        // If container shapes and keys match identically and every field transmute is identity,
        // the aggregate value itself is unchanged (zero runtime cost).
        if all_identity {
            let same_container = match (&from_shape, &to_shape) {
                (AggShape::Struct { .. }, AggShape::Struct { .. }) => {
                    let omit_zst_from =
                        value::can_omit_zst_struct_fields(table, self.interns, from_p);
                    let live_keys_match = live_from
                        .iter()
                        .zip(&live_to)
                        .all(|(ff, tf)| ff.key == tf.key);
                    if omit_zst_from && omit_zst_to {
                        live_keys_match
                    } else if !omit_zst_from && !omit_zst_to {
                        from_fields.len() == to_fields.len()
                            && live_keys_match
                            && from_fields
                                .iter()
                                .filter(|f| table.is_zst(f.ty))
                                .all(|f| to_fields.iter().any(|t| t.key == f.key))
                    } else {
                        live_keys_match
                            && from_fields.len() == live_from.len()
                            && to_fields.len() == live_to.len()
                    }
                }
                (AggShape::Tuple { arity: fa, .. }, AggShape::Tuple { arity: ta, .. }) => {
                    fa == ta
                        && live_from
                            .iter()
                            .zip(&live_to)
                            .all(|(ff, tf)| ff.key == tf.key)
                }
                _ => false,
            };
            if same_container {
                return Ok(Some(value));
            }
        }

        let built = match to_shape {
            AggShape::Tuple { arity, .. } => {
                let mut elems = vec![jsast::undefined(); arity];
                for (key, expr) in converted {
                    let FieldKey::Index(idx) = key else {
                        return Ok(None);
                    };
                    if (idx as usize) >= elems.len() {
                        return Ok(None);
                    }
                    elems[idx as usize] = expr;
                }
                jsast::array(elems)
            }
            AggShape::Struct { fields } => {
                let mut entries = Vec::with_capacity(fields.len());
                for (key, expr) in converted {
                    let Some(name) = value::key_name(self.interns, key) else {
                        return Ok(None);
                    };
                    entries.push((name, expr));
                }
                if !omit_zst_to {
                    for f in fields.iter().filter(|f| table.is_zst(f.ty)) {
                        let Some(name) = value::key_name(self.interns, f.key) else {
                            continue;
                        };
                        entries.push((name, jsast::undefined()));
                    }
                }
                jsast::object(entries)
            }
        };
        Ok(Some(jsast::call(
            jsast::arrow(vec![param], built),
            vec![value],
        )))
    }

    /// Transmutes between a fat pointer (`*const/mut dyn Trait`, `*const/mut [T]`, `*const/mut str`,
    /// or unsized-tail pointer) and an equal-size 2-word struct/tuple/array `(data, meta)` (e.g.
    /// `DynRepr { data: *mut (), vtable: *mut () } <-> *mut dyn Fn()` in `alloctests::vec`).
    fn transmute_fat_ptr_aggregate(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let ptr_bytes = u64::from(POINTER_BITS / 8);
        let fat_bytes = ptr_bytes * 2;
        if value::size_of(table, from) != Some(fat_bytes)
            || value::size_of(table, to) != Some(fat_bytes)
        {
            return Ok(None);
        }
        let from_class = ReprClass::of(table, from);
        let to_class = ReprClass::of(table, to);
        match (from_class, to_class) {
            (ReprClass::Pointer(PtrWidth::Wide), ReprClass::Other) => {
                self.fat_ptr_to_pair_agg(from, to, value, depth)
            }
            (ReprClass::Other, ReprClass::Pointer(PtrWidth::Wide)) => {
                self.pair_agg_to_fat_ptr(from, to, value, depth)
            }
            _ => Ok(None),
        }
    }

    fn fat_ptr_to_pair_agg(
        &mut self,
        fat_ty: TypeId,
        agg_ty: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, fat_ty) else {
            return Ok(None);
        };
        let Some(pair) = pair_word_aggregate(table, agg_ty) else {
            return Ok(None);
        };
        if !word_slot_can_unpack(table, pair.f0_ty) || !word_slot_can_unpack(table, pair.f1_ty) {
            return Ok(None);
        }
        let p_name = format!("$fp{depth}");
        let p_id = jsast::id(p_name.clone());
        let fat_is_ref = !value::is_raw(table, fat_ty);
        let pointee_peeled = table.peeled(pointee);
        let (raw_data, raw_meta) = match value::kind(table, pointee_peeled) {
            Some(TypeKind::Dynamic { .. }) => {
                let d = jsast::member(p_id.clone(), mires_jsast::ptr::PTR);
                let d = if fat_is_ref {
                    call_rt(ShimHelper::Unref, vec![d])
                } else {
                    d
                };
                (d, jsast::member(p_id, mires_jsast::ptr::META))
            }
            _ if table.unsized_tail(pointee_peeled).is_some() => {
                let d = jsast::member(p_id.clone(), mires_jsast::ptr::PTR);
                let d = if fat_is_ref {
                    call_rt(ShimHelper::Box, vec![d])
                } else {
                    d
                };
                (d, jsast::member(p_id, mires_jsast::ptr::META))
            }
            Some(TypeKind::Slice(elem)) => {
                let d = if table.is_zst(*elem) {
                    mires_jsast::ptr::slot_buf(p_id.clone())
                } else {
                    mires_jsast::ptr::slot(
                        mires_jsast::ptr::slot_buf(p_id.clone()),
                        mires_jsast::ptr::slot_off(p_id.clone()),
                    )
                };
                (d, mires_jsast::ptr::slot_len(p_id))
            }
            Some(TypeKind::Str) => {
                let slice_id = if !self.is_fat_str_ptr(fat_ty) {
                    self.str_to_bytes(p_id)
                } else {
                    p_id
                };
                let (setup, s) = self.reread(
                    slice_id,
                    &[
                        mires_jsast::ptr::BUF,
                        mires_jsast::ptr::OFF,
                        mires_jsast::ptr::LEN,
                    ],
                );
                let d = super::ptr::sequenced(
                    setup,
                    mires_jsast::ptr::slot(
                        mires_jsast::ptr::slot_buf(s.clone()),
                        mires_jsast::ptr::slot_off(s.clone()),
                    ),
                );
                (d, mires_jsast::ptr::slot_len(s))
            }
            _ => return Ok(None),
        };
        let elem_size = match value::kind(table, pointee_peeled) {
            Some(TypeKind::Slice(elem)) => value::size_of(table, *elem).unwrap_or(1).max(1),
            _ => 1,
        };
        let f0 = convert_word_from_ptr(table, raw_data, elem_size, pair.f0_ty);
        let f1 = convert_word_from_meta(table, raw_meta, pair.f1_ty);
        let Some(built) = build_pair_word_aggregate(self.interns, table, agg_ty, &pair, f0, f1)
        else {
            return Ok(None);
        };
        Ok(Some(jsast::call(
            jsast::arrow(vec![p_name], built),
            vec![value],
        )))
    }

    fn pair_agg_to_fat_ptr(
        &mut self,
        agg_ty: TypeId,
        fat_ty: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, fat_ty) else {
            return Ok(None);
        };
        let Some(pair) = pair_word_aggregate(table, agg_ty) else {
            return Ok(None);
        };
        let a_name = format!("$fa{depth}");
        let a_id = jsast::id(a_name.clone());
        let raw_f0 = value::field_expr(self.interns, a_id.clone(), pair.f0_key);
        let raw_f1 = value::field_expr(self.interns, a_id, pair.f1_key);
        let data = normalize_word_to_ptr(table, raw_f0, pair.f0_ty);
        let meta = normalize_word_to_meta(table, raw_f1, pair.f1_ty);
        let to_is_ref = !value::is_raw(table, fat_ty);
        let to_is_mut = value::is_mutable_ptr(table, fat_ty);
        let pointee_peeled = table.peeled(pointee);
        let rebuilt = match value::kind(table, pointee_peeled) {
            Some(TypeKind::Dynamic { .. }) if !to_is_ref => mires_jsast::ptr::fat_dyn(data, meta),
            _ if table.unsized_tail(pointee_peeled).is_some() && !to_is_ref => {
                mires_jsast::ptr::fat_dyn(data, meta)
            }
            Some(TypeKind::Slice(_) | TypeKind::Str) => {
                let fat = self.build_fat(
                    pointee_peeled,
                    self.is_fat_str_ptr(fat_ty) || to_is_mut,
                    Some(pair.f0_ty),
                    data,
                    meta,
                )?;
                if to_is_ref
                    && matches!(value::kind(table, pointee_peeled), Some(TypeKind::Slice(_)))
                {
                    self.raw_to_ref(pointee_peeled, fat)
                } else {
                    fat
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(jsast::call(
            jsast::arrow(vec![a_name], rebuilt),
            vec![value],
        )))
    }

    /// Converts a thin pointer expression of type `from` into its runtime address expression.
    fn thin_ptr_addr(&self, from: TypeId, value: Expr) -> Expr {
        let table = self.table;
        match value::pointee_of(table, from) {
            Some(pointee) => {
                let raw = if !value::is_raw(table, from) {
                    self.ref_value_to_raw(pointee, value)
                } else {
                    value
                };
                self.ptr_addr_noexpose(pointee, raw)
            }
            None if matches!(value::kind(table, from), Some(TypeKind::FnPtr { .. })) => call_rt(
                ShimHelper::Addr,
                vec![value, jsast::num(1.0), jsast::num(0.0)],
            ),
            None => value,
        }
    }

    /// Converts a reference value (rather than a place expression) to a raw pointer.
    /// Unlike `ptr::ref_to_raw`, this never treats an enclosing `Expr::Member` or `Expr::Index`
    /// (such as `$n._0` from `niche_to_scalar` or a wrapper field) as the pointee's container.
    pub(super) fn ref_value_to_raw(&self, pointee: TypeId, reference: Expr) -> Expr {
        if self.table.unsized_tail(pointee).is_some() {
            return call_rt(ShimHelper::TailRaw, vec![reference]);
        }
        if !value::is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return reference;
        }
        call_rt(ShimHelper::Box, vec![reference])
    }

    /// Strips every single-non-ZST-field wrapper off a value.
    fn unwrap_wrappers(&self, ty: TypeId, value: Expr) -> (TypeId, Expr) {
        let (mut ty, mut value) = (ty, value);
        for _ in 0..16 {
            if self.pod_flat_layout(ty).is_some() {
                break;
            }
            let Some((inner, key)) = self.sole_field(ty) else {
                break;
            };
            value = value::field_expr(self.interns, value, key);
            ty = inner;
        }
        (ty, value)
    }

    /// The destination's wrappers: the innermost type, and the `(key, arity)` entries to put back
    /// around a value of it, outermost first.
    fn target_wrappers(&self, ty: TypeId) -> (TypeId, Vec<(FieldKey, usize)>) {
        let mut ty = ty;
        let mut wrappers = Vec::new();
        for _ in 0..16 {
            if self.pod_flat_layout(ty).is_some() {
                break;
            }
            let Some((inner, key, arity)) = self.sole_field_with_arity(ty) else {
                break;
            };
            wrappers.push((key, arity));
            ty = inner;
        }
        (ty, wrappers)
    }

    /// Puts the destination's wrappers back around a transmuted value.
    fn rebuild(&self, wrappers: &[(FieldKey, usize)], value: Expr) -> Expr {
        let mut value = value;
        for &(key, arity) in wrappers.iter().rev() {
            value = match key {
                // A struct is an object keyed by field name; the zero sized fields that were
                // skipped are `undefined`, which is what reading a missing key gives anyway.
                FieldKey::Name(_) => match value::key_name(self.interns, key) {
                    Some(name) => jsast::object(vec![(name, value)]),
                    None => value,
                },
                FieldKey::Index(idx) => {
                    let idx = idx as usize;
                    let len = arity.max(idx + 1);
                    let mut elems = Vec::with_capacity(len);
                    let mut val = Some(value);
                    for i in 0..len {
                        elems.push(if i == idx {
                            val.take().expect("idx < len")
                        } else {
                            jsast::undefined()
                        });
                    }
                    jsast::array(elems)
                }
                // A transparent union is its field: there is no wrapper to put back.
                FieldKey::Transparent => value,
            };
        }
        value
    }

    /// A `transmute` from an integer into a niche encoded enum, decoded at run time.
    ///
    /// This is how `NonZero::<T>::new` is written, and through it a good deal of `core::num`. It
    /// applies only when the destination is an enum whose tag is niche encoded and as wide as the
    /// source integer, every inhabited niche variant carries no non-zero-sized data, and the
    /// untagged variant carries exactly one non-zero-sized field.
    fn niche_from_scalar(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let is_thin_ptr = matches!(
            ReprClass::of(table, from),
            ReprClass::Pointer(PtrWidth::Thin)
        );
        let bits = if is_thin_ptr {
            POINTER_BITS
        } else {
            let Some(bits) = super::pod_codec::niche_scalar_bits(table, from) else {
                return Ok(None);
            };
            bits
        };
        let peeled = table.peeled(to);
        let Some(TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Niche(niche),
                    ..
                },
            ..
        }) = value::kind(table, peeled)
        else {
            return Ok(None);
        };
        if value::size_of(table, from) != value::size_of(table, peeled)
            || value::niche_width(table, variants.as_slice(), niche) != Some(bits)
        {
            return Ok(None);
        }
        let Some(tags) = value::niche_variant_tags(table, variants.as_slice(), niche, bits) else {
            return Ok(None);
        };

        let untagged = niche.untagged_variant;
        let payload = &variants[untagged];
        let mut live = payload.fields.iter().filter(|f| !table.is_zst(f.ty));
        let Some(field) = live.next() else {
            return Ok(None);
        };
        if live.next().is_some() {
            return Ok(None);
        }
        let Some(key) = value::key_name(self.interns, field.key) else {
            return Ok(None);
        };

        // When transmuting a thin pointer (raw ptr / ref / `fn(...)`) into a pointer-niche enum
        // like `Option<NonNull<T>>`, keep pointer provenance and test null via `__rt.ptr_is_null`.
        // When transmuting into an integer-niche enum like `Option<NonZero<usize>>` (e.g.
        // `FnAddr::addr` after MIR fuses `ptr::addr` + `NonZero::new`), materialize the 32-bit
        // address first and compare against integer niche values.
        let keep_ptr_provenance = is_thin_ptr
            && matches!(
                ReprClass::of(table, field.ty),
                ReprClass::Pointer(PtrWidth::Thin)
            );
        let bound = jsast::id(NICHE_PARAM);

        let mut niche_cases = Vec::with_capacity(tags.len());
        for (variant_index, raw_bits) in tags {
            let empty = &variants[VariantIdx(variant_index)];
            if empty.fields.iter().any(|f| !table.is_zst(f.ty)) {
                return Ok(None);
            }
            let cond = if keep_ptr_provenance {
                if raw_bits != 0 {
                    return Ok(None);
                }
                call_rt(ShimHelper::PtrIsNull, vec![bound.clone()])
            } else if is_thin_ptr {
                jsast::binary(
                    BinOp::StrictEq,
                    bound.clone(),
                    jsast::num((raw_bits as u32) as f64),
                )
            } else {
                let Some(niche_lit) = super::pod_codec::niche_scalar_literal(table, from, raw_bits)
                else {
                    return Ok(None);
                };
                jsast::binary(BinOp::StrictEq, bound.clone(), niche_lit)
            };
            let Some(empty_value) =
                value::enum_value(table, self.interns, to, variant_index, Vec::new())
            else {
                return Ok(None);
            };
            niche_cases.push((cond, empty_value));
        }

        let (arg_expr, filled_field) = if is_thin_ptr && !keep_ptr_provenance {
            let (inner_field, wrappers) = self.target_wrappers(field.ty);
            let ReprClass::Int(b) = ReprClass::of(table, inner_field) else {
                return Ok(None);
            };
            if b.bits != POINTER_BITS {
                return Ok(None);
            }
            let addr = jsast::u32_wrap(self.thin_ptr_addr(from, value));
            let masked = value::mask(b.repr, b.signed, b.bits, bound.clone());
            (addr, self.rebuild(&wrappers, masked))
        } else {
            let Some(filled_field) =
                self.try_transmute(from, field.ty, bound.clone(), depth + 1)?
            else {
                return Ok(None);
            };
            (value, filled_field)
        };
        let Some(filled) = value::enum_value(
            table,
            self.interns,
            to,
            untagged.as_u32(),
            vec![(key, filled_field)],
        ) else {
            return Ok(None);
        };
        // When every niche case maps a non-float scalar value directly to itself (e.g.
        // `ZeroNicheU32`: `$n === 0 ? 0 : $n` for `u32 -> Option<NonZeroU32>`, or
        // `$n === 0 ? 0 : $n >>> 0` for `i32 -> Option<NonZeroU32>`), elide the IIFE and branch.
        let is_zero_niche_case = |(cond, empty_value): &(Expr, Expr)| {
            matches!(
                (cond, empty_value),
                (Expr::Binary(BinOp::StrictEq, lhs, rhs), Expr::Num(ev))
                    if **lhs == bound && matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) && *ev == 0.0
            )
        };
        if filled == bound
            && niche_cases.iter().all(|(cond, empty_value)| {
                matches!(
                    cond,
                    Expr::Binary(BinOp::StrictEq, lhs, rhs)
                        if **lhs == bound && **rhs == *empty_value
                )
            })
        {
            return Ok(Some(arg_expr));
        }
        if matches!(
            &filled,
            Expr::Binary(BinOp::UShr, lhs, rhs)
                if **lhs == bound && matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0)
        ) && niche_cases.iter().all(is_zero_niche_case)
        {
            return Ok(Some(jsast::u32_wrap(arg_expr)));
        }
        let mut decoded = filled;
        for (cond, empty_value) in niche_cases.into_iter().rev() {
            decoded = jsast::cond(cond, empty_value, decoded);
        }
        Ok(Some(jsast::call(
            jsast::arrow(vec![NICHE_PARAM.to_owned()], decoded),
            vec![arg_expr],
        )))
    }

    /// The other direction of [`Self::niche_from_scalar`]: a niche encoded enum transmuted to the
    /// integer its layout stores (`intrinsics.rs::niche_to_scalar`).
    ///
    /// `core` writes `PartialOrd::lt` for `[T]` as a transmute of a `ControlFlow<bool>` to `u8`
    /// (`slice/cmp.rs`, `as_underlying`). Each inhabited niche variant maps to its wrapped niche
    /// bit pattern formatted at the destination integer's width and signedness, and the untagged
    /// variant is its one payload field transmuted into the integer. Both directions round trip
    /// across all signed and unsigned integer widths and wrapping niche ranges.
    fn niche_to_scalar(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: Expr,
        depth: usize,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let Some(bits) = super::pod_codec::niche_scalar_bits(table, to) else {
            return Ok(None);
        };
        let peeled = table.peeled(from);
        let Some(TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Niche(niche),
                    ..
                },
            ..
        }) = value::kind(table, peeled)
        else {
            return Ok(None);
        };
        if value::size_of(table, to) != value::size_of(table, peeled)
            || value::niche_width(table, variants.as_slice(), niche) != Some(bits)
        {
            return Ok(None);
        }
        let Some(repr) = table.enum_repr(peeled) else {
            return Ok(None);
        };
        if matches!(
            repr,
            EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                    | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
                    | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            )
        ) {
            return Ok(None);
        }
        let Some(tags) = value::niche_variant_tags(table, variants.as_slice(), niche, bits) else {
            return Ok(None);
        };
        let mut niche_cases = Vec::with_capacity(tags.len());
        for (variant_index, raw_bits) in tags {
            let empty = &variants[VariantIdx(variant_index)];
            if empty.fields.iter().any(|field| !table.is_zst(field.ty)) {
                return Ok(None);
            }
            let Some(niche_lit) = super::pod_codec::niche_scalar_literal(table, to, raw_bits)
            else {
                return Ok(None);
            };
            let Some(tag_lit) = value::variant_tag(table, self.interns, peeled, variant_index)
            else {
                return Ok(None);
            };
            niche_cases.push((tag_lit, niche_lit));
        }

        let untagged = niche.untagged_variant;
        let payload = &variants[untagged];
        let mut live = payload.fields.iter().filter(|f| !table.is_zst(f.ty));
        let Some(field) = live.next() else {
            return Ok(None);
        };
        if live.next().is_some() {
            return Ok(None);
        }
        let bound = jsast::id(NICHE_PARAM);
        let payload_input = if repr.is_null_or_sentinel_niche() {
            bound.clone()
        } else {
            value::field_expr(self.interns, bound.clone(), field.key)
        };
        let Some(payload_bits) = self.try_transmute(field.ty, to, payload_input, depth + 1)? else {
            return Ok(None);
        };
        // Symmetric identity elision for `ZeroNicheU32 -> u32` (`$n === 0 ? 0 : $n` -> `value`)
        // and `ZeroNicheU32 -> i32` (`$n === 0 ? 0 : $n | 0` -> `value | 0`).
        let tag_is_bound = value::tag_expr(repr, bound.clone()) == bound;
        if tag_is_bound
            && payload_bits == bound
            && niche_cases
                .iter()
                .all(|(tag_lit, niche_lit)| tag_lit == niche_lit)
        {
            return Ok(Some(value));
        }
        if tag_is_bound
            && matches!(
                &payload_bits,
                Expr::Binary(BinOp::BitOr, lhs, rhs)
                    if **lhs == bound && matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0)
            )
            && niche_cases.iter().all(|(tag_lit, niche_lit)| {
                matches!(tag_lit, Expr::Num(a) if *a == 0.0)
                    && matches!(niche_lit, Expr::Num(b) if *b == 0.0)
            })
        {
            return Ok(Some(jsast::i32_wrap(value)));
        }
        let mut encoded = payload_bits;
        for (tag_lit, niche_lit) in niche_cases.into_iter().rev() {
            let is_variant = jsast::binary(
                BinOp::StrictEq,
                value::tag_expr(repr, bound.clone()),
                tag_lit,
            );
            encoded = jsast::cond(is_variant, niche_lit, encoded);
        }
        Ok(Some(jsast::call(
            jsast::arrow(vec![NICHE_PARAM.to_owned()], encoded),
            vec![value],
        )))
    }
}

/// Shape of a 2-word aggregate (struct, tuple, or `[E; 2]`) matching a 2-word fat pointer.
struct PairWordAggregate {
    kind: PairAggKind,
    f0_key: FieldKey,
    f0_ty: TypeId,
    f1_key: FieldKey,
    f1_ty: TypeId,
    zst_keys: Vec<FieldKey>,
}

enum PairAggKind {
    Struct,
    Tuple(usize),
    Array,
}

fn is_word_scalar_or_thin_ptr(table: &mires_object::jir::types::TypeTable, ty: TypeId) -> bool {
    match ReprClass::of(table, ty) {
        ReprClass::Pointer(PtrWidth::Thin) => true,
        ReprClass::Int(r) => r.bits == POINTER_BITS,
        _ => false,
    }
}

fn word_slot_can_unpack(table: &mires_object::jir::types::TypeTable, ty: TypeId) -> bool {
    match ReprClass::of(table, ty) {
        ReprClass::Pointer(PtrWidth::Thin) => {
            value::is_raw(table, ty)
                || matches!(
                    value::kind(table, table.peeled(ty)),
                    Some(TypeKind::FnPtr { .. })
                )
        }
        ReprClass::Int(r) => r.bits == POINTER_BITS,
        _ => false,
    }
}

fn pair_word_aggregate(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
) -> Option<PairWordAggregate> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.candidate().is_special_repr() {
        return None;
    }
    let word_bytes = u64::from(POINTER_BITS / 8);
    match &desc.kind {
        TypeKind::Array { element, length: 2 } => {
            if value::size_of(table, *element) != Some(word_bytes)
                || !is_word_scalar_or_thin_ptr(table, *element)
            {
                return None;
            }
            Some(PairWordAggregate {
                kind: PairAggKind::Array,
                f0_key: FieldKey::Index(0),
                f0_ty: *element,
                f1_key: FieldKey::Index(1),
                f1_ty: *element,
                zst_keys: Vec::new(),
            })
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. }
            if desc.js.positional_fields().len() == elems.len() =>
        {
            let mut live: Vec<&mires_object::jir::types::FieldDescriptor> = desc
                .js
                .positional_fields()
                .iter()
                .filter(|f| !table.is_zst(f.ty))
                .collect();
            if live.len() != 2 {
                return None;
            }
            live.sort_by_key(|f| f.offset);
            if live[0].offset != 0
                || live[1].offset != word_bytes
                || value::size_of(table, live[0].ty) != Some(word_bytes)
                || value::size_of(table, live[1].ty) != Some(word_bytes)
                || !is_word_scalar_or_thin_ptr(table, live[0].ty)
                || !is_word_scalar_or_thin_ptr(table, live[1].ty)
            {
                return None;
            }
            Some(PairWordAggregate {
                kind: PairAggKind::Tuple(elems.len()),
                f0_key: live[0].key,
                f0_ty: live[0].ty,
                f1_key: live[1].key,
                f1_ty: live[1].ty,
                zst_keys: Vec::new(),
            })
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut live = Vec::new();
            let mut zst_keys = Vec::new();
            for f in fields {
                if table.is_zst(f.ty) {
                    zst_keys.push(f.key);
                } else {
                    live.push(f);
                }
            }
            if live.len() != 2 {
                return None;
            }
            live.sort_by_key(|f| f.offset);
            if live[0].offset != 0
                || live[1].offset != word_bytes
                || value::size_of(table, live[0].ty) != Some(word_bytes)
                || value::size_of(table, live[1].ty) != Some(word_bytes)
                || !is_word_scalar_or_thin_ptr(table, live[0].ty)
                || !is_word_scalar_or_thin_ptr(table, live[1].ty)
            {
                return None;
            }
            Some(PairWordAggregate {
                kind: PairAggKind::Struct,
                f0_key: live[0].key,
                f0_ty: live[0].ty,
                f1_key: live[1].key,
                f1_ty: live[1].ty,
                zst_keys,
            })
        }
        _ => None,
    }
}

fn convert_word_from_ptr(
    table: &mires_object::jir::types::TypeTable,
    expr: Expr,
    elem_size: u64,
    target_ty: TypeId,
) -> Expr {
    match ReprClass::of(table, target_ty) {
        ReprClass::Int(r) => value::mask(
            r.repr,
            r.signed,
            r.bits,
            call_rt(
                ShimHelper::Addr,
                vec![expr, jsast::num(elem_size as f64), jsast::num(0.0)],
            ),
        ),
        _ => expr,
    }
}

fn convert_word_from_meta(
    table: &mires_object::jir::types::TypeTable,
    expr: Expr,
    target_ty: TypeId,
) -> Expr {
    match ReprClass::of(table, target_ty) {
        ReprClass::Int(r) => value::mask(
            r.repr,
            r.signed,
            r.bits,
            call_rt(
                ShimHelper::Addr,
                vec![expr, jsast::num(1.0), jsast::num(0.0)],
            ),
        ),
        _ => expr,
    }
}

fn normalize_word_to_ptr(
    table: &mires_object::jir::types::TypeTable,
    expr: Expr,
    src_ty: TypeId,
) -> Expr {
    match ReprClass::of(table, src_ty) {
        ReprClass::Int(r) if r.signed => value::mask(r.repr, false, r.bits, expr),
        _ => expr,
    }
}

fn normalize_word_to_meta(
    table: &mires_object::jir::types::TypeTable,
    expr: Expr,
    src_ty: TypeId,
) -> Expr {
    match ReprClass::of(table, src_ty) {
        ReprClass::Int(r) if r.signed => value::mask(r.repr, false, r.bits, expr),
        _ => expr,
    }
}

fn build_pair_word_aggregate(
    interns: &mires_object::jir::interns::Interns,
    table: &mires_object::jir::types::TypeTable,
    agg_ty: TypeId,
    pair: &PairWordAggregate,
    f0: Expr,
    f1: Expr,
) -> Option<Expr> {
    match pair.kind {
        PairAggKind::Array => Some(jsast::array(vec![f0, f1])),
        PairAggKind::Tuple(arity) => {
            let mut elems = vec![jsast::undefined(); arity];
            let (FieldKey::Index(i0), FieldKey::Index(i1)) = (pair.f0_key, pair.f1_key) else {
                return None;
            };
            *elems.get_mut(i0 as usize)? = f0;
            *elems.get_mut(i1 as usize)? = f1;
            Some(jsast::array(elems))
        }
        PairAggKind::Struct => {
            let k0 = value::key_name(interns, pair.f0_key)?;
            let k1 = value::key_name(interns, pair.f1_key)?;
            let mut entries = vec![(k0, f0), (k1, f1)];
            if !value::can_omit_zst_struct_fields(table, interns, agg_ty) {
                for &zk in &pair.zst_keys {
                    let name = value::key_name(interns, zk)?;
                    entries.push((name, jsast::undefined()));
                }
            }
            Some(jsast::object(entries))
        }
    }
}

/// Detects whether an expression is an aborting zombie emitted by `JsCx::zombie`.
fn is_zombie_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Call(callee, args) if args.is_empty() => matches!(
            callee.as_ref(),
            Expr::Arrow(_, mires_jsast::jsast::ArrowBody::Block(stmts))
                if stmts.iter().any(|s| matches!(s, Stmt::Throw(_)))
        ),
        _ => false,
    }
}

/// The width and signedness of a fieldless enum whose value **is** its discriminant
/// (`value.rs::direct_tag`).
fn direct_tag(table: &mires_object::jir::types::TypeTable, ty: TypeId) -> Option<(u32, bool)> {
    match table.enum_repr(table.peeled(ty))? {
        EnumRepr::Wire(WireEnumRepr::Number { width, signed }) => Some((width.bits(), signed)),
        _ => None,
    }
}

/// Element kind of a scalar-array transmute lane.
#[derive(Clone, Copy)]
enum ScalarElemKind {
    Int,
    Bool,
    ThinPtr {
        pointee: Option<TypeId>,
        is_ref: bool,
    },
}

/// Element width, signedness, length, and optional TypedArray constructor of `[E; N]` or a
/// `PodFlat` struct/tuple when `E` is a plain scalar integer, `bool`, `char`, fieldless
/// integer-`repr` enum, or thin pointer.
#[derive(Clone, Copy)]
struct ScalarArrayInfo {
    count: u32,
    elem_bits: u32,
    elem_signed: bool,
    elem_kind: ScalarElemKind,
    ta_ctor: Option<&'static str>,
}

/// Coerces a byte-array expression (either a plain JS `Array` or an already-typed `Uint8Array` /
/// `Int8Array`) to the target TypedArray constructor without copying when already an instance.
fn coerce_to_byte_typed_array(ctor: &str, value: Expr) -> Expr {
    match &value {
        Expr::Array(_) => jsast::new(jsast::id(ctor), vec![value]),
        Expr::New(callee, _) if matches!(callee.as_ref(), Expr::Ident(id) if id == ctor) => value,
        Expr::Ident(_) => {
            let is_ta = jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![value.clone()]),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(value.clone(), "constructor"),
                    jsast::id(ctor),
                ),
            );
            jsast::cond(
                is_ta,
                value.clone(),
                jsast::new(jsast::id(ctor), vec![value]),
            )
        }
        _ => {
            let bound = jsast::id(BYTES_PARAM);
            let is_ta = jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![bound.clone()]),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(bound.clone(), "constructor"),
                    jsast::id(ctor),
                ),
            );
            let body = jsast::cond(
                is_ta,
                bound.clone(),
                jsast::new(jsast::id(ctor), vec![bound]),
            );
            jsast::call(
                jsast::arrow(vec![BYTES_PARAM.to_owned()], body),
                vec![value],
            )
        }
    }
}

/// Element layout of `[E; N]` for scalar array <-> integer transmutations.
fn scalar_array_info(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
) -> Option<ScalarArrayInfo> {
    let TypeKind::Array { element, length } = value::kind(table, table.peeled(ty))? else {
        return None;
    };
    let count = u32::try_from(*length).ok()?;
    if count == 0 {
        return None;
    }
    let elem = table.peeled(*element);
    if let Some((signed, bits)) = table.int_info(elem) {
        return matches!(bits, 8 | 16 | 32 | 64).then_some(ScalarArrayInfo {
            count,
            elem_bits: bits,
            elem_signed: signed,
            elem_kind: ScalarElemKind::Int,
            ta_ctor: None,
        });
    }
    match value::kind(table, elem)? {
        TypeKind::Bool => Some(ScalarArrayInfo {
            count,
            elem_bits: 8,
            elem_signed: false,
            elem_kind: ScalarElemKind::Bool,
            ta_ctor: None,
        }),
        TypeKind::Char => Some(ScalarArrayInfo {
            count,
            elem_bits: 32,
            elem_signed: false,
            elem_kind: ScalarElemKind::Int,
            ta_ctor: None,
        }),
        TypeKind::FnPtr { .. } => Some(ScalarArrayInfo {
            count,
            elem_bits: POINTER_BITS,
            elem_signed: false,
            elem_kind: ScalarElemKind::ThinPtr {
                pointee: None,
                is_ref: false,
            },
            ta_ctor: None,
        }),
        TypeKind::RawPointer { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(ScalarArrayInfo {
                count,
                elem_bits: POINTER_BITS,
                elem_signed: false,
                elem_kind: ScalarElemKind::ThinPtr {
                    pointee: Some(*pointee),
                    is_ref: false,
                },
                ta_ctor: None,
            })
        }
        TypeKind::Reference { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(ScalarArrayInfo {
                count,
                elem_bits: POINTER_BITS,
                elem_signed: false,
                elem_kind: ScalarElemKind::ThinPtr {
                    pointee: Some(*pointee),
                    is_ref: true,
                },
                ta_ctor: None,
            })
        }
        _ => direct_tag(table, elem).and_then(|(bits, signed)| {
            matches!(bits, 8 | 16 | 32 | 64).then_some(ScalarArrayInfo {
                count,
                elem_bits: bits,
                elem_signed: signed,
                elem_kind: ScalarElemKind::Int,
                ta_ctor: None,
            })
        }),
    }
}

/// Pair of 64-bit integer representations if `ty` is a 2-tuple `(i64|u64, i64|u64)`.
fn int64_pair_tuple(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
) -> Option<(bool, bool)> {
    let TypeKind::Tuple(elems) = value::kind(table, table.peeled(ty))? else {
        return None;
    };
    let [first, second] = elems.as_slice() else {
        return None;
    };
    let (s0, b0) = table.int_info(table.peeled(*first))?;
    let (s1, b1) = table.int_info(table.peeled(*second))?;
    (b0 == 64 && b1 == 64).then_some((s0, s1))
}

/// Shared `__rt` scratch TypedArray view for ES2018-safe 32/64-bit float/int bit-casts.
fn scratch_bit_cast_view(ctor: &str) -> Option<ShimHelper> {
    match ctor {
        "Float32Array" => Some(ShimHelper::BcF32),
        "Uint32Array" => Some(ShimHelper::BcU32),
        "Int32Array" => Some(ShimHelper::BcI32),
        "Float64Array" => Some(ShimHelper::BcF64),
        _ => None,
    }
}

/// The bits of `value`, read back as another type.
///
/// Under `optimized`, pairs among `Float32Array` / `Uint32Array` / `Int32Array` / `Float64Array`
/// reuse shared zero-allocation `__rt._bc_*` scratch views (writing directly to a `TypedArray`
/// slot avoids V8's `PACKED_DOUBLE_ELEMENTS` array-literal `NaN` canonicalization, MIRES-023,
/// and JS evaluates `value` completely before writing the slot and reading back the target view).
///
/// Unoptimized builds and `BigInt64Array`/`BigUint64Array` pairs keep `From.of(value)` so
/// standalone unoptimized tests need no runtime shim and ES2018 stays intact.
fn bit_cast(from: &str, to: &str, value: Expr, optimized: bool) -> Expr {
    if optimized {
        if let (Some(from_view), Some(to_view)) =
            (scratch_bit_cast_view(from), scratch_bit_cast_view(to))
        {
            return jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::index(rt_member_expr(from_view), jsast::num(0)),
                    value,
                ),
                jsast::index(rt_member_expr(to_view), jsast::num(0)),
            ]);
        }
    }
    let source = jsast::method_call(jsast::id(from), "of", vec![value]);
    let view = jsast::new(jsast::id(to), vec![jsast::member(source, "buffer")]);
    jsast::index(view, jsast::num(0))
}

/// The typed array constructor holding a float of this width.
fn float_array(bits: u32) -> &'static str {
    if bits == 32 {
        "Float32Array"
    } else {
        "Float64Array"
    }
}

/// The typed array constructor holding an integer of this width and signedness.
fn int_array(int: Repr) -> &'static str {
    match (int.signed, int.bits) {
        (true, 32) => "Int32Array",
        (false, 32) => "Uint32Array",
        (true, _) => "BigInt64Array",
        (false, _) => "BigUint64Array",
    }
}

impl JsCx<'_> {
    fn scalar_array_info(&self, ty: TypeId) -> Option<ScalarArrayInfo> {
        if let Some(layout) = self.pod_flat_layout(ty) {
            let count = u32::try_from(layout.len).ok()?;
            if count == 0 {
                return None;
            }
            return Some(ScalarArrayInfo {
                count,
                elem_bits: 8,
                elem_signed: layout.elem.signed(),
                elem_kind: ScalarElemKind::Int,
                ta_ctor: Some(layout.elem.ta_ctor()),
            });
        }
        scalar_array_info(self.table, ty)
    }

    /// Exposes thin-pointer address extraction to [`super::pod_codec`].
    pub(super) fn pod_thin_ptr_addr(
        &self,
        pointee: Option<TypeId>,
        is_ref: bool,
        read: Expr,
    ) -> Expr {
        self.thin_ptr_lane_addr(pointee, is_ref, read)
    }

    /// Extracts the unsigned 32-bit address of a thin-pointer lane in a scalar array.
    fn thin_ptr_lane_addr(&self, pointee: Option<TypeId>, is_ref: bool, read: Expr) -> Expr {
        let address = match pointee {
            Some(pointee) => {
                let raw = if is_ref {
                    self.ref_value_to_raw(pointee, read)
                } else {
                    read
                };
                self.ptr_addr(pointee, raw)
            }
            None => call_rt(ShimHelper::Addr, vec![read, jsast::num(1.0)]),
        };
        jsast::u32_wrap(address)
    }

    fn scalar_elem_to_i32(&self, kind: ScalarElemKind, read: Expr) -> super::i64_pair::Int32Expr {
        match kind {
            ScalarElemKind::Int | ScalarElemKind::Bool => super::i64_pair::Int32Expr::wrap(read),
            ScalarElemKind::ThinPtr { pointee, is_ref } => {
                super::i64_pair::Int32Expr::wrap(self.thin_ptr_lane_addr(pointee, is_ref, read))
            }
        }
    }

    /// `[E; N]` to the integer those elements spell, little endian.
    fn array_to_int(&self, arr: ScalarArrayInfo, int: Repr, value: Expr) -> Expr {
        let bound = jsast::id(BYTES_PARAM);
        let big = int.repr == IntRepr::BigInt;
        let lane = |index: u32| {
            let read = jsast::index(bound.clone(), jsast::num(index));
            let unsigned = match arr.elem_kind {
                ScalarElemKind::Bool => jsast::cond(read, jsast::num(1), jsast::num(0)),
                ScalarElemKind::ThinPtr { pointee, is_ref } => {
                    self.thin_ptr_lane_addr(pointee, is_ref, read)
                }
                ScalarElemKind::Int if arr.elem_bits == 64 => {
                    return jsast::call(
                        jsast::member(jsast::id("BigInt"), "asUintN"),
                        vec![jsast::num(64), read],
                    );
                }
                ScalarElemKind::Int if arr.elem_signed => match arr.elem_bits {
                    8 => jsast::binary(BinOp::BitAnd, read, jsast::num(255)),
                    16 => jsast::binary(BinOp::BitAnd, read, jsast::num(65535)),
                    32 => jsast::u32_wrap(read),
                    _ => unreachable!(),
                },
                ScalarElemKind::Int => read,
            };
            if big {
                jsast::call(jsast::id("BigInt"), vec![unsigned])
            } else {
                unsigned
            }
        };
        let shift = |amount: u32| {
            if big {
                jsast::bigint(amount)
            } else {
                jsast::num(amount)
            }
        };
        let mut combined = lane(0);
        for index in 1..arr.count {
            let shifted = jsast::binary(BinOp::Shl, lane(index), shift(index * arr.elem_bits));
            combined = jsast::binary(BinOp::BitOr, combined, shifted);
        }
        let combined = value::mask(int.repr, int.signed, int.bits, combined);
        jsast::call(
            jsast::arrow(vec![BYTES_PARAM.to_owned()], combined),
            vec![value],
        )
    }

    /// Transmutations between scalar/thin-pointer arrays and matching-width composite layouts:
    /// `[E1; N] <-> [E2; N]` (for 32-bit integer/pointer elements) and 128-bit `[E; N]` <->
    /// `(u64|i64, u64|i64)`.
    fn transmute_scalar_composites(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        if let (Some(from_arr), Some(to_arr)) =
            (self.scalar_array_info(from), self.scalar_array_info(to))
        {
            if from_arr.count == to_arr.count
                && from_arr.elem_bits == POINTER_BITS
                && to_arr.elem_bits == POINTER_BITS
                // Never collapse `[ThinPtr; N] -> [ThinPtr; N]` (e.g. `core::array::each_ref` /
                // `each_mut` transmuting `[*const Cell<T>; N] -> [&Cell<T>; N]`) into bare integer
                // addresses: let `transmute_structural_aggregate` convert each element recursively
                // with full pointer provenance and `raw_to_ref`/`ref_to_raw` adaptation.
                && !(matches!(from_arr.elem_kind, ScalarElemKind::ThinPtr { .. })
                    && matches!(to_arr.elem_kind, ScalarElemKind::ThinPtr { .. }))
            {
                let bound = jsast::id(BYTES_PARAM);
                let elems = (0..from_arr.count)
                    .map(|index| {
                        let read = jsast::index(bound.clone(), jsast::num(index));
                        let raw = match from_arr.elem_kind {
                            ScalarElemKind::ThinPtr { pointee, is_ref } => {
                                self.thin_ptr_lane_addr(pointee, is_ref, read)
                            }
                            ScalarElemKind::Int | ScalarElemKind::Bool => read,
                        };
                        match to_arr.elem_kind {
                            ScalarElemKind::ThinPtr { pointee, is_ref } => {
                                let u = if from_arr.elem_signed {
                                    jsast::u32_wrap(raw)
                                } else {
                                    raw
                                };
                                match pointee {
                                    None => {
                                        call_rt(ShimHelper::ResolveAddr, vec![u, jsast::num(1.0)])
                                    }
                                    Some(pt) if is_ref => self.resolve_int_to_thin_ref(pt, u),
                                    Some(pt) => {
                                        let size =
                                            value::size_of(table, table.peeled(pt)).unwrap_or(0);
                                        if size > 0 {
                                            call_rt(
                                                ShimHelper::ResolveAddr,
                                                vec![u, jsast::num(size as f64)],
                                            )
                                        } else {
                                            call_rt(ShimHelper::ResolveAddr, vec![u])
                                        }
                                    }
                                }
                            }
                            ScalarElemKind::Int => {
                                value::mask(IntRepr::Number, to_arr.elem_signed, 32, raw)
                            }
                            ScalarElemKind::Bool => {
                                jsast::binary(BinOp::StrictNe, raw, jsast::num(0))
                            }
                        }
                    })
                    .collect();
                return Some(jsast::call(
                    jsast::arrow(vec![BYTES_PARAM.to_owned()], jsast::array(elems)),
                    vec![value.clone()],
                ));
            }
        }
        let u128_repr = Repr {
            repr: IntRepr::BigInt,
            signed: false,
            bits: 128,
        };
        if let (Some(from_arr), Some((s0, s1))) =
            (self.scalar_array_info(from), int64_pair_tuple(table, to))
        {
            if from_arr.count.checked_mul(from_arr.elem_bits) == Some(128) {
                let wide = self.array_to_int(from_arr, u128_repr, value.clone());
                let bound = jsast::id(BYTES_PARAM);
                let lo = value::mask(IntRepr::BigInt, s0, 64, bound.clone());
                let hi = value::mask(
                    IntRepr::BigInt,
                    s1,
                    64,
                    jsast::binary(BinOp::Shr, bound, jsast::bigint(64)),
                );
                return Some(jsast::call(
                    jsast::arrow(vec![BYTES_PARAM.to_owned()], jsast::array(vec![lo, hi])),
                    vec![wide],
                ));
            }
        }
        if let (Some(_), Some(to_arr)) = (int64_pair_tuple(table, from), self.scalar_array_info(to))
        {
            if to_arr.count.checked_mul(to_arr.elem_bits) == Some(128) {
                let bound = jsast::id(BYTES_PARAM);
                let lo = jsast::call(
                    jsast::member(jsast::id("BigInt"), "asUintN"),
                    vec![jsast::num(64), jsast::index(bound.clone(), jsast::num(0))],
                );
                let hi = jsast::call(
                    jsast::member(jsast::id("BigInt"), "asUintN"),
                    vec![jsast::num(64), jsast::index(bound, jsast::num(1))],
                );
                let combined = jsast::binary(
                    BinOp::BitOr,
                    lo,
                    jsast::binary(BinOp::Shl, hi, jsast::bigint(64)),
                );
                let wide = jsast::call(
                    jsast::arrow(vec![BYTES_PARAM.to_owned()], combined),
                    vec![value.clone()],
                );
                return Some(int_to_array(u128_repr, to_arr, wide));
            }
        }
        None
    }
}

/// The other direction: an integer unpacked into `[E; N]`, least significant first.
fn int_to_array(int: Repr, arr: ScalarArrayInfo, value: Expr) -> Expr {
    let bound = jsast::id(BYTES_PARAM);
    let big = int.repr == IntRepr::BigInt;
    let elems = (0..arr.count)
        .map(|index| {
            let shifted = if index == 0 {
                bound.clone()
            } else if big {
                jsast::binary(
                    BinOp::Shr,
                    bound.clone(),
                    jsast::bigint(index * arr.elem_bits),
                )
            } else {
                jsast::binary(
                    BinOp::UShr,
                    bound.clone(),
                    jsast::num(index * arr.elem_bits),
                )
            };
            if arr.elem_bits == 64 {
                return value::mask(IntRepr::BigInt, arr.elem_signed, 64, shifted);
            }
            let raw = if big {
                let masked = jsast::call(
                    jsast::member(jsast::id("BigInt"), "asUintN"),
                    vec![jsast::num(arr.elem_bits), shifted],
                );
                jsast::call(jsast::id("Number"), vec![masked])
            } else if arr.elem_bits < 32 {
                let bit_mask = (1u32 << arr.elem_bits) - 1;
                jsast::binary(BinOp::BitAnd, shifted, jsast::num(bit_mask))
            } else {
                shifted
            };
            if matches!(arr.elem_kind, ScalarElemKind::Bool) {
                jsast::binary(BinOp::StrictNe, raw, jsast::num(0))
            } else if big && !arr.elem_signed {
                raw
            } else {
                value::mask(IntRepr::Number, arr.elem_signed, arr.elem_bits, raw)
            }
        })
        .collect();
    let arr_expr = match arr.ta_ctor {
        Some(ctor) => jsast::new(jsast::id(ctor), vec![jsast::array(elems)]),
        None => jsast::array(elems),
    };
    jsast::call(
        jsast::arrow(vec![BYTES_PARAM.to_owned()], arr_expr),
        vec![value],
    )
}

/// An integer type, reduced to what a transmute needs to know about it.
#[derive(Clone, Copy)]
struct Repr {
    repr: IntRepr,
    signed: bool,
    bits: u32,
}

/// Whether a pointer carries metadata (wide/fat) or is a single word (thin).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PtrWidth {
    Thin,
    Wide,
}

/// How a value is represented, at the granularity a transmute cares about.
#[derive(Clone, Copy)]
enum ReprClass {
    Int(Repr),
    Float(u32),
    Bool,
    Char,
    Pointer(PtrWidth),
    Other,
}

impl ReprClass {
    fn of(table: &mires_object::jir::types::TypeTable, ty: TypeId) -> ReprClass {
        let peeled = table.peeled(ty);
        if let Some((signed, bits)) = table.int_info(peeled) {
            return ReprClass::Int(Repr {
                repr: table.int_repr(peeled),
                signed,
                bits,
            });
        }
        match value::kind(table, peeled) {
            Some(TypeKind::Bool) => ReprClass::Bool,
            Some(TypeKind::Char) => ReprClass::Char,
            Some(TypeKind::Float(width)) => ReprClass::Float(width.bits()),
            Some(TypeKind::FnPtr { .. }) => ReprClass::Pointer(PtrWidth::Thin),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                let peeled_pointee = table.peeled(*pointee);
                let width = if table
                    .get(peeled_pointee)
                    .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
                {
                    PtrWidth::Thin
                } else {
                    PtrWidth::Wide
                };
                ReprClass::Pointer(width)
            }
            _ => ReprClass::Other,
        }
    }
}

#[cfg(test)]
mod type_id_tests {
    use mires_jir_ssa::repr::{Func, FuncBuilder, OpKind, RBlockId, RTerm, ValueId};
    use mires_jsast::jsast::{self, Style};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
        GlobalReference, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        TypeId, TypeKind, VariantDescriptor,
    };
    use mires_object::opts::{EcmaTarget, Opts};
    use structurizer::Region;

    use crate::lower::js::{function, host};
    use crate::lower::plan::{BlockPayload, Plan, NO_ORIGIN};
    use crate::lower::LowerInput;

    const UNIT: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const I32: TypeId = TypeId(3);
    const U64: TypeId = TypeId(4);
    const U128: TypeId = TypeId(5);
    const RAW_UNIT: TypeId = TypeId(6);
    const PTR_ARRAY: TypeId = TypeId(7);
    const TYPE_ID: TypeId = TypeId(8);
    const U32_ARRAY: TypeId = TypeId(9);
    const U64_PAIR: TypeId = TypeId(10);
    const RAW_PTR_UNIT: TypeId = TypeId(11);
    const SLICE_PTR_UNIT: TypeId = TypeId(12);
    const RAW_SLICE_PTR_UNIT: TypeId = TypeId(13);
    const RAW_U64: TypeId = TypeId(14);
    const U8: TypeId = TypeId(15);
    const U8_ARRAY_4: TypeId = TypeId(16);
    const DYN_ERR: TypeId = TypeId(17);
    const DYN_ERR_SEND_SYNC: TypeId = TypeId(18);
    const RAW_DYN_ERR: TypeId = TypeId(19);
    const RAW_DYN_ERR_SEND_SYNC: TypeId = TypeId(20);

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts {
                is_indirect: size == 0,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
        let mut d = base_desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
        d
    }

    fn raw_ptr_desc(id: TypeId, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
        let mut d = base_desc(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            if form == PointerForm::Thin { 4 } else { 8 },
        );
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    }

    fn type_id_world() -> Interns {
        let mut interns = Interns::new();
        let data_key = interns.intern_str("data");
        let type_id_name = interns.intern_str("TypeId");

        interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(int_desc(U32, false, 32));
        interns.intern_type(int_desc(I32, true, 32));
        interns.intern_type(int_desc(U64, false, 64));
        interns.intern_type(int_desc(U128, false, 128));
        interns.intern_type(raw_ptr_desc(RAW_UNIT, UNIT, PointerForm::Thin));

        let mut ptr_arr = base_desc(
            PTR_ARRAY,
            TypeKind::Array {
                element: RAW_UNIT,
                length: 4,
            },
            16,
        );
        ptr_arr.js.is_indirect = true;
        ptr_arr.js.needs_clone = true;
        ptr_arr.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: RAW_UNIT,
                offset: 0,
            }]),
        );
        interns.intern_type(ptr_arr);

        let mut tid = base_desc(
            TYPE_ID,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: type_id_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(data_key),
                        ty: PTR_ARRAY,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        tid.js.is_indirect = true;
        tid.js.needs_clone = true;
        interns.intern_type(tid);

        let mut u32_arr = base_desc(
            U32_ARRAY,
            TypeKind::Array {
                element: U32,
                length: 4,
            },
            16,
        );
        u32_arr.js.is_indirect = true;
        u32_arr.js.needs_clone = true;
        interns.intern_type(u32_arr);

        let mut u64_pair = base_desc(U64_PAIR, TypeKind::Tuple(vec![U64, U64]), 16);
        u64_pair.js.is_indirect = true;
        u64_pair.js.needs_clone = true;
        interns.intern_type(u64_pair);

        interns.intern_type(raw_ptr_desc(RAW_PTR_UNIT, RAW_UNIT, PointerForm::Thin));
        let mut slice_ptr = base_desc(SLICE_PTR_UNIT, TypeKind::Slice(RAW_UNIT), 0);
        slice_ptr.layout = LayoutFacts::unknown(false);
        slice_ptr.js.is_indirect = true;
        interns.intern_type(slice_ptr);
        interns.intern_type(raw_ptr_desc(
            RAW_SLICE_PTR_UNIT,
            SLICE_PTR_UNIT,
            PointerForm::FatSlice,
        ));
        interns.intern_type(raw_ptr_desc(RAW_U64, U64, PointerForm::Thin));
        let mut u8_desc = int_desc(U8, false, 8);
        u8_desc.js.byte_element = true;
        interns.intern_type(u8_desc);
        let mut u8_arr = base_desc(
            U8_ARRAY_4,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        );
        u8_arr.js.is_indirect = true;
        u8_arr.js.needs_clone = true;
        interns.intern_type(u8_arr);

        let err_principal = DefinitionId {
            crate_id: 1,
            local_hash: 99,
        };
        let send_auto = DefinitionId {
            crate_id: 1,
            local_hash: 100,
        };
        let sync_auto = DefinitionId {
            crate_id: 1,
            local_hash: 101,
        };
        let mut dyn_err = base_desc(
            DYN_ERR,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    err_principal,
                )),
                auto: Vec::new(),
            },
            0,
        );
        dyn_err.layout = LayoutFacts::unknown(false);
        dyn_err.js.is_indirect = true;
        interns.intern_type(dyn_err);

        let mut dyn_err_ss = base_desc(
            DYN_ERR_SEND_SYNC,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    err_principal,
                )),
                auto: vec![send_auto, sync_auto],
            },
            0,
        );
        dyn_err_ss.layout = LayoutFacts::unknown(false);
        dyn_err_ss.js.is_indirect = true;
        interns.intern_type(dyn_err_ss);

        interns.intern_type(raw_ptr_desc(RAW_DYN_ERR, DYN_ERR, PointerForm::FatDyn));
        interns.intern_type(raw_ptr_desc(
            RAW_DYN_ERR_SEND_SYNC,
            DYN_ERR_SEND_SYNC,
            PointerForm::FatDyn,
        ));

        interns
    }

    fn lower_fn(
        interns: &Interns,
        name: &str,
        func: &Func,
        param_names: &[(u32, &str)],
        target: EcmaTarget,
    ) -> String {
        let mut plan = Plan::default();
        for &(id, pname) in param_names {
            plan.names.insert(ValueId(id), pname.to_owned());
        }
        for index in 0..func.values.len() {
            let v = ValueId(index as u32);
            if let std::collections::btree_map::Entry::Vacant(entry) = plan.names.entry(v) {
                entry.insert(format!("_{index}"));
                plan.inline.insert(v);
            }
        }
        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item));
        let opts = Opts::default();
        let js_name = JsName::new(name.to_owned());
        let region = Region::Seq(vec![
            Region::Block(BlockPayload::Block {
                id: RBlockId(0),
                op_count: func.blocks[RBlockId(0)].op_count() as u32,
                trailing_edge: None,
            }),
            Region::Return,
        ]);
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &super::EMPTY_VTABLES,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let lowered = function::lower_raw(
            &input,
            func,
            &plan,
            region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("lowering failed");
        assert!(
            lowered.zombies.is_empty(),
            "unexpected zombies: {:?}",
            lowered.zombies
        );
        jsast::stmt_to_string_styled_for_target(&lowered.decl, Style::Readable, target)
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: mires_object::jir::semantic::InlineHint::None,
            },
            arguments,
            result,
        }
    }

    #[test]
    fn type_id_const_lowers_global_type_chunks_to_exact_u32_offsets() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let mut b = FuncBuilder::new(item, sig(vec![], TYPE_ID));
        let tid_const = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(U32),
                offset: 0x144b_08f1,
            },
            ConstTree::Global {
                target: GlobalReference::Type(U32),
                offset: 0x85a8_9e43,
            },
            ConstTree::Global {
                target: GlobalReference::Type(U32),
                offset: 0xb401_5888,
            },
            ConstTree::Global {
                target: GlobalReference::Type(U32),
                offset: 0x79f1_9461,
            },
        ])]);
        let v = b.op(e, OpKind::Const(tid_const), TYPE_ID, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(v)));
        let func = b.finish();
        let js = lower_fn(&interns, "tid_u32", &func, &[], EcmaTarget::Es2018);
        assert_eq!(
            js,
            "function tid_u32() {\n  return { data: [340461809, 2242420291, 3019987080, 2045875297] };\n}\n"
        );
    }

    #[test]
    fn transmute_type_id_to_u128_is_es2018_safe_and_roundtrips() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 2,
        };
        let mut b = FuncBuilder::new(item, sig(vec![TYPE_ID], U128));
        let p = b.param(TYPE_ID, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: TYPE_ID,
                to: U128,
            },
            U128,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();
        let js_es2018 = lower_fn(
            &interns,
            "tid_to_u128",
            &func,
            &[(0, "a")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_es2018.contains("BigInt(\"32\")")
                && js_es2018.contains("BigInt(\"64\")")
                && js_es2018.contains("BigInt(\"96\")"),
            "expected ES2018 BigInt shifts, got:\n{js_es2018}"
        );
        assert!(
            !js_es2018.contains("32n") && !js_es2018.contains("64n") && !js_es2018.contains("96n"),
            "bare BigInt literal leaked into ES2018 output:\n{js_es2018}"
        );

        let mut b2 = FuncBuilder::new(item, sig(vec![U128], TYPE_ID));
        let p2 = b2.param(U128, NO_ORIGIN);
        let out2 = b2.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p2,
                from: U128,
                to: TYPE_ID,
            },
            TYPE_ID,
            NO_ORIGIN,
        );
        b2.terminate(e, RTerm::Return(Some(out2)));
        let func2 = b2.finish();
        let js2 = lower_fn(
            &interns,
            "u128_to_tid",
            &func2,
            &[(0, "bits")],
            EcmaTarget::Es2018,
        );
        assert!(
            js2.contains("data:") && js2.contains("BigInt.asUintN(32,"),
            "expected rebuilt TypeId struct from u128, got:\n{js2}"
        );
    }

    #[test]
    fn transmute_type_id_to_u32_array_and_u64_pair() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            instantiation: 3,
        };
        let mut b = FuncBuilder::new(item, sig(vec![TYPE_ID], U32_ARRAY));
        let p = b.param(TYPE_ID, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: TYPE_ID,
                to: U32_ARRAY,
            },
            U32_ARRAY,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();
        let js_arr = lower_fn(&interns, "tid_u32s", &func, &[(0, "t")], EcmaTarget::Es2018);
        assert!(
            js_arr.contains("__rt.addr($b[0], 1)") && js_arr.contains("__rt.addr($b[3], 1)"),
            "expected 4-element u32 array lowering, got:\n{js_arr}"
        );

        let mut b2 = FuncBuilder::new(item, sig(vec![TYPE_ID], U64_PAIR));
        let p2 = b2.param(TYPE_ID, NO_ORIGIN);
        let out2 = b2.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p2,
                from: TYPE_ID,
                to: U64_PAIR,
            },
            U64_PAIR,
            NO_ORIGIN,
        );
        b2.terminate(e, RTerm::Return(Some(out2)));
        let func2 = b2.finish();
        let js_pair = lower_fn(
            &interns,
            "tid_pair",
            &func2,
            &[(0, "t")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_pair.contains("BigInt.asUintN(64,") && js_pair.contains("BigInt(\"64\")"),
            "expected (u64, u64) tuple lowering, got:\n{js_pair}"
        );
    }

    #[test]
    fn ptr_to_ptr_casts_thin_ptr_elem_and_slice_to_u64_via_scalar_views() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 4,
            },
            instantiation: 4,
        };
        for (name, from_ty) in [
            ("thin_to_u64", RAW_PTR_UNIT),
            ("slice_to_u64", RAW_SLICE_PTR_UNIT),
        ] {
            let mut b = FuncBuilder::new(item, sig(vec![from_ty], RAW_U64));
            let p = b.param(from_ty, NO_ORIGIN);
            let out = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p,
                    from: from_ty,
                    to: RAW_U64,
                },
                RAW_U64,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            let func = b.finish();
            let js = lower_fn(&interns, name, &func, &[(0, "p")], EcmaTarget::Es2018);
            assert_eq!(
                js,
                format!(
                    "function {name}(p) {{\n  return __rt.unscale_scalar(__rt.scale_scalar(p, 4, \"u32\"), 8, () => BigInt(\"0\"), \"u64\");\n}}\n"
                )
            );
        }
    }

    #[test]
    fn transmute_thin_ptr_and_four_byte_array_roundtrips() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            instantiation: 5,
        };
        let mut b1 = FuncBuilder::new(item, sig(vec![RAW_UNIT], U8_ARRAY_4));
        let p = b1.param(RAW_UNIT, NO_ORIGIN);
        let out = b1.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: RAW_UNIT,
                to: U8_ARRAY_4,
            },
            U8_ARRAY_4,
            NO_ORIGIN,
        );
        b1.terminate(e, RTerm::Return(Some(out)));
        let f1 = b1.finish();
        let js1 = lower_fn(
            &interns,
            "ptr_to_bytes",
            &f1,
            &[(0, "p")],
            EcmaTarget::Es2018,
        );
        assert!(
            js1.contains("__rt.addr(p, 1, 0) >>> 0") && js1.contains("$b >>> 24 & 255"),
            "expected thin ptr -> [u8; 4] lowering, got:\n{js1}"
        );

        let mut b2 = FuncBuilder::new(item, sig(vec![U8_ARRAY_4], RAW_UNIT));
        let bs = b2.param(U8_ARRAY_4, NO_ORIGIN);
        let out2 = b2.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: bs,
                from: U8_ARRAY_4,
                to: RAW_UNIT,
            },
            RAW_UNIT,
            NO_ORIGIN,
        );
        b2.terminate(e, RTerm::Return(Some(out2)));
        let f2 = b2.finish();
        let js2 = lower_fn(
            &interns,
            "bytes_to_ptr",
            &f2,
            &[(0, "b")],
            EcmaTarget::Es2018,
        );
        assert!(
            js2.contains("$b[0]") && js2.contains("$b[3] << 24"),
            "expected [u8; 4] -> thin ptr lowering, got:\n{js2}"
        );
    }

    #[test]
    fn transmute_dyn_auto_traits_preserves_fat_pointer_identity() {
        let interns = type_id_world();
        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 6,
            },
            instantiation: 6,
        };
        let mut b = FuncBuilder::new(item, sig(vec![RAW_DYN_ERR], RAW_DYN_ERR_SEND_SYNC));
        let p = b.param(RAW_DYN_ERR, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: RAW_DYN_ERR,
                to: RAW_DYN_ERR_SEND_SYNC,
            },
            RAW_DYN_ERR_SEND_SYNC,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();
        let js = lower_fn(
            &interns,
            "reapply_send_sync",
            &func,
            &[(0, "s")],
            EcmaTarget::Es2018,
        );
        assert_eq!(js, "function reapply_send_sync(s) {\n  return s;\n}\n");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises 7 POD/niche/structural/raw_eq/cast lowering cases against one shared TypeTable"
    )]
    fn pod_transmute_niche_char_structural_box_raw_eq_and_casts_lower_cleanly() {
        let mut interns = type_id_world();
        let u16_ty = TypeId(30);
        let u8_16 = TypeId(31);
        let u16_8 = TypeId(32);
        let char_ty = TypeId(33);
        let opt_nz_char = TypeId(34);
        let node_ty = TypeId(35);
        let mu_node_ty = TypeId(36);
        let ptr_node = TypeId(37);
        let ptr_mu_node = TypeId(38);
        let ref_alloc = TypeId(39);
        let box_mu = TypeId(40);
        let box_init = TypeId(41);
        let u32_2 = TypeId(42);
        let nested_u32 = TypeId(43);
        let ref_nested_u32 = TypeId(44);
        let bool_ty = TypeId(45);
        let usize_32 = TypeId(46);
        let u8_0 = TypeId(47);
        let rot_buf = TypeId(48);
        let ptr_rot_buf = TypeId(49);
        let ptr_u8 = TypeId(50);
        let ident_ty = TypeId(51);
        let ptr_ident = TypeId(52);
        let inner_ty = TypeId(53);
        let outer_ty = TypeId(54);
        let ptr_outer = TypeId(55);
        let ptr_u32 = TypeId(56);

        interns.intern_type(int_desc(u16_ty, false, 16));
        let mut d_u8_16 = base_desc(
            u8_16,
            TypeKind::Array {
                element: U8,
                length: 16,
            },
            16,
        );
        d_u8_16.js.is_indirect = true;
        interns.intern_type(d_u8_16);
        let mut d_u16_8 = base_desc(
            u16_8,
            TypeKind::Array {
                element: u16_ty,
                length: 8,
            },
            16,
        );
        d_u16_8.js.is_indirect = true;
        interns.intern_type(d_u16_8);

        interns.intern_type(base_desc(char_ty, TypeKind::Char, 4));
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let k_0 = interns.intern_str("_0");
        let k_1 = interns.intern_str("_1");
        let mut d_opt = base_desc(
            opt_nz_char,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![char_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(k_0),
                                    ty: char_ty,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Niche(
                        mires_object::jir::types::Niche {
                            untagged_variant: mires_object::jir::types::VariantIdx(1),
                            niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                            niche_start: 0,
                            valid_range: (1, 0x10_ffff),
                        },
                    ),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            4,
        );
        d_opt.js.shape =
            mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
                fieldless: false,
            });
        let opt_id = d_opt.id;
        interns.intern_type(d_opt);
        interns.types.set_specialized_enum_repr(
            opt_id,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );

        // Box<MaybeUninit<Node>, &Global> -> Box<Node, &Global>
        interns.intern_type(int_desc(node_ty, false, 32));
        let mut d_mu = base_desc(
            mu_node_ty,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        );
        d_mu.js.peeled = node_ty;
        d_mu.js.crosses_transparent_union = true;
        interns.intern_type(d_mu);
        let mut d_pn = base_desc(
            ptr_node,
            TypeKind::RawPointer {
                pointee: node_ty,
                mutable: true,
            },
            4,
        );
        d_pn.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pn);
        let mut d_pmn = base_desc(
            ptr_mu_node,
            TypeKind::RawPointer {
                pointee: mu_node_ty,
                mutable: true,
            },
            4,
        );
        d_pmn.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pmn);
        let mut d_ra = base_desc(
            ref_alloc,
            TypeKind::Reference {
                pointee: UNIT,
                mutable: false,
            },
            4,
        );
        d_ra.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_ra);
        let s_box = interns.intern_str("Box");
        for (tid, ptr_field) in [(box_mu, ptr_mu_node), (box_init, ptr_node)] {
            let fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(k_0),
                    ty: ptr_field,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(k_1),
                    ty: ref_alloc,
                    offset: 4,
                },
            ];
            let mut db = base_desc(
                tid,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    args: vec![],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_box,
                        fields: mires_object::index_vec::IndexVec::from(fields),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                8,
            );
            db.js.is_indirect = true;
            interns.intern_type(db);
        }

        // Nested array [[u32; 2]; 3] for raw_eq
        let mut d_u32_2 = base_desc(
            u32_2,
            TypeKind::Array {
                element: U32,
                length: 2,
            },
            8,
        );
        d_u32_2.js.is_indirect = true;
        interns.intern_type(d_u32_2);
        let mut d_nested = base_desc(
            nested_u32,
            TypeKind::Array {
                element: u32_2,
                length: 3,
            },
            24,
        );
        d_nested.js.is_indirect = true;
        interns.intern_type(d_nested);
        let mut d_ref_nested = base_desc(
            ref_nested_u32,
            TypeKind::Reference {
                pointee: nested_u32,
                mutable: false,
            },
            4,
        );
        d_ref_nested.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_nested);
        interns.intern_type(base_desc(bool_ty, TypeKind::Bool, 1));

        // ([usize; 32], [u8; 0]) -> *mut u8 (`uninit_cast`)
        let mut d_us32 = base_desc(
            usize_32,
            TypeKind::Array {
                element: U32,
                length: 32,
            },
            128,
        );
        d_us32.js.is_indirect = true;
        interns.intern_type(d_us32);
        interns.intern_type(base_desc(
            u8_0,
            TypeKind::Array {
                element: U8,
                length: 0,
            },
            0,
        ));
        let mut d_rot = base_desc(rot_buf, TypeKind::Tuple(vec![usize_32, u8_0]), 128);
        d_rot.js.is_indirect = true;
        d_rot.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: usize_32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: u8_0,
                    offset: 128,
                },
            ]),
        );
        interns.intern_type(d_rot);
        let mut d_prot = base_desc(
            ptr_rot_buf,
            TypeKind::RawPointer {
                pointee: rot_buf,
                mutable: true,
            },
            4,
        );
        d_prot.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_prot);
        let mut d_pu8 = base_desc(
            ptr_u8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            4,
        );
        d_pu8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pu8);

        // SemverIdent { head: *const u8, tail: [u8; 4] } -> *const u64 (`pod_view`)
        let k_head = interns.intern_str("head");
        let k_tail = interns.intern_str("tail");
        let s_ident = interns.intern_str("SemverIdent");
        let ident_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(k_head),
                ty: ptr_u8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(k_tail),
                ty: U8_ARRAY_4,
                offset: 4,
            },
        ];
        let mut d_ident = base_desc(
            ident_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_ident,
                    fields: mires_object::index_vec::IndexVec::from(ident_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_ident.js.is_indirect = true;
        interns.intern_type(d_ident);
        let mut d_pident = base_desc(
            ptr_ident,
            TypeKind::RawPointer {
                pointee: ident_ty,
                mutable: false,
            },
            4,
        );
        d_pident.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pident);

        // Outer { inner: Inner { val: u32, extra: u32 }, tag: u32 } -> *const u32 (nested prefix)
        let k_val = interns.intern_str("val");
        let k_extra = interns.intern_str("extra");
        let k_inner = interns.intern_str("inner");
        let k_tag = interns.intern_str("tag");
        let s_inner = interns.intern_str("Inner");
        let s_outer = interns.intern_str("Outer");
        let inner_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(k_val),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(k_extra),
                ty: U32,
                offset: 4,
            },
        ];
        let mut d_inner = base_desc(
            inner_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_inner,
                    fields: mires_object::index_vec::IndexVec::from(inner_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_inner.js.is_indirect = true;
        interns.intern_type(d_inner);
        let outer_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(k_inner),
                ty: inner_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(k_tag),
                ty: U32,
                offset: 8,
            },
        ];
        let mut d_outer = base_desc(
            outer_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_outer,
                    fields: mires_object::index_vec::IndexVec::from(outer_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
        );
        d_outer.js.is_indirect = true;
        interns.intern_type(d_outer);
        let mut d_pouter = base_desc(
            ptr_outer,
            TypeKind::RawPointer {
                pointee: outer_ty,
                mutable: false,
            },
            4,
        );
        d_pouter.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pouter);
        let mut d_pu32 = base_desc(
            ptr_u32,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            4,
        );
        d_pu32.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_pu32);

        let e = FuncBuilder::ENTRY;
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 1,
        };

        // 1. [u8; 16] -> [u16; 8] (`Ipv6Addr::segments`)
        let mut b = FuncBuilder::new(item, sig(vec![u8_16], u16_8));
        let p = b.param(u8_16, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: u8_16,
                to: u16_8,
            },
            u16_8,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_ipv6 = lower_fn(
            &interns,
            "ipv6_segs",
            &b.finish(),
            &[(0, "b")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_ipv6.contains("new DataView(new ArrayBuffer(16))")
                && js_ipv6.contains("setUint8")
                && js_ipv6.contains("getUint16"),
            "expected DataView pack/unpack for [u8; 16] -> [u16; 8], got:\n{js_ipv6}"
        );

        // 2. char -> Option<NonZero<char>>
        let mut b = FuncBuilder::new(item, sig(vec![char_ty], opt_nz_char));
        let p = b.param(char_ty, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: char_ty,
                to: opt_nz_char,
            },
            opt_nz_char,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_nz = lower_fn(
            &interns,
            "nz_char",
            &b.finish(),
            &[(0, "c")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_nz.contains("$n === 0 ? null : $n"),
            "expected NonZero<char> niche decode, got:\n{js_nz}"
        );

        // 3. Box<MaybeUninit<Node>, &Global> -> Box<Node, &Global> folds to identity
        let mut b = FuncBuilder::new(item, sig(vec![box_mu], box_init));
        let p = b.param(box_mu, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: box_mu,
                to: box_init,
            },
            box_init,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_box = lower_fn(
            &interns,
            "box_assume",
            &b.finish(),
            &[(0, "bx")],
            EcmaTarget::Es2018,
        );
        assert_eq!(js_box, "function box_assume(bx) {\n  return bx;\n}\n");

        // 4. raw_eq(&[[u32; 2]; 3], &[[u32; 2]; 3])
        let raw_eq_name = interns.intern_str("raw_eq");
        let mut b = FuncBuilder::new(item, sig(vec![ref_nested_u32, ref_nested_u32], bool_ty));
        let a = b.param(ref_nested_u32, NO_ORIGIN);
        let c = b.param(ref_nested_u32, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Intrinsic {
                name: raw_eq_name,
                args: vec![a, c],
                types: vec![nested_u32],
                fallback: None,
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            bool_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_eq = lower_fn(
            &interns,
            "nested_raw_eq",
            &b.finish(),
            &[(0, "a"), (1, "b")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_eq.contains(".every(") && js_eq.contains("$e1 === $t1[$i][$i1]"),
            "expected nested every raw_eq lowering, got:\n{js_eq}"
        );

        // 5. *mut ([usize; 32], [u8; 0]) -> *mut u8 (`uninit_cast`)
        let mut b = FuncBuilder::new(item, sig(vec![ptr_rot_buf], ptr_u8));
        let p = b.param(ptr_rot_buf, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: ptr_rot_buf,
                to: ptr_u8,
            },
            ptr_u8,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_rot = lower_fn(
            &interns,
            "rot_cast",
            &b.finish(),
            &[(0, "p")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_rot.contains("__rt.uninit_cast(p, 128, 1,"),
            "expected uninit_cast lowering, got:\n{js_rot}"
        );

        // 6. *const SemverIdent -> *const u64 (`pod_view`)
        let mut b = FuncBuilder::new(item, sig(vec![ptr_ident], RAW_U64));
        let p = b.param(ptr_ident, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: ptr_ident,
                to: RAW_U64,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_ident = lower_fn(
            &interns,
            "ident_cast",
            &b.finish(),
            &[(0, "p")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_ident.contains("__rt.pod_view(p,"),
            "expected pod_view lowering for *const SemverIdent -> *const u64, got:\n{js_ident}"
        );

        // 7. *const Outer -> *const u32 (multi-level offset-0 prefix)
        let mut b = FuncBuilder::new(item, sig(vec![ptr_outer], ptr_u32));
        let p = b.param(ptr_outer, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: ptr_outer,
                to: ptr_u32,
            },
            ptr_u32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_outer = lower_fn(
            &interns,
            "outer_cast",
            &b.finish(),
            &[(0, "p")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_outer.contains("__rt.prefix(__rt.prefix(p, \"inner\", 12), \"val\", 8)"),
            "expected nested offset-0 prefix cast, got:\n{js_outer}"
        );
    }

    #[test]
    fn transmutes_fat_ptr_and_pair_word_struct() {
        let mut interns = type_id_world();
        let unit_ty = TypeId(700);
        let ptr_unit = TypeId(701);
        let dyn_ty = TypeId(702);
        let ptr_dyn = TypeId(703);
        let dyn_repr = TypeId(704);

        let d_unit = base_desc(unit_ty, TypeKind::Tuple(vec![]), 0);
        interns.intern_type(d_unit);

        let mut d_punit = base_desc(
            ptr_unit,
            TypeKind::RawPointer {
                pointee: unit_ty,
                mutable: true,
            },
            4,
        );
        d_punit.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_punit);

        let mut d_dyn = base_desc(
            dyn_ty,
            TypeKind::Dynamic {
                principal: None,
                auto: vec![],
            },
            0,
        );
        d_dyn.layout = LayoutFacts::unknown(false);
        interns.intern_type(d_dyn);

        let mut d_pdyn = base_desc(
            ptr_dyn,
            TypeKind::RawPointer {
                pointee: dyn_ty,
                mutable: true,
            },
            8,
        );
        d_pdyn.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
        interns.intern_type(d_pdyn);

        let k_data = interns.intern_str("data");
        let k_vtable = interns.intern_str("vtable");
        let s_repr = interns.intern_str("DynRepr");
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(k_data),
                ty: ptr_unit,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(k_vtable),
                ty: ptr_unit,
                offset: 4,
            },
        ];
        let mut d_repr = base_desc(
            dyn_repr,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 704,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_repr,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_repr.js.is_indirect = true;
        interns.intern_type(d_repr);

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 705,
            },
            instantiation: 1,
        };
        let e = FuncBuilder::ENTRY;

        // *mut dyn Trait -> DynRepr
        let mut b = FuncBuilder::new(item, sig(vec![ptr_dyn], dyn_repr));
        let p = b.param(ptr_dyn, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: ptr_dyn,
                to: dyn_repr,
            },
            dyn_repr,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_to = lower_fn(
            &interns,
            "fat_to_repr",
            &b.finish(),
            &[(0, "p")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_to.contains("data: $fp0.$p") && js_to.contains("vtable: $fp0.$m"),
            "expected fat_ptr -> DynRepr transmute, got:\n{js_to}"
        );

        // DynRepr -> *mut dyn Trait
        let mut b = FuncBuilder::new(item, sig(vec![dyn_repr], ptr_dyn));
        let r = b.param(dyn_repr, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: r,
                from: dyn_repr,
                to: ptr_dyn,
            },
            ptr_dyn,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_from = lower_fn(
            &interns,
            "repr_to_fat",
            &b.finish(),
            &[(0, "r")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_from.contains("$p: $fa0.data") && js_from.contains("$m: $fa0.vtable"),
            "expected DynRepr -> fat_ptr transmute, got:\n{js_from}"
        );
    }

    #[test]
    fn transmutes_indirect_scalar_and_single_element_maybe_uninit_array() {
        let mut interns = type_id_world();
        let u32_ty = TypeId(710);
        let expr_ty = TypeId(711);
        let maybe_uninit_ty = TypeId(712);
        let arr_ty = TypeId(713);

        interns.intern_type(base_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));

        let k_val = interns.intern_str("val");
        let s_expr = interns.intern_str("Expr");
        let expr_fields = vec![FieldDescriptor {
            key: FieldKey::Name(k_val),
            ty: u32_ty,
            offset: 0,
        }];
        let mut d_expr = base_desc(
            expr_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 711,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_expr,
                    fields: mires_object::index_vec::IndexVec::from(expr_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        d_expr.js.is_indirect = true;
        interns.intern_type(d_expr);

        let s_mu = interns.intern_str("MaybeUninit");
        let k_mu = interns.intern_str("value");
        let mut d_mu = base_desc(
            maybe_uninit_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 712,
                },
                args: vec![expr_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: s_mu,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(k_mu),
                        ty: expr_ty,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            4,
        );
        d_mu.js.peeled = expr_ty;
        d_mu.js.is_indirect = true;
        interns.intern_type(d_mu);

        let mut d_arr = base_desc(
            arr_ty,
            TypeKind::Array {
                element: maybe_uninit_ty,
                length: 1,
            },
            4,
        );
        d_arr.js.is_indirect = true;
        interns.intern_type(d_arr);

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 714,
            },
            instantiation: 1,
        };
        let e = FuncBuilder::ENTRY;

        // Expr -> [MaybeUninit<Expr>; 1] wraps in a 1-element JS array.
        let mut b = FuncBuilder::new(item, sig(vec![expr_ty], arr_ty));
        let p = b.param(expr_ty, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: expr_ty,
                to: arr_ty,
            },
            arr_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_wrap = lower_fn(
            &interns,
            "wrap_one",
            &b.finish(),
            &[(0, "x")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_wrap.contains("[x]") && !js_wrap.contains("transmute"),
            "expected `[x]` wrap without zombie, got:\n{js_wrap}"
        );

        // [MaybeUninit<Expr>; 1] -> Expr unwraps slot 0.
        let mut b = FuncBuilder::new(item, sig(vec![arr_ty], expr_ty));
        let a = b.param(arr_ty, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: a,
                from: arr_ty,
                to: expr_ty,
            },
            expr_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_unwrap = lower_fn(
            &interns,
            "unwrap_one",
            &b.finish(),
            &[(0, "a")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_unwrap.contains("a[0]") && !js_unwrap.contains("transmute"),
            "expected `a[0]` unwrap without zombie, got:\n{js_unwrap}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single end-to-end test covering static, dynamic, and byte-layout union punning cases"
    )]
    fn union_field_pun_lowers_zerocopy_transmute_unchecked_static_and_dynamic() {
        // Mirrors `zerocopy::util::transmute_unchecked` (`MIRES-ECO-004`):
        //   union Transmute<Src, Dst> { src: ManuallyDrop<Src>, dst: ManuallyDrop<Dst> }
        //   ManuallyDrop::into_inner(Transmute { src: ManuallyDrop::new(x) }.dst)
        // Must lower `.dst` by transmuting from `.src` instead of reading `undefined`!
        let mut interns = Interns::new();
        let u8_ty = TypeId(720);
        let arr4_ty = TypeId(721);
        let unalign_arr4_ty = TypeId(722);
        let u32_ty = TypeId(723);
        let union_same_ty = TypeId(724);
        let union_pod_ty = TypeId(725);

        let mut d_u8 = int_desc(u8_ty, false, 8);
        d_u8.js.byte_element = true;
        interns.intern_type(d_u8);

        let mut d_arr4 = base_desc(
            arr4_ty,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        d_arr4.js.is_indirect = true;
        d_arr4.js.needs_clone = true;
        interns.intern_type(d_arr4);

        let s_unalign = interns.intern_str("Unalign");
        let k_zero = FieldKey::Index(0);
        let mut d_unalign = base_desc(
            unalign_arr4_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 722,
                },
                args: vec![arr4_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_unalign,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: k_zero,
                        ty: arr4_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        d_unalign.js.is_indirect = true;
        d_unalign.js.peeled = arr4_ty;
        d_unalign.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: arr4_ty,
        });
        interns.intern_type(d_unalign);

        interns.intern_type(int_desc(u32_ty, false, 32));

        let s_trans = interns.intern_str("Transmute");
        let k_src = FieldKey::Name(interns.intern_str("src"));
        let k_dst = FieldKey::Name(interns.intern_str("dst"));
        let mut d_union_same = base_desc(
            union_same_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 724,
                },
                args: vec![unalign_arr4_ty, arr4_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: s_trans,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_src,
                            ty: unalign_arr4_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_dst,
                            ty: arr4_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
        );
        d_union_same.js.is_indirect = false;
        d_union_same.js.crosses_transparent_union = true;
        d_union_same.js.needs_clone = true;
        interns.intern_type(d_union_same);

        let mut d_union_pod = base_desc(
            union_pod_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 725,
                },
                args: vec![arr4_ty, u32_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: s_trans,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_src,
                            ty: arr4_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_dst,
                            ty: u32_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
        );
        d_union_pod.js.is_indirect = false;
        d_union_pod.js.crosses_transparent_union = true;
        d_union_pod.js.needs_clone = true;
        interns.intern_type(d_union_pod);

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 726,
            },
            instantiation: 1,
        };
        let e = FuncBuilder::ENTRY;

        // 1. Static SSA `Transmute { src: x }.dst` for `Unalign<[u8; 4]> -> [u8; 4]`.
        let mut b = FuncBuilder::new(item, sig(vec![unalign_arr4_ty], arr4_ty));
        let p = b.param(unalign_arr4_ty, NO_ORIGIN);
        let u = b.op(
            e,
            OpKind::Aggregate {
                ty: union_same_ty,
                variant: 0,
                active_field: Some(0),
                fields: vec![p],
            },
            union_same_ty,
            NO_ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Field {
                base: u,
                variant: None,
                field: 1,
            },
            arr4_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_same = lower_fn(
            &interns,
            "unalign_into_inner",
            &b.finish(),
            &[(0, "x")],
            EcmaTarget::Es2018,
        );
        assert!(
            !js_same.contains(".dst"),
            "static union pun Unalign<[u8; 4]> -> [u8; 4] must not read undefined `.dst`:\n{js_same}"
        );

        // 2. Static SSA cross-type POD union pun `[u8; 4] -> u32`.
        let mut b = FuncBuilder::new(item, sig(vec![arr4_ty], u32_ty));
        let p = b.param(arr4_ty, NO_ORIGIN);
        let u = b.op(
            e,
            OpKind::Aggregate {
                ty: union_pod_ty,
                variant: 0,
                active_field: Some(0),
                fields: vec![p],
            },
            union_pod_ty,
            NO_ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Field {
                base: u,
                variant: None,
                field: 1,
            },
            u32_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_pod = lower_fn(
            &interns,
            "bytes_to_u32_union",
            &b.finish(),
            &[(0, "bytes")],
            EcmaTarget::Es2018,
        );
        assert!(
            !js_pod.contains(".dst") && js_pod.contains("<< 8") && js_pod.contains(">>> 0"),
            "static POD union pun [u8; 4] -> u32 must pack little-endian u32:\n{js_pod}"
        );

        // 3. Dynamic Tier-2 union param `u.dst` fallback checks `u.dst !== undefined` then `u.src`,
        //    while Tier-1 `ByteLayoutUnion` (`union_same_ty`) reads bytes directly with zero `.dst`.
        let ptr_u8_ty = TypeId(727);
        let mut d_ptr_u8 = base_desc(
            ptr_u8_ty,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        );
        d_ptr_u8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_ptr_u8);

        let union_tier2_ty = TypeId(728);
        let k_ptr = FieldKey::Name(interns.intern_str("ptr"));
        let mut d_union_tier2 = base_desc(
            union_tier2_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 728,
                },
                args: vec![unalign_arr4_ty, arr4_ty, ptr_u8_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: s_trans,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_src,
                            ty: unalign_arr4_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_dst,
                            ty: arr4_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_ptr,
                            ty: ptr_u8_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
        );
        d_union_tier2.js.is_indirect = false;
        d_union_tier2.js.crosses_transparent_union = true;
        d_union_tier2.js.needs_clone = true;
        interns.intern_type(d_union_tier2);

        let mut b = FuncBuilder::new(item, sig(vec![union_tier2_ty], arr4_ty));
        let u_param = b.param(union_tier2_ty, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Field {
                base: u_param,
                variant: None,
                field: 1,
            },
            arr4_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_dyn = lower_fn(
            &interns,
            "read_dynamic_union_dst",
            &b.finish(),
            &[(0, "u")],
            EcmaTarget::Es2018,
        );
        assert!(
            js_dyn.contains("u.dst !== undefined") && js_dyn.contains("u.src"),
            "dynamic Tier-2 union `.dst` read must fall back to `.src` when `.dst` is undefined:\n{js_dyn}"
        );

        let mut b = FuncBuilder::new(item, sig(vec![union_same_ty], arr4_ty));
        let u_param = b.param(union_same_ty, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Field {
                base: u_param,
                variant: None,
                field: 1,
            },
            arr4_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_tier1_dyn = lower_fn(
            &interns,
            "read_byte_layout_union_dst",
            &b.finish(),
            &[(0, "u")],
            EcmaTarget::Es2018,
        );
        assert!(
            !js_tier1_dyn.contains(".dst") && !js_tier1_dyn.contains(".src"),
            "Tier-1 ByteLayoutUnion `.dst` read must unpack bytes directly without object properties:\n{js_tier1_dyn}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SSA lowering and Node execution regression test covering local and struct union writes/puns"
    )]
    fn union_inplace_write_clears_siblings_and_invalidates_static_pun() {
        // Soundness regression:
        //   union U { pair: [u32; 2], wide: u64 }
        //   1. `let mut u = U { pair: [13, 14] }; u.wide = X; read u.wide;`
        //      Static pun must NOT assume `.pair` is still active; `SetField` must clear `.pair`.
        //   2. `let mut u = U { pair: [13, 14] }; u.wide = X; read u.pair;`
        //      Cleared `.pair` forces dynamic pun from `.wide` -> `[u32; 2]`.
        //   3. Struct-embedded `s.u.wide = X; read s.u.pair;` and `read s.u.pair[0]` via
        //      `BorrowView` + `StoreThrough`/`Deref` must clear siblings and dynamically pun.
        let mut interns = Interns::new();
        let u32_ty = TypeId(730);
        let u64_ty = TypeId(731);
        let pair_ty = TypeId(732);
        let union_ty = TypeId(733);
        let wrap_ty = TypeId(734);
        let mut_ref_u64_ty = TypeId(735);
        let ref_pair_ty = TypeId(736);
        let ref_u32_ty = TypeId(737);

        interns.intern_type(int_desc(u32_ty, false, 32));
        interns.intern_type(int_desc(u64_ty, false, 64));

        let mut d_pair = base_desc(
            pair_ty,
            TypeKind::Array {
                element: u32_ty,
                length: 2,
            },
            8,
        );
        d_pair.js.is_indirect = true;
        d_pair.js.needs_clone = true;
        interns.intern_type(d_pair);

        let s_u = interns.intern_str("CopyUnion");
        let k_pair = FieldKey::Name(interns.intern_str("pair"));
        let k_wide = FieldKey::Name(interns.intern_str("wide"));
        let k_raw = FieldKey::Name(interns.intern_str("raw"));
        let raw_ptr_ty = TypeId(738);
        let mut d_raw_ptr = base_desc(
            raw_ptr_ty,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
        );
        d_raw_ptr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_raw_ptr);

        // Including a raw pointer field keeps `CopyUnion` in Tier-2 (object-backed) so this test
        // exercises Tier-2 sibling clearing and dynamic punning end to end.
        let mut d_union = base_desc(
            union_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 733,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::C,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: s_u,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_pair,
                            ty: pair_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_wide,
                            ty: u64_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_raw,
                            ty: raw_ptr_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            8,
        );
        d_union.js.is_indirect = false;
        d_union.js.crosses_transparent_union = true;
        d_union.js.needs_clone = true;
        interns.intern_type(d_union);

        let s_wrap = interns.intern_str("Wrap");
        let k_u = FieldKey::Name(interns.intern_str("u"));
        let mut d_wrap = base_desc(
            wrap_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 734,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_wrap,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: k_u,
                        ty: union_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_wrap.js.is_indirect = true;
        interns.intern_type(d_wrap);

        let mut d_mut_u64 = base_desc(
            mut_ref_u64_ty,
            TypeKind::Reference {
                pointee: u64_ty,
                mutable: true,
            },
            8,
        );
        d_mut_u64.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_mut_u64);

        let mut d_ref_pair = base_desc(
            ref_pair_ty,
            TypeKind::Reference {
                pointee: pair_ty,
                mutable: false,
            },
            8,
        );
        d_ref_pair.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_pair);

        let mut d_ref_u32 = base_desc(
            ref_u32_ty,
            TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            8,
        );
        d_ref_u32.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d_ref_u32);

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 738,
            },
            instantiation: 1,
        };
        let e = FuncBuilder::ENTRY;

        let lower_planned = |name: &str, func: Func, param_names: &[(u32, &str)]| -> String {
            let opts = Opts::default();
            let verified = func
                .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
                .expect("verify pre-ABI");
            let mut plan =
                crate::lower::fuse::plan(&verified, None, &interns.types, &interns, &opts);
            for &(id, pname) in param_names {
                plan.names.insert(ValueId(id), pname.to_owned());
            }
            let body = Body::Function(FnBody {
                item: verified.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: verified.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(verified.item));
            let js_name = JsName::new(name.to_owned());
            let region = Region::Seq(vec![
                Region::Block(BlockPayload::Block {
                    id: RBlockId(0),
                    op_count: verified.blocks[RBlockId(0)].op_count() as u32,
                    trailing_edge: None,
                }),
                Region::Return,
            ]);
            let plans = crate::lower::WholeProgramPlans {
                items: host::EMPTY_ITEMS,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &super::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let lowered = function::lower_raw(
                &input,
                verified.as_func(),
                &plan,
                region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lowering failed");
            assert!(
                lowered.zombies.is_empty(),
                "unexpected zombies: {:?}",
                lowered.zombies
            );
            jsast::stmt_to_string_styled_for_target(
                &lowered.decl,
                Style::Readable,
                EcmaTarget::Es2018,
            )
        };

        // 1. Local `u = U { pair: p }; u.wide = w; return u.wide;`
        let mut b = FuncBuilder::new(item, sig(vec![pair_ty, u64_ty], u64_ty));
        let p = b.param(pair_ty, NO_ORIGIN);
        let w = b.param(u64_ty, NO_ORIGIN);
        let u = b.op(
            e,
            OpKind::Aggregate {
                ty: union_ty,
                variant: 0,
                active_field: Some(0),
                fields: vec![p],
            },
            union_ty,
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::SetField {
                base: u,
                variant: None,
                field: 1,
                v: w,
            },
            NO_ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Field {
                base: u,
                variant: None,
                field: 1,
            },
            u64_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_wide = lower_planned("write_wide_read_wide", b.finish(), &[(0, "p"), (1, "w")]);
        assert!(
            js_wide.contains(".pair = undefined") && js_wide.contains(".wide !== undefined"),
            "SetField on union must clear sibling `.pair` and read `.wide` dynamically:\n{js_wide}"
        );

        // 2. Local `u = U { pair: p }; u.wide = w; return u.pair;` (same field as initial active!)
        let mut b = FuncBuilder::new(item, sig(vec![pair_ty, u64_ty], pair_ty));
        let p = b.param(pair_ty, NO_ORIGIN);
        let w = b.param(u64_ty, NO_ORIGIN);
        let u = b.op(
            e,
            OpKind::Aggregate {
                ty: union_ty,
                variant: 0,
                active_field: Some(0),
                fields: vec![p],
            },
            union_ty,
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::SetField {
                base: u,
                variant: None,
                field: 1,
                v: w,
            },
            NO_ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Field {
                base: u,
                variant: None,
                field: 0,
            },
            pair_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let js_pair = lower_planned("write_wide_read_pair", b.finish(), &[(0, "p"), (1, "w")]);
        assert!(
            js_pair.contains(".pair = undefined")
                && js_pair.contains(".pair !== undefined")
                && js_pair.contains(".wide !== undefined"),
            "reading initial active field `.pair` after overwriting `.wide` must dynamically pun:\n{js_pair}"
        );

        // 3. Struct-embedded `s.u.wide = w; return s.u.pair[0];` via `BorrowView` + `StoreThrough`/`Deref`.
        let mut b = FuncBuilder::new(item, sig(vec![wrap_ty, u64_ty], u32_ty));
        let s = b.param(wrap_ty, NO_ORIGIN);
        let w = b.param(u64_ty, NO_ORIGIN);
        let wide_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(s),
                path: vec![
                    mires_jir_ssa::repr::Proj::Field {
                        field: 0,
                        ty: union_ty,
                    },
                    mires_jir_ssa::repr::Proj::Field {
                        field: 1,
                        ty: u64_ty,
                    },
                ],
                mutable: true,
            },
            mut_ref_u64_ty,
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: wide_ptr,
                v: w,
            },
            NO_ORIGIN,
        );
        let elem0_ptr = b.op(
            e,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(s),
                path: vec![
                    mires_jir_ssa::repr::Proj::Field {
                        field: 0,
                        ty: union_ty,
                    },
                    mires_jir_ssa::repr::Proj::Field {
                        field: 0,
                        ty: pair_ty,
                    },
                    mires_jir_ssa::repr::Proj::ConstantIndex {
                        offset: 0,
                        from_end: false,
                        min_length: 2,
                    },
                ],
                mutable: false,
            },
            ref_u32_ty,
            NO_ORIGIN,
        );
        let out = b.op(e, OpKind::Deref(elem0_ptr), u32_ty, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(out)));
        let js_struct = lower_planned(
            "struct_union_write_and_read_elem0",
            b.finish(),
            &[(0, "s"), (1, "w")],
        );
        assert!(
            js_struct.contains(".pair = undefined")
                && !js_struct.contains("__rt.union_field")
                && js_struct.contains(".pair !== undefined")
                && js_struct.contains(".wide !== undefined"),
            "struct-embedded union StoreThrough must clear `.pair` and Deref read of `.pair[0]` must dynamically pun without `__rt.union_field`:\n{js_struct}"
        );

        // 4. Execute all three generated functions in Node to verify exact runtime semantics.
        let harness = format!(
            "{js_wide}\n{js_pair}\n{js_struct}\n\
             const w = (20n << 32n) | 99n;\n\
             const r1 = write_wide_read_wide([13, 14], w);\n\
             if (r1 !== w) throw new Error('r1=' + r1);\n\
             const r2 = write_wide_read_pair([13, 14], w);\n\
             if (r2[0] !== 99 || r2[1] !== 20) throw new Error('r2=' + JSON.stringify(Array.from(r2)));\n\
             const holder = {{ u: {{ pair: [1, 2] }} }};\n\
             const r3 = struct_union_write_and_read_elem0(holder, (0x12345678n << 32n) | 0x9abcdef0n);\n\
             if (r3 !== 0x9abcdef0) throw new Error('r3=' + r3.toString(16));\n\
             if (holder.u.pair !== undefined) throw new Error('stale holder.u.pair');\n\
             console.log('ok');\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&harness)
            .output()
            .expect("spawn node");
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "ok",
            "node execution failed:\nstdout={}\nstderr={}\nharness=\n{harness}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn bit_cast_uses_scratch_views_when_optimized() {
        assert_eq!(
            jsast::expr_to_string(&super::bit_cast(
                "Float32Array",
                "Uint32Array",
                jsast::id("x"),
                true
            )),
            "__rt._bc_f32[0] = x, __rt._bc_u32[0]"
        );
        assert_eq!(
            jsast::expr_to_string(&super::bit_cast(
                "Int32Array",
                "Float32Array",
                jsast::id("x"),
                true
            )),
            "__rt._bc_i32[0] = x, __rt._bc_f32[0]"
        );
        assert_eq!(
            jsast::expr_to_string(&super::bit_cast(
                "Float64Array",
                "BigUint64Array",
                jsast::id("x"),
                true
            )),
            "new BigUint64Array(Float64Array.of(x).buffer)[0]"
        );
        assert_eq!(
            jsast::expr_to_string(&super::bit_cast(
                "Float32Array",
                "Uint32Array",
                jsast::id("x"),
                false
            )),
            "new Uint32Array(Float32Array.of(x).buffer)[0]"
        );
    }

    #[test]
    fn pod_flat_transmutes_handle_byte_arrays_signedness_scalars_and_single_field_structs() {
        use std::collections::BTreeMap;

        use crate::lower::js::JsCx;
        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use mires_object::index_vec::IndexVec;

        let mut interns = type_id_world();
        let i8_ty = TypeId(40);
        let arr_i8_4 = TypeId(41);
        let flat_u8_4_a = TypeId(42);
        let flat_u8_4_b = TypeId(43);
        let flat_i8_4 = TypeId(44);
        let flat_u8_1 = TypeId(45);

        let k_data = interns.intern_str("data");
        let n_a = interns.intern_str("FlatA");
        let n_b = interns.intern_str("FlatB");
        let n_i = interns.intern_str("FlatI");
        let n_1 = interns.intern_str("FlatOne");

        let mut i8_d = int_desc(i8_ty, true, 8);
        i8_d.js.byte_element = true;
        interns.intern_type(i8_d);

        let mut arr_i8 = base_desc(
            arr_i8_4,
            TypeKind::Array {
                element: i8_ty,
                length: 4,
            },
            4,
        );
        arr_i8.js.is_indirect = true;
        arr_i8.js.needs_clone = true;
        interns.intern_type(arr_i8);

        let mk_single_field_flat =
            |id: TypeId, hash: u64, name: mires_object::jir::StrId, fty: TypeId, size: u64| {
                let mut d = base_desc(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 5,
                            local_hash: hash,
                        },
                        args: Vec::new(),
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Struct {
                            name,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(k_data),
                                    ty: fty,
                                    offset: 0,
                                },
                            ]),
                            meta: mires_object::jir::types::StructMeta::default(),
                        },
                    },
                    size,
                );
                d.js.is_indirect = true;
                d.js.needs_clone = true;
                d
            };

        interns.intern_type(mk_single_field_flat(flat_u8_4_a, 1, n_a, U8_ARRAY_4, 4));
        interns.intern_type(mk_single_field_flat(flat_u8_4_b, 2, n_b, U8_ARRAY_4, 4));
        interns.intern_type(mk_single_field_flat(flat_i8_4, 3, n_i, arr_i8_4, 4));
        interns.intern_type(mk_single_field_flat(flat_u8_1, 4, n_1, U8, 1));

        let mut layouts = BTreeMap::new();
        layouts.insert(
            flat_u8_4_a,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 2,
                fields: vec![PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 4,
                    ty: U8_ARRAY_4,
                }],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            flat_u8_4_b,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 2,
                fields: vec![PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 4,
                    ty: U8_ARRAY_4,
                }],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            flat_i8_4,
            PodFlatLayout {
                elem: PodFlatElem::I8,
                len: 4,
                depth: 2,
                fields: vec![PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 4,
                    ty: arr_i8_4,
                }],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            flat_u8_1,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 1,
                depth: 1,
                fields: vec![PodFlatFieldKind::ByteLeaf { offset: 0 }],
                nested_pod_flat: Vec::new(),
            },
        );
        let pf = PodFlatPlan::from_layouts(layouts);

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 5,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            sig: sig(Vec::new(), UNIT),
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("pf_tx"), None);
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            pod_flat: Some(&pf),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. PodFlat(U8, 4) -> PodFlat(U8, 4) is identity (MUST NOT unwrap `.data`!).
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(flat_u8_4_a, flat_u8_4_b, jsast::id("v"))
                    .unwrap()
            ),
            "v"
        );
        // 2. PodFlat(U8, 4) <-> PodFlat(I8, 4) reinterprets signedness via `new TargetTA(v)`.
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(flat_u8_4_a, flat_i8_4, jsast::id("v"))
                    .unwrap()
            ),
            "new Int8Array(v)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(flat_i8_4, flat_u8_4_a, jsast::id("v"))
                    .unwrap()
            ),
            "new Uint8Array(v)"
        );
        // 3. PodFlat(U8, 4) -> [u8; 4] is identity; [u8; 4] -> PodFlat(U8, 4) coerces to Uint8Array.
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(flat_u8_4_a, U8_ARRAY_4, jsast::id("v"))
                    .unwrap()
            ),
            "v"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(U8_ARRAY_4, flat_u8_4_a, jsast::id("v"))
                    .unwrap()
            ),
            "ArrayBuffer.isView(v) && v.constructor === Uint8Array ? v : new Uint8Array(v)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.transmute(
                    U8_ARRAY_4,
                    flat_u8_4_a,
                    jsast::array(vec![
                        jsast::num(1),
                        jsast::num(2),
                        jsast::num(3),
                        jsast::num(4),
                    ]),
                )
                .unwrap()
            ),
            "new Uint8Array([1, 2, 3, 4])"
        );
        // 4. PodFlat(I8, 4) -> u32 masks signed bytes with `& 255`; u32 -> PodFlat(I8, 4) builds Int8Array.
        let i8_to_u32 =
            jsast::expr_to_string(&cx.transmute(flat_i8_4, U32, jsast::id("v")).unwrap());
        assert!(
            i8_to_u32.contains("$b[0] & 255") && !i8_to_u32.contains(".data"),
            "signed PodFlat -> u32 must mask bytes without unwrapping .data: {i8_to_u32}"
        );
        let u32_to_i8 =
            jsast::expr_to_string(&cx.transmute(U32, flat_i8_4, jsast::id("x")).unwrap());
        assert!(
            u32_to_i8.contains("new Int8Array([") && !u32_to_i8.contains("data:"),
            "u32 -> signed PodFlat must construct Int8Array without object wrapper: {u32_to_i8}"
        );
        // 5. 1-byte PodFlat <-> u8 MUST NOT unwrap `.data` or construct `{ data: ... }`.
        let one_to_u8 =
            jsast::expr_to_string(&cx.transmute(flat_u8_1, U8, jsast::id("v")).unwrap());
        assert!(
            one_to_u8.contains("$b[0]") && !one_to_u8.contains(".data"),
            "1-byte PodFlat -> u8 must index byte 0, not .data: {one_to_u8}"
        );
        let u8_to_one =
            jsast::expr_to_string(&cx.transmute(U8, flat_u8_1, jsast::id("x")).unwrap());
        assert!(
            u8_to_one.contains("new Uint8Array([") && !u8_to_one.contains("data:"),
            "u8 -> 1-byte PodFlat must build Uint8Array, not object: {u8_to_one}"
        );
    }

    #[test]
    fn transmute_structural_closure_and_ref_to_closure() {
        use crate::lower::js::JsCx;
        use mires_jir_ssa::repr::RBlock;
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::default();
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        let s_pair = interns.intern_str("Pair");

        let pair_ty = TypeId(500);
        let clos_pair_ty = TypeId(501);
        let coro_pair_ty = TypeId(502);
        let ref_pair_ty = TypeId(503);
        let ref_clos_ty = TypeId(504);

        interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(int_desc(U32, false, 32));

        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: U32,
                offset: 4,
            },
        ];
        let mut d_pair = base_desc(
            pair_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 6,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_pair,
                    fields: mires_object::index_vec::IndexVec::from(pair_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_pair.js.is_indirect = true;
        interns.intern_type(d_pair);

        let clos_fields = vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: U32,
                offset: 4,
            },
        ];
        let mut d_clos = base_desc(
            clos_pair_ty,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 6,
                    local_hash: 2,
                },
                upvars: vec![U32, U32],
                fn_pointer_shim: None,
            },
            8,
        );
        d_clos.js.is_indirect = true;
        d_clos.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(clos_fields.clone()),
        );
        interns.intern_type(d_clos);

        let mut d_coro = base_desc(
            coro_pair_ty,
            TypeKind::CoroutineClosure {
                def: DefinitionId {
                    crate_id: 6,
                    local_hash: 3,
                },
                upvars: vec![U32, U32],
            },
            8,
        );
        d_coro.js.is_indirect = true;
        d_coro.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(clos_fields),
        );
        interns.intern_type(d_coro);

        let mut d_ref_pair = base_desc(
            ref_pair_ty,
            TypeKind::Reference {
                pointee: pair_ty,
                mutable: false,
            },
            4,
        );
        d_ref_pair.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_pair);

        let mut d_ref_clos = base_desc(
            ref_clos_ty,
            TypeKind::Reference {
                pointee: clos_pair_ty,
                mutable: false,
            },
            4,
        );
        d_ref_clos.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_clos);

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 6,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            sig: sig(Vec::new(), UNIT),
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("clos_tx"), None);
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. Structural by-value transmute `Pair <-> Closure([u32, u32])` and `CoroutineClosure`.
        let p_to_c =
            jsast::expr_to_string(&cx.transmute(pair_ty, clos_pair_ty, jsast::id("v")).unwrap());
        assert_eq!(p_to_c, "(($ta0) => [$ta0.a, $ta0.b])(v)");
        let c_to_p =
            jsast::expr_to_string(&cx.transmute(clos_pair_ty, pair_ty, jsast::id("v")).unwrap());
        assert_eq!(c_to_p, "(($ta0) => ({ a: $ta0[0], b: $ta0[1] }))(v)");
        let p_to_coro =
            jsast::expr_to_string(&cx.transmute(pair_ty, coro_pair_ty, jsast::id("v")).unwrap());
        assert_eq!(p_to_coro, "(($ta0) => [$ta0.a, $ta0.b])(v)");

        // 2. Reference transmute `&Pair -> &Closure([u32, u32])` routes through pod_elem/unelem views.
        let rp_to_rc = jsast::expr_to_string(
            &cx.transmute(ref_pair_ty, ref_clos_ty, jsast::id("r"))
                .unwrap(),
        );
        assert!(
            rp_to_rc.contains("__rt.pod_elem_view(") && rp_to_rc.contains("__rt.pod_unelem_view("),
            "&Pair -> &Closure([u32, u32]) must bridge through pod_elem_view + pod_unelem_view: {rp_to_rc}"
        );
    }

    #[test]
    fn vtable_native_rc_direct_flag_marks_only_non_zst_direct_concrete_types() {
        use super::{build_vtable_init_expr, vtable_needs_native_rc_direct_flag};
        use crate::jir::TypeTable;
        use mires_object::jir::types::{IntWidth, JsFacts, LayoutFacts, TypeDescriptor};

        let mut table = TypeTable::new();
        let u32_ty = TypeId(1);
        let zst_ty = TypeId(2);
        let ind_ty = TypeId(3);
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        table.insert(TypeDescriptor {
            id: zst_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(zst_ty),
        });
        let mut ind_js = JsFacts::plain(ind_ty);
        ind_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: ind_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty, u32_ty]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: ind_js,
        });

        assert!(vtable_needs_native_rc_direct_flag(&table, u32_ty));
        assert!(!vtable_needs_native_rc_direct_flag(&table, zst_ty));
        assert!(!vtable_needs_native_rc_direct_flag(&table, ind_ty));

        let direct_on = jsast::expr_to_string(&build_vtable_init_expr(
            &table,
            u32_ty,
            true,
            vec![jsast::null(), jsast::num(4), jsast::num(4)],
        ));
        assert!(
            direct_on.contains("Object.assign") && direct_on.contains("$r: 1"),
            "direct non-ZST vtable must carry `$r: 1`: {direct_on}"
        );
        let direct_off = jsast::expr_to_string(&build_vtable_init_expr(
            &table,
            u32_ty,
            false,
            vec![jsast::null(), jsast::num(4), jsast::num(4)],
        ));
        assert!(!direct_off.contains("$r"));
        let zst_on = jsast::expr_to_string(&build_vtable_init_expr(
            &table,
            zst_ty,
            true,
            vec![jsast::null(), jsast::num(0), jsast::num(1)],
        ));
        assert!(!zst_on.contains("$r"));
        let ind_on = jsast::expr_to_string(&build_vtable_init_expr(
            &table,
            ind_ty,
            true,
            vec![jsast::null(), jsast::num(8), jsast::num(4)],
        ));
        assert!(!ind_on.contains("$r"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests rcfree/Box/ref ZST dyn fat-pointer constant hoisting, fail-closed negatives, and Node execution"
    )]
    fn zst_dyn_fat_ptr_hoists_rcfree_box_and_ref_and_fails_closed() {
        use crate::analysis::heap::{HeapPlan, RawAllocReach, TrackedSet};
        use crate::item::JsName;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::js::JsCx;
        use crate::lower::WholeProgramPlans;
        use crate::opts::{OptimizerConfig, Opts};
        use crate::plan::rc_cell::{RcCellInlineOp, RcPayloadKind};
        use mires_jir_ssa::repr::{FuncBuilder, RTerm};
        use mires_jsast::jsast::Expr;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::ItemSummary;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, DropKind, HeapAllocator, LayoutFacts, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta, TypeDescriptor,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::default();
        let s_rc = interns.intern_str("Rc");
        let s_box = interns.intern_str("Box");

        let fn_trait_def = DefinitionId {
            crate_id: 2,
            local_hash: 0xF001,
        };
        let clos_def = DefinitionId {
            crate_id: 9,
            local_hash: 0xF002,
        };
        let drop_clos_def = DefinitionId {
            crate_id: 9,
            local_hash: 0xF003,
        };
        let rc_def = DefinitionId {
            crate_id: 3,
            local_hash: 0xF004,
        };
        let box_def = DefinitionId {
            crate_id: 3,
            local_hash: 0xF005,
        };

        let t_unit = TypeId(10);
        let t_zst_clos = TypeId(11);
        let t_drop_zst_clos = TypeId(12);
        let t_dyn_fn = TypeId(13);
        let t_dyn_opaque = TypeId(14);
        let t_rc_zst = TypeId(15);
        let t_rc_drop_zst = TypeId(16);
        let t_rc_dyn = TypeId(17);
        let t_rc_opaque = TypeId(18);
        let t_box_zst = TypeId(19);
        let t_box_drop_zst = TypeId(20);
        let t_box_dyn = TypeId(21);
        let t_ref_zst = TypeId(22);
        let t_ref_dyn = TypeId(23);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_zst_clos,
            name: None,
            kind: TypeKind::Closure {
                def: clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(0, nz1),
            js: {
                let mut js = JsFacts::plain(t_zst_clos);
                js.is_indirect = true;
                js
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_drop_zst_clos,
            name: None,
            kind: TypeKind::Closure {
                def: drop_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(0, nz1).with_drop(DropKind::Structural),
            js: {
                let mut js = JsFacts::plain(t_drop_zst_clos);
                js.is_indirect = true;
                js
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_fn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    fn_trait_def,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_dyn_fn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_opaque,
            name: None,
            kind: TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_dyn_opaque),
        });
        for (tid, inner, is_dyn) in [
            (t_rc_zst, t_zst_clos, false),
            (t_rc_drop_zst, t_drop_zst_clos, false),
            (t_rc_dyn, t_dyn_fn, true),
            (t_rc_opaque, t_dyn_opaque, true),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: rc_def,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(if is_dyn { 8 } else { 4 }, nz4),
                js: JsFacts::plain(tid),
            });
        }
        for (tid, inner, is_dyn) in [
            (t_box_zst, t_zst_clos, false),
            (t_box_drop_zst, t_drop_zst_clos, false),
            (t_box_dyn, t_dyn_fn, true),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: Some(s_box),
                kind: TypeKind::Adt {
                    def: box_def,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(if is_dyn { 8 } else { 4 }, nz4),
                js: JsFacts::plain(tid),
            });
        }
        for (tid, pointee, size) in [(t_ref_zst, t_zst_clos, 4), (t_ref_dyn, t_dyn_fn, 8)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(size, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let mut vtables = VtableIndex::new();
        vtables.insert(
            (
                t_zst_clos,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    fn_trait_def,
                )),
            ),
            "vt_zst_fn".to_owned(),
        );
        vtables.insert((t_zst_clos, None), "vt_zst_opaque".to_owned());
        vtables.insert(
            (
                t_drop_zst_clos,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    fn_trait_def,
                )),
            ),
            "vt_drop_zst_fn".to_owned(),
        );

        let mut items = ItemIndex::new();
        let mut rc_cell_ops = BTreeMap::new();
        for (idx, (name, rc_ty, is_dyn)) in [
            ("rc_zst_new", t_rc_zst, false),
            ("rc_drop_zst_new", t_rc_drop_zst, false),
            ("rc_dyn_clone", t_rc_dyn, true),
            ("rc_opaque_clone", t_rc_opaque, true),
        ]
        .into_iter()
        .enumerate()
        {
            let id = ItemId {
                definition: rc_def,
                instantiation: idx as u128 + 1,
            };
            let op_kind = if is_dyn {
                StandardOperation::RcClone
            } else {
                StandardOperation::RcNew
            };
            items.insert(
                id,
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(1),
                    arguments: if is_dyn { vec![rc_ty] } else { vec![t_unit] },
                    result: Some(rc_ty),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: Some(op_kind),
                },
            );
            rc_cell_ops.insert(
                JsName::new(name.to_owned()),
                RcCellInlineOp {
                    op: op_kind,
                    payload_indirect: false,
                    payload_zst: !is_dyn,
                    rc_payload: Some(RcPayloadKind::Sized {
                        indirect: false,
                        zst: !is_dyn,
                    }),
                    rc_direct: true,
                    guard_direct: false,
                    lock_ok_repr: None,
                },
            );
        }

        let mut b = FuncBuilder::new(
            ItemId {
                definition: clos_def,
                instantiation: 1,
            },
            Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::new("test".to_owned()), None);

        let run_coerce = |heap: &HeapPlan,
                          val: Expr,
                          from_ty: TypeId,
                          to_ty: TypeId|
         -> (Option<String>, BTreeMap<JsName, String>) {
            let mut plans = WholeProgramPlans {
                vtables: &vtables,
                items: &items,
                heap,
                ..WholeProgramPlans::default()
            };
            plans.repr.rc_cell_ops = Some(&rc_cell_ops);
            let mut cx = JsCx::for_test(
                &func,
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
            let out = cx
                .try_coerce_rcfree_unsized(val, from_ty, to_ty)
                .map(|r| jsast::expr_to_string(&r.unwrap()));
            let hoisted = cx
                .take_hoisted_consts()
                .into_iter()
                .map(|(k, v)| (k, jsast::expr_to_string(&v)))
                .collect();
            (out, hoisted)
        };

        let clean_heap = HeapPlan::default()
            .with_observed_zst_fields(TrackedSet::Exact(BTreeSet::new()))
            .with_raw_alloc_reach(RawAllocReach::None);

        // Positive 1: `rcfree` `Rc<Zst> -> Rc<dyn Fn>` hoists `$zf$h...` and drops pure slot alloc.
        let pure_slot =
            mires_jsast::ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0.0));
        let (rc_out, rc_hoisted) = run_coerce(&clean_heap, pure_slot.clone(), t_rc_zst, t_rc_dyn);
        let rc_js = rc_out.expect("rcfree ZST coercion handled");
        assert!(
            rc_js.starts_with("$zf$h"),
            "expected hoisted $zf const for rcfree ZST Rc<dyn Fn>, got: {rc_js}"
        );
        assert_eq!(rc_hoisted.len(), 1);
        let (hoist_name, hoist_init) = rc_hoisted.iter().next().unwrap();
        assert_eq!(hoist_name.as_str(), rc_js.as_str());
        assert_eq!(
            hoist_init,
            "{ $p: { $b: [undefined], $o: 0 }, $m: vt_zst_fn }"
        );

        // Side-effectful `rcfree` operand preserves effect before returning hoisted `$zf$h...`.
        let (rc_fx_out, _) = run_coerce(
            &clean_heap,
            jsast::call(jsast::id("mk_zst"), Vec::new()),
            t_rc_zst,
            t_rc_dyn,
        );
        assert_eq!(
            rc_fx_out.as_deref(),
            Some(format!("mk_zst(), {rc_js}").as_str())
        );

        // Positive 2: `Box<Zst, Global> -> Box<dyn Fn, Global>` with dangling `1` hoists `$zf$h...`.
        let (box_out, box_hoisted) = run_coerce(&clean_heap, jsast::num(1.0), t_box_zst, t_box_dyn);
        let box_js = box_out.expect("Box<Zst> coercion handled");
        assert!(box_js.starts_with("$zf$h"));
        assert_eq!(
            box_hoisted.values().next().map(String::as_str),
            Some("{ $p: 1, $m: vt_zst_fn }")
        );

        // Positive 3: `&Zst -> &dyn Fn` with `void 0` hoists `$zf$h...`.
        let (ref_out, ref_hoisted) =
            run_coerce(&clean_heap, jsast::undefined(), t_ref_zst, t_ref_dyn);
        let ref_js = ref_out.expect("&Zst coercion handled");
        assert!(ref_js.starts_with("$zf$h"));
        assert_eq!(
            ref_hoisted.values().next().map(String::as_str),
            Some("{ $p: undefined, $m: vt_zst_fn }")
        );

        // Node execution check: hoisted fat pointer dispatches vtable method identically across calls.
        let script = format!(
            "const vt_zst_fn = [() => {{}}, 0, 1, (_self, x) => x + 1];\n\
             const {hoist_name} = {hoist_init};\n\
             function get_fn() {{ return {rc_js}; }}\n\
             const a = get_fn(), b = get_fn();\n\
             if (a !== b) throw new Error('expected shared hoisted fat pointer');\n\
             if (a.$m[3](a.$p, 41) !== 42) throw new Error('bad vtable dispatch');\n"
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

        // Negative 1 (fail-closed): observed ZST address (`zst_field_needs_addr == true`) forbids hoisting.
        let obs_heap = HeapPlan::default().with_observed_zst_fields(TrackedSet::All);
        let (obs_rc, obs_hoisted) = run_coerce(&obs_heap, pure_slot.clone(), t_rc_zst, t_rc_dyn);
        assert!(
            !obs_rc.unwrap().starts_with("$zf$h") && obs_hoisted.is_empty(),
            "observed ZST must fail closed and not hoist"
        );
        let (obs_box, obs_box_hoisted) =
            run_coerce(&obs_heap, jsast::num(1.0), t_box_zst, t_box_dyn);
        assert!(obs_box.is_none() && obs_box_hoisted.is_empty());

        // Negative 2 (fail-closed): ZST with `needs_drop()` must NOT hoist.
        let (drop_rc, drop_hoisted) =
            run_coerce(&clean_heap, pure_slot.clone(), t_rc_drop_zst, t_rc_dyn);
        assert!(
            !drop_rc.unwrap().starts_with("$zf$h") && drop_hoisted.is_empty(),
            "drop-bearing ZST rcfree Rc<dyn Fn> must fail closed"
        );
        let (drop_box, drop_box_hoisted) =
            run_coerce(&clean_heap, jsast::num(1.0), t_box_drop_zst, t_box_dyn);
        assert!(drop_box.is_none() && drop_box_hoisted.is_empty());

        // Negative 3 (fail-closed): `raw_alloc_reachable` or principal-less `dyn` must NOT hoist.
        let raw_heap = HeapPlan::default().with_raw_alloc_reach(RawAllocReach::General);
        let (raw_rc, raw_hoisted) = run_coerce(&raw_heap, pure_slot.clone(), t_rc_zst, t_rc_dyn);
        assert!(!raw_rc.unwrap().starts_with("$zf$h") && raw_hoisted.is_empty());
        let (opaque_rc, opaque_hoisted) =
            run_coerce(&clean_heap, pure_slot.clone(), t_rc_zst, t_rc_opaque);
        assert!(!opaque_rc.unwrap().starts_with("$zf$h") && opaque_hoisted.is_empty());

        // Negative 4 (fail-closed): `Rc::ptr_eq` on `Rc<dyn Fn>` in `rc_cell_ops` must prevent
        // hoisting `rcfree` `Rc<Zst> -> Rc<dyn Fn>` (so distinct `Rc::new(Zst)` keep distinct slots),
        // while `Box<Zst> -> Box<dyn Fn>` still hoists safely.
        let mut items_with_ptr_eq = items.clone();
        let mut rc_cell_ops_with_ptr_eq = rc_cell_ops.clone();
        items_with_ptr_eq.insert(
            ItemId {
                definition: rc_def,
                instantiation: 99,
            },
            ItemEntry {
                name: "rc_dyn_ptr_eq".to_owned(),
                params: Some(2),
                arguments: vec![t_rc_dyn, t_rc_dyn],
                result: None,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcPtrEq),
            },
        );
        rc_cell_ops_with_ptr_eq.insert(
            JsName::new("rc_dyn_ptr_eq".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcPtrEq,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: None,
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        let mut plans_ptr_eq = WholeProgramPlans {
            vtables: &vtables,
            items: &items_with_ptr_eq,
            heap: &clean_heap,
            ..WholeProgramPlans::default()
        };
        plans_ptr_eq.repr.rc_cell_ops = Some(&rc_cell_ops_with_ptr_eq);
        let mut cx_ptr_eq = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_ptr_eq,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let ptr_eq_rc = cx_ptr_eq
            .try_coerce_rcfree_unsized(pure_slot, t_rc_zst, t_rc_dyn)
            .map(|r| jsast::expr_to_string(&r.unwrap()))
            .unwrap();
        assert!(
            !ptr_eq_rc.starts_with("$zf$h") && cx_ptr_eq.take_hoisted_consts().is_empty(),
            "Rc::ptr_eq on Rc<dyn Fn> must fail closed and not hoist, got: {ptr_eq_rc}"
        );
    }

    #[test]
    fn vtable_index_distinguishes_generic_trait_args_for_same_concrete_and_def() {
        use super::VtableIndex;
        use crate::item::JsName;
        use crate::jir::summary::ItemSummary;
        use crate::lower::js::JsCx;
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature, TraitRefKey};
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
        };
        use mires_object::jir::Interns;
        use mires_object::opts::{Opts, Profile};
        use std::collections::BTreeMap;

        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let t_concrete = TypeId(0);
        let t_dyn_u8 = TypeId(1);
        let t_dyn_u16 = TypeId(2);
        let trait_def = DefinitionId {
            crate_id: 9,
            local_hash: 0x5555,
        };
        let key_u8 = TraitRefKey::new(trait_def, 0x1111_2222_3333_4444);
        let key_u16 = TraitRefKey::new(trait_def, 0xaaaa_bbbb_cccc_dddd);
        let key_u32 = TraitRefKey::new(trait_def, 0x9999_8888_7777_6666);

        interns.types.insert(TypeDescriptor {
            id: t_concrete,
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
                ..JsFacts::plain(t_concrete)
            },
        });
        for (id, key) in [(t_dyn_u8, key_u8), (t_dyn_u16, key_u16)] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(key),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unknown(false),
                js: JsFacts::plain(id),
            });
        }

        let mut vtables: VtableIndex = BTreeMap::new();
        vtables.insert((t_concrete, Some(key_u8)), "$vt_tag_u8".to_owned());
        vtables.insert((t_concrete, Some(key_u16)), "$vt_tag_u16".to_owned());

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_concrete,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let opts = Opts::for_profile(Profile::Dev);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::new("test".to_owned()), None);
        let plans = crate::lower::WholeProgramPlans {
            vtables: &vtables,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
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

        assert_eq!(
            cx.vtable_name(t_concrete, Some(key_u8)).unwrap(),
            "$vt_tag_u8"
        );
        assert_eq!(
            cx.vtable_name(t_concrete, Some(key_u16)).unwrap(),
            "$vt_tag_u16"
        );
        assert!(
            cx.vtable_name(t_concrete, Some(key_u32)).is_err(),
            "different generic trait args must not collide with existing vtable entries"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::id("x"), t_concrete, t_dyn_u8, false)
                    .unwrap()
            ),
            "{ $p: x, $m: $vt_tag_u8 }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::id("x"), t_concrete, t_dyn_u16, false)
                    .unwrap()
            ),
            "{ $p: x, $m: $vt_tag_u16 }"
        );
        assert!(
            cx.fatten(jsast::id("d"), t_dyn_u8, t_dyn_u16, false)
                .is_err(),
            "dyn Tag<u8> -> dyn Tag<u16> must not be treated as an identity dyn cast"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.fatten(jsast::id("d"), t_dyn_u8, t_dyn_u8, false)
                    .unwrap()
            ),
            "d"
        );
    }
}
