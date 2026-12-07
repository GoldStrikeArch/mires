//! Structural, SSA dominance, carrier-policy, and type verifier for JIR-R [`Func`]s.

use std::collections::BTreeSet;
use std::fmt;

use rcgjs_object::jir::semantic::{BinaryOp, TypeId};
use rcgjs_object::jir::types::{AdtKind, SigAbi, SigTable, TypeKind, TypeTable};
use rcgjs_object::jir::verify::{VerifyError, VerifyErrorKind};

use super::{
    Carrier, CarrierPolicy, CellDef, CellId, Dominators, Func, Op, OpKind, Proj, RBlock, RBlockId,
    RCallee, RTerm, Root, ValueDef, ValueId,
};

pub(super) fn verify_func(
    func: &Func,
    table: &TypeTable,
    sigs: Option<&SigTable>,
    carriers: CarrierPolicy,
) -> Result<(), VerifyError> {
    let doms = Dominators::of(func);
    let mut verifier = Verifier {
        func,
        table,
        sigs,
        carriers,
        defs: Vec::new(),
        doms,
    };
    verifier.collect_defs()?;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !verifier.doms.is_reachable(block_id) {
            for op in block.all_ops() {
                let mut err = None;
                op.kind.for_each_use(|v| {
                    if err.is_none() {
                        if let Err(e) = verifier.value_def(v) {
                            err = Some(e);
                        }
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
            for (target, args) in block.term.edges() {
                verifier.check_edge(block_id, target, args)?;
            }
            continue;
        }
        for (position, op) in block.all_ops().enumerate() {
            verifier.check_op(block_id, position, op)?;
        }
        verifier.check_term(block_id, block)?;
    }
    verifier.check_exception_flow()?;
    verifier.check_moves_and_cells()
}

/// Where a value is defined: a block parameter or the `index`-th op of a block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DefSite {
    Param(RBlockId),
    Op(RBlockId, usize),
}

struct Verifier<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    sigs: Option<&'a SigTable>,
    carriers: CarrierPolicy,
    defs: Vec<Option<DefSite>>,
    doms: Dominators,
}

impl<'a> Verifier<'a> {
    fn err(message: impl fmt::Display) -> VerifyError {
        VerifyError::new(format!("JIR-R {message}"))
    }

    fn err_kind(kind: VerifyErrorKind, message: impl fmt::Display) -> VerifyError {
        VerifyError::with_kind(kind, format!("JIR-R {message}"))
    }

    fn value_def(&self, v: ValueId) -> Result<&'a ValueDef, VerifyError> {
        self.func
            .values
            .get(v)
            .ok_or_else(|| Self::err(format!("references missing value v{}", v.0)))
    }

    fn cell_def(&self, c: CellId) -> Result<&'a CellDef, VerifyError> {
        self.func
            .cells
            .get(c)
            .ok_or_else(|| Self::err(format!("references missing cell c{}", c.0)))
    }

    fn block(&self, b: RBlockId) -> Result<&'a RBlock, VerifyError> {
        self.func
            .blocks
            .get(b)
            .ok_or_else(|| Self::err(format!("references missing block b{}", b.0)))
    }

    fn ty(&self, ty: TypeId, context: &str) -> Result<(), VerifyError> {
        self.table.require(ty, context).map(|_| ())
    }

    fn same_type(&self, a: ValueId, b: ValueId, what: &str) -> Result<(), VerifyError> {
        let (a_ty, b_ty) = (self.value_def(a)?.ty, self.value_def(b)?.ty);
        if a_ty != b_ty {
            return Err(Self::err(format!(
                "{what}: v{} has type {:032x} but v{} has type {:032x}",
                a.0, a_ty.0, b.0, b_ty.0
            )));
        }
        Ok(())
    }

    fn expect_type(&self, v: ValueId, ty: TypeId, what: &str) -> Result<(), VerifyError> {
        let actual = self.value_def(v)?.ty;
        if actual != ty {
            return Err(Self::err(format!(
                "{what}: v{} has type {:032x}, expected {:032x}",
                v.0, actual.0, ty.0
            )));
        }
        Ok(())
    }

    fn is_opaque_ty(&self, ty: TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        matches!(
            self.table.get(peeled).map(|d| &d.kind),
            Some(
                TypeKind::Opaque
                    | TypeKind::Adt {
                        kind: AdtKind::Opaque,
                        ..
                    }
            )
        )
    }

    fn is_int_or_opaque(&self, ty: TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        self.table.int_info(peeled).is_some()
            || matches!(
                self.table.get(peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Integer { .. }
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        }
                )
            )
    }

    fn check_binary(
        &self,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        self.ty(ty, "binary operand")?;
        self.expect_type(l, ty, "binary left operand")?;
        let r_ty = self.value_def(r)?.ty;
        match op {
            BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                if !self.is_int_or_opaque(r_ty) {
                    return Err(Self::err(format!(
                        "binary shift right operand v{} has non-integer type {:032x}",
                        r.0, r_ty.0
                    )));
                }
            }
            BinaryOp::Offset => {
                if self.table.pointee(ty).is_none() && !self.is_opaque_ty(ty) {
                    return Err(Self::err(format!(
                        "binary Offset left operand v{} has non-pointer type {:032x}",
                        l.0, ty.0
                    )));
                }
                if !self.is_int_or_opaque(r_ty) {
                    return Err(Self::err(format!(
                        "binary Offset right operand v{} has non-integer type {:032x}",
                        r.0, r_ty.0
                    )));
                }
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                if r_ty != ty {
                    let lp = self.table.peeled(ty);
                    let rp = self.table.peeled(r_ty);
                    let compatible_subtyped = matches!(
                        (
                            self.table.get(lp).map(|d| &d.kind),
                            self.table.get(rp).map(|d| &d.kind),
                        ),
                        (Some(TypeKind::FnPtr { .. }), Some(TypeKind::FnPtr { .. }))
                            | (
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
                            )
                    );
                    if !compatible_subtyped {
                        self.expect_type(r, ty, "binary right operand")?;
                    }
                }
            }
            _ => {
                self.expect_type(r, ty, "binary right operand")?;
            }
        }
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.value_def(result)?.ty;
        let res_peeled = self.table.peeled(res_ty);
        match op {
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
            | BinaryOp::Offset => {
                self.expect_type(result, ty, "binary result")?;
            }
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                if !self.is_opaque_ty(res_ty) {
                    match self.table.get(res_peeled).map(|d| &d.kind) {
                        Some(TypeKind::Tuple(elems)) if elems.len() == 2 => {
                            if elems[0] != ty && !self.is_opaque_ty(elems[0]) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} tuple element 0 has type {:032x}, expected {:032x}",
                                    result.0, elems[0].0, ty.0
                                )));
                            }
                            let flag_peeled = self.table.peeled(elems[1]);
                            if !matches!(
                                self.table.get(flag_peeled).map(|d| &d.kind),
                                Some(TypeKind::Bool | TypeKind::Opaque)
                            ) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} overflow flag has non-bool type {:032x}",
                                    result.0, elems[1].0
                                )));
                            }
                        }
                        _ => {
                            return Err(Self::err(format!(
                                "checked binary result v{} has non-pair type {:032x}",
                                result.0, res_ty.0
                            )));
                        }
                    }
                }
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let ok = matches!(
                    self.table.get(res_peeled).map(|d| &d.kind),
                    Some(
                        TypeKind::Bool
                            | TypeKind::Integer { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            }
                    )
                );
                if !ok {
                    return Err(Self::err(format!(
                        "comparison result v{} has incompatible type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            }
            BinaryOp::Cmp => {
                let ok = matches!(
                    self.table.get(res_peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt { .. } | TypeKind::Integer { .. } | TypeKind::Opaque)
                );
                if !ok {
                    return Err(Self::err(format!(
                        "Cmp result v{} has incompatible type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            }
        }
        Ok(())
    }

    fn check_repeat(
        &self,
        v: ValueId,
        count: u64,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.value_def(result)?.ty;
        if self.is_opaque_ty(res_ty) {
            return Ok(());
        }
        let res_peeled = self.table.peeled(res_ty);
        match self.table.get(res_peeled).map(|d| &d.kind) {
            Some(TypeKind::Array { element, length }) => {
                if *length != count {
                    return Err(Self::err(format!(
                        "repeat result v{} array length {length} does not match repeat count {count}",
                        result.0
                    )));
                }
                self.expect_type(v, *element, "repeat element")?;
                Ok(())
            }
            _ => Err(Self::err(format!(
                "repeat result v{} has non-array type {:032x}",
                result.0, res_ty.0
            ))),
        }
    }

    fn check_discriminant(
        &self,
        base: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let base_ty = self.value_def(base)?.ty;
        let base_peeled = self.table.peeled(base_ty);
        // In Rust MIR, `Rvalue::Discriminant(place)` is well-typed for ANY type `T: ?Sized`
        // (e.g., `core::mem::discriminant(&1u32)` in `dev` builds evaluates to `0`), so only
        // verify that the base type is present in the type table.
        let _ = self.table.require(base_peeled, "discriminant base")?;
        if let Some(result) = result {
            let res_ty = self.value_def(result)?.ty;
            let res_peeled = self.table.peeled(res_ty);
            let res_ok = matches!(
                self.table.get(res_peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        }
                )
            );
            if !res_ok {
                return Err(Self::err(format!(
                    "discriminant result v{} has non-integer type {:032x}",
                    result.0, res_ty.0
                )));
            }
        }
        Ok(())
    }

    fn check_set_discriminant(&self, base: ValueId, variant: u32) -> Result<(), VerifyError> {
        let base_ty = self.value_def(base)?.ty;
        let base_peeled = self.table.peeled(base_ty);
        let base_desc = self.table.require(base_peeled, "set discriminant base")?;
        match &base_desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !variants.is_empty() && (variant as usize) >= variants.len() {
                    return Err(Self::err(format!(
                        "SetDiscriminant on v{} variant {variant} out of range (len {})",
                        base.0,
                        variants.len()
                    )));
                }
                Ok(())
            }
            TypeKind::Coroutine(coro) => {
                if !coro.states.is_empty() && (variant as usize) >= coro.states.len() {
                    return Err(Self::err(format!(
                        "SetDiscriminant on v{} variant {variant} out of range (len {})",
                        base.0,
                        coro.states.len()
                    )));
                }
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Opaque => Ok(()),
            _ => Err(Self::err(format!(
                "SetDiscriminant base v{} has non-enum type {:032x}",
                base.0, base_ty.0
            ))),
        }
    }

    fn check_slice_view(
        &self,
        ptr: ValueId,
        len: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.value_def(ptr)?.ty;
        if self.table.pointee(ptr_ty).is_none()
            && !self.is_view_op(ptr)
            && !self.is_opaque_ty(ptr_ty)
        {
            return Err(Self::err(format!(
                "SliceView pointer v{} has non-pointer type {:032x}",
                ptr.0, ptr_ty.0
            )));
        }
        // `ssa::mod::build` uses `OpKind::SliceView` for wide pointer construction across
        // slices, `str`, `dyn Trait` (`DynMetadata`), and custom unsized-tail structs
        // (e.g. `RcInner<[T]>`, `RcInner<dyn Trait>`, `ptr::from_raw_parts`).
        let mut is_dyn_meta = false;
        if let Some(result) = result {
            let res_ty = self.value_def(result)?.ty;
            if !self.is_opaque_ty(res_ty) {
                let res_ok = self.table.pointee(res_ty).is_some_and(|pt| {
                    let mut cur = self.table.peeled(pt);
                    for _ in 0..16 {
                        if let Some(tail) = self.table.unsized_tail(cur) {
                            cur = self.table.peeled(tail.ty);
                            continue;
                        }
                        break;
                    }
                    match self.table.get(cur).map(|d| &d.kind) {
                        Some(TypeKind::Slice(_) | TypeKind::Str) => true,
                        Some(
                            TypeKind::Dynamic { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            },
                        ) => {
                            is_dyn_meta = true;
                            true
                        }
                        _ => false,
                    }
                });
                if !res_ok {
                    return Err(Self::err(format!(
                        "SliceView result v{} has non-slice-pointer type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            } else {
                is_dyn_meta = true;
            }
        }
        let len_ty = self.value_def(len)?.ty;
        let len_ok = self.is_int_or_opaque(len_ty)
            || (is_dyn_meta
                && matches!(
                    self.table.get(self.table.peeled(len_ty)).map(|d| &d.kind),
                    Some(
                        TypeKind::RawPointer { .. }
                            | TypeKind::Reference { .. }
                            | TypeKind::Adt {
                                kind: AdtKind::Struct { .. } | AdtKind::Opaque,
                                ..
                            }
                            | TypeKind::Opaque
                    )
                ));
        if !len_ok {
            return Err(Self::err(format!(
                "SliceView length v{} has non-integer type {:032x}",
                len.0, len_ty.0
            )));
        }
        Ok(())
    }

    fn check_call(
        &self,
        callee: &RCallee,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        match callee {
            RCallee::Indirect {
                function,
                signature,
            } => {
                self.ty(*signature, "indirect callee signature")?;
                self.expect_type(*function, *signature, "indirect callee")?;
                let sig_peeled = self.table.peeled(*signature);
                let sig_id = match self.table.get(sig_peeled).map(|d| &d.kind) {
                    Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => Some(*sig),
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        },
                    ) => None,
                    _ => {
                        return Err(Self::err(format!(
                            "indirect callee v{} has non-callable type {:032x}",
                            function.0, signature.0
                        )));
                    }
                };
                if let (Some(sig_id), Some(sigs)) = (sig_id, self.sigs) {
                    if let Some(sig_desc) = sigs.get(sig_id) {
                        if !matches!(sig_desc.abi, SigAbi::RustCall { .. })
                            && !sig_desc.track_caller
                        {
                            if args.len() != sig_desc.inputs.len() {
                                return Err(Self::err(format!(
                                    "indirect call passes {} arguments, signature expects {}",
                                    args.len(),
                                    sig_desc.inputs.len()
                                )));
                            }
                            for (&arg, &expected) in args.iter().zip(&sig_desc.inputs) {
                                if self.table.get(expected).is_some()
                                    && !self.is_opaque_ty(expected)
                                {
                                    self.expect_type(arg, expected, "indirect call argument")?;
                                }
                            }
                            if let Some(res) = result {
                                if self.table.get(sig_desc.output).is_some()
                                    && !self.is_opaque_ty(sig_desc.output)
                                {
                                    self.expect_type(res, sig_desc.output, "indirect call result")?;
                                }
                            }
                        }
                    }
                }
            }
            RCallee::Virtual { receiver, .. } => {
                self.ty(*receiver, "virtual call receiver")?;
                if args.is_empty() {
                    return Err(Self::err("virtual call has no receiver argument"));
                }
            }
            RCallee::Direct { .. }
            | RCallee::Foreign { .. }
            | RCallee::Runtime { .. }
            | RCallee::Nop => {}
        }
        Ok(())
    }

    /// Records definitions and checks structure: ids in range, results agree with kinds, each
    /// value defined exactly once, every op has a valid type and origin-bearing definition.
    fn collect_defs(&mut self) -> Result<(), VerifyError> {
        let func = self.func;
        for (index, def) in func.values.iter().enumerate() {
            self.ty(def.ty, &format!("value v{index}"))?;
            if !self.carriers.allows(def.carrier) {
                return Err(Self::err(format!(
                    "value v{index} has carrier {:?}, which no committed plan allows here",
                    def.carrier
                )));
            }
        }
        for (index, cell) in func.cells.iter().enumerate() {
            self.ty(cell.ty, &format!("cell c{index}"))?;
        }
        self.ty(func.sig.result, "signature result")?;
        for argument in &func.sig.arguments {
            self.ty(*argument, "signature argument")?;
        }
        if func.blocks.is_empty() {
            return Err(Self::err("function has no entry block"));
        }
        let entry_params = func.params();
        if usize::from(func.sig.abi.parameters) != entry_params.len() {
            return Err(Self::err(format!(
                "signature declares {} JavaScript parameters but the function has {}",
                func.sig.abi.parameters,
                entry_params.len()
            )));
        }
        let define = |v: ValueId, site: DefSite, defs: &mut Vec<Option<DefSite>>| {
            let slot = defs
                .get_mut(v.0 as usize)
                .ok_or_else(|| Self::err(format!("defines missing value v{}", v.0)))?;
            if slot.is_some() {
                return Err(Self::err(format!("value v{} is defined twice", v.0)));
            }
            *slot = Some(site);
            Ok(())
        };
        let check_produces =
            |block_id: RBlockId, position: usize, op: &Op| -> Result<(), VerifyError> {
                match (op.kind.produces_value(), op.result) {
                    (Some(true), None) => Err(Self::err(format!(
                        "op {position} of b{} ({}) must define a value",
                        block_id.0,
                        op_name(&op.kind)
                    ))),
                    (Some(false), Some(_)) => Err(Self::err(format!(
                        "op {position} of b{} ({}) cannot define a value",
                        block_id.0,
                        op_name(&op.kind)
                    ))),
                    _ => Ok(()),
                }
            };
        let mut defs = vec![None; func.values.len()];
        for (block_id, block) in func.blocks.iter_enumerated() {
            for param in &block.params {
                define(*param, DefSite::Param(block_id), &mut defs)?;
            }
            for (position, op) in block.plain_ops.iter().enumerate() {
                check_produces(block_id, position, op)?;
                if let Some(result) = op.result {
                    define(result, DefSite::Op(block_id, position), &mut defs)?;
                }
            }
            if let RTerm::Invoke { op, normal, unwind } = &block.term {
                self.block(normal.block)?;
                self.block(unwind.block)?;
                if normal.block == RBlockId(0)
                    || normal.block == block_id
                    || normal.block == unwind.block
                    || func.blocks.iter_enumerated().any(|(pred_id, predecessor)| {
                        let mut targets_normal = false;
                        if pred_id != block_id {
                            predecessor.term.for_each_succ(|succ| {
                                if succ == normal.block {
                                    targets_normal = true;
                                }
                            });
                        }
                        targets_normal
                    })
                {
                    return Err(Self::err("invoke normal successor must be private"));
                }
                check_produces(block_id, block.plain_ops.len(), op)?;
                if let Some(result) = op.result() {
                    define(result, DefSite::Param(normal.block), &mut defs)?;
                }
            }
        }
        for (index, def) in defs.iter().enumerate() {
            if def.is_none() {
                return Err(Self::err(format!("value v{index} is never defined")));
            }
        }
        self.defs = defs;
        Ok(())
    }

    /// Whether the definition of `v` dominates a use at op `position` of `block` (a use in the
    /// terminator is `position == ops.len()`).
    fn dominated(&self, v: ValueId, block: RBlockId, position: usize) -> Result<(), VerifyError> {
        let site = self.defs[v.0 as usize].expect("collect_defs ran");
        let ok = match site {
            DefSite::Param(def_block) => self.doms.dominates(def_block, block),
            DefSite::Op(def_block, def_position) => {
                if def_block == block {
                    def_position < position
                } else {
                    self.doms.dominates(def_block, block)
                }
            }
        };
        if ok {
            Ok(())
        } else {
            Err(Self::err(format!(
                "use of v{} at op {position} of b{} is not dominated by its definition",
                v.0, block.0
            )))
        }
    }

    fn check_edge(
        &self,
        from: RBlockId,
        to: RBlockId,
        args: &[ValueId],
    ) -> Result<(), VerifyError> {
        let target = self.block(to)?;
        if target.params.len() != args.len() {
            return Err(Self::err(format!(
                "edge b{} -> b{} passes {} arguments to {} parameters",
                from.0,
                to.0,
                args.len(),
                target.params.len()
            )));
        }
        for (arg, param) in args.iter().zip(&target.params) {
            self.same_type(*arg, *param, "block argument")?;
            let actual = self.value_def(*arg)?.carrier;
            let expected = self.value_def(*param)?.carrier;
            if actual != expected {
                return Err(Self::err(format!(
                    "edge b{} -> b{} passes v{} as {actual:?} to v{} as {expected:?}",
                    from.0, to.0, arg.0, param.0,
                )));
            }
        }
        Ok(())
    }

    fn check_place(&self, root: &Root, path: &[Proj]) -> Result<(), VerifyError> {
        match root {
            Root::Value(v) => {
                let def = self.value_def(*v)?;
                if path.is_empty() && !self.table.is_indirect(def.ty) {
                    return Err(Self::err(format!(
                        "borrow of v{} takes the address of a direct value; use a cell",
                        v.0
                    )));
                }
            }
            Root::Cell(c) => {
                self.cell_def(*c)?;
            }
        }
        for proj in path {
            match proj {
                Proj::Index(v) => {
                    self.value_def(*v)?;
                }
                Proj::Field { ty, .. } => self.ty(*ty, "projection field")?,
                Proj::Deref
                | Proj::ConstantIndex { .. }
                | Proj::Subslice { .. }
                | Proj::Downcast { .. } => {}
            }
        }
        Ok(())
    }

    fn is_view_op(&self, v: ValueId) -> bool {
        matches!(
            self.defs.get(v.0 as usize).copied().flatten(),
            Some(DefSite::Op(block, pos))
                if matches!(
                    self.func.blocks[block].plain_ops[pos].kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. }
                )
        )
    }

    fn check_field_access(
        &self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let base_def = self.value_def(base)?;
        if base_def.carrier == Carrier::HostString {
            return Err(Self::err(format!(
                "{what} base v{} has HostString carrier and cannot be field-projected",
                base.0
            )));
        }
        let base_ty = base_def.ty;
        if let Some(descriptor) = self.table.field(base_ty, variant, field) {
            if let Some(v) = value {
                self.expect_type(v, descriptor.ty, what)?;
            }
            return Ok(());
        }
        // `TypeTable::field` does not peel `TypeKind::Pattern`; unwrap any pattern layers first.
        let mut resolved_ty = base_ty;
        for _ in 0..16 {
            let Some(desc) = self.table.get(resolved_ty) else {
                break;
            };
            let TypeKind::Pattern(inner) = desc.kind else {
                break;
            };
            if inner == resolved_ty {
                break;
            }
            resolved_ty = inner;
            if let Some(descriptor) = self.table.field(resolved_ty, variant, field) {
                if let Some(v) = value {
                    self.expect_type(v, descriptor.ty, what)?;
                }
                return Ok(());
            }
        }
        let descriptor = self.table.require(resolved_ty, what)?;
        match &descriptor.kind {
            // Legitimately opaque types have no field descriptors in the type table.
            TypeKind::Opaque
            | TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => Ok(()),
            // Error-tainted coroutines have empty `states` when `coroutine_layout` failed.
            TypeKind::Coroutine(coro) if variant.is_some() && coro.states.is_empty() => Ok(()),
            // `TypeTable::field` only stores one `js.fields` entry (`Index(0)`) for arrays,
            // while JIR-R permits direct element `Field` projections for any `field < length`.
            TypeKind::Array { element, length }
                if variant.is_none() && u64::from(field) < *length =>
            {
                if let Some(v) = value {
                    self.expect_type(v, *element, what)?;
                }
                Ok(())
            }
            // Hand-built test descriptors may omit `js.fields` while still populating the element
            // or upvar lists in `TypeKind`; resolve and validate against those directly.
            TypeKind::Tuple(elements) if variant.is_none() && descriptor.js.fields.is_empty() => {
                if let Some(&elem_ty) = elements.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, elem_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }
                if variant.is_none() && descriptor.js.fields.is_empty() =>
            {
                if let Some(&upvar_ty) = upvars.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, upvar_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Coroutine(coro) if variant.is_none() && descriptor.js.fields.is_empty() => {
                if let Some(&upvar_ty) = coro.upvars.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, upvar_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Pattern(_)
            | TypeKind::Adt { .. }
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. } => Err(Self::err(format!(
                "{what}: v{} of type {:032x} has no field {field} (variant {variant:?})",
                base.0, base_ty.0
            ))),
        }
    }

    fn check_deref_access(
        &self,
        ptr: ValueId,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.value_def(ptr)?.ty;
        match self.table.pointee(ptr_ty) {
            Some(pointee) => {
                if let Some(v) = value {
                    self.expect_type(v, pointee, what)?;
                }
                Ok(())
            }
            None => {
                // Synthetic views (`plan.rs` "Synthetic views"): a `BorrowView`/`RawView` emitted
                // for a projected place read/write when the type table has no reference type to the
                // place carries a non-pointer placeholder type; the pointee type is determined by
                // the `Deref` result or `StoreThrough` value instead.
                if self.is_view_op(ptr) {
                    return Ok(());
                }
                let peeled_ty = self.table.peeled(ptr_ty);
                match self.table.get(peeled_ty).map(|d| &d.kind) {
                    // Opaque/unnormalized pointer types have no pointee descriptor in the table.
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        },
                    ) => Ok(()),
                    _ => Err(Self::err(format!(
                        "{what}: v{} has non-pointer type {:032x}",
                        ptr.0, ptr_ty.0
                    ))),
                }
            }
        }
    }

    fn check_op(&self, block: RBlockId, position: usize, op: &Op) -> Result<(), VerifyError> {
        let mut use_err = None;
        op.kind.for_each_use(|v| {
            if use_err.is_none() {
                if let Err(err) = self
                    .value_def(v)
                    .and_then(|_| self.dominated(v, block, position))
                {
                    use_err = Some(err);
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
        let result = op.result;
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => {
                if let Some(result) = result {
                    self.same_type(*v, result, op_name(&op.kind))?;
                    let from = self.value_def(*v)?.carrier;
                    let to = self.value_def(result)?.carrier;
                    if from != to {
                        return Err(Self::err(format!(
                            "{} reads v{} as {from:?} but writes v{} as {to:?}",
                            op_name(&op.kind),
                            v.0,
                            result.0,
                        )));
                    }
                }
            }
            OpKind::Aggregate { ty, fields, .. } => {
                self.ty(*ty, "aggregate")?;
                if let Some(result) = result {
                    self.expect_type(result, *ty, "aggregate result")?;
                }
                for field in fields {
                    self.value_def(*field)?;
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                self.check_field_access(*base, *variant, *field, result, "field result")?;
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                self.check_field_access(*base, *variant, *field, Some(*v), "field store")?;
            }
            OpKind::CellAlloc(cell) => {
                self.cell_def(*cell)?;
            }
            OpKind::CellLoad(cell) => {
                let def = self.cell_def(*cell)?;
                if let Some(result) = result {
                    self.expect_type(result, def.ty, "cell load")?;
                }
            }
            OpKind::CellStore { cell, v } => {
                let def = self.cell_def(*cell)?;
                self.expect_type(*v, def.ty, "cell store")?;
            }
            OpKind::BorrowView { root, path, .. }
            | OpKind::RawView { root, path, .. }
            | OpKind::Drop { root, path, .. } => self.check_place(root, path)?,
            OpKind::Deref(ptr) => {
                self.check_deref_access(*ptr, result, "deref")?;
            }
            OpKind::StoreThrough { ptr, v } => {
                self.check_deref_access(*ptr, Some(*v), "store through")?;
            }
            OpKind::Binary { op, l, r, ty } => {
                self.check_binary(*op, *l, *r, *ty, result)?;
            }
            OpKind::Unary { v, ty, .. } => {
                self.ty(*ty, "unary operand")?;
                self.expect_type(*v, *ty, "unary operand")?;
            }
            OpKind::Cast { v, from, to, .. } => {
                self.ty(*from, "cast source")?;
                self.ty(*to, "cast target")?;
                self.expect_type(*v, *from, "cast operand")?;
                if let Some(result) = result {
                    self.expect_type(result, *to, "cast result")?;
                }
            }
            OpKind::Call { callee, args, .. } => {
                self.check_call(callee, args, result)?;
            }
            OpKind::Repeat { v, count } => {
                self.check_repeat(*v, *count, result)?;
            }
            OpKind::Discriminant(base) => {
                self.check_discriminant(*base, result)?;
            }
            OpKind::SetDiscriminant { base, variant } => {
                self.check_set_discriminant(*base, *variant)?;
            }
            OpKind::SliceView { ptr, len } => {
                self.check_slice_view(*ptr, *len, result)?;
            }
            OpKind::Intrinsic { types, .. } => {
                for &ty in types {
                    self.ty(ty, "intrinsic type argument")?;
                }
            }
            OpKind::Const(_)
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::Zombie(_)
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => {}
        }
        Ok(())
    }

    fn check_term(&self, block_id: RBlockId, block: &RBlock) -> Result<(), VerifyError> {
        let position = block.plain_ops.len();
        let mut use_err = None;
        block.term.for_each_use(|v| {
            if use_err.is_none() {
                if let Err(err) = self
                    .value_def(v)
                    .and_then(|_| self.dominated(v, block_id, position))
                {
                    use_err = Some(err);
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
        match &block.term {
            RTerm::Goto(target) => self.check_edge(block_id, target.block, &target.args)?,
            RTerm::Invoke { normal, unwind, .. } => {
                self.check_edge(block_id, normal.block, &normal.args)?;
                self.check_edge(block_id, unwind.block, &unwind.args)?;
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                self.ty(*scrut_ty, "switch scrutinee")?;
                self.expect_type(*scrut, *scrut_ty, "switch scrutinee")?;
                let mut seen = BTreeSet::new();
                for case in cases {
                    if !seen.insert(case.value) {
                        return Err(Self::err(format!(
                            "switch in b{} has duplicate case {}",
                            block_id.0, case.value
                        )));
                    }
                    self.check_edge(block_id, case.target.block, &case.target.args)?;
                }
                self.check_edge(block_id, default.block, &default.args)?;
            }
            RTerm::Return(v) => match v {
                Some(v) => self.expect_type(*v, self.func.sig.result, "return")?,
                None => {
                    if !self.table.is_zst(self.func.sig.result) {
                        return Err(Self::err(format!(
                            "b{} returns nothing from a function with a non-zero-sized result",
                            block_id.0
                        )));
                    }
                }
            },
            RTerm::Unreachable | RTerm::Throw(_) => {}
        }
        Ok(())
    }

    /// A rethrow needs an exception on every incoming path. Successful protected
    /// cleanup preserves the current exception; a throwing cleanup replaces it.
    fn check_exception_flow(&self) -> Result<(), VerifyError> {
        if !self.func.has_invoke() {
            return Ok(());
        }
        let mut pending = vec![true; self.func.blocks.len()];
        pending[0] = false;
        loop {
            let mut changed = false;
            for &id in &self.doms.rpo {
                let block = &self.func.blocks[id];
                block.term.for_each_succ(|target| {
                    let caught = matches!(&block.term, RTerm::Invoke { unwind, .. }
                        if unwind.block == target);
                    let incoming = pending[id.0 as usize] || caught;
                    let state = &mut pending[target.0 as usize];
                    if *state && !incoming {
                        *state = false;
                        changed = true;
                    }
                });
            }
            if !changed {
                break;
            }
        }
        for &id in &self.doms.rpo {
            if matches!(self.func.blocks[id].term, RTerm::Throw(None)) && !pending[id.0 as usize] {
                return Err(Self::err(format!(
                    "rethrow in b{} has no pending exception",
                    id.0
                )));
            }
        }
        Ok(())
    }

    /// Forward may-be-moved dataflow: a value moved on any path into a point may not be used at
    /// that point. Also a forward must-be-allocated dataflow for cells.
    fn check_moves_and_cells(&self) -> Result<(), VerifyError> {
        let n = self.func.blocks.len();
        let values = self.func.values.len();
        let cells = self.func.cells.len();
        // Per block: the set of moved values on entry (union over predecessors) and the set of
        // allocated cells on entry (intersection over predecessors; the entry starts empty).
        let mut moved_in: Vec<BitSet> = (0..n).map(|_| BitSet::empty(values)).collect();
        let mut alloc_in: Vec<BitSet> = (0..n).map(|_| BitSet::full(cells)).collect();
        alloc_in[0] = BitSet::empty(cells);

        let mut moved = BitSet::empty(values);
        let mut allocated = BitSet::empty(cells);
        // Iterate to a fixed point over rpo.
        loop {
            let mut changed = false;
            for &block_id in &self.doms.rpo {
                let block_idx = block_id.0 as usize;
                let block = &self.func.blocks[block_id];
                moved.copy_from(&moved_in[block_idx]);
                for param in &block.params {
                    moved.remove(param.0 as usize);
                }
                allocated.copy_from(&alloc_in[block_idx]);
                for op in block.all_ops() {
                    if let OpKind::CellAlloc(cell) = op.kind {
                        allocated.insert(cell.0 as usize);
                    }
                    if let Some(def) = op.result {
                        moved.remove(def.0 as usize);
                    }
                    if let Some(v) = op.kind.moved() {
                        moved.insert(v.0 as usize);
                    }
                }
                for &successor in &self.doms.succs[block_id] {
                    let index = successor.0 as usize;
                    if moved_in[index].union_with(&moved) {
                        changed = true;
                    }
                    if alloc_in[index].intersect_with(&allocated) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for &block_id in &self.doms.rpo {
            let block_idx = block_id.0 as usize;
            let block = &self.func.blocks[block_id];
            moved.copy_from(&moved_in[block_idx]);
            for param in &block.params {
                moved.remove(param.0 as usize);
            }
            allocated.copy_from(&alloc_in[block_idx]);
            for (position, op) in block.all_ops().enumerate() {
                let mut moved_use = None;
                op.kind.for_each_use(|v| {
                    if moved_use.is_none() && moved.contains(v.0 as usize) {
                        moved_use = Some(v);
                    }
                });
                if let Some(v) = moved_use {
                    return Err(Self::err_kind(
                        VerifyErrorKind::UseAfterMove,
                        format!(
                            "v{} is used at op {position} of b{} after being moved",
                            v.0, block_id.0
                        ),
                    ));
                }
                let cell = match &op.kind {
                    OpKind::CellLoad(cell) | OpKind::CellStore { cell, .. } => Some(*cell),
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(cell),
                        ..
                    } => Some(*cell),
                    _ => None,
                };
                if let Some(cell) = cell {
                    if !allocated.contains(cell.0 as usize) {
                        return Err(Self::err(format!(
                            "c{} is used at op {position} of b{} before being allocated on \
                             every path",
                            cell.0, block_id.0
                        )));
                    }
                }
                if let OpKind::CellAlloc(cell) = op.kind {
                    allocated.insert(cell.0 as usize);
                }
                if let Some(def) = op.result {
                    moved.remove(def.0 as usize);
                }
                if let Some(v) = op.kind.moved() {
                    moved.insert(v.0 as usize);
                }
            }
            let mut moved_term_use = None;
            block.term.for_each_use(|v| {
                if moved_term_use.is_none() && moved.contains(v.0 as usize) {
                    moved_term_use = Some(v);
                }
            });
            if let Some(v) = moved_term_use {
                return Err(Self::err_kind(
                    VerifyErrorKind::UseAfterMove,
                    format!(
                        "v{} is used by the terminator of b{} after being moved",
                        v.0, block_id.0
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn op_name(kind: &OpKind) -> &'static str {
    match kind {
        OpKind::Const(_) => "Const",
        OpKind::Copy(_) => "Copy",
        OpKind::Move(_) => "Move",
        OpKind::Aggregate { .. } => "Aggregate",
        OpKind::Repeat { .. } => "Repeat",
        OpKind::Field { .. } => "Field",
        OpKind::SetField { .. } => "SetField",
        OpKind::Discriminant(_) => "Discriminant",
        OpKind::SetDiscriminant { .. } => "SetDiscriminant",
        OpKind::CellAlloc(_) => "CellAlloc",
        OpKind::CellLoad(_) => "CellLoad",
        OpKind::CellStore { .. } => "CellStore",
        OpKind::BorrowView { .. } => "BorrowView",
        OpKind::RawView { .. } => "RawView",
        OpKind::SliceView { .. } => "SliceView",
        OpKind::Deref(_) => "Deref",
        OpKind::StoreThrough { .. } => "StoreThrough",
        OpKind::Binary { .. } => "Binary",
        OpKind::Unary { .. } => "Unary",
        OpKind::Cast { .. } => "Cast",
        OpKind::Call { .. } => "Call",
        OpKind::Intrinsic { .. } => "Intrinsic",
        OpKind::Host { .. } => "Host",
        OpKind::Drop { .. } => "Drop",
        OpKind::Assert { .. } => "Assert",
        OpKind::Zombie(_) => "Zombie",
        OpKind::SpillRead(_) => "SpillRead",
        OpKind::SpillWrite { .. } => "SpillWrite",
    }
}

/// Compact bitset backed by `Vec<u64>` for verifier dataflow analyses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn word_count(bits: usize) -> usize {
        bits.div_ceil(64)
    }

    pub(super) fn empty(bits: usize) -> Self {
        Self {
            words: vec![0; Self::word_count(bits)],
        }
    }

    pub(super) fn full(bits: usize) -> Self {
        let mut words = vec![u64::MAX; Self::word_count(bits)];
        let rem = bits % 64;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Self { words }
    }

    #[inline]
    pub(super) fn contains(&self, bit: usize) -> bool {
        let word = bit / 64;
        self.words
            .get(word)
            .is_some_and(|&w| (w & (1u64 << (bit % 64))) != 0)
    }

    #[inline]
    pub(super) fn insert(&mut self, bit: usize) {
        let word = bit / 64;
        if let Some(slot) = self.words.get_mut(word) {
            *slot |= 1u64 << (bit % 64);
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, bit: usize) {
        let word = bit / 64;
        if let Some(slot) = self.words.get_mut(word) {
            *slot &= !(1u64 << (bit % 64));
        }
    }

    #[inline]
    fn copy_from(&mut self, other: &Self) {
        self.words.clear();
        self.words.extend_from_slice(&other.words);
    }

    /// Sets `self |= other`. Returns whether any bit changed from 0 to 1.
    #[inline]
    pub(super) fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    /// Sets `self &= other`. Returns whether any bit changed from 1 to 0.
    #[inline]
    pub(super) fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst & src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }
}
