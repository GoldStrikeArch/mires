//! Self-contained, renumber-safe witnesses ([`ClosedWitness`]) verified against [`TypeTable`].

use crate::jir::repr::RBlockId;
use crate::jir::semantic::TypeId;
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::{
    CmpOp, ConstArithOp, IntBytes, RecordedWitnessError, ScalarBits, Witness, WitnessFailure,
    WitnessFaultTarget,
};

/// Self-contained, renumber-safe witness whose validity depends only on [`TypeTable`] (and its own
/// recorded case table), never on surviving [`Func`] block or value IDs.
///
/// Passes that renumber or compact blocks/values internally (such as `dce` and `gvn`) may only
/// emit [`ClosedWitness`] entries, making renumber-unsafe witness recording a compile-time error.
#[derive(Clone, Debug, Eq, PartialEq)]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match WitnessFailure and diagnostic spellings for constant/branch folds"
)]
pub enum ClosedWitness {
    /// A comparison of two integer/bool constants was folded to a boolean constant.
    ConstFold {
        op: CmpOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: bool,
    },
    /// A pure wrapping integer binary arithmetic op of two constants was folded to a scalar
    /// constant.
    ConstArithFold {
        op: ConstArithOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: ScalarBits,
    },
    /// A `Switch` on a known scrutinee took one edge.
    BranchFold {
        scrut: u128,
        bytes: IntBytes,
        cases: Vec<(u128, RBlockId)>,
        default: RBlockId,
        taken: RBlockId,
    },
}

impl ClosedWitness {
    /// Checks this renumber-safe witness's claim against `table` alone (no [`Func`] required).
    pub fn check(&self, table: &TypeTable) -> Result<(), WitnessFailure> {
        match self {
            Self::ConstFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_fold(*op, *ty, *l, *r, *result, table),
            Self::ConstArithFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_arith_fold(*op, *ty, *l, *r, *result, table),
            Self::BranchFold {
                scrut,
                bytes,
                cases,
                default,
                taken,
            } => check_branch_fold(*scrut, *bytes, cases, *default, *taken),
        }
    }
}

/// Checks every renumber-safe [`ClosedWitness`] against `table` alone.
pub fn check_closed(
    witnesses: &[ClosedWitness],
    table: &TypeTable,
) -> Result<(), RecordedWitnessError> {
    for witness in witnesses {
        witness.check(table).map_err(|cause| RecordedWitnessError {
            witness: Box::new(Witness::Closed(witness.clone())),
            cause,
        })?;
    }
    Ok(())
}

/// Falsifies renumber-safe [`ClosedWitness`] entries matching `target` for transactional fallback
/// tests.
pub(crate) fn corrupt_closed(witnesses: &mut [ClosedWitness], target: WitnessFaultTarget) {
    if !target.general {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            ClosedWitness::ConstFold { result, .. } => {
                *result = !*result;
            }
            ClosedWitness::ConstArithFold { result, .. } => {
                result.bits ^= 1;
            }
            ClosedWitness::BranchFold { taken, .. } => {
                *taken = RBlockId(u32::MAX);
            }
        }
    }
}

/// `ConstFold`: directly evaluates the folded integer/bool comparison.
fn check_const_fold(
    op: CmpOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: bool,
    table: &TypeTable,
) -> Result<(), WitnessFailure> {
    let ordering = if let Some((signed, bits)) = table.int_info(ty) {
        let (ml, mr) = (mask_bits(l.bits, bits), mask_bits(r.bits, bits));
        if signed {
            sign_extend(ml, bits).cmp(&sign_extend(mr, bits))
        } else {
            ml.cmp(&mr)
        }
    } else if matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    ) {
        (mask(l.bits, l.bytes.as_u8()) != 0).cmp(&(mask(r.bits, r.bytes.as_u8()) != 0))
    } else {
        return Err(WitnessFailure::ConstFold("unsupported operand type"));
    };
    let computed = match op {
        CmpOp::Eq => ordering.is_eq(),
        CmpOp::Ne => ordering.is_ne(),
        CmpOp::Lt => ordering.is_lt(),
        CmpOp::Le => ordering.is_le(),
        CmpOp::Gt => ordering.is_gt(),
        CmpOp::Ge => ordering.is_ge(),
    };
    (computed == result)
        .then_some(())
        .ok_or(WitnessFailure::ConstFold("comparison result mismatch"))
}

/// `ConstArithFold`: directly evaluates a folded pure wrapping integer binary op.
fn check_const_arith_fold(
    op: ConstArithOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: ScalarBits,
    table: &TypeTable,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::ConstArithFold(msg));
    let (signed, bits) = table
        .int_info(ty)
        .ok_or(WitnessFailure::ConstArithFold("unsupported operand type"))?;
    let out_bytes = IntBytes::from_bits(bits)
        .ok_or(WitnessFailure::ConstArithFold("unsupported integer width"))?;
    let (ml, mr) = (mask_bits(l.bits, bits), mask_bits(r.bits, bits));
    let out_bits = match op {
        ConstArithOp::Add => mask_bits(ml.wrapping_add(mr), bits),
        ConstArithOp::Sub => mask_bits(ml.wrapping_sub(mr), bits),
        ConstArithOp::Mul => mask_bits(ml.wrapping_mul(mr), bits),
        ConstArithOp::BitAnd => mask_bits(ml & mr, bits),
        ConstArithOp::BitOr => mask_bits(ml | mr, bits),
        ConstArithOp::BitXor => mask_bits(ml ^ mr, bits),
        ConstArithOp::Shl | ConstArithOp::Shr => {
            let shift = (mask(r.bits, r.bytes.as_u8()) as u32) & (bits - 1);
            match op {
                ConstArithOp::Shl => mask_bits(ml.wrapping_shl(shift), bits),
                _ if signed => mask_bits((sign_extend(ml, bits) >> shift) as u128, bits),
                _ => mask_bits(ml >> shift, bits),
            }
        }
        ConstArithOp::Div | ConstArithOp::Rem => {
            let is_div = matches!(op, ConstArithOp::Div);
            if signed {
                let (sl, sr) = (sign_extend(ml, bits), sign_extend(mr, bits));
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                req(
                    sr != 0 && !(sl == min && sr == -1),
                    "trapping signed div/rem",
                )?;
                mask_bits((if is_div { sl / sr } else { sl % sr }) as u128, bits)
            } else {
                req(mr != 0, "unsigned div/rem by zero")?;
                mask_bits(if is_div { ml / mr } else { ml % mr }, bits)
            }
        }
    };
    let computed = ScalarBits {
        bits: out_bits,
        bytes: out_bytes,
    };
    req(computed == result, "arithmetic result mismatch")
}

/// `BranchFold`: re-runs case selection over the recorded scrutinee and case table.
fn check_branch_fold(
    scrut: u128,
    bytes: IntBytes,
    cases: &[(u128, RBlockId)],
    default: RBlockId,
    taken: RBlockId,
) -> Result<(), WitnessFailure> {
    let raw_bytes = bytes.as_u8();
    let value = mask(scrut, raw_bytes);
    let selected = cases
        .iter()
        .find(|(case, _)| mask(*case, raw_bytes) == value)
        .map_or(default, |(_, target)| *target);
    (selected == taken)
        .then_some(())
        .ok_or(WitnessFailure::BranchFoldMismatch {
            selected,
            claimed: taken,
        })
}
