//! Unsigned ([`Iv`]) and signed ([`SIv`]) interval arithmetic and switch-target folding helpers.

use std::collections::BTreeSet;

use crate::jir::repr::{BlockTarget, SwitchCase};
use crate::jir::semantic::BinaryOp;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::super::witness::CmpOp;

pub(super) use self::siv::SIv;
pub(super) use self::unsigned::Iv;

/// Private module enforcing the `lo <= hi` invariant on [`Iv`].
mod unsigned {
    /// An inclusive unsigned interval `[lo, hi]` with `lo <= hi` enforced by construction.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Iv {
        lo: u128,
        hi: u128,
    }

    impl Iv {
        pub const fn try_new(lo: u128, hi: u128) -> Option<Self> {
            if lo <= hi {
                Some(Self { lo, hi })
            } else {
                None
            }
        }

        pub const fn point(value: u128) -> Self {
            Self {
                lo: value,
                hi: value,
            }
        }

        pub const fn full(max: u128) -> Self {
            Self { lo: 0, hi: max }
        }

        pub const fn lo(self) -> u128 {
            self.lo
        }

        pub const fn hi(self) -> u128 {
            self.hi
        }

        pub fn join(self, other: Self) -> Self {
            Self {
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
            }
        }

        pub fn clamp_hi(self, cap: u128) -> Self {
            let hi = self.hi.min(cap);
            Self {
                lo: self.lo.min(hi),
                hi,
            }
        }

        pub fn raise_lo(self, floor: u128) -> Self {
            if floor > self.lo && floor <= self.hi {
                Self {
                    lo: floor,
                    hi: self.hi,
                }
            } else {
                self
            }
        }

        pub fn intersect_upper_with_floor(self, sum_lo: u128, sum_hi: u128) -> Self {
            let hi = self.hi.min(sum_hi);
            let lo = self.lo.max(sum_lo).min(hi);
            Self { lo, hi }
        }

        pub fn widen_hi(self, new_hi: u128) -> Self {
            Self {
                lo: self.lo,
                hi: self.hi.max(new_hi),
            }
        }

        pub const fn widen_lo_to_zero(self) -> Self {
            Self { lo: 0, hi: self.hi }
        }

        pub fn widen_lo(self, new_lo: u128) -> Self {
            Self {
                lo: self.lo.min(new_lo),
                hi: self.hi,
            }
        }

        pub fn exclude_endpoint(self, c: u128) -> (Self, bool) {
            let mut lo = self.lo;
            let mut hi = self.hi;
            let mut tightened = false;
            if lo == c && lo < hi {
                lo += 1;
                tightened = true;
            }
            if hi == c && lo < hi {
                hi -= 1;
                tightened = true;
            }
            (Self { lo, hi }, tightened)
        }

        pub fn saturating_sub(self, trim: u128) -> Self {
            Self {
                lo: self.lo.saturating_sub(trim),
                hi: self.hi.saturating_sub(trim),
            }
        }

        pub const fn shr(self, shift: u32) -> Self {
            Self {
                lo: self.lo >> shift,
                hi: self.hi >> shift,
            }
        }
    }
}

/// Private module enforcing the `lo <= hi` invariant on [`SIv`].
mod siv {
    /// An inclusive signed interval `[lo, hi]` with `lo <= hi` enforced by construction.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct SIv {
        lo: i128,
        hi: i128,
    }

    impl SIv {
        pub const fn try_new(lo: i128, hi: i128) -> Option<Self> {
            if lo <= hi {
                Some(Self { lo, hi })
            } else {
                None
            }
        }

        pub const fn point(value: i128) -> Self {
            Self {
                lo: value,
                hi: value,
            }
        }

        pub const fn full(min: i128, max: i128) -> Self {
            Self { lo: min, hi: max }
        }

        pub const fn lo(self) -> i128 {
            self.lo
        }

        pub const fn hi(self) -> i128 {
            self.hi
        }

        pub fn join(self, other: Self) -> Self {
            Self {
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
            }
        }

        pub fn clamp_hi(self, cap: i128) -> Self {
            let hi = self.hi.min(cap);
            Self {
                lo: self.lo.min(hi),
                hi,
            }
        }

        pub fn raise_lo(self, floor: i128) -> Self {
            if floor > self.lo && floor <= self.hi {
                Self {
                    lo: floor,
                    hi: self.hi,
                }
            } else {
                self
            }
        }

        pub fn widen_hi(self, new_hi: i128) -> Self {
            Self {
                lo: self.lo,
                hi: self.hi.max(new_hi),
            }
        }

        pub fn widen_lo(self, new_lo: i128) -> Self {
            Self {
                lo: self.lo.min(new_lo),
                hi: self.hi,
            }
        }

        pub fn exclude_endpoint(self, c: i128) -> (Self, bool) {
            let mut lo = self.lo;
            let mut hi = self.hi;
            let mut tightened = false;
            if lo == c && lo < hi {
                lo += 1;
                tightened = true;
            }
            if hi == c && lo < hi {
                hi -= 1;
                tightened = true;
            }
            (Self { lo, hi }, tightened)
        }
    }
}

/// The `(min, max)` bounds of a two's-complement signed integer of `bits` bits.
pub(super) fn signed_bounds(bits: u32) -> (i128, i128) {
    if bits >= 128 {
        (i128::MIN, i128::MAX)
    } else if bits == 0 {
        (0, 0)
    } else {
        let half = 1i128 << (bits - 1);
        (-half, half - 1)
    }
}

/// Evaluates `cmp_op` over an exact total ordering.
pub(super) const fn eval_cmp_ord(op: CmpOp, ord: std::cmp::Ordering) -> bool {
    match op {
        CmpOp::Eq => ord.is_eq(),
        CmpOp::Ne => ord.is_ne(),
        CmpOp::Lt => ord.is_lt(),
        CmpOp::Le => ord.is_le(),
        CmpOp::Gt => ord.is_gt(),
        CmpOp::Ge => ord.is_ge(),
    }
}

/// Evaluates `cmp_op` when every `(x, y) in [a_lo, a_hi] x [b_lo, b_hi]` yields the same boolean.
pub(super) fn eval_interval_cmp<T: Ord + Copy>(op: CmpOp, a: (T, T), b: (T, T)) -> Option<bool> {
    let (a_lo, a_hi) = a;
    let (b_lo, b_hi) = b;
    match op {
        CmpOp::Lt => {
            if a_hi < b_lo {
                Some(true)
            } else if a_lo >= b_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Le => {
            if a_hi <= b_lo {
                Some(true)
            } else if a_lo > b_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Gt => {
            if a_lo > b_hi {
                Some(true)
            } else if a_hi <= b_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Ge => {
            if a_lo >= b_hi {
                Some(true)
            } else if a_hi < b_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Eq => {
            if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                Some(true)
            } else if a_hi < b_lo || b_hi < a_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Ne => {
            if a_hi < b_lo || b_hi < a_lo {
                Some(true)
            } else if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                Some(false)
            } else {
                None
            }
        }
    }
}

/// The largest value of an unsigned integer of `bits` bits.
pub(super) fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The interval of `l op r` at an unsigned type whose largest value is `max`; anything that
/// could wrap is the full range.
pub(super) fn binary_transfer(op: BinaryOp, l: Iv, r: Iv, max: u128) -> Iv {
    let full = Iv::full(max);
    match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => match l.hi().checked_add(r.hi()) {
            Some(hi) if hi <= max => Iv::try_new(l.lo() + r.lo(), hi).unwrap_or(full),
            _ => full,
        },
        BinaryOp::Sub | BinaryOp::SubUnchecked => {
            if l.lo() >= r.hi() {
                Iv::try_new(l.lo() - r.hi(), l.hi() - r.lo()).unwrap_or(full)
            } else {
                full
            }
        }
        BinaryOp::Mul | BinaryOp::MulUnchecked => match l.hi().checked_mul(r.hi()) {
            Some(hi) if hi <= max => Iv::try_new(l.lo().saturating_mul(r.lo()), hi).unwrap_or(full),
            _ => full,
        },
        BinaryOp::Div => {
            if r.lo() >= 1 {
                Iv::try_new(l.lo() / r.hi(), l.hi() / r.lo()).unwrap_or(full)
            } else {
                full
            }
        }
        BinaryOp::Rem => {
            if r.lo() >= 1 {
                Iv::full((r.hi() - 1).min(l.hi()))
            } else {
                full
            }
        }
        BinaryOp::BitAnd => Iv::full(l.hi().min(r.hi())),
        BinaryOp::BitOr | BinaryOp::BitXor => {
            let cover = l.hi().max(r.hi());
            Iv::full(if cover == 0 {
                0
            } else {
                u128::MAX >> cover.leading_zeros()
            })
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if r.lo() == r.hi() && r.lo() < 128 {
                l.shr(r.lo() as u32)
            } else {
                Iv::full(l.hi())
            }
        }
        _ => full,
    }
}

pub(super) fn bitand_transfer(left: Option<Iv>, right: Option<Iv>, max: u128) -> Iv {
    let left = left.unwrap_or_else(|| Iv::full(max));
    let right = right.unwrap_or_else(|| Iv::full(max));
    Iv::full(left.hi().min(right.hi()))
}

pub(super) const fn flip_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
    }
}

/// Returns `(taken, sample_bits)` iff every unsigned value in `[iv.lo(), iv.hi()]` selects the
/// exact same [`BlockTarget`] (`block` and `args`) in `Switch(cases, default)`.
pub(super) fn unique_unsigned_switch_target(
    iv: Iv,
    bits: u32,
    raw_bytes: u8,
    cases: &[SwitchCase],
    default: &BlockTarget,
) -> Option<(BlockTarget, u128)> {
    let lo = iv.lo();
    let hi = iv.hi();
    if lo == hi {
        let masked = mask_bits(mask(lo, raw_bytes), bits);
        let taken = cases
            .iter()
            .find(|case| mask_bits(mask(case.value, raw_bytes), bits) == masked)
            .map(|case| case.target.clone())
            .unwrap_or_else(|| default.clone());
        return Some((taken, masked));
    }
    let span = hi - lo;
    if span >= cases.len() as u128 {
        // `[lo, hi]` has `span + 1 > cases.len()` distinct values, so `default` is guaranteed
        // reachable; every in-range case must share `default`'s target.
        for case in cases {
            let val = mask_bits(mask(case.value, raw_bytes), bits);
            if val >= lo && val <= hi && &case.target != default {
                return None;
            }
        }
        return Some((default.clone(), mask_bits(mask(lo, raw_bytes), bits)));
    }
    let mut seen: BTreeSet<u128> = BTreeSet::new();
    let mut covered: u128 = 0;
    let mut unique: Option<&BlockTarget> = None;
    for case in cases {
        let val = mask_bits(mask(case.value, raw_bytes), bits);
        if val < lo || val > hi {
            continue;
        }
        match unique {
            None => unique = Some(&case.target),
            Some(prev) if prev == &case.target => {}
            Some(_) => return None,
        }
        if seen.insert(val) {
            covered += 1;
        }
    }
    let default_reachable = span >= covered;
    if default_reachable {
        match unique {
            None => unique = Some(default),
            Some(prev) if prev == default => {}
            Some(_) => return None,
        }
    }
    let taken = unique?.clone();
    Some((taken, mask_bits(mask(lo, raw_bytes), bits)))
}

/// Returns `(taken, sample_bits)` iff every signed value in `[siv.lo(), siv.hi()]` selects the
/// exact same [`BlockTarget`] (`block` and `args`) in `Switch(cases, default)`.
pub(super) fn unique_signed_switch_target(
    siv: SIv,
    bits: u32,
    raw_bytes: u8,
    cases: &[SwitchCase],
    default: &BlockTarget,
) -> Option<(BlockTarget, u128)> {
    let lo = siv.lo();
    let hi = siv.hi();
    if lo == hi {
        let sample = mask(lo as u128, raw_bytes);
        let taken = cases
            .iter()
            .find(|case| mask(case.value, raw_bytes) == sample)
            .map(|case| case.target.clone())
            .unwrap_or_else(|| default.clone());
        return Some((taken, sample));
    }
    let span = hi.abs_diff(lo);
    if span >= cases.len() as u128 {
        for case in cases {
            let raw = mask(case.value, raw_bytes);
            let sval = sign_extend(mask_bits(raw, bits), bits);
            if sval >= lo && sval <= hi && &case.target != default {
                return None;
            }
        }
        return Some((default.clone(), mask(lo as u128, raw_bytes)));
    }
    let mut seen: BTreeSet<u128> = BTreeSet::new();
    let mut covered: u128 = 0;
    let mut unique: Option<&BlockTarget> = None;
    for case in cases {
        let raw = mask(case.value, raw_bytes);
        let sval = sign_extend(mask_bits(raw, bits), bits);
        if sval < lo || sval > hi {
            continue;
        }
        match unique {
            None => unique = Some(&case.target),
            Some(prev) if prev == &case.target => {}
            Some(_) => return None,
        }
        if seen.insert(raw) {
            covered += 1;
        }
    }
    let default_reachable = span >= covered;
    if default_reachable {
        match unique {
            None => unique = Some(default),
            Some(prev) if prev == default => {}
            Some(_) => return None,
        }
    }
    let taken = unique?.clone();
    Some((taken, mask(lo as u128, raw_bytes)))
}
