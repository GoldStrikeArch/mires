//! Standard library floating-point math methods on `f32` and `f64`, backed by
//! `core::intrinsics` and direct compiler-lowered ES6 `Math.*` builtins.

use core_crate::intrinsics;

// Compiler-lowered ES6 `Math.*` builtins (lowered directly to `Math.<fn>(...)` by `mires-link`
// with zero runtime shim overhead; never throw on JS numbers).
unsafe extern "C" {
    fn __mires_math_tan(x: f64) -> f64;
    fn __mires_math_atan(x: f64) -> f64;
    fn __mires_math_atan2(y: f64, x: f64) -> f64;
    fn __mires_math_asin(x: f64) -> f64;
    fn __mires_math_acos(x: f64) -> f64;
    fn __mires_math_sinh(x: f64) -> f64;
    fn __mires_math_cosh(x: f64) -> f64;
    fn __mires_math_tanh(x: f64) -> f64;
    fn __mires_math_asinh(x: f64) -> f64;
    fn __mires_math_acosh(x: f64) -> f64;
    fn __mires_math_atanh(x: f64) -> f64;
    fn __mires_math_cbrt(x: f64) -> f64;
    fn __mires_math_expm1(x: f64) -> f64;
    fn __mires_math_log1p(x: f64) -> f64;
    fn __mires_math_hypot(x: f64, y: f64) -> f64;
}

impl f32 {
    /// Returns the largest integer less than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn floor(self) -> f32 {
        intrinsics::floorf32(self)
    }

    /// Returns the smallest integer greater than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ceil(self) -> f32 {
        intrinsics::ceilf32(self)
    }

    /// Returns the nearest integer to `self`, rounding half-way cases away from `0.0`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn round(self) -> f32 {
        intrinsics::roundf32(self)
    }

    /// Returns the nearest integer to `self`, rounding ties to even.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn round_ties_even(self) -> f32 {
        intrinsics::round_ties_even_f32(self)
    }

    /// Returns the integer part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn trunc(self) -> f32 {
        intrinsics::truncf32(self)
    }

    /// Returns the fractional part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn fract(self) -> f32 {
        self - self.trunc()
    }

    /// Fused multiply-add: computes `(self * a) + b` with a single IEEE-754 rounding.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn mul_add(self, a: f32, b: f32) -> f32 {
        fma_f32(self, a, b)
    }

    /// Calculates Euclidean division.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn div_euclid(self, rhs: f32) -> f32 {
        let q = (self / rhs).trunc();
        if self % rhs < 0.0 {
            return if rhs > 0.0 { q - 1.0 } else { q + 1.0 };
        }
        q
    }

    /// Calculates the least nonnegative remainder of `self (mod rhs)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn rem_euclid(self, rhs: f32) -> f32 {
        let r = self % rhs;
        if r < 0.0 { r + rhs.abs() } else { r }
    }

    /// Raises `self` to an integer power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powi(self, n: i32) -> f32 {
        intrinsics::powif32(self, n)
    }

    /// Raises `self` to a floating-point power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powf(self, n: f32) -> f32 {
        intrinsics::powf32(self, n)
    }

    /// Returns the square root of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sqrt(self) -> f32 {
        if self < 0.0 {
            f32::NAN
        } else {
            intrinsics::sqrtf32(self)
        }
    }

    /// Returns `e^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp(self) -> f32 {
        intrinsics::expf32(self)
    }

    /// Returns `2^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp2(self) -> f32 {
        intrinsics::exp2f32(self)
    }

    /// Returns the natural logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln(self) -> f32 {
        intrinsics::logf32(self)
    }

    /// Returns the logarithm of `self` with respect to an arbitrary base.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log(self, base: f32) -> f32 {
        self.ln() / base.ln()
    }

    /// Returns the base-2 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log2(self) -> f32 {
        intrinsics::log2f32(self)
    }

    /// Returns the base-10 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log10(self) -> f32 {
        intrinsics::log10f32(self)
    }

    /// Computes the sine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin(self) -> f32 {
        intrinsics::sinf32(self)
    }

    /// Computes the cosine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cos(self) -> f32 {
        intrinsics::cosf32(self)
    }

    /// Simultaneously computes the sine and cosine of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin_cos(self) -> (f32, f32) {
        (self.sin(), self.cos())
    }

    /// Computes the tangent of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn tan(self) -> f32 {
        (self as f64).tan() as f32
    }

    /// Calculates the Euclidean distance `sqrt(self^2 + other^2)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn hypot(self, other: f32) -> f32 {
        (self as f64).hypot(other as f64) as f32
    }

    /// Returns the cube root of a number.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cbrt(self) -> f32 {
        (self as f64).cbrt() as f32
    }

    /// The positive difference of two numbers (`fdim`).
    #[rustc_allow_incoherent_impl]
    #[deprecated(
        since = "1.10.0",
        note = "you probably meant to use `(self - other).abs()`: this operation is `(self - other).max(0.0)` except that `abs_sub(-0.0, 0.0)` is `0.0` and NaN propagates"
    )]
    #[must_use]
    #[inline]
    pub fn abs_sub(self, other: f32) -> f32 {
        if self <= other { 0.0 } else { self - other }
    }

    /// Returns `e^(self) - 1` in a way that is accurate even if the number is close to zero.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp_m1(self) -> f32 {
        (self as f64).exp_m1() as f32
    }

    /// Returns `ln(1 + self)` more accurately than if the operations were performed separately.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln_1p(self) -> f32 {
        (self as f64).ln_1p() as f32
    }

    /// Computes the arcsine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asin(self) -> f32 {
        (self as f64).asin() as f32
    }

    /// Computes the arccosine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acos(self) -> f32 {
        (self as f64).acos() as f32
    }

    /// Computes the arctangent of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan(self) -> f32 {
        (self as f64).atan() as f32
    }

    /// Computes the four quadrant arctangent of `self` (`y`) and `other` (`x`) in radians.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan2(self, other: f32) -> f32 {
        (self as f64).atan2(other as f64) as f32
    }

    /// Hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sinh(self) -> f32 {
        (self as f64).sinh() as f32
    }

    /// Hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cosh(self) -> f32 {
        (self as f64).cosh() as f32
    }

    /// Hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn tanh(self) -> f32 {
        (self as f64).tanh() as f32
    }

    /// Inverse hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asinh(self) -> f32 {
        (self as f64).asinh() as f32
    }

    /// Inverse hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acosh(self) -> f32 {
        (self as f64).acosh() as f32
    }

    /// Inverse hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atanh(self) -> f32 {
        (self as f64).atanh() as f32
    }
}

impl f64 {
    /// Returns the largest integer less than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn floor(self) -> f64 {
        intrinsics::floorf64(self)
    }

    /// Returns the smallest integer greater than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ceil(self) -> f64 {
        intrinsics::ceilf64(self)
    }

    /// Returns the nearest integer to `self`, rounding half-way cases away from `0.0`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn round(self) -> f64 {
        intrinsics::roundf64(self)
    }

    /// Returns the nearest integer to `self`, rounding ties to even.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn round_ties_even(self) -> f64 {
        intrinsics::round_ties_even_f64(self)
    }

    /// Returns the integer part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn trunc(self) -> f64 {
        intrinsics::truncf64(self)
    }

    /// Returns the fractional part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn fract(self) -> f64 {
        self - self.trunc()
    }

    /// Fused multiply-add: computes `(self * a) + b` with a single IEEE-754 rounding.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn mul_add(self, a: f64, b: f64) -> f64 {
        fma_f64(self, a, b)
    }

    /// Calculates Euclidean division.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn div_euclid(self, rhs: f64) -> f64 {
        let q = (self / rhs).trunc();
        if self % rhs < 0.0 {
            return if rhs > 0.0 { q - 1.0 } else { q + 1.0 };
        }
        q
    }

    /// Calculates the least nonnegative remainder of `self (mod rhs)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn rem_euclid(self, rhs: f64) -> f64 {
        let r = self % rhs;
        if r < 0.0 { r + rhs.abs() } else { r }
    }

    /// Raises `self` to an integer power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powi(self, n: i32) -> f64 {
        intrinsics::powif64(self, n)
    }

    /// Raises `self` to a floating-point power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powf(self, n: f64) -> f64 {
        intrinsics::powf64(self, n)
    }

    /// Returns the square root of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sqrt(self) -> f64 {
        if self < 0.0 {
            f64::NAN
        } else {
            intrinsics::sqrtf64(self)
        }
    }

    /// Returns `e^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp(self) -> f64 {
        intrinsics::expf64(self)
    }

    /// Returns `2^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp2(self) -> f64 {
        intrinsics::exp2f64(self)
    }

    /// Returns the natural logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln(self) -> f64 {
        intrinsics::logf64(self)
    }

    /// Returns the logarithm of `self` with respect to an arbitrary base.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log(self, base: f64) -> f64 {
        self.ln() / base.ln()
    }

    /// Returns the base-2 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log2(self) -> f64 {
        intrinsics::log2f64(self)
    }

    /// Returns the base-10 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log10(self) -> f64 {
        intrinsics::log10f64(self)
    }

    /// Computes the sine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin(self) -> f64 {
        intrinsics::sinf64(self)
    }

    /// Computes the cosine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cos(self) -> f64 {
        intrinsics::cosf64(self)
    }

    /// Simultaneously computes the sine and cosine of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin_cos(self) -> (f64, f64) {
        (self.sin(), self.cos())
    }

    /// Computes the tangent of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn tan(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.tan(x)`.
        unsafe { __mires_math_tan(self) }
    }

    /// Calculates the Euclidean distance `sqrt(self^2 + other^2)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn hypot(self, other: f64) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.hypot(x, y)`.
        unsafe { __mires_math_hypot(self, other) }
    }

    /// Returns the cube root of a number.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cbrt(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.cbrt(x)`.
        unsafe { __mires_math_cbrt(self) }
    }

    /// The positive difference of two numbers (`fdim`).
    #[rustc_allow_incoherent_impl]
    #[deprecated(
        since = "1.10.0",
        note = "you probably meant to use `(self - other).abs()`: this operation is `(self - other).max(0.0)` except that `abs_sub(-0.0, 0.0)` is `0.0` and NaN propagates"
    )]
    #[must_use]
    #[inline]
    pub fn abs_sub(self, other: f64) -> f64 {
        if self <= other { 0.0 } else { self - other }
    }

    /// Returns `e^(self) - 1` in a way that is accurate even if the number is close to zero.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp_m1(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.expm1(x)`.
        unsafe { __mires_math_expm1(self) }
    }

    /// Returns `ln(1 + self)` more accurately than if the operations were performed separately.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln_1p(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.log1p(x)`.
        unsafe { __mires_math_log1p(self) }
    }

    /// Computes the arctangent of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.atan(x)`.
        unsafe { __mires_math_atan(self) }
    }

    /// Computes the four quadrant arctangent of `self` (`y`) and `other` (`x`) in radians.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan2(self, other: f64) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.atan2(y, x)`.
        unsafe { __mires_math_atan2(self, other) }
    }

    /// Computes the arcsine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asin(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.asin(x)`.
        unsafe { __mires_math_asin(self) }
    }

    /// Computes the arccosine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acos(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.acos(x)`.
        unsafe { __mires_math_acos(self) }
    }

    /// Hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sinh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.sinh(x)`.
        unsafe { __mires_math_sinh(self) }
    }

    /// Hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cosh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.cosh(x)`.
        unsafe { __mires_math_cosh(self) }
    }

    /// Hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn tanh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.tanh(x)`.
        unsafe { __mires_math_tanh(self) }
    }

    /// Inverse hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asinh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.asinh(x)`.
        unsafe { __mires_math_asinh(self) }
    }

    /// Inverse hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acosh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.acosh(x)`.
        unsafe { __mires_math_acosh(self) }
    }

    /// Inverse hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atanh(self) -> f64 {
        // SAFETY: Lowered directly to pure ES6 `Math.atanh(x)`.
        unsafe { __mires_math_atanh(self) }
    }
}

#[inline]
const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn normalize_f64(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000); // 2^54
        let sbits = scaled.to_bits();
        let sexp = ((sbits >> 52) & 0x7ff) as i32;
        let norm = f64::from_bits((sbits & 0x800f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        (norm, sexp - 1023 - 54)
    } else {
        let norm = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        (norm, exp_bits - 1023)
    }
}

#[inline]
fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLIT * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLIT * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline]
fn round_to_odd_f64(x: f64, err: f64) -> f64 {
    if err != 0.0 {
        let bits = x.to_bits();
        if (bits & 1) == 0 {
            let adj = if (x > 0.0) == (err > 0.0) {
                bits + 1
            } else {
                bits - 1
            };
            return f64::from_bits(adj);
        }
    }
    x
}

/// Bit-exact IEEE-754 single-precision fused multiply-add `(a * b) + c`.
///
/// Computes the exact 48-bit product in `f64`, adds `c` with Knuth `TwoSum`,
/// and applies Boldo-Melquiond round-to-odd before narrowing to `f32` so no
/// double rounding can occur on normal or subnormal `f32` midpoints.
pub(crate) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    let xy = (a as f64) * (b as f64);
    let z = c as f64;
    let (sum, err) = two_sum_f64(xy, z);
    if !sum.is_finite() || sum == 0.0 {
        return sum as f32;
    }
    round_to_odd_f64(sum, err) as f32
}

/// Bit-exact IEEE-754 double-precision fused multiply-add `(a * b) + c`.
///
/// Uses exponent normalization, Dekker-Veltkamp exact multiplication,
/// Boldo-Melquiond round-to-odd three-term summation, and single-rounded
/// subnormal rescaling — matching hardware FMA bit-for-bit across NaN, ±Inf,
/// ±0.0, subnormals, intermediate overflow, and exact cancellation.
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        if a.is_finite() && b.is_finite() && c.is_infinite() {
            return c;
        }
        return a * b + c;
    }
    if a == 0.0 || b == 0.0 {
        return a * b + c;
    }
    if c == 0.0 {
        return a * b;
    }

    let (a_s, ea) = normalize_f64(a);
    let (b_s, eb) = normalize_f64(b);
    let (c_n, ec) = normalize_f64(c);
    let e_ab = ea + eb;
    let d = ec - e_ab;
    if d >= 58 {
        return c;
    }
    let c_s = if d <= -110 {
        if c_n > 0.0 {
            pow2_f64(-110)
        } else {
            -pow2_f64(-110)
        }
    } else {
        c_n * pow2_f64(d)
    };

    let (p, pe) = two_prod_f64(a_s, b_s);
    let (a1, a2) = two_sum_f64(p, c_s);
    let (b1, b2) = two_sum_f64(pe, a2);
    let br = round_to_odd_f64(b1, b2);
    let (hi, lo) = two_sum_f64(a1, br);
    if hi == 0.0 {
        return 0.0;
    }

    let hi_bits = hi.to_bits();
    let e_hi = ((hi_bits >> 52) & 0x7ff) as i32 - 1023;
    let e_res = e_hi + e_ab;
    if e_res > 1023 {
        return if hi > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if e_res >= -1022 {
        let s1 = e_ab >> 1;
        return (hi * pow2_f64(s1)) * pow2_f64(e_ab - s1);
    }
    if e_res < -1075 {
        return if hi < 0.0 { -0.0 } else { 0.0 };
    }
    if e_res == -1023 {
        // 52-bit subnormal precision: round directly on bit 0 (`2^-1075`) before rescaling.
        let adj = if (hi_bits & 1) != 0 {
            let inc = if lo != 0.0 {
                (hi > 0.0) == (lo > 0.0)
            } else {
                (hi_bits & 2) != 0
            };
            if inc { hi_bits + 1 } else { hi_bits - 1 }
        } else {
            hi_bits
        };
        return (f64::from_bits(adj) * pow2_f64(e_ab + 1022)) * f64::MIN_POSITIVE;
    }
    let hr = round_to_odd_f64(hi, lo);
    (hr * pow2_f64(e_ab + 1022)) * f64::MIN_POSITIVE
}
