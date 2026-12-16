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
    pub const fn floor(self) -> f32 {
        intrinsics::floor(self)
    }

    /// Returns the smallest integer greater than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn ceil(self) -> f32 {
        intrinsics::ceil(self)
    }

    /// Returns the nearest integer to `self`, rounding half-way cases away from `0.0`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn round(self) -> f32 {
        intrinsics::round(self)
    }

    /// Returns the nearest integer to `self`, rounding ties to even.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn round_ties_even(self) -> f32 {
        intrinsics::round_ties_even(self)
    }

    /// Returns the integer part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn trunc(self) -> f32 {
        intrinsics::trunc(self)
    }

    /// Returns the fractional part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn fract(self) -> f32 {
        self - self.trunc()
    }

    /// Fused multiply-add: computes `(self * a) + b` with a single IEEE-754 rounding.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn mul_add(self, a: f32, b: f32) -> f32 {
        intrinsics::fma(self, a, b)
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
        intrinsics::powi(self, n)
    }

    /// Raises `self` to a floating-point power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powf(self, n: f32) -> f32 {
        intrinsics::powf(self, n)
    }

    /// Returns the square root of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sqrt(self) -> f32 {
        if self < 0.0 {
            f32::NAN
        } else {
            intrinsics::sqrt(self)
        }
    }

    /// Returns `e^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp(self) -> f32 {
        intrinsics::exp(self)
    }

    /// Returns `2^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp2(self) -> f32 {
        intrinsics::exp2(self)
    }

    /// Returns the natural logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln(self) -> f32 {
        intrinsics::log(self)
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
        intrinsics::log2(self)
    }

    /// Returns the base-10 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log10(self) -> f32 {
        intrinsics::log10(self)
    }

    /// Computes the sine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin(self) -> f32 {
        intrinsics::sin(self)
    }

    /// Computes the cosine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cos(self) -> f32 {
        intrinsics::cos(self)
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
    pub const fn floor(self) -> f64 {
        intrinsics::floor(self)
    }

    /// Returns the smallest integer greater than or equal to `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn ceil(self) -> f64 {
        intrinsics::ceil(self)
    }

    /// Returns the nearest integer to `self`, rounding half-way cases away from `0.0`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn round(self) -> f64 {
        intrinsics::round(self)
    }

    /// Returns the nearest integer to `self`, rounding ties to even.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn round_ties_even(self) -> f64 {
        intrinsics::round_ties_even(self)
    }

    /// Returns the integer part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn trunc(self) -> f64 {
        intrinsics::trunc(self)
    }

    /// Returns the fractional part of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn fract(self) -> f64 {
        self - self.trunc()
    }

    /// Fused multiply-add: computes `(self * a) + b` with a single IEEE-754 rounding.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub const fn mul_add(self, a: f64, b: f64) -> f64 {
        intrinsics::fma(self, a, b)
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
        intrinsics::powi(self, n)
    }

    /// Raises `self` to a floating-point power.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn powf(self, n: f64) -> f64 {
        intrinsics::powf(self, n)
    }

    /// Returns the square root of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sqrt(self) -> f64 {
        if self < 0.0 {
            f64::NAN
        } else {
            intrinsics::sqrt(self)
        }
    }

    /// Returns `e^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp(self) -> f64 {
        intrinsics::exp(self)
    }

    /// Returns `2^(self)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn exp2(self) -> f64 {
        intrinsics::exp2(self)
    }

    /// Returns the natural logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln(self) -> f64 {
        intrinsics::log(self)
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
        intrinsics::log2(self)
    }

    /// Returns the base-10 logarithm of `self`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn log10(self) -> f64 {
        intrinsics::log10(self)
    }

    /// Computes the sine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sin(self) -> f64 {
        intrinsics::sin(self)
    }

    /// Computes the cosine of `self` (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cos(self) -> f64 {
        intrinsics::cos(self)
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
