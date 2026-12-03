//! Standard library floating-point math methods on `f32` and `f64`, backed by
//! `core::intrinsics` which `mires` lowers directly to JS `Math.*`.

use core_crate::intrinsics;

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
        tan_f64(self)
    }

    /// Calculates the Euclidean distance `sqrt(self^2 + other^2)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn hypot(self, other: f64) -> f64 {
        hypot_f64(self, other)
    }

    /// Returns the cube root of a number.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cbrt(self) -> f64 {
        if self == 0.0 || !self.is_finite() {
            return self;
        }
        let neg = self.is_sign_negative();
        let mut ax = self.abs();
        let mut unscale = 1.0_f64;
        if ax < 2.2250738585072014e-308_f64 {
            // Scale subnormals by 2^54 and divide the result by 2^18.
            ax *= 18014398509481984.0_f64;
            unscale = 1.0_f64 / 262144.0_f64;
        }
        let mut y = ax.powf(1.0_f64 / 3.0_f64);
        // Two Newton iterations avoid y^3 overflow up to f64::MAX and reach <1 ULP.
        y = (2.0_f64 * y + ax / (y * y)) / 3.0_f64;
        y = (2.0_f64 * y + ax / (y * y)) / 3.0_f64;
        y *= unscale;
        if neg { -y } else { y }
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
        if self == 0.0 || self.is_nan() {
            return self;
        }
        let ax = self.abs();
        if ax < 1e-5_f64 {
            let x = self;
            return x
                * (1.0_f64
                    + x * (0.5_f64
                        + x * ((1.0_f64 / 6.0_f64)
                            + x * ((1.0_f64 / 24.0_f64) + x * (1.0_f64 / 120.0_f64)))));
        }
        if ax < 0.5_f64 {
            let u = self.exp();
            if u == 1.0_f64 {
                return self;
            }
            return (u - 1.0_f64) * self / u.ln();
        }
        self.exp() - 1.0_f64
    }

    /// Returns `ln(1 + self)` more accurately than if the operations were performed separately.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn ln_1p(self) -> f64 {
        if self == 0.0 || self.is_nan() {
            return self;
        }
        if self < -1.0_f64 {
            return f64::NAN;
        }
        if self == -1.0_f64 {
            return f64::NEG_INFINITY;
        }
        if self.is_infinite() {
            return f64::INFINITY;
        }
        let u = 1.0_f64 + self;
        if u == 1.0_f64 {
            return self;
        }
        if self.abs() < 1e-4_f64 {
            let c = (u - 1.0_f64) - self;
            return u.ln() - c / u;
        }
        if self.abs() < 0.5_f64 {
            return u.ln() * (self / (u - 1.0_f64));
        }
        u.ln()
    }

    /// Computes the arctangent of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan(self) -> f64 {
        // Range-reduced fdlibm/Sun `atan` polynomial on [0, 7/16] (< 1 ULP over all f64).
        const ATAN_HI: [f64; 4] = [
            4.63647609000806093515e-01, // atan(0.5) hi
            7.85398163397448278999e-01, // atan(1.0) hi
            9.82793723247329054082e-01, // atan(1.5) hi
            1.57079632679489655800e+00, // atan(inf) hi
        ];
        const ATAN_LO: [f64; 4] = [
            2.26987774529616870924e-17,
            3.06161699786838301793e-17,
            1.39033110312309984516e-17,
            6.12323399573676603587e-17,
        ];
        const AT: [f64; 11] = [
            3.33333333333329318027e-01,
            -1.99999999998764832476e-01,
            1.42857142725034663711e-01,
            -1.11111104054623557880e-01,
            9.09088713343650656196e-02,
            -7.69187620504482999495e-02,
            6.66107313738753120669e-02,
            -5.83357013379057348645e-02,
            4.97687799461593236017e-02,
            -3.65315727442169155270e-02,
            1.62858201153657823623e-02,
        ];
        if self == 0.0 || self.is_nan() {
            return self;
        }
        let neg = self.is_sign_negative();
        let mut x = self.abs();
        if x.is_infinite() {
            let r = core_crate::f64::consts::FRAC_PI_2;
            return if neg { -r } else { r };
        }
        let id: i32;
        if x < 0.4375_f64 {
            if x < 1.4901161193847656e-8_f64 {
                return self;
            }
            id = -1;
        } else if x < 1.1875_f64 {
            if x < 0.6875_f64 {
                id = 0;
                x = (2.0_f64 * x - 1.0_f64) / (2.0_f64 + x);
            } else {
                id = 1;
                x = (x - 1.0_f64) / (x + 1.0_f64);
            }
        } else if x < 2.4375_f64 {
            id = 2;
            x = (x - 1.5_f64) / (1.0_f64 + 1.5_f64 * x);
        } else {
            id = 3;
            x = -1.0_f64 / x;
        }
        let z = x * x;
        let w = z * z;
        let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
        let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
        let r = if id < 0 {
            x - x * (s1 + s2)
        } else {
            let i = id as usize;
            ATAN_HI[i] - ((x * (s1 + s2) - ATAN_LO[i]) - x)
        };
        if neg { -r } else { r }
    }

    /// Computes the four quadrant arctangent of `self` (`y`) and `other` (`x`) in radians.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atan2(self, other: f64) -> f64 {
        use core_crate::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let y = self;
        let x = other;
        if y.is_nan() || x.is_nan() {
            return f64::NAN;
        }
        let y_neg = y.is_sign_negative();
        let x_neg = x.is_sign_negative();
        if y == 0.0_f64 {
            return if x_neg {
                if y_neg { -PI } else { PI }
            } else {
                y
            };
        }
        if x == 0.0_f64 {
            return if y_neg { -FRAC_PI_2 } else { FRAC_PI_2 };
        }
        if x.is_infinite() {
            if y.is_infinite() {
                let a = if x_neg {
                    3.0_f64 * FRAC_PI_4
                } else {
                    FRAC_PI_4
                };
                return if y_neg { -a } else { a };
            }
            return if x_neg {
                if y_neg { -PI } else { PI }
            } else if y_neg {
                -0.0_f64
            } else {
                0.0_f64
            };
        }
        if y.is_infinite() {
            return if y_neg { -FRAC_PI_2 } else { FRAC_PI_2 };
        }
        let z = (y / x).atan();
        if x > 0.0_f64 {
            z
        } else if y_neg {
            z - PI
        } else {
            z + PI
        }
    }

    /// Computes the arcsine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asin(self) -> f64 {
        if self == 0.0_f64 || self.is_nan() {
            return self;
        }
        let ax = self.abs();
        if ax > 1.0_f64 {
            return f64::NAN;
        }
        let denom = if ax <= 0.5_f64 {
            (1.0_f64 - self * self).sqrt()
        } else {
            ((1.0_f64 - ax) * (1.0_f64 + ax)).sqrt()
        };
        self.atan2(denom)
    }

    /// Computes the arccosine of a number (in radians).
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acos(self) -> f64 {
        if self.is_nan() || self < -1.0_f64 || self > 1.0_f64 {
            return f64::NAN;
        }
        if self == 1.0_f64 {
            return 0.0_f64;
        }
        if self == -1.0_f64 {
            return core_crate::f64::consts::PI;
        }
        2.0_f64 * (1.0_f64 - self).sqrt().atan2((1.0_f64 + self).sqrt())
    }

    /// Hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn sinh(self) -> f64 {
        if self == 0.0_f64 || !self.is_finite() {
            return self;
        }
        let ax = self.abs();
        let r = if ax < 1.0_f64 {
            let t = ax.exp_m1();
            0.5_f64 * (t + t / (t + 1.0_f64))
        } else if ax > 709.78_f64 {
            let h = (ax * 0.5_f64).exp();
            (0.5_f64 * h) * h
        } else {
            0.5_f64 * (ax.exp() - (-ax).exp())
        };
        if self.is_sign_negative() { -r } else { r }
    }

    /// Hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn cosh(self) -> f64 {
        if self.is_nan() {
            return f64::NAN;
        }
        if self.is_infinite() {
            return f64::INFINITY;
        }
        let ax = self.abs();
        if ax > 709.78_f64 {
            let h = (ax * 0.5_f64).exp();
            (0.5_f64 * h) * h
        } else {
            0.5_f64 * (ax.exp() + (-ax).exp())
        }
    }

    /// Hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn tanh(self) -> f64 {
        if self == 0.0_f64 || self.is_nan() {
            return self;
        }
        if self > 22.0_f64 {
            return 1.0_f64;
        }
        if self < -22.0_f64 {
            return -1.0_f64;
        }
        let t = (2.0_f64 * self.abs()).exp_m1();
        let r = t / (t + 2.0_f64);
        if self.is_sign_negative() { -r } else { r }
    }

    /// Inverse hyperbolic sine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn asinh(self) -> f64 {
        if self == 0.0_f64 || !self.is_finite() {
            return self;
        }
        let ax = self.abs();
        let r = if ax > 1e8_f64 {
            ax.ln() + core_crate::f64::consts::LN_2
        } else if ax > 2.0_f64 {
            (2.0_f64 * ax + 1.0_f64 / (ax + (ax * ax + 1.0_f64).sqrt())).ln()
        } else {
            (ax + ax * ax / (1.0_f64 + (1.0_f64 + ax * ax).sqrt())).ln_1p()
        };
        if self.is_sign_negative() { -r } else { r }
    }

    /// Inverse hyperbolic cosine function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn acosh(self) -> f64 {
        if self.is_nan() || self < 1.0_f64 {
            return f64::NAN;
        }
        if self.is_infinite() {
            return f64::INFINITY;
        }
        if self > 1e8_f64 {
            self.ln() + core_crate::f64::consts::LN_2
        } else if self > 2.0_f64 {
            (2.0_f64 * self - 1.0_f64 / (self + (self * self - 1.0_f64).sqrt())).ln()
        } else {
            let t = self - 1.0_f64;
            (t + (2.0_f64 * t + t * t).sqrt()).ln_1p()
        }
    }

    /// Inverse hyperbolic tangent function.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn atanh(self) -> f64 {
        if self == 0.0_f64 || self.is_nan() {
            return self;
        }
        let ax = self.abs();
        if ax > 1.0_f64 {
            return f64::NAN;
        }
        if ax == 1.0_f64 {
            return if self.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let r = 0.5_f64 * (2.0_f64 * ax / (1.0_f64 - ax)).ln_1p();
        if self.is_sign_negative() { -r } else { r }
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

/// Compensated FMA Euclidean distance `sqrt(x^2 + y^2)` (Borges 2020), accurate to
/// `<= 0.51 ULP` across normal, subnormal, near-overflow, and `x ≈ y` inputs.
pub(crate) fn hypot_f64(x: f64, y: f64) -> f64 {
    let ax_raw = x.abs();
    let ay_raw = y.abs();
    if ax_raw.is_infinite() || ay_raw.is_infinite() {
        return f64::INFINITY;
    }
    if ax_raw.is_nan() || ay_raw.is_nan() {
        return f64::NAN;
    }
    let (mut ax, mut ay) = if ax_raw >= ay_raw {
        (ax_raw, ay_raw)
    } else {
        (ay_raw, ax_raw)
    };
    if ay == 0.0 {
        return ax;
    }

    const BIG_THRESH: f64 = f64::from_bits(0x5f30_0000_0000_0000); // 2^500
    const SMALL_THRESH: f64 = f64::from_bits(0x23d0_0000_0000_0000); // 2^-450
    const SCALE_DOWN: f64 = f64::from_bits(0x1a70_0000_0000_0000); // 2^-600
    const SCALE_UP: f64 = f64::from_bits(0x6570_0000_0000_0000); // 2^600
    const TINY_RATIO: f64 = f64::from_bits(0x3e30_0000_0000_0000); // 2^-28

    let unscale = if ax > BIG_THRESH {
        ax *= SCALE_DOWN;
        ay *= SCALE_DOWN;
        SCALE_UP
    } else if ax < SMALL_THRESH {
        ax *= SCALE_UP;
        ay *= SCALE_UP;
        SCALE_DOWN
    } else {
        1.0
    };

    if ay <= ax * TINY_RATIO {
        return ax * unscale;
    }

    let ax2 = ax * ax;
    let ay2 = ay * ay;
    let h = (ax2 + ay2).sqrt();
    let h2 = h * h;
    let e_ax = fma_f64(ax, ax, -ax2);
    let e_ay = fma_f64(ay, ay, -ay2);
    let e_h = fma_f64(h, h, -h2);
    // `ax2 - h2` is exact by Sterbenz's lemma because `0.5 * h^2 <= ax^2 <= h^2`.
    let residual = ((ax2 - h2) + ay2) + ((e_ax - e_h) + e_ay);
    let h_corr = h + residual / (2.0 * h);
    h_corr * unscale
}

/// First 1344 fractional bits of `2 / pi` in big-endian 32-bit words for Payne-Hanek reduction.
const TWO_OVER_PI_WORDS: [u32; 42] = [
    0xa2f9_836e,
    0x4e44_1529,
    0xfc27_57d1,
    0xf534_ddc0,
    0xdb62_9599,
    0x3c43_9041,
    0xfe51_63ab,
    0xdebb_c561,
    0xb724_6e3a,
    0x424d_d2e0,
    0x0649_2eea,
    0x09d1_921c,
    0xfe1d_eb1c,
    0xb129_a73e,
    0xe882_35f5,
    0x2ebb_4484,
    0xe99c_7026,
    0xb45f_7e41,
    0x3991_d639,
    0x8353_39f4,
    0x9c84_5f8b,
    0xbdf9_283b,
    0x1ff8_97ff,
    0xde05_980f,
    0xef2f_118b,
    0x5a0a_6d1f,
    0x6d36_7ecf,
    0x27cb_09b7,
    0x4f46_3f66,
    0x9e5f_ea2d,
    0x7527_bac7,
    0xebe5_f17b,
    0x3d07_39f7,
    0x8a52_92ea,
    0x6bfb_5fb1,
    0x1f8d_5d08,
    0x5603_3046,
    0xfc7b_6bab,
    0xf0cf_bc20,
    0x9af4_361d,
    0xa9e3_9161,
    0x5ee6_1b08,
];

/// Payne-Hanek range reduction for positive `ax >= pi/4`, returning `(quadrant_mod_4, y0, y1)`
/// with `ax = n * (pi/2) + (y0 + y1)` and `|y0 + y1| <= pi/4`.
fn rem_pio2_large(ax: f64) -> (i32, f64, f64) {
    const PIO2_HI: f64 = 1.57079632679489655800e+00; // 0x3ff921fb54442d18
    const PIO2_LO: f64 = 6.12323399573676603587e-17; // 0x3c91a62633145c07

    let u = ax.to_bits();
    let e = ((u >> 52) & 0x7ff) as i32 - 1023;
    let m = (u & ((1u64 << 52) - 1)) | (1u64 << 52);
    let m_lo = m & 0xffff_ffff;
    let m_hi = m >> 32;
    let s = e - 52;
    let k0: usize = if s <= 2 { 0 } else { ((s - 2) / 32) as usize };
    const NWORDS: usize = 9;
    let mut acc = [0u64; NWORDS + 2];
    let mut j = 0usize;
    while j < NWORDS {
        let k = k0 + (NWORDS - 1 - j);
        let w = if k < TWO_OVER_PI_WORDS.len() {
            u64::from(TWO_OVER_PI_WORDS[k])
        } else {
            0
        };
        let p0 = m_lo * w;
        let p1 = m_hi * w;
        acc[j] += p0 & 0xffff_ffff;
        acc[j + 1] += (p0 >> 32) + (p1 & 0xffff_ffff);
        acc[j + 2] += p1 >> 32;
        j += 1;
    }

    let mut limbs = [0u32; NWORDS + 2];
    let mut carry = 0u64;
    let mut i = 0usize;
    while i < limbs.len() {
        let v = acc[i] + carry;
        limbs[i] = v as u32;
        carry = v >> 32;
        i += 1;
    }

    let frac_bits = (32 * (k0 + NWORDS) as i32) - s;
    let get_bit = |limbs: &[u32; NWORDS + 2], pos: i32| -> u32 {
        if pos < 0 {
            return 0;
        }
        let idx = (pos / 32) as usize;
        if idx >= limbs.len() {
            return 0;
        }
        (limbs[idx] >> ((pos % 32) as u32)) & 1
    };

    let mut n = ((get_bit(&limbs, frac_bits + 1) << 1) | get_bit(&limbs, frac_bits)) as i32;
    let mut neg = false;

    let top_limb = (frac_bits / 32) as usize;
    let top_rem = (frac_bits % 32) as u32;
    if top_limb < limbs.len() {
        let mask = if top_rem == 0 {
            0
        } else {
            (1u32 << top_rem) - 1
        };
        limbs[top_limb] &= mask;
        let mut idx = top_limb + 1;
        while idx < limbs.len() {
            limbs[idx] = 0;
            idx += 1;
        }
    }

    if get_bit(&limbs, frac_bits - 1) == 1 {
        n = (n + 1) & 3;
        neg = true;
        let mut c = 1u64;
        let end = if top_limb < limbs.len() {
            top_limb
        } else {
            limbs.len() - 1
        };
        let mut idx = 0usize;
        while idx <= end {
            let mask = if idx == top_limb {
                if top_rem == 0 {
                    0u64
                } else {
                    (1u64 << top_rem) - 1
                }
            } else {
                0xffff_ffffu64
            };
            let v = ((!u64::from(limbs[idx])) & mask) + c;
            limbs[idx] = (v & mask) as u32;
            c = if idx == top_limb {
                if top_rem == 0 { 0 } else { v >> top_rem }
            } else {
                v >> 32
            };
            idx += 1;
        }
    }

    let mut top: i32 = -1;
    let mut idx = if top_limb < limbs.len() {
        top_limb
    } else {
        limbs.len() - 1
    };
    loop {
        if limbs[idx] != 0 {
            top = (idx as i32) * 32 + (31 - limbs[idx].leading_zeros() as i32);
            break;
        }
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    if top < 0 {
        return (n, 0.0, 0.0);
    }

    let extract53 = |hi_bit: i32| -> u64 {
        let mut out = 0u64;
        let mut k = 0i32;
        while k < 53 {
            out = (out << 1) | u64::from(get_bit(&limbs, hi_bit - k));
            k += 1;
        }
        out
    };
    let hi53 = extract53(top);
    let lo53 = extract53(top - 53);
    let mut f_hi = (hi53 as f64) * pow2_f64(top - 52 - frac_bits);
    let mut f_lo = (lo53 as f64) * pow2_f64(top - 105 - frac_bits);
    if neg {
        f_hi = -f_hi;
        f_lo = -f_lo;
    }
    let p_hi = f_hi * PIO2_HI;
    let p_lo = fma_f64(f_hi, PIO2_HI, -p_hi) + f_hi * PIO2_LO + f_lo * PIO2_HI;
    let y0 = p_hi + p_lo;
    let y1 = (p_hi - y0) + p_lo;
    (n, y0, y1)
}

/// fdlibm/Sun `kernel_tan(x, y, iy)` on `[-pi/4, pi/4]` (`iy = 1` for `tan`, `-1` for `-cot`).
fn kernel_tan(mut x: f64, mut y: f64, iy: i32) -> f64 {
    const PIO4: f64 = 7.85398163397448278999e-01;
    const PIO4LO: f64 = 3.06161699786838301793e-17;
    const T: [f64; 13] = [
        3.33333333333334091986e-01,
        1.33333333333201242699e-01,
        5.39682539762260521377e-02,
        2.18694882948595424599e-02,
        8.86323982359930005737e-03,
        3.59207910759131235356e-03,
        1.45620945432529025516e-03,
        5.88041240820264096874e-04,
        2.46463134818469906812e-04,
        7.81794442939557092300e-05,
        7.14072491382608190305e-05,
        -1.85586374855275456654e-05,
        2.59073051863633712884e-05,
    ];

    let hx = x.to_bits();
    let ix = ((hx >> 32) as u32) & 0x7fff_ffff;
    if ix < 0x3e30_0000 {
        // |x| < 2^-28
        if iy == 1 {
            return x;
        }
        let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);
        let v = y - (z - x);
        let a = -1.0 / x;
        let t = f64::from_bits(a.to_bits() & 0xffff_ffff_0000_0000);
        let s = 1.0 + t * z;
        return t + a * (s + t * v);
    }
    if ix >= 0x3fe5_9428 {
        // |x| >= 0.6744: reflect across pi/4 for high precision near pi/4.
        if x < 0.0 {
            x = -x;
            y = -y;
        }
        x = (PIO4 - x) + (PIO4LO - y);
        y = 0.0;
    }
    let z = x * x;
    let w = z * z;
    let r = T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * (T[9] + w * T[11]))));
    let v = z * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * (T[10] + w * T[12])))));
    let s = z * x;
    let r = (y + z * (s * (r + v) + y)) + T[0] * s;
    let w = x + r;
    if ix >= 0x3fe5_9428 {
        let vf = iy as f64;
        let res = vf - 2.0 * (x - (w * w / (w + vf) - r));
        return if (hx >> 63) != 0 { -res } else { res };
    }
    if iy == 1 {
        return w;
    }
    // Extra-precision `-1 / (x + r)` for odd quadrants near `±pi/2`.
    let z = f64::from_bits(w.to_bits() & 0xffff_ffff_0000_0000);
    let v = r - (z - x);
    let a = -1.0 / w;
    let t = f64::from_bits(a.to_bits() & 0xffff_ffff_0000_0000);
    let s = 1.0 + t * z;
    t + a * (s + t * v)
}

/// Accurate `f64::tan` using fdlibm `kernel_tan` with Cody-Waite fast path and
/// Payne-Hanek large-argument range reduction (`<= 1 ULP` across all finite `f64`).
pub(crate) fn tan_f64(x: f64) -> f64 {
    const PIO4: f64 = 7.85398163397448278999e-01;
    const INV_PIO2: f64 = 6.36619772367581382433e-01; // 2 / pi
    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_1T: f64 = 6.07710050650619224932e-11;
    const PIO2_2: f64 = 6.07710050630396597660e-11;
    const PIO2_2T: f64 = 2.02226624879595063154e-21;
    const PIO2_3: f64 = 2.02226624871116645580e-21;
    const PIO2_3T: f64 = 8.47842766036889956997e-32;
    const CW_LIMIT: f64 = 823_549.0; // ~2^19 * (pi/2)

    if x == 0.0 || x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= PIO4 {
        return kernel_tan(x, 0.0, 1);
    }
    let neg = x.is_sign_negative();
    let (n, y0, y1) = if ax < CW_LIMIT {
        let fn_val = (ax * INV_PIO2 + 0.5).floor();
        let n = fn_val as i32;
        let mut t = ax - fn_val * PIO2_1;
        let mut w = fn_val * PIO2_1T;
        let mut r = t - w;
        if r.abs() < ax * pow2_f64(-19) {
            let prev_t = t;
            w = fn_val * PIO2_2;
            t = prev_t - w;
            w = fn_val * PIO2_2T - ((prev_t - t) - w);
            r = t - w;
            if r.abs() < prev_t.abs() * pow2_f64(-19) {
                let prev_t2 = t;
                w = fn_val * PIO2_3;
                t = prev_t2 - w;
                w = fn_val * PIO2_3T - ((prev_t2 - t) - w);
                r = t - w;
            }
        }
        let y0 = r;
        let y1 = (t - y0) - w;
        if y0.abs() < pow2_f64(-35) {
            rem_pio2_large(ax)
        } else {
            (n, y0, y1)
        }
    } else {
        rem_pio2_large(ax)
    };
    let res = kernel_tan(y0, y1, 1 - ((n & 1) << 1));
    if neg { -res } else { res }
}
