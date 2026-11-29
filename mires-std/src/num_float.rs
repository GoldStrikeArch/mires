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

    /// Fused multiply-add: computes `(self * a) + b`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn mul_add(self, a: f32, b: f32) -> f32 {
        intrinsics::fmaf32(self, a, b)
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
        if r < 0.0 {
            r + rhs.abs()
        } else {
            r
        }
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
        self.sin() / self.cos()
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
        if self <= other {
            0.0
        } else {
            self - other
        }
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

    /// Fused multiply-add: computes `(self * a) + b`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn mul_add(self, a: f64, b: f64) -> f64 {
        intrinsics::fmaf64(self, a, b)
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
        if r < 0.0 {
            r + rhs.abs()
        } else {
            r
        }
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
        self.sin() / self.cos()
    }

    /// Calculates the Euclidean distance `sqrt(self^2 + other^2)`.
    #[rustc_allow_incoherent_impl]
    #[must_use]
    #[inline]
    pub fn hypot(self, other: f64) -> f64 {
        let x = self.abs();
        let y = other.abs();
        if x.is_infinite() || y.is_infinite() {
            return f64::INFINITY;
        }
        if x.is_nan() || y.is_nan() {
            return f64::NAN;
        }
        let (hi, lo) = if x >= y { (x, y) } else { (y, x) };
        if hi == 0.0 {
            return 0.0;
        }
        let r = lo / hi;
        hi * (1.0 + r * r).sqrt()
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
        if neg {
            -y
        } else {
            y
        }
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
        if self <= other {
            0.0
        } else {
            self - other
        }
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
        if neg {
            -r
        } else {
            r
        }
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
                if y_neg {
                    -PI
                } else {
                    PI
                }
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
                if y_neg {
                    -PI
                } else {
                    PI
                }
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
        if self.is_sign_negative() {
            -r
        } else {
            r
        }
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
        if self.is_sign_negative() {
            -r
        } else {
            r
        }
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
        if self.is_sign_negative() {
            -r
        } else {
            r
        }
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
        if self.is_sign_negative() {
            -r
        } else {
            r
        }
    }
}
