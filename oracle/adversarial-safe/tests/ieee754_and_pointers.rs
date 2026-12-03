#![forbid(unsafe_code)]

//! Exhaustive Numeric, IEEE-754 Float Intrinsics, Safe Pointer Arithmetic,
//! `slice::sort_by` Address/Indirect-Struct Stability, and Slice Byte-Compare Torture Suite.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::hint::black_box;
use std::ptr;

use mires_oracle_adversarial_safe::{f32_ulp_distance, f64_ulp_distance};

#[test]
fn f64_mul_add_twoprod_overflow_subnormals_signed_zeros_inf_nan() {
    // 1) Dekker/Veltkamp TwoProd: (1 + 2^-52)^2 - rn((1 + 2^-52)^2) == 2^-104
    let a = black_box(1.0_f64 + f64::from_bits(0x3cb0_0000_0000_0000)); // 1 + 2^-52
    let p = black_box(a * a);
    let err = a.mul_add(a, -p);
    assert_eq!(
        err.to_bits(),
        0x3970_0000_0000_0000, // exact 2^-104
        "Dekker TwoProd failed: got {err:e} ({:#018x})",
        err.to_bits()
    );

    // Additional TwoProd pair: (1 + 3*2^-52) * (1 + 5*2^-52) -> exact low error 15 * 2^-104
    let x = black_box(1.0_f64 + 3.0 * f64::from_bits(0x3cb0_0000_0000_0000));
    let y = black_box(1.0_f64 + 5.0 * f64::from_bits(0x3cb0_0000_0000_0000));
    let xy = black_box(x * y);
    let low = x.mul_add(y, -xy);
    assert_eq!(low, 15.0 * f64::from_bits(0x3970_0000_0000_0000));

    // 2) Intermediate overflow cancellation: f64::MAX * 2.0 - f64::MAX == f64::MAX
    assert_eq!(
        black_box(f64::MAX).mul_add(black_box(2.0), black_box(-f64::MAX)),
        f64::MAX
    );
    assert_eq!(
        black_box(-f64::MAX).mul_add(black_box(2.0), black_box(f64::MAX)),
        -f64::MAX
    );
    // Exact last-2-bits-zero large value near f64::MAX so `* 0.75` and `* 0.5` are exact:
    let near_max = f64::from_bits(0x7fef_ffff_ffff_fffc);
    assert_eq!(
        black_box(near_max * 0.75).mul_add(black_box(2.0), black_box(-near_max)),
        near_max * 0.5
    );

    // 3) Subnormals
    let min_sub = black_box(f64::from_bits(1));
    assert_eq!(min_sub.mul_add(black_box(2.0), min_sub).to_bits(), 3);
    assert_eq!(min_sub.mul_add(black_box(0.5), black_box(0.0)).to_bits(), 0);
    // f64::MIN_POSITIVE * 0.5 is exact largest subnormal + 1 ulp = 2^-1023
    let half_min_norm = black_box(f64::MIN_POSITIVE).mul_add(black_box(0.5), min_sub);
    assert_eq!(half_min_norm.to_bits(), (1u64 << 51) + 1);

    // 4) Signed zeros (IEEE-754 roundTiesToEven sign rules)
    assert_eq!(
        black_box(-0.0_f64)
            .mul_add(black_box(0.0), black_box(-0.0))
            .to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        black_box(0.0_f64)
            .mul_add(black_box(0.0), black_box(-0.0))
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        black_box(1.0_f64)
            .mul_add(black_box(-1.0), black_box(1.0))
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        black_box(-1.0_f64)
            .mul_add(black_box(0.0), black_box(-0.0))
            .to_bits(),
        (-0.0_f64).to_bits()
    );

    // 5) Infinities & NaNs
    assert!(
        black_box(f64::INFINITY)
            .mul_add(black_box(0.0), black_box(1.0))
            .is_nan()
    );
    assert!(
        black_box(0.0_f64)
            .mul_add(black_box(f64::NEG_INFINITY), black_box(1.0))
            .is_nan()
    );
    assert!(
        black_box(f64::INFINITY)
            .mul_add(black_box(1.0), black_box(f64::NEG_INFINITY))
            .is_nan()
    );
    assert_eq!(
        black_box(f64::INFINITY).mul_add(black_box(2.0), black_box(f64::INFINITY)),
        f64::INFINITY
    );
    assert_eq!(
        black_box(f64::NEG_INFINITY).mul_add(black_box(2.0), black_box(1.0)),
        f64::NEG_INFINITY
    );
    assert!(
        black_box(f64::NAN)
            .mul_add(black_box(1.0), black_box(2.0))
            .is_nan()
    );
    assert!(
        black_box(1.0_f64)
            .mul_add(black_box(f64::NAN), black_box(2.0))
            .is_nan()
    );
    assert!(
        black_box(1.0_f64)
            .mul_add(black_box(2.0), black_box(f64::NAN))
            .is_nan()
    );
}

#[test]
fn f32_mul_add_twoprod_overflow_subnormals_signed_zeros_inf_nan() {
    // 1) f32 Dekker TwoProd: (1 + 2^-23)^2 - rn((1 + 2^-23)^2) == 2^-46
    let a = black_box(1.0_f32 + f32::from_bits(0x3400_0000)); // 1 + 2^-23
    let p = black_box(a * a);
    let err = a.mul_add(a, -p);
    assert_eq!(
        err.to_bits(),
        0x2880_0000, // exact 2^-46
        "f32 TwoProd failed: got {err:e} ({:#010x})",
        err.to_bits()
    );

    // 2) Intermediate overflow cancellation
    assert_eq!(
        black_box(f32::MAX).mul_add(black_box(2.0), black_box(-f32::MAX)),
        f32::MAX
    );
    assert_eq!(
        black_box(-f32::MAX).mul_add(black_box(2.0), black_box(f32::MAX)),
        -f32::MAX
    );

    // 3) Subnormals & signed zeros
    let min_sub = black_box(f32::from_bits(1));
    assert_eq!(min_sub.mul_add(black_box(2.0), min_sub).to_bits(), 3);
    assert_eq!(
        black_box(-0.0_f32)
            .mul_add(black_box(0.0), black_box(-0.0))
            .to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        black_box(0.0_f32)
            .mul_add(black_box(0.0), black_box(-0.0))
            .to_bits(),
        0.0_f32.to_bits()
    );

    // 4) Infinities & NaNs
    assert!(
        black_box(f32::INFINITY)
            .mul_add(black_box(0.0), black_box(1.0))
            .is_nan()
    );
    assert!(
        black_box(f32::INFINITY)
            .mul_add(black_box(1.0), black_box(f32::NEG_INFINITY))
            .is_nan()
    );
    assert!(
        black_box(f32::NAN)
            .mul_add(black_box(1.0), black_box(2.0))
            .is_nan()
    );
}

#[test]
fn powf_ieee754_special_cases_f64_and_f32() {
    // IEEE-754 / Rust stdlib rules that diverge sharply from JS `Math.pow`!
    assert_eq!(black_box(1.0_f64).powf(black_box(f64::INFINITY)), 1.0);
    assert_eq!(black_box(1.0_f64).powf(black_box(f64::NEG_INFINITY)), 1.0);
    assert_eq!(black_box(1.0_f64).powf(black_box(f64::NAN)), 1.0);
    assert_eq!(black_box(-1.0_f64).powf(black_box(f64::INFINITY)), 1.0);
    assert_eq!(black_box(-1.0_f64).powf(black_box(f64::NEG_INFINITY)), 1.0);
    assert!(black_box(-1.0_f64).powf(black_box(f64::NAN)).is_nan());
    assert_eq!(black_box(f64::NAN).powf(black_box(0.0)), 1.0);
    assert_eq!(black_box(f64::NAN).powf(black_box(-0.0)), 1.0);
    assert_eq!(black_box(f64::INFINITY).powf(black_box(0.0)), 1.0);
    assert_eq!(black_box(f64::NEG_INFINITY).powf(black_box(-0.0)), 1.0);
    assert_eq!(
        black_box(-0.0_f64).powf(black_box(3.0)).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        black_box(-0.0_f64).powf(black_box(2.0)).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(black_box(-0.0_f64).powf(black_box(-3.0)), f64::NEG_INFINITY);
    assert_eq!(black_box(-0.0_f64).powf(black_box(-2.0)), f64::INFINITY);
    assert_eq!(black_box(0.5_f64).powf(black_box(f64::INFINITY)), 0.0);
    assert_eq!(
        black_box(0.5_f64).powf(black_box(f64::NEG_INFINITY)),
        f64::INFINITY
    );
    assert_eq!(black_box(2.0_f64).powf(black_box(f64::NEG_INFINITY)), 0.0);
    assert_eq!(black_box(-2.0_f64).powf(black_box(3.0)), -8.0);
    assert!(black_box(-2.0_f64).powf(black_box(0.5)).is_nan());

    // f32 equivalents
    assert_eq!(black_box(1.0_f32).powf(black_box(f32::INFINITY)), 1.0);
    assert_eq!(black_box(1.0_f32).powf(black_box(f32::NEG_INFINITY)), 1.0);
    assert_eq!(black_box(1.0_f32).powf(black_box(f32::NAN)), 1.0);
    assert_eq!(black_box(-1.0_f32).powf(black_box(f32::INFINITY)), 1.0);
    assert_eq!(black_box(-1.0_f32).powf(black_box(f32::NEG_INFINITY)), 1.0);
    assert!(black_box(-1.0_f32).powf(black_box(f32::NAN)).is_nan());
    assert_eq!(black_box(f32::NAN).powf(black_box(0.0)), 1.0);
    assert_eq!(black_box(f32::NAN).powf(black_box(-0.0)), 1.0);
    assert_eq!(
        black_box(-0.0_f32).powf(black_box(3.0)).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        black_box(-0.0_f32).powf(black_box(2.0)).to_bits(),
        0.0_f32.to_bits()
    );
}

#[test]
fn round_ties_even_preserves_signed_zero_and_bankers_rounding() {
    let f64_cases: &[(f64, f64)] = &[
        (-0.25, -0.0),
        (-0.5, -0.0),
        (-0.75, -1.0),
        (-1.5, -2.0),
        (-2.5, -2.0),
        (-3.5, -4.0),
        (-0.0, -0.0),
        (0.0, 0.0),
        (0.25, 0.0),
        (0.5, 0.0),
        (0.75, 1.0),
        (1.5, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (4503599627370495.5, 4503599627370496.0), // 2^52 - 0.5
        (4503599627370496.0, 4503599627370496.0), // 2^52
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    ];
    for &(input, expected) in f64_cases {
        let got = black_box(input).round_ties_even();
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "f64::round_ties_even({input:?}): got {got:?} ({:#018x}), expected {expected:?} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
    assert!(black_box(f64::NAN).round_ties_even().is_nan());

    let f32_cases: &[(f32, f32)] = &[
        (-0.25, -0.0),
        (-0.5, -0.0),
        (-1.5, -2.0),
        (-2.5, -2.0),
        (0.25, 0.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
        (-0.0, -0.0),
        (0.0, 0.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
    ];
    for &(input, expected) in f32_cases {
        let got = black_box(input).round_ties_even();
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "f32::round_ties_even({input:?}): got {got:?} ({:#010x}), expected {expected:?} ({:#010x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
    assert!(black_box(f32::NAN).round_ties_even().is_nan());
}

#[test]
fn copysign_bit_exact_f64_and_f32() {
    assert_eq!(
        black_box(1.0_f64).copysign(black_box(-0.0)).to_bits(),
        (-1.0_f64).to_bits()
    );
    assert_eq!(
        black_box(-1.0_f64).copysign(black_box(0.0)).to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        black_box(-0.0_f64).copysign(black_box(1.0)).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        black_box(0.0_f64).copysign(black_box(-1.0)).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        black_box(0.0_f64).copysign(black_box(-0.0)).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        black_box(-0.0_f64).copysign(black_box(0.0)).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        black_box(f64::INFINITY).copysign(black_box(-0.0)),
        f64::NEG_INFINITY
    );
    assert_eq!(
        black_box(f64::NEG_INFINITY).copysign(black_box(0.0)),
        f64::INFINITY
    );

    assert_eq!(
        black_box(1.0_f32).copysign(black_box(-0.0)).to_bits(),
        (-1.0_f32).to_bits()
    );
    assert_eq!(
        black_box(-1.0_f32).copysign(black_box(0.0)).to_bits(),
        1.0_f32.to_bits()
    );
    assert_eq!(
        black_box(-0.0_f32).copysign(black_box(1.0)).to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(
        black_box(0.0_f32).copysign(black_box(-1.0)).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        black_box(f32::INFINITY).copysign(black_box(-0.0)),
        f32::NEG_INFINITY
    );
}

#[test]
fn tan_and_hypot_tight_ulp_bounds_near_poles_large_args_and_subnormals() {
    // 1) `f64::tan` near 0, ±π/2, and huge Payne-Hanek arguments (1e10, 1e20, 1e100)
    assert_eq!(black_box(0.0_f64).tan().to_bits(), 0.0_f64.to_bits());
    assert_eq!(black_box(-0.0_f64).tan().to_bits(), (-0.0_f64).to_bits());
    assert!(black_box(f64::INFINITY).tan().is_nan());
    assert!(black_box(f64::NEG_INFINITY).tan().is_nan());
    assert!(black_box(f64::NAN).tan().is_nan());

    let tan_f64_refs: &[(&str, f64, u64, u64)] = &[
        // (name, input, reference_bits, max_ulp)
        (
            "pi/4",
            core::f64::consts::FRAC_PI_4,
            0x3fef_ffff_ffff_ffff,
            2,
        ),
        ("1.0", 1.0, 0x3ff8_eb24_5cbe_e3a5, 2),
        (
            "FRAC_PI_2",
            core::f64::consts::FRAC_PI_2,
            0x434d_0296_7c31_cdb5,
            4,
        ),
        (
            "-FRAC_PI_2",
            -core::f64::consts::FRAC_PI_2,
            0xc34d_0296_7c31_cdb5,
            4,
        ),
        (
            "FRAC_PI_2 - 1ulp",
            f64::from_bits(core::f64::consts::FRAC_PI_2.to_bits() - 1),
            0x4329_153d_9443_ed0b,
            4,
        ),
        (
            "FRAC_PI_2 + 1ulp",
            f64::from_bits(core::f64::consts::FRAC_PI_2.to_bits() + 1),
            0xc336_17a1_5494_767a,
            4,
        ),
        ("1e10", 1e10, 0xbfe1_de00_0f44_3f51, 4),
        ("-1e10", -1e10, 0x3fe1_de00_0f44_3f51, 4),
        ("1e20", 1e20, 0xbfeb_06fb_be99_5395, 4),
        ("1e100", 1e100, 0xbfda_5807_d6f7_6f7e, 4),
        ("-1e100", -1e100, 0x3fda_5807_d6f7_6f7e, 4),
    ];
    for &(name, x, ref_bits, max_ulp) in tan_f64_refs {
        let got = black_box(x).tan();
        let expected = f64::from_bits(ref_bits);
        let ulp = f64_ulp_distance(got, expected);
        assert!(
            ulp <= max_ulp,
            "f64::tan({name}): got {got:?} ({:#018x}), ref {expected:?} ({ref_bits:#018x}), ulp={ulp} > {max_ulp}",
            got.to_bits()
        );
    }

    // Subnormal `tan(x) == x`
    let sub = black_box(f64::from_bits(1));
    assert_eq!(sub.tan().to_bits(), 1);

    // `f32::tan`
    let tan_f32_refs: &[(&str, f32, u32, u32)] = &[
        ("FRAC_PI_2", core::f32::consts::FRAC_PI_2, 0xcbae_8a4a, 4),
        ("1e10", 1e10_f32, 0xbf0e_f000, 4),
        ("1e20", 1e20_f32, 0x3f5e_d890, 4),
    ];
    for &(name, x, ref_bits, max_ulp) in tan_f32_refs {
        let got = black_box(x).tan();
        let expected = f32::from_bits(ref_bits);
        let ulp = f32_ulp_distance(got, expected);
        assert!(
            ulp <= max_ulp,
            "f32::tan({name}): got {got:?} ({:#010x}), ref {expected:?} ({ref_bits:#010x}), ulp={ulp} > {max_ulp}",
            got.to_bits()
        );
    }

    // 2) `f64::hypot` — overflow avoidance, underflow avoidance, x ≈ y, IEEE-754 (±inf, NaN) == +inf
    assert_eq!(black_box(3.0_f64).hypot(black_box(4.0)), 5.0);
    assert_eq!(
        black_box(-0.0_f64).hypot(black_box(-0.0)).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        black_box(f64::INFINITY).hypot(black_box(f64::NAN)),
        f64::INFINITY
    );
    assert_eq!(
        black_box(f64::NAN).hypot(black_box(f64::NEG_INFINITY)),
        f64::INFINITY
    );
    assert!(black_box(1.0_f64).hypot(black_box(f64::NAN)).is_nan());

    // x ≈ y precision
    let h_eq = black_box(1.0_f64).hypot(black_box(1.0));
    assert!(f64_ulp_distance(h_eq, core::f64::consts::SQRT_2) <= 2);
    let h_close = black_box(1.0_f64 + 1e-12).hypot(black_box(1.0));
    let expected_close = ((1.0_f64 + 1e-12) * (1.0_f64 + 1e-12) + 1.0).sqrt();
    assert!(f64_ulp_distance(h_close, expected_close) <= 2);

    // Near f64::MAX — MUST NOT spuriously overflow to infinity!
    let half_max = black_box(f64::MAX / 2.0);
    let h_large = half_max.hypot(half_max);
    assert!(
        h_large.is_finite(),
        "hypot(MAX/2, MAX/2) must not overflow: got {h_large}"
    );
    assert!(f64_ulp_distance(h_large, half_max * core::f64::consts::SQRT_2) <= 2);

    let big = black_box(1e308_f64);
    let h_big = big.hypot(big);
    assert!(
        h_big.is_finite(),
        "hypot(1e308, 1e308) must not overflow: got {h_big}"
    );
    assert!(f64_ulp_distance(h_big, 1e308_f64 * core::f64::consts::SQRT_2) <= 2);

    // Subnormal hypot — MUST NOT spuriously underflow to 0!
    let h_sub_34 = black_box(f64::from_bits(3)).hypot(black_box(f64::from_bits(4)));
    assert_eq!(
        h_sub_34.to_bits(),
        5,
        "hypot(3*min_sub, 4*min_sub) must equal 5*min_sub"
    );

    let tiny = black_box(1e-320_f64);
    let h_tiny = tiny.hypot(tiny);
    assert!(
        h_tiny > 0.0 && h_tiny.is_finite(),
        "subnormal hypot underflowed: {h_tiny}"
    );
    assert!(f64_ulp_distance(h_tiny, tiny * core::f64::consts::SQRT_2) <= 2);

    // `f32::hypot` equivalents
    assert_eq!(
        black_box(f32::INFINITY).hypot(black_box(f32::NAN)),
        f32::INFINITY
    );
    assert_eq!(
        black_box(f32::NAN).hypot(black_box(f32::NEG_INFINITY)),
        f32::INFINITY
    );
    let big32 = black_box(1e38_f32);
    let h_big32 = big32.hypot(big32);
    assert!(h_big32.is_finite());
    assert!(f32_ulp_distance(h_big32, 1e38_f32 * core::f32::consts::SQRT_2) <= 2);
    let h_sub32 = black_box(f32::from_bits(3)).hypot(black_box(f32::from_bits(4)));
    assert_eq!(h_sub32.to_bits(), 5);
}

#[test]
fn safe_pointer_wrapping_arithmetic_without_provenance_and_unsigned_ordering() {
    // 1-byte pointer wraparound: null().wrapping_sub(1) == without_provenance(usize::MAX)
    let null_u8: *const u8 = black_box(ptr::null());
    let wrapped = black_box(null_u8.wrapping_sub(1));
    let max_u8: *const u8 = black_box(ptr::without_provenance(usize::MAX));

    assert!(ptr::eq(wrapped, max_u8));
    assert_eq!(wrapped, max_u8);
    assert_eq!(wrapped as usize, usize::MAX);
    assert_eq!(wrapped.cmp(&null_u8), Ordering::Greater);
    assert_eq!(null_u8.cmp(&wrapped), Ordering::Less);
    assert_eq!(wrapped.cmp(&max_u8), Ordering::Equal);

    // Wraparound back to null via wrapping_add(1)
    let back_to_null = black_box(wrapped.wrapping_add(1));
    assert!(back_to_null.is_null());
    assert!(ptr::eq(back_to_null, null_u8));
    assert_eq!(back_to_null, null_u8);
    assert_eq!(back_to_null as usize, 0);

    // Overshoot past usize::MAX wraps modulo 2^pointer_bits
    let plus_five = black_box(max_u8.wrapping_add(5));
    let four: *const u8 = black_box(ptr::without_provenance(4));
    assert!(ptr::eq(plus_five, four));
    assert_eq!(plus_five as usize, 4);

    // High-bit unsigned ordering (catches signed 32-bit `| 0` comparison bugs on mires32!)
    let hi_bit: *const u8 = black_box(ptr::without_provenance(0x8000_0000));
    let below_hi: *const u8 = black_box(ptr::without_provenance(0x7FFF_FFFF));
    assert_eq!(hi_bit.cmp(&below_hi), Ordering::Greater);
    assert_eq!(below_hi.cmp(&hi_bit), Ordering::Less);
    assert_eq!(hi_bit.cmp(&null_u8), Ordering::Greater);
    assert!(ptr::eq(below_hi.wrapping_add(1), hi_bit));
    assert!(ptr::eq(hi_bit.wrapping_sub(1), below_hi));

    // Multi-byte stride (u32): null::<u32>().wrapping_sub(1) == usize::MAX - 3
    let null_u32: *const u32 = black_box(ptr::null());
    let wrap_u32 = black_box(null_u32.wrapping_sub(1));
    let expected_u32_addr = 0usize.wrapping_sub(core::mem::size_of::<u32>());
    let expected_u32: *const u32 = black_box(ptr::without_provenance(expected_u32_addr));
    assert!(ptr::eq(wrap_u32, expected_u32));
    assert_eq!(wrap_u32 as usize, expected_u32_addr);
    assert_eq!(wrap_u32.cmp(&null_u32), Ordering::Greater);
    assert!(ptr::eq(wrap_u32.wrapping_add(1), null_u32));

    // Signed wrapping_offset
    assert!(ptr::eq(null_u8.wrapping_offset(-1), max_u8));
    assert!(ptr::eq(max_u8.wrapping_offset(1), null_u8));
}

#[test]
fn slice_sort_by_address_capture_and_indirect_structs_in_vec_and_arrays() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct IndirectItem {
        key: i32,
        seq: u32,
        name: String,
        tags: Vec<u16>,
        nested: Option<Box<(u32, String)>>,
    }

    impl IndirectItem {
        fn make(key: i32, seq: u32) -> Self {
            Self {
                key,
                seq,
                name: format!("item-{key}-{seq}"),
                tags: vec![seq as u16, (key & 0xff) as u16],
                nested: if seq % 2 == 0 {
                    Some(Box::new((seq * 10, format!("box-{seq}"))))
                } else {
                    None
                },
            }
        }
    }

    // 1) Sort 64 indirect structs in a Vec with comparator observing pointer addresses.
    let mut items: Vec<IndirectItem> = (0..64u32)
        .map(|i| {
            // Duplicate keys intentionally test stability of `sort_by`!
            let key = ((i.wrapping_mul(37) ^ 19) % 13) as i32 - 6;
            IndirectItem::make(key, i)
        })
        .collect();

    let mut expected = items.clone();
    // Reference sort using standard tuple key `(key, seq)` since `sort_by(|a,b| a.key.cmp(&b.key))` is stable!
    expected.sort_by_key(|it| (it.key, it.seq));

    let observed_addrs = RefCell::new(Vec::<(usize, usize)>::new());
    items.sort_by(|a, b| {
        let pa = a as *const IndirectItem as usize;
        let pb = b as *const IndirectItem as usize;
        assert_ne!(pa, 0, "comparator received null pointer for `a`");
        assert_ne!(pb, 0, "comparator received null pointer for `b`");
        assert!(ptr::eq(a, a));
        assert!(ptr::eq(b, b));
        if a.seq != b.seq {
            assert_ne!(
                pa, pb,
                "distinct elements had identical address during sort_by"
            );
            assert!(!ptr::eq(a, b));
        }
        observed_addrs.borrow_mut().push((pa, pb));
        a.key.cmp(&b.key)
    });

    assert!(!observed_addrs.borrow().is_empty());
    assert_eq!(
        items, expected,
        "Vec<IndirectItem>::sort_by result mismatch"
    );

    // Verify all post-sort element addresses in Vec are non-zero and pairwise distinct.
    let mut vec_addrs = HashSet::new();
    for i in 0..items.len() {
        let addr = &items[i] as *const IndirectItem as usize;
        assert_ne!(addr, 0);
        assert!(vec_addrs.insert(addr), "duplicate address in sorted Vec");
        assert!(ptr::eq(&items[i], &items[i]));
        if i + 1 < items.len() {
            assert!(!ptr::eq(&items[i], &items[i + 1]));
        }
    }

    // 2) Sort indirect structs inside a fixed-size stack array `[IndirectItem; 20]`!
    let mut arr: [IndirectItem; 20] = core::array::from_fn(|i| {
        let key = ((i * 11 + 7) % 7) as i32 - 3;
        IndirectItem::make(key, i as u32)
    });
    let mut arr_expected: Vec<IndirectItem> = arr.to_vec();
    arr_expected.sort_by_key(|it| (it.key, it.seq));

    let mut cmp_count = 0usize;
    arr.sort_by(|a, b| {
        cmp_count += 1;
        let pa = a as *const IndirectItem as usize;
        let pb = b as *const IndirectItem as usize;
        assert_ne!(pa, 0);
        assert_ne!(pb, 0);
        if a.seq != b.seq {
            assert_ne!(pa, pb);
        }
        a.key.cmp(&b.key)
    });
    assert!(cmp_count > 0);
    assert_eq!(
        &arr[..],
        &arr_expected[..],
        "stack array [IndirectItem; 20] sort_by mismatch"
    );

    let mut arr_addrs = HashSet::new();
    for item in &arr {
        let addr = item as *const IndirectItem as usize;
        assert_ne!(addr, 0);
        assert!(
            arr_addrs.insert(addr),
            "duplicate address in sorted stack array"
        );
    }

    // 3) Sub-slice sort_by + sort_unstable_by preserving untouched prefix & suffix!
    let mut sub_vec: Vec<IndirectItem> = (0..30u32)
        .map(|i| IndirectItem::make(30 - i as i32, i))
        .collect();
    let prefix_before = sub_vec[..5].to_vec();
    let suffix_before = sub_vec[25..].to_vec();

    sub_vec[5..25].sort_unstable_by(|a, b| {
        let pa = a as *const IndirectItem as usize;
        let pb = b as *const IndirectItem as usize;
        assert_ne!(pa, 0);
        assert_ne!(pb, 0);
        a.key.cmp(&b.key)
    });
    assert_eq!(&sub_vec[..5], &prefix_before[..]);
    assert_eq!(&sub_vec[25..], &suffix_before[..]);
    for w in sub_vec[5..25].windows(2) {
        assert!(w[0].key <= w[1].key);
    }
}

#[test]
fn slice_equality_and_ordering_floats_signed_bytes_and_multibyte_ints() {
    // 1) `[f64]` & `[f32]`: -0.0 == +0.0, NaN != NaN!
    let neg_zero_f64 = black_box([-0.0_f64, 1.5, -2.5]);
    let pos_zero_f64 = black_box([0.0_f64, 1.5, -2.5]);
    assert_eq!(
        neg_zero_f64[..],
        pos_zero_f64[..],
        "[-0.0] must equal [+0.0]"
    );
    assert_eq!(
        neg_zero_f64[..].partial_cmp(&pos_zero_f64[..]),
        Some(Ordering::Equal)
    );

    let nan_a_f64 = black_box([1.0_f64, f64::NAN, 2.0]);
    let nan_b_f64 = black_box([1.0_f64, f64::NAN, 2.0]);
    assert_ne!(nan_a_f64[..], nan_b_f64[..], "[NaN] must NOT equal [NaN]");
    assert_eq!(nan_a_f64[..].partial_cmp(&nan_b_f64[..]), None);

    let neg_zero_f32 = black_box([-0.0_f32, 3.25]);
    let pos_zero_f32 = black_box([0.0_f32, 3.25]);
    assert_eq!(neg_zero_f32[..], pos_zero_f32[..]);
    assert_eq!(
        neg_zero_f32[..].partial_cmp(&pos_zero_f32[..]),
        Some(Ordering::Equal)
    );

    let nan_a_f32 = black_box([f32::NAN]);
    let nan_b_f32 = black_box([f32::NAN]);
    assert_ne!(nan_a_f32[..], nan_b_f32[..]);
    assert_eq!(nan_a_f32[..].partial_cmp(&nan_b_f32[..]), None);

    // 2) `[i8]` signed comparison (unsigned memcmp gets -1i8 > 0i8 backwards!)
    let neg_i8 = black_box([-1i8]);
    let zero_i8 = black_box([0i8]);
    assert_eq!(neg_i8[..].cmp(&zero_i8[..]), Ordering::Less);
    assert_eq!(zero_i8[..].cmp(&neg_i8[..]), Ordering::Greater);
    assert_eq!(
        black_box([0i8, -128])[..].cmp(&black_box([0i8, 127])[..]),
        Ordering::Less
    );
    assert_eq!(
        black_box([0i8, -1])[..].cmp(&black_box([0i8, 0])[..]),
        Ordering::Less
    );

    let i8_vals = [i8::MIN, -100, -1, 0, 1, 100, i8::MAX];
    for &x in &i8_vals {
        for &y in &i8_vals {
            let sx = black_box([10i8, x, 5]);
            let sy = black_box([10i8, y, 5]);
            assert_eq!(
                sx[..].cmp(&sy[..]),
                x.cmp(&y),
                "failed [i8]::cmp for {x} vs {y}"
            );
            assert_eq!(sx[..] == sy[..], x == y);
        }
    }

    // 3) `[u16]` & `[i16]` endianness + signedness torture
    assert_eq!(
        black_box([0x0100u16])[..].cmp(&black_box([0x00FFu16])[..]),
        Ordering::Greater,
        "little-endian raw memcmp breaks [u16]::cmp"
    );
    assert_eq!(
        black_box([0x0001u16, 0x0100])[..].cmp(&black_box([0x0001u16, 0x00FF])[..]),
        Ordering::Greater
    );
    assert_eq!(
        black_box([-1i16])[..].cmp(&black_box([0i16])[..]),
        Ordering::Less
    );
    assert_eq!(
        black_box([i16::MIN])[..].cmp(&black_box([i16::MAX])[..]),
        Ordering::Less
    );

    // 4) `[u32]`, `[i32]`, `[u64]`, `[i64]` endianness, sign bit, and subslice offset torture
    assert_eq!(
        black_box([0x0001_0000u32])[..].cmp(&black_box([0x0000_FFFFu32])[..]),
        Ordering::Greater
    );
    assert_eq!(
        black_box([0x8000_0000u32])[..].cmp(&black_box([0x7FFF_FFFFu32])[..]),
        Ordering::Greater
    );
    assert_eq!(
        black_box([-1i32])[..].cmp(&black_box([0i32])[..]),
        Ordering::Less
    );
    assert_eq!(
        black_box([i32::MIN])[..].cmp(&black_box([i32::MAX])[..]),
        Ordering::Less
    );
    assert_eq!(
        black_box([0x0000_0001_0000_0000u64])[..].cmp(&black_box([0x0000_0000_FFFF_FFFFu64])[..]),
        Ordering::Greater
    );
    assert_eq!(
        black_box([-1i64])[..].cmp(&black_box([0i64])[..]),
        Ordering::Less
    );

    // Sub-slices at non-zero offsets
    let a = black_box([99u32, 10, 0x0100_0000, 30, 40]);
    let b = black_box([88u32, 77, 10, 0x00FF_FFFF, 30, 40]);
    assert_eq!(a[1..4].cmp(&b[2..5]), Ordering::Greater);
    assert_eq!(a[3..5], b[4..6]);
}
