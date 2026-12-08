#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use core::f64::consts::TAU;
use num_complex::Complex;
use rustfft::FftPlanner;
use std::hint::black_box;

const FFT_SIZES: [usize; 3] = [
    1024, // Radix-2 (2^10)
    720,  // Mixed-radix (2^4 * 3^2 * 5)
    257,  // Prime-length Bluestein
];

const F1: usize = 3;
const F2: usize = 17;

fn fnv1a_i32(mut h: u32, v: i32) -> u32 {
    for b in v.to_le_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn fnv1a_i64(mut h: u32, v: i64) -> u32 {
    for b in v.to_le_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Asymmetric multi-tone complex harmonic sum whose forward DFT has exact
/// integer components on every bin:
/// - bin `0`: `2N + Ni`
/// - bin `F1`: `3N + 0i`, bin `N - F1`: `N + 0i`
/// - bin `F2`: `0 + 2Ni`, bin `N - F2`: `0 + 4Ni`
/// - all other bins: `0 + 0i`
///
/// Every bin sits at least `0.5` away from half-integer rounding boundaries,
/// guaranteeing bit-exact checksum parity across libm, wasm32, V8, and JSC.
fn build_harmonic_signal(n: usize) -> Vec<Complex<f64>> {
    let nf = n as f64;
    let f1 = F1 as f64;
    let f2 = F2 as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let theta = TAU * (i as f64) / nf;
        let (s1, c1) = (f1 * theta).sin_cos();
        let (s2, c2) = (f2 * theta).sin_cos();
        let re = 2.0 + 4.0 * c1 + 2.0 * s2;
        let im = 1.0 + 6.0 * c2 + 2.0 * s1;
        out.push(Complex::new(re, im));
    }
    out
}

/// Deterministic LCG signal whose samples are exact binary fractions `k / 16.0`,
/// so inverse-FFT reconstruction rounds to exact integers with `0.5` margin.
fn build_lcg_signal(n: usize, seed: u32) -> Vec<Complex<f64>> {
    let mut out = Vec::with_capacity(n);
    let mut state = seed;
    for _ in 0..n {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let re_q = ((state >> 22) as i32) - 512;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let im_q = ((state >> 22) as i32) - 512;
        out.push(Complex::new(f64::from(re_q) / 16.0, f64::from(im_q) / 16.0));
    }
    out
}

pub fn run_once() -> u32 {
    let mut planner = FftPlanner::<f64>::new();
    let mut h: u32 = 0x811c_9dc5;

    for (idx, &n) in black_box(&FFT_SIZES).iter().enumerate() {
        let nf = n as f64;
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);

        // 1. Harmonic multi-tone signal: exact analytical spectrum + round-trip.
        let harm_orig = build_harmonic_signal(n);
        let harm_time_energy: f64 = harm_orig.iter().map(|c| c.norm_sqr()).sum();
        let mut harm_buf = harm_orig.clone();

        fwd.process(&mut harm_buf);

        let harm_freq_energy: f64 = harm_buf.iter().map(|c| c.norm_sqr()).sum::<f64>() / nf;
        assert!(
            (harm_time_energy - harm_freq_energy).abs() < 1e-6,
            "harmonic Parseval mismatch at n={n}"
        );

        for &bin in &[F1, n - F1, F2, n - F2] {
            let mag_q = (harm_buf[bin].norm() * 4.0).round() as i32;
            h = fnv1a_i32(h, mag_q);
        }
        for c in &harm_buf {
            let re_r = c.re.round();
            let im_r = c.im.round();
            assert!(
                (c.re - re_r).abs() < 1e-7 && (c.im - im_r).abs() < 1e-7,
                "harmonic spectral bin drifted from integer at n={n}"
            );
            h = fnv1a_i32(h, re_r as i32);
            h = fnv1a_i32(h, im_r as i32);
        }

        inv.process(&mut harm_buf);
        for (orig, rec) in harm_orig.iter().zip(harm_buf.iter()) {
            let rec_re = rec.re / nf;
            let rec_im = rec.im / nf;
            assert!(
                (rec_re - orig.re).abs() < 1e-9 && (rec_im - orig.im).abs() < 1e-9,
                "harmonic round-trip error exceeded 1e-9 at n={n}"
            );
        }

        // 2. Deterministic LCG dyadic signal: full time-domain reconstruction + Parseval.
        let seed = 0x51a7_2025u32.wrapping_add((idx as u32).wrapping_mul(0x9e37_79b9));
        let lcg_orig = build_lcg_signal(n, seed);
        let lcg_time_energy: f64 = lcg_orig.iter().map(|c| c.norm_sqr()).sum();
        let mut lcg_buf = lcg_orig.clone();

        fwd.process(&mut lcg_buf);

        let lcg_freq_energy: f64 = lcg_buf.iter().map(|c| c.norm_sqr()).sum::<f64>() / nf;
        assert!(
            (lcg_time_energy - lcg_freq_energy).abs() < 1e-6,
            "LCG Parseval mismatch at n={n}"
        );
        let energy_scaled = lcg_freq_energy * 256.0;
        let energy_rounded = energy_scaled.round();
        assert!(
            (energy_scaled - energy_rounded).abs() < 1e-3,
            "LCG Parseval energy drifted from integer at n={n}"
        );
        h = fnv1a_i64(h, energy_rounded as i64);

        inv.process(&mut lcg_buf);
        for (orig, rec) in lcg_orig.iter().zip(lcg_buf.iter()) {
            let rec_re = rec.re / nf;
            let rec_im = rec.im / nf;
            assert!(
                (rec_re - orig.re).abs() < 1e-9 && (rec_im - orig.im).abs() < 1e-9,
                "LCG round-trip error exceeded 1e-9 at n={n}"
            );
            h = fnv1a_i32(h, (rec_re * 16.0).round() as i32);
            h = fnv1a_i32(h, (rec_im * 16.0).round() as i32);
        }
    }

    h
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc: u32 = 0;
    for i in 0..iters {
        acc = acc.wrapping_add(run_once() ^ i);
    }
    black_box(acc)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}
