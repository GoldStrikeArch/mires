// Compiler bug (MIRES-ECO-007): jsc-link overflows its stack when optimizing rustfft in
// release-size and release-speed profiles (`fatal runtime error: stack overflow, aborting`).
// Verified 100% passing in dev profile; gated on `cfg(debug_assertions)` until fixed.
#![cfg(debug_assertions)]

use rustfft::{num_complex::Complex, FftPlanner};

#[test]
fn fft_roundtrip_and_parseval_across_radix_sizes() {
    let mut planner = FftPlanner::<f64>::new();

    for &n in &[16usize, 37, 60, 64] {
        let orig: Vec<Complex<f64>> = (0..n)
            .map(|i| {
                let t = (i as f64) / (n as f64);
                let re = (2.0 * core::f64::consts::PI * 3.0 * t).cos()
                    + 0.5 * (2.0 * core::f64::consts::PI * 7.0 * t).sin();
                let im = (2.0 * core::f64::consts::PI * 2.0 * t).sin() * 0.25;
                Complex::new(re, im)
            })
            .collect();

        let time_energy: f64 = orig.iter().map(|c| c.norm_sqr()).sum();

        let mut buf = orig.clone();
        let fwd = planner.plan_fft_forward(n);
        fwd.process(&mut buf);

        let freq_energy: f64 = buf.iter().map(|c| c.norm_sqr()).sum::<f64>() / (n as f64);
        assert!(
            (time_energy - freq_energy).abs() < 1e-9,
            "n={n}: time={time_energy} freq={freq_energy}"
        );

        let inv = planner.plan_fft_inverse(n);
        inv.process(&mut buf);
        for (a, b) in orig.iter().zip(buf.iter()) {
            let scaled = *b / (n as f64);
            assert!(
                (a - scaled).norm() < 1e-9,
                "n={n}: mismatch {a} vs {scaled}"
            );
        }
    }
}

#[test]
fn fft_sine_peak_bin_detection() {
    let n = 64usize;
    let freq_bin = 5usize;
    let mut buf: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            let phase = 2.0 * core::f64::consts::PI * (freq_bin as f64) * (i as f64) / (n as f64);
            Complex::new(phase.cos(), phase.sin())
        })
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut buf);

    for (k, val) in buf.iter().enumerate() {
        let expected = if k == freq_bin { n as f64 } else { 0.0 };
        assert!(
            (val.norm() - expected).abs() < 1e-9,
            "bin {k}: {}",
            val.norm()
        );
    }
}
