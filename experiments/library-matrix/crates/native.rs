//! Native counterpart of the per-process sample in measure.mjs.
use std::hint::black_box;
use std::time::{Duration, Instant};

pub fn measure(run: impl Fn(u32) -> u32) {
    let size = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("size");
    let call = || black_box(run(black_box(size)));
    let result = call();
    for _ in 0..3 {
        assert_eq!(call(), result, "unstable warmup result");
    }

    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < 5 || start.elapsed() < Duration::from_secs(1) {
        let begin = Instant::now();
        let value = call();
        times.push(begin.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(value, result, "unstable measured result");
    }
    let ms = median(&mut times);
    println!("{{\"result\":{result},\"ms\":{ms}}}");
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    if times.len() % 2 == 0 {
        (times[mid - 1] + times[mid]) / 2.0
    } else {
        times[mid]
    }
}

#[test]
fn median_handles_odd_and_even_counts() {
    assert_eq!(median(&mut [2.0, 1.0, 99.0]), 2.0);
    assert_eq!(median(&mut [4.0, 1.0, 2.0, 99.0]), 3.0);
}
