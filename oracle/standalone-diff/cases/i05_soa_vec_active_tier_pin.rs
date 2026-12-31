// repr(release-speed): nvec=true
// repr(release-speed): /soa_types=[1-9]\d*/
use std::hint::black_box;

#[derive(Clone, Copy)]
struct Particle {
    x: i32,
    y: i32,
    vx: f64,
    alive: bool,
}

#[inline(never)]
fn step_particles(ps: &mut [Particle], dx: i32) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < ps.len() {
        let prev = ps[i].x;
        ps[i].x = prev.wrapping_add(dx).wrapping_add(i as i32);
        ps[i].y = ps[i].y.wrapping_sub(1);
        ps[i].vx += 0.5;
        if ps[i].x % 2 == 0 {
            ps[i].alive = !ps[i].alive;
        }
        acc = acc
            .wrapping_mul(31)
            .wrapping_add(ps[i].x)
            .wrapping_add(ps[i].y)
            .wrapping_add(ps[i].alive as i32);
        i += 1;
    }
    acc
}

pub fn show() {
    let mut ps: Vec<Particle> = Vec::with_capacity(8);
    for i in 0..black_box(6i32) {
        ps.push(Particle {
            x: i * 3,
            y: 10 - i,
            vx: (i as f64) * 0.25,
            alive: i % 2 == 0,
        });
    }
    let before = ps[2].x;
    let s1 = step_particles(&mut ps, black_box(4));
    let mid = ps[2].x;
    let s2 = step_particles(&mut ps, black_box(-2));
    let popped = ps.pop().unwrap();
    println!(
        "{before} {s1} {mid} {s2} {} {} {} {} {}",
        popped.x,
        popped.y,
        popped.vx.to_bits(),
        popped.alive,
        ps.len()
    );
}
