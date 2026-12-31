// repr(release-speed): nvec=true
// repr(release-speed): soa_types=0

use std::hint::black_box;

#[derive(Clone, Copy)]
struct Particle {
    x: i32,
    y: i32,
    vx: f64,
    alive: bool,
}

#[inline(never)]
fn inspect_ref(p: &Particle) -> i32 {
    p.x.wrapping_mul(7)
        .wrapping_add(p.y)
        .wrapping_add(p.alive as i32)
}

#[inline(never)]
fn mutate_ref(p: &mut Particle, dx: i32) {
    p.x = p.x.wrapping_add(dx);
    p.y = p.y.wrapping_sub(1);
    p.vx += 0.5;
    p.alive = !p.alive;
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
    let r_before = inspect_ref(&ps[2]);
    let same_ptr = std::ptr::eq(&ps[2], &ps[2]);
    mutate_ref(&mut ps[2], black_box(9));
    let r_after = inspect_ref(&ps[2]);
    let popped = ps.pop().unwrap();
    println!(
        "{r_before} {same_ptr} {r_after} {} {} {} {}",
        popped.x,
        popped.y,
        popped.vx.to_bits(),
        ps.len()
    );
}
