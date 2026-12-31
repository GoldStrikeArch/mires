// repr(release-speed): nvec=true
// repr(release-speed): soa_types=0

use std::cell::Cell;
use std::hint::black_box;

thread_local! {
    static DROPS: Cell<u32> = const { Cell::new(0) };
}

struct Particle {
    x: i32,
    y: i32,
    vx: f64,
    alive: bool,
}

impl Drop for Particle {
    fn drop(&mut self) {
        DROPS.with(|d| d.set(d.get() + 1));
    }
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
    DROPS.with(|d| d.set(0));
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
    mutate_ref(&mut ps[2], black_box(9));
    let r_after = inspect_ref(&ps[2]);
    let popped = ps.pop().unwrap();
    let pop_vals = (popped.x, popped.y, popped.vx.to_bits());
    drop(popped);
    let d1 = DROPS.with(Cell::get);
    let len_after = ps.len();
    drop(ps);
    let d2 = DROPS.with(Cell::get);
    println!("{r_before} {r_after} {pop_vals:?} {len_after} {d1} {d2}");
}
