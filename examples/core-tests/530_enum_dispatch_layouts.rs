//! Distinct payload layouts and repeated field names share a dispatch site.
//! In-place changes to a cloned payload must leave the original untouched.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;

use core::hint::black_box;
use prelude::print_u32;

#[derive(Clone)]
enum Command {
    Clear,
    Move { x: u32, y: u32 },
    Line { x: u32, y: u32 },
    Circle { radius: u32 },
    Rect { x: u32, y: u32 },
    Gray(u32),
    Color(u32, u32, u32),
    Pattern([u32; 2]),
    Turn(u32),
}

#[inline(never)]
fn value(cmd: &Command) -> u32 {
    match cmd {
        Command::Clear => 0,
        Command::Move { x, y } => x + 10 * y,
        Command::Line { x, y } => 10 * x + y,
        Command::Circle { radius } => radius * radius,
        Command::Rect { x, y } => x * y,
        Command::Gray(level) => *level,
        Command::Color(r, g, b) => 100 * r + 10 * g + b,
        Command::Pattern(pair) => 10 * pair[0] + pair[1],
        Command::Turn(degrees) => *degrees,
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let commands = black_box([
        Command::Move { x: 2, y: 5 },
        Command::Color(1, 2, 3),
        Command::Gray(8),
        Command::Pattern([4, 6]),
        Command::Circle { radius: 7 },
        Command::Clear,
        Command::Rect { x: 6, y: 5 },
        Command::Line { x: 2, y: 5 },
        Command::Turn(90),
    ]);
    let mut current = Command::Clear;
    let mut previous = Command::Clear;
    for cmd in &commands {
        core::mem::swap(&mut previous, &mut current);
        *black_box(&mut current) = cmd.clone();
        if let Command::Pattern(pair) = &mut current {
            pair[0] = 9;
        }
        print_u32(value(&previous) * 1000 + value(&current));
    }
    print_u32(value(&commands[3]));
}
