// panic: unwind
// expect-abort

use std::hint::black_box;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct DoubleBomb;

impl Drop for DoubleBomb {
    fn drop(&mut self) {
        println!("in-drop panicking={}", std::thread::panicking());
        let _ = std::io::stdout().flush();
        if black_box(true) {
            panic!("second panic inside drop");
        }
    }
}

pub fn show() {
    std::panic::set_hook(Box::new(|_| {}));
    println!("before-double-panic");
    let _ = std::io::stdout().flush();
    // An escaping panic from Drop during unwind MUST abort even inside catch_unwind!
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _b = DoubleBomb;
        if black_box(true) {
            panic!("first panic");
        }
    }));
    println!("unreachable-after-double-panic");
}
