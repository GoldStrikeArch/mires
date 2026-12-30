use std::hint::black_box;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

trait Action {
    fn from_rc(self: Rc<Self>, k: u32) -> u32;
    fn from_arc(self: Arc<Self>, k: u32) -> u32;
    fn from_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u32;
    fn from_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u32;
    fn from_box(self: Box<Self>, k: u32) -> u32;
}

struct Acc {
    base: u32,
    label: String,
}

impl Action for Acc {
    fn from_rc(self: Rc<Self>, k: u32) -> u32 {
        self.base + k + self.label.len() as u32
    }
    fn from_arc(self: Arc<Self>, k: u32) -> u32 {
        self.base * 2 + k + self.label.len() as u32
    }
    fn from_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u32 {
        self.base * 3 + k + self.label.len() as u32
    }
    fn from_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u32 {
        self.base * 4 + k + self.label.len() as u32
    }
    fn from_box(self: Box<Self>, k: u32) -> u32 {
        self.base * 5 + k + self.label.len() as u32
    }
}

struct UnitAct;

impl Action for UnitAct {
    fn from_rc(self: Rc<Self>, k: u32) -> u32 {
        k + 10
    }
    fn from_arc(self: Arc<Self>, k: u32) -> u32 {
        k + 20
    }
    fn from_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u32 {
        k + 30
    }
    fn from_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u32 {
        k + 40
    }
    fn from_box(self: Box<Self>, k: u32) -> u32 {
        k + 50
    }
}

#[inline(never)]
fn run_rc(a: Rc<dyn Action>, k: u32) -> u32 {
    a.from_rc(k)
}

#[inline(never)]
fn run_arc(a: Arc<dyn Action>, k: u32) -> u32 {
    a.from_arc(k)
}

#[inline(never)]
fn run_pin_rc(a: Pin<Rc<dyn Action>>, k: u32) -> u32 {
    a.from_pin_rc(k)
}

#[inline(never)]
fn run_pin_arc(a: Pin<Arc<dyn Action>>, k: u32) -> u32 {
    a.from_pin_arc(k)
}

#[inline(never)]
fn run_box(a: Box<dyn Action>, k: u32) -> u32 {
    a.from_box(k)
}

pub fn show() {
    let mk_acc = || Acc {
        base: black_box(10),
        label: String::from("ok"),
    };

    let rc_obs: Rc<dyn Action> = Rc::new(mk_acc());
    let rc_clone = Rc::clone(&rc_obs);
    let cnt = Rc::strong_count(&rc_obs);
    let r1 = run_rc(black_box(rc_obs), 1);
    let r1b = run_rc(black_box(rc_clone), 2);

    let a1 = run_arc(black_box(Arc::new(mk_acc()) as Arc<dyn Action>), 3);
    let pr1 = run_pin_rc(black_box(Rc::pin(mk_acc()) as Pin<Rc<dyn Action>>), 4);
    let pa1 = run_pin_arc(black_box(Arc::pin(mk_acc()) as Pin<Arc<dyn Action>>), 5);
    let b1 = run_box(black_box(Box::new(mk_acc()) as Box<dyn Action>), 6);

    let ur = run_rc(black_box(Rc::new(UnitAct) as Rc<dyn Action>), 1);
    let ua = run_arc(black_box(Arc::new(UnitAct) as Arc<dyn Action>), 2);
    let upr = run_pin_rc(black_box(Rc::pin(UnitAct) as Pin<Rc<dyn Action>>), 3);
    let upa = run_pin_arc(black_box(Arc::pin(UnitAct) as Pin<Arc<dyn Action>>), 4);
    let ub = run_box(black_box(Box::new(UnitAct) as Box<dyn Action>), 5);

    println!("{cnt} {r1} {r1b} {a1} {pr1} {pa1} {b1} {ur} {ua} {upr} {upa} {ub}");
}
