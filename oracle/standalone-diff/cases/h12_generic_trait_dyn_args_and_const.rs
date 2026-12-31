use std::fmt::Display;
use std::hint::black_box;

trait Sink<M: ?Sized> {
    fn count(&self) -> u32;
}

struct Counter(u32);

impl<M: ?Sized> Sink<M> for Counter {
    fn count(&self) -> u32 {
        self.0
    }
}

#[inline(never)]
fn call_disp(s: &dyn Sink<dyn Display>) -> u32 {
    s.count()
}

#[inline(never)]
fn call_disp_send(s: &dyn Sink<dyn Display + Send>) -> u32 {
    s.count()
}

#[inline(never)]
fn call_fn_u8(s: &dyn Sink<dyn Fn() -> u8>) -> u32 {
    s.count()
}

#[inline(never)]
fn call_fn_u32(s: &dyn Sink<dyn Fn() -> u32>) -> u32 {
    s.count()
}

trait ReadTag<T: ?Sized> {
    fn read(&self) -> u32;
}

struct ConstProbe;

impl ReadTag<dyn Display> for ConstProbe {
    fn read(&self) -> u32 {
        11
    }
}

impl ReadTag<dyn Display + Send> for ConstProbe {
    fn read(&self) -> u32 {
        12
    }
}

impl ReadTag<dyn Iterator<Item = u8>> for ConstProbe {
    fn read(&self) -> u32 {
        8
    }
}

impl ReadTag<dyn Iterator<Item = u16>> for ConstProbe {
    fn read(&self) -> u32 {
        16
    }
}

const C_DISP: &dyn ReadTag<dyn Display> = &ConstProbe;
const C_DISP_SEND: &dyn ReadTag<dyn Display + Send> = &ConstProbe;
const C_ITER_U8: &dyn ReadTag<dyn Iterator<Item = u8>> = &ConstProbe;
const C_ITER_U16: &dyn ReadTag<dyn Iterator<Item = u16>> = &ConstProbe;

pub fn show() {
    let a = black_box(Counter(7));
    let b = black_box(Counter(11));
    let d1 = call_disp(black_box(&a as &dyn Sink<dyn Display>));
    let d2 = call_disp_send(black_box(&b as &dyn Sink<dyn Display + Send>));
    let f1 = call_fn_u8(black_box(&a as &dyn Sink<dyn Fn() -> u8>));
    let f2 = call_fn_u32(black_box(&b as &dyn Sink<dyn Fn() -> u32>));

    let cp = black_box(ConstProbe);
    let r_auto_dyn = (black_box(&cp as &dyn ReadTag<dyn Display>)).read() * 100
        + (black_box(&cp as &dyn ReadTag<dyn Display + Send>)).read();
    let r_auto_const = black_box(C_DISP).read() * 100 + black_box(C_DISP_SEND).read();
    let r_assoc_dyn = (black_box(&cp as &dyn ReadTag<dyn Iterator<Item = u8>>)).read() * 100
        + (black_box(&cp as &dyn ReadTag<dyn Iterator<Item = u16>>)).read();
    let r_assoc_const = black_box(C_ITER_U8).read() * 100 + black_box(C_ITER_U16).read();

    println!("{d1} {d2} {f1} {f2} {r_auto_dyn} {r_auto_const} {r_assoc_dyn} {r_assoc_const}");
}
