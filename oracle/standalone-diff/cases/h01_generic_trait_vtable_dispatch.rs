use std::hint::black_box;

trait Tag<T> {
    fn tag(&self) -> u32;
}

struct Multi(u32);

impl Tag<u8> for Multi {
    fn tag(&self) -> u32 {
        self.0 + 8
    }
}

impl Tag<u16> for Multi {
    fn tag(&self) -> u32 {
        self.0 + 16
    }
}

#[inline(never)]
fn call_u8(x: &dyn Tag<u8>) -> u32 {
    x.tag()
}

#[inline(never)]
fn call_u16(x: &dyn Tag<u16>) -> u32 {
    x.tag()
}

struct Ping(u32);
struct Text(String);

trait Handler<M> {
    fn handle(&self, msg: M) -> u32;
}

struct Router(u32);

impl Handler<Ping> for Router {
    fn handle(&self, msg: Ping) -> u32 {
        self.0 * 10 + msg.0
    }
}

impl Handler<Text> for Router {
    fn handle(&self, msg: Text) -> u32 {
        self.0 * 100 + msg.0.len() as u32
    }
}

#[inline(never)]
fn dispatch_ping(h: &dyn Handler<Ping>, p: Ping) -> u32 {
    h.handle(p)
}

#[inline(never)]
fn dispatch_text(h: &dyn Handler<Text>, t: Text) -> u32 {
    h.handle(t)
}

#[inline(never)]
fn read_as_str(s: &dyn AsRef<str>) -> &str {
    s.as_ref()
}

#[inline(never)]
fn read_as_bytes(s: &dyn AsRef<[u8]>) -> &[u8] {
    s.as_ref()
}

pub fn show() {
    let m = black_box(Multi(100));
    let t8 = call_u8(black_box(&m as &dyn Tag<u8>));
    let t16 = call_u16(black_box(&m as &dyn Tag<u16>));

    let b8: Box<dyn Tag<u8>> = black_box(Box::new(Multi(200)));
    let b16: Box<dyn Tag<u16>> = black_box(Box::new(Multi(200)));

    let router = black_box(Router(3));
    let hp = dispatch_ping(black_box(&router as &dyn Handler<Ping>), Ping(7));
    let ht = dispatch_text(
        black_box(&router as &dyn Handler<Text>),
        Text(String::from("hello")),
    );

    let s = black_box(String::from("abc"));
    let as_s = read_as_str(black_box(&s as &dyn AsRef<str>));
    let as_b = read_as_bytes(black_box(&s as &dyn AsRef<[u8]>));

    println!(
        "{t8} {t16} {} {} {hp} {ht} {as_s} {}",
        b8.tag(),
        b16.tag(),
        as_b.len()
    );
}
