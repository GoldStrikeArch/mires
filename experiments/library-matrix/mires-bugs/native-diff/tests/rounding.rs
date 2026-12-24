#[derive(Debug, Clone, Copy)]
struct Fp {
    mant: u64,
    exp: i32,
}
fn mask(n: u64) -> u64 {
    if n == 64 {
        u64::MAX
    } else {
        (1 << n) - 1
    }
}
fn half(n: u64) -> u64 {
    if n == 0 {
        0
    } else {
        1 << (n - 1)
    }
}
#[inline]
fn shr(fp: &mut Fp, s: i32) {
    fp.mant = if s == 64 { 0 } else { fp.mant >> s };
    fp.exp += s;
}
#[inline]
fn nearest(fp: &mut Fp, s: i32) -> (bool, bool) {
    let t = fp.mant & mask(s as u64);
    let h = half(s as u64);
    let (a, b) = (t > h, t == h);
    shr(fp, s);
    (a, b)
}
#[inline]
fn tie_even(fp: &mut Fp, above: bool, halfway: bool) {
    let odd = fp.mant & 1 == 1;
    if above || (odd && halfway) {
        fp.mant += 1;
    }
}
#[inline]
fn round(fp: &mut Fp, s: i32) {
    let (a, h) = nearest(fp, s);
    tie_even(fp, a, h);
}
#[inline(never)]
fn drive<F: FnOnce(&mut Fp, i32)>(fp: &mut Fp, s: i32, f: F) {
    f(fp, s)
}
#[test]
fn tie() {
    for m in [
        0x400000000000020u64,
        0x400000000000060,
        0x400000000000021,
        0x4000000000000a0,
    ] {
        let mut fp = Fp { mant: m, exp: -58 };
        drive(&mut fp, 6, round);
        println!("{:x} {}", fp.mant, fp.exp);
        let mut q = Fp { mant: m, exp: 0 };
        round(&mut q, 6);
        println!("{:x}", q.mant);
    }
}

#[test]
fn odd_before_and_after_shift_u32() {
    #[derive(Debug)]
    struct Bits {
        mantissa: u32,
        exponent: u32,
    }

    #[inline]
    fn shift(bits: &mut Bits, k: u32) {
        bits.mantissa >>= k;
        bits.exponent += k;
    }

    #[inline]
    fn bump(bits: &mut Bits) {
        let odd = bits.mantissa & 1 == 1;
        if odd {
            bits.mantissa += 1;
        }
    }

    #[inline]
    fn round(bits: &mut Bits, k: u32) -> bool {
        let low = bits.mantissa & 1 == 1;
        shift(bits, k);
        bump(bits);
        low
    }

    for mantissa in [0x60, 0x20, 0xa1, 7] {
        let mut bits = Bits {
            mantissa,
            exponent: 0,
        };
        let low = round(&mut bits, 5);
        println!("{low} {bits:?}");
    }
}
