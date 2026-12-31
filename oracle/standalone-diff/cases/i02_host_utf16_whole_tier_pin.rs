// expect: 🪐ö::п!|6|2|true|11|6|true
// js: m.run_utf16("🪐ö", "п")
// repr(release-speed): nstr=true
// repr(release-speed): host_str="whole"

use mires::js_export;

#[inline(never)]
fn push_tag(mut s: String, suffix: &str) -> String {
    s.push_str("::");
    s.push_str(suffix);
    if s.contains("ö") {
        s.push('!');
    }
    s
}

#[inline(never)]
fn push_usize_dec(out: &mut String, mut n: usize) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

#[js_export(name = "run_utf16")]
pub fn run_utf16(a: String, b: String) -> String {
    let snap = a.clone();
    let combined = push_tag(a, &b);
    let mut out = combined.clone();
    out.push('|');
    push_usize_dec(&mut out, snap.len());
    out.push('|');
    push_usize_dec(&mut out, snap.chars().count());
    out.push('|');
    out.push_str(if snap.starts_with("🪐") {
        "true"
    } else {
        "false"
    });
    out.push('|');
    push_usize_dec(&mut out, combined.len());
    out.push('|');
    push_usize_dec(&mut out, combined.chars().count());
    out.push('|');
    out.push_str(if snap < combined { "true" } else { "false" });
    out
}
