// expect: 1101
// js: m.run_utf16("🪐ö", "")
// repr(release-speed): nstr=true
// repr(release-speed): host_str="whole"

use mires::js_export;

#[inline(never)]
fn pick_nonempty<'a>(a: &'a str, b: &'a str) -> Option<&'a str> {
    if !b.is_empty() {
        Some(b)
    } else if !a.is_empty() {
        Some(a)
    } else {
        None
    }
}

#[inline(never)]
fn flag_bit(s: &str) -> u32 {
    u32::from(!s.is_empty())
}

#[js_export(name = "run_utf16")]
pub fn run_utf16(a: &str, b: &str) -> u32 {
    let chosen = pick_nonempty(a, b).unwrap_or("fallback");
    let fallback = pick_nonempty("", "").unwrap_or("🪐");
    flag_bit(a) * 1000 + flag_bit(chosen) * 100 + flag_bit(b) * 10 + flag_bit(fallback)
}
