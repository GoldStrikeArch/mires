// Regression: `host_str_region::is_host_native_intercepted_op` must gate `VecFromEncodeUtf16` and
// `VecExtendEncodeUtf16` on active non-disqualified `NativeVec`, and gate `StrReplace` /
// `StrContains` / `StrSplitOnce` etc. on `&str` / `char` needles. Otherwise a `HostUtf16` caller
// passes a UTF-16 `EncodeUtf16<'_>` or `&str` directly into a `Bytes`-region callee, silently
// mis-decoding UTF-16 code units as UTF-8 bytes (e.g. "café" -> "caf退").

use std::alloc::{alloc, Layout};
use std::hint::black_box;

#[inline(never)]
fn make_raw_u16_vec() -> Vec<u16> {
    let layout = Layout::array::<u16>(2).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u16;
        p.add(0).write(b'o' as u16);
        p.add(1).write(b'k' as u16);
        Vec::from_raw_parts(p, 2, 2)
    }
}

#[inline(never)]
fn lower_and_collect_u16(units: &[u16]) -> Vec<u16> {
    let text = String::from_utf16(units).unwrap();
    text.to_lowercase().encode_utf16().collect()
}

#[inline(never)]
fn lower_and_extend_u16(units: &[u16]) -> Vec<u16> {
    let text = String::from_utf16(units).unwrap();
    let mut out = make_raw_u16_vec();
    out.push(b':' as u16);
    out.extend(text.to_lowercase().encode_utf16());
    out
}

#[inline(never)]
fn closure_pattern_ops(units: &[u16]) -> (String, bool, Option<(String, String)>) {
    let text = String::from_utf16(units).unwrap().to_lowercase();
    let replaced = text.replace(|c: char| c == 'é' || c == 'ß', "*");
    let has_diaeresis = text.contains(|c: char| c == 'ï');
    let split = text
        .split_once(|c: char| c == 'é')
        .map(|(a, b)| (a.to_string(), b.to_string()));
    (replaced, has_diaeresis, split)
}

pub fn show() {
    let src: Vec<u16> = black_box("CAFÉ NAÏVE DÉJÀ ÉTÉ STRAßE MAß 🦀")
        .encode_utf16()
        .collect();
    let collected = lower_and_collect_u16(black_box(&src));
    let extended = lower_and_extend_u16(black_box(&src));
    let (replaced, has_diaeresis, split) = closure_pattern_ops(black_box(&src));
    println!(
        "{}|{}|{}|{}|{}|{:?}",
        collected.len(),
        String::from_utf16_lossy(&collected),
        String::from_utf16_lossy(&extended),
        replaced,
        has_diaeresis,
        split,
    );
}
