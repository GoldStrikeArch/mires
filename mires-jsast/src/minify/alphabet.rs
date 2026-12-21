//! Little-endian identifier alphabet and zero-allocation short-name allocators for locals and
//! link-time items.

use std::collections::BTreeSet;

use crate::jsast;
use crate::str_table::StrSet;

use super::locals::{Collect, FLAG_CATCH, FLAG_DECLARED};

/// Globals the emitted JavaScript reads. A generated name is never one of these.
///
/// The same list as `names.rs::RESERVED`, for the same reason and one step further along: a local
/// named `Math` would shadow the real one. In practice the allocator cannot reach a name this long
/// (three characters need more than 3445 distinct locals in one function), so this is insurance,
/// not a working rule.
///
/// `__rt` is the runtime shim under either module mode: a global the host defines in a script, the
/// imported namespace in an ES module. Shadowing it would break the same calls either way.
pub(super) const GLOBALS: &[&str] = &[
    "__rt",
    "Array",
    "ArrayBuffer",
    "BigInt",
    "BigInt64Array",
    "BigUint64Array",
    "Boolean",
    "CompressionStream",
    "DataView",
    "DecompressionStream",
    "Error",
    "Float32Array",
    "Float64Array",
    "Infinity",
    "Int16Array",
    "Int32Array",
    "Int8Array",
    "Map",
    "Math",
    "NaN",
    "Number",
    "Object",
    "Set",
    "String",
    "Symbol",
    "Uint16Array",
    "Uint32Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "WeakMap",
    "WeakSet",
    "arguments",
    "console",
    "eval",
    "globalThis",
    "undefined",
];

/// The prefix a binding imported from the DOM runtime carries: `_$insert`, `_$template`.
///
/// No generated name ever starts with it, so however many locals a function has, none of them can
/// shadow an imported binding. A prefix rather than a list of names, because which bindings exist
/// is the DOM runtime's ABI and not this backend's business.
pub(super) const IMPORT_PREFIX: &str = "_$";

/// The prefix `mires-link`'s minified inline runtime prelude claims for its module-scope helpers
/// (`$_a`, `$_b`, ...). Reserving it keeps large programs (>4,000 minified items) from colliding
/// with inline runtime declarations prepended after item minification.
pub(super) const RUNTIME_INLINE_PREFIX: &str = "$_";

/// Characters that may start a generated *local* name. js_of_ocaml's 54, minus `$`.
pub(super) const LOCAL_FIRST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
/// Characters that may continue any generated name. js_of_ocaml's 64.
pub(super) const REST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";

/// Encodes the `n`th name over `(first, rest)` into `buf`, little-endian: the last character
/// varies fastest, so a low `n` is a short name. Handing the low numbers to the frequent names is
/// the whole of the strategy.
///
/// A direct port of js_of_ocaml's `Var_printer.Alphabet.to_string`.
pub(super) fn nth_name_into<'a>(
    first: &str,
    rest: &str,
    n: usize,
    buf: &'a mut [u8; 16],
) -> &'a str {
    let (first, rest) = (first.as_bytes(), rest.as_bytes());
    // How many characters `n` needs: one, plus one per whole `rest.len()` beyond the first block.
    let mut size = 1;
    let mut x = n;
    while x >= first.len() {
        x = (x - first.len()) / rest.len();
        size += 1;
    }

    let mut x = n;
    for i in (1..size).rev() {
        x -= first.len();
        buf[i] = rest[x % rest.len()];
        x /= rest.len();
    }
    buf[0] = first[x];
    std::str::from_utf8(&buf[..size]).expect("the alphabets are ASCII")
}

#[cfg(test)]
pub(super) fn nth_name(first: &str, rest: &str, n: usize) -> String {
    let mut buf = [0u8; 16];
    nth_name_into(first, rest, n, &mut buf).to_owned()
}

/// Hands out the shortest name not yet used and not in an exclusion set.
#[cfg(test)]
pub(super) struct Names<'a> {
    first: &'static str,
    rest: &'static str,
    /// Prepended to every name, which is how the item pass claims the `$` namespace.
    prefix: &'static str,
    next: usize,
    excluded: &'a BTreeSet<String>,
}

#[cfg(test)]
impl<'a> Names<'a> {
    /// Names for locals and labels: `a`, `b`, ..., never starting with `$`.
    pub(super) fn locals(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: LOCAL_FIRST,
            rest: REST,
            prefix: "",
            next: 0,
            excluded,
        }
    }

    /// Names for items: `$a`, `$b`, ..., which no local can ever be.
    pub(super) fn items(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: REST,
            rest: REST,
            prefix: "$",
            next: 0,
            excluded,
        }
    }

    pub(super) fn take(&mut self) -> String {
        let mut buf = [0u8; 16];
        loop {
            let suffix = nth_name_into(self.first, self.rest, self.next, &mut buf);
            self.next += 1;
            let name = format!("{}{suffix}", self.prefix);
            if jsast::is_reserved(&name)
                || name.starts_with(IMPORT_PREFIX)
                || name.starts_with(RUNTIME_INLINE_PREFIX)
                || self.excluded.contains(&name)
            {
                continue;
            }
            return name;
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct ShortName {
    buf: [u8; 16],
    len: u8,
}

impl ShortName {
    #[inline]
    fn from_single(byte: u8) -> Self {
        let mut buf = [0u8; 16];
        buf[0] = byte;
        Self { buf, len: 1 }
    }

    #[inline]
    fn from_pair(b0: u8, b1: u8) -> Self {
        let mut buf = [0u8; 16];
        buf[0] = b0;
        buf[1] = b1;
        Self { buf, len: 2 }
    }

    #[inline]
    fn from_ascii(s: &str) -> Self {
        let bytes = s.as_bytes();
        let mut buf = [0u8; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        Self {
            buf,
            len: bytes.len() as u8,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(super) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).expect("the alphabets are ASCII")
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct ShortItemName {
    buf: [u8; 17],
    len: u8,
}

impl ShortItemName {
    #[inline]
    pub(super) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).expect("the alphabets are ASCII")
    }
}

#[inline]
const fn local_first_index(b: u8) -> Option<u8> {
    match b {
        b'a'..=b'z' => Some(b - b'a'),
        b'A'..=b'Z' => Some(26 + (b - b'A')),
        b'_' => Some(52),
        _ => None,
    }
}

#[inline]
const fn rest_index(b: u8) -> Option<u8> {
    match b {
        b'a'..=b'z' => Some(b - b'a'),
        b'A'..=b'Z' => Some(26 + (b - b'A')),
        b'0'..=b'9' => Some(52 + (b - b'0')),
        b'_' => Some(62),
        b'$' => Some(63),
        _ => None,
    }
}

const LOCAL_FIRST_LEN: usize = 53;
const REST_LEN: usize = 64;
const LOCAL_2CHAR_END: usize = LOCAL_FIRST_LEN + LOCAL_FIRST_LEN * REST_LEN; // 3445
const ALL_1CHAR_MASK: u64 = (1u64 << LOCAL_FIRST_LEN) - 1;

/// Hands out the next available item name (`$a`, `$b`, ...) without heap allocations.
pub(super) fn next_item_name_fast(next: &mut usize, kept_dollar: &StrSet<'_>) -> ShortItemName {
    const TWO_CHAR_END: usize = REST_LEN + REST_LEN * REST_LEN; // 4160
    const THREE_CHAR_END: usize = TWO_CHAR_END + REST_LEN * REST_LEN * REST_LEN; // 266304
    let rest = REST.as_bytes();
    let has_kept = !kept_dollar.is_empty();
    let mut buf = [0u8; 17];
    buf[0] = b'$';
    loop {
        let n = *next;
        *next += 1;
        let total_len = if n < REST_LEN {
            buf[1] = rest[n];
            2
        } else if n < TWO_CHAR_END {
            let k = n - REST_LEN;
            buf[1] = rest[k >> 6];
            buf[2] = rest[k & 63];
            3
        } else if n < THREE_CHAR_END {
            let k = n - TWO_CHAR_END;
            buf[1] = rest[k >> 12];
            buf[2] = rest[(k >> 6) & 63];
            buf[3] = rest[k & 63];
            4
        } else {
            let mut suffix_buf = [0u8; 16];
            let suffix = nth_name_into(REST, REST, n, &mut suffix_buf);
            let len = 1 + suffix.len();
            buf[1..len].copy_from_slice(suffix.as_bytes());
            len
        };
        // `$`-prefixed names are never JS reserved words and never start with `_$`.
        // Only `$_` (`RUNTIME_INLINE_PREFIX`) and `$`-prefixed names in `kept_dollar` are skipped.
        if buf[1] == b'_' {
            continue;
        }
        if has_kept {
            let candidate =
                std::str::from_utf8(&buf[..total_len]).expect("the alphabets are ASCII");
            if kept_dollar.contains(candidate) {
                continue;
            }
        }
        return ShortItemName {
            buf,
            len: total_len as u8,
        };
    }
}

/// Fast local/label short-name allocator: bitmask for 1-char names (`a.._`), shift+mask for
/// 2-char names (`aa.._$`), and lazy `BTreeSet` fallback only when a function exceeds 3,441 locals.
pub(super) struct LocalNameGen<'a> {
    next: usize,
    available_1char: u64,
    excluded_2char: Vec<u16>,
    excluded_3plus: Option<BTreeSet<&'a str>>,
}

impl<'a> LocalNameGen<'a> {
    pub(super) fn unrestricted() -> Self {
        Self {
            next: 0,
            available_1char: ALL_1CHAR_MASK,
            excluded_2char: Vec::new(),
            excluded_3plus: Some(BTreeSet::new()),
        }
    }

    pub(super) fn from_collect(collect: &Collect<'a>, own: Option<&'a str>) -> Self {
        let mut excluded_1char = 0u64;
        let mut excluded_2char = Vec::new();
        let mut record = |name: &str| match name.as_bytes() {
            [b0] => {
                if let Some(i0) = local_first_index(*b0) {
                    excluded_1char |= 1u64 << i0;
                }
            }
            [b0, b1] => {
                if let (Some(i0), Some(i1)) = (local_first_index(*b0), rest_index(*b1)) {
                    excluded_2char.push(u16::from(i0) * 64 + u16::from(i1));
                }
            }
            _ => {}
        };
        if let Some(own) = own {
            record(own);
        }
        for entry in collect.idents.entries() {
            if (entry.value.flags & FLAG_DECLARED) == 0 || (entry.value.flags & FLAG_CATCH) != 0 {
                record(entry.key);
            }
        }
        if excluded_2char.len() > 1 {
            excluded_2char.sort_unstable();
            excluded_2char.dedup();
        }
        Self {
            next: 0,
            available_1char: (!excluded_1char) & ALL_1CHAR_MASK,
            excluded_2char,
            excluded_3plus: None,
        }
    }

    #[inline]
    pub(super) fn next_name(
        &mut self,
        collect: Option<&Collect<'a>>,
        own: Option<&'a str>,
    ) -> ShortName {
        let first = LOCAL_FIRST.as_bytes();
        let rest = REST.as_bytes();
        if self.next < LOCAL_FIRST_LEN {
            let rem = self.available_1char >> self.next;
            if rem != 0 {
                let idx = self.next + rem.trailing_zeros() as usize;
                self.next = idx + 1;
                return ShortName::from_single(first[idx]);
            }
            self.next = LOCAL_FIRST_LEN;
        }
        while self.next < LOCAL_2CHAR_END {
            let k = self.next - LOCAL_FIRST_LEN;
            self.next += 1;
            let b0 = first[k >> 6];
            let b1 = rest[k & 63];
            // Only 2-char strict-mode JS reserved words (`do`, `if`, `in`) and `IMPORT_PREFIX` (`_$`).
            if matches!(
                (b0, b1),
                (b'd', b'o') | (b'i', b'f') | (b'i', b'n') | (b'_', b'$')
            ) {
                continue;
            }
            if !self.excluded_2char.is_empty()
                && self.excluded_2char.binary_search(&(k as u16)).is_ok()
            {
                continue;
            }
            return ShortName::from_pair(b0, b1);
        }
        self.next_name_3plus(collect, own)
    }

    #[cold]
    fn next_name_3plus(
        &mut self,
        collect: Option<&Collect<'a>>,
        own: Option<&'a str>,
    ) -> ShortName {
        let excluded_3plus = self.excluded_3plus.get_or_insert_with(|| {
            let mut set = BTreeSet::new();
            set.extend(GLOBALS.iter().copied());
            if let Some(own) = own {
                if own.len() >= 3 {
                    set.insert(own);
                }
            }
            if let Some(collect) = collect {
                for entry in collect.idents.entries() {
                    if entry.key.len() >= 3
                        && ((entry.value.flags & FLAG_DECLARED) == 0
                            || (entry.value.flags & FLAG_CATCH) != 0)
                    {
                        set.insert(entry.key);
                    }
                }
            }
            set
        });
        let mut buf = [0u8; 16];
        loop {
            let n = self.next;
            self.next += 1;
            let candidate = nth_name_into(LOCAL_FIRST, REST, n, &mut buf);
            if jsast::is_reserved(candidate)
                || candidate.starts_with(IMPORT_PREFIX)
                || candidate.starts_with(RUNTIME_INLINE_PREFIX)
                || excluded_3plus.contains(candidate)
            {
                continue;
            }
            return ShortName::from_ascii(candidate);
        }
    }
}
