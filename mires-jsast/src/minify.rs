//! Minification: shorter names, in two passes that run in two different places.
//!
//! `-Cllvm-args=js-minify=on` turns on three things at once. Two of them live here:
//!
//! * [`shorten_locals_decl`] renames a function's **locals** — parameters, `let`s, the `$`-temporaries,
//!   the structurizer's labels — to `a`, `b`, `c`, ... It runs at codegen time, on the JavaScript
//!   AST, once per item.
//! * [`item_renames`] renames the program's **items** — every top level function, static and vtable
//!   whose name is not fixed — to `$a`, `$b`, `$c`, ... It runs at link time, on the finished
//!   program text, once.
//!
//! The third is the compact printer, which is `jsast::Style::Compact` and belongs to the printer.
//!
//! # Why the two passes cannot be one
//!
//! Renaming an item requires seeing every reference to it, which only the link step can: an item is
//! codegenned by whichever crate instantiated it and may be called from any other. But by the time
//! the link step runs, an item is *text* — `link.rs` splices printed declarations, it does not hold
//! ASTs, and there is no JavaScript parser in this backend to give it any. So the item pass is
//! textual, and the local pass, which needs scopes and therefore the AST, has to happen earlier,
//! where the whole program is not visible.
//!
//! That split is fine because the two namespaces are made disjoint by construction: **a generated
//! item name always starts with `$` and a codegen-minified local name never does.** Link-time
//! lowerers can also add `$`-prefixed compiler locals after the local pass; the item allocator
//! reserves every such identifier already present in the final corpus. A local can therefore never
//! shadow an item, whatever order the two passes run in and whichever crate each name came from.
//! It is also why the item pass may be textual without being a guess — see below.
//!
//! # Why a textual item rename is sound
//!
//! The pass never asks what an identifier *is*. It substitutes an identifier only when the exact
//! string is a name in the link step's own item table, which is the same table `link.rs` intersects
//! `refs` against. Three rules keep that from firing anywhere it should not:
//!
//! * string literals are skipped, so an enum variant's name, a def path or a zombie message that
//!   happens to spell an item name is left alone. A variant tag is the case that matters: it is
//!   compared with `===` against the same string the constructor built, and both sides have to keep
//!   whatever the Rust source called the variant;
//! * `//` comments are skipped, for the same reason;
//! * an identifier directly after a `.` is a property, and properties are a different namespace —
//!   the same structural argument `jsast::visit_idents` already relies on.
//!
//! The scanner is [`mires_object::jslex::Lexer`], which handles the full ES2018+ lexical grammar —
//! single- and double-quoted strings, template literals (descending into `${...}` expressions),
//! line and block comments, regular expression literals, and numeric/BigInt literals — so verbatim
//! JavaScript in `js!{}` blocks is lexed with the same accuracy as printer output.
//!
//! # The allocator
//!
//! js_of_ocaml's `js_assign.ml` documents the strategy and the measurements behind it: assign
//! `a`, `b`, ... to parameters positionally first (so that call sites and signatures across the
//! program share a spelling, which is what a compressor rewards), then take the remaining names in
//! order of *occurrence count*, giving each the shortest name still free. Greedy, no interference
//! graph, and measured there within 0.06% of the ILP optimum. The alphabet is jsoo's too: 54
//! characters may start an identifier and 64 may continue one, encoded little-endian so that the
//! common short names stay short — minus `$` in the leading position, which is what reserves that
//! namespace for the item pass.
//!
//! # What is deliberately not renamed
//!
//! * **Item names, at codegen time.** They carry the `$h` hash infix and are the link step's
//!   business; the local pass sees them as free identifiers and merely refuses to reuse them.
//! * **Fixed names** (`#[no_mangle]`, `#[export_name]`, an imported binding), at either pass.
//!   Exported entries such as `rust_entry` form the program's public interface and must keep their
//!   declared spelling.
//! * **`__rt`, the imported bindings and the JavaScript globals.** They are free identifiers in
//!   every function that uses one, so the local pass already refuses to reuse their spellings;
//!   `GLOBALS` and `IMPORT_PREFIX` additionally refuse them in functions that do *not*, which is
//!   belt and braces at the price of a lookup.
//! * **`refs`.** A `JsItem`'s reference set is left exactly as codegen computed it. It is an
//!   over-approximation intersected with the item table, and local renaming cannot change which
//!   *item* names an item mentions; recomputing it would only swap one set of junk entries (`acc`,
//!   `_3`) for another (`a`, `b`), and the junk is what the intersection exists to discard.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::{ItemMap, LinkItem};
use mires_object::jslex;
use mires_object::opts::{EcmaTarget, MinifyMode};

use crate::jsast::{self, AssignTarget, CompoundOp, Expr, Stmt};

/// Globals the emitted JavaScript reads. A generated name is never one of these.
///
/// The same list as `names.rs::RESERVED`, for the same reason and one step further along: a local
/// named `Math` would shadow the real one. In practice the allocator cannot reach a name this long
/// (three characters need more than 3445 distinct locals in one function), so this is insurance,
/// not a working rule.
///
/// `__rt` is the runtime shim under either module mode: a global the host defines in a script, the
/// imported namespace in an ES module. Shadowing it would break the same calls either way.
const GLOBALS: &[&str] = &[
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

// -------------------------------------------------------------------------------------------
// The alphabet
// -------------------------------------------------------------------------------------------

/// The prefix a binding imported from the DOM runtime carries: `_$insert`, `_$template`.
///
/// No generated name ever starts with it, so however many locals a function has, none of them can
/// shadow an imported binding. A prefix rather than a list of names, because which bindings exist
/// is the DOM runtime's ABI and not this backend's business.
const IMPORT_PREFIX: &str = "_$";

/// The prefix `mires-link`'s minified inline runtime prelude claims for its module-scope helpers
/// (`$_a`, `$_b`, ...). Reserving it keeps large programs (>4,000 minified items) from colliding
/// with inline runtime declarations prepended after item minification.
const RUNTIME_INLINE_PREFIX: &str = "$_";

/// Characters that may start a generated *local* name. js_of_ocaml's 54, minus `$`.
const LOCAL_FIRST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
/// Characters that may continue any generated name. js_of_ocaml's 64.
const REST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";

/// Encodes the `n`th name over `(first, rest)` into `buf`, little-endian: the last character
/// varies fastest, so a low `n` is a short name. Handing the low numbers to the frequent names is
/// the whole of the strategy.
///
/// A direct port of js_of_ocaml's `Var_printer.Alphabet.to_string`.
fn nth_name_into<'a>(first: &str, rest: &str, n: usize, buf: &'a mut [u8; 16]) -> &'a str {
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
fn nth_name(first: &str, rest: &str, n: usize) -> String {
    let mut buf = [0u8; 16];
    nth_name_into(first, rest, n, &mut buf).to_owned()
}

/// Hands out the shortest name not yet used and not in an exclusion set.
#[cfg(test)]
struct Names<'a> {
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
    fn locals(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: LOCAL_FIRST,
            rest: REST,
            prefix: "",
            next: 0,
            excluded,
        }
    }

    /// Names for items: `$a`, `$b`, ..., which no local can ever be.
    fn items(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: REST,
            rest: REST,
            prefix: "$",
            next: 0,
            excluded,
        }
    }

    fn take(&mut self) -> String {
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

/// Fast deterministic fixed-key 64-bit string hash (zero `unsafe`, 8 bytes per multiply).
#[inline]
fn fast_str_hash(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h = (h ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ShortName {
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
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).expect("the alphabets are ASCII")
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ShortItemName {
    buf: [u8; 17],
    len: u8,
}

impl ShortItemName {
    #[inline]
    fn as_str(&self) -> &str {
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
fn next_item_name_fast(next: &mut usize, kept_dollar: &StrSet<'_>) -> ShortItemName {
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
struct LocalNameGen<'a> {
    next: usize,
    available_1char: u64,
    excluded_2char: Vec<u16>,
    excluded_3plus: Option<BTreeSet<&'a str>>,
}

impl<'a> LocalNameGen<'a> {
    fn unrestricted() -> Self {
        Self {
            next: 0,
            available_1char: ALL_1CHAR_MASK,
            excluded_2char: Vec::new(),
            excluded_3plus: Some(BTreeSet::new()),
        }
    }

    fn from_collect(collect: &Collect<'a>, own: Option<&'a str>) -> Self {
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
        for entry in &collect.idents.entries {
            if (entry.flags & FLAG_DECLARED) == 0 || (entry.flags & FLAG_CATCH) != 0 {
                record(entry.name);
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
    fn next_name(&mut self, collect: Option<&Collect<'a>>, own: Option<&'a str>) -> ShortName {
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
                for entry in &collect.idents.entries {
                    if entry.name.len() >= 3
                        && ((entry.flags & FLAG_DECLARED) == 0 || (entry.flags & FLAG_CATCH) != 0)
                    {
                        set.insert(entry.name);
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

// -------------------------------------------------------------------------------------------
// Pass 1: locals, at codegen time
// -------------------------------------------------------------------------------------------

/// Renames the locals of one declaration and updates its source-map name table accordingly.
/// A no-op unless `minify` is enabled.
pub fn shorten_locals_decl(decl: &mut Stmt, names: &mut [(String, String)], minify: MinifyMode) {
    if !minify.is_enabled() {
        return;
    }
    shorten_locals_core(decl, Some(names));
}

#[cfg(test)]
fn rename_source_names(names: &mut [(String, String)], renames: &BTreeMap<String, String>) {
    for (emitted, _) in names {
        if let Some(short) = renames.get(emitted) {
            *emitted = short.clone();
        }
    }
}

/// Renames the locals of one declaration whatever the build's options say.
///
/// [`shorten_locals_decl`] is a no-op without `js-minify`, so a caller that wants to know what ONE item
/// would cost minified cannot use it: it would measure the lowering's own local names. This is the
/// same renaming with the option check left out, for a measurement made on a clone. It is never
/// what a build prints — a program whose locals were shortened here and nowhere else would be
/// half-minified.
pub fn shorten_locals_for_measurement(decl: &mut Stmt) {
    shorten_locals_core(decl, None);
}

/// Computes the exact signed compact-byte length delta that [`shorten_locals_for_measurement`]
/// would apply to `decl`, without cloning or mutating `decl`.
///
/// Returns `None` if `!target.supports_logical_assignment()` (`Es2018` or `Es2020`) and `decl`
/// contains an `&&=`/`||=` compound assignment (which the printer duplicates when lowering
/// `a ||= b` to `a || (a = b)`), signalling the caller to fall back to the exact clone-and-rename
/// path.
pub fn shorten_locals_len_delta(decl: &Stmt, target: EcmaTarget) -> Option<isize> {
    let Some((own, collect)) = Collect::from_decl(decl) else {
        return Some(0);
    };
    if collect.has_raw {
        return Some(0);
    }
    if !target.supports_logical_assignment() && collect.has_es2018_logical_assign {
        return None;
    }
    if collect.declared_var_count == 0 && collect.declared_label_count == 0 {
        return Some(0);
    }

    let mut delta: isize = 0;
    collect.for_each_var_assignment(own, |name, count, short| {
        delta += (short.len() as isize - name.len() as isize) * count as isize;
    });
    collect.for_each_label_assignment(|name, count, short| {
        delta += (short.len() as isize - name.len() as isize) * count as isize;
    });
    Some(delta)
}

/// Renames the locals of one declaration in place and optionally updates its source-map names.
///
/// The declaration's own name is the item's, which only the link step may touch, so it goes into
/// the exclusion set rather than into the pool. Everything a function body declares — parameters,
/// `let`s, `const`s, the parameters of the arrows in it — is one flat pool, which is both simpler
/// than js_of_ocaml's per-scope bitsets and correct: renaming by name is a bijection over the
/// function's identifiers, so whatever shadowing the input had, the output has exactly the same.
fn shorten_locals_core(decl: &mut Stmt, source_names: Option<&mut [(String, String)]>) {
    let (vars, labels, has_uninit_let) = {
        let Some((own, collect)) = Collect::from_decl(decl) else {
            return;
        };
        // Verbatim JavaScript is opaque: it could mention any of these names and the walk would
        // never know. A `js!{}` block is one, so an item holding a block keeps its long local
        // names rather than being miscompiled.
        if collect.has_raw {
            return;
        }
        if collect.declared_var_count == 0 && collect.declared_label_count == 0 {
            return;
        }
        let mut vars = RenameMap::with_capacity(collect.declared_var_count);
        collect.for_each_var_assignment(own, |name, _, short| {
            if name != short.as_str() {
                vars.insert(name, short);
            }
        });
        // Labels are a namespace of their own in JavaScript: `a: for (;;) break a;` is legal
        // beside a variable `a`, so the labels start the alphabet again.
        let mut labels = RenameMap::with_capacity(collect.declared_label_count);
        collect.for_each_label_assignment(|name, _, short| {
            if name != short.as_str() {
                labels.insert(name, short);
            }
        });
        (vars, labels, collect.has_uninit_let)
    };

    if !vars.is_empty() || !labels.is_empty() || has_uninit_let {
        let mut apply = Apply {
            vars: &vars,
            labels: &labels,
            has_uninit_let,
        };
        match decl {
            Stmt::FunctionDecl { params, body, .. } => {
                if !vars.is_empty() {
                    for param in params.iter_mut() {
                        Apply::rename(&vars, param);
                    }
                }
                jsast::VisitMut::visit_stmts_mut(&mut apply, body);
            }
            Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => {
                jsast::VisitMut::visit_expr_mut(&mut apply, init);
            }
            _ => {}
        }
    }

    if let Some(names) = source_names {
        if !vars.is_empty() && !names.is_empty() {
            for (emitted, _) in names {
                if let Some(short) = vars.get(emitted.as_str()) {
                    emitted.clear();
                    emitted.push_str(short);
                }
            }
        }
    }
}

#[cfg(test)]
fn shorten_locals_in(decl: &mut Stmt) -> BTreeMap<String, String> {
    let renames = {
        let Some((own, collect)) = Collect::from_decl(decl) else {
            return BTreeMap::new();
        };
        if collect.has_raw {
            return BTreeMap::new();
        }
        let mut vars = BTreeMap::new();
        collect.for_each_var_assignment(own, |name, _, short| {
            vars.insert(name.to_owned(), short.as_str().to_owned());
        });
        vars
    };
    shorten_locals_core(decl, None);
    renames
}

const FLAG_DECLARED: u8 = 1 << 0;
const FLAG_PARAM: u8 = 1 << 1;
const FLAG_CATCH: u8 = 1 << 2;
const SMALL_LINEAR_LIMIT: usize = 8;

struct IdentEntry<'a> {
    name: &'a str,
    hash: u64,
    count: usize,
    flags: u8,
}

#[derive(Default)]
struct IdentTable<'a> {
    entries: Vec<IdentEntry<'a>>,
    /// Empty while `entries.len() <= SMALL_LINEAR_LIMIT`; otherwise power-of-two open-addressed
    /// index table with `u32::MAX` as the empty sentinel.
    slots: Vec<u32>,
}

impl<'a> IdentTable<'a> {
    #[inline]
    fn get_or_insert(&mut self, name: &'a str) -> usize {
        let hash = fast_str_hash(name);
        if self.slots.is_empty() {
            for (idx, entry) in self.entries.iter().enumerate() {
                if entry.hash == hash && entry.name == name {
                    return idx;
                }
            }
            let idx = self.entries.len();
            self.entries.push(IdentEntry {
                name,
                hash,
                count: 0,
                flags: 0,
            });
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return idx;
        }
        if (self.entries.len() + 1) * 2 > self.slots.len() {
            self.rebuild_slots(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                let idx = self.entries.len();
                self.entries.push(IdentEntry {
                    name,
                    hash,
                    count: 0,
                    flags: 0,
                });
                self.slots[pos] = idx as u32;
                return idx;
            }
            let entry = &self.entries[slot as usize];
            if entry.hash == hash && entry.name == name {
                return slot as usize;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        let mask = new_len - 1;
        let mut slots = vec![u32::MAX; new_len];
        for (idx, entry) in self.entries.iter().enumerate() {
            let mut pos = (entry.hash as usize) & mask;
            while slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = idx as u32;
        }
        self.slots = slots;
    }
}

struct RenameEntry {
    key_start: u32,
    key_len: u32,
    hash: u64,
    short: ShortName,
}

#[derive(Default)]
struct RenameMap {
    keys: String,
    entries: Vec<RenameEntry>,
    slots: Vec<u32>,
    min_key_len: usize,
    max_key_len: usize,
}

impl RenameMap {
    fn with_capacity(count: usize) -> Self {
        if count == 0 {
            return Self::default();
        }
        let slots = if count > SMALL_LINEAR_LIMIT {
            vec![u32::MAX; (count * 2).next_power_of_two().max(32)]
        } else {
            Vec::new()
        };
        Self {
            keys: String::with_capacity(count.saturating_mul(6)),
            entries: Vec::with_capacity(count),
            slots,
            min_key_len: usize::MAX,
            max_key_len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn insert(&mut self, key: &str, short: ShortName) {
        let key_len = key.len();
        let key_start = self.keys.len() as u32;
        self.keys.push_str(key);
        let hash = fast_str_hash(key);
        let idx = self.entries.len();
        self.entries.push(RenameEntry {
            key_start,
            key_len: key_len as u32,
            hash,
            short,
        });
        if key_len < self.min_key_len {
            self.min_key_len = key_len;
        }
        if key_len > self.max_key_len {
            self.max_key_len = key_len;
        }
        if self.slots.is_empty() {
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return;
        }
        if self.entries.len() * 2 > self.slots.len() {
            self.rebuild_slots(self.slots.len() * 2);
            return;
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.slots[pos] != u32::MAX {
            pos = (pos + 1) & mask;
        }
        self.slots[pos] = idx as u32;
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        let mask = new_len - 1;
        let mut slots = vec![u32::MAX; new_len];
        for (idx, entry) in self.entries.iter().enumerate() {
            let mut pos = (entry.hash as usize) & mask;
            while slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = idx as u32;
        }
        self.slots = slots;
    }

    #[inline]
    fn get(&self, key: &str) -> Option<&str> {
        let len = key.len();
        if self.entries.is_empty() || len < self.min_key_len || len > self.max_key_len {
            return None;
        }
        let hash = fast_str_hash(key);
        let len32 = len as u32;
        if self.slots.is_empty() {
            for entry in &self.entries {
                if entry.hash == hash && entry.key_len == len32 {
                    let start = entry.key_start as usize;
                    if &self.keys[start..start + len] == key {
                        return Some(entry.short.as_str());
                    }
                }
            }
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return None;
            }
            let entry = &self.entries[slot as usize];
            if entry.hash == hash && entry.key_len == len32 {
                let start = entry.key_start as usize;
                if &self.keys[start..start + len] == key {
                    return Some(entry.short.as_str());
                }
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Every name a declaration binds, every name it mentions, and how often — borrowed directly from
/// the AST with zero string allocations.
#[derive(Default)]
struct Collect<'a> {
    idents: IdentTable<'a>,
    /// Indices into `idents.entries` for parameters in declaration order, function's own first.
    /// Deduplicated: two arrows may spell their parameter the same way.
    params: Vec<u32>,
    labels: IdentTable<'a>,
    declared_var_count: usize,
    declared_label_count: usize,
    has_uninit_let: bool,
    has_raw: bool,
    has_es2018_logical_assign: bool,
}

impl<'a> Collect<'a> {
    fn from_decl(decl: &'a Stmt) -> Option<(Option<&'a str>, Self)> {
        let mut collect = Self::default();
        let own = match decl {
            Stmt::FunctionDecl { name, params, body } => {
                for param in params {
                    collect.add_param(param.as_str());
                }
                for stmt in body {
                    if collect.has_raw {
                        break;
                    }
                    collect.visit_stmt(stmt);
                }
                Some(name.as_str())
            }
            // A module level binding: a `static`, a vtable. Its name is the item's; its initializer
            // may still hold arrows with parameters of their own.
            Stmt::Let(name, Some(init)) | Stmt::Const(name, init) => {
                collect.visit_expr(init);
                Some(name.as_str())
            }
            _ => return None,
        };
        Some((own, collect))
    }

    #[inline]
    fn add_param(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert(name);
        let entry = &mut self.idents.entries[idx];
        if (entry.flags & FLAG_DECLARED) == 0 {
            entry.flags |= FLAG_DECLARED | FLAG_PARAM;
            self.declared_var_count += 1;
            self.params.push(idx as u32);
        }
        entry.count += 1;
    }

    #[inline]
    fn declared(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert(name);
        let entry = &mut self.idents.entries[idx];
        if (entry.flags & FLAG_DECLARED) == 0 {
            entry.flags |= FLAG_DECLARED;
            self.declared_var_count += 1;
        }
        entry.count += 1;
    }

    #[inline]
    fn used(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert(name);
        self.idents.entries[idx].count += 1;
    }

    #[inline]
    fn label_declared(&mut self, name: &'a str) {
        let idx = self.labels.get_or_insert(name);
        let entry = &mut self.labels.entries[idx];
        if (entry.flags & FLAG_DECLARED) == 0 {
            entry.flags |= FLAG_DECLARED;
            self.declared_label_count += 1;
        }
        entry.count += 1;
    }

    #[inline]
    fn label_used(&mut self, name: &'a str) {
        let idx = self.labels.get_or_insert(name);
        self.labels.entries[idx].count += 1;
    }

    #[inline]
    fn catch_binding(&mut self, name: &'a str) {
        // The flat renamer cannot distinguish a catch binding from a free identifier outside
        // that catch. Reserve its spelling throughout the function, including nested catches.
        let idx = self.idents.get_or_insert(name);
        let entry = &mut self.idents.entries[idx];
        entry.flags |= FLAG_CATCH;
        entry.count += 1;
    }

    /// Assigns short names to variables: parameters positionally, then the rest by falling
    /// occurrence count.
    ///
    /// The tie-break on the name is not cosmetic. It makes the output a function of the input
    /// alone — two runs of the same compilation must agree — and js_of_ocaml measured 1.8% off its
    /// compressed size by ordering ties this way rather than leaving them to the hash table.
    fn for_each_var_assignment(
        &self,
        own: Option<&'a str>,
        mut f: impl FnMut(&'a str, usize, ShortName),
    ) {
        if self.declared_var_count == 0 {
            return;
        }
        let mut gen = LocalNameGen::from_collect(self, own);
        for &idx in &self.params {
            let entry = &self.idents.entries[idx as usize];
            let short = gen.next_name(Some(self), own);
            if (entry.flags & FLAG_CATCH) == 0 {
                f(entry.name, entry.count, short);
            }
        }
        let rest_count = self.declared_var_count - self.params.len();
        if rest_count == 0 {
            return;
        }
        let mut rest: Vec<(&'a str, usize, bool)> = Vec::with_capacity(rest_count);
        for entry in &self.idents.entries {
            if (entry.flags & (FLAG_DECLARED | FLAG_PARAM)) == FLAG_DECLARED {
                rest.push((entry.name, entry.count, (entry.flags & FLAG_CATCH) != 0));
            }
        }
        if rest.len() > 1 {
            rest.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }
        for (name, count, is_catch) in rest {
            let short = gen.next_name(Some(self), own);
            if !is_catch {
                f(name, count, short);
            }
        }
    }

    fn for_each_label_assignment(&self, mut f: impl FnMut(&'a str, usize, ShortName)) {
        if self.declared_label_count == 0 {
            return;
        }
        let mut gen = LocalNameGen::unrestricted();
        let mut rest: Vec<(&'a str, usize)> = Vec::with_capacity(self.declared_label_count);
        for entry in &self.labels.entries {
            if (entry.flags & FLAG_DECLARED) != 0 {
                rest.push((entry.name, entry.count));
            }
        }
        if rest.len() > 1 {
            rest.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }
        for (name, count) in rest {
            let short = gen.next_name(None, None);
            f(name, count, short);
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        if self.has_raw {
            return;
        }
        match stmt {
            Stmt::Let(name, init) => {
                self.declared(name.as_str());
                if let Some(init) = init {
                    self.visit_expr(init);
                } else {
                    self.has_uninit_let = true;
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    self.declared(name.as_str());
                    if let Some(init) = init {
                        self.visit_expr(init);
                    } else {
                        self.has_uninit_let = true;
                    }
                }
            }
            Stmt::Const(name, init) => {
                self.declared(name.as_str());
                self.visit_expr(init);
            }
            Stmt::Labeled(label, inner) => {
                self.label_declared(label.as_str());
                self.visit_stmt(inner);
            }
            Stmt::LoopForever(body) => {
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Continue(label) | Stmt::Break(label) => {
                if let Some(label) = label {
                    self.label_used(label.as_str());
                }
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.declared(name.as_str());
                for param in params {
                    self.add_param(param.as_str());
                }
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                for s in body {
                    self.visit_stmt(s);
                }
                self.catch_binding(binding.as_str());
                for s in handler {
                    self.visit_stmt(s);
                }
            }
            Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::Return(expr) => {
                if let Some(e) = expr {
                    self.visit_expr(e);
                }
            }
            Stmt::Throw(expr) | Stmt::ExprStmt(expr) => self.visit_expr(expr),
            Stmt::If(cond, then_b, else_b) => {
                self.visit_expr(cond);
                for s in then_b {
                    self.visit_stmt(s);
                }
                if let Some(eb) = else_b {
                    for s in eb {
                        self.visit_stmt(s);
                    }
                }
            }
            Stmt::While(cond, body) => {
                self.visit_expr(cond);
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Block(body) => {
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Switch(disc, cases) => {
                self.visit_expr(disc);
                for case in cases {
                    for test in case.tests() {
                        self.visit_expr(test);
                    }
                    for s in case.body() {
                        self.visit_stmt(s);
                    }
                }
            }
        }
    }

    fn visit_assign_target(&mut self, target: &'a AssignTarget) {
        match target {
            AssignTarget::Ident(name) => self.used(name.as_str()),
            AssignTarget::Member(obj, _) => self.visit_expr(obj),
            AssignTarget::Index(obj, idx) => {
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Ident(name) => self.used(name.as_str()),
            Expr::Arrow(params, body) => {
                for param in params {
                    self.add_param(param.as_str());
                }
                match body {
                    jsast::ArrowBody::Expr(e) => self.visit_expr(e),
                    jsast::ArrowBody::Block(stmts) => {
                        for s in stmts {
                            self.visit_stmt(s);
                        }
                    }
                }
            }
            Expr::Raw(_) => self.has_raw = true,
            Expr::CompoundAssign(op, target, value) => {
                if matches!(op, CompoundOp::And | CompoundOp::Or) {
                    self.has_es2018_logical_assign = true;
                }
                self.visit_assign_target(target);
                self.visit_expr(value);
            }
            Expr::Num(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::BigInt(_)
            | Expr::Undefined
            | Expr::Null => {}
            Expr::Unary(_, inner) | Expr::Member(inner, _) => {
                self.visit_expr(inner);
            }
            Expr::Binary(_, l, r) | Expr::Index(l, r) => {
                self.visit_expr(l);
                self.visit_expr(r);
            }
            Expr::Assign(target, r) => {
                self.visit_assign_target(target);
                self.visit_expr(r);
            }
            Expr::Cond(c, t, f) => {
                self.visit_expr(c);
                self.visit_expr(t);
                self.visit_expr(f);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a.expr());
                }
            }
            Expr::Array(items) => {
                for item in items {
                    self.visit_expr(item.expr());
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.visit_expr(item);
                }
            }
            Expr::Object(entries) => {
                for (_, val) in entries {
                    self.visit_expr(val);
                }
            }
        }
    }
}

/// Rank of an ASCII identifier byte in [`REST`]'s canonical allocator order (`a..z`, `A..Z`,
/// `0..9`, `_`, `$`), with a deterministic fallback for any other byte.
fn ident_char_rank(b: u8) -> u16 {
    match b {
        b'a'..=b'z' => u16::from(b - b'a'),
        b'A'..=b'Z' => 26 + u16::from(b - b'A'),
        b'0'..=b'9' => 52 + u16::from(b - b'0'),
        b'_' => 62,
        b'$' => 63,
        _ => 64 + u16::from(b),
    }
}

/// Orders identifiers in the exact canonical order handed out by [`nth_name_into`]
/// (`a, b, ..., z, A, ..., Z, _, aa, ab, ...`) so uninitialized `let` runs share identical
/// prefixes across functions for downstream compression.
fn cmp_canonical_ident(a: &str, b: &str) -> std::cmp::Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        a.bytes()
            .map(ident_char_rank)
            .cmp(b.bytes().map(ident_char_rank))
    })
}

/// Sorts every maximal contiguous run of uninitialized bindings (`init.is_none()`) inside a
/// `Stmt::Lets` binding list in canonical short-name order, leaving every initialized binding
/// and its relative evaluation order unchanged.
fn sort_uninit_lets(decls: &mut [(String, Option<Expr>)]) {
    let mut i = 0;
    while i < decls.len() {
        if decls[i].1.is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < decls.len() && decls[i].1.is_none() {
            i += 1;
        }
        if i - start > 1 {
            decls[start..i].sort_by(|a, b| cmp_canonical_ident(&a.0, &b.0));
        }
    }
}

/// Sorts every maximal contiguous run of uninitialized `Stmt::Let(_, None)` statements in a
/// statement slice in canonical short-name order, leaving all other statements untouched.
fn sort_adjacent_uninit_let_stmts(stmts: &mut [Stmt]) {
    let mut i = 0;
    while i < stmts.len() {
        if !matches!(stmts[i], Stmt::Let(_, None)) {
            i += 1;
            continue;
        }
        let start = i;
        while i < stmts.len() && matches!(stmts[i], Stmt::Let(_, None)) {
            i += 1;
        }
        if i - start > 1 {
            stmts[start..i].sort_by(|a, b| match (a, b) {
                (Stmt::Let(na, None), Stmt::Let(nb, None)) => cmp_canonical_ident(na, nb),
                _ => std::cmp::Ordering::Equal,
            });
        }
    }
}

struct Apply<'a> {
    vars: &'a RenameMap,
    labels: &'a RenameMap,
    has_uninit_let: bool,
}

impl Apply<'_> {
    #[inline]
    fn rename(map: &RenameMap, name: &mut String) {
        if let Some(short) = map.get(name.as_str()) {
            name.clear();
            name.push_str(short);
        }
    }
}

impl jsast::VisitMut for Apply<'_> {
    fn visit_stmts_mut(&mut self, stmts: &mut [Stmt]) {
        for stmt in stmts.iter_mut() {
            self.visit_stmt_mut(stmt);
        }
        if self.has_uninit_let {
            sort_adjacent_uninit_let_stmts(stmts);
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(name, init) => {
                Self::rename(self.vars, name);
                if let Some(init) = init {
                    self.visit_expr_mut(init);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls.iter_mut() {
                    Self::rename(self.vars, name);
                    if let Some(init) = init {
                        self.visit_expr_mut(init);
                    }
                }
                if self.has_uninit_let {
                    sort_uninit_lets(decls);
                }
            }
            Stmt::Const(name, init) => {
                Self::rename(self.vars, name);
                self.visit_expr_mut(init);
            }
            Stmt::Labeled(label, inner) => {
                Self::rename(self.labels, label);
                self.visit_stmt_mut(inner);
            }
            Stmt::Continue(label) | Stmt::Break(label) => {
                if let Some(label) = label {
                    Self::rename(self.labels, label);
                }
            }
            // Never emitted inside a body today; treated as a nested binding rather than assumed away.
            Stmt::FunctionDecl { name, params, body } => {
                Self::rename(self.vars, name);
                for param in params {
                    Self::rename(self.vars, param);
                }
                self.visit_stmts_mut(body);
            }
            // An import declares names the whole program shares, and `link.rs` keeps them exactly
            // as they are spelled: renaming one here would rewrite the binding inside the `import`
            // and leave every use of it looking for something the module does not export.
            Stmt::Import { .. } => {}
            // `TryCatch` keeps its `binding` unchanged while walking `body` and `handler`.
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Ident(name) => Self::rename(self.vars, name),
            Expr::Arrow(params, _) => {
                for param in params {
                    Self::rename(self.vars, param);
                }
                jsast::walk_expr_mut(self, expr);
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Ident(name) => Self::rename(self.vars, name),
            _ => jsast::walk_assign_target_mut(self, target),
        }
    }
}

// -------------------------------------------------------------------------------------------
// Pass 2: item names, at link time
// -------------------------------------------------------------------------------------------

/// Deterministic fixed-key open-addressed borrowed string set (zero `HashSet` usage).
#[derive(Clone, Debug, Default)]
struct StrSet<'a> {
    entries: Vec<(&'a str, u64)>,
    slots: Vec<u32>,
}

impl<'a> StrSet<'a> {
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn contains(&self, key: &str) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        self.contains_with_hash(key, fast_str_hash(key))
    }

    #[inline]
    fn contains_with_hash(&self, key: &str, hash: u64) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        if self.slots.is_empty() {
            return self.entries.iter().any(|&(k, h)| h == hash && k == key);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return false;
            }
            let (k, h) = self.entries[slot as usize];
            if h == hash && k == key {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: &'a str) {
        self.insert_with_hash(key, fast_str_hash(key));
    }

    #[inline]
    fn insert_with_hash(&mut self, key: &'a str, hash: u64) {
        if self.slots.is_empty() {
            for &(k, h) in &self.entries {
                if h == hash && k == key {
                    return;
                }
            }
            self.entries.push((key, hash));
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return;
        }
        if (self.entries.len() + 1) * 2 > self.slots.len() {
            self.rebuild_slots(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                let idx = self.entries.len() as u32;
                self.entries.push((key, hash));
                self.slots[pos] = idx;
                return;
            }
            let (k, h) = self.entries[slot as usize];
            if h == hash && k == key {
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn merge(&mut self, mut other: Self) {
        if self.entries.len() < other.entries.len() {
            std::mem::swap(self, &mut other);
        }
        for (key, hash) in other.entries {
            self.insert_with_hash(key, hash);
        }
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        let mask = new_len - 1;
        let mut slots = vec![u32::MAX; new_len];
        for (idx, &(_, hash)) in self.entries.iter().enumerate() {
            let mut pos = (hash as usize) & mask;
            while slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = idx as u32;
        }
        self.slots = slots;
    }
}

impl PartialEq for StrSet<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .entries
                .iter()
                .all(|&(k, h)| other.contains_with_hash(k, h))
    }
}

impl Eq for StrSet<'_> {}

/// Deterministic fixed-key open-addressed borrowed string frequency table (zero `HashMap` usage).
#[derive(Clone, Debug, Default)]
struct StrCountTable<'a> {
    entries: Vec<(&'a str, u64, usize)>,
    slots: Vec<u32>,
}

impl<'a> StrCountTable<'a> {
    #[inline]
    fn get(&self, key: &str) -> Option<usize> {
        if self.entries.is_empty() {
            return None;
        }
        self.get_with_hash(key, fast_str_hash(key))
    }

    #[inline]
    fn get_with_hash(&self, key: &str, hash: u64) -> Option<usize> {
        if self.entries.is_empty() {
            return None;
        }
        if self.slots.is_empty() {
            for &(k, h, count) in &self.entries {
                if h == hash && k == key {
                    return Some(count);
                }
            }
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return None;
            }
            let (k, h, count) = self.entries[slot as usize];
            if h == hash && k == key {
                return Some(count);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn add(&mut self, key: &'a str, delta: usize) {
        self.add_with_hash(key, fast_str_hash(key), delta);
    }

    #[inline]
    fn add_with_hash(&mut self, key: &'a str, hash: u64, delta: usize) {
        if self.slots.is_empty() {
            for entry in &mut self.entries {
                if entry.1 == hash && entry.0 == key {
                    entry.2 += delta;
                    return;
                }
            }
            self.entries.push((key, hash, delta));
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return;
        }
        if (self.entries.len() + 1) * 2 > self.slots.len() {
            self.rebuild_slots(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                let idx = self.entries.len() as u32;
                self.entries.push((key, hash, delta));
                self.slots[pos] = idx;
                return;
            }
            let entry = &mut self.entries[slot as usize];
            if entry.1 == hash && entry.0 == key {
                entry.2 += delta;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn merge(&mut self, mut other: Self) {
        if self.entries.len() < other.entries.len() {
            std::mem::swap(self, &mut other);
        }
        if other.entries.is_empty() {
            return;
        }
        let needed = (self.entries.len() + other.entries.len()) * 2;
        if needed > self.slots.len()
            && self.entries.len() + other.entries.len() > SMALL_LINEAR_LIMIT
        {
            self.rebuild_slots(needed.next_power_of_two().max(32));
        }
        for (key, hash, count) in other.entries {
            self.add_with_hash(key, hash, count);
        }
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        let mask = new_len - 1;
        let mut slots = vec![u32::MAX; new_len];
        for (idx, &(_, hash, _)) in self.entries.iter().enumerate() {
            let mut pos = (hash as usize) & mask;
            while slots[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = idx as u32;
        }
        self.slots = slots;
    }
}

impl PartialEq for StrCountTable<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .all(|&(k, h, c)| other.get_with_hash(k, h) == Some(c))
    }
}

impl Eq for StrCountTable<'_> {}

/// Single-pass lexical summary collected from one or more JS fragments for [`finalize_item_renames`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ItemRenameScan<'a> {
    properties: StrSet<'a>,
    dollar_kept: StrSet<'a>,
    counts: StrCountTable<'a>,
}

impl<'a> ItemRenameScan<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn scan_into(&mut self, js: &'a str, is_renamable: impl Fn(&str) -> bool) {
        for_each_ident_kind(js, |_, ident, kind| match kind {
            IdentKind::Property => {
                if is_renamable(ident) {
                    self.properties.insert(ident);
                }
            }
            IdentKind::Code => {
                if is_renamable(ident) {
                    self.counts.add(ident, 1);
                } else if ident.starts_with('$') {
                    self.dollar_kept.insert(ident);
                }
            }
        });
    }

    pub fn merge(&mut self, other: Self) {
        self.properties.merge(other.properties);
        self.dollar_kept.merge(other.dollar_kept);
        self.counts.merge(other.counts);
    }
}

/// Scans one JS fragment in a single lexer pass, collecting property collisions, `$`-prefixed
/// non-renamable identifiers, and renamable identifier occurrence counts.
pub fn scan_js_for_renames<'a>(
    js: &'a str,
    is_renamable: impl Fn(&str) -> bool,
) -> ItemRenameScan<'a> {
    let mut scan = ItemRenameScan::new();
    scan.scan_into(js, is_renamable);
    scan
}

/// Deterministically merges per-fragment [`ItemRenameScan`]s and assigns short `$a`, `$b`, ...
/// names to every surviving renamable item by descending occurrence count, also returning the
/// original names of surviving items whose whole-program code-position occurrence count is
/// exactly `2` (one declaration plus one call/reference site).
pub fn finalize_item_renames_with_single_use<'a>(
    mut renamable: BTreeSet<&'a str>,
    kept: BTreeSet<&'a str>,
    scans: impl IntoIterator<Item = ItemRenameScan<'a>>,
) -> (BTreeMap<String, String>, BTreeSet<String>) {
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new());
    }

    let mut iter = scans.into_iter();
    let Some(mut merged) = iter.next() else {
        return (BTreeMap::new(), BTreeSet::new());
    };
    for scan in iter {
        merged.merge(scan);
    }

    // Only `$`-prefixed exclusions can collide with `$a`, `$b`, ... item names.
    let mut kept_dollar = StrSet::default();
    for &name in &kept {
        if name.starts_with('$') {
            kept_dollar.insert(name);
        }
    }

    // An item whose name is also a property name anywhere in the program keeps its own name so
    // object-literal keys (`{ exp: e }`) cannot be rewritten out of sync with property reads.
    // If such an item starts with `$` and appeared in code position, reserve it in `kept_dollar`
    // so the `$`-prefixed allocator never hands its spelling to another item.
    for &(prop, hash) in &merged.properties.entries {
        if renamable.remove(prop)
            && merged.counts.get_with_hash(prop, hash).is_some()
            && prop.starts_with('$')
        {
            kept_dollar.insert_with_hash(prop, hash);
        }
    }
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new());
    }

    for &(dollar, hash) in &merged.dollar_kept.entries {
        if !renamable.contains(dollar) {
            kept_dollar.insert_with_hash(dollar, hash);
        }
    }

    // Walk `renamable` linearly and probe `merged.counts` in O(1), avoiding `BTreeSet::contains`
    // binary searches across the whole item table.
    let mut order: Vec<(&str, usize)> = Vec::with_capacity(merged.counts.entries.len());
    let mut single_use = BTreeSet::new();
    for &name in &renamable {
        if let Some(count) = merged.counts.get(name) {
            if count == 2 {
                single_use.insert(name.to_owned());
            }
            order.push((name, count));
        }
    }
    order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut next = 0usize;
    let mut assigned: Vec<(&str, ShortItemName)> = order
        .into_iter()
        .map(|(name, _)| (name, next_item_name_fast(&mut next, &kept_dollar)))
        .collect();
    // Sort by original name so `BTreeMap` builds strictly along its rightmost edge.
    assigned.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let renames = assigned
        .into_iter()
        .map(|(name, short)| (name.to_owned(), short.as_str().to_owned()))
        .collect();
    (renames, single_use)
}

/// Deterministically merges per-fragment [`ItemRenameScan`]s and assigns short `$a`, `$b`, ...
/// names to every surviving renamable item by descending occurrence count.
pub fn finalize_item_renames<'a>(
    renamable: BTreeSet<&'a str>,
    kept: BTreeSet<&'a str>,
    scans: impl IntoIterator<Item = ItemRenameScan<'a>>,
) -> BTreeMap<String, String> {
    finalize_item_renames_with_single_use(renamable, kept, scans).0
}

/// The short name every item whose name is not fixed is renamed to: `$a`, `$b`, ...
///
/// `items` is the printed set, which is where both the names to rename and the names that must
/// survive come from, and `corpus` is the text those items were printed as. The two are separate
/// arguments because a split program is several files printed out of one item set, and one map over
/// the concatenation is what gives a name that crosses a file boundary the same spelling on both
/// sides. [`apply_renames`] does the rewriting.
pub fn item_renames(corpus: &str, items: &[&LinkItem]) -> BTreeMap<String, String> {
    let mut renamable: BTreeSet<&str> = BTreeSet::new();
    let mut kept: BTreeSet<&str> = BTreeSet::new();
    for item in items {
        let name = item.name.as_str();
        // A fixed name is one something outside the program spells out: `rust_entry`,
        // `counter_clicked`, an imported binding. It is fixed whichever crate the item came from,
        // because a dependency's `#[no_mangle]` item is called by that name from outside too.
        if item.linkage.fixed_name().is_some() {
            kept.insert(name);
        } else {
            renamable.insert(name);
        }
    }
    if renamable.is_empty() {
        return BTreeMap::new();
    }

    let scan = scan_js_for_renames(corpus, |ident| renamable.contains(ident));
    finalize_item_renames(renamable, kept, std::iter::once(scan))
}

/// Rewrites every identifier [`item_renames`] gave a short name.
///
/// An empty map leaves the text alone, byte for byte, which is what a program with nothing to
/// rename gets.
pub fn apply_renames(program: &str, renames: &BTreeMap<String, String>) -> String {
    if renames.is_empty() {
        return program.to_owned();
    }
    apply_renames_with(program, |id| renames.get(id).map(String::as_str))
}

/// Streams `program` through the identifier scanner, substituting any code-position identifier for
/// which `lookup` returns `Some(short)` without tracking UTF-16 source-map positions.
pub fn apply_renames_with<'a, F>(program: &str, lookup: F) -> String
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut out = String::new();
    let mut output_cursor = 0usize;
    for_each_ident(program, |at, ident| {
        if let Some(short) = lookup(ident) {
            if output_cursor == 0 {
                out.reserve(program.len());
            }
            out.push_str(&program[output_cursor..at]);
            out.push_str(short);
            output_cursor = at + ident.len();
        }
    });
    if output_cursor == 0 {
        return program.to_owned();
    }
    out.push_str(&program[output_cursor..]);
    out
}

/// Computes `apply_renames(program, renames).len()` in one streaming pass without allocating a
/// rewritten string or computing UTF-16 source-map column deltas.
pub fn renamed_len(program: &str, renames: &BTreeMap<String, String>) -> usize {
    if renames.is_empty() {
        return program.len();
    }
    let mut delta: isize = 0;
    for_each_ident(program, |_, ident| {
        if let Some(short) = renames.get(ident) {
            delta += short.len() as isize - ident.len() as isize;
        }
    });
    usize::try_from(program.len() as isize + delta)
        .expect("renamed program byte length stays nonnegative")
}

/// Rewrites item identifiers and rebases the item's generated source-map columns with them.
///
/// Item minification runs after an object has already recorded its mappings. Every replacement is
/// an ASCII identifier and cannot add or remove a line, so rebasing is local to the replacement's
/// generated line. Name-table entries already carry Rust names and do not change.
pub fn apply_renames_mapped(
    program: &str,
    map: &ItemMap,
    renames: &BTreeMap<String, String>,
) -> (String, ItemMap) {
    if renames.is_empty() {
        return (program.to_owned(), map.clone());
    }
    apply_renames_mapped_with(program, map, |id| renames.get(id).map(String::as_str))
}

const NOINLINE_CALL_PREFIX: &str = "/*#__NOINLINE__*/";

/// Whether `program` contains a loop keyword (`for`, `while`, `do`) in code position.
pub fn js_contains_loop_keyword(program: &str) -> bool {
    let mut found = false;
    for_each_ident(program, |_, ident| {
        if !found && matches!(ident, "for" | "while" | "do") {
            found = true;
        }
    });
    found
}

fn is_direct_noinline_call_site(program: &str, at: usize, len: usize) -> bool {
    let bytes = program.as_bytes();
    let mut after = at + len;
    while after < bytes.len() && is_ascii_space(bytes[after]) {
        after += 1;
    }
    if bytes.get(after) != Some(&b'(') {
        return false;
    }
    let mut before = at;
    while before > 0 && is_ascii_space(bytes[before - 1]) {
        before -= 1;
    }
    let prefix = &program[..before];
    if prefix.ends_with(NOINLINE_CALL_PREFIX) || prefix.ends_with('*') {
        return false;
    }
    let mut word_start = before;
    while word_start > 0 && ASCII_IDENT_CONT[bytes[word_start - 1] as usize] {
        word_start -= 1;
    }
    !matches!(&program[word_start..before], "function" | "new" | "class")
}

/// Like [`apply_renames_mapped_with`], also inserting `/*#__NOINLINE__*/` before direct calls to
/// identifiers matched by `is_noinline` (preventing downstream bundlers/Terser `reduce_funcs` from
/// turning single-use module functions into per-call anonymous IIFEs).
pub fn apply_renames_and_noinline_mapped_with<'a, F, N>(
    program: &str,
    map: &ItemMap,
    lookup: F,
    is_noinline: N,
) -> (String, ItemMap)
where
    F: Fn(&str) -> Option<&'a str>,
    N: Fn(&str) -> bool,
{
    if map.segments.is_empty() {
        let mut out = String::new();
        let mut output_cursor = 0usize;
        for_each_ident(program, |at, ident| {
            let short = lookup(ident);
            let noinline =
                is_noinline(ident) && is_direct_noinline_call_site(program, at, ident.len());
            if short.is_some() || noinline {
                if output_cursor == 0 {
                    out.reserve(
                        program.len()
                            + if noinline {
                                NOINLINE_CALL_PREFIX.len()
                            } else {
                                0
                            },
                    );
                }
                out.push_str(&program[output_cursor..at]);
                if noinline {
                    out.push_str(NOINLINE_CALL_PREFIX);
                }
                out.push_str(short.unwrap_or(ident));
                output_cursor = at + ident.len();
            }
        });
        if output_cursor == 0 {
            return (program.to_owned(), map.clone());
        }
        out.push_str(&program[output_cursor..]);
        return (out, map.clone());
    }

    let mut out = String::new();
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let mut replacements = Vec::new();
    for_each_ident(program, |at, ident| {
        let short = lookup(ident);
        let noinline = is_noinline(ident) && is_direct_noinline_call_site(program, at, ident.len());
        if short.is_some() || noinline {
            let target = short.unwrap_or(ident);
            if output_cursor == 0 {
                out.reserve(
                    program.len()
                        + if noinline {
                            NOINLINE_CALL_PREFIX.len()
                        } else {
                            0
                        },
                );
            }
            advance_position(&program[scan_cursor..at], &mut line, &mut col);
            let start = col;
            advance_position(ident, &mut line, &mut col);
            scan_cursor = at + ident.len();
            out.push_str(&program[output_cursor..at]);
            if noinline {
                out.push_str(NOINLINE_CALL_PREFIX);
            }
            out.push_str(target);
            output_cursor = at + ident.len();
            let prefix_len = if noinline {
                NOINLINE_CALL_PREFIX.len() as u32
            } else {
                0
            };
            replacements.push(Replacement {
                line,
                start,
                end: col,
                replacement_len: prefix_len + target.encode_utf16().count() as u32,
            });
        }
    });
    if output_cursor == 0 {
        return (program.to_owned(), map.clone());
    }
    out.push_str(&program[output_cursor..]);
    let mut map = map.clone();
    for segment in &mut map.segments {
        segment.col = renamed_column(segment.line, segment.col, &replacements);
    }
    (out, map)
}

/// Like [`apply_renames_mapped`], taking a custom lookup closure (e.g. a borrowed O(1) map) and
/// taking a zero-source-map streaming fast path when `map.segments.is_empty()`.
pub fn apply_renames_mapped_with<'a, F>(
    program: &str,
    map: &ItemMap,
    lookup: F,
) -> (String, ItemMap)
where
    F: Fn(&str) -> Option<&'a str>,
{
    if map.segments.is_empty() {
        return (apply_renames_with(program, lookup), map.clone());
    }
    let (program, replacements) = rewrite_with(program, lookup);
    if replacements.is_empty() {
        return (program, map.clone());
    }
    let mut map = map.clone();
    for segment in &mut map.segments {
        segment.col = renamed_column(segment.line, segment.col, &replacements);
    }
    (program, map)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Replacement {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
}

fn rewrite_with<'a, F>(program: &str, lookup: F) -> (String, Vec<Replacement>)
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut out = String::new();
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let mut replacements = Vec::new();
    for_each_ident(program, |at, ident| {
        if let Some(short) = lookup(ident) {
            if output_cursor == 0 {
                out.reserve(program.len());
            }
            advance_position(&program[scan_cursor..at], &mut line, &mut col);
            let start = col;
            advance_position(ident, &mut line, &mut col);
            scan_cursor = at + ident.len();
            out.push_str(&program[output_cursor..at]);
            out.push_str(short);
            output_cursor = at + ident.len();
            replacements.push(Replacement {
                line,
                start,
                end: col,
                replacement_len: short.encode_utf16().count() as u32,
            });
        }
    });
    if output_cursor == 0 {
        return (program.to_owned(), replacements);
    }
    out.push_str(&program[output_cursor..]);
    (out, replacements)
}

fn advance_position(text: &str, line: &mut u32, col: &mut u32) {
    if text.is_ascii() {
        if let Some(last_nl) = text.as_bytes().iter().rposition(|&b| b == b'\n') {
            let newlines = text.as_bytes()[..=last_nl]
                .iter()
                .filter(|&&b| b == b'\n')
                .count() as u32;
            *line += newlines;
            *col = (text.len() - last_nl - 1) as u32;
        } else {
            *col += text.len() as u32;
        }
        return;
    }
    for character in text.chars() {
        if character == '\n' {
            *line += 1;
            *col = 0;
        } else {
            *col += character.len_utf16() as u32;
        }
    }
}

fn renamed_column(line: u32, original: u32, replacements: &[Replacement]) -> u32 {
    let first = replacements.partition_point(|replacement| replacement.line < line);
    let mut delta = 0i64;
    for replacement in &replacements[first..] {
        if replacement.line != line {
            break;
        }
        let start = i64::from(replacement.start);
        let end = i64::from(replacement.end);
        let replacement_len = i64::from(replacement.replacement_len);
        let original = i64::from(original);
        if original < start {
            break;
        }
        if original >= end {
            delta += replacement_len - (end - start);
            continue;
        }
        let within = (original - start).min(replacement_len);
        return u32::try_from(start + delta + within)
            .expect("a generated column stays nonnegative");
    }
    u32::try_from(i64::from(original) + delta).expect("a generated column stays nonnegative")
}

/// Calls `f` with the byte offset and text of every identifier in *code* position.
///
/// Built on [`jslex::Lexer`], skipping string literals, static template text, comments, regex
/// literals, numeric/BigInt literals, property accesses (`.prop` / `?.prop`), and object keys.
pub fn for_each_ident<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str)) {
    for_each_ident_kind(text, |at, ident, kind| {
        if kind == IdentKind::Code {
            f(at, ident);
        }
    });
}

/// Where an identifier the scanner found sits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IdentKind {
    /// A name that denotes a binding: an item, a local, a parameter.
    Code,
    /// A member name, which is its object's namespace and not the program's: the `x` of `p.x`, and
    /// the key of an object literal entry.
    Property,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevPunct {
    Other,
    Dot,
    BraceOrComma,
}

const ASCII_IDENT_START: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = (b >= b'a' as usize && b <= b'z' as usize)
            || (b >= b'A' as usize && b <= b'Z' as usize)
            || b == b'_' as usize
            || b == b'$' as usize;
        b += 1;
    }
    table
};

const ASCII_IDENT_CONT: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = (b >= b'a' as usize && b <= b'z' as usize)
            || (b >= b'A' as usize && b <= b'Z' as usize)
            || (b >= b'0' as usize && b <= b'9' as usize)
            || b == b'_' as usize
            || b == b'$' as usize;
        b += 1;
    }
    table
};

#[inline]
const fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn is_unicode_line_terminator(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&0xe2)
        && bytes.get(i + 1) == Some(&0x80)
        && matches!(bytes.get(i + 2), Some(0xa8 | 0xa9))
}

#[inline]
fn is_unicode_hspace(ch: char) -> bool {
    !matches!(ch, '\u{2028}' | '\u{2029}') && (ch.is_whitespace() || ch == '\u{feff}')
}

#[inline]
fn try_consume_unicode_ident_escape(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'\\') || bytes.get(i + 1) != Some(&b'u') {
        return None;
    }
    if bytes.get(i + 2) == Some(&b'{') {
        let mut end = i + 3;
        while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
            end += 1;
        }
        if end > i + 3 && bytes.get(end) == Some(&b'}') {
            return Some(end + 1);
        }
        return None;
    }
    if i + 6 <= bytes.len() && bytes[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit) {
        return Some(i + 6);
    }
    None
}

#[inline]
fn scan_ident_end(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i < len && ASCII_IDENT_CONT[bytes[i] as usize] {
        i += 1;
    }
    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if ASCII_IDENT_CONT[b as usize] {
                i += 1;
            } else if b == b'\\' {
                if let Some(next_i) = try_consume_unicode_ident_escape(bytes, i) {
                    i = next_i;
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            let ch = text[i..].chars().next().expect("valid UTF-8");
            if jslex::is_ident_continue(ch) {
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    i
}

#[inline]
fn scan_string_lit(text: &str, bytes: &[u8], mut i: usize, quote: u8) -> usize {
    let len = bytes.len();
    i += 1;
    while i < len {
        let b = bytes[i];
        if b == quote {
            return i + 1;
        }
        if b == b'\\' {
            i += 1;
            if i < len {
                if bytes[i] < 0x80 {
                    i += 1;
                } else {
                    let ch = text[i..].chars().next().expect("valid UTF-8");
                    i += ch.len_utf8();
                }
            }
        } else {
            i += 1;
        }
    }
    len
}

#[inline]
fn scan_number_lit(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    if bytes[i] == b'0'
        && matches!(
            bytes.get(i + 1),
            Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
        )
    {
        let radix = bytes[i + 1];
        i += 2;
        match radix {
            b'x' | b'X' => {
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            b'b' | b'B' => {
                while i < len && matches!(bytes[i], b'0' | b'1' | b'_') {
                    i += 1;
                }
            }
            _ => {
                while i < len && matches!(bytes[i], b'0'..=b'7' | b'_') {
                    i += 1;
                }
            }
        }
        if bytes.get(i) == Some(&b'n') {
            i += 1;
        }
        return i;
    }

    let started_with_dot = bytes[i] == b'.';
    let mut has_dot = started_with_dot;
    let mut has_exp = false;
    if started_with_dot {
        i += 1;
    }
    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if !has_dot && bytes.get(i) == Some(&b'.') {
        has_dot = true;
        i += 1;
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        let mut exp_i = i + 1;
        if matches!(bytes.get(exp_i), Some(b'+' | b'-')) {
            exp_i += 1;
        }
        if bytes.get(exp_i).is_some_and(u8::is_ascii_digit) {
            has_exp = true;
            i = exp_i + 1;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    if !has_dot && !has_exp && bytes.get(i) == Some(&b'n') {
        i += 1;
    }
    i
}

fn scan_regex_lit(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    i += 1;
    let mut in_class = false;
    let mut closed = false;
    while i < len {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' || is_unicode_line_terminator(bytes, i) {
            break;
        }
        if b == b'\\' {
            i += 1;
            if i < len {
                let next = bytes[i];
                if next != b'\n' && next != b'\r' && !is_unicode_line_terminator(bytes, i) {
                    if next < 0x80 {
                        i += 1;
                    } else {
                        i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
                    }
                }
            }
        } else if in_class {
            if b == b']' {
                in_class = false;
            }
            if b < 0x80 {
                i += 1;
            } else {
                i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
            }
        } else if b == b'[' {
            in_class = true;
            i += 1;
        } else if b == b'/' {
            i += 1;
            closed = true;
            break;
        } else if b < 0x80 {
            i += 1;
        } else {
            i += text[i..].chars().next().expect("valid UTF-8").len_utf8();
        }
    }
    if closed {
        while i < len && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
    }
    i
}

/// Skips leading ASCII whitespace and ASCII-only `//...` header comment lines so commented items
/// without inline slashes can still take the slash-free fast scanner.
#[inline]
fn skip_leading_ascii_line_comments(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mut i = 0usize;
    loop {
        while i < len && is_ascii_space(bytes[i]) {
            i += 1;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let mut j = i + 2;
            while j < len && bytes[j] < 0x80 && bytes[j] != b'\n' && bytes[j] != b'\r' {
                j += 1;
            }
            if j < len && bytes[j] >= 0x80 {
                return i;
            }
            i = j;
        } else {
            return i;
        }
    }
}

/// Inline 64-deep boolean stack for tracking control-header parentheses without heap allocation.
#[derive(Default)]
struct ParenBitStack {
    bits: u64,
    depth: usize,
    spill: Vec<bool>,
}

impl ParenBitStack {
    #[inline]
    fn push(&mut self, is_control: bool) {
        if self.depth < 64 {
            if is_control {
                self.bits |= 1u64 << self.depth;
            } else {
                self.bits &= !(1u64 << self.depth);
            }
            self.depth += 1;
        } else {
            self.spill.push(is_control);
            self.depth += 1;
        }
    }

    #[inline]
    fn pop(&mut self) -> bool {
        if self.depth == 0 {
            return false;
        }
        self.depth -= 1;
        if self.depth < 64 {
            ((self.bits >> self.depth) & 1) != 0
        } else {
            self.spill.pop().unwrap_or(false)
        }
    }
}

/// Ultra-fast zero-allocation identifier scanner for inputs containing neither `/` nor `` ` ``.
/// Produces the exact same `(offset, ident, IdentKind)` stream as `jslex::Lexer`.
fn for_each_ident_kind_no_slash<'a>(
    text: &'a str,
    mut i: usize,
    f: &mut impl FnMut(usize, &'a str, IdentKind),
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut prev_punct = PrevPunct::Other;

    while i < len {
        let b = bytes[i];
        if ASCII_IDENT_START[b as usize] {
            let start = i;
            i = scan_ident_end(text, bytes, i + 1);
            let ident = &text[start..i];
            match prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => {
                    let kind = if next_non_ws_is_single_colon(text, bytes, i) {
                        IdentKind::Property
                    } else {
                        IdentKind::Code
                    };
                    f(start, ident, kind);
                }
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            prev_punct = PrevPunct::Other;
            continue;
        }
        if is_ascii_space(b) {
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => {
                i = scan_string_lit(text, bytes, i, b);
                prev_punct = PrevPunct::Other;
            }
            b'0'..=b'9' => {
                i = scan_number_lit(bytes, i);
                prev_punct = PrevPunct::Other;
            }
            b'.' => {
                if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    i = scan_number_lit(bytes, i);
                    prev_punct = PrevPunct::Other;
                } else if bytes.get(i + 1) == Some(&b'.') && bytes.get(i + 2) == Some(&b'.') {
                    i += 3;
                    prev_punct = PrevPunct::Other;
                } else {
                    i += 1;
                    prev_punct = PrevPunct::Dot;
                }
            }
            b'?' => {
                if bytes.get(i + 1) == Some(&b'?') {
                    i += if bytes.get(i + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    };
                    prev_punct = PrevPunct::Other;
                } else if bytes.get(i + 1) == Some(&b'.')
                    && !bytes.get(i + 2).is_some_and(u8::is_ascii_digit)
                {
                    i += 2;
                    prev_punct = PrevPunct::Dot;
                } else {
                    i += 1;
                    prev_punct = PrevPunct::Other;
                }
            }
            b'{' | b',' => {
                i += 1;
                prev_punct = PrevPunct::BraceOrComma;
            }
            b'\\' => {
                if let Some(after_esc) = try_consume_unicode_ident_escape(bytes, i) {
                    let start = i;
                    i = scan_ident_end(text, bytes, after_esc);
                    let ident = &text[start..i];
                    let kind = match prev_punct {
                        PrevPunct::Dot => IdentKind::Property,
                        PrevPunct::BraceOrComma if next_non_ws_is_single_colon(text, bytes, i) => {
                            IdentKind::Property
                        }
                        _ => IdentKind::Code,
                    };
                    f(start, ident, kind);
                } else {
                    i += 1;
                }
                prev_punct = PrevPunct::Other;
            }
            _ if b < 0x80 => {
                i += 1;
                prev_punct = PrevPunct::Other;
            }
            _ => {
                if is_unicode_line_terminator(bytes, i) {
                    i += 3;
                } else {
                    let ch = text[i..].chars().next().expect("valid UTF-8");
                    if is_unicode_hspace(ch) {
                        i += ch.len_utf8();
                    } else if jslex::is_ident_start(ch) {
                        let start = i;
                        i = scan_ident_end(text, bytes, i + ch.len_utf8());
                        let ident = &text[start..i];
                        let kind = match prev_punct {
                            PrevPunct::Dot => IdentKind::Property,
                            PrevPunct::BraceOrComma
                                if next_non_ws_is_single_colon(text, bytes, i) =>
                            {
                                IdentKind::Property
                            }
                            _ => IdentKind::Code,
                        };
                        f(start, ident, kind);
                        prev_punct = PrevPunct::Other;
                    } else {
                        i += ch.len_utf8();
                        prev_punct = PrevPunct::Other;
                    }
                }
            }
        }
    }
}

#[inline]
fn next_non_ws_is_single_colon(text: &str, bytes: &[u8], mut j: usize) -> bool {
    let len = bytes.len();
    while j < len {
        let b = bytes[j];
        if is_ascii_space(b) {
            j += 1;
        } else if b >= 0x80 {
            if is_unicode_line_terminator(bytes, j) {
                j += 3;
            } else {
                let ch = text[j..].chars().next().expect("valid UTF-8");
                if is_unicode_hspace(ch) {
                    j += ch.len_utf8();
                } else {
                    return false;
                }
            }
        } else {
            return b == b':' && bytes.get(j + 1) != Some(&b':');
        }
    }
    false
}

#[inline]
fn skip_slash_trivia(text: &str, bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        if is_ascii_space(b) {
            i += 1;
        } else if b == b'/' {
            match bytes.get(i + 1) {
                Some(&b'/') => {
                    i += 2;
                    while i < len
                        && bytes[i] != b'\n'
                        && bytes[i] != b'\r'
                        && !is_unicode_line_terminator(bytes, i)
                    {
                        i += 1;
                    }
                }
                Some(&b'*') => {
                    i += 2;
                    while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    i = if i + 1 < len { i + 2 } else { len };
                }
                _ => break,
            }
        } else if b >= 0x80 {
            if is_unicode_line_terminator(bytes, i) {
                i += 3;
            } else {
                let ch = text[i..].chars().next().expect("valid UTF-8");
                if is_unicode_hspace(ch) {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    i
}

struct SlashScanState {
    prev_punct: PrevPunct,
    allow_regex: bool,
    prev_was_dot: bool,
    prev_was_control_kw: bool,
    parens: ParenBitStack,
}

impl SlashScanState {
    fn new() -> Self {
        Self {
            prev_punct: PrevPunct::Other,
            allow_regex: true,
            prev_was_dot: false,
            prev_was_control_kw: false,
            parens: ParenBitStack::default(),
        }
    }

    #[inline]
    fn on_ident(&mut self, ident: &str) {
        self.prev_punct = PrevPunct::Other;
        let ilen = ident.len();
        self.allow_regex = !self.prev_was_dot
            && (2..=10).contains(&ilen)
            && jslex::is_regex_preceding_keyword(ident);
        self.prev_was_control_kw = !self.prev_was_dot
            && (2..=5).contains(&ilen)
            && matches!(ident, "if" | "while" | "for" | "with");
        self.prev_was_dot = false;
    }

    #[inline]
    fn on_value_lit(&mut self) {
        self.prev_punct = PrevPunct::Other;
        self.allow_regex = false;
        self.prev_was_dot = false;
        self.prev_was_control_kw = false;
    }

    #[inline]
    fn advance_ascii_non_ident(&mut self, text: &str, bytes: &[u8], i: usize, b: u8) -> usize {
        self.prev_punct = PrevPunct::Other;
        self.prev_was_dot = false;
        let was_control_kw = self.prev_was_control_kw;
        self.prev_was_control_kw = false;
        match b {
            b'"' | b'\'' => {
                self.allow_regex = false;
                scan_string_lit(text, bytes, i, b)
            }
            b'0'..=b'9' => {
                self.allow_regex = false;
                scan_number_lit(bytes, i)
            }
            b'/' => {
                if self.allow_regex {
                    self.allow_regex = false;
                    scan_regex_lit(text, bytes, i)
                } else {
                    self.allow_regex = true;
                    i + if bytes.get(i + 1) == Some(&b'=') {
                        2
                    } else {
                        1
                    }
                }
            }
            b'.' => {
                if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    self.allow_regex = false;
                    scan_number_lit(bytes, i)
                } else if bytes.get(i + 1) == Some(&b'.') && bytes.get(i + 2) == Some(&b'.') {
                    self.allow_regex = true;
                    i + 3
                } else {
                    self.prev_punct = PrevPunct::Dot;
                    self.allow_regex = false;
                    self.prev_was_dot = true;
                    i + 1
                }
            }
            b'?' => {
                if bytes.get(i + 1) == Some(&b'?') {
                    self.allow_regex = true;
                    i + if bytes.get(i + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    }
                } else if bytes.get(i + 1) == Some(&b'.')
                    && !bytes.get(i + 2).is_some_and(u8::is_ascii_digit)
                {
                    self.prev_punct = PrevPunct::Dot;
                    self.allow_regex = false;
                    self.prev_was_dot = true;
                    i + 2
                } else {
                    self.allow_regex = true;
                    i + 1
                }
            }
            b'{' | b',' => {
                self.prev_punct = PrevPunct::BraceOrComma;
                self.allow_regex = true;
                i + 1
            }
            b'(' => {
                self.parens.push(was_control_kw);
                self.allow_regex = true;
                i + 1
            }
            b')' => {
                self.allow_regex = self.parens.pop();
                i + 1
            }
            b']' => {
                self.allow_regex = false;
                i + 1
            }
            b'#' => {
                self.allow_regex = true;
                self.prev_was_dot = true;
                i + 1
            }
            b'+' | b'-' => {
                if bytes.get(i + 1) == Some(&b) {
                    self.allow_regex = false;
                    i + 2
                } else {
                    self.allow_regex = true;
                    i + if bytes.get(i + 1) == Some(&b'=') {
                        2
                    } else {
                        1
                    }
                }
            }
            _ => {
                self.allow_regex = true;
                i + 1
            }
        }
    }
}

/// Zero-allocation identifier scanner for inputs containing `/` (comments, division, or regexes)
/// without template literals (`` ` ``).
fn for_each_ident_kind_with_slash<'a>(
    text: &'a str,
    mut i: usize,
    f: &mut impl FnMut(usize, &'a str, IdentKind),
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut state = SlashScanState::new();
    let mut pending_key: Option<(usize, usize)> = None;

    while i < len {
        i = skip_slash_trivia(text, bytes, i);
        if i >= len {
            break;
        }
        let b = bytes[i];
        if let Some((p_start, p_end)) = pending_key.take() {
            let is_key = b == b':' && bytes.get(i + 1) != Some(&b':');
            let kind = if is_key {
                IdentKind::Property
            } else {
                IdentKind::Code
            };
            f(p_start, &text[p_start..p_end], kind);
        }

        if ASCII_IDENT_START[b as usize] {
            let start = i;
            i = scan_ident_end(text, bytes, i + 1);
            let ident = &text[start..i];
            match state.prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            state.on_ident(ident);
            continue;
        }
        if b == b'\\' {
            if let Some(after_esc) = try_consume_unicode_ident_escape(bytes, i) {
                let start = i;
                i = scan_ident_end(text, bytes, after_esc);
                let ident = &text[start..i];
                match state.prev_punct {
                    PrevPunct::Dot => f(start, ident, IdentKind::Property),
                    PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                    PrevPunct::Other => f(start, ident, IdentKind::Code),
                }
                state.on_ident(ident);
            } else {
                i += 1;
                state.prev_punct = PrevPunct::Other;
                state.allow_regex = true;
                state.prev_was_dot = false;
                state.prev_was_control_kw = false;
            }
            continue;
        }
        if b < 0x80 {
            i = state.advance_ascii_non_ident(text, bytes, i, b);
            continue;
        }
        let ch = text[i..].chars().next().expect("valid UTF-8");
        if jslex::is_ident_start(ch) {
            let start = i;
            i = scan_ident_end(text, bytes, i + ch.len_utf8());
            let ident = &text[start..i];
            match state.prev_punct {
                PrevPunct::Dot => f(start, ident, IdentKind::Property),
                PrevPunct::BraceOrComma => pending_key = Some((start, i)),
                PrevPunct::Other => f(start, ident, IdentKind::Code),
            }
            state.on_value_lit();
        } else {
            i += ch.len_utf8();
            state.prev_punct = PrevPunct::Other;
            state.allow_regex = true;
            state.prev_was_dot = false;
            state.prev_was_control_kw = false;
        }
    }

    if let Some((p_start, p_end)) = pending_key {
        f(p_start, &text[p_start..p_end], IdentKind::Code);
    }
}

/// Full [`jslex::Lexer`] fallback used when template literals (`` ` ``) are present.
fn for_each_ident_kind_lexer<'a>(text: &'a str, f: &mut impl FnMut(usize, &'a str, IdentKind)) {
    let bytes = text.as_bytes();
    let mut prev_punct = PrevPunct::Other;
    let mut pending_key_ident: Option<jslex::Token> = None;
    for tok in jslex::Lexer::new(text) {
        if tok.is_trivia() {
            continue;
        }
        if let Some(pending) = pending_key_ident.take() {
            let is_key = tok.kind == jslex::TokenKind::Punct
                && tok.text(text) == ":"
                && bytes.get(tok.end) != Some(&b':');
            let kind = if is_key {
                IdentKind::Property
            } else {
                IdentKind::Code
            };
            f(pending.start, pending.text(text), kind);
        }
        match tok.kind {
            jslex::TokenKind::Ident => {
                match prev_punct {
                    PrevPunct::Dot => f(tok.start, tok.text(text), IdentKind::Property),
                    PrevPunct::BraceOrComma => pending_key_ident = Some(tok),
                    PrevPunct::Other => f(tok.start, tok.text(text), IdentKind::Code),
                }
                prev_punct = PrevPunct::Other;
            }
            jslex::TokenKind::Punct => {
                prev_punct = match tok.text(text).as_bytes() {
                    b"." | b"?." => PrevPunct::Dot,
                    b"{" | b"," => PrevPunct::BraceOrComma,
                    _ => PrevPunct::Other,
                };
            }
            _ => {
                prev_punct = PrevPunct::Other;
            }
        }
    }
    if let Some(pending) = pending_key_ident {
        f(pending.start, pending.text(text), IdentKind::Code);
    }
}

/// Calls `f` with the byte offset, the text and the [kind](IdentKind) of every identifier.
///
/// An object literal's key is reported as a property, which is what it is. It is recognised by the
/// shape the printer emits — a name directly after `{` or `,` and directly before `:` — and a
/// *label* (`outer: for (;;)`) can wear that shape too when it opens a block. Confusing the two
/// only ever costs a name its rename, never its meaning, so the ambiguity is resolved towards
/// calling it a property.
fn for_each_ident_kind<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str, IdentKind)) {
    let bytes = text.as_bytes();
    let start = skip_leading_ascii_line_comments(bytes);
    let mut has_slash = false;
    for &b in &bytes[start..] {
        if b == b'`' {
            for_each_ident_kind_lexer(text, &mut f);
            return;
        }
        if b == b'/' {
            has_slash = true;
        }
    }
    if has_slash {
        for_each_ident_kind_with_slash(text, start, &mut f);
    } else {
        for_each_ident_kind_no_slash(text, start, &mut f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| nth_name(LOCAL_FIRST, REST, i)).collect()
    }

    #[test]
    fn the_alphabet_is_little_endian_and_shortest_first() {
        let generated = names(60);
        assert_eq!(generated[0], "a");
        assert_eq!(generated[25], "z");
        assert_eq!(generated[26], "A");
        assert_eq!(generated[51], "Z");
        assert_eq!(generated[52], "_");
        // 53 single character names, then the two character ones, last character fastest.
        assert_eq!(generated[53], "aa");
        assert_eq!(generated[54], "ab");
        assert!(
            generated.iter().collect::<BTreeSet<_>>().len() == 60,
            "names repeat"
        );
        assert!(generated.iter().all(|name| jsast::is_plain_ident(name)));
    }

    #[test]
    fn item_names_never_collide_with_local_ones() {
        let none = BTreeSet::new();
        let mut items = Names::items(&none);
        let mut locals = Names::locals(&none);
        let item_names: BTreeSet<String> = (0..200).map(|_| items.take()).collect();
        let local_names: BTreeSet<String> = (0..200).map(|_| locals.take()).collect();
        assert!(item_names.iter().all(|name| name.starts_with('$')));
        assert!(local_names.iter().all(|name| !name.starts_with('$')));
        assert!(item_names.is_disjoint(&local_names));
        assert!(local_names.iter().all(|name| !jsast::is_reserved(name)));
    }

    #[test]
    fn item_names_skip_link_generated_dollar_locals() {
        let item = |name: &str, js: &str| LinkItem {
            name: mires_object::item::JsName::new(name.to_owned()),
            kind: mires_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: mires_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: mires_object::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let items = [
            item("hot$h0", "function hot$h0() { return 1; }\n"),
            item("callee$h0", "function callee$h0(x) { return x; }\n"),
            item(
                "caller$h0",
                "function caller$h0(x) { let $b = 0; $l: for (;;) { return callee$h0(x) + hot$h0() + hot$h0(); } }\n",
            ),
        ];
        let refs: Vec<&LinkItem> = items.iter().collect();
        let program: String = items.iter().map(|item| item.js.clone()).collect();
        let renames = item_renames(&program, &refs);

        assert_eq!(renames["hot$h0"], "$a");
        assert_eq!(renames["callee$h0"], "$c");
        let out = apply_renames(&program, &renames);
        assert!(out.contains("let $b = 0;"), "the local moved:\n{out}");
        assert!(
            out.contains("return $c(x) + $a() + $a();"),
            "the call was shadowed:\n{out}"
        );
        assert_eq!(renamed_len(&program, &renames), out.len());
    }

    #[test]
    fn reserved_words_and_exclusions_are_skipped() {
        let excluded: BTreeSet<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        let mut names = Names::locals(&excluded);
        assert_eq!(names.take(), "c");
        assert_eq!(names.take(), "d");
        // `do`, `if`, `in` are reserved and cannot be handed out.
        let none = BTreeSet::new();
        let mut all = Names::locals(&none);
        let generated: BTreeSet<String> = (0..4000).map(|_| all.take()).collect();
        for word in ["do", "if", "in", "let", "new", "var", "for", "try"] {
            assert!(!generated.contains(word), "handed out `{word}`");
        }
    }

    #[test]
    fn the_scanner_skips_strings_comments_and_properties() {
        let mut seen = Vec::new();
        for_each_ident(
            r#"// alpha
let beta = obj.gamma + "delta" + 0x1f + eps;
"#,
            |_, ident| seen.push(ident.to_owned()),
        );
        assert_eq!(seen, ["let", "beta", "obj", "eps"]);
    }

    #[test]
    fn the_scanner_reads_an_object_key_as_a_property() {
        let mut code = Vec::new();
        let mut properties = Vec::new();
        for_each_ident_kind(
            "f({ exp: exp, mant: d.mant }, exp);",
            |_, ident, kind| match kind {
                IdentKind::Code => code.push(ident.to_owned()),
                IdentKind::Property => properties.push(ident.to_owned()),
            },
        );
        // The two `exp`s in value position are names; the one before the `:` is a key.
        assert_eq!(code, ["f", "exp", "d", "exp"]);
        assert_eq!(properties, ["exp", "mant", "mant"]);
    }

    #[test]
    fn an_item_sharing_a_name_with_a_field_keeps_it() {
        // `compiler_builtins` exports `exp`, and `core`'s float formatter reads a `Decoded::exp`.
        // Renaming the item would rewrite the field with it, and every read would answer
        // `undefined` — so the item keeps its name and only the other one shortens.
        let item = |name: &str, js: &str| LinkItem {
            name: mires_object::item::JsName::new(name.to_owned()),
            kind: mires_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: mires_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: mires_object::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let items = [
            item("exp", "function exp(x) { return x; }\n"),
            item("helper", "function helper(d) { return { exp: d.exp }; }\n"),
        ];
        let refs: Vec<&LinkItem> = items.iter().collect();
        let program: String = items.iter().map(|item| item.js.clone()).collect();
        let out = apply_renames(&program, &item_renames(&program, &refs));
        assert!(out.contains("function exp(x)"), "`exp` was renamed:\n{out}");
        assert!(
            out.contains("{ exp: d.exp }"),
            "the field was rewritten:\n{out}"
        );
        assert!(
            !out.contains("function helper"),
            "`helper` was not renamed:\n{out}"
        );
    }

    /// A split program is several files printed out of one item set, so the map is computed over
    /// the concatenation and applied to each file. What must hold is that a name defined in one
    /// file and imported by another comes out spelled the same way in both, which is what the
    /// import clause being ordinary text buys.
    #[test]
    fn one_map_spells_a_shared_name_the_same_way_in_every_file() {
        let item = |name: &str, js: &str| LinkItem {
            name: mires_object::item::JsName::new(name.to_owned()),
            kind: mires_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: mires_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: mires_object::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let items = [
            item("shared$h0", "function shared$h0(x) { return x + 1; }\n"),
            item(
                "island_a$h0",
                "function island_a$h0() { return shared$h0(1); }\n",
            ),
            item(
                "island_b$h0",
                "function island_b$h0() { return shared$h0(2); }\n",
            ),
            item(
                "$chunk$shared",
                "import { shared$h0 } from \"./shared.js\";\n",
            ),
        ];
        let refs: Vec<&LinkItem> = items.iter().collect();
        let shared_file = items[0].js.clone();
        let island_file = format!("{}{}", items[3].js, items[1].js);
        let corpus = format!("{shared_file}{island_file}");

        let renames = item_renames(&corpus, &refs);
        let short = renames
            .get("shared$h0")
            .expect("the shared item was renamed")
            .clone();
        let shared_out = apply_renames(&shared_file, &renames);
        let island_out = apply_renames(&island_file, &renames);

        assert!(
            shared_out.contains(&format!("function {short}(")),
            "the definition:\n{shared_out}"
        );
        assert!(
            island_out.contains(&format!("import {{ {short} }} from \"./shared.js\"")),
            "the import:\n{island_out}"
        );
        assert!(
            island_out.contains(&format!("return {short}(1)")),
            "the call:\n{island_out}"
        );
    }

    /// An enum variant's name is a string literal in the emitted program (`value::EnumRepr`), and a
    /// variant may be called anything a Rust identifier may. Both renaming passes have to leave it
    /// alone, or a `switch` would compare a tag against a name the constructor no longer builds.
    #[test]
    fn a_variant_tag_string_is_never_renamed() {
        let item = |name: &str, js: &str| LinkItem {
            name: mires_object::item::JsName::new(name.to_owned()),
            kind: mires_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: mires_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: mires_object::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        // An item named exactly like a variant, so that a pass that did not skip strings would
        // rewrite the tag with it.
        let items = [
            item("Some", "function Some(x) { return x; }\n"),
            item(
                "read",
                "function read(o) { return o.TAG === \"Some\" ? o._0 : Some(0); }\n",
            ),
        ];
        let refs: Vec<&LinkItem> = items.iter().collect();
        let program: String = items.iter().map(|item| item.js.clone()).collect();
        let out = apply_renames(&program, &item_renames(&program, &refs));
        assert!(
            out.contains(r#"o.TAG === "Some""#),
            "a tag was rewritten:\n{out}"
        );

        // The local pass renames the AST, where a tag is a string and `TAG` an object key.
        let mut decl = jsast::function(
            "build$h0",
            vec!["payload".into()],
            vec![jsast::ret(jsast::object(vec![
                ("TAG".to_owned(), jsast::string("Some")),
                ("_0".to_owned(), jsast::id("payload")),
            ]))],
        );
        shorten_locals_in(&mut decl);
        let text = jsast::stmt_to_string(&decl);
        assert!(text.contains(r#"TAG: "Some""#), "the tag moved:\n{text}");
        assert!(
            !text.contains("payload"),
            "the parameter was not renamed:\n{text}"
        );
    }

    #[test]
    fn the_scanner_survives_escapes_and_slashes() {
        let mut seen = Vec::new();
        for_each_ident(r#"a = "x\"b" / c; d = "e"; // f"#, |_, ident| {
            seen.push(ident.to_owned())
        });
        assert_eq!(seen, ["a", "c", "d"]);
    }

    #[test]
    fn locals_are_renamed_and_free_names_are_not() {
        // function f$h0(acc, n) { let t = acc; return __rt.add(t, n); }
        let mut decl = jsast::function(
            "f$h0",
            vec!["acc".into(), "n".into()],
            vec![
                jsast::let_("t", jsast::id("acc")),
                jsast::ret(jsast::rt_call("add", vec![jsast::id("t"), jsast::id("n")])),
            ],
        );
        shorten_locals_in(&mut decl);
        assert_eq!(
            jsast::stmt_to_string(&decl),
            "function f$h0(a, b) {\n  let c = a;\n  return __rt.add(c, b);\n}\n"
        );
    }

    #[test]
    fn item_renaming_rebases_source_map_columns() {
        let program = "function long$h0(){let x=\"😀\";return long$h0()}\n";
        let second = program.rfind("long$h0").unwrap();
        let second_start = program[..second].encode_utf16().count() as u32;
        let second_end = second_start + "long$h0".encode_utf16().count() as u32;
        let map = ItemMap {
            sources: vec!["source.rs".to_owned()],
            names: vec!["crate::long".to_owned()],
            segments: vec![
                mires_object::item::MapSegment {
                    line: 0,
                    col: second_start,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: Some(0),
                },
                mires_object::item::MapSegment {
                    line: 0,
                    col: second_end,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: None,
                },
            ],
        };
        let renames = BTreeMap::from([("long$h0".to_owned(), "$a".to_owned())]);

        let (renamed, map) = apply_renames_mapped(program, &map, &renames);
        let renamed_second = renamed.rfind("$a").unwrap();
        let expected_start = renamed[..renamed_second].encode_utf16().count() as u32;

        assert_eq!(renamed, "function $a(){let x=\"😀\";return $a()}\n");
        assert_eq!(map.segments[0].col, expected_start);
        assert_eq!(map.segments[1].col, expected_start + 2);
        assert_eq!(map.names, ["crate::long"]);
    }

    #[test]
    fn local_renaming_moves_source_map_name_keys() {
        let mut decl = jsast::function(
            "f$h0",
            vec!["payload".into()],
            vec![jsast::ret(jsast::id("payload"))],
        );
        let renames = shorten_locals_in(&mut decl);
        let mut names = vec![("payload".to_owned(), "payload".to_owned())];

        rename_source_names(&mut names, &renames);

        assert_eq!(names, [("a".to_owned(), "payload".to_owned())]);
    }

    #[test]
    fn a_local_never_takes_a_name_the_body_already_mentions() {
        // `a` is a free identifier here (an item this function calls), so no local may become `a`.
        let mut decl = jsast::function(
            "f$h0",
            vec!["x".into()],
            vec![jsast::ret(jsast::call(
                jsast::id("a"),
                vec![jsast::id("x")],
            ))],
        );
        shorten_locals_in(&mut decl);
        assert_eq!(
            jsast::stmt_to_string(&decl),
            "function f$h0(b) {\n  return a(b);\n}\n"
        );
    }

    #[test]
    fn labels_get_their_own_namespace() {
        let mut decl = jsast::function(
            "f$h0",
            vec!["x".into()],
            vec![jsast::loop_forever(
                "bb0",
                vec![jsast::Stmt::Break(Some("bb0".into()))],
            )],
        );
        shorten_locals_in(&mut decl);
        // The parameter took `a`; the label starts the alphabet again and takes `a` too.
        assert_eq!(
            jsast::stmt_to_string(&decl),
            "function f$h0(a) {\n  a: for (;;) {\n    break a;\n  }\n}\n"
        );
    }

    #[test]
    fn a_raw_expr_stops_the_renaming_of_its_item() {
        let mut decl = jsast::function(
            "f$h0",
            vec!["x".into()],
            vec![jsast::ret(jsast::raw_expr("x"))],
        );
        let before = jsast::stmt_to_string(&decl);
        shorten_locals_in(&mut decl);
        assert_eq!(jsast::stmt_to_string(&decl), before);
    }

    #[test]
    fn the_hottest_name_gets_the_shortest() {
        // Three locals, used 1, 5 and 2 times. Parameters come first regardless.
        let body = vec![
            jsast::let_("cold", jsast::num(0)),
            jsast::let_("hot", jsast::num(0)),
            jsast::let_("warm", jsast::num(0)),
            jsast::expr_stmt(jsast::assign(
                AssignTarget::ident("hot"),
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                    jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("warm")),
                ),
            )),
        ];
        let mut decl = jsast::function("f$h0", vec!["p".into()], body);
        shorten_locals_in(&mut decl);
        let text = jsast::stmt_to_string(&decl);
        assert!(text.starts_with("function f$h0(a) {"), "{text}");
        assert!(
            text.contains("let d = 0;\n  let b = 0;\n  let c = 0;"),
            "{text}"
        );
    }

    #[test]
    fn shorten_locals_respects_explicit_minify_mode() {
        let make_decl = || {
            (
                jsast::function(
                    "f$h0",
                    vec!["payload".into()],
                    vec![jsast::ret(jsast::id("payload"))],
                ),
                vec![("payload".to_owned(), "payload".to_owned())],
            )
        };

        let (mut off_decl, mut off_names) = make_decl();
        shorten_locals_decl(&mut off_decl, &mut off_names, MinifyMode::Off);
        assert_eq!(
            jsast::stmt_to_string(&off_decl),
            "function f$h0(payload) {\n  return payload;\n}\n"
        );
        assert_eq!(off_names, [("payload".to_owned(), "payload".to_owned())]);

        for mode in [MinifyMode::Locals, MinifyMode::All] {
            let (mut on_decl, mut on_names) = make_decl();
            shorten_locals_decl(&mut on_decl, &mut on_names, mode);
            assert_eq!(
                jsast::stmt_to_string(&on_decl),
                "function f$h0(a) {\n  return a;\n}\n"
            );
            assert_eq!(on_names, [("a".to_owned(), "payload".to_owned())]);
        }
    }

    #[test]
    fn item_names_never_collide_with_inline_runtime_prefix() {
        let excluded = BTreeSet::new();
        let mut gen = Names::items(&excluded);
        for _ in 0..5_000 {
            let name = gen.take();
            assert!(
                !name.starts_with(RUNTIME_INLINE_PREFIX),
                "generated item name `{name}` collides with inline runtime prefix `{RUNTIME_INLINE_PREFIX}`"
            );
        }
    }

    #[test]
    fn shorten_locals_len_delta_matches_clone_and_shorten() {
        let decl = jsast::function(
            "fn$h1",
            vec!["alpha_param".into(), "beta_param".into()],
            vec![
                jsast::lets(vec![
                    ("long_counter".into(), Some(jsast::num(0.0))),
                    ("accum_total".into(), Some(jsast::id("alpha_param"))),
                ]),
                jsast::loop_forever(
                    "outer_loop",
                    vec![
                        Stmt::If(
                            jsast::binary(
                                jsast::BinOp::Ge,
                                jsast::id("long_counter"),
                                jsast::id("beta_param"),
                            ),
                            vec![Stmt::Break(Some("outer_loop".into()))],
                            None,
                        ),
                        Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident("accum_total"),
                            jsast::binary(
                                jsast::BinOp::Add,
                                jsast::id("accum_total"),
                                jsast::id("long_counter"),
                            ),
                        )),
                        Stmt::ExprStmt(jsast::assign(
                            AssignTarget::ident("long_counter"),
                            jsast::binary(
                                jsast::BinOp::Add,
                                jsast::id("long_counter"),
                                jsast::num(1.0),
                            ),
                        )),
                    ],
                ),
                Stmt::TryCatch {
                    body: vec![jsast::ret(jsast::id("accum_total"))],
                    binding: "caught_err".into(),
                    handler: vec![Stmt::Throw(jsast::id("caught_err"))],
                },
            ],
        );
        let raw = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Es2018,
        )
        .len() as isize;
        let delta =
            shorten_locals_len_delta(&decl, EcmaTarget::Es2018).expect("no ES2018 logical assign");
        let mut cloned = decl;
        shorten_locals_for_measurement(&mut cloned);
        let exact = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&cloned),
            jsast::Style::Compact,
            EcmaTarget::Es2018,
        )
        .len() as isize;
        assert_eq!(raw + delta, exact);
    }

    #[test]
    fn shorten_locals_len_delta_matches_across_two_char_names_and_exclusions() {
        // 80 locals crosses the 53-entry 1-char boundary into 2-char names; include a free call
        // to `ab` so the two paths must skip the exact same 2-char identifier in little-endian order.
        let mut decls = Vec::new();
        let mut sum = jsast::call(jsast::id("ab"), Vec::new());
        for idx in 0..80 {
            let name = format!("local_var_{idx:02}");
            decls.push((name.clone(), Some(jsast::num(idx as f64))));
            sum = jsast::binary(jsast::BinOp::Add, sum, jsast::id(name));
        }
        let decl = jsast::function("many$h1", vec![], vec![jsast::lets(decls), jsast::ret(sum)]);
        let raw = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
        )
        .len() as isize;
        let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");
        let mut cloned = decl;
        shorten_locals_for_measurement(&mut cloned);
        let exact = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&cloned),
            jsast::Style::Compact,
            EcmaTarget::Latest,
        )
        .len() as isize;
        assert_eq!(raw + delta, exact);
    }

    #[test]
    fn uninitialized_lets_sort_canonically_while_preserving_init_order() {
        // Verify `cmp_canonical_ident` matches `nth_name_into` strictly across 1- and 2-char names.
        let generated = names(400);
        for window in generated.windows(2) {
            assert_eq!(
                cmp_canonical_ident(&window[0], &window[1]),
                std::cmp::Ordering::Less,
                "canonical order mismatch between `{}` and `{}`",
                window[0],
                window[1]
            );
        }

        // Mix uninitialized runs with side-effecting initializers inside `Stmt::Lets` and
        // adjacent uninitialized `Stmt::Let` statements.
        // Frequencies (descending): `hot` (5) -> `b`, `warm` (4) -> `c`, `mid` (3) -> `d`,
        // `cool` (2) -> `e`, `first_init` (2) -> `f`, `second_init` (2) -> `g`, `cold` (1) -> `h`,
        // `tail_b` (1) -> `i`, `tail_a` (1) -> `j` (param `p` -> `a`).
        let mut decl = jsast::function(
            "sort_lets$h0",
            vec!["p".into()],
            vec![
                jsast::lets(vec![
                    ("cold".into(), None),
                    ("hot".into(), None),
                    ("cool".into(), None),
                    (
                        "first_init".into(),
                        Some(jsast::call(jsast::id("side1"), vec![jsast::id("p")])),
                    ),
                    (
                        "second_init".into(),
                        Some(jsast::call(
                            jsast::id("side2"),
                            vec![jsast::id("first_init")],
                        )),
                    ),
                    ("mid".into(), None),
                    ("warm".into(), None),
                ]),
                Stmt::Let("tail_b".into(), None),
                Stmt::Let("tail_a".into(), None),
                jsast::ret(jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                        jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                    ),
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::binary(jsast::BinOp::Add, jsast::id("warm"), jsast::id("warm")),
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::id("warm"),
                            jsast::binary(
                                jsast::BinOp::Add,
                                jsast::binary(
                                    jsast::BinOp::Add,
                                    jsast::id("mid"),
                                    jsast::id("mid"),
                                ),
                                jsast::binary(
                                    jsast::BinOp::Add,
                                    jsast::id("cool"),
                                    jsast::id("second_init"),
                                ),
                            ),
                        ),
                    ),
                )),
            ],
        );
        let raw_len = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
        )
        .len() as isize;
        let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");

        shorten_locals_in(&mut decl);
        let compact = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
        );
        // Contiguous uninitialized runs before and after the initializers are sorted (`b,f,h` and
        // `c,d`), while `side1(a)` strictly precedes `side2(...)` in evaluation order, and adjacent
        // uninitialized `Stmt::Let` statements are sorted (`i;let j` -> `let i;let j`).
        assert!(
            compact.contains("let b,e,h,f=side1(a),g=side2(f),c,d;let i;let j;"),
            "unexpected canonical let ordering:\n{compact}"
        );
        assert_eq!(raw_len + delta, compact.len() as isize);
    }

    #[test]
    fn es2020_emits_bigint_literals_and_lowers_logical_assignments() {
        let decl = jsast::function(
            "es2020_case$h0",
            vec!["flag_input".into()],
            vec![
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Or,
                    jsast::AssignTarget::ident("flag_input"),
                    jsast::bigint(0u32),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::And,
                    jsast::AssignTarget::ident("flag_input"),
                    jsast::bigint(42u32),
                )),
                jsast::ret(jsast::id("flag_input")),
            ],
        );

        let es2018 = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Es2018,
        );
        let es2020 = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Es2020,
        );
        let latest = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
        );

        assert!(
            es2018.contains("BigInt(\"0\")") && !es2018.contains("0n"),
            "{es2018}"
        );
        assert!(
            !es2018.contains("||=") && !es2018.contains("&&="),
            "{es2018}"
        );

        assert!(es2020.contains("0n") && es2020.contains("42n"), "{es2020}");
        assert!(!es2020.contains("BigInt("), "{es2020}");
        assert!(
            !es2020.contains("||=") && !es2020.contains("&&="),
            "{es2020}"
        );

        assert!(
            latest.contains("||=0n") && latest.contains("&&=42n"),
            "{latest}"
        );

        // Both ES2018 and ES2020 lower `&&=`/`||=` (duplicating the LHS), so
        // `shorten_locals_len_delta` must bail out to `None` while `Latest` returns `Some`.
        assert_eq!(shorten_locals_len_delta(&decl, EcmaTarget::Es2018), None);
        assert_eq!(shorten_locals_len_delta(&decl, EcmaTarget::Es2020), None);
        assert!(shorten_locals_len_delta(&decl, EcmaTarget::Latest).is_some());

        // Without logical assignments, `Es2020` computes the exact delta directly.
        let pure_bigint = jsast::function(
            "pure_bi$h0",
            vec!["long_param_name".into()],
            vec![jsast::ret(jsast::binary(
                jsast::BinOp::Add,
                jsast::id("long_param_name"),
                jsast::bigint(0u32),
            ))],
        );
        let raw_len = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&pure_bigint),
            jsast::Style::Compact,
            EcmaTarget::Es2020,
        )
        .len() as isize;
        let delta = shorten_locals_len_delta(&pure_bigint, EcmaTarget::Es2020).expect("delta");
        let mut cloned = pure_bigint;
        shorten_locals_for_measurement(&mut cloned);
        let exact = jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&cloned),
            jsast::Style::Compact,
            EcmaTarget::Es2020,
        )
        .len() as isize;
        assert_eq!(raw_len + delta, exact);
    }

    #[test]
    fn single_pass_fragment_scan_matches_three_pass_reference_on_collisions() {
        // Reference 3-pass implementation mirroring the pre-optimization algorithm verbatim.
        fn reference_item_renames(corpus: &str, items: &[&LinkItem]) -> BTreeMap<String, String> {
            let mut renamable: BTreeSet<String> = BTreeSet::new();
            let mut kept: BTreeSet<String> = BTreeSet::new();
            for item in items {
                let name = item.name.as_str().to_owned();
                if item.linkage.fixed_name().is_some() {
                    kept.insert(name);
                } else {
                    renamable.insert(name);
                }
            }
            if renamable.is_empty() {
                return BTreeMap::new();
            }
            let mut properties: BTreeSet<&str> = BTreeSet::new();
            for_each_ident_kind(corpus, |_, ident, kind| {
                if kind == IdentKind::Property {
                    properties.insert(ident);
                }
            });
            renamable.retain(|name| !properties.contains(name.as_str()));
            if renamable.is_empty() {
                return BTreeMap::new();
            }
            for_each_ident(corpus, |_, ident| {
                if ident.starts_with('$') && !renamable.contains(ident) {
                    kept.insert(ident.to_owned());
                }
            });
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for_each_ident(corpus, |_, ident| {
                if renamable.contains(ident) {
                    *counts.entry(ident).or_default() += 1;
                }
            });
            let mut order: Vec<(&str, usize)> = counts.into_iter().collect();
            order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let mut names = Names::items(&kept);
            order
                .into_iter()
                .map(|(name, _)| (name.to_owned(), names.take()))
                .collect()
        }

        let mk_item = |name: &str, js: &str, fixed: bool| LinkItem {
            name: mires_object::item::JsName::new(name.to_owned()),
            kind: mires_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: if fixed {
                mires_object::item::Linkage::exported(mires_object::item::JsName::new(
                    name.to_owned(),
                ))
            } else {
                mires_object::item::Linkage::internal()
            },
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: mires_object::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        // Exercises:
        // - ordinary property collision (`exp` in `{ exp: exp }` and `d.exp`);
        // - `$`-prefixed item colliding with a property (`$a` is declared in item 0 and read as
        //   `obj.$a` in item 3 -> excluded from renamable AND reserved in `kept` so no other item
        //   receives `$a`!);
        // - `$`-prefixed non-item local (`$b`) reserving `$b`;
        // - `$`-prefixed item (`$only_prop`) that appears ONLY as a property (never in code);
        // - fixed-name export (`entry`);
        // - zero-occurrence item (`ghost$h9`).
        let items = [
            mk_item("$a", "function $a(x) { return x + 1; }\n", false),
            mk_item("exp", "function exp(x) { return x; }\n", false),
            mk_item("hot$h1", "function hot$h1(x) { return exp(x) + $a(x); }\n", false),
            mk_item(
                "warm$h2",
                "function warm$h2(obj) { let $b = 1; return hot$h1(obj.$a) + hot$h1(obj?.$only_prop) + { exp: exp, k: obj.exp }.exp + $b; }\n",
                false,
            ),
            mk_item("$only_prop", "", false),
            mk_item("ghost$h9", "", false),
            mk_item(
                "entry",
                "function entry(x) { return warm$h2(x) + hot$h1(x) + \"hot$h1\"; }\n",
                true,
            ),
        ];
        let refs: Vec<&LinkItem> = items.iter().collect();
        let corpus: String = items.iter().map(|it| it.js.as_str()).collect();

        let expected = reference_item_renames(&corpus, &refs);
        let single_corpus = item_renames(&corpus, &refs);
        assert_eq!(single_corpus, expected);

        let renamable: BTreeSet<&str> = items
            .iter()
            .filter(|it| it.linkage.fixed_name().is_none())
            .map(|it| it.name.as_str())
            .collect();
        let kept: BTreeSet<&str> = items
            .iter()
            .filter(|it| it.linkage.fixed_name().is_some())
            .map(|it| it.name.as_str())
            .collect();
        let scans: Vec<ItemRenameScan<'_>> = items
            .iter()
            .map(|it| scan_js_for_renames(&it.js, |id| renamable.contains(id)))
            .collect();
        let split_result = finalize_item_renames(renamable, kept, scans);
        assert_eq!(split_result, expected);
        assert!(!split_result.contains_key("exp"));
        assert!(!split_result.contains_key("$a"));
        assert!(!split_result.contains_key("$only_prop"));
        assert!(!split_result.contains_key("ghost$h9"));
        assert_eq!(split_result["hot$h1"], "$c");
        assert_eq!(split_result["warm$h2"], "$d");
    }

    #[test]
    fn apply_renames_mapped_with_matches_empty_and_multiline_utf16_maps() {
        let program = "function alpha$h0(x){\n  const s=\"😀\";\n  return alpha$h0(x)+beta$h1(s)+obj.alpha$h0;\n}\n";
        let renames = BTreeMap::from([
            ("alpha$h0".to_owned(), "$a".to_owned()),
            ("beta$h1".to_owned(), "$b".to_owned()),
        ]);

        // Empty source map takes the byte-slice fast path without UTF-16 position scanning.
        let empty_map = ItemMap::default();
        let (fast_js, fast_map) = apply_renames_mapped_with(program, &empty_map, |id| {
            renames.get(id).map(String::as_str)
        });
        assert_eq!(fast_js, apply_renames(program, &renames));
        assert_eq!(fast_map, empty_map);

        // Non-empty multi-line + emoji source map matches exact UTF-16 rebased columns.
        let line2 = program.lines().nth(2).unwrap();
        let col_alpha = line2.find("alpha$h0").unwrap() as u32;
        let col_beta = line2.find("beta$h1").unwrap() as u32;
        let col_prop = line2.find("obj.alpha$h0").unwrap() as u32;
        let seg = |line, col| mires_object::item::MapSegment {
            line,
            col,
            source: 0,
            src_line: line,
            src_col: col,
            name: Some(0),
        };
        let map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec!["alpha".to_owned()],
            segments: vec![
                seg(0, 9),
                seg(1, 8),
                seg(2, col_alpha),
                seg(2, col_beta),
                seg(2, col_prop),
            ],
        };
        let (mapped_js, mapped) = apply_renames_mapped(program, &map, &renames);
        let (mapped_with_js, mapped_with) =
            apply_renames_mapped_with(program, &map, |id| renames.get(id).map(String::as_str));
        assert_eq!(mapped_js, fast_js);
        assert_eq!(mapped_with_js, mapped_js);
        assert_eq!(mapped_with, mapped);

        let out_line2 = mapped_js.lines().nth(2).unwrap();
        assert!(out_line2[mapped.segments[2].col as usize..].starts_with("$a(x)"));
        assert!(out_line2[mapped.segments[3].col as usize..].starts_with("$b(s)"));
        assert!(out_line2[mapped.segments[4].col as usize..].starts_with("obj.alpha$h0"));
    }

    #[test]
    fn fast_ident_scanners_match_jslex_lexer_exhaustively() {
        let deep_parens = format!(
            "{}x{}/y + if ({}c{}) /re/g.test(z)",
            "(".repeat(70),
            ")".repeat(70),
            "(".repeat(68),
            ")".repeat(68)
        );
        let cases = [
            // No-slash cases (plus leading ASCII `//` comments)
            "function f$h0(a,b){let c=a?.b+a?.5+a??.5+a??.foo+0x1f+0b101n+0o77+1e-5+1..toString()+...xs;return{k:c,m : 1,n::2,o};}",
            "\n// crate::mod::item\n// second header\nfunction g$h1(x){return \"hello\\n\\\"😀\\\"\" + 'it\\'s' + π + \\u0061 + \\u{62};}\n",
            "{ trailing_key",
            "let x = { a\u{00a0}: 1, b\u{2028}: 2 };",
            // Slash cases: comments, division, regexes, control headers, `#`, `++`/`--`
            "function s$h0(a,b){/* block */let c=a/b;c/=2;return /abc[\\/]/gi.test(s)+a++/b+a+++b;}",
            "if (cond) /re/u.exec(x); while ((a + b) / c) /re2/g; obj.return / x; this.#return / y;",
            "function c$h0(){return { a /* mid */ : a, b // eol\n : b, c :: c };}",
            "// unicode sep\u{2028}after_sep(x);",
            "a = \"x\\\"b\" / c; d = \"e/f\"; // f",
            &deep_parens,
            // Template literal fallback
            "function t$h0(x){return `a ${x + /re/g} ${ { k: x } }`; }",
        ];
        for case in cases {
            let mut fast = Vec::new();
            for_each_ident_kind(case, |at, ident, kind| fast.push((at, ident, kind)));
            let mut reference = Vec::new();
            for_each_ident_kind_lexer(case, &mut |at, ident, kind| {
                reference.push((at, ident, kind))
            });
            assert_eq!(fast, reference, "scanner mismatch on:\n{case}");
        }
    }

    #[test]
    fn local_and_item_name_generators_match_reference_across_3char_boundary() {
        // Locals across 1-, 2-, and 3-char boundaries (4,000 names).
        let excluded_list = ["a", "_", "aa", "ab", "_a", "aaa", "aab", "Math", "__rt"];
        let excluded: BTreeSet<String> = excluded_list.iter().map(|s| (*s).to_owned()).collect();
        let mut ref_locals = Names::locals(&excluded);
        let mut collect = Collect::default();
        for &name in &excluded_list {
            collect.used(name);
        }
        let mut fast_locals = LocalNameGen::from_collect(&collect, Some("own_fn"));
        for idx in 0..4_000 {
            let expected = ref_locals.take();
            let got = fast_locals
                .next_name(Some(&collect), Some("own_fn"))
                .as_str()
                .to_owned();
            assert_eq!(got, expected, "local name mismatch at index {idx}");
        }

        // Items across 1-, 2-, and 3-char boundaries (10,000 names).
        let kept_list = ["$a", "$b", "$aa", "$ab", "$aaa", "$_a", "plain_export"];
        let kept: BTreeSet<String> = kept_list.iter().map(|s| (*s).to_owned()).collect();
        let mut ref_items = Names::items(&kept);
        let mut kept_dollar = StrSet::default();
        for &name in &kept_list {
            if name.starts_with('$') {
                kept_dollar.insert(name);
            }
        }
        let mut next = 0usize;
        for idx in 0..10_000 {
            let expected = ref_items.take();
            let got = next_item_name_fast(&mut next, &kept_dollar)
                .as_str()
                .to_owned();
            assert_eq!(got, expected, "item name mismatch at index {idx}");
        }
    }

    #[test]
    fn shorten_locals_handles_zero_locals_catch_collision_and_let_before_arrow_param() {
        // 1. Zero declared locals / module const without arrows is a clean no-op.
        let mut no_locals = jsast::function(
            "empty$h0",
            vec![],
            vec![jsast::ret(jsast::call(jsast::id("other$h1"), vec![]))],
        );
        let before = jsast::stmt_to_string(&no_locals);
        shorten_locals_for_measurement(&mut no_locals);
        assert_eq!(jsast::stmt_to_string(&no_locals), before);
        assert_eq!(
            shorten_locals_len_delta(&no_locals, EcmaTarget::Latest),
            Some(0)
        );

        // 2. `let x = 1; const f = (x) => x;` keeps `x` out of `params` (first declared as `let`).
        let mut let_then_arrow = jsast::function(
            "lta$h0",
            vec!["p0".into()],
            vec![
                jsast::let_("x", jsast::num(1.0)),
                jsast::const_(
                    "cb",
                    Expr::Arrow(
                        vec!["x".into()],
                        jsast::ArrowBody::Expr(Box::new(jsast::id("x"))),
                    ),
                ),
                jsast::ret(jsast::call(jsast::id("cb"), vec![jsast::id("p0")])),
            ],
        );
        shorten_locals_for_measurement(&mut let_then_arrow);
        // `p0` -> `a` (param), `x` (count 3) -> `b`, `cb` (count 2) -> `c`.
        assert_eq!(
            jsast::stmt_to_string(&let_then_arrow),
            "function lta$h0(a) {\n  let b = 1;\n  const c = (b) => b;\n  return c(a);\n}\n"
        );

        // 3. Catch binding colliding with a parameter leaves `err` unrenamed while consuming a slot.
        let mut catch_param = jsast::function(
            "cp$h0",
            vec!["err".into(), "other".into()],
            vec![Stmt::TryCatch {
                body: vec![jsast::ret(jsast::id("other"))],
                binding: "err".into(),
                handler: vec![Stmt::Throw(jsast::id("err"))],
            }],
        );
        shorten_locals_for_measurement(&mut catch_param);
        // `err` consumes slot 0 (`a`), skipped because catch binding; `other` gets slot 1 (`b`).
        assert!(
            jsast::stmt_to_string(&catch_param).contains("function cp$h0(err, b)"),
            "{}",
            jsast::stmt_to_string(&catch_param)
        );

        // 4. Already-canonical uninitialized `let`s still sort canonically.
        let mut canonical_uninit = jsast::function(
            "cu$h0",
            vec![],
            vec![
                Stmt::Let("b".into(), None),
                Stmt::Let("a".into(), None),
                jsast::ret(jsast::binary(
                    jsast::BinOp::Add,
                    jsast::id("a"),
                    jsast::id("a"),
                )),
            ],
        );
        shorten_locals_for_measurement(&mut canonical_uninit);
        assert_eq!(
            jsast::stmt_to_string(&canonical_uninit),
            "function cu$h0() {\n  let a;\n  let b;\n  return a + a;\n}\n"
        );
    }

    #[test]
    fn item_rename_scan_merge_and_eq_are_order_independent() {
        let names: Vec<String> = (0..40).map(|i| format!("sym_{i:02}$h{i:016x}")).collect();
        let js_a: String = names[..25]
            .iter()
            .map(|n| format!("function {n}(){{return {n}();}}\n"))
            .collect();
        let js_b: String = names[15..]
            .iter()
            .map(|n| format!("function {n}(){{return {n}();}}\n"))
            .collect();
        let set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
        let mut ab = scan_js_for_renames(&js_a, |id| set.contains(id));
        ab.merge(scan_js_for_renames(&js_b, |id| set.contains(id)));
        let mut ba = scan_js_for_renames(&js_b, |id| set.contains(id));
        ba.merge(scan_js_for_renames(&js_a, |id| set.contains(id)));
        assert_eq!(ab, ba);
    }

    #[test]
    fn apply_renames_and_noinline_annotates_only_direct_call_sites_and_rebases_maps() {
        let js = "function helper_long(x){for(let i=0;i<x;i++){}return x;}\n\
                  function entry(v){const a=helper_long(v);const b=/*#__NOINLINE__*/helper_long(v);const c=new helper_long(v);return a+b+c;}\n";
        assert!(js_contains_loop_keyword(js));
        assert!(!js_contains_loop_keyword(
            "function plain(){return \"for while do\";}"
        ));
        let map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: Vec::new(),
            segments: vec![mires_object::item::MapSegment {
                line: 1,
                col: 41, // `;const b=...`
                source: 0,
                src_line: 1,
                src_col: 0,
                name: None,
            }],
        };
        let (out, rebased) = apply_renames_and_noinline_mapped_with(
            js,
            &map,
            |id| (id == "helper_long").then_some("$a"),
            |id| id == "helper_long",
        );
        assert!(out.starts_with("function $a(x){"), "{out}");
        assert!(out.contains("const a=/*#__NOINLINE__*/$a(v);"), "{out}");
        assert!(out.contains("const b=/*#__NOINLINE__*/$a(v);"), "{out}");
        assert!(!out.contains("/*#__NOINLINE__*//*#__NOINLINE__*/"), "{out}");
        assert!(out.contains("const c=new $a(v);"), "{out}");
        // Line 1: `helper_long` (11) -> `/*#__NOINLINE__*/$a` (19): +8 cols before col 41 -> 49.
        assert_eq!(rebased.segments[0].col, 49);
    }
}
