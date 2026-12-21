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

mod alphabet;
mod items;
mod locals;
mod scan;

#[cfg(test)]
mod tests;

pub use items::{
    apply_renames, apply_renames_and_noinline_mapped_with, apply_renames_mapped,
    apply_renames_mapped_with, apply_renames_with, finalize_item_renames,
    finalize_item_renames_with_single_use, item_renames, js_contains_loop_keyword, renamed_len,
    scan_js_for_renames, ItemRenameScan,
};
pub use locals::{shorten_locals_decl, shorten_locals_for_measurement, shorten_locals_len_delta};
pub use scan::for_each_ident;
