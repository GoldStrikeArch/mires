//! The initialization order of module level bindings, cycles among `static`s included.
//!
//! # What a binding's initializer reads
//!
//! A `static` is printed as one declaration, `let NAME = <value>;`, by both producers
//! (`backend/src/base.rs::codegen_static` and the JIR lane's `lower_static`). Its value was
//! const-evaluated by rustc, so the initializer is a literal: an object or array literal built out
//! of numbers, strings and the names of other items. A name in it is always a *reference*, never a
//! read of what the named binding holds: a reference to a `static` of an indirect type is the
//! binding itself, a reference to a boxed one is `{ buf: NAME, off: 0 }`, and a raw pointer to one
//! is `__rt.box(NAME)`, which keys on the object's identity. So an initializer needs every binding
//! it names to *exist*, and nothing more.
//!
//! [`crate::link::order`] therefore declares a binding after the bindings it names, which is a
//! depth-first post-order over `refs`. That is enough unless the bindings name each other.
//!
//! # A cycle
//!
//! Rust allows it: `static A: Node = Node { next: &B }; static B: Node = Node { next: &A };`, a
//! `static` that names itself, a ring of any length. No order of plain `let`s initializes one: the
//! first declaration names a binding that is still in its temporal dead zone, and the module throws
//! a `ReferenceError` before any Rust code runs. A native program has no such moment, because its
//! statics are bytes in the image before `main`.
//!
//! The cycle is printed in two steps instead ([`initialize`]):
//!
//! ```js
//! let A = {};
//! let B = {};
//! Object.assign(A, { id: 1, next: B });
//! Object.assign(B, { id: 2, next: A });
//! ```
//!
//! Every member is declared first as an empty object (or an empty array, for an initializer that
//! is an array literal), so that every name in the cycle exists; then each member's own literal is
//! evaluated, now that the names it holds are bound, and copied onto it. The binding keeps the
//! identity it was declared with, which is the identity every other initializer and every function
//! captured, so `ptr::eq` of the two ways to reach a member is still true. `Object.assign` copies
//! the literal's own enumerable properties, in their own order, onto an empty object or array
//! with the literal's prototype, and for every literal this printer emits that gives the same
//! object, with one exception: a `__proto__` key, which an object literal takes as the object's
//! prototype instead of a property, so there is no own property to copy. A Rust field named
//! `__proto__` prints as that key, and a cycle member holding one is refused (below). Where in
//! the literal a reference
//! sits does not matter — a field, an enum payload (`{ TAG: "Some", _0: B }`, a decoded
//! `Option<&'static T>`), an array element, a slice's buffer — because the whole literal is
//! evaluated only once every member exists.
//!
//! The members are kept together where the post-order would have put the cycle as a whole: after
//! every binding any member names outside the cycle, and before every binding that names a member.
//! No Rust code runs while a cycle is half filled, because module evaluation runs initializers
//! only, and a binding outside the cycle that names a member is declared after the whole cycle.
//!
//! A binding with no cycle is printed exactly as before, byte for byte: the walk that finds the
//! cycles ([`layout`]) visits in the order the plain post-order did, and only a cycle is rewritten.
//!
//! # What is refused
//!
//! The two-step form needs the shape this module documents above: a `static` item whose text is
//! one `let NAME = <literal>;` (after its `//` header comments), where the literal is one object or
//! array literal with no `__proto__` key. A cycle with any other member, or through a binding of
//! another kind, is a link error naming the statics, never a program that throws at load or
//! silently holds `undefined` or a wrong prototype. Apart from a field named `__proto__`, no
//! producer emits such a cycle today; the refusal is what keeps a future one from being printed
//! in an order that cannot work.
//!
//! # Chunks
//!
//! A cycle cannot span two chunks: whichever chunk reaches one member reaches them all, so they
//! share one owner (see `write_chunks`). The one way to split one, a `static` named as a chunk's
//! entry point, is refused by [`split_cycles`].
//!
//! Across files the same hazard has a second shape. Inside a cycle of chunk imports, which file
//! evaluates first depends on which one the host loads first, so a module level initializer that
//! reads a binding imported from a file that imports it back reads it uninitialized under some
//! load order. A function is safe to import around such a cycle: function declarations exist
//! before any module evaluates. [`evaluation_cycles`] refuses every other import read by an
//! initializer around a cycle. Only a `static` named as an entry point creates one, because a
//! chunk another file imports from owns nothing but its entry: everything that entry reaches is
//! reached by two chunks, so it is shared.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Index;

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, MapSegment};
use crate::jslex::{self, TokenKind};

use super::chunks::ChunkOwner;

/// A guaranteed non-empty sequence holding its first element separately from any remaining ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NonEmpty<T> {
    pub(crate) head: T,
    pub(crate) tail: Vec<T>,
}

impl<T> NonEmpty<T> {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        std::iter::once(&self.head).chain(self.tail.iter())
    }

    pub(crate) fn last_mut(&mut self) -> &mut T {
        self.tail.last_mut().unwrap_or(&mut self.head)
    }

    pub(crate) fn map_ref<U>(&self, mut f: impl FnMut(&T) -> U) -> NonEmpty<U> {
        NonEmpty {
            head: f(&self.head),
            tail: self.tail.iter().map(f).collect(),
        }
    }

    pub(crate) fn try_map_ref<U, E>(
        &self,
        mut f: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<NonEmpty<U>, (&T, E)> {
        let head = f(&self.head).map_err(|err| (&self.head, err))?;
        let mut tail = Vec::with_capacity(self.tail.len());
        for item in &self.tail {
            tail.push(f(item).map_err(|err| (item, err))?);
        }
        Ok(NonEmpty { head, tail })
    }

    pub(crate) fn into_vec(self) -> Vec<T> {
        let mut out = Vec::with_capacity(1 + self.tail.len());
        out.push(self.head);
        out.extend(self.tail);
        out
    }
}

impl<T> Index<usize> for NonEmpty<T> {
    type Output = T;

    fn index(&self, idx: usize) -> &Self::Output {
        if idx == 0 {
            &self.head
        } else {
            &self.tail[idx - 1]
        }
    }
}

/// One step of the print order: a binding or item on its own, or a cycle of bindings that has to
/// be initialized as a whole.
pub(crate) enum Placed<'a> {
    Item(&'a LinkItem),
    /// Two or more bindings that name each other, or one that names itself, in deterministic
    /// `names` order.
    Cycle(NonEmpty<&'a LinkItem>),
}

/// One initialized step in final print order: either a borrowed standalone item or the owned
/// rewritten items of a static initialization cycle.
pub(crate) enum InitializedItem<'a> {
    Single(&'a LinkItem),
    Cycle(Vec<LinkItem>),
}

/// The bindings among `names` in initialization order: a depth-first post-order over the
/// references between bindings that `members` holds, with each strongly connected component kept
/// together (Tarjan's algorithm via [`crate::analysis::graph::tarjan_scc`]).
///
/// On a graph without cycles every component is one binding and is emitted when its walk
/// finishes, which is exactly the post-order the plain walk produced; that is what keeps every
/// program without a cycle byte-identical.
pub(crate) fn layout<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    members: &HashSet<&JsName>,
    names: &[&JsName],
) -> Vec<Placed<'a>> {
    let mut items: Vec<&'a LinkItem> = Vec::new();
    let mut index_of: HashMap<&'a JsName, usize> =
        HashMap::with_capacity(names.len().min(members.len()));
    for name in names {
        let Some((key, item)) = table.get_key_value(*name) else {
            continue;
        };
        if item.kind.is_binding() && members.contains(key) && !index_of.contains_key(key) {
            index_of.insert(key, items.len());
            items.push(item);
        }
    }
    // Include any member binding reachable from `names` even if omitted from `names`.
    let mut cursor = 0;
    while cursor < items.len() {
        let item = items[cursor];
        cursor += 1;
        for referenced in &item.refs {
            if index_of.contains_key(referenced) || !members.contains(referenced) {
                continue;
            }
            let Some((key, target)) = table.get_key_value(referenced) else {
                continue;
            };
            if target.kind.is_binding() {
                index_of.insert(key, items.len());
                items.push(target);
            }
        }
    }

    order_bindings(&items, &index_of)
}

/// Orders a complete slice of member bindings (already filtered to `kind.is_binding()` in
/// deterministic `names` order) without re-querying `table` for non-binding items or edges.
pub(crate) fn layout_bindings<'a>(bindings: &[&'a LinkItem]) -> Vec<Placed<'a>> {
    let mut items: Vec<&'a LinkItem> = Vec::with_capacity(bindings.len());
    let mut index_of: HashMap<&'a JsName, usize> = HashMap::with_capacity(bindings.len());
    for &item in bindings {
        if !index_of.contains_key(&item.name) {
            index_of.insert(&item.name, items.len());
            items.push(item);
        }
    }
    order_bindings(&items, &index_of)
}

fn order_bindings<'a>(
    items: &[&'a LinkItem],
    index_of: &HashMap<&'a JsName, usize>,
) -> Vec<Placed<'a>> {
    let sccs = crate::analysis::graph::tarjan_scc(items.len(), |idx| {
        items[idx]
            .refs
            .iter()
            .filter_map(|referenced| index_of.get(referenced).copied())
            .filter(move |&target| target != idx)
    });
    sccs.into_iter()
        .filter_map(|scc| {
            let mut iter = scc.into_iter().map(|idx| items[idx]);
            let head = iter.next()?;
            let tail: Vec<&'a LinkItem> = iter.collect();
            if tail.is_empty() && !head.refs.contains(&head.name) && !names_itself(head) {
                Some(Placed::Item(head))
            } else {
                Some(Placed::Cycle(NonEmpty { head, tail }))
            }
        })
        .collect()
}

/// Whether a `static`'s initializer names the static itself: `static S: Node = Node { me: &S }`.
///
/// `refs` cannot say: an item's own name is left out of its references (`JsItem::new`), because a
/// function that calls itself is no edge of the call graph. For a binding it is the one name that
/// matters, so it is looked for in the text, by the scanner the item rename trusts
/// ([`crate::minify::for_each_ident`]): strings, comments and property names are skipped, and the
/// declaration `let NAME` is the one occurrence every static has.
fn names_itself(item: &LinkItem) -> bool {
    if item.kind != ItemKind::Static {
        return false;
    }
    let name = item.name.as_str();
    // Nearly every static mentions its name once; the scan is only needed past a second mention.
    if item.js.matches(name).nth(1).is_none() {
        return false;
    }
    let mut mentions = 0;
    crate::minify::for_each_ident(&item.js, |_, ident| {
        if ident == name {
            mentions += 1;
        }
    });
    mentions > 1
}

/// Materializes every cycle in `placed` into its two-step initialization form while keeping
/// standalone items borrowed in place. See [`initialize`].
pub(crate) fn initialize_all<'a>(dcx: &Sink, placed: Vec<Placed<'a>>) -> Vec<InitializedItem<'a>> {
    placed
        .into_iter()
        .map(|step| match step {
            Placed::Item(item) => InitializedItem::Single(item),
            Placed::Cycle(members) => InitializedItem::Cycle(initialize(dcx, &members).into_vec()),
        })
        .collect()
}

/// Flattens initialized items into the borrowed slice of items to print.
pub(crate) fn print_order<'a>(initialized: &'a [InitializedItem<'_>]) -> Vec<&'a LinkItem> {
    let mut out = Vec::with_capacity(initialized.len());
    for step in initialized {
        match step {
            InitializedItem::Single(item) => out.push(*item),
            InitializedItem::Cycle(items) => out.extend(items.iter()),
        }
    }
    out
}

/// One cycle of bindings, printed so that it initializes: every member declared as an empty
/// object or array, any sub-objects/sub-arrays projected out of cycle members pre-allocated on
/// their parent paths, then every pre-allocated sub-container and member literal copied onto it.
///
/// The result has one item per member, in the members' order, each keeping its member's name,
/// linkage, references and type signature, so the export clause, the `.d.ts` and the rename see
/// the members they always saw. The declarations are the members' own texts with the literal
/// emptied; the pre-allocations and copies follow the last declaration, inside the last member's
/// item, because none of them may run before every member exists.
///
/// A member this module cannot split (see the module docs) is reported, and the cycle is returned
/// as it was, which the reported error keeps from ever being written.
fn initialize(dcx: &Sink, members: &NonEmpty<&LinkItem>) -> NonEmpty<LinkItem> {
    let cycle_names: HashSet<&str> = members.iter().map(|member| member.name.as_str()).collect();
    let split = match members.try_map_ref(|&member| Declaration::of(member)) {
        Ok(declarations) => declarations,
        Err((&member, reason)) => {
            let names: Vec<&str> = members
                .iter()
                .map(|member| member.debug_path.as_str())
                .collect();
            dcx.err(format!(
                "rustc_codegen_js: the statics `{}` refer to each other, and `{}` {reason}, so \
                 the cycle cannot be initialized in two steps; this is a compiler bug, please \
                 report it",
                names.join("`, `"),
                member.debug_path,
            ));
            return members.map_ref(|member| (*member).clone());
        }
    };

    // Collect every sub-field / element path read off a cycle member across all cycle initializers,
    // remembering the first member that projected each path so resolution failures never re-scan.
    let member_index_by_name: HashMap<&str, usize> = members
        .iter()
        .enumerate()
        .map(|(idx, member)| (member.name.as_str(), idx))
        .collect();
    let mut projected_paths: BTreeMap<usize, BTreeMap<Vec<PathStep>, &str>> = BTreeMap::new();
    let mut bad_reader: Option<&str> = None;
    for (&member, declaration) in members.iter().zip(split.iter()) {
        match collect_cycle_projections(declaration.literal, &cycle_names) {
            Ok(paths) => {
                for (target_name, target_paths) in paths {
                    if let Some(&target_idx) = member_index_by_name.get(target_name.as_str()) {
                        let target_entry = projected_paths.entry(target_idx).or_default();
                        for path in target_paths {
                            target_entry
                                .entry(path)
                                .or_insert(member.debug_path.as_str());
                        }
                    }
                }
            }
            Err(_) => {
                bad_reader = Some(member.debug_path.as_str());
                break;
            }
        }
    }

    // Resolve each projected path to a direct `{...}` or `[...]` sub-literal in its target member.
    let mut resolved: BTreeMap<(usize, Vec<PathStep>), ResolvedSub> = BTreeMap::new();
    if bad_reader.is_none() {
        'resolve: for (&target_idx, paths) in &projected_paths {
            let literal = split[target_idx].literal;
            for (path, &reader) in paths {
                match resolve_sub_container(literal, path) {
                    Ok(sub) => {
                        resolved.insert((target_idx, path.clone()), sub);
                    }
                    Err(_) => {
                        bad_reader = Some(reader);
                        break 'resolve;
                    }
                }
            }
        }
    }

    if let Some(reader) = bad_reader {
        let names: Vec<&str> = members
            .iter()
            .map(|member| member.debug_path.as_str())
            .collect();
        dcx.err(format!(
            "rustc_codegen_js: the statics `{}` refer to each other, and `{}` reads a \
             sub-field or element of a cycle member during initialization, so the \
             cycle cannot be initialized in two steps",
            names.join("`, `"),
            reader,
        ));
        return members.map_ref(|member| (*member).clone());
    }

    let declare_empty_item = |member: &LinkItem, declaration: &Declaration<'_>| {
        let mut item = member.clone();
        item.js = declaration.declare_empty();
        item.map = declaration.declaration_map(&member.map);
        item
    };
    let mut out = NonEmpty {
        head: declare_empty_item(members.head, &split.head),
        tail: members
            .tail
            .iter()
            .zip(&split.tail)
            .map(|(&member, declaration)| declare_empty_item(member, declaration))
            .collect(),
    };
    let last = out.last_mut();
    let append_mapped =
        |last: &mut LinkItem, member: &LinkItem, declaration: &Declaration<'_>, stmt: &str| {
            if let Some(origin) = declaration.origin(&member.map) {
                let first = last.js.matches('\n').count() as u32;
                let lines = stmt.matches('\n').count() as u32;
                let source = intern(&mut last.map.sources, origin.source);
                let name = origin.name.map(|name| intern(&mut last.map.names, name));
                for line in first..first + lines {
                    last.map.segments.push(MapSegment {
                        line,
                        col: 0,
                        source,
                        src_line: origin.line,
                        src_col: origin.column,
                        name,
                    });
                }
            }
            last.js.push_str(stmt);
        };

    if resolved.is_empty() {
        for (&member, declaration) in members.iter().zip(split.iter()) {
            let fill = declaration.fill();
            append_mapped(last, member, declaration, &fill);
        }
        return out;
    }

    // Step 2: pre-allocate every referenced sub-container shallow-to-deep on its parent path.
    let mut prealloc_order: Vec<(usize, &Vec<PathStep>, ResolvedSub)> = resolved
        .iter()
        .map(|((idx, path), &sub)| (*idx, path, sub))
        .collect();
    prealloc_order.sort_by(|a, b| {
        a.1.len()
            .cmp(&b.1.len())
            .then(a.0.cmp(&b.0))
            .then(a.1.cmp(b.1))
    });
    for &(idx, path, sub) in &prealloc_order {
        let target_expr = format_path_expr(split[idx].name, path);
        let empty = sub.kind.empty_literal();
        let stmt = if split[idx].compact {
            format!("{target_expr}={empty};\n")
        } else {
            format!("{target_expr} = {empty};\n")
        };
        append_mapped(last, members[idx], &split[idx], &stmt);
    }

    // Step 3a: fill each pre-allocated sub-container (deepest-first), substituting any
    // pre-allocated direct children with their path expressions to preserve identity.
    for &(idx, path, sub) in prealloc_order.iter().rev() {
        let target_expr = format_path_expr(split[idx].name, path);
        let rewritten = rewrite_container_literal(
            split[idx].name,
            split[idx].literal,
            sub.span,
            path,
            idx,
            &resolved,
        );
        let stmt = format_assign(&target_expr, &rewritten, split[idx].compact);
        append_mapped(last, members[idx], &split[idx], &stmt);
    }

    // Step 3b: fill each root cycle member, substituting any pre-allocated top-level children.
    for (idx, (&member, declaration)) in members.iter().zip(split.iter()).enumerate() {
        let root_span = Span {
            start: 0,
            end: declaration.literal.len(),
        };
        let rewritten = rewrite_container_literal(
            declaration.name,
            declaration.literal,
            root_span,
            &[],
            idx,
            &resolved,
        );
        let stmt = format_assign(declaration.name, &rewritten, declaration.compact);
        append_mapped(last, member, declaration, &stmt);
    }
    out
}

/// The index of `value` in `list`, appending it if it is not there yet (an [`ItemMap`]'s sources
/// and names are interned per item).
fn intern(list: &mut Vec<String>, value: &str) -> u32 {
    let index = match list.iter().position(|entry| entry == value) {
        Some(index) => index,
        None => {
            list.push(value.to_owned());
            list.len() - 1
        }
    };
    index as u32
}

/// Where in the Rust source a member's declaration starts.
struct Origin<'m> {
    source: &'m str,
    line: u32,
    column: u32,
    name: Option<&'m str>,
}

/// A `static`'s text taken apart: `<lead>let NAME = <literal>;\n`.
struct Declaration<'a> {
    /// The `//` header lines before the declaration, newlines included.
    lead: &'a str,
    /// `let NAME = ` or, compact, `let NAME=`.
    head: &'a str,
    name: &'a str,
    literal: &'a str,
    kind: ContainerKind,
    compact: bool,
}

impl<'a> Declaration<'a> {
    fn of(item: &'a LinkItem) -> Result<Self, &'static str> {
        if item.kind != ItemKind::Static {
            return Err("is not a `static` binding");
        }
        let text = item.js.as_str();
        let mut rest = text;
        while rest.starts_with("//") {
            let Some(end) = rest.find('\n') else {
                return Err("has no declaration");
            };
            rest = &rest[end + 1..];
        }
        let lead = &text[..text.len() - rest.len()];
        let name = item.name.as_str();
        let readable = format!("let {name} = ");
        let compact_head = format!("let {name}=");
        let (head_len, compact) = if rest.starts_with(&readable) {
            (readable.len(), false)
        } else if rest.starts_with(&compact_head) {
            (compact_head.len(), true)
        } else {
            return Err("is not printed as one `let` of its own name");
        };
        let (head, after) = rest.split_at(head_len);
        let Some(literal) = after.strip_suffix(";\n") else {
            return Err("is not printed as one `let` statement");
        };
        let kind = match literal.as_bytes().first() {
            Some(b'{') => ContainerKind::Object,
            Some(b'[') => ContainerKind::Array,
            _ => return Err("is not initialized with an object or array literal"),
        };
        if literal_len(literal) != Some(literal.len()) {
            return Err("is not initialized with exactly one object or array literal");
        }
        if has_proto_key(literal) {
            return Err(
                "has a field named `__proto__`, which an object literal takes as its \
                        prototype rather than as a property and `Object.assign` would not copy",
            );
        }
        Ok(Declaration {
            lead,
            head,
            name,
            literal,
            kind,
            compact,
        })
    }

    /// The declaration with the literal replaced by an empty one of the same kind, so the
    /// binding exists, with the literal's prototype, before any member's literal is evaluated.
    fn declare_empty(&self) -> String {
        format!("{}{}{};\n", self.lead, self.head, self.kind.empty_literal())
    }

    /// The statement that gives the binding its value, once every member exists.
    fn fill(&self) -> String {
        match self.compact {
            true => format!("Object.assign({},{});\n", self.name, self.literal),
            false => format!("Object.assign({}, {});\n", self.name, self.literal),
        }
    }

    /// The member's source map entries that still point at text: those in its header lines and
    /// at the start of its declaration. The literal moved into a `fill`, which [`initialize`] maps
    /// line by line to the declaration's own [`origin`](Self::origin).
    fn declaration_map(&self, map: &ItemMap) -> ItemMap {
        let head = self.head.len() as u32;
        let lead_lines = self.lead_lines();
        let mut kept = map.clone();
        kept.segments
            .retain(|seg| seg.line < lead_lines || (seg.line == lead_lines && seg.col < head));
        kept
    }

    /// The original position of the first map entry on the declaration's line, if there is one.
    fn origin<'m>(&self, map: &'m ItemMap) -> Option<Origin<'m>> {
        let lead_lines = self.lead_lines();
        let seg = map
            .segments
            .iter()
            .filter(|segment| segment.line == lead_lines)
            .min_by_key(|segment| segment.col)?;
        Some(Origin {
            source: map.sources.get(seg.source as usize)?,
            line: seg.src_line,
            column: seg.src_col,
            name: seg
                .name
                .and_then(|name| map.names.get(name as usize))
                .map(String::as_str),
        })
    }

    fn lead_lines(&self) -> u32 {
        self.lead.matches('\n').count() as u32
    }
}

fn non_trivia_tokens(text: &str) -> impl Iterator<Item = jslex::Token> + '_ {
    jslex::Lexer::new(text).filter(|tok| !tok.is_trivia())
}

fn punct_text(tok: Option<jslex::Token>, text: &str) -> Option<&str> {
    tok.filter(|t| t.kind == TokenKind::Punct)
        .map(|t| t.text(text))
}

fn is_punct(tok: Option<jslex::Token>, text: &str, expected: &str) -> bool {
    punct_text(tok, text) == Some(expected)
}

fn closing_delim(open: &str) -> Option<&'static str> {
    match open {
        "{" => Some("}"),
        "[" => Some("]"),
        "(" => Some(")"),
        _ => None,
    }
}

/// Returns whether a [`TokenKind::String`] slice produced by [`jslex::Lexer`] is a properly
/// terminated double-quoted string literal (`"..."`).
fn is_closed_double_quoted_string(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return false;
    }
    let backslashes = bytes[1..bytes.len() - 1]
        .iter()
        .rev()
        .take_while(|&&b| b == b'\\')
        .count();
    backslashes.is_multiple_of(2)
}

/// Whether `text`, a literal [`literal_len`] accepted, has a `__proto__` key anywhere: the bare
/// name, the string `"__proto__"`, or the computed key `["__proto__"]` directly after `{` or `,`
/// and directly before `:`.
///
/// `Object.assign` copies own properties via `[[Set]]`, which invokes `Object.prototype`'s
/// `__proto__` setter on an empty `{}` target instead of creating an own data property.
fn has_proto_key(text: &str) -> bool {
    let mut tokens = non_trivia_tokens(text);
    let mut prev2: Option<jslex::Token> = None;
    let mut prev1: Option<jslex::Token> = None;
    let mut curr = tokens.next();
    let mut next1 = tokens.next();
    let mut next2 = tokens.next();
    while let Some(tok) = curr {
        let slice = tok.text(text);
        let is_direct_proto_key = matches!(punct_text(prev1, text), Some("{" | ","))
            && is_punct(next1, text, ":")
            && ((tok.kind == TokenKind::Ident && slice == "__proto__")
                || (tok.kind == TokenKind::String && slice == "\"__proto__\""));
        let is_computed_proto_key = tok.kind == TokenKind::String
            && slice == "\"__proto__\""
            && is_punct(prev1, text, "[")
            && matches!(punct_text(prev2, text), Some("{" | ","))
            && is_punct(next1, text, "]")
            && is_punct(next2, text, ":");
        if is_direct_proto_key || is_computed_proto_key {
            return true;
        }
        prev2 = prev1;
        prev1 = Some(tok);
        curr = next1;
        next1 = next2;
        next2 = tokens.next();
    }
    false
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PathStep {
    Prop(String),
    Index(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

impl ContainerKind {
    const fn empty_literal(self) -> &'static str {
        match self {
            Self::Object => "{}",
            Self::Array => "[]",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectionError {
    DynamicOrMalformedAccess,
    UnresolvableSubContainer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedSub {
    span: Span,
    kind: ContainerKind,
}

fn format_assign(target: &str, literal: &str, compact: bool) -> String {
    if compact {
        format!("Object.assign({target},{literal});\n")
    } else {
        format!("Object.assign({target}, {literal});\n")
    }
}

fn format_path_expr(root: &str, path: &[PathStep]) -> String {
    let mut out = String::from(root);
    for step in path {
        match step {
            PathStep::Prop(key) if mires_jsast::jsast::is_plain_ident(key) => {
                out.push('.');
                out.push_str(key);
            }
            PathStep::Prop(key) => {
                out.push('[');
                write_quoted_js_string(&mut out, key);
                out.push(']');
            }
            PathStep::Index(index) => {
                use std::fmt::Write;
                let _ = write!(out, "[{index}]");
            }
        }
    }
    out
}

fn write_quoted_js_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Unescapes a double-quoted JS string token produced by [`jslex::Lexer`].
fn unescape_js_string(token_text: &str) -> Result<String, ()> {
    let bytes = token_text.as_bytes();
    if bytes.first() != Some(&b'"') {
        return Err(());
    }
    let mut out = String::new();
    let mut at = 1;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                return if at + 1 == bytes.len() {
                    Ok(out)
                } else {
                    Err(())
                };
            }
            b'\\' => {
                at += 1;
                if at >= bytes.len() {
                    return Err(());
                }
                match bytes[at] {
                    b'"' => {
                        out.push('"');
                        at += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        at += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        at += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        at += 1;
                    }
                    b't' => {
                        out.push('\t');
                        at += 1;
                    }
                    b'0' => {
                        out.push('\0');
                        at += 1;
                    }
                    b'u' => {
                        let hex = token_text.get(at + 1..at + 5).ok_or(())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| ())?;
                        let ch = char::from_u32(code).ok_or(())?;
                        out.push(ch);
                        at += 5;
                    }
                    b'x' => {
                        let hex = token_text.get(at + 1..at + 3).ok_or(())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| ())?;
                        let ch = char::from_u32(code).ok_or(())?;
                        out.push(ch);
                        at += 3;
                    }
                    _ => return Err(()),
                }
            }
            _ => {
                let ch = token_text[at..].chars().next().ok_or(())?;
                out.push(ch);
                at += ch.len_utf8();
            }
        }
    }
    Err(())
}

/// Scans `text` for every property/element projection chain read off any identifier in
/// `cycle_names`, collecting every non-empty prefix per target member. Returns
/// `Err(ProjectionError::DynamicOrMalformedAccess)` if a cycle member is indexed dynamically
/// (e.g., `B[i]`) or with malformed projection syntax.
fn collect_cycle_projections(
    text: &str,
    cycle_names: &HashSet<&str>,
) -> Result<BTreeMap<String, BTreeSet<Vec<PathStep>>>, ProjectionError> {
    let mut out: BTreeMap<String, BTreeSet<Vec<PathStep>>> = BTreeMap::new();
    let mut tokens = non_trivia_tokens(text).peekable();
    let mut prev: Option<jslex::Token> = None;

    while let Some(tok) = tokens.next() {
        if tok.kind == TokenKind::Ident {
            let ident = tok.text(text);
            let prev_punct = punct_text(prev, text);
            let next_tok = tokens.peek().copied();
            let next_punct = punct_text(next_tok, text);
            let is_key = matches!(prev_punct, Some("{" | ",")) && next_punct == Some(":");
            let is_member_read = matches!(prev_punct, Some("." | "?."));
            if !is_member_read && !is_key && cycle_names.contains(ident) {
                if next_tok
                    .is_some_and(|t| t.kind == TokenKind::Number && t.text(text).starts_with('.'))
                {
                    return Err(ProjectionError::DynamicOrMalformedAccess);
                }
                if matches!(next_punct, Some("." | "[")) {
                    let mut steps = Vec::new();
                    let mut last_tok = tok;
                    while let Some(op) = punct_text(tokens.peek().copied(), text) {
                        match op {
                            "." => {
                                tokens.next();
                                let prop = tokens
                                    .next()
                                    .ok_or(ProjectionError::DynamicOrMalformedAccess)?;
                                if prop.kind != TokenKind::Ident {
                                    return Err(ProjectionError::DynamicOrMalformedAccess);
                                }
                                steps.push(PathStep::Prop(prop.text(text).to_owned()));
                                last_tok = prop;
                            }
                            "[" => {
                                tokens.next();
                                let idx_tok = tokens
                                    .next()
                                    .ok_or(ProjectionError::DynamicOrMalformedAccess)?;
                                let step = match idx_tok.kind {
                                    TokenKind::String => PathStep::Prop(
                                        unescape_js_string(idx_tok.text(text)).map_err(|()| {
                                            ProjectionError::DynamicOrMalformedAccess
                                        })?,
                                    ),
                                    TokenKind::Number => {
                                        let num = idx_tok.text(text);
                                        if !num.bytes().all(|b| b.is_ascii_digit()) {
                                            return Err(ProjectionError::DynamicOrMalformedAccess);
                                        }
                                        PathStep::Index(num.parse().map_err(|_| {
                                            ProjectionError::DynamicOrMalformedAccess
                                        })?)
                                    }
                                    _ => return Err(ProjectionError::DynamicOrMalformedAccess),
                                };
                                let close = tokens
                                    .next()
                                    .ok_or(ProjectionError::DynamicOrMalformedAccess)?;
                                if close.kind != TokenKind::Punct || close.text(text) != "]" {
                                    return Err(ProjectionError::DynamicOrMalformedAccess);
                                }
                                steps.push(step);
                                last_tok = close;
                            }
                            _ => break,
                        }
                    }
                    if steps.is_empty()
                        || tokens.peek().is_some_and(|t| {
                            t.kind == TokenKind::Number && t.text(text).starts_with('.')
                        })
                    {
                        return Err(ProjectionError::DynamicOrMalformedAccess);
                    }
                    let entry = out.entry(ident.to_owned()).or_default();
                    for len in 1..=steps.len() {
                        entry.insert(steps[..len].to_vec());
                    }
                    prev = Some(last_tok);
                    continue;
                }
            }
        }
        prev = Some(tok);
    }
    Ok(out)
}

/// Consumes a single top-level expression inside an object or array literal up to (without
/// consuming) `","` or `close` (`"}"` or `"]"`) at nesting depth 0, returning its trimmed byte
/// span relative to `text`.
fn scan_value_span(
    text: &str,
    tokens: &mut std::iter::Peekable<impl Iterator<Item = jslex::Token>>,
    close: &str,
) -> Result<Span, ()> {
    let mut stack: Vec<&'static str> = Vec::new();
    let mut start: Option<usize> = None;
    let mut end: usize = 0;

    while let Some(&tok) = tokens.peek() {
        match tok.kind {
            TokenKind::Punct => {
                let s = tok.text(text);
                if stack.is_empty() && (s == "," || s == close) {
                    break;
                }
                if let Some(expected_close) = closing_delim(s) {
                    stack.push(expected_close);
                } else if matches!(s, "}" | "]" | ")") && stack.pop() != Some(s) {
                    return Err(());
                }
            }
            TokenKind::String if !is_closed_double_quoted_string(tok.text(text)) => {
                return Err(());
            }
            TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
            | TokenKind::TemplateMiddle
            | TokenKind::TemplateTail => return Err(()),
            _ => {}
        }
        tokens.next();
        if start.is_none() {
            start = Some(tok.start);
        }
        end = tok.end;
    }

    if !stack.is_empty() || tokens.peek().is_none() {
        return Err(());
    }
    let start = start.ok_or(())?;
    Ok(Span { start, end })
}

fn parse_object_entries(text: &str, span: Span) -> Result<Vec<(String, Span)>, ()> {
    let slice = text.get(span.start..span.end).ok_or(())?;
    if !slice.starts_with('{') || !slice.ends_with('}') {
        return Err(());
    }
    let mut tokens = non_trivia_tokens(slice).peekable();
    let open = tokens.next().ok_or(())?;
    if open.kind != TokenKind::Punct || open.text(slice) != "{" {
        return Err(());
    }
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    while !is_punct(tokens.peek().copied(), slice, "}") {
        let key_tok = tokens.next().ok_or(())?;
        let key = match key_tok.kind {
            TokenKind::String => unescape_js_string(key_tok.text(slice))?,
            TokenKind::Punct if key_tok.text(slice) == "[" => {
                let inner = tokens.next().ok_or(())?;
                if inner.kind != TokenKind::String {
                    return Err(());
                }
                let key = unescape_js_string(inner.text(slice))?;
                let close = tokens.next().ok_or(())?;
                if close.kind != TokenKind::Punct || close.text(slice) != "]" {
                    return Err(());
                }
                key
            }
            TokenKind::Ident => key_tok.text(slice).to_owned(),
            TokenKind::Number => {
                let num = key_tok.text(slice);
                if !num.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(());
                }
                num.to_owned()
            }
            _ => return Err(()),
        };
        if !seen.insert(key.clone()) {
            return Err(());
        }
        let colon = tokens.next().ok_or(())?;
        if colon.kind != TokenKind::Punct || colon.text(slice) != ":" {
            return Err(());
        }
        let rel_span = scan_value_span(slice, &mut tokens, "}")?;
        entries.push((
            key,
            Span {
                start: span.start + rel_span.start,
                end: span.start + rel_span.end,
            },
        ));
        match punct_text(tokens.peek().copied(), slice) {
            Some(",") => {
                tokens.next();
            }
            Some("}") => break,
            _ => return Err(()),
        }
    }
    let close = tokens.next().ok_or(())?;
    if close.kind != TokenKind::Punct || close.text(slice) != "}" || tokens.next().is_some() {
        return Err(());
    }
    Ok(entries)
}

fn parse_array_elements(text: &str, span: Span) -> Result<Vec<Span>, ()> {
    let slice = text.get(span.start..span.end).ok_or(())?;
    if !slice.starts_with('[') || !slice.ends_with(']') {
        return Err(());
    }
    let mut tokens = non_trivia_tokens(slice).peekable();
    let open = tokens.next().ok_or(())?;
    if open.kind != TokenKind::Punct || open.text(slice) != "[" {
        return Err(());
    }
    let mut elems = Vec::new();
    while !is_punct(tokens.peek().copied(), slice, "]") {
        if is_punct(tokens.peek().copied(), slice, "...") {
            return Err(());
        }
        let rel_span = scan_value_span(slice, &mut tokens, "]")?;
        elems.push(Span {
            start: span.start + rel_span.start,
            end: span.start + rel_span.end,
        });
        match punct_text(tokens.peek().copied(), slice) {
            Some(",") => {
                tokens.next();
            }
            Some("]") => break,
            _ => return Err(()),
        }
    }
    let close = tokens.next().ok_or(())?;
    if close.kind != TokenKind::Punct || close.text(slice) != "]" || tokens.next().is_some() {
        return Err(());
    }
    Ok(elems)
}

fn resolve_sub_container(literal: &str, path: &[PathStep]) -> Result<ResolvedSub, ProjectionError> {
    let mut span = Span {
        start: 0,
        end: literal.len(),
    };
    for step in path {
        match step {
            PathStep::Prop(key) => {
                let entries = parse_object_entries(literal, span)
                    .map_err(|()| ProjectionError::UnresolvableSubContainer)?;
                let Some((_, next)) = entries.into_iter().find(|(k, _)| k == key) else {
                    return Err(ProjectionError::UnresolvableSubContainer);
                };
                span = next;
            }
            PathStep::Index(index) => {
                let elems = parse_array_elements(literal, span)
                    .map_err(|()| ProjectionError::UnresolvableSubContainer)?;
                span = *elems
                    .get(*index)
                    .ok_or(ProjectionError::UnresolvableSubContainer)?;
            }
        }
    }
    let slice = &literal[span.start..span.end];
    let kind = match slice.as_bytes().first() {
        Some(b'{') => ContainerKind::Object,
        Some(b'[') => ContainerKind::Array,
        _ => return Err(ProjectionError::UnresolvableSubContainer),
    };
    if literal_len(slice) != Some(slice.len()) {
        return Err(ProjectionError::UnresolvableSubContainer);
    }
    Ok(ResolvedSub { span, kind })
}

fn rewrite_container_literal(
    root_name: &str,
    literal: &str,
    span: Span,
    parent_path: &[PathStep],
    member_idx: usize,
    resolved: &BTreeMap<(usize, Vec<PathStep>), ResolvedSub>,
) -> String {
    let mut replacements: Vec<(Span, String)> = resolved
        .iter()
        .filter_map(|((idx, path), sub)| {
            if *idx == member_idx
                && path.len() == parent_path.len() + 1
                && path[..parent_path.len()] == *parent_path
            {
                Some((sub.span, format_path_expr(root_name, path)))
            } else {
                None
            }
        })
        .collect();
    if replacements.is_empty() {
        return literal[span.start..span.end].to_owned();
    }
    replacements.sort_by_key(|(child_span, _)| child_span.start);
    let mut out = String::with_capacity(span.end - span.start);
    let mut cursor = span.start;
    for (child_span, expr) in replacements {
        out.push_str(&literal[cursor..child_span.start]);
        out.push_str(&expr);
        cursor = child_span.end;
    }
    out.push_str(&literal[cursor..span.end]);
    out
}

/// The byte length of the object or array literal `text` starts with, or `None` if it is not
/// closed or holds a token this printer never puts in a `static` (a single quoted string or a
/// template). Strings and comments are lexed by [`jslex::Lexer`], so a bracket inside one is not
/// counted.
fn literal_len(text: &str) -> Option<usize> {
    let mut stack: Vec<&'static str> = Vec::new();
    for tok in jslex::Lexer::new(text) {
        match tok.kind {
            TokenKind::String => {
                if !is_closed_double_quoted_string(tok.text(text)) {
                    return None;
                }
            }
            TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
            | TokenKind::TemplateMiddle
            | TokenKind::TemplateTail => return None,
            TokenKind::Punct => {
                let s = tok.text(text);
                if let Some(close) = closing_delim(s) {
                    stack.push(close);
                } else if matches!(s, "}" | "]" | ")") {
                    if stack.pop() != Some(s) {
                        return None;
                    }
                    if stack.is_empty() {
                        return Some(tok.end);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Reports every cycle among the bindings `owner` places that would be split across two chunks.
///
/// Whichever chunk reaches one member of a cycle reaches all of them, so the ownership rules put a
/// cycle in one chunk, except when a member is itself a chunk's entry point. That chunk would then
/// import the rest from the shared chunk while the shared chunk imports the entry back, and the
/// first of the two modules to run would read the other's bindings before they exist.
pub(crate) fn split_cycles(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    owner: &BTreeMap<&JsName, ChunkOwner>,
    label: impl Fn(ChunkOwner) -> String,
) {
    let members: HashSet<&JsName> = owner.keys().copied().collect();
    let names: Vec<&JsName> = owner.keys().copied().collect();
    for step in layout(table, &members, &names) {
        let Placed::Cycle(cycle) = step else {
            continue;
        };
        let owners: BTreeSet<ChunkOwner> = cycle
            .iter()
            .filter_map(|member| owner.get(&member.name).copied())
            .collect();
        if owners.len() > 1 {
            let names: Vec<&str> = cycle
                .iter()
                .map(|member| member.debug_path.as_str())
                .collect();
            let chunks: Vec<String> = owners.into_iter().map(&label).collect();
            dcx.err(format!(
                "the statics `{}` refer to each other but would be split across the chunks `{}`; \
                 a cycle of statics has to be in one chunk, so none of them can be a chunk's \
                 entry point",
                names.join("`, `"),
                chunks.join("`, `"),
            ));
        }
    }
}

/// Borrowed view of one chunk unit's held bindings and cross-chunk import graph for
/// [`evaluation_cycles`].
pub(crate) struct EvalUnit<'a> {
    pub(crate) owner: ChunkOwner,
    pub(crate) held: &'a [JsName],
    pub(crate) imported: &'a BTreeMap<ChunkOwner, BTreeSet<&'a JsName>>,
}

/// Reports every module level initializer that reads, around a cycle of chunk imports, a binding
/// another file declares.
///
/// Each [`EvalUnit`] holds what its chunk prints (the names it owns and the imports it replicates)
/// and the names it imports grouped by exporting [`ChunkOwner`]. The rule: if unit `at` imports a
/// binding from unit `from` and `from` imports (directly or through other units) from `at`, no
/// binding of `at` may name that binding. When a host's import path enters that cycle at `from`,
/// `from` first evaluates what it imports, `at` among them; `at` finds `from` already in progress
/// and evaluates first, so the read finds the binding in its temporal dead zone. Reads from
/// function bodies do not count: they run after every file has been evaluated, and an imported
/// function exists before any file evaluates.
///
/// Reported once per cycle of files, naming each read. Runs after [`split_cycles`], which
/// reports the narrower case of a cycle of statics split by an entry point in its own words.
pub(crate) fn evaluation_cycles(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    units: &[EvalUnit<'_>],
    owner: &BTreeMap<&JsName, ChunkOwner>,
    label: impl Fn(ChunkOwner) -> String,
) {
    let imported_by_owner: BTreeMap<ChunkOwner, &BTreeMap<ChunkOwner, BTreeSet<&JsName>>> = units
        .iter()
        .map(|unit| (unit.owner, unit.imported))
        .collect();

    // Which units each unit reaches through its imports (the graph has a handful of nodes).
    let reaches: BTreeMap<ChunkOwner, BTreeSet<ChunkOwner>> = units
        .iter()
        .map(|unit| {
            let mut seen = BTreeSet::new();
            let mut work = vec![unit.owner];
            while let Some(at) = work.pop() {
                if let Some(deps) = imported_by_owner.get(&at) {
                    for &from in deps.keys() {
                        if seen.insert(from) {
                            work.push(from);
                        }
                    }
                }
            }
            (unit.owner, seen)
        })
        .collect();

    // The reads, grouped by the cycle of files they run around (its members, sorted).
    let mut cycles: BTreeMap<BTreeSet<ChunkOwner>, Vec<String>> = BTreeMap::new();
    for unit in units {
        let at = unit.owner;
        for name in unit.held {
            let Some(item) = table.get(name) else {
                continue;
            };
            if owner.get(name) != Some(&at) {
                continue;
            }
            // Only a module level binding's initializer runs while its file is evaluated.
            let read_at_load = item.kind.is_binding();
            if !read_at_load {
                continue;
            }
            for referenced in &item.refs {
                let Some(&from) = owner.get(referenced) else {
                    continue;
                };
                if from == at
                    || !reaches
                        .get(&from)
                        .is_some_and(|targets| targets.contains(&at))
                {
                    continue;
                }
                let Some(target) = table
                    .get(referenced)
                    .filter(|target| target.kind.is_binding())
                else {
                    continue;
                };
                let members: BTreeSet<ChunkOwner> = units
                    .iter()
                    .map(|u| u.owner)
                    .filter(|&candidate| {
                        candidate == at
                            || (reaches[&at].contains(&candidate)
                                && reaches[&candidate].contains(&at))
                    })
                    .collect();
                cycles.entry(members).or_default().push(format!(
                    "`{}` in `{}` reads `{}` from `{}`",
                    item.debug_path,
                    label(at),
                    target.debug_path,
                    label(from),
                ));
            }
        }
    }

    for (members, reads) in cycles {
        let files: Vec<String> = members.into_iter().map(&label).collect();
        dcx.err(format!(
            "the chunks `{}` import each other, and module level initializers read bindings \
             around that cycle ({}); depending on which file a host loads first, one of these \
             reads would find its binding uninitialized. Only functions may be imported around \
             a cycle of chunks, and a `static` named as a chunk's entry point is what makes one: \
             name a function as the entry point instead",
            files.join("`, `"),
            reads.join("; "),
        ));
    }
}

#[cfg(test)]
mod tests {
    use rcgjs_object::index_vec::Idx;

    use super::*;
    use crate::item::Linkage;
    use crate::link::chunks::ChunkId;

    fn binding(name: &str, js: &str, refs: &[&str]) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Static,
            js: js.to_owned(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    fn table(items: Vec<LinkItem>) -> BTreeMap<JsName, LinkItem> {
        items
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect()
    }

    /// The order and the cycles of every binding in `table`.
    fn placed(table: &BTreeMap<JsName, LinkItem>) -> Vec<Vec<&str>> {
        let members: HashSet<&JsName> = table.keys().collect();
        let names: Vec<&JsName> = table.keys().collect();
        layout(table, &members, &names)
            .iter()
            .map(|step| match step {
                Placed::Item(item) => vec![item.name.as_str()],
                Placed::Cycle(cycle) => cycle.iter().map(|item| item.name.as_str()).collect(),
            })
            .collect()
    }

    fn printed(table: &BTreeMap<JsName, LinkItem>) -> (String, usize) {
        let members: HashSet<&JsName> = table.keys().collect();
        let names: Vec<&JsName> = table.keys().collect();
        let steps = layout(table, &members, &names);
        let dcx = Sink::new();
        let initialized = initialize_all(&dcx, steps);
        let text = print_order(&initialized)
            .iter()
            .map(|item| item.js.as_str())
            .collect();
        (text, dcx.errors() as usize)
    }

    #[test]
    fn a_graph_without_cycles_keeps_the_post_order() {
        let table = table(vec![
            binding("a", "let a = [b, c];\n", &["b", "c"]),
            binding("b", "let b = [d];\n", &["d"]),
            binding("c", "let c = [d];\n", &["d"]),
            binding("d", "let d = [];\n", &[]),
            binding("e", "let e = [a];\n", &["a"]),
        ]);
        assert_eq!(
            placed(&table),
            [vec!["d"], vec!["b"], vec!["c"], vec!["a"], vec!["e"]]
        );
        let (text, errors) = printed(&table);
        assert_eq!(errors, 0);
        assert_eq!(
            text,
            "let d = [];\nlet b = [d];\nlet c = [d];\nlet a = [b, c];\nlet e = [a];\n"
        );
    }

    /// A two-member cycle with a dependency and a dependent outside it: the dependency first, the
    /// cycle declared and then filled, the dependent after the whole cycle.
    #[test]
    fn a_cycle_is_declared_then_filled_between_its_dependencies_and_its_dependents() {
        let table = table(vec![
            binding(
                "a",
                "// a\nlet a = { id: 1, next: b, leaf: l };\n",
                &["b", "l"],
            ),
            binding("b", "// b\nlet b = { id: 2, next: a };\n", &["a"]),
            binding("l", "// l\nlet l = { id: 3 };\n", &[]),
            binding("z", "// z\nlet z = [a];\n", &["a"]),
        ]);
        assert_eq!(placed(&table), [vec!["l"], vec!["a", "b"], vec!["z"]]);
        let (text, errors) = printed(&table);
        assert_eq!(errors, 0);
        assert_eq!(
            text,
            "// l\nlet l = { id: 3 };\n\
             // a\nlet a = {};\n\
             // b\nlet b = {};\n\
             Object.assign(a, { id: 1, next: b, leaf: l });\n\
             Object.assign(b, { id: 2, next: a });\n\
             // z\nlet z = [a];\n"
        );
    }

    /// An item's own name is never among its `refs` (as the producers build them), so a static
    /// naming itself is found in its text; a string, a property or a key spelling the name is not
    /// a reference.
    #[test]
    fn a_static_naming_itself_is_a_cycle_of_one() {
        let table = table(vec![
            binding("s$h1", "let s$h1={me:s$h1};\n", &[]),
            binding(
                "r$h2",
                "// r$h2\nlet r$h2 = [{ buf: r$h2, off: 0 }];\n",
                &[],
            ),
            binding("t$h3", "let t$h3={t$h3:1,u:\"t$h3\",v:x.t$h3};\n", &["x"]),
            binding("x", "let x={};\n", &[]),
        ]);
        assert_eq!(
            placed(&table),
            [vec!["r$h2"], vec!["s$h1"], vec!["x"], vec!["t$h3"]]
        );
        let (text, errors) = printed(&table);
        assert_eq!(errors, 0);
        assert_eq!(
            text,
            "// r$h2\nlet r$h2 = [];\nObject.assign(r$h2, [{ buf: r$h2, off: 0 }]);\n\
             let s$h1={};\nObject.assign(s$h1,{me:s$h1});\n\
             let x={};\n\
             let t$h3={t$h3:1,u:\"t$h3\",v:x.t$h3};\n"
        );
    }

    /// Where a reference sits inside the literal does not matter: in an enum payload (the shape a
    /// niche-decoded `Option<&'static T>` takes, `{ TAG: "Some", _0: B }`), in a nested struct or
    /// in an array, the whole literal is evaluated only once every member exists.
    #[test]
    fn a_reference_inside_an_enum_payload_is_filled_like_any_other() {
        let table =
            table(vec![
            binding(
                "a$h1",
                "let a$h1 = { id: 1, next: { TAG: \"Some\", _0: b$h2 } };\n",
                &["b$h2"],
            ),
            binding(
                "b$h2",
                "let b$h2 = { id: 2, next: { TAG: \"Some\", _0: a$h1 }, all: [{ x: a$h1 }] };\n",
                &["a$h1"],
            ),
            binding("s$h3", "let s$h3={id:7,next:{TAG:\"Some\",_0:s$h3}};\n", &[]),
        ]);
        assert_eq!(placed(&table), [vec!["a$h1", "b$h2"], vec!["s$h3"]]);
        let (text, errors) = printed(&table);
        assert_eq!(errors, 0);
        assert_eq!(
            text,
            "let a$h1 = {};\nlet b$h2 = {};\n\
             Object.assign(a$h1, { id: 1, next: { TAG: \"Some\", _0: b$h2 } });\n\
             Object.assign(b$h2, { id: 2, next: { TAG: \"Some\", _0: a$h1 }, all: [{ x: a$h1 }] });\n\
             let s$h3={};\nObject.assign(s$h3,{id:7,next:{TAG:\"Some\",_0:s$h3}});\n"
        );
    }

    /// Two cycles joined by one edge are two components, the named one first.
    #[test]
    fn a_ring_and_a_cycle_it_names_are_two_components() {
        let table = table(vec![
            binding("x", "let x = { n: y, o: p };\n", &["y", "p"]),
            binding("y", "let y = { n: z };\n", &["z"]),
            binding("z", "let z = { n: x };\n", &["x"]),
            binding("p", "let p = { n: q };\n", &["q"]),
            binding("q", "let q = { n: p, s: \"}]{\" };\n", &["p"]),
        ]);
        assert_eq!(placed(&table), [vec!["p", "q"], vec!["x", "y", "z"]]);
        let (text, errors) = printed(&table);
        assert_eq!(errors, 0);
        assert!(text.starts_with("let p = {};\nlet q = {};\nObject.assign(p, { n: q });\n"));
        assert!(text.contains("Object.assign(q, { n: p, s: \"}]{\" });\n"));
        assert!(text.ends_with("Object.assign(z, { n: x });\n"));
    }

    /// A cycle the two-step form cannot express is a link error, never a reordering that throws at
    /// load.
    #[test]
    fn a_cycle_through_anything_but_a_literal_is_refused() {
        for (js, kind) in [
            ("let a = __rt.box(b);\n", ItemKind::Static),
            ("let a = { n: b }.n;\n", ItemKind::Static),
            ("let a = [b].concat([]);\n", ItemKind::Static),
            ("var a = { n: b };\n", ItemKind::Static),
            ("let a = { n: b }\n", ItemKind::Static),
            ("const a = [b];\n", ItemKind::Vtable),
        ] {
            let mut a = binding("a", js, &["b"]);
            a.kind = kind;
            let table = table(vec![a, binding("b", "let b = { n: a };\n", &["a"])]);
            let (text, errors) = printed(&table);
            assert_eq!(errors, 1, "{js}");
            assert!(text.contains(js), "{js}");
        }
    }

    #[test]
    fn a_literal_is_measured_past_the_brackets_in_its_strings() {
        assert_eq!(literal_len("{ a: \"}\", b: [1] }"), Some(18));
        assert_eq!(literal_len("[\"\\\"]\", 2]"), Some(10));
        assert_eq!(literal_len("{ a: 1 }.a"), Some(8));
        assert_eq!(literal_len("{ a: 'x' }"), None);
        assert_eq!(literal_len("{ a: [1 }"), None);
    }

    /// A declaration keeps the map entries that still point at it and drops those that pointed
    /// into the literal; every line of every fill maps where its member's declaration did, through
    /// the sources and names of the item that now holds it.
    #[test]
    fn every_line_of_a_cycle_stays_mapped() {
        let mut a = binding("a", "// a\nlet a = { next: b };\n", &["b"]);
        a.map.sources = vec!["src/a.rs".to_owned()];
        a.map.names = vec!["A".to_owned()];
        let seg = |line, col, source, src_line, src_col, name| MapSegment {
            line,
            col,
            source,
            src_line,
            src_col,
            name,
        };
        a.map.segments = vec![
            seg(0, 0, 0, 1, 0, None),
            seg(1, 0, 0, 3, 0, Some(0)),
            seg(1, 12, 0, 3, 4, None),
        ];
        let mut b = binding("b", "// b\nlet b = { next: a };\n", &["a"]);
        b.map.sources = vec!["src/b.rs".to_owned()];
        b.map.segments = vec![seg(0, 0, 0, 7, 0, None), seg(1, 0, 0, 8, 0, None)];
        let table = table(vec![a, b]);
        let members: HashSet<&JsName> = table.keys().collect();
        let names: Vec<&JsName> = table.keys().collect();
        let steps = layout(&table, &members, &names);
        let initialized = initialize_all(&Sink::new(), steps);
        let InitializedItem::Cycle(cycle) = &initialized[0] else {
            panic!("expected initialized cycle");
        };
        assert_eq!(
            cycle[0].map.segments,
            [seg(0, 0, 0, 1, 0, None), seg(1, 0, 0, 3, 0, Some(0))]
        );
        let last = &cycle[1];
        assert_eq!(
            last.js,
            "// b\nlet b = {};\nObject.assign(a, { next: b });\nObject.assign(b, { next: a });\n"
        );
        assert_eq!(last.map.sources, ["src/b.rs", "src/a.rs"]);
        assert_eq!(last.map.names, ["A"]);
        assert_eq!(
            last.map.segments,
            [
                seg(0, 0, 0, 7, 0, None),
                seg(1, 0, 0, 8, 0, None),
                seg(2, 0, 1, 3, 0, Some(0)),
                seg(3, 0, 0, 8, 0, None),
            ]
        );
    }

    /// A `__proto__` key, bare or quoted, at any depth, is found; a read, a string value or an
    /// element spelling it is not a key.
    #[test]
    fn a_proto_key_is_found_where_a_literal_would_take_it_as_the_prototype() {
        for text in [
            "{__proto__:a}",
            "{ id: 1, __proto__: b }",
            "{\"__proto__\": b}",
            "{[\"__proto__\"]:a}",
            "{ id: 1, [\"__proto__\"]: b }",
            "{ a: [{ x: 1 }, { __proto__ : 2 }] }",
            "{ a: [{ x: 1 }, { [\"__proto__\"]: 2 }] }",
        ] {
            assert!(has_proto_key(text), "{text}");
        }
        for text in [
            "{ a: x.__proto__ }",
            "{ a: \"__proto__\" }",
            "{ a: [\"__proto__\"] }",
            "[[\"__proto__\"]]",
            "{ a: x[\"__proto__\"] }",
            "[__proto__, 1]",
            "{ a: \"{__proto__:1}\" }",
            "{ __proto: 1, proto__: 2 }",
        ] {
            assert!(!has_proto_key(text), "{text}");
        }
    }

    /// A cycle member holding a `__proto__` key is refused, since `Object.assign` would not copy
    /// what that key sets.
    #[test]
    fn a_cycle_member_with_a_proto_key_is_refused() {
        let table = table(vec![
            binding("a", "let a = { id: 1, __proto__: b };\n", &["b"]),
            binding("b", "let b = { id: 2, __proto__: a };\n", &["a"]),
        ]);
        let (text, errors) = printed(&table);
        assert_eq!(errors, 1);
        assert!(text.contains("let a = { id: 1, __proto__: b };\n"));
    }

    /// Units 0 (a chunk whose entry point is the static `entry`) and 1 (shared).
    fn two_units(
        entry_refs: &[&str],
        shared_refs: &[&str],
    ) -> (BTreeMap<JsName, LinkItem>, Vec<Vec<JsName>>) {
        let mut function = binding("f", "function f() {}\n", &[]);
        function.kind = ItemKind::Fn;
        let mut reader = binding("g", "function g() { return entry; }\n", &["entry"]);
        reader.kind = ItemKind::Fn;
        let table = table(vec![
            binding("entry", "let entry = {};\n", entry_refs),
            binding("leaf", "let leaf = {};\n", &[]),
            binding("hold", "let hold = {};\n", shared_refs),
            function,
            reader,
        ]);
        let holds = vec![
            vec![JsName::new("entry".to_owned())],
            ["leaf", "hold", "f", "g"]
                .map(|name| JsName::new(name.to_owned()))
                .to_vec(),
        ];
        (table, holds)
    }

    /// How many errors `evaluation_cycles` reports for `two_units`, given what each unit imports.
    fn evaluation_errors(
        entry_refs: &[&str],
        shared_refs: &[&str],
        up: &[&str],
        down: &[&str],
    ) -> u32 {
        let entry_owner = ChunkOwner::Entry(ChunkId::new(0));
        let shared_owner = ChunkOwner::Shared;
        let (table, holds) = two_units(entry_refs, shared_refs);
        let owners = [entry_owner, shared_owner];
        let owner: BTreeMap<&JsName, ChunkOwner> = holds
            .iter()
            .zip(owners)
            .flat_map(|(held, at)| held.iter().map(move |name| (name, at)))
            .collect();
        let mut entry_imports: BTreeMap<ChunkOwner, BTreeSet<&JsName>> = BTreeMap::new();
        if !up.is_empty() {
            entry_imports.insert(
                shared_owner,
                up.iter()
                    .map(|name| table.get_key_value(*name).expect("known name").0)
                    .collect(),
            );
        }
        let mut shared_imports: BTreeMap<ChunkOwner, BTreeSet<&JsName>> = BTreeMap::new();
        if !down.is_empty() {
            shared_imports.insert(
                entry_owner,
                down.iter()
                    .map(|name| table.get_key_value(*name).expect("known name").0)
                    .collect(),
            );
        }
        let eval_units = [
            EvalUnit {
                owner: entry_owner,
                held: &holds[0],
                imported: &entry_imports,
            },
            EvalUnit {
                owner: shared_owner,
                held: &holds[1],
                imported: &shared_imports,
            },
        ];
        let dcx = Sink::new();
        evaluation_cycles(&dcx, &table, &eval_units, &owner, |at| match at {
            ChunkOwner::Entry(id) => format!("unit{}", id.index()),
            ChunkOwner::Shared => "unit_shared".to_owned(),
        });
        dcx.errors()
    }

    /// A binding read around a cycle of imports is refused whichever side reads it and however
    /// the other side uses its import; a function import, a read from a function body and a
    /// one-way import are fine.
    #[test]
    fn a_binding_read_around_a_cycle_of_chunk_imports_is_refused() {
        // The entry reads the shared `leaf`; the shared `hold` reads the entry.
        assert_eq!(
            evaluation_errors(&["leaf"], &["entry"], &["leaf"], &["entry"]),
            1
        );
        // The entry reads `leaf`; shared imports the entry back only for the function `g`.
        assert_eq!(evaluation_errors(&["leaf"], &[], &["leaf"], &["entry"]), 1);
        // The entry imports only the function `f`; the shared `hold` reads the entry.
        assert_eq!(evaluation_errors(&["f"], &["entry"], &["f"], &["entry"]), 1);
        // Around the cycle only a function is read, and the entry is named from a function body.
        assert_eq!(evaluation_errors(&["f"], &[], &["f"], &["entry"]), 0);
        // One way only: the entry reads `leaf`, nothing imports the entry.
        assert_eq!(evaluation_errors(&["leaf"], &[], &["leaf"], &[]), 0);
        // One way only: the shared `hold` reads the entry, which imports nothing.
        assert_eq!(evaluation_errors(&[], &["entry"], &[], &["entry"]), 0);
    }

    /// A cycle whose members two chunks would own is refused; one owner is fine.
    #[test]
    fn a_cycle_split_across_chunks_is_refused() {
        let table = table(vec![
            binding("a", "let a = { n: b };\n", &["b"]),
            binding("b", "let b = { n: a };\n", &["a"]),
            binding("c", "let c = [];\n", &[]),
        ]);
        let [a, b, c] = ["a", "b", "c"].map(|name| JsName::new(name.to_owned()));
        let entry0 = ChunkOwner::Entry(ChunkId::new(0));
        let shared = ChunkOwner::Shared;
        let label = |at: ChunkOwner| match at {
            ChunkOwner::Entry(id) => format!("chunk{}", id.index()),
            ChunkOwner::Shared => "shared".to_owned(),
        };
        let together: BTreeMap<&JsName, ChunkOwner> = [(&a, shared), (&b, shared), (&c, entry0)]
            .into_iter()
            .collect();
        let dcx = Sink::new();
        split_cycles(&dcx, &table, &together, label);
        assert_eq!(dcx.errors(), 0);
        let apart: BTreeMap<&JsName, ChunkOwner> = [(&a, entry0), (&b, shared), (&c, entry0)]
            .into_iter()
            .collect();
        let dcx = Sink::new();
        split_cycles(&dcx, &table, &apart, label);
        assert_eq!(dcx.errors(), 1);
    }

    /// Only members are walked: a binding another chunk owns is neither placed nor followed.
    #[test]
    fn a_cycle_is_only_found_among_the_members() {
        let table = table(vec![
            binding("a", "let a = { n: b };\n", &["b"]),
            binding("b", "let b = { n: a };\n", &["a"]),
        ]);
        let only_a = JsName::new("a".to_owned());
        let members: HashSet<&JsName> = [&only_a].into_iter().collect();
        let names = vec![&only_a];
        let steps = layout(&table, &members, &names);
        assert!(matches!(steps.as_slice(), [Placed::Item(item)] if item.name.as_str() == "a"));
    }

    /// A cycle reading nested object/array sub-containers off cycle members initializes via
    /// three-step skeleton pre-allocation, while reading a scalar or unresolvable property off
    /// a cycle member stays refused.
    #[test]
    fn a_cycle_reading_member_subfields_preallocates_containers_and_refuses_scalars() {
        let check = |items: Vec<LinkItem>| -> (String, usize) { printed(&table(items)) };

        // 1-step primitive field cycle (`{ buf: b, off: "x" }`), string/key/non-cycle dot.
        let (_, errs) = check(vec![
            binding(
                "a",
                "let a = { x: 11, next: { buf: b, off: \"x\" }, b: 1, tag: \"b.inner\", ext: x.b.val };\n",
                &["b"],
            ),
            binding(
                "b",
                "let b = { x: 22, next: { buf: a, off: \"x\" } };\n",
                &["a"],
            ),
        ]);
        assert_eq!(errs, 0);

        // Mutual aggregate sub-field cycle (`other: b.inner`).
        let (text, errs) = check(vec![
            binding(
                "a",
                "let a = { inner: { v: 1 }, other: b.inner };\n",
                &["b"],
            ),
            binding(
                "b",
                "let b = { inner: { v: 2 }, other: a.inner };\n",
                &["a"],
            ),
        ]);
        assert_eq!(errs, 0);
        assert_eq!(
            text,
            "let a = {};\n\
             let b = {};\n\
             a.inner = {};\n\
             b.inner = {};\n\
             Object.assign(b.inner, { v: 2 });\n\
             Object.assign(a.inner, { v: 1 });\n\
             Object.assign(a, { inner: a.inner, other: b.inner });\n\
             Object.assign(b, { inner: b.inner, other: a.inner });\n"
        );

        // Self-referential aggregate sub-field (`ptr: s.inner`).
        let (text, errs) = check(vec![binding(
            "s",
            "let s = { inner: { v: 42 }, ptr: s.inner };\n",
            &[],
        )]);
        assert_eq!(errs, 0);
        assert_eq!(
            text,
            "let s = {};\n\
             s.inner = {};\n\
             Object.assign(s.inner, { v: 42 });\n\
             Object.assign(s, { inner: s.inner, ptr: s.inner });\n"
        );

        // Self-referential nested primitive slot (`{ buf: s.inner, off: "val" }`).
        let (text, errs) = check(vec![binding(
            "s",
            "let s = { inner: { val: 42 }, ptr: { buf: s.inner, off: \"val\" } };\n",
            &[],
        )]);
        assert_eq!(errs, 0);
        assert!(text.contains("s.inner = {};\n"));
        assert!(text.contains("Object.assign(s.inner, { val: 42 });\n"));

        // Self-referential nested slice (`{ buf: s.arr, off: 0, len: 3 }`).
        let (text, errs) = check(vec![binding(
            "s",
            "let s = { arr: [10, 20, 30], sl: { buf: s.arr, off: 0, len: 3 } };\n",
            &[],
        )]);
        assert_eq!(errs, 0);
        assert!(text.contains("s.arr = [];\n"));
        assert!(text.contains("Object.assign(s.arr, [10, 20, 30]);\n"));

        // Bracket element read (`other: b[0]`).
        let (text, errs) = check(vec![
            binding("a", "let a = [{ v: 1 }, b[0]];\n", &["b"]),
            binding("b", "let b = [{ v: 2 }, a[0]];\n", &["a"]),
        ]);
        assert_eq!(errs, 0);
        assert!(text.contains("a[0] = {};\n"));
        assert!(text.contains("b[0] = {};\n"));
        assert!(text.contains("Object.assign(a, [a[0], b[0]]);\n"));

        // Refused: reading a scalar property off a cycle member (`other: b.scalar`).
        let (_, errs) = check(vec![
            binding("a", "let a = { scalar: 1, other: b.scalar };\n", &["b"]),
            binding("b", "let b = { scalar: 2, other: a.scalar };\n", &["a"]),
        ]);
        assert_eq!(errs, 1);

        // Refused: reading a missing property off a cycle member.
        let (_, errs) = check(vec![
            binding("a", "let a = { x: 1, other: b.missing };\n", &["b"]),
            binding("b", "let b = { x: 2, other: a };\n", &["a"]),
        ]);
        assert_eq!(errs, 1);
    }
}
