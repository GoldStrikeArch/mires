//! Bundled `runtime/shim.js` index, helper dependency closure, and `__rt` member discovery.
//!
//! Owns the embedded `runtime/shim.js` source ([`SHIM`]), parses it once per process into
//! [`ShimIndex`], and scans JavaScript programs via [`rcgjs_object::jslex`] to discover direct
//! and transitive runtime helper dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use rcgjs_object::jslex::{self, TokenKind};

/// The consumer-side runtime, whose members price helper closures and supply emitted shims.
pub(crate) const SHIM: &str = include_str!("../../runtime/shim.js");

/// SHA-256 hex digest of the bundled `runtime/shim.js` source.
pub fn runtime_source_sha256() -> String {
    rcgjs_object::artifact::sha256(SHIM.as_bytes())
}

/// Every `__rt` member's source bytes, by name: the price of a `Helper(member)` facility node.
///
/// Parsed from the bundled `runtime/shim.js` exactly as `scripts/minimal-shim.mjs` slices
/// members, so the byte a helper is priced at is the byte `minimal-shim` ships.
pub fn helper_bytes() -> BTreeMap<String, u64> {
    shim()
        .members
        .iter()
        .map(|(name, source)| (name.clone(), source.len() as u64))
        .collect()
}

/// The transitive runtime members reached by `direct`, using the same member statements and
/// reference closure as `scripts/minimal-shim.mjs`.
pub fn helper_closure(direct: &BTreeSet<String>) -> BTreeSet<String> {
    shim().closure(direct)
}

/// Every runtime helper directly mentioned by a compact program.
pub fn runtime_members(program: &str) -> BTreeSet<String> {
    referenced_members(program)
}

/// Deterministic source for the transitive runtime-helper closure of `direct`.
#[cfg(test)]
pub fn helper_program(direct: &BTreeSet<String>) -> String {
    let shim = shim();
    let mut program = String::new();
    for member in shim.closure(direct) {
        if let Some(source) = shim.members.get(&member) {
            program.push_str(source);
            program.push('\n');
        }
    }
    program
}

/// The bundled `runtime/shim.js`, parsed once per process.
pub(crate) fn shim() -> &'static ShimIndex {
    static SHIM_INDEX: OnceLock<ShimIndex> = OnceLock::new();
    SHIM_INDEX.get_or_init(|| ShimIndex::of(SHIM))
}

/// One shim source's member statements, and each member's direct dependencies under
/// `minimal-shim.mjs`'s closure rule. Neither depends on which members a program reaches, so a
/// closure is a walk over this index rather than a re-parse.
pub(crate) struct ShimIndex {
    /// Member names in original `runtime/shim.js` declaration order.
    pub(crate) order: Vec<String>,
    /// Every member's statement, by name ([`shim_members_ordered`]).
    pub(crate) members: BTreeMap<String, String>,
    /// The members each member's statement reaches directly: the runtime members it references,
    /// and the owner of every lexical helper binding it mentions.
    dependencies: BTreeMap<String, BTreeSet<String>>,
}

impl ShimIndex {
    pub(crate) fn of(source: &str) -> ShimIndex {
        let (order, members) = shim_members_ordered(source);
        // Match minimal-shim's source groups: lexical helper declarations travel
        // with the runtime member preceding them, even when another member calls them.
        let mut bindings = BTreeMap::new();
        for (name, source) in &members {
            for line in source.lines() {
                let Some(declaration) = ["const ", "let ", "var ", "function "]
                    .into_iter()
                    .find_map(|prefix| line.strip_prefix(prefix))
                else {
                    continue;
                };
                let binding = declaration
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .next()
                    .filter(|candidate| jslex::is_ascii_ident(candidate));
                if let Some(binding) = binding {
                    bindings.insert(binding.to_owned(), name.clone());
                }
            }
        }
        let dependencies = members
            .iter()
            .map(|(name, statement)| {
                let mut dependencies = BTreeSet::new();
                scan_js(statement, |event| match event {
                    JsScanEvent::RtMember(member) => {
                        dependencies.insert(member.to_owned());
                    }
                    JsScanEvent::Ident(token) => {
                        if let Some(owner) = bindings.get(token) {
                            dependencies.insert(owner.clone());
                        }
                    }
                });
                (name.clone(), dependencies)
            })
            .collect();
        ShimIndex {
            order,
            members,
            dependencies,
        }
    }

    /// `direct` and every member it transitively depends on. A name that is not a member is
    /// kept and has no dependencies.
    pub(crate) fn closure(&self, direct: &BTreeSet<String>) -> BTreeSet<String> {
        crate::profile::bump(crate::profile::Counter::ShimClosure);
        let mut needed = direct.clone();
        let mut queue: Vec<&str> = direct.iter().map(String::as_str).collect();
        while let Some(name) = queue.pop() {
            let Some(dependencies) = self.dependencies.get(name) else {
                continue;
            };
            for dependency in dependencies {
                if needed.insert(dependency.clone()) {
                    queue.push(dependency);
                }
            }
        }
        needed
    }
}

/// Every member statement in any shim source, alongside original declaration order.
/// Split out so the parser and closure are testable.
///
/// The shim's rigid shape (its own documented contract, relied on by `minimal-shim.mjs`): one
/// opening `globalThis.__rt = { name: body, … };` literal, then one top-level
/// `globalThis.__rt.name = …` assignment per member, each ending immediately before the next
/// member's leading comments.
fn shim_members_ordered(source: &str) -> (Vec<String>, BTreeMap<String, String>) {
    crate::profile::bump(crate::profile::Counter::ShimMembers);
    let lines: Vec<&str> = source.lines().collect();
    let mut order = Vec::new();
    let mut members = BTreeMap::new();

    let open = lines
        .iter()
        .position(|line| line.starts_with("globalThis.__rt = {"))
        .expect("the shim opens with `globalThis.__rt = {`");
    let close = lines[open..]
        .iter()
        .position(|line| *line == "};")
        .map(|offset| open + offset)
        .expect("the shim's opening object literal is closed");

    // The literal's entries, spelled as the standalone assignment minimal-shim publishes them as.
    let mut entry: Option<(String, Vec<&str>)> = None;
    let flush = |entry: &mut Option<(String, Vec<&str>)>,
                 order: &mut Vec<String>,
                 members: &mut BTreeMap<String, String>| {
        if let Some((name, body)) = entry.take() {
            let body = body.join("\n");
            let body = body.trim_end().trim_end_matches(',');
            let statement = format!("globalThis.__rt.{name} = {body};");
            if !members.contains_key(&name) {
                order.push(name.clone());
            }
            members.insert(name, statement);
        }
    };
    for line in &lines[open + 1..close] {
        if let Some((name, rest)) = literal_entry(line) {
            flush(&mut entry, &mut order, &mut members);
            entry = Some((name, vec![rest]));
        } else if let Some((_, body)) = entry.as_mut() {
            if !line.trim_start().starts_with("//") {
                body.push(line);
            }
        }
    }
    flush(&mut entry, &mut order, &mut members);

    // The later members: assignment start to the last non-blank, non-comment line before the next.
    let starts: Vec<(usize, String)> = lines
        .iter()
        .enumerate()
        .skip(close + 1)
        .filter_map(|(index, line)| Some((index, assignment_name(line)?)))
        .collect();
    for (position, (from, name)) in starts.iter().enumerate() {
        let mut to = starts
            .get(position + 1)
            .map_or(lines.len(), |(next, _)| *next)
            - 1;
        while to > *from && (lines[to].trim().is_empty() || lines[to].starts_with("//")) {
            to -= 1;
        }
        if !members.contains_key(name) {
            order.push(name.clone());
        }
        members.insert(name.clone(), lines[*from..=to].join("\n"));
    }
    (order, members)
}

#[cfg(test)]
fn shim_members(source: &str) -> BTreeMap<String, String> {
    shim_members_ordered(source).1
}

/// The closure of `direct` over any shim source, parsed here. The bundled shim's closure is
/// [`helper_closure`], served from its parsed-once index.
#[cfg(test)]
fn shim_helper_closure(source: &str, direct: &BTreeSet<String>) -> BTreeSet<String> {
    ShimIndex::of(source).closure(direct)
}

/// Every runtime member reference in JavaScript source, skipping strings, template literal text,
/// comments, and regular expression literals. Mirrors `scripts/minimal-shim.mjs::referencedMembers`.
pub(crate) fn referenced_members(source: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    scan_js(source, |event| {
        if let JsScanEvent::RtMember(member) = event {
            found.insert(member.to_owned());
        }
    });
    found
}

#[derive(Clone, Copy)]
enum JsScanEvent<'a> {
    RtMember(&'a str),
    Ident(&'a str),
}

/// Scans JavaScript source once outside string literals, template literal text, comments, and
/// regular expression literals, emitting [`JsScanEvent::RtMember`] for every
/// `(globalThis.)?__rt.<name>` reference and [`JsScanEvent::Ident`] for every standalone
/// (non-property-access) identifier.
///
/// Mirrors `scripts/minimal-shim.mjs::scanJs` so linker manifests and shim extraction agree
/// exactly on runtime member references and lexical helper dependencies.
fn scan_js<'a>(source: &'a str, mut on_event: impl FnMut(JsScanEvent<'a>)) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RtState {
        None,
        Dot,
        GlobalThis,
        GlobalThisDot,
        Rt,
        RtDot,
    }

    let mut rt_state = RtState::None;
    jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => {
            let was_after_dot = matches!(
                rt_state,
                RtState::Dot | RtState::GlobalThisDot | RtState::RtDot
            );
            if rt_state == RtState::RtDot {
                if jslex::is_ascii_ident(text) {
                    on_event(JsScanEvent::RtMember(text));
                }
                rt_state = RtState::None;
            } else if rt_state == RtState::GlobalThisDot && text == "__rt" {
                rt_state = RtState::Rt;
            } else if !was_after_dot {
                if jslex::is_ascii_ident(text) {
                    on_event(JsScanEvent::Ident(text));
                }
                rt_state = match text {
                    "globalThis" => RtState::GlobalThis,
                    "__rt" => RtState::Rt,
                    _ => RtState::None,
                };
            } else {
                rt_state = RtState::None;
            }
        }
        TokenKind::Punct if matches!(text, "." | "?.") => {
            rt_state = match rt_state {
                RtState::GlobalThis => RtState::GlobalThisDot,
                RtState::Rt => RtState::RtDot,
                _ => RtState::Dot,
            };
        }
        _ => {
            rt_state = RtState::None;
        }
    });
}

/// `  name: rest` at the top of one opening-literal entry, or `None`.
fn literal_entry(line: &str) -> Option<(String, &str)> {
    let rest = line.strip_prefix("  ")?;
    if rest.starts_with(' ') {
        return None;
    }
    let colon = rest.find(':')?;
    let name = &rest[..colon];
    jslex::is_ascii_ident(name).then(|| (name.to_owned(), rest[colon + 1..].trim_start()))
}

/// `globalThis.__rt.name =` at the top of one member assignment, or `None`.
fn assignment_name(line: &str) -> Option<String> {
    let rest = line.strip_prefix("globalThis.__rt.")?;
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(rest.len());
    let name = &rest[..end];
    (jslex::is_ascii_ident(name) && rest[end..].trim_start().starts_with('='))
        .then(|| name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_helper_dependencies_retain_the_owning_member() {
        let source = "globalThis.__rt = {\n};\n\
globalThis.__rt.inner = value => value;\n\
globalThis.__rt.unused = () => 0;\n\
globalThis.__rt.owner = () => 0;\n\
const localHelper = value => globalThis.__rt.inner(value);\n\
globalThis.__rt.caller = () => localHelper(7);\n";
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["caller".to_owned()])),
            ["caller", "inner", "owner"]
                .map(str::to_owned)
                .into_iter()
                .collect(),
        );
    }

    /// The shim parser prices every member the runtime installs, the opening literal's entries
    /// spelled exactly as `minimal-shim.mjs` publishes them.
    #[test]
    fn the_shim_members_are_priced() {
        let members = helper_bytes();
        assert_eq!(
            members.get("js_log_i32").copied(),
            Some("globalThis.__rt.js_log_i32 = (x) => console.log(x);".len() as u64)
        );
        for member in ["js_abort", "str_bytes", "bytes_str", "native_f64_to_string"] {
            assert!(
                members.get(member).is_some_and(|bytes| *bytes > 0),
                "missing or empty member {member}"
            );
        }
        // Deterministic: two parses agree exactly.
        assert_eq!(members, helper_bytes());
    }

    #[test]
    fn helper_costs_follow_transitive_runtime_references() {
        let source = r#"globalThis.__rt = {
  leaf: () => 1,
  middle: () => __rt.leaf(),
};

globalThis.__rt.root = () => globalThis.__rt.middle();
"#;
        let direct = BTreeSet::from(["root".to_owned()]);
        assert_eq!(
            shim_helper_closure(source, &direct),
            BTreeSet::from(["leaf".to_owned(), "middle".to_owned(), "root".to_owned()])
        );
        assert_eq!(
            referenced_members("x__rt.nope(); obj.__rt.nope(); __rt.yes();"),
            BTreeSet::from(["yes".to_owned()])
        );
    }

    /// The closure as it was computed before the shim was indexed: a fresh parse, and the
    /// dependencies of each member re-derived as the walk reaches it.
    fn uncached_closure(source: &str, direct: &BTreeSet<String>) -> BTreeSet<String> {
        let members = shim_members(source);
        let mut bindings = BTreeMap::new();
        for (name, source) in &members {
            for line in source.lines() {
                let Some(declaration) = ["const ", "let ", "var ", "function "]
                    .into_iter()
                    .find_map(|prefix| line.strip_prefix(prefix))
                else {
                    continue;
                };
                let binding = declaration
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .next()
                    .filter(|candidate| jslex::is_ascii_ident(candidate));
                if let Some(binding) = binding {
                    bindings.insert(binding.to_owned(), name.clone());
                }
            }
        }
        let mut needed = direct.clone();
        let mut queue: Vec<String> = direct.iter().cloned().collect();
        while let Some(name) = queue.pop() {
            let Some(statement) = members.get(&name) else {
                continue;
            };
            let mut dependencies = BTreeSet::new();
            scan_js(statement, |event| match event {
                JsScanEvent::RtMember(member) => {
                    dependencies.insert(member.to_owned());
                }
                JsScanEvent::Ident(token) => {
                    if let Some(owner) = bindings.get(token) {
                        dependencies.insert(owner.clone());
                    }
                }
            });
            for dependency in dependencies {
                if needed.insert(dependency.clone()) {
                    queue.push(dependency);
                }
            }
        }
        needed
    }

    /// `helper_program` before the shim was indexed.
    fn uncached_helper_program(direct: &BTreeSet<String>) -> String {
        let members = shim_members(SHIM);
        let closure = uncached_closure(SHIM, direct);
        let mut program = String::new();
        for member in closure {
            if let Some(source) = members.get(&member) {
                program.push_str(source);
                program.push('\n');
            }
        }
        program
    }

    /// The parsed-once shim answers exactly what a fresh parse per call did: for no member,
    /// every member alone, members `minimal-shim.mjs` would be handed by real programs, names
    /// the shim does not define, and every member at once.
    #[test]
    fn the_indexed_shim_matches_a_fresh_parse() {
        let members = shim_members(SHIM);
        let declares = |line: &str| {
            ["const ", "let ", "function "]
                .iter()
                .any(|p| line.starts_with(p))
        };
        assert!(
            members
                .values()
                .flat_map(|statement| statement.lines())
                .any(declares),
            "the shim declares lexical helpers, so the binding rule is exercised"
        );
        let set = |names: &[&str]| -> BTreeSet<String> {
            names.iter().map(|name| (*name).to_owned()).collect()
        };
        let mut directs = vec![
            BTreeSet::new(),
            set(&["js_log_i32", "js_abort"]),
            set(&["str_bytes", "bytes_str", "native_f64_to_string"]),
            set(&["not_a_member", "bytes_str"]),
            set(&["not_a_member"]),
            members.keys().cloned().collect(),
        ];
        directs.extend(members.keys().map(|name| set(&[name.as_str()])));
        let mut reaches_further = false;
        for direct in &directs {
            let closure = helper_closure(direct);
            assert_eq!(closure, uncached_closure(SHIM, direct), "{direct:?}");
            assert_eq!(
                helper_program(direct),
                uncached_helper_program(direct),
                "{direct:?}"
            );
            reaches_further |= closure.len() > direct.len();
        }
        assert!(reaches_further, "some member depends on another");
        assert_eq!(
            helper_bytes(),
            members
                .iter()
                .map(|(name, source)| (name.clone(), source.len() as u64))
                .collect::<BTreeMap<_, _>>()
        );
    }

    #[test]
    fn plain_vec_closure_excludes_byte_view_machinery() {
        let bytes = helper_bytes();
        assert!(
            !bytes.contains_key("_alloc_byte_proxy"),
            "eager proxy helper must stay deleted from runtime/shim.js"
        );
        let vec_direct: BTreeSet<String> = [
            "alloc",
            "alloc_zeroed",
            "realloc",
            "dealloc",
            "unscale",
            "unscale_scalar",
            "unscale_uninit",
            "retype",
            "scale",
            "slice_from_parts",
            "byte_slice_ref",
            "copy",
            "copy_nonoverlapping",
            "write_bytes",
            "ptr_eq",
            "ptr_cmp",
            "addr",
            "offset",
            "thin",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let closure = helper_closure(&vec_direct);
        for forbidden in [
            "_bv_enable",
            "_byte_view",
            "_byte_load",
            "_byte_store",
            "_prep_copy",
            "_unwrap_view",
            "_alloc_byte_proxy",
        ] {
            assert!(
                !closure.contains(forbidden),
                "plain Vec/Box helper set unexpectedly pulled `{forbidden}`: {closure:?}"
            );
        }
        for trigger in ["scale_scalar", "byte_sign", "read_byte", "write_byte"] {
            let direct: BTreeSet<String> = [trigger.to_owned()].into_iter().collect();
            let trigger_closure = helper_closure(&direct);
            assert!(
                trigger_closure.contains("_bv_enable"),
                "`{trigger}` must pull `_bv_enable`: {trigger_closure:?}"
            );
        }
    }

    #[test]
    fn referenced_members_skips_strings_templates_comments_and_regex() {
        let js = r#"
const a = "__rt.not_a_helper";
const b = '__rt.also_fake';
const c = "escaped \" __rt.escaped_fake";
// __rt.comment
/* __rt.block */
const d = `__rt.tpl`;
const e = `escaped \${__rt.esc_tpl} ${__rt.inside_tpl}`;
const f = `${ { k: 1 } } __rt.after_obj ${`inner ${__rt.nested_tpl} __rt.fake_inner`} __rt.fake_outer`;
const g = /__rt.regex/;
const h = /[a/]__rt.in_class/gi;
if (cond) /__rt.after_if/.test(s);
function r() { return /__rt.after_ret/.test(s); }
const div1 = (x + y) / __rt.after_div();
const div2 = x / __rt.after_ident_div();
const div3 = x++ / __rt.after_inc_div();
const div4 = obj.return / __rt.after_prop_div();
const arr = [...__rt.spread];
foo__rt.bar();
obj.__rt.prop();
obj.globalThis.__rt.prop2();
λ__rt.unicode_prefix();
__rt.real();
globalThis.__rt.global_real();
"#;
        let expected: BTreeSet<String> = [
            "inside_tpl",
            "nested_tpl",
            "after_div",
            "after_ident_div",
            "after_inc_div",
            "after_prop_div",
            "spread",
            "real",
            "global_real",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(referenced_members(js), expected);
    }

    #[test]
    fn shim_index_skips_lexical_bindings_in_comments_strings_and_properties() {
        let source = r#"globalThis.__rt = {
};
globalThis.__rt.owner = () => 0;
const localHelper = () => 42;
globalThis.__rt.clean = (obj) => {
  // localHelper
  /* localHelper */
  const s = "localHelper";
  const t = `localHelper`;
  const r = /localHelper/;
  return [s, t, r, obj.localHelper];
};
globalThis.__rt.tpl_caller = () => `${localHelper()}`;
"#;
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["clean".to_owned()])),
            BTreeSet::from(["clean".to_owned()])
        );
        assert_eq!(
            shim_helper_closure(source, &BTreeSet::from(["tpl_caller".to_owned()])),
            BTreeSet::from(["owner".to_owned(), "tpl_caller".to_owned()])
        );
    }

    #[test]
    fn bstr_and_byte_store_closures_do_not_leak_unrelated_helpers() {
        let units = helper_closure(&BTreeSet::from(["_bstr_units".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !units.contains(forbidden),
                "`_bstr_units` unexpectedly pulled `{forbidden}`: {units:?}"
            );
        }
        assert!(
            !helper_program(&BTreeSet::from(["_bstr_units".to_owned()]))
                .contains("_bstr_utf8_to_latin1"),
            "`_bstr_units` should not carry `bstr_in`'s `_bstr_utf8_to_latin1` helper"
        );

        let bstr_in = helper_closure(&BTreeSet::from(["bstr_in".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !bstr_in.contains(forbidden),
                "`bstr_in` unexpectedly pulled `{forbidden}`: {bstr_in:?}"
            );
        }

        let bstr_out = helper_closure(&BTreeSet::from(["bstr_out".to_owned()]));
        assert!(
            !bstr_out.contains("bytes_is_ascii"),
            "`bstr_out` unexpectedly pulled `bytes_is_ascii`: {bstr_out:?}"
        );

        let bstr_utf8_bytes = helper_closure(&BTreeSet::from(["bstr_utf8_bytes".to_owned()]));
        assert!(
            !bstr_utf8_bytes.contains("_bstr_sub_reset"),
            "`bstr_utf8_bytes` unexpectedly pulled `_bstr_sub_reset`: {bstr_utf8_bytes:?}"
        );

        let bstr_of = helper_closure(&BTreeSet::from(["bstr_of".to_owned()]));
        for forbidden in ["bytes_str", "_ASCII_CHUNK", "_decoder"] {
            assert!(
                !bstr_of.contains(forbidden),
                "`bstr_of` unexpectedly pulled `{forbidden}`: {bstr_of:?}"
            );
        }
        assert!(
            !helper_program(&BTreeSet::from(["bstr_of".to_owned()])).contains("_bstr_buf_from"),
            "`bstr_of` / `_bstr_sub_reset` should not carry `bstr_bytes`'s `_bstr_buf_from` helper"
        );

        let byte_store = helper_closure(&BTreeSet::from(["_byte_store".to_owned()]));
        assert!(
            !byte_store.contains("_byte_load"),
            "`_byte_store` unexpectedly pulled `_byte_load`: {byte_store:?}"
        );
    }
}
