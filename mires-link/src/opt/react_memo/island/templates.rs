//! Phase 3B: Linker-synthesized static HTML DOM templates, subtree matching,
//! `UseAudit`-backed safety proofs, IR lowering, and `TplSliceBuilder` emission.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CallSemantic, ConstTree, HostPayload, ItemId, TypeId};
use mires_object::jir::types::{BoundaryKind, RepresentationCandidate, TypeKind, TypeTable};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Carrier, Dominators, Func, InvokeOp, Op, OpKind, RBlockId, RCallee, RTerm, ValueId,
};
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::super::analysis::match_react_element_objlit;
use super::super::callbacks::js_arg_method_name;
use super::super::common::{
    build_defs_and_uses, host_marker_op, is_host_handle_like, is_plain_primitive_scalar,
    single_non_zst_field, synthetic_def, DefsAndUses,
};
use super::super::eq_synth::{ensure_synth_interns, SynthIds};
use super::classify::{is_svg_tag, scan_render_callees};
use super::ir_util::{
    add_item_ref, block_param_incoming_args, collect_slot_set_values, ensure_entry_rt_val,
    identity_wrapper_arg, is_element_clone_objlit, is_memo_cache_arr_val, is_null_or_undef_val,
    is_object_is_call, is_objlit_sole_children_val, is_used_only_in_memo_cache_stores,
    is_vec_push_call, match_jsx_call, peel_value, peel_value_with_id_wrap,
    react_element_objlit_ref, static_str_peeled, sweep_dead_value_ops, TermUseMode, UseAudit,
    UseAuditPolicy, UseForwardFlags, UseStep,
};
use super::{
    ElementCtorSummary, FuncTable, IslandFactFlags, IslandMode, IslandPlan, IslandRuntime,
    MAX_TPL_HOST_NODES, MAX_TPL_SLOTS,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum TplSlotOp {
    Text = 0,
    Class = 1,
    Attr = 2,
    EnumAttr = 3,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum TplStaticVal {
    Str(String),
    U32(u32),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum TplChild {
    TextSlot(u32),
    StaticText(String),
    Element(TplNode),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct TplNode {
    pub(super) tag: String,
    pub(super) static_props: Vec<(String, TplStaticVal)>,
    pub(super) slot_bindings: Vec<(u32, String)>,
    pub(super) children: Vec<TplChild>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct CanonicalTemplateSpec {
    pub(super) root_tag: String,
    pub(super) html_str: String,
    pub(super) slot_ops: Vec<TplSlotOp>,
    pub(super) slot_attrs: Option<Vec<Option<String>>>,
    pub(super) root_tree: TplNode,
}

struct HostElemOpInfo {
    tag: String,
    props: Option<ValueId>,
    key: Option<ValueId>,
}

struct MatchedTemplate {
    root_block: RBlockId,
    root_op_idx: usize,
    root_is_invoke: bool,
    key_val: Option<ValueId>,
    spec: CanonicalTemplateSpec,
    slot_vals: Vec<ValueId>,
    host_nodes: usize,
    absorbed_ops: BTreeSet<(RBlockId, usize)>,
    absorbed_elem_ops: BTreeSet<(RBlockId, usize)>,
}

pub(super) fn synthesize_static_templates(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    plan: &IslandPlan,
    direct_island_fns: &BTreeSet<JsName>,
) -> (
    BTreeSet<JsName>,
    Vec<CanonicalTemplateSpec>,
    BTreeMap<JsName, u32>,
) {
    let targets = collect_template_targets(plan);
    if targets.is_empty() {
        return (BTreeSet::new(), Vec::new(), BTreeMap::new());
    }

    let mut per_func_matches: Vec<(JsName, Vec<MatchedTemplate>)> = Vec::new();
    for fn_name in &targets {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fn_name),
            table.get(fn_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let matched =
            find_maximal_templates_in_func(func, interns, table, funcs, &plan.element_ctors);
        if !matched.is_empty() {
            per_func_matches.push((fn_name.clone(), matched));
        }
    }

    if per_func_matches.is_empty() {
        return (BTreeSet::new(), Vec::new(), BTreeMap::new());
    }

    let mut spec_to_id: BTreeMap<CanonicalTemplateSpec, u32> = BTreeMap::new();
    let mut specs: Vec<CanonicalTemplateSpec> = Vec::new();
    let mut assigned_per_func: Vec<(JsName, Vec<(MatchedTemplate, u32)>)> =
        Vec::with_capacity(per_func_matches.len());

    for (fn_name, matched) in per_func_matches {
        let mut with_ids = Vec::with_capacity(matched.len());
        for m in matched {
            let id = if let Some(&existing) = spec_to_id.get(&m.spec) {
                existing
            } else {
                let next_id = u32::try_from(specs.len()).expect("template count fits in u32");
                spec_to_id.insert(m.spec.clone(), next_id);
                specs.push(m.spec.clone());
                next_id
            };
            with_ids.push((m, id));
        }
        assigned_per_func.push((fn_name, with_ids));
    }

    let mut touched = BTreeSet::new();
    let mut templates_by_fn = BTreeMap::new();
    for (fn_name, matches_with_ids) in assigned_per_func {
        let count = matches_with_ids.len() as u32;
        let use_direct = plan.runtime.browser_dom_only && direct_island_fns.contains(&fn_name);
        if rewrite_templates_in_func(
            table,
            funcs,
            &fn_name,
            &plan.runtime,
            use_direct,
            matches_with_ids,
        ) {
            templates_by_fn.insert(fn_name.clone(), count);
            touched.insert(fn_name);
        }
    }

    if touched.is_empty() {
        (touched, Vec::new(), BTreeMap::new())
    } else {
        (touched, specs, templates_by_fn)
    }
}

fn collect_template_targets(plan: &IslandPlan) -> BTreeSet<JsName> {
    let mut hybrid_reach = BTreeSet::new();
    let mut hybrid_work = Vec::new();
    let mut pure_reach = BTreeSet::new();
    let mut pure_work = Vec::new();

    for site in &plan.root_sites {
        if !plan.active_live.contains(&site.caller) {
            continue;
        }
        match plan.root_modes.get(&site.body_name) {
            Some(IslandMode::HybridDom) => {
                for seed in [&site.body_name, &site.cb_fn_name] {
                    if !plan.runtime.runtime_fns.contains(seed) && hybrid_reach.insert(seed.clone())
                    {
                        hybrid_work.push(seed.clone());
                    }
                }
            }
            Some(IslandMode::PureDom) => {
                for seed in [&site.body_name, &site.cb_fn_name] {
                    if !plan.runtime.runtime_fns.contains(seed) && pure_reach.insert(seed.clone()) {
                        pure_work.push(seed.clone());
                    }
                }
            }
            _ => {}
        }
    }

    while let Some(cur) = hybrid_work.pop() {
        let Some(scan) = plan.local_scans.get(&cur) else {
            continue;
        };
        for c in scan_render_callees(scan, &plan.reg_sites) {
            if !plan.runtime.runtime_fns.contains(&c) && hybrid_reach.insert(c.clone()) {
                hybrid_work.push(c);
            }
        }
    }

    while let Some(cur) = pure_work.pop() {
        let Some(scan) = plan.local_scans.get(&cur) else {
            continue;
        };
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !plan.runtime.runtime_fns.contains(c) && pure_reach.insert(c.clone()) {
                pure_work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if plan.dom_child_indices.contains(&site_idx) {
                let comp_body = &plan.reg_sites[site_idx].comp_body;
                if !plan.runtime.runtime_fns.contains(comp_body)
                    && pure_reach.insert(comp_body.clone())
                {
                    pure_work.push(comp_body.clone());
                }
            }
        }
    }

    pure_reach.retain(|f| {
        plan.active_live.contains(f)
            && !plan.runtime.runtime_fns.contains(f)
            && !plan.element_ctors.contains_key(f)
            && !hybrid_reach.contains(f)
            && !plan
                .island_facts
                .get(f)
                .is_some_and(|ff| ff.has(IslandFactFlags::HAS_FOREIGN_COMP))
    });
    pure_reach
}

// =================================================================================================
// HTML Safety Rules & Template Serialization
// =================================================================================================

fn is_void_html_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn is_template_safe_html_tag(tag: &str) -> bool {
    if tag.is_empty()
        || !tag.as_bytes()[0].is_ascii_lowercase()
        || !tag
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return false;
    }
    if is_svg_tag(tag) || tag == "math" {
        return false;
    }
    !matches!(
        tag,
        "html"
            | "head"
            | "body"
            | "frameset"
            | "frame"
            | "script"
            | "style"
            | "textarea"
            | "title"
            | "xmp"
            | "iframe"
            | "noembed"
            | "noframes"
            | "plaintext"
            | "noscript"
            | "input"
            | "select"
            | "option"
            | "optgroup"
            | "template"
    )
}

fn is_html_template_nesting_safe(parent: &str, child: &str, ancestors: &[String]) -> bool {
    if is_void_html_tag(parent) || parent == "p" {
        return false;
    }
    match parent {
        "table" => {
            if !matches!(child, "caption" | "colgroup" | "thead" | "tbody" | "tfoot") {
                return false;
            }
        }
        "tbody" | "thead" | "tfoot" => {
            if child != "tr" {
                return false;
            }
        }
        "tr" => {
            if !matches!(child, "td" | "th") {
                return false;
            }
        }
        "colgroup" => {
            if child != "col" {
                return false;
            }
        }
        _ => {
            if matches!(
                child,
                "td" | "th" | "tr" | "caption" | "colgroup" | "thead" | "tbody" | "tfoot" | "col"
            ) {
                return false;
            }
        }
    }
    if matches!(child, "a" | "button" | "form" | "label")
        && ancestors.iter().any(|a| a.as_str() == child)
    {
        return false;
    }
    if parent == "li" && child == "li" {
        return false;
    }
    if matches!(parent, "dt" | "dd") && matches!(child, "dt" | "dd") {
        return false;
    }
    if matches!(parent, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
        && matches!(child, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
    {
        return false;
    }
    true
}

fn parent_allows_text(parent: &str) -> bool {
    !is_void_html_tag(parent)
        && !matches!(
            parent,
            "table" | "tbody" | "thead" | "tfoot" | "tr" | "colgroup"
        )
}

fn is_valid_data_or_aria_attr(key: &str) -> bool {
    let suffix = if let Some(rest) = key.strip_prefix("data-") {
        rest
    } else if let Some(rest) = key.strip_prefix("aria-") {
        rest
    } else {
        return false;
    };
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn classify_template_prop_key(key: &str) -> Option<(TplSlotOp, &str)> {
    match key {
        "className" => Some((TplSlotOp::Class, "class")),
        "htmlFor" => Some((TplSlotOp::Attr, "for")),
        "colSpan" => Some((TplSlotOp::Attr, "colspan")),
        "rowSpan" => Some((TplSlotOp::Attr, "rowspan")),
        "tabIndex" => Some((TplSlotOp::Attr, "tabindex")),
        "id" | "title" | "role" | "name" | "href" | "src" | "alt" | "target" | "rel" | "dir"
        | "lang" | "scope" | "headers" | "placeholder" | "type" => Some((TplSlotOp::Attr, key)),
        k if is_valid_data_or_aria_attr(k) => Some((TplSlotOp::EnumAttr, k)),
        _ => None,
    }
}

fn react_prop_to_html_attr(key: &str) -> &str {
    classify_template_prop_key(key).map_or(key, |(_, attr)| attr)
}

fn escape_html_text_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn escape_html_attr_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn build_template_html(node: &TplNode, out: &mut String) {
    out.push('<');
    out.push_str(&node.tag);
    for (react_key, val) in &node.static_props {
        let html_attr = react_prop_to_html_attr(react_key);
        out.push(' ');
        out.push_str(html_attr);
        out.push_str("=\"");
        match val {
            TplStaticVal::Str(s) => escape_html_attr_into(s, out),
            TplStaticVal::U32(n) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{n}");
            }
        }
        out.push('"');
    }
    out.push('>');
    if is_void_html_tag(&node.tag) {
        return;
    }
    let mut prev_was_nonempty_static_text = false;
    for (idx, child) in node.children.iter().enumerate() {
        match child {
            TplChild::TextSlot(_) => {
                out.push_str("<!---->");
                prev_was_nonempty_static_text = false;
            }
            TplChild::StaticText(s) => {
                if s.is_empty() {
                    out.push_str("<!---->");
                    prev_was_nonempty_static_text = false;
                } else {
                    if prev_was_nonempty_static_text
                        || (idx == 0
                            && matches!(node.tag.as_str(), "pre" | "listing")
                            && s.starts_with('\n'))
                    {
                        out.push_str("<!--|-->");
                    }
                    escape_html_text_into(s, out);
                    prev_was_nonempty_static_text = true;
                }
            }
            TplChild::Element(sub) => {
                build_template_html(sub, out);
                prev_was_nonempty_static_text = false;
            }
        }
    }
    out.push_str("</");
    out.push_str(&node.tag);
    out.push('>');
}

// =================================================================================================
// Per-Function Template Matching & Safety Proofs
// =================================================================================================

fn is_provably_text_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if matches!(
        desc.boundary_kind(),
        BoundaryKind::JsString | BoundaryKind::String
    ) || desc.candidate() == RepresentationCandidate::String
    {
        return true;
    }
    if desc.boundary_kind() != BoundaryKind::None || is_host_handle_like(types, ty) {
        return false;
    }
    match &desc.kind {
        TypeKind::Integer { .. } | TypeKind::Float(_) | TypeKind::Char | TypeKind::Str => true,
        TypeKind::Reference { pointee, .. } => types.get(*pointee).is_some_and(|pd| {
            matches!(pd.kind, TypeKind::Str)
                || pd.candidate() == RepresentationCandidate::String
                || matches!(
                    pd.boundary_kind(),
                    BoundaryKind::JsString | BoundaryKind::String
                )
        }),
        _ => false,
    }
}

fn const_nonneg_u32_peeled(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<u32> {
    let p = peel_value(func, interns, defs, v);
    let (bi, oi) = defs[p]?;
    let op = func.blocks[bi].op(oi)?;
    let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind else {
        return None;
    };
    let TypeKind::Integer { signed, width } = interns
        .types
        .get(interns.types.peeled(func.values[p].ty))?
        .kind
    else {
        return None;
    };
    if !signed {
        u32::try_from(*bits).ok()
    } else {
        let norm = width.normalize(*bits as i128, true);
        u32::try_from(norm).ok()
    }
}

fn match_host_element_op(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
) -> Option<HostElemOpInfo> {
    if let Some(rel) = match_react_element_objlit(op, func, interns, defs) {
        if is_element_clone_objlit(func, interns, defs, rel) {
            return None;
        }
        if react_element_objlit_ref(op, func, interns, defs)
            .is_some_and(|rv| !is_null_or_undef_val(func, interns, defs, rv))
        {
            return None;
        }
        let tag = static_str_peeled(func, interns, defs, rel.tag_or_comp)?;
        if !is_template_safe_html_tag(&tag) {
            return None;
        }
        return Some(HostElemOpInfo {
            tag,
            props: Some(rel.props),
            key: Some(rel.key),
        });
    }
    if let Some(jsx_kind) = match_jsx_call(op, interns) {
        if jsx_kind.is_create_element {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let tag = static_str_peeled(func, interns, defs, args[0])?;
        if !is_template_safe_html_tag(&tag) {
            return None;
        }
        return Some(HostElemOpInfo {
            tag,
            props: Some(args[1]),
            key: None,
        });
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(ctor) = interns.str(*link_name).and_then(|s| element_ctors.get(s)) {
            if !ctor.template_safe {
                return None;
            }
            let tag = args
                .get(ctor.type_param)
                .and_then(|&at| static_str_peeled(func, interns, defs, at))?;
            if !is_template_safe_html_tag(&tag) {
                return None;
            }
            let props = ctor.props_param.and_then(|pi| args.get(pi).copied());
            let key = ctor.key_param.and_then(|ki| args.get(ki).copied());
            return Some(HostElemOpInfo { tag, props, key });
        }
    }
    None
}

fn is_immutable_slot_carrier(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let ty = func.values[val].ty;
    if is_host_handle_like(&interns.types, ty) || is_plain_primitive_scalar(&interns.types, ty) {
        return true;
    }
    if matches!(
        interns.types.get(ty).map(|d| &d.kind),
        Some(TypeKind::Integer { .. } | TypeKind::Float(_) | TypeKind::Char)
    ) {
        return true;
    }
    static_str_peeled(func, interns, defs, val).is_some()
}

#[derive(Clone, Copy)]
struct TemplateFuncCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    doms: &'a Dominators,
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a FuncTable,
    element_ctors: &'a BTreeMap<JsName, ElementCtorSummary>,
}

impl<'a> TemplateFuncCtx<'a> {
    fn peel_with_id_wrap(&self, v: ValueId) -> ValueId {
        peel_value_with_id_wrap(
            self.func,
            self.interns,
            &self.du.defs,
            self.table,
            self.funcs,
            v,
        )
    }

    fn is_provably_text_leaf(
        &self,
        val: ValueId,
        visited: &mut BTreeSet<ValueId>,
        depth: u8,
    ) -> bool {
        if depth >= 10 || !visited.insert(val) {
            return false;
        }
        let ok = self.check_text_leaf_inner(val, visited, depth);
        visited.remove(&val);
        ok
    }

    fn check_text_leaf_inner(
        &self,
        val: ValueId,
        visited: &mut BTreeSet<ValueId>,
        depth: u8,
    ) -> bool {
        if is_provably_text_ty(&self.interns.types, self.func.values[val].ty) {
            return true;
        }
        let Some((bi, oi)) = self.du.defs[val] else {
            if let Some(incoming) = block_param_incoming_args(self.func, val) {
                if !incoming.is_empty() {
                    return incoming
                        .iter()
                        .all(|&arg| self.is_provably_text_leaf(arg, visited, depth + 1));
                }
            }
            return false;
        };
        let Some(op) = self.func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Const(ConstTree::Str(_)) => true,
            OpKind::Const(ConstTree::Reference(inner)) => {
                matches!(inner.as_ref(), ConstTree::Str(_))
            }
            OpKind::Copy(s) | OpKind::Move(s) => self.is_provably_text_leaf(*s, visited, depth + 1),
            OpKind::Aggregate { fields, .. } => {
                single_non_zst_field(&self.interns.types, self.func.values[val].ty)
                    .and_then(|(f, _)| fields.get(f as usize))
                    .is_some_and(|&inner| self.is_provably_text_leaf(inner, visited, depth + 1))
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&self.interns.types, self.func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                self.is_provably_text_leaf(*base, visited, depth + 1)
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, self.interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    self.is_provably_text_leaf(args[0], visited, depth + 1)
                }
                Some(HostIntrinsic::Add) if args.len() == 2 => {
                    self.is_provably_text_leaf(args[0], visited, depth + 1)
                        && self.is_provably_text_leaf(args[1], visited, depth + 1)
                }
                Some(HostIntrinsic::SlotGet)
                    if args.len() == 2
                        && is_memo_cache_arr_val(
                            self.func,
                            self.interns,
                            &self.du.defs,
                            args[0],
                        ) =>
                {
                    collect_slot_set_values(
                        self.func,
                        self.interns,
                        &self.du.defs,
                        args[0],
                        args[1],
                    )
                    .is_some_and(|stored| {
                        stored
                            .iter()
                            .all(|&sv| self.is_provably_text_leaf(sv, visited, depth + 1))
                    })
                }
                _ => identity_wrapper_arg(op, self.interns, self.table, self.funcs)
                    .is_some_and(|arg0| self.is_provably_text_leaf(arg0, visited, depth + 1)),
            },
            _ => false,
        }
    }

    fn is_sole_consumer_of_val(
        &self,
        def_val: ValueId,
        consumer_loc: (RBlockId, usize),
        extra_absorbed: &mut Vec<(RBlockId, usize)>,
    ) -> bool {
        struct Policy<'a, 'b> {
            tctx: TemplateFuncCtx<'a>,
            consumer_loc: (RBlockId, usize),
            extra_absorbed: &'b mut Vec<(RBlockId, usize)>,
            consumer_hits: usize,
        }
        impl UseAuditPolicy for Policy<'_, '_> {
            fn term_mode(&self) -> TermUseMode {
                TermUseMode::RejectAll
            }
            fn forward_flags(&self) -> UseForwardFlags {
                UseForwardFlags::STANDARD_JS_WRAPPER.with(
                    UseForwardFlags::REQUIRE_ERASE_READ_EXACT_VAL
                        | UseForwardFlags::REQUIRE_FORWARD_RESULT,
                )
            }
            fn id_wrapper_tables(&self) -> Option<(&BTreeMap<JsName, LinkItem>, &FuncTable)> {
                Some((self.tctx.table, self.tctx.funcs))
            }
            fn on_forwarded_op(&mut self, bi: RBlockId, oi: usize) {
                self.extra_absorbed.push((bi, oi));
            }
            fn on_op(&mut self, v: ValueId, bi: RBlockId, oi: usize, op: &Op) -> UseStep {
                if (bi, oi) == self.consumer_loc {
                    let mut count = 0usize;
                    op.kind.for_each_use(|u| {
                        if u == v {
                            count += 1;
                        }
                    });
                    self.consumer_hits += count;
                    return if self.consumer_hits > 1 {
                        UseStep::Reject
                    } else {
                        UseStep::Accept
                    };
                }
                UseStep::TryForward
            }
        }
        let mut audit = UseAudit::new(
            self.func,
            self.interns,
            self.du,
            Policy {
                tctx: *self,
                consumer_loc,
                extra_absorbed,
                consumer_hits: 0,
            },
        );
        audit.run(def_val) && audit.policy.consumer_hits == 1
    }

    fn slot_val_safe_at_root(
        &self,
        val: ValueId,
        consumer_loc: (RBlockId, usize),
        root_loc: (RBlockId, usize),
    ) -> bool {
        let (consumer_bi, consumer_oi) = consumer_loc;
        let (root_bi, root_oi) = root_loc;

        // 1. Verify SSA dominance of `val`'s definition at `(root_bi, root_oi)`.
        if let Some((def_bi, def_oi)) = self.du.defs[val] {
            if !self.doms.dominates(def_bi, root_bi) || (def_bi == root_bi && def_oi >= root_oi) {
                return false;
            }
        } else {
            let param_bi = self
                .func
                .blocks
                .iter_enumerated()
                .find_map(|(bi, blk)| blk.params.contains(&val).then_some(bi));
            let Some(pbi) = param_bi else {
                return false;
            };
            if !self.doms.dominates(pbi, root_bi) {
                return false;
            }
        }

        // 2. If `val` is an immutable JS handle/primitive/static str, using it at `root` is always safe.
        if is_immutable_slot_carrier(self.func, self.interns, &self.du.defs, val) {
            return true;
        }

        // 3. Entry parameter without drop glue (e.g., immutable `&str` argument).
        let needs_drop = self
            .interns
            .types
            .get(self.func.values[val].ty)
            .is_none_or(|d| d.layout.needs_drop());
        if !needs_drop && self.func.blocks[RBlockId(0)].params.contains(&val) {
            return true;
        }

        // 4. Otherwise require same block with no intervening drop/mutation/effectful call.
        if consumer_bi != root_bi || consumer_oi >= root_oi {
            return false;
        }
        let slice_end = root_oi.min(self.func.blocks[root_bi].plain_ops.len());
        for op in &self.func.blocks[root_bi].plain_ops[consumer_oi + 1..slice_end] {
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. } => {}
                OpKind::Call { .. }
                    if matches!(
                        call_host_intrinsic(op, self.interns),
                        Some(
                            HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::Null
                                | HostIntrinsic::Undefined
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                        )
                    ) => {}
                _ => return false,
            }
        }
        true
    }

    fn audit_template_root_uses(&self, root_val: ValueId) -> bool {
        struct Policy<'a> {
            tctx: TemplateFuncCtx<'a>,
        }
        impl UseAuditPolicy for Policy<'_> {
            fn term_mode(&self) -> TermUseMode {
                TermUseMode::ForwardBlockParams
            }
            fn forward_flags(&self) -> UseForwardFlags {
                UseForwardFlags::STANDARD_JS_WRAPPER
            }
            fn on_return(&mut self, _v: ValueId) -> bool {
                true
            }
            fn id_wrapper_tables(&self) -> Option<(&BTreeMap<JsName, LinkItem>, &FuncTable)> {
                Some((self.tctx.table, self.tctx.funcs))
            }
            fn on_op(&mut self, v: ValueId, _bi: RBlockId, _oi: usize, op: &Op) -> UseStep {
                if let OpKind::Call { args, semantic, .. } = &op.kind {
                    if let Some(intr) = call_host_intrinsic(op, self.tctx.interns) {
                        return match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                                UseStep::Follow(op.result)
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3
                                    && args[0] == v
                                    && args[2] != v
                                    && static_str_peeled(
                                        self.tctx.func,
                                        self.tctx.interns,
                                        &self.tctx.du.defs,
                                        args[1],
                                    )
                                    .as_deref()
                                        == Some("key") =>
                            {
                                UseStep::Accept
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3
                                    && args[2] == v
                                    && args[0] != v
                                    && static_str_peeled(
                                        self.tctx.func,
                                        self.tctx.interns,
                                        &self.tctx.du.defs,
                                        args[1],
                                    )
                                    .as_deref()
                                        == Some("children") =>
                            {
                                UseStep::Accept
                            }
                            HostIntrinsic::PropGet
                                if args.len() == 2
                                    && args[0] == v
                                    && static_str_peeled(
                                        self.tctx.func,
                                        self.tctx.interns,
                                        &self.tctx.du.defs,
                                        args[1],
                                    )
                                    .as_deref()
                                        == Some("key") =>
                            {
                                UseStep::Accept
                            }
                            HostIntrinsic::ArrLit => UseStep::Accept,
                            HostIntrinsic::ObjLit
                                if is_objlit_sole_children_val(
                                    self.tctx.func,
                                    self.tctx.interns,
                                    &self.tctx.du.defs,
                                    args,
                                    v,
                                ) =>
                            {
                                UseStep::Accept
                            }
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == v => {
                                UseStep::Accept
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => UseStep::Accept,
                            HostIntrinsic::RawToJs | HostIntrinsic::OpaqueToJs
                                if args.len() == 1 =>
                            {
                                if op.result.is_some_and(|r| {
                                    is_used_only_in_memo_cache_stores(
                                        self.tctx.func,
                                        self.tctx.interns,
                                        self.tctx.du,
                                        r,
                                    )
                                }) {
                                    UseStep::Accept
                                } else {
                                    UseStep::Reject
                                }
                            }
                            _ => UseStep::Reject,
                        };
                    }
                    if is_object_is_call(op, self.tctx.interns)
                        || (js_arg_method_name(op, self.tctx.interns).as_deref() == Some("set")
                            && args.len() == 3
                            && args[2] == v)
                        || (js_arg_method_name(op, self.tctx.interns).as_deref() == Some("push")
                            && args.len() == 2
                            && args[1] == v)
                        || (is_vec_push_call(
                            self.tctx.func,
                            &self.tctx.interns.types,
                            semantic,
                            args,
                        ) && args[1] == v)
                    {
                        return UseStep::Accept;
                    }
                }
                UseStep::TryForward
            }
        }
        UseAudit::new(self.func, self.interns, self.du, Policy { tctx: *self }).run(root_val)
    }
}

struct SubtreeMatchCtx<'a> {
    tctx: TemplateFuncCtx<'a>,
    root_bi: RBlockId,
    root_oi: usize,
    ancestors: Vec<String>,
    host_nodes: usize,
    static_text_count: usize,
    slots: Vec<(TplSlotOp, Option<String>, ValueId)>,
    absorbed_ops: BTreeSet<(RBlockId, usize)>,
    absorbed_elem_ops: BTreeSet<(RBlockId, usize)>,
}

struct MatchedProps {
    static_props: Vec<(String, TplStaticVal)>,
    slot_bindings: Vec<(u32, String)>,
    children_val: Option<(ValueId, RBlockId, usize)>,
}

impl<'a> SubtreeMatchCtx<'a> {
    fn match_static_subtree(
        &mut self,
        el_bi: RBlockId,
        el_oi: usize,
        is_root: bool,
    ) -> Option<TplNode> {
        self.host_nodes += 1;
        if self.host_nodes > MAX_TPL_HOST_NODES {
            return None;
        }
        let op = self.tctx.func.blocks[el_bi].op(el_oi)?;
        let info = match_host_element_op(
            op,
            self.tctx.func,
            self.tctx.interns,
            &self.tctx.du.defs,
            self.tctx.element_ctors,
        )?;
        if !is_root {
            if info.key.is_some_and(|k| {
                !is_null_or_undef_val(self.tctx.func, self.tctx.interns, &self.tctx.du.defs, k)
            }) {
                return None;
            }
            self.absorbed_ops.insert((el_bi, el_oi));
            self.absorbed_elem_ops.insert((el_bi, el_oi));
        }

        let matched_props = if let Some(props_v) = info.props {
            if is_null_or_undef_val(
                self.tctx.func,
                self.tctx.interns,
                &self.tctx.du.defs,
                props_v,
            ) {
                MatchedProps {
                    static_props: Vec::new(),
                    slot_bindings: Vec::new(),
                    children_val: None,
                }
            } else {
                self.match_props_objlit(props_v, (el_bi, el_oi))?
            }
        } else {
            MatchedProps {
                static_props: Vec::new(),
                slot_bindings: Vec::new(),
                children_val: None,
            }
        };

        let mut children: Vec<TplChild> = Vec::new();
        if let Some((ch_v, ch_cbi, ch_coi)) = matched_props.children_val {
            if !is_null_or_undef_val(self.tctx.func, self.tctx.interns, &self.tctx.du.defs, ch_v) {
                if is_void_html_tag(&info.tag) {
                    return None;
                }
                let items = self.collect_children_items(ch_v, (ch_cbi, ch_coi));
                self.ancestors.push(info.tag.clone());
                for (item_v, item_cbi, item_coi) in items {
                    if is_null_or_undef_val(
                        self.tctx.func,
                        self.tctx.interns,
                        &self.tctx.du.defs,
                        item_v,
                    ) {
                        continue;
                    }
                    let Some(child) =
                        self.match_child_item(&info.tag, item_v, (item_cbi, item_coi))
                    else {
                        self.ancestors.pop();
                        return None;
                    };
                    children.push(child);
                }
                self.ancestors.pop();
            }
        }

        Some(TplNode {
            tag: info.tag,
            static_props: matched_props.static_props,
            slot_bindings: matched_props.slot_bindings,
            children,
        })
    }

    fn match_props_objlit(
        &mut self,
        props_v: ValueId,
        elem_loc: (RBlockId, usize),
    ) -> Option<MatchedProps> {
        let props_def_v = self.tctx.peel_with_id_wrap(props_v);
        let (pbi, poi) = self.tctx.du.defs[props_def_v]?;
        let props_op = self.tctx.func.blocks[pbi].op(poi)?;
        if call_host_intrinsic(props_op, self.tctx.interns) != Some(HostIntrinsic::ObjLit) {
            return None;
        }
        let OpKind::Call { args, .. } = &props_op.kind else {
            return None;
        };
        if !args.len().is_multiple_of(2) {
            return None;
        }
        let mut extra = Vec::new();
        if !self
            .tctx
            .is_sole_consumer_of_val(props_def_v, elem_loc, &mut extra)
        {
            return None;
        }
        self.absorbed_ops.insert((pbi, poi));
        self.absorbed_ops.extend(extra);

        let mut static_props = Vec::new();
        let mut slot_bindings = Vec::new();
        let mut children_val = None;
        let mut seen_keys = BTreeSet::new();

        for pair in args.as_chunks::<2>().0 {
            let key_str = static_str_peeled(
                self.tctx.func,
                self.tctx.interns,
                &self.tctx.du.defs,
                pair[0],
            )?;
            if !seen_keys.insert(key_str.clone()) {
                return None;
            }
            if key_str == "children" {
                children_val = Some((pair[1], pbi, poi));
                continue;
            }
            let (slot_op, html_attr) = classify_template_prop_key(&key_str)?;
            let html_attr_owned = html_attr.to_owned();
            if let Some(s) = static_str_peeled(
                self.tctx.func,
                self.tctx.interns,
                &self.tctx.du.defs,
                pair[1],
            ) {
                if s.contains('\0') || s.contains('\r') {
                    return None;
                }
                static_props.push((key_str, TplStaticVal::Str(s)));
            } else if let Some(n) = const_nonneg_u32_peeled(
                self.tctx.func,
                self.tctx.interns,
                &self.tctx.du.defs,
                pair[1],
            ) {
                static_props.push((key_str, TplStaticVal::U32(n)));
            } else {
                if self.slots.len() >= MAX_TPL_SLOTS
                    || !self.tctx.slot_val_safe_at_root(
                        pair[1],
                        (pbi, poi),
                        (self.root_bi, self.root_oi),
                    )
                {
                    return None;
                }
                let slot_idx = u32::try_from(self.slots.len()).ok()?;
                let attr_opt = matches!(slot_op, TplSlotOp::Attr | TplSlotOp::EnumAttr)
                    .then_some(html_attr_owned);
                self.slots.push((slot_op, attr_opt, pair[1]));
                slot_bindings.push((slot_idx, key_str));
            }
        }

        Some(MatchedProps {
            static_props,
            slot_bindings,
            children_val,
        })
    }

    fn collect_children_items(
        &mut self,
        ch_v: ValueId,
        consumer_loc: (RBlockId, usize),
    ) -> Vec<(ValueId, RBlockId, usize)> {
        let ch_def_v = self.tctx.peel_with_id_wrap(ch_v);
        let arr_opt = self.tctx.du.defs[ch_def_v].and_then(|(abi, aoi)| {
            let aop = self.tctx.func.blocks[abi].op(aoi)?;
            if call_host_intrinsic(aop, self.tctx.interns) == Some(HostIntrinsic::ArrLit) {
                if let OpKind::Call { args, .. } = &aop.kind {
                    let mut extra = Vec::new();
                    if self
                        .tctx
                        .is_sole_consumer_of_val(ch_def_v, consumer_loc, &mut extra)
                    {
                        return Some((abi, aoi, extra, args.clone()));
                    }
                }
            }
            None
        });
        if let Some((abi, aoi, extra, arr_args)) = arr_opt {
            self.absorbed_ops.insert((abi, aoi));
            self.absorbed_ops.extend(extra);
            arr_args.into_iter().map(|a| (a, abi, aoi)).collect()
        } else {
            vec![(ch_v, consumer_loc.0, consumer_loc.1)]
        }
    }

    fn match_child_item(
        &mut self,
        parent_tag: &str,
        item_v: ValueId,
        item_consumer: (RBlockId, usize),
    ) -> Option<TplChild> {
        if let Some(s) = static_str_peeled(
            self.tctx.func,
            self.tctx.interns,
            &self.tctx.du.defs,
            item_v,
        ) {
            if !parent_allows_text(parent_tag) || s.contains('\0') || s.contains('\r') {
                return None;
            }
            self.static_text_count += 1;
            return Some(TplChild::StaticText(s));
        }

        let child_def_v = self.tctx.peel_with_id_wrap(item_v);
        let maybe_child_elem = self.tctx.du.defs[child_def_v].and_then(|(cbi, coi)| {
            if (cbi, coi) == (self.root_bi, self.root_oi) {
                return None;
            }
            let cop = self.tctx.func.blocks[cbi].op(coi)?;
            let cinfo = match_host_element_op(
                cop,
                self.tctx.func,
                self.tctx.interns,
                &self.tctx.du.defs,
                self.tctx.element_ctors,
            )?;
            Some((cbi, coi, cinfo.tag))
        });
        if let Some((cbi, coi, child_tag)) = maybe_child_elem {
            if !is_html_template_nesting_safe(parent_tag, &child_tag, &self.ancestors) {
                return None;
            }
            if !self.tctx.doms.dominates(cbi, self.root_bi)
                || (cbi == self.root_bi && coi >= self.root_oi)
            {
                return None;
            }
            let mut ch_extra = Vec::new();
            if !self
                .tctx
                .is_sole_consumer_of_val(child_def_v, item_consumer, &mut ch_extra)
            {
                return None;
            }
            self.absorbed_ops.extend(ch_extra);
            let sub = self.match_static_subtree(cbi, coi, false)?;
            return Some(TplChild::Element(sub));
        }

        if self
            .tctx
            .is_provably_text_leaf(item_v, &mut BTreeSet::new(), 0)
        {
            if !parent_allows_text(parent_tag)
                || self.slots.len() >= MAX_TPL_SLOTS
                || !self.tctx.slot_val_safe_at_root(
                    item_v,
                    item_consumer,
                    (self.root_bi, self.root_oi),
                )
            {
                return None;
            }
            let slot_idx = u32::try_from(self.slots.len()).ok()?;
            self.slots.push((TplSlotOp::Text, None, item_v));
            return Some(TplChild::TextSlot(slot_idx));
        }

        None
    }
}

fn find_maximal_templates_in_func(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
) -> Vec<MatchedTemplate> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);
    let tctx = TemplateFuncCtx {
        func,
        interns,
        du: &du,
        doms: &doms,
        table,
        funcs,
        element_ctors,
    };

    let mut candidates: Vec<MatchedTemplate> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        let plain_len = blk.plain_ops.len();
        for (oi, op) in blk.all_ops().enumerate() {
            let Some(root_val) = op.result else {
                continue;
            };
            let Some(root_info) = match_host_element_op(op, func, interns, &du.defs, element_ctors)
            else {
                continue;
            };
            let mut ctx = SubtreeMatchCtx {
                tctx,
                root_bi: bi,
                root_oi: oi,
                ancestors: Vec::new(),
                host_nodes: 0,
                static_text_count: 0,
                slots: Vec::new(),
                absorbed_ops: BTreeSet::new(),
                absorbed_elem_ops: BTreeSet::new(),
            };
            let Some(root_tree) = ctx.match_static_subtree(bi, oi, true) else {
                continue;
            };
            let profitable = ctx.host_nodes <= MAX_TPL_HOST_NODES
                && ctx.slots.len() <= MAX_TPL_SLOTS
                && (ctx.host_nodes >= 2 || !ctx.slots.is_empty() || ctx.static_text_count >= 1);
            if !profitable || !tctx.audit_template_root_uses(root_val) {
                continue;
            }

            let mut html_str = String::new();
            build_template_html(&root_tree, &mut html_str);
            let slot_ops: Vec<TplSlotOp> = ctx.slots.iter().map(|(op, _, _)| *op).collect();
            let has_attr_slot = ctx.slots.iter().any(|(_, attr, _)| attr.is_some());
            let slot_attrs =
                has_attr_slot.then(|| ctx.slots.iter().map(|(_, attr, _)| attr.clone()).collect());
            let slot_vals: Vec<ValueId> = ctx.slots.iter().map(|(_, _, v)| *v).collect();
            let spec = CanonicalTemplateSpec {
                root_tag: root_tree.tag.clone(),
                html_str,
                slot_ops,
                slot_attrs,
                root_tree,
            };

            candidates.push(MatchedTemplate {
                root_block: bi,
                root_op_idx: oi,
                root_is_invoke: oi == plain_len,
                key_val: root_info.key,
                spec,
                slot_vals,
                host_nodes: ctx.host_nodes,
                absorbed_ops: ctx.absorbed_ops,
                absorbed_elem_ops: ctx.absorbed_elem_ops,
            });
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Prefer largest static trees first so maximal unabsorbed roots win deterministically.
    candidates.sort_by(|a, b| {
        b.host_nodes
            .cmp(&a.host_nodes)
            .then_with(|| a.root_block.cmp(&b.root_block))
            .then_with(|| a.root_op_idx.cmp(&b.root_op_idx))
    });

    let mut accepted = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_elems: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for cand in candidates {
        let root_loc = (cand.root_block, cand.root_op_idx);
        if claimed_elems.contains(&root_loc)
            || claimed_ops.contains(&root_loc)
            || !cand.absorbed_ops.is_disjoint(&claimed_ops)
        {
            continue;
        }
        claimed_ops.insert(root_loc);
        claimed_ops.extend(cand.absorbed_ops.iter().copied());
        claimed_elems.extend(cand.absorbed_elem_ops.iter().copied());
        accepted.push(cand);
    }
    accepted
}

// =================================================================================================
// Template IR Rewriting & `TplSliceBuilder`
// =================================================================================================

fn intern_plain_method_desc(interns: &mut Interns, method_name: &str) -> BytesId {
    let encoded = Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: method_name.to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let body = encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix");
    interns.intern_bytes(body.as_bytes())
}

fn rewrite_templates_in_func(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    use_direct: bool,
    mut matches_with_ids: Vec<(MatchedTemplate, u32)>,
) -> bool {
    let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
        return false;
    };
    let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
        return false;
    };

    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_rt_name = next_interns.intern_str(runtime.rt_name.as_str());
    let s_null = next_interns.intern_str(HostIntrinsic::Null.section_name());
    let method_bytes =
        intern_plain_method_desc(&mut next_interns, if use_direct { "d" } else { "t" });

    // Process in descending `(block, op_idx)` order so splicing ops never shifts earlier sites.
    matches_with_ids.sort_by(|(a, _), (b, _)| {
        b.root_block
            .cmp(&a.root_block)
            .then_with(|| b.root_op_idx.cmp(&a.root_op_idx))
    });

    let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
        // Collect absorbed result ValueIds BEFORE any op-index shifting.
        let mut absorbed_vals: BTreeSet<ValueId> = BTreeSet::new();
        for (m, _) in &matches_with_ids {
            for &(abi, aoi) in &m.absorbed_ops {
                if let Some(res) = candidate.blocks[abi].op(aoi).and_then(|op| op.result) {
                    absorbed_vals.insert(res);
                }
            }
        }

        let (rt_val, entry_shift) = ensure_entry_rt_val(
            candidate,
            &ids,
            runtime.rt_item,
            s_rt_name,
            Some((&next_interns, runtime.rt_name.as_str())),
        );

        let mut dead_work: Vec<ValueId> = absorbed_vals.iter().copied().collect();

        for (m, tpl_id) in &matches_with_ids {
            let bi = m.root_block;
            let shift = if bi == RBlockId(0) { entry_shift } else { 0 };
            let oi = m.root_op_idx + shift;
            let (origin, orig_res) = {
                let orig_op = candidate.blocks[bi].op(oi)?;
                orig_op.kind.for_each_use(|u| dead_work.push(u));
                (orig_op.origin, orig_op.result)
            };

            let mut setup_ops = Vec::with_capacity(3);
            let id_v = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
            setup_ops.push(Op {
                result: Some(id_v),
                origin,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(*tpl_id),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            });
            let key_v = if let Some(kv) = m.key_val {
                kv
            } else {
                let nv = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
                setup_ops.push(host_marker_op(
                    Some(nv),
                    origin,
                    s_null,
                    ids.base.s_memo_synth,
                    Vec::new(),
                    221,
                ));
                nv
            };
            let slots_v = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
            setup_ops.push(host_marker_op(
                Some(slots_v),
                origin,
                ids.s_arrlit,
                ids.base.s_memo_synth,
                m.slot_vals.clone(),
                222,
            ));

            let call_op = Op {
                result: orig_res,
                origin,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(220),
                            instantiation: 0,
                        },
                        link_name: ids.base.s_memo_synth,
                    },
                    args: vec![rt_val, id_v, key_v, slots_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(method_bytes)),
                },
            };

            let inserted_len = setup_ops.len();
            if m.root_is_invoke {
                candidate.blocks[bi].plain_ops.extend(setup_ops);
                let old_term =
                    std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                let RTerm::Invoke { normal, unwind, .. } = old_term else {
                    candidate.blocks[bi].term = old_term;
                    return None;
                };
                candidate.blocks[bi].term = RTerm::Invoke {
                    op: Box::new(
                        InvokeOp::try_from_op(call_op)
                            .expect("invariant: template method call op is throwing"),
                    ),
                    normal,
                    unwind,
                };
            } else {
                candidate.blocks[bi].plain_ops.splice(oi..oi, setup_ops);
                candidate.blocks[bi].plain_ops[oi + inserted_len] = call_op;
            }
        }

        sweep_dead_value_ops(candidate, dead_work, |v, def_op| {
            absorbed_vals.contains(&v)
                || match &def_op.kind {
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Field { .. } => true,
                    OpKind::Call { .. } => matches!(
                        call_host_intrinsic(def_op, &next_interns),
                        Some(
                            HostIntrinsic::ObjLit
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::Null
                                | HostIntrinsic::Undefined
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                        )
                    ),
                    _ => false,
                }
        });
        crate::opt::dce::cleanup::compact_values(candidate);
        Some((
            (),
            Evidence::StructuralOnly(
                "React island static template lowering; structural SSA transformation",
            ),
        ))
    });

    if let TxOutcome::Committed { func: updated, .. } = outcome {
        if let Some(item) = table.get_mut(fn_name) {
            item.jir.use_interns(next_interns);
            add_item_ref(item, &runtime.rt_name);
        }
        *func_mut = updated;
        true
    } else {
        debug_assert!(
            false,
            "static template rewrite unexpectedly rolled back on `{fn_name}`"
        );
        false
    }
}

pub(super) fn collect_tpl_spec_strings(node: &TplNode, out: &mut BTreeSet<String>) {
    out.insert(node.tag.clone());
    for (k, v) in &node.static_props {
        out.insert(k.clone());
        if let TplStaticVal::Str(s) = v {
            out.insert(s.clone());
        }
    }
    for (_, k) in &node.slot_bindings {
        out.insert(k.clone());
    }
    for ch in &node.children {
        match ch {
            TplChild::TextSlot(_) => {}
            TplChild::StaticText(s) => {
                out.insert(s.clone());
            }
            TplChild::Element(sub) => collect_tpl_spec_strings(sub, out),
        }
    }
}

/// Builder emitting constant string/u32/null/ArrLit op slices for static DOM template specs.
pub(super) struct TplSliceBuilder<'a> {
    candidate: &'a mut Func,
    ids: &'a SynthIds,
    str_ids: &'a BTreeMap<String, StrId>,
    origin: OriginId,
    ops: &'a mut Vec<Op>,
}

impl<'a> TplSliceBuilder<'a> {
    pub(super) fn new(
        candidate: &'a mut Func,
        ids: &'a SynthIds,
        str_ids: &'a BTreeMap<String, StrId>,
        origin: OriginId,
        ops: &'a mut Vec<Op>,
    ) -> Self {
        Self {
            candidate,
            ids,
            str_ids,
            origin,
            ops,
        }
    }

    fn emit_str(&mut self, s: &str) -> ValueId {
        let v = self
            .candidate
            .push_value(self.ids.str_ref_ty, Carrier::Baseline, self.origin);
        self.ops.push(Op {
            result: Some(v),
            origin: self.origin,
            kind: OpKind::Const(ConstTree::Str(self.str_ids[s])),
        });
        v
    }

    fn emit_u32(&mut self, n: u32) -> ValueId {
        let v = self
            .candidate
            .push_value(self.ids.base.u32_ty, Carrier::Baseline, self.origin);
        self.ops.push(Op {
            result: Some(v),
            origin: self.origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(n),
                width: mires_object::jir::types::IntWidth::W32,
            }),
        });
        v
    }

    fn emit_arr(&mut self, elems: Vec<ValueId>, salt: u64) -> ValueId {
        self.emit_arr_typed(elems, self.ids.base.js_val_ty, Carrier::Baseline, salt)
    }

    fn emit_arr_typed(
        &mut self,
        elems: Vec<ValueId>,
        ty: TypeId,
        carrier: Carrier,
        salt: u64,
    ) -> ValueId {
        let v = self.candidate.push_value(ty, carrier, self.origin);
        self.ops.push(host_marker_op(
            Some(v),
            self.origin,
            self.ids.s_arrlit,
            self.ids.base.s_memo_synth,
            elems,
            salt,
        ));
        v
    }

    fn emit_tpl_node(&mut self, null_val: ValueId, node: &TplNode) -> ValueId {
        let tag_v = self.emit_str(&node.tag);
        let static_props_v = if node.static_props.is_empty() {
            null_val
        } else {
            let mut elems = Vec::with_capacity(node.static_props.len() * 2);
            for (k, v) in &node.static_props {
                elems.push(self.emit_str(k));
                match v {
                    TplStaticVal::Str(s) => elems.push(self.emit_str(s)),
                    TplStaticVal::U32(n) => elems.push(self.emit_u32(*n)),
                }
            }
            self.emit_arr(elems, 230)
        };
        let slot_bindings_v = if node.slot_bindings.is_empty() {
            null_val
        } else {
            let mut elems = Vec::with_capacity(node.slot_bindings.len() * 2);
            for (idx, k) in &node.slot_bindings {
                elems.push(self.emit_u32(*idx));
                elems.push(self.emit_str(k));
            }
            self.emit_arr(elems, 230)
        };
        let children_v = if node.children.is_empty() {
            null_val
        } else {
            let mut elems = Vec::with_capacity(node.children.len());
            for ch in &node.children {
                match ch {
                    TplChild::TextSlot(idx) => elems.push(self.emit_u32(*idx)),
                    TplChild::StaticText(s) => elems.push(self.emit_str(s)),
                    TplChild::Element(sub) => {
                        let sub_v = self.emit_tpl_node(null_val, sub);
                        elems.push(sub_v);
                    }
                }
            }
            self.emit_arr(elems, 230)
        };
        self.emit_arr(
            vec![tag_v, static_props_v, slot_bindings_v, children_v],
            230,
        )
    }

    pub(super) fn emit_tpl_specs_array(
        &mut self,
        s_null: StrId,
        specs: &[CanonicalTemplateSpec],
        slot10_ty: TypeId,
        slot10_carrier: Carrier,
    ) -> ValueId {
        let null_val =
            self.candidate
                .push_value(self.ids.base.js_val_ty, Carrier::Baseline, self.origin);
        self.ops.push(host_marker_op(
            Some(null_val),
            self.origin,
            s_null,
            self.ids.base.s_memo_synth,
            Vec::new(),
            231,
        ));

        let mut spec_vals = Vec::with_capacity(specs.len());
        for spec in specs {
            let root_tag_v = self.emit_str(&spec.root_tag);
            let html_v = self.emit_str(&spec.html_str);
            let op_elems: Vec<ValueId> = spec
                .slot_ops
                .iter()
                .map(|&so| self.emit_u32(so as u32))
                .collect();
            let ops_v = self.emit_arr(op_elems, 232);
            let attrs_v = match &spec.slot_attrs {
                None => null_val,
                Some(attrs) => {
                    let elems: Vec<ValueId> = attrs
                        .iter()
                        .map(|a| match a {
                            Some(s) => self.emit_str(s),
                            None => null_val,
                        })
                        .collect();
                    self.emit_arr(elems, 232)
                }
            };
            let tree_v = self.emit_tpl_node(null_val, &spec.root_tree);
            spec_vals.push(self.emit_arr(vec![root_tag_v, html_v, ops_v, attrs_v, tree_v], 232));
        }

        self.emit_arr_typed(spec_vals, slot10_ty, slot10_carrier, 233)
    }
}
