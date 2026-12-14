//! Scope-aware free-place collector (`DepPlace`) and AST/RSX structural predicates.

use std::collections::BTreeSet;

use proc_macro2::{TokenStream, TokenTree};
use syn::{
    BinOp, Block, Expr, ExprMacro, GenericArgument, Ident, LitStr, Member, Pat, Path,
    PathArguments, Stmt, Type,
};

use crate::rsx::{
    self, AttrValue, ComponentAttr, ComponentElement, Fragment, HtmlAttr, HtmlElement, KeyValue,
    RsxChild, RsxElse, RsxIf, RsxNode,
};

use super::bindings::is_pure_constant_expr;
use super::{push_unique_place, DepPlace};

pub(super) fn collect_free_places_expr(expr: &Expr, known: &BTreeSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    col.visit_expr(expr);
    col.places
}

pub(super) fn collect_free_places_rsx(node: &RsxNode, known: &BTreeSet<String>) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    col.visit_rsx_node(node);
    col.places
}

pub(super) fn collect_free_places_rsx_children(
    children: &[RsxChild],
    known: &BTreeSet<String>,
) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    for child in children {
        col.visit_rsx_child(child);
    }
    col.places
}

pub(super) fn collect_free_places_rsx_html_body(
    el: &HtmlElement,
    known: &BTreeSet<String>,
) -> Vec<DepPlace> {
    let mut col = PlaceCollector::new(known);
    for attr in &el.attrs {
        match attr {
            HtmlAttr::Prop {
                value: AttrValue::Expr(e),
                ..
            } => col.visit_expr(e),
            HtmlAttr::Prop { .. } => {}
            HtmlAttr::Event { handler, .. } => col.visit_expr(handler),
            HtmlAttr::Spread(e) => col.visit_expr(e),
        }
    }
    for child in &el.children {
        col.visit_rsx_child(child);
    }
    col.places
}

pub(super) struct PlaceCollector<'a> {
    pub(super) known: &'a BTreeSet<String>,
    pub(super) shadowed: Vec<BTreeSet<String>>,
    pub(super) places: Vec<DepPlace>,
}

impl<'a> PlaceCollector<'a> {
    pub(super) fn new(known: &'a BTreeSet<String>) -> Self {
        Self {
            known,
            shadowed: Vec::new(),
            places: Vec::new(),
        }
    }

    pub(super) fn is_free_local(&self, name: &str) -> bool {
        self.known.contains(name) && !self.shadowed.iter().any(|frame| frame.contains(name))
    }

    pub(super) fn record_place(&mut self, place: DepPlace) {
        push_unique_place(&mut self.places, place);
    }

    pub(super) fn push_pat_frame(&mut self, pat: &Pat) {
        let mut frame = BTreeSet::new();
        let mut ids = Vec::new();
        collect_pat_idents(pat, &mut ids);
        for (id, _) in ids {
            frame.insert(id.to_string());
        }
        self.shadowed.push(frame);
    }

    pub(super) fn visit_block(&mut self, block: &Block) {
        self.shadowed.push(BTreeSet::new());
        for stmt in &block.stmts {
            self.visit_stmt(stmt);
        }
        self.shadowed.pop();
    }

    pub(super) fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Local(l) => {
                if let Some(init) = &l.init {
                    let handled_destructure = init.diverge.is_none()
                        && self.try_record_destructure_leaf_deps(&l.pat, &init.expr);
                    if !handled_destructure {
                        self.visit_expr(&init.expr);
                    }
                    if let Some((_, div)) = &init.diverge {
                        self.visit_expr(div);
                    }
                }
                if let Some(frame) = self.shadowed.last_mut() {
                    let mut ids = Vec::new();
                    collect_pat_idents(&l.pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                }
            }
            Stmt::Expr(e, _) => self.visit_expr(e),
            Stmt::Macro(m) => {
                if path_ends_with(&m.mac.path, "rsx") {
                    if let Ok(node) = rsx::parse_rsx_tokens(m.mac.tokens.clone()) {
                        self.visit_rsx_node(&node);
                        return;
                    }
                }
                self.visit_macro_tokens(m.mac.tokens.clone());
            }
            Stmt::Item(_) => {}
        }
    }

    fn try_record_destructure_leaf_deps(&mut self, pat: &Pat, expr: &Expr) -> bool {
        let base_expr = match unwrap_expr(expr) {
            Expr::Reference(er) if er.mutability.is_none() => unwrap_expr(&er.expr),
            other => other,
        };
        let Expr::Path(p) = base_expr else {
            return false;
        };
        if p.qself.is_some() || p.path.leading_colon.is_some() || p.path.segments.len() != 1 {
            return false;
        }
        let base_ident = &p.path.segments[0].ident;
        if !self.is_free_local(&base_ident.to_string()) {
            return false;
        }
        match unwrap_pat(pat) {
            Pat::Struct(ps) => {
                for field_pat in &ps.fields {
                    if matches!(unwrap_pat(&field_pat.pat), Pat::Wild(_)) {
                        continue;
                    }
                    match &field_pat.member {
                        Member::Named(field_ident) => {
                            self.record_place(DepPlace::Field(
                                base_ident.clone(),
                                field_ident.clone(),
                            ));
                        }
                        Member::Unnamed(idx) => {
                            self.record_place(DepPlace::TupleIndex(base_ident.clone(), idx.index));
                        }
                    }
                }
                true
            }
            Pat::Tuple(pt) => {
                for (idx, elem_pat) in pt.elems.iter().enumerate() {
                    if matches!(unwrap_pat(elem_pat), Pat::Wild(_)) {
                        continue;
                    }
                    if let Ok(idx_u32) = u32::try_from(idx) {
                        self.record_place(DepPlace::TupleIndex(base_ident.clone(), idx_u32));
                    }
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Field(ef) => {
                if let Expr::Path(p) = unwrap_expr(&ef.base) {
                    if p.qself.is_none()
                        && p.path.leading_colon.is_none()
                        && p.path.segments.len() == 1
                    {
                        let base_ident = &p.path.segments[0].ident;
                        if self.is_free_local(&base_ident.to_string()) {
                            match &ef.member {
                                Member::Named(field_ident) => {
                                    self.record_place(DepPlace::Field(
                                        base_ident.clone(),
                                        field_ident.clone(),
                                    ));
                                    return;
                                }
                                Member::Unnamed(idx) => {
                                    self.record_place(DepPlace::TupleIndex(
                                        base_ident.clone(),
                                        idx.index,
                                    ));
                                    return;
                                }
                            }
                        }
                    }
                }
                self.visit_expr(&ef.base);
            }
            Expr::Path(p) => {
                if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len() == 1
                {
                    let ident = &p.path.segments[0].ident;
                    if self.is_free_local(&ident.to_string()) {
                        self.record_place(DepPlace::Ident(ident.clone()));
                    }
                }
            }
            Expr::Closure(cl) => {
                let mut frame = BTreeSet::new();
                for pat in &cl.inputs {
                    let mut ids = Vec::new();
                    collect_pat_idents(pat, &mut ids);
                    for (id, _) in ids {
                        frame.insert(id.to_string());
                    }
                }
                self.shadowed.push(frame);
                self.visit_expr(&cl.body);
                self.shadowed.pop();
            }
            Expr::Block(eb) => self.visit_block(&eb.block),
            Expr::If(ei) => {
                let mut then_frame = BTreeSet::new();
                self.visit_cond_expr(&ei.cond, &mut then_frame);
                self.shadowed.push(then_frame);
                self.visit_block(&ei.then_branch);
                self.shadowed.pop();
                if let Some((_, else_e)) = &ei.else_branch {
                    self.visit_expr(else_e);
                }
            }
            Expr::Match(em) => {
                self.visit_expr(&em.expr);
                for arm in &em.arms {
                    self.push_pat_frame(&arm.pat);
                    if let Some((_, guard)) = &arm.guard {
                        self.visit_expr(guard);
                    }
                    self.visit_expr(&arm.body);
                    self.shadowed.pop();
                }
            }
            Expr::ForLoop(ef) => {
                self.visit_expr(&ef.expr);
                self.push_pat_frame(&ef.pat);
                self.visit_block(&ef.body);
                self.shadowed.pop();
            }
            Expr::While(ew) => {
                let mut body_frame = BTreeSet::new();
                self.visit_cond_expr(&ew.cond, &mut body_frame);
                self.shadowed.push(body_frame);
                self.visit_block(&ew.body);
                self.shadowed.pop();
            }
            Expr::Loop(el) => self.visit_block(&el.body),
            Expr::Call(ec) => {
                self.visit_expr(&ec.func);
                for arg in &ec.args {
                    self.visit_expr(arg);
                }
            }
            Expr::MethodCall(mc) => {
                self.visit_expr(&mc.receiver);
                for arg in &mc.args {
                    self.visit_expr(arg);
                }
            }
            Expr::Macro(mac) => {
                if is_rsx_macro(mac) {
                    if let Ok(node) = rsx::parse_rsx_tokens(mac.mac.tokens.clone()) {
                        self.visit_rsx_node(&node);
                        return;
                    }
                }
                self.visit_macro_tokens(mac.mac.tokens.clone());
            }
            Expr::Binary(eb) => {
                self.visit_expr(&eb.left);
                self.visit_expr(&eb.right);
            }
            Expr::Unary(eu) => self.visit_expr(&eu.expr),
            Expr::Reference(er) => self.visit_expr(&er.expr),
            Expr::Paren(ep) => self.visit_expr(&ep.expr),
            Expr::Group(eg) => self.visit_expr(&eg.expr),
            Expr::Cast(ec) => self.visit_expr(&ec.expr),
            Expr::Index(ei) => {
                self.visit_expr(&ei.expr);
                self.visit_expr(&ei.index);
            }
            Expr::Tuple(et) => {
                for e in &et.elems {
                    self.visit_expr(e);
                }
            }
            Expr::Array(ea) => {
                for e in &ea.elems {
                    self.visit_expr(e);
                }
            }
            Expr::Repeat(er) => {
                self.visit_expr(&er.expr);
                self.visit_expr(&er.len);
            }
            Expr::Struct(es) => {
                for f in &es.fields {
                    self.visit_expr(&f.expr);
                }
                if let Some(r) = &es.rest {
                    self.visit_expr(r);
                }
            }
            Expr::Range(er) => {
                if let Some(s) = &er.start {
                    self.visit_expr(s);
                }
                if let Some(e) = &er.end {
                    self.visit_expr(e);
                }
            }
            Expr::Assign(ea) => {
                self.visit_expr(&ea.left);
                self.visit_expr(&ea.right);
            }
            Expr::Let(el) => self.visit_expr(&el.expr),
            Expr::Try(et) => self.visit_expr(&et.expr),
            Expr::Return(er) => {
                if let Some(e) = &er.expr {
                    self.visit_expr(e);
                }
            }
            Expr::Break(eb) => {
                if let Some(e) = &eb.expr {
                    self.visit_expr(e);
                }
            }
            _ => {}
        }
    }

    pub(super) fn visit_cond_expr(&mut self, cond: &Expr, bound_out: &mut BTreeSet<String>) {
        match unwrap_expr(cond) {
            Expr::Let(el) => {
                self.visit_expr(&el.expr);
                let mut ids = Vec::new();
                collect_pat_idents(&el.pat, &mut ids);
                for (id, _) in ids {
                    bound_out.insert(id.to_string());
                }
            }
            Expr::Binary(eb) if matches!(eb.op, BinOp::And(_)) => {
                self.visit_cond_expr(&eb.left, bound_out);
                self.shadowed.push(bound_out.clone());
                self.visit_cond_expr(&eb.right, bound_out);
                self.shadowed.pop();
            }
            other => self.visit_expr(other),
        }
    }

    pub(super) fn visit_rsx_node(&mut self, node: &RsxNode) {
        match node {
            RsxNode::Html(HtmlElement {
                attrs,
                key,
                children,
                ..
            }) => {
                if let Some(KeyValue::Expr(e)) = key {
                    self.visit_expr(e);
                }
                for attr in attrs {
                    match attr {
                        HtmlAttr::Prop {
                            value: AttrValue::Expr(e),
                            ..
                        } => self.visit_expr(e),
                        HtmlAttr::Prop { .. } => {}
                        HtmlAttr::Event { handler, .. } => self.visit_expr(handler),
                        HtmlAttr::Spread(e) => self.visit_expr(e),
                    }
                }
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
            RsxNode::Component(ComponentElement {
                attrs,
                key,
                children,
                ..
            }) => {
                if let Some(KeyValue::Expr(e)) = key {
                    self.visit_expr(e);
                }
                for attr in attrs {
                    match attr {
                        ComponentAttr::Prop(prop) => {
                            if let AttrValue::Expr(e) = &prop.value {
                                self.visit_expr(e);
                            }
                        }
                        ComponentAttr::Spread(e) => self.visit_expr(e),
                    }
                }
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
            RsxNode::Fragment(Fragment { children }) => {
                for child in children {
                    self.visit_rsx_child(child);
                }
            }
        }
    }

    fn visit_rsx_if(&mut self, rsx_if: &RsxIf) {
        let mut then_frame = BTreeSet::new();
        self.visit_cond_expr(&rsx_if.cond, &mut then_frame);
        self.shadowed.push(then_frame);
        for child in &rsx_if.then_children {
            self.visit_rsx_child(child);
        }
        self.shadowed.pop();
        if let Some(else_branch) = &rsx_if.else_branch {
            match else_branch {
                RsxElse::ElseIf(nested) => self.visit_rsx_if(nested),
                RsxElse::Else(children) => {
                    for child in children {
                        self.visit_rsx_child(child);
                    }
                }
            }
        }
    }

    pub(super) fn visit_rsx_child(&mut self, child: &RsxChild) {
        match child {
            RsxChild::Node(n) => self.visit_rsx_node(n),
            RsxChild::Expr(e) => self.visit_expr(e),
            RsxChild::Text(_) => {}
            RsxChild::If(rsx_if) => self.visit_rsx_if(rsx_if),
            RsxChild::For(rsx_for) => {
                self.visit_expr(&rsx_for.iter);
                let mut body_frame = BTreeSet::new();
                let mut pat_ids = Vec::new();
                collect_pat_idents(&rsx_for.pat, &mut pat_ids);
                for (id, _) in pat_ids {
                    body_frame.insert(id.to_string());
                }
                self.shadowed.push(body_frame);
                for c in &rsx_for.body {
                    self.visit_rsx_child(c);
                }
                self.shadowed.pop();
            }
        }
    }

    pub(super) fn visit_macro_tokens(&mut self, tokens: TokenStream) {
        let trees: Vec<TokenTree> = tokens.into_iter().collect();
        let mut idx = 0;
        while idx < trees.len() {
            match &trees[idx] {
                TokenTree::Ident(id) => {
                    let name = id.to_string();
                    // Check for `ident.field` inside macro tokens (e.g. `format!("{}", row.id)`).
                    if self.is_free_local(&name) {
                        if let (Some(TokenTree::Punct(p)), Some(TokenTree::Ident(field))) =
                            (trees.get(idx + 1), trees.get(idx + 2))
                        {
                            if p.as_char() == '.'
                                && !matches!(trees.get(idx + 3), Some(TokenTree::Group(_)))
                            {
                                self.record_place(DepPlace::Field(id.clone(), field.clone()));
                                idx += 3;
                                continue;
                            }
                        }
                        self.record_place(DepPlace::Ident(id.clone()));
                    }
                }
                TokenTree::Group(g) => {
                    self.visit_macro_tokens(g.stream());
                }
                TokenTree::Literal(lit) => {
                    // Scan string literals inside macros for inline format captures (`"{x}"`, `"{x:?}"`).
                    if let Ok(lit_str) =
                        syn::parse2::<LitStr>(TokenTree::Literal(lit.clone()).into())
                    {
                        for captured in extract_format_captures(&lit_str.value()) {
                            if self.is_free_local(&captured) {
                                let ident = Ident::new(&captured, lit.span());
                                self.record_place(DepPlace::Ident(ident));
                            }
                        }
                    }
                }
                TokenTree::Punct(_) => {}
            }
            idx += 1;
        }
    }
}

/// Extracts Rust format-string capture identifiers from `"hello {name}, {count:02}"`, skipping
/// escaped `{{` and `}}`.
pub(super) fn extract_format_captures(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if bytes.get(i + 1) == Some(&b'{') {
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'}' && bytes[end] != b':' {
                end += 1;
            }
            if end > start && end < bytes.len() {
                let candidate = &s[start..end];
                if is_valid_rust_ident(candidate) {
                    out.push(candidate.to_owned());
                }
            }
            while i < bytes.len() && bytes[i] != b'}' {
                i += 1;
            }
        }
        i += 1;
    }
    out
}

pub(super) fn is_valid_rust_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

// ---------------------------------------------------------------------------------------------
// General small AST utilities
// ---------------------------------------------------------------------------------------------

pub(super) fn collect_pat_idents(pat: &Pat, out: &mut Vec<(Ident, bool)>) {
    match pat {
        Pat::Ident(pi) => {
            out.push((pi.ident.clone(), pi.mutability.is_some()));
            if let Some((_, sub)) = &pi.subpat {
                collect_pat_idents(sub, out);
            }
        }
        Pat::Type(pt) => collect_pat_idents(&pt.pat, out),
        Pat::Reference(pr) => collect_pat_idents(&pr.pat, out),
        Pat::Tuple(pt) => {
            for elem in &pt.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::TupleStruct(pts) => {
            for elem in &pts.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::Struct(ps) => {
            for field in &ps.fields {
                collect_pat_idents(&field.pat, out);
            }
        }
        Pat::Slice(ps) => {
            for elem in &ps.elems {
                collect_pat_idents(elem, out);
            }
        }
        Pat::Or(po) => {
            if let Some(first) = po.cases.first() {
                collect_pat_idents(first, out);
            }
        }
        Pat::Paren(pp) => collect_pat_idents(&pp.pat, out),
        _ => {}
    }
}

pub(super) fn unwrap_pat(mut pat: &Pat) -> &Pat {
    loop {
        match pat {
            Pat::Type(pt) => pat = &pt.pat,
            Pat::Reference(pr) => pat = &pr.pat,
            Pat::Paren(pp) => pat = &pp.pat,
            _ => return pat,
        }
    }
}

pub(super) fn is_vec_element_type(ty: &Type) -> bool {
    let Type::Path(tp) = unwrap_type(ty) else {
        return false;
    };
    if tp.qself.is_some() {
        return false;
    }
    let Some(last) = tp.path.segments.last() else {
        return false;
    };
    if last.ident != "Vec" {
        return false;
    }
    let Some(inner) = single_type_arg(&last.arguments) else {
        return false;
    };
    let Type::Path(inner_tp) = unwrap_type(inner) else {
        return false;
    };
    inner_tp.qself.is_none()
        && inner_tp
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "Element")
}

pub(super) fn unwrap_expr(mut expr: &Expr) -> &Expr {
    loop {
        match expr {
            Expr::Group(g) => expr = &g.expr,
            Expr::Paren(p) => expr = &p.expr,
            _ => return expr,
        }
    }
}

pub(super) fn unwrap_type(mut ty: &Type) -> &Type {
    loop {
        match ty {
            Type::Group(g) => ty = &g.elem,
            Type::Paren(p) => ty = &p.elem,
            _ => return ty,
        }
    }
}

pub(super) fn single_type_arg(args: &PathArguments) -> Option<&Type> {
    let PathArguments::AngleBracketed(ab) = args else {
        return None;
    };
    if ab.args.len() != 1 {
        return None;
    }
    match ab.args.first() {
        Some(GenericArgument::Type(inner)) => Some(inner),
        _ => None,
    }
}

pub(super) fn is_rsx_macro(mac: &ExprMacro) -> bool {
    path_ends_with(&mac.mac.path, "rsx")
}

pub(super) fn path_ends_with(path: &Path, name: &str) -> bool {
    path.segments.last().is_some_and(|seg| seg.ident == name)
}

// ---------------------------------------------------------------------------------------------
// Breakthroughs #1, #2, #3 helpers: Context provider memo, static hoisting, leaf deps, KeyedCache
// ---------------------------------------------------------------------------------------------

pub(super) fn rsx_node_has_component_or_event(node: &RsxNode) -> bool {
    match node {
        RsxNode::Component(_) => true,
        RsxNode::Html(el) => {
            el.attrs
                .iter()
                .any(|a| matches!(a, HtmlAttr::Event { .. } | HtmlAttr::Spread(_)))
                || el.children.iter().any(rsx_child_prevents_module_hoist)
        }
        RsxNode::Fragment(frag) => frag.children.iter().any(rsx_child_prevents_module_hoist),
    }
}

pub(super) fn rsx_child_prevents_module_hoist(child: &RsxChild) -> bool {
    match child {
        RsxChild::Node(n) => rsx_node_has_component_or_event(n),
        RsxChild::Text(_) => false,
        RsxChild::Expr(e) => !is_pure_constant_expr(e),
        RsxChild::If(_) | RsxChild::For(_) => true,
    }
}

/// Collects minimal leaf dependency places accessed from `params` across `block`.
///
/// If a parameter `p` is only accessed via 1-level field projections (`p.a`, `p.b`), returns
/// `DepPlace::Field(p, a)`, `DepPlace::Field(p, b)`; if `p` is ever used whole, collapses to
/// `DepPlace::Ident(p)`.
pub(crate) fn collect_param_leaf_deps(params: &[Ident], block: &Block) -> Vec<DepPlace> {
    let known: BTreeSet<String> = params
        .iter()
        .map(ToString::to_string)
        .filter(|name| !name.starts_with('_'))
        .collect();
    if known.is_empty() {
        return Vec::new();
    }
    let mut collector = PlaceCollector::new(&known);
    collector.shadowed.push(BTreeSet::new());
    for stmt in &block.stmts {
        collector.visit_stmt(stmt);
    }
    collector.shadowed.pop();
    collector.places
}

/// Returns `true` when `block`'s tail expression is a direct unkeyed HTML `rsx! { <tag ...> }`
/// (guaranteeing a freshly allocated React element whose `.key` can be assigned in place).
pub(crate) fn block_tail_is_fresh_unkeyed_html_rsx(block: &Block) -> bool {
    let Some(last) = block.stmts.last() else {
        return false;
    };
    let tokens = match last {
        Stmt::Expr(expr, None) => match unwrap_expr(expr) {
            Expr::Macro(mac) if is_rsx_macro(mac) => Some(mac.mac.tokens.clone()),
            _ => None,
        },
        Stmt::Macro(sm) if sm.semi_token.is_none() && path_ends_with(&sm.mac.path, "rsx") => {
            Some(sm.mac.tokens.clone())
        }
        _ => None,
    };
    let Some(tokens) = tokens else {
        return false;
    };
    matches!(
        rsx::parse_rsx_tokens(tokens),
        Ok(RsxNode::Html(HtmlElement { key: None, .. }))
    )
}
