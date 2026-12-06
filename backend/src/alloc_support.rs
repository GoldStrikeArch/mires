//! Allocation: the allocator shim rustc asks this backend to synthesize.
//!
//! A program that allocates calls `__rust_alloc`, `__rust_dealloc`, `__rust_realloc` and
//! `__rust_alloc_zeroed`. None of them has a body anywhere: `library/alloc` only *declares* them,
//! and whoever links the program is expected to supply the definitions. `rustc_codegen_ssa` asks
//! the backend for them through `ExtraBackendMethods::codegen_allocator`, handing over the list of
//! methods that still need one — [`rustc_ast::expand::allocator::ALLOCATOR_METHODS`] when the
//! program has no `#[global_allocator]`, and only the allocation error handler when it has.

use std::collections::BTreeSet;

use rustc_ast::expand::allocator::{
    default_fn_name, global_fn_name, AllocatorKind, AllocatorMethod, AllocatorMethodInput,
    AllocatorTy, SpecialAllocatorMethod, ALLOC_ERROR_HANDLER, NO_ALLOC_SHIM_IS_UNSTABLE,
};
use rustc_middle::ty::TyCtxt;
use rustc_symbol_mangling::mangle_internal_symbol;

use crate::item::{AllocatorProvider, ItemKind, JsItem, JsName, Linkage};

/// The `__rt` member each of the four known methods is answered with.
fn rt_member(special: SpecialAllocatorMethod) -> &'static str {
    match special {
        SpecialAllocatorMethod::Alloc => "alloc",
        SpecialAllocatorMethod::AllocZeroed => "alloc_zeroed",
        SpecialAllocatorMethod::Dealloc => "dealloc",
        SpecialAllocatorMethod::Realloc => "realloc",
    }
}

/// The JavaScript parameter names one input contributes, in order.
///
/// A `Layout` is two machine values rather than one — rustc splits it into a size and an alignment
/// at the ABI boundary, and the declaration in `library/alloc/src/alloc.rs` spells them out — so it
/// contributes two parameters. They are named after the input with a `$` suffix, the same way a
/// splatted `"rust-call"` tuple parameter is (`naming.rs`), which keeps them from ever colliding
/// with an input a future method list happens to call `size`.
fn input_params(input: &AllocatorMethodInput) -> Vec<String> {
    match input.ty {
        AllocatorTy::Layout => {
            vec![
                format!("{}$size", input.name),
                format!("{}$align", input.name),
            ]
        }
        _ => vec![input.name.to_string()],
    }
}

/// Formats one allocator shim function statement and collects its explicit outgoing refs.
///
/// `Layout::align` is a `core::mem::Alignment` (`repr(transparent)` over a fieldless `repr(usize)`
/// enum), which already holds the numeric alignment in this model, so each input forwards straight
/// through in declared order.
fn special_body(
    method: &AllocatorMethod,
    special: SpecialAllocatorMethod,
    params: &[String],
) -> (String, BTreeSet<JsName>) {
    let call = format!("__rt.{}({})", rt_member(special), params.join(", "));
    let stmt = match method.output {
        AllocatorTy::ResultPtr => format!("return {call};"),
        _ => format!("{call};"),
    };
    (stmt, BTreeSet::from([JsName::new("__rt".to_owned())]))
}

/// The body of the allocation error handler: a diverging call into `__rt.alloc_error`.
fn alloc_error_body(params: &[String]) -> (String, BTreeSet<JsName>) {
    (
        format!("__rt.alloc_error({});", params.join(", ")),
        BTreeSet::from([JsName::new("__rt".to_owned())]),
    )
}

/// The body cg_clif gives every unknown method: forward to the `default_fn_name` wrapper.
///
/// Forwarding keeps an unknown allocator method a missing-item link error naming the symbol rather
/// than a silently wrong answer.
fn forwarding_body(
    tcx: TyCtxt<'_>,
    method: &AllocatorMethod,
    params: &[String],
) -> (String, BTreeSet<JsName>) {
    let callee = mangle_internal_symbol(tcx, &default_fn_name(method.name));
    let call = format!("{callee}({})", params.join(", "));
    let stmt = match method.output {
        AllocatorTy::ResultPtr => format!("return {call};"),
        _ => format!("{call};"),
    };
    (stmt, BTreeSet::from([JsName::new(callee)]))
}

/// Formats one allocator shim function verbatim to readable JS syntax.
fn format_shim_fn(name: &str, params: &[String], body_stmt: Option<&str>) -> String {
    let params = params.join(", ");
    match body_stmt {
        Some(stmt) => format!("function {name}({params}) {{\n  {stmt}\n}}\n"),
        None => format!("function {name}({params}) {{}}\n"),
    }
}

/// One allocator shim function, under the exact symbol the declarations in `library/alloc` are
/// compiled to call.
///
/// The linkage keeps that name through minification and stops there: an allocator shim is not a
/// dead code elimination root, so a program that never allocates does not carry one, and it is no
/// part of the program's interface either.
fn shim_item(
    name: String,
    params: &[String],
    body_stmt: Option<&str>,
    refs: BTreeSet<JsName>,
    debug_path: String,
) -> JsItem {
    let js = format_shim_fn(&name, params, body_stmt);
    let js_name = JsName::new(name);
    JsItem::new_raw(
        js_name.clone(),
        ItemKind::Alloc,
        js,
        refs,
        Vec::new(),
        Linkage::fixed(js_name),
        debug_path,
    )
}

/// Every item the allocator shim consists of, for the methods rustc says still need one.
pub(crate) fn shim_items(tcx: TyCtxt<'_>, methods: &[AllocatorMethod]) -> Vec<JsItem> {
    let mut items = Vec::with_capacity(methods.len() + 1);

    for method in methods {
        let name = mangle_internal_symbol(tcx, &global_fn_name(method.name));
        let params: Vec<String> = method.inputs.iter().flat_map(input_params).collect();
        let (stmt, refs) = match method.special {
            Some(special) => special_body(method, special, &params),
            None if method.name == ALLOC_ERROR_HANDLER => alloc_error_body(&params),
            None => forwarding_body(tcx, method, &params),
        };
        items.push(shim_item(
            name,
            &params,
            Some(&stmt),
            refs,
            format!("`{}` allocator shim", method.name),
        ));
    }

    // The marker `alloc::alloc::alloc` calls to make sure a program that allocates was linked with
    // a shim at all. It is a symbol whose existence is the whole of its meaning, so the body is
    // empty; cg_clif emits it unconditionally and so does this.
    let provider = allocator_provider(tcx.allocator_kind(()));
    items.push(
        shim_item(
            mangle_internal_symbol(tcx, NO_ALLOC_SHIM_IS_UNSTABLE),
            &[],
            None,
            BTreeSet::new(),
            format!("`{NO_ALLOC_SHIM_IS_UNSTABLE}` allocator shim"),
        )
        .with_allocator_provider(provider),
    );

    items
}

fn allocator_provider(kind: Option<AllocatorKind>) -> AllocatorProvider {
    match kind {
        Some(AllocatorKind::Default) => AllocatorProvider::Default,
        Some(AllocatorKind::Global) => AllocatorProvider::Custom,
        None => AllocatorProvider::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rustc_allocator_kinds_map_to_conservative_artifact_facts() {
        assert_eq!(
            allocator_provider(Some(AllocatorKind::Default)),
            AllocatorProvider::Default
        );
        assert_eq!(
            allocator_provider(Some(AllocatorKind::Global)),
            AllocatorProvider::Custom
        );
        assert_eq!(allocator_provider(None), AllocatorProvider::Unknown);
    }

    #[test]
    fn allocator_shim_formatting_matches_readable_js() {
        assert_eq!(
            format_shim_fn("__rust_no_alloc_shim_is_unstable", &[], None),
            "function __rust_no_alloc_shim_is_unstable() {}\n"
        );
        assert_eq!(
            format_shim_fn(
                "__rust_alloc",
                &["size".to_owned(), "align".to_owned()],
                Some("return __rt.alloc(size, align);")
            ),
            "function __rust_alloc(size, align) {\n  return __rt.alloc(size, align);\n}\n"
        );
    }
}
