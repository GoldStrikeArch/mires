//! Format-kernel site recognition and single-use proof over JIR-R SSA.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{CallSemantic, ItemId, StandardOperation};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind};

use super::template::decode_template;
use super::view::View;
use super::{is_format_machinery, supported_arg_spec, ArgFormat, DisplayArg, Site, SiteKind};

struct ProveCx<'a> {
    view: &'a View<'a>,
    machinery: &'a BTreeMap<(RBlockId, usize), (StandardOperation, ItemId)>,
    used_once: &'a dyn Fn(ValueId) -> bool,
    link_table: &'a BTreeMap<JsName, LinkItem>,
    items: &'a crate::lower::js::host::ItemIndex,
}

pub(super) fn analyze_universal(
    func: &Func,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
) -> Vec<Site> {
    let view = View::new(func, &interns.types, interns);
    let uses = use_counts(func);
    let used_once = |v: ValueId| uses.get(&v).copied().unwrap_or(0) == 1;
    let resolve = |item: &ItemId| items.get(item).and_then(|entry| entry.standard);

    // Every identity-proven machinery call, by identity.
    let mut machinery: BTreeMap<(RBlockId, usize), (StandardOperation, ItemId)> = BTreeMap::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic,
                ..
            } = &op.kind
            else {
                continue;
            };
            let op_id = resolve(item)
                .filter(|op| is_format_machinery(*op))
                .or(match semantic {
                    CallSemantic::Standard(StandardOperation::StringFmtWriteFmt) => {
                        Some(StandardOperation::StringFmtWriteFmt)
                    }
                    CallSemantic::Standard(StandardOperation::FormatArgsToString) => {
                        Some(StandardOperation::FormatArgsToString)
                    }
                    _ => None,
                })
                .or_else(|| {
                    // Under `-O` / `release-speed`, rustc MIR-inlines `#[inline] alloc::fmt::format`
                    // into its callers (leaving `alloc::fmt::format::format_inner`) and monomorphizes
                    // the default trait method `core::fmt::Write::write_fmt::<String>` (whose
                    // `def_path_str` inside `liballoc`/`libcore` omits the crate prefix).
                    let sym = interns.str(*link_name)?;
                    let link_item = link_table.get(sym)?;
                    let is_format_inner = link_item.debug_path
                        == "alloc::fmt::format::format_inner"
                        || (link_item.debug_path == "fmt::format::format_inner"
                            && sym.starts_with("alloc$fmt$format$format_inner$h"));
                    if is_format_inner {
                        let (Some(res), [arg]) = (op.result, args.as_slice()) else {
                            return None;
                        };
                        let res_desc =
                            interns.types.get(interns.types.peeled(func.values[res].ty))?;
                        if res_desc.candidate() != RepresentationCandidate::String {
                            return None;
                        }
                        let arg_desc =
                            interns.types.get(interns.types.peeled(func.values[*arg].ty))?;
                        return matches!(
                            arg_desc.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            }
                        )
                        .then_some(StandardOperation::FormatArgsToString);
                    }
                    let is_core = items.get(item).is_none_or(|entry| entry.is_core);
                    let is_write_fmt = matches!(
                        link_item.debug_path.as_str(),
                        "core::fmt::Write::write_fmt"
                            | "std::fmt::Write::write_fmt"
                            | "<&mut W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    ) || (is_core
                        && matches!(
                            link_item.debug_path.as_str(),
                            "fmt::Write::write_fmt"
                                | "<&mut W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                                | "<W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                        )
                        && sym.starts_with("core$fmt$"));
                    if is_write_fmt {
                        let [recv, arg] = args.as_slice() else {
                            return None;
                        };
                        let recv_ty = interns.types.peeled(func.values[*recv].ty);
                        let TypeKind::Reference {
                            pointee,
                            mutable: true,
                        } = *interns.types.get(recv_ty).map(|d| &d.kind)?
                        else {
                            return None;
                        };
                        let recv_desc = interns.types.get(interns.types.peeled(pointee))?;
                        if recv_desc.candidate() != RepresentationCandidate::String {
                            return None;
                        }
                        let arg_desc =
                            interns.types.get(interns.types.peeled(func.values[*arg].ty))?;
                        return matches!(
                            arg_desc.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            }
                        )
                        .then_some(StandardOperation::StringFmtWriteFmt);
                    }
                    None
                });
            if let Some(operation) = op_id {
                machinery.insert((b, i), (operation, *item));
            }
        }
    }

    let cx = ProveCx {
        view: &view,
        machinery: &machinery,
        used_once: &used_once,
        link_table,
        items,
    };
    let mut sites = Vec::new();
    for (&position, &(operation, item)) in &machinery {
        let consumer_kind = match operation {
            StandardOperation::FormatArgsToString => 0,
            StandardOperation::StringFmtWriteFmt => 1,
            _ => continue,
        };
        let Some(op) = func.blocks[position.0].op(position.1) else {
            continue;
        };
        let OpKind::Call { args, .. } = &op.kind else {
            continue;
        };
        let (kind, arguments_operand) = if consumer_kind == 0 {
            let (Some(_result), [arguments]) = (op.result, args.as_slice()) else {
                continue;
            };
            (SiteKind::ToString, *arguments)
        } else {
            let [receiver, arguments] = args.as_slice() else {
                continue;
            };
            (
                SiteKind::WriteFmt {
                    receiver: *receiver,
                    result: op.result,
                },
                *arguments,
            )
        };
        let Some(mut site) = prove_site(&cx, kind, arguments_operand) else {
            continue;
        };
        site.consumer = position;
        site.callees.insert(item);
        sites.push(site);
    }
    sites
}

/// If `param` is a non-entry block parameter with exactly one incoming CFG edge, returns
/// `(block_id, incoming_arg)`.
pub(super) fn resolve_single_incoming_param(
    func: &Func,
    param: ValueId,
) -> Option<(RBlockId, ValueId)> {
    let mut found: Option<(RBlockId, usize)> = None;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 == 0 {
            continue;
        }
        if let Some(pos) = block.params.iter().position(|&p| p == param) {
            found = Some((block_id, pos));
            break;
        }
    }
    let (target_blk, pos) = found?;
    let mut incoming: Option<ValueId> = None;
    for block in &func.blocks {
        for (edge_target, args) in block.term.edges() {
            if edge_target == target_blk {
                let arg = *args.get(pos)?;
                if incoming.is_some() || arg == param {
                    return None;
                }
                incoming = Some(arg);
            }
        }
    }
    Some((target_blk, incoming?))
}

/// Every value's use count: op operands plus terminator/edge arguments.
pub(super) fn use_counts(func: &Func) -> BTreeMap<ValueId, u32> {
    let mut uses: BTreeMap<ValueId, u32> = BTreeMap::new();
    for block in &func.blocks {
        block.for_each_use(|v| {
            *uses.entry(v).or_default() += 1;
        });
    }
    uses
}

/// Proves one consumer's `Arguments` construction (both `Arguments::new` calls and rustc 1.99
/// MIR-inlined `core::fmt::Arguments` / `Placeholder` aggregates). `consumer` and consumer
/// `callees` are filled by the caller.
fn prove_site(cx: &ProveCx<'_>, kind: SiteKind, arguments: ValueId) -> Option<Site> {
    let view = cx.view;
    // The Arguments operand, through single-use renames (and MIR-inlined
    // `Deref(BorrowView(Value(args), []))` round-trips) to `Arguments::new` or `Arguments { .. }`.
    let mut spine = vec![arguments];
    let mut chain = Vec::new();
    let mut dead_derefs = Vec::new();
    let mut dead_block_params = Vec::new();
    let mut at = arguments;
    let args_value = loop {
        match view.def(at).map(|op| &op.kind) {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => {
                chain.push(at);
                at = *inner;
                spine.push(at);
            }
            Some(OpKind::Deref(ptr)) => {
                // Peel single-use `Copy`/`Move`, single-predecessor block params, and
                // `Field(Aggregate(..))` (left by MIR inlining of `alloc::fmt::format` before
                // post-commit DCE) to reach the underlying `BorrowView(Value(inner), [], mut: false)`.
                let mut p = *ptr;
                let mut found_inner = None;
                for _ in 0..16 {
                    spine.push(p);
                    if let Some(op) = view.def(p) {
                        match &op.kind {
                            OpKind::Copy(inner) | OpKind::Move(inner) => p = *inner,
                            OpKind::Field {
                                base,
                                variant: None,
                                field,
                            } => {
                                let mut b = *base;
                                let mut agg_fields = None;
                                for _ in 0..16 {
                                    spine.push(b);
                                    if let Some(bop) = view.def(b) {
                                        match &bop.kind {
                                            OpKind::Copy(inner) | OpKind::Move(inner) => b = *inner,
                                            OpKind::Aggregate {
                                                active_field: None,
                                                fields,
                                                ..
                                            } => {
                                                agg_fields = Some(fields.as_slice());
                                                break;
                                            }
                                            _ => return None,
                                        }
                                    } else if let Some((blk_id, incoming)) =
                                        resolve_single_incoming_param(view.func, b)
                                    {
                                        dead_block_params.push((blk_id, b));
                                        b = incoming;
                                    } else {
                                        return None;
                                    }
                                }
                                let next = *agg_fields?.get(*field as usize)?;
                                p = next;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(inner),
                                path,
                                mutable: false,
                            } if path.is_empty() => {
                                found_inner = Some(*inner);
                                break;
                            }
                            _ => return None,
                        }
                    } else if let Some((blk_id, incoming)) =
                        resolve_single_incoming_param(view.func, p)
                    {
                        dead_block_params.push((blk_id, p));
                        p = incoming;
                    } else {
                        return None;
                    }
                }
                let inner_args = found_inner?;
                dead_derefs.push(at);
                at = inner_args;
                spine.push(at);
            }
            Some(OpKind::Call { .. } | OpKind::Aggregate { .. }) => break at,
            _ => return None,
        }
    };
    let mut renames: Vec<(ValueId, ValueId)> = if dead_derefs.is_empty() {
        chain
            .into_iter()
            .map(|rename| (rename, args_value))
            .collect()
    } else {
        Vec::new()
    };
    let new_call = view.def_at(args_value)?;
    let new_op = view.func.blocks[new_call.0].op(new_call.1)?;
    let mut callees: BTreeSet<ItemId> = BTreeSet::new();
    let (template, list) = match &new_op.kind {
        OpKind::Call { args: new_args, .. } => {
            let (StandardOperation::FormatArgsNew, new_item) = *cx.machinery.get(&new_call)? else {
                return None;
            };
            let [template, list] = new_args.as_slice() else {
                return None;
            };
            callees.insert(new_item);
            (*template, *list)
        }
        OpKind::Aggregate { .. } => view.inlined_arguments_parts(new_op)?,
        _ => return None,
    };

    let (template_value, template_bytes) = view.const_bytes_root(template)?;
    let (pieces, specs) = decode_template(&template_bytes)?;
    let (elements, list_spine, dead_cells) = view.list_elements_with_cells(list)?;
    spine.extend(list_spine);
    if specs.len() != elements.len() || pieces.len() != elements.len() + 1 {
        return None;
    }

    let mut args = Vec::with_capacity(elements.len());
    let mut display_calls = Vec::with_capacity(elements.len());
    for (element, &spec) in elements.iter().zip(&specs) {
        let mut at = *element;
        spine.push(at);
        let mut chain = Vec::new();
        let value = loop {
            match view.def(at).map(|op| &op.kind) {
                Some(OpKind::Copy(inner) | OpKind::Move(inner)) => {
                    chain.push(at);
                    at = *inner;
                    spine.push(at);
                }
                Some(OpKind::Call { .. } | OpKind::Aggregate { .. }) => break at,
                _ => return None,
            }
        };
        renames.extend(chain.into_iter().map(|rename| (rename, value)));
        let display_call = view.def_at(value)?;
        let display_op = view.func.blocks[display_call.0].op(display_call.1)?;
        let (format, reference, inlined_self) = match &display_op.kind {
            OpKind::Call {
                args: display_args, ..
            } => {
                let (arg_op, display_item) = *cx.machinery.get(&display_call)?;
                let format = match arg_op {
                    StandardOperation::FormatArgumentNewDisplay => ArgFormat::Display,
                    StandardOperation::FormatArgumentNewLowerHex => ArgFormat::LowerHex,
                    StandardOperation::FormatArgumentNewUpperHex => ArgFormat::UpperHex,
                    _ => return None,
                };
                let [reference] = display_args.as_slice() else {
                    return None;
                };
                callees.insert(display_item);
                (format, *reference, None)
            }
            OpKind::Aggregate { .. } => {
                let (format, reference, self_ty) =
                    view.inlined_argument_parts(display_op, cx.link_table, cx.items)?;
                (format, reference, Some(self_ty))
            }
            _ => return None,
        };
        let (_, _, kind) = view.display_source(reference)?;
        if let Some(self_ty) = inlined_self {
            if !self_ty.matches(kind) {
                return None;
            }
        }
        if !supported_arg_spec(format, kind, spec) {
            return None;
        }
        args.push(DisplayArg {
            format,
            value,
            reference,
        });
        display_calls.push(display_call);
    }
    // Every spine value carries a native text after the commit (or is bypassed when flattened),
    // so anything else reading one would read the wrong shape: each must be used exactly once.
    if !spine.iter().all(|v| (cx.used_once)(*v)) {
        return None;
    }
    // The write_fmt receiver must be the exact `&mut String` the builder contract expects.
    if let SiteKind::WriteFmt { receiver, .. } = kind {
        let recv_ty = view.table.peeled(view.ty(receiver)?);
        let TypeKind::Reference {
            pointee,
            mutable: true,
        } = *view.kind_of(recv_ty)?
        else {
            return None;
        };
        let descriptor = view.table.get(view.table.peeled(pointee))?;
        if descriptor.candidate() != RepresentationCandidate::String {
            return None;
        }
    }
    Some(Site {
        kind,
        consumer: (RBlockId(0), 0),
        new_call,
        args_value,
        template_value,
        display_calls,
        renames,
        dead_derefs,
        dead_block_params,
        dead_cells,
        args,
        callees,
    })
}
