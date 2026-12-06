//! Captured semantic operations, kept separate from the emitted dependency graph.

use std::collections::BTreeSet;

use crate::item::LinkJir;
use crate::jir::interns::Interns;
use crate::jir::origin::SourceFactId;
use crate::jir::semantic::{Callee, ItemId, Signature, StandardOperation, Terminator};
use crate::jir::types::TypeId;
use crate::lower::semantic_ops::{self, LowerCx};

use super::{json_string, write_strings};

pub(super) fn write_registry(out: &mut String, opts: &crate::opts::Opts) {
    out.push('[');
    // The `str` call-site identities exist only for `js-str=bytes`; every other mode forgets
    // them at decode and does not list them.
    for (index, operation) in StandardOperation::iter_all()
        .filter(|operation| !operation.is_str() || crate::lower::bstr::enabled_for(opts))
        .enumerate()
    {
        if index != 0 {
            out.push(',');
        }
        out.push_str("{\"operation\":");
        json_string(out, &format!("{operation:?}"));
        out.push_str(&format!(
            " ,\"native_lowering\":{}}}",
            semantic_ops::registry(operation).is_some()
        ));
    }
    out.push(']');
}

fn identity(item: ItemId) -> String {
    format!(
        "{:016x}:{:016x}:{:032x}",
        item.definition.crate_id, item.definition.local_hash, item.instantiation
    )
}

fn type_id(ty: TypeId) -> String {
    format!("{:032x}", ty.0)
}

fn location(out: &mut String, interns: &Interns, source: Option<SourceFactId>) {
    let Some(source) = source.and_then(|id| interns.source_fact(id)) else {
        out.push_str("null");
        return;
    };
    out.push_str("{\"file\":");
    match interns.str(source.file) {
        Some(file) => json_string(out, file),
        None => out.push_str("null"),
    }
    out.push_str(&format!(
        ",\"line\":{},\"column\":{}}}",
        source.line, source.col
    ));
}

fn signature(out: &mut String, sig: &Signature) {
    out.push_str("{\"arguments\":");
    write_strings(
        out,
        &sig.arguments
            .iter()
            .copied()
            .map(type_id)
            .collect::<Vec<_>>(),
    );
    out.push_str(",\"result\":");
    json_string(out, &type_id(sig.result));
    out.push_str(",\"abi\":");
    json_string(out, &format!("{:?}", sig.abi));
    out.push('}');
}

pub(super) fn write_item(out: &mut String, jir: &LinkJir) {
    let (Some(body), Some(interns)) = (jir.body(), jir.interns()) else {
        out.push_str("null");
        return;
    };
    out.push_str("{\"item\":");
    json_string(out, &identity(body.item()));
    out.push_str(",\"bodySemantic\":");
    match body.semantic() {
        Some(sem) => json_string(out, &format!("{sem:?}")),
        None => json_string(out, body.kind_str()),
    }
    out.push_str(",\"signature\":");
    if let Some(fn_body) = body.as_fn() {
        signature(out, &fn_body.signature);
    } else {
        out.push_str("null");
    }
    out.push_str(",\"location\":");
    location(out, interns, jir.origins().and_then(|origins| origins.root));
    out.push_str(",\"nativeSignature\":");
    if let Some(fn_body) = body.as_fn() {
        let cx = LowerCx {
            semantic: fn_body.semantic,
            sig: &fn_body.signature,
            table: &interns.types,
            interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            fat_str: false,
        };
        match semantic_ops::validate(&cx) {
            Ok(op) => {
                out.push_str("{\"operation\":");
                json_string(out, &format!("{:?}", op.id));
                out.push_str(",\"decline\":null,\"carriers\":");
                write_strings(
                    out,
                    &op.carriers
                        .iter()
                        .map(|carrier| format!("{carrier:?}"))
                        .collect::<Vec<_>>(),
                );
                out.push_str(",\"possibleRuntimeHelpers\":");
                write_strings(
                    out,
                    &op.shim_helpers
                        .iter()
                        .map(|helper| helper.name().to_owned())
                        .collect::<Vec<_>>(),
                );
                out.push_str(",\"requiredGlue\":");
                json_string(out, &format!("{:?}", op.deps));
                out.push_str(&format!(
                    ",\"canThrow\":{},\"mutates\":{}}}",
                    op.effect_mask.may_throw() || op.effect_mask.diverges(),
                    op.effect_mask.writes_heap()
                ));
            }
            Err(decline) => {
                out.push_str("{\"decline\":");
                json_string(out, &format!("{decline:?}"));
                out.push_str(",\"reason\":");
                json_string(out, decline.reason());
                out.push('}');
            }
        }
    } else {
        out.push_str("null");
    }
    let mut types: BTreeSet<_> = body
        .function_locals()
        .iter()
        .map(|local| local.ty)
        .collect();
    match body {
        crate::jir::Body::Function(fn_body) => {
            types.extend(fn_body.signature.arguments.iter().copied());
            types.insert(fn_body.signature.result);
        }
        crate::jir::Body::Static(static_body) => {
            types.insert(static_body.ty);
        }
        crate::jir::Body::Vtable(vtable) => {
            types.insert(vtable.concrete);
        }
    }
    out.push_str(",\"calls\":[");
    let mut first = true;
    for (index, block) in body.function_blocks().iter().enumerate() {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(&format!("{{\"block\":{index},\"callee\":"));
        match &call.callee {
            Callee::Direct(target) => {
                out.push_str("{\"kind\":\"direct\",\"item\":");
                json_string(out, &identity(target.item));
                out.push_str(",\"symbol\":");
                match interns.str(target.link_name) {
                    Some(name) => json_string(out, name),
                    None => out.push_str("null"),
                }
                out.push('}');
            }
            other => {
                out.push_str("{\"kind\":\"other\",\"descriptor\":");
                json_string(out, &format!("{other:?}"));
                out.push('}');
            }
        }
        out.push_str(",\"semantic\":");
        json_string(out, &format!("{:?}", call.semantic));
        out.push_str(",\"hostPayload\":");
        match call.semantic.host_payload() {
            Some(host) => json_string(out, &format!("{host:?}")),
            None => out.push_str("null"),
        }
        out.push_str(",\"arguments\":");
        write_strings(
            out,
            &call
                .arguments
                .iter()
                .map(|arg| type_id(arg.ty))
                .collect::<Vec<_>>(),
        );
        out.push_str(",\"result\":");
        json_string(out, &type_id(call.destination.ty));
        out.push_str(",\"location\":");
        location(
            out,
            interns,
            jir.origins()
                .and_then(|origins| origins.terminator(crate::jir::semantic::BlockId(index as u32)))
                .and_then(|origin| origin.source),
        );
        out.push_str(",\"unwind\":");
        json_string(out, &format!("{:?}", call.unwind));
        out.push('}');
        types.extend(call.arguments.iter().map(|arg| arg.ty));
        types.insert(call.destination.ty);
    }
    out.push_str("],\"types\":[");
    for (index, ty) in types.into_iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        json_string(out, &type_id(ty));
        out.push_str(",\"name\":");
        let descriptor = interns.types.get(ty);
        match descriptor
            .and_then(|ty| ty.name)
            .and_then(|name| interns.str(name))
        {
            Some(name) => json_string(out, name),
            None => out.push_str("null"),
        }
        for (key, value) in [
            ("kind", descriptor.map(|ty| format!("{:?}", ty.kind))),
            ("layout", descriptor.map(|ty| format!("{:?}", ty.layout))),
            (
                "observations",
                descriptor.map(|ty| format!("{:?}", ty.adt_meta())),
            ),
        ] {
            out.push(',');
            json_string(out, key);
            out.push(':');
            match value {
                Some(value) => json_string(out, &value),
                None => out.push_str("null"),
            }
        }
        out.push('}');
    }
    out.push_str("]}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::semantic::{
        AbiSignature, Body, BodySemantic, DefinitionId, FnBody, InlineHint,
    };
    use rcgjs_object::index_vec::IndexVec;

    #[test]
    fn known_operation_identity_does_not_certify_a_signature_or_native_lowering() {
        let mut registry = String::new();
        write_registry(&mut registry, &crate::opts::Opts::default());
        let registry: serde_json::Value = serde_json::from_str(&registry).unwrap();
        let rows = registry.as_array().unwrap();
        assert_eq!(rows.len(), 186);
        assert_eq!(
            rows.iter()
                .filter(|row| row["native_lowering"] == true)
                .count(),
            40
        );
        let mut utf16_registry = String::new();
        let utf16_opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
            str_repr: crate::opts::StrRepr::Utf16,
            ..crate::opts::LinkOpts::default()
        });
        write_registry(&mut utf16_registry, &utf16_opts);
        let utf16_registry: serde_json::Value = serde_json::from_str(&utf16_registry).unwrap();
        assert_eq!(utf16_registry.as_array().unwrap().len(), 165);
        for (semantic, decline) in [
            (BodySemantic::Ordinary, "NotAStandardOperation"),
            (
                BodySemantic::Standard(StandardOperation::VecSwap),
                "UnsupportedOperation(VecSwap)",
            ),
            (
                BodySemantic::Standard(StandardOperation::BTreeMapNew),
                "ParameterCount { expected: 0, actual: 1 }",
            ),
        ] {
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    },
                    instantiation: 3,
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
                signature: Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![TypeId(1)],
                    result: TypeId(1),
                },
            });
            let jir = LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    crate::item::JsName::from("op_test"),
                    Some(body.item()),
                ),
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(Interns::default()),
                crate::opts::StrRepr::Bytes,
            );
            let mut out = String::new();
            write_item(&mut out, &jir);
            let report: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert_eq!(report["nativeSignature"]["decline"], decline);
            assert_eq!(report["signature"]["arguments"][0], type_id(TypeId(1)));
            assert!(report["types"][0]["layout"].is_null());
            assert!(report["location"].is_null());
        }
    }
}
