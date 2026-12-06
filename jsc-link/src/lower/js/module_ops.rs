//! Lowering for module-level JS constant hoisting (`rcgjs.host.init`, `rcgjs.host.once`)
//! and typed dynamic chunk loading (`rcgjs.host.importchunk`).

use std::fmt;

use mires_jir_ssa::repr::{Carrier, Op, OpKind, ValueId};
use mires_jsast::host::fnv1a64;
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_marker_abi::host::HostIntrinsic;
use rcgjs_object::item::JsName;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::{ConstTree, ItemId};
use rcgjs_object::jir::types::TypeKind;

use super::{decline, JsCx, Res};

/// Maximum `Copy`/`Move` chain depth walked when extracting a static chunk name string.
const MAX_CONST_STR_HOPS: usize = 8;

/// Initialization mode for module-level zero-capture constant hoisting (`init` vs `once`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InitMode {
    /// Eager module-load initialization (`rcgjs.host.init`).
    Eager,
    /// Lazy one-shot initialization (`rcgjs.host.once`).
    LazyOnce,
}

impl InitMode {
    const fn intrinsic(self) -> HostIntrinsic {
        match self {
            Self::Eager => HostIntrinsic::Init,
            Self::LazyOnce => HostIntrinsic::Once,
        }
    }
}

impl fmt::Display for InitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.intrinsic(), f)
    }
}

/// Typed subset of [`HostIntrinsic`] handled by `module_ops`.
///
/// Parsing at the module boundary via [`TryFrom<HostIntrinsic>`] guarantees that inner lowering
/// matches exhaustively with no wildcard fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ModuleOp {
    Init(InitMode),
    ImportChunk,
}

impl ModuleOp {
    #[cfg(test)]
    const fn intrinsic(self) -> HostIntrinsic {
        match self {
            Self::Init(mode) => mode.intrinsic(),
            Self::ImportChunk => HostIntrinsic::ImportChunk,
        }
    }
}

impl TryFrom<HostIntrinsic> for ModuleOp {
    type Error = HostIntrinsic;

    fn try_from(intrinsic: HostIntrinsic) -> Result<Self, Self::Error> {
        match intrinsic {
            HostIntrinsic::Init => Ok(Self::Init(InitMode::Eager)),
            HostIntrinsic::Once => Ok(Self::Init(InitMode::LazyOnce)),
            HostIntrinsic::ImportChunk => Ok(Self::ImportChunk),
            other => Err(other),
        }
    }
}

/// Whether `marker` (stripped of `rcgjs.host.`) is handled by this module.
#[cfg(test)]
fn is_marker(marker: &str) -> bool {
    HostIntrinsic::from_host_marker(marker).is_some_and(HostIntrinsic::is_module_op)
}

/// Lowers one `rcgjs.host.{init,once,importchunk}` marker call.
pub(super) fn lower_marker(
    cx: &mut JsCx<'_>,
    _op: &Op,
    intrinsic: HostIntrinsic,
    args: &[ValueId],
) -> Res<Expr> {
    let module_op = ModuleOp::try_from(intrinsic).map_err(|other| {
        decline(
            OpClass::Host,
            format!("`{other}` is not a module_ops marker"),
        )
    })?;
    lower_op(cx, module_op, args)
}

fn lower_op(cx: &mut JsCx<'_>, module_op: ModuleOp, args: &[ValueId]) -> Res<Expr> {
    match module_op {
        ModuleOp::Init(InitMode::Eager) => lower_init(cx, args),
        ModuleOp::Init(InitMode::LazyOnce) => lower_once(cx, args),
        ModuleOp::ImportChunk => lower_import_chunk(cx, args),
    }
}

/// Resolves the zero-capture closure or `FnDef` initializer passed to `rcgjs.host.{init,once}`,
/// returning `(callee_js_name, call_expr)`.
fn resolve_zero_capture_init(
    cx: &JsCx<'_>,
    mode: InitMode,
    args: &[ValueId],
) -> Res<(String, Expr)> {
    let [init_arg] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`{mode}` takes one zero-capture initializer argument"),
        ));
    };
    let peeled = cx.table.peeled(cx.ty_of(*init_arg)?);
    let Some(desc) = cx.table.get(peeled) else {
        return Err(decline(
            OpClass::Host,
            format!("`{mode}` initializer type is missing from the type table"),
        ));
    };
    match &desc.kind {
        TypeKind::Closure { def, upvars, .. } => {
            if !upvars.iter().all(|&upvar| cx.table.is_zst(upvar)) {
                return Err(decline(
                    OpClass::Host,
                    format!("`{mode}` initializer must not capture local variables"),
                ));
            }
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let Some(entry) = cx.items.get(&item) else {
                return Err(decline(
                    OpClass::Host,
                    format!("`{mode}` initializer closure has no item in this program"),
                ));
            };
            if entry.caller_location {
                return Err(decline(
                    OpClass::Host,
                    format!("`{mode}` initializer cannot require a caller location"),
                ));
            }
            if entry.params.is_some_and(|params| params != 1) {
                return Err(decline(
                    OpClass::Host,
                    format!("`{mode}` initializer closure must take zero arguments"),
                ));
            }
            let fn_name = entry.name.clone();
            let call = jsast::call(jsast::id(fn_name.clone()), vec![jsast::undefined()]);
            Ok((fn_name, call))
        }
        TypeKind::FnDef { def, instance, .. } => {
            let item = instance.map(|direct| direct.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled.0,
            });
            let entry = cx.items.get(&item);
            if let Some(entry) = entry {
                if entry.caller_location {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{mode}` initializer cannot require a caller location"),
                    ));
                }
                let expected_params = usize::from(entry.is_zst_closure_receiver);
                if entry.params.is_some_and(|params| params != expected_params) {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{mode}` initializer function item must take zero arguments"),
                    ));
                }
            }
            let fn_name = entry
                .map(|e| e.name.as_str())
                .or_else(|| instance.and_then(|direct| cx.interns.str(direct.link_name)))
                .filter(|name| !name.is_empty())
                .ok_or_else(|| {
                    decline(
                        OpClass::Host,
                        format!("`{mode}` initializer function item has no item in this program"),
                    )
                })?
                .to_owned();
            let call_args = if entry.is_some_and(|e| e.is_zst_closure_receiver) {
                vec![jsast::undefined()]
            } else {
                Vec::new()
            };
            let call = jsast::call(jsast::id(fn_name.clone()), call_args);
            Ok((fn_name, call))
        }
        _ => Err(decline(
            OpClass::Host,
            format!("`{mode}` expects a zero-capture closure or function item initializer"),
        )),
    }
}

/// Lowers `rcgjs.host.init(init)` to a hoisted top-level `const $mires_init_<hash> = init_fn(...);`
/// and returns `$mires_init_<hash>` at the call site with zero runtime check.
fn lower_init(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let (fn_name, init_call) = resolve_zero_capture_init(cx, InitMode::Eager, args)?;
    let const_name = JsName::new(format!("$mires_init_{:016x}", fnv1a64(&fn_name)));
    cx.state
        .hoisted_consts
        .entry(const_name.clone())
        .or_insert(init_call);
    Ok(jsast::id(const_name.as_str()))
}

/// Lowers `rcgjs.host.once(init)` to a hoisted `{ i: 0, v: undefined }` cell and returns
/// `cell.i ? cell.v : (cell.v = init_fn(...), cell.i = 1, cell.v)`.
fn lower_once(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let (fn_name, init_call) = resolve_zero_capture_init(cx, InitMode::LazyOnce, args)?;
    let cell_name = JsName::new(format!("$mires_once_{:016x}", fnv1a64(&fn_name)));
    let cell_init = jsast::object(vec![
        ("i".to_owned(), jsast::num(0.0)),
        ("v".to_owned(), jsast::undefined()),
    ]);
    cx.state
        .hoisted_consts
        .entry(cell_name.clone())
        .or_insert(cell_init);
    let cell = || jsast::id(cell_name.as_str());
    Ok(jsast::cond(
        jsast::member(cell(), "i"),
        jsast::member(cell(), "v"),
        jsast::seq(vec![
            jsast::assign(jsast::AssignTarget::member(cell(), "v"), init_call),
            jsast::assign(jsast::AssignTarget::member(cell(), "i"), jsast::num(1.0)),
            jsast::member(cell(), "v"),
        ]),
    ))
}

/// Walks up to `MAX_CONST_STR_HOPS` `Copy`/`Move` hops to recover a static string constant.
pub(super) fn const_str_arg<'a>(cx: &JsCx<'a>, value: ValueId) -> Option<&'a str> {
    let mut cur = value;
    for _ in 0..MAX_CONST_STR_HOPS {
        let def = cx.def_of(cur)?;
        match &def.kind {
            OpKind::Const(ConstTree::Str(id)) => return cx.interns.str(*id),
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let ConstTree::Str(id) = inner.as_ref() {
                    return cx.interns.str(*id);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            _ => return None,
        }
    }
    None
}

/// Normalizes a static chunk name into a relative ESM module specifier using `ext` (`"mjs"`/`"js"`).
fn normalize_chunk_specifier(chunk_name: &str, ext: &str) -> String {
    let prefix = if chunk_name.starts_with("./") || chunk_name.starts_with("../") {
        ""
    } else {
        "./"
    };
    if chunk_name.ends_with(".mjs") || chunk_name.ends_with(".js") {
        format!("{prefix}{chunk_name}")
    } else {
        format!("{prefix}{chunk_name}.{ext}")
    }
}

/// Converts a dynamic Rust `&str` argument into a host UTF-16 JavaScript string across `utf16`,
/// `bytes`, and selective fat-slice `&str` modes.
fn host_str_argument(cx: &JsCx<'_>, arg: ValueId, value: Expr) -> Res<Expr> {
    let Some(mode) = cx.str_host_mode() else {
        return Ok(value);
    };
    if mode == crate::lower::bstr::StrHostMode::Bytes && cx.is_known_ascii(arg) {
        return Ok(value);
    }
    let carrier = cx
        .func
        .values
        .get(arg)
        .map(|v| v.carrier)
        .unwrap_or(Carrier::Baseline);
    if carrier == Carrier::HostString {
        return Ok(crate::lower::bstr::host_out_for(value, mode));
    }
    let ty = cx.ty_of(arg)?;
    crate::lower::bstr::host_convert_carrier_for(
        cx.table,
        cx.interns,
        ty,
        carrier,
        value,
        crate::lower::bstr::Crossing::Out,
        mode,
    )
    .map_err(|why| {
        decline(
            OpClass::Host,
            format!("cannot convert `str` chunk name at the host boundary: {why}"),
        )
    })
}

/// Lowers `rcgjs.host.importchunk(chunk_name)` to `import("./<chunk>.<ext>")` for constant chunk
/// names or `import("./" + name + ".<ext>")` for dynamic chunk names.
fn lower_import_chunk(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [name_arg] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.importchunk` takes one chunk name argument",
        ));
    };
    let ext = cx.opts.chunk_ext().js_ext();
    if let Some(chunk_name) = const_str_arg(cx, *name_arg) {
        if chunk_name.is_empty() {
            return Err(decline(
                OpClass::Host,
                "`rcgjs.host.importchunk` chunk name must not be empty",
            ));
        }
        let specifier = normalize_chunk_specifier(chunk_name, ext);
        return Ok(jsast::call(
            jsast::id("import"),
            vec![jsast::string(specifier)],
        ));
    }
    let expr = cx.expr_of(*name_arg)?;
    let js_name = host_str_argument(cx, *name_arg, expr)?;
    let specifier = jsast::binary(
        BinOp::Add,
        jsast::binary(BinOp::Add, jsast::string("./"), js_name),
        jsast::string(format!(".{ext}")),
    );
    Ok(jsast::call(jsast::id("import"), vec![specifier]))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RBlockId, RTerm};
    use mires_jsast::jsast;
    use rcgjs_object::jir::interns::{Interns, SigId};
    use rcgjs_object::jir::origin::CallerLocation;
    use rcgjs_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, DirectItemRef, HostPayload,
        InlineHint, ItemId, Signature, TypeId,
    };
    use rcgjs_object::jir::summary::ItemSummary;
    use rcgjs_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use rcgjs_object::opts::{ChunkExt, EsmConfig, LinkOpts, ModuleConfig, Opts, StrRepr};
    use test_node::Node;

    use super::*;
    use crate::lower::js::host::{intercepts, lower_call, ItemEntry, ItemIndex};
    use crate::lower::js::ProgramPlans;
    use crate::lower::plan::{Plan, NO_ORIGIN};

    const UNIT: TypeId = TypeId(1);
    const JS_VAL: TypeId = TypeId(2);
    const I32: TypeId = TypeId(3);
    const STR_TY: TypeId = TypeId(4);
    const REF_STR: TypeId = TypeId(5);
    const CLOSURE_EMPTY: TypeId = TypeId(10);
    const CLOSURE_ZST_CAP: TypeId = TypeId(11);
    const CLOSURE_CAP_I32: TypeId = TypeId(12);
    const FN_DEF_DIRECT: TypeId = TypeId(13);
    const FN_DEF_FALLBACK: TypeId = TypeId(14);
    const FN_DEF_TRACK_CALLER: TypeId = TypeId(15);

    fn def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: n,
        }
    }

    fn item_id(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: u128::from(n),
        }
    }

    fn make_desc(id: TypeId, kind: TypeKind, zst: bool, is_indirect: bool) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: if zst {
                LayoutFacts::zst()
            } else {
                LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
            },
            js: JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn empty_summary() -> ItemSummary {
        ItemSummary::synthetic_available(rcgjs_object::item::JsName::from("caller_fn"), None)
    }

    fn item_entry(name: &str, params: usize, caller_location: bool) -> ItemEntry {
        ItemEntry {
            name: name.to_owned(),
            params: Some(params),
            result: Some(JS_VAL),
            arguments: Vec::new(),
            caller_location,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        }
    }

    fn build_interns() -> (Interns, ItemIndex) {
        let mut interns = Interns::default();
        let fn_direct_link = interns.intern_str("init_fn_direct");
        let fn_fallback_link = interns.intern_str("init_fn_fallback");
        let fn_tc_link = interns.intern_str("init_fn_track_caller");

        interns.intern_type(make_desc(UNIT, TypeKind::Tuple(Vec::new()), true, false));
        interns.intern_type(make_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(make_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(make_desc(STR_TY, TypeKind::Str, false, true));
        interns.intern_type(make_desc(
            REF_STR,
            TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            false,
            false,
        ));
        interns.intern_type(make_desc(
            CLOSURE_EMPTY,
            TypeKind::Closure {
                def: def(10),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(make_desc(
            CLOSURE_ZST_CAP,
            TypeKind::Closure {
                def: def(11),
                upvars: vec![UNIT],
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(make_desc(
            CLOSURE_CAP_I32,
            TypeKind::Closure {
                def: def(12),
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            false,
            true,
        ));
        interns.intern_type(make_desc(
            FN_DEF_DIRECT,
            TypeKind::FnDef {
                def: def(13),
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: item_id(13),
                    link_name: fn_direct_link,
                }),
            },
            true,
            false,
        ));
        interns.intern_type(make_desc(
            FN_DEF_FALLBACK,
            TypeKind::FnDef {
                def: def(14),
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: item_id(14),
                    link_name: fn_fallback_link,
                }),
            },
            true,
            false,
        ));
        interns.intern_type(make_desc(
            FN_DEF_TRACK_CALLER,
            TypeKind::FnDef {
                def: def(15),
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: item_id(15),
                    link_name: fn_tc_link,
                }),
            },
            true,
            false,
        ));

        let mut items = ItemIndex::new();
        items.insert(item_id(10), item_entry("make_singleton_closure", 1, false));
        items.insert(item_id(11), item_entry("make_zst_cap_closure", 1, false));
        items.insert(item_id(12), item_entry("make_bad_cap_closure", 1, false));
        items.insert(item_id(13), item_entry("make_singleton_fn", 0, false));
        items.insert(item_id(15), item_entry("make_tc_fn", 1, true));
        (interns, items)
    }

    fn lower_marker_with_param(
        interns: &mut Interns,
        items: &ItemIndex,
        marker: &str,
        arg_ty: TypeId,
        opts: &Opts,
        fat_str: bool,
    ) -> Res<(String, BTreeMap<JsName, String>)> {
        let section = interns.intern_str(&format!("rcgjs.host.{marker}"));
        let link = interns.intern_str("module_ops_marker");
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![arg_ty],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item_id(500), sig);
        let p0 = b.param(arg_ty, NO_ORIGIN);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: item_id(501),
                    link_name: link,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(501),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)].all_ops().next().expect("call op");
        let mut plan = Plan::default();
        plan.names.insert(p0, "arg0".to_owned());
        let summary = empty_summary();
        let mut cx = JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            interns,
            opts,
            &summary,
            ProgramPlans {
                items,
                str_repr: crate::lower::StrWireRepr::from_opts_and_fat(opts, fat_str),
                ..ProgramPlans::default()
            },
        );
        assert!(intercepts(&cx, op), "marker `{marker}` must intercept");
        let expr = lower_call(&mut cx, op)?;
        let hoisted = cx
            .state
            .hoisted_consts
            .iter()
            .map(|(k, v)| (k.clone(), jsast::expr_to_string(v)))
            .collect();
        Ok((jsast::expr_to_string(&expr), hoisted))
    }

    fn lower_const_import_chunk(
        interns: &mut Interns,
        chunk_name: &str,
        via_reference: bool,
        via_copy_move: bool,
        opts: &Opts,
    ) -> Res<String> {
        let section = interns.intern_str("rcgjs.host.importchunk");
        let link = interns.intern_str("host_import_chunk");
        let str_id = interns.intern_str(chunk_name);
        let sig = Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item_id(600), sig);
        let tree = if via_reference {
            ConstTree::Reference(Box::new(ConstTree::Str(str_id)))
        } else {
            ConstTree::Str(str_id)
        };
        let mut arg = b.op(FuncBuilder::ENTRY, OpKind::Const(tree), REF_STR, NO_ORIGIN);
        if via_copy_move {
            arg = b.op(FuncBuilder::ENTRY, OpKind::Copy(arg), REF_STR, NO_ORIGIN);
            arg = b.op(FuncBuilder::ENTRY, OpKind::Move(arg), REF_STR, NO_ORIGIN);
        }
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: item_id(601),
                    link_name: link,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(601),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)]
            .all_ops()
            .next_back()
            .expect("importchunk call op");
        let plan = Plan::default();
        let summary = empty_summary();
        let items = ItemIndex::new();
        let mut cx = JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            interns,
            opts,
            &summary,
            ProgramPlans {
                items: &items,
                ..ProgramPlans::for_opts(opts)
            },
        );
        assert!(intercepts(&cx, op));
        let expr = lower_call(&mut cx, op)?;
        Ok(jsast::expr_to_string(&expr))
    }

    #[test]
    fn is_marker_matches_exact_module_ops_names() {
        assert!(is_marker("init"));
        assert!(is_marker("once"));
        assert!(is_marker("importchunk"));
        assert!(!is_marker("boxnew"));
        assert!(!is_marker("invoke"));
        assert!(!is_marker("import"));
    }

    #[test]
    fn init_and_once_lower_for_zero_capture_closure_zst_closure_and_fn_def() {
        let (mut interns, items) = build_interns();
        let opts = Opts::default();

        // 1. `init` with zero-capture closure
        let expected_cl_init = format!("$mires_init_{:016x}", fnv1a64("make_singleton_closure"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", CLOSURE_EMPTY, &opts, false)
                .unwrap();
        assert_eq!(expr, expected_cl_init);
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_cl_init))
                .map(String::as_str),
            Some("make_singleton_closure(undefined)")
        );

        // 2. `init` with ZST-capturing closure
        let expected_zst_init = format!("$mires_init_{:016x}", fnv1a64("make_zst_cap_closure"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", CLOSURE_ZST_CAP, &opts, false)
                .unwrap();
        assert_eq!(expr, expected_zst_init);
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_zst_init))
                .map(String::as_str),
            Some("make_zst_cap_closure(undefined)")
        );

        // 3. `init` with `FnDef` (resolved in `ItemIndex` and fallback via `DirectItemRef`)
        let expected_fn_init = format!("$mires_init_{:016x}", fnv1a64("make_singleton_fn"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", FN_DEF_DIRECT, &opts, false)
                .unwrap();
        assert_eq!(expr, expected_fn_init);
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_fn_init))
                .map(String::as_str),
            Some("make_singleton_fn()")
        );

        let expected_fb_init = format!("$mires_init_{:016x}", fnv1a64("init_fn_fallback"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", FN_DEF_FALLBACK, &opts, false)
                .unwrap();
        assert_eq!(expr, expected_fb_init);
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_fb_init))
                .map(String::as_str),
            Some("init_fn_fallback()")
        );

        // 4. `once` with closure and `FnDef`
        let expected_cl_once = format!("$mires_once_{:016x}", fnv1a64("make_singleton_closure"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "once", CLOSURE_EMPTY, &opts, false)
                .unwrap();
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_cl_once.clone()))
                .map(String::as_str),
            Some("{ i: 0, v: undefined }")
        );
        assert_eq!(
            expr,
            format!(
                "{expected_cl_once}.i ? {expected_cl_once}.v : \
                 ({expected_cl_once}.v = make_singleton_closure(undefined), \
                 {expected_cl_once}.i = 1, {expected_cl_once}.v)"
            )
        );

        let expected_fn_once = format!("$mires_once_{:016x}", fnv1a64("make_singleton_fn"));
        let (expr, hoisted) =
            lower_marker_with_param(&mut interns, &items, "once", FN_DEF_DIRECT, &opts, false)
                .unwrap();
        assert_eq!(
            hoisted
                .get(&JsName::new(expected_fn_once.clone()))
                .map(String::as_str),
            Some("{ i: 0, v: undefined }")
        );
        assert_eq!(
            expr,
            format!(
                "{expected_fn_once}.i ? {expected_fn_once}.v : \
                 ({expected_fn_once}.v = make_singleton_fn(), \
                 {expected_fn_once}.i = 1, {expected_fn_once}.v)"
            )
        );
    }

    #[test]
    fn init_and_once_decline_capturing_non_callable_track_caller_and_missing_items() {
        let (mut interns, items) = build_interns();
        let opts = Opts::default();

        let err =
            lower_marker_with_param(&mut interns, &items, "init", CLOSURE_CAP_I32, &opts, false)
                .expect_err("capturing closure must decline");
        assert!(err.to_string().contains("capture"), "{err}");

        let err = lower_marker_with_param(&mut interns, &items, "once", I32, &opts, false)
            .expect_err("non-callable must decline");
        assert!(
            err.to_string().contains("closure or function item"),
            "{err}"
        );

        let err = lower_marker_with_param(
            &mut interns,
            &items,
            "init",
            FN_DEF_TRACK_CALLER,
            &opts,
            false,
        )
        .expect_err("#[track_caller] initializer must decline");
        assert!(err.to_string().contains("caller location"), "{err}");

        let empty_items = ItemIndex::new();
        let err = lower_marker_with_param(
            &mut interns,
            &empty_items,
            "once",
            CLOSURE_EMPTY,
            &opts,
            false,
        )
        .expect_err("missing closure item must decline");
        assert!(err.to_string().contains("no item"), "{err}");
    }

    #[test]
    fn import_chunk_lowers_static_and_dynamic_specifiers_across_chunk_exts_and_str_modes() {
        let (mut interns, items) = build_interns();
        let opts_mjs = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig {
                chunk_ext: ChunkExt::Mjs,
                ..EsmConfig::default()
            }),
            str_repr: StrRepr::Utf16,
            ..LinkOpts::default()
        });
        let opts_js = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig {
                chunk_ext: ChunkExt::Js,
                ..EsmConfig::default()
            }),
            str_repr: StrRepr::Bytes,
            ..LinkOpts::default()
        });

        assert_eq!(
            lower_const_import_chunk(&mut interns, "counter", false, false, &opts_mjs).unwrap(),
            "import(\"./counter.mjs\")"
        );
        assert_eq!(
            lower_const_import_chunk(&mut interns, "counter", false, true, &opts_js).unwrap(),
            "import(\"./counter.js\")"
        );
        assert_eq!(
            lower_const_import_chunk(&mut interns, "./counter", true, true, &opts_mjs).unwrap(),
            "import(\"./counter.mjs\")"
        );
        assert_eq!(
            lower_const_import_chunk(&mut interns, "../shared", false, false, &opts_mjs).unwrap(),
            "import(\"../shared.mjs\")"
        );
        assert_eq!(
            lower_const_import_chunk(&mut interns, "counter.mjs", false, false, &opts_js).unwrap(),
            "import(\"./counter.mjs\")"
        );
        assert_eq!(
            lower_const_import_chunk(&mut interns, "./counter.js", false, false, &opts_mjs)
                .unwrap(),
            "import(\"./counter.js\")"
        );
        assert!(
            lower_const_import_chunk(&mut interns, "", false, false, &opts_mjs).is_err(),
            "empty chunk name must decline"
        );

        // Dynamic `&str` under UTF-16, bytes, and fat-slice modes.
        let (dyn_utf16, _) = lower_marker_with_param(
            &mut interns,
            &items,
            "importchunk",
            REF_STR,
            &opts_mjs,
            false,
        )
        .unwrap();
        assert_eq!(dyn_utf16, "import(\"./\" + arg0 + \".mjs\")");

        let (dyn_bytes, _) = lower_marker_with_param(
            &mut interns,
            &items,
            "importchunk",
            REF_STR,
            &opts_js,
            false,
        )
        .unwrap();
        assert_eq!(dyn_bytes, "import(\"./\" + __rt.bstr_out(arg0) + \".js\")");

        let (dyn_fat, _) = lower_marker_with_param(
            &mut interns,
            &items,
            "importchunk",
            REF_STR,
            &opts_mjs,
            true,
        )
        .unwrap();
        assert_eq!(dyn_fat, "import(\"./\" + __rt.fstr_out(arg0) + \".mjs\")");
    }

    #[test]
    fn lowered_init_and_once_semantics_execute_in_node() {
        let (mut interns, items) = build_interns();
        let opts = Opts::default();

        let (init_cl_expr, init_cl_hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", CLOSURE_EMPTY, &opts, false)
                .unwrap();
        let (init_fn_expr, init_fn_hoisted) =
            lower_marker_with_param(&mut interns, &items, "init", FN_DEF_DIRECT, &opts, false)
                .unwrap();
        let (once_obj_expr, once_obj_hoisted) =
            lower_marker_with_param(&mut interns, &items, "once", CLOSURE_EMPTY, &opts, false)
                .unwrap();
        let (once_undef_expr, once_undef_hoisted) =
            lower_marker_with_param(&mut interns, &items, "once", CLOSURE_ZST_CAP, &opts, false)
                .unwrap();
        let (once_throw_expr, once_throw_hoisted) =
            lower_marker_with_param(&mut interns, &items, "once", FN_DEF_DIRECT, &opts, false)
                .unwrap();

        let mut const_decls = String::new();
        for (name, init) in init_cl_hoisted
            .into_iter()
            .chain(init_fn_hoisted)
            .chain(once_obj_hoisted)
            .chain(once_undef_hoisted)
            .chain(once_throw_hoisted)
        {
            const_decls.push_str(&format!("const {name} = {init};\n"));
        }

        let script = format!(
            r#"
function assert(cond, msg) {{ if (!cond) throw new Error("assert failed: " + msg); }}

let closureCalls = 0;
let fnCalls = 0;
let undefCalls = 0;
let throwAttempts = 0;

function make_singleton_closure(env) {{
  assert(env === undefined, "closure receives undefined env");
  closureCalls += 1;
  return {{ kind: "obj", n: closureCalls }};
}}

function make_zst_cap_closure(env) {{
  assert(env === undefined, "zst closure receives undefined env");
  undefCalls += 1;
  return undefined;
}}

let fnShouldThrow = false;
function make_singleton_fn() {{
  fnCalls += 1;
  if (fnShouldThrow) {{
    throwAttempts += 1;
    if (throwAttempts === 1) {{
      throw new Error("boom on first try");
    }}
    return {{ recovered: true, attempt: throwAttempts }};
  }}
  return {{ kind: "fn", n: fnCalls }};
}}

{const_decls}

// 1. Eager `js_init` ran once at module load for both Closure and FnDef, and returns identical refs.
assert(closureCalls === 1, "init closure ran eagerly once at load");
assert(fnCalls === 1, "init fn ran eagerly once at load");
assert(undefCalls === 0, "once cell did not run eagerly at load");
const getInitCl = () => ({init_cl_expr});
const getInitFn = () => ({init_fn_expr});
assert(getInitCl() === getInitCl(), "init closure returns exact object identity");
assert(getInitFn() === getInitFn(), "init fn returns exact object identity");
assert(closureCalls === 1 && fnCalls === 1, "init never re-invokes");

// 2. Lazy `js_once` runs lazily on first call and preserves object identity.
const getOnceObj = () => ({once_obj_expr});
assert(closureCalls === 1, "once_obj still lazy before first call");
const o1 = getOnceObj();
const o2 = getOnceObj();
assert(closureCalls === 2, "once_obj ran exactly once");
assert(o1 === o2 && o1.n === 2, "once_obj returns cached object identity");

// 3. Lazy `js_once` caches `undefined` without re-invoking.
const getOnceUndef = () => ({once_undef_expr});
assert(getOnceUndef() === undefined, "first undefined result");
assert(getOnceUndef() === undefined, "second undefined result");
assert(undefCalls === 1, "once returning undefined must not re-invoke");

// 4. Lazy `js_once` does not poison cache when first call throws; second call retries and caches.
fnShouldThrow = true;
const getOnceThrow = () => ({once_throw_expr});
let caught = false;
try {{
  getOnceThrow();
}} catch (err) {{
  caught = err.message === "boom on first try";
}}
assert(caught, "first throwing once call propagates exception");
const r1 = getOnceThrow();
const r2 = getOnceThrow();
assert(r1 === r2 && r1.recovered === true && r1.attempt === 2, "second once call succeeds and caches");
assert(throwAttempts === 2, "once did not invoke a third time after recovery");

console.log("MODULE_OPS_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "MODULE_OPS_NODE_OK"
        );
    }

    #[test]
    fn lowered_import_chunk_loads_real_esm_module_in_node() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-module-ops-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let (mut interns, _) = build_interns();
        let opts_mjs = Opts::from_link(LinkOpts {
            module: ModuleConfig::Esm(EsmConfig {
                chunk_ext: ChunkExt::Mjs,
                ..EsmConfig::default()
            }),
            ..LinkOpts::default()
        });
        let import_expr =
            lower_const_import_chunk(&mut interns, "counter", false, false, &opts_mjs).unwrap();
        assert_eq!(import_expr, "import(\"./counter.mjs\")");

        fs::write(
            dir.join("counter.mjs"),
            "export function answer() { return 42; }\n",
        )
        .expect("write counter.mjs");
        let entry = dir.join("entry.mjs");
        fs::write(
            &entry,
            format!(
                "const mod = await {import_expr};\n\
                 if (mod.answer() !== 42) throw new Error('bad answer');\n\
                 console.log('IMPORT_CHUNK_NODE_OK');\n"
            ),
        )
        .expect("write entry.mjs");

        let out = Command::new("node").arg(&entry).output().expect("run node");
        let _ = fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "node import_chunk failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "IMPORT_CHUNK_NODE_OK"
        );
    }

    #[test]
    fn module_op_try_from_matches_is_module_op_and_round_trips() {
        for &intrinsic in HostIntrinsic::ALL {
            let parsed = ModuleOp::try_from(intrinsic);
            assert_eq!(
                parsed.is_ok(),
                intrinsic.is_module_op(),
                "ModuleOp::try_from({intrinsic:?}) diverged from HostIntrinsic::is_module_op"
            );
            match parsed {
                Ok(op) => assert_eq!(op.intrinsic(), intrinsic),
                Err(other) => assert_eq!(other, intrinsic),
            }
        }
    }
}
