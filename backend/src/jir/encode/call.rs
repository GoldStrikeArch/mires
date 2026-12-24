//! Call-site encoding: callee resolution, ABI argument splatting, marker section decoding,
//! host payloads, `#[track_caller]` locations, and drop glue.

use std::collections::BTreeSet;

use rustc_abi::Size;
use rustc_hir::def_id::DefId;
use rustc_middle::mir;
use rustc_middle::ty::{self, Instance, ScalarInt, Ty};
use rustc_span::{Span, Symbol};

use mires_marker_abi::block::PREFIX as BLOCK_PREFIX;
use mires_marker_abi::host::{HostIntrinsic, HOST_PREFIX, MAP_PREFIX};
use mires_object::ident::{is_plain_ident, sanitize_ident};
use mires_object::jir::decline::EncodeDecline;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::{CallerLocation, OriginKind, SourceFact, SourceFactId};
use mires_object::jir::semantic::{
    BasicBlock, BlockId, Call, CallSemantic, Callee, ConstTree, Constant, DirectItemRef, DropGlue,
    HostPayload, Operand, OperandKind, StandardOperation, Terminator, Unwind,
};

use super::mir::{block_id, unwind_action};
use super::origins::resolve_caller_location_span;
use super::FnEncoder;
use crate::cgu::CguCx;
use crate::descriptor::{Descriptor, Root, PREFIX as EXTERN_PREFIX};
use crate::item::{ItemKind, JsItem, JsName, Linkage, SynthesizedItem};
use crate::jir::types::{definition_id, type_name};
use crate::unwind_check::{is_sysroot_build, is_sysroot_crate};
use crate::value::typing_env;

/// Result of resolving a MIR call target's function type into a JIR-S [`Callee`].
struct ResolvedCallee<'tcx> {
    callee: Callee,
    tracks_caller: bool,
    instance: Option<Instance<'tcx>>,
}

/// A `#[js_extern(module = "...")]` import discovered while encoding a body, flushed into
/// [`CguCx`] once the enclosing item commits cleanly.
pub(super) struct PendingExternImport {
    name: JsName,
    head: String,
    source: String,
}

impl PendingExternImport {
    pub(super) fn intern_into(self, cgu: &mut CguCx<'_>) {
        let Self { name, head, source } = self;
        cgu.intern(name.clone(), || {
            JsItem::new_synthesized(
                name.clone(),
                ItemKind::Import,
                SynthesizedItem::ExternImport {
                    exported_name: head,
                    module: source.clone(),
                },
                BTreeSet::new(),
                Vec::new(),
                Linkage::fixed(name.clone()),
                source,
            )
        });
    }
}

/// Classification of a marker function's `#[link_section]` attribute, queried once per call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MarkerSection<'a> {
    Extern(&'a str),
    Block(&'a str),
    Host {
        section: &'a str,
        intrinsic: Option<HostIntrinsic>,
    },
    Map(&'a str),
    Other,
}

impl<'a> MarkerSection<'a> {
    pub(super) fn classify(section: Option<&'a str>) -> Self {
        let Some(section) = section else {
            return Self::Other;
        };
        if let Some(rest) = section.strip_prefix(EXTERN_PREFIX) {
            Self::Extern(rest)
        } else if let Some(rest) = section.strip_prefix(BLOCK_PREFIX) {
            Self::Block(rest)
        } else if let Some(rest) = section.strip_prefix(HOST_PREFIX) {
            Self::Host {
                section,
                intrinsic: HostIntrinsic::from_host_marker(rest),
            }
        } else if let Some(rest) = section.strip_prefix(MAP_PREFIX) {
            Self::Map(rest)
        } else {
            Self::Other
        }
    }
}

impl<'a, 'tcx> FnEncoder<'a, 'tcx> {
    /// A binding used as a function value executes its host operation, just like a direct call.
    /// Its Rust placeholder contributes no locals or panic edges to the host body.
    pub(super) fn host_function_body(
        &mut self,
        descriptor: &str,
    ) -> Result<Vec<BasicBlock>, EncodeDecline> {
        self.intern_extern_import(descriptor);
        let instance = self.instance;
        let function_ty = Ty::new_fn_def(
            self.tcx(),
            instance.def_id(),
            ty::Binder::dummy(instance.args),
        );
        let callee = self.callee(None, function_ty)?.callee;
        let arguments = self
            .mir
            .args_iter()
            .map(|local| self.operand(&mir::Operand::Copy(local.into())))
            .collect::<Result<Vec<_>, _>>()?;
        let origin = self.origin(
            OriginKind::Terminator,
            self.mir.basic_blocks[mir::START_BLOCK]
                .terminator
                .source_info,
            None,
        );
        self.core.origins.extend_terminators([origin, origin]);
        let call = Call {
            callee,
            semantic: CallSemantic::Host(HostPayload::Extern(
                self.core
                    .types
                    .interns_mut()
                    .intern_bytes(descriptor.as_bytes()),
            )),
            arguments,
            destination: self.place(mir::RETURN_PLACE.into())?,
            target: Some(BlockId(1)),
            unwind: Unwind::Unreachable,
            track_caller: CallerLocation::None,
        };
        Ok(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(call),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ])
    }

    pub(super) fn call(
        &mut self,
        func: &mir::Operand<'tcx>,
        args: &[rustc_span::Spanned<mir::Operand<'tcx>>],
        destination: mir::Place<'tcx>,
        target: Option<mir::BasicBlock>,
        unwind: mir::UnwindAction,
        source_info: mir::SourceInfo,
    ) -> Result<Call, EncodeDecline> {
        let tcx = self.tcx();
        let function_ty = self.monomorphize(func.ty(&self.mir.local_decls, tcx));
        let ResolvedCallee {
            callee,
            tracks_caller,
            instance: resolved,
        } = self.callee(Some(func), function_ty)?;
        if let Callee::Intrinsic { name, .. } = &callee {
            if self.core.types.interns().str(*name) == Some("const_eval_select") {
                if let Some(arg) = args.get(2) {
                    let runtime_ty = crate::value::peel_transparent(
                        tcx,
                        self.monomorphize(arg.node.ty(&self.mir.local_decls, tcx)),
                    );
                    if let ty::FnDef(def, fn_args) = runtime_ty.kind() {
                        if let Some(Ok(Some(inst))) = fn_args
                            .no_bound_vars()
                            .map(|a| Instance::try_resolve(tcx, typing_env(), def, a))
                        {
                            self.core
                                .extra_refs
                                .insert(self.core.types.namer.fn_name(inst));
                        }
                    }
                }
            }
        }
        let link_section = match function_ty.kind() {
            ty::FnDef(definition, _) => tcx.codegen_fn_attrs(definition).link_section,
            _ => None,
        };
        let marker = MarkerSection::classify(link_section.as_ref().map(Symbol::as_str));
        let semantic = if let Some(payload) = self.host_payload(function_ty, marker, args)? {
            CallSemantic::Host(payload)
        } else {
            self.call_semantic(function_ty, resolved)
        };
        let arguments = self.call_arguments(function_ty, args)?;
        // Resolve the caller location across any MIR-inlined `#[track_caller]` frames:
        // - `CallerLocation::Site(fact)` materializes that concrete call site (including when a
        //   non-`#[track_caller]` helper was MIR-inlined into a `#[track_caller]` body).
        // - `CallerLocation::Forward` explicitly marks a `#[track_caller]` callee that forwards
        //   the enclosing body's `$loc` parameter.
        // - `CallerLocation::NotTracked` explicitly marks a non-`#[track_caller]` callee inside
        //   a `#[track_caller]` body so link-time lowering never needs to guess its ABI from
        //   `ItemIndex`.
        // - `CallerLocation::None` is kept for non-`#[track_caller]` callers calling
        //   non-`#[track_caller]` callees and for un-inlined `caller_location` intrinsics
        //   forwarding `$loc`.
        let is_caller_location_intrinsic = matches!(
            &callee,
            Callee::Intrinsic { name, .. }
                if self.core.types.interns().str(*name) == Some("caller_location")
        );
        let track_caller = if tracks_caller {
            match resolve_caller_location_span(tcx, self.mir, self.instance, source_info) {
                Some(span) => CallerLocation::Site(self.caller_location_fact(span)?),
                None if is_caller_location_intrinsic => CallerLocation::None,
                None => CallerLocation::Forward,
            }
        } else if self.instance.def.requires_caller_location(tcx) && !is_caller_location_intrinsic {
            CallerLocation::NotTracked
        } else {
            CallerLocation::None
        };
        Ok(Call {
            callee,
            semantic,
            arguments,
            destination: self.place(destination)?,
            target: target.map(block_id),
            unwind: unwind_action(unwind),
            track_caller,
        })
    }

    /// The JavaScript argument list of a call: the MIR arguments in order, with a
    /// `"rust-call"` callee's trailing tuple already **splatted** into one argument per element.
    ///
    /// The splat happens here rather than in the consumer because the call site's ABI is a fact
    /// only rustc has: `Callee::Direct` names an item, and a closure body, an `FnOnce::call_once`
    /// shim and an ordinary function taking a one-element tuple are indistinguishable from the
    /// item alone. Splatting at encode time also puts the caller side in the convention the
    /// callee side is already encoded in — `AbiSignature::parameters` counts a spread argument
    /// as its arity — so a JIR-S call's arguments and its callee's parameters line up one to one.
    ///
    /// Each element is read as `Operand::Copy` of the pack's field (cloned when the element type
    /// needs cloning).
    fn call_arguments(
        &mut self,
        function_ty: Ty<'tcx>,
        args: &[rustc_span::Spanned<mir::Operand<'tcx>>],
    ) -> Result<Vec<Operand>, EncodeDecline> {
        let tcx = self.tcx();
        let is_rust_call = matches!(function_ty.kind(), ty::FnDef(..) | ty::FnPtr(..))
            && function_ty.fn_sig(tcx).abi() == rustc_abi::ExternAbi::RustCall;
        if !is_rust_call {
            return args
                .iter()
                .map(|argument| self.operand(&argument.node))
                .collect();
        }
        let Some((pack, rest)) = args.split_last() else {
            return Err(EncodeDecline::SpreadNotTuple);
        };
        let mut out = Vec::with_capacity(rest.len() + 1);
        for argument in rest {
            out.push(self.operand(&argument.node)?);
        }
        let pack_ty = self.monomorphize(pack.node.ty(&self.mir.local_decls, tcx));
        let ty::Tuple(elements) = pack_ty.kind() else {
            return Err(EncodeDecline::SpreadNotTuple);
        };
        if elements.is_empty() {
            return Ok(out);
        }
        let (mir::Operand::Copy(place) | mir::Operand::Move(place)) = pack.node else {
            // A **constant** pack has no place to project out of, so it is split by decoding it:
            // a tuple constant is an aggregate tree whose fields are the arguments.
            let decoded = self.operand(&pack.node)?;
            // A ZERO-SIZED pack has no memory either, so `ConstValue::ZeroSized` is the whole of
            // it and there is no tree to take fields out of. A tuple is zero-sized exactly when
            // every element is, so the spread is one zero-sized constant per element. This is the
            // shape `Result::and_then`'s closure takes — `((),)` — and it is what left
            // `fmt::builders::DebugTuple::{field,finish}` without a JIR body until v2 W10.
            if matches!(decoded.kind, OperandKind::Constant(Constant::ZeroSized)) {
                for element_ty in elements.iter() {
                    out.push(Operand {
                        ty: self.type_id(element_ty)?,
                        kind: OperandKind::Constant(Constant::ZeroSized),
                    });
                }
                return Ok(out);
            }
            let fields = match decoded.kind {
                OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(fields))) => fields,
                // A pack whose layout is ONE SCALAR is not memory either: const evaluation keeps
                // such a value in a register, so it arrives as its bits. A tuple is one scalar
                // when a single element is not zero-sized and that element is a scalar —
                // `(usize,)`, `(u32, ())` — which is what a closure called with one literal
                // argument passes once MIR optimization has folded the argument tuple
                // (MIRES-020). The bits are the tuple as memory would hold it, so they go back
                // into a scratch allocation laid out for the tuple, and the tuple is decoded from
                // there exactly as an in-memory pack is.
                OperandKind::Constant(Constant::Scalar { bits, width }) => {
                    let scratch = ScalarInt::try_from_uint(bits, Size::from_bytes(width.bytes()))
                        .and_then(|int| crate::const_raw::scratch_alloc(tcx, int, pack_ty))
                        .ok_or_else(|| EncodeDecline::ConstantNoLayout {
                            ty: type_name(pack_ty),
                        })?;
                    let ConstTree::Aggregate(fields) =
                        self.core.const_tree(&scratch, Size::ZERO, pack_ty, 0)?
                    else {
                        return Err(EncodeDecline::SpreadNotTuple);
                    };
                    fields
                }
                _ => return Err(EncodeDecline::SpreadNotTuple),
            };
            if fields.len() != elements.len() {
                return Err(EncodeDecline::SpreadNotTuple);
            }
            for (field, element_ty) in fields.into_iter().zip(elements.iter()) {
                out.push(Operand {
                    ty: self.type_id(element_ty)?,
                    kind: OperandKind::Constant(Constant::Memory(field)),
                });
            }
            return Ok(out);
        };
        for (index, element_ty) in elements.iter().enumerate() {
            let element = place.project_deeper(
                &[mir::PlaceElem::Field(
                    rustc_abi::FieldIdx::from_usize(index),
                    element_ty,
                )],
                tcx,
            );
            out.push(self.operand(&mir::Operand::Copy(element))?);
        }
        Ok(out)
    }

    /// Encodes the indirect callee operand for [`Callee::Indirect`].
    fn indirect_callee(
        &mut self,
        func: Option<&mir::Operand<'tcx>>,
        function_ty: Ty<'tcx>,
    ) -> Result<ResolvedCallee<'tcx>, EncodeDecline> {
        let signature = self.type_id(function_ty)?;
        let function = match func {
            Some(func) => self.operand(func)?,
            None => Operand {
                ty: signature,
                kind: OperandKind::Constant(Constant::ZeroSized),
            },
        };
        Ok(ResolvedCallee {
            callee: Callee::Indirect {
                function: Box::new(function),
                signature,
            },
            tracks_caller: false,
            instance: None,
        })
    }

    /// Resolves `function_ty` to its [`Callee`], caller-location tracking requirement, and
    /// concrete [`Instance`] when non-foreign and resolvable.
    fn callee(
        &mut self,
        func: Option<&mir::Operand<'tcx>>,
        function_ty: Ty<'tcx>,
    ) -> Result<ResolvedCallee<'tcx>, EncodeDecline> {
        let tcx = self.tcx();
        let ty::FnDef(definition, arguments) = function_ty.kind() else {
            return self.indirect_callee(func, function_ty);
        };
        if tcx.is_foreign_item(definition) {
            let symbol = tcx.symbol_name(Instance::mono(tcx, definition)).name;
            let abi = function_ty.fn_sig(tcx).abi();
            // A Rust-ABI foreign declaration is a Rust symbol some other crate defines (`core`'s
            // `panic_impl`); everything else lowers to the `__rt` runtime shim.
            let callee = if abi == rustc_abi::ExternAbi::Rust && is_plain_ident(symbol) {
                Callee::Foreign {
                    definition: definition_id(tcx, definition),
                    symbol: self.core.types.str(symbol),
                }
            } else {
                let sysroot = is_sysroot_build(tcx) || is_sysroot_crate(tcx, definition.krate);
                Callee::Runtime {
                    member: self.core.types.str(&sanitize_ident(symbol)),
                    sysroot,
                }
            };
            return Ok(ResolvedCallee {
                callee,
                tracks_caller: false,
                instance: None,
            });
        }
        let Some(arguments) = arguments.no_bound_vars() else {
            return self.indirect_callee(func, function_ty);
        };
        let instance = match Instance::try_resolve(tcx, typing_env(), definition, arguments) {
            Ok(Some(instance)) => instance,
            Ok(None) | Err(_) => return self.indirect_callee(func, function_ty),
        };
        let mut tracks_caller = instance.def.requires_caller_location(tcx);
        let callee = match instance.def {
            ty::InstanceKind::Intrinsic(def_id) => {
                let is_replaced = tcx.intrinsic(def_id).is_some_and(|intrinsic| {
                    intrinsic.must_be_overridden
                        || (!tcx.sess.opts.unstable_opts.force_intrinsic_fallback
                            && matches!(
                                intrinsic.name,
                                ty::Intrinsic::Rustc(sym_name)
                                    if tcx.sess.replaced_rustc_intrinsics.contains(&sym_name)
                            ))
                });
                let name = tcx.item_name(def_id);
                let fallback = if !is_replaced
                    && !mires_object::jir::semantic::intrinsic_never_uses_fallback(name.as_str())
                    && tcx.is_mir_available(def_id)
                {
                    let fallback = Instance::new_raw(def_id, instance.args);
                    Some(self.core.direct_item(fallback))
                } else {
                    None
                };
                let arguments: Vec<Ty<'tcx>> = instance
                    .args
                    .iter()
                    .filter_map(|argument| argument.as_type())
                    .collect();
                let types = arguments
                    .iter()
                    .map(|argument| self.type_id(*argument))
                    .collect::<Result<_, _>>()?;
                if name.as_str() == "caller_location" {
                    self.describe_caller_location_type()?;
                    tracks_caller = true;
                }
                // `type_name`'s *value* is a type's printed path, which no other lowering reads;
                // the descriptor carries one only where a body asks for it.
                if name.as_str() == "type_name" {
                    for argument in &arguments {
                        self.core.types.record_type_name(*argument)?;
                    }
                }
                let encoded_name = canonical_intrinsic_name(tcx, name.as_str(), &arguments);
                Callee::Intrinsic {
                    name: self.core.types.str(encoded_name),
                    types,
                    fallback,
                }
            }
            ty::InstanceKind::Virtual(_, slot) => Callee::Virtual {
                slot: slot as u32,
                receiver: self.type_id(instance.args.type_at(0))?,
            },
            ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, None)) => Callee::Nop,
            _ => Callee::Direct(self.core.direct_item(instance)),
        };
        Ok(ResolvedCallee {
            callee,
            tracks_caller,
            instance: Some(instance),
        })
    }

    /// Classifies a non-host call site's semantic category (`StandardOperation`, global
    /// allocator, raw parts, or ordinary). Host calls are encoded as `CallSemantic::Host(payload)`
    /// by the caller before reaching this helper.
    fn call_semantic(
        &self,
        function_ty: Ty<'tcx>,
        resolved: Option<Instance<'tcx>>,
    ) -> CallSemantic {
        let tcx = self.tcx();
        let ty::FnDef(definition, arguments) = function_ty.kind() else {
            return CallSemantic::Ordinary;
        };
        let Some(arguments) = arguments.no_bound_vars() else {
            return CallSemantic::Ordinary;
        };
        if let Some(instance) = resolved {
            if let Some(operation) =
                crate::jir::classify::standard_operation(tcx, instance.def_id(), instance.args)
            {
                return call_semantic_for_operation(operation);
            }
            if matches!(instance.def, ty::InstanceKind::Item(_)) {
                if let Some(operation) =
                    crate::jir::classify::str_op(tcx, instance.def_id(), instance.args)
                {
                    return CallSemantic::Standard(operation);
                }
            }
        }
        if resolved.is_none_or(|inst| inst.def_id() != definition || inst.args != arguments) {
            if let Some(operation) =
                crate::jir::classify::standard_operation(tcx, definition, arguments)
            {
                // Never fall back from a resolved concrete impl to a trait default method for
                // `PartialOrdLt`: e.g. `Reverse::lt` and custom user `PartialOrd::lt` impls
                // intentionally do not classify as `PartialOrdLt`.
                if !(operation == StandardOperation::PartialOrdLt && resolved.is_some()) {
                    return call_semantic_for_operation(operation);
                }
            }
        }
        if tcx.is_foreign_item(definition) {
            let symbol = tcx.symbol_name(Instance::mono(tcx, definition));
            if symbol.name == rustc_ast::expand::allocator::NO_ALLOC_SHIM_IS_UNSTABLE {
                return CallSemantic::Standard(StandardOperation::NoAllocShimMarker);
            }
            if matches!(
                symbol.name,
                "__rust_alloc"
                    | "__rust_alloc_zeroed"
                    | "__rust_dealloc"
                    | "__rust_realloc"
                    | "__rust_alloc_error_handler"
            ) {
                return CallSemantic::GlobalAllocator;
            }
        }
        let signature = function_ty.fn_sig(tcx).skip_binder();
        if signature
            .inputs_and_output
            .iter()
            .any(|ty| matches!(ty.kind(), ty::RawPtr(..)))
        {
            return CallSemantic::RawParts;
        }
        CallSemantic::Ordinary
    }

    /// The host-side payload of a call the lowering intercepts, decoded from the marker's
    /// `link_section` (see [`HostPayload`] for the convention).
    fn host_payload(
        &mut self,
        function_ty: Ty<'tcx>,
        marker: MarkerSection<'_>,
        args: &[rustc_span::Spanned<mir::Operand<'tcx>>],
    ) -> Result<Option<HostPayload>, EncodeDecline> {
        let tcx = self.tcx();
        let ty::FnDef(definition, _) = function_ty.kind() else {
            return Ok(None);
        };
        Ok(match marker {
            MarkerSection::Extern(descriptor) => {
                self.intern_extern_import(descriptor);
                Some(HostPayload::Extern(
                    self.core
                        .types
                        .interns_mut()
                        .intern_bytes(descriptor.as_bytes()),
                ))
            }
            MarkerSection::Block(block) => Some(HostPayload::Block(
                self.core.types.interns_mut().intern_bytes(block.as_bytes()),
            )),
            MarkerSection::Map(marker_name) => Some(HostPayload::Map {
                marker: self.core.types.str(marker_name),
            }),
            MarkerSection::Host { section, intrinsic } => {
                self.record_host_marker_refs(args);
                let helpers = intrinsic
                    .map(|intrinsic| self.marker_helpers(definition, intrinsic, args))
                    .unwrap_or_default();
                Some(HostPayload::Marker {
                    section: self.core.types.str(section),
                    def: definition_id(tcx, definition),
                    helpers,
                })
            }
            MarkerSection::Other => None,
        })
    }

    /// The sibling instances a marker's lowering calls, resolved at the marker's own generic
    /// argument.
    fn marker_helpers(
        &mut self,
        marker: DefId,
        intrinsic: HostIntrinsic,
        args: &[rustc_span::Spanned<mir::Operand<'tcx>>],
    ) -> Vec<(StrId, DirectItemRef)> {
        let (helper, argument) = match intrinsic {
            HostIntrinsic::Spawn => ("poll_once", 0),
            HostIntrinsic::FuturePromise => ("poll_result", 0),
            _ => return Vec::new(),
        };
        let Some(argument) = args.get(argument) else {
            return Vec::new();
        };
        let tcx = self.tcx();
        let ty = self.monomorphize(argument.node.ty(&self.mir.local_decls, tcx));
        let Some(item) = self.sibling_instance(marker, helper, ty) else {
            return Vec::new();
        };
        let name = self.core.types.str(helper);
        vec![(name, item)]
    }

    /// The instance of the item named `name` beside `sibling`, instantiated at `ty`.
    fn sibling_instance(
        &mut self,
        sibling: DefId,
        name: &str,
        ty: Ty<'tcx>,
    ) -> Option<DirectItemRef> {
        let tcx = self.tcx();
        let parent = tcx.parent(sibling);
        let helper = tcx
            .module_children(parent)
            .iter()
            .find(|child| child.ident.name.as_str() == name)
            .and_then(|child| child.res.opt_def_id())?;
        let arguments = tcx.mk_args(&[ty.into()]);
        let instance = Instance::try_resolve(tcx, typing_env(), helper, arguments)
            .ok()
            .flatten()?;
        self.core.types.queue_pending_instance(instance);
        Some(self.core.direct_item(instance))
    }

    /// The caller `Location` a `#[track_caller]` callee receives from this call site, recorded as
    /// a source fact: the outermost macro expansion, 1-based line, 0-based display column (the
    /// `Location` column is this plus one).
    pub(super) fn caller_location_fact(
        &mut self,
        span: Span,
    ) -> Result<SourceFactId, EncodeDecline> {
        let tcx = self.tcx();
        let topmost = span.ctxt().outer_expn().expansion_cause().unwrap_or(span);
        let caller = tcx.sess.source_map().lookup_char_pos(topmost.lo());
        let file = caller
            .file
            .name
            .prefer_remapped_unconditionally()
            .to_string();
        let file = self.core.types.str(&file);
        self.describe_caller_location_type()?;
        Ok(self
            .core
            .types
            .interns_mut()
            .intern_source_fact(SourceFact {
                file,
                line: caller.line as u32,
                col: caller.col_display as u32,
            }))
    }

    /// Preserve the type Phase C needs to materialize a caller location. It is hidden from MIR's
    /// declared locals, so every semantic operation that can synthesize one records it explicitly.
    pub(super) fn describe_caller_location_type(&mut self) -> Result<(), EncodeDecline> {
        let tcx = self.tcx();
        if tcx
            .lang_items()
            .get(rustc_attr_ir::LangItem::PanicLocation)
            .is_some()
        {
            self.type_id(tcx.caller_location_ty())?;
        }
        Ok(())
    }

    pub(super) fn drop_glue(&mut self, place: mir::Place<'tcx>) -> DropGlue {
        let tcx = self.tcx();
        let ty = self.monomorphize(place.ty(&self.mir.local_decls, tcx).ty);
        self.drop_glue_for_ty(ty)
    }

    fn drop_glue_for_ty(&mut self, ty: Ty<'tcx>) -> DropGlue {
        let tcx = self.tcx();
        let glue = Instance::resolve_drop_glue(tcx, ty);
        if let ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, None)) = glue.def {
            DropGlue::None
        } else if matches!(ty.kind(), ty::Dynamic(..)) {
            DropGlue::Dynamic
        } else {
            DropGlue::Direct(self.core.direct_item(glue))
        }
    }

    /// Queues an `ItemKind::Import` item for a `#[js_extern(module = "...")]` descriptor and
    /// records the binding in `extra_refs` so link-time reachability keeps the import alive.
    fn intern_extern_import(&mut self, raw: &str) {
        let Ok(descriptor) = Descriptor::decode(raw) else {
            return;
        };
        if descriptor.root() != Root::Module {
            return;
        }
        let Some(module) = descriptor.module() else {
            return;
        };
        let head = descriptor
            .segments()
            .first()
            .copied()
            .unwrap_or_default()
            .to_owned();
        let local = crate::naming::extern_import(module, &head);
        let js_name = JsName::new(local);
        self.core.pending_imports.push(PendingExternImport {
            name: js_name.clone(),
            head,
            source: module.to_owned(),
        });
        self.core.extra_refs.insert(js_name);
    }

    /// Records closure/fn bodies and drop glue referenced by `mires.host.*` markers (`callback*`,
    /// `try`, `spawn`, `futurepromise`, `task`, `settled`).
    fn record_host_marker_refs(&mut self, args: &[rustc_span::Spanned<mir::Operand<'tcx>>]) {
        let tcx = self.tcx();
        for arg in args {
            let arg_ty = self.monomorphize(arg.node.ty(&self.mir.local_decls, tcx));
            if arg_ty.needs_drop(tcx, typing_env()) {
                let glue = Instance::resolve_drop_glue(tcx, arg_ty);
                if !matches!(
                    glue.def,
                    ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, None))
                ) {
                    self.core
                        .extra_refs
                        .insert(self.core.types.namer.fn_name(glue));
                }
            }
            let peeled = crate::value::peel_transparent(tcx, arg_ty);
            match peeled.kind() {
                ty::Closure(def, cl_args) => {
                    let inst = Instance::new_raw(def, cl_args);
                    self.core
                        .extra_refs
                        .insert(self.core.types.namer.fn_name(inst));
                }
                ty::FnDef(def, fn_args) => {
                    if let Some(Ok(Some(inst))) = fn_args
                        .no_bound_vars()
                        .map(|a| Instance::try_resolve(tcx, typing_env(), def, a))
                    {
                        self.core
                            .extra_refs
                            .insert(self.core.types.namer.fn_name(inst));
                    }
                }
                _ => {}
            }
        }
    }
}

fn canonical_intrinsic_name<'a, 'tcx>(
    tcx: ty::TyCtxt<'tcx>,
    name: &'a str,
    type_args: &[Ty<'tcx>],
) -> &'a str {
    if name == "overflow_checks" && tcx.sess.overflow_checks() {
        return "overflow_checks_on";
    }
    if name == "abort_immediate" {
        return "abort";
    }
    if let Some(ty) = type_args.first() {
        if let ty::Float(float_ty) = ty.kind() {
            if let Some(suffixed) = canonical_float_intrinsic_name(name, float_ty) {
                return suffixed;
            }
        }
    }
    name
}

/// Normalizes Rust 1.102+ generic float intrinsics (`sqrt::<f32>`, `powf::<f64>`,
/// `round_ties_even::<f32>`, etc.) to the canonical suffixed JIR intrinsic names consumed by
/// `mires-link` and `mires-jsast`, keeping the JIR-S wire schema unchanged.
fn canonical_float_intrinsic_name(name: &str, float_ty: ty::FloatTy) -> Option<&'static str> {
    use ty::FloatTy::{F128, F16, F32, F64};
    Some(match (name, float_ty) {
        ("sqrt", F16) => "sqrtf16",
        ("sqrt", F32) => "sqrtf32",
        ("sqrt", F64) => "sqrtf64",
        ("sqrt", F128) => "sqrtf128",
        ("powi", F16) => "powif16",
        ("powi", F32) => "powif32",
        ("powi", F64) => "powif64",
        ("powi", F128) => "powif128",
        ("sin", F16) => "sinf16",
        ("sin", F32) => "sinf32",
        ("sin", F64) => "sinf64",
        ("sin", F128) => "sinf128",
        ("cos", F16) => "cosf16",
        ("cos", F32) => "cosf32",
        ("cos", F64) => "cosf64",
        ("cos", F128) => "cosf128",
        ("powf", F16) => "powf16",
        ("powf", F32) => "powf32",
        ("powf", F64) => "powf64",
        ("powf", F128) => "powf128",
        ("exp", F16) => "expf16",
        ("exp", F32) => "expf32",
        ("exp", F64) => "expf64",
        ("exp", F128) => "expf128",
        ("exp2", F16) => "exp2f16",
        ("exp2", F32) => "exp2f32",
        ("exp2", F64) => "exp2f64",
        ("exp2", F128) => "exp2f128",
        ("log", F16) => "logf16",
        ("log", F32) => "logf32",
        ("log", F64) => "logf64",
        ("log", F128) => "logf128",
        ("log10", F16) => "log10f16",
        ("log10", F32) => "log10f32",
        ("log10", F64) => "log10f64",
        ("log10", F128) => "log10f128",
        ("log2", F16) => "log2f16",
        ("log2", F32) => "log2f32",
        ("log2", F64) => "log2f64",
        ("log2", F128) => "log2f128",
        ("fma", F16) => "fmaf16",
        ("fma", F32) => "fmaf32",
        ("fma", F64) => "fmaf64",
        ("fma", F128) => "fmaf128",
        ("fmuladd", F16) => "fmuladdf16",
        ("fmuladd", F32) => "fmuladdf32",
        ("fmuladd", F64) => "fmuladdf64",
        ("fmuladd", F128) => "fmuladdf128",
        ("floor", F16) => "floorf16",
        ("floor", F32) => "floorf32",
        ("floor", F64) => "floorf64",
        ("floor", F128) => "floorf128",
        ("ceil", F16) => "ceilf16",
        ("ceil", F32) => "ceilf32",
        ("ceil", F64) => "ceilf64",
        ("ceil", F128) => "ceilf128",
        ("trunc", F16) => "truncf16",
        ("trunc", F32) => "truncf32",
        ("trunc", F64) => "truncf64",
        ("trunc", F128) => "truncf128",
        ("round", F16) => "roundf16",
        ("round", F32) => "roundf32",
        ("round", F64) => "roundf64",
        ("round", F128) => "roundf128",
        ("round_ties_even", F16) => "round_ties_even_f16",
        ("round_ties_even", F32) => "round_ties_even_f32",
        ("round_ties_even", F64) => "round_ties_even_f64",
        ("round_ties_even", F128) => "round_ties_even_f128",
        ("minimum", F16) => "minimumf16",
        ("minimum", F32) => "minimumf32",
        ("minimum", F64) => "minimumf64",
        ("minimum", F128) => "minimumf128",
        ("maximum", F16) => "maximumf16",
        ("maximum", F32) => "maximumf32",
        ("maximum", F64) => "maximumf64",
        ("maximum", F128) => "maximumf128",
        ("minimum_number_nsz", F16) => "minimum_number_nsz_f16",
        ("minimum_number_nsz", F32) => "minimum_number_nsz_f32",
        ("minimum_number_nsz", F64) => "minimum_number_nsz_f64",
        ("minimum_number_nsz", F128) => "minimum_number_nsz_f128",
        ("maximum_number_nsz", F16) => "maximum_number_nsz_f16",
        ("maximum_number_nsz", F32) => "maximum_number_nsz_f32",
        ("maximum_number_nsz", F64) => "maximum_number_nsz_f64",
        ("maximum_number_nsz", F128) => "maximum_number_nsz_f128",
        ("fabs", F16) => "fabsf16",
        ("fabs", F32) => "fabsf32",
        ("fabs", F64) => "fabsf64",
        ("fabs", F128) => "fabsf128",
        ("copysign", F16) => "copysignf16",
        ("copysign", F32) => "copysignf32",
        ("copysign", F64) => "copysignf64",
        ("copysign", F128) => "copysignf128",
        _ => return None,
    })
}

fn call_semantic_for_operation(operation: StandardOperation) -> CallSemantic {
    // Proven format sinks are inlined by the format kernel; keeping those calls Ordinary lets a
    // user function join a native String region without staging `format` itself.
    // Float `FromStr` bodies are replaced whole during lowering, not representation-planned.
    match operation {
        StandardOperation::FormatArgsToString
        | StandardOperation::FormatArgsNew
        | StandardOperation::FormatArgumentNewDisplay
        | StandardOperation::FormatArgumentNewLowerHex
        | StandardOperation::FormatArgumentNewUpperHex
        | StandardOperation::F64FromStr
        | StandardOperation::F32FromStr => CallSemantic::Ordinary,
        other => CallSemantic::Standard(other),
    }
}

#[cfg(test)]
mod tests {
    use super::canonical_float_intrinsic_name;
    use rustc_middle::ty::FloatTy;

    #[test]
    fn canonical_float_intrinsic_names_match_mires_link_spelling() {
        let cases = [
            ("sqrt", "sqrtf32", "sqrtf64"),
            ("powi", "powif32", "powif64"),
            ("sin", "sinf32", "sinf64"),
            ("cos", "cosf32", "cosf64"),
            ("powf", "powf32", "powf64"),
            ("exp", "expf32", "expf64"),
            ("exp2", "exp2f32", "exp2f64"),
            ("log", "logf32", "logf64"),
            ("log10", "log10f32", "log10f64"),
            ("log2", "log2f32", "log2f64"),
            ("fma", "fmaf32", "fmaf64"),
            ("fmuladd", "fmuladdf32", "fmuladdf64"),
            ("floor", "floorf32", "floorf64"),
            ("ceil", "ceilf32", "ceilf64"),
            ("trunc", "truncf32", "truncf64"),
            ("round", "roundf32", "roundf64"),
            (
                "round_ties_even",
                "round_ties_even_f32",
                "round_ties_even_f64",
            ),
            ("minimum", "minimumf32", "minimumf64"),
            ("maximum", "maximumf32", "maximumf64"),
            (
                "minimum_number_nsz",
                "minimum_number_nsz_f32",
                "minimum_number_nsz_f64",
            ),
            (
                "maximum_number_nsz",
                "maximum_number_nsz_f32",
                "maximum_number_nsz_f64",
            ),
            ("fabs", "fabsf32", "fabsf64"),
            ("copysign", "copysignf32", "copysignf64"),
        ];
        for (generic, expected_f32, expected_f64) in cases {
            assert_eq!(
                canonical_float_intrinsic_name(generic, FloatTy::F32),
                Some(expected_f32)
            );
            assert_eq!(
                canonical_float_intrinsic_name(generic, FloatTy::F64),
                Some(expected_f64)
            );
            assert!(canonical_float_intrinsic_name(generic, FloatTy::F16)
                .is_some_and(|s| s.ends_with("f16")));
            assert!(canonical_float_intrinsic_name(generic, FloatTy::F128)
                .is_some_and(|s| s.ends_with("f128")));
        }
        assert_eq!(
            canonical_float_intrinsic_name("fadd_fast", FloatTy::F32),
            None
        );
        assert_eq!(canonical_float_intrinsic_name("scalbn", FloatTy::F64), None);
    }
}
