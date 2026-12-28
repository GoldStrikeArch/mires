use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use mires_jsast::artifact::{
    ReactComponentRole, ReactRenderer, ReactRendererReason, REACT_REPORT_SCHEMA,
};
use mires_marker_abi::block::Block;
use mires_marker_abi::descriptor::{
    BindingRoot, Descriptor, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
    HostPayload, ItemId, Signature, Terminator, TypeId,
};
use mires_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
    JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind, StructCandidate,
    StructMeta, TransparentField, TypeDescriptor, TypeKind,
};

use crate::item::{
    AllocatorProvider, ItemKind, ItemMap, JsName, LinkItem, LinkJir, Linkage, OptimizationInfo,
};
use crate::jir::decline::Decline;
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, Func, FuncBuilder, OpKind, PreAbi, RBlockId, RCallee,
    RTerm, SwitchCase, ValueId, VerifiedFunc,
};
use crate::lower::js::host::{ItemEntry, ItemIndex};
use crate::opt::memo_slots::call_host_intrinsic;

use super::super::analysis::analyze_program;
use super::super::common::{build_defs_and_uses, const_u32_val, decode_extern_desc, synthetic_def};
use super::discover::is_plugins_arrlit_op;
use super::ir_util::{is_null_or_undef_val, peel_value, static_str_peeled, supported_hook_method};
use super::{
    run, run_with_report, BROWSER_ONLY_MARKER_PROP, DISPATCH_MARKER_PROP, PLUGINS_MARKER_STR,
    PLUGIN_ARRAY_LEN, PLUGIN_SLOT_BOOL_ATTR, PLUGIN_SLOT_CHILD, PLUGIN_SLOT_CTX,
    PLUGIN_SLOT_EXTRA_HOOKS, PLUGIN_SLOT_PORTAL, PLUGIN_SLOT_STYLE, PLUGIN_SLOT_SVG,
    PLUGIN_SLOT_TPL_PLUGIN, PLUGIN_SLOT_TPL_SPECS,
};

const O: OriginId = OriginId(0);
const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const U32: TypeId = TypeId(3);
const JS_VAL: TypeId = TypeId(4);
const STR_TY: TypeId = TypeId(5);
const REF_STR: TypeId = TypeId(6);

fn mk_id(hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: hash,
        },
        instantiation: 0,
    }
}

fn plain_js(id: TypeId, int: Option<IntFacts>) -> JsFacts {
    JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    }
}

fn transparent_u32_adt(id: TypeId, local_hash: u64, meta: StructMeta) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta,
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            peeled: U32,
            ..plain_js(U32, None)
        },
    }
}

fn build_base_interns() -> Interns {
    let mut interns = Interns::new();
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: plain_js(UNIT, None),
    });
    interns.intern_type(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::MIN),
        js: plain_js(BOOL, None),
    });
    interns.intern_type(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            width: IntWidth::W32,
            signed: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: plain_js(
            U32,
            Some(IntFacts {
                width: IntWidth::W32,
                signed: false,
            }),
        ),
    });
    interns.intern_type(transparent_u32_adt(JS_VAL, 50, StructMeta::default()));
    interns.intern_type(TypeDescriptor {
        id: STR_TY,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
        js: plain_js(STR_TY, None),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            pointee: STR_TY,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: plain_js(REF_STR, None),
    });
    interns
}

fn js_sig(arguments: Vec<TypeId>) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: u16::try_from(arguments.len()).unwrap(),
            ..AbiSignature::default()
        },
        arguments,
        result: JS_VAL,
    }
}

struct MiniFixture {
    interns: Interns,
    table: BTreeMap<JsName, LinkItem>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: BTreeSet<JsName>,
    items: ItemIndex,
    next_hash: u64,
    next_ty: u128,
    s_objlit: StrId,
    s_arrlit: StrId,
    s_propget: StrId,
    s_null: StrId,
    s_erase: StrId,
    s_read: StrId,
    s_once: StrId,
    s_callback1: StrId,
    s_typeof: StrId,
    s_type: StrId,
    s_key: StrId,
    s_ref: StrId,
    s_props: StrId,
    s_children: StrId,
    dispatch_id: ItemId,
    run_pure_id: ItemId,
    run_hybrid_id: ItemId,
    rt_id: ItemId,
    reg_raw_id: ItemId,
    plugins_id: ItemId,
}

impl MiniFixture {
    fn new(browser_dom_only: bool) -> Self {
        let mut interns = build_base_interns();
        let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
        let s_propget = interns.intern_str(HostIntrinsic::PropGet.section_name());
        let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
        let s_erase = interns.intern_str(HostIntrinsic::Erase.section_name());
        let s_read = interns.intern_str(HostIntrinsic::Read.section_name());
        let s_once = interns.intern_str(HostIntrinsic::Once.section_name());
        let s_callback1 = interns.intern_str(HostIntrinsic::Callback1.section_name());
        let s_typeof = interns.intern_str("$$typeof");
        let s_type = interns.intern_str("type");
        let s_key = interns.intern_str("key");
        let s_ref = interns.intern_str("ref");
        let s_props = interns.intern_str("props");
        let s_children = interns.intern_str("children");
        let mut fx = Self {
            interns,
            table: BTreeMap::new(),
            funcs: BTreeMap::new(),
            live: BTreeSet::new(),
            items: ItemIndex::new(),
            next_hash: 6000,
            next_ty: 600,
            s_objlit,
            s_arrlit,
            s_propget,
            s_null,
            s_erase,
            s_read,
            s_once,
            s_callback1,
            s_typeof,
            s_type,
            s_key,
            s_ref,
            s_props,
            s_children,
            dispatch_id: mk_id(9101),
            run_pure_id: mk_id(9102),
            run_hybrid_id: mk_id(9103),
            rt_id: mk_id(9104),
            reg_raw_id: mk_id(9105),
            plugins_id: mk_id(9106),
        };
        fx.install_runtime(browser_dom_only);
        fx
    }

    fn alloc_id(&mut self) -> ItemId {
        let h = self.next_hash;
        self.next_hash += 1;
        mk_id(h)
    }

    fn alloc_closure_ty(&mut self, item: ItemId) -> TypeId {
        let id = TypeId(self.next_ty);
        self.next_ty += 1;
        self.interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Closure {
                def: item.definition,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(id, None),
        });
        id
    }

    fn register_closure_item(&mut self, name: &str, ty: TypeId, def: DefinitionId) -> ItemId {
        let item = ItemId {
            definition: def,
            instantiation: ty.0,
        };
        self.items.insert(
            item,
            ItemEntry {
                name: name.to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
            },
        );
        item
    }

    fn intern_descriptor(&mut self, op: JsOp, name: &str) -> BytesId {
        let encoded = Descriptor {
            op,
            name: name.to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let body = encoded
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap();
        self.interns.intern_bytes(body.as_bytes())
    }

    fn extern_call_bytes(&mut self, module: &str, name: &str) -> BytesId {
        self.intern_descriptor(
            JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new(module).unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name,
        )
    }

    fn extern_method_bytes(&mut self, name: &str) -> BytesId {
        self.intern_descriptor(
            JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name,
        )
    }

    fn extern_get_module_bytes(&mut self, module: &str, name: &str) -> BytesId {
        self.intern_descriptor(
            JsOp::Get {
                root: MemberRoot::Module(ModuleSpecifier::new(module).unwrap()),
                return_kind: ReturnKind::Plain,
            },
            name,
        )
    }

    fn extern_global_call_bytes(&mut self, name: &str) -> BytesId {
        self.intern_descriptor(
            JsOp::Call {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name,
        )
    }

    fn block_bytes(&mut self, js: &str, slots: usize) -> BytesId {
        let encoded = Block {
            text: js.to_owned(),
            slots,
        }
        .encode();
        let body = encoded
            .strip_prefix(mires_marker_abi::block::PREFIX)
            .unwrap();
        self.interns.intern_bytes(body.as_bytes())
    }

    fn add_fn(&mut self, name: &str, id: ItemId, func: Func, refs: &[&str], exported: bool) {
        let verified = func
            .into_verified::<PreAbi>(&self.interns.types)
            .unwrap_or_else(|e| panic!("fixture fn `{name}` failed PreAbi verify: {e:?}"));
        let mut it_interns = self.interns.clone();
        let path_id = it_interns.intern_str("test.rs");
        let shared = Arc::new(it_interns);
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let linkage = if exported {
            Linkage::exported(JsName::from(name))
        } else {
            Linkage::internal()
        };
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        let item = LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::from(*r)).collect(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Unknown,
            synthesized: None,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), shared),
        };
        let js_name = JsName::from(name);
        self.table.insert(js_name.clone(), item);
        self.funcs.insert(js_name.clone(), Ok(verified));
        self.live.insert(js_name);
    }

    fn emit_marker(
        &self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        section: StrId,
        args: Vec<ValueId>,
        ret_ty: TypeId,
        salt: u64,
    ) -> ValueId {
        let def = synthetic_def(salt);
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: def,
                        instantiation: 0,
                    },
                    link_name: section,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def,
                    helpers: Vec::new(),
                }),
            },
            ret_ty,
            O,
        )
    }

    fn emit_extern_typed(
        b: &mut FuncBuilder,
        bb: RBlockId,
        bytes: BytesId,
        link_name: StrId,
        args: Vec<ValueId>,
        ret_ty: TypeId,
        salt: u64,
    ) -> ValueId {
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(salt),
                        instantiation: 0,
                    },
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
            },
            ret_ty,
            O,
        )
    }

    fn emit_extern(
        b: &mut FuncBuilder,
        bb: RBlockId,
        bytes: BytesId,
        link_name: StrId,
        args: Vec<ValueId>,
        salt: u64,
    ) -> ValueId {
        Self::emit_extern_typed(b, bb, bytes, link_name, args, JS_VAL, salt)
    }

    fn emit_direct(
        &self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        item: ItemId,
        link_name: StrId,
        args: Vec<ValueId>,
    ) -> ValueId {
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        )
    }

    fn emit_react_el_objlit(
        &self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        type_val: ValueId,
        props: ValueId,
        key_ref: (Option<ValueId>, Option<ValueId>),
        salt_base: u64,
    ) -> ValueId {
        let (key_val, ref_val) = key_ref;
        let null_v = self.emit_marker(b, bb, self.s_null, vec![], JS_VAL, salt_base);
        let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(self.s_typeof)), REF_STR, O);
        let k_type = b.op(bb, OpKind::Const(ConstTree::Str(self.s_type)), REF_STR, O);
        let k_key = b.op(bb, OpKind::Const(ConstTree::Str(self.s_key)), REF_STR, O);
        let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(self.s_ref)), REF_STR, O);
        let k_props = b.op(bb, OpKind::Const(ConstTree::Str(self.s_props)), REF_STR, O);
        self.emit_marker(
            b,
            bb,
            self.s_objlit,
            vec![
                k_typeof,
                null_v,
                k_type,
                type_val,
                k_key,
                key_val.unwrap_or(null_v),
                k_ref,
                ref_val.unwrap_or(null_v),
                k_props,
                props,
            ],
            JS_VAL,
            salt_base + 1,
        )
    }

    fn emit_host_el(
        &mut self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        tag: &str,
        children: Option<ValueId>,
    ) -> ValueId {
        let s_tag = self.interns.intern_str(tag);
        let tag_str = b.op(bb, OpKind::Const(ConstTree::Str(s_tag)), REF_STR, O);
        let erased_tag = self.emit_marker(b, bb, self.s_erase, vec![tag_str], JS_VAL, 801);
        let props = if let Some(ch) = children {
            let k_ch = b.op(
                bb,
                OpKind::Const(ConstTree::Str(self.s_children)),
                REF_STR,
                O,
            );
            self.emit_marker(b, bb, self.s_objlit, vec![k_ch, ch], JS_VAL, 802)
        } else {
            self.emit_marker(b, bb, self.s_objlit, vec![], JS_VAL, 803)
        };
        self.emit_react_el_objlit(b, bb, erased_tag, props, (None, None), 804)
    }

    fn emit_comp_el(&self, b: &mut FuncBuilder, bb: RBlockId, comp: ValueId) -> ValueId {
        let props = self.emit_marker(b, bb, self.s_objlit, vec![], JS_VAL, 806);
        self.emit_react_el_objlit(b, bb, comp, props, (None, None), 807)
    }

    fn emit_host_el_custom(
        &mut self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        tag_val: ValueId,
        props: ValueId,
        ref_val: Option<ValueId>,
    ) -> ValueId {
        self.emit_react_el_objlit(b, bb, tag_val, props, (None, ref_val), 804)
    }

    fn emit_keyed_host_el(
        &mut self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        tag: &str,
        props: ValueId,
        key_val: Option<ValueId>,
    ) -> ValueId {
        let s_tag = self.interns.intern_str(tag);
        let tag_str = b.op(bb, OpKind::Const(ConstTree::Str(s_tag)), REF_STR, O);
        let erased_tag = self.emit_marker(b, bb, self.s_erase, vec![tag_str], JS_VAL, 901);
        self.emit_react_el_objlit(b, bb, erased_tag, props, (key_val, None), 902)
    }

    fn add_forwarding_cb_closure(
        &mut self,
        cb_name: &str,
        body_name: &str,
        body_id: ItemId,
    ) -> TypeId {
        let s_body = self.interns.intern_str(body_name);
        let cb_seed = self.alloc_id();
        let cb_ty = self.alloc_closure_ty(cb_seed);
        let cb_id = self.register_closure_item(cb_name, cb_ty, cb_seed.definition);
        let mut b = FuncBuilder::new(cb_id, js_sig(vec![cb_ty, JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(cb_ty, O);
        let raw_props = b.param(JS_VAL, O);
        let res = self.emit_direct(&mut b, e, body_id, s_body, vec![raw_props]);
        b.terminate(e, RTerm::Return(Some(res)));
        let f = b.finish();
        self.add_fn(cb_name, cb_id, f, &[body_name], false);
        cb_ty
    }

    fn install_runtime(&mut self, browser_dom_only: bool) {
        let s_rt = self.interns.intern_str("rt_singleton");
        let s_pure = self.interns.intern_str("rt_run_pure");
        let s_hybrid = self.interns.intern_str("rt_run_hybrid");
        let s_call = self.interns.intern_str("call");
        let s_dispatch_marker = self.interns.intern_str(DISPATCH_MARKER_PROP);
        let s_browser_marker = self.interns.intern_str(BROWSER_ONLY_MARKER_PROP);
        let b_call = self.extern_method_bytes("call");
        let b_reg_block = self.block_bytes(
            "((fn,name,id)=>{fn.displayName=name;globalThis.__miresRefreshRegister(fn,id);return fn})",
            3,
        );

        {
            let mut b = FuncBuilder::new(self.rt_id, js_sig(vec![]));
            let e = FuncBuilder::ENTRY;
            let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 810);
            b.terminate(e, RTerm::Return(Some(obj)));
            self.add_fn("rt_singleton", self.rt_id, b.finish(), &[], false);
        }

        for (name, id) in [
            ("rt_run_pure", self.run_pure_id),
            ("rt_run_hybrid", self.run_hybrid_id),
        ] {
            let mut b = FuncBuilder::new(id, js_sig(vec![JS_VAL, JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(JS_VAL, O);
            let _p1 = b.param(JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(p0)));
            self.add_fn(name, id, b.finish(), &[], false);
        }

        {
            let mut b = FuncBuilder::new(self.dispatch_id, js_sig(vec![JS_VAL, JS_VAL, U32]));
            let e = FuncBuilder::ENTRY;
            let raw_props = b.param(JS_VAL, O);
            let render_fn = b.param(JS_VAL, O);
            let mode = b.param(U32, O);
            let b1 = b.block();
            let b2 = b.block();
            let b3 = b.block();
            let bdef = b.block();
            let mut cases = vec![
                SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: b1,
                        args: vec![],
                    },
                },
                SwitchCase {
                    value: 2,
                    target: BlockTarget {
                        block: b2,
                        args: vec![],
                    },
                },
                SwitchCase {
                    value: 3,
                    target: BlockTarget {
                        block: b3,
                        args: vec![],
                    },
                },
            ];
            if browser_dom_only {
                let b4 = b.block();
                cases.push(SwitchCase {
                    value: 4,
                    target: BlockTarget {
                        block: b4,
                        args: vec![],
                    },
                });
                let rt4 = self.emit_direct(&mut b, b4, self.rt_id, s_rt, vec![]);
                let k4 = b.op(
                    b4,
                    OpKind::Const(ConstTree::Str(s_browser_marker)),
                    REF_STR,
                    O,
                );
                let r4 = self.emit_marker(&mut b, b4, self.s_propget, vec![rt4, k4], JS_VAL, 811);
                b.terminate(b4, RTerm::Return(Some(r4)));
            }
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: mode,
                    scrut_ty: U32,
                    cases,
                    default: BlockTarget {
                        block: bdef,
                        args: vec![],
                    },
                },
            );
            let r1 = self.emit_direct(
                &mut b,
                b1,
                self.run_pure_id,
                s_pure,
                vec![raw_props, render_fn],
            );
            b.terminate(b1, RTerm::Return(Some(r1)));
            let r2 = self.emit_direct(
                &mut b,
                b2,
                self.run_hybrid_id,
                s_hybrid,
                vec![raw_props, render_fn],
            );
            b.terminate(b2, RTerm::Return(Some(r2)));
            let rt = self.emit_direct(&mut b, b3, self.rt_id, s_rt, vec![]);
            let k3 = b.op(
                b3,
                OpKind::Const(ConstTree::Str(s_dispatch_marker)),
                REF_STR,
                O,
            );
            let r3 = self.emit_marker(&mut b, b3, self.s_propget, vec![rt, k3], JS_VAL, 812);
            b.terminate(b3, RTerm::Return(Some(r3)));
            let null_v = self.emit_marker(&mut b, bdef, self.s_null, vec![], JS_VAL, 813);
            let rdef = Self::emit_extern(
                &mut b,
                bdef,
                b_call,
                s_call,
                vec![render_fn, null_v, raw_props],
                814,
            );
            b.terminate(bdef, RTerm::Return(Some(rdef)));
            self.add_fn(
                "rt_dispatch",
                self.dispatch_id,
                b.finish(),
                &["rt_run_pure", "rt_run_hybrid", "rt_singleton"],
                false,
            );
        }

        {
            let mut b = FuncBuilder::new(
                self.reg_raw_id,
                js_sig(vec![JS_VAL, REF_STR, REF_STR, BOOL]),
            );
            let e = FuncBuilder::ENTRY;
            let fn_p = b.param(JS_VAL, O);
            let name_p = b.param(REF_STR, O);
            let id_p = b.param(REF_STR, O);
            let _dom_eligible = b.param(BOOL, O);
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(815),
                            instantiation: 0,
                        },
                        link_name: s_call,
                    },
                    args: vec![fn_p, name_p, id_p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Block(b_reg_block)),
                },
                JS_VAL,
                O,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            self.add_fn("rt_reg_raw", self.reg_raw_id, b.finish(), &[], false);
        }
    }

    fn add_exported_root_with_mode(
        &mut self,
        export_name: &str,
        body_name: &str,
        body_id: ItemId,
        dispatch_mode: u32,
    ) {
        let s_dispatch = self.interns.intern_str("rt_dispatch");
        let cb_name = format!("{export_name}__cb");
        let cb_ty = self.add_forwarding_cb_closure(&cb_name, body_name, body_id);

        let once_name = format!("{export_name}__once");
        let once_seed = self.alloc_id();
        let once_ty = self.alloc_closure_ty(once_seed);
        let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
        {
            let mut b = FuncBuilder::new(once_id, js_sig(vec![once_ty]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(once_ty, O);
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
            let js_fn = self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 820);
            b.terminate(e, RTerm::Return(Some(js_fn)));
            self.add_fn(&once_name, once_id, b.finish(), &[&cb_name], false);
        }

        let export_id = self.alloc_id();
        let mut b = FuncBuilder::new(export_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw_props = b.param(JS_VAL, O);
        let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
        let body_fn = self.emit_marker(&mut b, e, self.s_once, vec![once_v], JS_VAL, 821);
        let mode_v = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(dispatch_mode),
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let res = self.emit_direct(
            &mut b,
            e,
            self.dispatch_id,
            s_dispatch,
            vec![raw_props, body_fn, mode_v],
        );
        b.terminate(e, RTerm::Return(Some(res)));
        self.add_fn(
            export_name,
            export_id,
            b.finish(),
            &["rt_dispatch", &once_name],
            true,
        );
    }

    fn add_exported_root(&mut self, export_name: &str, body_name: &str, body_id: ItemId) {
        self.add_exported_root_with_mode(export_name, body_name, body_id, 0);
    }

    fn add_registered_child_with_eligibility(
        &mut self,
        child_name: &str,
        child_body_id: ItemId,
        dom_eligible: bool,
    ) -> TypeId {
        let s_reg_raw = self.interns.intern_str("rt_reg_raw");
        let s_disp = self.interns.intern_str(child_name);

        let cb_name = format!("{child_name}__cb");
        let cb_ty = self.add_forwarding_cb_closure(&cb_name, child_name, child_body_id);

        let once_name = format!("{child_name}__once");
        let once_seed = self.alloc_id();
        let once_ty = self.alloc_closure_ty(once_seed);
        let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
        {
            let mut b = FuncBuilder::new(once_id, js_sig(vec![once_ty]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(once_ty, O);
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
            let js_fn = self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 822);
            let n1 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
            let n2 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
            let elig = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u8::from(dom_eligible)),
                    width: IntWidth::W8,
                }),
                BOOL,
                O,
            );
            let reg = self.emit_direct(
                &mut b,
                e,
                self.reg_raw_id,
                s_reg_raw,
                vec![js_fn, n1, n2, elig],
            );
            b.terminate(e, RTerm::Return(Some(reg)));
            self.add_fn(
                &once_name,
                once_id,
                b.finish(),
                &["rt_reg_raw", &cb_name],
                false,
            );
        }
        once_ty
    }

    fn add_registered_child(&mut self, child_name: &str, child_body_id: ItemId) -> TypeId {
        self.add_registered_child_with_eligibility(child_name, child_body_id, true)
    }

    fn install_plugins(&mut self, use_invoke: bool) {
        const FACTORY_NAMES: [&str; 9] = [
            "plug_ssr",
            "plug_ctx",
            "plug_portal",
            "plug_extra",
            "plug_child",
            "plug_svg",
            "plug_style",
            "plug_bool",
            "plug_tpl",
        ];
        let mut factory_ids = Vec::with_capacity(FACTORY_NAMES.len());
        let mut factory_strs = Vec::with_capacity(FACTORY_NAMES.len());
        for (idx, fname) in FACTORY_NAMES.iter().enumerate() {
            let fid = self.alloc_id();
            let s_fn = self.interns.intern_str(fname);
            let mut b = FuncBuilder::new(fid, js_sig(vec![]));
            let e = FuncBuilder::ENTRY;
            let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 860 + idx as u64);
            b.terminate(e, RTerm::Return(Some(obj)));
            self.add_fn(fname, fid, b.finish(), &[], false);
            factory_ids.push(fid);
            factory_strs.push(s_fn);
        }

        let s_marker = self.interns.intern_str(PLUGINS_MARKER_STR);
        {
            let mut b = FuncBuilder::new(self.plugins_id, js_sig(vec![]));
            let mut cur_bb = FuncBuilder::ENTRY;
            let m_str = b.op(cur_bb, OpKind::Const(ConstTree::Str(s_marker)), REF_STR, O);
            let m_erased = self.emit_marker(&mut b, cur_bb, self.s_erase, vec![m_str], JS_VAL, 870);
            let mut arr_args = vec![m_erased];
            for (fid, s_fn) in factory_ids.into_iter().zip(factory_strs) {
                if use_invoke {
                    let norm = b.block();
                    let unw = b.block();
                    let v = b.invoke_op(
                        cur_bb,
                        CallLikeThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: fid,
                                link_name: s_fn,
                            },
                            args: vec![],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        JS_VAL,
                        O,
                        BlockTarget {
                            block: norm,
                            args: vec![],
                        },
                        BlockTarget {
                            block: unw,
                            args: vec![],
                        },
                    );
                    b.terminate(unw, RTerm::Throw(None));
                    arr_args.push(v);
                    cur_bb = norm;
                } else {
                    let v = self.emit_direct(&mut b, cur_bb, fid, s_fn, vec![]);
                    arr_args.push(v);
                }
            }
            let specs_null = self.emit_marker(&mut b, cur_bb, self.s_null, vec![], JS_VAL, 872);
            arr_args.push(specs_null);
            let arr = self.emit_marker(&mut b, cur_bb, self.s_arrlit, arr_args, JS_VAL, 871);
            b.terminate(cur_bb, RTerm::Return(Some(arr)));
            self.add_fn(
                "rt_plugins",
                self.plugins_id,
                b.finish(),
                &FACTORY_NAMES,
                false,
            );
        }

        // Re-wire `rt_singleton` so `collect_runtime_fns` reaches `rt_plugins`.
        let s_plugins = self.interns.intern_str("rt_plugins");
        let mut b = FuncBuilder::new(self.rt_id, js_sig(vec![]));
        let e = FuncBuilder::ENTRY;
        let _pl = self.emit_direct(&mut b, e, self.plugins_id, s_plugins, vec![]);
        let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 810);
        b.terminate(e, RTerm::Return(Some(obj)));
        self.add_fn(
            "rt_singleton",
            self.rt_id,
            b.finish(),
            &["rt_plugins"],
            false,
        );
    }

    fn sync_all_interns(&mut self) {
        for item in self.table.values_mut() {
            item.jir.use_interns(self.interns.clone());
        }
    }
}

fn count_hook_shapes(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &str,
    rt_method: &str,
) -> (usize, usize, usize) {
    let name = JsName::from(fn_name);
    let func = funcs[&name].as_ref().unwrap();
    let interns = table[&name].jir.interns().unwrap();
    let mut react_hooks = 0;
    let mut rt_methods = 0;
    let mut truthy_guards = 0;
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if supported_hook_method(op, interns).is_some() {
                react_hooks += 1;
            }
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::Truthy) {
                truthy_guards += 1;
            }
            if let Some(desc) = decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    JsOp::Method {
                        root: MemberRoot::Argument,
                        ..
                    }
                ) && desc.name == rt_method
                {
                    rt_methods += 1;
                }
            }
        }
    }
    (react_hooks, rt_methods, truthy_guards)
}

#[test]
fn browser_dom_only_elides_rt_a_guards_only_for_island_exclusive_hooks() {
    for browser_only in [true, false] {
        let mut fx = MiniFixture::new(browser_only);
        let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
        let b_us = fx.extern_call_bytes("react", "useState");
        let b_um = fx.extern_call_bytes("react", "useMemo");
        let b_uf = fx.extern_call_bytes("react", "useRef");
        let b_ext_store = fx.extern_call_bytes("react", "useSyncExternalStore");
        let s_c = fx.interns.intern_str("c");
        let s_us = fx.interns.intern_str("useState");
        let s_um = fx.interns.intern_str("useMemo");
        let s_uf = fx.interns.intern_str("useRef");
        let s_ext = fx.interns.intern_str("useSyncExternalStore");
        let s_excl = fx.interns.intern_str("use_state_exclusive");
        let s_shared = fx.interns.intern_str("use_memo_shared");

        // 1. `use_state_exclusive` (uses Invoke with unwind edge; called ONLY by PureDom root)
        let excl_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(excl_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let init = b.param(JS_VAL, O);
            let norm = b.block();
            let unw = b.block();
            let res = b.invoke_op(
                e,
                CallLikeThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(830),
                            instantiation: 0,
                        },
                        link_name: s_us,
                    },
                    args: vec![init],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_us)),
                },
                JS_VAL,
                O,
                BlockTarget {
                    block: norm,
                    args: vec![],
                },
                BlockTarget {
                    block: unw,
                    args: vec![],
                },
            );
            b.terminate(norm, RTerm::Return(Some(res)));
            b.terminate(unw, RTerm::Throw(None));
            fx.add_fn("use_state_exclusive", excl_id, b.finish(), &[], false);
        }

        // 2. `use_memo_shared` (called by BOTH PureDom root AND DomChild -> must stay guarded!)
        let shared_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(shared_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let f_arg = b.param(JS_VAL, O);
            let res = MiniFixture::emit_extern(&mut b, e, b_um, s_um, vec![f_arg], 831);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn("use_memo_shared", shared_id, b.finish(), &[], false);
        }

        // 3. `dom_child_body` (registered DomChild calling `useRef` + `use_memo_shared`)
        let child_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(child_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _r = MiniFixture::emit_extern(&mut b, e, b_uf, s_uf, vec![raw], 832);
            let _m = fx.emit_direct(&mut b, e, shared_id, s_shared, vec![raw]);
            let el = fx.emit_host_el(&mut b, e, "span", None);
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn(
                "dom_child_body",
                child_id,
                b.finish(),
                &["use_memo_shared"],
                false,
            );
        }
        let child_once_ty = fx.add_registered_child("dom_child_body", child_id);

        // 4. `pure_root_body` (PureDom root calling `c(2)`, `use_state_exclusive`,
        //    `use_memo_shared`, and rendering `<dom_child_body />` inside `<div>`)
        let pure_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(pure_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let two = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 833);
            let _st = fx.emit_direct(&mut b, e, excl_id, s_excl, vec![raw]);
            let _m = fx.emit_direct(&mut b, e, shared_id, s_shared, vec![raw]);
            let child_once_v = b.op(e, OpKind::Const(ConstTree::Unit), child_once_ty, O);
            let child_comp = fx.emit_marker(&mut b, e, fx.s_once, vec![child_once_v], JS_VAL, 834);
            let child_el = fx.emit_comp_el(&mut b, e, child_comp);
            let root_el = fx.emit_host_el(&mut b, e, "div", Some(child_el));
            b.terminate(e, RTerm::Return(Some(root_el)));
            fx.add_fn(
                "pure_root_body",
                pure_id,
                b.finish(),
                &[
                    "use_state_exclusive",
                    "use_memo_shared",
                    "dom_child_body__once",
                ],
                false,
            );
        }
        fx.add_exported_root("PureRoot", "pure_root_body", pure_id);

        // 5. `vdom_root_body` (VdomOnly due to unsupported `useSyncExternalStore`)
        let vdom_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(vdom_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _s = MiniFixture::emit_extern(&mut b, e, b_ext_store, s_ext, vec![raw], 835);
            let el = fx.emit_host_el(&mut b, e, "p", None);
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn("vdom_root_body", vdom_id, b.finish(), &[], false);
        }
        fx.add_exported_root("VdomRoot", "vdom_root_body", vdom_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        assert!(touched.contains(&JsName::from("pure_root_body")));
        assert!(touched.contains(&JsName::from("use_state_exclusive")));
        assert!(touched.contains(&JsName::from("use_memo_shared")));
        assert!(touched.contains(&JsName::from("dom_child_body")));

        let (orig_c, rt_c, guard_c) =
            count_hook_shapes(&fx.table, &fx.funcs, "pure_root_body", "c");
        assert_eq!(rt_c, 1);
        if browser_only {
            assert_eq!(orig_c, 0, "browser-dom-only must drop dead c(N) fallback");
            assert_eq!(
                guard_c, 0,
                "browser-dom-only must elide rt.a guard on PureRoot"
            );
        } else {
            assert_eq!(orig_c, 1);
            assert_eq!(guard_c, 1);
        }

        let (orig_us, rt_us, guard_us) =
            count_hook_shapes(&fx.table, &fx.funcs, "use_state_exclusive", "us");
        assert_eq!(rt_us, 1);
        if browser_only {
            assert_eq!(
                orig_us, 0,
                "browser-dom-only must drop dead useState fallback"
            );
            assert_eq!(
                guard_us, 0,
                "browser-dom-only must elide rt.a guard on Invoke hook"
            );
            let excl_fn = fx.funcs[&JsName::from("use_state_exclusive")]
                .as_ref()
                .unwrap();
            assert!(
                excl_fn
                    .blocks
                    .iter()
                    .any(|blk| matches!(blk.term, RTerm::Invoke { .. })),
                "direct Invoke hook rewrite must preserve RTerm::Invoke unwind edge"
            );
        } else {
            assert_eq!(orig_us, 1);
            assert_eq!(guard_us, 1);
        }

        let (orig_uf, rt_uf, guard_uf) =
            count_hook_shapes(&fx.table, &fx.funcs, "dom_child_body", "uf");
        assert_eq!((orig_uf, rt_uf, guard_uf), (1, 1, 1));

        let (orig_um, rt_um, guard_um) =
            count_hook_shapes(&fx.table, &fx.funcs, "use_memo_shared", "um");
        assert_eq!((orig_um, rt_um, guard_um), (1, 1, 1));
    }
}

fn inspect_plugin_slots(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> ([bool; PLUGIN_ARRAY_LEN], BTreeSet<JsName>, BTreeSet<JsName>) {
    let pname = JsName::from("rt_plugins");
    let func = funcs[&pname].as_ref().unwrap();
    let interns = table[&pname].jir.interns().unwrap();
    let du = build_defs_and_uses(func);
    let mut null_slots = [false; PLUGIN_ARRAY_LEN];
    let mut found = false;
    let mut called_factories = BTreeSet::new();
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    called_factories.insert(JsName::from(cname));
                }
            }
            if is_plugins_arrlit_op(op, func, interns, &du.defs) {
                let OpKind::Call { args, .. } = &op.kind else {
                    unreachable!();
                };
                for (slot, &arg) in args.iter().enumerate() {
                    let p = peel_value(func, interns, &du.defs, arg);
                    null_slots[slot] = du.defs[p]
                        .and_then(|(bi, oi)| func.blocks[bi].op(oi))
                        .is_some_and(|def_op| {
                            call_host_intrinsic(def_op, interns) == Some(HostIntrinsic::Null)
                        });
                }
                found = true;
            }
        }
    }
    assert!(found, "rt_plugins must retain its marker ArrLit");
    let item = &table[&pname];
    let summary_deps: BTreeSet<JsName> = item.jir.summary().unwrap().deps.iter().cloned().collect();
    assert_eq!(
        item.refs, summary_deps,
        "rt_plugins item.refs and summary.deps must stay synchronized"
    );
    (null_slots, item.refs.clone(), called_factories)
}

#[test]
fn browser_dom_only_elides_rt_a_guards_on_real_exported_component_shape() {
    for browser_only in [true, false] {
        let mut fx = MiniFixture::new(browser_only);
        let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_c = fx.interns.intern_str("c");
        let s_us = fx.interns.intern_str("useState");
        let s_body = fx.interns.intern_str("island_body_Counter");
        let s_dispatch = fx.interns.intern_str("rt_dispatch");

        // 1. Real hook body `island_body_Counter` calling `c(2)` + `useState`.
        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let two = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 840);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 841);
            let btn = fx.emit_host_el(&mut b, e, "button", None);
            let div = fx.emit_host_el(&mut b, e, "div", Some(btn));
            b.terminate(e, RTerm::Return(Some(div)));
            fx.add_fn("island_body_Counter", body_id, b.finish(), &[], false);
        }

        // 2. Live forwarding closure (`into_js_callback$closure_0`) calling `island_body_Counter`.
        let fwd_seed = fx.alloc_id();
        let fwd_ty = fx.alloc_closure_ty(fwd_seed);
        let fwd_id = fx.register_closure_item("into_js_callback__cb", fwd_ty, fwd_seed.definition);
        {
            let mut b = FuncBuilder::new(fwd_id, js_sig(vec![fwd_ty, JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(fwd_ty, O);
            let raw = b.param(JS_VAL, O);
            let res = fx.emit_direct(&mut b, e, body_id, s_body, vec![raw]);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn(
                "into_js_callback__cb",
                fwd_id,
                b.finish(),
                &["island_body_Counter"],
                false,
            );
        }

        // 3. Dead post-inline leftover `closure_0_closure_0` with zero callers calling `island_body_Counter`.
        let dead_user_clos_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(dead_user_clos_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let res = fx.emit_direct(&mut b, e, body_id, s_body, vec![raw]);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn(
                "dead_user_closure",
                dead_user_clos_id,
                b.finish(),
                &["island_body_Counter"],
                false,
            );
        }

        // 4. Dead post-inline leftover `into_js_callback` holding an untrusted `Callback1(fwd)`.
        let dead_into_cb_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(dead_into_cb_id, js_sig(vec![]));
            let e = FuncBuilder::ENTRY;
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), fwd_ty, O);
            let js_fn = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 842);
            b.terminate(e, RTerm::Return(Some(js_fn)));
            fx.add_fn(
                "dead_into_js_callback",
                dead_into_cb_id,
                b.finish(),
                &["into_js_callback__cb"],
                false,
            );
        }

        // 4b. Unexecuted Rust `CallSemantic::Host` marker stub (`host_callback1_stub`).
        let stub_id = fx.alloc_id();
        let s_stub = fx.interns.intern_str("host_callback1_stub");
        let s_fwd = fx.interns.intern_str("into_js_callback__cb");
        {
            let mut b = FuncBuilder::new(stub_id, js_sig(vec![fwd_ty]));
            let e = FuncBuilder::ENTRY;
            let env = b.param(fwd_ty, O);
            let nv = fx.emit_marker(&mut b, e, fx.s_null, vec![], JS_VAL, 841);
            let _c1 = fx.emit_direct(&mut b, e, fwd_id, s_fwd, vec![env, nv]);
            let c2 = fx.emit_direct(&mut b, e, body_id, s_body, vec![nv]);
            b.terminate(e, RTerm::Return(Some(c2)));
            fx.add_fn(
                "host_callback1_stub",
                stub_id,
                b.finish(),
                &["into_js_callback__cb", "island_body_Counter"],
                false,
            );
        }

        // 5. `Counter__once` emitting `Callback1(fwd)` wrapped by `HostIntrinsic::Read`.
        let once_seed = fx.alloc_id();
        let once_ty = fx.alloc_closure_ty(once_seed);
        let once_id = fx.register_closure_item("Counter__once", once_ty, once_seed.definition);
        {
            let mut b = FuncBuilder::new(once_id, js_sig(vec![once_ty]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(once_ty, O);
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), fwd_ty, O);
            let cb = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: stub_id,
                        link_name: s_stub,
                    },
                    args: vec![clos_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: fx.s_callback1,
                        def: stub_id.definition,
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            let read = fx.emit_marker(&mut b, e, fx.s_read, vec![cb], JS_VAL, 844);
            b.terminate(e, RTerm::Return(Some(read)));
            fx.add_fn(
                "Counter__once",
                once_id,
                b.finish(),
                &["host_callback1_stub", "into_js_callback__cb"],
                false,
            );
        }

        // 6. Both exported `Counter` AND dead post-inline internal `___mires_export_Counter`.
        for (name, exported) in [("Counter", true), ("___mires_export_Counter", false)] {
            let fid = fx.alloc_id();
            let mut b = FuncBuilder::new(fid, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
            let body_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 845);
            let mode0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let res = fx.emit_direct(
                &mut b,
                e,
                fx.dispatch_id,
                s_dispatch,
                vec![raw, body_fn, mode0],
            );
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn(
                name,
                fid,
                b.finish(),
                &["rt_dispatch", "Counter__once"],
                exported,
            );
        }

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        assert!(touched.contains(&JsName::from("island_body_Counter")));

        let (orig_c, rt_c, guard_c) =
            count_hook_shapes(&fx.table, &fx.funcs, "island_body_Counter", "c");
        let (orig_us, rt_us, guard_us) =
            count_hook_shapes(&fx.table, &fx.funcs, "island_body_Counter", "us");
        if browser_only {
            assert_eq!(
                (orig_c, rt_c, guard_c),
                (0, 1, 0),
                "real exported component under browser-dom-only must emit direct rt.c without guard"
            );
            assert_eq!(
                (orig_us, rt_us, guard_us),
                (0, 1, 0),
                "real exported component under browser-dom-only must emit direct rt.us without guard"
            );
        } else {
            assert_eq!((orig_c, rt_c, guard_c), (2, 1, 2));
            assert_eq!((orig_us, rt_us, guard_us), (2, 1, 2));
        }
    }
}

#[test]
fn browser_dom_only_retains_rt_a_guard_when_exported_callback_leaks() {
    let mut fx = MiniFixture::new(true);
    let b_us = fx.extern_call_bytes("react", "useState");
    let s_us = fx.interns.intern_str("useState");
    let s_dispatch = fx.interns.intern_str("rt_dispatch");

    let body_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 846);
        let el = fx.emit_host_el(&mut b, e, "div", None);
        b.terminate(e, RTerm::Return(Some(el)));
        fx.add_fn("leaked_body", body_id, b.finish(), &[], false);
    }

    let cb_ty = fx.add_forwarding_cb_closure("leaked__cb", "leaked_body", body_id);

    let once_seed = fx.alloc_id();
    let once_ty = fx.alloc_closure_ty(once_seed);
    let once_id = fx.register_closure_item("leaked__once", once_ty, once_seed.definition);
    {
        let mut b = FuncBuilder::new(once_id, js_sig(vec![once_ty]));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(once_ty, O);
        let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
        let cb = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 847);
        b.terminate(e, RTerm::Return(Some(cb)));
        fx.add_fn("leaked__once", once_id, b.finish(), &["leaked__cb"], false);
    }

    // Exported root dispatching normally.
    let root_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(root_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
        let body_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 848);
        let mode0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let res = fx.emit_direct(
            &mut b,
            e,
            fx.dispatch_id,
            s_dispatch,
            vec![raw, body_fn, mode0],
        );
        b.terminate(e, RTerm::Return(Some(res)));
        fx.add_fn(
            "SafeRoot",
            root_id,
            b.finish(),
            &["rt_dispatch", "leaked__once"],
            true,
        );
    }

    // Live exported escaper returning `Once(leaked__once)` directly!
    let esc_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(esc_id, js_sig(vec![]));
        let e = FuncBuilder::ENTRY;
        let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
        let leaked_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 849);
        b.terminate(e, RTerm::Return(Some(leaked_fn)));
        fx.add_fn(
            "EscapeCallback",
            esc_id,
            b.finish(),
            &["leaked__once"],
            true,
        );
    }

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
    let (orig_us, rt_us, guard_us) = count_hook_shapes(&fx.table, &fx.funcs, "leaked_body", "us");
    assert_eq!(
        (orig_us, rt_us, guard_us),
        (1, 1, 1),
        "leaked callback in live exported function must fail closed and retain rt.a guard"
    );
}

#[test]
fn dom_island_plugins_prunes_unused_plugins_for_pure_html_use_state() {
    for use_invoke in [false, true] {
        let mut fx = MiniFixture::new(true);
        fx.install_plugins(use_invoke);
        let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_c = fx.interns.intern_str("c");
        let s_us = fx.interns.intern_str("useState");
        let s_div = fx.interns.intern_str("div");
        let s_button = fx.interns.intern_str("button");
        let s_class = fx.interns.intern_str("className");
        let s_onclick = fx.interns.intern_str("onClick");

        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let two = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 850);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 851);

            let btn_tag = b.op(e, OpKind::Const(ConstTree::Str(s_button)), REF_STR, O);
            let btn_tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![btn_tag], JS_VAL, 852);
            let k_click = b.op(e, OpKind::Const(ConstTree::Str(s_onclick)), REF_STR, O);
            let btn_props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_click, raw], JS_VAL, 853);
            let btn = fx.emit_host_el_custom(&mut b, e, btn_tag_e, btn_props, None);

            let div_tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
            let div_tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![div_tag], JS_VAL, 854);
            let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
            let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
            let div_props = fx.emit_marker(
                &mut b,
                e,
                fx.s_objlit,
                vec![k_cls, raw, k_ch, btn],
                JS_VAL,
                855,
            );
            let div = fx.emit_host_el_custom(&mut b, e, div_tag_e, div_props, None);
            b.terminate(e, RTerm::Return(Some(div)));
            fx.add_fn("pure_counter_body", body_id, b.finish(), &[], false);
        }
        fx.add_exported_root("PureCounter", "pure_counter_body", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        assert!(
            touched.contains(&JsName::from("rt_plugins")),
            "rt_plugins must be rewritten (use_invoke={use_invoke}); touched={touched:?}"
        );

        let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);
        assert_eq!(
            null_slots,
            [false, false, true, true, true, true, true, true, true, true, true],
            "all 8 optional slots (2..=9) and empty spec slot 10 must be Null while marker & SSR slot remain (use_invoke={use_invoke})"
        );
        let expected_live: BTreeSet<JsName> = [JsName::from("plug_ssr")].into_iter().collect();
        assert_eq!(
            refs, expected_live,
            "dead plugin factory refs must be removed from item.refs (use_invoke={use_invoke})"
        );
        assert_eq!(
            called, expected_live,
            "dead plugin factory calls must be swept from rt_plugins (use_invoke={use_invoke})"
        );
    }
}

#[derive(Clone, Copy)]
enum PluginRetentionCase {
    DynamicPropsParam,
    SpreadObjectAssign,
    SvgTag,
    DynamicHostTag,
    StyleProp,
    BoolDisabled,
    BoolReadOnly,
    RefInProps,
    RefInElementObjLit,
    ExtraHook(&'static str),
    HybridDomPortal,
    UnknownDynamicElement,
    UseContextWithProvider,
    CreateContextProvider,
    DomChild,
    IdentityPropsWrapper,
    MutatingPropsWrapper,
}

#[test]
fn dom_island_plugins_retains_required_plugins_fail_closed() {
    use PluginRetentionCase as Case;
    let cases: &[(Case, [bool; 7], &str)] = &[
        // [ctx, portal, extra_hooks, child, svg, style, bool_attr] -> true means RETAINED (not null)
        (
            Case::DynamicPropsParam,
            [false, false, true, false, false, true, true],
            "dynamic props param fails closed on extra_hooks/style/bool_attr",
        ),
        (
            Case::SpreadObjectAssign,
            [false, false, true, false, false, true, true],
            "Object.assign spread props fails closed on extra_hooks/style/bool_attr",
        ),
        (
            Case::SvgTag,
            [false, false, false, false, true, false, false],
            "<svg> retains svg plugin",
        ),
        (
            Case::DynamicHostTag,
            [false, false, false, false, true, false, false],
            "dynamic &str tag fails closed on svg plugin",
        ),
        (
            Case::StyleProp,
            [false, false, false, false, false, true, false],
            "style prop retains patch_style_fn",
        ),
        (
            Case::BoolDisabled,
            [false, false, false, false, false, false, true],
            "disabled prop retains patch_bool_attr_fn",
        ),
        (
            Case::BoolReadOnly,
            [false, false, false, false, false, false, true],
            "readOnly camelCase prop retains patch_bool_attr_fn",
        ),
        (
            Case::RefInProps,
            [false, false, true, false, false, false, false],
            "ref prop retains extra_hooks plugin",
        ),
        (
            Case::RefInElementObjLit,
            [false, false, true, false, false, false, false],
            "non-null element ObjLit ref retains extra_hooks plugin",
        ),
        (
            Case::ExtraHook("useEffect"),
            [false, false, true, false, false, false, false],
            "useEffect retains extra_hooks plugin even under browser-dom-only direct rewrite",
        ),
        (
            Case::ExtraHook("useLayoutEffect"),
            [false, false, true, false, false, false, false],
            "useLayoutEffect retains extra_hooks plugin",
        ),
        (
            Case::ExtraHook("useReducer"),
            [false, false, true, false, false, false, false],
            "useReducer retains extra_hooks plugin",
        ),
        (
            Case::ExtraHook("useRef"),
            [false, false, true, false, false, false, false],
            "useRef retains extra_hooks plugin",
        ),
        (
            Case::ExtraHook("useMemo"),
            [false, false, true, false, false, false, false],
            "useMemo retains extra_hooks plugin",
        ),
        (
            Case::ExtraHook("useId"),
            [false, false, true, false, false, false, false],
            "useId retains extra_hooks plugin",
        ),
        (
            Case::HybridDomPortal,
            [false, true, false, false, false, false, false],
            "HybridDom root with module-imported foreign comp retains portal plugin",
        ),
        (
            Case::UnknownDynamicElement,
            [true, true, false, false, true, false, false],
            "HybridDom root with unknown dynamic component type fails closed on ctx/portal/svg",
        ),
        (
            Case::UseContextWithProvider,
            [true, false, false, false, false, false, false],
            "PureDom root with createContext + useContext retains ctx plugin",
        ),
        (
            Case::CreateContextProvider,
            [true, false, false, false, false, false, false],
            "createContext retains ctx plugin",
        ),
        (
            Case::DomChild,
            [false, false, false, true, false, false, false],
            "registered DomChild retains child plugin",
        ),
        (
            Case::IdentityPropsWrapper,
            [false; 7],
            "pure 1-arg identity wrapper around ObjLit props prunes all optional plugins",
        ),
        (
            Case::MutatingPropsWrapper,
            [false, false, true, false, false, true, true],
            "non-identity props wrapper fails closed on extra_hooks/style/bool_attr",
        ),
    ];

    for &(case, expected_retained, label) in cases {
        run_plugin_retention_case(case, expected_retained, label);
    }
}

struct PluginCaseSetup {
    s_div: StrId,
    s_svg: StrId,
    child_once_ty: Option<TypeId>,
    props_wrapper_id: Option<(ItemId, StrId)>,
    b_extra_hook: Option<(BytesId, StrId)>,
    b_create_ctx_pair: Option<(BytesId, StrId)>,
    b_assign: Option<(BytesId, StrId)>,
    b_foreign: Option<(BytesId, StrId)>,
    s_custom_prop: Option<StrId>,
    b_dyn_tag: Option<(BytesId, StrId)>,
    extra_refs: Vec<&'static str>,
}

fn setup_plugin_case(fx: &mut MiniFixture, case: PluginRetentionCase) -> PluginCaseSetup {
    use PluginRetentionCase as Case;
    let s_div = fx.interns.intern_str("div");
    let mut extra_refs: Vec<&'static str> = Vec::new();

    let child_once_ty = if matches!(case, Case::DomChild) {
        let child_id = fx.alloc_id();
        let mut cb = FuncBuilder::new(child_id, js_sig(vec![JS_VAL]));
        let ce = FuncBuilder::ENTRY;
        let _raw = cb.param(JS_VAL, O);
        let el = fx.emit_host_el(&mut cb, ce, "span", None);
        cb.terminate(ce, RTerm::Return(Some(el)));
        fx.add_fn("sub_child_body", child_id, cb.finish(), &[], false);
        extra_refs.push("sub_child_body__once");
        Some(fx.add_registered_child("sub_child_body", child_id))
    } else {
        None
    };

    let props_wrapper_id = match case {
        Case::IdentityPropsWrapper => {
            let wid = fx.alloc_id();
            let mut wb = FuncBuilder::new(wid, js_sig(vec![JS_VAL]));
            let we = FuncBuilder::ENTRY;
            let wp = wb.param(JS_VAL, O);
            let wcopy = wb.op(we, OpKind::Copy(wp), JS_VAL, O);
            wb.terminate(we, RTerm::Return(Some(wcopy)));
            fx.add_fn("props_id_wrap", wid, wb.finish(), &[], false);
            extra_refs.push("props_id_wrap");
            Some((wid, fx.interns.intern_str("props_id_wrap")))
        }
        Case::MutatingPropsWrapper => {
            let wid = fx.alloc_id();
            let mut wb = FuncBuilder::new(wid, js_sig(vec![JS_VAL]));
            let we = FuncBuilder::ENTRY;
            let wp = wb.param(JS_VAL, O);
            let s_propset = fx.interns.intern_str(HostIntrinsic::PropSet.section_name());
            let k = wb.op(we, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
            let _ = fx.emit_marker(&mut wb, we, s_propset, vec![wp, k, wp], UNIT, 895);
            wb.terminate(we, RTerm::Return(Some(wp)));
            fx.add_fn("props_mut_wrap", wid, wb.finish(), &[], false);
            extra_refs.push("props_mut_wrap");
            Some((wid, fx.interns.intern_str("props_mut_wrap")))
        }
        _ => None,
    };

    let b_extra_hook = match case {
        Case::ExtraHook(h) => Some((fx.extern_call_bytes("react", h), fx.interns.intern_str(h))),
        Case::UseContextWithProvider => Some((
            fx.extern_call_bytes("react", "useContext"),
            fx.interns.intern_str("useContext"),
        )),
        Case::CreateContextProvider => Some((
            fx.extern_call_bytes("react", "createContext"),
            fx.interns.intern_str("createContext"),
        )),
        _ => None,
    };
    let b_create_ctx_pair = matches!(case, Case::UseContextWithProvider).then(|| {
        (
            fx.extern_call_bytes("react", "createContext"),
            fx.interns.intern_str("createContext"),
        )
    });
    let b_assign = matches!(case, Case::SpreadObjectAssign).then(|| {
        (
            fx.extern_global_call_bytes("Object.assign"),
            fx.interns.intern_str("assign"),
        )
    });
    let b_foreign = matches!(case, Case::HybridDomPortal).then(|| {
        (
            fx.extern_get_module_bytes("ext-pkg", "ForeignWidget"),
            fx.interns.intern_str("ForeignWidget"),
        )
    });
    let s_custom_prop = match case {
        Case::StyleProp => Some(fx.interns.intern_str("style")),
        Case::BoolDisabled => Some(fx.interns.intern_str("disabled")),
        Case::BoolReadOnly => Some(fx.interns.intern_str("readOnly")),
        Case::RefInProps => Some(fx.interns.intern_str("ref")),
        _ => None,
    };
    let s_svg = fx.interns.intern_str("svg");
    let b_dyn_tag = matches!(case, Case::DynamicHostTag).then(|| {
        (
            fx.extern_global_call_bytes("getTag"),
            fx.interns.intern_str("getTag"),
        )
    });

    PluginCaseSetup {
        s_div,
        s_svg,
        child_once_ty,
        props_wrapper_id,
        b_extra_hook,
        b_create_ctx_pair,
        b_assign,
        b_foreign,
        s_custom_prop,
        b_dyn_tag,
        extra_refs,
    }
}

fn emit_plugin_case_root_el(
    fx: &mut MiniFixture,
    b: &mut FuncBuilder,
    e: RBlockId,
    raw: ValueId,
    case: PluginRetentionCase,
    setup: &PluginCaseSetup,
) -> ValueId {
    use PluginRetentionCase as Case;
    match case {
        Case::DynamicPropsParam => {
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_div)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 881);
            fx.emit_host_el_custom(b, e, tag_e, raw, None)
        }
        Case::SpreadObjectAssign => {
            let (bytes, s_asg) = setup.b_assign.unwrap();
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_div)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 882);
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![], JS_VAL, 883);
            let _ = MiniFixture::emit_extern(b, e, bytes, s_asg, vec![props, raw], 884);
            fx.emit_host_el_custom(b, e, tag_e, props, None)
        }
        Case::SvgTag => {
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_svg)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 885);
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![], JS_VAL, 886);
            fx.emit_host_el_custom(b, e, tag_e, props, None)
        }
        Case::DynamicHostTag => {
            let (bytes, s_gt) = setup.b_dyn_tag.unwrap();
            let dyn_tag =
                MiniFixture::emit_extern_typed(b, e, bytes, s_gt, vec![raw], REF_STR, 887);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![dyn_tag], JS_VAL, 887);
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![], JS_VAL, 888);
            fx.emit_host_el_custom(b, e, tag_e, props, None)
        }
        Case::StyleProp | Case::BoolDisabled | Case::BoolReadOnly | Case::RefInProps => {
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_div)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 889);
            let k = b.op(
                e,
                OpKind::Const(ConstTree::Str(setup.s_custom_prop.unwrap())),
                REF_STR,
                O,
            );
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![k, raw], JS_VAL, 890);
            fx.emit_host_el_custom(b, e, tag_e, props, None)
        }
        Case::RefInElementObjLit => {
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_div)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 891);
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![], JS_VAL, 892);
            fx.emit_host_el_custom(b, e, tag_e, props, Some(raw))
        }
        Case::HybridDomPortal => {
            let (bytes, s_fg) = setup.b_foreign.unwrap();
            let fg_comp = MiniFixture::emit_extern(b, e, bytes, s_fg, vec![], 893);
            let fg_el = fx.emit_comp_el(b, e, fg_comp);
            let h1 = fx.emit_host_el(b, e, "section", Some(fg_el));
            let h2 = fx.emit_host_el(b, e, "main", Some(h1));
            fx.emit_host_el(b, e, "div", Some(h2))
        }
        Case::UnknownDynamicElement => {
            let fg_el = fx.emit_comp_el(b, e, raw);
            let h1 = fx.emit_host_el(b, e, "section", Some(fg_el));
            let h2 = fx.emit_host_el(b, e, "main", Some(h1));
            fx.emit_host_el(b, e, "div", Some(h2))
        }
        Case::DomChild => {
            let once_v = b.op(
                e,
                OpKind::Const(ConstTree::Unit),
                setup.child_once_ty.unwrap(),
                O,
            );
            let child_comp = fx.emit_marker(b, e, fx.s_once, vec![once_v], JS_VAL, 894);
            let child_el = fx.emit_comp_el(b, e, child_comp);
            fx.emit_host_el(b, e, "div", Some(child_el))
        }
        Case::IdentityPropsWrapper | Case::MutatingPropsWrapper => {
            let (wid, s_wrap) = setup.props_wrapper_id.unwrap();
            let tag = b.op(e, OpKind::Const(ConstTree::Str(setup.s_div)), REF_STR, O);
            let tag_e = fx.emit_marker(b, e, fx.s_erase, vec![tag], JS_VAL, 896);
            let props = fx.emit_marker(b, e, fx.s_objlit, vec![], JS_VAL, 897);
            let wrapped = fx.emit_direct(b, e, wid, s_wrap, vec![props]);
            fx.emit_host_el_custom(b, e, tag_e, wrapped, None)
        }
        Case::ExtraHook(_) | Case::UseContextWithProvider | Case::CreateContextProvider => {
            fx.emit_host_el(b, e, "div", None)
        }
    }
}

fn run_plugin_retention_case(case: PluginRetentionCase, expected_retained: [bool; 7], label: &str) {
    let mut fx = MiniFixture::new(true);
    fx.install_plugins(false);
    let body_id = fx.alloc_id();
    let setup = setup_plugin_case(&mut fx, case);

    {
        let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);

        if let Some((bytes, s_hook)) = setup.b_extra_hook {
            let _ = MiniFixture::emit_extern(&mut b, e, bytes, s_hook, vec![raw], 880);
        }
        if let Some((bytes, s_cc)) = setup.b_create_ctx_pair {
            let _ = MiniFixture::emit_extern(&mut b, e, bytes, s_cc, vec![raw], 879);
        }

        let root_el = emit_plugin_case_root_el(&mut fx, &mut b, e, raw, case, &setup);
        b.terminate(e, RTerm::Return(Some(root_el)));
        fx.add_fn("case_body", body_id, b.finish(), &setup.extra_refs, false);
    }
    fx.add_exported_root("CaseRoot", "case_body", body_id);

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
    let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);

    assert!(!null_slots[0], "{label}: marker slot 0 must stay");
    assert!(!null_slots[1], "{label}: SSR slot 1 must stay");
    let actual_retained: [bool; 7] = [
        !null_slots[PLUGIN_SLOT_CTX],
        !null_slots[PLUGIN_SLOT_PORTAL],
        !null_slots[PLUGIN_SLOT_EXTRA_HOOKS],
        !null_slots[PLUGIN_SLOT_CHILD],
        !null_slots[PLUGIN_SLOT_SVG],
        !null_slots[PLUGIN_SLOT_STYLE],
        !null_slots[PLUGIN_SLOT_BOOL_ATTR],
    ];
    assert_eq!(
        actual_retained, expected_retained,
        "{label}: plugin retention mismatch [ctx, portal, extra_hooks, child, svg, style, bool_attr]"
    );

    let opt_names = [
        "plug_ctx",
        "plug_portal",
        "plug_extra",
        "plug_child",
        "plug_svg",
        "plug_style",
        "plug_bool",
    ];
    let mut expected_factories: BTreeSet<JsName> = [JsName::from("plug_ssr")].into_iter().collect();
    for (name, &keep) in opt_names.iter().zip(&expected_retained) {
        if keep {
            expected_factories.insert(JsName::from(*name));
        }
    }
    assert!(
        null_slots[PLUGIN_SLOT_TPL_PLUGIN],
        "{label}: unused template plugin slot 9 must be pruned to Null"
    );
    assert!(
        null_slots[PLUGIN_SLOT_TPL_SPECS],
        "{label}: unused template specs slot 10 must remain Null"
    );
    assert_eq!(
        refs, expected_factories,
        "{label}: rt_plugins refs mismatch"
    );
    assert_eq!(
        called, expected_factories,
        "{label}: rt_plugins called factories mismatch"
    );
}

// -----------------------------------------------------------------------------------------
// Phase 3 (Static DOM Templates) & Phase 4A (`render = "react"`) Unit Tests
// -----------------------------------------------------------------------------------------

fn alloc_js_string_ty(fx: &mut MiniFixture) -> TypeId {
    let id = TypeId(fx.next_ty);
    fx.next_ty += 1;
    fx.interns.intern_type(transparent_u32_adt(
        id,
        51,
        StructMeta {
            boundary_kind: StructBoundaryKind::JsString,
            ..StructMeta::default()
        },
    ));
    id
}

fn alloc_vec_ty(fx: &mut MiniFixture, elem_ty: TypeId) -> TypeId {
    let id = TypeId(fx.next_ty);
    fx.next_ty += 1;
    fx.interns.intern_type(TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 52,
            },
            args: vec![elem_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: plain_js(id, None),
    });
    id
}

fn count_tpl_calls_and_objlits(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &str,
) -> (usize, usize, usize) {
    let name = JsName::from(fn_name);
    let func = funcs[&name].as_ref().unwrap();
    let interns = table[&name].jir.interns().unwrap();
    let mut rt_t = 0usize;
    let mut rt_d = 0usize;
    let mut objlits = 0usize;
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ObjLit) {
                objlits += 1;
            }
            if let Some(desc) = decode_extern_desc(op, interns) {
                if matches!(
                    desc.op,
                    JsOp::Method {
                        root: MemberRoot::Argument,
                        ..
                    }
                ) {
                    if desc.name == "t" {
                        rt_t += 1;
                    } else if desc.name == "d" {
                        rt_d += 1;
                    }
                }
            }
        }
    }
    (rt_t, rt_d, objlits)
}

/// Extracts synthesized `(root_tag, html_str, slot_ops, has_attrs)` tuples from `rt_plugins`
/// slot 10.
fn decode_injected_tpl_specs(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Vec<(String, String, Vec<u32>, bool)> {
    let pname = JsName::from("rt_plugins");
    let func = funcs[&pname].as_ref().unwrap();
    let interns = table[&pname].jir.interns().unwrap();
    let du = build_defs_and_uses(func);
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if !is_plugins_arrlit_op(op, func, interns, &du.defs) {
                continue;
            }
            let OpKind::Call { args, .. } = &op.kind else {
                continue;
            };
            let s10 = peel_value(func, interns, &du.defs, args[PLUGIN_SLOT_TPL_SPECS]);
            let Some((sbi, soi)) = du.defs[s10] else {
                return Vec::new();
            };
            let Some(s10_op) = func.blocks[sbi].op(soi) else {
                return Vec::new();
            };
            if call_host_intrinsic(s10_op, interns) != Some(HostIntrinsic::ArrLit) {
                return Vec::new();
            }
            let OpKind::Call {
                args: spec_vals, ..
            } = &s10_op.kind
            else {
                return Vec::new();
            };
            let mut out = Vec::new();
            for &sv in spec_vals {
                let (bi, oi) = du.defs[sv].unwrap();
                let sop = func.blocks[bi].op(oi).unwrap();
                let OpKind::Call { args: sa, .. } = &sop.kind else {
                    panic!("spec entry must be ArrLit");
                };
                assert_eq!(sa.len(), 5, "spec must have 5 fields");
                let root_tag = static_str_peeled(func, interns, &du.defs, sa[0]).unwrap();
                let html_str = static_str_peeled(func, interns, &du.defs, sa[1]).unwrap();
                let (obi, ooi) = du.defs[sa[2]].unwrap();
                let OpKind::Call { args: op_args, .. } = &func.blocks[obi].op(ooi).unwrap().kind
                else {
                    panic!("slot_ops must be ArrLit");
                };
                let slot_ops: Vec<u32> = op_args
                    .iter()
                    .map(|&a| const_u32_val(func, &interns.types, &du.defs, a).unwrap() as u32)
                    .collect();
                let has_attrs = !is_null_or_undef_val(func, interns, &du.defs, sa[3]);
                out.push((root_tag, html_str, slot_ops, has_attrs));
            }
            return out;
        }
    }
    Vec::new()
}

#[test]
fn static_template_synthesizes_multi_node_instrument_row() {
    for browser_only in [false, true] {
        let mut fx = MiniFixture::new(browser_only);
        fx.install_plugins(false);
        let js_str_ty = alloc_js_string_ty(&mut fx);
        let s_class = fx.interns.intern_str("className");
        let s_row_cls = fx.interns.intern_str("inst-row");
        let s_static_lbl = fx.interns.intern_str("USD");
        let s_get_sym = fx.interns.intern_str("getSym");
        let b_get_sym = fx.extern_global_call_bytes("getSym");

        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);

            let sym = MiniFixture::emit_extern_typed(
                &mut b,
                e,
                b_get_sym,
                s_get_sym,
                vec![raw],
                js_str_ty,
                910,
            );
            let sym_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![sym], JS_VAL, 911);
            let price_u32 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 42,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let price_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![price_u32], JS_VAL, 912);
            let lbl_s = b.op(e, OpKind::Const(ConstTree::Str(s_static_lbl)), REF_STR, O);
            let lbl_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![lbl_s], JS_VAL, 913);

            let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
            let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
            let row_cls_v = b.op(e, OpKind::Const(ConstTree::Str(s_row_cls)), REF_STR, O);

            let p_td0 = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, sym_e], JS_VAL, 914);
            let td0 = fx.emit_keyed_host_el(&mut b, e, "td", p_td0, None);

            let p_td1 = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, lbl_e], JS_VAL, 915);
            let td1 = fx.emit_keyed_host_el(&mut b, e, "td", p_td1, None);

            let p_td2 = fx.emit_marker(
                &mut b,
                e,
                fx.s_objlit,
                vec![k_cls, raw, k_ch, price_e],
                JS_VAL,
                916,
            );
            let td2 = fx.emit_keyed_host_el(&mut b, e, "td", p_td2, None);

            let cells = fx.emit_marker(&mut b, e, fx.s_arrlit, vec![td0, td1, td2], JS_VAL, 917);
            let p_tr = fx.emit_marker(
                &mut b,
                e,
                fx.s_objlit,
                vec![k_cls, row_cls_v, k_ch, cells],
                JS_VAL,
                918,
            );
            let tr = fx.emit_keyed_host_el(&mut b, e, "tr", p_tr, None);
            b.terminate(e, RTerm::Return(Some(tr)));
            fx.add_fn("instrument_row", body_id, b.finish(), &[], false);
        }
        fx.add_exported_root("InstrumentRow", "instrument_row", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        assert!(touched.contains(&JsName::from("instrument_row")));
        assert!(touched.contains(&JsName::from("rt_plugins")));

        let (rt_t, rt_d, objlits) =
            count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "instrument_row");
        if browser_only {
            assert_eq!((rt_t, rt_d, objlits), (0, 1, 0));
        } else {
            assert_eq!((rt_t, rt_d, objlits), (1, 0, 0));
        }

        let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);
        assert!(!null_slots[PLUGIN_SLOT_TPL_PLUGIN], "plug_tpl must stay");
        assert!(
            !null_slots[PLUGIN_SLOT_TPL_SPECS],
            "specs slot 10 must be populated"
        );
        assert!(refs.contains(&JsName::from("plug_tpl")));
        assert!(called.contains(&JsName::from("plug_tpl")));

        let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].0, "tr");
        assert_eq!(
            specs[0].1,
            "<tr class=\"inst-row\"><td><!----></td><td>USD</td><td><!----></td></tr>"
        );
        assert_eq!(specs[0].2, vec![0, 1, 0]);
        assert!(!specs[0].3, "no Attr/EnumAttr slots -> slot_attrs is null");
    }
}

#[test]
fn static_template_synthesizes_single_node_keyed_sheet_cell() {
    let mut fx = MiniFixture::new(false);
    fx.install_plugins(false);
    let s_class = fx.interns.intern_str("className");
    let s_cell_key = fx.interns.intern_str("c0");
    let s_data_col = fx.interns.intern_str("data-col");
    let s_html_for = fx.interns.intern_str("htmlFor");

    let body_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let val_u32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let val_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![val_u32], JS_VAL, 920);
        let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
        let k_dc = b.op(e, OpKind::Const(ConstTree::Str(s_data_col)), REF_STR, O);
        let k_for = b.op(e, OpKind::Const(ConstTree::Str(s_html_for)), REF_STR, O);
        let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
        let key_s = b.op(e, OpKind::Const(ConstTree::Str(s_cell_key)), REF_STR, O);
        let key_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![key_s], JS_VAL, 921);
        let props = fx.emit_marker(
            &mut b,
            e,
            fx.s_objlit,
            vec![k_cls, raw, k_dc, raw, k_for, raw, k_ch, val_e],
            JS_VAL,
            922,
        );
        let td = fx.emit_keyed_host_el(&mut b, e, "td", props, Some(key_e));
        b.terminate(e, RTerm::Return(Some(td)));
        fx.add_fn("sheet_cell_body", body_id, b.finish(), &[], false);
    }
    fx.add_exported_root("SheetCell", "sheet_cell_body", body_id);

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

    let (rt_t, rt_d, objlits) =
        count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "sheet_cell_body");
    assert_eq!((rt_t, rt_d, objlits), (1, 0, 0));

    let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].0, "td");
    assert_eq!(specs[0].1, "<td><!----></td>");
    assert_eq!(specs[0].2, vec![1, 3, 2, 0]);
    assert!(specs[0].3, "data-col and htmlFor require slot_attrs array");
}

#[test]
fn static_template_synthesizes_mixed_dynamic_phi_and_static_text_line_token() {
    let mut fx = MiniFixture::new(true);
    fx.install_plugins(false);
    let js_str_ty = alloc_js_string_ty(&mut fx);
    let s_class = fx.interns.intern_str("className");
    let s_space = fx.interns.intern_str(" ");
    let s_esc = fx.interns.intern_str("escape_html_str");
    let b_esc = fx.extern_global_call_bytes("escape_html_str");

    let body_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let b_ssr = b.block();
        let b_dom = b.block();
        let b_merge = b.block();
        let text_phi = b.block_param(b_merge, JS_VAL, O);

        let flag = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: b_ssr,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: b_dom,
                    args: vec![],
                },
            },
        );

        let esc =
            MiniFixture::emit_extern_typed(&mut b, b_ssr, b_esc, s_esc, vec![raw], js_str_ty, 930);
        let esc_v = fx.emit_marker(&mut b, b_ssr, fx.s_erase, vec![esc], JS_VAL, 931);
        b.terminate(
            b_ssr,
            RTerm::Goto(BlockTarget {
                block: b_merge,
                args: vec![esc_v],
            }),
        );

        let word_s = b.op(b_dom, OpKind::Const(ConstTree::Str(s_esc)), REF_STR, O);
        let word_v = fx.emit_marker(&mut b, b_dom, fx.s_erase, vec![word_s], JS_VAL, 932);
        b.terminate(
            b_dom,
            RTerm::Goto(BlockTarget {
                block: b_merge,
                args: vec![word_v],
            }),
        );

        let sp_s = b.op(b_merge, OpKind::Const(ConstTree::Str(s_space)), REF_STR, O);
        let sp_v = fx.emit_marker(&mut b, b_merge, fx.s_erase, vec![sp_s], JS_VAL, 933);
        let ch_arr = fx.emit_marker(
            &mut b,
            b_merge,
            fx.s_arrlit,
            vec![text_phi, sp_v],
            JS_VAL,
            934,
        );
        let k_cls = b.op(b_merge, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
        let k_ch = b.op(
            b_merge,
            OpKind::Const(ConstTree::Str(fx.s_children)),
            REF_STR,
            O,
        );
        let props = fx.emit_marker(
            &mut b,
            b_merge,
            fx.s_objlit,
            vec![k_cls, raw, k_ch, ch_arr],
            JS_VAL,
            935,
        );
        let span = fx.emit_keyed_host_el(&mut b, b_merge, "span", props, Some(raw));
        b.terminate(b_merge, RTerm::Return(Some(span)));
        fx.add_fn("line_token_body", body_id, b.finish(), &[], false);
    }
    fx.add_exported_root("LineToken", "line_token_body", body_id);

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

    let (rt_t, rt_d, objlits) =
        count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "line_token_body");
    assert_eq!((rt_t, rt_d, objlits), (0, 1, 0));

    let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].0, "span");
    assert_eq!(specs[0].1, "<span><!----> </span>");
    assert_eq!(specs[0].2, vec![1, 0]);
    assert!(!specs[0].3);
}

#[derive(Clone, Copy)]
enum TemplateRejectCase {
    StyleProp,
    RefProp,
    OnClickProp,
    SvgTag,
    InputTag,
    BoolChild,
    VecElementChild,
    CloneElementWithKey,
    TableDirectTr,
    ParagraphWithDiv,
    NestedAnchor,
}

#[test]
fn static_template_rejects_unsafe_shapes_fail_closed() {
    use TemplateRejectCase as Case;
    let cases = [
        (Case::StyleProp, "style prop"),
        (Case::RefProp, "ref prop"),
        (Case::OnClickProp, "onClick event handler"),
        (Case::SvgTag, "<svg> tag"),
        (Case::InputTag, "<input> tag"),
        (Case::BoolChild, "bool child"),
        (Case::VecElementChild, "Vec<Element> child"),
        (Case::CloneElementWithKey, "clone_element_with_key PropGet"),
        (Case::TableDirectTr, "<table><tr> nesting"),
        (Case::ParagraphWithDiv, "<p><div> nesting"),
        (Case::NestedAnchor, "<a><a> nesting"),
    ];

    for (case, label) in cases {
        let mut fx = MiniFixture::new(true);
        fx.install_plugins(false);
        let vec_el_ty = alloc_vec_ty(&mut fx, JS_VAL);
        let s_hi = fx.interns.intern_str("hi");
        let s_style = fx.interns.intern_str("style");
        let s_onclick = fx.interns.intern_str("onClick");
        let s_mk_vec = fx.interns.intern_str("mkVec");
        let b_mk_vec = fx.extern_global_call_bytes("mkVec");

        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let hi_s = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
            let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi_s], JS_VAL, 940);
            let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);

            let root_el = match case {
                Case::StyleProp => {
                    let k_st = b.op(e, OpKind::Const(ConstTree::Str(s_style)), REF_STR, O);
                    let p = fx.emit_marker(
                        &mut b,
                        e,
                        fx.s_objlit,
                        vec![k_st, raw, k_ch, hi_e],
                        JS_VAL,
                        941,
                    );
                    fx.emit_keyed_host_el(&mut b, e, "div", p, None)
                }
                Case::RefProp => {
                    let k_rf = b.op(e, OpKind::Const(ConstTree::Str(fx.s_ref)), REF_STR, O);
                    let p = fx.emit_marker(
                        &mut b,
                        e,
                        fx.s_objlit,
                        vec![k_rf, raw, k_ch, hi_e],
                        JS_VAL,
                        942,
                    );
                    fx.emit_keyed_host_el(&mut b, e, "div", p, None)
                }
                Case::OnClickProp => {
                    let k_oc = b.op(e, OpKind::Const(ConstTree::Str(s_onclick)), REF_STR, O);
                    let p = fx.emit_marker(
                        &mut b,
                        e,
                        fx.s_objlit,
                        vec![k_oc, raw, k_ch, hi_e],
                        JS_VAL,
                        943,
                    );
                    fx.emit_keyed_host_el(&mut b, e, "button", p, None)
                }
                Case::SvgTag => {
                    let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 944);
                    fx.emit_keyed_host_el(&mut b, e, "svg", p, None)
                }
                Case::InputTag => {
                    let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 945);
                    fx.emit_keyed_host_el(&mut b, e, "input", p, None)
                }
                Case::BoolChild => {
                    let bv = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W8,
                        }),
                        BOOL,
                        O,
                    );
                    let be = fx.emit_marker(&mut b, e, fx.s_erase, vec![bv], JS_VAL, 946);
                    let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, be], JS_VAL, 947);
                    fx.emit_keyed_host_el(&mut b, e, "span", p, None)
                }
                Case::VecElementChild => {
                    let vec_v = MiniFixture::emit_extern_typed(
                        &mut b,
                        e,
                        b_mk_vec,
                        s_mk_vec,
                        vec![raw],
                        vec_el_ty,
                        948,
                    );
                    let ve = fx.emit_marker(&mut b, e, fx.s_erase, vec![vec_v], JS_VAL, 949);
                    let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, ve], JS_VAL, 950);
                    fx.emit_keyed_host_el(&mut b, e, "div", p, None)
                }
                Case::CloneElementWithKey => {
                    let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 951);
                    let orig = fx.emit_keyed_host_el(&mut b, e, "span", p, None);
                    let k_to = b.op(e, OpKind::Const(ConstTree::Str(fx.s_typeof)), REF_STR, O);
                    let k_ty = b.op(e, OpKind::Const(ConstTree::Str(fx.s_type)), REF_STR, O);
                    let k_ky = b.op(e, OpKind::Const(ConstTree::Str(fx.s_key)), REF_STR, O);
                    let k_rf = b.op(e, OpKind::Const(ConstTree::Str(fx.s_ref)), REF_STR, O);
                    let k_pr = b.op(e, OpKind::Const(ConstTree::Str(fx.s_props)), REF_STR, O);
                    let g_to =
                        fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_to], JS_VAL, 952);
                    let g_ty =
                        fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_ty], JS_VAL, 953);
                    let g_rf =
                        fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_rf], JS_VAL, 954);
                    let g_pr =
                        fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_pr], JS_VAL, 955);
                    fx.emit_marker(
                        &mut b,
                        e,
                        fx.s_objlit,
                        vec![k_to, g_to, k_ty, g_ty, k_ky, raw, k_rf, g_rf, k_pr, g_pr],
                        JS_VAL,
                        956,
                    )
                }
                Case::TableDirectTr => {
                    let p_tr = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 957);
                    let tr = fx.emit_keyed_host_el(&mut b, e, "tr", p_tr, None);
                    let p_tb = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, tr], JS_VAL, 958);
                    fx.emit_keyed_host_el(&mut b, e, "table", p_tb, None)
                }
                Case::ParagraphWithDiv => {
                    let p_d = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 959);
                    let div = fx.emit_keyed_host_el(&mut b, e, "div", p_d, None);
                    let p_p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, div], JS_VAL, 960);
                    fx.emit_keyed_host_el(&mut b, e, "p", p_p, None)
                }
                Case::NestedAnchor => {
                    let p_in = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 961);
                    let inner_a = fx.emit_keyed_host_el(&mut b, e, "a", p_in, None);
                    let p_out =
                        fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, inner_a], JS_VAL, 962);
                    fx.emit_keyed_host_el(&mut b, e, "a", p_out, None)
                }
            };
            b.terminate(e, RTerm::Return(Some(root_el)));
            fx.add_fn("reject_body", body_id, b.finish(), &[], false);
        }
        fx.add_exported_root("RejectRoot", "reject_body", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

        let (rt_t, rt_d, _) = count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "reject_body");
        assert_eq!(
            (rt_t, rt_d),
            (0, 0),
            "{label}: unsafe template shape must fail closed"
        );
        let (null_slots, _, _) = inspect_plugin_slots(&fx.table, &fx.funcs);
        assert!(
            null_slots[PLUGIN_SLOT_TPL_PLUGIN],
            "{label}: plug_tpl must be pruned when 0 templates synthesized"
        );
        assert!(
            null_slots[PLUGIN_SLOT_TPL_SPECS],
            "{label}: specs slot 10 must remain Null"
        );
    }
}

#[test]
fn render_react_opt_out_forces_vdom_only_root_and_foreign_internal_child() {
    let mut fx = MiniFixture::new(true);
    fx.install_plugins(false);
    let b_us = fx.extern_call_bytes("react", "useState");
    let s_us = fx.interns.intern_str("useState");
    let s_reg_raw = fx.interns.intern_str("rt_reg_raw");
    let s_reg_react = fx.interns.intern_str("register_component_react");
    let s_reg_react_ssr = fx.interns.intern_str("register_component_react_with_ssr");
    let s_hi = fx.interns.intern_str("hello");

    // 1. Exported root with mode = 5 (`#[component(export, render = "react")]`).
    let react_root_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(react_root_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 970);
        let hi = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
        let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi], JS_VAL, 971);
        let el = fx.emit_host_el(&mut b, e, "div", Some(hi_e));
        b.terminate(e, RTerm::Return(Some(el)));
        fx.add_fn("react_only_body", react_root_id, b.finish(), &[], false);
    }
    fx.add_exported_root_with_mode("ReactOnlyRoot", "react_only_body", react_root_id, 5);

    // 2. Wrapper chain: `register_component_react_with_ssr` -> `register_component_react` -> `rt_reg_raw(..., false)`.
    let reg_react_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(reg_react_id, js_sig(vec![JS_VAL, REF_STR, REF_STR]));
        let e = FuncBuilder::ENTRY;
        let f_p = b.param(JS_VAL, O);
        let n_p = b.param(REF_STR, O);
        let id_p = b.param(REF_STR, O);
        let f_bool = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        let r = fx.emit_direct(
            &mut b,
            e,
            fx.reg_raw_id,
            s_reg_raw,
            vec![f_p, n_p, id_p, f_bool],
        );
        b.terminate(e, RTerm::Return(Some(r)));
        fx.add_fn(
            "register_component_react",
            reg_react_id,
            b.finish(),
            &["rt_reg_raw"],
            false,
        );
    }

    let reg_react_ssr_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(
            reg_react_ssr_id,
            js_sig(vec![JS_VAL, JS_VAL, REF_STR, REF_STR]),
        );
        let e = FuncBuilder::ENTRY;
        let f_p = b.param(JS_VAL, O);
        let _ssr_p = b.param(JS_VAL, O);
        let n_p = b.param(REF_STR, O);
        let id_p = b.param(REF_STR, O);
        let r = fx.emit_direct(&mut b, e, reg_react_id, s_reg_react, vec![f_p, n_p, id_p]);
        b.terminate(e, RTerm::Return(Some(r)));
        fx.add_fn(
            "register_component_react_with_ssr",
            reg_react_ssr_id,
            b.finish(),
            &["register_component_react"],
            false,
        );
    }

    // 3. Internal `#[component(render = "react")]` child registered via `register_component_react_with_ssr`.
    let react_child_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(react_child_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 972);
        let el = fx.emit_host_el(&mut b, e, "span", None);
        b.terminate(e, RTerm::Return(Some(el)));
        fx.add_fn("react_child_body", react_child_id, b.finish(), &[], false);
    }

    let rc_cb_ty =
        fx.add_forwarding_cb_closure("react_child__cb", "react_child_body", react_child_id);

    let rc_once_seed = fx.alloc_id();
    let rc_once_ty = fx.alloc_closure_ty(rc_once_seed);
    let rc_once_id =
        fx.register_closure_item("react_child__once", rc_once_ty, rc_once_seed.definition);
    {
        let mut b = FuncBuilder::new(rc_once_id, js_sig(vec![rc_once_ty]));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(rc_once_ty, O);
        let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), rc_cb_ty, O);
        let js_fn = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 973);
        let null_ssr = fx.emit_marker(&mut b, e, fx.s_null, vec![], JS_VAL, 974);
        let nm = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
        let reg = fx.emit_direct(
            &mut b,
            e,
            reg_react_ssr_id,
            s_reg_react_ssr,
            vec![js_fn, null_ssr, nm, nm],
        );
        b.terminate(e, RTerm::Return(Some(reg)));
        fx.add_fn(
            "react_child__once",
            rc_once_id,
            b.finish(),
            &["register_component_react_with_ssr", "react_child__cb"],
            false,
        );
    }

    // 4. Parent island rendering the `render = "react"` child inside >= 3 host elements -> HybridDom!
    let parent_id = fx.alloc_id();
    {
        let mut b = FuncBuilder::new(parent_id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let _raw = b.param(JS_VAL, O);
        let once_v = b.op(e, OpKind::Const(ConstTree::Unit), rc_once_ty, O);
        let comp = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 975);
        let cel = fx.emit_comp_el(&mut b, e, comp);
        let h1 = fx.emit_host_el(&mut b, e, "section", Some(cel));
        let h2 = fx.emit_host_el(&mut b, e, "main", Some(h1));
        let h3 = fx.emit_host_el(&mut b, e, "div", Some(h2));
        b.terminate(e, RTerm::Return(Some(h3)));
        fx.add_fn(
            "hybrid_parent_body",
            parent_id,
            b.finish(),
            &["react_child__once"],
            false,
        );
    }
    fx.add_exported_root("HybridParent", "hybrid_parent_body", parent_id);

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

    let export_fn = fx.funcs[&JsName::from("ReactOnlyRoot")].as_ref().unwrap();
    let export_interns = fx.table[&JsName::from("ReactOnlyRoot")]
        .jir
        .interns()
        .unwrap();
    let calls_direct_body = export_fn.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } if export_interns.str(*link_name) == Some("react_only_body")
            )
        })
    });
    assert!(
        calls_direct_body,
        "mode 5 exported root must bypass dom_island_dispatch via direct body call"
    );
    let (orig_us, rt_us, guards) = count_hook_shapes(&fx.table, &fx.funcs, "react_only_body", "us");
    assert_eq!((orig_us, rt_us, guards), (1, 0, 0));
    assert_eq!(
        count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "react_only_body").0,
        0
    );
    assert_eq!(
        count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "react_only_body").1,
        0
    );

    let child_once_fn = fx.funcs[&JsName::from("react_child__once")]
        .as_ref()
        .unwrap();
    let child_once_interns = fx.table[&JsName::from("react_child__once")]
        .jir
        .interns()
        .unwrap();
    let tagged_dom = child_once_fn.blocks.iter().any(|blk| {
        blk.all_ops()
            .any(|op| call_host_intrinsic(op, child_once_interns) == Some(HostIntrinsic::PropSet))
    });
    assert!(
        !tagged_dom,
        "render = \"react\" internal child must never be tagged __mires_dom = 1"
    );
    let (c_orig_us, c_rt_us, c_guards) =
        count_hook_shapes(&fx.table, &fx.funcs, "react_child_body", "us");
    assert_eq!((c_orig_us, c_rt_us, c_guards), (1, 0, 0));

    let parent_export = fx.funcs[&JsName::from("HybridParent")].as_ref().unwrap();
    let parent_interns = fx.table[&JsName::from("HybridParent")]
        .jir
        .interns()
        .unwrap();
    let calls_hybrid = parent_export.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } if parent_interns.str(*link_name) == Some("rt_run_hybrid")
            )
        })
    });
    assert!(
        calls_hybrid,
        "parent island wrapping render=\"react\" child must classify as HybridDom"
    );
    let (null_slots, _, _) = inspect_plugin_slots(&fx.table, &fx.funcs);
    assert!(
        !null_slots[PLUGIN_SLOT_PORTAL],
        "HybridDom parent wrapping render=\"react\" child must retain portal plugin"
    );
    assert!(
        null_slots[PLUGIN_SLOT_CHILD],
        "no Direct-DOM children exist so child plugin must be pruned"
    );
}

#[test]
fn react_report_captures_renderers_reasons_and_plugins() {
    let mut fx = MiniFixture::new(false);
    fx.install_plugins(false);
    let b_us = fx.extern_call_bytes("react", "useState");
    let s_us = fx.interns.intern_str("useState");
    let s_hi = fx.interns.intern_str("hello");

    for (fn_name, export_name, mode, salt) in [
        ("pure_body", "PureApp", 0u32, 980u64),
        ("forced_body", "ForcedApp", 5u32, 982u64),
    ] {
        let id = fx.alloc_id();
        let mut b = FuncBuilder::new(id, js_sig(vec![JS_VAL]));
        let e = FuncBuilder::ENTRY;
        let raw = b.param(JS_VAL, O);
        let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], salt);
        let hi = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
        let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi], JS_VAL, salt + 1);
        let el = fx.emit_host_el(&mut b, e, "div", Some(hi_e));
        b.terminate(e, RTerm::Return(Some(el)));
        fx.add_fn(fn_name, id, b.finish(), &[], false);
        fx.add_exported_root_with_mode(export_name, fn_name, id, mode);
    }

    fx.sync_all_interns();
    let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
    let mut stats = super::super::ReactMemoPassStats::default();
    stats.memo_scopes_by_fn.insert(JsName::from("pure_body"), 2);
    stats.keyed_lists_by_fn.insert(JsName::from("pure_body"), 1);
    stats.callbacks_by_fn.insert(JsName::from("pure_body"), 3);
    let out = run_with_report(
        &mut fx.table,
        &mut fx.funcs,
        &fx.live,
        &fx.items,
        &facts,
        &stats,
    );
    let rep = out.report.expect("expected ReactArtifactReport");
    assert_eq!(rep.schema, REACT_REPORT_SCHEMA);
    assert_eq!(rep.components.len(), 2);
    let forced = rep
        .components
        .iter()
        .find(|c| c.name == "ForcedApp")
        .expect("ForcedApp component");
    assert_eq!(forced.role, ReactComponentRole::ExportedRoot);
    assert_eq!(forced.renderer, ReactRenderer::ReactVdom);
    assert_eq!(forced.reason, Some(ReactRendererReason::ForcedReactAttr));
    let pure = rep
        .components
        .iter()
        .find(|c| c.name == "PureApp")
        .expect("PureApp component");
    assert_eq!(pure.role, ReactComponentRole::ExportedRoot);
    assert_eq!(pure.renderer, ReactRenderer::DirectDom);
    assert_eq!(pure.reason, None);
    assert_eq!(pure.memo_scopes, 2);
    assert_eq!(pure.keyed_lists, 1);
    assert_eq!(pure.callbacks_stabilized, 3);
}

#[test]
fn callback_scoped_traces_hooks_island_rewrites_and_browser_dom_only() {
    for browser_only in [false, true] {
        let mut fx = MiniFixture::new(browser_only);
        fx.install_plugins(false);
        let b_us = fx.extern_call_bytes("react", "useState");
        let b_ext_store = fx.extern_call_bytes("react", "useSyncExternalStore");
        let s_us = fx.interns.intern_str("useState");
        let s_ext = fx.interns.intern_str("useSyncExternalStore");
        let s_cb_scoped = fx
            .interns
            .intern_str(HostIntrinsic::CallbackScoped.section_name());
        let s_call_once = fx.interns.intern_str("use_state_call_once");
        let s_use_state_wrap = fx.interns.intern_str("use_state_wrapper");

        // 1. `use_state_call_once(raw_cb) -> react::useState(raw_cb)`
        let call_once_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(call_once_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let cb = b.param(JS_VAL, O);
            let res = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![cb], 990);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn("use_state_call_once", call_once_id, b.finish(), &[], false);
        }

        // 2. `scoped_init_clos(env) -> undefined` (arg 0 of `CallbackScoped`)
        let init_seed = fx.alloc_id();
        let init_ty = fx.alloc_closure_ty(init_seed);
        let init_id = fx.register_closure_item("scoped_init_clos", init_ty, init_seed.definition);
        {
            let mut b = FuncBuilder::new(init_id, js_sig(vec![init_ty]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(init_ty, O);
            let undef = fx.emit_marker(&mut b, e, fx.s_null, vec![], JS_VAL, 991);
            b.terminate(e, RTerm::Return(Some(undef)));
            fx.add_fn("scoped_init_clos", init_id, b.finish(), &[], false);
        }

        // 3. `scoped_scope_clos(env, wrapped_cb) -> use_state_call_once(wrapped_cb)` (arg 1)
        let scope_seed = fx.alloc_id();
        let scope_ty = fx.alloc_closure_ty(scope_seed);
        let scope_id =
            fx.register_closure_item("scoped_scope_clos", scope_ty, scope_seed.definition);
        {
            let mut b = FuncBuilder::new(scope_id, js_sig(vec![scope_ty, JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(scope_ty, O);
            let wrapped = b.param(JS_VAL, O);
            let res = fx.emit_direct(&mut b, e, call_once_id, s_call_once, vec![wrapped]);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn(
                "scoped_scope_clos",
                scope_id,
                b.finish(),
                &["use_state_call_once"],
                false,
            );
        }

        // 4. `use_state_wrapper() -> CallbackScoped(scoped_init_clos, scoped_scope_clos)`
        let wrap_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(wrap_id, js_sig(vec![]));
            let e = FuncBuilder::ENTRY;
            let init_v = b.op(
                e,
                OpKind::Aggregate {
                    ty: init_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                init_ty,
                O,
            );
            let scope_v = b.op(
                e,
                OpKind::Aggregate {
                    ty: scope_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                scope_ty,
                O,
            );
            let pair = fx.emit_marker(&mut b, e, s_cb_scoped, vec![init_v, scope_v], JS_VAL, 992);
            b.terminate(e, RTerm::Return(Some(pair)));
            fx.add_fn(
                "use_state_wrapper",
                wrap_id,
                b.finish(),
                &["scoped_init_clos", "scoped_scope_clos"],
                false,
            );
        }

        // 5. `pure_body(raw) -> { use_state_wrapper(); <div /> }`
        let pure_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(pure_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _raw = b.param(JS_VAL, O);
            let _pair = fx.emit_direct(&mut b, e, wrap_id, s_use_state_wrap, vec![]);
            let el = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn(
                "pure_body",
                pure_id,
                b.finish(),
                &["use_state_wrapper"],
                false,
            );
        }
        fx.add_exported_root_with_mode("ScopedPureApp", "pure_body", pure_id, 0);

        // 6. Negative control: unsupported hook (`useSyncExternalStore`) inside `CallbackScoped`
        //    scope closure must fail closed to `ReactVdom` with `UnsupportedHook`.
        let bad_scope_seed = fx.alloc_id();
        let bad_scope_ty = fx.alloc_closure_ty(bad_scope_seed);
        let bad_scope_id = fx.register_closure_item(
            "bad_scoped_scope_clos",
            bad_scope_ty,
            bad_scope_seed.definition,
        );
        {
            let mut b = FuncBuilder::new(bad_scope_id, js_sig(vec![bad_scope_ty, JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(bad_scope_ty, O);
            let wrapped = b.param(JS_VAL, O);
            let res = MiniFixture::emit_extern(&mut b, e, b_ext_store, s_ext, vec![wrapped], 993);
            b.terminate(e, RTerm::Return(Some(res)));
            fx.add_fn(
                "bad_scoped_scope_clos",
                bad_scope_id,
                b.finish(),
                &[],
                false,
            );
        }
        let bad_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(bad_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _raw = b.param(JS_VAL, O);
            let init_v = b.op(
                e,
                OpKind::Aggregate {
                    ty: init_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                init_ty,
                O,
            );
            let bad_scope_v = b.op(
                e,
                OpKind::Aggregate {
                    ty: bad_scope_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                bad_scope_ty,
                O,
            );
            let _res = fx.emit_marker(
                &mut b,
                e,
                s_cb_scoped,
                vec![init_v, bad_scope_v],
                JS_VAL,
                994,
            );
            let el = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn(
                "bad_body",
                bad_id,
                b.finish(),
                &["scoped_init_clos", "bad_scoped_scope_clos"],
                false,
            );
        }
        fx.add_exported_root_with_mode("ScopedBadApp", "bad_body", bad_id, 0);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        assert!(
            facts
                .calls_react_hook
                .contains(&JsName::from("use_state_wrapper")),
            "calls_react_hook must propagate through CallbackScoped scope closure"
        );
        assert!(
            facts
                .unconditional_custom_hooks
                .contains(&JsName::from("use_state_wrapper")),
            "unconditional_custom_hooks must propagate through CallbackScoped scope closure"
        );

        let out = run_with_report(
            &mut fx.table,
            &mut fx.funcs,
            &fx.live,
            &fx.items,
            &facts,
            &super::super::ReactMemoPassStats::default(),
        );
        assert!(
            out.touched.contains(&JsName::from("use_state_call_once")),
            "hook called inside CallbackScoped scope closure must be rewritten (browser_only={browser_only})"
        );
        let (react_hooks, rt_methods, truthy_guards) =
            count_hook_shapes(&fx.table, &fx.funcs, "use_state_call_once", "us");
        if browser_only {
            assert_eq!(
                (react_hooks, rt_methods, truthy_guards),
                (0, 1, 0),
                "browser-dom-only must rewrite CallbackScoped-exclusive useState directly to rt.us"
            );
        } else {
            assert_eq!(
                (react_hooks, rt_methods, truthy_guards),
                (1, 1, 1),
                "default mode must guard CallbackScoped useState with rt.a ? rt.us : useState"
            );
        }

        let rep = out.report.expect("expected ReactArtifactReport");
        let pure = rep
            .components
            .iter()
            .find(|c| c.name == "ScopedPureApp")
            .expect("ScopedPureApp report");
        assert_eq!(pure.renderer, ReactRenderer::DirectDom);
        let bad = rep
            .components
            .iter()
            .find(|c| c.name == "ScopedBadApp")
            .expect("ScopedBadApp report");
        assert_eq!(bad.renderer, ReactRenderer::ReactVdom);
        assert_eq!(bad.reason, Some(ReactRendererReason::UnsupportedHook));
    }
}
