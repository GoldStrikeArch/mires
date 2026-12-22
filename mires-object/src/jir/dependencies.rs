//! Potential item references in a verified semantic body, independent of baseline text.

use std::collections::BTreeSet;

use super::interns::StrId;
use super::semantic::*;

impl Body {
    /// Named items a lowering of this body may need. Final emitted references decide retention.
    pub fn link_dependencies(&self) -> BTreeSet<StrId> {
        let mut scan = Dependencies::default();
        match self {
            Body::Function(func) => {
                for block in &func.blocks {
                    for statement in &block.statements {
                        match &statement.kind {
                            StatementKind::Assign { value, .. } => scan.rvalue(value),
                            StatementKind::Assume(value) => scan.operand(value),
                            StatementKind::CopyNonOverlapping {
                                source,
                                destination,
                                count,
                            } => {
                                for value in [source, destination, count] {
                                    scan.operand(value);
                                }
                            }
                            StatementKind::SetDiscriminant { .. }
                            | StatementKind::StorageLive(_)
                            | StatementKind::StorageDead(_)
                            | StatementKind::Nop => {}
                        }
                    }
                    match &block.terminator {
                        Terminator::Call(call) => {
                            for arg in &call.arguments {
                                scan.operand(arg);
                            }
                            match &call.callee {
                                Callee::Direct(item) => scan.item(*item),
                                Callee::Foreign { symbol, .. } => {
                                    scan.names.insert(*symbol);
                                }
                                Callee::Indirect { function, .. } => {
                                    scan.operand(function);
                                }
                                Callee::Intrinsic {
                                    fallback: Some(item),
                                    ..
                                } => scan.item(*item),
                                Callee::Intrinsic { fallback: None, .. }
                                | Callee::Virtual { .. }
                                | Callee::Runtime { .. }
                                | Callee::Nop => {}
                            }
                            if let CallSemantic::Host(host) = &call.semantic {
                                scan.host(host);
                            }
                        }
                        Terminator::Drop { glue, .. } => scan.drop(*glue),
                        Terminator::Switch { discriminant, .. } => scan.operand(discriminant),
                        Terminator::Assert {
                            condition, message, ..
                        } => {
                            scan.operand(condition);
                            message.for_each_operand(|value| scan.operand(value));
                        }
                        Terminator::Goto(_)
                        | Terminator::Return
                        | Terminator::Unreachable
                        | Terminator::UnwindResume
                        | Terminator::UnwindTerminate(_)
                        | Terminator::FalseEdge { .. }
                        | Terminator::FalseUnwind { .. } => {}
                    }
                }
            }
            Body::Static(static_body) => scan.tree(&static_body.init),
            Body::Vtable(vtable) => {
                if let Some(drop_fn) = vtable.drop_in_place {
                    scan.item(drop_fn);
                }
                for method in &vtable.methods {
                    match method {
                        VtableMethod::Method(item) => scan.item(*item),
                        VtableMethod::TraitVPtr(name) => {
                            scan.names.insert(*name);
                        }
                        VtableMethod::Vacant => {}
                    }
                }
            }
        }
        scan.names
    }
}

#[derive(Default)]
struct Dependencies {
    names: BTreeSet<StrId>,
}

impl Dependencies {
    fn item(&mut self, item: DirectItemRef) {
        self.names.insert(item.link_name);
    }
    fn drop(&mut self, glue: DropGlue) {
        match glue {
            DropGlue::Direct(item) => self.item(item),
            DropGlue::None | DropGlue::Dynamic => {}
        }
    }
    fn global(&mut self, global: GlobalReference) {
        match global {
            GlobalReference::Function(item) => self.item(item),
            GlobalReference::Static(target) => {
                self.names.insert(target.link_name);
            }
            GlobalReference::Type(_) => {}
        }
    }
    fn tree(&mut self, tree: &ConstTree) {
        let mut work = vec![tree];
        while let Some(tree) = work.pop() {
            match tree {
                ConstTree::Global { target, .. } => self.global(*target),
                ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                    self.names.insert(target.link_name);
                }
                ConstTree::Aggregate(fields)
                | ConstTree::Variant { fields, .. }
                | ConstTree::Slice(fields)
                | ConstTree::ConstSlot {
                    elements: fields, ..
                } => work.extend(fields),
                ConstTree::Reference(value) => work.push(value),
                ConstTree::Dyn { data, vtable, .. } => {
                    self.names.insert(*vtable);
                    work.push(data);
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Address(_)
                | ConstTree::SliceAddress { .. } => {}
            }
        }
    }
    fn operand(&mut self, operand: &Operand) {
        match &operand.kind {
            OperandKind::Constant(constant) => match constant {
                Constant::Pointer { target, .. } => self.global(*target),
                Constant::Memory(tree) => self.tree(tree),
                Constant::ZeroSized | Constant::Scalar { .. } | Constant::String(_) => {}
            },
            OperandKind::Copy(_) | OperandKind::Move(_) | OperandKind::RuntimeCheck(_) => {}
        }
    }
    fn rvalue(&mut self, value: &Rvalue) {
        match value {
            Rvalue::Use(value)
            | Rvalue::Repeat { value, .. }
            | Rvalue::Cast { value, .. }
            | Rvalue::Unary { value, .. }
            | Rvalue::WrapUnsafeBinder(value) => self.operand(value),
            Rvalue::Binary { left, right, .. } => {
                self.operand(left);
                self.operand(right);
            }
            Rvalue::Aggregate { operands, .. } => {
                for value in operands {
                    self.operand(value);
                }
            }
            Rvalue::Reference { .. }
            | Rvalue::RawPointer { .. }
            | Rvalue::Discriminant(_)
            | Rvalue::CopyForDeref(_)
            | Rvalue::Reborrow { .. } => {}
        }
    }
    fn host(&mut self, host: &HostPayload) {
        match host {
            HostPayload::Marker { helpers, .. } => {
                for (_, item) in helpers {
                    self.item(*item);
                }
            }
            HostPayload::Extern(_) | HostPayload::Block(_) | HostPayload::Map { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::num::NonZeroU64;

    use crate::index_vec::IndexVec;
    use crate::jir::origin::CallerLocation;
    use crate::jir::types::VariantIdx;

    fn fn_body(blocks: Vec<BasicBlock>) -> Body {
        Body::Function(FnBody {
            item: item(0).item,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: TypeId(1),
                abi: Default::default(),
            },
            locals: IndexVec::new(),
            blocks: IndexVec::from(blocks),
        })
    }
    fn static_body(init: ConstTree) -> Body {
        Body::Static(StaticBody {
            item: item(0).item,
            ty: TypeId(1),
            init,
            mutable: false,
        })
    }
    fn item(id: u32) -> DirectItemRef {
        DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: id.into(),
                },
                instantiation: 0,
            },
            link_name: StrId(id),
        }
    }
    fn global(id: u32) -> ConstTree {
        ConstTree::Global {
            target: GlobalReference::Function(item(id)),
            offset: 0,
        }
    }
    fn operand(id: u32) -> Operand {
        Operand {
            ty: TypeId(1),
            kind: OperandKind::Constant(Constant::Memory(global(id))),
        }
    }
    fn names(ids: &[u32]) -> BTreeSet<StrId> {
        ids.iter().copied().map(StrId).collect()
    }

    #[test]
    fn constant_item_references_do_not_confuse_strings_with_link_names() {
        let init = ConstTree::Aggregate(vec![
            ConstTree::Str(StrId(90)),
            ConstTree::Reference(Box::new(ConstTree::ConstSlot {
                index: 1,
                elements: vec![
                    global(1),
                    global(1),
                    ConstTree::Variant {
                        variant: VariantIdx(0),
                        fields: vec![ConstTree::Global {
                            target: GlobalReference::Static(StaticRef {
                                definition: item(2).item.definition,
                                link_name: StrId(2),
                            }),
                            offset: 4,
                        }],
                    },
                ],
            })),
        ]);
        assert_eq!(static_body(init).link_dependencies(), names(&[1, 2]));
        assert_eq!(
            Body::Vtable(VtableBody {
                item: item(0).item,
                concrete: TypeId(1),
                trait_ref: None,
                drop_in_place: Some(item(3)),
                size: 6,
                align: NonZeroU64::new(4).unwrap(),
                methods: vec![
                    VtableMethod::Method(item(4)),
                    VtableMethod::TraitVPtr(StrId(5)),
                    VtableMethod::Vacant,
                ],
            })
            .link_dependencies(),
            names(&[3, 4, 5])
        );
    }

    #[test]
    fn cleanup_and_host_metadata_add_edges_without_baseline_declarations() {
        let place = Place {
            local: LocalId(0),
            projection: vec![],
            ty: TypeId(1),
        };
        let body = fn_body(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place.clone(),
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Tuple,
                            result: TypeId(1),
                            operands: vec![operand(6)],
                        },
                    },
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: StrId(90),
                        types: vec![],
                        fallback: Some(item(8)),
                    },
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: StrId(91),
                        def: item(0).item.definition,
                        helpers: vec![(StrId(92), item(11))],
                    }),
                    arguments: vec![operand(9)],
                    destination: place.clone(),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Cleanup(BlockId(1)),
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(operand(7)),
                        signature: TypeId(1),
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: place.clone(),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::Drop {
                    place,
                    target: BlockId(2),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(item(12)),
                },
            },
        ]);
        assert_eq!(body.link_dependencies(), names(&[6, 7, 8, 9, 11, 12]));
    }

    #[test]
    fn dyn_const_records_vtable_and_nested_data_dependencies() {
        let init = ConstTree::Dyn {
            data: Box::new(global(41)),
            concrete: TypeId(1),
            vtable: StrId(42),
        };
        assert_eq!(static_body(init).link_dependencies(), names(&[41, 42]));
    }

    #[test]
    fn static_field_const_records_static_dependency() {
        use super::super::semantic::StaticStep;
        let init = ConstTree::Dyn {
            data: Box::new(ConstTree::StaticField {
                target: StaticRef {
                    definition: item(0).item.definition,
                    link_name: StrId(51),
                },
                path: NonEmpty::new(StaticStep::Field(StrId(52)), vec![StaticStep::Index(1)]),
            }),
            concrete: TypeId(1),
            vtable: StrId(53),
        };
        assert_eq!(static_body(init).link_dependencies(), names(&[51, 53]));
    }
}
