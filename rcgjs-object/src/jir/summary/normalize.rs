//! Canonical body normalization and normalized semantic hashing.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::hash::{Hash128, Hasher128};
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{SourceFact, SourceFactId};
use crate::jir::semantic::{
    AbiSignature, AssertMessage, BasicBlock, BlockId, Body, Call, CallSemantic, Callee, ConstTree,
    Constant, DirectItemRef, DropGlue, FnBody, GlobalReference, HostPayload, LocalId, LocalRole,
    Operand, OperandKind, Place, Projection, Rvalue, Signature, SpreadArgument, Statement,
    StatementKind, StaticBody, StaticRef, StaticStep, Terminator, Unwind, VtableBody, VtableMethod,
};
use crate::jir::JIR_SCHEMA;

/// A body rewritten into the one canonical form two objects have to agree on.
///
/// [`super::ItemSummary::body_hash`] is the hash of the body's *postcard bytes*: it addresses the
/// blob in S3 and answers "are these the same bytes", which is what a content-addressed blob table
/// needs and what a dedup rule must not use. Two crates that codegen one monomorphic item run the
/// same MIR through the same encoder, but not necessarily through the same MIR pipeline: the
/// sysroot is built with `-Zinline-mir` and an application crate is not, and the passes that do
/// run leave different numbers of storage markers, nops, false edges, dead blocks and dead locals
/// behind. Hashing raw bytes would treat semantically identical bodies as conflicts.
///
/// The normal form drops exactly what cannot change what the body does:
///
/// 1. `StatementKind::{StorageLive, StorageDead, Nop}` are dropped. Storage markers are liveness
///    annotations for a stack the JavaScript lowering does not have, and a nop is a hole a pass
///    left.
/// 2. `Terminator::FalseEdge { real, .. }` and `Terminator::FalseUnwind { real, .. }` become
///    `Goto(real)`. Both exist for borrowck; the imaginary edge and the false unwind edge are not
///    taken at run time.
/// 3. Blocks are renumbered in reverse postorder from the entry block over the successor relation
///    *after* (2), so two identical CFGs numbered differently normalize equal. Blocks the walk does
///    not reach are dropped: a pass that made a block unreachable and a pass that also deleted it
///    agree here.
/// 4. Locals are renumbered: the return local and the arguments first, in declaration order (their
///    positions are ABI), then every other local in the order of its first mention in the walk of
///    (3). A local no surviving statement mentions is dropped.
/// 5. Origins take no part: they are not in [`Body`] at all. The one source position a body carries
///    semantically, `Call::track_caller`, is kept — it is spelled into a `Location` value.
/// 6. Interned strings, byte blobs and source facts are re-interned **by content** in first-mention
///    order and hashed as content, so ids assigned by two different codegen units compare equal.
/// 7. Types are [`crate::jir::semantic::TypeId`]s, which are already global stable hashes, and are
///    hashed as they are.
///
/// The result is a [`Body`] again, so a tool can walk two normal forms in parallel and name the
/// first field that differs; see `examples/jir-conflicts.rs`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizedBody {
    /// The rewritten body. Its [`StrId`]/[`BytesId`]/[`SourceFactId`]s index the tables below, not
    /// the object's interns.
    pub body: Body,
    /// The strings the body mentions, in first-mention order.
    pub strings: Vec<String>,
    /// The byte blobs the body mentions, in first-mention order.
    pub bytes: Vec<Vec<u8>>,
    /// The source facts the body mentions, in first-mention order. Their `file` is an index into
    /// [`NormalizedBody::strings`].
    pub source_facts: Vec<SourceFact>,
}

/// The digest of a body's normal form: the hash the linker's identity rule compares.
///
/// See [`NormalizedBody`] for what the normal form is and why the blob hash cannot be used here.
pub fn semantic_hash(body: &Body, interns: &Interns) -> Hash128 {
    NormalizedBody::of(body, interns).hash()
}

impl NormalizedBody {
    /// Normalizes `body`. `interns` resolves the ids the body carries; an id the tables do not
    /// describe re-interns as a distinct placeholder rather than failing, so a truncated intern
    /// table degrades into "these two bodies differ" and never into a panic.
    pub fn of(body: &Body, interns: &Interns) -> NormalizedBody {
        Normalizer::new(interns).run(body)
    }

    /// The digest. Domain-separated, then the postcard bytes of the rewritten body, then the
    /// content tables with their lengths, so no two normal forms share a byte stream.
    pub fn hash(&self) -> Hash128 {
        let mut hasher = Hasher128::new();
        hasher.write(HASH_DOMAIN);
        hasher.write(&(JIR_SCHEMA as u64).to_le_bytes());
        let encoded = postcard::to_allocvec(&self.body)
            .expect("postcard serialization of normalized body is infallible");
        hasher.write(&(encoded.len() as u64).to_le_bytes());
        hasher.write(&encoded);
        hasher.write(&(self.strings.len() as u64).to_le_bytes());
        for string in &self.strings {
            hasher.write(&(string.len() as u64).to_le_bytes());
            hasher.write(string.as_bytes());
        }
        hasher.write(&(self.bytes.len() as u64).to_le_bytes());
        for blob in &self.bytes {
            hasher.write(&(blob.len() as u64).to_le_bytes());
            hasher.write(blob);
        }
        hasher.write(&(self.source_facts.len() as u64).to_le_bytes());
        for fact in &self.source_facts {
            hasher.write(&fact.file.0.to_le_bytes());
            hasher.write(&fact.line.to_le_bytes());
            hasher.write(&fact.col.to_le_bytes());
        }
        hasher.finish()
    }

    /// The string behind a normalized [`StrId`].
    pub fn str(&self, id: StrId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(String::as_str)
    }
}

/// Domain separation, so a normalized body hash can never collide with a blob hash by accident.
const HASH_DOMAIN: &[u8] = b"rcgjs.jir.body.normalized\0";

trait RawId: Copy + Eq {
    fn raw(self) -> u32;
}

impl RawId for StrId {
    #[inline]
    fn raw(self) -> u32 {
        self.0
    }
}

impl RawId for BytesId {
    #[inline]
    fn raw(self) -> u32 {
        self.0
    }
}

impl RawId for SourceFactId {
    #[inline]
    fn raw(self) -> u32 {
        self.0
    }
}

const SMALL_MAP_LINEAR_LIMIT: usize = 16;

/// Small-to-large deterministic lookup map for per-body intern ID remapping.
///
/// Allocates nothing when empty, uses a compact linear scan for the typical small number of
/// distinct intern references per function, and promotes to an open-addressed table for large
/// bodies. Never iterated, so insertion/hash layout cannot affect output determinism.
enum SmallIdMap<K, V> {
    Linear(Vec<(K, V)>),
    Table {
        slots: Vec<Option<(K, V)>>,
        len: usize,
    },
}

impl<K: RawId, V: Copy> SmallIdMap<K, V> {
    fn new() -> Self {
        Self::Linear(Vec::new())
    }

    #[inline]
    fn get(&self, key: K) -> Option<V> {
        match self {
            Self::Linear(entries) => entries.iter().find_map(|&(k, v)| (k == key).then_some(v)),
            Self::Table { slots, .. } => {
                let mask = slots.len() - 1;
                let mut idx = (key.raw().wrapping_mul(2_654_435_761) as usize) & mask;
                loop {
                    match slots[idx] {
                        Some((k, v)) if k == key => return Some(v),
                        Some(_) => idx = (idx + 1) & mask,
                        None => return None,
                    }
                }
            }
        }
    }

    fn insert(&mut self, key: K, value: V) {
        match self {
            Self::Linear(entries) => {
                for (k, v) in entries.iter_mut() {
                    if *k == key {
                        *v = value;
                        return;
                    }
                }
                if entries.len() < SMALL_MAP_LINEAR_LIMIT {
                    entries.push((key, value));
                    return;
                }
                let mut slots = vec![None; 64];
                let mut len = 0usize;
                for (k, v) in entries.drain(..) {
                    Self::table_insert(&mut slots, &mut len, k, v);
                }
                Self::table_insert(&mut slots, &mut len, key, value);
                *self = Self::Table { slots, len };
            }
            Self::Table { slots, len } => {
                if (*len + 1) * 2 > slots.len() {
                    let mut next = vec![None; slots.len() * 2];
                    let mut next_len = 0usize;
                    for (k, v) in slots.drain(..).flatten() {
                        Self::table_insert(&mut next, &mut next_len, k, v);
                    }
                    *slots = next;
                    *len = next_len;
                }
                Self::table_insert(slots, len, key, value);
            }
        }
    }

    fn table_insert(slots: &mut [Option<(K, V)>], len: &mut usize, key: K, value: V) {
        let mask = slots.len() - 1;
        let mut idx = (key.raw().wrapping_mul(2_654_435_761) as usize) & mask;
        loop {
            match &mut slots[idx] {
                Some((k, v)) if *k == key => {
                    *v = value;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((key, value));
                    *len += 1;
                    return;
                }
            }
        }
    }
}

/// The rewriting state: one pass over a body, assigning dense ids as it goes.
struct Normalizer<'a> {
    interns: &'a Interns,
    blocks: Vec<Option<BlockId>>,
    blocks_overflow: BTreeMap<BlockId, BlockId>,
    locals: Vec<Option<LocalId>>,
    locals_overflow: BTreeMap<LocalId, LocalId>,
    used_locals: Vec<LocalId>,
    next_local: u32,
    strings: Vec<String>,
    string_index: SmallIdMap<StrId, StrId>,
    bytes: Vec<Vec<u8>>,
    bytes_index: SmallIdMap<BytesId, BytesId>,
    source_facts: Vec<SourceFact>,
    source_fact_index: SmallIdMap<SourceFactId, SourceFactId>,
}

impl<'a> Normalizer<'a> {
    fn new(interns: &'a Interns) -> Normalizer<'a> {
        Normalizer {
            interns,
            blocks: Vec::new(),
            blocks_overflow: BTreeMap::new(),
            locals: Vec::new(),
            locals_overflow: BTreeMap::new(),
            used_locals: Vec::new(),
            next_local: 0,
            strings: Vec::new(),
            string_index: SmallIdMap::new(),
            bytes: Vec::new(),
            bytes_index: SmallIdMap::new(),
            source_facts: Vec::new(),
            source_fact_index: SmallIdMap::new(),
        }
    }

    fn run(mut self, body: &Body) -> NormalizedBody {
        let normalized_body = match body {
            Body::Function(func) => {
                self.blocks.resize(func.blocks.len(), None);
                self.locals.resize(func.locals.len(), None);
                self.used_locals.reserve(func.locals.len());

                let order = reverse_postorder(body);
                for (position, &id) in order.iter().enumerate() {
                    let mapped = BlockId(position as u32);
                    if let Some(slot) = self.blocks.get_mut(id.0 as usize) {
                        *slot = Some(mapped);
                    } else {
                        self.blocks_overflow.insert(id, mapped);
                    }
                }
                // The return local and the arguments hold their positions: they are the JavaScript
                // parameter shape, not an internal numbering.
                for (id, local) in func.locals.iter_enumerated() {
                    if matches!(local.role, LocalRole::Return | LocalRole::Argument) {
                        self.local(id);
                    }
                }

                let mut blocks = crate::index_vec::IndexVec::with_capacity(order.len());
                for id in order {
                    let Some(block) = func.blocks.get(id) else {
                        continue;
                    };
                    let statements = block
                        .statements
                        .iter()
                        .filter(|statement| {
                            !matches!(
                                statement.kind,
                                StatementKind::StorageLive(_)
                                    | StatementKind::StorageDead(_)
                                    | StatementKind::Nop
                            )
                        })
                        .map(|statement| Statement {
                            kind: self.statement(&statement.kind),
                        })
                        .collect();
                    let terminator = self.terminator(&block.terminator);
                    blocks.push(BasicBlock {
                        cleanup: block.cleanup,
                        statements,
                        terminator,
                    });
                }

                let signature = Signature {
                    arguments: func.signature.arguments.clone(),
                    result: func.signature.result,
                    abi: AbiSignature {
                        parameters: func.signature.abi.parameters,
                        spread: func.signature.abi.spread.map(|spread| SpreadArgument {
                            local: self.local(spread.local),
                            arity: spread.arity,
                        }),
                        caller_location: func.signature.abi.caller_location,
                        inline: func.signature.abi.inline,
                    },
                };

                // Only the locals the surviving body mentions, already in their assigned new order.
                let locals = crate::index_vec::IndexVec::from(
                    self.used_locals
                        .iter()
                        .map(|&old_id| func.locals[old_id])
                        .collect::<Vec<_>>(),
                );
                Body::Function(FnBody {
                    item: func.item,
                    semantic: func.semantic,
                    signature,
                    locals,
                    blocks,
                })
            }
            Body::Static(static_body) => Body::Static(StaticBody {
                item: static_body.item,
                ty: static_body.ty,
                init: self.const_tree(&static_body.init),
                mutable: static_body.mutable,
            }),
            Body::Vtable(vtable) => Body::Vtable(VtableBody {
                item: vtable.item,
                concrete: vtable.concrete,
                trait_ref: vtable.trait_ref,
                drop_in_place: vtable.drop_in_place.map(|target| self.direct_item(target)),
                size: vtable.size,
                align: vtable.align,
                methods: vtable
                    .methods
                    .iter()
                    .map(|method| self.vtable_method(*method))
                    .collect(),
            }),
        };

        NormalizedBody {
            body: normalized_body,
            strings: self.strings,
            bytes: self.bytes,
            source_facts: self.source_facts,
        }
    }

    // -- id remapping --

    #[inline]
    fn block(&self, id: BlockId) -> BlockId {
        // A branch to a block the walk did not reach cannot be taken; it keeps a distinct id far
        // above the reachable range so it stays a difference rather than an aliasing accident.
        self.blocks
            .get(id.0 as usize)
            .copied()
            .flatten()
            .or_else(|| self.blocks_overflow.get(&id).copied())
            .unwrap_or(BlockId(u32::MAX - id.0.min(u32::MAX - 1)))
    }

    #[inline]
    fn local(&mut self, id: LocalId) -> LocalId {
        if let Some(slot) = self.locals.get_mut(id.0 as usize) {
            if let Some(mapped) = *slot {
                return mapped;
            }
            let mapped = LocalId(self.next_local);
            self.next_local += 1;
            *slot = Some(mapped);
            self.used_locals.push(id);
            return mapped;
        }
        if let Some(&mapped) = self.locals_overflow.get(&id) {
            return mapped;
        }
        let mapped = LocalId(self.next_local);
        self.next_local += 1;
        self.locals_overflow.insert(id, mapped);
        mapped
    }

    fn string(&mut self, id: StrId) -> StrId {
        if let Some(mapped) = self.string_index.get(id) {
            return mapped;
        }
        let value = match self.interns.str(id) {
            Some(value) => value.to_owned(),
            None => format!("\u{0}unresolved-string:{}", id.0),
        };
        let mapped = StrId(self.strings.len() as u32);
        self.strings.push(value);
        self.string_index.insert(id, mapped);
        mapped
    }

    fn blob(&mut self, id: BytesId) -> BytesId {
        if let Some(mapped) = self.bytes_index.get(id) {
            return mapped;
        }
        let value = match self.interns.bytes(id) {
            Some(value) => value.to_vec(),
            None => format!("\u{0}unresolved-bytes:{}", id.0).into_bytes(),
        };
        let mapped = BytesId(self.bytes.len() as u32);
        self.bytes.push(value);
        self.bytes_index.insert(id, mapped);
        mapped
    }

    fn source_fact(&mut self, id: SourceFactId) -> SourceFactId {
        if let Some(mapped) = self.source_fact_index.get(id) {
            return mapped;
        }
        let fact = self.interns.source_fact(id).cloned();
        let fact = match fact {
            Some(fact) => SourceFact {
                file: self.string(fact.file),
                line: fact.line,
                col: fact.col,
            },
            None => SourceFact {
                file: self.string(StrId(u32::MAX)),
                line: u32::MAX,
                col: id.0,
            },
        };
        let mapped = SourceFactId(self.source_facts.len() as u32);
        self.source_facts.push(fact);
        self.source_fact_index.insert(id, mapped);
        mapped
    }

    // -- the walk --

    fn vtable_method(&mut self, method: VtableMethod) -> VtableMethod {
        match method {
            VtableMethod::Method(target) => VtableMethod::Method(self.direct_item(target)),
            VtableMethod::TraitVPtr(name) => VtableMethod::TraitVPtr(self.string(name)),
            VtableMethod::Vacant => VtableMethod::Vacant,
        }
    }

    fn direct_item(&mut self, target: DirectItemRef) -> DirectItemRef {
        DirectItemRef {
            item: target.item,
            link_name: self.string(target.link_name),
        }
    }

    fn static_ref(&mut self, target: StaticRef) -> StaticRef {
        StaticRef {
            definition: target.definition,
            link_name: self.string(target.link_name),
        }
    }

    fn static_step(&mut self, step: StaticStep) -> StaticStep {
        match step {
            StaticStep::Field(name) => StaticStep::Field(self.string(name)),
            StaticStep::Index(index) => StaticStep::Index(index),
        }
    }

    fn drop_glue(&mut self, glue: DropGlue) -> DropGlue {
        match glue {
            DropGlue::Direct(item) => DropGlue::Direct(self.direct_item(item)),
            other => other,
        }
    }

    fn statement(&mut self, kind: &StatementKind) -> StatementKind {
        match kind {
            StatementKind::Assign { destination, value } => StatementKind::Assign {
                destination: self.place(destination),
                value: self.rvalue(value),
            },
            StatementKind::SetDiscriminant { place, variant } => StatementKind::SetDiscriminant {
                place: self.place(place),
                variant: *variant,
            },
            StatementKind::Assume(operand) => StatementKind::Assume(self.operand(operand)),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => StatementKind::CopyNonOverlapping {
                source: self.operand(source),
                destination: self.operand(destination),
                count: self.operand(count),
            },
            // Dropped before this is reached; reproduced so the match stays exhaustive.
            StatementKind::StorageLive(local) => StatementKind::StorageLive(self.local(*local)),
            StatementKind::StorageDead(local) => StatementKind::StorageDead(self.local(*local)),
            StatementKind::Nop => StatementKind::Nop,
        }
    }

    fn place(&mut self, place: &Place) -> Place {
        Place {
            local: self.local(place.local),
            projection: place
                .projection
                .iter()
                .map(|element| match element {
                    Projection::Index(local) => Projection::Index(self.local(*local)),
                    other => *other,
                })
                .collect(),
            ty: place.ty,
        }
    }

    fn operand(&mut self, operand: &Operand) -> Operand {
        Operand {
            ty: operand.ty,
            kind: match &operand.kind {
                OperandKind::Copy(place) => OperandKind::Copy(self.place(place)),
                OperandKind::Move(place) => OperandKind::Move(self.place(place)),
                OperandKind::Constant(constant) => OperandKind::Constant(self.constant(constant)),
                OperandKind::RuntimeCheck(value) => OperandKind::RuntimeCheck(*value),
            },
        }
    }

    fn constant(&mut self, constant: &Constant) -> Constant {
        match constant {
            Constant::String(id) => Constant::String(self.string(*id)),
            Constant::Pointer { target, offset } => Constant::Pointer {
                target: self.global(*target),
                offset: *offset,
            },
            Constant::Memory(tree) => Constant::Memory(self.const_tree(tree)),
            Constant::ZeroSized => Constant::ZeroSized,
            Constant::Scalar { bits, bytes } => Constant::Scalar {
                bits: *bits,
                bytes: *bytes,
            },
        }
    }

    fn const_tree(&mut self, tree: &ConstTree) -> ConstTree {
        match tree {
            ConstTree::Str(id) => ConstTree::Str(self.string(*id)),
            ConstTree::Aggregate(fields) => {
                ConstTree::Aggregate(fields.iter().map(|field| self.const_tree(field)).collect())
            }
            ConstTree::Variant { variant, fields } => ConstTree::Variant {
                variant: *variant,
                fields: fields.iter().map(|field| self.const_tree(field)).collect(),
            },
            ConstTree::Reference(inner) => ConstTree::Reference(Box::new(self.const_tree(inner))),
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => ConstTree::Dyn {
                data: Box::new(self.const_tree(data)),
                concrete: *concrete,
                vtable: self.string(*vtable),
            },
            ConstTree::Slice(elements) => ConstTree::Slice(
                elements
                    .iter()
                    .map(|element| self.const_tree(element))
                    .collect(),
            ),
            ConstTree::ConstSlot { index, elements } => ConstTree::ConstSlot {
                index: *index,
                elements: elements
                    .iter()
                    .map(|element| self.const_tree(element))
                    .collect(),
            },
            ConstTree::Global { target, offset } => ConstTree::Global {
                target: self.global(*target),
                offset: *offset,
            },
            ConstTree::StaticField { target, path } => ConstTree::StaticField {
                target: self.static_ref(*target),
                path: path.map_ref(|step| self.static_step(*step)),
            },
            ConstTree::StaticSlice {
                target,
                path,
                start,
                length,
            } => ConstTree::StaticSlice {
                target: self.static_ref(*target),
                path: path.iter().map(|step| self.static_step(*step)).collect(),
                start: *start,
                length: *length,
            },
            ConstTree::Unit => ConstTree::Unit,
            ConstTree::Scalar { bits, bytes } => ConstTree::Scalar {
                bits: *bits,
                bytes: *bytes,
            },
            ConstTree::Address(address) => ConstTree::Address(*address),
            ConstTree::SliceAddress { address, length } => ConstTree::SliceAddress {
                address: *address,
                length: *length,
            },
        }
    }

    fn global(&mut self, target: GlobalReference) -> GlobalReference {
        match target {
            GlobalReference::Function(item) => GlobalReference::Function(self.direct_item(item)),
            GlobalReference::Static(target) => GlobalReference::Static(self.static_ref(target)),
            GlobalReference::Type(ty) => GlobalReference::Type(ty),
        }
    }

    fn rvalue(&mut self, value: &Rvalue) -> Rvalue {
        match value {
            Rvalue::Use(operand) => Rvalue::Use(self.operand(operand)),
            Rvalue::Repeat { value, count } => Rvalue::Repeat {
                value: self.operand(value),
                count: *count,
            },
            Rvalue::Reference { kind, place } => Rvalue::Reference {
                kind: *kind,
                place: self.place(place),
            },
            Rvalue::RawPointer { kind, place } => Rvalue::RawPointer {
                kind: *kind,
                place: self.place(place),
            },
            Rvalue::Cast {
                kind,
                value,
                result,
            } => Rvalue::Cast {
                kind: *kind,
                value: self.operand(value),
                result: *result,
            },
            Rvalue::Binary { op, left, right } => Rvalue::Binary {
                op: *op,
                left: self.operand(left),
                right: self.operand(right),
            },
            Rvalue::Unary { op, value } => Rvalue::Unary {
                op: *op,
                value: self.operand(value),
            },
            Rvalue::Discriminant(place) => Rvalue::Discriminant(self.place(place)),
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => Rvalue::Aggregate {
                kind: kind.clone(),
                result: *result,
                operands: operands
                    .iter()
                    .map(|operand| self.operand(operand))
                    .collect(),
            },
            Rvalue::CopyForDeref(place) => Rvalue::CopyForDeref(self.place(place)),
            Rvalue::WrapUnsafeBinder(operand) => Rvalue::WrapUnsafeBinder(self.operand(operand)),
            Rvalue::Reborrow { mutable, place } => Rvalue::Reborrow {
                mutable: *mutable,
                place: self.place(place),
            },
        }
    }

    fn unwind(&mut self, unwind: Unwind) -> Unwind {
        match unwind {
            Unwind::Cleanup(block) => Unwind::Cleanup(self.block(block)),
            other => other,
        }
    }

    fn terminator(&mut self, terminator: &Terminator) -> Terminator {
        match terminator {
            Terminator::Goto(target) => Terminator::Goto(self.block(*target)),
            Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } => Terminator::Switch {
                discriminant: self.operand(discriminant),
                targets: targets
                    .iter()
                    .map(|(value, target)| (*value, self.block(*target)))
                    .collect(),
                otherwise: self.block(*otherwise),
            },
            Terminator::Return => Terminator::Return,
            Terminator::Unreachable => Terminator::Unreachable,
            Terminator::Call(call) => Terminator::Call(self.call(call)),
            Terminator::Drop {
                place,
                target,
                unwind,
                replace,
                async_drop,
                glue,
            } => Terminator::Drop {
                place: self.place(place),
                target: self.block(*target),
                unwind: self.unwind(*unwind),
                replace: *replace,
                async_drop: async_drop.map(|block| self.block(block)),
                glue: self.drop_glue(*glue),
            },
            Terminator::Assert {
                condition,
                expected,
                message,
                target,
                unwind,
                track_caller,
            } => Terminator::Assert {
                condition: self.operand(condition),
                expected: *expected,
                message: self.assert_message(message),
                target: self.block(*target),
                unwind: self.unwind(*unwind),
                track_caller: track_caller.map_site(|fact| self.source_fact(fact)),
            },
            Terminator::UnwindResume => Terminator::UnwindResume,
            Terminator::UnwindTerminate(reason) => Terminator::UnwindTerminate(*reason),
            // Borrowck edges: not taken at run time, so both become the edge that is.
            Terminator::FalseEdge { real, .. } => Terminator::Goto(self.block(*real)),
            Terminator::FalseUnwind { real, .. } => Terminator::Goto(self.block(*real)),
        }
    }

    fn assert_message(&mut self, message: &AssertMessage) -> AssertMessage {
        message.clone().map_operands(|op| self.operand(&op))
    }

    fn call(&mut self, call: &Call) -> Call {
        let callee = self.callee(&call.callee);
        let arguments = call
            .arguments
            .iter()
            .map(|argument| self.operand(argument))
            .collect();
        let destination = self.place(&call.destination);
        let target = call.target.map(|block| self.block(block));
        let unwind = self.unwind(call.unwind);
        let track_caller = call.track_caller.map_site(|fact| self.source_fact(fact));
        // A `str` call-site identity (`StandardOperation::is_str`) is only a lowering hint
        // for `js-str=bytes`; the link step forgets it in every other mode, so it is no part
        // of what the body means and the hash is the same with or without it.
        let semantic = match &call.semantic {
            CallSemantic::Standard(operation) if operation.is_str() => CallSemantic::Ordinary,
            CallSemantic::Host(host) => CallSemantic::Host(self.host(host)),
            semantic => semantic.clone(),
        };
        Call {
            callee,
            semantic,
            arguments,
            destination,
            target,
            unwind,
            track_caller,
        }
    }

    fn callee(&mut self, callee: &Callee) -> Callee {
        match callee {
            Callee::Direct(item) => Callee::Direct(self.direct_item(*item)),
            Callee::Foreign { definition, symbol } => Callee::Foreign {
                definition: *definition,
                symbol: self.string(*symbol),
            },
            Callee::Indirect {
                function,
                signature,
            } => Callee::Indirect {
                function: Box::new(self.operand(function)),
                signature: *signature,
            },
            Callee::Intrinsic {
                name,
                types,
                fallback,
            } => Callee::Intrinsic {
                name: self.string(*name),
                types: types.clone(),
                fallback: fallback.map(|target| self.direct_item(target)),
            },
            Callee::Virtual { slot, receiver } => Callee::Virtual {
                slot: *slot,
                receiver: *receiver,
            },
            Callee::Runtime { member, sysroot } => Callee::Runtime {
                member: self.string(*member),
                sysroot: *sysroot,
            },
            Callee::Nop => Callee::Nop,
        }
    }

    fn helpers(&mut self, helpers: &[(StrId, DirectItemRef)]) -> Vec<(StrId, DirectItemRef)> {
        helpers
            .iter()
            .map(|(name, item)| {
                (
                    self.string(*name),
                    DirectItemRef {
                        item: item.item,
                        link_name: self.string(item.link_name),
                    },
                )
            })
            .collect()
    }

    fn host(&mut self, host: &HostPayload) -> HostPayload {
        match host {
            HostPayload::Extern(id) => HostPayload::Extern(self.blob(*id)),
            HostPayload::Block(id) => HostPayload::Block(self.blob(*id)),
            HostPayload::Marker {
                section,
                def,
                helpers,
            } => HostPayload::Marker {
                section: self.string(*section),
                def: *def,
                helpers: self.helpers(helpers),
            },
            HostPayload::Map { marker } => HostPayload::Map {
                marker: self.string(*marker),
            },
        }
    }
}

/// The successors of a terminator, in the order the schema declares them, with the two borrowck
/// terminators already reduced to their real edge.
pub fn successors(terminator: &Terminator) -> Vec<BlockId> {
    let mut targets = Vec::new();
    let cleanup = |unwind: Unwind, targets: &mut Vec<BlockId>| {
        if let Unwind::Cleanup(block) = unwind {
            targets.push(block);
        }
    };
    match terminator {
        Terminator::Goto(target) => targets.push(*target),
        Terminator::Switch {
            targets: arms,
            otherwise,
            ..
        } => {
            targets.extend(arms.iter().map(|(_, target)| *target));
            targets.push(*otherwise);
        }
        Terminator::Call(call) => {
            targets.extend(call.target);
            cleanup(call.unwind, &mut targets);
        }
        Terminator::Drop {
            target,
            unwind,
            async_drop,
            ..
        } => {
            targets.push(*target);
            targets.extend(*async_drop);
            cleanup(*unwind, &mut targets);
        }
        Terminator::Assert { target, unwind, .. } => {
            targets.push(*target);
            cleanup(*unwind, &mut targets);
        }
        Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
            targets.push(*real)
        }
        Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_) => {}
    }
    targets
}

enum InlineSuccs {
    Small { buf: [BlockId; 3], len: u8 },
    Large(Vec<BlockId>),
}

impl InlineSuccs {
    fn empty() -> Self {
        Self::Small {
            buf: [BlockId(0); 3],
            len: 0,
        }
    }

    fn of(terminator: &Terminator) -> Self {
        let mut buf = [BlockId(0); 3];
        let mut len = 0usize;
        let mut push = |block: BlockId| {
            buf[len] = block;
            len += 1;
        };
        match terminator {
            Terminator::Goto(target)
            | Terminator::FalseEdge { real: target, .. }
            | Terminator::FalseUnwind { real: target, .. } => push(*target),
            Terminator::Switch {
                targets: arms,
                otherwise,
                ..
            } => {
                if arms.len() <= 2 {
                    for &(_, target) in arms {
                        push(target);
                    }
                    push(*otherwise);
                } else {
                    return Self::Large(successors(terminator));
                }
            }
            Terminator::Call(call) => {
                if let Some(target) = call.target {
                    push(target);
                }
                if let Unwind::Cleanup(block) = call.unwind {
                    push(block);
                }
            }
            Terminator::Drop {
                target,
                unwind,
                async_drop,
                ..
            } => {
                push(*target);
                if let Some(block) = *async_drop {
                    push(block);
                }
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Assert { target, unwind, .. } => {
                push(*target);
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
        Self::Small {
            buf,
            len: len as u8,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[BlockId] {
        match self {
            Self::Small { buf, len } => &buf[..usize::from(*len)],
            Self::Large(vec) => vec.as_slice(),
        }
    }
}

/// The reachable blocks in reverse postorder from the entry block (`blocks[0]`).
///
/// Reverse postorder rather than the order the blocks happen to be stored in: two passes that
/// produce the same CFG may store it differently, and the walk order is a property of the graph.
pub fn reverse_postorder(body: &Body) -> Vec<BlockId> {
    let Some(func) = body.as_fn() else {
        return Vec::new();
    };
    if func.blocks.is_empty() {
        return Vec::new();
    }
    let entry = BlockId(0);
    let children_of = |id: BlockId| {
        func.blocks
            .get(id)
            .map(|block| InlineSuccs::of(&block.terminator))
            .unwrap_or_else(InlineSuccs::empty)
    };
    let mut postorder = Vec::with_capacity(func.blocks.len());
    let mut seen = vec![false; func.blocks.len()];
    let mut seen_overflow: BTreeSet<BlockId> = BTreeSet::new();
    let mut mark_seen = |id: BlockId| -> bool {
        if let Some(slot) = seen.get_mut(id.0 as usize) {
            if *slot {
                false
            } else {
                *slot = true;
                true
            }
        } else {
            seen_overflow.insert(id)
        }
    };
    // (block, its successors, index of the next successor to visit); an explicit stack, because a
    // body can be deeper than the native one.
    let mut stack: Vec<(BlockId, InlineSuccs, usize)> =
        Vec::with_capacity(func.blocks.len().min(64));
    mark_seen(entry);
    stack.push((entry, children_of(entry), 0));
    while let Some((block, children, next)) = stack.last_mut() {
        let slice = children.as_slice();
        if *next < slice.len() {
            let child = slice[*next];
            *next += 1;
            if mark_seen(child) {
                stack.push((child, children_of(child), 0));
            }
        } else {
            postorder.push(*block);
            stack.pop();
        }
    }
    postorder.reverse();
    postorder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::semantic::{BodySemantic, DefinitionId, ItemId, Local};
    use crate::jir::types::TypeId;

    #[test]
    fn small_id_map_matches_btree_across_promotion_and_max_key() {
        let mut small = SmallIdMap::new();
        let mut reference = BTreeMap::new();
        let keys: Vec<StrId> = (0..120u32)
            .map(StrId)
            .chain(std::iter::once(StrId(u32::MAX)))
            .collect();
        for (i, &key) in keys.iter().enumerate() {
            let val = StrId(i as u32);
            small.insert(key, val);
            reference.insert(key, val);
            for &probe in &keys[..=i] {
                assert_eq!(small.get(probe), reference.get(&probe).copied());
            }
            assert_eq!(small.get(StrId(999_999)), None);
        }
    }

    #[test]
    fn normalizer_handles_out_of_range_ids_without_panicking() {
        let interns = Interns::new();
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
            locals: crate::index_vec::IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: TypeId(1),
            }]),
            blocks: crate::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(42),
                            projection: Vec::new(),
                            ty: TypeId(1),
                        },
                        value: Rvalue::Use(Operand {
                            ty: TypeId(1),
                            kind: OperandKind::Constant(Constant::String(StrId(777))),
                        }),
                    },
                }],
                terminator: Terminator::Goto(BlockId(99)),
            }]),
        });
        let normalized = NormalizedBody::of(&body, &interns);
        assert_eq!(normalized.hash(), semantic_hash(&body, &interns));
        assert_eq!(normalized.strings, vec!["\u{0}unresolved-string:777"]);
    }
}
