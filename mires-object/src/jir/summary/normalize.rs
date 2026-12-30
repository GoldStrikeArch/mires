//! Canonical body normalization and normalized semantic hashing.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::hash::{Hash128, Hasher128};
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, SourceFact, SourceFactId};
use crate::jir::semantic::{
    AbiSignature, AggregateKind, AssertMessage, BasicBlock, BlockId, Body, BodySemantic, Call,
    CallSemantic, Callee, CastKind, ConstTree, Constant, CoroutineKind, DefinitionId,
    DirectItemRef, DropGlue, FnBody, GlobalReference, HostPayload, Local, LocalId, LocalRole,
    Operand, OperandKind, Place, Projection, Rvalue, Signature, SpreadArgument, Statement,
    StatementKind, StaticBody, StaticRef, StaticStep, Terminator, Unwind, VtableBody, VtableMethod,
};
use crate::jir::types::TypeId;
use crate::jir::JIR_SCHEMA;

/// Cross-object comparison must resolve interned data by content. Different
/// codegen units can assign the same ID to unrelated data, or different IDs
/// to the same data.
///
/// Follow executable edges so borrow-checker artifacts and dead blocks do not
/// affect identity. Keep argument order for the ABI and caller locations for
/// `#[track_caller]`, even when diagnostic origins differ.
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
/// Streams the canonical normalized structure directly into [`Hasher128`] in a single pass
/// without cloning a [`NormalizedBody`] AST or serializing through postcard. Guaranteed to produce
/// the exact same [`Hash128`] as [`NormalizedBody::of`]`(body, interns).hash()`.
///
/// See [`NormalizedBody`] for what the normal form is and why the blob hash cannot be used here.
pub fn semantic_hash(body: &Body, interns: &Interns) -> Hash128 {
    CanonicalHasher::new(interns).hash_body(body)
}

impl NormalizedBody {
    /// Normalizes `body`. `interns` resolves the ids the body carries; an id the tables do not
    /// describe re-interns as a distinct placeholder rather than failing, so a truncated intern
    /// table degrades into "these two bodies differ" and never into a panic.
    pub fn of(body: &Body, interns: &Interns) -> NormalizedBody {
        Normalizer::new(interns).run(body)
    }

    /// The canonical semantic digest of this normalized body, using the exact same streaming
    /// encoding as [`semantic_hash`].
    pub fn hash(&self) -> Hash128 {
        CanonicalHasher::new(self).hash_body(&self.body)
    }

    /// The string behind a normalized [`StrId`].
    pub fn str(&self, id: StrId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(String::as_str)
    }
}

/// Domain separation, so a normalized body hash can never collide with a blob hash by accident.
const HASH_DOMAIN: &[u8] = b"mires.jir.body.normalized.v2\0";

trait InternResolver {
    fn resolve_str(&self, id: StrId) -> Option<&str>;
    fn resolve_bytes(&self, id: BytesId) -> Option<&[u8]>;
    fn resolve_source_fact(&self, id: SourceFactId) -> Option<&SourceFact>;
}

impl InternResolver for Interns {
    #[inline]
    fn resolve_str(&self, id: StrId) -> Option<&str> {
        self.str(id)
    }

    #[inline]
    fn resolve_bytes(&self, id: BytesId) -> Option<&[u8]> {
        self.bytes(id)
    }

    #[inline]
    fn resolve_source_fact(&self, id: SourceFactId) -> Option<&SourceFact> {
        self.source_fact(id)
    }
}

impl InternResolver for NormalizedBody {
    #[inline]
    fn resolve_str(&self, id: StrId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(String::as_str)
    }

    #[inline]
    fn resolve_bytes(&self, id: BytesId) -> Option<&[u8]> {
        self.bytes.get(id.0 as usize).map(Vec::as_slice)
    }

    #[inline]
    fn resolve_source_fact(&self, id: SourceFactId) -> Option<&SourceFact> {
        self.source_facts.get(id.0 as usize)
    }
}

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

/// Single-pass streaming canonical hasher over any `(Body, InternResolver)`.
///
/// Mirrors [`Normalizer`]'s exact traversal order, block reverse-postorder, local alpha-renaming,
/// dead/storage/nop filtering, borrowck-edge collapsing, and first-mention intern renumbering,
/// writing directly into [`Hasher128`] without cloning AST nodes or serializing through postcard.
struct CanonicalHasher<'a, R: InternResolver> {
    resolver: &'a R,
    hasher: Hasher128,
    blocks: Vec<Option<BlockId>>,
    blocks_overflow: BTreeMap<BlockId, BlockId>,
    locals: Vec<Option<LocalId>>,
    locals_overflow: BTreeMap<LocalId, LocalId>,
    used_locals: Vec<LocalId>,
    next_local: u32,
    string_index: SmallIdMap<StrId, StrId>,
    next_string: u32,
    bytes_index: SmallIdMap<BytesId, BytesId>,
    next_bytes: u32,
    source_fact_index: SmallIdMap<SourceFactId, SourceFactId>,
    next_source_fact: u32,
}

impl<'a, R: InternResolver> CanonicalHasher<'a, R> {
    fn new(resolver: &'a R) -> Self {
        let mut hasher = Hasher128::new();
        hasher.write(HASH_DOMAIN);
        hasher.write(&(JIR_SCHEMA as u64).to_le_bytes());
        Self {
            resolver,
            hasher,
            blocks: Vec::new(),
            blocks_overflow: BTreeMap::new(),
            locals: Vec::new(),
            locals_overflow: BTreeMap::new(),
            used_locals: Vec::new(),
            next_local: 0,
            string_index: SmallIdMap::new(),
            next_string: 0,
            bytes_index: SmallIdMap::new(),
            next_bytes: 0,
            source_fact_index: SmallIdMap::new(),
            next_source_fact: 0,
        }
    }

    #[inline]
    fn u8(&mut self, value: u8) {
        self.hasher.write(&[value]);
    }

    #[inline]
    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    #[inline]
    fn u16(&mut self, value: u16) {
        self.hasher.write(&value.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, value: u32) {
        self.hasher.write(&value.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, value: u64) {
        self.hasher.write(&value.to_le_bytes());
    }

    #[inline]
    fn u128(&mut self, value: u128) {
        self.hasher.write(&value.to_le_bytes());
    }

    #[inline]
    fn bytes_slice(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.hasher.write(bytes);
    }

    /// Writes `format!("{prefix}{raw}")` length-prefixed with zero heap allocation, matching
    /// [`Normalizer`]'s unresolved-ID placeholder strings byte-for-byte.
    fn write_unresolved(&mut self, prefix: &[u8], raw: u32) {
        let mut digits = [0u8; 10];
        let mut n = raw;
        let mut start = digits.len();
        loop {
            start -= 1;
            digits[start] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let num = &digits[start..];
        self.u64((prefix.len() + num.len()) as u64);
        self.hasher.write(prefix);
        self.hasher.write(num);
    }

    #[inline]
    fn map_block(&self, id: BlockId) -> BlockId {
        self.blocks
            .get(id.0 as usize)
            .copied()
            .flatten()
            .or_else(|| self.blocks_overflow.get(&id).copied())
            .unwrap_or(BlockId(u32::MAX - id.0.min(u32::MAX - 1)))
    }

    #[inline]
    fn map_local(&mut self, id: LocalId) -> LocalId {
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

    #[inline]
    fn hash_block(&mut self, id: BlockId) {
        let mapped = self.map_block(id);
        self.u32(mapped.0);
    }

    #[inline]
    fn hash_local(&mut self, id: LocalId) {
        let mapped = self.map_local(id);
        self.u32(mapped.0);
    }

    #[inline]
    fn hash_type_id(&mut self, id: TypeId) {
        self.u128(id.0);
    }

    fn hash_type_ids(&mut self, types: &[TypeId]) {
        self.u64(types.len() as u64);
        for &ty in types {
            self.hash_type_id(ty);
        }
    }

    #[inline]
    fn hash_def_id(&mut self, id: DefinitionId) {
        let DefinitionId {
            crate_id,
            local_hash,
        } = id;
        self.u64(crate_id);
        self.u64(local_hash);
    }

    #[inline]
    fn hash_item_id(&mut self, id: crate::jir::semantic::ItemId) {
        let crate::jir::semantic::ItemId {
            definition,
            instantiation,
        } = id;
        self.hash_def_id(definition);
        self.u128(instantiation);
    }

    fn hash_str(&mut self, id: StrId) {
        if let Some(mapped) = self.string_index.get(id) {
            self.u8(0);
            self.u32(mapped.0);
            return;
        }
        let mapped = StrId(self.next_string);
        self.next_string += 1;
        self.string_index.insert(id, mapped);
        self.u8(1);
        self.u32(mapped.0);
        match self.resolver.resolve_str(id) {
            Some(value) => self.bytes_slice(value.as_bytes()),
            None => self.write_unresolved(b"\0unresolved-string:", id.0),
        }
    }

    fn hash_bytes(&mut self, id: BytesId) {
        if let Some(mapped) = self.bytes_index.get(id) {
            self.u8(0);
            self.u32(mapped.0);
            return;
        }
        let mapped = BytesId(self.next_bytes);
        self.next_bytes += 1;
        self.bytes_index.insert(id, mapped);
        self.u8(1);
        self.u32(mapped.0);
        match self.resolver.resolve_bytes(id) {
            Some(value) => self.bytes_slice(value),
            None => self.write_unresolved(b"\0unresolved-bytes:", id.0),
        }
    }

    fn hash_source_fact(&mut self, id: SourceFactId) {
        if let Some(mapped) = self.source_fact_index.get(id) {
            self.u8(0);
            self.u32(mapped.0);
            return;
        }
        let mapped = SourceFactId(self.next_source_fact);
        self.next_source_fact += 1;
        self.source_fact_index.insert(id, mapped);
        self.u8(1);
        self.u32(mapped.0);
        match self.resolver.resolve_source_fact(id) {
            Some(SourceFact { file, line, col }) => {
                let (file, line, col) = (*file, *line, *col);
                self.hash_str(file);
                self.u32(line);
                self.u32(col);
            }
            None => {
                self.hash_str(StrId(u32::MAX));
                self.u32(u32::MAX);
                self.u32(id.0);
            }
        }
    }

    fn hash_caller_location(&mut self, loc: CallerLocation) {
        match loc {
            CallerLocation::None => self.u8(0),
            CallerLocation::Site(fact) => {
                self.u8(1);
                self.hash_source_fact(fact);
            }
            CallerLocation::Forward => self.u8(2),
            CallerLocation::NotTracked => self.u8(3),
        }
    }

    fn hash_body_semantic(&mut self, semantic: BodySemantic) {
        match semantic {
            BodySemantic::Ordinary => self.u8(0),
            BodySemantic::Standard(op) => {
                self.u8(1);
                self.u32(op as u32);
            }
            BodySemantic::DropGlue { ty, loop_bound } => {
                self.u8(2);
                self.hash_type_id(ty);
                self.u8(loop_bound as u8);
            }
            BodySemantic::PanicImpl => self.u8(3),
            BodySemantic::JsExport => self.u8(4),
            BodySemantic::JsExportOut => self.u8(5),
            BodySemantic::JsMarshalToJs => self.u8(6),
            BodySemantic::JsMarshalFromJs => self.u8(7),
            BodySemantic::JsCodecToJs => self.u8(8),
            BodySemantic::JsCodecFromJs => self.u8(9),
            BodySemantic::StdContainerDrop => self.u8(10),
            BodySemantic::JsExportUnchecked => self.u8(11),
        }
    }

    fn hash_body(mut self, body: &Body) -> Hash128 {
        match body {
            Body::Function(FnBody {
                item,
                semantic,
                signature:
                    Signature {
                        arguments,
                        result,
                        abi:
                            AbiSignature {
                                parameters,
                                spread,
                                caller_location,
                                inline,
                            },
                    },
                locals,
                blocks,
            }) => {
                self.u8(0);
                self.hash_item_id(*item);
                self.hash_body_semantic(*semantic);
                self.hash_type_ids(arguments);
                self.hash_type_id(*result);
                self.u16(*parameters);
                self.bool(*caller_location);
                self.u8(*inline as u8);

                self.blocks.resize(blocks.len(), None);
                self.locals.resize(locals.len(), None);
                self.used_locals.reserve(locals.len());

                let order = reverse_postorder(body);
                for (position, &id) in order.iter().enumerate() {
                    let mapped = BlockId(position as u32);
                    if let Some(slot) = self.blocks.get_mut(id.0 as usize) {
                        *slot = Some(mapped);
                    } else {
                        self.blocks_overflow.insert(id, mapped);
                    }
                }
                for (id, local) in locals.iter_enumerated() {
                    if matches!(local.role, LocalRole::Return | LocalRole::Argument) {
                        self.map_local(id);
                    }
                }

                for id in order {
                    let Some(block) = blocks.get(id) else {
                        continue;
                    };
                    let BasicBlock {
                        cleanup,
                        statements,
                        terminator,
                    } = block;
                    self.u8(1);
                    self.bool(*cleanup);
                    for Statement { kind } in statements {
                        if matches!(
                            kind,
                            StatementKind::StorageLive(_)
                                | StatementKind::StorageDead(_)
                                | StatementKind::Nop
                        ) {
                            continue;
                        }
                        self.u8(1);
                        self.hash_statement_kind(kind);
                    }
                    self.u8(0);
                    self.hash_terminator(terminator);
                }
                self.u8(0);

                match spread {
                    None => self.u8(0),
                    Some(SpreadArgument { local, arity }) => {
                        self.u8(1);
                        self.hash_local(*local);
                        self.u16(*arity);
                    }
                }

                self.u64(self.used_locals.len() as u64);
                for i in 0..self.used_locals.len() {
                    let old_id = self.used_locals[i];
                    let Local { role, ty } = locals[old_id];
                    self.u8(role as u8);
                    self.hash_type_id(ty);
                }
            }
            Body::Static(StaticBody {
                item,
                ty,
                init,
                mutable,
            }) => {
                self.u8(1);
                self.hash_item_id(*item);
                self.hash_type_id(*ty);
                self.hash_const_tree(init);
                self.bool(*mutable);
            }
            Body::Vtable(VtableBody {
                item,
                concrete,
                trait_ref,
                drop_in_place,
                size,
                align,
                methods,
            }) => {
                self.u8(2);
                self.hash_item_id(*item);
                self.hash_type_id(*concrete);
                match trait_ref {
                    None => self.u8(0),
                    Some(key) => {
                        self.u8(1);
                        self.hash_def_id(key.def);
                        self.u128(key.args_hash);
                    }
                }
                match drop_in_place {
                    None => self.u8(0),
                    Some(target) => {
                        self.u8(1);
                        self.hash_direct_item(*target);
                    }
                }
                self.u64(*size);
                self.u64(align.get());
                self.u64(methods.len() as u64);
                for &method in methods {
                    self.hash_vtable_method(method);
                }
            }
        }
        self.hasher.finish()
    }

    fn hash_vtable_method(&mut self, method: VtableMethod) {
        match method {
            VtableMethod::Method(target) => {
                self.u8(0);
                self.hash_direct_item(target);
            }
            VtableMethod::Vacant => self.u8(1),
            VtableMethod::TraitVPtr(name) => {
                self.u8(2);
                self.hash_str(name);
            }
        }
    }

    fn hash_direct_item(&mut self, target: DirectItemRef) {
        let DirectItemRef { item, link_name } = target;
        self.hash_item_id(item);
        self.hash_str(link_name);
    }

    fn hash_static_ref(&mut self, target: StaticRef) {
        let StaticRef {
            definition,
            link_name,
        } = target;
        self.hash_def_id(definition);
        self.hash_str(link_name);
    }

    fn hash_static_step(&mut self, step: StaticStep) {
        match step {
            StaticStep::Field(name) => {
                self.u8(0);
                self.hash_str(name);
            }
            StaticStep::Index(index) => {
                self.u8(1);
                self.u32(index);
            }
        }
    }

    fn hash_drop_glue(&mut self, glue: DropGlue) {
        match glue {
            DropGlue::None => self.u8(0),
            DropGlue::Direct(item) => {
                self.u8(1);
                self.hash_direct_item(item);
            }
            DropGlue::Dynamic => self.u8(2),
        }
    }

    fn hash_statement_kind(&mut self, kind: &StatementKind) {
        match kind {
            StatementKind::Assign { destination, value } => {
                self.u8(0);
                self.hash_place(destination);
                self.hash_rvalue(value);
            }
            StatementKind::SetDiscriminant { place, variant } => {
                self.u8(1);
                self.hash_place(place);
                self.u32(variant.0);
            }
            StatementKind::Assume(operand) => {
                self.u8(2);
                self.hash_operand(operand);
            }
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.u8(3);
                self.hash_operand(source);
                self.hash_operand(destination);
                self.hash_operand(count);
            }
            // Filtered out before this is reached; reproduced so the match stays exhaustive.
            StatementKind::StorageLive(local) => {
                self.u8(4);
                self.hash_local(*local);
            }
            StatementKind::StorageDead(local) => {
                self.u8(5);
                self.hash_local(*local);
            }
            StatementKind::Nop => self.u8(6),
        }
    }

    fn hash_place(&mut self, place: &Place) {
        let Place {
            local,
            projection,
            ty,
        } = place;
        self.hash_local(*local);
        self.u64(projection.len() as u64);
        for element in projection {
            match *element {
                Projection::Deref => self.u8(0),
                Projection::Field { field, ty } => {
                    self.u8(1);
                    self.u32(field.0);
                    self.hash_type_id(ty);
                }
                Projection::Index(local) => {
                    self.u8(2);
                    self.hash_local(local);
                }
                Projection::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                } => {
                    self.u8(3);
                    self.u64(offset);
                    self.u64(min_length);
                    self.bool(from_end);
                }
                Projection::Subslice { from, to, from_end } => {
                    self.u8(4);
                    self.u64(from);
                    self.u64(to);
                    self.bool(from_end);
                }
                Projection::Downcast { variant } => {
                    self.u8(5);
                    self.u32(variant.0);
                }
                Projection::OpaqueCast(ty) => {
                    self.u8(6);
                    self.hash_type_id(ty);
                }
                Projection::UnwrapUnsafeBinder(ty) => {
                    self.u8(7);
                    self.hash_type_id(ty);
                }
            }
        }
        self.hash_type_id(*ty);
    }

    fn hash_operand(&mut self, operand: &Operand) {
        let Operand { ty, kind } = operand;
        self.hash_type_id(*ty);
        match kind {
            OperandKind::Copy(place) => {
                self.u8(0);
                self.hash_place(place);
            }
            OperandKind::Move(place) => {
                self.u8(1);
                self.hash_place(place);
            }
            OperandKind::Constant(constant) => {
                self.u8(2);
                self.hash_constant(constant);
            }
            OperandKind::RuntimeCheck(value) => {
                self.u8(3);
                self.bool(*value);
            }
        }
    }

    fn hash_constant(&mut self, constant: &Constant) {
        match constant {
            Constant::ZeroSized => self.u8(0),
            Constant::Scalar { bits, width } => {
                self.u8(1);
                self.u128(*bits);
                self.u8(*width as u8);
            }
            Constant::String(id) => {
                self.u8(2);
                self.hash_str(*id);
            }
            Constant::Pointer { target, offset } => {
                self.u8(3);
                self.hash_global(*target);
                self.u64(*offset);
            }
            Constant::Memory(tree) => {
                self.u8(4);
                self.hash_const_tree(tree);
            }
        }
    }

    fn hash_const_tree(&mut self, tree: &ConstTree) {
        match tree {
            ConstTree::Unit => self.u8(0),
            ConstTree::Scalar { bits, width } => {
                self.u8(1);
                self.u128(*bits);
                self.u8(*width as u8);
            }
            ConstTree::Str(id) => {
                self.u8(2);
                self.hash_str(*id);
            }
            ConstTree::Aggregate(fields) => {
                self.u8(3);
                self.u64(fields.len() as u64);
                for field in fields {
                    self.hash_const_tree(field);
                }
            }
            ConstTree::Variant { variant, fields } => {
                self.u8(4);
                self.u32(variant.0);
                self.u64(fields.len() as u64);
                for field in fields {
                    self.hash_const_tree(field);
                }
            }
            ConstTree::Reference(inner) => {
                self.u8(5);
                self.hash_const_tree(inner);
            }
            ConstTree::Slice(elements) => {
                self.u8(6);
                self.u64(elements.len() as u64);
                for element in elements {
                    self.hash_const_tree(element);
                }
            }
            ConstTree::Global { target, offset } => {
                self.u8(7);
                self.hash_global(*target);
                self.u64(*offset);
            }
            ConstTree::Address(address) => {
                self.u8(8);
                self.u64(*address);
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                self.u8(9);
                self.hash_const_tree(data);
                self.hash_type_id(*concrete);
                self.hash_str(*vtable);
            }
            ConstTree::SliceAddress { address, length } => {
                self.u8(10);
                self.u64(*address);
                self.u64(*length);
            }
            ConstTree::StaticField { target, path } => {
                self.u8(11);
                self.hash_static_ref(*target);
                self.u64(path.len() as u64);
                for &step in path {
                    self.hash_static_step(step);
                }
            }
            ConstTree::StaticSlice {
                target,
                path,
                start,
                length,
            } => {
                self.u8(12);
                self.hash_static_ref(*target);
                self.u64(path.len() as u64);
                for &step in path {
                    self.hash_static_step(step);
                }
                self.u32(*start);
                self.u64(*length);
            }
            ConstTree::ConstSlot { index, elements } => {
                self.u8(13);
                self.u32(*index);
                self.u64(elements.len() as u64);
                for element in elements {
                    self.hash_const_tree(element);
                }
            }
        }
    }

    fn hash_global(&mut self, target: GlobalReference) {
        match target {
            GlobalReference::Function(item) => {
                self.u8(0);
                self.hash_direct_item(item);
            }
            GlobalReference::Static(target) => {
                self.u8(1);
                self.hash_static_ref(target);
            }
            GlobalReference::Type(ty) => {
                self.u8(2);
                self.hash_type_id(ty);
            }
        }
    }

    fn hash_cast_kind(&mut self, kind: CastKind) {
        match kind {
            CastKind::PointerExposeProvenance => self.u8(0),
            CastKind::PointerWithExposedProvenance => self.u8(1),
            CastKind::PointerCoercion => self.u8(2),
            CastKind::IntToInt => self.u8(3),
            CastKind::FloatToInt => self.u8(4),
            CastKind::FloatToFloat => self.u8(5),
            CastKind::IntToFloat => self.u8(6),
            CastKind::PtrToPtr => self.u8(7),
            CastKind::FnPtrToPtr => self.u8(8),
            CastKind::Transmute => self.u8(9),
            CastKind::Subtype => self.u8(10),
            CastKind::DynUpcast { slot } => {
                self.u8(11);
                match slot {
                    None => self.u8(0),
                    Some(slot) => {
                        self.u8(1);
                        self.u32(slot);
                    }
                }
            }
        }
    }

    fn hash_aggregate_kind(&mut self, kind: &AggregateKind) {
        match kind {
            AggregateKind::Array(ty) => {
                self.u8(0);
                self.hash_type_id(*ty);
            }
            AggregateKind::Tuple => self.u8(1),
            AggregateKind::Adt {
                definition,
                variant,
                active_field,
            } => {
                self.u8(2);
                self.hash_def_id(*definition);
                self.u32(variant.0);
                match active_field {
                    None => self.u8(0),
                    Some(field) => {
                        self.u8(1);
                        self.u32(field.0);
                    }
                }
            }
            AggregateKind::Closure(def) => {
                self.u8(3);
                self.hash_def_id(*def);
            }
            AggregateKind::Coroutine(def) => {
                self.u8(4);
                self.hash_def_id(*def);
            }
            AggregateKind::CoroutineClosure(def) => {
                self.u8(5);
                self.hash_def_id(*def);
            }
            AggregateKind::RawPointer { pointee, mutable } => {
                self.u8(6);
                self.hash_type_id(*pointee);
                self.bool(*mutable);
            }
        }
    }

    fn hash_rvalue(&mut self, value: &Rvalue) {
        match value {
            Rvalue::Use(operand) => {
                self.u8(0);
                self.hash_operand(operand);
            }
            Rvalue::Repeat { value, count } => {
                self.u8(1);
                self.hash_operand(value);
                self.u64(*count);
            }
            Rvalue::Reference { kind, place } => {
                self.u8(2);
                self.u8(*kind as u8);
                self.hash_place(place);
            }
            Rvalue::RawPointer { kind, place } => {
                self.u8(3);
                self.u8(*kind as u8);
                self.hash_place(place);
            }
            Rvalue::Cast {
                kind,
                value,
                result,
            } => {
                self.u8(4);
                self.hash_cast_kind(*kind);
                self.hash_operand(value);
                self.hash_type_id(*result);
            }
            Rvalue::Binary { op, left, right } => {
                self.u8(5);
                self.u8(*op as u8);
                self.hash_operand(left);
                self.hash_operand(right);
            }
            Rvalue::Unary { op, value } => {
                self.u8(6);
                self.u8(*op as u8);
                self.hash_operand(value);
            }
            Rvalue::Discriminant(place) => {
                self.u8(7);
                self.hash_place(place);
            }
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => {
                self.u8(8);
                self.hash_aggregate_kind(kind);
                self.hash_type_id(*result);
                self.u64(operands.len() as u64);
                for operand in operands {
                    self.hash_operand(operand);
                }
            }
            Rvalue::CopyForDeref(place) => {
                self.u8(9);
                self.hash_place(place);
            }
            Rvalue::WrapUnsafeBinder(operand) => {
                self.u8(10);
                self.hash_operand(operand);
            }
            Rvalue::Reborrow { mutable, place } => {
                self.u8(11);
                self.bool(*mutable);
                self.hash_place(place);
            }
        }
    }

    fn hash_unwind(&mut self, unwind: Unwind) {
        match unwind {
            Unwind::Continue => self.u8(0),
            Unwind::Unreachable => self.u8(1),
            Unwind::Terminate(reason) => {
                self.u8(2);
                self.u8(reason as u8);
            }
            Unwind::Cleanup(block) => {
                self.u8(3);
                self.hash_block(block);
            }
        }
    }

    fn hash_coroutine_kind(&mut self, kind: CoroutineKind) {
        match kind {
            CoroutineKind::Desugared { kind, source } => {
                self.u8(0);
                self.u8(kind as u8);
                self.u8(source as u8);
            }
            CoroutineKind::Coroutine { movable } => {
                self.u8(1);
                self.bool(movable);
            }
        }
    }

    fn hash_assert_message(&mut self, message: &AssertMessage) {
        match message {
            AssertMessage::BoundsCheck { length, index } => {
                self.u8(0);
                self.hash_operand(length);
                self.hash_operand(index);
            }
            AssertMessage::Overflow { op, left, right } => {
                self.u8(1);
                self.u8(*op as u8);
                self.hash_operand(left);
                self.hash_operand(right);
            }
            AssertMessage::OverflowNeg(operand) => {
                self.u8(2);
                self.hash_operand(operand);
            }
            AssertMessage::DivisionByZero(operand) => {
                self.u8(3);
                self.hash_operand(operand);
            }
            AssertMessage::RemainderByZero(operand) => {
                self.u8(4);
                self.hash_operand(operand);
            }
            AssertMessage::ResumedAfterReturn(kind) => {
                self.u8(5);
                self.hash_coroutine_kind(*kind);
            }
            AssertMessage::ResumedAfterPanic(kind) => {
                self.u8(6);
                self.hash_coroutine_kind(*kind);
            }
            AssertMessage::ResumedAfterDrop(kind) => {
                self.u8(7);
                self.hash_coroutine_kind(*kind);
            }
            AssertMessage::MisalignedPointer { required, found } => {
                self.u8(8);
                self.hash_operand(required);
                self.hash_operand(found);
            }
            AssertMessage::NullPointer => self.u8(9),
            AssertMessage::NullReference => self.u8(10),
            AssertMessage::InvalidEnum(operand) => {
                self.u8(11);
                self.hash_operand(operand);
            }
        }
    }

    fn hash_terminator(&mut self, terminator: &Terminator) {
        match terminator {
            // Borrowck edges collapse to their real Goto edge, matching Normalizer.
            Terminator::Goto(target)
            | Terminator::FalseEdge { real: target, .. }
            | Terminator::FalseUnwind { real: target, .. } => {
                self.u8(0);
                self.hash_block(*target);
            }
            Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } => {
                self.u8(1);
                self.hash_operand(discriminant);
                self.u64(targets.len() as u64);
                for &(value, target) in targets {
                    self.u128(value);
                    self.hash_block(target);
                }
                self.hash_block(*otherwise);
            }
            Terminator::Return => self.u8(2),
            Terminator::Unreachable => self.u8(3),
            Terminator::Call(call) => {
                self.u8(4);
                self.hash_call(call);
            }
            Terminator::Drop {
                place,
                target,
                unwind,
                replace,
                async_drop,
                glue,
            } => {
                self.u8(5);
                self.hash_place(place);
                self.hash_block(*target);
                self.hash_unwind(*unwind);
                self.bool(*replace);
                match async_drop {
                    None => self.u8(0),
                    Some(block) => {
                        self.u8(1);
                        self.hash_block(*block);
                    }
                }
                self.hash_drop_glue(*glue);
            }
            Terminator::Assert {
                condition,
                expected,
                message,
                target,
                unwind,
                track_caller,
            } => {
                self.u8(6);
                self.hash_operand(condition);
                self.bool(*expected);
                self.hash_assert_message(message);
                self.hash_block(*target);
                self.hash_unwind(*unwind);
                self.hash_caller_location(*track_caller);
            }
            Terminator::UnwindResume => self.u8(7),
            Terminator::UnwindTerminate(reason) => {
                self.u8(8);
                self.u8(*reason as u8);
            }
        }
    }

    fn hash_call(&mut self, call: &Call) {
        let Call {
            callee,
            semantic,
            arguments,
            destination,
            target,
            unwind,
            track_caller,
        } = call;
        // Visit fields in the exact same order as `Normalizer::call` so first-mention intern IDs
        // assigned on `(body, interns)` match `NormalizedBody::of(body, interns).hash()`.
        self.hash_callee(callee);
        self.u64(arguments.len() as u64);
        for argument in arguments {
            self.hash_operand(argument);
        }
        self.hash_place(destination);
        match target {
            None => self.u8(0),
            Some(block) => {
                self.u8(1);
                self.hash_block(*block);
            }
        }
        self.hash_unwind(*unwind);
        self.hash_caller_location(*track_caller);
        self.hash_call_semantic(semantic);
    }

    fn hash_call_semantic(&mut self, semantic: &CallSemantic) {
        match semantic {
            CallSemantic::Ordinary => self.u8(0),
            CallSemantic::GlobalAllocator => self.u8(1),
            CallSemantic::RawParts => self.u8(2),
            CallSemantic::Host(host) => {
                self.u8(3);
                self.hash_host(host);
            }
            CallSemantic::Standard(op) => {
                self.u8(4);
                self.u32(*op as u32);
            }
        }
    }

    fn hash_callee(&mut self, callee: &Callee) {
        match callee {
            Callee::Direct(item) => {
                self.u8(0);
                self.hash_direct_item(*item);
            }
            Callee::Foreign { definition, symbol } => {
                self.u8(1);
                self.hash_def_id(*definition);
                self.hash_str(*symbol);
            }
            Callee::Indirect {
                function,
                signature,
            } => {
                self.u8(2);
                self.hash_operand(function);
                self.hash_type_id(*signature);
            }
            Callee::Intrinsic {
                name,
                types,
                fallback,
            } => {
                self.u8(3);
                self.hash_str(*name);
                self.hash_type_ids(types);
                match fallback {
                    None => self.u8(0),
                    Some(target) => {
                        self.u8(1);
                        self.hash_direct_item(*target);
                    }
                }
            }
            Callee::Virtual { slot, receiver } => {
                self.u8(4);
                self.u32(*slot);
                self.hash_type_id(*receiver);
            }
            Callee::Runtime { member, sysroot } => {
                self.u8(5);
                self.hash_str(*member);
                self.bool(*sysroot);
            }
            Callee::Nop => self.u8(6),
        }
    }

    fn hash_host(&mut self, host: &HostPayload) {
        match host {
            HostPayload::Extern(id) => {
                self.u8(0);
                self.hash_bytes(*id);
            }
            HostPayload::Block(id) => {
                self.u8(1);
                self.hash_bytes(*id);
            }
            HostPayload::Marker {
                section,
                def,
                helpers,
            } => {
                self.u8(2);
                self.hash_str(*section);
                self.hash_def_id(*def);
                self.u64(helpers.len() as u64);
                for &(name, item) in helpers {
                    self.hash_str(name);
                    self.hash_direct_item(item);
                }
            }
            HostPayload::Map { marker } => {
                self.u8(3);
                self.hash_str(*marker);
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
            Constant::Scalar { bits, width } => Constant::Scalar {
                bits: *bits,
                width: *width,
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
            ConstTree::Scalar { bits, width } => ConstTree::Scalar {
                bits: *bits,
                width: *width,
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
        let semantic = match &call.semantic {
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
    let entry_succs = InlineSuccs::of(&func.blocks[entry].terminator);
    if entry_succs.as_slice().is_empty() {
        return vec![entry];
    }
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
    stack.push((entry, entry_succs, 0));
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

    struct TestInternPair {
        interns_a: Interns,
        interns_b: Interns,
        ids_a: TestIds,
        ids_b: TestIds,
    }

    #[derive(Clone, Copy)]
    struct TestIds {
        file: StrId,
        callee: StrId,
        marker: StrId,
        helper: StrId,
        vtable: StrId,
        field: StrId,
        lit: StrId,
        blob: BytesId,
        fact: SourceFactId,
    }

    fn make_reordered_interns() -> TestInternPair {
        let mut interns_a = Interns::new();
        let file_a = interns_a.intern_str("src/demo.rs");
        let ids_a = TestIds {
            file: file_a,
            callee: interns_a.intern_str("demo$callee"),
            marker: interns_a.intern_str("mires.host.test"),
            helper: interns_a.intern_str("helper_key"),
            vtable: interns_a.intern_str("vtable$super"),
            field: interns_a.intern_str("field_x"),
            lit: interns_a.intern_str("hello"),
            blob: interns_a.intern_bytes(b"\x01\x02host-blob"),
            fact: interns_a.intern_source_fact(SourceFact {
                file: file_a,
                line: 42,
                col: 9,
            }),
        };

        let mut interns_b = Interns::new();
        interns_b.intern_str("decoy_0");
        interns_b.intern_str("decoy_1");
        interns_b.intern_bytes(b"decoy_blob");
        let decoy_file = interns_b.intern_str("decoy.rs");
        interns_b.intern_source_fact(SourceFact {
            file: decoy_file,
            line: 1,
            col: 1,
        });
        let lit_b = interns_b.intern_str("hello");
        let field_b = interns_b.intern_str("field_x");
        let vtable_b = interns_b.intern_str("vtable$super");
        let helper_b = interns_b.intern_str("helper_key");
        let marker_b = interns_b.intern_str("mires.host.test");
        let callee_b = interns_b.intern_str("demo$callee");
        let file_b = interns_b.intern_str("src/demo.rs");
        let blob_b = interns_b.intern_bytes(b"\x01\x02host-blob");
        let fact_b = interns_b.intern_source_fact(SourceFact {
            file: file_b,
            line: 42,
            col: 9,
        });
        let ids_b = TestIds {
            file: file_b,
            callee: callee_b,
            marker: marker_b,
            helper: helper_b,
            vtable: vtable_b,
            field: field_b,
            lit: lit_b,
            blob: blob_b,
            fact: fact_b,
        };
        TestInternPair {
            interns_a,
            interns_b,
            ids_a,
            ids_b,
        }
    }

    fn sample_fn_body(ids: TestIds, swap_order: bool) -> Body {
        use crate::index_vec::IndexVec;
        use crate::jir::semantic::{
            BinaryOp, BorrowKind, InlineHint, StandardOperation, TerminateReason, UnaryOp,
        };
        use crate::jir::types::{FieldIdx, VariantIdx};

        let def = DefinitionId {
            crate_id: 7,
            local_hash: 11,
        };
        let item_a = crate::jir::semantic::ItemId {
            definition: def,
            instantiation: 101,
        };
        let item_b = crate::jir::semantic::ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 22,
            },
            instantiation: 202,
        };
        let t0 = if swap_order { LocalId(4) } else { LocalId(2) };
        let t1 = if swap_order { LocalId(2) } else { LocalId(3) };
        let bb_second = if swap_order { BlockId(2) } else { BlockId(1) };
        let bb_cleanup = if swap_order { BlockId(3) } else { BlockId(2) };

        let mut locals = vec![
            Local {
                role: LocalRole::Return,
                ty: TypeId(1),
            },
            Local {
                role: LocalRole::Argument,
                ty: TypeId(2),
            },
            Local {
                role: LocalRole::Temporary,
                ty: TypeId(3),
            },
            Local {
                role: LocalRole::Temporary,
                ty: TypeId(3),
            },
        ];
        if swap_order {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: TypeId(3),
            });
        }
        let place = |local: LocalId, ty: TypeId| Place {
            local,
            projection: vec![
                Projection::Field {
                    field: FieldIdx(0),
                    ty,
                },
                Projection::Index(LocalId(1)),
            ],
            ty,
        };

        let mut b0_stmts = Vec::new();
        if swap_order {
            b0_stmts.push(Statement {
                kind: StatementKind::StorageLive(LocalId(3)),
            });
            b0_stmts.push(Statement {
                kind: StatementKind::Nop,
            });
        }
        b0_stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: place(t0, TypeId(3)),
                value: Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: Operand {
                        ty: TypeId(2),
                        kind: OperandKind::Copy(place(LocalId(1), TypeId(2))),
                    },
                    right: Operand {
                        ty: TypeId(4),
                        kind: OperandKind::Constant(Constant::String(ids.lit)),
                    },
                },
            },
        });
        b0_stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: t1,
                    projection: Vec::new(),
                    ty: TypeId(3),
                },
                value: Rvalue::Unary {
                    op: UnaryOp::Neg,
                    value: Operand {
                        ty: TypeId(3),
                        kind: OperandKind::Move(Place {
                            local: t0,
                            projection: Vec::new(),
                            ty: TypeId(3),
                        }),
                    },
                },
            },
        });
        b0_stmts.push(Statement {
            kind: StatementKind::SetDiscriminant {
                place: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: TypeId(1),
                },
                variant: VariantIdx(1),
            },
        });
        if swap_order {
            b0_stmts.push(Statement {
                kind: StatementKind::StorageDead(LocalId(3)),
            });
        }

        let b0 = BasicBlock {
            cleanup: false,
            statements: b0_stmts,
            terminator: Terminator::Call(Call {
                callee: Callee::Direct(DirectItemRef {
                    item: item_b,
                    link_name: ids.callee,
                }),
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: ids.marker,
                    def,
                    helpers: vec![(
                        ids.helper,
                        DirectItemRef {
                            item: item_b,
                            link_name: ids.callee,
                        },
                    )],
                }),
                arguments: vec![Operand {
                    ty: TypeId(3),
                    kind: OperandKind::Copy(Place {
                        local: t1,
                        projection: Vec::new(),
                        ty: TypeId(3),
                    }),
                }],
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: TypeId(1),
                },
                target: Some(bb_second),
                unwind: Unwind::Cleanup(bb_cleanup),
                track_caller: CallerLocation::Site(ids.fact),
            }),
        };
        let b_second = BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: TypeId(1),
                    },
                    value: Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: Place {
                            local: t1,
                            projection: Vec::new(),
                            ty: TypeId(3),
                        },
                    },
                },
            }],
            terminator: Terminator::Call(Call {
                callee: Callee::Runtime {
                    member: ids.callee,
                    sysroot: false,
                },
                semantic: CallSemantic::Host(HostPayload::Block(ids.blob)),
                arguments: Vec::new(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: TypeId(1),
                },
                target: None,
                unwind: Unwind::Terminate(TerminateReason::Abi),
                track_caller: CallerLocation::Forward,
            }),
        };
        let b_cleanup = BasicBlock {
            cleanup: true,
            statements: Vec::new(),
            terminator: Terminator::UnwindResume,
        };
        let b_dead = BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        };

        let blocks = if swap_order {
            vec![b0, b_dead, b_second, b_cleanup]
        } else {
            vec![b0, b_second, b_cleanup]
        };
        Body::Function(FnBody {
            item: item_a,
            semantic: BodySemantic::Standard(StandardOperation::VecPush),
            signature: Signature {
                arguments: vec![TypeId(2)],
                result: TypeId(1),
                abi: AbiSignature {
                    parameters: 1,
                    spread: Some(SpreadArgument {
                        local: LocalId(1),
                        arity: 2,
                    }),
                    caller_location: true,
                    inline: InlineHint::Hint,
                },
            },
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
        })
    }

    #[test]
    fn streaming_hash_matches_normalized_fn_body_with_alpha_renaming() {
        use crate::jir::semantic::InlineHint;

        let mut pair = make_reordered_interns();
        let fn_a = sample_fn_body(pair.ids_a, false);
        let fn_b = sample_fn_body(pair.ids_b, true);
        assert_eq!(
            semantic_hash(&fn_a, &pair.interns_a),
            semantic_hash(&fn_b, &pair.interns_b)
        );
        assert_eq!(
            semantic_hash(&fn_a, &pair.interns_a),
            NormalizedBody::of(&fn_a, &pair.interns_a).hash()
        );
        assert_eq!(
            semantic_hash(&fn_b, &pair.interns_b),
            NormalizedBody::of(&fn_b, &pair.interns_b).hash()
        );

        let mut fn_diff = fn_a.clone();
        fn_diff.as_fn_mut().unwrap().signature.abi.inline = InlineHint::Never;
        assert_ne!(
            semantic_hash(&fn_a, &pair.interns_a),
            semantic_hash(&fn_diff, &pair.interns_a)
        );
        let mut fn_diff_fact = fn_a.clone();
        let other_fact = pair.interns_a.intern_source_fact(SourceFact {
            file: pair.ids_a.file,
            line: 43,
            col: 9,
        });
        if let Terminator::Call(call) =
            &mut fn_diff_fact.as_fn_mut().unwrap().blocks[BlockId(0)].terminator
        {
            call.track_caller = CallerLocation::Site(other_fact);
        }
        assert_ne!(
            semantic_hash(&fn_a, &pair.interns_a),
            semantic_hash(&fn_diff_fact, &pair.interns_a)
        );
    }

    #[test]
    fn streaming_hash_matches_normalized_static_and_vtable_and_distinguishes_variants() {
        use std::num::NonZeroU64;

        use crate::jir::semantic::NonEmpty;
        use crate::jir::types::IntWidth;

        let pair = make_reordered_interns();
        let def = DefinitionId {
            crate_id: 7,
            local_hash: 11,
        };
        let item_a = crate::jir::semantic::ItemId {
            definition: def,
            instantiation: 101,
        };
        let item_b = crate::jir::semantic::ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 22,
            },
            instantiation: 202,
        };

        let make_static = |ids: TestIds| {
            Body::Static(StaticBody {
                item: item_a,
                ty: TypeId(10),
                mutable: true,
                init: ConstTree::Aggregate(vec![
                    ConstTree::Str(ids.lit),
                    ConstTree::Scalar {
                        bits: 99,
                        width: IntWidth::W32,
                    },
                    ConstTree::Dyn {
                        data: Box::new(ConstTree::Unit),
                        concrete: TypeId(11),
                        vtable: ids.vtable,
                    },
                    ConstTree::StaticField {
                        target: StaticRef {
                            definition: def,
                            link_name: ids.callee,
                        },
                        path: NonEmpty::new(
                            StaticStep::Field(ids.field),
                            vec![StaticStep::Index(3)],
                        ),
                    },
                    ConstTree::StaticSlice {
                        target: StaticRef {
                            definition: def,
                            link_name: ids.callee,
                        },
                        path: vec![StaticStep::Field(ids.field)],
                        start: 1,
                        length: 4,
                    },
                    ConstTree::ConstSlot {
                        index: 0,
                        elements: vec![
                            ConstTree::Address(16),
                            ConstTree::SliceAddress {
                                address: 32,
                                length: 2,
                            },
                        ],
                    },
                ]),
            })
        };
        let static_a = make_static(pair.ids_a);
        let static_b = make_static(pair.ids_b);
        assert_eq!(
            semantic_hash(&static_a, &pair.interns_a),
            semantic_hash(&static_b, &pair.interns_b)
        );
        assert_eq!(
            semantic_hash(&static_a, &pair.interns_a),
            NormalizedBody::of(&static_a, &pair.interns_a).hash()
        );
        let mut static_immut = static_a.clone();
        static_immut.as_static_mut().unwrap().mutable = false;
        assert_ne!(
            semantic_hash(&static_a, &pair.interns_a),
            semantic_hash(&static_immut, &pair.interns_a)
        );

        let make_vtable = |ids: TestIds| {
            Body::Vtable(VtableBody {
                item: item_a,
                concrete: TypeId(20),
                trait_ref: Some(crate::jir::semantic::TraitRefKey::non_generic(def)),
                drop_in_place: Some(DirectItemRef {
                    item: item_b,
                    link_name: ids.callee,
                }),
                size: 16,
                align: NonZeroU64::new(8).expect("non-zero align"),
                methods: vec![
                    VtableMethod::Method(DirectItemRef {
                        item: item_b,
                        link_name: ids.callee,
                    }),
                    VtableMethod::Vacant,
                    VtableMethod::TraitVPtr(ids.vtable),
                ],
            })
        };
        let vtable_a = make_vtable(pair.ids_a);
        let vtable_b = make_vtable(pair.ids_b);
        assert_eq!(
            semantic_hash(&vtable_a, &pair.interns_a),
            semantic_hash(&vtable_b, &pair.interns_b)
        );
        assert_eq!(
            semantic_hash(&vtable_a, &pair.interns_a),
            NormalizedBody::of(&vtable_a, &pair.interns_a).hash()
        );
        let mut vtable_diff = vtable_a.clone();
        vtable_diff.as_vtable_mut().unwrap().methods[1] =
            VtableMethod::TraitVPtr(pair.ids_a.vtable);
        assert_ne!(
            semantic_hash(&vtable_a, &pair.interns_a),
            semantic_hash(&vtable_diff, &pair.interns_a)
        );
        let mut vtable_diff_args = vtable_a.clone();
        vtable_diff_args.as_vtable_mut().unwrap().trait_ref =
            Some(crate::jir::semantic::TraitRefKey::new(def, 42));
        assert_ne!(
            semantic_hash(&vtable_a, &pair.interns_a),
            semantic_hash(&vtable_diff_args, &pair.interns_a)
        );

        let fn_a = sample_fn_body(pair.ids_a, false);
        assert_ne!(
            semantic_hash(&fn_a, &pair.interns_a),
            semantic_hash(&static_a, &pair.interns_a)
        );
        assert_ne!(
            semantic_hash(&static_a, &pair.interns_a),
            semantic_hash(&vtable_a, &pair.interns_a)
        );
    }

    #[test]
    fn streaming_hash_matches_normalized_body_for_unresolved_bytes_and_source_facts() {
        use crate::index_vec::IndexVec;
        let interns = Interns::new();
        let body = Body::Function(FnBody {
            item: crate::jir::semantic::ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 3,
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: TypeId(1),
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Host(HostPayload::Extern(BytesId(555))),
                    arguments: Vec::new(),
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: TypeId(1),
                    },
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(SourceFactId(888)),
                }),
            }]),
        });
        let normalized = NormalizedBody::of(&body, &interns);
        assert_eq!(semantic_hash(&body, &interns), normalized.hash());
    }
}
