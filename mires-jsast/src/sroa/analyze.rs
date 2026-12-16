//! Escape, use, `try`/`catch` liveness, and aggregate shape analysis for JS-AST SROA.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, BinOp,
    Expr, ImportSpecifiers, Stmt, UnOp, Visit,
};

#[inline]
fn hash_str(s: &str) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32) ^ (h >> 16)) as usize
}

/// Deterministic O(1) borrowed `&str -> u32` table backed by a sorted `Vec<&'a str>`.
///
/// Indices `0..len()` are in strict lexicographical order (matching `BTreeMap`/`BTreeSet`
/// iteration order). Small tables (`<= 8`) scan linearly with zero extra heap allocation; larger
/// tables build one flat open-addressed lookup table with fixed-key FNV-1a hashing.
pub(super) struct LocalIndex<'a> {
    names: Vec<&'a str>,
    slots: Vec<u32>,
    mask: usize,
}

impl<'a> LocalIndex<'a> {
    pub(super) fn from_unsorted(mut names: Vec<&'a str>) -> Self {
        names.sort_unstable();
        names.dedup();
        Self::from_sorted_deduped(names)
    }

    pub(super) fn from_sorted_deduped(names: Vec<&'a str>) -> Self {
        if names.len() <= 8 {
            return Self {
                names,
                slots: Vec::new(),
                mask: 0,
            };
        }
        let cap = (names.len() * 2).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for (idx, &name) in names.iter().enumerate() {
            let mut pos = hash_str(name) & mask;
            while slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            slots[pos] = (idx as u32) + 1;
        }
        Self { names, slots, mask }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.names.len()
    }

    #[inline]
    pub(super) fn name(&self, id: u32) -> &'a str {
        self.names[id as usize]
    }

    #[inline]
    pub(super) fn names(&self) -> &[&'a str] {
        &self.names
    }

    #[inline]
    pub(super) fn contains(&self, s: &str) -> bool {
        self.get(s).is_some()
    }

    #[inline]
    pub(super) fn get(&self, s: &str) -> Option<u32> {
        if self.slots.is_empty() {
            for (i, &name) in self.names.iter().enumerate() {
                if name == s {
                    return Some(i as u32);
                }
            }
            return None;
        }
        let mut pos = hash_str(s) & self.mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                return None;
            }
            let idx = entry - 1;
            if self.names[idx as usize] == s {
                return Some(idx);
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

/// Deterministic O(1) owned `String -> V` lookup map for AST rewrite passes.
///
/// Small maps (`<= 8`) scan linearly; larger maps use one flat open-addressed index table so
/// AST rewriting never chases `BTreeMap` pointers on every identifier.
pub(super) struct OwnedStrMap<V> {
    entries: Vec<(String, V)>,
    slots: Vec<u32>,
    mask: usize,
}

impl<V> OwnedStrMap<V> {
    pub(super) fn from_entries(entries: Vec<(String, V)>) -> Self {
        if entries.len() <= 8 {
            return Self {
                entries,
                slots: Vec::new(),
                mask: 0,
            };
        }
        let cap = (entries.len() * 2).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for (idx, (key, _)) in entries.iter().enumerate() {
            let mut pos = hash_str(key) & mask;
            while slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            slots[pos] = (idx as u32) + 1;
        }
        Self {
            entries,
            slots,
            mask,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(super) fn get(&self, key: &str) -> Option<&V> {
        if self.slots.is_empty() {
            for (k, v) in &self.entries {
                if k == key {
                    return Some(v);
                }
            }
            return None;
        }
        let mut pos = hash_str(key) & self.mask;
        loop {
            let entry = self.slots[pos];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if self.entries[idx].0 == key {
                return Some(&self.entries[idx].1);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline]
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

/// Maximum fixed array literal length eligible for JS-AST SROA (`[T; 1..=10]`).
pub(super) const MAX_ARRAY_LEN: usize = 10;

/// Maximum fixed array length for copied array components (`x = y`).
const MAX_EXTENDED_ARRAY_COPY_LEN: usize = 4;

/// Lifetime-preserving AST visitor for zero-clone borrowed SROA analysis.
pub(super) trait VisitRef<'a>: Sized {
    fn visit_stmts(&mut self, stmts: &'a [Stmt]) {
        for stmt in stmts {
            self.visit_stmt(stmt);
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        walk_stmt_ref(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        walk_expr_ref(self, expr);
    }

    fn visit_assign_target(&mut self, target: &'a AssignTarget) {
        walk_assign_target_ref(self, target);
    }
}

pub(super) fn walk_assign_target_ref<'a, V: VisitRef<'a>>(
    visitor: &mut V,
    target: &'a AssignTarget,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member(obj, _) => visitor.visit_expr(obj),
        AssignTarget::Index(obj, idx) => {
            visitor.visit_expr(obj);
            visitor.visit_expr(idx);
        }
    }
}

pub(super) fn walk_stmt_ref<'a, V: VisitRef<'a>>(visitor: &mut V, stmt: &'a Stmt) {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => visitor.visit_expr(e),
        Stmt::Let(_, init) | Stmt::Return(init) => {
            if let Some(e) = init {
                visitor.visit_expr(e);
            }
        }
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(e) = init {
                    visitor.visit_expr(e);
                }
            }
        }
        Stmt::If(test, then, els) => {
            visitor.visit_expr(test);
            visitor.visit_stmts(then);
            if let Some(els) = els {
                visitor.visit_stmts(els);
            }
        }
        Stmt::Switch(disc, cases) => {
            visitor.visit_expr(disc);
            for case in cases {
                for test in case.tests() {
                    visitor.visit_expr(test);
                }
                visitor.visit_stmts(case.body());
            }
        }
        Stmt::Labeled(_, inner) => visitor.visit_stmt(inner),
        Stmt::LoopForever(body) | Stmt::Block(body) => visitor.visit_stmts(body),
        Stmt::While(test, body) => {
            visitor.visit_expr(test);
            visitor.visit_stmts(body);
        }
        Stmt::TryCatch { body, handler, .. } => {
            visitor.visit_stmts(body);
            visitor.visit_stmts(handler);
        }
        Stmt::FunctionDecl { body, .. } => visitor.visit_stmts(body),
        Stmt::Continue(_)
        | Stmt::Break(_)
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Loc(_) => {}
    }
}

pub(super) fn walk_expr_ref<'a, V: VisitRef<'a>>(visitor: &mut V, expr: &'a Expr) {
    match expr {
        Expr::Member(obj, _) | Expr::Unary(_, obj) => visitor.visit_expr(obj),
        Expr::Index(a, b) | Expr::Binary(_, a, b) => {
            visitor.visit_expr(a);
            visitor.visit_expr(b);
        }
        Expr::Assign(target, rhs) | Expr::CompoundAssign(_, target, rhs) => {
            visitor.visit_assign_target(target);
            visitor.visit_expr(rhs);
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            visitor.visit_expr(callee);
            for arg in args {
                visitor.visit_expr(arg.expr());
            }
        }
        Expr::Cond(c, t, e) => {
            visitor.visit_expr(c);
            visitor.visit_expr(t);
            visitor.visit_expr(e);
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                visitor.visit_expr(v);
            }
        }
        Expr::Array(items) => {
            for item in items {
                visitor.visit_expr(item.expr());
            }
        }
        Expr::Seq(items) => {
            for item in items {
                visitor.visit_expr(item);
            }
        }
        Expr::Arrow(_, ArrowBody::Expr(body)) => visitor.visit_expr(body),
        Expr::Arrow(_, ArrowBody::Block(body)) => visitor.visit_stmts(body),
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Raw(_) => {}
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TypedArrayElem {
    F64,
    F32,
    I32,
    U32,
    I16,
    U16,
    I8,
    U8,
}

const SHADOWED_MATH_BIT: u16 = 1 << 8;

impl TypedArrayElem {
    pub(super) fn from_ctor(name: &str) -> Option<Self> {
        match name {
            "Float64Array" => Some(Self::F64),
            "Float32Array" => Some(Self::F32),
            "Int32Array" => Some(Self::I32),
            "Uint32Array" => Some(Self::U32),
            "Int16Array" => Some(Self::I16),
            "Uint16Array" => Some(Self::U16),
            "Int8Array" => Some(Self::I8),
            "Uint8Array" => Some(Self::U8),
            _ => None,
        }
    }

    pub(super) const fn shadow_mask(self) -> u16 {
        match self {
            Self::F64 => 1 << 0,
            Self::F32 => (1 << 1) | SHADOWED_MATH_BIT,
            Self::I32 => 1 << 2,
            Self::U32 => 1 << 3,
            Self::I16 => 1 << 4,
            Self::U16 => 1 << 5,
            Self::I8 => 1 << 6,
            Self::U8 => 1 << 7,
        }
    }

    pub(super) fn coerce(self, expr: Expr) -> Expr {
        match self {
            Self::F64 => {
                if is_guaranteed_f64_expr(&expr) {
                    expr
                } else {
                    jsast::unary(UnOp::Pos, expr)
                }
            }
            Self::F32 => jsast::method_call(jsast::id("Math"), "fround", vec![expr]),
            Self::I32 => jsast::i32_wrap(expr),
            Self::U32 => jsast::u32_wrap(expr),
            Self::I16 => jsast::binary(
                BinOp::Shr,
                jsast::binary(BinOp::Shl, expr, jsast::num(16.0)),
                jsast::num(16.0),
            ),
            Self::U16 => jsast::binary(BinOp::BitAnd, expr, jsast::num(65535.0)),
            Self::I8 => jsast::binary(
                BinOp::Shr,
                jsast::binary(BinOp::Shl, expr, jsast::num(24.0)),
                jsast::num(24.0),
            ),
            Self::U8 => jsast::binary(BinOp::BitAnd, expr, jsast::num(255.0)),
        }
    }
}

fn is_guaranteed_f64_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::Unary(UnOp::Neg | UnOp::Pos | UnOp::BitNot, _)
            | Expr::Binary(
                BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitOr
                    | BinOp::BitAnd
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::UShr,
                _,
                _,
            )
    )
}

pub(super) enum TypedArrayInit<'a> {
    Elems(&'a [ArgOrElem]),
    Zeroed(usize),
}

pub(super) fn match_typed_array_new(expr: &Expr) -> Option<(TypedArrayElem, TypedArrayInit<'_>)> {
    let Expr::New(callee, args) = expr else {
        return None;
    };
    let Expr::Ident(ctor) = callee.as_ref() else {
        return None;
    };
    let elem = TypedArrayElem::from_ctor(ctor)?;
    let [ArgOrElem::Value(arg)] = args.as_slice() else {
        return None;
    };
    match arg {
        Expr::Array(elems)
            if !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread) =>
        {
            Some((elem, TypedArrayInit::Elems(elems)))
        }
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 1.0 && *n <= MAX_ARRAY_LEN as f64 =>
        {
            Some((elem, TypedArrayInit::Zeroed(*n as usize)))
        }
        _ => None,
    }
}

pub(super) fn unwrap_seq_tail(expr: &Expr) -> (&[Expr], &Expr) {
    if let Expr::Seq(items) = expr {
        if let Some((last, prefix)) = items.split_last() {
            if !prefix.is_empty() {
                return (prefix, last);
            }
        }
    }
    (&[], expr)
}

pub(super) fn collect_shadowed_typed_ctors(params: &[String], body: &[Stmt]) -> u16 {
    fn bit_for(name: &str) -> u16 {
        if name == "Math" {
            SHADOWED_MATH_BIT
        } else {
            TypedArrayElem::from_ctor(name).map_or(0, |e| e.shadow_mask() & !SHADOWED_MATH_BIT)
        }
    }
    struct ShadowScan(u16);
    impl Visit for ShadowScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.0 |= bit_for(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0 |= bit_for(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.0 |= bit_for(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0 |= bit_for(name);
                    for p in params {
                        self.0 |= bit_for(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Arrow(params, _) = expr {
                for p in params {
                    self.0 |= bit_for(p);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = ShadowScan(0);
    for p in params {
        scan.0 |= bit_for(p);
    }
    scan.visit_stmts(body);
    scan.0
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum RawShape<'a> {
    Object(Vec<&'a str>),
    Array(usize),
    TypedArray { elem: TypedArrayElem, len: usize },
}

impl RawShape<'_> {
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Object(fields) => fields.is_empty(),
            Self::Array(len) | Self::TypedArray { len, .. } => *len == 0,
        }
    }

    pub(super) fn lane_count(&self) -> usize {
        match self {
            Self::Object(fields) => fields.len(),
            Self::Array(len) | Self::TypedArray { len, .. } => *len,
        }
    }
}

/// Source expression written to a pointer record's `$b` lane.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BufSource<'a> {
    /// `peer.$b` (if `peer` belongs to the same `pointer_eq` component it preserves the buffer).
    PeerBuf(&'a str),
    /// Bare identifier `x` (e.g. `bytes`).
    Ident(&'a str),
    /// Property access `x.prop` (e.g. `slice.$b`).
    Member(&'a str, &'a str),
    /// Any other expression (call, literal, computed index, etc.).
    Opaque,
}

fn classify_buf_source(expr: &Expr) -> BufSource<'_> {
    match expr {
        Expr::Ident(name) => BufSource::Ident(name.as_str()),
        Expr::Member(obj, prop) => {
            if let Expr::Ident(root) = obj.as_ref() {
                if prop == crate::ptr::BUF {
                    BufSource::PeerBuf(root.as_str())
                } else {
                    BufSource::Member(root.as_str(), prop.as_str())
                }
            } else {
                BufSource::Opaque
            }
        }
        _ => BufSource::Opaque,
    }
}

/// In-place property mutation state for an object local.
///
/// Makes `stores_buf == true && stores_field == false` unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ObjectFieldStore {
    /// No in-place property assignment observed.
    #[default]
    None,
    /// In-place assignment to a non-`$b` property observed (`local.field = ...`).
    NonBufField,
    /// In-place assignment to `$b` (and possibly other properties) observed (`local.$b = ...`).
    IncludesBuf,
}

impl ObjectFieldStore {
    const fn any(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn stores_buf(self) -> bool {
        matches!(self, Self::IncludesBuf)
    }

    fn record(&mut self, is_buf: bool) {
        if is_buf {
            *self = Self::IncludesBuf;
        } else if *self == Self::None {
            *self = Self::NonBufField;
        }
    }
}

/// Usage facts for a local classified as an object aggregate.
#[derive(Default)]
pub(super) struct ObjectLocalUse<'a> {
    /// The field names of each whole-value object assignment, in the order the literal writes them.
    pub(super) written: Vec<Vec<&'a str>>,
    /// The `$b` buffer sources observed in whole-value object assignments to this local.
    written_bufs: Vec<BufSource<'a>>,
    /// Other locals compared with this one by `__rt.ptr_eq`. Pointer identity is the scalar
    /// `buf`/`off`/`sc` tuple, so a connected record group can compare those lanes directly.
    pointer_eq: Vec<u32>,
    /// The field names read or written through an object local (small deduplicated list).
    fields: Vec<&'a str>,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    /// This is safe to split, but belongs to the bounded small-product extension rather than the
    /// historical same-literal rule.
    self_update: bool,
    /// Whether a field (and specifically `$b`) of the local is assigned in place.
    field_store: ObjectFieldStore,
}

impl<'a> ObjectLocalUse<'a> {
    #[inline]
    fn add_field(&mut self, field: &'a str) {
        if !self.fields.contains(&field) {
            self.fields.push(field);
        }
    }

    #[inline]
    fn add_pointer_eq(&mut self, peer: u32) {
        if !self.pointer_eq.contains(&peer) {
            self.pointer_eq.push(peer);
        }
    }
}

/// Usage facts for a local classified as a fixed-length array (or TypedArray) aggregate.
#[derive(Default)]
struct ArrayLocalUse {
    /// The lengths of each whole-value fixed-length array assignment.
    written_lens: Vec<usize>,
    /// Bitmask of constant integer indices (`0..MAX_ARRAY_LEN`) read or written through this local.
    indices_mask: u16,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    self_update: bool,
    /// Whether an element of the local is assigned in place (`local[k] = ...`).
    stores_elem: bool,
    /// `None` = no literal writes yet, `Some(None)` = plain JS array, `Some(Some(e))` = TypedArray.
    typed_elem: Option<Option<TypedArrayElem>>,
    /// Whether a compound assignment (`local[k] += ...`) targets an element of this local.
    has_compound_store: bool,
}

/// Exclusive aggregate classification of a function-scoped local during SROA collection.
///
/// Replaces the flat tagged-union fields on [`LocalUse`] so contradictory object/array/opaque
/// states cannot be constructed.
#[derive(Default)]
enum LocalUseState<'a> {
    /// No object- or array-specific access observed yet (may still have whole-local copies).
    #[default]
    Undetermined,
    /// Used exclusively as an object aggregate.
    Object(ObjectLocalUse<'a>),
    /// Used exclusively as a fixed-length array aggregate.
    Array(ArrayLocalUse),
    /// Used in a way incompatible with scalar replacement.
    Opaque,
}

/// What one function-scoped local is used for, as far as splitting it is concerned.
#[derive(Default)]
pub(super) struct LocalUse<'a> {
    /// Other locals assigned to this local as a whole value (`this = source`).
    ///
    /// Kept alongside [`LocalUseState`] so whole-local copy edges stay visible to connected
    /// components even after one endpoint transitions to [`LocalUseState::Opaque`].
    copies: Vec<u32>,
    /// Mutually exclusive aggregate classification for this local.
    state: LocalUseState<'a>,
}

impl<'a> LocalUse<'a> {
    #[inline]
    fn add_copy(&mut self, source: u32) {
        if !self.copies.contains(&source) {
            self.copies.push(source);
        }
    }

    fn is_opaque(&self) -> bool {
        matches!(self.state, LocalUseState::Opaque)
    }

    fn mark_opaque(&mut self) {
        self.state = LocalUseState::Opaque;
    }

    pub(super) fn as_object(&self) -> Option<&ObjectLocalUse<'a>> {
        match &self.state {
            LocalUseState::Object(obj) => Some(obj),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&ArrayLocalUse> {
        match &self.state {
            LocalUseState::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut ObjectLocalUse<'a>> {
        match self.state {
            LocalUseState::Opaque => return None,
            LocalUseState::Array(_) => {
                self.state = LocalUseState::Opaque;
                return None;
            }
            LocalUseState::Undetermined => {
                self.state = LocalUseState::Object(ObjectLocalUse::default());
            }
            LocalUseState::Object(_) => {}
        }
        match &mut self.state {
            LocalUseState::Object(obj) => Some(obj),
            _ => None,
        }
    }

    fn as_array_mut(&mut self) -> Option<&mut ArrayLocalUse> {
        match self.state {
            LocalUseState::Opaque => return None,
            LocalUseState::Object(_) => {
                self.state = LocalUseState::Opaque;
                return None;
            }
            LocalUseState::Undetermined => {
                self.state = LocalUseState::Array(ArrayLocalUse::default());
            }
            LocalUseState::Array(_) => {}
        }
        match &mut self.state {
            LocalUseState::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub(super) fn has_literal_writes(&self) -> bool {
        match &self.state {
            LocalUseState::Object(obj) => !obj.written.is_empty(),
            LocalUseState::Array(arr) => !arr.written_lens.is_empty(),
            LocalUseState::Undetermined | LocalUseState::Opaque => false,
        }
    }

    fn stores_lane(&self) -> bool {
        match &self.state {
            LocalUseState::Object(obj) => obj.field_store.any(),
            LocalUseState::Array(arr) => arr.stores_elem,
            LocalUseState::Undetermined | LocalUseState::Opaque => false,
        }
    }

    fn pointer_eq_peers(&self) -> &[u32] {
        match &self.state {
            LocalUseState::Object(obj) => &obj.pointer_eq,
            _ => &[],
        }
    }
}

/// Extracts an exact constant integer array index in `0..MAX_ARRAY_LEN`.
pub(super) fn const_array_index(expr: &Expr) -> Option<usize> {
    let Expr::Num(n) = expr else {
        return None;
    };
    if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 || *n >= MAX_ARRAY_LEN as f64 {
        return None;
    }
    Some(*n as usize)
}

/// The lane shapes of every splittable local.
///
/// Whole-local copies and pointer equality connect records whose split must agree. A component
/// is eligible only when all of its locals are otherwise lane-only and at least one assignment
/// constructs an object or fixed-length array literal. Variant objects may omit payload fields: a
/// missing property and an `undefined` lane are observationally equal under the field-only proof.
///
/// A whole-local assignment `x = y` does not copy anything: it makes `x` a second name for the
/// object/array `y` holds, and that is how the lowering spells a reference (`&mut S` is the object
/// itself), so an in-place store through one name is visible through the other. The split
/// turns that assignment into one copy per lane, which is the same thing only while the shared
/// aggregate is never changed in place. A component in which a local on either side of a copy also
/// stores a field/element is therefore kept whole.
pub(super) fn split_shapes<'a>(
    body: &'a [Stmt],
    index: &LocalIndex<'a>,
    uses: &[LocalUse<'a>],
    allow_extended: bool,
) -> Vec<Option<RawShape<'a>>> {
    let n = uses.len();
    let mut out: Vec<Option<RawShape<'a>>> = vec![None; n];
    if !uses.iter().any(LocalUse::has_literal_writes) {
        return out;
    }
    let mut buf_writes: Option<BufWriteSummary<'a>> = None;
    let mut aliased = vec![false; n];
    let mut has_edges = false;
    for (id, use_) in uses.iter().enumerate() {
        for &source in &use_.copies {
            aliased[id] = true;
            aliased[source as usize] = true;
            has_edges = true;
        }
        if !use_.pointer_eq_peers().is_empty() {
            has_edges = true;
        }
    }

    let mut graph: Vec<Vec<u32>> = if has_edges {
        let mut g = vec![Vec::new(); n];
        for (id, use_) in uses.iter().enumerate() {
            let id_u32 = id as u32;
            for &peer in use_.copies.iter().chain(use_.pointer_eq_peers()) {
                let p = peer as usize;
                if !g[id].contains(&peer) {
                    g[id].push(peer);
                }
                if !g[p].contains(&id_u32) {
                    g[p].push(id_u32);
                }
            }
        }
        g
    } else {
        Vec::new()
    };

    let mut seen = if has_edges {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut component: Vec<u32> = Vec::new();
    let mut work: Vec<u32> = Vec::new();
    let mut fields: Vec<&'a str> = Vec::new();

    for root in 0..n {
        if has_edges {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            component.clear();
            if graph[root].is_empty() {
                if uses[root].is_opaque() || !uses[root].has_literal_writes() {
                    continue;
                }
                component.push(root as u32);
            } else {
                work.clear();
                work.push(root as u32);
                while let Some(id) = work.pop() {
                    component.push(id);
                    for &peer in &graph[id as usize] {
                        if !seen[peer as usize] {
                            seen[peer as usize] = true;
                            work.push(peer);
                        }
                    }
                }
            }
        } else {
            if uses[root].is_opaque() || !uses[root].has_literal_writes() {
                continue;
            }
            component.clear();
            component.push(root as u32);
        }

        if let Some(shape) = classify_component(
            &component,
            index,
            uses,
            &aliased,
            allow_extended,
            body,
            &mut buf_writes,
            &mut fields,
        ) {
            for &id in &component {
                out[id as usize] = Some(shape.clone());
            }
        }
    }
    let _ = &mut graph;
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sharing reusable scratch buffers across component iterations"
)]
fn classify_component<'a>(
    component: &[u32],
    index: &LocalIndex<'a>,
    uses: &[LocalUse<'a>],
    aliased: &[bool],
    allow_extended: bool,
    body: &'a [Stmt],
    buf_writes: &mut Option<BufWriteSummary<'a>>,
    fields: &mut Vec<&'a str>,
) -> Option<RawShape<'a>> {
    if component.iter().any(|&id| {
        uses[id as usize].is_opaque() || (uses[id as usize].stores_lane() && aliased[id as usize])
    }) {
        return None;
    }
    let has_object = component
        .iter()
        .any(|&id| uses[id as usize].as_object().is_some());
    let has_array = component
        .iter()
        .any(|&id| uses[id as usize].as_array().is_some());
    if has_object && has_array {
        return None;
    }
    if has_array {
        let mut agreed_len: Option<usize> = None;
        let mut agreed_typed: Option<Option<TypedArrayElem>> = None;
        let mut has_compound = false;
        for &id in component {
            let Some(arr) = uses[id as usize].as_array() else {
                continue;
            };
            has_compound |= arr.has_compound_store;
            if let Some(te) = arr.typed_elem {
                match agreed_typed {
                    None => agreed_typed = Some(te),
                    Some(prev) if prev == te => {}
                    Some(_) => return None,
                }
            }
            for &len in &arr.written_lens {
                match agreed_len {
                    None => agreed_len = Some(len),
                    Some(prev) if prev == len => {}
                    Some(_) => return None,
                }
            }
        }
        let len = agreed_len?;
        let typed_elem = agreed_typed.flatten();
        if typed_elem.is_some() && has_compound {
            return None;
        }
        if len == 0 || len > MAX_ARRAY_LEN {
            return None;
        }
        let valid_mask: u16 = (1u16 << len) - 1;
        if component.iter().any(|&id| {
            uses[id as usize]
                .as_array()
                .is_some_and(|arr| (arr.indices_mask & !valid_mask) != 0)
        }) {
            return None;
        }
        let historical = component.len() == 1
            && uses[component[0] as usize].copies.is_empty()
            && uses[component[0] as usize]
                .as_array()
                .is_some_and(|arr| !arr.self_update);
        let extended_ok =
            allow_extended && (component.len() == 1 || len <= MAX_EXTENDED_ARRAY_COPY_LEN);
        if !historical && !extended_ok {
            return None;
        }
        return Some(match typed_elem {
            Some(elem) => RawShape::TypedArray { elem, len },
            None => RawShape::Array(len),
        });
    }
    if !component.iter().any(|&id| {
        uses[id as usize]
            .as_object()
            .is_some_and(|obj| !obj.written.is_empty())
    }) {
        return None;
    }
    fields.clear();
    for &id in component {
        let Some(obj) = uses[id as usize].as_object() else {
            continue;
        };
        fields.extend_from_slice(&obj.fields);
        for written in &obj.written {
            fields.extend_from_slice(written);
        }
    }
    fields.sort_unstable();
    fields.dedup();
    if fields.is_empty() || fields.iter().any(|field| !jsast::is_plain_ident(field)) {
        return None;
    }
    let historical = component.len() == 1
        && uses[component[0] as usize].copies.is_empty()
        && uses[component[0] as usize].as_object().is_some_and(|obj| {
            obj.pointer_eq.is_empty() && !obj.self_update && historical_shape(obj).is_some()
        });
    if !historical
        && (!allow_extended
            || !small_extended_shape(component, fields, index, uses, body, buf_writes))
    {
        return None;
    }
    Some(RawShape::Object(fields.clone()))
}

/// Whether `obj` satisfies the original local-splitting rule.
fn historical_shape<'a>(obj: &'a ObjectLocalUse<'a>) -> Option<&'a [&'a str]> {
    let (first, rest) = obj.written.split_first()?;
    if rest.iter().any(|fields| fields != first)
        || !obj.fields.iter().all(|field| first.contains(field))
        || first.iter().any(|field| !jsast::is_plain_ident(field))
    {
        return None;
    }
    Some(first)
}

/// Tracks variable writes and loop-nested writes so `pointer_eq` folding only assumes two
/// pointer records share one underlying JS backing object when every non-component `$b` write
/// reads the exact same immutable binding or immutable `(root, prop)` pair.
#[derive(Default)]
struct BufWriteSummary<'a> {
    writes: BTreeMap<&'a str, usize>,
    written_in_loop: BTreeSet<&'a str>,
    mutated_prop_names: BTreeSet<&'a str>,
    has_dynamic_index_write: bool,
    has_call: bool,
    has_raw: bool,
}

impl<'a> BufWriteSummary<'a> {
    fn collect(body: &'a [Stmt]) -> Self {
        struct Collector<'a> {
            summary: BufWriteSummary<'a>,
            loop_depth: usize,
        }
        impl<'a> Collector<'a> {
            fn note_var_write(&mut self, name: &'a str) {
                *self.summary.writes.entry(name).or_default() += 1;
                if self.loop_depth > 0 {
                    self.summary.written_in_loop.insert(name);
                }
            }
            fn note_lhs(&mut self, lhs: &'a AssignTarget) {
                match lhs {
                    AssignTarget::Ident(n) => self.note_var_write(n.as_str()),
                    AssignTarget::Member(_, prop) => {
                        self.summary.mutated_prop_names.insert(prop.as_str());
                    }
                    AssignTarget::Index(_, key) => {
                        if let Expr::Str(prop) = key.as_ref() {
                            self.summary.mutated_prop_names.insert(prop.as_str());
                        } else {
                            self.summary.has_dynamic_index_write = true;
                        }
                    }
                }
            }
        }
        impl<'a> VisitRef<'a> for Collector<'a> {
            fn visit_stmt(&mut self, stmt: &'a Stmt) {
                match stmt {
                    Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                        self.note_var_write(n.as_str());
                        self.visit_expr(init);
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(init) = init {
                                self.note_var_write(n.as_str());
                                self.visit_expr(init);
                            }
                        }
                    }
                    Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        self.note_var_write(binding.as_str());
                        self.visit_stmts(body);
                        self.visit_stmts(handler);
                    }
                    Stmt::While(test, body) => {
                        self.loop_depth += 1;
                        self.visit_expr(test);
                        self.visit_stmts(body);
                        self.loop_depth -= 1;
                    }
                    Stmt::LoopForever(body) => {
                        self.loop_depth += 1;
                        self.visit_stmts(body);
                        self.loop_depth -= 1;
                    }
                    Stmt::FunctionDecl { name, body, .. } => {
                        self.note_var_write(name.as_str());
                        self.loop_depth += 1;
                        self.visit_stmts(body);
                        self.loop_depth -= 1;
                    }
                    _ => walk_stmt_ref(self, stmt),
                }
            }
            fn visit_expr(&mut self, expr: &'a Expr) {
                match expr {
                    Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                        self.note_lhs(lhs);
                        self.visit_assign_target(lhs);
                        self.visit_expr(rhs);
                    }
                    Expr::Call(callee, args) => {
                        if pointer_eq_args(callee, args).is_none() {
                            self.summary.has_call = true;
                        }
                        walk_expr_ref(self, expr);
                    }
                    Expr::New(..) => {
                        self.summary.has_call = true;
                        walk_expr_ref(self, expr);
                    }
                    Expr::Arrow(_, _) => {
                        self.loop_depth += 1;
                        walk_expr_ref(self, expr);
                        self.loop_depth -= 1;
                    }
                    Expr::Raw(_) => {
                        self.summary.has_raw = true;
                        self.summary.has_call = true;
                        self.summary.has_dynamic_index_write = true;
                    }
                    _ => walk_expr_ref(self, expr),
                }
            }
        }
        let mut c = Collector {
            summary: BufWriteSummary::default(),
            loop_depth: 0,
        };
        c.visit_stmts(body);
        c.summary
    }

    fn is_single_immutable_var(&self, name: &str) -> bool {
        let count = self.writes.get(name).copied().unwrap_or(0);
        count == 0 || (count == 1 && !self.written_in_loop.contains(name))
    }
}

fn pointer_eq_buffers_safe<'a>(
    component: &[u32],
    index: &LocalIndex<'a>,
    uses: &[LocalUse<'a>],
    summary: &BufWriteSummary<'a>,
) -> bool {
    if summary.has_raw {
        return false;
    }
    let in_component = |peer: &str| {
        index
            .get(peer)
            .is_some_and(|peer_id| component.contains(&peer_id))
    };
    let mut external_buf: Option<(&'a str, Option<&'a str>)> = None;
    for &id in component {
        let Some(obj) = uses[id as usize].as_object() else {
            continue;
        };
        if obj.field_store.stores_buf() {
            return false;
        }
        for &src in &obj.written_bufs {
            let key = match src {
                BufSource::PeerBuf(peer) if in_component(peer) => continue,
                BufSource::PeerBuf(root) => (root, Some(crate::ptr::BUF)),
                BufSource::Ident(root) => (root, None),
                BufSource::Member(root, prop) => (root, Some(prop)),
                BufSource::Opaque => return false,
            };
            if !summary.is_single_immutable_var(key.0) {
                return false;
            }
            if let Some(prop) = key.1 {
                if summary.has_call
                    || summary.has_dynamic_index_write
                    || summary.mutated_prop_names.contains(prop)
                {
                    return false;
                }
            } else if summary.has_call && index.get(key.0).is_none() {
                return false;
            }
            match external_buf {
                None => external_buf = Some(key),
                Some(prev) if prev == key => {}
                Some(_) => return false,
            }
        }
    }
    external_buf.is_some()
}

/// Bounds the new copy, loop-update, and variant machinery to the physical shapes NS4 needs.
///
/// Pointer/slice records are the compiler's `buf`/`off` plus `len`/`sc` view shape. Other products
/// are deliberately capped at three lanes. A varying-field product must carry Rust's ordinary
/// `TAG` discriminant; an untagged product must write every lane on every construction. This keeps
/// broad records on the historical path and avoids trading one allocation for large amounts of
/// repeated lane code.
fn small_extended_shape<'a>(
    component: &[u32],
    fields: &[&'a str],
    index: &LocalIndex<'a>,
    uses: &[LocalUse<'a>],
    body: &'a [Stmt],
    buf_writes: &mut Option<BufWriteSummary<'a>>,
) -> bool {
    let pointer_or_slice = fields.contains(&crate::ptr::BUF)
        && fields.contains(&crate::ptr::OFF)
        && fields.iter().all(|&field| {
            matches!(
                field,
                crate::ptr::BUF | crate::ptr::OFF | crate::ptr::LEN | crate::ptr::SCALE
            )
        });
    if pointer_or_slice {
        // Two pointer records compared with `__rt.ptr_eq` can alias the same Rust address through
        // different JS backing objects — either scaled byte-views (`$s`) or Proxy windows such as
        // `__rt.array_ref` / `__rt.pod_elem_view` (e.g. `mid.as_ptr() == &arr[1]`). Rewriting
        // `__rt.ptr_eq` into `$b === $b && $o === $o && $s === $s` is sound only when no `$s` is
        // present and every non-component `$b` across the component provably comes from the exact
        // same immutable backing object.
        let has_pointer_eq = component.iter().any(|&id| {
            uses[id as usize]
                .as_object()
                .is_some_and(|obj| !obj.pointer_eq.is_empty())
        });
        if has_pointer_eq {
            let written_has_sc = component.iter().any(|&id| {
                uses[id as usize]
                    .as_object()
                    .is_some_and(|obj| obj.written.iter().any(|w| w.contains(&crate::ptr::SCALE)))
            });
            if written_has_sc {
                return false;
            }
            let summary = buf_writes.get_or_insert_with(|| BufWriteSummary::collect(body));
            if !pointer_eq_buffers_safe(component, index, uses, summary) {
                return false;
            }
        }
        return true;
    }
    if fields.len() > 3 {
        return false;
    }

    let tagged = fields.contains(&"TAG");
    component.iter().all(|&id| {
        uses[id as usize].as_object().is_none_or(|obj| {
            obj.written.iter().all(|written| {
                if tagged {
                    written.contains(&"TAG")
                } else {
                    written.len() == fields.len()
                        && fields.iter().all(|field| written.contains(field))
                }
            })
        })
    })
}

/// The names a statement declares directly in the function body as uninitialized `let`s.
pub(super) fn declared_local_names(body: &[Stmt]) -> Vec<&str> {
    let mut names = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::Let(name, None) => {
                names.push(name.as_str());
            }
            Stmt::Lets(declarations) => {
                for (name, init) in declarations {
                    if init.is_none() {
                        names.push(name.as_str());
                    }
                }
            }
            _ => {}
        }
    }
    names
}

/// Collects every referenced and bound identifier in `body` (plus `params`) without cloning any
/// `String`s, returning a deterministic O(1) borrowed lookup index.
pub(super) fn collect_borrowed_identifiers<'a>(
    body: &'a [Stmt],
    params: &'a [String],
) -> LocalIndex<'a> {
    struct Collector<'a>(Vec<&'a str>);
    impl<'a> VisitRef<'a> for Collector<'a> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => {
                    self.0.push(name.as_str());
                }
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.0.push(name.as_str());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.push(binding.as_str());
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.push(name.as_str());
                    self.0.extend(params.iter().map(String::as_str));
                }
                _ => {}
            }
            walk_stmt_ref(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Ident(name) => {
                    self.0.push(name.as_str());
                    return;
                }
                Expr::Arrow(params, _) => {
                    self.0.extend(params.iter().map(String::as_str));
                }
                _ => {}
            }
            walk_expr_ref(self, expr);
        }
        fn visit_assign_target(&mut self, target: &'a AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.0.push(name.as_str());
                return;
            }
            walk_assign_target_ref(self, target);
        }
    }
    let mut collector = Collector(params.iter().map(String::as_str).collect());
    collector.visit_stmts(body);
    LocalIndex::from_unsorted(collector.0)
}

/// Monotone borrowed-identifier set with an O(|delta|) undo trail for `walk_try_catch_block`.
///
/// Replaces repeated `BTreeSet<String>::clone()` at every `if`/`else`/`switch`/`loop`/`try`
/// branch (which was O(depth * locals) on deep `if / else if` chains in large parser functions).
struct AfterSet<'a> {
    set: BTreeSet<&'a str>,
    trail: Vec<&'a str>,
}

impl<'a> AfterSet<'a> {
    fn new() -> Self {
        Self {
            set: BTreeSet::new(),
            trail: Vec::new(),
        }
    }

    fn insert(&mut self, name: &'a str) {
        if self.set.insert(name) {
            self.trail.push(name);
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.set.contains(name)
    }

    fn mark(&self) -> usize {
        self.trail.len()
    }

    fn rollback(&mut self, mark: usize) -> Vec<&'a str> {
        let added = self.trail.split_off(mark);
        for &name in &added {
            self.set.remove(name);
        }
        added
    }

    fn reapply(&mut self, names: Vec<&'a str>) {
        for name in names {
            self.insert(name);
        }
    }
}

/// Lazy per-function cache for `try`/`catch` opaque local sets.
///
/// Tracks whether the function contains any `Stmt::TryCatch` at all (immutable across SROA
/// rounds since no SROA pass creates `TryCatch` statements), avoiding repeated AST scans when
/// no `TryCatch` is present and reusing the computed set across sub-passes within a round until
/// a sub-pass mutates the body.
pub(super) enum TryCatchOpaqueCache {
    /// Function contains no `Stmt::TryCatch`; the opaque set is permanently empty.
    NoTryCatch,
    /// Function contains `Stmt::TryCatch`, and the cached set must be (re)computed on demand.
    Dirty,
    /// Cached opaque set valid for the current function body.
    Ready(BTreeSet<String>),
}

impl TryCatchOpaqueCache {
    pub(super) const fn from_has_try_catch(has_try_catch: bool) -> Self {
        if has_try_catch {
            Self::Dirty
        } else {
            Self::NoTryCatch
        }
    }

    #[cfg(test)]
    pub(super) fn for_decl(decl: &Stmt) -> Self {
        match decl {
            Stmt::FunctionDecl { body, .. } if stmts_contain_try_catch(body) => Self::Dirty,
            _ => Self::NoTryCatch,
        }
    }

    pub(super) fn invalidate(&mut self) {
        if matches!(self, Self::Ready(_)) {
            *self = Self::Dirty;
        }
    }

    pub(super) fn get(&mut self, body: &[Stmt]) -> &BTreeSet<String> {
        static EMPTY: BTreeSet<String> = BTreeSet::new();
        match self {
            Self::NoTryCatch => &EMPTY,
            Self::Dirty => {
                *self = Self::Ready(collect_try_catch_opaque_known_present(body));
                let Self::Ready(set) = self else {
                    unreachable!("just installed Ready");
                };
                set
            }
            Self::Ready(set) => set,
        }
    }
}

/// Identifies locals that must stay opaque because of `Stmt::TryCatch` exception boundaries:
/// - any catch parameter binding (shadows outer locals of the same name),
/// - any local mentioned inside a `catch` handler (or redeclared inside `try`/`catch`),
/// - any local written inside a `try` body that may be read after the `TryCatch` (including
///   subsequent iterations of an enclosing loop, or fallthrough cases of an enclosing switch).
///
/// Locals whose entire lifetime is strictly before, strictly after, read-only across, or strictly
/// inside one non-looping `try` body are left unflagged and remain eligible for scalarization and
/// alias forwarding.
fn collect_try_catch_opaque_known_present(stmts: &[Stmt]) -> BTreeSet<String> {
    let mut opaque: BTreeSet<&str> = BTreeSet::new();
    let mut after = AfterSet::new();
    walk_try_catch_block(stmts, &mut after, &mut opaque);
    opaque.into_iter().map(str::to_owned).collect()
}

#[cfg(test)]
pub(super) fn stmts_contain_try_catch(stmts: &[Stmt]) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 {
                return;
            }
            if matches!(stmt, Stmt::TryCatch { .. }) {
                self.0 = true;
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_stmts(stmts);
    finder.0
}

fn collect_target_reads<'a>(target: &'a AssignTarget, include_ident: bool, out: &mut AfterSet<'a>) {
    match target {
        AssignTarget::Ident(name) => {
            if include_ident {
                out.insert(name.as_str());
            }
        }
        AssignTarget::Member(obj, _) => collect_expr_reads(obj, out),
        AssignTarget::Index(obj, idx) => {
            collect_expr_reads(obj, out);
            collect_expr_reads(idx, out);
        }
    }
}

fn collect_expr_reads<'a>(expr: &'a Expr, out: &mut AfterSet<'a>) {
    match expr {
        Expr::Ident(name) => out.insert(name.as_str()),
        Expr::Member(obj, _) | Expr::Unary(_, obj) => {
            collect_expr_reads(obj, out);
        }
        Expr::Index(obj, idx) | Expr::Binary(_, obj, idx) => {
            collect_expr_reads(obj, out);
            collect_expr_reads(idx, out);
        }
        Expr::Cond(c, t, e) => {
            collect_expr_reads(c, out);
            collect_expr_reads(t, out);
            collect_expr_reads(e, out);
        }
        Expr::Assign(target, value) => {
            collect_target_reads(target, false, out);
            collect_expr_reads(value, out);
        }
        Expr::CompoundAssign(_, target, value) => {
            collect_target_reads(target, true, out);
            collect_expr_reads(value, out);
        }
        Expr::Object(fields) => {
            for (_, v) in fields {
                collect_expr_reads(v, out);
            }
        }
        Expr::Array(items) => {
            for item in items {
                collect_expr_reads(item.expr(), out);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                collect_expr_reads(item, out);
            }
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            collect_expr_reads(callee, out);
            for arg in args {
                collect_expr_reads(arg.expr(), out);
            }
        }
        Expr::Arrow(_, body) => match body {
            ArrowBody::Expr(inner) => collect_expr_reads(inner, out),
            ArrowBody::Block(stmts) => collect_stmts_reads(stmts, out),
        },
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Raw(_) => {}
    }
}

fn collect_stmt_reads<'a>(stmt: &'a Stmt, out: &mut AfterSet<'a>) {
    match stmt {
        Stmt::TryCatch {
            body,
            binding,
            handler,
        } => {
            collect_stmts_reads(body, out);
            collect_stmts_reads_excluding(handler, binding.as_str(), out);
        }
        Stmt::Let(_, Some(init))
        | Stmt::Const(_, init)
        | Stmt::ExprStmt(init)
        | Stmt::Throw(init)
        | Stmt::Return(Some(init)) => collect_expr_reads(init, out),
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(init) = init {
                    collect_expr_reads(init, out);
                }
            }
        }
        Stmt::If(test, then_branch, else_branch) => {
            collect_expr_reads(test, out);
            collect_stmts_reads(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts_reads(else_branch, out);
            }
        }
        Stmt::Switch(disc, cases) => {
            collect_expr_reads(disc, out);
            for case in cases {
                for test in case.tests() {
                    collect_expr_reads(test, out);
                }
                collect_stmts_reads(case.body(), out);
            }
        }
        Stmt::While(test, body) => {
            collect_expr_reads(test, out);
            collect_stmts_reads(body, out);
        }
        Stmt::LoopForever(body) | Stmt::Block(body) | Stmt::FunctionDecl { body, .. } => {
            collect_stmts_reads(body, out);
        }
        Stmt::Labeled(_, inner) => collect_stmt_reads(inner, out),
        Stmt::Let(_, None)
        | Stmt::Return(None)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Loc(_) => {}
    }
}

fn collect_stmts_reads<'a>(stmts: &'a [Stmt], out: &mut AfterSet<'a>) {
    for stmt in stmts {
        collect_stmt_reads(stmt, out);
    }
}

/// Inserts all identifier reads in `stmts` into `out`, excluding `excluded` (a `catch` binding)
/// without removing `excluded` if it was already present in `out`.
fn collect_stmts_reads_excluding<'a>(stmts: &'a [Stmt], excluded: &str, out: &mut AfterSet<'a>) {
    let was_present = out.contains(excluded);
    let mark = out.mark();
    collect_stmts_reads(stmts, out);
    if !was_present && out.contains(excluded) {
        let added = out.rollback(mark);
        for name in added {
            if name != excluded {
                out.insert(name);
            }
        }
    }
}

fn target_root_ident(target: &AssignTarget) -> Option<&str> {
    let mut expr = match target {
        AssignTarget::Ident(name) => return Some(name),
        AssignTarget::Member(obj, _) | AssignTarget::Index(obj, _) => obj.as_ref(),
    };
    loop {
        match expr {
            Expr::Ident(name) => return Some(name),
            Expr::Member(obj, _) | Expr::Index(obj, _) => expr = obj,
            _ => return None,
        }
    }
}

fn mark_writes_read_after_opaque<'a>(
    stmts: &'a [Stmt],
    after: &AfterSet<'a>,
    opaque: &mut BTreeSet<&'a str>,
) {
    struct Writer<'a, 'b> {
        after: &'b AfterSet<'a>,
        opaque: &'b mut BTreeSet<&'a str>,
    }
    impl<'a> VisitRef<'a> for Writer<'a, '_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::Let(name, Some(init)) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.as_str());
                    }
                    self.visit_expr(init);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(init) = init {
                            if self.after.contains(name) {
                                self.opaque.insert(name.as_str());
                            }
                            self.visit_expr(init);
                        }
                    }
                }
                Stmt::Const(name, init) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.as_str());
                    }
                    self.visit_expr(init);
                }
                _ => walk_stmt_ref(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Assign(target, _) | Expr::CompoundAssign(_, target, _) => {
                    if let Some(root) = target_root_ident(target) {
                        if self.after.contains(root) {
                            self.opaque.insert(root);
                        }
                    }
                    walk_expr_ref(self, expr);
                }
                _ => walk_expr_ref(self, expr),
            }
        }
    }
    let mut writer = Writer { after, opaque };
    writer.visit_stmts(stmts);
}

fn collect_all_idents_and_bindings<'a>(stmts: &'a [Stmt], out: &mut BTreeSet<&'a str>) {
    struct Collector<'a, 'b>(&'b mut BTreeSet<&'a str>);
    impl<'a> VisitRef<'a> for Collector<'a, '_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => {
                    self.0.insert(name.as_str());
                }
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.0.insert(name.as_str());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.as_str());
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.insert(name.as_str());
                    self.0.extend(params.iter().map(String::as_str));
                }
                Stmt::Import { specifiers, .. } => match specifiers {
                    ImportSpecifiers::Namespace(name) => {
                        self.0.insert(name.as_str());
                    }
                    ImportSpecifiers::Named(specifiers) => {
                        for (_, local) in specifiers {
                            self.0.insert(local.as_str());
                        }
                    }
                },
                _ => {}
            }
            walk_stmt_ref(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Ident(name) => {
                    self.0.insert(name.as_str());
                    return;
                }
                Expr::Arrow(params, _) => {
                    self.0.extend(params.iter().map(String::as_str));
                }
                _ => {}
            }
            walk_expr_ref(self, expr);
        }
        fn visit_assign_target(&mut self, target: &'a AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.0.insert(name.as_str());
                return;
            }
            walk_assign_target_ref(self, target);
        }
    }
    Collector(out).visit_stmts(stmts);
}

fn collect_all_bindings<'a>(stmts: &'a [Stmt], out: &mut BTreeSet<&'a str>) {
    struct Collector<'a, 'b>(&'b mut BTreeSet<&'a str>);
    impl<'a> VisitRef<'a> for Collector<'a, '_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => {
                    self.0.insert(name.as_str());
                }
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.0.insert(name.as_str());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.as_str());
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.insert(name.as_str());
                    self.0.extend(params.iter().map(String::as_str));
                }
                Stmt::Import { specifiers, .. } => match specifiers {
                    ImportSpecifiers::Namespace(name) => {
                        self.0.insert(name.as_str());
                    }
                    ImportSpecifiers::Named(specifiers) => {
                        for (_, local) in specifiers {
                            self.0.insert(local.as_str());
                        }
                    }
                },
                _ => {}
            }
            walk_stmt_ref(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Arrow(params, _) = expr {
                self.0.extend(params.iter().map(String::as_str));
            }
            walk_expr_ref(self, expr);
        }
    }
    Collector(out).visit_stmts(stmts);
}

fn walk_try_catch_target<'a>(
    target: &'a AssignTarget,
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<&'a str>,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member(obj, _) => walk_try_catch_expr(obj, after, opaque),
        AssignTarget::Index(obj, idx) => {
            walk_try_catch_expr(obj, after, opaque);
            walk_try_catch_expr(idx, after, opaque);
        }
    }
}

fn walk_try_catch_expr<'a>(
    expr: &'a Expr,
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<&'a str>,
) {
    match expr {
        Expr::Arrow(_, ArrowBody::Block(body)) => {
            let mark = after.mark();
            collect_stmts_reads(body, after);
            walk_try_catch_block(body, after, opaque);
            let _ = after.rollback(mark);
        }
        Expr::Arrow(_, ArrowBody::Expr(inner)) | Expr::Member(inner, _) | Expr::Unary(_, inner) => {
            walk_try_catch_expr(inner, after, opaque)
        }
        Expr::Index(a, b) | Expr::Binary(_, a, b) => {
            walk_try_catch_expr(a, after, opaque);
            walk_try_catch_expr(b, after, opaque);
        }
        Expr::Assign(target, b) | Expr::CompoundAssign(_, target, b) => {
            walk_try_catch_target(target, after, opaque);
            walk_try_catch_expr(b, after, opaque);
        }
        Expr::Cond(c, t, e) => {
            walk_try_catch_expr(c, after, opaque);
            walk_try_catch_expr(t, after, opaque);
            walk_try_catch_expr(e, after, opaque);
        }
        Expr::Object(fields) => {
            for (_, v) in fields {
                walk_try_catch_expr(v, after, opaque);
            }
        }
        Expr::Array(items) => {
            for item in items {
                walk_try_catch_expr(item.expr(), after, opaque);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                walk_try_catch_expr(item, after, opaque);
            }
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            walk_try_catch_expr(callee, after, opaque);
            for arg in args {
                walk_try_catch_expr(arg.expr(), after, opaque);
            }
        }
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Ident(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Raw(_) => {}
    }
}

fn walk_try_catch_block<'a>(
    stmts: &'a [Stmt],
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<&'a str>,
) {
    for stmt in stmts.iter().rev() {
        match stmt {
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                opaque.insert(binding.as_str());
                collect_all_idents_and_bindings(handler, opaque);
                collect_all_bindings(body, opaque);
                mark_writes_read_after_opaque(body, after, opaque);
                let handler_mark = after.mark();
                walk_try_catch_block(handler, after, opaque);
                let _ = after.rollback(handler_mark);
                collect_stmts_reads_excluding(handler, binding.as_str(), after);
                walk_try_catch_block(body, after, opaque);
            }
            Stmt::If(test, then_branch, else_branch) => {
                walk_try_catch_expr(test, after, opaque);
                if let Some(else_branch) = else_branch {
                    // Roll back the non-chaining arm so deep `if / else if` chains walk their
                    // deep spine in-place with O(1) rollback work per level.
                    let rollback_else = matches!(then_branch.as_slice(), [Stmt::If(..)])
                        && !matches!(else_branch.as_slice(), [Stmt::If(..)]);
                    let (rolled, in_place) = if rollback_else {
                        (else_branch.as_slice(), then_branch.as_slice())
                    } else {
                        (then_branch.as_slice(), else_branch.as_slice())
                    };
                    let mark = after.mark();
                    walk_try_catch_block(rolled, after, opaque);
                    let rolled_added = after.rollback(mark);
                    walk_try_catch_block(in_place, after, opaque);
                    after.reapply(rolled_added);
                } else {
                    walk_try_catch_block(then_branch, after, opaque);
                }
                collect_expr_reads(test, after);
            }
            Stmt::Switch(disc, cases) => {
                for case in cases.iter().rev() {
                    walk_try_catch_block(case.body(), after, opaque);
                    for test in case.tests() {
                        walk_try_catch_expr(test, after, opaque);
                        collect_expr_reads(test, after);
                    }
                }
                walk_try_catch_expr(disc, after, opaque);
                collect_expr_reads(disc, after);
            }
            Stmt::LoopForever(body) => {
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
            }
            Stmt::While(test, body) => {
                collect_expr_reads(test, after);
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
                walk_try_catch_expr(test, after, opaque);
            }
            Stmt::Labeled(_, inner) => {
                walk_try_catch_block(std::slice::from_ref(inner.as_ref()), after, opaque);
            }
            Stmt::Block(inner) => {
                walk_try_catch_block(inner, after, opaque);
            }
            Stmt::FunctionDecl { body, .. } => {
                let mark = after.mark();
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
                let _ = after.rollback(mark);
                collect_stmt_reads(stmt, after);
            }
            Stmt::ExprStmt(expr) | Stmt::Throw(expr) | Stmt::Const(_, expr) => {
                walk_try_catch_expr(expr, after, opaque);
                collect_stmt_reads(stmt, after);
            }
            Stmt::Let(_, Some(expr)) | Stmt::Return(Some(expr)) => {
                walk_try_catch_expr(expr, after, opaque);
                collect_stmt_reads(stmt, after);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(expr) = init {
                        walk_try_catch_expr(expr, after, opaque);
                    }
                }
                collect_stmt_reads(stmt, after);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }
}

struct UseCollector<'a, 'b> {
    index: &'b LocalIndex<'a>,
    uses: &'b mut [LocalUse<'a>],
    shadowed_typed_ctors: u16,
}

impl<'a> VisitRef<'a> for UseCollector<'a, '_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        if let Stmt::TryCatch {
            body,
            binding,
            handler,
        } = stmt
        {
            if let Some(id) = self.index.get(binding.as_str()) {
                self.uses[id as usize].mark_opaque();
            }
            self.visit_stmts(body);
            self.visit_stmts(handler);
            return;
        }
        walk_stmt_ref(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(id) = self.index.get(name.as_str()) {
                    self.uses[id as usize].mark_opaque();
                }
            }
            // One named field of an object local, which a split turns into one local of its own.
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(id) = self.index.get(name.as_str()) {
                        if let Some(obj_use) = self.uses[id as usize].as_object_mut() {
                            obj_use.add_field(key.as_str());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            // One constant integer element of a fixed-length array local.
            Expr::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(id) = self.index.get(name.as_str()) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = self.uses[id as usize].as_array_mut() {
                                arr_use.indices_mask |= 1u16 << k;
                            }
                            return;
                        }
                    }
                }
                walk_expr_ref(self, expr);
            }
            Expr::Call(callee, args) => {
                if let Some((left, right)) = pointer_eq_args(callee, args) {
                    if let (Some(left_id), Some(right_id)) =
                        (self.index.get(left), self.index.get(right))
                    {
                        for (id, peer_id) in [(left_id, right_id), (right_id, left_id)] {
                            if let Some(obj_use) = self.uses[id as usize].as_object_mut() {
                                obj_use.add_field(crate::ptr::BUF);
                                obj_use.add_field(crate::ptr::OFF);
                                obj_use.add_field(crate::ptr::SCALE);
                                obj_use.add_pointer_eq(peer_id);
                            }
                        }
                        return;
                    }
                }
                walk_expr_ref(self, expr);
            }
            // A previous split spells the field writes as a comma expression. Recognize a nested
            // whole-local assignment too, so a JIR-only bounded retry can peel the next product
            // layer without changing the one-round policy used while building the sysroot.
            Expr::Assign(target, value) => {
                if collect_whole_assignment(
                    target,
                    value,
                    self.index,
                    self.uses,
                    self.shadowed_typed_ctors,
                ) {
                    return;
                }
                note_field_store(target, self.index, self.uses, false);
                walk_expr_ref(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                note_field_store(target, self.index, self.uses, true);
                walk_expr_ref(self, expr);
            }
            Expr::Arrow(params, _) => {
                // A parameter of the same name shadows the local, so the body says nothing about it.
                for param in params {
                    if let Some(id) = self.index.get(param.as_str()) {
                        self.uses[id as usize].mark_opaque();
                    }
                }
                walk_expr_ref(self, expr);
            }
            Expr::Raw(_) => {
                for use_ in self.uses.iter_mut() {
                    use_.mark_opaque();
                }
            }
            _ => walk_expr_ref(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &'a AssignTarget) {
        match target {
            AssignTarget::Ident(name) => {
                if let Some(id) = self.index.get(name.as_str()) {
                    self.uses[id as usize].mark_opaque();
                }
            }
            AssignTarget::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(id) = self.index.get(name.as_str()) {
                        if let Some(obj_use) = self.uses[id as usize].as_object_mut() {
                            obj_use.add_field(key.as_str());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(id) = self.index.get(name.as_str()) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = self.uses[id as usize].as_array_mut() {
                                arr_use.indices_mask |= 1u16 << k;
                            }
                            return;
                        }
                    }
                }
                walk_assign_target_ref(self, target);
            }
        }
    }
}

pub(super) fn collect_stmts_with_try_opaque<'a>(
    params: &[String],
    stmts: &'a [Stmt],
    index: &LocalIndex<'a>,
    uses: &mut [LocalUse<'a>],
    try_opaque: &BTreeSet<String>,
) {
    let shadowed_typed_ctors = collect_shadowed_typed_ctors(params, stmts);
    UseCollector {
        index,
        uses,
        shadowed_typed_ctors,
    }
    .visit_stmts(stmts);
    for name in try_opaque {
        if let Some(id) = index.get(name.as_str()) {
            uses[id as usize].mark_opaque();
        }
    }
}

fn collect_expr<'a>(
    expr: &'a Expr,
    index: &LocalIndex<'a>,
    uses: &mut [LocalUse<'a>],
    shadowed_typed_ctors: u16,
) {
    UseCollector {
        index,
        uses,
        shadowed_typed_ctors,
    }
    .visit_expr(expr);
}

/// Records that `target`, the left-hand side of an assignment, changes one field/element of a
/// local in place. A store into a field's own object (`local.field.inner = ...` or
/// `local[0][1] = ...`) is not one: every lane copy still names that inner object.
fn note_field_store<'a>(
    target: &'a AssignTarget,
    index: &LocalIndex<'a>,
    uses: &mut [LocalUse<'a>],
    is_compound: bool,
) {
    match target {
        AssignTarget::Member(object, prop) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(id) = index.get(name.as_str()) {
                    if let Some(obj) = uses[id as usize].as_object_mut() {
                        obj.field_store.record(prop == crate::ptr::BUF);
                    }
                }
            }
        }
        AssignTarget::Index(object, idx) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(id) = index.get(name.as_str()) {
                    if const_array_index(idx).is_some() {
                        if let Some(arr) = uses[id as usize].as_array_mut() {
                            arr.stores_elem = true;
                            if is_compound {
                                arr.has_compound_store = true;
                            }
                        }
                    } else {
                        uses[id as usize].mark_opaque();
                    }
                }
            }
        }
        AssignTarget::Ident(_) => {}
    }
}

/// Records an object/array/TypedArray construction or whole-local copy that a split can rewrite.
fn collect_whole_assignment<'a>(
    target: &'a AssignTarget,
    value: &'a Expr,
    index: &LocalIndex<'a>,
    uses: &mut [LocalUse<'a>],
    shadowed_typed_ctors: u16,
) -> bool {
    let AssignTarget::Ident(name) = target else {
        return false;
    };
    let name = name.as_str();
    let Some(id) = index.get(name) else {
        return false;
    };
    let (prefix, tail) = unwrap_seq_tail(value);
    if !prefix.is_empty() && prefix.iter().any(|e| mentions(e, name)) {
        return false;
    }
    match tail {
        Expr::Object(entries) => {
            let use_ = &mut uses[id as usize];
            if !use_.is_opaque() {
                let mentions_self = entries.iter().any(|(_, value)| mentions(value, name));
                if mentions_self
                    && !entries
                        .iter()
                        .all(|(field, value)| reads_only_own_field(value, name, field))
                {
                    use_.mark_opaque();
                } else if let Some(obj) = use_.as_object_mut() {
                    obj.self_update |= mentions_self;
                    obj.written
                        .push(entries.iter().map(|(key, _)| key.as_str()).collect());
                    if let Some((_, buf_val)) =
                        entries.iter().find(|(key, _)| key == crate::ptr::BUF)
                    {
                        obj.written_bufs.push(classify_buf_source(buf_val));
                    }
                }
            }
            for e in prefix {
                collect_expr(e, index, uses, shadowed_typed_ctors);
            }
            for (_, value) in entries {
                collect_expr(value, index, uses, shadowed_typed_ctors);
            }
            true
        }
        Expr::Array(elems)
            if !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread) =>
        {
            let use_ = &mut uses[id as usize];
            if !use_.is_opaque() {
                let mentions_self = elems.iter().any(|elem| mentions(elem.expr(), name));
                if mentions_self
                    && !elems
                        .iter()
                        .enumerate()
                        .all(|(idx, elem)| reads_only_own_index(elem.expr(), name, idx))
                {
                    use_.mark_opaque();
                } else if let Some(arr) = use_.as_array_mut() {
                    if matches!(arr.typed_elem, Some(Some(_))) {
                        use_.mark_opaque();
                    } else {
                        arr.typed_elem = Some(None);
                        arr.self_update |= mentions_self;
                        arr.written_lens.push(elems.len());
                    }
                }
            }
            for e in prefix {
                collect_expr(e, index, uses, shadowed_typed_ctors);
            }
            for elem in elems {
                collect_expr(elem.expr(), index, uses, shadowed_typed_ctors);
            }
            true
        }
        _ if match_typed_array_new(tail)
            .is_some_and(|(elem, _)| (shadowed_typed_ctors & elem.shadow_mask()) == 0) =>
        {
            let (elem, init) = match_typed_array_new(tail).expect("checked above");
            let use_ = &mut uses[id as usize];
            if !use_.is_opaque() {
                let (len, mentions_self, self_ok) = match init {
                    TypedArrayInit::Elems(elems) => {
                        let m = elems.iter().any(|e| mentions(e.expr(), name));
                        let ok = !m
                            || elems
                                .iter()
                                .enumerate()
                                .all(|(idx, e)| reads_only_own_index(e.expr(), name, idx));
                        (elems.len(), m, ok)
                    }
                    TypedArrayInit::Zeroed(len) => (len, false, true),
                };
                if !self_ok {
                    use_.mark_opaque();
                } else if let Some(arr) = use_.as_array_mut() {
                    if let Some(prev) = arr.typed_elem {
                        if prev != Some(elem) {
                            use_.mark_opaque();
                        } else {
                            arr.self_update |= mentions_self;
                            arr.written_lens.push(len);
                        }
                    } else {
                        arr.typed_elem = Some(Some(elem));
                        arr.self_update |= mentions_self;
                        arr.written_lens.push(len);
                    }
                }
            }
            for e in prefix {
                collect_expr(e, index, uses, shadowed_typed_ctors);
            }
            if let TypedArrayInit::Elems(elems) = init {
                for elem in elems {
                    collect_expr(elem.expr(), index, uses, shadowed_typed_ctors);
                }
            }
            true
        }
        Expr::Ident(source) if prefix.is_empty() => {
            if let Some(src_id) = index.get(source.as_str()) {
                uses[id as usize].add_copy(src_id);
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Whether every read of `name` in `expr` is `name.field` for this assignment's own `field`.
///
/// Such an update remains correct when object replacement becomes one lane write at a time:
/// each right-hand side reads only the lane it is about to replace. Cross-field reads, delayed
/// closure reads, and assignments remain conservative refusals.
fn reads_only_own_field(expr: &Expr, name: &str, field: &str) -> bool {
    struct Check<'a> {
        name: &'a str,
        field: &'a str,
        ok: bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Ident(candidate) => {
                    if candidate == self.name {
                        self.ok = false;
                    }
                }
                Expr::Member(object, key) if matches!(object.as_ref(), Expr::Ident(candidate) if candidate == self.name) => {
                    if key != self.field {
                        self.ok = false;
                    }
                }
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Arrow(..) | Expr::Raw(_) => {
                    if mentions(expr, self.name) {
                        self.ok = false;
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        name,
        field,
        ok: true,
    };
    c.visit_expr(expr);
    c.ok
}

/// Whether every read of `name` in `expr` is `name[index]` for this assignment's own `index`.
fn reads_only_own_index(expr: &Expr, name: &str, index: usize) -> bool {
    struct Check<'a> {
        name: &'a str,
        index: usize,
        ok: bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Ident(candidate) => {
                    if candidate == self.name {
                        self.ok = false;
                    }
                }
                Expr::Index(object, key) if matches!(object.as_ref(), Expr::Ident(candidate) if candidate == self.name) => {
                    if const_array_index(key) != Some(self.index) {
                        self.ok = false;
                    }
                }
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Arrow(..) | Expr::Raw(_) => {
                    if mentions(expr, self.name) {
                        self.ok = false;
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        name,
        index,
        ok: true,
    };
    c.visit_expr(expr);
    c.ok
}

/// The two local operands of a runtime pointer equality call.
pub(super) fn pointer_eq_args<'a>(
    callee: &'a Expr,
    args: &'a [ArgOrElem],
) -> Option<(&'a str, &'a str)> {
    let Expr::Member(object, method) = callee else {
        return None;
    };
    if method != "ptr_eq" || !matches!(object.as_ref(), Expr::Ident(runtime) if runtime == "__rt") {
        return None;
    }
    let [ArgOrElem::Value(Expr::Ident(left)), ArgOrElem::Value(Expr::Ident(right))] = args else {
        return None;
    };
    Some((left, right))
}

/// Whether `expr` mentions `name` at all.
pub(super) fn mentions(expr: &Expr, name: &str) -> bool {
    struct Finder<'a> {
        name: &'a str,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(candidate) = expr {
                if candidate == self.name {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(candidate) = target {
                if candidate == self.name {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut finder = Finder { name, found: false };
    finder.visit_expr(expr);
    finder.found
}
