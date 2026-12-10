//! Escape, use, `try`/`catch` liveness, and aggregate shape analysis for JS-AST SROA.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, Expr, Stmt,
    Visit,
};

/// Maximum fixed array literal length eligible for JS-AST SROA (`[T; 1..=10]`).
pub(super) const MAX_ARRAY_LEN: usize = 10;

/// Maximum fixed array length for copied array components (`x = y`).
const MAX_EXTENDED_ARRAY_COPY_LEN: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum RawShape {
    Object(Vec<String>),
    Array(usize),
}

impl RawShape {
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Object(fields) => fields.is_empty(),
            Self::Array(len) => *len == 0,
        }
    }

    pub(super) fn lane_count(&self) -> usize {
        match self {
            Self::Object(fields) => fields.len(),
            Self::Array(len) => *len,
        }
    }
}

/// Source expression written to a pointer record's `$b` lane.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BufSource {
    /// `peer.$b` (if `peer` belongs to the same `pointer_eq` component it preserves the buffer).
    PeerBuf(String),
    /// Bare identifier `x` (e.g. `bytes`).
    Ident(String),
    /// Property access `x.prop` (e.g. `slice.$b`).
    Member(String, String),
    /// Any other expression (call, literal, computed index, etc.).
    Opaque,
}

fn classify_buf_source(expr: &Expr) -> BufSource {
    match expr {
        Expr::Ident(name) => BufSource::Ident(name.clone()),
        Expr::Member(obj, prop) => {
            if let Expr::Ident(root) = obj.as_ref() {
                if prop == crate::ptr::BUF {
                    BufSource::PeerBuf(root.clone())
                } else {
                    BufSource::Member(root.clone(), prop.clone())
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
pub(super) struct ObjectLocalUse {
    /// The field names of each whole-value object assignment, in the order the literal writes them.
    pub(super) written: Vec<Vec<String>>,
    /// The `$b` buffer sources observed in whole-value object assignments to this local.
    written_bufs: Vec<BufSource>,
    /// Other locals compared with this one by `__rt.ptr_eq`. Pointer identity is the scalar
    /// `buf`/`off`/`sc` tuple, so a connected record group can compare those lanes directly.
    pointer_eq: BTreeSet<String>,
    /// The field names read or written through an object local.
    fields: BTreeSet<String>,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    /// This is safe to split, but belongs to the bounded small-product extension rather than the
    /// historical same-literal rule.
    self_update: bool,
    /// Whether a field (and specifically `$b`) of the local is assigned in place.
    field_store: ObjectFieldStore,
}

/// Usage facts for a local classified as a fixed-length array aggregate.
#[derive(Default)]
struct ArrayLocalUse {
    /// The lengths of each whole-value fixed-length array assignment.
    written_lens: Vec<usize>,
    /// Constant integer indices read or written through an array local.
    indices: BTreeSet<usize>,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    self_update: bool,
    /// Whether an element of the local is assigned in place (`local[k] = ...`).
    stores_elem: bool,
}

/// Exclusive aggregate classification of a function-scoped local during SROA collection.
///
/// Replaces the flat tagged-union fields on [`LocalUse`] so contradictory object/array/opaque
/// states cannot be constructed.
#[derive(Default)]
enum LocalUseState {
    /// No object- or array-specific access observed yet (may still have whole-local copies).
    #[default]
    Undetermined,
    /// Used exclusively as an object aggregate.
    Object(ObjectLocalUse),
    /// Used exclusively as a fixed-length array aggregate.
    Array(ArrayLocalUse),
    /// Used in a way incompatible with scalar replacement.
    Opaque,
}

/// What one function-scoped local is used for, as far as splitting it is concerned.
#[derive(Default)]
pub(super) struct LocalUse {
    /// Other locals assigned to this local as a whole value (`this = source`).
    ///
    /// Kept alongside [`LocalUseState`] so whole-local copy edges stay visible to connected
    /// components even after one endpoint transitions to [`LocalUseState::Opaque`].
    copies: BTreeSet<String>,
    /// Mutually exclusive aggregate classification for this local.
    state: LocalUseState,
}

impl LocalUse {
    fn is_opaque(&self) -> bool {
        matches!(self.state, LocalUseState::Opaque)
    }

    fn mark_opaque(&mut self) {
        self.state = LocalUseState::Opaque;
    }

    pub(super) fn as_object(&self) -> Option<&ObjectLocalUse> {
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

    fn as_object_mut(&mut self) -> Option<&mut ObjectLocalUse> {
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

    fn has_literal_writes(&self) -> bool {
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

    fn peers(&self) -> impl Iterator<Item = &String> {
        let ptr_eq = match &self.state {
            LocalUseState::Object(obj) => Some(&obj.pointer_eq),
            _ => None,
        };
        self.copies.iter().chain(ptr_eq.into_iter().flatten())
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
pub(super) fn split_shapes(
    body: &[Stmt],
    uses: &BTreeMap<String, LocalUse>,
    allow_extended: bool,
) -> BTreeMap<String, RawShape> {
    if !uses.values().any(LocalUse::has_literal_writes) {
        return BTreeMap::new();
    }
    let mut buf_writes: Option<BufWriteSummary> = None;
    let aliased: BTreeSet<&str> = uses
        .iter()
        .flat_map(|(name, use_)| {
            use_.copies
                .iter()
                .filter(|source| uses.contains_key(*source))
                .flat_map(move |source| [name.as_str(), source.as_str()])
        })
        .collect();
    let mut graph: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (name, use_) in uses {
        for peer in use_.peers() {
            if !uses.contains_key(peer) {
                continue;
            }
            graph.entry(name.as_str()).or_default().push(peer.as_str());
            graph.entry(peer.as_str()).or_default().push(name.as_str());
        }
    }

    let mut out = BTreeMap::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (root, root_use) in uses {
        let root_str = root.as_str();
        // Fast path for isolated opaque locals (the common scalar case): no peers means a
        // singleton component that is immediately skipped without allocating or touching `seen`.
        if !graph.contains_key(root_str) && (root_use.is_opaque() || !root_use.has_literal_writes())
        {
            continue;
        }
        if !seen.insert(root_str) {
            continue;
        }
        let mut component: Vec<&str> = Vec::new();
        let mut work = vec![root_str];
        while let Some(name) = work.pop() {
            component.push(name);
            if let Some(peers) = graph.get(name) {
                for &peer in peers {
                    if seen.insert(peer) {
                        work.push(peer);
                    }
                }
            }
        }
        if component.iter().any(|&name| uses[name].is_opaque())
            || component
                .iter()
                .any(|&name| uses[name].stores_lane() && aliased.contains(name))
        {
            continue;
        }
        let has_object = component
            .iter()
            .any(|&name| uses[name].as_object().is_some());
        let has_array = component
            .iter()
            .any(|&name| uses[name].as_array().is_some());
        if has_object && has_array {
            continue;
        }
        if has_array {
            let mut agreed_len: Option<usize> = None;
            let mut mixed_len = false;
            for &name in &component {
                let Some(arr) = uses[name].as_array() else {
                    continue;
                };
                for &len in &arr.written_lens {
                    match agreed_len {
                        None => agreed_len = Some(len),
                        Some(prev) if prev == len => {}
                        Some(_) => {
                            mixed_len = true;
                            break;
                        }
                    }
                }
                if mixed_len {
                    break;
                }
            }
            let Some(len) = agreed_len else {
                continue;
            };
            if mixed_len || len == 0 || len > MAX_ARRAY_LEN {
                continue;
            }
            if component.iter().any(|&name| {
                uses[name]
                    .as_array()
                    .is_some_and(|arr| arr.indices.iter().any(|&idx| idx >= len))
            }) {
                continue;
            }
            let historical = component.len() == 1
                && uses[component[0]].copies.is_empty()
                && uses[component[0]]
                    .as_array()
                    .is_some_and(|arr| !arr.self_update);
            let extended_ok =
                allow_extended && (component.len() == 1 || len <= MAX_EXTENDED_ARRAY_COPY_LEN);
            if !historical && !extended_ok {
                continue;
            }
            for name in component {
                out.insert(name.to_owned(), RawShape::Array(len));
            }
            continue;
        }
        if !component.iter().any(|&name| {
            uses[name]
                .as_object()
                .is_some_and(|obj| !obj.written.is_empty())
        }) {
            continue;
        }
        let mut fields = BTreeSet::new();
        for &name in &component {
            let Some(obj) = uses[name].as_object() else {
                continue;
            };
            fields.extend(obj.fields.iter().cloned());
            for written in &obj.written {
                fields.extend(written.iter().cloned());
            }
        }
        if fields.is_empty() || fields.iter().any(|field| !jsast::is_plain_ident(field)) {
            continue;
        }
        let fields: Vec<String> = fields.into_iter().collect();
        let historical = component.len() == 1
            && uses[component[0]].copies.is_empty()
            && uses[component[0]].as_object().is_some_and(|obj| {
                obj.pointer_eq.is_empty() && !obj.self_update && historical_shape(obj).is_some()
            });
        if !historical
            && (!allow_extended
                || !small_extended_shape(&component, &fields, uses, body, &mut buf_writes))
        {
            continue;
        }
        for name in component {
            out.insert(name.to_owned(), RawShape::Object(fields.clone()));
        }
    }
    out
}

/// Whether `obj` satisfies the original local-splitting rule.
fn historical_shape(obj: &ObjectLocalUse) -> Option<&[String]> {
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
struct BufWriteSummary {
    writes: BTreeMap<String, usize>,
    written_in_loop: BTreeSet<String>,
    mutated_props: BTreeSet<(String, String)>,
}

impl BufWriteSummary {
    fn collect(body: &[Stmt]) -> Self {
        struct Collector {
            summary: BufWriteSummary,
            loop_depth: usize,
        }
        impl Collector {
            fn note_var_write(&mut self, name: &str) {
                *self.summary.writes.entry(name.to_owned()).or_default() += 1;
                if self.loop_depth > 0 {
                    self.summary.written_in_loop.insert(name.to_owned());
                }
            }
            fn note_lhs(&mut self, lhs: &AssignTarget) {
                match lhs {
                    AssignTarget::Ident(n) => self.note_var_write(n),
                    AssignTarget::Member(obj, prop) => {
                        if let Expr::Ident(root) = obj.as_ref() {
                            self.summary
                                .mutated_props
                                .insert((root.clone(), prop.clone()));
                        }
                    }
                    AssignTarget::Index(..) => {}
                }
            }
        }
        impl Visit for Collector {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                match stmt {
                    Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                        self.note_var_write(n);
                        self.visit_expr(init);
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(init) = init {
                                self.note_var_write(n);
                                self.visit_expr(init);
                            }
                        }
                    }
                    Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        self.note_var_write(binding);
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
                    Stmt::FunctionDecl { .. } => {}
                    _ => walk_stmt(self, stmt),
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                match expr {
                    Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                        self.note_lhs(lhs);
                        self.visit_assign_target(lhs);
                        self.visit_expr(rhs);
                    }
                    Expr::Arrow(_, _) => {}
                    _ => walk_expr(self, expr),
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

fn pointer_eq_buffers_safe(
    component: &[&str],
    uses: &BTreeMap<String, LocalUse>,
    summary: &BufWriteSummary,
) -> bool {
    let comp_set: BTreeSet<&str> = component.iter().copied().collect();
    let mut external_buf: Option<(String, Option<String>)> = None;
    for &name in component {
        let Some(obj) = uses[name].as_object() else {
            continue;
        };
        if obj.field_store.stores_buf() {
            return false;
        }
        for src in &obj.written_bufs {
            let key = match src {
                BufSource::PeerBuf(peer) if comp_set.contains(peer.as_str()) => continue,
                BufSource::PeerBuf(root) => (root.clone(), Some(crate::ptr::BUF.to_owned())),
                BufSource::Ident(root) => (root.clone(), None),
                BufSource::Member(root, prop) => (root.clone(), Some(prop.clone())),
                BufSource::Opaque => return false,
            };
            if !summary.is_single_immutable_var(&key.0) {
                return false;
            }
            if let Some(prop) = &key.1 {
                if summary
                    .mutated_props
                    .contains(&(key.0.clone(), prop.clone()))
                {
                    return false;
                }
            }
            match &external_buf {
                None => external_buf = Some(key),
                Some(prev) if *prev == key => {}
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
fn small_extended_shape(
    component: &[&str],
    fields: &[String],
    uses: &BTreeMap<String, LocalUse>,
    body: &[Stmt],
    buf_writes: &mut Option<BufWriteSummary>,
) -> bool {
    let pointer_or_slice = fields.iter().any(|field| field == crate::ptr::BUF)
        && fields.iter().any(|field| field == crate::ptr::OFF)
        && fields.iter().all(|field| {
            matches!(
                field.as_str(),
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
        let has_pointer_eq = component.iter().any(|&name| {
            uses[name]
                .as_object()
                .is_some_and(|obj| !obj.pointer_eq.is_empty())
        });
        if has_pointer_eq {
            let written_has_sc = component.iter().any(|&name| {
                uses[name].as_object().is_some_and(|obj| {
                    obj.written
                        .iter()
                        .any(|w| w.iter().any(|f| f == crate::ptr::SCALE))
                })
            });
            if written_has_sc {
                return false;
            }
            let summary = buf_writes.get_or_insert_with(|| BufWriteSummary::collect(body));
            if !pointer_eq_buffers_safe(component, uses, summary) {
                return false;
            }
        }
        return true;
    }
    if fields.len() > 3 {
        return false;
    }

    let tagged = fields.iter().any(|field| field == "TAG");
    component.iter().all(|&name| {
        uses[name].as_object().is_none_or(|obj| {
            obj.written.iter().all(|written| {
                if tagged {
                    written.iter().any(|field| field == "TAG")
                } else {
                    written.len() == fields.len()
                        && fields.iter().all(|field| written.contains(field))
                }
            })
        })
    })
}

/// The names a statement declares directly in the function body.
pub(super) fn declared_locals(body: &[Stmt]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in body {
        match stmt {
            Stmt::Let(name, None) => {
                names.insert(name.clone());
            }
            Stmt::Lets(declarations) => {
                names.extend(
                    declarations
                        .iter()
                        .filter(|(_, init)| init.is_none())
                        .map(|(name, _)| name.clone()),
                );
            }
            _ => {}
        }
    }
    names
}

pub(super) fn identifiers(body: &[Stmt]) -> BTreeSet<String> {
    struct IdentAndBindingCollector<'a>(&'a mut BTreeSet<String>);
    impl IdentAndBindingCollector<'_> {
        #[inline]
        fn record(&mut self, name: &str) {
            if !self.0.contains(name) {
                self.0.insert(name.to_owned());
            }
        }
    }
    impl Visit for IdentAndBindingCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => self.record(name),
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.record(name);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.record(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.record(name);
                    for p in params {
                        self.record(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(name) => self.record(name),
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.record(p);
                    }
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.record(name);
            } else {
                walk_assign_target(self, target);
            }
        }
    }
    let mut names = BTreeSet::new();
    IdentAndBindingCollector(&mut names).visit_stmts(body);
    names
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
    let mut opaque = BTreeSet::new();
    let mut after = AfterSet::new();
    walk_try_catch_block(stmts, &mut after, &mut opaque);
    opaque
}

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

fn mark_writes_read_after_opaque(
    stmts: &[Stmt],
    after: &AfterSet<'_>,
    opaque: &mut BTreeSet<String>,
) {
    struct Writer<'a, 'b> {
        after: &'a AfterSet<'b>,
        opaque: &'a mut BTreeSet<String>,
    }
    impl Visit for Writer<'_, '_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, Some(init)) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.clone());
                    }
                    self.visit_expr(init);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(init) = init {
                            if self.after.contains(name) {
                                self.opaque.insert(name.clone());
                            }
                            self.visit_expr(init);
                        }
                    }
                }
                Stmt::Const(name, init) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.clone());
                    }
                    self.visit_expr(init);
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Assign(target, _) | Expr::CompoundAssign(_, target, _) => {
                    if let Some(root) = target_root_ident(target) {
                        if self.after.contains(root) {
                            self.opaque.insert(root.to_owned());
                        }
                    }
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut writer = Writer { after, opaque };
    writer.visit_stmts(stmts);
}

fn collect_all_idents_and_bindings(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    struct AllCollector<'a>(&'a mut BTreeSet<String>);
    impl AllCollector<'_> {
        #[inline]
        fn record(&mut self, name: &str) {
            if !self.0.contains(name) {
                self.0.insert(name.to_owned());
            }
        }
    }
    impl Visit for AllCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => self.record(name),
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.record(name);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.record(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.record(name);
                    for p in params {
                        self.record(p);
                    }
                }
                Stmt::Import { specifiers, .. } => match specifiers {
                    jsast::ImportSpecifiers::Namespace(name) => self.record(name),
                    jsast::ImportSpecifiers::Named(items) => {
                        for (_, local) in items {
                            self.record(local);
                        }
                    }
                },
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(name) => self.record(name),
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.record(p);
                    }
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.record(name);
            } else {
                walk_assign_target(self, target);
            }
        }
    }
    AllCollector(out).visit_stmts(stmts);
}

fn walk_try_catch_target<'a>(
    target: &'a AssignTarget,
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<String>,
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
    opaque: &mut BTreeSet<String>,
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
    opaque: &mut BTreeSet<String>,
) {
    for stmt in stmts.iter().rev() {
        match stmt {
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                opaque.insert(binding.clone());
                collect_all_idents_and_bindings(handler, opaque);
                for inner in body {
                    jsast::visit_bindings(inner, &mut |b| {
                        opaque.insert(b.to_owned());
                    });
                }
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

struct UseCollector<'a>(&'a mut BTreeMap<String, LocalUse>);

impl Visit for UseCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let Stmt::TryCatch {
            body,
            binding,
            handler,
        } = stmt
        {
            if let Some(use_) = self.0.get_mut(binding) {
                use_.mark_opaque();
            }
            self.visit_stmts(body);
            self.visit_stmts(handler);
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(use_) = self.0.get_mut(name) {
                    use_.mark_opaque();
                }
            }
            // One named field of an object local, which a split turns into one local of its own.
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(obj_use) = use_.as_object_mut() {
                            obj_use.fields.insert(key.clone());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            // One constant integer element of a fixed-length array local.
            Expr::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = use_.as_array_mut() {
                                arr_use.indices.insert(k);
                            }
                            return;
                        }
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Call(callee, args) => {
                if let Some((left, right)) = pointer_eq_args(callee, args) {
                    if self.0.contains_key(left) && self.0.contains_key(right) {
                        for (name, peer) in [(left, right), (right, left)] {
                            if let Some(use_) = self.0.get_mut(name) {
                                if let Some(obj_use) = use_.as_object_mut() {
                                    obj_use.fields.extend(
                                        [crate::ptr::BUF, crate::ptr::OFF, crate::ptr::SCALE]
                                            .into_iter()
                                            .map(str::to_owned),
                                    );
                                    obj_use.pointer_eq.insert(peer.to_owned());
                                }
                            }
                        }
                        return;
                    }
                }
                walk_expr(self, expr);
            }
            // A previous split spells the field writes as a comma expression. Recognize a nested
            // whole-local assignment too, so a JIR-only bounded retry can peel the next product
            // layer without changing the one-round policy used while building the sysroot.
            Expr::Assign(target, value) => {
                if collect_whole_assignment(target, value, self.0) {
                    return;
                }
                note_field_store(target, self.0);
                walk_expr(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                note_field_store(target, self.0);
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                // A parameter of the same name shadows the local, so the body says nothing about it.
                for param in params {
                    if let Some(use_) = self.0.get_mut(param) {
                        use_.mark_opaque();
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Raw(_) => {
                for use_ in self.0.values_mut() {
                    use_.mark_opaque();
                }
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(name) => {
                if let Some(use_) = self.0.get_mut(name) {
                    use_.mark_opaque();
                }
            }
            AssignTarget::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(obj_use) = use_.as_object_mut() {
                            obj_use.fields.insert(key.clone());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = use_.as_array_mut() {
                                arr_use.indices.insert(k);
                            }
                            return;
                        }
                    }
                }
                walk_assign_target(self, target);
            }
        }
    }
}

pub(super) fn collect_stmts_with_try_opaque(
    stmts: &[Stmt],
    uses: &mut BTreeMap<String, LocalUse>,
    try_opaque: &BTreeSet<String>,
) {
    UseCollector(uses).visit_stmts(stmts);
    for name in try_opaque {
        if let Some(use_) = uses.get_mut(name) {
            use_.mark_opaque();
        }
    }
}

fn collect_expr(expr: &Expr, uses: &mut BTreeMap<String, LocalUse>) {
    UseCollector(uses).visit_expr(expr);
}

/// Records that `target`, the left-hand side of an assignment, changes one field/element of a
/// local in place. A store into a field's own object (`local.field.inner = ...` or
/// `local[0][1] = ...`) is not one: every lane copy still names that inner object.
fn note_field_store(target: &AssignTarget, uses: &mut BTreeMap<String, LocalUse>) {
    match target {
        AssignTarget::Member(object, prop) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(use_) = uses.get_mut(name) {
                    if let Some(obj) = use_.as_object_mut() {
                        obj.field_store.record(prop == crate::ptr::BUF);
                    }
                }
            }
        }
        AssignTarget::Index(object, idx) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(use_) = uses.get_mut(name) {
                    if const_array_index(idx).is_some() {
                        if let Some(arr) = use_.as_array_mut() {
                            arr.stores_elem = true;
                        }
                    } else {
                        use_.mark_opaque();
                    }
                }
            }
        }
        AssignTarget::Ident(_) => {}
    }
}

/// Records an object/array construction or whole-local copy that a split can rewrite.
fn collect_whole_assignment(
    target: &AssignTarget,
    value: &Expr,
    uses: &mut BTreeMap<String, LocalUse>,
) -> bool {
    let AssignTarget::Ident(name) = target else {
        return false;
    };
    if !uses.contains_key(name) {
        return false;
    }
    match value {
        Expr::Object(entries) => {
            let mentions_self = entries.iter().any(|(_, value)| mentions(value, name));
            if let Some(use_) = uses.get_mut(name) {
                if mentions_self
                    && !entries
                        .iter()
                        .all(|(field, value)| reads_only_own_field(value, name, field))
                {
                    use_.mark_opaque();
                } else if let Some(obj) = use_.as_object_mut() {
                    obj.self_update |= mentions_self;
                    obj.written
                        .push(entries.iter().map(|(key, _)| key.clone()).collect());
                    if let Some((_, buf_val)) =
                        entries.iter().find(|(key, _)| key == crate::ptr::BUF)
                    {
                        obj.written_bufs.push(classify_buf_source(buf_val));
                    }
                }
            }
            for (_, value) in entries {
                collect_expr(value, uses);
            }
            true
        }
        Expr::Array(elems)
            if !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread) =>
        {
            let mentions_self = elems.iter().any(|elem| mentions(elem.expr(), name));
            if let Some(use_) = uses.get_mut(name) {
                if mentions_self
                    && !elems
                        .iter()
                        .enumerate()
                        .all(|(idx, elem)| reads_only_own_index(elem.expr(), name, idx))
                {
                    use_.mark_opaque();
                } else if let Some(arr) = use_.as_array_mut() {
                    arr.self_update |= mentions_self;
                    arr.written_lens.push(elems.len());
                }
            }
            for elem in elems {
                collect_expr(elem.expr(), uses);
            }
            true
        }
        Expr::Ident(source) if uses.contains_key(source) => {
            if let Some(use_) = uses.get_mut(name) {
                use_.copies.insert(source.clone());
            }
            true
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
