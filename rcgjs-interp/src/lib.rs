//! Two interpreters over one abstract heap: one evaluates a JIR-S [`rcgjs_object::jir::semantic::Body`], the
//! other a JIR-R [`mires_jir_ssa::repr::Func`], with the same [`Value`] model, the same [`Trap`]s, and the
//! same trace [`Event`]s, so a lowering from one to the other is testable via [`Canon::canonical_outcome`].
//!
//! Scope: the pure, scalar, aggregate, enum, reference, slice, and cell subset. Integer ops have
//! Rust's exact wrapping and overflow-reporting semantics; `f32` arithmetic rounds after every op;
//! casts, discriminants, aggregates, references to locals/fields/elements, slice views, and cells
//! are modelled. Calls reach a caller-supplied hook, drops are traced (and optionally hooked),
//! failed asserts trap. Everything else traps with [`Trap::Unsupported`]; nothing panics.

mod eval;
mod heap;
mod repr;
mod semantic;
mod value;

#[cfg(test)]
mod tests;

pub use heap::*;
pub use repr::*;
pub use semantic::*;
pub use value::*;

use std::collections::BTreeMap;
use std::fmt;

use mires_jir_ssa::repr::Func;
use rcgjs_object::jir::interns::{Interns, StrId};
use rcgjs_object::jir::semantic::{DirectItemRef, TypeId};
use rcgjs_object::jir::types::TypeTable;

/// Which MIR `Assert` failure stopped execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssertKind {
    BoundsCheck,
    Overflow,
    OverflowNeg,
    DivisionByZero,
    RemainderByZero,
    ResumedAfterReturn,
    ResumedAfterPanic,
    ResumedAfterDrop,
    MisalignedPointer,
    NullPointer,
    NullReference,
    InvalidEnum,
}

impl fmt::Display for AssertKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BoundsCheck => "bounds check",
            Self::Overflow => "arithmetic overflow",
            Self::OverflowNeg => "negation overflow",
            Self::DivisionByZero => "division by zero",
            Self::RemainderByZero => "remainder by zero",
            Self::ResumedAfterReturn => "resumed after return",
            Self::ResumedAfterPanic => "resumed after panic",
            Self::ResumedAfterDrop => "resumed after drop",
            Self::MisalignedPointer => "misaligned pointer",
            Self::NullPointer => "null pointer",
            Self::NullReference => "null reference",
            Self::InvalidEnum => "invalid enum",
        })
    }
}

/// Why an evaluation stopped without returning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trap {
    /// A construct outside the interpreter's subset.
    Unsupported(&'static str),
    /// A failed `Assert` (the typed assertion kind).
    Assert(AssertKind),
    /// `Unreachable` was executed.
    Unreachable,
    /// The body unwound (`UnwindResume`, `UnwindTerminate`, `Throw`).
    Unwind,
    /// The body did something Rust calls undefined behaviour (out-of-bounds index, read of
    /// uninitialized storage, wrong-variant downcast, division by zero).
    Ub(&'static str),
    /// The body itself is malformed (a missing block, value, or type).
    Malformed(&'static str),
    /// The step budget ran out (a loop that never ends).
    Steps,
    /// A call hook declined.
    Hook(String),
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::Assert(what) => write!(f, "assertion failed: {what}"),
            Self::Unreachable => f.write_str("reached unreachable code"),
            Self::Unwind => f.write_str("unwound"),
            Self::Ub(what) => write!(f, "undefined behaviour: {what}"),
            Self::Malformed(what) => write!(f, "malformed body: {what}"),
            Self::Steps => f.write_str("step budget exhausted"),
            Self::Hook(what) => write!(f, "hook: {what}"),
        }
    }
}

/// One observable event, in program order.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A call to a Rust item with its arguments and returned value or trap.
    Call {
        callee: DirectItemRef,
        args: Vec<Value>,
        result: Result<Value, Trap>,
    },
    /// A call the interpreter answered itself without a hook (`Callee::Nop`, a runtime member).
    Builtin { name: String, args: Vec<Value> },
    /// A drop of a value of `ty`.
    Drop { ty: TypeId, value: Value },
}

/// What an evaluation observed, including effects before a trap.
///
/// Intentionally does not implement `PartialEq` so two independent runs (which carry run-local
/// [`HeapId`]s and raw `NaN`s) cannot be compared without canonicalizing through [`Canon`] into
/// [`CanonicalOutcome`]:
///
/// ```compile_fail
/// use rcgjs_interp::{Outcome, Value};
///
/// let a = Outcome { ret: Ok(Value::Unit), trace: Vec::new(), pointees: Vec::new() };
/// let b = Outcome { ret: Ok(Value::Unit), trace: Vec::new(), pointees: Vec::new() };
/// let _ = a == b;
/// ```
#[derive(Clone, Debug)]
pub struct Outcome {
    pub ret: Result<Value, Trap>,
    pub trace: Vec<Event>,
    /// The final value behind every pointer or slice argument, in argument order (see
    /// [`pointee_snapshots`]). A store through a `&mut` parameter the function never reads back
    /// is invisible in `ret` and `trace`; it is visible here.
    pub pointees: Vec<Value>,
}

/// The final value behind each pointer or slice in `args`, in order.
///
/// Arguments that are neither contribute nothing. A slice snapshots the value its backing buffer
/// location names — the whole backing array, not the window — so two runs are compared on
/// everything a store through the argument could have touched.
pub fn pointee_snapshots(args: &[Value], heap: &Heap) -> Vec<Value> {
    args.iter()
        .filter_map(|arg| match arg {
            Value::Ptr(location) => Some(location),
            Value::Slice { buf, .. } => Some(buf),
            _ => None,
        })
        .map(|location| {
            heap.read(location)
                .unwrap_or(Value::opaque(OpaqueKind::UnreadablePointee))
        })
        .collect()
}

/// Erases run-local heap identity without erasing alias structure.
///
/// Two runs allocate independently, so a raw [`HeapId`] never compares equal across them. Mapping
/// every pointer to one fixed location would compare equal too often: it collapses distinct
/// objects into one, so pointer inequality, alias partitions, and two slices over different
/// backing buffers all stop being observable. Instead the first distinct object a run mentions
/// becomes `HeapId(0)`, the next `HeapId(1)`, and so on: run-local numbering is gone, the
/// partition survives. Paths into an object are kept as they are.
///
/// One `Canon` per run, fed the run's values in the same order on both sides. `NaN` becomes an
/// opaque on the way, since `NaN != NaN` would otherwise report agreement as a mismatch.
#[derive(Debug, Default)]
pub struct Canon {
    ids: BTreeMap<HeapId, u32>,
}

/// An [`Outcome`] whose run-local [`HeapId`]s and `NaN`s have been canonicalized by [`Canon`]
/// so two independent runs can be compared reliably for semantic equivalence.
#[derive(Clone, Debug)]
pub struct CanonicalOutcome(Outcome);

impl PartialEq for CanonicalOutcome {
    fn eq(&self, other: &Self) -> bool {
        self.0.ret == other.0.ret
            && self.0.trace == other.0.trace
            && self.0.pointees == other.0.pointees
    }
}

impl CanonicalOutcome {
    /// Borrows the underlying canonicalized [`Outcome`].
    pub fn as_outcome(&self) -> &Outcome {
        &self.0
    }

    /// Consumes this proof wrapper and returns the underlying [`Outcome`].
    pub fn into_outcome(self) -> Outcome {
        self.0
    }
}

impl std::ops::Deref for CanonicalOutcome {
    type Target = Outcome;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Canon {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn value(&mut self, value: &Value) -> Value {
        match value {
            Value::Float(FloatVal::F32(v)) if v.is_nan() => Value::Opaque(OpaqueKind::Nan32),
            Value::Float(FloatVal::F64(v)) if v.is_nan() => Value::Opaque(OpaqueKind::Nan64),
            Value::Ptr(location) => Value::Ptr(self.location(location)),
            Value::Slice { buf, off, len } => Value::Slice {
                buf: self.location(buf),
                off: *off,
                len: *len,
            },
            Value::Aggregate {
                ty,
                variant,
                fields,
            } => Value::Aggregate {
                ty: *ty,
                variant: *variant,
                fields: fields.iter().map(|field| self.value(field)).collect(),
            },
            other => other.clone(),
        }
    }

    pub fn event(&mut self, event: &Event) -> Event {
        match event {
            Event::Call {
                callee,
                args,
                result,
            } => Event::Call {
                callee: *callee,
                args: args.iter().map(|arg| self.value(arg)).collect(),
                result: self.result(result),
            },
            Event::Builtin { name, args } => Event::Builtin {
                name: name.clone(),
                args: args.iter().map(|arg| self.value(arg)).collect(),
            },
            Event::Drop { ty, value } => Event::Drop {
                ty: *ty,
                value: self.value(value),
            },
        }
    }

    pub fn result(&mut self, result: &Result<Value, Trap>) -> Result<Value, Trap> {
        result
            .as_ref()
            .map(|value| self.value(value))
            .map_err(Clone::clone)
    }

    /// Canonicalizes `outcome`, returning a [`CanonicalOutcome`] proof wrapper suitable for
    /// cross-run equivalence comparison.
    pub fn canonical_outcome(&mut self, outcome: &Outcome) -> CanonicalOutcome {
        CanonicalOutcome(Outcome {
            ret: self.result(&outcome.ret),
            trace: outcome
                .trace
                .iter()
                .map(|event| self.event(event))
                .collect(),
            pointees: outcome
                .pointees
                .iter()
                .map(|pointee| self.value(pointee))
                .collect(),
        })
    }

    /// Canonicalizes `outcome` per observation (`ret`, each trace event, and each pointee
    /// independently) for cross-model comparisons (JIR-S vs JIR-R) where storage allocation order
    /// differs across loop iterations while aliasing within any single observation still matches.
    pub fn canonical_outcome_per_observation(outcome: &Outcome) -> CanonicalOutcome {
        CanonicalOutcome(Outcome {
            ret: Self::new().result(&outcome.ret),
            trace: outcome
                .trace
                .iter()
                .map(|event| Self::new().event(event))
                .collect(),
            pointees: outcome
                .pointees
                .iter()
                .map(|pointee| Self::new().value(pointee))
                .collect(),
        })
    }

    fn location(&mut self, location: &Location) -> Location {
        let next = self.ids.len() as u32;
        Location {
            heap: HeapId(*self.ids.entry(location.heap).or_insert(next)),
            path: location.path.clone(),
        }
    }
}

/// The call hook: what a `Callee::Direct` call returns, given its argument values.
pub type CallHook<'a> = dyn Fn(&DirectItemRef, Vec<Value>) -> Result<Value, Trap> + 'a;

/// The drop hook: run for every `Drop` of a value that has glue, after the event is traced.
pub type DropHook<'a> = dyn Fn(TypeId, &Value) -> Result<(), Trap> + 'a;

/// What the interpreters ask the caller for.
pub struct Hooks<'a> {
    pub call: &'a CallHook<'a>,
    pub drop: Option<&'a DropHook<'a>>,
    /// The number of ops/statements evaluated before [`Trap::Steps`].
    pub step_limit: u64,
}

impl<'a> Hooks<'a> {
    /// Hooks that reject every call, with a step budget of a million.
    pub fn new(call: &'a CallHook<'a>) -> Self {
        Self {
            call,
            drop: None,
            step_limit: 1_000_000,
        }
    }
}

/// A budget counter shared by both interpreters.
struct Budget {
    remaining: u64,
}

impl Budget {
    fn step(&mut self) -> Result<(), Trap> {
        if self.remaining == 0 {
            return Err(Trap::Steps);
        }
        self.remaining -= 1;
        Ok(())
    }
}

/// Whether [`compare_funcs_resolved`] keeps or omits `Event::Call` entries whose callees were
/// executed directly from a callee map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolvedCallTrace {
    /// Preserve `Event::Call` entries for resolved callees in the compared event trace.
    Keep,
    /// Omit `Event::Call` entries resolved from a callee map (for passes such as inlining that
    /// eliminate the call boundary while preserving all inner effects and outcomes).
    Ignore,
}

/// How direct/indirect callees are resolved during [`compare_funcs_resolved`].
#[derive(Clone, Copy)]
pub enum CalleeResolution<'a> {
    /// Delegate every call to [`Hooks::call`] without interpreting callee bodies.
    HookOnly,
    /// Resolve callees from `before` and/or `after` maps, choosing whether resolved calls remain
    /// in the compared event trace.
    WithMaps {
        before: Option<&'a BTreeMap<StrId, &'a Func>>,
        after: Option<&'a BTreeMap<StrId, &'a Func>>,
        trace: ResolvedCallTrace,
    },
}

/// Evaluates `before` and `after` over each input constructed by `cases`, comparing canonicalized
/// return/unwind outcomes, observable call/drop traces, and final pointee heap snapshots.
///
/// Fails with a descriptive diff on any semantic divergence OR if either side traps with
/// `Trap::Unsupported` (preventing silent false passes).
pub fn compare_funcs<F>(
    before: &Func,
    after: &Func,
    table: &TypeTable,
    interns: &Interns,
    hooks: &Hooks<'_>,
    cases: &[F],
) -> Result<(), String>
where
    F: Fn(&mut Heap) -> Vec<Value>,
{
    compare_funcs_resolved(
        before,
        after,
        table,
        interns,
        hooks,
        CalleeResolution::HookOnly,
        cases,
    )
}

/// A boxed input-case builder allocating any heap arguments and returning call arguments.
pub type InputCase = Box<dyn Fn(&mut Heap) -> Vec<Value>>;

/// Translation-validation comparator parameterized by [`CalleeResolution`] for interprocedural
/// passes (`inline`, `devirtualize`, `projection`, `prune_drops`, `prune_invoke`).
pub fn compare_funcs_resolved<F>(
    before: &Func,
    after: &Func,
    table: &TypeTable,
    interns: &Interns,
    hooks: &Hooks<'_>,
    resolution: CalleeResolution<'_>,
    cases: &[F],
) -> Result<(), String>
where
    F: Fn(&mut Heap) -> Vec<Value>,
{
    let (before_callees, after_callees, ignore_resolved_call_events) = match resolution {
        CalleeResolution::HookOnly => (None, None, false),
        CalleeResolution::WithMaps {
            before,
            after,
            trace,
        } => (before, after, trace == ResolvedCallTrace::Ignore),
    };
    let run_one = |func: &Func,
                   callees: Option<&BTreeMap<StrId, &Func>>,
                   make_args: &F|
     -> Outcome {
        let mut heap = Heap::new();
        let args = make_args(&mut heap);
        let tracked: Vec<Value> = args
            .iter()
            .filter(|arg| matches!(arg, Value::Ptr(_) | Value::Slice { .. }))
            .cloned()
            .collect();
        let (ret, mut trace) = {
            let mut interp = ReprInterpreter::new(func, table, interns, hooks, &mut heap);
            if let Some(map) = callees {
                interp = interp.with_callees(map);
            }
            let ret = interp.run(args);
            (ret, interp.trace)
        };
        if ignore_resolved_call_events {
            if let Some(map) = callees {
                trace.retain(|ev| {
                        !matches!(ev, Event::Call { callee, .. } if map.contains_key(&callee.link_name))
                    });
            }
        }
        Outcome {
            ret,
            trace,
            pointees: pointee_snapshots(&tracked, &heap),
        }
    };

    for (idx, make_args) in cases.iter().enumerate() {
        let out_before =
            Canon::new().canonical_outcome(&run_one(before, before_callees, make_args));
        let out_after = Canon::new().canonical_outcome(&run_one(after, after_callees, make_args));
        if matches!(out_before.ret, Err(Trap::Unsupported(_)))
            || matches!(out_after.ret, Err(Trap::Unsupported(_)))
        {
            return Err(format!(
                "case #{idx} hit Trap::Unsupported:\n  before: {out_before:?}\n  after:  {out_after:?}"
            ));
        }
        if out_before != out_after {
            return Err(format!(
                "case #{idx} diverged:\n  before: {out_before:?}\n  after:  {out_after:?}"
            ));
        }
    }
    Ok(())
}
