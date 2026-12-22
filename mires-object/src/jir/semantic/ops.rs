//! JIR-S statements, rvalues, places, projections, operands, and terminators.

use serde::{Deserialize, Serialize};

use super::super::interns::{BytesId, Interns, StrId};
use super::super::origin::CallerLocation;
use super::super::types::{FieldIdx, VariantIdx};
use super::{BlockId, Constant, DefinitionId, DirectItemRef, LocalId, StandardOperation, TypeId};

/// One statement. Its original MIR index is `OriginTable::statements`; nops are kept so the
/// positions stay stable.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    pub kind: StatementKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum StatementKind {
    /// Append-only: postcard serializes this enum by index.
    Assign {
        destination: Place,
        value: Rvalue,
    },
    SetDiscriminant {
        place: Place,
        variant: VariantIdx,
    },
    StorageLive(LocalId),
    StorageDead(LocalId),
    Assume(Operand),
    CopyNonOverlapping {
        source: Operand,
        destination: Operand,
        count: Operand,
    },
    Nop,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Rvalue {
    /// Append-only: postcard serializes this enum by index.
    Use(Operand),
    Repeat {
        value: Operand,
        count: u64,
    },
    Reference {
        kind: BorrowKind,
        place: Place,
    },
    RawPointer {
        kind: RawPointerKind,
        place: Place,
    },
    Cast {
        kind: CastKind,
        value: Operand,
        result: TypeId,
    },
    Binary {
        op: BinaryOp,
        left: Operand,
        right: Operand,
    },
    Unary {
        op: UnaryOp,
        value: Operand,
    },
    Discriminant(Place),
    Aggregate {
        kind: AggregateKind,
        result: TypeId,
        operands: Vec<Operand>,
    },
    CopyForDeref(Place),
    WrapUnsafeBinder(Operand),
    Reborrow {
        mutable: bool,
        place: Place,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AggregateKind {
    /// Append-only: postcard serializes this enum by index.
    Array(TypeId),
    Tuple,
    Adt {
        definition: DefinitionId,
        variant: VariantIdx,
        active_field: Option<FieldIdx>,
    },
    Closure(DefinitionId),
    Coroutine(DefinitionId),
    CoroutineClosure(DefinitionId),
    RawPointer {
        pointee: TypeId,
        mutable: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BorrowKind {
    /// Append-only: postcard serializes this enum by index.
    Shared,
    FakeShallow,
    FakeDeep,
    Mutable,
    TwoPhase,
    ClosureCapture,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RawPointerKind {
    /// Append-only: postcard serializes this enum by index.
    Const,
    Mutable,
    FakeForMetadata,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CastKind {
    /// Append-only: postcard serializes this enum by index.
    PointerExposeProvenance,
    PointerWithExposedProvenance,
    PointerCoercion,
    IntToInt,
    FloatToInt,
    FloatToFloat,
    IntToFloat,
    PtrToPtr,
    FnPtrToPtr,
    Transmute,
    Subtype,
    /// Trait-object supertrait upcast (`&dyn Sub -> &dyn Super`, `Box<dyn Sub> -> Box<dyn Super>`,
    /// `Rc<dyn Sub> -> Rc<dyn Super>`, etc.): `slot = Some(i)` selects `meta[i]` in the vtable
    /// array for a non-primary supertrait; `slot = None` is a primary-supertrait or
    /// auto-trait-only upcast whose vtable prefix already matches (identity at runtime).
    DynUpcast {
        slot: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum UnaryOp {
    /// Append-only: postcard serializes this enum by index.
    Not,
    Neg,
    PtrMetadata,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BinaryOp {
    /// Append-only: postcard serializes this enum by index.
    Add,
    AddUnchecked,
    AddWithOverflow,
    Sub,
    SubUnchecked,
    SubWithOverflow,
    Mul,
    MulUnchecked,
    MulWithOverflow,
    Div,
    Rem,
    BitXor,
    BitAnd,
    BitOr,
    Shl,
    ShlUnchecked,
    Shr,
    ShrUnchecked,
    Eq,
    Lt,
    Le,
    Ne,
    Ge,
    Gt,
    Cmp,
    Offset,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Operand {
    pub ty: TypeId,
    pub kind: OperandKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OperandKind {
    /// Append-only: postcard serializes this enum by index.
    Copy(Place),
    Move(Place),
    Constant(Constant),
    /// A `cfg!(debug_assertions)`/`ub_checks`-style constant the backend decides: the value it
    /// evaluates to.
    RuntimeCheck(bool),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub local: LocalId,
    pub projection: Vec<Projection>,
    /// The type of the fully projected place.
    pub ty: TypeId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Projection {
    /// Append-only: postcard serializes this enum by index.
    Deref,
    Field {
        field: FieldIdx,
        ty: TypeId,
    },
    Index(LocalId),
    ConstantIndex {
        offset: u64,
        min_length: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
    Downcast {
        variant: VariantIdx,
    },
    OpaqueCast(TypeId),
    UnwrapUnsafeBinder(TypeId),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Terminator {
    /// Append-only: postcard serializes this enum by index.
    Goto(BlockId),
    Switch {
        discriminant: Operand,
        /// `(raw unsigned bit pattern, target)`, as MIR carries them.
        targets: Vec<(u128, BlockId)>,
        otherwise: BlockId,
    },
    Return,
    Unreachable,
    Call(Call),
    Drop {
        place: Place,
        target: BlockId,
        unwind: Unwind,
        replace: bool,
        async_drop: Option<BlockId>,
        glue: DropGlue,
    },
    Assert {
        condition: Operand,
        expected: bool,
        message: AssertMessage,
        target: BlockId,
        unwind: Unwind,
        /// Resolved caller location when this assert came from a MIR-inlined `#[track_caller]`
        /// body or sits inside a non-`#[track_caller]` body.
        track_caller: CallerLocation,
    },
    UnwindResume,
    UnwindTerminate(TerminateReason),
    FalseEdge {
        real: BlockId,
        imaginary: BlockId,
    },
    FalseUnwind {
        real: BlockId,
        unwind: Unwind,
    },
}

/// A call terminator in JIR-S.
///
/// The callee function-pointer operand lives strictly inside [`Callee::Indirect`], and any
/// host-side payload lives strictly inside [`CallSemantic::Host`], making non-indirect calls with
/// function operands and payload-less/mismatched host calls unrepresentable at compile time:
///
/// ```compile_fail,E0560
/// use mires_object::jir::origin::CallerLocation;
/// use mires_object::jir::semantic::{
///     Call, CallSemantic, Callee, LocalId, Place, TypeId, Unwind,
/// };
///
/// let _ = Call {
///     callee: Callee::Nop,
///     semantic: CallSemantic::Ordinary,
///     arguments: Vec::new(),
///     destination: Place { local: LocalId(0), projection: Vec::new(), ty: TypeId(1) },
///     target: None,
///     unwind: Unwind::Continue,
///     track_caller: CallerLocation::None,
///     host: None,
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub callee: Callee,
    pub semantic: CallSemantic,
    pub arguments: Vec<Operand>,
    pub destination: Place,
    pub target: Option<BlockId>,
    pub unwind: Unwind,
    /// How this call supplies a `#[track_caller]` caller `Location` as its trailing argument.
    ///
    /// [`CallerLocation::Site`] carries the concrete call-site fact (outermost macro expansion of
    /// the call's `fn_span`, with `col` the 0-based display column: `Location.col` is `col + 1`,
    /// `line` is the fact's line, `file` is the fact's file). [`CallerLocation::Forward`] forwards
    /// an enclosing `#[track_caller]` body's incoming `$loc`. [`CallerLocation::NotTracked`]
    /// certifies the callee does not take a caller location. The encoder describes the
    /// `panic_location` lang item's reference type in the type table whenever it records a
    /// [`CallerLocation::Site`], so the consumer can spell the value's field keys.
    pub track_caller: CallerLocation,
}

/// A compiler-recognized call boundary or operation family.
///
/// Folding [`HostPayload`] directly into [`Self::Host`] eliminates the separate
/// `host: Option<HostPayload>` field on [`Call`] and JIR-R `OpKind::Call`, making payload-less
/// host calls and non-host calls carrying a host payload unrepresentable at compile time.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CallSemantic {
    /// Append-only: postcard serializes this enum by index.
    Ordinary,
    GlobalAllocator,
    RawParts,
    /// A host-intercepted call carrying its decoded marker/extern/block payload (`#[js_extern]`,
    /// `js!{}`, `mires.host.*`, `mires.map.*`).
    Host(HostPayload),
    Standard(StandardOperation),
}

impl CallSemantic {
    /// Whether this call is a host-intercepted call carrying a [`HostPayload`].
    #[inline]
    #[must_use]
    pub const fn is_host(&self) -> bool {
        matches!(self, Self::Host(_))
    }

    /// Borrows the [`HostPayload`] if this is [`Self::Host`].
    #[inline]
    #[must_use]
    pub const fn host_payload(&self) -> Option<&HostPayload> {
        match self {
            Self::Host(payload) => Some(payload),
            _ => None,
        }
    }

    /// Mutably borrows the [`HostPayload`] if this is [`Self::Host`].
    #[inline]
    pub fn host_payload_mut(&mut self) -> Option<&mut HostPayload> {
        match self {
            Self::Host(payload) => Some(payload),
            _ => None,
        }
    }

    /// Whether this call is an inline `js!{}` raw JavaScript block (`HostPayload::Block`).
    #[inline]
    #[must_use]
    pub const fn is_raw_js(&self) -> bool {
        matches!(self, Self::Host(HostPayload::Block(_)))
    }

    /// Returns the [`StandardOperation`] if this is [`Self::Standard`].
    #[inline]
    #[must_use]
    pub const fn standard(&self) -> Option<StandardOperation> {
        match self {
            Self::Standard(op) => Some(*op),
            _ => None,
        }
    }
}

/// What a call the lowering intercepts carries, decoded from the marker's `link_section` at
/// encode time so the consumer never needs rustc attributes.
///
/// The encoder maps `#[js_extern]` declarations to `Extern` (the descriptor bytes after the
/// macro's `PREFIX`), `js!{}` markers to `Block`, `mires.map.*` markers to `Map { marker }`, and
/// `mires.host.*` markers to `Marker { section: "mires.host.<name>", .. }` (including async
/// markers `spawn`/`futurepromise`/`futurenativepromise`, whose interception is decided at link
/// time). The `callee` of such a call is still the resolved marker instance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum HostPayload {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A `#[js_extern]` declaration: the descriptor bytes (`js-extern-macro` `Descriptor`,
    /// after its `PREFIX`).
    Extern(BytesId),
    /// A `js!{}` block: the block section bytes (`js-macro` `Block`, after its `PREFIX`).
    Block(BytesId),
    /// A `link_section` marker function: `section` is the full section name (`mires.host.*`),
    /// `def` the marker's definition, and `helpers` the marker's sibling instances (see
    /// [`HostPayload::helpers`]).
    Marker {
        section: StrId,
        def: DefinitionId,
        helpers: Vec<(StrId, DirectItemRef)>,
    },
    /// A `mires-js` collection marker by its short name (the part after `mires.map.`).
    Map { marker: StrId },
}

impl HostPayload {
    /// The **sibling instances** a marker's lowering calls, by the helper's Rust name.
    ///
    /// A marker declares its helpers beside itself in `mires-js` and the lowering resolves one of
    /// them at the marker's own generic argument: `mires.host.spawn` calls `poll_once::<F>` and
    /// `mires.host.futurepromise` calls `poll_result::<F>`. Only rustc can resolve those, so the
    /// producer records them.
    pub fn helpers(&self) -> &[(StrId, DirectItemRef)] {
        match self {
            Self::Marker { helpers, .. } => helpers,
            _ => &[],
        }
    }

    /// The sibling instance named `name`.
    pub fn helper(&self, interns: &Interns, name: &str) -> Option<DirectItemRef> {
        self.helpers()
            .iter()
            .find(|(key, _)| interns.str(*key) == Some(name))
            .map(|(_, item)| *item)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Callee {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A resolved monomorphic instance with a body of its own.
    Direct(DirectItemRef),
    /// A foreign (`extern` block) item with the **Rust** ABI and a plain-identifier symbol: a
    /// Rust symbol some other crate in the program defines (`core`'s `panic_impl`), called
    /// directly by that symbol. Every other foreign item is [`Callee::Runtime`], the `__rt`
    /// print shim member of the same name (`abi.rs`).
    Foreign {
        definition: DefinitionId,
        symbol: StrId,
    },
    /// A call through a function pointer or an unresolvable `FnDef`; `function` is the callee
    /// operand and `signature` is its callable Rust type.
    Indirect {
        function: Box<Operand>,
        signature: TypeId,
    },
    /// A compiler intrinsic by name, with the generic type arguments the intrinsic is
    /// instantiated with (in order) and, when the intrinsic has a MIR body the mono collector
    /// emitted, that body as the fallback the lowering calls when it has no native form.
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
    },
    /// A virtual call: `slot` is the **absolute** vtable slot (`first_method_vtable_slot` counts
    /// the three header entries), `receiver` the `dyn` type dispatched on.
    Virtual { slot: u32, receiver: TypeId },
    /// A call the lowering emits as `__rt.<member>(...)` with the arguments passed through.
    /// `sysroot` is `true` only when rustc provenance places the foreign item in a sysroot crate.
    Runtime { member: StrId, sysroot: bool },
    /// A call that lowers to nothing at all: `drop_in_place::<T>` for a `T` whose drop glue is
    /// empty (`ShimKind::DropGlue(_, None)`), which is never emitted as an item, so naming it
    /// would dangle. The arguments are still evaluated for their side effects, of which a place
    /// operand has none.
    Nop,
}

impl Callee {
    /// Borrows the indirect callee operand when this is [`Self::Indirect`].
    #[inline]
    #[must_use]
    pub fn indirect_function(&self) -> Option<&Operand> {
        match self {
            Self::Indirect { function, .. } => Some(function),
            _ => None,
        }
    }

    /// Mutably borrows the indirect callee operand when this is [`Self::Indirect`].
    #[inline]
    pub fn indirect_function_mut(&mut self) -> Option<&mut Operand> {
        match self {
            Self::Indirect { function, .. } => Some(function),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DropGlue {
    /// Append-only: postcard serializes this enum by index.
    None,
    Direct(DirectItemRef),
    Dynamic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Unwind {
    /// Append-only: postcard serializes this enum by index.
    Continue,
    Unreachable,
    Terminate(TerminateReason),
    Cleanup(BlockId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TerminateReason {
    /// Append-only: postcard serializes this enum by index.
    Abi,
    InCleanup,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AssertMessage<V = Operand> {
    /// Append-only: postcard serializes this enum by index.
    BoundsCheck {
        length: V,
        index: V,
    },
    Overflow {
        op: BinaryOp,
        left: V,
        right: V,
    },
    OverflowNeg(V),
    DivisionByZero(V),
    RemainderByZero(V),
    ResumedAfterReturn(CoroutineKind),
    ResumedAfterPanic(CoroutineKind),
    ResumedAfterDrop(CoroutineKind),
    MisalignedPointer {
        required: V,
        found: V,
    },
    NullPointer,
    NullReference,
    InvalidEnum(V),
}

impl<V> AssertMessage<V> {
    /// Invokes `f` with a shared reference to every operand read by this assertion message.
    pub fn for_each_operand(&self, mut f: impl FnMut(&V)) {
        match self {
            Self::BoundsCheck {
                length: a,
                index: b,
            }
            | Self::Overflow {
                left: a, right: b, ..
            }
            | Self::MisalignedPointer {
                required: a,
                found: b,
            } => {
                f(a);
                f(b);
            }
            Self::OverflowNeg(v)
            | Self::DivisionByZero(v)
            | Self::RemainderByZero(v)
            | Self::InvalidEnum(v) => f(v),
            Self::ResumedAfterReturn(_)
            | Self::ResumedAfterPanic(_)
            | Self::ResumedAfterDrop(_)
            | Self::NullPointer
            | Self::NullReference => {}
        }
    }

    /// Invokes `f` with a copy of every operand read by this assertion message.
    pub fn for_each_use(&self, mut f: impl FnMut(V))
    where
        V: Copy,
    {
        self.for_each_operand(|v| f(*v));
    }

    /// Mutably visits every operand read by this assertion message.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut V)) {
        match self {
            Self::BoundsCheck {
                length: a,
                index: b,
            }
            | Self::Overflow {
                left: a, right: b, ..
            }
            | Self::MisalignedPointer {
                required: a,
                found: b,
            } => {
                f(a);
                f(b);
            }
            Self::OverflowNeg(v)
            | Self::DivisionByZero(v)
            | Self::RemainderByZero(v)
            | Self::InvalidEnum(v) => f(v),
            Self::ResumedAfterReturn(_)
            | Self::ResumedAfterPanic(_)
            | Self::ResumedAfterDrop(_)
            | Self::NullPointer
            | Self::NullReference => {}
        }
    }

    /// Maps every operand using `f`.
    pub fn map_operands<U>(self, mut f: impl FnMut(V) -> U) -> AssertMessage<U> {
        match self {
            Self::BoundsCheck { length, index } => AssertMessage::BoundsCheck {
                length: f(length),
                index: f(index),
            },
            Self::Overflow { op, left, right } => AssertMessage::Overflow {
                op,
                left: f(left),
                right: f(right),
            },
            Self::OverflowNeg(v) => AssertMessage::OverflowNeg(f(v)),
            Self::DivisionByZero(v) => AssertMessage::DivisionByZero(f(v)),
            Self::RemainderByZero(v) => AssertMessage::RemainderByZero(f(v)),
            Self::ResumedAfterReturn(k) => AssertMessage::ResumedAfterReturn(k),
            Self::ResumedAfterPanic(k) => AssertMessage::ResumedAfterPanic(k),
            Self::ResumedAfterDrop(k) => AssertMessage::ResumedAfterDrop(k),
            Self::MisalignedPointer { required, found } => AssertMessage::MisalignedPointer {
                required: f(required),
                found: f(found),
            },
            Self::NullPointer => AssertMessage::NullPointer,
            Self::NullReference => AssertMessage::NullReference,
            Self::InvalidEnum(v) => AssertMessage::InvalidEnum(f(v)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineKind {
    /// Append-only: postcard serializes this enum by index.
    Desugared {
        kind: CoroutineDesugaring,
        source: CoroutineSource,
    },
    Coroutine {
        movable: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineDesugaring {
    /// Append-only: postcard serializes this enum by index.
    Async,
    Gen,
    AsyncGen,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoroutineSource {
    /// Append-only: postcard serializes this enum by index.
    Block,
    Closure,
    Function,
}
