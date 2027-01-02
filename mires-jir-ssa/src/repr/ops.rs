//! JIR-R operations, callees, unwind-protected [`InvokeOp`]s, and place projections.

use std::ops::Deref;

use mires_object::jir::interns::StrId;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AssertMessage, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef,
    DropGlue, HostPayload, ItemId, TypeId, UnaryOp,
};

use super::{CellId, NativeMapOp, NativeRcOp, NativeVecOp, SoaVecOp, SpillSlot, ValueId};

/// The call target of a JIR-R [`OpKind::Call`] (or [`ThrowingOpKind::Call`]).
///
/// Unlike JIR-S [`mires_object::jir::semantic::Callee`]:
/// - Compiler intrinsics are unrepresentable here (they are always [`OpKind::Intrinsic`]).
/// - The callee function pointer operand (`ValueId`) lives directly inside [`Self::Indirect`],
///   so indirect calls cannot omit their function value and non-indirect calls cannot attach one.
///
/// # Compile-time invariants
///
/// Intrinsics are not a variant of [`RCallee`]:
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::RCallee;
/// use mires_object::jir::interns::StrId;
///
/// let _ = RCallee::Intrinsic {
///     name: StrId(0),
///     types: Vec::new(),
///     fallback: None,
/// };
/// ```
///
/// Direct calls cannot attach a `function` operand:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::{RCallee, ValueId};
/// use mires_object::jir::interns::StrId;
/// use mires_object::jir::semantic::{DefinitionId, ItemId};
///
/// let item = ItemId {
///     definition: DefinitionId { crate_id: 0, local_hash: 0 },
///     instantiation: 0,
/// };
/// let _ = RCallee::Direct {
///     item,
///     link_name: StrId(0),
///     function: Some(ValueId(0)),
/// };
/// ```
///
/// [`OpKind::Call`] carries no separate `function` or `host` field:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::{OpKind, RCallee, ValueId};
/// use mires_object::jir::origin::CallerLocation;
/// use mires_object::jir::semantic::CallSemantic;
///
/// let _ = OpKind::Call {
///     callee: RCallee::Nop,
///     function: Some(ValueId(0)),
///     args: Vec::new(),
///     track_caller: CallerLocation::None,
///     semantic: CallSemantic::Ordinary,
/// };
/// ```
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::{OpKind, RCallee};
/// use mires_object::jir::origin::CallerLocation;
/// use mires_object::jir::semantic::CallSemantic;
///
/// let _ = OpKind::Call {
///     callee: RCallee::Nop,
///     args: Vec::new(),
///     track_caller: CallerLocation::None,
///     semantic: CallSemantic::Ordinary,
///     host: None,
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RCallee {
    /// A resolved monomorphic instance with a body of its own.
    Direct { item: ItemId, link_name: StrId },
    /// A foreign (`extern` block) item with the Rust ABI and a plain-identifier symbol.
    Foreign {
        definition: DefinitionId,
        symbol: StrId,
    },
    /// A call through a function pointer or an unresolvable `FnDef`.
    ///
    /// `function` is the callee SSA value; `signature` is its callable Rust type.
    Indirect {
        function: ValueId,
        signature: TypeId,
    },
    /// A virtual call: `slot` is the absolute vtable slot and `receiver` is the `dyn` type
    /// dispatched on (the receiver SSA value itself is `args[0]`).
    Virtual { slot: u32, receiver: TypeId },
    /// A call the lowering emits as `__rt.<member>(...)`.
    Runtime { member: StrId, sysroot: bool },
    /// A call that lowers to nothing (`drop_in_place::<T>` for empty drop glue).
    Nop,
}

impl RCallee {
    /// Returns the indirect callee [`ValueId`] if this is [`Self::Indirect`].
    #[inline]
    pub const fn indirect_function(&self) -> Option<ValueId> {
        match *self {
            Self::Indirect { function, .. } => Some(function),
            Self::Direct { .. }
            | Self::Foreign { .. }
            | Self::Virtual { .. }
            | Self::Runtime { .. }
            | Self::Nop => None,
        }
    }

    /// Invokes `f` with any [`ValueId`] read by this callee target ([`Self::Indirect::function`]).
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        if let Self::Indirect { function, .. } = *self {
            f(function);
        }
    }

    /// Mutably visits any [`ValueId`] read by this callee target ([`Self::Indirect::function`]).
    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        if let Self::Indirect { function, .. } = self {
            f(function);
        }
    }
}

/// Call-like operations that may throw / unwind and may optionally define a result [`ValueId`]
/// (`Call`, `Intrinsic`, `Host`).
///
/// Unlike [`ThrowingOpKind`], effect-only throwing operations (`Drop` and `Assert`) do not exist
/// in this enum, making result-bearing `Drop`/`Assert` [`InvokeOp`]s unrepresentable at compile
/// time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CallLikeThrowingOpKind {
    Call {
        callee: RCallee,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
        semantic: CallSemantic,
    },
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
    },
    Host {
        payload: HostPayload,
        args: Vec<ValueId>,
    },
    NativeVec(Box<NativeVecOp>),
    SoaVec(Box<SoaVecOp>),
}

impl CallLikeThrowingOpKind {
    /// Every value this call-like throwing op reads, in operand order.
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }

    /// Invokes `f` with every [`ValueId`] operand read by this op, in operand order.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Call { callee, args, .. } => {
                callee.for_each_use(&mut f);
                args.iter().copied().for_each(f);
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                args.iter().copied().for_each(f);
            }
            Self::NativeVec(op) => op.action.for_each_use(f),
            Self::SoaVec(op) => op.action.for_each_use(f),
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this op, in operand order.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Call { callee, args, .. } => {
                callee.visit_values_mut(&mut f);
                for arg in args {
                    f(arg);
                }
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            Self::NativeVec(op) => op.action.visit_values_mut(f),
            Self::SoaVec(op) => op.action.visit_values_mut(f),
        }
    }
}

impl From<CallLikeThrowingOpKind> for ThrowingOpKind {
    #[inline]
    fn from(kind: CallLikeThrowingOpKind) -> Self {
        match kind {
            CallLikeThrowingOpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            },
            CallLikeThrowingOpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            },
            CallLikeThrowingOpKind::Host { payload, args } => Self::Host { payload, args },
            CallLikeThrowingOpKind::NativeVec(op) => Self::NativeVec(op),
            CallLikeThrowingOpKind::SoaVec(op) => Self::SoaVec(op),
        }
    }
}

impl From<CallLikeThrowingOpKind> for OpKind {
    #[inline]
    fn from(kind: CallLikeThrowingOpKind) -> Self {
        match kind {
            CallLikeThrowingOpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            },
            CallLikeThrowingOpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            },
            CallLikeThrowingOpKind::Host { payload, args } => Self::Host { payload, args },
            CallLikeThrowingOpKind::NativeVec(op) => Self::NativeVec(op),
            CallLikeThrowingOpKind::SoaVec(op) => Self::SoaVec(op),
        }
    }
}

impl TryFrom<ThrowingOpKind> for CallLikeThrowingOpKind {
    type Error = ThrowingOpKind;

    #[inline]
    fn try_from(kind: ThrowingOpKind) -> Result<Self, Self::Error> {
        match kind {
            ThrowingOpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Ok(Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            }),
            ThrowingOpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Ok(Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            }),
            ThrowingOpKind::Host { payload, args } => Ok(Self::Host { payload, args }),
            ThrowingOpKind::NativeVec(op) => Ok(Self::NativeVec(op)),
            ThrowingOpKind::SoaVec(op) => Ok(Self::SoaVec(op)),
            other @ (ThrowingOpKind::Drop { .. } | ThrowingOpKind::Assert { .. }) => Err(other),
        }
    }
}

impl TryFrom<OpKind> for CallLikeThrowingOpKind {
    type Error = OpKind;

    #[inline]
    fn try_from(kind: OpKind) -> Result<Self, Self::Error> {
        match kind {
            OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Ok(Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            }),
            OpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Ok(Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            }),
            OpKind::Host { payload, args } => Ok(Self::Host { payload, args }),
            OpKind::NativeVec(op) if op.may_unwind() => Ok(Self::NativeVec(op)),
            OpKind::SoaVec(op) if op.may_unwind() => Ok(Self::SoaVec(op)),
            other => Err(other),
        }
    }
}

/// Operations that may throw / unwind and are therefore legal inside [`super::RTerm::Invoke`].
///
/// Non-throwing operations (`Const`, `Copy`, `Binary`, `Field`, ...) do not exist in this enum,
/// making non-throwing [`super::RTerm::Invoke`] terminators unrepresentable at compile time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ThrowingOpKind {
    Call {
        callee: RCallee,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
        semantic: CallSemantic,
    },
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
    },
    Host {
        payload: HostPayload,
        args: Vec<ValueId>,
    },
    Drop {
        root: Root,
        path: Vec<Proj>,
        glue: DropGlue,
    },
    Assert {
        cond: ValueId,
        expected: bool,
        msg: RAssertMessage,
        track_caller: CallerLocation,
    },
    NativeVec(Box<NativeVecOp>),
    SoaVec(Box<SoaVecOp>),
}

impl ThrowingOpKind {
    /// Whether an op of this kind defines a value (`None` for call-like ops, `Some(false)` for
    /// `Drop` and `Assert`, fixed per action for `NativeVec`).
    #[inline]
    pub const fn produces_value(&self) -> Option<bool> {
        match self {
            Self::Call { .. } | Self::Intrinsic { .. } | Self::Host { .. } => None,
            Self::Drop { .. } | Self::Assert { .. } => Some(false),
            Self::NativeVec(op) => Some(op.action.produces_value()),
            Self::SoaVec(op) => Some(op.action.produces_value()),
        }
    }

    /// Every value this throwing op reads, in operand order.
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }

    /// Invokes `f` with every [`ValueId`] operand read by this throwing op, in operand order.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Call { callee, args, .. } => {
                callee.for_each_use(&mut f);
                args.iter().copied().for_each(f);
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                args.iter().copied().for_each(f);
            }
            Self::Drop { root, path, .. } => {
                if let Root::Value(v) = root {
                    f(*v);
                }
                for proj in path {
                    if let Proj::Index(v) = proj {
                        f(*v);
                    }
                }
            }
            Self::Assert { cond, msg, .. } => {
                f(*cond);
                msg.for_each_use(f);
            }
            Self::NativeVec(op) => op.action.for_each_use(f),
            Self::SoaVec(op) => op.action.for_each_use(f),
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this throwing op, in operand order.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Call { callee, args, .. } => {
                callee.visit_values_mut(&mut f);
                for arg in args {
                    f(arg);
                }
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            Self::Drop { root, path, .. } => {
                if let Root::Value(v) = root {
                    f(v);
                }
                for proj in path {
                    if let Proj::Index(v) = proj {
                        f(v);
                    }
                }
            }
            Self::Assert { cond, msg, .. } => {
                f(cond);
                msg.visit_values_mut(f);
            }
            Self::NativeVec(op) => op.action.visit_values_mut(f),
            Self::SoaVec(op) => op.action.visit_values_mut(f),
        }
    }

    /// Mutably visits every [`CellId`] referenced by this throwing op.
    pub fn visit_cells_mut(&mut self, mut f: impl FnMut(&mut CellId)) {
        if let Self::Drop {
            root: Root::Cell(cell),
            ..
        } = self
        {
            f(cell);
        }
    }
}

impl From<ThrowingOpKind> for OpKind {
    #[inline]
    fn from(kind: ThrowingOpKind) -> Self {
        match kind {
            ThrowingOpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            },
            ThrowingOpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            },
            ThrowingOpKind::Host { payload, args } => Self::Host { payload, args },
            ThrowingOpKind::Drop { root, path, glue } => Self::Drop { root, path, glue },
            ThrowingOpKind::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => Self::Assert {
                cond,
                expected,
                msg,
                track_caller,
            },
            ThrowingOpKind::NativeVec(op) => Self::NativeVec(op),
            ThrowingOpKind::SoaVec(op) => Self::SoaVec(op),
        }
    }
}

impl TryFrom<OpKind> for ThrowingOpKind {
    type Error = OpKind;

    #[inline]
    fn try_from(kind: OpKind) -> Result<Self, Self::Error> {
        match kind {
            OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Ok(Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            }),
            OpKind::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Ok(Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            }),
            OpKind::Host { payload, args } => Ok(Self::Host { payload, args }),
            OpKind::Drop { root, path, glue } => Ok(Self::Drop { root, path, glue }),
            OpKind::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => Ok(Self::Assert {
                cond,
                expected,
                msg,
                track_caller,
            }),
            OpKind::NativeVec(op) if op.may_unwind() => Ok(Self::NativeVec(op)),
            OpKind::SoaVec(op) if op.may_unwind() => Ok(Self::SoaVec(op)),
            other => Err(other),
        }
    }
}

/// Borrowed view of a [`ThrowingOpKind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThrowingOpRef<'a> {
    Call {
        callee: &'a RCallee,
        args: &'a [ValueId],
        track_caller: &'a CallerLocation,
        semantic: &'a CallSemantic,
    },
    Intrinsic {
        name: StrId,
        types: &'a [TypeId],
        fallback: &'a Option<DirectItemRef>,
        args: &'a [ValueId],
        track_caller: &'a CallerLocation,
    },
    Host {
        payload: &'a HostPayload,
        args: &'a [ValueId],
    },
    Drop {
        root: &'a Root,
        path: &'a [Proj],
        glue: &'a DropGlue,
    },
    Assert {
        cond: ValueId,
        expected: bool,
        msg: &'a RAssertMessage,
        track_caller: &'a CallerLocation,
    },
    NativeVec(&'a NativeVecOp),
    SoaVec(&'a SoaVecOp),
}

/// Mutable borrowed view of a [`ThrowingOpKind`]'s fields.
#[derive(Debug)]
pub enum ThrowingOpMut<'a> {
    Call {
        callee: &'a mut RCallee,
        args: &'a mut Vec<ValueId>,
        track_caller: &'a mut CallerLocation,
        semantic: &'a mut CallSemantic,
    },
    Intrinsic {
        name: &'a mut StrId,
        types: &'a mut Vec<TypeId>,
        fallback: &'a mut Option<DirectItemRef>,
        args: &'a mut Vec<ValueId>,
        track_caller: &'a mut CallerLocation,
    },
    Host {
        payload: &'a mut HostPayload,
        args: &'a mut Vec<ValueId>,
    },
    Drop {
        root: &'a mut Root,
        path: &'a mut Vec<Proj>,
        glue: &'a mut DropGlue,
    },
    Assert {
        cond: &'a mut ValueId,
        expected: &'a mut bool,
        msg: &'a mut RAssertMessage,
        track_caller: &'a mut CallerLocation,
    },
    NativeVec(&'a mut NativeVecOp),
    SoaVec(&'a mut SoaVecOp),
}

/// An unwind-protected operation embedded inside [`super::RTerm::Invoke`].
///
/// Its inner [`Op`] is private and can only be constructed through checked throwing constructors
/// ([`Self::call_like`], [`Self::drop`], [`Self::assert`], [`Self::effect`], or
/// [`Self::try_from_op`]) and mutated through invariant-preserving APIs
/// ([`Self::as_throwing_mut`], [`Self::set_call_like_kind`], [`Self::set_effect_kind`],
/// [`Self::call_like_result_mut`], [`Self::visit_values_mut`], [`Self::visit_cells_mut`]). As a
/// result:
/// - Non-throwing ops (`Const`, `Copy`, `Binary`, ...) cannot inhabit [`super::RTerm::Invoke`] at
///   compile time.
/// - `Drop` and `Assert` can never carry `result: Some(_)` at compile time.
/// - Read-only access via [`Self::as_op`] / [`Deref<Target = Op>`] remains zero-cost so
///   [`super::RBlock::all_ops`] inspects plain and invoke ops uniformly without allocation.
///
/// # Compile-time invariants
///
/// An arbitrary [`Op`] (such as `Const` or `Binary`) cannot be placed directly in
/// [`super::RTerm::Invoke`]:
///
/// ```compile_fail,E0308
/// use mires_jir_ssa::repr::{BlockTarget, Op, OpKind, RBlockId, RTerm, ValueId};
/// use mires_object::jir::origin::OriginId;
/// use mires_object::jir::semantic::ConstTree;
///
/// let non_throwing = Op::value(ValueId(0), OriginId(0), OpKind::Const(ConstTree::Unit));
/// let _ = RTerm::Invoke {
///     op: Box::new(non_throwing),
///     normal: BlockTarget::bare(RBlockId(1)),
///     unwind: BlockTarget::bare(RBlockId(2)),
/// };
/// ```
///
/// Non-throwing variants do not exist on [`ThrowingOpKind`]:
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::{InvokeOp, ThrowingOpKind, ValueId};
/// use mires_object::jir::origin::OriginId;
///
/// let _ = InvokeOp::effect(OriginId(0), ThrowingOpKind::Copy(ValueId(0)));
/// ```
///
/// `Drop` and `Assert` cannot be constructed with `result: Some(v)` via [`InvokeOp::call_like`]:
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::{CallLikeThrowingOpKind, CellId, InvokeOp, Root, ValueId};
/// use mires_object::jir::origin::OriginId;
/// use mires_object::jir::semantic::DropGlue;
///
/// let _ = InvokeOp::call_like(
///     Some(ValueId(1)),
///     OriginId(0),
///     CallLikeThrowingOpKind::Drop {
///         root: Root::Cell(CellId(0)),
///         path: Vec::new(),
///         glue: DropGlue::Dynamic,
///     },
/// );
/// ```
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::{CallLikeThrowingOpKind, InvokeOp, RAssertMessage, ValueId};
/// use mires_object::jir::origin::{CallerLocation, OriginId};
///
/// let _ = InvokeOp::call_like(
///     Some(ValueId(1)),
///     OriginId(0),
///     CallLikeThrowingOpKind::Assert {
///         cond: ValueId(0),
///         expected: true,
///         msg: RAssertMessage::NullPointer,
///         track_caller: CallerLocation::None,
///     },
/// );
/// ```
///
/// Passing a [`ThrowingOpKind`] (`Drop` or `Assert`) to [`InvokeOp::call_like`] is rejected at
/// compile time:
///
/// ```compile_fail,E0308
/// use mires_jir_ssa::repr::{CellId, InvokeOp, Root, ThrowingOpKind, ValueId};
/// use mires_object::jir::origin::OriginId;
/// use mires_object::jir::semantic::DropGlue;
///
/// let _ = InvokeOp::call_like(
///     Some(ValueId(1)),
///     OriginId(0),
///     ThrowingOpKind::Drop {
///         root: Root::Cell(CellId(0)),
///         path: Vec::new(),
///         glue: DropGlue::Dynamic,
///     },
/// );
/// ```
///
/// External code cannot forge [`InvokeOp`] by accessing its private inner field:
///
/// ```compile_fail,E0451
/// use mires_jir_ssa::repr::{InvokeOp, Op, OpKind, ValueId};
/// use mires_object::jir::origin::OriginId;
/// use mires_object::jir::semantic::ConstTree;
///
/// let op = Op::value(ValueId(0), OriginId(0), OpKind::Const(ConstTree::Unit));
/// let _ = InvokeOp { op };
/// ```
///
/// Mutating an [`InvokeOp`] cannot replace its kind with a non-throwing [`OpKind`], nor replace a
/// result-bearing invoke with `Drop`/`Assert` while retaining its result:
///
/// ```compile_fail,E0308
/// use mires_jir_ssa::repr::{InvokeOp, OpKind, ValueId};
///
/// fn corrupt(invoke: &mut InvokeOp) {
///     invoke.set_effect_kind(OpKind::Copy(ValueId(0)));
/// }
/// ```
///
/// ```compile_fail,E0308
/// use mires_jir_ssa::repr::{InvokeOp, RAssertMessage, ThrowingOpKind, ValueId};
/// use mires_object::jir::origin::CallerLocation;
///
/// fn corrupt_result_assert(invoke: &mut InvokeOp) {
///     invoke.set_call_like_kind(ThrowingOpKind::Assert {
///         cond: ValueId(0),
///         expected: true,
///         msg: RAssertMessage::NullPointer,
///         track_caller: CallerLocation::None,
///     });
/// }
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InvokeOp {
    op: Op,
}

impl InvokeOp {
    /// Constructs a call-like [`InvokeOp`] (`Call`, `Intrinsic`, or `Host`) with an optional
    /// result value.
    #[inline]
    pub fn call_like(
        result: Option<ValueId>,
        origin: OriginId,
        kind: CallLikeThrowingOpKind,
    ) -> Self {
        Self {
            op: Op {
                result,
                origin,
                kind: kind.into(),
            },
        }
    }

    /// Constructs a result-free `Drop` [`InvokeOp`].
    #[inline]
    pub fn drop(origin: OriginId, root: Root, path: Vec<Proj>, glue: DropGlue) -> Self {
        Self {
            op: Op {
                result: None,
                origin,
                kind: OpKind::Drop { root, path, glue },
            },
        }
    }

    /// Constructs a result-free `Assert` [`InvokeOp`].
    #[inline]
    pub fn assert(
        origin: OriginId,
        cond: ValueId,
        expected: bool,
        msg: RAssertMessage,
        track_caller: CallerLocation,
    ) -> Self {
        Self {
            op: Op {
                result: None,
                origin,
                kind: OpKind::Assert {
                    cond,
                    expected,
                    msg,
                    track_caller,
                },
            },
        }
    }

    /// Constructs a result-free [`InvokeOp`] from any [`ThrowingOpKind`].
    #[inline]
    pub fn effect(origin: OriginId, kind: ThrowingOpKind) -> Self {
        Self {
            op: Op {
                result: None,
                origin,
                kind: kind.into(),
            },
        }
    }

    /// Promotes a plain [`Op`] into an [`InvokeOp`] if its kind is throwing and its `result` is
    /// legal (`Drop` and `Assert` require `op.result.is_none()`), returning the original [`Op`]
    /// unchanged otherwise.
    #[inline]
    #[expect(
        clippy::result_large_err,
        reason = "TryFrom-style conversion returns the input Op on mismatch without heap allocation"
    )]
    pub fn try_from_op(op: Op) -> Result<Self, Op> {
        let valid = match &op.kind {
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. } => true,
            OpKind::Drop { .. } | OpKind::Assert { .. } => op.result.is_none(),
            OpKind::NativeVec(nv) => {
                nv.may_unwind() && (op.result.is_some() == nv.action.produces_value())
            }
            OpKind::SoaVec(soa) => {
                soa.may_unwind() && (op.result.is_some() == soa.action.produces_value())
            }
            _ => false,
        };
        if valid {
            Ok(Self { op })
        } else {
            Err(op)
        }
    }

    /// Consumes this [`InvokeOp`] into a plain [`Op`] (e.g. when pruning unwind protection).
    #[inline]
    pub fn into_op(self) -> Op {
        self.op
    }

    /// Consumes this [`InvokeOp`] into `(result, origin, ThrowingOpKind)`.
    #[inline]
    pub fn into_throwing(self) -> (Option<ValueId>, OriginId, ThrowingOpKind) {
        let kind = ThrowingOpKind::try_from(self.op.kind)
            .unwrap_or_else(|_| unreachable!("InvokeOp invariant: kind is always throwing"));
        (self.op.result, self.op.origin, kind)
    }

    /// Zero-cost read-only view as a plain [`Op`].
    #[inline]
    pub fn as_op(&self) -> &Op {
        &self.op
    }

    /// Zero-cost borrowed view restricted to the 5 throwing variants.
    #[inline]
    pub fn as_throwing(&self) -> ThrowingOpRef<'_> {
        self.op
            .kind
            .as_throwing()
            .unwrap_or_else(|| unreachable!("InvokeOp invariant: kind is always throwing"))
    }

    /// Mutable borrowed view restricted to the 5 throwing variants.
    #[inline]
    pub fn as_throwing_mut(&mut self) -> ThrowingOpMut<'_> {
        self.op
            .kind
            .as_throwing_mut()
            .unwrap_or_else(|| unreachable!("InvokeOp invariant: kind is always throwing"))
    }

    /// The defined SSA value, if any.
    #[inline]
    pub fn result(&self) -> Option<ValueId> {
        self.op.result
    }

    /// Mutable reference to the defined SSA value, if one is present (for SSA renumbering).
    #[inline]
    pub fn result_mut(&mut self) -> Option<&mut ValueId> {
        self.op.result.as_mut()
    }

    /// Mutable access to `result: Option<ValueId>` when this invoke op is call-like (`Call`,
    /// `Intrinsic`, or `Host`), returning `None` for `Drop` and `Assert`.
    #[inline]
    pub fn call_like_result_mut(&mut self) -> Option<&mut Option<ValueId>> {
        self.op
            .kind
            .is_call_like_throwing()
            .then_some(&mut self.op.result)
    }

    /// The diagnostic origin of this operation.
    #[inline]
    pub fn origin(&self) -> OriginId {
        self.op.origin
    }

    /// Mutable reference to the diagnostic origin of this operation.
    #[inline]
    pub fn origin_mut(&mut self) -> &mut OriginId {
        &mut self.op.origin
    }

    /// Replaces this invoke op's kind with a call-like throwing op (`Call`, `Intrinsic`, or
    /// `Host`), preserving any existing `result`.
    #[inline]
    pub fn set_call_like_kind(&mut self, kind: CallLikeThrowingOpKind) {
        self.op.kind = kind.into();
    }

    /// Replaces this invoke op's kind with any [`ThrowingOpKind`] and clears `result` to `None`,
    /// preserving the invariant that `Drop` and `Assert` never carry a result.
    #[inline]
    pub fn set_effect_kind(&mut self, kind: ThrowingOpKind) {
        self.op.result = None;
        self.op.kind = kind.into();
    }

    /// Every value this invoke op reads, in operand order.
    #[inline]
    pub fn uses(&self) -> Vec<ValueId> {
        self.op.kind.uses()
    }

    /// Invokes `f` with every [`ValueId`] operand read by this invoke op, in operand order.
    #[inline]
    pub fn for_each_use(&self, f: impl FnMut(ValueId)) {
        self.op.kind.for_each_use(f);
    }

    /// Mutably visits every [`ValueId`] operand read by this invoke op, in operand order.
    #[inline]
    pub fn visit_values_mut(&mut self, f: impl FnMut(&mut ValueId)) {
        self.op.kind.visit_values_mut(f);
    }

    /// Mutably visits every [`CellId`] referenced by this invoke op.
    #[inline]
    pub fn visit_cells_mut(&mut self, f: impl FnMut(&mut CellId)) {
        self.op.kind.visit_cells_mut(f);
    }
}

impl Deref for InvokeOp {
    type Target = Op;

    #[inline]
    fn deref(&self) -> &Op {
        &self.op
    }
}

impl AsRef<Op> for InvokeOp {
    #[inline]
    fn as_ref(&self) -> &Op {
        &self.op
    }
}

impl From<InvokeOp> for Op {
    #[inline]
    fn from(invoke: InvokeOp) -> Self {
        invoke.op
    }
}

impl TryFrom<Op> for InvokeOp {
    type Error = Op;

    #[inline]
    fn try_from(op: Op) -> Result<Self, Self::Error> {
        Self::try_from_op(op)
    }
}

/// One operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Op {
    /// The value defined, for an op that produces one. Which kinds do is fixed by
    /// [`OpKind::produces_value`]; the verifier checks the agreement.
    pub result: Option<ValueId>,
    pub origin: OriginId,
    pub kind: OpKind,
}

impl Op {
    /// Constructs an operation with an optional result.
    #[inline]
    pub const fn new(result: Option<ValueId>, origin: OriginId, kind: OpKind) -> Self {
        Self {
            result,
            origin,
            kind,
        }
    }

    /// Constructs an operation that defines `result`.
    #[inline]
    pub const fn value(result: ValueId, origin: OriginId, kind: OpKind) -> Self {
        Self {
            result: Some(result),
            origin,
            kind,
        }
    }

    /// Constructs an operation that defines no value.
    #[inline]
    pub const fn effect(origin: OriginId, kind: OpKind) -> Self {
        Self {
            result: None,
            origin,
            kind,
        }
    }

    /// Promotes this operation into an [`InvokeOp`] if its kind is throwing.
    #[inline]
    #[expect(
        clippy::result_large_err,
        reason = "TryFrom-style conversion returns self on mismatch without heap allocation"
    )]
    pub fn try_into_invoke(self) -> Result<InvokeOp, Self> {
        InvokeOp::try_from_op(self)
    }
}

/// The operations. See the module documentation for the value semantics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OpKind {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A constant at the result's type: a scalar, a string, an aggregate tree, or a global
    /// reference. `ConstTree::Unit` at an aggregate type is that type's zero-sized value.
    Const(ConstTree),
    /// A value duplicate (clones when the type `needs_clone`; no-op for primitives).
    Copy(ValueId),
    /// A rename that ends the operand's live range: the operand is dead after this op.
    Move(ValueId),
    /// A fresh aggregate of type `ty`: struct, tuple, array, closure environment, or the enum
    /// variant `variant` (`0` for a non-enum). `active_field` is the field a union aggregate
    /// initializes; `fields` are the field values in declaration order (one for a union).
    Aggregate {
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: Vec<ValueId>,
    },
    /// An array of `count` copies of `v`.
    Repeat { v: ValueId, count: u64 },
    /// Reads field `field` of `base`, downcast to `variant` first when `Some`. Result type is
    /// the field's type; the JavaScript key is `TypeTable::field(base_ty, variant, field)`.
    Field {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    },
    /// Writes `v` into field `field` of `base`'s storage, downcast to `variant` first when
    /// `Some`. `base` is a value, not a pointer; to write through a pointer, `Deref`-free code
    /// uses `StoreThrough` with a `BorrowView` path instead.
    SetField {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        v: ValueId,
    },
    /// The logical discriminant of `base` at the result's integer type.
    Discriminant(ValueId),
    /// Sets the active variant of `base`'s storage, keeping the fields already written.
    SetDiscriminant { base: ValueId, variant: u32 },
    /// Brings `cell` into existence, uninitialized. Executing it again gives the cell fresh
    /// storage; every load, store, or borrow of the cell must be dominated by an alloc.
    CellAlloc(CellId),
    /// Reads the cell's whole value.
    CellLoad(CellId),
    /// Overwrites the cell's whole value.
    CellStore { cell: CellId, v: ValueId },
    /// A reference to the place `root` then `path`. Result type is the reference type; the
    /// baseline lowering picks the [`mires_object::jir::types::PointerForm`] from it.
    BorrowView {
        root: Root,
        path: Vec<Proj>,
        mutable: bool,
    },
    /// A raw pointer to the place `root` then `path`.
    RawView {
        root: Root,
        path: Vec<Proj>,
        mutable: bool,
    },
    /// A slice pointer over `len` elements starting where `ptr` points (a pointer to an element,
    /// to an array, or another slice pointer). Result type is the slice reference or raw pointer
    /// type; from a slice pointer this re-lengthens it (`from_raw_parts` after `RawParts`).
    SliceView { ptr: ValueId, len: ValueId },
    /// Reads the value `ptr` points at.
    Deref(ValueId),
    /// Writes `v` where `ptr` points.
    StoreThrough { ptr: ValueId, v: ValueId },
    /// `l op r` at operand type `ty` (the type of `l`; `r` differs only for shifts and `Offset`).
    /// The result type is the op's: `bool` for comparisons, `Ordering` for `Cmp`, `(ty, bool)`
    /// for the `WithOverflow` ops, `ty` otherwise.
    Binary {
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    },
    /// `op v` at operand type `ty`.
    Unary { op: UnaryOp, v: ValueId, ty: TypeId },
    /// `v as to`, `v` being of type `from`. A pointer coercion is told apart by its two types
    /// (array pointer to slice pointer, concrete pointer to `dyn` pointer, closure to `fn`).
    Cast {
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    },
    /// A call. For [`RCallee::Indirect`], the callee function pointer operand lives inside the
    /// `callee` variant itself. `result` is `None` when the callee returns `()`, never, or the
    /// result is unused. Exceptions propagate unless this op is embedded inside
    /// [`super::RTerm::Invoke::op`].
    Call {
        callee: RCallee,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
        semantic: CallSemantic,
    },
    /// A compiler intrinsic by name with its type arguments and, when it has one, the MIR body
    /// the lowering falls back to.
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
    },
    /// A host operation with no Rust callee. Invoke/construct markers consume a proven private
    /// fixed array as their last argument, rather than the Rust slice a `Call` consumes.
    /// Other host families remain calls until their payload-only contract is supported.
    Host {
        payload: HostPayload,
        args: Vec<ValueId>,
    },
    /// Runs the drop glue of the place `root` then `path`.
    Drop {
        root: Root,
        path: Vec<Proj>,
        glue: DropGlue,
    },
    /// Panics with `msg` unless `cond == expected`.
    Assert {
        cond: ValueId,
        expected: bool,
        msg: RAssertMessage,
        track_caller: CallerLocation,
    },
    /// Reads spill register `slot` (preferred name `$r{slot}`, allocated unique by the plan):
    /// the extra out-parameter of a flat direct call (`mires_link::plan::abi_flat`). Registers
    /// are one-based ([`SpillSlot`]) and module-scope `let`s, so a read is only meaningful between
    /// the call that wrote it and the next call that may write it — which is what the `Read` purity
    /// in `lower::fuse::op_purity` says.
    SpillRead(SpillSlot),
    /// Writes spill register `index` (preferred name `$r{index}`): how a flat callee returns its
    /// out-fields beyond the first, which the primary return carries.
    SpillWrite { index: SpillSlot, v: ValueId },
    /// First-class typed SSA operation on a committed native collection (`HashMap`, `HashSet`,
    /// `BTreeMap`, `HostHashMap`, Tier-1 flat TypedArray table or Tier-2 JS `Map`/`Set`).
    ///
    /// Lowered to physical JS collection ops in Phase C against final `HeapPlan` and `StrWireRepr`,
    /// allowing Phase O (`inline`, `effects`, `prune_invoke`, `dce`) and Phase C (`partial_escape`,
    /// `gvn`, `licm`, `dce`) to optimize across collection boundaries without opaque JS AST blobs.
    NativeMap(Box<NativeMapOp>),
    /// Checks whether a `dyn` fat pointer's vtable (`$m`) equals the vtable symbol `vtable`
    /// (`fat.$m === <vtable>`). Pure, non-throwing, produces `bool`.
    VtableEq { fat: ValueId, vtable: StrId },
    /// First-class typed SSA operation on a committed native reference-counted handle (`Rc<T>`,
    /// `Arc<T>`, or `Weak<T>`).
    ///
    /// Requires [`super::Carrier::NativeRc`] in the function's [`super::CarrierPolicy`] (handles
    /// themselves remain `Carrier::Baseline`). Lowered to physical JS operations in Phase C
    /// against final `HeapPlan` and `StrWireRepr`.
    NativeRc(Box<NativeRcOp>),
    /// First-class typed SSA operation on a committed universal flat `Vec<T, Global>`.
    ///
    /// Requires [`super::Carrier::NativeVec`] in the function's [`super::CarrierPolicy`] (handles
    /// themselves remain `Carrier::Baseline`). Unwinding operations also inhabit
    /// [`CallLikeThrowingOpKind::NativeVec`] / [`ThrowingOpKind::NativeVec`] inside
    /// [`super::RTerm::Invoke`].
    NativeVec(Box<NativeVecOp>),
    /// First-class typed SSA operation on a committed Structure-of-Arrays (SoA) `Vec<T, Global>`,
    /// SoA slice, or SoA element pointer.
    ///
    /// Requires [`super::Carrier::SoaVec`] in the function's [`super::CarrierPolicy`] (handles
    /// themselves remain `Carrier::Baseline`). Unwinding operations also inhabit
    /// [`CallLikeThrowingOpKind::SoaVec`] / [`ThrowingOpKind::SoaVec`] inside
    /// [`super::RTerm::Invoke`].
    SoaVec(Box<SoaVecOp>),
}

impl OpKind {
    /// Whether this operation kind is a call-like throwing op (`Call`, `Intrinsic`, `Host`, or an
    /// unwinding `NativeVec`) that may optionally produce a result value.
    #[inline]
    pub const fn is_call_like_throwing(&self) -> bool {
        match self {
            Self::Call { .. } | Self::Intrinsic { .. } | Self::Host { .. } => true,
            Self::NativeVec(op) => op.may_unwind(),
            Self::SoaVec(op) => op.may_unwind(),
            _ => false,
        }
    }

    /// Whether this operation kind may throw / unwind and is therefore legal inside
    /// [`super::RTerm::Invoke`].
    #[inline]
    pub const fn is_throwing(&self) -> bool {
        match self {
            Self::Call { .. }
            | Self::Intrinsic { .. }
            | Self::Host { .. }
            | Self::Drop { .. }
            | Self::Assert { .. } => true,
            Self::NativeVec(op) => op.may_unwind(),
            Self::SoaVec(op) => op.may_unwind(),
            _ => false,
        }
    }

    /// Borrows this operation kind as a [`ThrowingOpRef`] if it is a throwing kind.
    #[inline]
    pub fn as_throwing(&self) -> Option<ThrowingOpRef<'_>> {
        match self {
            Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Some(ThrowingOpRef::Call {
                callee,
                args,
                track_caller,
                semantic,
            }),
            Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Some(ThrowingOpRef::Intrinsic {
                name: *name,
                types,
                fallback,
                args,
                track_caller,
            }),
            Self::Host { payload, args } => Some(ThrowingOpRef::Host { payload, args }),
            Self::Drop { root, path, glue } => Some(ThrowingOpRef::Drop { root, path, glue }),
            Self::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => Some(ThrowingOpRef::Assert {
                cond: *cond,
                expected: *expected,
                msg,
                track_caller,
            }),
            Self::NativeVec(op) if op.may_unwind() => Some(ThrowingOpRef::NativeVec(op)),
            Self::SoaVec(op) if op.may_unwind() => Some(ThrowingOpRef::SoaVec(op)),
            _ => None,
        }
    }

    /// Mutably borrows this operation kind as a [`ThrowingOpMut`] if it is a throwing kind.
    #[inline]
    pub fn as_throwing_mut(&mut self) -> Option<ThrowingOpMut<'_>> {
        match self {
            Self::Call {
                callee,
                args,
                track_caller,
                semantic,
            } => Some(ThrowingOpMut::Call {
                callee,
                args,
                track_caller,
                semantic,
            }),
            Self::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            } => Some(ThrowingOpMut::Intrinsic {
                name,
                types,
                fallback,
                args,
                track_caller,
            }),
            Self::Host { payload, args } => Some(ThrowingOpMut::Host { payload, args }),
            Self::Drop { root, path, glue } => Some(ThrowingOpMut::Drop { root, path, glue }),
            Self::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => Some(ThrowingOpMut::Assert {
                cond,
                expected,
                msg,
                track_caller,
            }),
            Self::NativeVec(op) if op.may_unwind() => Some(ThrowingOpMut::NativeVec(op)),
            Self::SoaVec(op) if op.may_unwind() => Some(ThrowingOpMut::SoaVec(op)),
            _ => None,
        }
    }

    /// Attempts to convert this operation kind into a [`ThrowingOpKind`].
    #[inline]
    #[expect(
        clippy::result_large_err,
        reason = "TryFrom-style conversion returns self on mismatch without heap allocation"
    )]
    pub fn try_into_throwing(self) -> Result<ThrowingOpKind, Self> {
        ThrowingOpKind::try_from(self)
    }

    /// Whether an op of this kind defines a value.
    ///
    /// `Call` and `Intrinsic` may or may not (`result` decides); everything else is fixed.
    pub fn produces_value(&self) -> Option<bool> {
        Some(match self {
            Self::Const(_)
            | Self::Copy(_)
            | Self::Move(_)
            | Self::Aggregate { .. }
            | Self::Repeat { .. }
            | Self::Field { .. }
            | Self::Discriminant(_)
            | Self::CellLoad(_)
            | Self::BorrowView { .. }
            | Self::RawView { .. }
            | Self::SliceView { .. }
            | Self::Deref(_)
            | Self::Binary { .. }
            | Self::Unary { .. }
            | Self::Cast { .. }
            | Self::SpillRead(_)
            | Self::VtableEq { .. } => true,
            Self::SetField { .. }
            | Self::SetDiscriminant { .. }
            | Self::CellAlloc(_)
            | Self::CellStore { .. }
            | Self::StoreThrough { .. }
            | Self::Drop { .. }
            | Self::Assert { .. }
            | Self::SpillWrite { .. } => false,
            Self::Call { .. } | Self::Intrinsic { .. } | Self::Host { .. } => return None,
            Self::NativeMap(op) => return op.action.produces_value(),
            Self::NativeRc(op) => return op.action.produces_value(),
            Self::NativeVec(op) => op.action.produces_value(),
            Self::SoaVec(op) => op.action.produces_value(),
        })
    }

    /// Every value this op reads, in operand order.
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }

    /// The value this op moves out of, if it is a `Move`.
    #[inline]
    pub fn moved(&self) -> Option<ValueId> {
        match self {
            Self::Move(v) => Some(*v),
            _ => None,
        }
    }

    /// Invokes `f` with every [`ValueId`] operand read by this op, in operand order.
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Const(_) | Self::CellAlloc(_) | Self::CellLoad(_) | Self::SpillRead(_) => {}
            Self::Copy(v)
            | Self::Move(v)
            | Self::Repeat { v, .. }
            | Self::Field { base: v, .. }
            | Self::Discriminant(v)
            | Self::SetDiscriminant { base: v, .. }
            | Self::CellStore { v, .. }
            | Self::Deref(v)
            | Self::Unary { v, .. }
            | Self::Cast { v, .. }
            | Self::SpillWrite { v, .. }
            | Self::VtableEq { fat: v, .. } => f(*v),
            Self::Aggregate { fields, .. } => fields.iter().copied().for_each(f),
            Self::SetField { base, v, .. } => {
                f(*base);
                f(*v);
            }
            Self::BorrowView { root, path, .. }
            | Self::RawView { root, path, .. }
            | Self::Drop { root, path, .. } => {
                if let Root::Value(v) = root {
                    f(*v);
                }
                for proj in path {
                    if let Proj::Index(v) = proj {
                        f(*v);
                    }
                }
            }
            Self::SliceView { ptr, len } => {
                f(*ptr);
                f(*len);
            }
            Self::StoreThrough { ptr, v } => {
                f(*ptr);
                f(*v);
            }
            Self::Binary { l, r, .. } => {
                f(*l);
                f(*r);
            }
            Self::Call { callee, args, .. } => {
                callee.for_each_use(&mut f);
                args.iter().copied().for_each(f);
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                args.iter().copied().for_each(f)
            }
            Self::Assert { cond, msg, .. } => {
                f(*cond);
                msg.for_each_use(f);
            }
            Self::NativeMap(op) => op.action.for_each_use(f),
            Self::NativeRc(op) => op.action.for_each_use(f),
            Self::NativeVec(op) => op.action.for_each_use(f),
            Self::SoaVec(op) => op.action.for_each_use(f),
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this op, in operand order.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Const(_) | Self::CellAlloc(_) | Self::CellLoad(_) | Self::SpillRead(_) => {}
            Self::Copy(v)
            | Self::Move(v)
            | Self::Repeat { v, .. }
            | Self::Field { base: v, .. }
            | Self::Discriminant(v)
            | Self::SetDiscriminant { base: v, .. }
            | Self::CellStore { v, .. }
            | Self::Deref(v)
            | Self::Unary { v, .. }
            | Self::Cast { v, .. }
            | Self::SpillWrite { v, .. }
            | Self::VtableEq { fat: v, .. } => f(v),
            Self::Aggregate { fields, .. } => {
                for field in fields {
                    f(field);
                }
            }
            Self::SetField { base, v, .. } => {
                f(base);
                f(v);
            }
            Self::BorrowView { root, path, .. }
            | Self::RawView { root, path, .. }
            | Self::Drop { root, path, .. } => {
                if let Root::Value(v) = root {
                    f(v);
                }
                for proj in path {
                    if let Proj::Index(v) = proj {
                        f(v);
                    }
                }
            }
            Self::SliceView { ptr, len } => {
                f(ptr);
                f(len);
            }
            Self::StoreThrough { ptr, v } => {
                f(ptr);
                f(v);
            }
            Self::Binary { l, r, .. } => {
                f(l);
                f(r);
            }
            Self::Call { callee, args, .. } => {
                callee.visit_values_mut(&mut f);
                for arg in args {
                    f(arg);
                }
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            Self::Assert { cond, msg, .. } => {
                f(cond);
                msg.visit_values_mut(f);
            }
            Self::NativeMap(op) => op.action.visit_values_mut(f),
            Self::NativeRc(op) => op.action.visit_values_mut(f),
            Self::NativeVec(op) => op.action.visit_values_mut(f),
            Self::SoaVec(op) => op.action.visit_values_mut(f),
        }
    }

    /// Mutably visits every [`CellId`] referenced by this op.
    pub fn visit_cells_mut(&mut self, mut f: impl FnMut(&mut CellId)) {
        match self {
            Self::CellAlloc(cell)
            | Self::CellLoad(cell)
            | Self::CellStore { cell, .. }
            | Self::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | Self::RawView {
                root: Root::Cell(cell),
                ..
            }
            | Self::Drop {
                root: Root::Cell(cell),
                ..
            } => f(cell),
            _ => {}
        }
    }
}

/// The base of a borrowed, raw-viewed, or dropped place.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Root {
    /// The storage of an SSA value. With an empty path the value's type must be indirect (an
    /// aggregate: something with storage to point at); a reference to a primitive needs a cell.
    Value(ValueId),
    Cell(CellId),
}

/// One step of a place path. Mirrors [`mires_object::jir::semantic::Projection`] with the index operand an
/// SSA value and the binder casts (which change no storage) left out.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Proj {
    Deref,
    /// Field `field` of the current place; `ty` is the field's type.
    Field {
        field: u32,
        ty: TypeId,
    },
    /// Element `v` (a `usize` value) of an array or slice.
    Index(ValueId),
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
        variant: u32,
    },
}

/// [`mires_object::jir::semantic::AssertMessage`] specialized to SSA [`ValueId`] operands.
pub type RAssertMessage = AssertMessage<ValueId>;
