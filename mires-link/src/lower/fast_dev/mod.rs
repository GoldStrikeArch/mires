//! Stream eligible unoptimized functions directly from JIR-S. Declining this shortcut
//! hands the body to full JIR-R lowering. Witness replay and lane telemetry require
//! that full path from the start.

mod cfg;
mod expr;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::sync::Arc;

use mires_jsast::jsast::{Loc, Mapping};
use mires_jsast::sourcemap::item_map;
use mires_object::ident::{
    is_plain_ident, is_reserved, sanitize_ident, write_js_string, write_utf16_js_string,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemMap, JsName, LinkItem, Zombie};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, Origin, OriginTable, SourceFact};
use mires_object::jir::semantic::{
    AggregateKind, AssertMessage, BinaryOp, BodySemantic, Call, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, LocalId, LocalRole, Operand, OperandKind, Place,
    Projection, Rvalue, StandardOperation, StatementKind, TerminateReason, Terminator, UnaryOp,
    Unwind,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntRepr, IntWidth,
    NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId, TypeKind, TypeTable, VariantIdx,
    WireEnumRepr,
};
use mires_object::opts::{EcmaTarget, Opts};

use crate::link::SHIM_NAMESPACE;
use crate::lower::js::emit::names_lang_fn;
use crate::lower::js::host::{self, DropGlueIndex, ItemIndex};
use crate::lower::js::value;
use crate::ptr::PtrProp;
use crate::rt_helper::ShimHelper;

const MAX_TYPE_DEPTH: usize = 64;
const MAX_CONST_DEPTH: usize = 64;
const MAX_CLONE_DEPTH: usize = 32;
const MAX_CLONE_VARIANTS: usize = 8;

/// Inputs required to attempt fast direct `dev` JavaScript emission for one JIR-S function.
pub(crate) struct FastDevInput<'a> {
    pub(crate) name: &'a JsName,
    pub(crate) body: &'a FnBody,
    pub(crate) interns: &'a Interns,
    pub(crate) origins: Option<&'a OriginTable>,
    pub(crate) table: &'a TypeTable,
    pub(crate) items: &'a ItemIndex,
    #[expect(
        dead_code,
        reason = "carried on FastDevInput for driver.rs LowerInput parity and future drop-glue extensions"
    )]
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) opts: &'a Opts,
    pub(crate) str_repr: crate::lower::StrWireRepr,
    pub(crate) track_panic_unwind: bool,
    pub(crate) link_table: &'a BTreeMap<JsName, LinkItem>,
}

/// Emitted JavaScript declaration and linker metadata produced by [`try_lower_fn`].
pub(crate) struct FastDevItem {
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) zombies: Vec<Zombie>,
    pub(crate) bigints: BTreeSet<String>,
}

/// Result of attempting fast direct `dev` emission.
pub(crate) enum FastDevOutcome {
    Emitted(FastDevItem),
    Fallback,
}

/// BigInt literal emission policy derived once from [`EcmaTarget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BigIntLits {
    /// ES2020+ target: native `0n`, `1n`, `-42n` literal syntax is valid.
    Native,
    /// ES2018 target: native `...n` literals are forbidden (requires `BigInt("...")` / hoisted
    /// constants in full SSA lowering; `fast_dev` declines 64-bit integer types and fails closed
    /// on any BigInt literal formatting request).
    HelperCall,
}

impl BigIntLits {
    #[inline]
    pub(super) const fn from_target(target: EcmaTarget) -> Self {
        if target.supports_bigint_literals() {
            Self::Native
        } else {
            Self::HelperCall
        }
    }

    #[inline]
    pub(super) const fn is_native(self) -> bool {
        matches!(self, Self::Native)
    }

    /// Formats a signed or unsigned BigInt literal, returning `None` (failing closed) under
    /// [`Self::HelperCall`].
    pub(super) fn format_signed(self, value: i128) -> Option<String> {
        match self {
            Self::Native => Some(format!("{value}n")),
            Self::HelperCall => None,
        }
    }

    /// Formats a 64-bit raw bit pattern as a BigInt literal, returning `None` (failing closed)
    /// under [`Self::HelperCall`].
    pub(super) fn format_bits(self, signed: bool, bits: u32, raw: u128) -> Option<String> {
        match self {
            Self::Native => Some(if signed {
                format!("{}n", value::resign(true, bits, raw))
            } else {
                format!("{raw}n")
            }),
            Self::HelperCall => None,
        }
    }
}

/// Typed Display wrapper spelling `<SHIM_NAMESPACE>.<helper>` (e.g. `__rt.read_byte`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RtFn(pub(super) ShimHelper);

impl fmt::Display for RtFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(SHIM_NAMESPACE)?;
        f.write_str(".")?;
        f.write_str(self.0.js_name())
    }
}

/// Typed Display wrapper spelling `<base>.<prop>` (e.g. `p.$b`, `r.$m`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PtrMember<'a>(pub(super) &'a str, pub(super) PtrProp);

impl fmt::Display for PtrMember<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)?;
        f.write_str(".")?;
        f.write_str(self.1.as_str())
    }
}

/// Typed Display wrapper spelling `<ptr>.$b[<ptr>.$o]` via [`PtrProp::Buf`] and [`PtrProp::Off`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PtrSlotElem<'a>(pub(super) &'a str);

impl fmt::Display for PtrSlotElem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}[{}]",
            PtrMember(self.0, PtrProp::Buf),
            PtrMember(self.0, PtrProp::Off)
        )
    }
}

/// Formats `{ $b: <buf>, $o: <off> }` using canonical [`PtrProp`] names.
pub(super) fn format_slot(buf: impl fmt::Display, off: impl fmt::Display) -> String {
    format!("{{ {}: {buf}, {}: {off} }}", PtrProp::Buf, PtrProp::Off)
}

/// Formats `{ $b: <buf>, $o: <off>, $l: <len> }` using canonical [`PtrProp`] names.
pub(super) fn format_fat_slice(
    buf: impl fmt::Display,
    off: impl fmt::Display,
    len: impl fmt::Display,
) -> String {
    format!(
        "{{ {}: {buf}, {}: {off}, {}: {len} }}",
        PtrProp::Buf,
        PtrProp::Off,
        PtrProp::Len
    )
}

mod screened {
    use super::{Analysis, BigIntLits, FastDevInput};

    /// Proof token witnessing that `input.body` passed every `fast_dev` eligibility and
    /// soundness check (unoptimized `fast_dev` opts, reachable CFG, supported types/ops/casts/calls,
    /// local boxing/container soundness, and collision-free local names).
    ///
    /// Fields are private to this submodule so emission (`emit_function`, `Emitter`, `cfg`, `expr`)
    /// can only run on bodies constructed through [`Self::screen`].
    pub(super) struct ScreenedBody<'a> {
        input: &'a FastDevInput<'a>,
        analysis: Analysis,
        bigint_lits: BigIntLits,
    }

    impl<'a> ScreenedBody<'a> {
        /// Screens `input` and constructs a proof token iff `fast_dev` may emit it directly.
        pub(super) fn screen(input: &'a FastDevInput<'a>) -> Option<Self> {
            if input.opts.is_optimized()
                || !input.opts.fast_dev()
                || crate::env::read_bool_knob(crate::env::EnvKnob::FastDev) == Some(false)
                || crate::opt::emi::enabled()
                || !crate::opt::bisect::enabled("fast_dev", input.name.as_str())
                || input.str_repr.is_host_utf16()
            {
                return None;
            }
            let bigint_lits = BigIntLits::from_target(input.opts.ecma_target());
            let analysis = super::analyze_and_screen(input, bigint_lits)?;
            Some(Self {
                input,
                analysis,
                bigint_lits,
            })
        }

        #[inline]
        pub(super) fn input(&self) -> &'a FastDevInput<'a> {
            self.input
        }

        #[inline]
        pub(super) fn analysis(&self) -> &Analysis {
            &self.analysis
        }

        #[inline]
        pub(super) fn bigint_lits(&self) -> BigIntLits {
            self.bigint_lits
        }
    }
}

use screened::ScreenedBody;

/// Attempts direct JIR-S → JavaScript emission for an unoptimized `dev` function.
///
/// Returns [`FastDevOutcome::Fallback`] on any construct that requires the full JIR-R pipeline.
pub(crate) fn try_lower_fn(input: &FastDevInput<'_>) -> FastDevOutcome {
    let Some(screened) = ScreenedBody::screen(input) else {
        return FastDevOutcome::Fallback;
    };
    match emit_function(&screened) {
        Some(item) => FastDevOutcome::Emitted(item),
        None => FastDevOutcome::Fallback,
    }
}

/// Resolved field keys of `core::panic::Location` when unambiguous in `TypeTable`.
#[derive(Clone, Debug)]
pub(super) struct LocationKeys {
    pub(super) file_key: String,
    pub(super) file_is_mut_str: bool,
    pub(super) line_key: String,
    pub(super) col_key: String,
}

/// How a `#[track_caller]` location argument is emitted at an `Assert` or `Call` site.
#[derive(Clone, Debug)]
pub(super) enum LocArg {
    /// Forward the enclosing `#[track_caller]` function's `$loc` parameter.
    Forward,
    /// Emit a concrete `core::panic::Location` constant (or hoisted `loc$h*` reference).
    Site(SourceFact),
}

/// How an `Assert` terminator emits its failure branch.
#[derive(Clone, Debug)]
pub(super) enum AssertPlan {
    /// No panic lang item in `summary.deps`: emit `__rt.js_abort(<msg>)`.
    Abort(&'static str),
    /// Resolved unique panic lang item + trailing `Location` argument.
    LangCall { panic_fn: JsName, loc: LocArg },
}

/// Range struct shape decomposed for `StrGet` / `StrIndex` under [`StrWireRepr::Bytes`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StrRangeKind {
    Full,
    Bounds,
    From,
    To,
}

/// Resolved `Option<T>` wire-tag metadata (`None` / `Some(field_key)`).
#[derive(Clone, Debug)]
pub(super) struct OptionVariants {
    pub(super) none_idx: VariantIdx,
    pub(super) some_idx: VariantIdx,
    pub(super) some_field_key: String,
}

/// Pre-screened direct byte-string lowering plan for `StandardOperation::is_str()` calls under
/// [`StrWireRepr::Bytes`], matching `lower/js/call/str_ops/bstr_ops.rs` in unoptimized `dev` mode.
#[derive(Clone, Debug)]
pub(super) enum BstrCallPlan {
    Len,
    ByteAt,
    SliceUnchecked,
    Eq,
    Helper1(ShimHelper),
    Helper2(ShimHelper),
    SearchBool {
        method: &'static str,
        pat_is_char: bool,
    },
    Find {
        method: &'static str,
        pat_is_char: bool,
        option: OptionVariants,
    },
    Cmp,
    PartialCmp {
        option: OptionVariants,
        ordering_ty: TypeId,
    },
    Strip {
        is_prefix: bool,
        pat_is_char: bool,
        option: OptionVariants,
    },
    SplitOnce {
        method: &'static str,
        pat_is_char: bool,
        option: OptionVariants,
    },
    Get {
        range: StrRangeKind,
        option: OptionVariants,
    },
    Index {
        range: StrRangeKind,
    },
}

/// Classified floating-point intrinsic shared by screening (`mod.rs`) and emission (`cfg.rs`).
#[derive(Clone, Copy, Debug)]
pub(super) enum FloatIntrinsic {
    UnaryMath {
        method: &'static str,
        exact: bool,
        bits: u32,
    },
    Exp2 {
        bits: u32,
    },
    Round {
        bits: u32,
    },
    BinaryMath {
        method: &'static str,
        bits: u32,
    },
    MinMaxNumberNsz {
        is_min: bool,
        bits: u32,
    },
    Fma {
        bits: u32,
    },
    FastBinOp(&'static str),
}

/// Maps sysroot `__mires_math_*` runtime names to their ES6 `Math.<method>` name and arity,
/// matching `lower/js/intrinsics/math.rs::try_lower_math_runtime_call` 1:1.
pub(super) fn math_runtime_method(name: &str) -> Option<(&'static str, usize)> {
    Some(match name {
        "__mires_math_tan" => ("tan", 1),
        "__mires_math_atan" => ("atan", 1),
        "__mires_math_atan2" => ("atan2", 2),
        "__mires_math_asin" => ("asin", 1),
        "__mires_math_acos" => ("acos", 1),
        "__mires_math_sinh" => ("sinh", 1),
        "__mires_math_cosh" => ("cosh", 1),
        "__mires_math_tanh" => ("tanh", 1),
        "__mires_math_asinh" => ("asinh", 1),
        "__mires_math_acosh" => ("acosh", 1),
        "__mires_math_atanh" => ("atanh", 1),
        "__mires_math_cbrt" => ("cbrt", 1),
        "__mires_math_expm1" => ("expm1", 1),
        "__mires_math_log1p" => ("log1p", 1),
        "__mires_math_hypot" => ("hypot", 2),
        _ => return None,
    })
}

/// Classifies pure floating-point intrinsics supported directly by `fast_dev`.
pub(super) fn classify_float_intrinsic(name: &str) -> Option<FloatIntrinsic> {
    match name {
        "fadd_fast" | "fadd_algebraic" => return Some(FloatIntrinsic::FastBinOp("+")),
        "fsub_fast" | "fsub_algebraic" => return Some(FloatIntrinsic::FastBinOp("-")),
        "fmul_fast" | "fmul_algebraic" => return Some(FloatIntrinsic::FastBinOp("*")),
        "fdiv_fast" | "fdiv_algebraic" => return Some(FloatIntrinsic::FastBinOp("/")),
        "frem_fast" | "frem_algebraic" => return Some(FloatIntrinsic::FastBinOp("%")),
        _ => {}
    }
    let (base, bits) = if let Some(b) = name.strip_suffix("f32") {
        (b, 32u32)
    } else {
        let b = name.strip_suffix("f64")?;
        (b, 64u32)
    };
    Some(match base {
        "fabs" => FloatIntrinsic::UnaryMath {
            method: "abs",
            exact: true,
            bits,
        },
        "floor" => FloatIntrinsic::UnaryMath {
            method: "floor",
            exact: true,
            bits,
        },
        "ceil" => FloatIntrinsic::UnaryMath {
            method: "ceil",
            exact: true,
            bits,
        },
        "trunc" => FloatIntrinsic::UnaryMath {
            method: "trunc",
            exact: true,
            bits,
        },
        "sqrt" => FloatIntrinsic::UnaryMath {
            method: "sqrt",
            exact: false,
            bits,
        },
        "sin" => FloatIntrinsic::UnaryMath {
            method: "sin",
            exact: false,
            bits,
        },
        "cos" => FloatIntrinsic::UnaryMath {
            method: "cos",
            exact: false,
            bits,
        },
        "exp" => FloatIntrinsic::UnaryMath {
            method: "exp",
            exact: false,
            bits,
        },
        "log" => FloatIntrinsic::UnaryMath {
            method: "log",
            exact: false,
            bits,
        },
        "log2" => FloatIntrinsic::UnaryMath {
            method: "log2",
            exact: false,
            bits,
        },
        "log10" => FloatIntrinsic::UnaryMath {
            method: "log10",
            exact: false,
            bits,
        },
        "exp2" => FloatIntrinsic::Exp2 { bits },
        "round" => FloatIntrinsic::Round { bits },
        "minimum" => FloatIntrinsic::BinaryMath {
            method: "min",
            bits,
        },
        "maximum" => FloatIntrinsic::BinaryMath {
            method: "max",
            bits,
        },
        "minimum_number_nsz_" => FloatIntrinsic::MinMaxNumberNsz { is_min: true, bits },
        "maximum_number_nsz_" => FloatIntrinsic::MinMaxNumberNsz {
            is_min: false,
            bits,
        },
        "fma" | "fmuladd" => FloatIntrinsic::Fma { bits },
        _ => return None,
    })
}

/// Pre-screened per-function lowering plan produced in one linear pass over reachable blocks.
pub(super) struct Analysis {
    pub(super) reachable: Vec<mires_object::jir::semantic::BlockId>,
    pub(super) has_self_loop: bool,
    pub(super) has_unwind_cleanup: bool,
    pub(super) stmt_bases: Vec<usize>,
    pub(super) boxed_locals: IndexVec<LocalId, bool>,
    pub(super) indirect_borrowed: IndexVec<LocalId, bool>,
    pub(super) needs_fresh_container: IndexVec<LocalId, bool>,
    pub(super) local_names: IndexVec<LocalId, String>,
    pub(super) spread_param_names: Vec<String>,
    pub(super) reserved_names: BTreeSet<String>,
    pub(super) assert_plans: BTreeMap<mires_object::jir::semantic::BlockId, AssertPlan>,
    pub(super) call_loc_plans: BTreeMap<mires_object::jir::semantic::BlockId, LocArg>,
    pub(super) bstr_call_plans: BTreeMap<mires_object::jir::semantic::BlockId, BstrCallPlan>,
    pub(super) location_keys: Option<LocationKeys>,
}

/// Direct string emitter holding output buffers, outgoing references, temps, and source mappings.
///
/// Can only be instantiated from a [`ScreenedBody`] proof token.
struct Emitter<'a> {
    screened: &'a ScreenedBody<'a>,
    out: String,
    refs: BTreeSet<JsName>,
    bigints: BTreeSet<String>,
    temps: Vec<String>,
    raw_maps: Vec<(usize, Loc, Option<String>)>,
    last_loc: Option<Loc>,
    loc_files: BTreeMap<StrId, Arc<str>>,
}

impl<'a> Emitter<'a> {
    fn new(screened: &'a ScreenedBody<'a>, cap: usize) -> Self {
        Self {
            screened,
            out: String::with_capacity(cap),
            refs: BTreeSet::new(),
            bigints: BTreeSet::new(),
            temps: Vec::new(),
            raw_maps: Vec::new(),
            last_loc: None,
            loc_files: BTreeMap::new(),
        }
    }

    #[inline]
    pub(super) fn input(&self) -> &'a FastDevInput<'a> {
        self.screened.input()
    }

    #[inline]
    pub(super) fn analysis(&self) -> &'a Analysis {
        self.screened.analysis()
    }

    #[inline]
    pub(super) fn bigint_lits(&self) -> BigIntLits {
        self.screened.bigint_lits()
    }

    #[inline]
    pub(super) fn record_ref(&mut self, name: &str) {
        if !name.is_empty() && name != self.input().name.as_str() && !self.refs.contains(name) {
            self.refs.insert(JsName::new(name.to_owned()));
        }
    }

    #[inline]
    pub(super) fn record_rt(&mut self) {
        self.record_ref(SHIM_NAMESPACE);
    }

    /// Records a reference to `__rt` and returns the typed Display spelling `__rt.<helper>`.
    #[inline]
    pub(super) fn rt(&mut self, helper: ShimHelper) -> RtFn {
        self.record_rt();
        RtFn(helper)
    }

    /// Records a reference to `__rt` and formats `__rt.<helper>(<args>)`.
    pub(super) fn rt_call(&mut self, helper: ShimHelper, args: impl fmt::Display) -> String {
        let rt_fn = self.rt(helper);
        format!("{rt_fn}({args})")
    }

    /// Allocates a collision-free hoisted `$tN` temporary declared in the function prologue.
    pub(super) fn alloc_temp(&mut self) -> String {
        let base = format!("$t{}", self.temps.len());
        let mut name = base.clone();
        let mut suffix = 0usize;
        while self.analysis().reserved_names.contains(&name) {
            suffix += 1;
            name = format!("{base}${suffix}");
        }
        self.temps.push(name.clone());
        name
    }

    /// Records a source-map entry at the current output byte offset when `source_map` is enabled.
    pub(super) fn record_origin(&mut self, origin: Option<&Origin>) {
        if !self.input().opts.source_map() {
            return;
        }
        let Some(fact) = origin
            .and_then(|o| o.source)
            .and_then(|id| self.input().interns.source_fact(id))
        else {
            return;
        };
        let Some(loc) = self.fact_to_loc(fact) else {
            return;
        };
        if self.last_loc.as_ref() == Some(&loc) {
            return;
        }
        self.last_loc = Some(loc.clone());
        self.raw_maps.push((self.out.len(), loc, None));
    }

    pub(super) fn fact_to_loc(&mut self, fact: &SourceFact) -> Option<Loc> {
        if let Some(cached) = self.loc_files.get(&fact.file) {
            if cached.is_empty() {
                return None;
            }
            return Some(Loc {
                file: Arc::clone(cached),
                line: fact.line,
                col: fact.col,
            });
        }
        let raw = self.input().interns.str(fact.file)?;
        let file: Arc<str> = Arc::from(raw);
        self.loc_files.insert(fact.file, Arc::clone(&file));
        if file.is_empty() {
            return None;
        }
        Some(Loc {
            file,
            line: fact.line,
            col: fact.col,
        })
    }

    #[inline]
    pub(super) fn local_name(&self, local: LocalId) -> &str {
        self.analysis().local_names[local].as_str()
    }

    #[inline]
    pub(super) fn is_boxed(&self, local: LocalId) -> bool {
        self.analysis().boxed_locals[local]
    }
}

pub(super) fn summary_deps<'a>(input: &'a FastDevInput<'a>) -> &'a [JsName] {
    input
        .link_table
        .get(input.name)
        .and_then(|item| item.jir.summary())
        .map_or(&[], |s| s.deps.as_slice())
}

pub(super) fn debug_path<'a>(input: &'a FastDevInput<'a>) -> &'a str {
    if let Some(item) = input.link_table.get(input.name) {
        if !item.debug_path.is_empty() {
            return item.debug_path.as_str();
        }
    }
    if let Some(origins) = input.origins {
        if let Some(path) = input.interns.str(origins.item_path) {
            return path;
        }
    }
    input.name.as_str()
}

fn emit_function(screened: &ScreenedBody<'_>) -> Option<FastDevItem> {
    let input = screened.input();
    let analysis = screened.analysis();
    let estimated = 128 + analysis.reachable.len() * 96 + input.body.locals.len() * 12;
    let mut body_em = Emitter::new(screened, estimated);
    cfg::emit_body(&mut body_em)?;

    // Build header + declarations + hoisted temps, then splice the body buffer and shift mappings.
    let mut header = String::with_capacity(body_em.out.len() + 256);
    let mut all_raw: Vec<(usize, Loc, Option<String>)> = Vec::new();
    let dpath = debug_path(input);

    if input.opts.comments() && !dpath.is_empty() {
        header.push_str("// ");
        for ch in dpath.chars() {
            if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                header.push(' ');
            } else {
                header.push(ch);
            }
        }
        header.push('\n');
    }

    if input.opts.source_map() {
        if let Some(root_loc) = input
            .origins
            .and_then(|o| o.root)
            .and_then(|id| input.interns.source_fact(id))
            .and_then(|fact| body_em.fact_to_loc(fact))
        {
            let name = (!dpath.is_empty()).then(|| dpath.to_owned());
            all_raw.push((header.len(), root_loc, name));
        }
    }

    header.push_str("function ");
    header.push_str(input.name.as_str());
    header.push('(');
    let arg_count = input.body.signature.arguments.len();
    let spread = input.body.signature.abi.spread;
    let mut param_emitted = false;
    for i in 0..arg_count {
        let local = LocalId(1 + i as u32);
        if spread.is_some_and(|s| s.local == local) {
            for sp_name in &analysis.spread_param_names {
                if param_emitted {
                    header.push_str(", ");
                }
                header.push_str(sp_name);
                param_emitted = true;
            }
        } else {
            if param_emitted {
                header.push_str(", ");
            }
            header.push_str(analysis.local_names[local].as_str());
            param_emitted = true;
        }
    }
    if input.body.signature.abi.caller_location {
        if param_emitted {
            header.push_str(", ");
        }
        header.push_str("$loc");
    }
    header.push_str(") {\n");

    // Reassemble `"rust-call"` spread tuple argument before any body statement runs.
    if let Some(sp) = spread {
        if !input.table.is_zst(input.body.locals[sp.local].ty) {
            let name = analysis.local_names[sp.local].as_str();
            let elems = analysis.spread_param_names.join(", ");
            if analysis.boxed_locals[sp.local] {
                let _ = writeln!(header, "  let {name} = [[{elems}]];");
            } else {
                let _ = writeln!(header, "  let {name} = [{elems}];");
            }
        }
    }

    // Box direct bare-borrowed parameters before any body statement runs.
    for i in 0..arg_count {
        let local = LocalId(1 + i as u32);
        if spread.is_some_and(|s| s.local == local) {
            continue;
        }
        if analysis.boxed_locals[local] {
            let name = analysis.local_names[local].as_str();
            if value::float_bits(input.table, input.body.locals[local].ty).is_some() {
                let _ = writeln!(
                    header,
                    "  {{ const $fp = {name}; {name} = [undefined]; {name}[0] = $fp; }}"
                );
            } else {
                let _ = writeln!(header, "  {name} = [{name}];");
            }
        }
    }

    // Declare non-argument locals (Return + Temporaries).
    let mut plain_decls: Vec<&str> = Vec::new();
    let mut init_decls: Vec<(&str, String)> = Vec::new();
    for (local, decl) in input.body.locals.iter_enumerated() {
        if decl.role == LocalRole::Argument {
            continue;
        }
        if input.table.is_zst(decl.ty) {
            continue;
        }
        let name = analysis.local_names[local].as_str();
        if analysis.boxed_locals[local] {
            let init = if value::float_bits(input.table, decl.ty).is_some() {
                "[undefined]"
            } else {
                "[]"
            };
            init_decls.push((name, init.to_owned()));
        } else if analysis.needs_fresh_container[local] {
            let init = expr::fresh_container_expr(&mut body_em, decl.ty)?;
            init_decls.push((name, init));
        } else {
            plain_decls.push(name);
        }
    }

    // Hoisted exception slot for unwind cleanup landing pads, plus body temporaries.
    if analysis.has_unwind_cleanup {
        plain_decls.push("$ex");
    }
    for temp in &body_em.temps {
        plain_decls.push(temp.as_str());
    }

    if !plain_decls.is_empty() {
        header.push_str("  let ");
        for (i, name) in plain_decls.iter().enumerate() {
            if i > 0 {
                header.push_str(", ");
            }
            header.push_str(name);
        }
        header.push_str(";\n");
    }
    for (name, init) in init_decls {
        let _ = writeln!(header, "  let {name} = {init};");
    }

    let body_offset = header.len();
    header.push_str(&body_em.out);
    header.push_str("}\n");

    if input.opts.source_map() {
        for (off, loc, name) in body_em.raw_maps {
            all_raw.push((body_offset + off, loc, name));
        }
    }

    let map = if input.opts.source_map() && !all_raw.is_empty() {
        item_map(resolve_offsets(&header, all_raw))
    } else {
        ItemMap::default()
    };

    Some(FastDevItem {
        js: header,
        refs: body_em.refs,
        map,
        zombies: Vec::new(),
        bigints: body_em.bigints,
    })
}

/// Resolves monotonic byte offsets into UTF-16 source-map [`Mapping`] records in one linear pass,
/// matching `mires_jsast::jsast::print::resolve_offsets`.
fn resolve_offsets(out: &str, raw: Vec<(usize, Loc, Option<String>)>) -> Vec<Mapping> {
    let mut mappings = Vec::with_capacity(raw.len());
    let mut cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    for (offset, loc, name) in raw {
        let offset = offset.min(out.len());
        while cursor < offset {
            let ch = out[cursor..]
                .chars()
                .next()
                .expect("offset is a UTF-8 character boundary");
            cursor += ch.len_utf8();
            if ch == '\n' {
                line += 1;
                col = 0;
            } else {
                col += ch.len_utf16() as u32;
            }
        }
        mappings.push(Mapping {
            gen_line: line,
            gen_col: col,
            loc,
            name,
        });
    }
    mappings
}

// ---------------------------------------------------------------------------------------------
// Pre-screen eligibility and local analysis (O(|blocks| + |stmts| + |locals|))
// ---------------------------------------------------------------------------------------------

/// Borrow posture observed on a JIR-S local during `fast_dev` pre-screening.
///
/// Direct and indirect locals are mutually exclusive by type, so this enum makes the impossible
/// `(direct_bare_borrowed: true, indirect_borrowed: true)` combination unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum LocalBorrowKind {
    #[default]
    None,
    DirectBare,
    Indirect,
}

#[derive(Default)]
struct LocalUsage {
    borrow: LocalBorrowKind,
    whole_writes: u32,
    proj_writes: u32,
    deep_proj_write: bool,
    whole_moves: u32,
    has_storage_live: bool,
}

fn is_global_box_type(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|desc| {
        desc.candidate() == RepresentationCandidate::Box
            && desc.abi() == NominalAbi::Rust
            && desc.allocator() == AllocatorIdentity::Global
            && desc.boundary() == PinnedBoundary::None
            && desc.layout.is_sized()
            && !desc.layout.is_zst()
    })
}

fn is_potential_self_tail_call(body: &FnBody, table: &TypeTable, call: &Call) -> bool {
    if call.arguments.len() != body.signature.arguments.len()
        || !call.destination.projection.is_empty()
    {
        return false;
    }
    if let Unwind::Cleanup(mut unw_bb) = call.unwind {
        let mut unw_hops = 0usize;
        loop {
            if unw_hops >= 8 {
                return false;
            }
            unw_hops += 1;
            let Some(block) = body.blocks.get(unw_bb) else {
                return false;
            };
            if !block.statements.iter().all(|stmt| {
                matches!(
                    stmt.kind,
                    StatementKind::Nop
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                )
            }) {
                return false;
            }
            match &block.terminator {
                Terminator::UnwindResume | Terminator::Unreachable => break,
                Terminator::Goto(target)
                | Terminator::Drop {
                    glue: DropGlue::None,
                    target,
                    ..
                } => unw_bb = *target,
                _ => return false,
            }
        }
    }
    let Some(mut cur) = call.target else {
        return false;
    };
    let mut carried = call.destination.local;
    let unit_ret = table.is_zst(body.signature.result);
    let mut visited = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return false;
        }
        let Some(block) = body.blocks.get(cur) else {
            return false;
        };
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Nop
                | StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_) => {}
                StatementKind::Assign { destination, value }
                    if destination.projection.is_empty() =>
                {
                    match value {
                        Rvalue::Use(Operand {
                            kind: OperandKind::Copy(src) | OperandKind::Move(src),
                            ..
                        }) if src.projection.is_empty() && src.local == carried => {
                            carried = destination.local;
                        }
                        Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::ZeroSized),
                            ..
                        }) if unit_ret => {}
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        match &block.terminator {
            Terminator::Return => return unit_ret || carried == LocalId(0),
            Terminator::Goto(target)
            | Terminator::Drop {
                glue: DropGlue::None,
                target,
                ..
            } => cur = *target,
            _ => return false,
        }
    }
    false
}

enum LocationKeysCache {
    Uncomputed,
    Resolved(Option<LocationKeys>),
}

impl LocationKeysCache {
    fn resolve(&mut self, table: &TypeTable, interns: &Interns) -> Option<&LocationKeys> {
        if matches!(self, Self::Uncomputed) {
            *self = Self::Resolved(find_unanimous_location_keys(table, interns));
        }
        match self {
            Self::Resolved(keys) => keys.as_ref(),
            Self::Uncomputed => unreachable!(),
        }
    }

    fn into_option(self) -> Option<LocationKeys> {
        match self {
            Self::Uncomputed => None,
            Self::Resolved(keys) => keys,
        }
    }
}

struct Screener<'a> {
    input: &'a FastDevInput<'a>,
    bigint_lits: BigIntLits,
    has_unwind_cleanup: bool,
    screened_types: BTreeSet<TypeId>,
    usage: IndexVec<LocalId, LocalUsage>,
    referenced_globals: BTreeSet<String>,
    assert_plans: BTreeMap<mires_object::jir::semantic::BlockId, AssertPlan>,
    call_loc_plans: BTreeMap<mires_object::jir::semantic::BlockId, LocArg>,
    bstr_call_plans: BTreeMap<mires_object::jir::semantic::BlockId, BstrCallPlan>,
    location_keys: LocationKeysCache,
}

fn analyze_and_screen(input: &FastDevInput<'_>, bigint_lits: BigIntLits) -> Option<Analysis> {
    let body = input.body;
    let table = input.table;

    let semantic_ok = match body.semantic {
        BodySemantic::Ordinary | BodySemantic::StdContainerDrop => true,
        BodySemantic::DropGlue { ty, .. } => !is_global_box_type(table, ty),
        BodySemantic::Standard(op) => !matches!(
            op,
            StandardOperation::F64FromStr
                | StandardOperation::F32FromStr
                | StandardOperation::SliceSort
        ),
        _ => false,
    };
    if !semantic_ok {
        return None;
    }
    if input.track_panic_unwind && body.semantic == BodySemantic::PanicImpl {
        return None;
    }
    if body.blocks.is_empty() || body.locals.is_empty() {
        return None;
    }

    // Validate local layout: LocalId(0) is Return, LocalId(1..=arg_count) are Arguments.
    let arg_count = body.signature.arguments.len();
    if body.locals.len() < 1 + arg_count {
        return None;
    }
    if body.locals[LocalId(0)].role != LocalRole::Return {
        return None;
    }
    for (local, decl) in body.locals.iter_enumerated() {
        let idx = local.0 as usize;
        let expected_arg = idx >= 1 && idx <= arg_count;
        if expected_arg && decl.role != LocalRole::Argument {
            return None;
        }
        if !expected_arg && decl.role == LocalRole::Argument {
            return None;
        }
    }

    // Validate `"rust-call"` spread tuple argument if present (matching `ssa/mod.rs:1254`).
    if let Some(spread) = body.signature.abi.spread {
        let decl = body.locals.get(spread.local)?;
        if decl.role != LocalRole::Argument {
            return None;
        }
        let TypeKind::Tuple(elements) = &table.get(decl.ty)?.kind else {
            return None;
        };
        if elements.len() != usize::from(spread.arity) {
            return None;
        }
    }

    let (reachable, has_self_loop, has_unwind_cleanup) = cfg::compute_reachable(body)?;

    // Block-major statement base offsets for OriginTable::statements indexing.
    let mut stmt_bases = Vec::with_capacity(body.blocks.len());
    let mut stmt_cursor = 0usize;
    for block in &body.blocks {
        stmt_bases.push(stmt_cursor);
        stmt_cursor += block.statements.len();
    }

    let mut screener = Screener {
        input,
        bigint_lits,
        has_unwind_cleanup,
        screened_types: BTreeSet::new(),
        usage: IndexVec::from_fn(body.locals.len(), |_| LocalUsage::default()),
        referenced_globals: BTreeSet::new(),
        assert_plans: BTreeMap::new(),
        call_loc_plans: BTreeMap::new(),
        bstr_call_plans: BTreeMap::new(),
        location_keys: LocationKeysCache::Uncomputed,
    };

    // Screen signature and local types using a memoized checked set.
    screener.screen_type(body.signature.result)?;
    for &arg_ty in &body.signature.arguments {
        screener.screen_type(arg_ty)?;
    }
    for decl in &body.locals {
        screener.screen_type(decl.ty)?;
    }

    let is_single_block = reachable.len() == 1 && !has_self_loop && !has_unwind_cleanup;

    for &bb in &reachable {
        screener.screen_block(bb)?;
    }

    let Screener {
        usage,
        referenced_globals,
        assert_plans,
        call_loc_plans,
        bstr_call_plans,
        location_keys,
        ..
    } = screener;

    // Finalize local boxing, fresh-container needs, and soundness bailouts.
    let mut boxed_locals = IndexVec::from_elem(false, body.locals.len());
    let mut indirect_borrowed = IndexVec::from_elem(false, body.locals.len());
    let mut needs_fresh_container = IndexVec::from_elem(false, body.locals.len());
    let mut loop_whole_write_candidates = false;

    for (local, decl) in body.locals.iter_enumerated() {
        let u = &usage[local];
        let is_indirect = table.is_indirect(decl.ty);
        if is_indirect {
            let is_indirect_borrowed = u.borrow == LocalBorrowKind::Indirect;
            indirect_borrowed[local] = is_indirect_borrowed;
            // Identity-preservation bailout: an indirect local that is borrowed and overwritten
            // whole more than once (or argument overwritten whole, or mixed whole + proj write,
            // or written inside a loop) requires `__rt.overwrite` identity preservation handled
            // by full SSA.
            if is_indirect_borrowed
                && (u.whole_writes > 1
                    || (decl.role == LocalRole::Argument && u.whole_writes > 0)
                    || (u.whole_writes > 0 && u.proj_writes > 0))
            {
                return None;
            }
            if is_indirect_borrowed && u.whole_writes == 1 && !is_single_block {
                loop_whole_write_candidates = true;
            }
            // Nested field-by-field assembly (`_0.a.b = v`) on an uninitialized non-argument local
            // needs recursive container initialization; fall back cleanly.
            if u.deep_proj_write && decl.role != LocalRole::Argument && u.whole_writes == 0 {
                return None;
            }
            if u.proj_writes > 0 {
                // Multi-block in-place assembly that also moves the local whole without
                // `StorageLive` could re-mutate an already moved object across loop iterations.
                if !is_single_block && u.whole_moves > 0 && !u.has_storage_live {
                    return None;
                }
                if decl.role != LocalRole::Argument {
                    // Verify `fresh_container` exists for this indirect type.
                    if !supports_fresh_container(table, decl.ty) {
                        return None;
                    }
                    needs_fresh_container[local] = true;
                }
            }
        } else if u.borrow == LocalBorrowKind::DirectBare && !table.is_zst(decl.ty) {
            boxed_locals[local] = true;
        }
    }

    if loop_whole_write_candidates && has_indirect_borrowed_loop_write(body, &indirect_borrowed) {
        return None;
    }

    let (local_names, spread_param_names, reserved_names) =
        allocate_local_names(input, &referenced_globals);

    Some(Analysis {
        reachable,
        has_self_loop,
        has_unwind_cleanup,
        stmt_bases,
        boxed_locals,
        indirect_borrowed,
        needs_fresh_container,
        local_names,
        spread_param_names,
        reserved_names,
        assert_plans,
        call_loc_plans,
        bstr_call_plans,
        location_keys: location_keys.into_option(),
    })
}

fn has_indirect_borrowed_loop_write(
    body: &FnBody,
    indirect_borrowed: &IndexVec<LocalId, bool>,
) -> bool {
    let in_loop = crate::analysis::graph::cyclic_nodes(body.blocks.len(), |i| {
        let term = &body.blocks[mires_object::jir::semantic::BlockId(i as u32)].terminator;
        let mut succs: Vec<usize> = match term {
            Terminator::Goto(target) => vec![target.0 as usize],
            Terminator::Switch {
                targets, otherwise, ..
            } => {
                let mut v = Vec::with_capacity(targets.len() + 1);
                for &(_, target) in targets {
                    v.push(target.0 as usize);
                }
                v.push(otherwise.0 as usize);
                v
            }
            Terminator::Call(call) => call.target.into_iter().map(|t| t.0 as usize).collect(),
            Terminator::Drop { target, .. } | Terminator::Assert { target, .. } => {
                vec![target.0 as usize]
            }
            Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
                vec![real.0 as usize]
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => Vec::new(),
        };
        if let Some(unwind) = cfg::cleanup_target(term) {
            succs.push(unwind.0 as usize);
        }
        succs
    });

    for (bb_idx, block) in body.blocks.iter().enumerate() {
        if !in_loop[bb_idx] {
            continue;
        }
        for stmt in &block.statements {
            if let StatementKind::Assign { destination, .. } = &stmt.kind {
                if !matches!(destination.projection.first(), Some(Projection::Deref))
                    && indirect_borrowed
                        .get(destination.local)
                        .copied()
                        .unwrap_or(false)
                {
                    return true;
                }
            }
        }
        if let Terminator::Call(call) = &block.terminator {
            if !matches!(call.destination.projection.first(), Some(Projection::Deref))
                && indirect_borrowed
                    .get(call.destination.local)
                    .copied()
                    .unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PlaceAccess {
    Read,
    Write,
    SetDiscriminant,
    Borrow { mutable: bool },
    RawPtr { mutable: bool },
}

impl Screener<'_> {
    fn screen_block(&mut self, bb: mires_object::jir::semantic::BlockId) -> Option<()> {
        let body = self.input.body;
        let table = self.input.table;
        let interns = self.input.interns;
        let block = &body.blocks[bb];
        let mut moved_since_init: BTreeSet<LocalId> = BTreeSet::new();

        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Nop | StatementKind::StorageDead(_) => {}
                StatementKind::StorageLive(local) => {
                    body.locals.get(*local)?;
                    self.usage[*local].has_storage_live = true;
                    moved_since_init.remove(local);
                }
                StatementKind::Assume(op) => {
                    self.screen_operand(op, &mut moved_since_init)?;
                }
                StatementKind::CopyNonOverlapping { .. } => return None,
                StatementKind::Assign { destination, value } => {
                    self.screen_place(destination, PlaceAccess::Write, &mut moved_since_init)?;
                    self.screen_rvalue(value, destination.ty, &mut moved_since_init)?;
                }
                StatementKind::SetDiscriminant { place, variant } => {
                    self.screen_place(place, PlaceAccess::SetDiscriminant, &mut moved_since_init)?;
                    let peeled = table.peeled(place.ty);
                    let repr = table.enum_repr(peeled)?;
                    if !matches!(
                        repr,
                        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { .. })
                    ) {
                        return None;
                    }
                    if variant.as_usize() >= table.variants(peeled).len() {
                        return None;
                    }
                }
            }
        }

        match &block.terminator {
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
            Terminator::UnwindResume | Terminator::UnwindTerminate(TerminateReason::Abi) => {
                if !self.has_unwind_cleanup {
                    return None;
                }
            }
            Terminator::UnwindTerminate(TerminateReason::InCleanup) => return None,
            Terminator::Switch { discriminant, .. } => {
                self.screen_operand(discriminant, &mut moved_since_init)?;
                let disc_ty = discriminant.ty;
                if !value::is_bool(table, disc_ty)
                    && !value::is_char(table, disc_ty)
                    && table.int_info(disc_ty).is_none()
                {
                    return None;
                }
            }
            Terminator::Call(call) => {
                if let Some(loc_arg) = self.screen_call(bb, call, &mut moved_since_init)? {
                    self.call_loc_plans.insert(bb, loc_arg);
                }
            }
            Terminator::Drop {
                place,
                async_drop,
                glue,
                ..
            } => {
                if async_drop.is_some() {
                    return None;
                }
                match glue {
                    DropGlue::None => {
                        self.screen_place(place, PlaceAccess::Read, &mut moved_since_init)?;
                    }
                    DropGlue::Direct(direct) => {
                        let name = interns.str(direct.link_name)?;
                        if name.is_empty() {
                            return None;
                        }
                        self.referenced_globals.insert(name.to_owned());
                        self.screen_place(
                            place,
                            PlaceAccess::Borrow { mutable: true },
                            &mut moved_since_init,
                        )?;
                    }
                    DropGlue::Dynamic => {
                        if !matches!(
                            table.get(table.peeled(place.ty)).map(|d| &d.kind),
                            Some(TypeKind::Dynamic { .. })
                        ) {
                            return None;
                        }
                        self.screen_place(
                            place,
                            PlaceAccess::Borrow { mutable: true },
                            &mut moved_since_init,
                        )?;
                    }
                }
            }
            Terminator::Assert {
                condition,
                message,
                track_caller,
                ..
            } => {
                self.screen_operand(condition, &mut moved_since_init)?;
                let mut ok = true;
                message.for_each_operand(|op| {
                    if ok && self.screen_operand(op, &mut moved_since_init).is_none() {
                        ok = false;
                    }
                });
                if !ok {
                    return None;
                }
                let plan = self.resolve_assert_plan(bb, message, *track_caller)?;
                self.assert_plans.insert(bb, plan);
            }
        }
        Some(())
    }

    /// Iteratively screens a type and its transitively reachable components against `fast_dev` limits.
    fn screen_type(&mut self, root_ty: TypeId) -> Option<()> {
        let table = self.input.table;
        let interns = self.input.interns;
        let mut stack: Vec<(TypeId, usize)> = vec![(root_ty, 0)];

        while let Some((ty, depth)) = stack.pop() {
            if depth > MAX_TYPE_DEPTH {
                return None;
            }
            if self.screened_types.contains(&ty) {
                continue;
            }
            let desc = table.get(ty)?;
            // Reject specialized link-time enum representations and custom tag keys.
            if table.specialized_enum_repr(ty).is_some() || desc.tag_key().is_some() {
                return None;
            }
            // Reject transparent unions (`MaybeUninit<T>`) where `undefined` sentinel rules apply.
            if table.crosses_transparent_union(ty) {
                return None;
            }
            // Reject unsized-tail structs (DST structs).
            if table.unsized_tail(ty).is_some() {
                return None;
            }
            self.screened_types.insert(ty);

            if let Some(inner) = desc.js.transparent {
                stack.push((inner.ty, depth + 1));
                continue;
            }
            match &desc.kind {
                TypeKind::Bool | TypeKind::Char | TypeKind::Never => {}
                TypeKind::Integer { width, .. } => match width {
                    IntWidth::W8 | IntWidth::W16 | IntWidth::W32 => {}
                    IntWidth::W64 => {
                        if !self.bigint_lits.is_native() {
                            return None;
                        }
                    }
                    IntWidth::W128 => return None,
                },
                TypeKind::Float(width) => match width {
                    FloatWidth::F32 | FloatWidth::F64 => {}
                    FloatWidth::F16 | FloatWidth::F128 => return None,
                },
                TypeKind::Str => {}
                TypeKind::Pattern(base) => {
                    stack.push((*base, depth + 1));
                }
                TypeKind::Reference { pointee, mutable } => {
                    if value::is_str(table, *pointee) && *mutable {
                        return None;
                    }
                    stack.push((*pointee, depth + 1));
                }
                TypeKind::Slice(elem) => {
                    stack.push((*elem, depth + 1));
                }
                TypeKind::Array { element, .. } => {
                    stack.push((*element, depth + 1));
                }
                TypeKind::Tuple(elems) => {
                    for &e in elems {
                        stack.push((e, depth + 1));
                    }
                }
                TypeKind::Closure { upvars, .. } => {
                    for &e in upvars {
                        stack.push((e, depth + 1));
                    }
                }
                TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::Dynamic { .. } => {}
                TypeKind::Adt { kind, .. } => match kind {
                    AdtKind::Struct { fields, .. } => {
                        for f in fields {
                            if let FieldKey::Name(id) = f.key {
                                if interns.str(id) == Some("__proto__") {
                                    return None;
                                }
                            }
                            stack.push((f.ty, depth + 1));
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        let repr = table.enum_repr(ty)?;
                        match repr {
                            EnumRepr::Wire(WireEnumRepr::Number { width, .. }) => {
                                if width == IntWidth::W128
                                    || (width == IntWidth::W64 && !self.bigint_lits.is_native())
                                {
                                    return None;
                                }
                            }
                            EnumRepr::Wire(WireEnumRepr::Tag { .. }) => {}
                            EnumRepr::Wire(WireEnumRepr::State) | EnumRepr::Specialized(_) => {
                                return None;
                            }
                        }
                        for v in variants {
                            for f in &v.fields {
                                if let FieldKey::Name(id) = f.key {
                                    if interns.str(id) == Some("__proto__") {
                                        return None;
                                    }
                                }
                                stack.push((f.ty, depth + 1));
                            }
                        }
                    }
                    AdtKind::Union { .. } | AdtKind::Opaque => return None,
                },
                TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => return None,
            }
        }
        Some(())
    }
}

fn supports_fresh_container(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        }) => true,
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }) => matches!(
            table.enum_repr(peeled),
            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
        ),
        Some(TypeKind::Tuple(elems)) => !elems.is_empty(),
        Some(TypeKind::Closure { .. }) => true,
        Some(TypeKind::Array { length, .. }) => *length <= u64::from(u32::MAX),
        _ => false,
    }
}

/// Verifies that deep cloning `root_ty` inline never needs synthesized `$__mires_clone_*` helpers
/// (i.e., every transitively cloned indirect enum has `<= 8` variants and bounded nesting depth).
fn can_inline_clone(table: &TypeTable, root_ty: TypeId) -> bool {
    let mut stack: Vec<(TypeId, usize)> = vec![(root_ty, 0)];
    while let Some((ty, depth)) = stack.pop() {
        if depth > MAX_CLONE_DEPTH {
            return false;
        }
        if !table.needs_clone(ty) {
            continue;
        }
        let peeled = table.peeled(ty);
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    if !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty) {
                        stack.push((f.ty, depth + 1));
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !matches!(
                    table.enum_repr(peeled),
                    Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
                ) {
                    return false;
                }
                let any_deep = variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty))
                });
                if !any_deep {
                    // Shallow tag enums clone via constant-size `Object.assign({}, val)` regardless
                    // of variant count.
                    continue;
                }
                if variants.len() > MAX_CLONE_VARIANTS {
                    return false;
                }
                for v in variants {
                    for f in &v.fields {
                        if !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty) {
                            stack.push((f.ty, depth + 1));
                        }
                    }
                }
            }
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                for &e in elems {
                    if table.needs_clone(e) {
                        stack.push((e, depth + 1));
                    }
                }
            }
            TypeKind::Array { element, .. } => {
                if table.needs_clone(*element) {
                    stack.push((*element, depth + 1));
                }
            }
            _ => return false,
        }
    }
    true
}

fn screen_deref_projection(
    input: &FastDevInput<'_>,
    cur_ty: TypeId,
    is_last: bool,
    access: PlaceAccess,
) -> Option<TypeId> {
    let table = input.table;
    let peeled = table.peeled(cur_ty);
    match table.get(peeled)?.kind {
        TypeKind::Reference { pointee, mutable } => {
            if value::is_str(table, pointee) {
                // Allow `&*s` (shared reborrow) or `&raw const *s` on shared `&str`.
                let ok = !mutable
                    && is_last
                    && matches!(
                        access,
                        PlaceAccess::Borrow { mutable: false }
                            | PlaceAccess::RawPtr { mutable: false }
                    );
                if !ok {
                    return None;
                }
            } else if matches!(
                table.get(table.peeled(pointee)).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            ) {
                // Allow reborrowing `&*d` / `&mut *d` or `&raw *d` on trait-object refs.
                if !is_last
                    || !matches!(
                        access,
                        PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                    )
                {
                    return None;
                }
            }
            Some(pointee)
        }
        TypeKind::RawPointer { pointee, .. } => {
            if table.unsized_tail(pointee).is_some() || table.crosses_transparent_union(pointee) {
                return None;
            }
            let pt_peeled = table.peeled(pointee);
            match table.get(pt_peeled)?.kind {
                TypeKind::Str => {
                    if !input.str_repr.is_fat()
                        || !is_last
                        || !matches!(
                            access,
                            PlaceAccess::Borrow { mutable: false }
                                | PlaceAccess::RawPtr { mutable: false }
                        )
                    {
                        return None;
                    }
                }
                TypeKind::Dynamic { .. } => {
                    if !is_last
                        || !matches!(
                            access,
                            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                        )
                    {
                        return None;
                    }
                }
                TypeKind::Slice(elem) => {
                    // Raw byte slices (`*const [u8]`/`*const [i8]`) use `JsPlace::ByteAt`
                    // (`__rt.read_byte_at`) under conservative `dev` `raw_byte_derefs`;
                    // allow `&raw *slice` / `&*slice`, fall back on indexing into raw byte slices.
                    let is_byte_elem = matches!(
                        table.get(table.peeled(elem)).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            width: IntWidth::W8,
                            ..
                        })
                    );
                    if is_byte_elem
                        && (!is_last
                            || !matches!(
                                access,
                                PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                            ))
                    {
                        return None;
                    }
                }
                TypeKind::Array { .. } => {
                    // Raw array derefs use `JsPlace::Array` (`__rt.read_array`/`write_array`).
                    return None;
                }
                _ => {
                    if !table.get(pt_peeled)?.layout.is_sized() {
                        return None;
                    }
                    if table.is_zst(pointee)
                        && matches!(
                            access,
                            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                        )
                    {
                        // ZST raw pointer deref preserves address (`JsPlace::Unit(value)`).
                        return None;
                    }
                    if is_last
                        && matches!(access, PlaceAccess::Borrow { .. })
                        && table.is_indirect(pointee)
                    {
                        // Borrowing `&*raw_ptr` / `&mut *raw_ptr` on indirect sized pointees
                        // needs SSA lowering's lazy POD slot materialization (`pod_init_ref`).
                        return None;
                    }
                }
            }
            Some(pointee)
        }
        _ => None,
    }
}

impl Screener<'_> {
    fn screen_place(
        &mut self,
        place: &Place,
        access: PlaceAccess,
        moved_since_init: &mut BTreeSet<LocalId>,
    ) -> Option<()> {
        let input = self.input;
        let table = input.table;
        let decl = input.body.locals.get(place.local)?;
        self.screen_type(place.ty)?;

        let mut cur_ty = decl.ty;
        let mut cur_variant: Option<VariantIdx> = None;
        let mut saw_deref = false;
        let mut only_transparent_or_downcast = true;
        let mut real_steps_before_deref = 0usize;

        for (step_idx, proj) in place.projection.iter().enumerate() {
            let is_last = step_idx + 1 == place.projection.len();
            match *proj {
                Projection::Deref => {
                    saw_deref = true;
                    only_transparent_or_downcast = false;
                    cur_ty = screen_deref_projection(input, cur_ty, is_last, access)?;
                    cur_variant = None;
                    self.screen_type(cur_ty)?;
                }
                Projection::Downcast { variant } => {
                    let peeled = table.peeled(cur_ty);
                    if variant.as_usize() >= table.variants(peeled).len() {
                        return None;
                    }
                    cur_variant = Some(variant);
                }
                Projection::Field { field, ty } => {
                    let field_desc = table.field(cur_ty, cur_variant, field)?;
                    if !matches!(field_desc.key, FieldKey::Transparent) {
                        only_transparent_or_downcast = false;
                        if !saw_deref {
                            real_steps_before_deref += 1;
                        }
                    }
                    if let FieldKey::Name(id) = field_desc.key {
                        if input.interns.str(id) == Some("__proto__") {
                            return None;
                        }
                    }
                    cur_ty = ty;
                    cur_variant = None;
                    self.screen_type(cur_ty)?;
                }
                Projection::Index(idx_local) => {
                    only_transparent_or_downcast = false;
                    if !saw_deref {
                        real_steps_before_deref += 1;
                    }
                    let idx_decl = input.body.locals.get(idx_local)?;
                    self.screen_type(idx_decl.ty)?;
                    let peeled = table.peeled(cur_ty);
                    cur_ty = match table.get(peeled)?.kind {
                        TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                        _ => return None,
                    };
                    cur_variant = None;
                    self.screen_type(cur_ty)?;
                }
                Projection::ConstantIndex {
                    offset, from_end, ..
                } => {
                    only_transparent_or_downcast = false;
                    if !saw_deref {
                        real_steps_before_deref += 1;
                    }
                    let peeled = table.peeled(cur_ty);
                    cur_ty = match table.get(peeled)?.kind {
                        TypeKind::Array { element, length } => {
                            if from_end && offset > length {
                                return None;
                            }
                            element
                        }
                        TypeKind::Slice(element) => element,
                        _ => return None,
                    };
                    cur_variant = None;
                    self.screen_type(cur_ty)?;
                }
                Projection::Subslice { .. } => {
                    only_transparent_or_downcast = false;
                    if !saw_deref {
                        real_steps_before_deref += 1;
                    }
                    let peeled = table.peeled(cur_ty);
                    // Support subslicing slices (`(*slice)[from..to]`), fallback on fixed-array subslice.
                    if !matches!(table.get(peeled)?.kind, TypeKind::Slice(_)) {
                        return None;
                    }
                    cur_variant = None;
                }
                Projection::OpaqueCast(ty) => {
                    cur_ty = ty;
                    cur_variant = None;
                    self.screen_type(cur_ty)?;
                }
                Projection::UnwrapUnsafeBinder(_) => return None,
            }
        }

        // Reject taking a reference or raw pointer to a ZST field inside a non-ZST container (would
        // require `__rt.scale` address computation in `place.rs::zst_field_addr`).
        if matches!(
            access,
            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
        ) && table.is_zst(place.ty)
            && !place.projection.is_empty()
        {
            return None;
        }

        // For `Rvalue::RawPointer`, reject trailing `Projection::Field` on a potentially homogeneous
        // POD aggregate where `place.rs::try_pod_elem_field_raw_view` emits `__rt.pod_elem_view`.
        if matches!(access, PlaceAccess::RawPtr { .. })
            && may_trigger_pod_elem_field_raw_view(input, place)
        {
            return None;
        }

        // Reject writing directly to any unsized place (`Slice`, `Str`, `Dynamic`, DST).
        if matches!(access, PlaceAccess::Write | PlaceAccess::SetDiscriminant) {
            let peeled_end = table.peeled(place.ty);
            if !table.get(peeled_end)?.layout.is_sized() {
                return None;
            }
        }

        let u = &mut self.usage[place.local];
        let local_indirect = table.is_indirect(decl.ty);
        match access {
            PlaceAccess::Read => {}
            PlaceAccess::Write => {
                if !saw_deref {
                    if only_transparent_or_downcast {
                        u.whole_writes = u.whole_writes.saturating_add(1);
                        moved_since_init.remove(&place.local);
                    } else {
                        if local_indirect && moved_since_init.contains(&place.local) {
                            return None;
                        }
                        if real_steps_before_deref > 1 {
                            u.deep_proj_write = true;
                        }
                        u.proj_writes = u.proj_writes.saturating_add(1);
                    }
                }
            }
            PlaceAccess::SetDiscriminant => {
                if !saw_deref {
                    if local_indirect && moved_since_init.contains(&place.local) {
                        return None;
                    }
                    if real_steps_before_deref > 0 {
                        u.deep_proj_write = true;
                    }
                    u.proj_writes = u.proj_writes.saturating_add(1);
                }
            }
            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. } => {
                if !saw_deref {
                    if local_indirect {
                        u.borrow = LocalBorrowKind::Indirect;
                    } else if only_transparent_or_downcast {
                        u.borrow = LocalBorrowKind::DirectBare;
                    }
                }
            }
        }
        Some(())
    }

    fn screen_operand(
        &mut self,
        op: &Operand,
        moved_since_init: &mut BTreeSet<LocalId>,
    ) -> Option<()> {
        self.screen_type(op.ty)?;
        match &op.kind {
            OperandKind::Copy(place) => {
                self.screen_place(place, PlaceAccess::Read, moved_since_init)?;
                if self.input.table.needs_clone(op.ty) && !can_inline_clone(self.input.table, op.ty)
                {
                    return None;
                }
                Some(())
            }
            OperandKind::Move(place) => {
                self.screen_place(place, PlaceAccess::Read, moved_since_init)?;
                if place
                    .projection
                    .iter()
                    .any(|p| matches!(p, Projection::Deref))
                    && self.input.table.needs_clone(op.ty)
                    && !can_inline_clone(self.input.table, op.ty)
                {
                    return None;
                }
                if place.projection.is_empty() {
                    self.usage[place.local].whole_moves =
                        self.usage[place.local].whole_moves.saturating_add(1);
                    if self
                        .input
                        .table
                        .is_indirect(self.input.body.locals[place.local].ty)
                    {
                        moved_since_init.insert(place.local);
                    }
                }
                Some(())
            }
            OperandKind::RuntimeCheck(_) => Some(()),
            OperandKind::Constant(c) => self.screen_constant(c, op.ty),
        }
    }

    fn screen_constant(&mut self, constant: &Constant, ty: TypeId) -> Option<()> {
        match constant {
            Constant::ZeroSized => Some(()),
            Constant::Scalar { bits, width } => self.screen_const_tree(
                &ConstTree::Scalar {
                    bits: *bits,
                    width: *width,
                },
                ty,
            ),
            Constant::String(id) => self.screen_const_tree(&ConstTree::Str(*id), ty),
            Constant::Pointer { target, offset } => self.screen_const_tree(
                &ConstTree::Global {
                    target: *target,
                    offset: *offset,
                },
                ty,
            ),
            Constant::Memory(tree) => self.screen_const_tree(tree, ty),
        }
    }

    fn screen_const_tree(&mut self, root_tree: &ConstTree, root_ty: TypeId) -> Option<()> {
        let input = self.input;
        let table = input.table;
        let interns = input.interns;
        let mut stack: Vec<(&ConstTree, TypeId, usize)> = vec![(root_tree, root_ty, 0)];

        while let Some((tree, ty, depth)) = stack.pop() {
            if depth > MAX_CONST_DEPTH {
                return None;
            }
            self.screen_type(ty)?;
            let desc = table.get(ty)?;
            if let Some(inner) = desc.js.transparent {
                if let ConstTree::Aggregate(fields) = tree {
                    let inner_is_agg = table.get(table.peeled(inner.ty)).is_some_and(|d| {
                        matches!(
                            d.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                                ..
                            } | TypeKind::Tuple(_)
                                | TypeKind::Array { .. }
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
                        )
                    });
                    if !inner_is_agg {
                        if let TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        } = &desc.kind
                        {
                            if fields.len() == sfields.len() {
                                if let Some(sub) = fields.get(inner.field.as_usize()) {
                                    stack.push((sub, inner.ty, depth + 1));
                                    continue;
                                }
                            }
                        }
                    }
                }
                stack.push((tree, inner.ty, depth + 1));
                continue;
            }
            if let TypeKind::Pattern(base) = desc.kind {
                stack.push((tree, base, depth + 1));
                continue;
            }

            match tree {
                ConstTree::Unit => {}
                ConstTree::Address(_) => {}
                ConstTree::Scalar { bits, .. } => {
                    screen_scalar_const(table, interns, *bits, ty, depth)?;
                }
                ConstTree::Str(id) => {
                    let ok = value::is_const_str_ptr(table, ty)
                        || (input.str_repr.is_fat()
                            && value::is_mut_str_ptr(table, ty)
                            && !value::is_mutable_ptr(table, ty));
                    if !ok {
                        return None;
                    }
                    let _text = interns.str(*id)?;
                }
                ConstTree::Aggregate(fields) => match &desc.kind {
                    TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    } => {
                        if fields.len() != sfields.len() {
                            return None;
                        }
                        for (fd, sub) in sfields.iter().zip(fields.iter()) {
                            if !matches!(fd.key, FieldKey::Transparent) {
                                stack.push((sub, fd.ty, depth + 1));
                            }
                        }
                    }
                    TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                        if fields.len() != elems.len() {
                            return None;
                        }
                        for (&et, sub) in elems.iter().zip(fields.iter()) {
                            stack.push((sub, et, depth + 1));
                        }
                    }
                    TypeKind::Array { element, length } => {
                        if fields.len() as u64 != *length {
                            return None;
                        }
                        for sub in fields {
                            stack.push((sub, *element, depth + 1));
                        }
                    }
                    _ => return None,
                },
                ConstTree::Variant { variant, fields } => {
                    let variants = table.variants(ty);
                    let vdesc = variants.get(variant.as_usize())?;
                    if fields.len() != vdesc.fields.len() {
                        return None;
                    }
                    for (fd, sub) in vdesc.fields.iter().zip(fields.iter()) {
                        if !matches!(fd.key, FieldKey::Transparent) {
                            stack.push((sub, fd.ty, depth + 1));
                        }
                    }
                }
                ConstTree::Global { target, offset } => match target {
                    GlobalReference::Function(f) => {
                        // Reject ZST closure receivers that need closure-fn-ptr wrapping.
                        if matches!(desc.kind, TypeKind::FnPtr { .. })
                            && (*offset != 0
                                || input
                                    .items
                                    .get(&f.item)
                                    .is_some_and(|e| e.is_zst_closure_receiver))
                        {
                            return None;
                        }
                        let name = interns.str(f.link_name)?;
                        if name.is_empty() {
                            return None;
                        }
                        self.referenced_globals.insert(name.to_owned());
                    }
                    GlobalReference::Static(s) => {
                        if *offset != 0 {
                            return None;
                        }
                        let TypeKind::Reference { pointee, .. } = desc.kind else {
                            return None;
                        };
                        if value::is_str(table, pointee)
                            || !table.get(table.peeled(pointee))?.layout.is_sized()
                        {
                            return None;
                        }
                        let name = interns.str(s.link_name)?;
                        if name.is_empty() {
                            return None;
                        }
                        self.referenced_globals.insert(name.to_owned());
                    }
                    GlobalReference::Type(_) => {}
                },
                // Only handle `Reference(Str)` (for `&str`, or `*const str` under `fat_str`) and ZST
                // pointees without hoisting; non-ZST anonymous memory refs/slices may hoist
                // `$cr$h*`/`$ms$h*` in full lowering.
                ConstTree::Reference(inner) => match desc.kind {
                    TypeKind::Reference { pointee, mutable } => {
                        if value::is_str(table, pointee) && !mutable {
                            if let ConstTree::Str(_) = inner.as_ref() {
                                stack.push((inner.as_ref(), ty, depth + 1));
                            } else {
                                return None;
                            }
                        } else if table.is_zst(pointee) {
                            // ZST reference constant (`&()` etc.) lowers to `undefined`.
                        } else {
                            return None;
                        }
                    }
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    } if input.str_repr.is_fat() && value::is_str(table, pointee) => {
                        if let ConstTree::Str(_) = inner.as_ref() {
                            stack.push((inner.as_ref(), ty, depth + 1));
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                },
                // Empty slice `&[]` never hoists `$ms$h*`.
                ConstTree::Slice(elems) if elems.is_empty() => {
                    let TypeKind::Reference { pointee, .. } = desc.kind else {
                        return None;
                    };
                    if !matches!(
                        table.get(table.peeled(pointee)).map(|d| &d.kind),
                        Some(TypeKind::Slice(_))
                    ) {
                        return None;
                    }
                }
                ConstTree::Slice(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => return None,
            }
        }
        Some(())
    }
}

fn screen_scalar_const(
    table: &TypeTable,
    _interns: &Interns,
    bits: u128,
    root_ty: TypeId,
    start_depth: usize,
) -> Option<()> {
    let mut ty = root_ty;
    let mut depth = start_depth;
    loop {
        if depth > MAX_CONST_DEPTH {
            return None;
        }
        let desc = table.get(ty)?;
        if let Some(inner) = desc.js.transparent {
            ty = inner.ty;
            depth += 1;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            ty = base;
            depth += 1;
            continue;
        }
        return match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Reference { .. }
            | TypeKind::FnPtr { .. } => Some(()),
            TypeKind::RawPointer { pointee, .. } => table
                .get(table.peeled(*pointee))
                .is_some_and(|d| d.layout.is_sized())
                .then_some(()),
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                if matches!(
                    table.enum_repr(ty),
                    Some(EnumRepr::Wire(WireEnumRepr::Number { .. }))
                ) {
                    return Some(());
                }
                if let EnumTagLayout::Direct(width) = tag_layout {
                    let idx = variants
                        .iter_enumerated()
                        .find(|(_, v)| width.truncate(v.logical_discr as u128) == bits)
                        .map(|(idx, _)| idx)?;
                    if variants[idx].fields.iter().all(|f| table.is_zst(f.ty)) {
                        return Some(());
                    }
                    return None;
                }
                let (idx, carries_payload) = if let EnumTagLayout::Niche(niche) = tag_layout {
                    let idx = VariantIdx(value::niche_variant(
                        table,
                        variants.as_slice(),
                        niche,
                        bits,
                    ));
                    (idx, idx == niche.untagged_variant)
                } else {
                    let mut inhabited = variants.iter_enumerated().filter(|(_, v)| {
                        !v.fields.iter().any(|f| value::is_uninhabited(table, f.ty))
                    });
                    match (inhabited.next(), inhabited.next()) {
                        (Some((sole, _)), None) => (sole, true),
                        _ => return None,
                    }
                };
                let v = variants.get(idx)?;
                let mut payload_ty = None;
                for f in &v.fields {
                    if matches!(f.key, FieldKey::Transparent) || table.is_zst(f.ty) {
                        continue;
                    }
                    if !carries_payload || payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(f.ty);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut payload_ty = None;
                for f in fields {
                    if matches!(f.key, FieldKey::Transparent) || table.is_zst(f.ty) {
                        continue;
                    }
                    if payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(f.ty);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                let mut payload_ty = None;
                for &e in elems {
                    if table.is_zst(e) {
                        continue;
                    }
                    if payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(e);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Array { element, length } => {
                if *length == 0 || table.is_zst(*element) {
                    return Some(());
                }
                if *length != 1 {
                    return None;
                }
                ty = *element;
                depth += 1;
                continue;
            }
            _ => None,
        };
    }
}

impl Screener<'_> {
    fn screen_rvalue(
        &mut self,
        rvalue: &Rvalue,
        dest_ty: TypeId,
        moved_since_init: &mut BTreeSet<LocalId>,
    ) -> Option<()> {
        let table = self.input.table;
        match rvalue {
            Rvalue::Use(op) | Rvalue::WrapUnsafeBinder(op) => {
                self.screen_operand(op, moved_since_init)
            }
            Rvalue::CopyForDeref(place) => {
                self.screen_place(place, PlaceAccess::Read, moved_since_init)
            }
            Rvalue::Repeat { value, count } => {
                self.screen_operand(value, moved_since_init)?;
                if *count > u64::from(u32::MAX) {
                    return None;
                }
                if table.needs_clone(value.ty) && !can_inline_clone(table, value.ty) {
                    return None;
                }
                Some(())
            }
            Rvalue::Reference { kind, place } => {
                let mutable = matches!(
                    kind,
                    mires_object::jir::semantic::BorrowKind::Mutable
                        | mires_object::jir::semantic::BorrowKind::TwoPhase
                );
                self.screen_place(place, PlaceAccess::Borrow { mutable }, moved_since_init)
            }
            Rvalue::Reborrow { mutable, place } => self.screen_place(
                place,
                PlaceAccess::Borrow { mutable: *mutable },
                moved_since_init,
            ),
            Rvalue::RawPointer { kind, place } => {
                let mutable = matches!(kind, mires_object::jir::semantic::RawPointerKind::Mutable);
                self.screen_place(place, PlaceAccess::RawPtr { mutable }, moved_since_init)
            }
            Rvalue::Cast {
                kind,
                value: op,
                result,
            } => {
                self.screen_operand(op, moved_since_init)?;
                self.screen_type(*result)?;
                screen_cast(
                    self.input,
                    *kind,
                    op.ty,
                    *result,
                    &mut self.referenced_globals,
                )
            }
            Rvalue::Binary { op, left, right } => {
                self.screen_operand(left, moved_since_init)?;
                self.screen_operand(right, moved_since_init)?;
                screen_binary(table, self.input.interns, *op, left.ty, right.ty, dest_ty)
            }
            Rvalue::Unary { op, value: operand } => {
                self.screen_operand(operand, moved_since_init)?;
                match op {
                    UnaryOp::Not => {
                        if value::is_bool(table, operand.ty) || table.int_info(operand.ty).is_some()
                        {
                            Some(())
                        } else {
                            None
                        }
                    }
                    UnaryOp::Neg => {
                        if table.int_info(operand.ty).is_some()
                            || value::float_bits(table, operand.ty).is_some()
                        {
                            Some(())
                        } else {
                            None
                        }
                    }
                    UnaryOp::PtrMetadata => {
                        let pointee = value::pointee_of(table, operand.ty)?;
                        let pt_peeled = table.peeled(pointee);
                        match &table.get(pt_peeled)?.kind {
                            TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. } => {
                                Some(())
                            }
                            _ if table.get(pt_peeled)?.layout.is_sized() => Some(()),
                            _ => None,
                        }
                    }
                }
            }
            Rvalue::Discriminant(place) => {
                self.screen_place(place, PlaceAccess::Read, moved_since_init)?;
                if table.int_info(dest_ty).is_none() && !table.is_zst(dest_ty) {
                    return None;
                }
                Some(())
            }
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => {
                self.screen_type(*result)?;
                for op in operands {
                    self.screen_operand(op, moved_since_init)?;
                }
                match kind {
                    AggregateKind::Array(_) | AggregateKind::Tuple | AggregateKind::Closure(_) => {
                        Some(())
                    }
                    AggregateKind::Adt {
                        active_field,
                        variant,
                        ..
                    } => {
                        if active_field.is_some() {
                            return None;
                        }
                        let desc = table.get(*result)?;
                        match &desc.kind {
                            TypeKind::Adt {
                                kind: AdtKind::Struct { fields, .. },
                                ..
                            } => (fields.len() == operands.len()).then_some(()),
                            TypeKind::Adt {
                                kind: AdtKind::Enum { variants, .. },
                                ..
                            } => {
                                let v = variants.get(*variant)?;
                                (v.fields.len() == operands.len()).then_some(())
                            }
                            _ => None,
                        }
                    }
                    AggregateKind::Coroutine(_)
                    | AggregateKind::CoroutineClosure(_)
                    | AggregateKind::RawPointer { .. } => None,
                }
            }
        }
    }
}

fn screen_cast(
    input: &FastDevInput<'_>,
    kind: CastKind,
    from_ty: TypeId,
    to_ty: TypeId,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<()> {
    let table = input.table;
    match kind {
        CastKind::IntToInt => {
            let from_ok = value::is_bool(table, from_ty)
                || value::is_char(table, from_ty)
                || table.int_info(from_ty).is_some()
                || matches!(
                    table.enum_repr(table.peeled(from_ty)),
                    Some(EnumRepr::Wire(WireEnumRepr::Number { .. }))
                );
            let to_ok = value::is_char(table, to_ty) || table.int_info(to_ty).is_some();
            (from_ok && to_ok).then_some(())
        }
        CastKind::FloatToFloat => (value::float_bits(table, from_ty).is_some()
            && value::float_bits(table, to_ty).is_some())
        .then_some(()),
        CastKind::IntToFloat => (table.int_info(from_ty).is_some()
            && value::float_bits(table, to_ty).is_some())
        .then_some(()),
        CastKind::FloatToInt => (value::float_bits(table, from_ty).is_some()
            && table.int_info(to_ty).is_some())
        .then_some(()),
        CastKind::Subtype => {
            if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
                return (classify_fat_str_cast(table, input.str_repr, from_ty, to_ty)
                    == Some(FatStrCast::Identity))
                .then_some(());
            }
            Some(())
        }
        CastKind::PointerCoercion => {
            let from_kind = value::kind(table, from_ty)?;
            let to_kind = value::kind(table, to_ty)?;
            match (from_kind, to_kind) {
                (
                    TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    },
                    TypeKind::FnPtr { .. },
                ) => {
                    let name = input.interns.str(inst.link_name)?;
                    if name.is_empty() {
                        return None;
                    }
                    referenced_globals.insert(name.to_owned());
                    Some(())
                }
                (
                    TypeKind::Reference {
                        pointee: src_pt, ..
                    },
                    TypeKind::Reference {
                        pointee: dst_pt, ..
                    },
                ) => {
                    if let (
                        Some(TypeKind::Array { element, .. }),
                        Some(TypeKind::Slice(slice_elem)),
                    ) = (value::kind(table, *src_pt), value::kind(table, *dst_pt))
                    {
                        if !table.is_zst(*element)
                            && table.peeled(*element) == table.peeled(*slice_elem)
                        {
                            return Some(());
                        }
                    }
                    None
                }
                (
                    TypeKind::RawPointer {
                        pointee: src_pt, ..
                    },
                    TypeKind::RawPointer {
                        pointee: dst_pt, ..
                    },
                ) => {
                    if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
                        return (*src_pt == *dst_pt
                            && classify_fat_str_cast(table, input.str_repr, from_ty, to_ty)
                                == Some(FatStrCast::Identity))
                        .then_some(());
                    }
                    if *src_pt == *dst_pt {
                        return Some(());
                    }
                    if let Some(TypeKind::Array { element, length }) = value::kind(table, *src_pt) {
                        if *length > 0
                            && !table.is_zst(*element)
                            && table.peeled(*element) == table.peeled(*dst_pt)
                        {
                            return Some(());
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        CastKind::PtrToPtr => screen_ptr_to_ptr(table, input.str_repr, from_ty, to_ty),
        CastKind::Transmute => screen_transmute(table, input.str_repr, from_ty, to_ty),
        CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance
        | CastKind::FnPtrToPtr
        | CastKind::DynUpcast { .. } => None,
    }
}

/// Conservative O(|projection|) check mirroring `place.rs::try_pod_elem_field_raw_view` so
/// `fast_dev` falls back whenever `&raw const agg.field` might need `__rt.pod_elem_view`.
fn may_trigger_pod_elem_field_raw_view(input: &FastDevInput<'_>, place: &Place) -> bool {
    let table = input.table;
    if table.is_zst(place.ty) || !value::is_slot_pointee(table, place.ty) {
        return false;
    }
    let Some(leaf_size) = value::size_of(table, place.ty).filter(|&s| s > 0) else {
        return false;
    };
    let mut cur_ty = input.body.locals[place.local].ty;
    let mut cur_variant: Option<VariantIdx> = None;
    let mut step_tys: Vec<TypeId> = Vec::with_capacity(place.projection.len());
    let mut field_offsets: Vec<Option<u64>> = Vec::with_capacity(place.projection.len());
    for proj in &place.projection {
        step_tys.push(cur_ty);
        match *proj {
            Projection::Downcast { variant } => {
                cur_variant = Some(variant);
                field_offsets.push(None);
            }
            Projection::OpaqueCast(ty) => {
                cur_ty = ty;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Deref => {
                let Some(pt) = value::pointee_of(table, table.peeled(cur_ty)) else {
                    return true;
                };
                cur_ty = pt;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Index(_) | Projection::ConstantIndex { .. } => {
                let peeled = table.peeled(cur_ty);
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(peeled).map(|d| &d.kind)
                else {
                    return true;
                };
                cur_ty = *element;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Subslice { .. } => {
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Field { field, ty } => {
                if cur_variant.is_some() {
                    field_offsets.push(None);
                } else {
                    field_offsets.push(table.field(cur_ty, None, field).map(|d| d.offset));
                }
                cur_ty = ty;
                cur_variant = None;
            }
            Projection::UnwrapUnsafeBinder(_) => return true,
        }
    }
    let mut suffix_start = place.projection.len();
    while suffix_start > 0
        && matches!(place.projection[suffix_start - 1], Projection::Field { .. })
        && field_offsets[suffix_start - 1].is_some()
    {
        suffix_start -= 1;
    }
    if suffix_start == place.projection.len() {
        return false;
    }
    for k in suffix_start..place.projection.len() {
        let agg_ty = step_tys[k];
        if !table.is_indirect(agg_ty) {
            continue;
        }
        let suffix_byte_offset: u64 = field_offsets[k..].iter().flatten().sum();
        if !suffix_byte_offset.is_multiple_of(leaf_size) {
            continue;
        }
        // `field_ptr` path preserves container_of and skips pod_elem_view (`place.rs:2320`).
        if suffix_byte_offset > 0
            && k > 0
            && matches!(place.projection[k - 1], Projection::Deref)
            && value::is_slot(table, step_tys[k - 1])
        {
            continue;
        }
        // Only homogeneous zero-padding POD aggregates (struct/tuple/array of size >= 2 * leaf_size
        // with size a multiple of leaf_size and no enum/unsized fields) can match `classify_pod_elem_dag`.
        let peeled_agg = table.peeled(agg_ty);
        let Some(agg_size) = value::size_of(table, peeled_agg) else {
            continue;
        };
        if agg_size < leaf_size.saturating_mul(2) || !agg_size.is_multiple_of(leaf_size) {
            continue;
        }
        let is_struct_or_tuple = matches!(
            table.get(peeled_agg).map(|d| &d.kind),
            Some(
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } | TypeKind::Tuple(_)
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. }
            )
        );
        if is_struct_or_tuple {
            // Check whether every non-ZST field is itself a scalar/pointer/struct/tuple/closure (no enum
            // or non-POD). If so, conservatively fall back to full `place.rs` for `pod_elem_view`.
            let fields = match table.get(peeled_agg).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                }) => fields.as_slice(),
                Some(
                    TypeKind::Tuple(_)
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. },
                ) => table
                    .get(peeled_agg)
                    .map_or(&[][..], |d| d.aggregate_fields()),
                _ => &[],
            };
            let all_same_size_or_nested = fields.iter().all(|f| {
                table.is_zst(f.ty)
                    || value::size_of(table, table.peeled(f.ty))
                        .is_some_and(|s| s > 0 && s.is_multiple_of(leaf_size))
            });
            if all_same_size_or_nested {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `ty` could trigger `ptr/cast_aggregate.rs::offset0_strict_prefix_chain`
/// during `*const T as *const ()` erasure (requiring `__rt.note_prefix`).
pub(super) fn has_offset0_strict_prefix(table: &TypeTable, ty: TypeId) -> bool {
    let outer = table.peeled(ty);
    let Some(outer_size) = value::size_of(table, outer) else {
        return true;
    };
    let Some(desc) = table.get(outer) else {
        return true;
    };
    if desc.candidate().is_special_repr() {
        return false;
    }
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. }
            if desc.aggregate_fields().len() == elems.len() =>
        {
            desc.aggregate_fields()
        }
        _ => return false,
    };
    let Some(first) = fields
        .iter()
        .find(|f| f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent))
    else {
        return false;
    };
    let fty = table.peeled(first.ty);
    let Some(fsize) = value::size_of(table, fty) else {
        return true;
    };
    fsize > 0 && fsize < outer_size
}

pub(super) fn direct_enum_int_tag(table: &TypeTable, ty: TypeId) -> Option<(u32, bool)> {
    match table.enum_repr(table.peeled(ty))? {
        EnumRepr::Wire(WireEnumRepr::Number { width, signed }) => Some((width.bits(), signed)),
        _ => None,
    }
}

pub(super) fn ptr_addr_stride(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    value::size_of(table, elem)
        .filter(|&s| s > 0)
        .or_else(|| value::align_of(table, elem))
        .unwrap_or(1)
        .max(1)
}

pub(super) fn is_fat_str_ptr(
    table: &TypeTable,
    str_repr: crate::lower::StrWireRepr,
    ty: TypeId,
) -> bool {
    value::is_mut_str_ptr(table, ty) || (str_repr.is_fat() && value::is_const_str_ptr(table, ty))
}

pub(super) fn is_any_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    value::pointee_of(table, ty).is_some_and(|pt| value::is_str(table, pt))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FatStrCast {
    Identity,
    DataSlot,
}

pub(super) fn classify_fat_str_cast(
    table: &TypeTable,
    str_repr: crate::lower::StrWireRepr,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<FatStrCast> {
    if !str_repr.is_fat() {
        return None;
    }
    let from_pt = value::pointee_of(table, from_ty)?;
    let to_pt = value::pointee_of(table, to_ty)?;
    let from_str = value::is_str(table, from_pt);
    let to_str = value::is_str(table, to_pt);
    if !from_str && !to_str {
        return None;
    }
    // Fall back on any mutable target (`FatConst -> FatMut` requires `__rt.detach_str_memo`).
    if value::is_mutable_ptr(table, to_ty) {
        return None;
    }
    match (from_str, to_str) {
        (true, true) => Some(FatStrCast::Identity),
        (true, false) => match value::kind(table, to_pt) {
            Some(TypeKind::Slice(elem)) if value::is_u8(table, *elem) => Some(FatStrCast::Identity),
            _ if value::is_raw(table, to_ty)
                && (value::is_u8(table, to_pt) || table.is_zst(to_pt)) =>
            {
                Some(FatStrCast::DataSlot)
            }
            _ => None,
        },
        (false, true) => match value::kind(table, from_pt) {
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem) => Some(FatStrCast::Identity),
            _ => None,
        },
        (false, false) => None,
    }
}

/// Screens `CastKind::PtrToPtr` against exact safe fast-path cases matching `lower/js/rvalue/cast.rs`
/// and `lower/js/ptr/cast.rs`.
fn screen_ptr_to_ptr(
    table: &TypeTable,
    str_repr: crate::lower::StrWireRepr,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<()> {
    if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
        return classify_fat_str_cast(table, str_repr, from_ty, to_ty).map(|_| ());
    }
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return Some(());
    };
    if table.unsized_tail(from_pt).is_some()
        || table.unsized_tail(to_pt).is_some()
        || table.crosses_transparent_union(from_pt)
        || table.crosses_transparent_union(to_pt)
    {
        return None;
    }
    let from = table.peeled(from_pt);
    let to = table.peeled(to_pt);
    // Same-principal `dyn` pointer cast.
    if let (
        Some(TypeKind::Dynamic { principal: a, .. }),
        Some(TypeKind::Dynamic { principal: b, .. }),
    ) = (value::kind(table, from), value::kind(table, to))
    {
        return (a == b || b.is_none()).then_some(());
    }
    // Same peeled pointee (e.g. `*const T -> *mut T`, `&T -> *const T`).
    if from == to {
        return Some(());
    }
    // `*const [T] -> *const T` (`slice.as_ptr()`): identity when peeled element == `to`.
    if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
        if table.peeled(*elem) == to {
            return Some(());
        }
    }
    // Erasure to `*const ()` / `*mut ()`.
    if table.is_zst(to) {
        if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
            if table.is_zst(*elem) {
                return Some(());
            }
            return None;
        }
        if matches!(
            value::kind(table, from),
            Some(TypeKind::Array { .. } | TypeKind::Dynamic { .. })
        ) {
            return None;
        }
        let size = value::size_of(table, from)?;
        if table.is_indirect(from) {
            if !value::is_slot_pointee(table, from) || has_offset0_strict_prefix(table, from) {
                return None;
            }
            return Some(());
        }
        let _ = size;
        return Some(());
    }
    // Restoration from `*const ()` / `*mut ()` to sized non-ZST `*const T` (`__rt.thin`).
    if table.is_zst(from) && value::size_of(table, to).is_some() && !table.is_zst(to) {
        return Some(());
    }
    None
}

/// Screens `CastKind::Transmute` against exact safe fast-path cases matching `lower/js/unsize.rs`.
fn screen_transmute(
    table: &TypeTable,
    str_repr: crate::lower::StrWireRepr,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<()> {
    if table.crosses_transparent_union(from_ty) || table.crosses_transparent_union(to_ty) {
        return None;
    }
    let from = table.peeled(from_ty);
    let to = table.peeled(to_ty);
    if from_ty == to_ty || from == to {
        return Some(());
    }
    if table.is_zst(to_ty) {
        return Some(());
    }
    if is_any_str_ptr(table, from) || is_any_str_ptr(table, to) {
        return classify_fat_str_cast(table, str_repr, from, to).map(|_| ());
    }
    // Reject single-field indirect struct wrapper transmutes handled by `unwrap_wrappers` /
    // `target_wrappers` (they have `peeled != inner` when not `repr(transparent)`).
    // Only handle direct primitive/enum/fnptr/pointer pairs here.
    if let (Some((_, fb)), Some((_, tb))) = (table.int_info(from), table.int_info(to)) {
        return (fb == tb).then_some(());
    }
    if value::is_bool(table, from) && table.int_info(to).is_some_and(|(_, b)| b == 8) {
        return Some(());
    }
    if table.int_info(from).is_some_and(|(_, b)| b == 8) && value::is_bool(table, to) {
        return Some(());
    }
    if value::is_char(table, from) && table.int_info(to).is_some_and(|(_, b)| b == 32) {
        return Some(());
    }
    if table.int_info(from).is_some_and(|(_, b)| b == 32) && value::is_char(table, to) {
        return Some(());
    }
    // Fieldless `Number` enum <-> integer of matching width.
    if let (Some((ebits, _)), Some((_, ibits))) =
        (direct_enum_int_tag(table, from), table.int_info(to))
    {
        return (ebits == ibits).then_some(());
    }
    if let (Some((_, ibits)), Some((ebits, _))) =
        (table.int_info(from), direct_enum_int_tag(table, to))
    {
        return (ibits == ebits).then_some(());
    }
    // `FnPtr -> FnPtr`.
    if matches!(
        (value::kind(table, from), value::kind(table, to)),
        (Some(TypeKind::FnPtr { .. }), Some(TypeKind::FnPtr { .. }))
    ) {
        return Some(());
    }
    // Thin pointer helpers (`is_thin_ptr`: sized pointee ref/raw or `FnPtr`).
    let is_thin_ptr = |ty: TypeId| -> bool {
        match value::kind(table, ty) {
            Some(TypeKind::FnPtr { .. }) => true,
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                !value::is_str(table, *pointee)
                    && table.unsized_tail(*pointee).is_none()
                    && table
                        .get(table.peeled(*pointee))
                        .is_some_and(|d| d.layout.is_sized())
            }
            _ => false,
        }
    };
    // `Alignment` (`Number` enum `u32`) -> thin raw pointer (`NonNull::dangling()`).
    // `enum -> fn()` and `enum -> &T` fall back to SSA so `__rt.resolve_addr` resolves exposed
    // provenance and adapts indirect references.
    if direct_enum_int_tag(table, from) == Some((32, false))
        && value::is_raw(table, to)
        && is_thin_ptr(to)
    {
        return Some(());
    }
    // All `int` (`usize`/`u32`/`isize`/`i32`) -> thin pointer (`*const T`, `&T`, `fn()`)
    // transmutes fall back to SSA so `__rt.resolve_addr` resolves exposed provenance.
    // Thin pointer -> `u32`/`i32`/`usize`/`isize`.
    if is_thin_ptr(from) && table.int_info(to).is_some_and(|(_, b)| b == 32) {
        return Some(());
    }
    // Pointer <-> Pointer (`Ref` / `RawPointer`).
    if let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    {
        if table.unsized_tail(from_pt).is_some()
            || table.unsized_tail(to_pt).is_some()
            || table.crosses_transparent_union(from_pt)
            || table.crosses_transparent_union(to_pt)
        {
            return None;
        }
        let from_shape = table.peeled(from_pt);
        let to_shape = table.peeled(to_pt);
        // Same-principal `dyn` pointers.
        if let (
            Some(TypeKind::Dynamic { principal: a, .. }),
            Some(TypeKind::Dynamic { principal: b, .. }),
        ) = (value::kind(table, from_shape), value::kind(table, to_shape))
        {
            return (a == b || b.is_none()).then_some(());
        }
        let from_is_ref = !value::is_raw(table, from);
        let to_is_ref = !value::is_raw(table, to);
        // `preserve_ref` fast paths (`unsize.rs:493-500`):
        if from_is_ref
            && ((to_is_ref && from_shape == to_shape)
                || (!to_is_ref
                    && table.is_zst(to_pt)
                    && value::is_slot_pointee(table, from_pt)
                    && table.is_indirect(from_pt)))
        {
            return Some(());
        }
        // Reject `RawPtr -> Ref` when `to_pt` is indirect & sized (needs `raw_to_ref` unbox/array/pod logic).
        if to_is_ref && value::is_slot_pointee(table, to_pt) && table.is_indirect(to_pt) {
            return None;
        }
        // Reject array refs/ptrs in transmute (need `unwindow` / `flat_array_shape`).
        if matches!(value::kind(table, from_shape), Some(TypeKind::Array { .. }))
            || matches!(value::kind(table, to_shape), Some(TypeKind::Array { .. }))
        {
            return None;
        }
        return screen_ptr_to_ptr(table, str_repr, from, to);
    }
    None
}

fn screen_binary(
    table: &TypeTable,
    interns: &Interns,
    op: BinaryOp,
    lhs_ty: TypeId,
    rhs_ty: TypeId,
    dest_ty: TypeId,
) -> Option<()> {
    match op {
        BinaryOp::Offset => {
            let TypeKind::RawPointer { pointee, .. } = table.get(table.peeled(lhs_ty))?.kind else {
                return None;
            };
            if table.int_info(rhs_ty).is_none() || table.int_repr(rhs_ty) != IntRepr::Number {
                return None;
            }
            let pt_peeled = table.peeled(pointee);
            if table.crosses_transparent_union(pointee)
                || !table.get(pt_peeled)?.layout.is_sized()
                || matches!(
                    table.get(pt_peeled).map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                )
            {
                return None;
            }
            Some(())
        }
        BinaryOp::Cmp => {
            if table.int_info(lhs_ty).is_none()
                && !value::is_bool(table, lhs_ty)
                && !value::is_char(table, lhs_ty)
            {
                return None;
            }
            // Verify `dest_ty` is `Ordering` with Less/Equal/Greater variants.
            let variants = value::enum_variants(table, dest_ty);
            let has = |w: &str| {
                variants
                    .iter()
                    .any(|v| value::variant_name(interns, v) == w)
            };
            (has("Less") && has("Equal") && has("Greater")).then_some(())
        }
        BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
            table.int_info(lhs_ty).map(|_| ())
        }
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            let ok = table.int_info(lhs_ty).is_some()
                || value::float_bits(table, lhs_ty).is_some()
                || value::is_bool(table, lhs_ty)
                || value::is_char(table, lhs_ty);
            ok.then_some(())
        }
        BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if table.int_info(lhs_ty).is_none() || table.int_info(rhs_ty).is_none() {
                return None;
            }
            Some(())
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            let ok = table.int_info(lhs_ty).is_some() || value::is_bool(table, lhs_ty);
            ok.then_some(())
        }
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::Div
        | BinaryOp::Rem => {
            let ok = table.int_info(lhs_ty).is_some() || value::float_bits(table, lhs_ty).is_some();
            ok.then_some(())
        }
    }
}

fn is_ordering_enum(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if !matches!(
        table.enum_repr(peeled),
        Some(EnumRepr::Wire(
            WireEnumRepr::Number { .. } | WireEnumRepr::Tag { .. }
        ))
    ) {
        return false;
    }
    let variants = value::enum_variants(table, ty);
    let has = |w: &str| {
        variants
            .iter()
            .any(|v| value::variant_name(interns, v) == w)
    };
    has("Less") && has("Equal") && has("Greater")
}

fn resolve_option_variants(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(OptionVariants, TypeId)> {
    let peeled = table.peeled(ty);
    if !matches!(
        table.enum_repr(peeled),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    ) {
        return None;
    }
    let variants = table.variants(peeled);
    let none_pos = variants
        .iter()
        .position(|v| value::variant_name(interns, v) == "None")?;
    let some_pos = variants
        .iter()
        .position(|v| value::variant_name(interns, v) == "Some")?;
    let none_v = variants.get(none_pos)?;
    if none_v
        .fields
        .iter()
        .any(|f| !matches!(f.key, FieldKey::Transparent))
    {
        return None;
    }
    let some_v = variants.get(some_pos)?;
    let mut payload_fields = some_v
        .fields
        .iter()
        .filter(|f| !matches!(f.key, FieldKey::Transparent));
    let payload = payload_fields.next()?;
    if payload_fields.next().is_some() {
        return None;
    }
    let FieldKey::Name(key_id) = payload.key else {
        return None;
    };
    let some_field_key = interns.str(key_id)?.to_owned();
    Some((
        OptionVariants {
            none_idx: VariantIdx(none_pos as u32),
            some_idx: VariantIdx(some_pos as u32),
            some_field_key,
        },
        payload.ty,
    ))
}

fn classify_str_range(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StrRangeKind> {
    let fields = table.struct_fields(table.peeled(ty))?;
    let mut names: Vec<&str> = Vec::with_capacity(fields.len());
    for field in fields {
        let FieldKey::Name(id) = field.key else {
            return None;
        };
        if table.int_info(field.ty).is_none() || table.int_repr(field.ty) != IntRepr::Number {
            return None;
        }
        names.push(interns.str(id)?);
    }
    match names.as_slice() {
        [] => Some(StrRangeKind::Full),
        ["start", "end"] => Some(StrRangeKind::Bounds),
        ["start"] => Some(StrRangeKind::From),
        ["end"] => Some(StrRangeKind::To),
        _ => None,
    }
}

fn classify_bstr_call(
    table: &TypeTable,
    interns: &Interns,
    op: StandardOperation,
    call: &Call,
) -> Option<BstrCallPlan> {
    if call.target.is_none() || !matches!(call.callee, Callee::Direct(_)) {
        return None;
    }
    let is_str = |ty: TypeId| crate::lower::bstr::is_str_pointer(table, ty);
    let is_num_int =
        |ty: TypeId| table.int_info(ty).is_some() && table.int_repr(ty) == IntRepr::Number;
    let args = call.arguments.as_slice();
    let dest_ty = call.destination.ty;

    match (op, args) {
        (StandardOperation::StrLen, [s]) if is_str(s.ty) && is_num_int(dest_ty) => {
            Some(BstrCallPlan::Len)
        }
        (StandardOperation::StrByteAt, [s, idx])
            if is_str(s.ty) && is_num_int(idx.ty) && is_num_int(dest_ty) =>
        {
            Some(BstrCallPlan::ByteAt)
        }
        (StandardOperation::StrSliceUnchecked, [s, start, end])
            if is_str(s.ty) && is_num_int(start.ty) && is_num_int(end.ty) && is_str(dest_ty) =>
        {
            Some(BstrCallPlan::SliceUnchecked)
        }
        (StandardOperation::StrEq, [a, b])
            if is_str(a.ty) && is_str(b.ty) && value::is_bool(table, dest_ty) =>
        {
            Some(BstrCallPlan::Eq)
        }
        (StandardOperation::StrEqIgnoreAsciiCase, [a, b])
            if is_str(a.ty) && is_str(b.ty) && value::is_bool(table, dest_ty) =>
        {
            Some(BstrCallPlan::Helper2(ShimHelper::StrEqIgnoreAsciiCase))
        }
        (StandardOperation::StrTrim, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::BstrTrim))
        }
        (StandardOperation::StrTrimStart, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::BstrTrimStart))
        }
        (StandardOperation::StrTrimEnd, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::BstrTrimEnd))
        }
        (StandardOperation::StrTrimAscii, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::StrTrimAscii))
        }
        (StandardOperation::StrTrimAsciiStart, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::StrTrimAsciiStart))
        }
        (StandardOperation::StrTrimAsciiEnd, [s]) if is_str(s.ty) && is_str(dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::StrTrimAsciiEnd))
        }
        (StandardOperation::StrIsAscii, [s]) if is_str(s.ty) && value::is_bool(table, dest_ty) => {
            Some(BstrCallPlan::Helper1(ShimHelper::BstrIsAscii))
        }
        (StandardOperation::SliceIsAscii, [bytes]) if value::is_bool(table, dest_ty) => {
            let is_byte_slice_ref = matches!(
                table.get(table.peeled(bytes.ty)).map(|d| &d.kind),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: false,
                }) if matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
                )
            );
            is_byte_slice_ref.then_some(BstrCallPlan::Helper1(ShimHelper::BytesIsAscii))
        }
        (StandardOperation::StrIsCharBoundary, [s, idx])
            if is_str(s.ty) && is_num_int(idx.ty) && value::is_bool(table, dest_ty) =>
        {
            Some(BstrCallPlan::Helper2(ShimHelper::BstrBoundary))
        }
        (
            StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrContains,
            [s, pat],
        ) if is_str(s.ty) && value::is_bool(table, dest_ty) => {
            let pat_is_char = if is_str(pat.ty) {
                false
            } else if value::is_char(table, pat.ty) {
                true
            } else {
                return None;
            };
            let method = match op {
                StandardOperation::StrStartsWith => "startsWith",
                StandardOperation::StrEndsWith => "endsWith",
                _ => "includes",
            };
            Some(BstrCallPlan::SearchBool {
                method,
                pat_is_char,
            })
        }
        (StandardOperation::StrFind | StandardOperation::StrRFind, [s, pat]) if is_str(s.ty) => {
            let pat_is_char = if is_str(pat.ty) {
                false
            } else if value::is_char(table, pat.ty) {
                true
            } else {
                return None;
            };
            let (option, payload_ty) = resolve_option_variants(table, interns, dest_ty)?;
            if !is_num_int(payload_ty) {
                return None;
            }
            let method = if op == StandardOperation::StrFind {
                "indexOf"
            } else {
                "lastIndexOf"
            };
            Some(BstrCallPlan::Find {
                method,
                pat_is_char,
                option,
            })
        }
        (StandardOperation::StrCmp, [a, b])
            if is_str(a.ty) && is_str(b.ty) && is_ordering_enum(table, interns, dest_ty) =>
        {
            Some(BstrCallPlan::Cmp)
        }
        (StandardOperation::StrPartialCmp, [a, b]) if is_str(a.ty) && is_str(b.ty) => {
            let (option, ordering_ty) = resolve_option_variants(table, interns, dest_ty)?;
            is_ordering_enum(table, interns, ordering_ty).then_some(BstrCallPlan::PartialCmp {
                option,
                ordering_ty,
            })
        }
        (StandardOperation::StrStripPrefix | StandardOperation::StrStripSuffix, [s, pat])
            if is_str(s.ty) =>
        {
            let pat_is_char = if is_str(pat.ty) {
                false
            } else if value::is_char(table, pat.ty) {
                true
            } else {
                return None;
            };
            let (option, payload_ty) = resolve_option_variants(table, interns, dest_ty)?;
            is_str(payload_ty).then_some(BstrCallPlan::Strip {
                is_prefix: op == StandardOperation::StrStripPrefix,
                pat_is_char,
                option,
            })
        }
        (StandardOperation::StrSplitOnce | StandardOperation::StrRsplitOnce, [s, pat])
            if is_str(s.ty) =>
        {
            let pat_is_char = if is_str(pat.ty) {
                false
            } else if value::is_char(table, pat.ty) {
                true
            } else {
                return None;
            };
            let (option, payload_ty) = resolve_option_variants(table, interns, dest_ty)?;
            let is_str_pair = matches!(
                table.get(table.peeled(payload_ty)).map(|d| &d.kind),
                Some(TypeKind::Tuple(elems))
                    if elems.len() == 2 && is_str(elems[0]) && is_str(elems[1])
            );
            is_str_pair.then_some(BstrCallPlan::SplitOnce {
                method: if op == StandardOperation::StrSplitOnce {
                    "indexOf"
                } else {
                    "lastIndexOf"
                },
                pat_is_char,
                option,
            })
        }
        (StandardOperation::StrGet, [s, range]) if is_str(s.ty) => {
            let range = classify_str_range(table, interns, range.ty)?;
            let (option, payload_ty) = resolve_option_variants(table, interns, dest_ty)?;
            is_str(payload_ty).then_some(BstrCallPlan::Get { range, option })
        }
        (StandardOperation::StrIndex, [s, range]) if is_str(s.ty) && is_str(dest_ty) => {
            let range = classify_str_range(table, interns, range.ty)?;
            Some(BstrCallPlan::Index { range })
        }
        _ => None,
    }
}

impl Screener<'_> {
    fn screen_call(
        &mut self,
        bb: mires_object::jir::semantic::BlockId,
        call: &Call,
        moved_since_init: &mut BTreeSet<LocalId>,
    ) -> Option<Option<LocArg>> {
        let input = self.input;
        let table = input.table;
        if call.semantic.is_host() {
            return None;
        }
        if !input.str_repr.is_fat() {
            if let Some(op) = call.semantic.standard().filter(|op| op.is_str()) {
                if let Some(plan) = classify_bstr_call(table, input.interns, op, call) {
                    let loc_arg = if matches!(
                        plan,
                        BstrCallPlan::Index { range } if range != StrRangeKind::Full
                    ) {
                        let Callee::Direct(direct) = &call.callee else {
                            return None;
                        };
                        let link_name = input.interns.str(direct.link_name)?;
                        if link_name.is_empty() || host::is_marker_name(link_name) {
                            return None;
                        }
                        self.referenced_globals.insert(link_name.to_owned());
                        self.resolve_call_loc_arg(call)?
                    } else {
                        None
                    };
                    self.bstr_call_plans.insert(bb, plan);
                    for arg in &call.arguments {
                        self.screen_operand(arg, moved_since_init)?;
                    }
                    if call.target.is_some() {
                        self.screen_place(&call.destination, PlaceAccess::Write, moved_since_init)?;
                    }
                    return Some(loc_arg);
                }
                if matches!(
                    op,
                    StandardOperation::StrByteAt | StandardOperation::StrSliceUnchecked
                ) {
                    return None;
                }
            }
        }

        let mut intrinsic_loc: Option<LocArg> = None;
        match &call.callee {
            Callee::Direct(direct) => {
                let link_name = input.interns.str(direct.link_name)?;
                if link_name.is_empty() || host::is_marker_name(link_name) {
                    return None;
                }
                // Fall back to SSA for tail-position direct self-recursive calls so self-TCO
                // eliminates stack frames in `dev` builds while keeping non-tail recursion fast.
                if link_name == input.name.as_str()
                    && is_potential_self_tail_call(input.body, input.table, call)
                {
                    return None;
                }
                self.referenced_globals.insert(link_name.to_owned());
            }
            Callee::Foreign { symbol, .. } => {
                let name = input.interns.str(*symbol)?;
                if name.is_empty() {
                    return None;
                }
                self.referenced_globals.insert(name.to_owned());
            }
            Callee::Indirect { function, .. } => {
                self.screen_operand(function, moved_since_init)?;
            }
            Callee::Virtual { .. } => {
                let recv = call.arguments.first()?;
                let recv_peeled = table.peeled(recv.ty);
                let pointee = match table.get(recv_peeled)?.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        pointee
                    }
                    _ => return None,
                };
                if !matches!(
                    table.get(table.peeled(pointee)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return None;
                }
            }
            Callee::Runtime { member, .. } => {
                let member_name = input.interns.str(*member)?;
                if member_name.is_empty()
                    || !is_plain_ident(member_name)
                    || member_name == ShimHelper::Dealloc.js_name()
                {
                    return None;
                }
                if let Some((_, arity)) = math_runtime_method(member_name) {
                    if call.arguments.len() != arity
                        || !call
                            .arguments
                            .iter()
                            .all(|a| value::float_bits(table, a.ty).is_some())
                        || (call.target.is_some()
                            && value::float_bits(table, call.destination.ty).is_none())
                    {
                        return None;
                    }
                } else if member_name.starts_with("__mires_math_") {
                    return None;
                }
                // `emit_runtime_call` applies host-boundary string conversions (`bstr_in`/`bstr_out`
                // or `bstr_utf8_bytes`/`fstr_out`) in both `fat_str = false` and `fat_str = true`.
                if call
                    .arguments
                    .iter()
                    .any(|a| crate::lower::bstr::reaches_str(table, a.ty))
                {
                    return None;
                }
                if call.target.is_some()
                    && crate::lower::bstr::reaches_str(table, call.destination.ty)
                {
                    return None;
                }
            }
            Callee::Intrinsic { name, types, .. } => {
                let iname = input.interns.str(*name)?;
                intrinsic_loc = self.screen_intrinsic(bb, iname, types, call)?;
            }
            Callee::Nop => {}
        }

        let loc_arg = match &call.callee {
            Callee::Nop => None,
            Callee::Intrinsic { .. } => intrinsic_loc,
            _ => self.resolve_call_loc_arg(call)?,
        };

        for arg in &call.arguments {
            self.screen_operand(arg, moved_since_init)?;
        }

        if call.target.is_some() {
            self.screen_place(&call.destination, PlaceAccess::Write, moved_since_init)?;
        }
        Some(loc_arg)
    }

    fn screen_intrinsic(
        &mut self,
        bb: mires_object::jir::semantic::BlockId,
        name: &str,
        types: &[TypeId],
        call: &Call,
    ) -> Option<Option<LocArg>> {
        let input = self.input;
        let table = input.table;
        match name {
            "cold_path"
            | "assume"
            | "breakpoint"
            | "prefetch_read_data"
            | "prefetch_write_data"
            | "prefetch_read_instruction"
            | "prefetch_write_instruction"
            | "forget"
            | "abort"
            | "abort_immediate"
            | "unreachable"
            | "is_val_statically_known"
            | "ub_checks"
            | "contract_checks"
            | "overflow_checks"
            | "overflow_checks_on" => Some(None),
            "likely" | "unlikely" | "black_box" | "rustc_peek" => {
                (call.arguments.len() == 1).then_some(None)
            }
            "select_unpredictable" => (call.arguments.len() == 3).then_some(None),
            "integer_min" | "integer_max" | "wrapping_add" | "wrapping_sub" | "wrapping_mul"
            | "unchecked_add" | "unchecked_sub" | "unchecked_mul" | "unchecked_div"
            | "unchecked_rem" | "exact_div" | "saturating_add" | "saturating_sub" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let a_info = table.int_info(call.arguments[0].ty)?;
                let b_info = table.int_info(call.arguments[1].ty)?;
                let d_info = table.int_info(call.destination.ty)?;
                (a_info == b_info && a_info == d_info).then_some(None)
            }
            "disjoint_bitor" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                if value::is_bool(table, call.arguments[0].ty)
                    && value::is_bool(table, call.arguments[1].ty)
                    && value::is_bool(table, call.destination.ty)
                {
                    return Some(None);
                }
                let a_info = table.int_info(call.arguments[0].ty)?;
                let b_info = table.int_info(call.arguments[1].ty)?;
                let d_info = table.int_info(call.destination.ty)?;
                (a_info == b_info && a_info == d_info).then_some(None)
            }
            "unchecked_shl" | "unchecked_shr" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let a_info = table.int_info(call.arguments[0].ty)?;
                let _b_info = table.int_info(call.arguments[1].ty)?;
                let d_info = table.int_info(call.destination.ty)?;
                (a_info == d_info).then_some(None)
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let a_info = table.int_info(call.arguments[0].ty)?;
                let b_info = table.int_info(call.arguments[1].ty)?;
                if a_info != b_info {
                    return None;
                }
                let Some(TypeKind::Tuple(elems)) = table
                    .get(table.peeled(call.destination.ty))
                    .map(|d| &d.kind)
                else {
                    return None;
                };
                if elems.len() != 2
                    || table.int_info(elems[0]) != Some(a_info)
                    || !value::is_bool(table, elems[1])
                {
                    return None;
                }
                Some(None)
            }
            "three_way_compare" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let a_ty = call.arguments[0].ty;
                let b_ty = call.arguments[1].ty;
                let same_operand = (table.int_info(a_ty).is_some()
                    && table.int_info(a_ty) == table.int_info(b_ty))
                    || (value::is_bool(table, a_ty) && value::is_bool(table, b_ty))
                    || (value::is_char(table, a_ty) && value::is_char(table, b_ty));
                (same_operand && is_ordering_enum(table, input.interns, call.destination.ty))
                    .then_some(None)
            }
            "rotate_left" | "rotate_right" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let a_info = table.int_info(call.arguments[0].ty)?;
                let _b_info = table.int_info(call.arguments[1].ty)?;
                let d_info = table.int_info(call.destination.ty)?;
                (a_info == d_info && table.int_repr(call.arguments[1].ty) == IntRepr::Number)
                    .then_some(None)
            }
            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop" => {
                if call.arguments.len() != 1 {
                    return None;
                }
                let a_ty = call.arguments[0].ty;
                let d_ty = call.destination.ty;
                table.int_info(a_ty)?;
                table.int_info(d_ty)?;
                (table.int_repr(a_ty) == IntRepr::Number && table.int_repr(d_ty) == IntRepr::Number)
                    .then_some(None)
            }
            "bswap" | "bitreverse" => {
                if call.arguments.len() != 1 {
                    return None;
                }
                let a_ty = call.arguments[0].ty;
                let d_ty = call.destination.ty;
                let a_info = table.int_info(a_ty)?;
                let d_info = table.int_info(d_ty)?;
                (a_info == d_info && table.int_repr(a_ty) == IntRepr::Number).then_some(None)
            }
            "ptr_metadata" => {
                if call.arguments.len() != 1 {
                    return None;
                }
                let pointee = value::pointee_of(table, call.arguments[0].ty)?;
                let pt_peeled = table.peeled(pointee);
                match &table.get(pt_peeled)?.kind {
                    TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. } => Some(None),
                    _ if table.get(pt_peeled)?.layout.is_sized() => Some(None),
                    _ => None,
                }
            }
            "arith_offset" => {
                if call.arguments.len() != 2 {
                    return None;
                }
                let TypeKind::RawPointer { pointee, .. } =
                    table.get(table.peeled(call.arguments[0].ty))?.kind
                else {
                    return None;
                };
                let count_ty = call.arguments[1].ty;
                if table.int_info(count_ty).is_none() || table.int_repr(count_ty) != IntRepr::Number
                {
                    return None;
                }
                let pt_peeled = table.peeled(pointee);
                if table.crosses_transparent_union(pointee)
                    || !table.get(pt_peeled)?.layout.is_sized()
                    || matches!(
                        table.get(pt_peeled).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    )
                {
                    return None;
                }
                value::size_of(table, pointee)?;
                Some(None)
            }
            "type_name" => {
                if !call.arguments.is_empty() {
                    return None;
                }
                let ty = *types.first()?;
                let name_id = table.get(ty)?.name?;
                let _ = input.interns.str(name_id)?;
                if call.target.is_some() && !value::is_const_str_ptr(table, call.destination.ty) {
                    return None;
                }
                Some(None)
            }
            "assert_inhabited" => (!types.is_empty()).then_some(None),
            "size_of" => {
                let ty = *types.first()?;
                value::size_of(table, ty)?;
                table.int_info(call.destination.ty)?;
                Some(None)
            }
            "align_of" => {
                let ty = *types.first()?;
                value::align_of(table, ty)?;
                table.int_info(call.destination.ty)?;
                Some(None)
            }
            "variant_count" => {
                let _ = *types.first()?;
                table.int_info(call.destination.ty)?;
                Some(None)
            }
            "needs_drop" => {
                let ty = *types.first()?;
                table.get(ty)?;
                Some(None)
            }
            "caller_location" => {
                let loc = match call.track_caller {
                    CallerLocation::Site(fact_id) => {
                        let fact = input.interns.source_fact(fact_id)?.clone();
                        self.ensure_location_site(fact)?
                    }
                    CallerLocation::Forward => {
                        if !input.body.signature.abi.caller_location {
                            return None;
                        }
                        LocArg::Forward
                    }
                    CallerLocation::None | CallerLocation::NotTracked => {
                        if input.body.signature.abi.caller_location {
                            LocArg::Forward
                        } else {
                            let origin = input.origins?.terminator(bb)?;
                            let fact = input.interns.source_fact(origin.source?)?.clone();
                            self.ensure_location_site(fact)?
                        }
                    }
                };
                Some(Some(loc))
            }
            _ => {
                let fl = classify_float_intrinsic(name)?;
                let (arity, req_bits) = match fl {
                    FloatIntrinsic::UnaryMath { bits, .. }
                    | FloatIntrinsic::Exp2 { bits }
                    | FloatIntrinsic::Round { bits } => (1, Some(bits)),
                    FloatIntrinsic::BinaryMath { bits, .. }
                    | FloatIntrinsic::MinMaxNumberNsz { bits, .. } => (2, Some(bits)),
                    FloatIntrinsic::Fma { bits } => (3, Some(bits)),
                    FloatIntrinsic::FastBinOp(_) => (2, None),
                };
                if call.arguments.len() != arity {
                    return None;
                }
                let expected = match req_bits {
                    Some(b) => b,
                    None => value::float_bits(table, call.arguments[0].ty)?,
                };
                let ok = call
                    .arguments
                    .iter()
                    .all(|a| value::float_bits(table, a.ty) == Some(expected))
                    && value::float_bits(table, call.destination.ty) == Some(expected);
                ok.then_some(None)
            }
        }
    }

    fn ensure_location_site(&mut self, fact: SourceFact) -> Option<LocArg> {
        let _keys = self
            .location_keys
            .resolve(self.input.table, self.input.interns)?;
        Some(LocArg::Site(fact))
    }

    /// Resolves the optional trailing caller `Location` argument for `call`, matching
    /// `lower/js/call/mod.rs::caller_location_argument` 1:1.
    fn resolve_call_loc_arg(&mut self, call: &Call) -> Option<Option<LocArg>> {
        let input = self.input;
        match call.track_caller {
            CallerLocation::NotTracked => return Some(None),
            CallerLocation::Forward => {
                if !input.body.signature.abi.caller_location {
                    return None;
                }
                return Some(Some(LocArg::Forward));
            }
            CallerLocation::Site(fact_id) => {
                let fact = input.interns.source_fact(fact_id)?.clone();
                let loc = self.ensure_location_site(fact)?;
                return Some(Some(loc));
            }
            CallerLocation::None => {}
        }
        if !input.body.signature.abi.caller_location {
            return Some(None);
        }
        match &call.callee {
            Callee::Direct(direct) => {
                let Some(entry) = input.items.get(&direct.item) else {
                    // Matches `call/mod.rs:883-889`: unemitted callee in an unreachable branch inside
                    // a `#[track_caller]` body forwards `$loc`.
                    return Some(Some(LocArg::Forward));
                };
                let params = entry.params?;
                if params != call.arguments.len() + usize::from(entry.caller_location) {
                    return None;
                }
                Some(entry.caller_location.then_some(LocArg::Forward))
            }
            Callee::Foreign { .. } | Callee::Runtime { .. } | Callee::Indirect { .. } => Some(None),
            _ => None,
        }
    }

    fn resolve_assert_plan(
        &mut self,
        bb: mires_object::jir::semantic::BlockId,
        msg: &AssertMessage,
        track_caller: CallerLocation,
    ) -> Option<AssertPlan> {
        let input = self.input;
        let lang_fn = assert_lang_fn(msg);
        let deps = summary_deps(input);
        let candidates: Vec<&JsName> = deps
            .iter()
            .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
            .collect();
        match candidates.as_slice() {
            [] => Some(AssertPlan::Abort(assert_abort_message(msg))),
            [panic_fn] => {
                let loc = match track_caller {
                    CallerLocation::Site(id) => {
                        let fact = input.interns.source_fact(id)?.clone();
                        self.ensure_location_site(fact)?
                    }
                    CallerLocation::Forward => {
                        if !input.body.signature.abi.caller_location {
                            return None;
                        }
                        LocArg::Forward
                    }
                    CallerLocation::None | CallerLocation::NotTracked => {
                        if input.body.signature.abi.caller_location {
                            LocArg::Forward
                        } else {
                            let origin = input.origins?.terminator(bb)?;
                            let fact = input.interns.source_fact(origin.source?)?.clone();
                            self.ensure_location_site(fact)?
                        }
                    }
                };
                self.referenced_globals.insert(panic_fn.as_str().to_owned());
                Some(AssertPlan::LangCall {
                    panic_fn: (*panic_fn).clone(),
                    loc,
                })
            }
            _ => None,
        }
    }
}

/// Resolves `core::panic::Location`'s `(file, line, col)` field keys, preferring an authentic
/// `core::panic::Location` path (matching `lower/js/constant.rs::try_unique_core_location_keys`)
/// and falling back to unanimous `Location`-shaped structs in `table`, returning `None` on
/// ambiguity so `fast_dev` falls back cleanly.
fn find_unanimous_location_keys(table: &TypeTable, interns: &Interns) -> Option<LocationKeys> {
    let mut core_found: Option<LocationKeys> = None;
    let mut core_ambiguous = false;
    let mut any_found: Option<LocationKeys> = None;
    let mut any_ambiguous = false;

    for desc in table.iter() {
        let TypeKind::Adt {
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let short_name = interns.str(*name).unwrap_or("");
        let full_name = desc.name.and_then(|id| interns.str(id)).unwrap_or("");
        let is_core_path = matches!(
            full_name,
            "core::panic::location::Location" | "core::panic::Location"
        ) || full_name.starts_with("core::panic::location::Location<")
            || full_name.starts_with("core::panic::Location<");
        if !is_core_path
            && short_name != "Location"
            && full_name != "Location"
            && !full_name.ends_with("::Location")
        {
            continue;
        }
        let non_zst: Vec<_> = fields
            .iter()
            .filter(|f| !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent))
            .collect();
        if non_zst.len() < 3 {
            continue;
        }
        let file_ty = non_zst[0].ty;
        let line_ty = non_zst[1].ty;
        let col_ty = non_zst[2].ty;
        let file_is_mut_str = value::is_mut_str_ptr(table, file_ty);
        let file_is_const_str = value::is_const_str_ptr(table, file_ty);
        if !file_is_mut_str && !file_is_const_str {
            continue;
        }
        if table.int_info(line_ty) != Some((false, 32))
            || table.int_info(col_ty) != Some((false, 32))
        {
            continue;
        }
        let (FieldKey::Name(fk), FieldKey::Name(lk), FieldKey::Name(ck)) =
            (non_zst[0].key, non_zst[1].key, non_zst[2].key)
        else {
            continue;
        };
        let (Some(file_key), Some(line_key), Some(col_key)) =
            (interns.str(fk), interns.str(lk), interns.str(ck))
        else {
            continue;
        };
        if file_key == "__proto__" || line_key == "__proto__" || col_key == "__proto__" {
            return None;
        }
        let cand = LocationKeys {
            file_key: file_key.to_owned(),
            file_is_mut_str,
            line_key: line_key.to_owned(),
            col_key: col_key.to_owned(),
        };
        let merge = |slot: &mut Option<LocationKeys>, ambig: &mut bool, c: &LocationKeys| {
            if let Some(prev) = slot.as_ref() {
                if prev.file_key != c.file_key
                    || prev.file_is_mut_str != c.file_is_mut_str
                    || prev.line_key != c.line_key
                    || prev.col_key != c.col_key
                {
                    *ambig = true;
                }
            } else {
                *slot = Some(c.clone());
            }
        };
        if is_core_path {
            merge(&mut core_found, &mut core_ambiguous, &cand);
        }
        merge(&mut any_found, &mut any_ambiguous, &cand);
    }

    if core_found.is_some() {
        return (!core_ambiguous).then_some(core_found).flatten();
    }
    (!any_ambiguous).then_some(any_found).flatten()
}

pub(super) fn assert_lang_fn(msg: &AssertMessage) -> &'static str {
    use mires_object::jir::semantic::{CoroutineDesugaring, CoroutineKind};
    match msg {
        AssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        AssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        AssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
        AssertMessage::Overflow { op, .. } => match op {
            BinaryOp::Add => "panic_const_add_overflow",
            BinaryOp::Sub => "panic_const_sub_overflow",
            BinaryOp::Mul => "panic_const_mul_overflow",
            BinaryOp::Div => "panic_const_div_overflow",
            BinaryOp::Rem => "panic_const_rem_overflow",
            BinaryOp::Shr => "panic_const_shr_overflow",
            BinaryOp::Shl => "panic_const_shl_overflow",
            _ => "panic_const_generic_overflow",
        },
        AssertMessage::OverflowNeg(_) => "panic_const_neg_overflow",
        AssertMessage::DivisionByZero(_) => "panic_const_div_by_zero",
        AssertMessage::RemainderByZero(_) => "panic_const_rem_by_zero",
        AssertMessage::ResumedAfterReturn(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed",
        },
        AssertMessage::ResumedAfterPanic(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_panic",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_panic",
        },
        AssertMessage::ResumedAfterDrop(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_drop",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_drop",
        },
        AssertMessage::NullPointer => "panic_null_pointer_dereference",
        AssertMessage::NullReference => "panic_null_reference_construction",
    }
}

fn assert_abort_message(msg: &AssertMessage) -> &'static str {
    match msg {
        AssertMessage::BoundsCheck { .. } => "index out of bounds",
        AssertMessage::DivisionByZero(..) => "attempt to divide by zero",
        AssertMessage::RemainderByZero(..) => {
            "attempt to calculate the remainder with a divisor of zero"
        }
        AssertMessage::OverflowNeg(..) => "attempt to negate with overflow",
        AssertMessage::Overflow { .. } => "attempt to compute with overflow",
        _ => "assertion failed",
    }
}

fn allocate_local_names(
    input: &FastDevInput<'_>,
    referenced_globals: &BTreeSet<String>,
) -> (IndexVec<LocalId, String>, Vec<String>, BTreeSet<String>) {
    let mut reserved: BTreeSet<String> = referenced_globals.clone();
    reserved.insert(input.name.as_str().to_owned());
    for builtin in [
        SHIM_NAMESPACE,
        "Math",
        "BigInt",
        "Array",
        "Object",
        "Error",
        "Number",
        "String",
        "Uint32Array",
        "Float32Array",
        "Float64Array",
        "undefined",
        "NaN",
        "Infinity",
        "arguments",
        "eval",
        "$bb",
        "$e",
        "$ex",
        "$loc",
    ] {
        reserved.insert(builtin.to_owned());
    }

    let mut spread_param_names = Vec::new();
    if let Some(spread) = input.body.signature.abi.spread {
        spread_param_names.reserve(usize::from(spread.arity));
        for i in 0..usize::from(spread.arity) {
            let base = format!("$sp{i}");
            let mut candidate = base.clone();
            let mut suffix = 0usize;
            while is_reserved(&candidate) || reserved.contains(&candidate) {
                suffix += 1;
                candidate = format!("{base}${suffix}");
            }
            reserved.insert(candidate.clone());
            spread_param_names.push(candidate);
        }
    }

    let readable = !input.opts.minify().is_enabled();
    let mut names = Vec::with_capacity(input.body.locals.len());

    for (local, _decl) in input.body.locals.iter_enumerated() {
        let base = if readable {
            input
                .origins
                .and_then(|o| o.local(local))
                .and_then(|orig| orig.local_name)
                .and_then(|id| input.interns.str(id))
                .filter(|s| !s.is_empty())
                .map(sanitize_ident)
                .filter(|s| !is_temp_like(s))
                .unwrap_or_else(|| format!("_{}", local.0))
        } else {
            format!("_{}", local.0)
        };
        let mut candidate = base.clone();
        let mut suffix = 0usize;
        while is_reserved(&candidate) || reserved.contains(&candidate) || is_temp_like(&candidate) {
            suffix += 1;
            candidate = format!("{base}${suffix}");
        }
        reserved.insert(candidate.clone());
        names.push(candidate);
    }

    (IndexVec::from(names), spread_param_names, reserved)
}

fn is_temp_like(s: &str) -> bool {
    s.strip_prefix("$t")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

// ---------------------------------------------------------------------------------------------
// Low-level JS formatting utilities
// ---------------------------------------------------------------------------------------------

pub(super) fn write_quoted_bstr(out: &mut String, text: &str) {
    write_js_string(out, text);
}

pub(super) fn write_quoted_host_str(out: &mut String, text: &str) {
    write_utf16_js_string(out, text);
}

pub(super) fn write_prop_access(out: &mut String, base: &str, key: &str) {
    out.push_str(base);
    if is_plain_ident(key) {
        out.push('.');
        out.push_str(key);
    } else {
        out.push('[');
        write_quoted_host_str(out, key);
        out.push(']');
    }
}

pub(super) fn write_prop_key(out: &mut String, key: &str) {
    if is_plain_ident(key) {
        out.push_str(key);
    } else {
        write_quoted_host_str(out, key);
    }
}

pub(super) fn format_int_lit(
    bigint_lits: BigIntLits,
    repr: IntRepr,
    value: i128,
) -> Option<String> {
    match repr {
        IntRepr::Number => Some(value.to_string()),
        IntRepr::BigInt => bigint_lits.format_signed(value),
    }
}

/// Formats an `f64` using shortest exact IEEE-754 round-trip JavaScript numeric syntax, preserving
/// `-0`, `NaN`, `Infinity`, and `-Infinity`.
pub(super) fn write_f64_literal(out: &mut String, n: f64) {
    if n.is_nan() {
        out.push_str("NaN");
    } else if n.is_infinite() {
        out.push_str(if n > 0.0 { "Infinity" } else { "-Infinity" });
    } else if n == 0.0 {
        out.push_str(if n.is_sign_negative() { "-0" } else { "0" });
    } else {
        let _ = write!(out, "{n}");
    }
}
