//! The `#[js_extern]` descriptor: what a declared JavaScript interface is, and how it travels.
//!
//! A declaration reaches the backend as a `link_section` on the marker function the macro writes,
//! which is how `codegen_fn_attrs` carries it across a crate boundary with no new machinery. This
//! module is the ONE source of truth for the format, shared by `js-extern-macro`, the backend,
//! and `jsc-link`. Two copies of a format is how a format drifts, and a drifted descriptor is a
//! wrong emission rather than an error.
//!
//! # The encoding
//!
//! ```text
//! rcgjs.ext.3.<shape><flags>.<slots>.<module-len>,<name-len>.<module><name>
//! ```
//!
//! for example `rcgjs.ext.3.n-.-.8,5.chart.jsChart`, which is
//! `new Chart(..)` on the `Chart` export of `chart.js`.
//!
//! * `<version>` is [`VERSION`], and it is the first thing decoded, so a descriptor written by a
//!   different version is named as such rather than mis-read.
//! * `<shape>` is one letter, [`Shape::letter`].
//! * `<flags>` is a run of distinct letters, or `-` for none. `n` is a nullable return, `g` is a
//!   path rooted at the global scope, `f` catches a synchronous host throw into `Result`, and `v`
//!   spreads the trailing argument. `n` and `f` are mutually exclusive and illegal on setters.
//! * `<slots>` is the per-slot contract, `-` where no slot is annotated: a `,` separated run of
//!   `<key><letters>` entries in slot order, the key a decimal parameter index or `*` for the
//!   result, the letters a run of [`CarrierFact`]s followed by [`ObservationFact`]s. See
//!   [`SlotFacts`].
//! * the two lengths are byte counts, and the payload is the module specifier followed by the
//!   JavaScript name, concatenated.
//!
//! Version 2 is the same without the `<slots>` field, and is still decoded: its slots are simply
//! unannotated, which is what every declaration that says nothing about its slots means.
//!
//! # Where a path is rooted
//!
//! Three roots exist and every declaration has exactly one, answered by [`Descriptor::root`]: the
//! call's first argument, a module's imported binding, or the global scope. Illegal combinations
//! (such as a module root on an indexed operation, a non-plain return kind on a setter, or a
//! variadic flag on a property read/write/index/has) are unrepresentable in [`JsOp`].
//!
//! # Why lengths rather than a delimiter
//!
//! A module specifier holds `.`, `/`, `-`, `@` and `:` (`chart.js`, `@scope/pkg`, `./local.js`,
//! `node:fs`) and a JavaScript name holds `$` and `_`. No character is safely excluded from both,
//! so a delimiter would need escaping, and an escaping bug is silent. Lengths need none, and
//! decoding is total: anything malformed is an error naming the descriptor, never a guess.
//!
//! # Why not a binary codec
//!
//! A postcard-and-base64 form would need the same codec crate on both sides, which is a version
//! skew waiting to happen, and its failure mode is a mis-decoded descriptor rather than a refusal.
//! This form is diffable in a fixture, readable in an error message, and version checked first.

use std::collections::BTreeMap;
use std::fmt;

/// The `link_section` prefix a `#[js_extern]` declaration carries.
pub const PREFIX: &str = "rcgjs.ext.";

/// The descriptor format version. A change to the grammar above bumps this.
///
/// Version 2 added the `g` flag (global root). Version 3 added the `<slots>` field, the per-slot
/// host contract. New shape letters, flags and [`Fact`]s are backward compatible because older
/// descriptors keep their exact encoding; a new FIELD is not, and is what a bump is for.
pub const VERSION: u32 = 3;

/// The versions [`Descriptor::decode`] reads, newest first. A version outside this set is named
/// rather than read, so a mismatched macro and backend report each other.
const READS: [u32; 2] = [3, 2];

/// Non-empty ECMAScript module specifier (e.g. `"chart.js"`, `"@scope/pkg"`, `"node:fs"`).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModuleSpecifier(String);

impl ModuleSpecifier {
    /// Wraps `specifier` if non-empty.
    #[must_use]
    pub fn new(specifier: &str) -> Option<Self> {
        (!specifier.is_empty()).then(|| Self(specifier.to_owned()))
    }

    /// Wraps an owned `String` if non-empty without reallocating.
    #[must_use]
    pub fn from_string(specifier: String) -> Option<Self> {
        (!specifier.is_empty()).then_some(Self(specifier))
    }

    /// Borrows the non-empty specifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes this wrapper and returns the inner `String`.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for ModuleSpecifier {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModuleSpecifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Which JavaScript operation a declaration names.
///
/// The set is Melange's, which is the vocabulary a declared interface needs: a thing to call, a
/// thing to construct, a method, a property, and an index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Shape {
    /// `name(a, b)`: a call of the imported binding, or of a global.
    Call,
    /// `new name(a, b)`.
    New,
    /// `a.name(b, c)`: a method on the first argument.
    Method,
    /// `a.name`: a property of the first argument.
    Get,
    /// `a.name = b`.
    Set,
    /// `a[b]`: the first argument indexed by the second.
    Index,
    /// `a[b] = c`.
    IndexSet,
    /// `Reflect.has(a, b)`, equivalent to `b in a`.
    Has,
    /// `a[b](c, d)`: a computed method on the first argument.
    ComputedMethod,
}

impl Shape {
    /// The letter this shape is written as.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Shape::Call => 'c',
            Shape::New => 'n',
            Shape::Method => 's',
            Shape::Get => 'g',
            Shape::Set => 't',
            Shape::Index => 'i',
            Shape::IndexSet => 'j',
            Shape::Has => 'h',
            Shape::ComputedMethod => 'm',
        }
    }

    /// The shape a letter names.
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<Shape> {
        Some(match letter {
            'c' => Shape::Call,
            'n' => Shape::New,
            's' => Shape::Method,
            'g' => Shape::Get,
            't' => Shape::Set,
            'i' => Shape::Index,
            'j' => Shape::IndexSet,
            'h' => Shape::Has,
            'm' => Shape::ComputedMethod,
            _ => return None,
        })
    }

    /// Whether the shape produces a value. A setter does not, so `#[js(nullable)]` on one is
    /// meaningless.
    #[must_use]
    pub const fn returns_a_value(self) -> bool {
        !matches!(self, Shape::Set | Shape::IndexSet)
    }

    /// Whether the shape accepts a variadic trailing argument list (`...rest`).
    #[must_use]
    pub const fn supports_variadic(self) -> bool {
        matches!(
            self,
            Shape::Call | Shape::New | Shape::Method | Shape::ComputedMethod
        )
    }

    /// How many arguments the shape spends beyond the receiver: none, the value a setter writes,
    /// the key an index reads, or the key and the value together.
    #[must_use]
    pub const fn operands(self) -> usize {
        match self {
            Shape::Call | Shape::New | Shape::Method | Shape::Get => 0,
            Shape::Set | Shape::Index | Shape::Has | Shape::ComputedMethod => 1,
            Shape::IndexSet => 2,
        }
    }
}

/// How a declaration's JavaScript return value is adapted at the Rust boundary.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ReturnKind {
    /// Returned directly with no nullable or throw wrapper.
    #[default]
    Plain,
    /// A `null` or `undefined` result becomes `Option::None`.
    Nullable,
    /// A synchronous host throw becomes `Result::Err` with the thrown value unchanged.
    Fallible,
}

/// Where a receiverless binding operation (`Call` or `New`) is rooted.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum BindingRoot {
    /// Rooted at the global scope without writing the explicit wire `g` flag.
    #[default]
    Global,
    /// Rooted at the global scope with the explicit wire `g` flag (`#[js(global, ..)]`).
    ExplicitGlobal,
    /// Imported from the named non-empty JavaScript module.
    Module(ModuleSpecifier),
}

impl BindingRoot {
    /// Returns the non-empty module specifier if imported from a module.
    #[must_use]
    pub fn module(&self) -> Option<&str> {
        match self {
            Self::Module(spec) => Some(spec.as_str()),
            Self::Global | Self::ExplicitGlobal => None,
        }
    }

    /// Whether the explicit wire `g` flag is written.
    #[must_use]
    pub const fn has_global_flag(&self) -> bool {
        matches!(self, Self::ExplicitGlobal)
    }

    /// Resolved [`Root`] kind.
    #[must_use]
    pub const fn root(&self) -> Root {
        match self {
            Self::Global | Self::ExplicitGlobal => Root::Global,
            Self::Module(_) => Root::Module,
        }
    }
}

/// Where a member operation (`Method`, `Get`, or `Set`) is rooted.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum MemberRoot {
    /// The call's first argument (receiver).
    #[default]
    Argument,
    /// Explicitly rooted at the global scope (`g` flag).
    Global,
    /// Imported from the named non-empty JavaScript module.
    Module(ModuleSpecifier),
}

impl MemberRoot {
    /// Returns the non-empty module specifier if imported from a module.
    #[must_use]
    pub fn module(&self) -> Option<&str> {
        match self {
            Self::Module(spec) => Some(spec.as_str()),
            Self::Argument | Self::Global => None,
        }
    }

    /// Whether the explicit wire `g` flag is written.
    #[must_use]
    pub const fn has_global_flag(&self) -> bool {
        matches!(self, Self::Global)
    }

    /// Resolved [`Root`] kind.
    #[must_use]
    pub const fn root(&self) -> Root {
        match self {
            Self::Argument => Root::Argument,
            Self::Global => Root::Global,
            Self::Module(_) => Root::Module,
        }
    }
}

/// Where an indexed or computed operation (`Index`, `IndexSet`, `Has`, or `ComputedMethod`) is
/// rooted.
///
/// Module roots are unrepresentable for indexed operations: they always walk from argument 0 or
/// an explicit global path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IndexedRoot {
    /// The call's first argument (receiver).
    #[default]
    Argument,
    /// Explicitly rooted at the global scope (`g` flag).
    Global,
}

impl IndexedRoot {
    /// Whether the explicit wire `g` flag is written.
    #[must_use]
    pub const fn has_global_flag(self) -> bool {
        matches!(self, Self::Global)
    }

    /// Resolved [`Root`] kind.
    #[must_use]
    pub const fn root(self) -> Root {
        match self {
            Self::Argument => Root::Argument,
            Self::Global => Root::Global,
        }
    }
}

/// What a declaration's path is rooted at.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Root {
    /// The call's first argument, which is therefore not passed on.
    Argument,
    /// The binding imported from the declaration's module.
    Module,
    /// A name the host already has, imported from nothing.
    Global,
}

/// Typed JavaScript operation carried by a [`Descriptor`].
///
/// Illegal combinations — `variadic` on non-call operations (`Get`, `Set`, `Index`, `IndexSet`,
/// `Has`), non-`Plain` returns on setters (`Set`, `IndexSet`), `Module` roots on indexed/computed
/// operations (`Index`, `IndexSet`, `Has`, `ComputedMethod`), and `Argument` roots on `Call`/`New`
/// — are unrepresentable by construction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JsOp {
    /// `name(a, b)`: a call of an imported binding or global.
    Call {
        root: BindingRoot,
        return_kind: ReturnKind,
        variadic: bool,
    },
    /// `new name(a, b)`: construction of an imported binding or global.
    New {
        root: BindingRoot,
        return_kind: ReturnKind,
        variadic: bool,
    },
    /// `a.name(b, c)` (or module/global-rooted method call).
    Method {
        root: MemberRoot,
        return_kind: ReturnKind,
        variadic: bool,
    },
    /// `a.name` (or module/global-rooted property read).
    Get {
        root: MemberRoot,
        return_kind: ReturnKind,
    },
    /// `a.name = b` (or module/global-rooted property write). Always plain return.
    Set { root: MemberRoot },
    /// `a[b]`: index read off argument 0 or a global path.
    Index {
        root: IndexedRoot,
        return_kind: ReturnKind,
    },
    /// `a[b] = c`: index write off argument 0 or a global path. Always plain return.
    IndexSet { root: IndexedRoot },
    /// `Reflect.has(a, b)` (`b in a`) off argument 0 or a global path.
    Has {
        root: IndexedRoot,
        return_kind: ReturnKind,
    },
    /// `a[b](c, d)`: computed method call off argument 0 or a global path.
    ComputedMethod {
        root: IndexedRoot,
        return_kind: ReturnKind,
        variadic: bool,
    },
}

impl JsOp {
    /// The coarse [`Shape`] tag of this operation.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        match self {
            Self::Call { .. } => Shape::Call,
            Self::New { .. } => Shape::New,
            Self::Method { .. } => Shape::Method,
            Self::Get { .. } => Shape::Get,
            Self::Set { .. } => Shape::Set,
            Self::Index { .. } => Shape::Index,
            Self::IndexSet { .. } => Shape::IndexSet,
            Self::Has { .. } => Shape::Has,
            Self::ComputedMethod { .. } => Shape::ComputedMethod,
        }
    }

    /// How the returned value is adapted at the Rust boundary.
    #[must_use]
    pub const fn return_kind(&self) -> ReturnKind {
        match self {
            Self::Call { return_kind, .. }
            | Self::New { return_kind, .. }
            | Self::Method { return_kind, .. }
            | Self::Get { return_kind, .. }
            | Self::Index { return_kind, .. }
            | Self::Has { return_kind, .. }
            | Self::ComputedMethod { return_kind, .. } => *return_kind,
            Self::Set { .. } | Self::IndexSet { .. } => ReturnKind::Plain,
        }
    }

    /// Whether the final passed argument is spread into the JS call (`...rest`).
    #[must_use]
    pub const fn is_variadic(&self) -> bool {
        match self {
            Self::Call { variadic, .. }
            | Self::New { variadic, .. }
            | Self::Method { variadic, .. }
            | Self::ComputedMethod { variadic, .. } => *variadic,
            Self::Get { .. }
            | Self::Set { .. }
            | Self::Index { .. }
            | Self::IndexSet { .. }
            | Self::Has { .. } => false,
        }
    }

    /// Resolved [`Root`] of this operation.
    #[must_use]
    pub const fn root(&self) -> Root {
        match self {
            Self::Call { root, .. } | Self::New { root, .. } => root.root(),
            Self::Method { root, .. } | Self::Get { root, .. } | Self::Set { root } => root.root(),
            Self::Index { root, .. }
            | Self::IndexSet { root }
            | Self::Has { root, .. }
            | Self::ComputedMethod { root, .. } => root.root(),
        }
    }

    /// Non-empty module specifier, if rooted at an ES module import.
    #[must_use]
    pub fn module(&self) -> Option<&str> {
        match self {
            Self::Call { root, .. } | Self::New { root, .. } => root.module(),
            Self::Method { root, .. } | Self::Get { root, .. } | Self::Set { root } => {
                root.module()
            }
            Self::Index { .. }
            | Self::IndexSet { .. }
            | Self::Has { .. }
            | Self::ComputedMethod { .. } => None,
        }
    }

    /// Whether this operation writes the wire `g` flag.
    #[must_use]
    pub const fn has_global_flag(&self) -> bool {
        match self {
            Self::Call { root, .. } | Self::New { root, .. } => root.has_global_flag(),
            Self::Method { root, .. } | Self::Get { root, .. } | Self::Set { root } => {
                root.has_global_flag()
            }
            Self::Index { root, .. }
            | Self::IndexSet { root }
            | Self::Has { root, .. }
            | Self::ComputedMethod { root, .. } => root.has_global_flag(),
        }
    }
}

/// One slot of a declaration: a parameter by position, or the result.
///
/// The ordering is the order [`Descriptor::encode`] writes the slots in, which is what makes the
/// encoding of a set of slot facts unique.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Slot {
    /// The `index`-th declared Rust parameter, counted before the shape spends its receiver and
    /// key, so a slot names the same argument whatever the shape does with it.
    Parameter(u32),
    /// The value the declaration returns.
    Result,
}

impl Slot {
    /// The key this slot is written as: a decimal index, or `*` for the result.
    #[must_use]
    pub fn key(self) -> String {
        match self {
            Slot::Parameter(index) => index.to_string(),
            Slot::Result => "*".to_owned(),
        }
    }

    /// The slot a key names.
    #[must_use]
    pub fn from_key(key: &str) -> Option<Slot> {
        match key {
            "*" => Some(Slot::Result),
            _ => key.parse().ok().map(Slot::Parameter),
        }
    }
}

/// Carrier representation a declared host slot accepts without materializing to baseline first.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CarrierFact {
    /// Accepts the baseline representation of the slot's Rust type.
    Baseline,
    /// Accepts a JavaScript string.
    HostString,
    /// Accepts `{ buf, len, cap }` over a native array.
    NativeVec,
    /// Accepts `{ buf, off, len }` over a shared native array.
    SliceView,
    /// Accepts the value as a plain JavaScript number, boolean or string.
    Scalar,
}

impl CarrierFact {
    /// Every carrier fact in wire encoding order. Append only.
    const ALL: [CarrierFact; 5] = [
        CarrierFact::Baseline,
        CarrierFact::HostString,
        CarrierFact::NativeVec,
        CarrierFact::SliceView,
        CarrierFact::Scalar,
    ];

    /// Every carrier fact, in wire encoding order.
    pub fn all() -> impl Iterator<Item = CarrierFact> {
        Self::ALL.into_iter()
    }

    /// The wire letter this carrier fact is written as.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            CarrierFact::Baseline => 'b',
            CarrierFact::HostString => 'h',
            CarrierFact::NativeVec => 'v',
            CarrierFact::SliceView => 's',
            CarrierFact::Scalar => 'c',
        }
    }

    /// The word `#[js(accepts(..))]` spells this carrier with.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            CarrierFact::Baseline => "baseline",
            CarrierFact::HostString => "host_string",
            CarrierFact::NativeVec => "native_vec",
            CarrierFact::SliceView => "slice_view",
            CarrierFact::Scalar => "scalar",
        }
    }

    /// The carrier fact a wire letter names.
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<CarrierFact> {
        Some(match letter {
            'b' => CarrierFact::Baseline,
            'h' => CarrierFact::HostString,
            'v' => CarrierFact::NativeVec,
            's' => CarrierFact::SliceView,
            'c' => CarrierFact::Scalar,
            _ => return None,
        })
    }

    /// The carrier fact an attribute word names.
    #[must_use]
    pub fn from_word(word: &str) -> Option<CarrierFact> {
        Some(match word {
            "baseline" => CarrierFact::Baseline,
            "host_string" => CarrierFact::HostString,
            "native_vec" => CarrierFact::NativeVec,
            "slice_view" => CarrierFact::SliceView,
            "scalar" => CarrierFact::Scalar,
            _ => return None,
        })
    }

    const fn bit(self) -> u8 {
        match self {
            CarrierFact::Baseline => 1 << 0,
            CarrierFact::HostString => 1 << 1,
            CarrierFact::NativeVec => 1 << 2,
            CarrierFact::SliceView => 1 << 3,
            CarrierFact::Scalar => 1 << 4,
        }
    }
}

/// Bitset of [`CarrierFact`]s accepted by one slot.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CarrierSet(u8);

impl CarrierSet {
    /// Empty carrier set (accepts baseline only).
    pub const EMPTY: Self = Self(0);

    /// Whether no carrier is explicitly declared.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether this set contains `carrier`.
    #[must_use]
    pub const fn has(self, carrier: CarrierFact) -> bool {
        self.0 & carrier.bit() != 0
    }

    /// Returns this set with `carrier` added.
    #[must_use]
    pub const fn with(self, carrier: CarrierFact) -> Self {
        Self(self.0 | carrier.bit())
    }

    /// Iterates every carrier in this set in wire encoding order.
    pub fn iter(self) -> impl Iterator<Item = CarrierFact> {
        CarrierFact::all().filter(move |carrier| self.has(*carrier))
    }
}

/// How a declared host slot observes or acts on its value.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ObservationFact {
    /// Reads the value, and nothing more.
    Reads,
    /// Observes the value's JavaScript object identity.
    Identity,
    /// Observes the value's bytes rather than its abstract contents.
    Bytes,
    /// Writes through the value.
    Mutates,
    /// Keeps a reference to the value past the call.
    Retains,
    /// Takes ownership of the value.
    Owns,
    /// May throw.
    Throws,
    /// May suspend. Reserved; nothing reads it yet.
    Suspends,
}

impl ObservationFact {
    /// Every observation fact in wire encoding order. Append only.
    const ALL: [ObservationFact; 8] = [
        ObservationFact::Reads,
        ObservationFact::Identity,
        ObservationFact::Bytes,
        ObservationFact::Mutates,
        ObservationFact::Retains,
        ObservationFact::Owns,
        ObservationFact::Throws,
        ObservationFact::Suspends,
    ];

    /// Every observation fact, in wire encoding order.
    pub fn all() -> impl Iterator<Item = ObservationFact> {
        Self::ALL.into_iter()
    }

    /// The wire letter this observation fact is written as.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            ObservationFact::Reads => 'r',
            ObservationFact::Identity => 'd',
            ObservationFact::Bytes => 'y',
            ObservationFact::Mutates => 'm',
            ObservationFact::Retains => 't',
            ObservationFact::Owns => 'o',
            ObservationFact::Throws => 'x',
            ObservationFact::Suspends => 'p',
        }
    }

    /// The word `#[js(..)]` spells this observation fact with.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            ObservationFact::Reads => "reads",
            ObservationFact::Identity => "identity",
            ObservationFact::Bytes => "bytes",
            ObservationFact::Mutates => "mutates",
            ObservationFact::Retains => "retains",
            ObservationFact::Owns => "owns",
            ObservationFact::Throws => "throws",
            ObservationFact::Suspends => "suspends",
        }
    }

    /// The observation fact a wire letter names.
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<ObservationFact> {
        Some(match letter {
            'r' => ObservationFact::Reads,
            'd' => ObservationFact::Identity,
            'y' => ObservationFact::Bytes,
            'm' => ObservationFact::Mutates,
            't' => ObservationFact::Retains,
            'o' => ObservationFact::Owns,
            'x' => ObservationFact::Throws,
            'p' => ObservationFact::Suspends,
            _ => return None,
        })
    }

    /// The observation fact an attribute word names.
    #[must_use]
    pub fn from_word(word: &str) -> Option<ObservationFact> {
        Some(match word {
            "reads" => ObservationFact::Reads,
            "identity" => ObservationFact::Identity,
            "bytes" => ObservationFact::Bytes,
            "mutates" => ObservationFact::Mutates,
            "retains" => ObservationFact::Retains,
            "owns" => ObservationFact::Owns,
            "throws" => ObservationFact::Throws,
            "suspends" => ObservationFact::Suspends,
            _ => return None,
        })
    }

    const fn bit(self) -> u8 {
        match self {
            ObservationFact::Reads => 1 << 0,
            ObservationFact::Identity => 1 << 1,
            ObservationFact::Bytes => 1 << 2,
            ObservationFact::Mutates => 1 << 3,
            ObservationFact::Retains => 1 << 4,
            ObservationFact::Owns => 1 << 5,
            ObservationFact::Throws => 1 << 6,
            ObservationFact::Suspends => 1 << 7,
        }
    }
}

/// Bitset of [`ObservationFact`]s declared for one slot.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ObservationSet(u8);

impl ObservationSet {
    /// Empty observation set.
    pub const EMPTY: Self = Self(0);

    /// Whether no observation fact is declared.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether this set contains `obs`.
    #[must_use]
    pub const fn has(self, obs: ObservationFact) -> bool {
        self.0 & obs.bit() != 0
    }

    /// Returns this set with `obs` added.
    #[must_use]
    pub const fn with(self, obs: ObservationFact) -> Self {
        Self(self.0 | obs.bit())
    }

    /// Iterates every observation in this set in wire encoding order.
    pub fn iter(self) -> impl Iterator<Item = ObservationFact> {
        ObservationFact::all().filter(move |obs| self.has(*obs))
    }
}

/// One fact about one slot: either a [`CarrierFact`] or an [`ObservationFact`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Fact {
    /// A carrier representation the slot accepts.
    Carrier(CarrierFact),
    /// An observation/effect property of the slot.
    Observation(ObservationFact),
}

impl Fact {
    /// Every fact (carriers followed by observations), in wire encoding order.
    pub fn all() -> impl Iterator<Item = Fact> {
        CarrierFact::all()
            .map(Fact::Carrier)
            .chain(ObservationFact::all().map(Fact::Observation))
    }

    /// The wire letter this fact is written as.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Carrier(c) => c.letter(),
            Self::Observation(o) => o.letter(),
        }
    }

    /// The attribute word spelling this fact.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Carrier(c) => c.word(),
            Self::Observation(o) => o.word(),
        }
    }

    /// The fact a wire letter names.
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<Fact> {
        if let Some(carrier) = CarrierFact::from_letter(letter) {
            return Some(Fact::Carrier(carrier));
        }
        if let Some(obs) = ObservationFact::from_letter(letter) {
            return Some(Fact::Observation(obs));
        }
        None
    }

    /// The fact an attribute word names.
    #[must_use]
    pub fn from_word(word: &str) -> Option<Fact> {
        CarrierFact::from_word(word)
            .map(Fact::Carrier)
            .or_else(|| ObservationFact::from_word(word).map(Fact::Observation))
    }
}

/// What one declaration says about one slot: its accepted [`CarrierSet`] and [`ObservationSet`].
///
/// Empty is the default and the thing a version 2 descriptor decodes to everywhere: the
/// declaration says nothing, and the consumer classifies the slot from its Rust type exactly as it
/// did before the field existed.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SlotFacts {
    /// Carriers the slot accepts without baseline materialization.
    pub carriers: CarrierSet,
    /// Observations/effects declared for the slot.
    pub observations: ObservationSet,
}

impl SlotFacts {
    /// Empty slot facts (no carriers or observations declared).
    pub const EMPTY: Self = Self {
        carriers: CarrierSet::EMPTY,
        observations: ObservationSet::EMPTY,
    };

    /// The facts `letters` spells.
    ///
    /// # Errors
    ///
    /// Returns the letter that names no fact.
    pub fn from_letters(letters: &str) -> Result<SlotFacts, char> {
        let mut facts = SlotFacts::EMPTY;
        for letter in letters.chars() {
            facts = facts.with(Fact::from_letter(letter).ok_or(letter)?);
        }
        Ok(facts)
    }

    /// The letters these facts are written as, carriers followed by observations.
    #[must_use]
    pub fn letters(self) -> String {
        self.carriers
            .iter()
            .map(CarrierFact::letter)
            .chain(self.observations.iter().map(ObservationFact::letter))
            .collect()
    }

    /// Whether the slot accepts `carrier`.
    #[must_use]
    pub const fn has_carrier(self, carrier: CarrierFact) -> bool {
        self.carriers.has(carrier)
    }

    /// These facts plus `carrier`.
    #[must_use]
    pub const fn with_carrier(self, carrier: CarrierFact) -> SlotFacts {
        SlotFacts {
            carriers: self.carriers.with(carrier),
            observations: self.observations,
        }
    }

    /// Whether the slot declares `obs`.
    #[must_use]
    pub const fn has_observation(self, obs: ObservationFact) -> bool {
        self.observations.has(obs)
    }

    /// These facts plus `obs`.
    #[must_use]
    pub const fn with_observation(self, obs: ObservationFact) -> SlotFacts {
        SlotFacts {
            carriers: self.carriers,
            observations: self.observations.with(obs),
        }
    }

    /// Whether the slot carries `fact`.
    #[must_use]
    pub const fn has(self, fact: Fact) -> bool {
        match fact {
            Fact::Carrier(c) => self.has_carrier(c),
            Fact::Observation(o) => self.has_observation(o),
        }
    }

    /// These facts and `fact`.
    #[must_use]
    pub const fn with(self, fact: Fact) -> SlotFacts {
        match fact {
            Fact::Carrier(c) => self.with_carrier(c),
            Fact::Observation(o) => self.with_observation(o),
        }
    }

    /// Whether the declaration said anything at all about the slot.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.carriers.is_empty() && self.observations.is_empty()
    }

    /// Whether the slot names any carrier it accepts. A slot that names none accepts the baseline
    /// alone, which is what saying nothing about carriers means.
    #[must_use]
    pub const fn accepts_a_carrier(self) -> bool {
        !self.carriers.is_empty()
    }

    /// Converts into [`NonEmptySlotFacts`] if at least one fact is present.
    #[must_use]
    pub const fn into_non_empty(self) -> Option<NonEmptySlotFacts> {
        NonEmptySlotFacts::new(self)
    }
}

/// Non-empty [`SlotFacts`] guaranteed to declare at least one carrier or observation fact.
///
/// Stored in [`Descriptor::slots`] so an unannotated slot can never appear as a silent empty entry.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NonEmptySlotFacts(SlotFacts);

impl NonEmptySlotFacts {
    /// Wraps `facts` if it carries at least one carrier or observation fact.
    #[must_use]
    pub const fn new(facts: SlotFacts) -> Option<Self> {
        if facts.is_empty() {
            None
        } else {
            Some(Self(facts))
        }
    }

    /// Creates a non-empty slot fact set containing one carrier fact.
    #[must_use]
    pub const fn from_carrier(carrier: CarrierFact) -> Self {
        Self(SlotFacts::EMPTY.with_carrier(carrier))
    }

    /// Creates a non-empty slot fact set containing one observation fact.
    #[must_use]
    pub const fn from_observation(obs: ObservationFact) -> Self {
        Self(SlotFacts::EMPTY.with_observation(obs))
    }

    /// Creates a non-empty slot fact set containing one [`Fact`].
    #[must_use]
    pub const fn from_fact(fact: Fact) -> Self {
        Self(SlotFacts::EMPTY.with(fact))
    }

    /// Returns the underlying [`SlotFacts`].
    #[must_use]
    pub const fn get(self) -> SlotFacts {
        self.0
    }

    /// Returns the accepted carriers.
    #[must_use]
    pub const fn carriers(self) -> CarrierSet {
        self.0.carriers
    }

    /// Returns the declared observations.
    #[must_use]
    pub const fn observations(self) -> ObservationSet {
        self.0.observations
    }

    /// Whether this slot accepts `carrier`.
    #[must_use]
    pub const fn has_carrier(self, carrier: CarrierFact) -> bool {
        self.0.has_carrier(carrier)
    }

    /// Whether this slot declares `obs`.
    #[must_use]
    pub const fn has_observation(self, obs: ObservationFact) -> bool {
        self.0.has_observation(obs)
    }

    /// Whether this slot carries `fact`.
    #[must_use]
    pub const fn has(self, fact: Fact) -> bool {
        self.0.has(fact)
    }

    /// Adds a carrier fact while preserving non-emptiness.
    #[must_use]
    pub const fn with_carrier(self, carrier: CarrierFact) -> Self {
        Self(self.0.with_carrier(carrier))
    }

    /// Adds an observation fact while preserving non-emptiness.
    #[must_use]
    pub const fn with_observation(self, obs: ObservationFact) -> Self {
        Self(self.0.with_observation(obs))
    }

    /// Adds a [`Fact`] while preserving non-emptiness.
    #[must_use]
    pub const fn with(self, fact: Fact) -> Self {
        Self(self.0.with(fact))
    }

    /// Whether the slot names any carrier it accepts.
    #[must_use]
    pub const fn accepts_a_carrier(self) -> bool {
        self.0.accepts_a_carrier()
    }

    /// The letters these facts are written as, in wire order.
    #[must_use]
    pub fn letters(self) -> String {
        self.0.letters()
    }
}

/// Specific reason [`Descriptor::decode`] rejected a descriptor section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecodeErrorKind {
    /// Fewer than the expected number of `.`-delimited fields.
    TooFewFields,
    /// The version field is not a supported descriptor version.
    UnsupportedVersion(String),
    /// The kind field does not start with a known [`Shape`] letter.
    InvalidShape(String),
    /// The flags portion after the shape letter is empty.
    EmptyFlags,
    /// An unrecognized flag letter appeared, or `-` was mixed with other flags.
    InvalidFlag(char),
    /// A flag letter was repeated.
    DuplicateFlag(char),
    /// Both `n` (nullable) and `f` (fallible) flags were set.
    ConflictingReturnFlags,
    /// Both the `g` (global) flag and a non-empty module specifier were present.
    ConflictingGlobalAndModule,
    /// The `v` (variadic) flag appeared on a shape that does not pass an argument list.
    VariadicOnNonCall(Shape),
    /// The `n` (nullable) or `f` (fallible) flag appeared on a setter (`Set` or `IndexSet`).
    ReturnKindOnSetter(Shape),
    /// A non-empty module specifier appeared on an indexed/computed operation.
    ModuleOnIndexedOp(Shape),
    /// A slot entry contained no fact letters.
    InvalidSlotEntry(String),
    /// A slot key was neither `*` nor a decimal parameter index.
    InvalidSlotKey(String),
    /// A slot entry contained an unrecognized fact letter.
    InvalidSlotFact(char),
    /// The same slot appeared more than once.
    DuplicateSlot(String),
    /// The lengths field did not contain a `,` separator.
    InvalidLengthPair(String),
    /// One of the byte lengths could not be parsed as a `usize`.
    InvalidLength(String),
    /// Adding `module_len + name_len` overflowed `usize`.
    LengthOverflow(String),
    /// `module_len + name_len` did not match the payload byte length.
    PayloadLengthMismatch { expected: usize, actual: usize },
    /// `module_len` split a multi-byte UTF-8 character in the payload.
    InvalidCharBoundary,
}

impl fmt::Display for DecodeErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewFields => f.write_str("it has fewer than four fields"),
            Self::UnsupportedVersion(version) => {
                let reads = READS
                    .iter()
                    .rev()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(" or ");
                write!(
                    f,
                    "it is version `{version}` and this backend reads version {reads}"
                )
            }
            Self::InvalidShape(kind) => {
                write!(f, "`{kind}` does not begin with a shape letter")
            }
            Self::EmptyFlags => f.write_str("it has no flags field"),
            Self::InvalidFlag(flag) => write!(f, "`{flag}` is not a flag"),
            Self::DuplicateFlag(flag) => write!(f, "flag `{flag}` is written twice"),
            Self::ConflictingReturnFlags => {
                f.write_str("`n` and `f` flags cannot describe the same descriptor")
            }
            Self::ConflictingGlobalAndModule => {
                f.write_str("`g` flag and a module specifier name two different roots")
            }
            Self::VariadicOnNonCall(shape) => write!(
                f,
                "`v` (variadic) flag is not valid on shape `{}`",
                shape.letter()
            ),
            Self::ReturnKindOnSetter(shape) => write!(
                f,
                "`n`/`f` return flag is not valid on setter shape `{}`",
                shape.letter()
            ),
            Self::ModuleOnIndexedOp(shape) => write!(
                f,
                "module specifier is not valid on indexed/computed shape `{}`",
                shape.letter()
            ),
            Self::InvalidSlotEntry(entry) => write!(f, "`{entry}` is not a slot entry"),
            Self::InvalidSlotKey(key) => write!(f, "`{key}` is not a slot key"),
            Self::InvalidSlotFact(letter) => write!(f, "`{letter}` is not a slot fact"),
            Self::DuplicateSlot(key) => write!(f, "slot `{key}` is written twice"),
            Self::InvalidLengthPair(lengths) => {
                write!(f, "`{lengths}` is not a pair of lengths")
            }
            Self::InvalidLength(length) => write!(f, "`{length}` is not a length"),
            Self::LengthOverflow(lengths) => write!(f, "the lengths `{lengths}` overflow"),
            Self::PayloadLengthMismatch { expected, actual } => write!(
                f,
                "the lengths add up to {expected} and the payload is {actual} bytes"
            ),
            Self::InvalidCharBoundary => {
                f.write_str("the module length does not land on a character boundary")
            }
        }
    }
}

/// Error returned by [`Descriptor::decode`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodeError {
    /// The undecoded body (without [`PREFIX`]).
    pub body: String,
    /// Why decoding failed.
    pub kind: DecodeErrorKind,
}

impl DecodeError {
    fn new(body: &str, kind: DecodeErrorKind) -> Self {
        Self {
            body: body.to_owned(),
            kind,
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "`{PREFIX}{}` is not a `#[js_extern]` descriptor: {}",
            self.body, self.kind
        )
    }
}

impl std::error::Error for DecodeError {}

/// One declared JavaScript interface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Descriptor {
    /// Typed JavaScript operation, carrying only valid root, return, and variadic flags.
    pub op: JsOp,
    /// The dotted path the operation walks, from wherever [`Descriptor::root`] roots it. Empty for
    /// an index straight off its receiver.
    pub name: String,
    /// What the declaration says about its slots, ordered by [`Slot`], duplicate-free, and
    /// guaranteed non-empty per entry. A slot absent here said nothing, which is every slot of a
    /// version 2 descriptor.
    pub slots: BTreeMap<Slot, NonEmptySlotFacts>,
}

impl Descriptor {
    /// The coarse [`Shape`] of this descriptor's operation.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        self.op.shape()
    }

    /// How the returned value is adapted (`Plain`, `Nullable`, or `Fallible`).
    #[must_use]
    pub const fn return_kind(&self) -> ReturnKind {
        self.op.return_kind()
    }

    /// Whether the final passed argument is spread into the JS call (`...rest`).
    #[must_use]
    pub const fn is_variadic(&self) -> bool {
        self.op.is_variadic()
    }

    /// The non-empty module specifier, if rooted at a module.
    #[must_use]
    pub fn module(&self) -> Option<&str> {
        self.op.module()
    }

    /// Whether a `null` or `undefined` result becomes `Option::None`.
    #[must_use]
    pub const fn is_nullable(&self) -> bool {
        matches!(self.return_kind(), ReturnKind::Nullable)
    }

    /// Whether a synchronous host throw becomes `Result::Err`.
    #[must_use]
    pub const fn is_fallible(&self) -> bool {
        matches!(self.return_kind(), ReturnKind::Fallible)
    }

    /// What the path walks from.
    #[must_use]
    pub const fn root(&self) -> Root {
        self.op.root()
    }

    /// Whether the operation is rooted at the call's FIRST argument rather than at a module
    /// binding or a global.
    #[must_use]
    pub const fn acts_on_argument(&self) -> bool {
        matches!(self.root(), Root::Argument)
    }

    /// How many leading arguments the operation itself consumes: the receiver where there is one,
    /// then the key and the value the shape needs. Everything after them passes through.
    #[must_use]
    pub const fn required_arguments(&self) -> usize {
        self.acts_on_argument() as usize + self.shape().operands()
    }

    /// The path's segments, which is what the emission walks.
    #[must_use]
    pub fn segments(&self) -> Vec<&str> {
        if self.name.is_empty() {
            Vec::new()
        } else {
            self.name.split('.').collect()
        }
    }

    /// The `link_section` this descriptor travels as, [`PREFIX`] included.
    #[must_use]
    pub fn encode(&self) -> String {
        let mut flags = String::new();
        if self.return_kind() == ReturnKind::Nullable {
            flags.push('n');
        }
        if self.op.has_global_flag() {
            flags.push('g');
        }
        if self.return_kind() == ReturnKind::Fallible {
            flags.push('f');
        }
        if self.is_variadic() {
            flags.push('v');
        }
        if flags.is_empty() {
            flags.push('-');
        }

        let slots: Vec<String> = self
            .slots
            .iter()
            .map(|(slot, facts)| format!("{}{}", slot.key(), facts.letters()))
            .collect();
        let slots = if slots.is_empty() {
            "-".to_owned()
        } else {
            slots.join(",")
        };

        let module = self.module().unwrap_or("");
        format!(
            "{PREFIX}{VERSION}.{}{flags}.{slots}.{},{}.{}{}",
            self.shape().letter(),
            module.len(),
            self.name.len(),
            module,
            self.name,
        )
    }

    /// What the declaration says about `slot`, or nothing where it said nothing.
    #[must_use]
    pub fn slot(&self, slot: Slot) -> Option<NonEmptySlotFacts> {
        self.slots.get(&slot).copied()
    }

    /// The descriptor `body` spells, with [`PREFIX`] already stripped.
    ///
    /// # Errors
    ///
    /// Returns why the text is not a descriptor this version understands. Every failure names the
    /// text, so a mismatched macro and backend report each other rather than emitting something.
    pub fn decode(body: &str) -> Result<Descriptor, DecodeError> {
        let wrap = |kind| DecodeError::new(body, kind);

        let (version, rest) = decode_version(body).map_err(wrap)?;
        let has_slots = version >= 3;

        let mut parts = rest.splitn(3 + usize::from(has_slots), '.');
        let (Some(kind), Some(slots_field), Some(lengths), Some(payload)) = (
            parts.next(),
            if has_slots { parts.next() } else { Some("-") },
            parts.next(),
            parts.next(),
        ) else {
            return Err(wrap(DecodeErrorKind::TooFewFields));
        };

        let (shape, return_kind, global, variadic) = decode_kind_and_flags(kind).map_err(wrap)?;
        let slots = decode_slots(slots_field).map_err(wrap)?;
        let (module_raw, name) = decode_payload(lengths, payload).map_err(wrap)?;
        let module = ModuleSpecifier::new(module_raw);

        let op = build_js_op(shape, return_kind, global, variadic, module).map_err(wrap)?;

        Ok(Descriptor {
            op,
            name: name.to_owned(),
            slots,
        })
    }
}

fn build_js_op(
    shape: Shape,
    return_kind: ReturnKind,
    global: bool,
    variadic: bool,
    module: Option<ModuleSpecifier>,
) -> Result<JsOp, DecodeErrorKind> {
    if global && module.is_some() {
        return Err(DecodeErrorKind::ConflictingGlobalAndModule);
    }
    if return_kind != ReturnKind::Plain && !shape.returns_a_value() {
        return Err(DecodeErrorKind::ReturnKindOnSetter(shape));
    }

    let binding_root = || match (global, module.clone()) {
        (true, None) => BindingRoot::ExplicitGlobal,
        (false, Some(spec)) => BindingRoot::Module(spec),
        (false, None) => BindingRoot::Global,
        (true, Some(_)) => unreachable!("checked above"),
    };
    let member_root = || match (global, module.clone()) {
        (true, None) => MemberRoot::Global,
        (false, Some(spec)) => MemberRoot::Module(spec),
        (false, None) => MemberRoot::Argument,
        (true, Some(_)) => unreachable!("checked above"),
    };
    let indexed_root = || -> Result<IndexedRoot, DecodeErrorKind> {
        if module.is_some() {
            return Err(DecodeErrorKind::ModuleOnIndexedOp(shape));
        }
        Ok(if global {
            IndexedRoot::Global
        } else {
            IndexedRoot::Argument
        })
    };

    Ok(match shape {
        Shape::Call => JsOp::Call {
            root: binding_root(),
            return_kind,
            variadic,
        },
        Shape::New => JsOp::New {
            root: binding_root(),
            return_kind,
            variadic,
        },
        Shape::Method => JsOp::Method {
            root: member_root(),
            return_kind,
            variadic,
        },
        Shape::Get => JsOp::Get {
            root: member_root(),
            return_kind,
        },
        Shape::Set => JsOp::Set {
            root: member_root(),
        },
        Shape::Index => JsOp::Index {
            root: indexed_root()?,
            return_kind,
        },
        Shape::IndexSet => JsOp::IndexSet {
            root: indexed_root()?,
        },
        Shape::Has => JsOp::Has {
            root: indexed_root()?,
            return_kind,
        },
        Shape::ComputedMethod => JsOp::ComputedMethod {
            root: indexed_root()?,
            return_kind,
            variadic,
        },
    })
}

/// Decodes the leading version field without allocating on valid inputs.
fn decode_version(body: &str) -> Result<(u32, &str), DecodeErrorKind> {
    let Some((version, rest)) = body.split_once('.') else {
        return Err(DecodeErrorKind::TooFewFields);
    };
    let parsed = version
        .parse::<u32>()
        .ok()
        .filter(|parsed| READS.contains(parsed));
    match parsed {
        Some(version) => Ok((version, rest)),
        None => Err(DecodeErrorKind::UnsupportedVersion(version.to_owned())),
    }
}

/// Decodes `<shape><flags>`, rejecting empty, duplicate, conflicting, or malformed flags.
fn decode_kind_and_flags(kind: &str) -> Result<(Shape, ReturnKind, bool, bool), DecodeErrorKind> {
    let mut letters = kind.chars();
    let shape = letters
        .next()
        .and_then(Shape::from_letter)
        .ok_or_else(|| DecodeErrorKind::InvalidShape(kind.to_owned()))?;

    let flags = letters.as_str();
    if flags.is_empty() {
        return Err(DecodeErrorKind::EmptyFlags);
    }
    if flags == "-" {
        return Ok((shape, ReturnKind::Plain, false, false));
    }

    let mut nullable = false;
    let mut global = false;
    let mut fallible = false;
    let mut variadic = false;
    for flag in flags.chars() {
        match flag {
            'n' => {
                if nullable {
                    return Err(DecodeErrorKind::DuplicateFlag('n'));
                }
                nullable = true;
            }
            'g' => {
                if global {
                    return Err(DecodeErrorKind::DuplicateFlag('g'));
                }
                global = true;
            }
            'f' => {
                if fallible {
                    return Err(DecodeErrorKind::DuplicateFlag('f'));
                }
                fallible = true;
            }
            'v' => {
                if variadic {
                    return Err(DecodeErrorKind::DuplicateFlag('v'));
                }
                if !shape.supports_variadic() {
                    return Err(DecodeErrorKind::VariadicOnNonCall(shape));
                }
                variadic = true;
            }
            other => return Err(DecodeErrorKind::InvalidFlag(other)),
        }
    }

    let return_kind = match (nullable, fallible) {
        (true, true) => return Err(DecodeErrorKind::ConflictingReturnFlags),
        (true, false) => ReturnKind::Nullable,
        (false, true) => ReturnKind::Fallible,
        (false, false) => ReturnKind::Plain,
    };
    Ok((shape, return_kind, global, variadic))
}

/// Decodes the `<slots>` field into an ordered, duplicate-free map of non-empty slot facts.
fn decode_slots(slots: &str) -> Result<BTreeMap<Slot, NonEmptySlotFacts>, DecodeErrorKind> {
    let mut decoded = BTreeMap::new();
    if slots == "-" {
        return Ok(decoded);
    }
    for entry in slots.split(',') {
        let split = entry
            .find(|c: char| Fact::from_letter(c).is_some())
            .ok_or_else(|| DecodeErrorKind::InvalidSlotEntry(entry.to_owned()))?;
        let (key, letters) = entry.split_at(split);
        let slot =
            Slot::from_key(key).ok_or_else(|| DecodeErrorKind::InvalidSlotKey(key.to_owned()))?;
        let facts = SlotFacts::from_letters(letters).map_err(DecodeErrorKind::InvalidSlotFact)?;
        let facts = NonEmptySlotFacts::new(facts)
            .ok_or_else(|| DecodeErrorKind::InvalidSlotEntry(entry.to_owned()))?;
        if decoded.insert(slot, facts).is_some() {
            return Err(DecodeErrorKind::DuplicateSlot(key.to_owned()));
        }
    }
    Ok(decoded)
}

/// Decodes `<module-len>,<name-len>` and splits `payload` into `(module, name)`.
fn decode_payload<'a>(
    lengths: &str,
    payload: &'a str,
) -> Result<(&'a str, &'a str), DecodeErrorKind> {
    let (module_len, name_len) = lengths
        .split_once(',')
        .ok_or_else(|| DecodeErrorKind::InvalidLengthPair(lengths.to_owned()))?;
    let module_len: usize = module_len
        .parse()
        .map_err(|_| DecodeErrorKind::InvalidLength(module_len.to_owned()))?;
    let name_len: usize = name_len
        .parse()
        .map_err(|_| DecodeErrorKind::InvalidLength(name_len.to_owned()))?;

    let total = module_len
        .checked_add(name_len)
        .ok_or_else(|| DecodeErrorKind::LengthOverflow(lengths.to_owned()))?;
    if payload.len() != total {
        return Err(DecodeErrorKind::PayloadLengthMismatch {
            expected: total,
            actual: payload.len(),
        });
    }
    // The lengths are byte counts, so a split that lands inside a character is a malformed
    // descriptor rather than a panic.
    if !payload.is_char_boundary(module_len) {
        return Err(DecodeErrorKind::InvalidCharBoundary);
    }
    Ok(payload.split_at(module_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(op: JsOp, name: &str) -> Descriptor {
        Descriptor {
            op,
            name: name.to_owned(),
            slots: BTreeMap::new(),
        }
    }

    fn module(spec: &str) -> ModuleSpecifier {
        ModuleSpecifier::new(spec).expect("non-empty test module")
    }

    const EVERY_SHAPE: [Shape; 9] = [
        Shape::Call,
        Shape::New,
        Shape::Method,
        Shape::Get,
        Shape::Set,
        Shape::Index,
        Shape::IndexSet,
        Shape::Has,
        Shape::ComputedMethod,
    ];

    fn round_trip(descriptor: &Descriptor) {
        let encoded = descriptor.encode();
        let body = encoded.strip_prefix(PREFIX).expect("the prefix is written");
        assert_eq!(
            Descriptor::decode(body).as_ref(),
            Ok(descriptor),
            "{encoded}"
        );
    }

    #[test]
    fn module_specifier_rejects_empty_and_preserves_non_empty() {
        assert_eq!(ModuleSpecifier::new(""), None);
        assert_eq!(ModuleSpecifier::from_string(String::new()), None);
        let spec = ModuleSpecifier::new("chart.js").expect("non-empty");
        assert_eq!(spec.as_str(), "chart.js");
        assert_eq!(spec.to_string(), "chart.js");
        assert_eq!(spec.into_string(), "chart.js");
    }

    #[test]
    fn every_valid_js_op_combination_round_trips() {
        let return_kinds = [
            ReturnKind::Plain,
            ReturnKind::Nullable,
            ReturnKind::Fallible,
        ];
        let binding_roots = [
            BindingRoot::Global,
            BindingRoot::ExplicitGlobal,
            BindingRoot::Module(module("chart.js")),
        ];
        let member_roots = [
            MemberRoot::Argument,
            MemberRoot::Global,
            MemberRoot::Module(module("chart.js")),
        ];
        let indexed_roots = [IndexedRoot::Argument, IndexedRoot::Global];

        for root in &binding_roots {
            for return_kind in return_kinds {
                for variadic in [false, true] {
                    round_trip(&desc(
                        JsOp::Call {
                            root: root.clone(),
                            return_kind,
                            variadic,
                        },
                        "Chart",
                    ));
                    round_trip(&desc(
                        JsOp::New {
                            root: root.clone(),
                            return_kind,
                            variadic,
                        },
                        "Chart",
                    ));
                }
            }
        }
        for root in &member_roots {
            for return_kind in return_kinds {
                for variadic in [false, true] {
                    round_trip(&desc(
                        JsOp::Method {
                            root: root.clone(),
                            return_kind,
                            variadic,
                        },
                        "update",
                    ));
                }
                round_trip(&desc(
                    JsOp::Get {
                        root: root.clone(),
                        return_kind,
                    },
                    "width",
                ));
            }
            round_trip(&desc(JsOp::Set { root: root.clone() }, "width"));
        }
        for root in indexed_roots {
            for return_kind in return_kinds {
                round_trip(&desc(JsOp::Index { root, return_kind }, ""));
                round_trip(&desc(JsOp::Has { root, return_kind }, ""));
                for variadic in [false, true] {
                    round_trip(&desc(
                        JsOp::ComputedMethod {
                            root,
                            return_kind,
                            variadic,
                        },
                        "",
                    ));
                }
            }
            round_trip(&desc(JsOp::IndexSet { root }, ""));
        }
    }

    #[test]
    fn the_encoding_is_the_documented_one() {
        assert_eq!(
            desc(
                JsOp::New {
                    root: BindingRoot::Module(module("chart.js")),
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                "Chart",
            )
            .encode(),
            "rcgjs.ext.3.n-.-.8,5.chart.jsChart",
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Nullable,
                },
                "width",
            )
            .encode(),
            "rcgjs.ext.3.gn.-.0,5.width",
        );
        // Both flags together, in the order `encode` writes them.
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Global,
                    return_kind: ReturnKind::Nullable,
                },
                "location.href",
            )
            .encode(),
            "rcgjs.ext.3.gng.-.0,13.location.href",
        );
        assert_eq!(
            desc(
                JsOp::Call {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Fallible,
                    variadic: false,
                },
                "JSON.parse",
            )
            .encode(),
            "rcgjs.ext.3.cf.-.0,10.JSON.parse",
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Global,
                    return_kind: ReturnKind::Fallible,
                },
                "location.href",
            )
            .encode(),
            "rcgjs.ext.3.ggf.-.0,13.location.href",
        );
    }

    #[test]
    fn a_specifier_full_of_delimiters_survives() {
        for spec in [
            "chart.js",
            "@scope/pkg",
            "./local.js",
            "node:fs",
            "a.b,c-d/e",
        ] {
            round_trip(&desc(
                JsOp::Call {
                    root: BindingRoot::Module(module(spec)),
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                "f",
            ));
        }
    }

    #[test]
    fn an_empty_module_is_a_global_and_an_empty_name_is_an_index() {
        round_trip(&desc(
            JsOp::New {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            "EventSource",
        ));
        round_trip(&desc(
            JsOp::Index {
                root: IndexedRoot::Argument,
                return_kind: ReturnKind::Plain,
            },
            "",
        ));
    }

    #[test]
    fn a_wrong_version_is_named_rather_than_read() {
        let error = Descriptor::decode("1.c-.-.0,1.f").unwrap_err();
        assert_eq!(
            error.kind,
            DecodeErrorKind::UnsupportedVersion("1".to_owned())
        );
        let message = error.to_string();
        assert!(message.contains("version `1`"), "{message}");
        assert!(message.contains("version 2 or 3"), "{message}");
    }

    #[test]
    fn every_malformed_descriptor_is_an_error_and_not_a_guess() {
        for (body, why) in [
            ("3.c-.-.0,1", "fewer than four"),
            ("3.?-.-.0,1.f", "shape letter"),
            ("3.cz.-.0,1.f", "not a flag"),
            ("3.c-.-.01.f", "pair of lengths"),
            ("3.c-.-.x,1.f", "not a length"),
            ("3.c-.-.0,9.f", "add up to"),
            ("3.c-.0.0,1.f", "not a slot entry"),
            ("3.c-.0rq.0,1.f", "not a slot fact"),
            ("3.c-.zr.0,1.f", "not a slot key"),
            ("3.c-.0r,0h.0,1.f", "written twice"),
            ("2.c-.0,1", "fewer than four"),
        ] {
            let error = Descriptor::decode(body).unwrap_err().to_string();
            assert!(error.contains(why), "`{body}` reported `{error}`");
            assert!(error.contains(body), "`{body}` reported `{error}`");
        }
    }

    #[test]
    fn malformed_duplicate_and_conflicting_flags_are_refused() {
        for (body, expected) in [
            ("3.c.-.0,1.f", DecodeErrorKind::EmptyFlags),
            ("3.cn-g-.-.0,1.f", DecodeErrorKind::InvalidFlag('-')),
            ("3.c--.-.0,1.f", DecodeErrorKind::InvalidFlag('-')),
            ("3.c-n.-.0,1.f", DecodeErrorKind::InvalidFlag('-')),
            ("3.cnnn.-.0,1.f", DecodeErrorKind::DuplicateFlag('n')),
            ("3.cgg.-.0,1.f", DecodeErrorKind::DuplicateFlag('g')),
            ("3.cff.-.0,1.f", DecodeErrorKind::DuplicateFlag('f')),
            ("3.cnf.-.0,1.f", DecodeErrorKind::ConflictingReturnFlags),
            ("3.cngf.-.0,1.f", DecodeErrorKind::ConflictingReturnFlags),
            (
                "3.cg.-.3,1.modf",
                DecodeErrorKind::ConflictingGlobalAndModule,
            ),
            (
                "3.gv.-.0,1.x",
                DecodeErrorKind::VariadicOnNonCall(Shape::Get),
            ),
            (
                "3.tn.-.0,1.x",
                DecodeErrorKind::ReturnKindOnSetter(Shape::Set),
            ),
            (
                "3.tf.-.0,1.x",
                DecodeErrorKind::ReturnKindOnSetter(Shape::Set),
            ),
            (
                "3.jn.-.0,0.",
                DecodeErrorKind::ReturnKindOnSetter(Shape::IndexSet),
            ),
            (
                "3.i-.-.7,0.data.js",
                DecodeErrorKind::ModuleOnIndexedOp(Shape::Index),
            ),
            (
                "3.j-.-.7,0.data.js",
                DecodeErrorKind::ModuleOnIndexedOp(Shape::IndexSet),
            ),
            (
                "3.h-.-.7,0.data.js",
                DecodeErrorKind::ModuleOnIndexedOp(Shape::Has),
            ),
            (
                "3.m-.-.7,0.data.js",
                DecodeErrorKind::ModuleOnIndexedOp(Shape::ComputedMethod),
            ),
        ] {
            let error = Descriptor::decode(body).unwrap_err();
            assert_eq!(error.kind, expected, "`{body}` reported `{error}`");
        }
    }

    #[test]
    fn overflowing_payload_lengths_are_refused_without_panicking() {
        let body = format!("3.c-.-.{},1.f", usize::MAX);
        let error = Descriptor::decode(&body).unwrap_err();
        assert!(
            matches!(error.kind, DecodeErrorKind::LengthOverflow(_)),
            "`{body}` reported `{error}`"
        );
    }

    #[test]
    fn a_length_that_splits_a_character_is_refused() {
        let body = "3.c-.-.1,2.\u{e9}f";
        let error = Descriptor::decode(body).unwrap_err();
        assert_eq!(error.kind, DecodeErrorKind::InvalidCharBoundary);
        assert!(error.to_string().contains("character boundary"), "{error}");
    }

    #[test]
    fn root_and_required_arguments_reflect_each_js_op() {
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .root(),
            Root::Argument
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Module(module("chart.js")),
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .root(),
            Root::Module
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Global,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .root(),
            Root::Global
        );
        assert_eq!(
            desc(
                JsOp::Call {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                "x",
            )
            .required_arguments(),
            0
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .required_arguments(),
            1
        );
        assert_eq!(
            desc(
                JsOp::Get {
                    root: MemberRoot::Module(module("m")),
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .required_arguments(),
            0
        );
        assert_eq!(
            desc(
                JsOp::Set {
                    root: MemberRoot::Argument,
                },
                "x",
            )
            .required_arguments(),
            2
        );
        assert_eq!(
            desc(
                JsOp::Set {
                    root: MemberRoot::Global,
                },
                "x",
            )
            .required_arguments(),
            1
        );
        assert_eq!(
            desc(
                JsOp::Index {
                    root: IndexedRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .required_arguments(),
            2
        );
        assert_eq!(
            desc(
                JsOp::Index {
                    root: IndexedRoot::Global,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .required_arguments(),
            1
        );
        assert_eq!(
            desc(
                JsOp::IndexSet {
                    root: IndexedRoot::Argument,
                },
                "x",
            )
            .required_arguments(),
            3
        );
        assert_eq!(
            desc(
                JsOp::Has {
                    root: IndexedRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                "x",
            )
            .required_arguments(),
            2
        );
        assert_eq!(
            desc(
                JsOp::ComputedMethod {
                    root: IndexedRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                "x",
            )
            .required_arguments(),
            1
        );
    }

    #[test]
    fn a_path_splits_into_the_steps_the_emission_walks() {
        let path = |name: &str| {
            desc(
                JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                name,
            )
            .segments()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
        };
        assert_eq!(path("data.datasets"), ["data", "datasets"]);
        assert_eq!(path("data"), ["data"]);
        assert!(path("").is_empty());
    }

    #[test]
    fn a_version_2_descriptor_still_decodes_and_says_nothing_about_its_slots() {
        for (v2, v3) in [
            ("2.n-.8,5.chart.jsChart", "3.n-.-.8,5.chart.jsChart"),
            ("2.gn.0,5.width", "3.gn.-.0,5.width"),
            ("2.cf.0,10.JSON.parse", "3.cf.-.0,10.JSON.parse"),
            ("2.i-.0,0.", "3.i-.-.0,0."),
        ] {
            let decoded = Descriptor::decode(v2).expect("version 2 is read");
            assert!(decoded.slots.is_empty(), "{v2}");
            assert_eq!(Descriptor::decode(v3).as_ref(), Ok(&decoded));
            assert_eq!(decoded.encode(), format!("{PREFIX}{v3}"));
        }
    }

    #[test]
    fn a_version_3_descriptor_carries_its_slot_facts() {
        let decoded = Descriptor::decode("3.s-.0h,1bcrm,*to.0,5.write").expect("version 3 is read");
        assert_eq!(
            decoded.slot(Slot::Parameter(0)),
            Some(NonEmptySlotFacts::from_carrier(CarrierFact::HostString))
        );
        assert_eq!(
            decoded.slot(Slot::Parameter(1)),
            Some(
                NonEmptySlotFacts::from_carrier(CarrierFact::Baseline)
                    .with_carrier(CarrierFact::Scalar)
                    .with_observation(ObservationFact::Reads)
                    .with_observation(ObservationFact::Mutates)
            )
        );
        assert_eq!(
            decoded.slot(Slot::Result),
            Some(
                NonEmptySlotFacts::from_observation(ObservationFact::Retains)
                    .with_observation(ObservationFact::Owns)
            )
        );
        assert_eq!(decoded.slot(Slot::Parameter(2)), None);
        round_trip(&decoded);
    }

    #[test]
    fn slot_facts_round_trip_one_at_a_time_and_all_at_once() {
        assert_eq!(NonEmptySlotFacts::new(SlotFacts::EMPTY), None);
        let every = Fact::all()
            .fold(SlotFacts::EMPTY, SlotFacts::with)
            .into_non_empty()
            .expect("all facts is non-empty");
        for facts in Fact::all().map(NonEmptySlotFacts::from_fact).chain([every]) {
            assert_eq!(SlotFacts::from_letters(&facts.letters()), Ok(facts.get()));
            round_trip(&Descriptor {
                slots: BTreeMap::from([(Slot::Parameter(7), facts), (Slot::Result, facts)]),
                ..desc(
                    JsOp::Method {
                        root: MemberRoot::Module(module("chart.js")),
                        return_kind: ReturnKind::Plain,
                        variadic: false,
                    },
                    "update",
                )
            });
        }
        let mut letters: Vec<char> = Fact::all().map(Fact::letter).collect();
        letters.sort_unstable();
        letters.dedup();
        assert_eq!(letters.len(), Fact::all().count());
        for fact in Fact::all() {
            assert_eq!(Fact::from_letter(fact.letter()), Some(fact));
            assert_eq!(Fact::from_word(fact.word()), Some(fact));
        }
    }

    #[test]
    fn slots_are_written_in_slot_order_whatever_order_they_arrive_in() {
        let reads = NonEmptySlotFacts::from_observation(ObservationFact::Reads);
        let owns = NonEmptySlotFacts::from_observation(ObservationFact::Owns);
        let call_f = JsOp::Call {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        };
        let forwards = Descriptor {
            slots: BTreeMap::from([(Slot::Parameter(0), reads), (Slot::Parameter(2), owns)]),
            ..desc(call_f.clone(), "f")
        };
        let backwards = Descriptor {
            slots: BTreeMap::from([(Slot::Parameter(2), owns), (Slot::Parameter(0), reads)]),
            ..desc(call_f, "f")
        };
        assert_eq!(forwards.encode(), backwards.encode());
        assert_eq!(forwards.encode(), "rcgjs.ext.3.c-.0r,2o.0,1.f");
    }

    #[test]
    fn the_shape_letters_are_distinct_and_total() {
        let mut letters: Vec<char> = EVERY_SHAPE.iter().map(|shape| shape.letter()).collect();
        letters.sort_unstable();
        letters.dedup();
        assert_eq!(letters.len(), EVERY_SHAPE.len());
        for shape in EVERY_SHAPE {
            assert_eq!(Shape::from_letter(shape.letter()), Some(shape));
        }
    }
}
