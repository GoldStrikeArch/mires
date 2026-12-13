//! Link-time decline vocabulary wrapping wire [`EncodeDecline`] / [`MergeDecline`] alongside
//! link-only boundary, versioning, proof, and lowering decline categories.

use std::fmt;

pub use mires_object::jir::decline::{EncodeDecline, MergeDecline};

/// Defines a fieldless reason enum with a stable code and message text per variant.
macro_rules! reasons {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $( $(#[$vmeta:meta])* $variant:ident => ($code:literal, $text:literal) ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        $vis enum $name {
            $( $(#[$vmeta])* $variant ),*
        }

        impl $name {
            /// Every variant, in declaration order.
            #[cfg(test)]
            pub const ALL: &'static [$name] = &[ $( $name::$variant ),* ];

            /// The stable machine key.
            pub const fn code(self) -> &'static str {
                match self { $( $name::$variant => $code ),* }
            }

            /// The reason text.
            pub const fn text(self) -> &'static str {
                match self { $( $name::$variant => $text ),* }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.text())
            }
        }
    };
}

/// Why something was not encoded, lowered, optimized, or merged.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Decline {
    Boundary(BoundaryDecline),
    Version(VersionDecline),
    Proof(ProofDecline),
    Encode(EncodeDecline),
    Merge(MergeDecline),
    Lower(LowerDecline),
}

impl Decline {
    /// The stable machine key, unique across every variant of every inner enum.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Boundary(inner) => inner.code(),
            Self::Version(inner) => inner.code(),
            Self::Proof(inner) => inner.code(),
            Self::Encode(inner) => inner.code(),
            Self::Merge(inner) => inner.code(),
            Self::Lower(inner) => inner.code(),
        }
    }

    /// The category name, for grouping in reports.
    #[cfg(test)]
    pub fn category(&self) -> &'static str {
        match self {
            Self::Boundary(_) => "boundary",
            Self::Version(_) => "version",
            Self::Proof(_) => "proof",
            Self::Encode(_) => "encode",
            Self::Merge(_) => "merge",
            Self::Lower(_) => "lower",
        }
    }

    /// One instance of every variant (with placeholder dynamic parts), for exhaustiveness tests.
    #[cfg(test)]
    pub fn catalog() -> Vec<Decline> {
        let mut all = Vec::new();
        all.extend(BoundaryDecline::ALL.iter().copied().map(Decline::Boundary));
        all.extend(VersionDecline::catalog().into_iter().map(Decline::Version));
        all.extend(ProofDecline::ALL.iter().copied().map(Decline::Proof));
        all.extend(EncodeDecline::catalog().into_iter().map(Decline::Encode));
        all.extend(MergeDecline::catalog().into_iter().map(Decline::Merge));
        all.extend(LowerDecline::catalog().into_iter().map(Decline::Lower));
        all
    }
}

impl From<EncodeDecline> for Decline {
    fn from(inner: EncodeDecline) -> Self {
        Self::Encode(inner)
    }
}

impl From<MergeDecline> for Decline {
    fn from(inner: MergeDecline) -> Self {
        Self::Merge(inner)
    }
}

impl fmt::Display for Decline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boundary(inner) => inner.fmt(f),
            Self::Version(inner) => inner.fmt(f),
            Self::Proof(inner) => inner.fmt(f),
            Self::Encode(inner) => inner.fmt(f),
            Self::Merge(inner) => inner.fmt(f),
            Self::Lower(inner) => inner.fmt(f),
        }
    }
}

reasons! {
    /// A pinned boundary.
    pub enum BoundaryDecline {
        /// `plan::abi_flat`: the callee is a root, is exported, or has a fixed name.
        Exported => ("boundary.exported", "the item's name is part of the program's interface"),
        /// `plan::abi_flat`: something names the callee that is not a plain direct call.
        NonCallReference => ("boundary.non-call-reference", "the item is referenced other than by a direct call"),
        /// `plan::abi_flat`: no parameter survives the field-only use summary.
        ParamEscapes => ("boundary.param-escapes", "no parameter of the item is used through its fields only"),
        /// `plan::abi_flat`: spill registers do not cross a chunk boundary.
        Chunks => ("boundary.chunks", "the program is split into chunks"),
        /// `plan::abi_flat`: a spread or `#[track_caller]` ABI fixes the parameter list.
        SpreadAbi => ("boundary.spread-abi", "the item's ABI shape is not a plain parameter list"),
        /// `plan::abi_flat`: a `#[track_caller]` caller checks the callee's recorded parameter count.
        TrackedCaller => ("boundary.tracked-caller", "a `#[track_caller]` caller pins the callee's parameter count"),
        /// `plan::abi_flat`: no unused name was left for a spill register.
        GeneratedNameCollision => ("boundary.generated-name-collision", "no unused name was available for a spill register"),
        /// Mutable-reference copy-back is only implemented on normal returns.
        ExceptionalCopyBack => ("boundary.exceptional-copy-back", "mutable argument writes must remain visible when the callee throws"),
    }
}

/// Clone and ABI versioning declines.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VersionDecline {
    NativeCloneCollision,
}

impl VersionDecline {
    pub fn code(&self) -> &'static str {
        match self {
            Self::NativeCloneCollision => "version.native-clone-collision",
        }
    }

    #[cfg(test)]
    pub fn catalog() -> Vec<VersionDecline> {
        vec![VersionDecline::NativeCloneCollision]
    }
}

impl fmt::Display for VersionDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NativeCloneCollision => {
                f.write_str("native clone name collides with an existing identifier")
            }
        }
    }
}

reasons! {
    /// A required proof is missing.
    pub enum ProofDecline {
        Witness => ("proof.witness", "the optimization witness failed its independent check"),
    }
}

/// The class of operation a lowering decline is about (`LowerDecline::Other`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpClass {
    Statement,
    Rvalue,
    Operand,
    Constant,
    Place,
    Terminator,
    Call,
    Intrinsic,
    Drop,
    Cast,
    Host,
    Unsize,
    Vtable,
    Static,
    Region,
    Other,
}

impl OpClass {
    /// Every class, in declaration order.
    #[cfg(test)]
    pub const ALL: &'static [OpClass] = &[
        Self::Statement,
        Self::Rvalue,
        Self::Operand,
        Self::Constant,
        Self::Place,
        Self::Terminator,
        Self::Call,
        Self::Intrinsic,
        Self::Drop,
        Self::Cast,
        Self::Host,
        Self::Unsize,
        Self::Vtable,
        Self::Static,
        Self::Region,
        Self::Other,
    ];

    pub const fn lower_code(self) -> &'static str {
        match self {
            Self::Statement => "lower.jir-statement",
            Self::Rvalue => "lower.jir-rvalue",
            Self::Operand => "lower.jir-operand",
            Self::Constant => "lower.jir-constant",
            Self::Place => "lower.jir-place",
            Self::Terminator => "lower.jir-terminator",
            Self::Call => "lower.jir-call",
            Self::Intrinsic => "lower.jir-intrinsic",
            Self::Drop => "lower.jir-drop",
            Self::Cast => "lower.jir-cast",
            Self::Host => "lower.jir-host",
            Self::Unsize => "lower.jir-unsize",
            Self::Vtable => "lower.jir-vtable",
            Self::Static => "lower.jir-static",
            Self::Region => "lower.jir-region",
            Self::Other => "lower.other",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Statement => "statement",
            Self::Rvalue => "rvalue",
            Self::Operand => "operand",
            Self::Constant => "constant",
            Self::Place => "place",
            Self::Terminator => "terminator",
            Self::Call => "call",
            Self::Intrinsic => "intrinsic",
            Self::Drop => "drop",
            Self::Cast => "cast",
            Self::Host => "host",
            Self::Unsize => "unsize",
            Self::Vtable => "vtable",
            Self::Static => "static",
            Self::Region => "region",
            Self::Other => "other",
        }
    }
}

/// Source location in `mires-link` where a lowering decline originated.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DeclineSite {
    pub file: &'static str,
    pub line: u32,
}

impl DeclineSite {
    #[track_caller]
    pub const fn caller() -> Self {
        let loc = std::panic::Location::caller();
        Self {
            file: loc.file(),
            line: loc.line(),
        }
    }

    pub fn normalized_file(&self) -> String {
        normalize_site_file(self.file)
    }
}

impl fmt::Display for DeclineSite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.normalized_file(), self.line)
    }
}

fn normalize_site_file(file: &str) -> String {
    let posix = file.replace('\\', "/");
    let stripped = if let Some((_, tail)) = posix.rsplit_once("mires-link/src/") {
        tail
    } else if let Some((_, tail)) = posix.rsplit_once("/src/") {
        tail
    } else if let Some(tail) = posix.strip_prefix("src/") {
        tail
    } else {
        posix.as_str()
    };
    stripped.trim_start_matches("./").to_owned()
}

/// Lowering decline reasons.
#[derive(Clone, Eq, PartialEq)]
pub enum LowerDecline {
    Other {
        op: OpClass,
        detail: String,
    },
    AtSite {
        op: OpClass,
        site: DeclineSite,
        detail: String,
    },
}

impl LowerDecline {
    #[track_caller]
    pub fn other(op: OpClass, detail: impl Into<String>) -> Self {
        Self::AtSite {
            op,
            site: DeclineSite::caller(),
            detail: detail.into(),
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Other { op, .. } | Self::AtSite { op, .. } => op.lower_code(),
        }
    }

    pub fn site_id(&self) -> String {
        match self {
            Self::Other { op, .. } => op.lower_code().to_owned(),
            Self::AtSite { op, site, .. } => format!("{}@{site}", op.lower_code()),
        }
    }

    #[cfg(test)]
    pub const fn site(&self) -> Option<DeclineSite> {
        match self {
            Self::Other { .. } => None,
            Self::AtSite { site, .. } => Some(*site),
        }
    }

    #[cfg(test)]
    pub fn catalog() -> Vec<LowerDecline> {
        OpClass::ALL
            .iter()
            .copied()
            .map(|op| LowerDecline::Other {
                op,
                detail: "unsupported".to_owned(),
            })
            .collect()
    }
}

impl fmt::Debug for LowerDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other { op, detail } => f
                .debug_struct("Other")
                .field("op", op)
                .field("detail", detail)
                .finish(),
            Self::AtSite { op, detail, .. } => {
                let site_id = self.site_id();
                f.debug_struct("Other")
                    .field("op", op)
                    .field("detail", detail)
                    .finish()?;
                write!(f, " [{site_id}]")
            }
        }
    }
}

impl fmt::Display for LowerDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other { op, detail } => write!(f, "{}: {detail}", op.as_str()),
            Self::AtSite { op, detail, .. } => {
                write!(f, "{}: {detail} [{}]", op.as_str(), self.site_id())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[track_caller]
    fn wrapped_decline(op: OpClass, detail: &str) -> Decline {
        Decline::Lower(LowerDecline::other(op, detail))
    }

    #[test]
    fn codes_are_unique() {
        let catalog = Decline::catalog();
        // Wrappers (`AtStatement`, `AtTerminator`) report their inner code by design.
        let mut codes = BTreeSet::new();
        for decline in &catalog {
            let wrapper = matches!(
                decline,
                Decline::Encode(EncodeDecline::AtStatement { .. })
                    | Decline::Encode(EncodeDecline::AtTerminator { .. })
            );
            if wrapper {
                continue;
            }
            assert!(
                codes.insert(decline.code()),
                "duplicate decline code {}",
                decline.code()
            );
        }
        assert!(catalog.len() >= 64, "catalog has {} entries", catalog.len());
    }

    #[test]
    fn track_caller_captures_exact_caller_file_and_line() {
        let direct_line = line!() + 1;
        let direct = LowerDecline::other(OpClass::Cast, "bad cast");
        let direct_site = direct.site().expect("AtSite captures caller");
        assert_eq!(direct_site.normalized_file(), "decline.rs");
        assert_eq!(direct_site.line, direct_line);
        let expected_direct_id = format!("lower.jir-cast@decline.rs:{direct_line}");
        assert_eq!(direct.code(), "lower.jir-cast");
        assert_eq!(direct.site_id(), expected_direct_id);
        assert_eq!(
            direct.to_string(),
            format!("cast: bad cast [{expected_direct_id}]")
        );
        assert!(format!("{direct:?}").ends_with(&format!("[{expected_direct_id}]")));

        let wrapped_line = line!() + 1;
        let wrapped = wrapped_decline(OpClass::Intrinsic, "missing intrinsic");
        let Decline::Lower(inner) = &wrapped else {
            panic!("expected Decline::Lower");
        };
        let wrapped_site = inner.site().expect("wrapper preserves caller");
        assert_eq!(wrapped_site.normalized_file(), "decline.rs");
        assert_eq!(wrapped_site.line, wrapped_line);
        let expected_wrapped_id = format!("lower.jir-intrinsic@decline.rs:{wrapped_line}");
        assert_eq!(inner.site_id(), expected_wrapped_id);
        assert_eq!(
            wrapped.to_string(),
            format!("intrinsic: missing intrinsic [{expected_wrapped_id}]")
        );
        assert!(format!("{wrapped:?}").contains(&format!("[{expected_wrapped_id}]")));
    }

    #[test]
    fn normalize_site_file_produces_deterministic_posix_paths() {
        assert_eq!(
            normalize_site_file("mires-link/src/lower/js/ptr/cast.rs"),
            "lower/js/ptr/cast.rs"
        );
        assert_eq!(
            normalize_site_file(r"mires-link\src\lower\js\ptr\cast.rs"),
            "lower/js/ptr/cast.rs"
        );
        assert_eq!(
            normalize_site_file("/Users/dev/mires/mires-link/src/lower/js/intrinsics/mem.rs"),
            "lower/js/intrinsics/mem.rs"
        );
        assert_eq!(
            normalize_site_file(r"C:\repo\mires\mires-link\src\lower\ssa\mod.rs"),
            "lower/ssa/mod.rs"
        );
        assert_eq!(normalize_site_file("src/decline.rs"), "decline.rs");
        assert_eq!(normalize_site_file(r"src\decline.rs"), "decline.rs");
        assert_eq!(
            normalize_site_file("./src/lower/structure.rs"),
            "lower/structure.rs"
        );
    }

    #[test]
    fn unlocated_other_uses_code_as_site_id() {
        let decline = LowerDecline::Other {
            op: OpClass::Place,
            detail: "unsupported place".to_owned(),
        };
        assert_eq!(decline.site(), None);
        assert_eq!(decline.site_id(), "lower.jir-place");
        assert_eq!(decline.to_string(), "place: unsupported place");
    }
}
