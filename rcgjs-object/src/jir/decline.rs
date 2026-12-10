//! Wire-level encoding and duplicate-merge decline reasons.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The producer could not encode the item, or the encoding failed to verify.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EncodeDecline {
    Invalid {
        message: String,
    },
    Codec {
        message: String,
    },
    AtStatement {
        block: u32,
        index: u32,
        reason: Box<EncodeDecline>,
    },
    AtTerminator {
        block: u32,
        reason: Box<EncodeDecline>,
    },
    SpreadNotTuple,
    SpreadTooLarge,
    TooManyParameters,
    RepeatCount,
    ThreadLocal,
    UnsupportedTerminator {
        name: String,
    },
    ConstantEvaluation {
        ty: String,
    },
    PointerConstantNotReference {
        ty: String,
    },
    StringConstantNoMemory,
    StringConstantInvalid,
    SliceConstantNoMemory,
    SliceConstantNonSlicePointee {
        ty: String,
    },
    IndirectConstantNoMemory,
    MutableConstantMemory,
    ConstantMemoryTooLarge,
    StrConstantNoLength,
    SliceConstantNoLength {
        pointee: String,
    },
    SliceConstantTooLong,
    SliceElementNoLayout {
        element: String,
    },
    SliceConstantLengthOverflow,
    SliceConstantOverrun {
        element: String,
    },
    ConstantTooDeep,
    ConstantNoLayout {
        ty: String,
    },
    ConstantUnreadable {
        ty: String,
    },
    ConstantVariantUnreadable {
        ty: String,
    },
    ArrayConstantTooLong,
    ConstantUnencodable {
        ty: String,
    },
    ConstantAddressNoProvenance {
        ty: String,
    },
    ConstantUninitialized {
        ty: String,
    },
    VtablePointerConstant,
    WideGlobalPointerConstant {
        ty: String,
    },
    AnonymousPointerConstant,
    VtablePointerConstantYet,
    IntegerWidth {
        ty: String,
    },
    ArrayLength {
        ty: String,
    },
    VariantDiscriminant {
        variant: u32,
        ty: String,
    },
    EnumTagWidth {
        ty: String,
    },
    StaticSubPointerConstant {
        ty: String,
    },
}

impl EncodeDecline {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Invalid { .. } => "encode.invalid",
            Self::Codec { .. } => "encode.codec",
            Self::AtStatement { reason, .. } | Self::AtTerminator { reason, .. } => reason.code(),
            Self::SpreadNotTuple => "encode.spread-not-tuple",
            Self::SpreadTooLarge => "encode.spread-too-large",
            Self::TooManyParameters => "encode.too-many-parameters",
            Self::RepeatCount => "encode.repeat-count",
            Self::ThreadLocal => "encode.thread-local",
            Self::UnsupportedTerminator { .. } => "encode.unsupported-terminator",
            Self::ConstantEvaluation { .. } => "encode.constant-evaluation",
            Self::PointerConstantNotReference { .. } => "encode.pointer-constant-not-reference",
            Self::StringConstantNoMemory => "encode.string-constant-no-memory",
            Self::StringConstantInvalid => "encode.string-constant-invalid",
            Self::SliceConstantNoMemory => "encode.slice-constant-no-memory",
            Self::SliceConstantNonSlicePointee { .. } => "encode.slice-constant-non-slice-pointee",
            Self::IndirectConstantNoMemory => "encode.indirect-constant-no-memory",
            Self::MutableConstantMemory => "encode.mutable-constant-memory",
            Self::ConstantMemoryTooLarge => "encode.constant-memory-too-large",
            Self::StrConstantNoLength => "encode.str-constant-no-length",
            Self::SliceConstantNoLength { .. } => "encode.slice-constant-no-length",
            Self::SliceConstantTooLong => "encode.slice-constant-too-long",
            Self::SliceElementNoLayout { .. } => "encode.slice-element-no-layout",
            Self::SliceConstantLengthOverflow => "encode.slice-constant-length-overflow",
            Self::SliceConstantOverrun { .. } => "encode.slice-constant-overrun",
            Self::ConstantTooDeep => "encode.constant-too-deep",
            Self::ConstantNoLayout { .. } => "encode.constant-no-layout",
            Self::ConstantUnreadable { .. } => "encode.constant-unreadable",
            Self::ConstantVariantUnreadable { .. } => "encode.constant-variant-unreadable",
            Self::ArrayConstantTooLong => "encode.array-constant-too-long",
            Self::ConstantUnencodable { .. } => "encode.constant-unencodable",
            Self::ConstantAddressNoProvenance { .. } => "encode.constant-address-no-provenance",
            Self::ConstantUninitialized { .. } => "encode.constant-uninitialized",
            Self::VtablePointerConstant => "encode.vtable-pointer-constant",
            Self::WideGlobalPointerConstant { .. } => "encode.wide-global-pointer-constant",
            Self::AnonymousPointerConstant => "encode.anonymous-pointer-constant",
            Self::VtablePointerConstantYet => "encode.vtable-pointer-constant-yet",
            Self::IntegerWidth { .. } => "encode.integer-width",
            Self::ArrayLength { .. } => "encode.array-length",
            Self::VariantDiscriminant { .. } => "encode.variant-discriminant",
            Self::EnumTagWidth { .. } => "encode.enum-tag-width",
            Self::StaticSubPointerConstant { .. } => "encode.static-sub-pointer-constant",
        }
    }

    pub fn catalog() -> Vec<EncodeDecline> {
        let ty = || "T".to_owned();
        vec![
            EncodeDecline::Invalid {
                message: "JIR function has no entry block".to_owned(),
            },
            EncodeDecline::Codec {
                message: "Hit the end of buffer, expected more data".to_owned(),
            },
            EncodeDecline::AtStatement {
                block: 0,
                index: 0,
                reason: Box::new(EncodeDecline::ThreadLocal),
            },
            EncodeDecline::AtTerminator {
                block: 0,
                reason: Box::new(EncodeDecline::UnsupportedTerminator {
                    name: "Yield".to_owned(),
                }),
            },
            EncodeDecline::SpreadNotTuple,
            EncodeDecline::SpreadTooLarge,
            EncodeDecline::TooManyParameters,
            EncodeDecline::RepeatCount,
            EncodeDecline::ThreadLocal,
            EncodeDecline::UnsupportedTerminator {
                name: "Yield".to_owned(),
            },
            EncodeDecline::ConstantEvaluation { ty: ty() },
            EncodeDecline::PointerConstantNotReference { ty: ty() },
            EncodeDecline::StringConstantNoMemory,
            EncodeDecline::StringConstantInvalid,
            EncodeDecline::SliceConstantNoMemory,
            EncodeDecline::SliceConstantNonSlicePointee { ty: ty() },
            EncodeDecline::IndirectConstantNoMemory,
            EncodeDecline::MutableConstantMemory,
            EncodeDecline::ConstantMemoryTooLarge,
            EncodeDecline::StrConstantNoLength,
            EncodeDecline::SliceConstantNoLength { pointee: ty() },
            EncodeDecline::SliceConstantTooLong,
            EncodeDecline::SliceElementNoLayout { element: ty() },
            EncodeDecline::SliceConstantLengthOverflow,
            EncodeDecline::SliceConstantOverrun { element: ty() },
            EncodeDecline::ConstantTooDeep,
            EncodeDecline::ConstantNoLayout { ty: ty() },
            EncodeDecline::ConstantUnreadable { ty: ty() },
            EncodeDecline::ConstantVariantUnreadable { ty: ty() },
            EncodeDecline::ArrayConstantTooLong,
            EncodeDecline::ConstantUnencodable { ty: ty() },
            EncodeDecline::ConstantAddressNoProvenance { ty: ty() },
            EncodeDecline::ConstantUninitialized { ty: ty() },
            EncodeDecline::VtablePointerConstant,
            EncodeDecline::WideGlobalPointerConstant { ty: ty() },
            EncodeDecline::AnonymousPointerConstant,
            EncodeDecline::VtablePointerConstantYet,
            EncodeDecline::IntegerWidth { ty: ty() },
            EncodeDecline::ArrayLength { ty: ty() },
            EncodeDecline::VariantDiscriminant {
                variant: 0,
                ty: ty(),
            },
            EncodeDecline::EnumTagWidth { ty: ty() },
            EncodeDecline::StaticSubPointerConstant { ty: ty() },
        ]
    }
}

impl fmt::Display for EncodeDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { message } | Self::Codec { message } => f.write_str(message),
            Self::AtStatement {
                block,
                index,
                reason,
            } => write!(f, "block {block} statement {index}: {reason}"),
            Self::AtTerminator { block, reason } => {
                write!(f, "block {block} terminator: {reason}")
            }
            Self::SpreadNotTuple => f.write_str("rust-call spread argument is not a tuple"),
            Self::SpreadTooLarge => f.write_str("rust-call spread argument has too many elements"),
            Self::TooManyParameters => f.write_str("function has too many JavaScript parameters"),
            Self::RepeatCount => f.write_str("array repeat count is not a target usize"),
            Self::ThreadLocal => f.write_str("thread-local references are not representable"),
            Self::UnsupportedTerminator { name } => {
                write!(f, "unsupported `{name}` terminator")
            }
            Self::ConstantEvaluation { ty } => {
                write!(f, "could not evaluate constant of type `{ty}`")
            }
            Self::PointerConstantNotReference { ty } => {
                write!(f, "the pointer constant `{ty}` is not a reference")
            }
            Self::StringConstantNoMemory => f.write_str("string constant is not backed by memory"),
            Self::StringConstantInvalid => {
                f.write_str("string constant contains invalid UTF-8 or exceeds its allocation")
            }
            Self::SliceConstantNoMemory => f.write_str("slice constant is not backed by memory"),
            Self::SliceConstantNonSlicePointee { ty } => {
                write!(f, "slice constant `{ty}` has a non-slice pointee")
            }
            Self::IndirectConstantNoMemory => {
                f.write_str("indirect constant is not backed by memory")
            }
            Self::MutableConstantMemory => {
                f.write_str("mutable constant memory cannot be decoded into a value")
            }
            Self::ConstantMemoryTooLarge => {
                f.write_str("constant memory exceeds the encoded-constant size limit")
            }
            Self::StrConstantNoLength => f.write_str("a `&str` constant has no length"),
            Self::SliceConstantNoLength { pointee } => {
                write!(f, "a `&{pointee}` constant has no length")
            }
            Self::SliceConstantTooLong => {
                f.write_str("slice constant exceeds the encoded-constant length limit")
            }
            Self::SliceElementNoLayout { element } => {
                write!(f, "no layout for `{element}` in a slice constant")
            }
            Self::SliceConstantLengthOverflow => {
                f.write_str("slice constant length does not fit the host")
            }
            Self::SliceConstantOverrun { element } => write!(
                f,
                "a `&[{element}]` constant runs past the end of its allocation"
            ),
            Self::ConstantTooDeep => {
                f.write_str("constant memory nests deeper than the encoded-constant limit")
            }
            Self::ConstantNoLayout { ty } => write!(f, "no layout for `{ty}` in a constant"),
            Self::ConstantUnreadable { ty } => {
                write!(f, "could not read a `{ty}` out of a constant")
            }
            Self::ConstantVariantUnreadable { ty } => {
                write!(f, "could not read the variant of `{ty}` out of a constant")
            }
            Self::ArrayConstantTooLong => {
                f.write_str("array constant exceeds the encoded-constant length limit")
            }
            Self::ConstantUnencodable { ty } => {
                write!(
                    f,
                    "constants of type `{ty}` cannot be encoded from an allocation"
                )
            }
            Self::ConstantAddressNoProvenance { ty } => {
                write!(f, "a `{ty}` in a constant is an address with no provenance")
            }
            Self::ConstantUninitialized { ty } => {
                write!(f, "a `{ty}` in a constant is uninitialized")
            }
            Self::VtablePointerConstant => {
                f.write_str("pointer to a vtable constant is not encoded")
            }
            Self::WideGlobalPointerConstant { ty } => write!(
                f,
                "a wide `{ty}` to a named global is not encoded in a constant"
            ),
            Self::AnonymousPointerConstant => {
                f.write_str("pointer to anonymous constant memory is not encoded yet")
            }
            Self::VtablePointerConstantYet => {
                f.write_str("pointer to a vtable constant is not encoded yet")
            }
            Self::IntegerWidth { ty } => {
                write!(f, "could not determine integer width for `{ty}`")
            }
            Self::ArrayLength { ty } => {
                write!(f, "array length for `{ty}` is not a target usize")
            }
            Self::VariantDiscriminant { variant, ty } => write!(
                f,
                "could not determine discriminant for variant {variant} of `{ty}`"
            ),
            Self::EnumTagWidth { ty } => {
                write!(f, "physical enum tag for `{ty}` has an unsupported width")
            }
            Self::StaticSubPointerConstant { ty } => write!(
                f,
                "a pointer into part of a `static` is not encoded in a constant (type `{ty}`)"
            ),
        }
    }
}

/// Merging duplicate definitions across objects.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MergeDecline {
    BodyChoice {
        chosen: u128,
        rejected: u128,
    },
    Header {
        field: String,
        left: String,
        right: String,
    },
}

impl MergeDecline {
    pub fn code(&self) -> &'static str {
        match self {
            Self::BodyChoice { .. } => "merge.body-choice",
            Self::Header { .. } => "merge.header",
        }
    }

    pub fn catalog() -> Vec<MergeDecline> {
        vec![
            MergeDecline::BodyChoice {
                chosen: 1,
                rejected: 2,
            },
            MergeDecline::Header {
                field: "jir schema".to_owned(),
                left: "1".to_owned(),
                right: "2".to_owned(),
            },
        ]
    }
}

impl fmt::Display for MergeDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BodyChoice { chosen, rejected } => write!(
                f,
                "duplicate JIR bodies differ; kept {chosen:032x} over {rejected:032x}"
            ),
            Self::Header { field, left, right } => write!(
                f,
                "objects in one program disagree on {field} (`{left}` and `{right}`); every object \
                 in a program must be compiled with the same toolchain, target, and \
                 `-Cllvm-args=js-*` options"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn codes_are_unique() {
        let mut codes = BTreeSet::new();
        for decline in EncodeDecline::catalog() {
            if matches!(
                decline,
                EncodeDecline::AtStatement { .. } | EncodeDecline::AtTerminator { .. }
            ) {
                continue;
            }
            assert!(
                codes.insert(decline.code()),
                "duplicate decline code {}",
                decline.code()
            );
        }
        for decline in MergeDecline::catalog() {
            assert!(
                codes.insert(decline.code()),
                "duplicate decline code {}",
                decline.code()
            );
        }
    }

    #[test]
    fn display_formats_declines() {
        assert_eq!(
            EncodeDecline::AtStatement {
                block: 3,
                index: 7,
                reason: Box::new(EncodeDecline::ThreadLocal),
            }
            .to_string(),
            "block 3 statement 7: thread-local references are not representable"
        );
        assert_eq!(
            EncodeDecline::AtTerminator {
                block: 1,
                reason: Box::new(EncodeDecline::UnsupportedTerminator {
                    name: "Yield".to_owned()
                }),
            }
            .to_string(),
            "block 1 terminator: unsupported `Yield` terminator"
        );
    }

    #[test]
    fn declines_round_trip_through_postcard() {
        for decline in EncodeDecline::catalog() {
            let bytes = postcard::to_allocvec(&decline).expect("serialize");
            let back: EncodeDecline = postcard::from_bytes(&bytes).expect("deserialize");
            assert_eq!(back, decline);
        }
        for decline in MergeDecline::catalog() {
            let bytes = postcard::to_allocvec(&decline).expect("serialize");
            let back: MergeDecline = postcard::from_bytes(&bytes).expect("deserialize");
            assert_eq!(back, decline);
        }
    }
}
