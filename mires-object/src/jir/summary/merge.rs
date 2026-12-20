use super::{ItemClass, ItemSummary};
use crate::ident::JsName;
use crate::jir::decline::MergeDecline;
use crate::jir::hash::Hash128;
use crate::jir::semantic::ItemId;

/// Which of the two summaries a decision keeps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Side {
    Left,
    Right,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MergeDecision {
    /// Either backing can survive. Keep positional origins with the chosen body.
    Merge,
    Available(Side),
    Choose {
        keep: Side,
        chosen: Hash128,
        rejected: Hash128,
        decline: MergeDecline,
    },
    /// The two summaries cannot represent one item (hard link error).
    Error(MergeError),
}

/// Why two summaries cannot be merged at all.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MergeError {
    NameCollision {
        link_name: JsName,
        left: Option<ItemId>,
        right: Option<ItemId>,
    },
    /// The caller grouped two summaries that do not even share a name.
    DifferentNames {
        left: JsName,
        right: JsName,
    },
    Header(MergeDecline),
}

impl std::fmt::Display for MergeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NameCollision { link_name, .. } => write!(
                f,
                "two different definitions of `{link_name}` reached the same program"
            ),
            Self::DifferentNames { left, right } => write!(
                f,
                "`{left}` and `{right}` are not the same item and cannot be merged"
            ),
            Self::Header(decline) => decline.fmt(f),
        }
    }
}

impl std::error::Error for MergeError {}

/// Check [`merge_headers`] once per object pair before resolving individual names.
pub fn merge_duplicates(a: &ItemSummary, b: &ItemSummary) -> MergeDecision {
    if a.key.link_name != b.key.link_name {
        return MergeDecision::Error(MergeError::DifferentNames {
            left: a.key.link_name.clone(),
            right: b.key.link_name.clone(),
        });
    }
    // Same JavaScript name, different Rust items: hard collision.
    if a.key.item != b.key.item {
        return MergeDecision::Error(MergeError::NameCollision {
            link_name: a.key.link_name.clone(),
            left: a.key.item,
            right: b.key.item,
        });
    }
    choose_body(a, b)
}

/// The caller must prove that redirecting references is safe. Aliases may have
/// different Rust identities and link names.
pub fn merge_aliases(a: &ItemSummary, b: &ItemSummary) -> MergeDecision {
    choose_body(a, b)
}

// One copy may have lost cleanup edges under panic=abort. Retaining it could
// skip destructors on a host exception. Break remaining ties by hash to keep
// the choice independent of object order.
fn choose_body(a: &ItemSummary, b: &ItemSummary) -> MergeDecision {
    match (a.semantic_hash(), b.semantic_hash()) {
        (None, None) => MergeDecision::Merge,
        (Some(_), None) => MergeDecision::Available(Side::Left),
        (None, Some(_)) => MergeDecision::Available(Side::Right),
        (Some(left), Some(right)) if left == right => MergeDecision::Merge,
        (Some(left), Some(right)) => {
            let cleanup = |summary: &ItemSummary| summary.class().contains(ItemClass::UNWIND);
            let keep_left = match (cleanup(a), cleanup(b)) {
                (true, false) => true,
                (false, true) => false,
                _ => left < right,
            };
            let (keep, chosen, rejected) = if keep_left {
                (Side::Left, left, right)
            } else {
                (Side::Right, right, left)
            };
            MergeDecision::Choose {
                keep,
                chosen,
                rejected,
                decline: MergeDecline::BodyChoice {
                    chosen: hash_key(chosen),
                    rejected: hash_key(rejected),
                },
            }
        }
    }
}

/// The hash as the one integer its `Display` spells, for [`MergeDecline::BodyChoice`].
fn hash_key(hash: Hash128) -> u128 {
    (u128::from(hash.hi) << 64) | u128::from(hash.lo)
}

/// Type and definition IDs are comparable only under compatible object headers.
pub fn merge_headers(
    a: &crate::object::Header,
    b: &crate::object::Header,
) -> Result<(), MergeDecline> {
    let mismatch = |field: &str, left: String, right: String| {
        Err(MergeDecline::Header {
            field: field.to_owned(),
            left,
            right,
        })
    };
    if a.jir_schema != b.jir_schema {
        return mismatch(
            "jir schema",
            a.jir_schema.to_string(),
            b.jir_schema.to_string(),
        );
    }
    if a.rustc_version_hash != b.rustc_version_hash {
        return mismatch(
            "rustc version",
            format!("{:016x}", a.rustc_version_hash),
            format!("{:016x}", b.rustc_version_hash),
        );
    }
    if a.data_layout != b.data_layout {
        return mismatch("data layout", a.data_layout.clone(), b.data_layout.clone());
    }
    Ok(())
}
