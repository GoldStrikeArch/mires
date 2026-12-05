//! Deployment entry-role wire enum and schema version shared across object headers, CLI options,
//! and the link-time artifact manifest writer (`mires-jsast::artifact`).

use serde::{Deserialize, Serialize};

/// Increment when the deployment contract changes incompatibly.
pub const ARTIFACT_SCHEMA: u32 = 2;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EntryRole {
    #[default]
    Main,
    Worker,
    Island,
    Procedure,
    Shared,
}

impl EntryRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Worker => "worker",
            Self::Island => "island",
            Self::Procedure => "procedure",
            Self::Shared => "shared",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "main" => Self::Main,
            "worker" => Self::Worker,
            "island" => Self::Island,
            "procedure" => Self::Procedure,
            "shared" => Self::Shared,
            _ => return None,
        })
    }
}
