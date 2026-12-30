//! The document model: a port of prosemirror-model.

mod automaton;
mod content_match;
mod diff;
mod error;
mod expression;
mod fragment;
mod json;
mod mark;
mod node;
mod replace;
mod resolved_pos;
mod schema;
mod slice;
mod text;

pub use content_match::MatchId;
pub use diff::{find_diff_end, find_diff_start};
pub use error::{Error, Result};
pub use fragment::Fragment;
pub use json::{attrs, Attrs, Fields, Json};
pub use mark::{same_set, set_from, Mark, Marks};
pub use node::Node;
pub use resolved_pos::{NodeRange, ResolvedPos};
pub use schema::{
    AttributeSpec, MarkSpec, MarkType, NodeSpec, NodeType, NodeTypeId, NodeTypes, Schema,
    Whitespace,
};
pub use slice::Slice;
pub use text::Text;
