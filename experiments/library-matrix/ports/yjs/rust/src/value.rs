//! What a shared type holds.

use alloc::string::String;
use alloc::vec::Vec;

use crate::types::TypeId;

/// Plain data (ContentAny).
pub enum Value {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    /// The keys are unique and keep their insertion order.
    Object(Vec<(String, Value)>),
}

/// What is put into a list or a map.
pub enum Element {
    Plain(Value),
    Type(TypeId),
}

/// What is read from a list or a map.
#[derive(Clone, Copy)]
pub enum ElementRef<'a> {
    Plain(&'a Value),
    Type(TypeId),
}
