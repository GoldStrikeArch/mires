//! What a JavaScript `Map` or `Set` is: hashed lookups, iteration in insertion order.

use std::collections::HashMap;
use std::hash::Hash;

use mires::JsValue;

use crate::host::{self, Text};

pub struct OrderMap<K, V> {
    index: HashMap<K, usize>,
    entries: Vec<(K, V)>,
}

impl<K: Copy + Eq + Hash, V> OrderMap<K, V> {
    pub fn new() -> Self {
        Self {
            index: HashMap::new(),
            entries: Vec::new(),
        }
    }

    pub fn get(&self, key: K) -> Option<&V> {
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }

    pub fn contains(&self, key: K) -> bool {
        self.index.contains_key(&key)
    }

    /// The value of `key`, which `make` gives when the key is new.
    pub fn entry(&mut self, key: K, make: impl FnOnce() -> V) -> &mut V {
        let entries = &mut self.entries;
        let index = *self.index.entry(key).or_insert_with(|| {
            entries.push((key, make()));
            entries.len() - 1
        });
        &mut self.entries[index].1
    }

    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> + '_ {
        self.entries.iter().map(|(key, value)| (*key, value))
    }

    pub fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.entries.iter().map(|(key, _)| *key)
    }
}

/// A primitive that an enum, a literal or a discriminator can hold, compared as `Set` compares.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Literal {
    Undefined,
    Null,
    Boolean(bool),
    /// The bits of the number, with one zero and one NaN.
    Number(u64),
    Text(Text),
}

pub type LiteralSet = OrderMap<Literal, ()>;

impl Literal {
    pub fn number(value: f64) -> Self {
        Self::Number(
            if value.is_nan() {
                f64::NAN
            } else {
                value + 0.0
            }
            .to_bits(),
        )
    }

    /// Only well-formed strings can appear in a schema. Reject a lossy conversion
    /// instead of letting an unpaired surrogate match a literal replacement character.
    pub fn read(value: JsValue) -> Option<Self> {
        if value.is_string() {
            let text = host::text(value);
            value
                .strictly_equals(text.into())
                .then_some(Self::Text(text))
        } else if value.is_number() {
            Some(Self::number(host::number(value)))
        } else if value.is_boolean() {
            Some(Self::Boolean(value.read()))
        } else if value.is_null() {
            Some(Self::Null)
        } else {
            value.is_undefined().then_some(Self::Undefined)
        }
    }

    pub fn value(self) -> JsValue {
        match self {
            Self::Undefined => JsValue::undefined(),
            Self::Null => JsValue::null(),
            Self::Boolean(value) => value.into(),
            Self::Number(bits) => f64::from_bits(bits).into(),
            Self::Text(text) => text.into(),
        }
    }

    /// `String(value)`.
    pub fn plain(self) -> Text {
        host::to_text(self.value())
    }
}

pub fn literal_set(values: impl IntoIterator<Item = Literal>) -> LiteralSet {
    let mut set = LiteralSet::new();
    for value in values {
        set.entry(value, || ());
    }
    set
}
