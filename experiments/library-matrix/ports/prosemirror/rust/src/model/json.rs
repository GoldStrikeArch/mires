use std::rc::Rc;

use mires::collections::HashMap;

/// Values by name, in the order they were added.
pub type Fields = HashMap<String, Json>;

/// An attribute value, and what documents and steps are serialized to. All numbers are integers.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(i32),
    String(Rc<str>),
    Array(Vec<Json>),
    Object(Fields),
}

impl Json {
    pub fn string(value: &str) -> Self {
        Json::String(value.into())
    }

    /// A position, a size or a depth.
    pub fn size(value: usize) -> Self {
        Json::Number(value as i32)
    }

    pub fn object<const N: usize>(fields: [(&str, Json); N]) -> Self {
        let fields = fields.into_iter();
        Json::Object(
            fields
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
    }

    /// The name that `validate` specifications use for the type of the value.
    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "boolean",
            Json::Number(_) => "number",
            Json::String(_) => "string",
            Json::Array(_) | Json::Object(_) => "object",
        }
    }

    pub fn get(&self, name: &str) -> Option<&Json> {
        match self {
            Json::Object(fields) => fields.get(name),
            _ => None,
        }
    }

    pub fn get_str(&self, name: &str) -> Option<&str> {
        match self.get(name) {
            Some(Json::String(value)) => Some(value),
            _ => None,
        }
    }

    pub fn get_size(&self, name: &str) -> Option<usize> {
        match self.get(name) {
            Some(Json::Number(value)) => usize::try_from(*value).ok(),
            _ => None,
        }
    }

    /// The attributes in the field `attrs` of a serialized node or mark.
    pub fn get_attrs(&self) -> Option<Attrs> {
        match self.get("attrs") {
            Some(Json::Object(fields)) => Some(Attrs(Rc::new(fields.clone()))),
            _ => None,
        }
    }
}

/// Attribute values by name, in the order of the schema.
#[derive(Debug, Clone, Default)]
pub struct Attrs(Rc<Fields>);

/// Attributes to create a node or a mark with.
pub fn attrs<const N: usize>(values: [(&str, Json); N]) -> Attrs {
    values.into_iter().collect()
}

impl Attrs {
    pub fn get(&self, name: &str) -> Option<&Json> {
        self.0.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Json)> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The same attributes with one of them set.
    pub fn with(&self, name: &str, value: Json) -> Attrs {
        let mut values = (*self.0).clone();
        values.insert(name.to_owned(), value);
        Attrs(Rc::new(values))
    }

    pub fn to_json(&self) -> Json {
        Json::Object((*self.0).clone())
    }
}

impl<'a> FromIterator<(&'a str, Json)> for Attrs {
    fn from_iter<I: IntoIterator<Item = (&'a str, Json)>>(values: I) -> Self {
        let values = values.into_iter();
        Attrs(Rc::new(
            values
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        ))
    }
}

impl PartialEq for Attrs {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}
