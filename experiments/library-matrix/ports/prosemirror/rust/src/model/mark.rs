use std::rc::Rc;

use super::{Attrs, Error, Fields, Json, MarkType, Result, Schema};

/// A piece of information that is attached to a node, such as emphasis or a link.
#[derive(Clone)]
pub struct Mark {
    pub ty: Rc<MarkType>,
    pub attrs: Attrs,
}

/// The marks of a node, in the order of the schema. Clones share them.
pub type Marks = Rc<Vec<Mark>>;

impl PartialEq for Mark {
    fn eq(&self, other: &Self) -> bool {
        self.ty.id == other.ty.id && self.attrs == other.attrs
    }
}

impl Mark {
    /// The set with this mark added, without the marks it excludes.
    pub fn add_to_set(&self, set: &Marks) -> Marks {
        let mut result = Vec::with_capacity(set.len() + 1);
        let mut placed = false;
        for other in set.iter() {
            if self == other {
                return set.clone();
            }
            if self.ty.excludes(other.ty.id) {
                continue;
            }
            if other.ty.excludes(self.ty.id) {
                return set.clone();
            }
            if !placed && other.ty.id > self.ty.id {
                result.push(self.clone());
                placed = true;
            }
            result.push(other.clone());
        }
        if !placed {
            result.push(self.clone());
        }
        result.into()
    }

    pub fn remove_from_set(&self, set: &Marks) -> Marks {
        match set.iter().position(|mark| mark == self) {
            Some(index) => [&set[..index], &set[index + 1..]].concat().into(),
            None => set.clone(),
        }
    }

    pub fn is_in_set(&self, set: &[Mark]) -> bool {
        set.contains(self)
    }

    pub fn to_json(&self) -> Json {
        let mut fields = Fields::default();
        fields.insert("type".to_owned(), Json::String(self.ty.name.clone()));
        if !self.attrs.is_empty() {
            fields.insert("attrs".to_owned(), self.attrs.to_json());
        }
        Json::Object(fields)
    }

    pub fn from_json(schema: &Schema, json: Option<&Json>) -> Result<Mark> {
        let Some(json @ Json::Object(_)) = json else {
            return Err(Error::range("Invalid input for Mark.fromJSON"));
        };
        let name = json.get_str("type").unwrap_or_default();
        let ty = schema
            .mark_type(name)
            .ok_or_else(|| Error::range(format!("There is no mark type {name} in this schema")))?;
        ty.create(json.get_attrs().as_ref())
    }
}

pub fn same_set(a: &Marks, b: &Marks) -> bool {
    Rc::ptr_eq(a, b) || a == b
}

/// Sorts marks into the order of the schema.
pub fn set_from(marks: &[Mark]) -> Marks {
    let mut set = marks.to_vec();
    set.sort_by_key(|mark| mark.ty.id);
    set.into()
}
