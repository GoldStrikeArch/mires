//! Schemas, the combinators that make them, and what a container wants to know about its parts.

use std::cell::OnceCell;
use std::collections::HashSet;
use std::rc::{Rc, Weak};

use mires::JsValue;

use crate::checks::Check;
use crate::host::Text;
use crate::issue::{ErrorText, Payload};
use crate::lazy_prop::LazyProp;
use crate::memo::Memo;
use crate::ordered::{literal_set, Literal, LiteralSet, OrderMap};

pub type SchemaRef = Rc<Schema>;
pub type PropValues = OrderMap<Text, LiteralSet>;

pub struct Schema {
    pub def: Def,
    pub error: ErrorText,
    pub checks: Vec<Check>,
    pub memo: Memo,
    optin: LazyProp<OptIn>,
    optional_out: LazyProp<bool>,
    values: LazyProp<Option<Rc<LiteralSet>>>,
    prop_values: LazyProp<Option<Rc<PropValues>>>,
}

pub enum Def {
    String {
        coerce: bool,
    },
    Number {
        coerce: bool,
    },
    Boolean {
        coerce: bool,
    },
    Null,
    Undefined,
    Any,
    Never,
    /// An enum or a literal: the values as given, and as a set.
    Choice {
        values: Rc<[Literal]>,
        set: Rc<LiteralSet>,
    },
    Array(SchemaRef),
    Tuple {
        items: Vec<SchemaRef>,
        rest: Option<SchemaRef>,
    },
    Object(Object),
    Record {
        key: SchemaRef,
        value: SchemaRef,
    },
    Union(Vec<SchemaRef>),
    DiscriminatedUnion(DiscriminatedUnion),
    Intersection(SchemaRef, SchemaRef),
    Optional(SchemaRef),
    Nullable(SchemaRef),
    Default(SchemaRef, JsValue),
    Catch(SchemaRef, JsValue),
    Transform(fn(JsValue, &mut Payload) -> JsValue),
    Pipe(SchemaRef, SchemaRef),
    Lazy {
        getter: Box<dyn Fn() -> SchemaRef>,
        inner: OnceCell<Weak<Schema>>,
    },
}

pub struct Object {
    pub shape: Vec<(Text, SchemaRef)>,
    pub catchall: Option<SchemaRef>,
    pub key_set: OnceCell<HashSet<Text>>,
}

pub struct DiscriminatedUnion {
    pub discriminator: Text,
    pub options: Vec<SchemaRef>,
    /// `None` for a value that more than one option claims.
    pub by_value: OnceCell<OrderMap<Literal, Option<SchemaRef>>>,
}

/// What a schema makes of an absent key.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum OptIn {
    #[default]
    Required,
    Optional,
    Defaulted,
}

impl Schema {
    pub fn new(def: Def, error: ErrorText) -> Self {
        Self {
            def,
            error,
            checks: Vec::new(),
            memo: Memo::new(),
            optin: LazyProp::new(),
            optional_out: LazyProp::new(),
            values: LazyProp::new(),
            prop_values: LazyProp::new(),
        }
    }

    pub fn check(mut self, checks: impl IntoIterator<Item = Check>) -> Self {
        self.checks.extend(checks);
        self
    }

    pub fn choice(values: Vec<Literal>, error: ErrorText) -> Self {
        let set = literal_set(values.iter().copied());
        Self::new(
            Def::Choice {
                values: values.into(),
                set: Rc::new(set),
            },
            error,
        )
    }

    pub fn object(
        shape: Vec<(Text, SchemaRef)>,
        catchall: Option<SchemaRef>,
        error: ErrorText,
    ) -> Self {
        Self::new(
            Def::Object(Object {
                shape,
                catchall,
                key_set: OnceCell::new(),
            }),
            error,
        )
    }

    pub fn discriminated_union(
        discriminator: Text,
        options: Vec<SchemaRef>,
        error: ErrorText,
    ) -> Self {
        for (index, option) in options.iter().enumerate() {
            if let Def::Object(object) = &option.def {
                assert!(
                    object.shape.iter().any(|(key, _)| *key == discriminator),
                    "Invalid discriminated union option at index \"{index}\""
                );
            }
        }
        Self::new(
            Def::DiscriminatedUnion(DiscriminatedUnion {
                discriminator,
                options,
                by_value: OnceCell::new(),
            }),
            error,
        )
    }

    pub fn lazy(getter: impl Fn() -> SchemaRef + 'static) -> Self {
        Self::new(
            Def::Lazy {
                getter: Box::new(getter),
                inner: OnceCell::new(),
            },
            None,
        )
    }

    /// The schema a lazy one stands for, if this is a lazy one that has been resolved.
    pub fn resolved(&self) -> Option<SchemaRef> {
        match &self.def {
            Def::Lazy { inner, .. } => inner.get().and_then(Weak::upgrade),
            _ => None,
        }
    }

    pub fn optin(&self) -> OptIn {
        self.optin.read(|| match &self.def {
            Def::Union(options) | Def::DiscriminatedUnion(DiscriminatedUnion { options, .. }) => {
                if options
                    .iter()
                    .any(|option| option.optin() == OptIn::Defaulted)
                {
                    OptIn::Defaulted
                } else if options
                    .iter()
                    .any(|option| option.optin() != OptIn::Required)
                {
                    OptIn::Optional
                } else {
                    OptIn::Required
                }
            }
            Def::Optional(inner) | Def::Catch(inner, _) => match inner.optin() {
                OptIn::Defaulted => OptIn::Defaulted,
                _ => OptIn::Optional,
            },
            Def::Nullable(inner) | Def::Pipe(inner, _) => inner.optin(),
            Def::Default(..) => OptIn::Defaulted,
            Def::Transform(_) => OptIn::Optional,
            Def::Lazy { getter, inner } => resolve(getter, inner).optin(),
            _ => OptIn::Required,
        })
    }

    /// Whether the output may lack the key: `optout === 'optional'`.
    pub fn is_optional_out(&self) -> bool {
        self.optional_out.read(|| match &self.def {
            Def::Union(options) | Def::DiscriminatedUnion(DiscriminatedUnion { options, .. }) => {
                options.iter().any(|option| option.is_optional_out())
            }
            Def::Optional(_) => true,
            Def::Nullable(inner) | Def::Catch(inner, _) | Def::Pipe(_, inner) => {
                inner.is_optional_out()
            }
            Def::Lazy { getter, inner } => resolve(getter, inner).is_optional_out(),
            _ => false,
        })
    }

    /// Every value the schema accepts, when that is a finite list.
    pub fn values(&self) -> Option<Rc<LiteralSet>> {
        self.values.read(|| match &self.def {
            Def::Null => Some(Rc::new(literal_set([Literal::Null]))),
            Def::Undefined => Some(Rc::new(literal_set([Literal::Undefined]))),
            Def::Choice { set, .. } => Some(set.clone()),
            Def::Union(options) | Def::DiscriminatedUnion(DiscriminatedUnion { options, .. }) => {
                let sets = options
                    .iter()
                    .map(|option| option.values())
                    .collect::<Option<Vec<_>>>()?;
                Some(Rc::new(literal_set(sets.iter().flat_map(|set| set.keys()))))
            }
            Def::Optional(inner) => with(inner, Literal::Undefined),
            Def::Nullable(inner) => with(inner, Literal::Null),
            Def::Default(inner, _) | Def::Catch(inner, _) | Def::Pipe(inner, _) => inner.values(),
            _ => None,
        })
    }

    /// The finite lists of values of an object's fields, for discriminators.
    pub fn prop_values(&self) -> Option<Rc<PropValues>> {
        self.prop_values.read(|| match &self.def {
            Def::Object(object) => Some(Rc::new(object_prop_values(object))),
            Def::DiscriminatedUnion(union) => Some(Rc::new(union_prop_values(union))),
            Def::Pipe(inner, _) => inner.prop_values(),
            Def::Lazy { getter, inner } => resolve(getter, inner).prop_values(),
            _ => None,
        })
    }
}

pub fn resolve(getter: &dyn Fn() -> SchemaRef, inner: &OnceCell<Weak<Schema>>) -> SchemaRef {
    inner
        .get_or_init(|| Rc::downgrade(&getter()))
        .upgrade()
        .expect("the definitions live as long as the schema")
}

fn with(inner: &Schema, extra: Literal) -> Option<Rc<LiteralSet>> {
    inner
        .values()
        .map(|values| Rc::new(literal_set(values.keys().chain([extra]))))
}

fn object_prop_values(object: &Object) -> PropValues {
    let mut props = PropValues::new();
    for (key, field) in &object.shape {
        if let Some(values) = field.values() {
            let known = props.entry(key, LiteralSet::new);
            for value in values.keys() {
                known.entry(value, || ());
            }
            if field.optin() != OptIn::Required {
                known.entry(Literal::Undefined, || ());
            }
        }
    }
    props
}

fn union_prop_values(union: &DiscriminatedUnion) -> PropValues {
    let mut props = PropValues::new();
    let mut omittable = 0;
    for (index, option) in union.options.iter().enumerate() {
        let Some(values) = option
            .prop_values()
            .filter(|values| values.keys().next().is_some())
        else {
            panic!("Invalid discriminated union option at index \"{index}\"");
        };
        if values
            .get(union.discriminator)
            .is_some_and(|values| values.contains(Literal::Undefined))
        {
            omittable += 1;
        }
        for (key, values) in values.iter() {
            let known = props.entry(key, LiteralSet::new);
            for value in values.keys() {
                known.entry(value, || ());
            }
        }
    }
    if omittable > 1 {
        let kept = props
            .get(union.discriminator)
            .map(|values| literal_set(values.keys().filter(|value| *value != Literal::Undefined)));
        if let Some(kept) = kept {
            *props.entry(union.discriminator, LiteralSet::new) = kept;
        }
    }
    props
}
