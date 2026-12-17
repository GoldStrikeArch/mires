use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;

use crate::host::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Lte,
    Gte,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "EQ",
            Self::Ne => "NE",
            Self::Lt => "LT",
            Self::Gt => "GT",
            Self::Lte => "LTE",
            Self::Gte => "GTE",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FnId {
    Abs,
    Floor,
    Ceil,
    Avg,
    Sum,
    Contains,
    StartsWith,
    EndsWith,
    Length,
    Map,
    Max,
    Min,
    Sort,
    Keys,
    Values,
    Merge,
    MaxBy,
    MinBy,
    SortBy,
    Join,
    Reverse,
    ToArray,
    ToNumber,
    ToString,
    Type,
    NotNull,
}

impl FnId {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "abs" => Self::Abs,
            "floor" => Self::Floor,
            "ceil" => Self::Ceil,
            "avg" => Self::Avg,
            "sum" => Self::Sum,
            "contains" => Self::Contains,
            "starts_with" => Self::StartsWith,
            "ends_with" => Self::EndsWith,
            "length" => Self::Length,
            "map" => Self::Map,
            "max" => Self::Max,
            "min" => Self::Min,
            "sort" => Self::Sort,
            "keys" => Self::Keys,
            "values" => Self::Values,
            "merge" => Self::Merge,
            "max_by" => Self::MaxBy,
            "min_by" => Self::MinBy,
            "sort_by" => Self::SortBy,
            "join" => Self::Join,
            "reverse" => Self::Reverse,
            "to_array" => Self::ToArray,
            "to_number" => Self::ToNumber,
            "to_string" => Self::ToString,
            "type" => Self::Type,
            "not_null" => Self::NotNull,
            _ => return None,
        })
    }
}

pub enum Expr {
    Undefined,
    Identity,
    Current,
    Field(V),
    Literal(V),
    Index(f64),
    Slice([Option<f64>; 3]),
    Pipe(Box<Expr>, Box<Expr>),
    IndexExpression(Box<Expr>, Box<Expr>),
    Subexpression(Box<Expr>, Box<Expr>),
    Projection(Box<Expr>, Box<Expr>),
    ValueProjection(Box<Expr>, Box<Expr>),
    FilterProjection(Box<Expr>, Box<Expr>, Box<Expr>),
    Flatten(Box<Expr>),
    Comparator(CmpOp, Box<Expr>, Box<Expr>),
    AndExpression(Box<Expr>, Box<Expr>),
    OrExpression(Box<Expr>, Box<Expr>),
    NotExpression(Box<Expr>),
    MultiSelectHash(Vec<(V, Expr)>),
    MultiSelectList(Vec<Expr>),
    ExpressionReference(Rc<Expr>),
    Function {
        name: V,
        id: Option<FnId>,
        children: Vec<Expr>,
    },
}

impl Expr {
    pub fn to_js(&self) -> V {
        match self {
            Self::Undefined => und(),
            Self::Identity => node("Identity"),
            Self::Current => node("Current"),
            Self::Field(name) => named("Field", *name),
            Self::Literal(v) => leaf("Literal", *v),
            Self::Index(v) => leaf("Index", num(*v)),
            Self::Slice(parts) => {
                let js_parts = [
                    parts[0].map_or_else(nil, num),
                    parts[1].map_or_else(nil, num),
                    parts[2].map_or_else(nil, num),
                ];
                children("Slice", &js_parts)
            }
            Self::Pipe(a, b) => children("Pipe", &[a.to_js(), b.to_js()]),
            Self::IndexExpression(a, b) => children("IndexExpression", &[a.to_js(), b.to_js()]),
            Self::Subexpression(a, b) => children("Subexpression", &[a.to_js(), b.to_js()]),
            Self::Projection(a, b) => children("Projection", &[a.to_js(), b.to_js()]),
            Self::ValueProjection(a, b) => children("ValueProjection", &[a.to_js(), b.to_js()]),
            Self::FilterProjection(a, b, c) => {
                children("FilterProjection", &[a.to_js(), b.to_js(), c.to_js()])
            }
            Self::Flatten(a) => children("Flatten", &[a.to_js()]),
            Self::Comparator(op, a, b) => {
                let n = named("Comparator", s(op.as_str()));
                set(n, "children", list(&[a.to_js(), b.to_js()]));
                n
            }
            Self::AndExpression(a, b) => children("AndExpression", &[a.to_js(), b.to_js()]),
            Self::OrExpression(a, b) => children("OrExpression", &[a.to_js(), b.to_js()]),
            Self::NotExpression(a) => children("NotExpression", &[a.to_js()]),
            Self::MultiSelectHash(pairs) => {
                let out = array();
                for (name, val) in pairs {
                    let pair = named("KeyValuePair", *name);
                    set(pair, "value", val.to_js());
                    push(out, pair);
                }
                let n = node("MultiSelectHash");
                set(n, "children", out);
                n
            }
            Self::MultiSelectList(items) => {
                let out = array();
                for item in items {
                    push(out, item.to_js());
                }
                let n = node("MultiSelectList");
                set(n, "children", out);
                n
            }
            Self::ExpressionReference(inner) => children("ExpressionReference", &[inner.to_js()]),
            Self::Function {
                name, children: cs, ..
            } => {
                let out = array();
                for c in cs {
                    push(out, c.to_js());
                }
                let n = named("Function", *name);
                set(n, "children", out);
                n
            }
        }
    }

    pub fn to_expref_js(&self) -> V {
        let c = self.to_js();
        set(c, "jmespathType", s("Expref"));
        c
    }
}
