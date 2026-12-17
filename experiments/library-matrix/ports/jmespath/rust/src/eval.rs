use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ast::{CmpOp, Expr};
use crate::functions;
use crate::host::*;

#[derive(Clone)]
pub enum EvalVal {
    Js(V),
    Expref(Rc<Expr>),
}

impl EvalVal {
    #[inline]
    pub fn into_js(self) -> V {
        match self {
            Self::Js(v) => v,
            Self::Expref(expr) => expr.to_expref_js(),
        }
    }

    #[inline]
    pub fn as_js(&self) -> V {
        match self {
            Self::Js(v) => *v,
            Self::Expref(expr) => expr.to_expref_js(),
        }
    }
}

pub type EvalResult = Result<EvalVal, &'static str>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Null,
    String,
    Number,
    Boolean,
    Array,
    Object,
    Expref,
    Undefined,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::String => "string",
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::Array => "array",
            Self::Object => "object",
            Self::Expref => "expref",
            Self::Undefined => "undefined",
        }
    }
}

#[inline]
pub fn kind_js(v: V) -> Kind {
    if v.is_null() {
        Kind::Null
    } else if v.is_string() {
        Kind::String
    } else if v.is_number() {
        Kind::Number
    } else if v.is_boolean() {
        Kind::Boolean
    } else if is_array(v) {
        Kind::Array
    } else if v.is_object() {
        if field(v, "jmespathType").strictly_equals(s("Expref")) {
            Kind::Expref
        } else {
            Kind::Object
        }
    } else {
        Kind::Undefined
    }
}

#[inline]
pub fn kind(v: &EvalVal) -> Kind {
    match v {
        EvalVal::Expref(_) => Kind::Expref,
        EvalVal::Js(js) => kind_js(*js),
    }
}

fn falsy(v: &EvalVal) -> bool {
    match v {
        EvalVal::Expref(_) => false,
        EvalVal::Js(js) => match kind_js(*js) {
            Kind::Null => true,
            Kind::Boolean => !js.read::<bool>(),
            Kind::Array | Kind::String => len(*js) == 0,
            Kind::Object | Kind::Expref => len(keys(*js)) == 0,
            Kind::Number | Kind::Undefined => false,
        },
    }
}

fn equal(a: V, b: V) -> bool {
    if a.strictly_equals(b) {
        return true;
    }
    let tag = |v: V| match kind_js(v) {
        Kind::Expref => Kind::Object,
        t => t,
    };
    let t = tag(a);
    if t != tag(b) {
        return false;
    }
    if t == Kind::Array {
        return len(a) == len(b) && (0..len(a)).all(|i| equal(at(a, i), at(b, i)));
    }
    if t == Kind::Object {
        let ka = keys(a);
        let kb = keys(b);
        return (0..len(ka)).all(|i| equal(prop(a, at(ka, i)), prop(b, at(ka, i))))
            && (0..len(kb)).all(|i| index_of(ka, at(kb, i)) >= 0);
    }
    false
}

pub fn compare(a: V, b: V) -> Option<Ordering> {
    let a = if a.is_object() && !a.is_null() {
        string(a)
    } else {
        a
    };
    let b = if b.is_object() && !b.is_null() {
        string(b)
    } else {
        b
    };
    if a.is_string() && b.is_string() {
        if a.strictly_equals(b) {
            return Some(Ordering::Equal);
        }
        let la = len(a);
        let lb = len(b);
        let n = la.min(lb);
        for i in 0..n {
            let ca = unit(a, i);
            let cb = unit(b, i);
            if ca != cb {
                return Some(if ca < cb {
                    Ordering::Less
                } else {
                    Ordering::Greater
                });
            }
        }
        Some(la.cmp(&lb))
    } else {
        number(a).partial_cmp(&number(b))
    }
}

#[inline]
pub fn eval_js(n: &Expr, v: V) -> Answer {
    Ok(eval(n, v)?.into_js())
}

pub fn eval(n: &Expr, v: V) -> EvalResult {
    match n {
        Expr::Undefined => Err("syntax"),
        Expr::Field(name) => {
            if v.is_object() && !v.is_null() && !is_array(v) {
                let x = prop(v, *name);
                Ok(EvalVal::Js(if x.is_undefined() { nil() } else { x }))
            } else {
                Ok(EvalVal::Js(nil()))
            }
        }
        Expr::Identity | Expr::Current => Ok(EvalVal::Js(v)),
        Expr::Literal(val) => Ok(EvalVal::Js(*val)),
        Expr::Pipe(a, b) | Expr::IndexExpression(a, b) | Expr::Subexpression(a, b) => {
            let left = eval_js(a, v)?;
            eval(b, left)
        }
        Expr::Index(p) => Ok(EvalVal::Js(index(*p, v))),
        Expr::Slice(parts) => Ok(EvalVal::Js(slice(parts, v)?)),
        Expr::Projection(a, b) => {
            let src = eval_js(a, v)?;
            if !is_array(src) {
                return Ok(EvalVal::Js(nil()));
            }
            Ok(EvalVal::Js(project(src, b)?))
        }
        Expr::ValueProjection(a, b) => {
            let src = eval_js(a, v)?;
            if !matches!(kind_js(src), Kind::Object | Kind::Expref) {
                return Ok(EvalVal::Js(nil()));
            }
            Ok(EvalVal::Js(project(values(src), b)?))
        }
        Expr::FilterProjection(left, right, cond) => {
            Ok(EvalVal::Js(filter_projection(left, right, cond, v)?))
        }
        Expr::Flatten(a) => Ok(EvalVal::Js(flatten(eval_js(a, v)?))),
        Expr::Comparator(op, a, b) => Ok(EvalVal::Js(comparator(*op, a, b, v)?)),
        Expr::AndExpression(a, b) => {
            let left = eval(a, v)?;
            if !falsy(&left) {
                eval(b, v)
            } else {
                Ok(left)
            }
        }
        Expr::OrExpression(a, b) => {
            let left = eval(a, v)?;
            if falsy(&left) {
                eval(b, v)
            } else {
                Ok(left)
            }
        }
        Expr::NotExpression(a) => Ok(EvalVal::Js(V::erase(falsy(&eval(a, v)?)))),
        Expr::MultiSelectHash(pairs) => {
            if v.is_null() {
                return Ok(EvalVal::Js(nil()));
            }
            let result = obj();
            for (name, expr) in pairs {
                put(result, *name, eval_js(expr, v)?);
            }
            Ok(EvalVal::Js(result))
        }
        Expr::MultiSelectList(items) => {
            if v.is_null() {
                return Ok(EvalVal::Js(nil()));
            }
            let result = array();
            for expr in items {
                push(result, eval_js(expr, v)?);
            }
            Ok(EvalVal::Js(result))
        }
        Expr::ExpressionReference(inner) => {
            if matches!(inner.as_ref(), Expr::Undefined) {
                return Err("syntax");
            }
            Ok(EvalVal::Expref(Rc::clone(inner)))
        }
        Expr::Function { id, children, .. } => {
            let mut args = Vec::with_capacity(children.len());
            for c in children {
                args.push(eval(c, v)?);
            }
            let Some(fn_id) = *id else {
                return Err("unknown-function");
            };
            Ok(EvalVal::Js(functions::call(fn_id, &args)?))
        }
    }
}

fn index(p: f64, v: V) -> V {
    if !is_array(v) {
        return nil();
    }
    let idx = if p < 0.0 { p + len(v) as f64 } else { p };
    let x = if idx >= 0.0 && idx < len(v) as f64 {
        at(v, idx as usize)
    } else {
        und()
    };
    if x.is_undefined() { nil() } else { x }
}

fn cap_slice_range(length: f64, actual: f64, step: f64) -> f64 {
    if actual < 0.0 {
        let value = actual + length;
        if value < 0.0 {
            if step < 0.0 { -1.0 } else { 0.0 }
        } else {
            value
        }
    } else if actual >= length {
        if step < 0.0 { length - 1.0 } else { length }
    } else {
        actual
    }
}

fn slice(parts: &[Option<f64>; 3], v: V) -> Answer {
    if !is_array(v) {
        return Ok(nil());
    }
    let step = parts[2].unwrap_or(1.0);
    if step == 0.0 {
        return Err("invalid-value");
    }
    let length = len(v) as f64;
    let negative = step < 0.0;
    let mut i = if let Some(start) = parts[0] {
        cap_slice_range(length, start, step)
    } else if negative {
        length - 1.0
    } else {
        0.0
    };
    let stop = if let Some(stop) = parts[1] {
        cap_slice_range(length, stop, step)
    } else if negative {
        -1.0
    } else {
        length
    };
    let result = array();
    while if step > 0.0 { i < stop } else { i > stop } {
        push(result, at(v, i as usize));
        i += step;
    }
    Ok(result)
}

fn project(src: V, rhs: &Expr) -> Answer {
    let result = array();
    let n = len(src);
    for i in 0..n {
        let val = eval_js(rhs, at(src, i))?;
        if !val.is_null() {
            push(result, val);
        }
    }
    Ok(result)
}

fn filter_projection(left: &Expr, right: &Expr, cond: &Expr, v: V) -> Answer {
    let src = eval_js(left, v)?;
    if !is_array(src) {
        return Ok(nil());
    }
    let filtered = array();
    let n = len(src);
    for i in 0..n {
        let item = at(src, i);
        if !falsy(&eval(cond, item)?) {
            push(filtered, item);
        }
    }
    project(filtered, right)
}

fn flatten(src: V) -> V {
    if !is_array(src) {
        return nil();
    }
    let result = array();
    for i in 0..len(src) {
        let x = at(src, i);
        if is_array(x) {
            for j in 0..len(x) {
                push(result, at(x, j));
            }
        } else {
            push(result, x);
        }
    }
    result
}

fn comparator(op: CmpOp, a_expr: &Expr, b_expr: &Expr, v: V) -> Answer {
    let a = eval_js(a_expr, v)?;
    let b = eval_js(b_expr, v)?;
    let ok = match op {
        CmpOp::Eq => equal(a, b),
        CmpOp::Ne => !equal(a, b),
        CmpOp::Lt => compare(a, b) == Some(Ordering::Less),
        CmpOp::Gt => compare(a, b) == Some(Ordering::Greater),
        CmpOp::Lte => compare(a, b).is_some_and(|x| x != Ordering::Greater),
        CmpOp::Gte => compare(a, b).is_some_and(|x| x != Ordering::Less),
    };
    Ok(V::erase(ok))
}
