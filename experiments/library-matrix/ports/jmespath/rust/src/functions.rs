use alloc::rc::Rc;
use core::cmp::Ordering;
use mires::callback;

use crate::ast::{Expr, FnId};
use crate::eval::{compare, eval_js, kind, kind_js, EvalVal, Kind};
use crate::host::*;

#[derive(Clone, Copy)]
enum ArgKind {
    Any,
    Number,
    Numbers,
    String,
    Strings,
    Array,
    Object,
    Expref,
    ArrayOrString,
    ObjectOrStringOrArray,
    NumbersOrStrings,
}

fn subtype(a: V, t: Kind) -> bool {
    is_array(a) && (0..len(a)).all(|i| kind_js(at(a, i)) == t)
}

#[inline]
fn valid(value: &EvalVal, expected: ArgKind) -> bool {
    match expected {
        ArgKind::Any => true,
        ArgKind::Number => kind(value) == Kind::Number,
        ArgKind::Numbers => matches!(value, EvalVal::Js(v) if subtype(*v, Kind::Number)),
        ArgKind::String => kind(value) == Kind::String,
        ArgKind::Strings => matches!(value, EvalVal::Js(v) if subtype(*v, Kind::String)),
        ArgKind::Array => kind(value) == Kind::Array,
        ArgKind::Object => kind(value) == Kind::Object,
        ArgKind::Expref => kind(value) == Kind::Expref,
        ArgKind::ArrayOrString => matches!(kind(value), Kind::Array | Kind::String),
        ArgKind::ObjectOrStringOrArray => {
            matches!(kind(value), Kind::Object | Kind::String | Kind::Array)
        }
        ArgKind::NumbersOrStrings => {
            matches!(value, EvalVal::Js(v) if subtype(*v, Kind::Number) || subtype(*v, Kind::String))
        }
    }
}

fn signature(id: FnId) -> &'static [ArgKind] {
    match id {
        FnId::Abs | FnId::Floor | FnId::Ceil => &[ArgKind::Number],
        FnId::Avg | FnId::Sum => &[ArgKind::Numbers],
        FnId::Contains => &[ArgKind::ArrayOrString, ArgKind::Any],
        FnId::StartsWith | FnId::EndsWith => &[ArgKind::String, ArgKind::String],
        FnId::Length => &[ArgKind::ObjectOrStringOrArray],
        FnId::Map => &[ArgKind::Expref, ArgKind::Array],
        FnId::Max | FnId::Min | FnId::Sort => &[ArgKind::NumbersOrStrings],
        FnId::Keys | FnId::Values | FnId::Merge => &[ArgKind::Object],
        FnId::MaxBy | FnId::MinBy | FnId::SortBy => &[ArgKind::Array, ArgKind::Expref],
        FnId::Join => &[ArgKind::String, ArgKind::Strings],
        FnId::Reverse => &[ArgKind::ArrayOrString],
        FnId::ToArray | FnId::ToNumber | FnId::ToString | FnId::Type | FnId::NotNull => {
            &[ArgKind::Any]
        }
    }
}

fn sort_by(a: V, expref: Rc<Expr>) -> Answer {
    let items = slice(a, 0, len(a));
    if len(items) == 0 {
        return Ok(items);
    }
    let required = kind_js(eval_js(&expref, at(items, 0))?);
    if !matches!(required, Kind::Number | Kind::String) {
        return Err("invalid-type");
    }
    let decorated = array();
    for i in 0..len(items) {
        push(decorated, num(i as f64));
    }
    let failure = array();
    let comparator = callback(move |x: mires::JsValue, y: mires::JsValue| {
        if len(failure) > 0 {
            return num(0.0);
        }
        let (i, j) = (number(x), number(y));
        let order = eval_js(&expref, at(items, i as usize)).and_then(|key_a| {
            let key_b = eval_js(&expref, at(items, j as usize))?;
            if kind_js(key_a) != required || kind_js(key_b) != required {
                return Err("invalid-type");
            }
            Ok(match compare(key_a, key_b) {
                Some(Ordering::Greater) => 1.0,
                Some(Ordering::Less) => -1.0,
                _ => i - j,
            })
        });
        match order {
            Ok(order) => num(order),
            Err(category) => {
                push(failure, s(category));
                num(0.0)
            }
        }
    });
    sort_with(decorated, comparator);
    if len(failure) > 0 {
        return Err(text(at(failure, 0)));
    }
    let out = array();
    for i in 0..len(decorated) {
        push(out, at(items, number(at(decorated, i)) as usize));
    }
    Ok(out)
}

pub fn call(id: FnId, args: &[EvalVal]) -> Answer {
    let sig = signature(id);
    let variadic = matches!(id, FnId::Merge | FnId::NotNull);
    if args.len() < sig.len() || (!variadic && args.len() != sig.len()) {
        return Err("invalid-arity");
    }
    for (i, &expected) in sig.iter().enumerate() {
        if !valid(&args[i], expected) {
            return Err("invalid-type");
        }
    }
    Ok(match id {
        FnId::Abs => num(number(args[0].as_js()).abs()),
        FnId::Ceil => num(ceil(number(args[0].as_js()))),
        FnId::Floor => num(floor(number(args[0].as_js()))),
        FnId::Avg | FnId::Sum => {
            let a = args[0].as_js();
            let mut total = 0.0;
            for i in 0..len(a) {
                total += number(at(a, i));
            }
            num(if id == FnId::Avg {
                total / (len(a) as f64)
            } else {
                total
            })
        }
        FnId::Contains => V::erase(index_of(args[0].as_js(), args[1].as_js()) >= 0),
        FnId::StartsWith => V::erase(last_index_of(args[0].as_js(), args[1].as_js()) == 0),
        FnId::EndsWith => {
            let a = args[0].as_js();
            let b = args[1].as_js();
            V::erase(index_from(a, b, len(a) as i32 - len(b) as i32) >= 0)
        }
        FnId::Length => {
            let a = args[0].as_js();
            num(if kind(&args[0]) == Kind::Object {
                len(keys(a))
            } else {
                len(a)
            } as f64)
        }
        FnId::Join => join(args[1].as_js(), args[0].as_js()),
        FnId::Type => match kind(&args[0]) {
            Kind::Undefined => und(),
            k => s(k.as_str()),
        },
        FnId::Keys => keys(args[0].as_js()),
        FnId::Values => values(args[0].as_js()),
        FnId::ToArray => {
            let a = args[0].as_js();
            if is_array(a) { a } else { list(&[a]) }
        }
        FnId::ToNumber => {
            let a = args[0].as_js();
            if a.is_number() {
                a
            } else if a.is_string() && !number(a).is_nan() {
                num(number(a))
            } else {
                nil()
            }
        }
        FnId::ToString => {
            let a = args[0].as_js();
            if a.is_string() { a } else { stringify(a) }
        }
        FnId::NotNull => {
            let mut result = nil();
            for arg in args {
                let v = arg.as_js();
                if !v.is_null() {
                    result = v;
                    break;
                }
            }
            result
        }
        FnId::Reverse => {
            let a = args[0].as_js();
            if a.is_string() {
                let mut x = s("");
                for i in (0..len(a)).rev() {
                    x = x + slice(a, i, i + 1);
                }
                x
            } else {
                reverse(slice(a, 0, len(a)))
            }
        }
        FnId::Sort => {
            let a = args[0].as_js();
            sort(slice(a, 0, len(a)))
        }
        FnId::Merge => {
            let out = obj();
            for arg in args {
                let x = arg.as_js();
                if x.is_null() || x.is_undefined() {
                    continue;
                }
                let ks = keys(x);
                for j in 0..len(ks) {
                    let key = at(ks, j);
                    put(
                        out,
                        key,
                        prop(if x.is_object() { x } else { boxed(x) }, key),
                    );
                }
            }
            out
        }
        FnId::Max | FnId::Min => {
            let a = args[0].as_js();
            if len(a) == 0 {
                return Ok(nil());
            }
            let max = id == FnId::Max;
            if at(a, 0).is_number() {
                let mut best = if max { f64::NEG_INFINITY } else { f64::INFINITY };
                for i in 0..len(a) {
                    let x = number(at(a, i));
                    best = if max { math_max(best, x) } else { math_min(best, x) };
                }
                num(best)
            } else {
                let mut best = at(a, 0);
                for i in 1..len(a) {
                    let item = at(a, i);
                    let replace = if max {
                        locale_compare(best, item) < 0
                    } else {
                        locale_compare(item, best) < 0
                    };
                    if replace {
                        best = item;
                    }
                }
                best
            }
        }
        FnId::Map => {
            let EvalVal::Expref(ref expref) = args[0] else {
                return Err("syntax");
            };
            let b = args[1].as_js();
            let out = array();
            for i in 0..len(b) {
                push(out, eval_js(expref, at(b, i))?);
            }
            out
        }
        FnId::MinBy | FnId::MaxBy => {
            let a = args[0].as_js();
            let EvalVal::Expref(ref expref) = args[1] else {
                return Err("syntax");
            };
            let max = id == FnId::MaxBy;
            let mut extreme = num(if max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
            let mut out = und();
            for i in 0..len(a) {
                let item = at(a, i);
                let key = eval_js(expref, item)?;
                if !matches!(kind_js(key), Kind::Number | Kind::String) {
                    return Err("invalid-type");
                }
                if compare(key, extreme)
                    == Some(if max {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    })
                {
                    extreme = key;
                    out = item;
                }
            }
            out
        }
        FnId::SortBy => {
            let a = args[0].as_js();
            let EvalVal::Expref(ref expref) = args[1] else {
                return Err("syntax");
            };
            sort_by(a, Rc::clone(expref))?
        }
    })
}
