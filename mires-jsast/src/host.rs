//! The dynamic host operations identified by `rcgjs.host.*` markers.
//! Both compiler lanes use this contract after decoding the marker identity.

use std::fmt;

pub use rcgjs_object::ident::{extern_import_name, fnv1a64, readable_ident};

use crate::evaluation::{captured, OperandEvaluation};
use crate::jsast::{self, BinOp, Expr, UnOp};
use crate::ptr;

/// Primitive `typeof` tag tested by [`HostOperation::TypeIs`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsTypeof {
    Boolean,
    Number,
    BigInt,
    String,
    Function,
}

impl JsTypeof {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Number => "number",
            Self::BigInt => "bigint",
            Self::String => "string",
            Self::Function => "function",
        }
    }
}

/// Failure when lowering a [`HostOperation`] into a JavaScript expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostLowerError {
    /// [`HostOperation::lower_array`] was called on an operation that does not accept an argument array.
    ArrayUnsupported(HostOperation),
    /// The caller provided a different number of arguments than [`HostOperation::arity`].
    ArityMismatch {
        operation: HostOperation,
        expected: usize,
        found: usize,
    },
}

impl fmt::Display for HostLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArrayUnsupported(_) => {
                f.write_str("only invocation and construction accept an argument array")
            }
            Self::ArityMismatch {
                operation,
                expected,
                ..
            } => write!(f, "host operation {operation:?} takes {expected} arguments"),
        }
    }
}

impl std::error::Error for HostLowerError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostOperation {
    Undefined,
    Null,
    IsUndefined,
    IsNull,
    Truthy,
    StrictEq,
    Add,
    TypeIs(JsTypeof),
    IsObject,
    IsInteger,
    BigIntRange,
    Erase,
    Invoke,
    Construct,
    /// `JsUint8Array::from_slice`: a Rust byte slice copied into a fresh, exact-length
    /// `Uint8Array` by one runtime call (`__rt.u8array_from_bytes`).
    Uint8ArrayFromBytes,
    /// `JsUint8Array::len`: a `Uint8Array`'s length read from its internal slots
    /// (`__rt.u8array_length`), which an own `length` property cannot shadow.
    Uint8ArrayLength,
    /// `JsUint8Array::copy_to_slice`: a `Uint8Array`'s bytes copied into a Rust byte slice of
    /// the same length by one runtime call (`__rt.u8array_into_bytes`).
    Uint8ArrayIntoBytes,
    /// `mires_js::abort`: terminates execution with a registered compiler abort (`__rt.js_abort`).
    Abort,
}

impl HostOperation {
    pub fn from_marker(marker: &str) -> Option<Self> {
        Some(match marker {
            "undefined" => Self::Undefined,
            "null" => Self::Null,
            "isundefined" => Self::IsUndefined,
            "isnull" => Self::IsNull,
            "truthy" => Self::Truthy,
            "stricteq" => Self::StrictEq,
            "add" => Self::Add,
            "isboolean" => Self::TypeIs(JsTypeof::Boolean),
            "isnumber" => Self::TypeIs(JsTypeof::Number),
            "isbigint" => Self::TypeIs(JsTypeof::BigInt),
            "isstring" => Self::TypeIs(JsTypeof::String),
            "isfunction" => Self::TypeIs(JsTypeof::Function),
            "isobject" => Self::IsObject,
            "isinteger" => Self::IsInteger,
            "bigintrange" => Self::BigIntRange,
            "erase" => Self::Erase,
            "invoke" => Self::Invoke,
            "construct" => Self::Construct,
            "u8arrayfrombytes" => Self::Uint8ArrayFromBytes,
            "u8arraylength" => Self::Uint8ArrayLength,
            "u8arrayintobytes" => Self::Uint8ArrayIntoBytes,
            "abort" => Self::Abort,
            _ => return None,
        })
    }

    pub fn arity(self) -> usize {
        match self {
            Self::Undefined | Self::Null => 0,
            Self::StrictEq | Self::Add | Self::Construct | Self::Uint8ArrayIntoBytes => 2,
            Self::BigIntRange | Self::Invoke => 3,
            _ => 1,
        }
    }

    pub fn evaluation(self) -> OperandEvaluation {
        match self {
            Self::Undefined
            | Self::Null
            | Self::IsUndefined
            | Self::IsNull
            | Self::Truthy
            | Self::StrictEq
            | Self::TypeIs(_)
            | Self::Erase => OperandEvaluation::EagerOnce,
            // These spellings repeat or conditionally read an operand, or look up a
            // host function before consuming operands. Source arguments run first.
            _ => OperandEvaluation::Materialize,
        }
    }

    /// Whether the emitted operation can raise a JavaScript exception other than a registered
    /// compiler abort, given operands that are already evaluated. Exhausting the stack on entering
    /// a runtime helper is the engine's failure, as it is for any call, and is not counted.
    ///
    /// `false` is unconditional, because a cleanup analysis removes unwind edges on it: it holds
    /// for every operand a program can hand the operation, a lying declaration's included. The
    /// operation is a literal, a strict comparison, `typeof`, `!!`, `Number.isInteger`, the
    /// operand itself, or the byte export `u8array_from_bytes`, which checks its record and turns
    /// every failure into a registered abort. `add` and `bigintrange` reach `valueOf` on host
    /// values; `invoke` and `construct` run host code. The import's length read runs no host code
    /// but refuses a value that is not a `Uint8Array` with a `TypeError`, so that cleanup runs as it
    /// does for any host exception, and its copy also writes through a destination record it does
    /// not validate: both answer `true`.
    pub fn may_throw(self) -> bool {
        !matches!(
            self,
            Self::Undefined
                | Self::Null
                | Self::IsUndefined
                | Self::IsNull
                | Self::Truthy
                | Self::StrictEq
                | Self::TypeIs(_)
                | Self::IsObject
                | Self::IsInteger
                | Self::Erase
                | Self::Uint8ArrayFromBytes
                | Self::Abort
        )
    }

    pub fn lower(self, arguments: Vec<Expr>) -> Result<Expr, HostLowerError> {
        self.lower_with(arguments, false)
    }

    /// Calls with a proven private argument array need no Rust slice conversion.
    /// The JavaScript array remains an allocation charged to the caller.
    pub fn lower_array(self, arguments: Vec<Expr>) -> Result<Expr, HostLowerError> {
        if !matches!(self, Self::Invoke | Self::Construct) {
            return Err(HostLowerError::ArrayUnsupported(self));
        }
        self.lower_with(arguments, true)
    }

    fn lower_with(self, arguments: Vec<Expr>, array: bool) -> Result<Expr, HostLowerError> {
        if arguments.len() != self.arity() {
            return Err(HostLowerError::ArityMismatch {
                operation: self,
                expected: self.arity(),
                found: arguments.len(),
            });
        }
        if self.evaluation() == OperandEvaluation::Materialize
            && arguments.iter().any(|value| !captured(value))
        {
            let params = (0..arguments.len())
                .map(|index| format!("$host{index}"))
                .collect::<Vec<_>>();
            let values = params.iter().cloned().map(jsast::id).collect::<Vec<_>>();
            return Ok(jsast::call(
                jsast::arrow(params, self.emit(&values, array)),
                arguments,
            ));
        }
        Ok(self.emit(&arguments, array))
    }

    fn emit(self, values: &[Expr], array: bool) -> Expr {
        let one = || values[0].clone();
        match self {
            Self::Undefined => jsast::undefined(),
            Self::Null => jsast::null(),
            Self::IsUndefined => jsast::binary(BinOp::StrictEq, one(), jsast::undefined()),
            Self::IsNull => jsast::binary(BinOp::StrictEq, one(), jsast::null()),
            Self::Truthy => jsast::not(jsast::not(one())),
            Self::StrictEq => jsast::binary(BinOp::StrictEq, one(), values[1].clone()),
            Self::Add => jsast::rt_call("host_add", values.to_vec()),
            Self::TypeIs(kind) => jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, one()),
                jsast::string(kind.as_str()),
            ),
            Self::IsObject => jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, one(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, one()),
                    jsast::string("object"),
                ),
            ),
            Self::IsInteger => jsast::method_call(jsast::id("Number"), "isInteger", vec![one()]),
            Self::BigIntRange => jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, one(), values[1].clone()),
                jsast::binary(BinOp::Le, one(), values[2].clone()),
            ),
            Self::Erase => one(),
            Self::Uint8ArrayFromBytes => jsast::rt_call("u8array_from_bytes", vec![one()]),
            Self::Uint8ArrayLength => jsast::rt_call("u8array_length", vec![one()]),
            Self::Uint8ArrayIntoBytes => jsast::rt_call("u8array_into_bytes", values.to_vec()),
            Self::Abort => {
                let message = match one() {
                    literal @ Expr::Str(_) => literal,
                    value => jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, value.clone()),
                            jsast::string("string"),
                        ),
                        value,
                        jsast::string(""),
                    ),
                };
                jsast::rt_call("js_abort", vec![message])
            }
            Self::Invoke | Self::Construct => {
                let arguments = values.last().unwrap();
                let array = if array {
                    arguments.clone()
                } else {
                    jsast::method_call(
                        ptr::slot_buf(arguments.clone()),
                        "slice",
                        vec![
                            ptr::slot_off(arguments.clone()),
                            jsast::binary(
                                BinOp::Add,
                                ptr::slot_off(arguments.clone()),
                                ptr::slot_len(arguments.clone()),
                            ),
                        ],
                    )
                };
                let mut args = values[..values.len() - 1].to_vec();
                args.push(array);
                jsast::method_call(
                    jsast::id("Reflect"),
                    if self == Self::Invoke {
                        "apply"
                    } else {
                        "construct"
                    },
                    args,
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expression(operation: HostOperation) -> String {
        let arguments = (0..operation.arity())
            .map(|index| jsast::call(jsast::id("read"), vec![jsast::num(index as f64)]))
            .collect();
        jsast::expr_to_string(&operation.lower(arguments).unwrap())
    }

    #[test]
    fn host_inputs_run_once_before_branching_and_host_lookup() {
        let source = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
let values, trace, fail = -1;
const sentinel = Object.freeze({{}});
function read(index) {{ trace.push(index); if (index === fail) throw sentinel; return values[index]; }}
const Number = {{ get isInteger() {{ trace.push('integer'); return globalThis.Number.isInteger; }} }};
const Reflect = {{
  get apply() {{ trace.push('apply'); return globalThis.Reflect.apply; }},
  get construct() {{ trace.push('construct'); return globalThis.Reflect.construct; }}
}};
const object = () => {object};
for (const value of [null, undefined, false, 0, '', Symbol(), 1n, {{}}, [], () => 0]) {{
  values = [value]; trace = [];
  assert.equal(object(), value !== null && typeof value === 'object');
  assert.deepEqual(trace, [0]);
}}
values = [0n, 1n, 2n]; trace = [];
const range = () => {range};
assert.equal(range(), false);
assert.deepEqual(trace, [0, 1, 2]);
const integer = () => {integer};
values = [3.5]; trace = [];
assert.equal(integer(), false);
assert.deepEqual(trace, [0, 'integer']);
const invoke = () => {invoke};
const construct = () => {construct};
function target(...args) {{ return {{receiver: this, args}}; }}
Object.defineProperty(target, 'call', {{get() {{ throw sentinel; }} }});
const callable = new Proxy(target, {{apply(fn, receiver, args) {{
  trace.push('called'); return globalThis.Reflect.apply(fn, receiver, args);
}} }});
const pack = {{$b: ['skip', 1, sentinel, 'skip'], $o: 1, $l: 2}};
for (const receiver of [null, undefined, 4, 'text', sentinel]) {{
  values = [callable, receiver, pack]; trace = [];
  const result = invoke();
  assert.equal(result.receiver, receiver);
  assert.deepEqual(result.args, [1, sentinel]);
  assert.deepEqual(trace, [0, 1, 2, 'apply', 'called']);
}}
function Constructor(...args) {{ this.args = args; this.target = new.target; }}
values = [Constructor, pack]; trace = [];
const result = construct();
assert.ok(result instanceof Constructor);
assert.equal(result.target, Constructor);
assert.deepEqual(result.args, [1, sentinel]);
assert.deepEqual(trace, [0, 1, 'construct']);
for (const [run, inputs] of [
  [object, [{{}}]], [integer, [1]], [range, [0n, 1n, 2n]],
  [invoke, [callable, sentinel, pack]], [construct, [Constructor, pack]]
]) {{
  values = inputs;
  for (fail = 0; fail < inputs.length; fail++) {{
    trace = [];
    assert.throws(run, error => error === sentinel);
    assert.deepEqual(trace, Array.from({{length: fail + 1}}, (_, i) => i));
  }}
}}
fail = -1;
for (const reason of [null, undefined, false, 0, '', sentinel]) {{
  values = [function () {{ throw reason; }}, null, pack]; trace = [];
  assert.throws(invoke, error => error === reason);
  assert.deepEqual(trace, [0, 1, 2, 'apply']);
}}
values = [0, null, pack]; trace = [];
assert.throws(invoke, TypeError);
assert.deepEqual(trace, [0, 1, 2, 'apply']);
values = [() => 0, pack]; trace = [];
assert.throws(construct, TypeError);
assert.deepEqual(trace, [0, 1, 'construct']);
"#,
            object = expression(HostOperation::IsObject),
            range = expression(HostOperation::BigIntRange),
            integer = expression(HostOperation::IsInteger),
            invoke = expression(HostOperation::Invoke),
            construct = expression(HostOperation::Construct),
        );
        let output = std::process::Command::new("node")
            .args(["-e", &source])
            .output()
            .expect("Node is required by the host semantic tests");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn known_markers_validate_arity_and_unknown_markers_decline() {
        for marker in [
            "undefined",
            "null",
            "isundefined",
            "isnull",
            "truthy",
            "stricteq",
            "add",
            "isboolean",
            "isnumber",
            "isbigint",
            "isstring",
            "isfunction",
            "isobject",
            "isinteger",
            "bigintrange",
            "erase",
            "invoke",
            "construct",
            "u8arrayfrombytes",
            "u8arraylength",
            "u8arrayintobytes",
            "abort",
        ] {
            let operation = HostOperation::from_marker(marker).unwrap();
            assert!(operation
                .lower(vec![jsast::null(); operation.arity()])
                .is_ok());
            assert!(operation
                .lower(vec![jsast::null(); operation.arity() + 1])
                .is_err());
        }
        assert_eq!(HostOperation::from_marker("unknown"), None);
    }

    #[test]
    fn byte_crossings_are_one_runtime_call_each_and_only_the_export_raises_nothing() {
        let spelled = |operation: HostOperation| {
            let arguments = (0..operation.arity())
                .map(|index| jsast::id(format!("a{index}")))
                .collect();
            jsast::expr_to_string(&operation.lower(arguments).unwrap())
        };
        assert_eq!(
            spelled(HostOperation::Uint8ArrayFromBytes),
            "__rt.u8array_from_bytes(a0)"
        );
        assert_eq!(
            spelled(HostOperation::Uint8ArrayLength),
            "__rt.u8array_length(a0)"
        );
        assert_eq!(
            spelled(HostOperation::Uint8ArrayIntoBytes),
            "__rt.u8array_into_bytes(a0, a1)"
        );
        // The export aborts on anything else; the import refuses a non-`Uint8Array` with a
        // `TypeError`.
        assert!(!HostOperation::Uint8ArrayFromBytes.may_throw());
        assert!(HostOperation::Uint8ArrayLength.may_throw());
        assert!(HostOperation::Uint8ArrayIntoBytes.may_throw());
        for marker in ["add", "bigintrange", "invoke", "construct"] {
            assert!(HostOperation::from_marker(marker).unwrap().may_throw());
        }
        for marker in [
            "undefined",
            "isnull",
            "truthy",
            "stricteq",
            "isstring",
            "erase",
            "abort",
        ] {
            assert!(!HostOperation::from_marker(marker).unwrap().may_throw());
        }
        assert_eq!(
            jsast::expr_to_string(
                &HostOperation::Abort
                    .lower(vec![jsast::string("boom")])
                    .unwrap()
            ),
            "__rt.js_abort(\"boom\")"
        );
        assert_eq!(
            spelled(HostOperation::Abort),
            "__rt.js_abort(typeof a0 === \"string\" ? a0 : \"\")"
        );
        assert_eq!(
            HostOperation::from_marker("isstring"),
            Some(HostOperation::TypeIs(JsTypeof::String))
        );
        assert_eq!(
            HostOperation::Add.lower(vec![]),
            Err(HostLowerError::ArityMismatch {
                operation: HostOperation::Add,
                expected: 2,
                found: 0,
            })
        );
        assert_eq!(
            HostOperation::Add.lower_array(vec![jsast::null(), jsast::null()]),
            Err(HostLowerError::ArrayUnsupported(HostOperation::Add))
        );
    }

    #[test]
    fn readable_ident_and_extern_import_name_invariants() {
        for path in [
            "mini_core::print_i32",
            "<i32 as mini_core::Add>::add",
            "0weird",
            "_0",
            "bb",
            "",
            "::",
            "a::::b",
            "let",
        ] {
            let name = readable_ident(path, path);
            assert!(jsast::is_plain_ident(&name), "{path} -> {name}");
            assert!(!name.starts_with('$'), "{path} -> {name}");
            assert_ne!(name, "bb");
            assert!(
                !(name.starts_with('_') && name[1..].starts_with(|c: char| c.is_ascii_digit()))
            );
        }
        assert_eq!(readable_ident("a::b", "sym"), readable_ident("a::b", "sym"));
        assert_ne!(
            readable_ident("a::b", "sym1"),
            readable_ident("a::b", "sym2")
        );
        assert_eq!(
            readable_ident("a::b", "k"),
            format!("a$b$h{:016x}", fnv1a64("k"))
        );
        assert_eq!(
            extern_import_name("./mod.js", "foo"),
            readable_ident("ext::foo", "./mod.js\u{0}foo")
        );
        assert_ne!(
            extern_import_name("./a.js", "foo"),
            extern_import_name("./b.js", "foo")
        );
    }
}
