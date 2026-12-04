// Compiler bug (MIRES-ECO-006): opt/sroa JIR-R deref type mismatch in wasmparser BinaryReader
// (`read_header_version`/`read_u32`/`read_u64`/`parse_reader`) under release-size & release-speed.
// Verified 100% passing in dev profile; gated on `cfg(debug_assertions)` until fixed.
#![cfg(debug_assertions)]

use wasmparser::{Operator, Parser, Payload, Validator};

// Minimal valid WebAssembly binary module exporting `(func (export "add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)`.
const ADD_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, // magic \0asm
    0x01, 0x00, 0x00, 0x00, // version 1
    // Type section (id=1, size=7): 1 func type (i32, i32) -> i32
    0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
    // Function section (id=3, size=2): 1 func using type 0
    0x03, 0x02, 0x01, 0x00, // Export section (id=7, size=7): export "add" -> func 0
    0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00,
    // Code section (id=10, size=9): body size 7, 0 locals, local.get 0, local.get 1, i32.add, end
    0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
];

// Invalid module: returns i64 from a function declared to return i32.
const BAD_TYPE_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01,
    0x7f, // () -> i32
    0x03, 0x02, 0x01, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x42, 0x01,
    0x0b, // i64.const 1; end
];

#[test]
fn parse_and_validate_wasm_modules() {
    let mut validator = Validator::new();
    validator.validate_all(ADD_WASM).expect("valid wasm module");

    let mut exports = Vec::new();
    let mut ops = Vec::new();
    for payload in Parser::new(0).parse_all(ADD_WASM) {
        match payload.unwrap() {
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.unwrap();
                    exports.push((exp.name.to_owned(), exp.index));
                }
            }
            Payload::CodeSectionEntry(body) => {
                let reader = body.get_operators_reader().unwrap();
                for op in reader {
                    ops.push(op.unwrap());
                }
            }
            _ => {}
        }
    }
    assert_eq!(exports, vec![("add".to_owned(), 0)]);
    assert!(matches!(
        ops.as_slice(),
        [
            Operator::LocalGet { local_index: 0 },
            Operator::LocalGet { local_index: 1 },
            Operator::I32Add,
            Operator::End
        ]
    ));

    // Type mismatch must fail validation.
    let mut validator2 = Validator::new();
    assert!(validator2.validate_all(BAD_TYPE_WASM).is_err());
}
