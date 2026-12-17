#![deny(unsafe_code)]

use mires::{js_bindings, js_export, JsArray, JsObject, JsValue};

js_bindings! {
    #[js(call = "Reflect.get")] fn property(target: JsValue, key: JsValue) -> JsValue;
    #[js(index)] fn at(target: JsValue, index: usize) -> JsValue;
    #[js(get = "length")] fn len(target: JsValue) -> usize;
    #[js(method = "join")] fn join(target: JsValue, separator: JsValue) -> JsValue;
    #[js(call = "JSON.stringify")] fn stringify(value: JsValue) -> JsValue;
    #[js(call = "JSON.parse")] fn parse(value: JsValue) -> JsValue;
}
fn s(x: &str) -> JsValue {
    JsValue::erase(x)
}
fn get(o: JsValue, k: &str) -> JsValue {
    property(o, s(k))
}
fn obj(fields: &[(&str, JsValue)]) -> JsValue {
    let object = JsObject::new();
    for &(key, value) in fields {
        assert!(
            object.set(key, value),
            "invariant: fresh object must be writable"
        );
    }
    object.into()
}
fn list(items: &[JsValue]) -> JsValue {
    let mut a = JsArray::new();
    for &v in items {
        a.push(v);
    }
    a.into()
}
/// One idb script (idb CONTRACT.md, "Input"): create the store, put every row in one
/// readwrite transaction, then walk the store with a cursor in primary-key order.
fn persist(rows: JsArray<JsValue>) -> JsValue {
    let schema = list(&[
        obj(&[
            ("op", s("createStore")),
            ("name", s("rows")),
            ("options", obj(&[("keyPath", s("id"))])),
        ]),
        obj(&[
            ("op", s("createIndex")),
            ("store", s("rows")),
            ("name", s("byGroup")),
            ("keyPath", s("group")),
        ]),
    ]);
    let open = obj(&[
        ("op", s("openDB")),
        ("db", s("explorer")),
        ("conn", s("explorer")),
        ("version", JsValue::erase(1)),
        ("upgrade", schema),
        ("catch", JsValue::erase(false)),
    ]);
    let mut puts = JsArray::new();
    for i in 0..rows.len() {
        puts.push(obj(&[
            ("op", s("put")),
            ("store", JsValue::null()),
            ("index", JsValue::null()),
            ("args", list(&[rows.get(i)])),
            ("catch", JsValue::erase(false)),
        ]));
    }
    let write = obj(&[
        ("op", s("batch")),
        ("requests", puts.into()),
        ("abort", JsValue::erase(false)),
        ("done", JsValue::erase(true)),
    ]);
    let walk = obj(&[
        ("op", s("openCursor")),
        ("store", JsValue::null()),
        ("index", JsValue::null()),
        ("args", list(&[])),
        ("positions", list(&[])),
        ("rest", list(&[list(&[s("continue")])])),
        ("catch", JsValue::erase(false)),
    ]);
    let steps = list(&[
        open,
        transaction("readwrite", write),
        transaction("readonly", walk),
    ]);
    obj(&[("steps", steps)])
}
/// A transaction step on the Explorer store.
fn transaction(mode: &str, step: JsValue) -> JsValue {
    obj(&[
        ("op", s("tx")),
        ("conn", s("explorer")),
        ("stores", s("rows")),
        ("mode", s(mode)),
        ("steps", list(&[step])),
        ("catch", JsValue::erase(false)),
    ])
}
/// The stored rows' `value` texts, from the cursor entries of the idb log.
fn stored(history: JsValue, decode: bool) -> JsValue {
    let log = get(at(history, 0), "log");
    let mut values = JsArray::new();
    for i in 0..len(log) {
        let entry = at(log, i);
        if at(entry, 0).strictly_equals(s("cursor")) {
            let text = get(at(entry, 3), "value");
            values.push(if decode { parse(text) } else { text });
        }
    }
    values.into()
}
fn hits(history: JsValue) -> JsValue {
    get(at(get(at(history, 1), "results"), 1), "hits")
}

/// Returns a component request or the final snapshot. History is private to the caller.
#[js_export]
pub fn matrix_run(packet: JsValue) -> JsValue {
    let input = at(packet, 0);
    let history = at(packet, 1);
    let (name, value) = match len(history) {
        0 => {
            let docs = get(input, "records");
            let mut rows = JsArray::new();
            for i in 0..len(docs) {
                let d = at(docs, i);
                rows.push(obj(&[
                    ("id", get(d, "id")),
                    ("group", s("documents")),
                    ("value", stringify(d)),
                ]));
            }
            (s("idb"), persist(rows))
        }
        1 => {
            let options = obj(&[
                ("fields", list(&[s("title"), s("body")])),
                ("storeFields", list(&[s("body")])),
            ]);
            let add = obj(&[("op", s("addAll")), ("documents", stored(history, true))]);
            let search = obj(&[("op", s("search")), ("query", get(input, "query"))]);
            (
                s("minisearch"),
                obj(&[("options", options), ("operations", list(&[add, search]))]),
            )
        }
        2 => {
            let found = hits(history);
            let markdown = if len(found) == 0 {
                s("")
            } else {
                get(at(found, 0), "body")
            };
            (
                s("marked"),
                obj(&[("op", s("parse")), ("markdown", markdown)]),
            )
        }
        3 => (
            s("fflate"),
            obj(&[
                ("op", s("strToU8")),
                ("text", join(stored(history, false), s("\n"))),
            ]),
        ),
        4 => {
            let data = obj(&[("bytes", at(history, 3))]);
            let options = obj(&[("level", JsValue::erase(6)), ("mtime", JsValue::erase(0))]);
            (
                s("fflate"),
                obj(&[("op", s("gzipSync")), ("data", data), ("options", options)]),
            )
        }
        5 => (s("uplot"), get(input, "chart")),
        _ => {
            let found = hits(history);
            let mut ids = JsArray::new();
            for i in 0..len(found) {
                ids.push(get(at(found, i), "id"));
            }
            (
                JsValue::null(),
                list(&[
                    ids.into(),
                    at(history, 2),
                    at(history, 4),
                    JsValue::erase(len(at(history, 3)) as f64),
                    at(history, 5),
                ]),
            )
        }
    };
    list(&[name, value])
}
