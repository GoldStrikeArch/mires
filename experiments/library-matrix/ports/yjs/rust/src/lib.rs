//! Entry of the Rust port: the seeded program of libraries/yjs/reference.mjs. The parameters are
//! read from the corpus object; the result is a JS array of rows.

#![forbid(unsafe_code)]

extern crate alloc;

mod arena;
mod content;
mod delete_set;
mod doc;
mod lib0;
mod store;
mod structs;
mod transaction;
mod types;
mod updates;
mod value;

use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use mires::{js_bindings, js_export, JsArray, JsValue};

use crate::content::utf16_len;
use crate::doc::Doc;
use crate::types::{TypeId, TypeRef};
use crate::updates::{apply_update, encode_state, encode_state_as_update, encode_state_vector};
use crate::value::{Element, ElementRef, Value};

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;
    #[js(new = "Object")]
    fn new_object() -> JsValue;
    #[js(index_set)]
    fn set_property(target: JsValue, key: JsValue, value: JsValue);
}

/// mulberry32: a seeded generator of [0, 1).
struct Mulberry32(u32);

impl Mulberry32 {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() * f64::from(n)) as u32
    }
}

fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

fn hash_bytes(hash: i32, bytes: &[u8]) -> i32 {
    bytes
        .iter()
        .fold(hash, |hash, &byte| mix(hash, i32::from(byte)))
}

fn hash_string(string: &str) -> i32 {
    string
        .encode_utf16()
        .fold(0, |hash, unit| mix(hash, i32::from(unit)))
}

const LETTERS: &[u8] = b"etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n";
const REMOTE: &str = "remote";

struct LogEntry {
    from: u32,
    update: Rc<Vec<u8>>,
}

struct Peer {
    doc: Doc,
    text: TypeId,
    map: TypeId,
    list: TypeId,
    cursor: u32,
    seen: usize,
}

struct Program {
    random: Mulberry32,
    content: Mulberry32,
    keys: u32,
    /// The listeners of every document append to it. It is never borrowed while a document runs.
    log: Rc<RefCell<Vec<LogEntry>>>,
}

fn string(string: String) -> Element {
    Element::Plain(Value::String(string))
}

fn bool(bool: bool) -> Element {
    Element::Plain(Value::Bool(bool))
}

impl Program {
    fn word(&mut self, length: u32) -> String {
        let mut word = String::new();
        for _ in 0..length {
            let letter = LETTERS[self.content.below(LETTERS.len() as u32) as usize];
            word.push(char::from(letter));
        }
        word
    }

    fn value(&mut self) -> Value {
        match self.random.below(6) {
            0 => Value::Number(f64::from(self.content.below(200)) - 100.0),
            1 => Value::Number(f64::from(self.content.below(1_000_000)) * 1000.0),
            2 => Value::Number(f64::from(self.content.below(64)) / 8.0 + 0.125),
            3 => Value::Number(f64::from(self.content.below(1000)) / 7.0 + 0.1),
            4 => Value::Bool(self.content.below(2) == 1),
            _ => {
                let length = 3 + self.random.below(6);
                Value::String(self.word(length))
            }
        }
    }

    fn open(&self, client_id: u32) -> Peer {
        let mut doc = Doc::new(client_id);
        let log = Rc::clone(&self.log);
        let listener = move |args: Option<&(Rc<Vec<u8>>, Option<&'static str>)>| {
            if let Some((update, origin)) = args {
                if *origin != Some(REMOTE) {
                    log.borrow_mut().push(LogEntry {
                        from: client_id,
                        update: Rc::clone(update),
                    });
                }
            }
        };
        doc.on("update", Box::new(listener));
        let text = doc.get("text", TypeRef::Text);
        let map = doc.get("map", TypeRef::Map);
        let list = doc.get("list", TypeRef::Array);
        Peer {
            doc,
            text,
            map,
            list,
            cursor: 0,
            seen: 0,
        }
    }

    /// The updates from number `start` on that another client made.
    fn updates_for(&self, client: u32, start: usize, end: usize) -> Vec<Rc<Vec<u8>>> {
        let log = self.log.borrow();
        log[start..end]
            .iter()
            .filter(|entry| entry.from != client)
            .map(|entry| Rc::clone(&entry.update))
            .collect()
    }

    fn sync(&self, peer: &mut Peer) {
        let end = self.log.borrow().len();
        for update in self.updates_for(peer.doc.store.client_id, peer.seen, end) {
            apply_update(&mut peer.doc, &update, Some(REMOTE));
        }
        peer.seen = end;
    }

    fn edit(&mut self, peer: &mut Peer) {
        let Peer {
            doc,
            text,
            map,
            list,
            cursor,
            ..
        } = peer;
        let (text, map, list) = (*text, *map, *list);
        let text_length = doc.store.types[text].length;
        let list_length = doc.store.types[list].length;
        let op = self.random.below(100);
        if op < 50 {
            // Typing at a cursor that sometimes jumps.
            if self.random.below(12) == 0 || *cursor > text_length {
                *cursor = self.random.below(text_length + 1);
            }
            let limit = if self.random.below(10) == 0 { 40 } else { 3 };
            let length = 1 + self.random.below(limit);
            let typed = self.word(length);
            doc.text_insert(text, *cursor, &typed);
            *cursor += utf16_len(&typed);
        } else if op < 62 {
            let limit = if self.random.below(8) == 0 { 30 } else { 3 };
            let length = text_length.min(1 + self.random.below(limit));
            if length > 0 {
                let at = self.random.below(text_length - length + 1);
                doc.text_delete(text, at, length);
                *cursor = at;
            }
        } else if op < 72 {
            let key = format!("key{}", self.random.below(self.keys));
            let value = self.value();
            doc.map_set(map, &key, Element::Plain(value));
        } else if op < 75 {
            doc.map_delete(map, &format!("key{}", self.random.below(self.keys)));
        } else if op < 85 {
            doc.transact(None, true, |doc| {
                let item = doc.store.new_type(TypeRef::Map);
                doc.array_insert(
                    list,
                    self.random.below(list_length + 1),
                    vec![Element::Type(item)],
                );
                let length = 4 + self.random.below(12);
                doc.map_set(item, "title", string(self.word(length)));
                doc.map_set(item, "done", bool(false));
                let first = Value::Number(f64::from(self.content.below(10)));
                let second = Value::String(self.word(3));
                let rank = Value::Number(f64::from(self.content.below(5)));
                let pinned = Value::Bool(self.content.below(2) == 1);
                let third = Value::Object(vec![
                    (String::from("rank"), rank),
                    (String::from("pinned"), pinned),
                ]);
                doc.map_set(
                    item,
                    "tags",
                    Element::Plain(Value::Array(vec![first, second, third])),
                );
            });
        } else if op < 95 {
            if list_length > 0 {
                let Some(ElementRef::Type(item)) =
                    doc.array_get(list, self.random.below(list_length))
                else {
                    unreachable!("the list holds maps");
                };
                if self.random.below(2) == 0 {
                    let done = matches!(
                        doc.map_get(item, "done"),
                        Some(ElementRef::Plain(Value::Bool(true)))
                    );
                    doc.map_set(item, "done", bool(!done));
                } else {
                    let length = 4 + self.random.below(12);
                    doc.map_set(item, "title", string(self.word(length)));
                }
            }
        } else if list_length > 0 {
            doc.array_delete(list, self.random.below(list_length), 1);
        }
    }
}

/// What the program reads from a document.
struct Contents<'a> {
    text: String,
    map: Vec<(&'a str, Option<ElementRef<'a>>)>,
    list: Vec<[Option<ElementRef<'a>>; 3]>,
    structs: usize,
}

fn read(peer: &Peer) -> Contents<'_> {
    let doc = &peer.doc;
    let structs = doc.store.lists.iter().map(Vec::len).sum();
    let mut keys = doc.map_keys(peer.map);
    keys.sort_unstable();
    let map = keys
        .into_iter()
        .map(|key| (key, doc.map_get(peer.map, key)))
        .collect();
    let mut list = Vec::new();
    for element in doc.array_elements(peer.list) {
        let ElementRef::Type(item) = element else {
            unreachable!("the list holds maps");
        };
        list.push([
            doc.map_get(item, "title"),
            doc.map_get(item, "done"),
            doc.map_get(item, "tags"),
        ]);
    }
    Contents {
        text: doc.text_string(peer.text),
        map,
        list,
        structs,
    }
}

fn array(values: impl Iterator<Item = JsValue>) -> JsValue {
    let mut array = JsArray::new();
    for value in values {
        array.push(value);
    }
    array.as_value()
}

fn numbers(numbers: &[f64]) -> JsValue {
    array(numbers.iter().map(|&number| JsValue::erase(number)))
}

fn to_js(value: &Value) -> JsValue {
    match value {
        Value::Undefined => JsValue::undefined(),
        Value::Null => JsValue::null(),
        Value::Bool(bool) => JsValue::erase(*bool),
        Value::Number(number) => JsValue::erase(*number),
        Value::String(string) => JsValue::erase(string.as_str()),
        Value::Array(items) => array(items.iter().map(to_js)),
        Value::Object(entries) => {
            let object = new_object();
            for (key, value) in entries {
                set_property(object, JsValue::erase(key.as_str()), to_js(value));
            }
            object
        }
    }
}

fn element_to_js(element: Option<ElementRef>) -> JsValue {
    match element {
        Some(ElementRef::Plain(value)) => to_js(value),
        Some(ElementRef::Type(_)) | None => JsValue::undefined(),
    }
}

fn detail(contents: &Contents) -> JsValue {
    let entries = contents
        .map
        .iter()
        .map(|&(key, value)| array([JsValue::erase(key), element_to_js(value)].into_iter()));
    let rows = contents
        .list
        .iter()
        .map(|row| array(row.iter().map(|&value| element_to_js(value))));
    array(
        [
            JsValue::erase(contents.text.as_str()),
            array(entries),
            array(rows),
        ]
        .into_iter(),
    )
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let number = |key: &str| property(input, JsValue::erase(key)).read::<f64>();
    let count = |key: &str| number(key) as u32;
    let bits32 = |key: &str| number(key) as i64 as u32;
    let with_detail = property(input, JsValue::erase("detail")).read::<bool>();
    let mut program = Program {
        random: Mulberry32(bits32("seed")),
        content: Mulberry32(bits32("seed").wrapping_add(bits32("salt"))),
        keys: count("keys"),
        log: Rc::new(RefCell::new(Vec::new())),
    };
    let mut peers: Vec<Peer> = (0..count("peers"))
        .map(|i| program.open(1000 + i * 77))
        .collect();
    let peer_count = count("peers");
    let sync_every = count("syncEvery");
    for _ in 0..count("edits") {
        let peer = program.random.below(peer_count) as usize;
        program.edit(&mut peers[peer]);
        if program.random.below(sync_every) == 0 {
            let peer = program.random.below(peer_count) as usize;
            program.sync(&mut peers[peer]);
        }
    }
    for peer in &mut peers {
        program.sync(peer);
    }

    let mut out: JsArray<JsValue> = JsArray::new();
    let mut hash = 0;
    let mut bytes = 0;
    let log_length = program.log.borrow().len();
    for entry in program.log.borrow().iter() {
        bytes += entry.update.len();
        hash = hash_bytes(hash, &entry.update);
    }
    out.push(numbers(&[log_length as f64, bytes as f64, f64::from(hash)]));
    let mut reader = program.open(1);
    apply_update(&mut reader.doc, &encode_state(&peers[0].doc), Some(REMOTE));
    for peer in peers.iter().chain([&reader]) {
        let contents = read(peer);
        let state = encode_state(&peer.doc);
        out.push(numbers(&[
            f64::from(utf16_len(&contents.text)),
            f64::from(hash_string(&contents.text)),
            contents.map.len() as f64,
            contents.list.len() as f64,
            contents.structs as f64,
            state.len() as f64,
            f64::from(hash_bytes(0, &state)),
            f64::from(hash_bytes(0, &encode_state_vector(&peer.doc))),
        ]));
        if with_detail {
            out.push(detail(&contents));
        }
    }
    // What a reconnecting peer with an old copy is sent.
    let mut late = program.open(2);
    for update in program.updates_for(2, 0, log_length / 2) {
        apply_update(&mut late.doc, &update, Some(REMOTE));
    }
    let missing = encode_state_as_update(&peers[0].doc, &encode_state_vector(&late.doc));
    apply_update(&mut late.doc, &missing, Some(REMOTE));
    out.push(numbers(&[
        missing.len() as f64,
        f64::from(hash_bytes(0, &missing)),
        f64::from(hash_bytes(0, &encode_state(&late.doc))),
    ]));
    out.as_value()
}
