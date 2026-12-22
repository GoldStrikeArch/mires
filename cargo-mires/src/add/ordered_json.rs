//! Order-preserving JSON parser and pretty-printer for `package.json` updates.
//!
//! `serde_json` stays without global `preserve_order` so persisted compiler artifacts and
//! manifests keep deterministic alphabetical serialization; `cargo mires add` uses this module
//! exclusively to preserve the user's `package.json` key order and indentation.

/// Ordered JSON object retaining original insertion order of entries.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct OrderedObject {
    entries: Vec<(String, OrderedJson)>,
}

/// Lossless JSON value representation preserving object key order and raw number tokens.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum OrderedJson {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<OrderedJson>),
    Object(OrderedObject),
}

impl OrderedObject {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<&OrderedJson> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut OrderedJson> {
        self.entries
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Update an existing key in place, or append a new key at the end of the object.
    pub(super) fn insert(&mut self, key: String, value: OrderedJson) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            *existing = value;
        } else {
            self.entries.push((key, value));
        }
    }

    /// Return a mutable handle to an existing object value for `key`, or create an empty object
    /// immediately before `before_key` (or at the end if `before_key` is absent).
    pub(super) fn ensure_object_before(
        &mut self,
        key: &str,
        before_key: &str,
    ) -> Option<&mut Self> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            return self.entries[pos].1.as_object_mut();
        }
        let insert_pos = self
            .entries
            .iter()
            .position(|(k, _)| k == before_key)
            .unwrap_or(self.entries.len());
        self.entries.insert(
            insert_pos,
            (key.to_owned(), OrderedJson::Object(Self::new())),
        );
        self.entries[insert_pos].1.as_object_mut()
    }

    /// Return a mutable handle to an existing object value for `key`, or create an empty object
    /// immediately after `after_key` (or at the end if `after_key` is absent).
    pub(super) fn ensure_object_after(&mut self, key: &str, after_key: &str) -> Option<&mut Self> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            return self.entries[pos].1.as_object_mut();
        }
        let insert_pos = self
            .entries
            .iter()
            .position(|(k, _)| k == after_key)
            .map_or(self.entries.len(), |idx| idx + 1);
        self.entries.insert(
            insert_pos,
            (key.to_owned(), OrderedJson::Object(Self::new())),
        );
        self.entries[insert_pos].1.as_object_mut()
    }
}

impl OrderedJson {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(super) fn as_str_mut(&mut self) -> Option<&mut String> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub(super) fn as_object(&self) -> Option<&OrderedObject> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub(super) fn as_object_mut(&mut self) -> Option<&mut OrderedObject> {
        match self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<&Self> {
        self.as_object().and_then(|obj| obj.get(key))
    }

    /// Parse RFC 8259 JSON into an order-preserving [`OrderedJson`] value iteratively.
    pub(super) fn parse(raw: &str) -> Result<Self, String> {
        // Validate strictly with `serde_json` first for standard line/column error diagnostics.
        serde_json::from_str::<serde_json::Value>(raw).map_err(|err| err.to_string())?;
        let mut parser = Parser::new(raw);
        parser.parse_document()
    }

    /// Format this value with `indent` per nesting level and a trailing `\n`.
    pub(super) fn to_pretty_string(&self, indent: &str) -> String {
        enum Task<'a> {
            Value(&'a OrderedJson, usize),
            Raw(&'static str),
            Key(&'a str),
            Indent(usize),
        }

        let mut out = String::new();
        let mut stack = vec![Task::Value(self, 0)];

        while let Some(task) = stack.pop() {
            match task {
                Task::Raw(s) => out.push_str(s),
                Task::Indent(depth) => {
                    for _ in 0..depth {
                        out.push_str(indent);
                    }
                }
                Task::Key(key) => {
                    let encoded = serde_json::to_string(key)
                        .expect("invariant: serializing Rust &str to JSON cannot fail");
                    out.push_str(&encoded);
                }
                Task::Value(val, depth) => match val {
                    Self::Null => out.push_str("null"),
                    Self::Bool(true) => out.push_str("true"),
                    Self::Bool(false) => out.push_str("false"),
                    Self::Number(num) => out.push_str(num),
                    Self::String(s) => {
                        let encoded = serde_json::to_string(s)
                            .expect("invariant: serializing Rust &str to JSON cannot fail");
                        out.push_str(&encoded);
                    }
                    Self::Array(items) if items.is_empty() => out.push_str("[]"),
                    Self::Array(items) => {
                        out.push_str("[\n");
                        stack.push(Task::Raw("]"));
                        stack.push(Task::Indent(depth));
                        stack.push(Task::Raw("\n"));
                        for (idx, item) in items.iter().enumerate().rev() {
                            if idx + 1 < items.len() {
                                stack.push(Task::Raw(",\n"));
                            }
                            stack.push(Task::Value(item, depth + 1));
                            stack.push(Task::Indent(depth + 1));
                        }
                    }
                    Self::Object(obj) if obj.entries.is_empty() => out.push_str("{}"),
                    Self::Object(obj) => {
                        out.push_str("{\n");
                        stack.push(Task::Raw("}"));
                        stack.push(Task::Indent(depth));
                        stack.push(Task::Raw("\n"));
                        for (idx, (k, v)) in obj.entries.iter().enumerate().rev() {
                            if idx + 1 < obj.entries.len() {
                                stack.push(Task::Raw(",\n"));
                            }
                            stack.push(Task::Value(v, depth + 1));
                            stack.push(Task::Raw(": "));
                            stack.push(Task::Key(k));
                            stack.push(Task::Indent(depth + 1));
                        }
                    }
                },
            }
        }

        out.push('\n');
        out
    }
}

/// Detect the single-level indentation string used by `raw` (defaulting to two spaces).
pub(super) fn detect_json_indent(raw: &str) -> &str {
    for line in raw.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('}') || trimmed.starts_with(']') {
            continue;
        }
        let ws_len = line
            .bytes()
            .take_while(|b| *b == b' ' || *b == b'\t')
            .count();
        if ws_len > 0 {
            return &line[..ws_len];
        }
        break;
    }
    "  "
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

enum ParseFrame {
    Array(Vec<OrderedJson>),
    Object(OrderedObject, String),
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_document(&mut self) -> Result<OrderedJson, String> {
        let mut stack: Vec<ParseFrame> = Vec::new();

        loop {
            self.skip_ws();
            let mut value = match self.peek() {
                Some(b'{') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        OrderedJson::Object(OrderedObject::new())
                    } else {
                        let key = self.parse_string()?;
                        self.skip_ws();
                        self.expect_byte(b':')?;
                        stack.push(ParseFrame::Object(OrderedObject::new(), key));
                        continue;
                    }
                }
                Some(b'[') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        OrderedJson::Array(Vec::new())
                    } else {
                        stack.push(ParseFrame::Array(Vec::new()));
                        continue;
                    }
                }
                Some(b'"') => OrderedJson::String(self.parse_string()?),
                Some(b't') => {
                    self.expect_literal(b"true")?;
                    OrderedJson::Bool(true)
                }
                Some(b'f') => {
                    self.expect_literal(b"false")?;
                    OrderedJson::Bool(false)
                }
                Some(b'n') => {
                    self.expect_literal(b"null")?;
                    OrderedJson::Null
                }
                Some(b'-' | b'0'..=b'9') => OrderedJson::Number(self.parse_number()?),
                Some(ch) => {
                    return Err(format!(
                        "unexpected byte `{}` at offset {}",
                        ch as char, self.pos
                    ));
                }
                None => return Err("unexpected end of JSON input".to_owned()),
            };

            loop {
                match stack.pop() {
                    None => {
                        self.skip_ws();
                        if self.pos != self.bytes.len() {
                            return Err(format!("trailing characters at offset {}", self.pos));
                        }
                        return Ok(value);
                    }
                    Some(ParseFrame::Array(mut items)) => {
                        items.push(value);
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                stack.push(ParseFrame::Array(items));
                                break;
                            }
                            Some(b']') => {
                                self.pos += 1;
                                value = OrderedJson::Array(items);
                            }
                            _ => {
                                return Err(format!(
                                    "expected `,` or `]` in array at offset {}",
                                    self.pos
                                ));
                            }
                        }
                    }
                    Some(ParseFrame::Object(mut obj, key)) => {
                        obj.insert(key, value);
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                self.skip_ws();
                                let next_key = self.parse_string()?;
                                self.skip_ws();
                                self.expect_byte(b':')?;
                                stack.push(ParseFrame::Object(obj, next_key));
                                break;
                            }
                            Some(b'}') => {
                                self.pos += 1;
                                value = OrderedJson::Object(obj);
                            }
                            _ => {
                                return Err(format!(
                                    "expected `,` or `}}` in object at offset {}",
                                    self.pos
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "expected `{}` at offset {}",
                expected as char, self.pos
            ))
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let start = self.pos;
        self.expect_byte(b'"')?;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape in JSON string".to_owned());
                    }
                    self.pos += 1;
                }
                b'"' => {
                    let end = self.pos + 1;
                    self.pos = end;
                    return serde_json::from_str::<String>(&self.src[start..end])
                        .map_err(|err| err.to_string());
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at offset {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(format!("invalid JSON fractional number at offset {start}"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(format!("invalid JSON exponent at offset {start}"));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        Ok(self.src[start..self.pos].to_owned())
    }
}
