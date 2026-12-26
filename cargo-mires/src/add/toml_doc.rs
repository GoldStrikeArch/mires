//! Spec-compliant TOML scanner, structural validator, and format-preserving span editor
//! for `Cargo.toml` updates in `cargo mires add`.
//!
//! Covers TOML 1.0 (plus TOML 1.1 extensions accepted by Cargo: multiline/trailing-comma
//! inline tables, `\e`/`\xHH` escapes, optional time seconds) with full structural validation
//! of duplicate keys, table redefinitions, and inline-table immutability.

use std::collections::BTreeMap;
use std::fmt;

const MAX_NESTING_DEPTH: usize = 64;

/// Half-open UTF-8 byte span `[start, end)` within the original TOML source string.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Span {
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Typed index into `TomlDoc::scopes`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct ScopeId(usize);

/// Typed index into `TomlDoc::tables`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct TableId(usize);

/// Parse or structural validation error with 1-based line and column location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TomlError {
    pub(super) line: usize,
    pub(super) col: usize,
    pub(super) message: String,
}

/// High-level classification of a dotted path in a parsed [`TomlDoc`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PathNodeKind {
    Missing,
    InlineTable,
    DottedTable,
    StandardTable,
    NonTable,
}

impl fmt::Display for TomlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {}, column {}: {}",
            self.line, self.col, self.message
        )
    }
}

#[derive(Clone, Debug)]
pub(super) enum ScopeKind {
    Section {
        last_entry_line_end: usize,
        needs_leading_newline: bool,
    },
    InlineTable {
        open_brace: usize,
        close_brace: usize,
        last_entry_end: Option<usize>,
        trailing_comma_end: Option<usize>,
        last_entry_key_start: Option<usize>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Scope {
    pub(super) table_path: Vec<String>,
    pub(super) kind: ScopeKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TableOrigin {
    Root,
    ExplicitHeader(ScopeId),
    ImplicitSuper,
    Dotted(ScopeId),
    InlineTable(ScopeId),
    ArrayOfTablesElement(ScopeId),
}

#[derive(Clone, Debug)]
pub(super) struct TableNode {
    pub(super) origin: TableOrigin,
    pub(super) children: BTreeMap<String, Node>,
}

#[derive(Clone, Debug)]
pub(super) enum Node {
    Table(TableId),
    ArrayOfTables(Vec<TableId>),
    Value(ValueEntry),
}

#[derive(Clone, Debug)]
pub(super) struct ValueEntry {
    pub(super) value_span: Span,
    pub(super) value: TomlValue,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum TomlValue {
    String(String),
    Bool(bool),
    Integer,
    Float,
    DateTime,
    Array(ArrayValue),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ArrayValue {
    pub(super) open_bracket: usize,
    pub(super) close_bracket: usize,
    pub(super) elements: Vec<ArrayElement>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ArrayElement {
    pub(super) span: Span,
    pub(super) value: ArrayElementKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ArrayElementKind {
    String(String),
    Bool(bool),
    Integer,
    Float,
    DateTime,
    Array(ArrayValue),
    InlineTable(TableId),
}

/// Resolution state of a dotted table path inside a [`TomlDoc`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TableState {
    Missing,
    ImplicitSuper,
    Defined(TableId),
    NonTable,
}

/// Validated, span-indexed representation of a TOML document.
#[derive(Clone, Debug)]
pub(crate) struct TomlDoc {
    scopes: Vec<Scope>,
    tables: Vec<TableNode>,
    root_table: TableId,
}

impl TomlDoc {
    /// Parse and structurally validate a TOML document.
    pub(crate) fn parse(src: &str) -> Result<Self, TomlError> {
        let mut parser = Parser::new(src);
        parser.parse_document()?;
        Ok(Self {
            scopes: parser.scopes,
            tables: parser.tables,
            root_table: parser.root_table,
        })
    }

    pub(super) fn table(&self, id: TableId) -> &TableNode {
        &self.tables[id.0]
    }

    pub(super) fn scope(&self, id: ScopeId) -> &Scope {
        &self.scopes[id.0]
    }

    /// Look up any node (table, array-of-tables, or leaf value) by path segments.
    pub(super) fn get_node(&self, path: &[&str]) -> Option<&Node> {
        let (&last, parents) = path.split_last()?;
        let mut cur = self.root_table;
        for &seg in parents {
            cur = match self.tables[cur.0].children.get(seg)? {
                Node::Table(tid) => *tid,
                Node::ArrayOfTables(elems) => *elems.last()?,
                Node::Value(_) => return None,
            };
        }
        self.tables[cur.0].children.get(last)
    }

    /// Classify a dotted path as missing, inline table, dotted table, standard table, or non-table.
    #[must_use]
    pub(crate) fn path_kind(&self, path: &[&str]) -> PathNodeKind {
        match self.get_node(path) {
            None => PathNodeKind::Missing,
            Some(Node::Table(tid)) => match self.tables[tid.0].origin {
                TableOrigin::InlineTable(_) => PathNodeKind::InlineTable,
                TableOrigin::Dotted(_) => PathNodeKind::DottedTable,
                TableOrigin::Root
                | TableOrigin::ExplicitHeader(_)
                | TableOrigin::ImplicitSuper
                | TableOrigin::ArrayOfTablesElement(_) => PathNodeKind::StandardTable,
            },
            Some(Node::Value(_) | Node::ArrayOfTables(_)) => PathNodeKind::NonTable,
        }
    }

    /// Look up a leaf value entry by path segments.
    pub(super) fn get_value(&self, path: &[&str]) -> Option<&ValueEntry> {
        match self.get_node(path)? {
            Node::Value(entry) => Some(entry),
            Node::Table(_) | Node::ArrayOfTables(_) => None,
        }
    }

    /// Look up a table ID by path segments (including `ImplicitSuper` tables).
    pub(super) fn get_table_id(&self, path: &[&str]) -> Option<TableId> {
        if path.is_empty() {
            return Some(self.root_table);
        }
        match self.get_node(path)? {
            Node::Table(tid) => Some(*tid),
            Node::ArrayOfTables(_) | Node::Value(_) => None,
        }
    }

    /// Returns `true` if `path` resolves to a table node (header, dotted, inline, or super-table).
    pub(super) fn has_table(&self, path: &[&str]) -> bool {
        self.get_table_id(path).is_some()
    }

    /// Classify `path` for editing decisions (distinguishing `ImplicitSuper` from defined tables).
    pub(super) fn table_state(&self, path: &[&str]) -> TableState {
        if path.is_empty() {
            return TableState::Defined(self.root_table);
        }
        match self.get_node(path) {
            None => TableState::Missing,
            Some(Node::Table(tid)) => match self.tables[tid.0].origin {
                TableOrigin::ImplicitSuper => TableState::ImplicitSuper,
                TableOrigin::Root
                | TableOrigin::ExplicitHeader(_)
                | TableOrigin::Dotted(_)
                | TableOrigin::InlineTable(_)
                | TableOrigin::ArrayOfTablesElement(_) => TableState::Defined(*tid),
            },
            Some(Node::ArrayOfTables(_) | Node::Value(_)) => TableState::NonTable,
        }
    }

    /// Insert `entries` (`(key, raw_toml_value)` pairs) into an existing table or create it.
    ///
    /// - If `table_path` is already defined via `[header]`, dotted keys, or `{ ... }`, entries are
    ///   inserted into that exact scope using valid TOML syntax.
    /// - If `table_path` does not exist (or is only an `ImplicitSuper`), creates a new `[header]`
    ///   section at EOF — or, when an ancestor is an inline table, inserts a nested inline table
    ///   entry inside that ancestor.
    /// - Fails with a descriptive error if `table_path` or an ancestor is a non-table value or
    ///   array-of-tables.
    pub(super) fn insert_entries_into_table(
        &self,
        src: &str,
        table_path: &[&str],
        header_literal: &str,
        entries: &[(&str, String)],
    ) -> Result<String, String> {
        if entries.is_empty() {
            return Ok(src.to_owned());
        }

        match self.table_state(table_path) {
            TableState::NonTable => {
                return Err(format!("`{header_literal}` is not a TOML table"));
            }
            TableState::Defined(tid) => {
                let origin = self.table(tid).origin;
                let scope_id = match origin {
                    TableOrigin::Root => ScopeId(0),
                    TableOrigin::ExplicitHeader(sid)
                    | TableOrigin::Dotted(sid)
                    | TableOrigin::InlineTable(sid)
                    | TableOrigin::ArrayOfTablesElement(sid) => sid,
                    TableOrigin::ImplicitSuper => {
                        return Err(format!(
                            "internal error: unexpected implicit table for `{header_literal}`"
                        ));
                    }
                };
                return Ok(insert_entries_into_scope(
                    src,
                    self.scope(scope_id),
                    table_path,
                    entries,
                ));
            }
            TableState::Missing | TableState::ImplicitSuper => {}
        }

        // Check ancestors: reject non-tables/AOTs, and detect if any ancestor lives inside an
        // inline table (which cannot be extended with a `[table]` header).
        let mut enclosing_inline: Option<ScopeId> = None;
        for prefix_len in 1..table_path.len() {
            let prefix = &table_path[..prefix_len];
            match self.get_node(prefix) {
                None => break,
                Some(Node::Table(tid)) => match self.table(*tid).origin {
                    TableOrigin::InlineTable(sid) => enclosing_inline = Some(sid),
                    TableOrigin::Dotted(sid)
                        if matches!(self.scope(sid).kind, ScopeKind::InlineTable { .. }) =>
                    {
                        enclosing_inline = Some(sid);
                    }
                    TableOrigin::Root
                    | TableOrigin::ExplicitHeader(_)
                    | TableOrigin::ImplicitSuper
                    | TableOrigin::Dotted(_)
                    | TableOrigin::ArrayOfTablesElement(_) => {}
                },
                Some(Node::ArrayOfTables(_) | Node::Value(_)) => {
                    return Err(format!(
                        "`{}` is not a TOML table (cannot create `{header_literal}`)",
                        format_dotted_key(prefix)
                    ));
                }
            }
        }

        if let Some(inline_sid) = enclosing_inline {
            let scope = self.scope(inline_sid);
            let rel_path = &table_path[scope.table_path.len()..];
            let key_prefix = format_dotted_key(rel_path);
            let inner = entries
                .iter()
                .map(|(k, v)| format!("{} = {v}", format_key_segment(k)))
                .collect::<Vec<_>>()
                .join(", ");
            let inline_val = format!("{{ {inner} }}");
            return Ok(insert_raw_entries_into_inline_table(
                src,
                scope,
                &[format!("{key_prefix} = {inline_val}")],
            ));
        }

        // Standard case: append a new `[table]` section at the end of the file.
        let nl = detect_newline(src);
        let mut out = src.to_owned();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push_str(nl);
        }
        if !out.is_empty() {
            out.push_str(nl);
        }
        out.push_str(header_literal);
        out.push_str(nl);
        for (k, v) in entries {
            out.push_str(&format_key_segment(k));
            out.push_str(" = ");
            out.push_str(v);
            out.push_str(nl);
        }
        Ok(out)
    }
}

/// Replace a byte span in `src` with `replacement`, preserving all surrounding text.
pub(super) fn replace_span(src: &str, span: Span, replacement: &str) -> String {
    let mut out = String::with_capacity(src.len() + replacement.len());
    out.push_str(&src[..span.start]);
    out.push_str(replacement);
    out.push_str(&src[span.end..]);
    out
}

/// Insert a raw TOML element at the front of an array while preserving formatting and comments.
pub(super) fn insert_into_array(src: &str, array: &ArrayValue, raw_item: &str) -> String {
    if let Some(first) = array.elements.first() {
        return replace_span(
            src,
            Span {
                start: first.span.start,
                end: first.span.start,
            },
            &format!("{raw_item}, "),
        );
    }

    let interior = &src[array.open_bracket + 1..array.close_bracket];
    if interior.trim().is_empty() {
        replace_span(
            src,
            Span {
                start: array.open_bracket + 1,
                end: array.close_bracket,
            },
            raw_item,
        )
    } else {
        replace_span(
            src,
            Span {
                start: array.open_bracket + 1,
                end: array.open_bracket + 1,
            },
            &format!("{raw_item},"),
        )
    }
}

/// Format a Rust string as a valid TOML 1.0 basic string literal (`"..."`).
pub(super) fn format_toml_string_literal(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c == '\u{007F}' => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format a single TOML key segment as a bare key when valid, or a basic quoted key otherwise.
pub(super) fn format_key_segment(seg: &str) -> String {
    if !seg.is_empty()
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        seg.to_owned()
    } else {
        format_toml_string_literal(seg)
    }
}

fn format_dotted_key(segments: &[&str]) -> String {
    segments
        .iter()
        .map(|seg| format_key_segment(seg))
        .collect::<Vec<_>>()
        .join(".")
}

fn detect_newline(src: &str) -> &'static str {
    if src.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

fn insert_entries_into_scope(
    src: &str,
    scope: &Scope,
    table_path: &[&str],
    entries: &[(&str, String)],
) -> String {
    let prefix_segs = &table_path[scope.table_path.len()..];
    let formatted_entries: Vec<String> = entries
        .iter()
        .map(|(k, v)| {
            let key = if prefix_segs.is_empty() {
                format_key_segment(k)
            } else {
                format!(
                    "{}.{}",
                    format_dotted_key(prefix_segs),
                    format_key_segment(k)
                )
            };
            format!("{key} = {v}")
        })
        .collect();

    match scope.kind {
        ScopeKind::Section {
            last_entry_line_end,
            needs_leading_newline,
            ..
        } => {
            let nl = detect_newline(src);
            let mut insertion = String::new();
            if needs_leading_newline {
                insertion.push_str(nl);
            }
            for entry in &formatted_entries {
                insertion.push_str(entry);
                insertion.push_str(nl);
            }
            replace_span(
                src,
                Span {
                    start: last_entry_line_end,
                    end: last_entry_line_end,
                },
                &insertion,
            )
        }
        ScopeKind::InlineTable { .. } => {
            insert_raw_entries_into_inline_table(src, scope, &formatted_entries)
        }
    }
}

fn insert_raw_entries_into_inline_table(src: &str, scope: &Scope, entries: &[String]) -> String {
    let ScopeKind::InlineTable {
        open_brace,
        close_brace,
        last_entry_end,
        trailing_comma_end,
        last_entry_key_start,
    } = scope.kind
    else {
        return src.to_owned();
    };

    let joined = entries.join(", ");
    let Some(entry_end) = last_entry_end else {
        let interior = &src[open_brace + 1..close_brace];
        if interior.trim().is_empty() {
            return replace_span(
                src,
                Span {
                    start: open_brace + 1,
                    end: close_brace,
                },
                &format!(" {joined} "),
            );
        }
        return replace_span(
            src,
            Span {
                start: close_brace,
                end: close_brace,
            },
            &format!("{joined} "),
        );
    };

    let is_multiline = src[open_brace..close_brace].contains('\n');
    if !is_multiline {
        if let Some(comma_end) = trailing_comma_end {
            return replace_span(
                src,
                Span {
                    start: comma_end,
                    end: comma_end,
                },
                &format!(" {joined}"),
            );
        }
        return replace_span(
            src,
            Span {
                start: entry_end,
                end: entry_end,
            },
            &format!(", {joined}"),
        );
    }

    // Multiline inline table (TOML 1.1): preserve indentation and comments on existing lines.
    let nl = detect_newline(src);
    let indent = last_entry_key_start
        .map(|kstart| line_indent_at(src, kstart))
        .unwrap_or("  ");
    if let Some(comma_end) = trailing_comma_end {
        let (line_end, needs_nl) = line_end_after(src, comma_end);
        let mut insertion = String::new();
        if needs_nl {
            insertion.push_str(nl);
        }
        for entry in entries {
            insertion.push_str(indent);
            insertion.push_str(entry);
            insertion.push(',');
            insertion.push_str(nl);
        }
        return replace_span(
            src,
            Span {
                start: line_end,
                end: line_end,
            },
            &insertion,
        );
    }

    // No trailing comma: append `,` right after the last value, then insert new lines after its line.
    let (line_end, needs_nl) = line_end_after(src, entry_end);
    let mut insertion = String::new();
    if needs_nl {
        insertion.push_str(nl);
    }
    for (idx, entry) in entries.iter().enumerate() {
        insertion.push_str(indent);
        insertion.push_str(entry);
        if idx + 1 < entries.len() {
            insertion.push(',');
        }
        insertion.push_str(nl);
    }
    let mut out = String::with_capacity(src.len() + insertion.len() + 1);
    out.push_str(&src[..entry_end]);
    out.push(',');
    out.push_str(&src[entry_end..line_end]);
    out.push_str(&insertion);
    out.push_str(&src[line_end..]);
    out
}

fn line_indent_at(src: &str, offset: usize) -> &str {
    let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
    let prefix = &src[line_start..offset];
    let indent_len = prefix
        .bytes()
        .take_while(|b| *b == b' ' || *b == b'\t')
        .count();
    &prefix[..indent_len]
}

fn line_end_after(src: &str, offset: usize) -> (usize, bool) {
    let bytes = src.as_bytes();
    let mut i = offset;
    while i < bytes.len() {
        if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            return (i + 2, false);
        }
        if bytes[i] == b'\n' {
            return (i + 1, false);
        }
        i += 1;
    }
    (src.len(), true)
}

// ---------------------------------------------------------------------------
// TOML Parser & Structural Validator
// ---------------------------------------------------------------------------

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    scopes: Vec<Scope>,
    tables: Vec<TableNode>,
    root_table: TableId,
    current_table: TableId,
    current_scope: ScopeId,
}

enum ParsedValue {
    Scalar(TomlValue),
    InlineTable(TableId),
}

struct KeyPart {
    decoded: String,
    span: Span,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        let root_scope = ScopeId(0);
        let root_table = TableId(0);
        let scopes = vec![Scope {
            table_path: Vec::new(),
            kind: ScopeKind::Section {
                last_entry_line_end: 0,
                needs_leading_newline: false,
            },
        }];
        let tables = vec![TableNode {
            origin: TableOrigin::Root,
            children: BTreeMap::new(),
        }];
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            scopes,
            tables,
            root_table,
            current_table: root_table,
            current_scope: root_scope,
        }
    }

    fn err(&self, offset: usize, message: impl Into<String>) -> TomlError {
        let (line, col) = line_col(self.src, offset);
        TomlError {
            line,
            col,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.rest().chars().next()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_horiz_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn consume_newline(&mut self) -> Result<bool, TomlError> {
        match self.peek() {
            Some(b'\n') => {
                self.pos += 1;
                Ok(true)
            }
            Some(b'\r') => {
                if self.bytes.get(self.pos + 1) == Some(&b'\n') {
                    self.pos += 2;
                    Ok(true)
                } else {
                    Err(self.err(self.pos, "bare carriage return `\\r` is not valid in TOML"))
                }
            }
            _ => Ok(false),
        }
    }

    fn skip_comment(&mut self) -> Result<(), TomlError> {
        if self.peek() != Some(b'#') {
            return Ok(());
        }
        self.pos += 1;
        while let Some(b) = self.peek() {
            if b == b'\n' {
                break;
            }
            if b == b'\r' {
                if self.bytes.get(self.pos + 1) == Some(&b'\n') {
                    break;
                }
                return Err(self.err(self.pos, "bare carriage return `\\r` inside TOML comment"));
            }
            let start = self.pos;
            let ch = self
                .next_char()
                .expect("invariant: peek returned Some byte");
            if is_disallowed_comment_ctrl(ch) {
                return Err(self.err(start, "disallowed control character in TOML comment"));
            }
        }
        Ok(())
    }

    fn skip_ws_and_comments_multiline(&mut self) -> Result<(), TomlError> {
        loop {
            self.skip_horiz_ws();
            if self.peek() == Some(b'#') {
                self.skip_comment()?;
            }
            if !self.consume_newline()? {
                break;
            }
        }
        Ok(())
    }

    fn expect_line_end(&mut self) -> Result<(usize, bool), TomlError> {
        self.skip_horiz_ws();
        if self.peek() == Some(b'#') {
            self.skip_comment()?;
        }
        if self.pos >= self.bytes.len() {
            return Ok((self.pos, true));
        }
        if self.consume_newline()? {
            return Ok((self.pos, false));
        }
        Err(self.err(
            self.pos,
            "unexpected trailing tokens after TOML statement (expected newline or comment)",
        ))
    }

    fn parse_document(&mut self) -> Result<(), TomlError> {
        loop {
            self.skip_ws_and_comments_multiline()?;
            if self.pos >= self.bytes.len() {
                break;
            }
            if self.peek() == Some(b'[') {
                self.parse_table_header()?;
            } else {
                let target_table = self.current_table;
                let target_scope = self.current_scope;
                self.parse_key_value_into(target_table, target_scope, 0)?;
                let (line_end, needs_nl) = self.expect_line_end()?;
                if let ScopeKind::Section {
                    last_entry_line_end,
                    needs_leading_newline,
                    ..
                } = &mut self.scopes[target_scope.0].kind
                {
                    *last_entry_line_end = line_end;
                    *needs_leading_newline = needs_nl;
                }
            }
        }
        Ok(())
    }

    fn parse_table_header(&mut self) -> Result<(), TomlError> {
        let start = self.pos;
        let is_aot = self.rest().starts_with("[[");
        self.pos += if is_aot { 2 } else { 1 };
        self.skip_horiz_ws();
        let parts = self.parse_dotted_key()?;
        self.skip_horiz_ws();

        if is_aot {
            if !self.rest().starts_with("]]") {
                return Err(self.err(self.pos, "expected `]]` to close array-of-tables header"));
            }
            self.pos += 2;
        } else {
            if self.peek() != Some(b']') {
                return Err(self.err(self.pos, "expected `]` to close table header"));
            }
            self.pos += 1;
        }

        let (header_line_end, needs_nl) = self.expect_line_end()?;
        let path: Vec<String> = parts.into_iter().map(|p| p.decoded).collect();

        let scope_id = ScopeId(self.scopes.len());
        self.scopes.push(Scope {
            table_path: path.clone(),
            kind: ScopeKind::Section {
                last_entry_line_end: header_line_end,
                needs_leading_newline: needs_nl,
            },
        });

        let (last, parents) = path
            .split_last()
            .expect("invariant: parse_dotted_key returns at least one key");
        let mut cur = self.root_table;
        for seg in parents {
            cur = self.descend_header_parent(cur, seg, start)?;
        }

        let new_table_id = if is_aot {
            self.define_aot_header(cur, last, scope_id, start)?
        } else {
            self.define_standard_header(cur, last, scope_id, start)?
        };

        self.current_table = new_table_id;
        self.current_scope = scope_id;
        Ok(())
    }

    fn descend_header_parent(
        &mut self,
        parent: TableId,
        seg: &str,
        err_offset: usize,
    ) -> Result<TableId, TomlError> {
        if let Some(existing) = self.tables[parent.0].children.get(seg) {
            return match existing {
                Node::Table(tid) => match self.tables[tid.0].origin {
                    TableOrigin::InlineTable(_) => Err(self.err(
                        err_offset,
                        format!("cannot define sub-table under inline table `{seg}`"),
                    )),
                    TableOrigin::Root
                    | TableOrigin::ExplicitHeader(_)
                    | TableOrigin::ImplicitSuper
                    | TableOrigin::Dotted(_)
                    | TableOrigin::ArrayOfTablesElement(_) => Ok(*tid),
                },
                Node::ArrayOfTables(elems) => Ok(*elems
                    .last()
                    .expect("invariant: array-of-tables always has at least one element")),
                Node::Value(_) => Err(self.err(
                    err_offset,
                    format!("cannot define table under existing value `{seg}`"),
                )),
            };
        }
        let tid = self.alloc_table(TableOrigin::ImplicitSuper);
        self.tables[parent.0]
            .children
            .insert(seg.to_owned(), Node::Table(tid));
        Ok(tid)
    }

    fn define_standard_header(
        &mut self,
        parent: TableId,
        key: &str,
        scope_id: ScopeId,
        err_offset: usize,
    ) -> Result<TableId, TomlError> {
        if let Some(existing) = self.tables[parent.0].children.get(key) {
            return match existing {
                Node::Table(tid) => {
                    let tid = *tid;
                    match self.tables[tid.0].origin {
                        TableOrigin::ImplicitSuper => {
                            self.tables[tid.0].origin = TableOrigin::ExplicitHeader(scope_id);
                            Ok(tid)
                        }
                        TableOrigin::ExplicitHeader(_) | TableOrigin::Root => {
                            Err(self.err(err_offset, format!("duplicate table `[{key}]`")))
                        }
                        TableOrigin::Dotted(_) => Err(self.err(
                            err_offset,
                            format!(
                                "cannot redefine table `{key}` already defined via dotted keys"
                            ),
                        )),
                        TableOrigin::InlineTable(_) => Err(self.err(
                            err_offset,
                            format!("cannot redefine inline table `{key}` as a standard table"),
                        )),
                        TableOrigin::ArrayOfTablesElement(_) => Err(self.err(
                            err_offset,
                            format!("cannot redefine array-of-tables `{key}` as a standard table"),
                        )),
                    }
                }
                Node::ArrayOfTables(_) => Err(self.err(
                    err_offset,
                    format!("cannot redefine array-of-tables `{key}` as a standard table"),
                )),
                Node::Value(_) => Err(self.err(
                    err_offset,
                    format!("cannot redefine key `{key}` as a table"),
                )),
            };
        }
        let tid = self.alloc_table(TableOrigin::ExplicitHeader(scope_id));
        self.tables[parent.0]
            .children
            .insert(key.to_owned(), Node::Table(tid));
        Ok(tid)
    }

    fn define_aot_header(
        &mut self,
        parent: TableId,
        key: &str,
        scope_id: ScopeId,
        err_offset: usize,
    ) -> Result<TableId, TomlError> {
        let elem_tid = self.alloc_table(TableOrigin::ArrayOfTablesElement(scope_id));
        if let Some(existing) = self.tables[parent.0].children.get_mut(key) {
            return match existing {
                Node::ArrayOfTables(elems) => {
                    elems.push(elem_tid);
                    Ok(elem_tid)
                }
                Node::Table(_) | Node::Value(_) => Err(self.err(
                    err_offset,
                    format!("cannot redefine `{key}` as an array of tables"),
                )),
            };
        }
        self.tables[parent.0]
            .children
            .insert(key.to_owned(), Node::ArrayOfTables(vec![elem_tid]));
        Ok(elem_tid)
    }

    fn alloc_table(&mut self, origin: TableOrigin) -> TableId {
        let id = TableId(self.tables.len());
        self.tables.push(TableNode {
            origin,
            children: BTreeMap::new(),
        });
        id
    }

    fn parse_key_value_into(
        &mut self,
        base_table: TableId,
        scope_id: ScopeId,
        depth: usize,
    ) -> Result<(Span, Span), TomlError> {
        let parts = self.parse_dotted_key()?;
        let key_span = Span {
            start: parts.first().expect("invariant: nonempty key").span.start,
            end: parts.last().expect("invariant: nonempty key").span.end,
        };
        self.skip_horiz_ws();
        if self.peek() != Some(b'=') {
            return Err(self.err(self.pos, "expected `=` after TOML key"));
        }
        self.pos += 1;
        self.skip_horiz_ws();

        // Resolve full table path for inline tables nested under this dotted key.
        let mut full_path = self.scopes[scope_id.0].table_path.clone();
        for p in &parts {
            full_path.push(p.decoded.clone());
        }

        let val_start = self.pos;
        let parsed = self.parse_value(full_path, depth)?;
        let val_end = self.pos;
        let value_span = Span {
            start: val_start,
            end: val_end,
        };

        let (last, parents) = parts.split_last().expect("invariant: nonempty key");
        let mut cur = base_table;
        for seg in parents {
            cur = self.descend_dotted_parent(cur, &seg.decoded, scope_id, seg.span.start)?;
        }

        if self.tables[cur.0].children.contains_key(&last.decoded) {
            return Err(self.err(last.span.start, format!("duplicate key `{}`", last.decoded)));
        }

        let node = match parsed {
            ParsedValue::Scalar(value) => Node::Value(ValueEntry { value_span, value }),
            ParsedValue::InlineTable(tid) => Node::Table(tid),
        };
        self.tables[cur.0]
            .children
            .insert(last.decoded.clone(), node);

        Ok((key_span, value_span))
    }

    fn descend_dotted_parent(
        &mut self,
        parent: TableId,
        seg: &str,
        scope_id: ScopeId,
        err_offset: usize,
    ) -> Result<TableId, TomlError> {
        if let Some(existing) = self.tables[parent.0].children.get(seg) {
            return match existing {
                Node::Table(tid) => match self.tables[tid.0].origin {
                    TableOrigin::Dotted(orig_scope) if orig_scope == scope_id => Ok(*tid),
                    TableOrigin::InlineTable(_) => Err(self.err(
                        err_offset,
                        format!("cannot extend inline table `{seg}` with dotted key"),
                    )),
                    TableOrigin::ExplicitHeader(_)
                    | TableOrigin::ImplicitSuper
                    | TableOrigin::Dotted(_)
                    | TableOrigin::Root
                    | TableOrigin::ArrayOfTablesElement(_) => Err(self.err(
                        err_offset,
                        format!("cannot extend previously defined table `{seg}` via dotted key"),
                    )),
                },
                Node::ArrayOfTables(_) => Err(self.err(
                    err_offset,
                    format!("cannot extend array-of-tables `{seg}` via dotted key"),
                )),
                Node::Value(_) => Err(self.err(
                    err_offset,
                    format!("cannot use dotted key under existing value `{seg}`"),
                )),
            };
        }
        let tid = self.alloc_table(TableOrigin::Dotted(scope_id));
        self.tables[parent.0]
            .children
            .insert(seg.to_owned(), Node::Table(tid));
        Ok(tid)
    }

    fn parse_dotted_key(&mut self) -> Result<Vec<KeyPart>, TomlError> {
        let mut parts = Vec::new();
        loop {
            parts.push(self.parse_key_segment()?);
            self.skip_horiz_ws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
                self.skip_horiz_ws();
            } else {
                break;
            }
        }
        Ok(parts)
    }

    fn parse_key_segment(&mut self) -> Result<KeyPart, TomlError> {
        let start = self.pos;
        match self.peek() {
            Some(b'"') => {
                if self.rest().starts_with("\"\"\"") {
                    return Err(self.err(start, "multiline strings cannot be used as TOML keys"));
                }
                let decoded = self.parse_basic_string()?;
                Ok(KeyPart {
                    decoded,
                    span: Span {
                        start,
                        end: self.pos,
                    },
                })
            }
            Some(b'\'') => {
                if self.rest().starts_with("'''") {
                    return Err(self.err(start, "multiline strings cannot be used as TOML keys"));
                }
                let decoded = self.parse_literal_string()?;
                Ok(KeyPart {
                    decoded,
                    span: Span {
                        start,
                        end: self.pos,
                    },
                })
            }
            Some(b) if is_bare_key_byte(b) => {
                while self.peek().is_some_and(is_bare_key_byte) {
                    self.pos += 1;
                }
                Ok(KeyPart {
                    decoded: self.src[start..self.pos].to_owned(),
                    span: Span {
                        start,
                        end: self.pos,
                    },
                })
            }
            _ => Err(self.err(start, "expected TOML key")),
        }
    }

    fn parse_value(
        &mut self,
        full_path: Vec<String>,
        depth: usize,
    ) -> Result<ParsedValue, TomlError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(self.err(self.pos, "TOML nesting depth exceeds limit"));
        }
        match self.peek() {
            Some(b'"') => {
                let s = if self.rest().starts_with("\"\"\"") {
                    self.parse_multiline_basic_string()?
                } else {
                    self.parse_basic_string()?
                };
                Ok(ParsedValue::Scalar(TomlValue::String(s)))
            }
            Some(b'\'') => {
                let s = if self.rest().starts_with("'''") {
                    self.parse_multiline_literal_string()?
                } else {
                    self.parse_literal_string()?
                };
                Ok(ParsedValue::Scalar(TomlValue::String(s)))
            }
            Some(b'[') => {
                let arr = self.parse_array(depth + 1)?;
                Ok(ParsedValue::Scalar(TomlValue::Array(arr)))
            }
            Some(b'{') => {
                let tid = self.parse_inline_table(full_path, depth + 1)?;
                Ok(ParsedValue::InlineTable(tid))
            }
            Some(_) => {
                let val = self.parse_bare_scalar()?;
                Ok(ParsedValue::Scalar(val))
            }
            None => Err(self.err(self.pos, "expected TOML value, found end of file")),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<ArrayValue, TomlError> {
        let open_bracket = self.pos;
        self.pos += 1; // `[`
        let mut elements = Vec::new();
        loop {
            self.skip_ws_and_comments_multiline()?;
            if self.peek() == Some(b']') {
                let close_bracket = self.pos;
                self.pos += 1;
                return Ok(ArrayValue {
                    open_bracket,
                    close_bracket,
                    elements,
                });
            }
            if self.pos >= self.bytes.len() {
                return Err(self.err(open_bracket, "unterminated TOML array `[`"));
            }

            let elem_start = self.pos;
            let parsed = self.parse_value(Vec::new(), depth)?;
            let elem_end = self.pos;
            let kind = match parsed {
                ParsedValue::Scalar(TomlValue::String(s)) => ArrayElementKind::String(s),
                ParsedValue::Scalar(TomlValue::Bool(b)) => ArrayElementKind::Bool(b),
                ParsedValue::Scalar(TomlValue::Integer) => ArrayElementKind::Integer,
                ParsedValue::Scalar(TomlValue::Float) => ArrayElementKind::Float,
                ParsedValue::Scalar(TomlValue::DateTime) => ArrayElementKind::DateTime,
                ParsedValue::Scalar(TomlValue::Array(a)) => ArrayElementKind::Array(a),
                ParsedValue::InlineTable(tid) => ArrayElementKind::InlineTable(tid),
            };
            elements.push(ArrayElement {
                span: Span {
                    start: elem_start,
                    end: elem_end,
                },
                value: kind,
            });

            self.skip_ws_and_comments_multiline()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    let close_bracket = self.pos;
                    self.pos += 1;
                    return Ok(ArrayValue {
                        open_bracket,
                        close_bracket,
                        elements,
                    });
                }
                _ => {
                    return Err(self.err(self.pos, "expected `,` or `]` in TOML array"));
                }
            }
        }
    }

    fn parse_inline_table(
        &mut self,
        table_path: Vec<String>,
        depth: usize,
    ) -> Result<TableId, TomlError> {
        let open_brace = self.pos;
        self.pos += 1; // `{`

        let scope_id = ScopeId(self.scopes.len());
        self.scopes.push(Scope {
            table_path,
            kind: ScopeKind::InlineTable {
                open_brace,
                close_brace: open_brace,
                last_entry_end: None,
                trailing_comma_end: None,
                last_entry_key_start: None,
            },
        });
        let table_id = self.alloc_table(TableOrigin::InlineTable(scope_id));

        self.skip_ws_and_comments_multiline()?;
        if self.peek() == Some(b'}') {
            let close_brace = self.pos;
            self.pos += 1;
            self.finish_inline_scope(scope_id, close_brace, None, None, None);
            return Ok(table_id);
        }

        loop {
            if self.pos >= self.bytes.len() {
                return Err(self.err(open_brace, "unterminated TOML inline table `{`"));
            }
            let (key_span, value_span) = self.parse_key_value_into(table_id, scope_id, depth)?;
            let last_entry_key_start = Some(key_span.start);
            let last_entry_end = Some(value_span.end);

            self.skip_ws_and_comments_multiline()?;
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    let after_comma = self.pos;
                    self.skip_ws_and_comments_multiline()?;
                    if self.peek() == Some(b'}') {
                        let close_brace = self.pos;
                        self.pos += 1;
                        self.finish_inline_scope(
                            scope_id,
                            close_brace,
                            last_entry_end,
                            Some(after_comma),
                            last_entry_key_start,
                        );
                        return Ok(table_id);
                    }
                }
                Some(b'}') => {
                    let close_brace = self.pos;
                    self.pos += 1;
                    self.finish_inline_scope(
                        scope_id,
                        close_brace,
                        last_entry_end,
                        None,
                        last_entry_key_start,
                    );
                    return Ok(table_id);
                }
                _ => {
                    return Err(self.err(self.pos, "expected `,` or `}` in TOML inline table"));
                }
            }
        }
    }

    fn finish_inline_scope(
        &mut self,
        scope_id: ScopeId,
        close_brace: usize,
        last_entry_end: Option<usize>,
        trailing_comma_end: Option<usize>,
        last_entry_key_start: Option<usize>,
    ) {
        if let ScopeKind::InlineTable {
            close_brace: cb,
            last_entry_end: lee,
            trailing_comma_end: tce,
            last_entry_key_start: leks,
            ..
        } = &mut self.scopes[scope_id.0].kind
        {
            *cb = close_brace;
            *lee = last_entry_end;
            *tce = trailing_comma_end;
            *leks = last_entry_key_start;
        }
    }

    fn parse_basic_string(&mut self) -> Result<String, TomlError> {
        let start = self.pos;
        self.pos += 1; // `"`
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    self.parse_escape(&mut out, false)?;
                }
                b'\n' | b'\r' => {
                    return Err(self.err(self.pos, "unterminated TOML basic string before newline"));
                }
                _ => {
                    let ch_pos = self.pos;
                    let ch = self.next_char().expect("invariant: peek returned Some");
                    if is_disallowed_singleline_ctrl(ch) {
                        return Err(self.err(ch_pos, "disallowed control character in TOML string"));
                    }
                    out.push(ch);
                }
            }
        }
        Err(self.err(start, "unterminated TOML basic string"))
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, TomlError> {
        let start = self.pos;
        self.pos += 3; // `"""`
        let _ = self.consume_newline()?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            match self.peek() {
                Some(b'"') => {
                    let run_start = self.pos;
                    let mut run = 0;
                    while self.bytes.get(self.pos + run) == Some(&b'"') {
                        run += 1;
                    }
                    self.pos += run;
                    match run {
                        1 => out.push('"'),
                        2 => out.push_str("\"\""),
                        3 => return Ok(out),
                        4 => {
                            out.push('"');
                            return Ok(out);
                        }
                        5 => {
                            out.push_str("\"\"");
                            return Ok(out);
                        }
                        _ => {
                            return Err(self.err(
                                run_start,
                                "too many consecutive quotes in multiline basic string",
                            ));
                        }
                    }
                }
                Some(b'\\') => {
                    self.pos += 1;
                    self.parse_escape(&mut out, true)?;
                }
                Some(b'\r') => {
                    if self.bytes.get(self.pos + 1) == Some(&b'\n') {
                        self.pos += 2;
                        out.push('\n');
                    } else {
                        return Err(self.err(
                            self.pos,
                            "bare carriage return `\\r` in multiline basic string",
                        ));
                    }
                }
                Some(_) => {
                    let ch_pos = self.pos;
                    let ch = self.next_char().expect("invariant: peek returned Some");
                    if is_disallowed_multiline_ctrl(ch) {
                        return Err(
                            self.err(ch_pos, "disallowed control character in multiline string")
                        );
                    }
                    out.push(ch);
                }
                None => break,
            }
        }
        Err(self.err(start, "unterminated TOML multiline basic string"))
    }

    fn parse_literal_string(&mut self) -> Result<String, TomlError> {
        let start = self.pos;
        self.pos += 1; // `'`
        let content_start = self.pos;
        while let Some(b) = self.peek() {
            match b {
                b'\'' => {
                    let s = self.src[content_start..self.pos].to_owned();
                    self.pos += 1;
                    return Ok(s);
                }
                b'\n' | b'\r' => {
                    return Err(
                        self.err(self.pos, "unterminated TOML literal string before newline")
                    );
                }
                _ => {
                    let ch_pos = self.pos;
                    let ch = self.next_char().expect("invariant: peek returned Some");
                    if is_disallowed_singleline_ctrl(ch) {
                        return Err(self.err(
                            ch_pos,
                            "disallowed control character in TOML literal string",
                        ));
                    }
                }
            }
        }
        Err(self.err(start, "unterminated TOML literal string"))
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String, TomlError> {
        let start = self.pos;
        self.pos += 3; // `'''`
        let _ = self.consume_newline()?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            match self.peek() {
                Some(b'\'') => {
                    let run_start = self.pos;
                    let mut run = 0;
                    while self.bytes.get(self.pos + run) == Some(&b'\'') {
                        run += 1;
                    }
                    self.pos += run;
                    match run {
                        1 => out.push('\''),
                        2 => out.push_str("''"),
                        3 => return Ok(out),
                        4 => {
                            out.push('\'');
                            return Ok(out);
                        }
                        5 => {
                            out.push_str("''");
                            return Ok(out);
                        }
                        _ => {
                            return Err(self.err(
                                run_start,
                                "too many consecutive single quotes in multiline literal string",
                            ));
                        }
                    }
                }
                Some(b'\r') => {
                    if self.bytes.get(self.pos + 1) == Some(&b'\n') {
                        self.pos += 2;
                        out.push('\n');
                    } else {
                        return Err(self.err(
                            self.pos,
                            "bare carriage return `\\r` in multiline literal string",
                        ));
                    }
                }
                Some(_) => {
                    let ch_pos = self.pos;
                    let ch = self.next_char().expect("invariant: peek returned Some");
                    if is_disallowed_multiline_ctrl(ch) {
                        return Err(self.err(
                            ch_pos,
                            "disallowed control character in multiline literal string",
                        ));
                    }
                    out.push(ch);
                }
                None => break,
            }
        }
        Err(self.err(start, "unterminated TOML multiline literal string"))
    }

    fn parse_escape(&mut self, out: &mut String, allow_line_ending: bool) -> Result<(), TomlError> {
        let esc_pos = self.pos;
        match self.peek() {
            Some(b'b') => {
                self.pos += 1;
                out.push('\u{0008}');
            }
            Some(b't') => {
                self.pos += 1;
                out.push('\t');
            }
            Some(b'n') => {
                self.pos += 1;
                out.push('\n');
            }
            Some(b'f') => {
                self.pos += 1;
                out.push('\u{000C}');
            }
            Some(b'r') => {
                self.pos += 1;
                out.push('\r');
            }
            Some(b'e') => {
                self.pos += 1;
                out.push('\u{001B}');
            }
            Some(b'"') => {
                self.pos += 1;
                out.push('"');
            }
            Some(b'\\') => {
                self.pos += 1;
                out.push('\\');
            }
            Some(b'x') => {
                self.pos += 1;
                let ch = self.parse_hex_scalar(2, esc_pos)?;
                out.push(ch);
            }
            Some(b'u') => {
                self.pos += 1;
                let ch = self.parse_hex_scalar(4, esc_pos)?;
                out.push(ch);
            }
            Some(b'U') => {
                self.pos += 1;
                let ch = self.parse_hex_scalar(8, esc_pos)?;
                out.push(ch);
            }
            Some(b' ' | b'\t' | b'\n' | b'\r') if allow_line_ending => {
                self.skip_horiz_ws();
                if !self.consume_newline()? {
                    return Err(self.err(
                        esc_pos,
                        "invalid whitespace after `\\` in multiline basic string (expected newline)",
                    ));
                }
                loop {
                    self.skip_horiz_ws();
                    if !self.consume_newline()? {
                        break;
                    }
                }
            }
            _ => {
                return Err(self.err(esc_pos, "invalid escape sequence in TOML string"));
            }
        }
        Ok(())
    }

    fn parse_hex_scalar(&mut self, digits: usize, err_offset: usize) -> Result<char, TomlError> {
        if self.pos + digits > self.bytes.len() {
            return Err(self.err(err_offset, "incomplete Unicode/hex escape sequence"));
        }
        let slice = &self.src[self.pos..self.pos + digits];
        if !slice.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(self.err(err_offset, "non-hex digit in Unicode/hex escape sequence"));
        }
        self.pos += digits;
        let code = u32::from_str_radix(slice, 16)
            .map_err(|_| self.err(err_offset, "invalid Unicode scalar value"))?;
        char::from_u32(code).ok_or_else(|| self.err(err_offset, "invalid Unicode scalar value"))
    }

    fn parse_bare_scalar(&mut self) -> Result<TomlValue, TomlError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'#' | b',' | b']' | b'}') {
                break;
            }
            self.pos += 1;
        }
        // Support RFC 3339 / TOML space-separated datetime: `YYYY-MM-DD HH:MM...`
        if self.peek() == Some(b' ') && is_valid_toml_date(&self.src[start..self.pos]) {
            let after_space = self.pos + 1;
            if looks_like_time_prefix(self.bytes.get(after_space..).unwrap_or_default()) {
                self.pos = after_space;
                while let Some(b) = self.peek() {
                    if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'#' | b',' | b']' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
            }
        }

        let tok = &self.src[start..self.pos];
        if tok == "true" {
            return Ok(TomlValue::Bool(true));
        }
        if tok == "false" {
            return Ok(TomlValue::Bool(false));
        }
        if is_valid_toml_int(tok) {
            return Ok(TomlValue::Integer);
        }
        if is_valid_toml_float(tok) {
            return Ok(TomlValue::Float);
        }
        if is_valid_toml_datetime(tok) {
            return Ok(TomlValue::DateTime);
        }
        Err(self.err(start, format!("invalid TOML value `{tok}`")))
    }
}

// ---------------------------------------------------------------------------
// Lexical & scalar validators
// ---------------------------------------------------------------------------

fn line_col(src: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(src.len());
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|b| *b == b'\n').count() + 1;
    let last_nl = prefix.rfind('\n').map_or(0, |i| i + 1);
    let col = prefix[last_nl..].chars().count() + 1;
    (line, col)
}

const fn is_bare_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

const fn is_disallowed_comment_ctrl(ch: char) -> bool {
    let c = ch as u32;
    (c <= 0x08) || (c >= 0x0A && c <= 0x1F) || c == 0x7F
}

const fn is_disallowed_singleline_ctrl(ch: char) -> bool {
    let c = ch as u32;
    (c <= 0x08) || (c >= 0x0A && c <= 0x1F) || c == 0x7F
}

const fn is_disallowed_multiline_ctrl(ch: char) -> bool {
    let c = ch as u32;
    (c <= 0x08) || c == 0x0B || c == 0x0C || (c >= 0x0E && c <= 0x1F) || c == 0x7F
}

fn valid_underscore_digits(s: &str, pred: fn(u8) -> bool) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !pred(bytes[0]) || !pred(bytes[bytes.len() - 1]) {
        return false;
    }
    let mut prev_underscore = false;
    for &b in bytes {
        if b == b'_' {
            if prev_underscore {
                return false;
            }
            prev_underscore = true;
        } else if pred(b) {
            prev_underscore = false;
        } else {
            return false;
        }
    }
    true
}

fn valid_dec_int_unsigned(s: &str) -> bool {
    if s == "0" {
        return true;
    }
    let bytes = s.as_bytes();
    if bytes.is_empty() || !matches!(bytes[0], b'1'..=b'9') {
        return false;
    }
    valid_underscore_digits(s, |b| b.is_ascii_digit())
}

fn is_valid_toml_int(tok: &str) -> bool {
    if let Some(hex) = tok.strip_prefix("0x") {
        return valid_underscore_digits(hex, |b| b.is_ascii_hexdigit());
    }
    if let Some(oct) = tok.strip_prefix("0o") {
        return valid_underscore_digits(oct, |b| matches!(b, b'0'..=b'7'));
    }
    if let Some(bin) = tok.strip_prefix("0b") {
        return valid_underscore_digits(bin, |b| matches!(b, b'0' | b'1'));
    }
    let unsigned = tok
        .strip_prefix('+')
        .or_else(|| tok.strip_prefix('-'))
        .unwrap_or(tok);
    valid_dec_int_unsigned(unsigned)
}

fn is_valid_toml_float(tok: &str) -> bool {
    let unsigned = tok
        .strip_prefix('+')
        .or_else(|| tok.strip_prefix('-'))
        .unwrap_or(tok);
    if matches!(unsigned, "inf" | "nan") {
        return true;
    }

    let (mantissa, exp) = match unsigned.find(['e', 'E']) {
        Some(idx) => (&unsigned[..idx], Some(&unsigned[idx + 1..])),
        None => (unsigned, None),
    };

    let (int_part, frac_part) = match mantissa.find('.') {
        Some(idx) => (&mantissa[..idx], Some(&mantissa[idx + 1..])),
        None => (mantissa, None),
    };

    if frac_part.is_none() && exp.is_none() {
        return false;
    }
    if !valid_dec_int_unsigned(int_part) {
        return false;
    }
    if let Some(frac) = frac_part {
        if !valid_underscore_digits(frac, |b| b.is_ascii_digit()) {
            return false;
        }
    }
    if let Some(e) = exp {
        let e_digits = e
            .strip_prefix('+')
            .or_else(|| e.strip_prefix('-'))
            .unwrap_or(e);
        if !valid_underscore_digits(e_digits, |b| b.is_ascii_digit()) {
            return false;
        }
    }
    true
}

fn looks_like_time_prefix(bytes: &[u8]) -> bool {
    bytes.len() >= 5
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2] == b':'
        && bytes[3].is_ascii_digit()
        && bytes[4].is_ascii_digit()
}

fn parse_two_digits(bytes: &[u8]) -> Option<u8> {
    if bytes.len() == 2 && bytes[0].is_ascii_digit() && bytes[1].is_ascii_digit() {
        Some((bytes[0] - b'0') * 10 + (bytes[1] - b'0'))
    } else {
        None
    }
}

fn is_valid_toml_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    if !b[0..4].iter().all(u8::is_ascii_digit) {
        return false;
    }
    let Some(month) = parse_two_digits(&b[5..7]) else {
        return false;
    };
    let Some(day) = parse_two_digits(&b[8..10]) else {
        return false;
    };
    (1..=12).contains(&month) && (1..=31).contains(&day)
}

fn is_valid_toml_time(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 5 || b[2] != b':' {
        return false;
    }
    let Some(hour) = parse_two_digits(&b[0..2]) else {
        return false;
    };
    let Some(min) = parse_two_digits(&b[3..5]) else {
        return false;
    };
    if hour > 23 || min > 59 {
        return false;
    }
    let rest = &b[5..];
    if rest.is_empty() {
        return true; // TOML 1.1 optional seconds
    }
    if rest.len() < 3 || rest[0] != b':' {
        return false;
    }
    let Some(sec) = parse_two_digits(&rest[1..3]) else {
        return false;
    };
    if sec > 60 {
        return false;
    }
    let frac = &rest[3..];
    if frac.is_empty() {
        return true;
    }
    frac.len() >= 2 && frac[0] == b'.' && frac[1..].iter().all(u8::is_ascii_digit)
}

fn is_valid_toml_datetime(tok: &str) -> bool {
    if is_valid_toml_date(tok) || is_valid_toml_time(tok) {
        return true;
    }
    let b = tok.as_bytes();
    if b.len() < 16 || !is_valid_toml_date(&tok[..10]) {
        return false;
    }
    if !matches!(b[10], b'T' | b't' | b' ') {
        return false;
    }
    let time_and_tz = &tok[11..];
    if let Some(time) = time_and_tz
        .strip_suffix('Z')
        .or_else(|| time_and_tz.strip_suffix('z'))
    {
        return is_valid_toml_time(time);
    }
    if time_and_tz.len() >= 11 {
        let tz_start = time_and_tz.len() - 6;
        let tz = &time_and_tz.as_bytes()[tz_start..];
        if matches!(tz[0], b'+' | b'-') && tz[3] == b':' {
            let valid_off = parse_two_digits(&tz[1..3]).is_some_and(|h| h <= 23)
                && parse_two_digits(&tz[4..6]).is_some_and(|m| m <= 59);
            if valid_off {
                return is_valid_toml_time(&time_and_tz[..tz_start]);
            }
        }
    }
    is_valid_toml_time(time_and_tz)
}
