//! Resilient recursive-descent parser for TypeScript `.d.ts` files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::ast::{
    DtsFile, DtsItem, ExportKind, ImportBindings, ParamKind, TsClass, TsClassMember, TsConst,
    TsEnum, TsEnumMember, TsEnumValue, TsExportDirective, TsFunction, TsImport, TsInterface,
    TsInterfaceMember, TsLiteral, TsModule, TsNamedBinding, TsNamespace, TsParam, TsPrimitive,
    TsType, TsTypeAlias, TsTypeParam, TsTypeRef, TypePredicate,
};
use crate::lexer::{self, Span, Token, TokenKind};
use crate::BindgenError;

/// Phase 1 of the bindgen pipeline: a lexed and parsed single `.d.ts` file whose export
/// directives and relative imports have not yet been resolved.
///
/// Must be consumed into a [`crate::ResolvedDtsProgram`] via [`ParsedDtsFile::resolve_single`]
/// (or merged as part of a multi-file graph via [`crate::ResolvedDtsProgram::load_file`]) before
/// indexing and Rust code generation.
///
/// ```compile_fail
/// use mires_bindgen::{BindgenOptions, ParsedDtsFile};
///
/// let parsed = ParsedDtsFile::parse_str("export function hi(): void;").unwrap();
/// // Cannot skip resolution and index/emit directly from an unresolved `ParsedDtsFile`:
/// let _ = parsed.index(&BindgenOptions::default());
/// ```
#[derive(Clone, Debug)]
pub struct ParsedDtsFile {
    file: DtsFile,
}

impl ParsedDtsFile {
    /// Lexes and parses a single TypeScript `.d.ts` source string.
    pub fn parse_str(dts_source: &str) -> Result<Self, BindgenError> {
        let (tokens, references) = lexer::lex_with_directives(dts_source)?;
        let file = parse_with_directives(tokens, references)?;
        Ok(Self { file })
    }

    /// Non-fatal diagnostics collected during parsing.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.file.warnings
    }

    pub(crate) fn push_decl_warnings(
        &mut self,
        warnings: impl IntoIterator<Item = (Option<String>, String)>,
    ) {
        for (owner, msg) in warnings {
            self.file.warnings.push(msg.clone());
            self.file.decl_warnings.push((owner, msg));
        }
    }

    pub(crate) fn into_inner(self) -> DtsFile {
        self.file
    }
}

/// Parse error produced when a `.d.ts` declaration is structurally unrecoverable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "parse error at {}: {}", self.span, self.message)
    }
}

/// Parses a lexed `.d.ts` token stream together with any triple-slash reference paths.
pub fn parse_with_directives(
    tokens: Vec<Token>,
    references: Vec<String>,
) -> Result<DtsFile, ParseError> {
    let mut parser = Parser::new(tokens);
    let mut items = parser.parse_items(ItemScope::FileTop)?;
    normalize_react_import_aliases(&parser.imports, &mut items);
    let warnings = parser
        .decl_warnings
        .iter()
        .map(|(_, m)| m.clone())
        .collect();
    Ok(DtsFile {
        items,
        imports: parser.imports,
        exports: parser.exports,
        references,
        warnings,
        decl_warnings: parser.decl_warnings,
    })
}

/// Whether we are parsing top-level items in a file or declarations nested inside `{ ... }`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ItemScope {
    /// Top level of a `.d.ts` file: stops at EOF and records `import`/`export` directives.
    FileTop,
    /// Inside `declare global { ... }` or `declare module "..." { ... }`: tags each child
    /// declaration's parser warnings with its own name.
    AmbientBlock,
    /// Inside `namespace ... { ... }`: warnings roll up to the enclosing namespace declaration.
    NamespaceBlock,
}

impl ItemScope {
    const fn stops_at_rbrace(self) -> bool {
        matches!(self, Self::AmbientBlock | Self::NamespaceBlock)
    }

    const fn records_directives(self) -> bool {
        matches!(self, Self::FileTop)
    }

    const fn tags_decl_warnings(self) -> bool {
        matches!(self, Self::FileTop | Self::AmbientBlock)
    }
}

/// Whether `T extends U ? X : Y` conditional types are permitted at the current parse position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConditionalMode {
    Allowed,
    Disallowed,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum DeclExport {
    #[default]
    Local,
    Exported,
    Default {
        has_export: bool,
    },
}

impl DeclExport {
    fn mark_exported(&mut self) {
        *self = match *self {
            Self::Local => Self::Exported,
            Self::Exported => Self::Exported,
            Self::Default { .. } => Self::Default { has_export: true },
        };
    }

    fn mark_default(&mut self) {
        *self = match *self {
            Self::Local => Self::Default { has_export: false },
            Self::Exported => Self::Default { has_export: true },
            Self::Default { has_export } => Self::Default { has_export },
        };
    }

    const fn is_default(self) -> bool {
        matches!(self, Self::Default { .. })
    }
}

#[derive(Default)]
struct DeclModifiers {
    export: DeclExport,
    is_abstract: bool,
}

impl DeclModifiers {
    fn export_kind(&self) -> ExportKind {
        match self.export {
            DeclExport::Default { .. } => ExportKind::Default,
            DeclExport::Exported => ExportKind::Named { alias: None },
            DeclExport::Local => ExportKind::Local,
        }
    }

    fn type_export_kind(&self) -> ExportKind {
        match self.export {
            DeclExport::Exported | DeclExport::Default { has_export: true } => {
                ExportKind::Named { alias: None }
            }
            DeclExport::Local | DeclExport::Default { has_export: false } => ExportKind::Local,
        }
    }
}

struct ParsedIndexSignature {
    doc: Option<String>,
    key_name: String,
    key_type: TsType,
    value_type: TsType,
    readonly: bool,
}

struct ParsedSignature {
    type_params: Vec<TsTypeParam>,
    params: Vec<TsParam>,
    return_type: Option<TsType>,
}

#[derive(Default)]
struct MemberModifiers {
    is_private: bool,
    is_static: bool,
    is_readonly: bool,
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    imports: Vec<TsImport>,
    exports: Vec<TsExportDirective>,
    decl_warnings: Vec<(Option<String>, String)>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            imports: Vec::new(),
            exports: Vec::new(),
            decl_warnings: Vec::new(),
        }
    }

    fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("token stream ends with Eof"))
    }

    fn peek(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("token stream ends with Eof"))
    }

    fn at_eof(&self) -> bool {
        matches!(self.current().kind, TokenKind::Eof)
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.current().kind == kind
    }

    fn is_ident(&self, expected: &str) -> bool {
        matches!(&self.current().kind, TokenKind::Ident(s) if s == expected)
    }

    fn peek_is_ident(&self, offset: usize, expected: &str) -> bool {
        matches!(&self.peek(offset).kind, TokenKind::Ident(s) if s == expected)
    }

    fn bump(&mut self) -> Token {
        let tok = self.current().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_ident(&mut self, expected: &str) -> bool {
        if self.is_ident(expected) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Token, ParseError> {
        if self.at(expected) {
            Ok(self.bump())
        } else {
            let tok = self.current();
            Err(ParseError {
                message: format!(
                    "expected {}, found {}",
                    expected.describe(),
                    tok.kind.describe()
                ),
                span: tok.span,
            })
        }
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match &self.current().kind {
            TokenKind::Ident(name) => {
                let name = name.clone();
                self.bump();
                Ok(name)
            }
            other => Err(ParseError {
                message: format!("expected identifier, found {}", other.describe()),
                span: self.current().span,
            }),
        }
    }

    fn warn(&mut self, span: Span, msg: impl Into<String>) {
        self.decl_warnings.push((
            None,
            format!("line {}:{}: {}", span.line, span.column, msg.into()),
        ));
    }

    fn parse_items(&mut self, scope: ItemScope) -> Result<Vec<DtsItem>, ParseError> {
        let mut items = Vec::new();
        while !self.at_eof() {
            if scope.stops_at_rbrace() && self.at(&TokenKind::RBrace) {
                break;
            }
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            let start_pos = self.pos;
            let warn_start = self.decl_warnings.len();
            if let Some(parsed) = self.parse_top_item(scope)? {
                if scope.tags_decl_warnings() {
                    if let Some(owner) = parsed.first().and_then(DtsItem::name).map(str::to_owned) {
                        for (slot, _) in &mut self.decl_warnings[warn_start..] {
                            if slot.is_none() {
                                *slot = Some(owner.clone());
                            }
                        }
                    }
                }
                items.extend(parsed);
            }
            if self.pos == start_pos {
                let tok = self.bump();
                self.warn(
                    tok.span,
                    format!("skipped unexpected top-level token {}", tok.kind.describe()),
                );
            }
        }
        Ok(items)
    }

    fn parse_top_item(&mut self, scope: ItemScope) -> Result<Option<Vec<DtsItem>>, ParseError> {
        let doc = self.current().doc.clone();

        // Capture top-level `import ...` statements cleanly.
        if self.is_ident("import") {
            if let Some(imp) = self.parse_import_statement() {
                if scope.records_directives() {
                    self.imports.push(imp);
                }
            }
            return Ok(None);
        }

        // Capture non-declaration `export` directives (`export { ... }`, `export * ...`,
        // `export = Foo`, `export as namespace Foo`, `export type { ... }`).
        if self.is_ident("export") && self.is_reexport_or_export_directive() {
            if let Some(exp) = self.parse_export_directive() {
                if scope.records_directives() {
                    self.exports.push(exp);
                }
            }
            return Ok(None);
        }

        let mods = self.parse_decl_modifiers();

        if mods.export.is_default() && !self.starts_declaration_keyword() {
            // `export default SomeIdentifier;`
            if let TokenKind::Ident(name) = &self.current().kind {
                if matches!(
                    self.peek(1).kind,
                    TokenKind::Semi | TokenKind::Eof | TokenKind::RBrace
                ) {
                    let name = name.clone();
                    self.bump();
                    let _ = self.eat(&TokenKind::Semi);
                    if scope.records_directives() {
                        self.exports.push(TsExportDirective::DefaultIdent(name));
                    }
                    return Ok(None);
                }
            }
            self.skip_statement();
            return Ok(None);
        }

        self.parse_declaration_after_modifiers(doc, &mods)
    }

    fn parse_decl_modifiers(&mut self) -> DeclModifiers {
        let mut mods = DeclModifiers::default();
        loop {
            if self.eat_ident("export") {
                mods.export.mark_exported();
            } else if self.eat_ident("declare") || self.eat_ident("async") {
                continue;
            } else if self.eat_ident("default") {
                mods.export.mark_default();
            } else if self.eat_ident("abstract") {
                mods.is_abstract = true;
            } else {
                break;
            }
        }
        mods
    }

    fn parse_declaration_after_modifiers(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<Option<Vec<DtsItem>>, ParseError> {
        if self.is_ident("function") {
            let func = self.parse_function(doc, mods)?;
            return Ok(Some(vec![DtsItem::Function(func)]));
        }
        if self.is_ident("const") && self.peek_is_ident(1, "enum") {
            self.bump(); // const
            let ts_enum = self.parse_enum(doc, mods)?;
            return Ok(Some(vec![DtsItem::Enum(ts_enum)]));
        }
        if self.is_ident("const") || self.is_ident("let") || self.is_ident("var") {
            let consts = self.parse_var_decl(doc, mods)?;
            return Ok(Some(consts.into_iter().map(DtsItem::Const).collect()));
        }
        if self.is_ident("class") {
            let cls = self.parse_class(doc, mods)?;
            return Ok(Some(vec![DtsItem::Class(cls)]));
        }
        if self.is_ident("interface") {
            let iface = self.parse_interface(doc, mods)?;
            return Ok(Some(vec![DtsItem::Interface(iface)]));
        }
        if self.is_ident("type") {
            let alias = self.parse_type_alias(doc, mods)?;
            return Ok(Some(vec![DtsItem::TypeAlias(alias)]));
        }
        if self.is_ident("enum") {
            let ts_enum = self.parse_enum(doc, mods)?;
            return Ok(Some(vec![DtsItem::Enum(ts_enum)]));
        }
        if self.is_ident("namespace") || self.is_ident("module") {
            return self.parse_namespace_or_module(doc, mods);
        }
        if self.is_ident("global") && self.peek(1).kind == TokenKind::LBrace {
            self.bump(); // global
            self.expect(&TokenKind::LBrace)?;
            let inner = self.parse_items(ItemScope::AmbientBlock)?;
            self.expect(&TokenKind::RBrace)?;
            return Ok(Some(vec![DtsItem::Global(inner)]));
        }

        let span = self.current().span;
        let desc = self.current().kind.describe();
        self.warn(
            span,
            format!("skipped unsupported statement starting with {desc}"),
        );
        self.skip_statement();
        Ok(None)
    }

    fn parse_import_statement(&mut self) -> Option<TsImport> {
        self.bump(); // `import`

        // Side-effect import: `import "./side-effect";`
        if let TokenKind::StringLit(spec) = &self.current().kind {
            let specifier = spec.clone();
            self.bump();
            self.skip_import_attributes_and_semi();
            return Some(TsImport::SideEffect { specifier });
        }

        // `import [type] ...` (careful: `import type from "./mod"` has `type` as default ident!)
        let is_type = self.is_ident("type")
            && !self.peek_is_ident(1, "from")
            && !matches!(self.peek(1).kind, TokenKind::Comma | TokenKind::Eq);
        if is_type {
            self.bump();
        }

        // `import Foo = require("./spec");` or `import Foo = A.B;`
        if matches!(self.current().kind, TokenKind::Ident(_)) && self.peek(1).kind == TokenKind::Eq
        {
            return self.parse_import_equals_require();
        }

        let bindings = self.parse_import_bindings_clause()?;
        let specifier = self.parse_from_specifier()?;
        Some(TsImport::Clause {
            specifier,
            is_type,
            bindings,
        })
    }

    fn parse_import_equals_require(&mut self) -> Option<TsImport> {
        let alias = self.expect_ident().ok()?;
        self.bump(); // `=`
        if self.eat_ident("require") && self.eat(&TokenKind::LParen) {
            let spec = match &self.current().kind {
                TokenKind::StringLit(s) => {
                    let s = s.clone();
                    self.bump();
                    Some(s)
                }
                _ => None,
            };
            let _ = self.eat(&TokenKind::RParen);
            let _ = self.eat(&TokenKind::Semi);
            return spec.map(|specifier| TsImport::EqualsRequire { alias, specifier });
        }
        self.skip_statement();
        None
    }

    fn parse_import_bindings_clause(&mut self) -> Option<ImportBindings> {
        if self.eat(&TokenKind::Star) {
            if self.eat_ident("as") {
                if let Ok(ns) = self.expect_ident() {
                    return Some(ImportBindings::Namespace(ns));
                }
            }
            self.skip_statement();
            return None;
        }
        if self.at(&TokenKind::LBrace) {
            return Some(ImportBindings::Named(self.parse_named_bindings()));
        }
        if matches!(self.current().kind, TokenKind::Ident(_)) {
            let default = self.expect_ident().ok()?;
            if self.eat(&TokenKind::Comma) {
                if self.eat(&TokenKind::Star) {
                    if self.eat_ident("as") {
                        if let Ok(namespace) = self.expect_ident() {
                            return Some(ImportBindings::DefaultAndNamespace {
                                default,
                                namespace,
                            });
                        }
                    }
                } else if self.at(&TokenKind::LBrace) {
                    return Some(ImportBindings::DefaultAndNamed {
                        default,
                        named: self.parse_named_bindings(),
                    });
                }
            }
            return Some(ImportBindings::Default(default));
        }
        self.skip_statement();
        None
    }

    /// Consumes `from "<specifier>" [with/assert { ... }] [;]` or skips the rest of the statement.
    fn parse_from_specifier(&mut self) -> Option<String> {
        if !self.eat_ident("from") {
            self.skip_statement();
            return None;
        }
        let specifier = match &self.current().kind {
            TokenKind::StringLit(s) => {
                let s = s.clone();
                self.bump();
                s
            }
            _ => {
                self.skip_statement();
                return None;
            }
        };
        self.skip_import_attributes_and_semi();
        Some(specifier)
    }

    fn parse_export_directive(&mut self) -> Option<TsExportDirective> {
        self.bump(); // `export`

        // `export = Foo;`
        if self.eat(&TokenKind::Eq) {
            let ident = self.expect_ident().ok();
            // Skip any trailing `.Bar` path or semicolon.
            while self.eat(&TokenKind::Dot) {
                let _ = self.expect_ident();
            }
            let _ = self.eat(&TokenKind::Semi);
            return ident.map(TsExportDirective::ExportEquals);
        }

        // `export as namespace Ns;`
        if self.is_ident("as") && self.peek_is_ident(1, "namespace") {
            self.bump(); // `as`
            self.bump(); // `namespace`
            let ns = self.expect_ident().ok();
            let _ = self.eat(&TokenKind::Semi);
            return ns.map(TsExportDirective::AsNamespace);
        }

        let is_type = self.is_ident("type")
            && matches!(self.peek(1).kind, TokenKind::LBrace | TokenKind::Star);
        if is_type {
            self.bump();
        }

        // `export [type] * [as Ns] from "./spec";`
        if self.eat(&TokenKind::Star) {
            let alias = if self.eat_ident("as") {
                self.expect_ident().ok()
            } else {
                None
            };
            let specifier = self.parse_from_specifier()?;
            return Some(match alias {
                Some(alias) => TsExportDirective::NamespaceFrom {
                    alias,
                    specifier,
                    is_type,
                },
                None => TsExportDirective::StarFrom { specifier, is_type },
            });
        }

        // `export [type] { A, B as C } [from "./spec"];`
        if self.at(&TokenKind::LBrace) {
            let bindings = self.parse_named_bindings();
            if self.is_ident("from") {
                let specifier = self.parse_from_specifier()?;
                return Some(TsExportDirective::NamedFrom {
                    specifier,
                    is_type,
                    bindings,
                });
            }
            let _ = self.eat(&TokenKind::Semi);
            return Some(TsExportDirective::LocalNamed { is_type, bindings });
        }

        self.skip_statement();
        None
    }

    fn parse_named_bindings(&mut self) -> Vec<TsNamedBinding> {
        let mut out = Vec::new();
        if !self.eat(&TokenKind::LBrace) {
            return out;
        }
        while !self.at_eof() && !self.at(&TokenKind::RBrace) {
            if self.eat(&TokenKind::Comma) {
                continue;
            }
            // Handle TS 4.5+ inline `type` modifier (`{ type Foo, type Bar as Baz }`), while still
            // allowing an identifier literally named `type` (`{ type, type as T }`).
            let item_is_type = self.is_ident("type")
                && matches!(
                    self.peek(1).kind,
                    TokenKind::Ident(_) | TokenKind::StringLit(_)
                )
                && !self.peek_is_ident(1, "as");
            if item_is_type {
                self.bump();
            }

            let Some(source_name) = self.parse_binding_name() else {
                self.bump();
                continue;
            };
            let alias = if self.eat_ident("as") {
                self.parse_binding_name()
                    .unwrap_or_else(|| source_name.clone())
            } else {
                source_name.clone()
            };
            out.push(TsNamedBinding {
                source_name,
                alias,
                is_type: item_is_type,
            });
            let _ = self.eat(&TokenKind::Comma);
        }
        let _ = self.eat(&TokenKind::RBrace);
        out
    }

    fn parse_binding_name(&mut self) -> Option<String> {
        match &self.current().kind {
            TokenKind::Ident(s) | TokenKind::StringLit(s) => {
                let s = s.clone();
                self.bump();
                Some(s)
            }
            _ => None,
        }
    }

    fn skip_import_attributes_and_semi(&mut self) {
        if (self.is_ident("with") || self.is_ident("assert"))
            && self.peek(1).kind == TokenKind::LBrace
        {
            self.bump();
            self.skip_balanced(&TokenKind::LBrace, &TokenKind::RBrace);
        }
        let _ = self.eat(&TokenKind::Semi);
    }

    fn is_reexport_or_export_directive(&self) -> bool {
        match &self.peek(1).kind {
            TokenKind::LBrace | TokenKind::Star | TokenKind::Eq => true,
            TokenKind::Ident(word) if word == "as" => self.peek_is_ident(2, "namespace"),
            TokenKind::Ident(word) if word == "type" => {
                matches!(self.peek(2).kind, TokenKind::LBrace | TokenKind::Star)
            }
            _ => false,
        }
    }

    fn starts_declaration_keyword(&self) -> bool {
        matches!(
            &self.current().kind,
            TokenKind::Ident(w)
                if matches!(
                    w.as_str(),
                    "function"
                        | "class"
                        | "interface"
                        | "type"
                        | "const"
                        | "let"
                        | "var"
                        | "enum"
                        | "namespace"
                        | "module"
                        | "global"
                )
        )
    }

    fn parse_function(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<TsFunction, ParseError> {
        self.bump(); // `function`
        let name = if matches!(self.current().kind, TokenKind::Ident(_)) {
            self.expect_ident()?
        } else if mods.export.is_default() {
            "default".to_owned()
        } else {
            return Err(ParseError {
                message: "expected function name".to_owned(),
                span: self.current().span,
            });
        };

        let type_params = self.parse_optional_type_params()?;
        let params = self.parse_params()?;
        let return_type = if self.eat(&TokenKind::Colon) {
            Some(self.parse_return_type()?)
        } else {
            None
        };
        self.eat_optional_body_or_semi();

        Ok(TsFunction {
            doc,
            name,
            export: mods.export_kind(),
            type_params,
            params,
            return_type,
        })
    }

    fn parse_var_decl(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<Vec<TsConst>, ParseError> {
        let kw = self.expect_ident()?;
        let mutable = kw != "const";
        let mut results = Vec::new();
        let mut first_doc = doc;

        loop {
            let name = self.expect_ident()?;
            let _ = self.eat(&TokenKind::Bang);
            let explicit_ty = if self.eat(&TokenKind::Colon) {
                Some(self.parse_type()?)
            } else {
                None
            };
            let inferred_ty = if self.eat(&TokenKind::Eq) {
                self.skip_initializer_and_infer()
            } else {
                None
            };
            let ty = explicit_ty
                .or(inferred_ty)
                .unwrap_or(TsType::Primitive(TsPrimitive::Any));

            results.push(TsConst {
                doc: first_doc.take(),
                name,
                export: mods.export_kind(),
                ty,
                mutable,
            });

            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let _ = self.eat(&TokenKind::Semi);
        Ok(results)
    }

    fn parse_class(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<TsClass, ParseError> {
        self.bump(); // `class`
        let name = if matches!(self.current().kind, TokenKind::Ident(_)) {
            self.expect_ident()?
        } else if mods.export.is_default() {
            "default".to_owned()
        } else {
            return Err(ParseError {
                message: "expected class name".to_owned(),
                span: self.current().span,
            });
        };

        let type_params = self.parse_optional_type_params()?;
        let extends = if self.eat_ident("extends") {
            Some(self.parse_heritage_type_ref()?)
        } else {
            None
        };
        let mut implements = Vec::new();
        if self.eat_ident("implements") {
            loop {
                implements.push(self.parse_heritage_type_ref()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        self.expect(&TokenKind::LBrace)?;
        let members = self.parse_class_members()?;
        self.expect(&TokenKind::RBrace)?;
        let _ = self.eat(&TokenKind::Semi);

        Ok(TsClass {
            doc,
            name,
            export: mods.export_kind(),
            type_params,
            extends,
            implements,
            is_abstract: mods.is_abstract,
            members,
        })
    }

    fn parse_heritage_type_ref(&mut self) -> Result<TsTypeRef, ParseError> {
        if self.is_ident("import") && self.peek(1).kind == TokenKind::LParen {
            if let Some(react_ref) = self.parse_import_type_ref()? {
                return Ok(react_ref);
            }
            return Ok(TsTypeRef {
                path: vec!["JsValue".to_owned()],
                type_args: Vec::new(),
            });
        }
        let mut path = vec![self.expect_ident()?];
        while self.eat(&TokenKind::Dot) {
            path.push(self.expect_ident()?);
        }
        let type_args = self.parse_optional_type_args()?;
        Ok(TsTypeRef { path, type_args })
    }

    fn parse_class_members(&mut self) -> Result<Vec<TsClassMember>, ParseError> {
        let mut members = Vec::new();
        while !self.at_eof() && !self.at(&TokenKind::RBrace) {
            if self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma) {
                continue;
            }
            let start_pos = self.pos;
            if let Some(member) = self.parse_class_member()? {
                members.push(member);
            }
            if self.pos == start_pos {
                let tok = self.bump();
                self.warn(
                    tok.span,
                    format!(
                        "skipped unexpected class member token {}",
                        tok.kind.describe()
                    ),
                );
            }
        }
        Ok(members)
    }

    fn parse_class_member(&mut self) -> Result<Option<TsClassMember>, ParseError> {
        let doc = self.current().doc.clone();
        let mods = self.parse_member_modifiers();

        // Skip ES `#private` fields/methods.
        if self.eat(&TokenKind::Hash) {
            let _ = self.parse_property_key();
            self.skip_member_tail();
            return Ok(None);
        }

        if self.at(&TokenKind::LBracket) {
            return self.parse_class_bracket_member(doc, &mods);
        }

        if self.is_ident("constructor")
            && matches!(self.peek(1).kind, TokenKind::LParen | TokenKind::Lt)
        {
            self.bump();
            let _ = self.parse_optional_type_params()?;
            let params = self.parse_params()?;
            self.eat_optional_body_or_semi();
            return Ok((!mods.is_private).then_some(TsClassMember::Constructor { doc, params }));
        }

        if self.is_ident("get") && self.is_accessor_follow(1) {
            return self.parse_class_getter(doc, &mods);
        }

        if self.is_ident("set") && self.is_accessor_follow(1) {
            return self.parse_class_setter(doc, &mods);
        }

        self.parse_class_named_member(doc, &mods)
    }

    fn parse_class_bracket_member(
        &mut self,
        doc: Option<String>,
        mods: &MemberModifiers,
    ) -> Result<Option<TsClassMember>, ParseError> {
        if self.is_index_signature_start() {
            let sig = self.parse_index_signature(doc, mods.is_readonly)?;
            return Ok((!mods.is_private).then_some(TsClassMember::IndexSignature {
                doc: sig.doc,
                key_name: sig.key_name,
                key_type: sig.key_type,
                value_type: sig.value_type,
                readonly: sig.readonly,
            }));
        }
        let span = self.current().span;
        self.skip_balanced(&TokenKind::LBracket, &TokenKind::RBracket);
        self.skip_member_tail();
        if !mods.is_private {
            self.warn(span, "skipped computed class member key `[...]`");
        }
        Ok(None)
    }

    fn parse_class_getter(
        &mut self,
        doc: Option<String>,
        mods: &MemberModifiers,
    ) -> Result<Option<TsClassMember>, ParseError> {
        self.bump();
        let Some(name) = self.parse_property_key_or_skip_computed() else {
            self.skip_member_tail();
            return Ok(None);
        };
        let _ = self.parse_params()?;
        let ty = if self.eat(&TokenKind::Colon) {
            self.parse_type()?
        } else {
            TsType::Primitive(TsPrimitive::Any)
        };
        self.eat_optional_body_or_semi();
        Ok((!mods.is_private).then_some(TsClassMember::Getter {
            doc,
            name,
            ty,
            is_static: mods.is_static,
        }))
    }

    fn parse_class_setter(
        &mut self,
        doc: Option<String>,
        mods: &MemberModifiers,
    ) -> Result<Option<TsClassMember>, ParseError> {
        self.bump();
        let Some(name) = self.parse_property_key_or_skip_computed() else {
            self.skip_member_tail();
            return Ok(None);
        };
        let params = self.parse_params()?;
        self.eat_optional_body_or_semi();
        let param = params.into_iter().next().unwrap_or(TsParam {
            name: "value".to_owned(),
            ty: TsType::Primitive(TsPrimitive::Any),
            kind: ParamKind::Required,
        });
        Ok((!mods.is_private).then_some(TsClassMember::Setter {
            doc,
            name,
            param,
            is_static: mods.is_static,
        }))
    }

    fn parse_class_named_member(
        &mut self,
        doc: Option<String>,
        mods: &MemberModifiers,
    ) -> Result<Option<TsClassMember>, ParseError> {
        let Some(name) = self.parse_property_key() else {
            let span = self.current().span;
            self.warn(span, "skipped unrecognized class member");
            self.skip_statement();
            return Ok(None);
        };

        let optional = self.eat(&TokenKind::Question);
        let _ = self.eat(&TokenKind::Bang);

        if self.at(&TokenKind::Lt) || self.at(&TokenKind::LParen) {
            let sig = self.parse_signature_tail()?;
            self.eat_optional_body_or_semi();
            return Ok((!mods.is_private).then_some(TsClassMember::Method {
                doc,
                name,
                type_params: sig.type_params,
                params: sig.params,
                return_type: sig.return_type,
                is_static: mods.is_static,
            }));
        }

        let explicit_ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let inferred_ty = if self.eat(&TokenKind::Eq) {
            self.skip_initializer_and_infer()
        } else {
            None
        };
        let _ = self.eat(&TokenKind::Semi);

        let ty = explicit_ty
            .or(inferred_ty)
            .unwrap_or(TsType::Primitive(TsPrimitive::Any));
        Ok((!mods.is_private).then_some(TsClassMember::Property {
            doc,
            name,
            ty,
            optional,
            readonly: mods.is_readonly,
            is_static: mods.is_static,
        }))
    }

    fn parse_signature_tail(&mut self) -> Result<ParsedSignature, ParseError> {
        let type_params = self.parse_optional_type_params()?;
        let params = self.parse_params()?;
        let return_type = if self.eat(&TokenKind::Colon) {
            Some(self.parse_return_type()?)
        } else {
            None
        };
        Ok(ParsedSignature {
            type_params,
            params,
            return_type,
        })
    }

    fn parse_member_modifiers(&mut self) -> MemberModifiers {
        let mut mods = MemberModifiers::default();
        loop {
            let is_modifier_word = match &self.current().kind {
                TokenKind::Ident(word) => matches!(
                    word.as_str(),
                    "public"
                        | "private"
                        | "protected"
                        | "static"
                        | "readonly"
                        | "abstract"
                        | "override"
                        | "async"
                        | "declare"
                        | "accessor"
                ),
                _ => false,
            };
            if !is_modifier_word || !self.is_member_modifier_follow(1) {
                break;
            }
            let word = self.expect_ident().expect("checked Ident");
            match word.as_str() {
                "private" | "protected" => mods.is_private = true,
                "static" => mods.is_static = true,
                "readonly" => mods.is_readonly = true,
                _ => {}
            }
        }
        mods
    }

    /// True if token at `offset` can begin a member name (meaning the preceding keyword is a
    /// modifier rather than the member's own name).
    fn is_member_modifier_follow(&self, offset: usize) -> bool {
        matches!(
            self.peek(offset).kind,
            TokenKind::Ident(_)
                | TokenKind::StringLit(_)
                | TokenKind::NumberLit(_)
                | TokenKind::LBracket
                | TokenKind::Hash
        )
    }

    fn is_accessor_follow(&self, offset: usize) -> bool {
        matches!(
            self.peek(offset).kind,
            TokenKind::Ident(_)
                | TokenKind::StringLit(_)
                | TokenKind::NumberLit(_)
                | TokenKind::LBracket
        )
    }

    fn is_index_signature_start(&self) -> bool {
        self.at(&TokenKind::LBracket)
            && matches!(self.peek(1).kind, TokenKind::Ident(_))
            && self.peek(2).kind == TokenKind::Colon
    }

    fn is_mapped_type_start(&self) -> bool {
        let mut idx = 0;
        if matches!(self.peek(idx).kind, TokenKind::Plus | TokenKind::Minus) {
            idx += 1;
        }
        if self.peek_is_ident(idx, "readonly") {
            idx += 1;
        }
        self.peek(idx).kind == TokenKind::LBracket
            && matches!(self.peek(idx + 1).kind, TokenKind::Ident(_))
            && self.peek_is_ident(idx + 2, "in")
    }

    fn parse_index_signature(
        &mut self,
        doc: Option<String>,
        readonly: bool,
    ) -> Result<ParsedIndexSignature, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let key_name = self.expect_ident()?;
        self.expect(&TokenKind::Colon)?;
        let key_type = self.parse_type()?;
        self.expect(&TokenKind::RBracket)?;
        let value_type = if self.eat(&TokenKind::Colon) {
            self.parse_type()?
        } else {
            TsType::Primitive(TsPrimitive::Any)
        };
        let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
        Ok(ParsedIndexSignature {
            doc,
            key_name,
            key_type,
            value_type,
            readonly,
        })
    }

    fn parse_interface(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<TsInterface, ParseError> {
        self.bump(); // `interface`
        let name = self.expect_ident()?;
        let type_params = self.parse_optional_type_params()?;
        let mut extends = Vec::new();
        if self.eat_ident("extends") {
            loop {
                extends.push(self.parse_heritage_type_ref()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::LBrace)?;
        let members = self.parse_interface_members()?;
        self.expect(&TokenKind::RBrace)?;
        let _ = self.eat(&TokenKind::Semi);

        Ok(TsInterface {
            doc,
            name,
            export: mods.type_export_kind(),
            type_params,
            extends,
            members,
        })
    }

    fn parse_interface_members(&mut self) -> Result<Vec<TsInterfaceMember>, ParseError> {
        let mut members = Vec::new();
        while !self.at_eof() && !self.at(&TokenKind::RBrace) {
            if self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma) {
                continue;
            }
            let start_pos = self.pos;
            if let Some(member) = self.parse_interface_member()? {
                members.push(member);
            }
            if self.pos == start_pos {
                let tok = self.bump();
                self.warn(
                    tok.span,
                    format!(
                        "skipped unexpected interface member token {}",
                        tok.kind.describe()
                    ),
                );
            }
        }
        Ok(members)
    }

    fn parse_interface_member(&mut self) -> Result<Option<TsInterfaceMember>, ParseError> {
        let doc = self.current().doc.clone();
        let readonly = self.is_ident("readonly") && self.is_member_modifier_follow(1);
        if readonly {
            self.bump();
        }

        // Call signature: `<T>(...): Ret` or `(...): Ret`.
        if self.at(&TokenKind::Lt) || self.at(&TokenKind::LParen) {
            let sig = self.parse_signature_tail()?;
            let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
            return Ok(Some(TsInterfaceMember::CallSignature {
                type_params: sig.type_params,
                params: sig.params,
                return_type: sig.return_type,
            }));
        }

        // Construct signature: `new <T>(...): Ret` or `new (...): Ret`.
        if self.is_ident("new") && matches!(self.peek(1).kind, TokenKind::LParen | TokenKind::Lt) {
            self.bump();
            let sig = self.parse_signature_tail()?;
            let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
            return Ok(Some(TsInterfaceMember::ConstructSignature {
                type_params: sig.type_params,
                params: sig.params,
                return_type: sig.return_type,
            }));
        }

        if self.at(&TokenKind::LBracket) {
            return self.parse_interface_bracket_member(doc, readonly);
        }

        if (self.is_ident("get") || self.is_ident("set")) && self.is_accessor_follow(1) {
            return self.parse_interface_accessor(doc);
        }

        self.parse_interface_named_member(doc, readonly)
    }

    fn parse_interface_bracket_member(
        &mut self,
        doc: Option<String>,
        readonly: bool,
    ) -> Result<Option<TsInterfaceMember>, ParseError> {
        if self.is_index_signature_start() {
            let sig = self.parse_index_signature(doc, readonly)?;
            return Ok(Some(TsInterfaceMember::IndexSignature {
                doc: sig.doc,
                key_name: sig.key_name,
                key_type: sig.key_type,
                value_type: sig.value_type,
                readonly: sig.readonly,
            }));
        }
        let span = self.current().span;
        self.skip_balanced(&TokenKind::LBracket, &TokenKind::RBracket);
        self.skip_member_tail();
        self.warn(span, "skipped computed interface member key `[...]`");
        Ok(None)
    }

    fn parse_interface_accessor(
        &mut self,
        doc: Option<String>,
    ) -> Result<Option<TsInterfaceMember>, ParseError> {
        if self.eat_ident("get") {
            let Some(name) = self.parse_property_key_or_skip_computed() else {
                self.skip_member_tail();
                return Ok(None);
            };
            let _ = self.parse_params()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type()?
            } else {
                TsType::Primitive(TsPrimitive::Any)
            };
            let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
            return Ok(Some(TsInterfaceMember::Property {
                doc,
                name,
                ty,
                optional: false,
                readonly: true,
            }));
        }
        self.bump(); // `set`
        let _ = self.parse_property_key_or_skip_computed();
        let _ = self.parse_params()?;
        let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
        Ok(None)
    }

    fn parse_interface_named_member(
        &mut self,
        doc: Option<String>,
        readonly: bool,
    ) -> Result<Option<TsInterfaceMember>, ParseError> {
        let Some(name) = self.parse_property_key() else {
            let span = self.current().span;
            self.warn(span, "skipped unrecognized interface member");
            self.skip_member_tail();
            return Ok(None);
        };

        let optional = self.eat(&TokenKind::Question);

        if self.at(&TokenKind::Lt) || self.at(&TokenKind::LParen) {
            let sig = self.parse_signature_tail()?;
            let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
            return Ok(Some(TsInterfaceMember::Method {
                doc,
                name,
                type_params: sig.type_params,
                params: sig.params,
                return_type: sig.return_type,
                optional,
            }));
        }

        let ty = if self.eat(&TokenKind::Colon) {
            self.parse_type()?
        } else {
            TsType::Primitive(TsPrimitive::Any)
        };
        let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
        Ok(Some(TsInterfaceMember::Property {
            doc,
            name,
            ty,
            optional,
            readonly,
        }))
    }

    fn parse_property_key(&mut self) -> Option<String> {
        match &self.current().kind {
            TokenKind::Ident(s)
            | TokenKind::StringLit(s)
            | TokenKind::NumberLit(s)
            | TokenKind::TemplateLit(s) => {
                let s = s.clone();
                self.bump();
                Some(s)
            }
            _ => None,
        }
    }

    fn parse_property_key_or_skip_computed(&mut self) -> Option<String> {
        if self.at(&TokenKind::LBracket) {
            let span = self.current().span;
            self.skip_balanced(&TokenKind::LBracket, &TokenKind::RBracket);
            self.warn(span, "skipped computed accessor key `[...]`");
            None
        } else {
            self.parse_property_key()
        }
    }

    fn parse_type_alias(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<TsTypeAlias, ParseError> {
        self.bump(); // `type`
        let name = self.expect_ident()?;
        let type_params = self.parse_optional_type_params()?;
        self.expect(&TokenKind::Eq)?;
        let ty = self.parse_type()?;
        let _ = self.eat(&TokenKind::Semi);

        Ok(TsTypeAlias {
            doc,
            name,
            export: mods.type_export_kind(),
            type_params,
            ty,
        })
    }

    fn parse_enum(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<TsEnum, ParseError> {
        self.bump(); // `enum`
        let name = self.expect_ident()?;
        self.expect(&TokenKind::LBrace)?;
        let mut members = Vec::new();
        while !self.at_eof() && !self.at(&TokenKind::RBrace) {
            if self.eat(&TokenKind::Comma) {
                continue;
            }
            let member_doc = self.current().doc.clone();
            let Some(member_name) = self.parse_property_key() else {
                let tok = self.bump();
                self.warn(
                    tok.span,
                    format!("skipped unexpected enum token {}", tok.kind.describe()),
                );
                continue;
            };
            let value = if self.eat(&TokenKind::Eq) {
                Some(self.parse_enum_value())
            } else {
                None
            };
            members.push(TsEnumMember {
                doc: member_doc,
                name: member_name,
                value,
            });
            let _ = self.eat(&TokenKind::Comma);
        }
        self.expect(&TokenKind::RBrace)?;
        let _ = self.eat(&TokenKind::Semi);

        Ok(TsEnum {
            doc,
            name,
            export: mods.type_export_kind(),
            members,
        })
    }

    fn parse_enum_value(&mut self) -> TsEnumValue {
        match &self.current().kind {
            TokenKind::StringLit(s)
                if matches!(self.peek(1).kind, TokenKind::Comma | TokenKind::RBrace) =>
            {
                let s = s.clone();
                self.bump();
                TsEnumValue::String(s)
            }
            TokenKind::NumberLit(n)
                if matches!(self.peek(1).kind, TokenKind::Comma | TokenKind::RBrace) =>
            {
                let n = n.clone();
                self.bump();
                TsEnumValue::Number(n)
            }
            TokenKind::Minus
                if matches!(self.peek(1).kind, TokenKind::NumberLit(_))
                    && matches!(self.peek(2).kind, TokenKind::Comma | TokenKind::RBrace) =>
            {
                self.bump();
                let TokenKind::NumberLit(n) = self.bump().kind else {
                    unreachable!();
                };
                TsEnumValue::Number(format!("-{n}"))
            }
            _ => {
                let mut raw = String::new();
                let mut depth = 0usize;
                while !self.at_eof() {
                    if depth == 0
                        && matches!(self.current().kind, TokenKind::Comma | TokenKind::RBrace)
                    {
                        break;
                    }
                    match self.current().kind {
                        TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                        TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                            depth = depth.saturating_sub(1);
                        }
                        _ => {}
                    }
                    let tok = self.bump();
                    append_token_summary(&mut raw, &tok.kind);
                }
                TsEnumValue::Expr(raw.trim().to_owned())
            }
        }
    }

    fn parse_namespace_or_module(
        &mut self,
        doc: Option<String>,
        mods: &DeclModifiers,
    ) -> Result<Option<Vec<DtsItem>>, ParseError> {
        self.bump(); // `namespace` or `module`

        // `declare module "specifier" { ... }` or shorthand `declare module "*.css";`.
        if let TokenKind::StringLit(specifier) = &self.current().kind {
            let specifier = specifier.clone();
            self.bump();
            if self.eat(&TokenKind::Semi) {
                return Ok(None);
            }
            self.expect(&TokenKind::LBrace)?;
            let items = self.parse_items(ItemScope::AmbientBlock)?;
            self.expect(&TokenKind::RBrace)?;
            let _ = self.eat(&TokenKind::Semi);
            return Ok(Some(vec![DtsItem::Module(TsModule { specifier, items })]));
        }

        // `namespace A.B { ... }`
        let mut name = self.expect_ident()?;
        while self.eat(&TokenKind::Dot) {
            name.push('.');
            name.push_str(&self.expect_ident()?);
        }
        self.expect(&TokenKind::LBrace)?;
        let items = self.parse_items(ItemScope::NamespaceBlock)?;
        self.expect(&TokenKind::RBrace)?;
        let _ = self.eat(&TokenKind::Semi);

        Ok(Some(vec![DtsItem::Namespace(TsNamespace {
            doc,
            name,
            export: mods.type_export_kind(),
            items,
        })]))
    }

    fn parse_optional_type_params(&mut self) -> Result<Vec<TsTypeParam>, ParseError> {
        if !self.eat(&TokenKind::Lt) {
            return Ok(Vec::new());
        }
        let mut params = Vec::new();
        while !self.at_eof() && !self.at(&TokenKind::Gt) {
            // Skip TypeScript 4.7+/5.0+ variance / const modifiers (`const`, `in`, `out`).
            loop {
                let is_mod = matches!(
                    &self.current().kind,
                    TokenKind::Ident(w) if matches!(w.as_str(), "const" | "in" | "out")
                ) && matches!(self.peek(1).kind, TokenKind::Ident(_));
                if is_mod {
                    self.bump();
                } else {
                    break;
                }
            }
            let name = self.expect_ident()?;
            let constraint = if self.eat_ident("extends") {
                Some(self.parse_type()?)
            } else {
                None
            };
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_type()?)
            } else {
                None
            };
            params.push(TsTypeParam {
                name,
                constraint,
                default,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::Gt)?;
        Ok(params)
    }

    fn parse_optional_type_args(&mut self) -> Result<Vec<TsType>, ParseError> {
        if !self.eat(&TokenKind::Lt) {
            return Ok(Vec::new());
        }
        let mut args = Vec::new();
        while !self.at_eof() && !self.at(&TokenKind::Gt) {
            args.push(self.parse_type()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::Gt)?;
        Ok(args)
    }

    fn parse_params(&mut self) -> Result<Vec<TsParam>, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        let mut idx = 0usize;
        while !self.at_eof() && !self.at(&TokenKind::RParen) {
            // Skip parameter decorators or parameter property modifiers in constructor declarations.
            while matches!(
                &self.current().kind,
                TokenKind::Ident(w)
                    if matches!(w.as_str(), "public" | "private" | "protected" | "readonly" | "override")
            ) && !matches!(
                self.peek(1).kind,
                TokenKind::Colon | TokenKind::Question | TokenKind::Comma | TokenKind::RParen
            ) {
                self.bump();
            }

            let rest = self.eat(&TokenKind::DotDotDot);
            let name = if self.at(&TokenKind::LBrace) {
                self.skip_balanced(&TokenKind::LBrace, &TokenKind::RBrace);
                format!("arg{idx}")
            } else if self.at(&TokenKind::LBracket) {
                self.skip_balanced(&TokenKind::LBracket, &TokenKind::RBracket);
                format!("arg{idx}")
            } else {
                self.expect_ident()?
            };
            let optional = self.eat(&TokenKind::Question);
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type()?
            } else {
                TsType::Primitive(TsPrimitive::Any)
            };
            if self.eat(&TokenKind::Eq) {
                let _ = self.skip_initializer_and_infer();
            }

            // TypeScript's fake `this: Receiver` parameter is not a positional JS argument.
            if name != "this" || rest {
                let kind = if rest {
                    ParamKind::Rest
                } else if optional {
                    ParamKind::Optional
                } else {
                    ParamKind::Required
                };
                params.push(TsParam { name, ty, kind });
                idx += 1;
            }

            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_return_type(&mut self) -> Result<TsType, ParseError> {
        self.parse_return_type_impl(ConditionalMode::Allowed)
    }

    fn parse_return_type_impl(&mut self, mode: ConditionalMode) -> Result<TsType, ParseError> {
        // `asserts x` or `asserts x is Foo` (including `asserts this` / `asserts this is Foo`)
        if self.is_ident("asserts")
            && matches!(self.peek(1).kind, TokenKind::Ident(_))
            && !matches!(
                self.peek(1).kind,
                TokenKind::Ident(ref w) if w == "is"
            )
        {
            self.bump(); // `asserts`
            let _param = self.expect_ident()?;
            let ty = if self.eat_ident("is") {
                Some(Box::new(self.parse_type_impl(mode)?))
            } else {
                None
            };
            return Ok(TsType::TypePredicate(TypePredicate::Asserts(ty)));
        }

        // `param is Type` / `this is Type`
        if matches!(self.current().kind, TokenKind::Ident(_)) && self.peek_is_ident(1, "is") {
            let _param = self.expect_ident()?;
            self.bump(); // `is`
            let ty = self.parse_type_impl(mode)?;
            return Ok(TsType::TypePredicate(TypePredicate::Is(Box::new(ty))));
        }

        self.parse_type_impl(mode)
    }

    fn parse_type(&mut self) -> Result<TsType, ParseError> {
        self.parse_type_impl(ConditionalMode::Allowed)
    }

    fn parse_non_conditional_type(&mut self) -> Result<TsType, ParseError> {
        self.parse_type_impl(ConditionalMode::Disallowed)
    }

    fn parse_type_impl(&mut self, mode: ConditionalMode) -> Result<TsType, ParseError> {
        if self.is_function_type_start() {
            return self.parse_function_type(mode);
        }
        if self.is_constructor_type_start() {
            return self.parse_constructor_type(mode);
        }

        let check_span = self.current().span;
        let base = self.parse_union_type()?;

        // Conditional type: `T extends U ? X : Y`
        // Note: `U` may itself be a function/constructor type such as
        // `Function_ extends (this: infer This, ...parameters: infer Arguments) => infer Return ? ... : ...`
        if mode == ConditionalMode::Allowed && self.eat_ident("extends") {
            let extends_ty = self.parse_non_conditional_type()?;
            if self.eat(&TokenKind::Question) {
                let true_ty = self.parse_type()?;
                let false_ty = if self.eat(&TokenKind::Colon) {
                    self.parse_type()?
                } else {
                    TsType::Primitive(TsPrimitive::Never)
                };
                return Ok(TsType::Conditional {
                    check: Box::new(base),
                    extends: Box::new(extends_ty),
                    true_ty: Box::new(true_ty),
                    false_ty: Box::new(false_ty),
                });
            }
            self.warn(
                check_span,
                "conditional type `T extends U ? X : Y` degraded to `JsValue`",
            );
            return Ok(TsType::Unknown("conditional type".to_owned()));
        }

        Ok(base)
    }

    fn is_function_type_start(&self) -> bool {
        if self.at(&TokenKind::Lt) {
            return true;
        }
        if !self.at(&TokenKind::LParen) {
            return false;
        }
        let mut idx = self.pos;
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut bracket_depth = 0usize;
        while idx < self.tokens.len() {
            match self.tokens[idx].kind {
                TokenKind::LParen => paren_depth += 1,
                TokenKind::RParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                    if paren_depth == 0 && brace_depth == 0 && bracket_depth == 0 {
                        return self
                            .tokens
                            .get(idx + 1)
                            .is_some_and(|t| t.kind == TokenKind::Arrow);
                    }
                }
                TokenKind::LBrace => brace_depth += 1,
                TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
                TokenKind::LBracket => bracket_depth += 1,
                TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                TokenKind::Eof => return false,
                _ => {}
            }
            idx += 1;
        }
        false
    }

    fn is_constructor_type_start(&self) -> bool {
        if self.is_ident("abstract") && self.peek_is_ident(1, "new") {
            return matches!(self.peek(2).kind, TokenKind::LParen | TokenKind::Lt);
        }
        self.is_ident("new") && matches!(self.peek(1).kind, TokenKind::LParen | TokenKind::Lt)
    }

    fn parse_function_type(&mut self, mode: ConditionalMode) -> Result<TsType, ParseError> {
        let type_params = self.parse_optional_type_params()?;
        let params = self.parse_params()?;
        self.expect(&TokenKind::Arrow)?;
        let return_type = self.parse_return_type_impl(mode)?;
        Ok(TsType::Function {
            type_params,
            params,
            return_type: Box::new(return_type),
        })
    }

    fn parse_constructor_type(&mut self, mode: ConditionalMode) -> Result<TsType, ParseError> {
        let _ = self.eat_ident("abstract");
        self.bump(); // `new`
        let type_params = self.parse_optional_type_params()?;
        let params = self.parse_params()?;
        self.expect(&TokenKind::Arrow)?;
        let return_type = self.parse_type_impl(mode)?;
        Ok(TsType::Constructor {
            type_params,
            params,
            return_type: Box::new(return_type),
        })
    }

    fn parse_union_type(&mut self) -> Result<TsType, ParseError> {
        let _ = self.eat(&TokenKind::Pipe);
        let first = self.parse_intersection_type()?;
        if !self.at(&TokenKind::Pipe) {
            return Ok(first);
        }
        let mut members = vec![first];
        while self.eat(&TokenKind::Pipe) {
            members.push(self.parse_intersection_type()?);
        }
        Ok(TsType::Union(members))
    }

    fn parse_intersection_type(&mut self) -> Result<TsType, ParseError> {
        let _ = self.eat(&TokenKind::Amp);
        let first = self.parse_prefix_type()?;
        if !self.at(&TokenKind::Amp) {
            return Ok(first);
        }
        let mut members = vec![first];
        while self.eat(&TokenKind::Amp) {
            members.push(self.parse_prefix_type()?);
        }
        Ok(TsType::Intersection(members))
    }

    fn parse_prefix_type(&mut self) -> Result<TsType, ParseError> {
        if self.is_ident("readonly")
            && !matches!(
                self.peek(1).kind,
                TokenKind::Semi
                    | TokenKind::Comma
                    | TokenKind::RParen
                    | TokenKind::RBrace
                    | TokenKind::RBracket
                    | TokenKind::Gt
                    | TokenKind::Pipe
                    | TokenKind::Amp
                    | TokenKind::Question
                    | TokenKind::Eq
            )
        {
            self.bump();
            return self.parse_prefix_type();
        }
        if self.is_ident("unique") && self.peek_is_ident(1, "symbol") {
            self.bump();
            self.bump();
            return Ok(TsType::Primitive(TsPrimitive::UniqueSymbol));
        }
        if self.is_ident("keyof") {
            self.bump();
            let inner = self.parse_prefix_type()?;
            return Ok(TsType::KeyOf(Box::new(inner)));
        }
        if self.is_ident("infer") && matches!(self.peek(1).kind, TokenKind::Ident(_)) {
            let span = self.current().span;
            self.bump();
            let name = self.expect_ident().unwrap_or_else(|_| "R".to_owned());
            if self.eat_ident("extends") {
                let _ = self.parse_non_conditional_type()?;
            }
            self.warn(span, format!("`infer {name}` degraded to `JsValue`"));
            return Ok(TsType::Unknown(format!("infer {name}")));
        }
        self.parse_postfix_type()
    }

    fn parse_postfix_type(&mut self) -> Result<TsType, ParseError> {
        let mut ty = self.parse_primary_type()?;
        while self.at(&TokenKind::LBracket) {
            self.bump();
            if self.eat(&TokenKind::RBracket) {
                ty = TsType::Array(Box::new(ty));
            } else {
                let index = self.parse_type()?;
                self.expect(&TokenKind::RBracket)?;
                ty = TsType::IndexedAccess {
                    object: Box::new(ty),
                    index: Box::new(index),
                };
            }
        }
        Ok(ty)
    }

    fn parse_primary_type(&mut self) -> Result<TsType, ParseError> {
        let tok = self.current().clone();
        match &tok.kind {
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_type()?;
                self.expect(&TokenKind::RParen)?;
                Ok(TsType::Parenthesized(Box::new(inner)))
            }
            TokenKind::LBracket => self.parse_tuple_type(),
            TokenKind::LBrace => self.parse_object_or_mapped_type(),
            TokenKind::StringLit(s) => {
                let s = s.clone();
                self.bump();
                Ok(TsType::Literal(TsLiteral::String(s)))
            }
            TokenKind::TemplateLit(raw) => {
                let raw = raw.clone();
                self.bump();
                if raw.contains("${") {
                    self.warn(
                        tok.span,
                        format!("template literal type `` `{raw}` `` degraded to `JsString`"),
                    );
                    Ok(TsType::TemplateLiteral)
                } else {
                    Ok(TsType::Literal(TsLiteral::String(raw)))
                }
            }
            TokenKind::NumberLit(n) => {
                let n = n.clone();
                self.bump();
                Ok(TsType::Literal(TsLiteral::Number(n)))
            }
            TokenKind::Minus | TokenKind::Plus
                if matches!(self.peek(1).kind, TokenKind::NumberLit(_)) =>
            {
                let neg = tok.kind == TokenKind::Minus;
                self.bump();
                let TokenKind::NumberLit(n) = self.bump().kind else {
                    unreachable!();
                };
                let lit = if neg { format!("-{n}") } else { n };
                Ok(TsType::Literal(TsLiteral::Number(lit)))
            }
            TokenKind::Ident(word)
                if word == "typeof" && matches!(self.peek(1).kind, TokenKind::Ident(_)) =>
            {
                self.bump(); // `typeof`
                if self.is_ident("import") && self.peek(1).kind == TokenKind::LParen {
                    let _ = self.parse_import_type_ref()?;
                    let _ = self.parse_optional_type_args()?;
                    self.warn(tok.span, "`typeof import(...)` degraded to `JsValue`");
                    return Ok(TsType::Unknown("typeof import(...)".to_owned()));
                }
                let mut segments = Vec::new();
                if let Ok(head) = self.expect_ident() {
                    segments.push(head);
                    while self.eat(&TokenKind::Dot) {
                        if let Ok(seg) = self.expect_ident() {
                            segments.push(seg);
                        }
                    }
                }
                let _ = self.parse_optional_type_args()?;
                Ok(TsType::TypeQuery(segments))
            }
            TokenKind::Ident(word)
                if word == "import" && self.peek(1).kind == TokenKind::LParen =>
            {
                self.parse_import_type(tok.span)
            }
            TokenKind::Ident(word) => self.parse_ident_type(word.clone()),
            _ => {
                self.warn(
                    tok.span,
                    format!("unexpected token {} in type position", tok.kind.describe()),
                );
                Ok(TsType::Unknown(tok.kind.describe().to_owned()))
            }
        }
    }

    fn parse_ident_type(&mut self, word: String) -> Result<TsType, ParseError> {
        self.bump();
        if !self.at(&TokenKind::Dot) && !self.at(&TokenKind::Lt) {
            match word.as_str() {
                "string" => return Ok(TsType::Primitive(TsPrimitive::String)),
                "number" => return Ok(TsType::Primitive(TsPrimitive::Number)),
                "boolean" => return Ok(TsType::Primitive(TsPrimitive::Boolean)),
                "bigint" => return Ok(TsType::Primitive(TsPrimitive::BigInt)),
                "void" => return Ok(TsType::Primitive(TsPrimitive::Void)),
                "undefined" => return Ok(TsType::Primitive(TsPrimitive::Undefined)),
                "null" => return Ok(TsType::Primitive(TsPrimitive::Null)),
                "never" => return Ok(TsType::Primitive(TsPrimitive::Never)),
                "any" => return Ok(TsType::Primitive(TsPrimitive::Any)),
                "unknown" => return Ok(TsType::Primitive(TsPrimitive::Unknown)),
                "object" => return Ok(TsType::Primitive(TsPrimitive::Object)),
                "symbol" => return Ok(TsType::Primitive(TsPrimitive::Symbol)),
                "true" => return Ok(TsType::Literal(TsLiteral::Boolean(true))),
                "false" => return Ok(TsType::Literal(TsLiteral::Boolean(false))),
                "this" => return Ok(TsType::This),
                _ => {}
            }
        }

        let mut path = vec![word];
        while self.eat(&TokenKind::Dot) {
            path.push(self.expect_ident()?);
        }
        let type_args = self.parse_optional_type_args()?;
        Ok(TsType::Reference(TsTypeRef { path, type_args }))
    }

    fn parse_tuple_type(&mut self) -> Result<TsType, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let mut elems = Vec::new();
        let mut has_rest = false;
        while !self.at_eof() && !self.at(&TokenKind::RBracket) {
            if self.eat(&TokenKind::DotDotDot) {
                has_rest = true;
            }
            let mut optional_elem = false;
            // Skip labeled tuple element prefix: `label:` or `label?:`
            if matches!(self.current().kind, TokenKind::Ident(_))
                && (self.peek(1).kind == TokenKind::Colon
                    || (self.peek(1).kind == TokenKind::Question
                        && self.peek(2).kind == TokenKind::Colon))
            {
                self.bump();
                if self.eat(&TokenKind::Question) {
                    optional_elem = true;
                }
                self.bump(); // `:`
            }
            let mut elem = self.parse_type()?;
            if self.eat(&TokenKind::Question) {
                optional_elem = true;
            }
            if optional_elem {
                elem = TsType::Union(vec![elem, TsType::Primitive(TsPrimitive::Undefined)]);
            }
            elems.push(elem);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(TsType::Tuple { elems, has_rest })
    }

    fn parse_object_or_mapped_type(&mut self) -> Result<TsType, ParseError> {
        let span = self.current().span;
        self.expect(&TokenKind::LBrace)?;
        if self.is_mapped_type_start() {
            return Ok(self.parse_mapped_type_body(span));
        }
        let members = self.parse_interface_members()?;
        self.expect(&TokenKind::RBrace)?;
        Ok(TsType::Object(members))
    }

    fn parse_mapped_type_body(&mut self, open_span: Span) -> TsType {
        let mut depth = 1usize;

        // Optional `[+|-]? readonly`
        if matches!(self.current().kind, TokenKind::Plus | TokenKind::Minus)
            && self.peek_is_ident(1, "readonly")
        {
            self.bump();
            self.bump();
        } else {
            let _ = self.eat_ident("readonly");
        }

        if !self.eat(&TokenKind::LBracket) {
            self.skip_remaining_braces(depth);
            self.warn(
                open_span,
                "mapped type `{ [K in ...]: ... }` degraded to `JsValue`",
            );
            return TsType::Unknown("mapped type".to_owned());
        }
        let Ok(param) = self.expect_ident() else {
            self.skip_remaining_braces(depth);
            return TsType::Unknown("mapped type".to_owned());
        };
        if !self.eat_ident("in") {
            self.skip_remaining_braces(depth);
            return TsType::Unknown("mapped type".to_owned());
        }
        let Ok(constraint) = self.parse_type() else {
            self.skip_remaining_braces(depth);
            return TsType::Unknown("mapped type".to_owned());
        };
        let has_as_remap = if self.eat_ident("as") {
            let _ = self.parse_type();
            true
        } else {
            false
        };
        if !self.eat(&TokenKind::RBracket) {
            self.skip_remaining_braces(depth);
            return TsType::Unknown("mapped type".to_owned());
        }

        let optional = self.parse_mapped_optional_modifier();

        let value = if self.eat(&TokenKind::Colon) {
            match self.parse_type() {
                Ok(v) => v,
                Err(_) => {
                    self.skip_remaining_braces(depth);
                    return TsType::Unknown("mapped type".to_owned());
                }
            }
        } else {
            TsType::Primitive(TsPrimitive::Any)
        };
        let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);

        if self.eat(&TokenKind::RBrace) {
            depth = 0;
        }
        if depth > 0 || has_as_remap {
            self.skip_remaining_braces(depth);
            self.warn(
                open_span,
                "mapped type `{ [K in ...]: ... }` degraded to `JsValue`",
            );
            return TsType::Unknown("mapped type".to_owned());
        }

        TsType::Mapped {
            param,
            constraint: Box::new(constraint),
            value: Box::new(value),
            optional,
        }
    }

    fn parse_mapped_optional_modifier(&mut self) -> crate::ast::MappedOptional {
        if self.eat(&TokenKind::Minus) && self.eat(&TokenKind::Question) {
            crate::ast::MappedOptional::Remove
        } else if (self.eat(&TokenKind::Plus) && self.eat(&TokenKind::Question))
            || self.eat(&TokenKind::Question)
        {
            crate::ast::MappedOptional::Add
        } else {
            crate::ast::MappedOptional::Preserve
        }
    }

    fn skip_remaining_braces(&mut self, mut depth: usize) {
        while depth > 0 && !self.at_eof() {
            match self.bump().kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => depth -= 1,
                _ => {}
            }
        }
    }

    fn parse_import_type(&mut self, span: Span) -> Result<TsType, ParseError> {
        if let Some(react_ref) = self.parse_import_type_ref()? {
            return Ok(TsType::Reference(react_ref));
        }
        self.warn(span, "`import(...)` type expression degraded to `JsValue`");
        Ok(TsType::Unknown("import type".to_owned()))
    }

    fn parse_import_type_ref(&mut self) -> Result<Option<TsTypeRef>, ParseError> {
        self.bump(); // `import`
        let mut specifier: Option<String> = None;
        if self.at(&TokenKind::LParen) {
            if let TokenKind::StringLit(s) = &self.peek(1).kind {
                if matches!(self.peek(2).kind, TokenKind::RParen | TokenKind::Comma) {
                    specifier = Some(s.clone());
                }
            }
            self.skip_balanced(&TokenKind::LParen, &TokenKind::RParen);
        }
        let mut path = Vec::new();
        while self.eat(&TokenKind::Dot) {
            if matches!(self.current().kind, TokenKind::Ident(_)) {
                if let TokenKind::Ident(seg) = self.bump().kind {
                    path.push(seg);
                }
            }
        }
        let type_args = self.parse_optional_type_args()?;
        if let Some(spec) = specifier.as_deref() {
            if is_react_type_module(spec) && !path.is_empty() {
                let mut full_path = Vec::with_capacity(path.len() + 1);
                full_path.push("React".to_owned());
                full_path.extend(path);
                return Ok(Some(TsTypeRef {
                    path: full_path,
                    type_args,
                }));
            }
        }
        Ok(None)
    }

    fn skip_initializer_and_infer(&mut self) -> Option<TsType> {
        let inferred = match &self.current().kind {
            TokenKind::StringLit(s)
                if matches!(
                    self.peek(1).kind,
                    TokenKind::Semi | TokenKind::Comma | TokenKind::RBrace | TokenKind::RParen
                ) =>
            {
                Some(TsType::Literal(TsLiteral::String(s.clone())))
            }
            TokenKind::NumberLit(n)
                if matches!(
                    self.peek(1).kind,
                    TokenKind::Semi | TokenKind::Comma | TokenKind::RBrace | TokenKind::RParen
                ) =>
            {
                Some(TsType::Literal(TsLiteral::Number(n.clone())))
            }
            TokenKind::Ident(w)
                if (w == "true" || w == "false")
                    && matches!(
                        self.peek(1).kind,
                        TokenKind::Semi | TokenKind::Comma | TokenKind::RBrace | TokenKind::RParen
                    ) =>
            {
                Some(TsType::Literal(TsLiteral::Boolean(w == "true")))
            }
            _ => None,
        };

        let mut depth = 0usize;
        while !self.at_eof() {
            if depth == 0
                && matches!(
                    self.current().kind,
                    TokenKind::Semi | TokenKind::Comma | TokenKind::RBrace | TokenKind::RParen
                )
            {
                break;
            }
            match self.current().kind {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
            self.bump();
        }
        inferred
    }

    fn eat_optional_body_or_semi(&mut self) {
        if self.at(&TokenKind::LBrace) {
            self.skip_balanced(&TokenKind::LBrace, &TokenKind::RBrace);
        } else {
            let _ = self.eat(&TokenKind::Semi);
        }
    }

    fn skip_member_tail(&mut self) {
        let _ = self.eat(&TokenKind::Question);
        let _ = self.eat(&TokenKind::Bang);
        if self.at(&TokenKind::Lt) {
            self.skip_balanced(&TokenKind::Lt, &TokenKind::Gt);
        }
        if self.at(&TokenKind::LParen) {
            self.skip_balanced(&TokenKind::LParen, &TokenKind::RParen);
        }
        if self.eat(&TokenKind::Colon) {
            let _ = self.parse_return_type();
        }
        if self.eat(&TokenKind::Eq) {
            let _ = self.skip_initializer_and_infer();
        }
        if self.at(&TokenKind::LBrace) {
            self.skip_balanced(&TokenKind::LBrace, &TokenKind::RBrace);
        } else {
            let _ = self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma);
        }
    }

    fn skip_statement(&mut self) {
        let mut depth = 0usize;
        while !self.at_eof() {
            match self.current().kind {
                TokenKind::Semi if depth == 0 => {
                    self.bump();
                    return;
                }
                TokenKind::LBrace => {
                    depth += 1;
                    self.bump();
                }
                TokenKind::RBrace => {
                    if depth == 0 {
                        return;
                    }
                    depth -= 1;
                    self.bump();
                    if depth == 0 {
                        let _ = self.eat(&TokenKind::Semi);
                        return;
                    }
                }
                TokenKind::LParen | TokenKind::LBracket => {
                    depth += 1;
                    self.bump();
                }
                TokenKind::RParen | TokenKind::RBracket => {
                    depth = depth.saturating_sub(1);
                    self.bump();
                }
                _ => {
                    self.bump();
                }
            }
        }
    }

    fn skip_balanced(&mut self, open: &TokenKind, close: &TokenKind) {
        if !self.at(open) {
            return;
        }
        self.bump();
        let mut depth = 1usize;
        while depth > 0 && !self.at_eof() {
            let tok = self.bump();
            if &tok.kind == open {
                depth += 1;
            } else if &tok.kind == close {
                depth -= 1;
            }
        }
    }
}

fn append_token_summary(out: &mut String, kind: &TokenKind) {
    if !out.is_empty() {
        out.push(' ');
    }
    match kind {
        TokenKind::Ident(s) | TokenKind::NumberLit(s) => out.push_str(s),
        TokenKind::StringLit(s) => {
            out.push('"');
            out.push_str(s);
            out.push('"');
        }
        TokenKind::TemplateLit(s) => {
            out.push('`');
            out.push_str(s);
            out.push('`');
        }
        other => out.push_str(other.describe().trim_matches('`')),
    }
}

fn is_react_type_module(specifier: &str) -> bool {
    matches!(
        specifier,
        "react" | "react/jsx-runtime" | "react/jsx-dev-runtime"
    )
}

struct ReactImportAliases {
    namespace_aliases: BTreeSet<String>,
    named_aliases: BTreeMap<String, String>,
}

impl ReactImportAliases {
    fn from_imports(imports: &[TsImport]) -> Self {
        let mut namespace_aliases = BTreeSet::new();
        let mut named_aliases = BTreeMap::new();
        for imp in imports {
            match imp {
                TsImport::Clause {
                    specifier,
                    bindings,
                    ..
                } if is_react_type_module(specifier) => {
                    if let Some(def) = bindings.default_binding() {
                        if def != "React" {
                            namespace_aliases.insert(def.to_owned());
                        }
                    }
                    if let Some(ns) = bindings.namespace_binding() {
                        if ns != "React" {
                            namespace_aliases.insert(ns.to_owned());
                        }
                    }
                    for b in bindings.named() {
                        if b.alias != b.source_name {
                            named_aliases.insert(b.alias.clone(), b.source_name.clone());
                        }
                    }
                }
                TsImport::EqualsRequire { alias, specifier }
                    if is_react_type_module(specifier) && alias != "React" =>
                {
                    namespace_aliases.insert(alias.clone());
                }
                _ => {}
            }
        }
        Self {
            namespace_aliases,
            named_aliases,
        }
    }

    fn is_empty(&self) -> bool {
        self.namespace_aliases.is_empty() && self.named_aliases.is_empty()
    }

    fn rewrite_ref(&self, r: &mut TsTypeRef) {
        if let Some(first) = r.path.first() {
            if r.path.len() >= 2 && self.namespace_aliases.contains(first) {
                r.path[0] = "React".to_owned();
            } else if let Some(source_name) = self.named_aliases.get(first) {
                r.path[0] = "React".to_owned();
                r.path.insert(1, source_name.clone());
            }
        }
        for arg in &mut r.type_args {
            self.rewrite_type(arg);
        }
    }

    fn rewrite_type_params(&self, params: &mut [TsTypeParam]) {
        for tp in params {
            if let Some(c) = &mut tp.constraint {
                self.rewrite_type(c);
            }
            if let Some(d) = &mut tp.default {
                self.rewrite_type(d);
            }
        }
    }

    fn rewrite_params(&self, params: &mut [TsParam]) {
        for p in params {
            self.rewrite_type(&mut p.ty);
        }
    }

    fn rewrite_iface_members(&self, members: &mut [TsInterfaceMember]) {
        for m in members {
            match m {
                TsInterfaceMember::Property { ty, .. } => self.rewrite_type(ty),
                TsInterfaceMember::Method {
                    type_params,
                    params,
                    return_type,
                    ..
                }
                | TsInterfaceMember::CallSignature {
                    type_params,
                    params,
                    return_type,
                }
                | TsInterfaceMember::ConstructSignature {
                    type_params,
                    params,
                    return_type,
                } => {
                    self.rewrite_type_params(type_params);
                    self.rewrite_params(params);
                    if let Some(ret) = return_type {
                        self.rewrite_type(ret);
                    }
                }
                TsInterfaceMember::IndexSignature {
                    key_type,
                    value_type,
                    ..
                } => {
                    self.rewrite_type(key_type);
                    self.rewrite_type(value_type);
                }
            }
        }
    }

    fn rewrite_class_members(&self, members: &mut [TsClassMember]) {
        for m in members {
            match m {
                TsClassMember::Constructor { params, .. } => self.rewrite_params(params),
                TsClassMember::Property { ty, .. } | TsClassMember::Getter { ty, .. } => {
                    self.rewrite_type(ty);
                }
                TsClassMember::Setter { param, .. } => self.rewrite_type(&mut param.ty),
                TsClassMember::Method {
                    type_params,
                    params,
                    return_type,
                    ..
                } => {
                    self.rewrite_type_params(type_params);
                    self.rewrite_params(params);
                    if let Some(ret) = return_type {
                        self.rewrite_type(ret);
                    }
                }
                TsClassMember::IndexSignature {
                    key_type,
                    value_type,
                    ..
                } => {
                    self.rewrite_type(key_type);
                    self.rewrite_type(value_type);
                }
            }
        }
    }

    fn rewrite_type(&self, ty: &mut TsType) {
        match ty {
            TsType::Reference(r) => self.rewrite_ref(r),
            TsType::Array(inner) | TsType::Parenthesized(inner) | TsType::KeyOf(inner) => {
                self.rewrite_type(inner);
            }
            TsType::Tuple { elems, .. } | TsType::Union(elems) | TsType::Intersection(elems) => {
                for e in elems {
                    self.rewrite_type(e);
                }
            }
            TsType::Function {
                type_params,
                params,
                return_type,
            }
            | TsType::Constructor {
                type_params,
                params,
                return_type,
            } => {
                self.rewrite_type_params(type_params);
                self.rewrite_params(params);
                self.rewrite_type(return_type);
            }
            TsType::Object(members) => self.rewrite_iface_members(members),
            TsType::TypePredicate(pred) => match pred {
                TypePredicate::Is(inner) => self.rewrite_type(inner),
                TypePredicate::Asserts(Some(inner)) => self.rewrite_type(inner),
                TypePredicate::Asserts(None) => {}
            },
            TsType::IndexedAccess { object, index } => {
                self.rewrite_type(object);
                self.rewrite_type(index);
            }
            TsType::Conditional {
                check,
                extends,
                true_ty,
                false_ty,
            } => {
                self.rewrite_type(check);
                self.rewrite_type(extends);
                self.rewrite_type(true_ty);
                self.rewrite_type(false_ty);
            }
            TsType::Mapped {
                constraint, value, ..
            } => {
                self.rewrite_type(constraint);
                self.rewrite_type(value);
            }
            TsType::Primitive(_)
            | TsType::Literal(_)
            | TsType::TemplateLiteral
            | TsType::TypeQuery(_)
            | TsType::This
            | TsType::Unknown(_) => {}
        }
    }

    fn rewrite_items(&self, items: &mut [DtsItem]) {
        for item in items {
            match item {
                DtsItem::Function(f) => {
                    self.rewrite_type_params(&mut f.type_params);
                    self.rewrite_params(&mut f.params);
                    if let Some(ret) = &mut f.return_type {
                        self.rewrite_type(ret);
                    }
                }
                DtsItem::Const(c) => self.rewrite_type(&mut c.ty),
                DtsItem::Class(c) => {
                    self.rewrite_type_params(&mut c.type_params);
                    if let Some(ext) = &mut c.extends {
                        self.rewrite_ref(ext);
                    }
                    for imp in &mut c.implements {
                        self.rewrite_ref(imp);
                    }
                    self.rewrite_class_members(&mut c.members);
                }
                DtsItem::Interface(i) => {
                    self.rewrite_type_params(&mut i.type_params);
                    for ext in &mut i.extends {
                        self.rewrite_ref(ext);
                    }
                    self.rewrite_iface_members(&mut i.members);
                }
                DtsItem::TypeAlias(t) => {
                    self.rewrite_type_params(&mut t.type_params);
                    self.rewrite_type(&mut t.ty);
                }
                DtsItem::Namespace(ns) => self.rewrite_items(&mut ns.items),
                DtsItem::Module(m) => self.rewrite_items(&mut m.items),
                DtsItem::Global(inner) => self.rewrite_items(inner),
                DtsItem::Enum(_) => {}
            }
        }
    }
}

/// Rewrites bundler-generated React namespace/named aliases (`import * as React$1 from "react"`,
/// `import * as jsx from "react/jsx-runtime"`, `import { PointerEvent as ReactPointerEvent } from "react"`)
/// to canonical `React.*` type references within the parsed file.
fn normalize_react_import_aliases(imports: &[TsImport], items: &mut [DtsItem]) {
    let aliases = ReactImportAliases::from_imports(imports);
    if !aliases.is_empty() {
        aliases.rewrite_items(items);
    }
}
