//! Import and export declarations.

use std::borrow::Cow;
use std::collections::HashSet;

use crate::ast::{Mark, Node, NodeKind, Value};
use crate::error::Parse;
use crate::functions::FunctionStatement;
use crate::parser::{ForInit, Parser};
use crate::scope::Binding;
use crate::statements::StatementContext;
use crate::text::Text;
use crate::token::Token;

/// The names a module has exported so far.
#[derive(Default)]
pub struct Exports<'a>(HashSet<Cow<'a, str>>);

/// The name of an `import` or `export` specifier, or of an attribute.
fn specifier_name<'a>(node: &Node<'a>) -> Cow<'a, str> {
    match &node.kind {
        NodeKind::Identifier(name) => name.clone(),
        NodeKind::Literal {
            value: Value::String(Text::Utf8(name)),
            ..
        } => name.clone(),
        NodeKind::Literal {
            value: Value::String(text),
            ..
        } => Cow::Owned(text.to_string_lossy().into_owned()),
        _ => unreachable!("a specifier is an identifier or a string"),
    }
}

impl<'a> Parser<'a> {
    // ## Exports

    pub fn parse_export(&mut self, mark: Mark, exports: &mut Exports<'a>) -> Parse<Node<'a>> {
        self.next()?;
        if self.eat(Token::Star)? {
            return self.parse_export_all_declaration(mark, exports);
        }
        if self.eat(Token::Default)? {
            self.check_export(exports, Cow::Borrowed("default"), self.last_start)?;
            let declaration = Box::new(self.parse_export_default_declaration()?);
            return Ok(self.finish(mark, NodeKind::ExportDefaultDeclaration(declaration)));
        }
        if self.should_parse_export_statement() {
            let declaration = self.parse_statement(StatementContext::Block, None)?;
            self.check_declaration_export(exports, &declaration)?;
            let declaration = Some(Box::new(declaration));
            let kind = NodeKind::ExportNamedDeclaration {
                declaration,
                specifiers: Vec::new(),
                source: None,
                attributes: Vec::new(),
            };
            return Ok(self.finish(mark, kind));
        }
        let specifiers = self.parse_export_specifiers(exports)?;
        let mut source = None;
        let mut attributes = Vec::new();
        if self.eat_contextual("from")? {
            source = Some(Box::new(self.parse_module_source()?));
            attributes = self.parse_with_clause()?;
        } else {
            for specifier in &specifiers {
                let NodeKind::ExportSpecifier { local, .. } = &specifier.kind else {
                    unreachable!("the list holds export specifiers")
                };
                let Some(name) = local.identifier() else {
                    return self.raise(
                        local.start,
                        "A string literal cannot be used as an exported binding without `from`.",
                    );
                };
                self.check_unreserved(local)?;
                self.check_local_export(name, local.start);
            }
        }
        self.semicolon()?;
        Ok(self.finish(
            mark,
            NodeKind::ExportNamedDeclaration {
                declaration: None,
                specifiers,
                source,
                attributes,
            },
        ))
    }

    fn parse_export_all_declaration(
        &mut self,
        mark: Mark,
        exports: &mut Exports<'a>,
    ) -> Parse<Node<'a>> {
        let mut exported = None;
        if self.options.ecma_version >= 11 && self.eat_contextual("as")? {
            let name = self.parse_module_export_name()?;
            self.check_export(exports, specifier_name(&name), self.last_start)?;
            exported = Some(Box::new(name));
        }
        self.expect_contextual("from")?;
        let source = Box::new(self.parse_module_source()?);
        let attributes = self.parse_with_clause()?;
        self.semicolon()?;
        Ok(self.finish(
            mark,
            NodeKind::ExportAllDeclaration {
                exported,
                source,
                attributes,
            },
        ))
    }

    fn parse_module_source(&mut self) -> Parse<Node<'a>> {
        if self.token != Token::String {
            return self.unexpected();
        }
        self.parse_literal()
    }

    fn should_parse_export_statement(&self) -> bool {
        matches!(
            self.token,
            Token::Var | Token::Const | Token::Class | Token::Function
        ) || self.is_let(false)
            || self.is_async_function()
    }

    fn parse_export_default_declaration(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        let is_async = self.is_async_function();
        if is_async || self.token == Token::Function {
            self.next()?;
            if is_async {
                self.next()?;
            }
            return self.parse_function(mark, Some(FunctionStatement::ExportDefault), is_async);
        }
        if self.token == Token::Class {
            return self.parse_class_declaration(mark, true);
        }
        let expression = self.parse_maybe_assign(ForInit::No, None)?;
        self.semicolon()?;
        Ok(expression)
    }

    fn check_export(&self, exports: &mut Exports<'a>, name: Cow<'a, str>, pos: usize) -> Parse<()> {
        if exports.0.contains(&name) {
            return self.raise(pos, &format!("Duplicate export '{name}'"));
        }
        exports.0.insert(name);
        Ok(())
    }

    fn check_declaration_export(
        &self,
        exports: &mut Exports<'a>,
        declaration: &Node<'a>,
    ) -> Parse<()> {
        let id = match &declaration.kind {
            NodeKind::VariableDeclaration { declarations, .. } => {
                for declarator in declarations {
                    if let NodeKind::VariableDeclarator { id, .. } = &declarator.kind {
                        self.check_pattern_export(exports, id)?;
                    }
                }
                return Ok(());
            }
            NodeKind::FunctionDeclaration(function) => &function.id,
            NodeKind::ClassDeclaration(class) => &class.id,
            _ => &None,
        };
        id.as_ref().map_or(Ok(()), |id| {
            self.check_export(exports, specifier_name(id), id.start)
        })
    }

    fn check_pattern_export(&self, exports: &mut Exports<'a>, pattern: &Node<'a>) -> Parse<()> {
        match &pattern.kind {
            NodeKind::Identifier(name) => self.check_export(exports, name.clone(), pattern.start),
            NodeKind::ObjectPattern(properties) => properties
                .iter()
                .try_for_each(|property| self.check_pattern_export(exports, property)),
            NodeKind::ArrayPattern(elements) => elements
                .iter()
                .flatten()
                .try_for_each(|element| self.check_pattern_export(exports, element)),
            NodeKind::Property(property) => self.check_pattern_export(exports, &property.value),
            NodeKind::AssignmentPattern { left, .. } => self.check_pattern_export(exports, left),
            NodeKind::RestElement(argument) => self.check_pattern_export(exports, argument),
            _ => Ok(()),
        }
    }

    fn parse_export_specifiers(&mut self, exports: &mut Exports<'a>) -> Parse<Vec<Node<'a>>> {
        self.parse_braced_list(|parser| {
            let mark = parser.mark();
            let local = parser.parse_module_export_name()?;
            let exported = if parser.eat_contextual("as")? {
                parser.parse_module_export_name()?
            } else {
                local.clone()
            };
            parser.check_export(exports, specifier_name(&exported), exported.start)?;
            Ok(parser.finish(
                mark,
                NodeKind::ExportSpecifier {
                    local: Box::new(local),
                    exported: Box::new(exported),
                },
            ))
        })
    }

    /// `{ item, item }` with an optional trailing comma.
    fn parse_braced_list(
        &mut self,
        mut parse_item: impl FnMut(&mut Self) -> Parse<Node<'a>>,
    ) -> Parse<Vec<Node<'a>>> {
        let mut nodes = Vec::new();
        self.expect(Token::BraceL)?;
        while !self.eat(Token::BraceR)? {
            if !nodes.is_empty() {
                self.expect(Token::Comma)?;
                if self.after_trailing_comma(Token::BraceR)? {
                    break;
                }
            }
            nodes.push(parse_item(self)?);
        }
        Ok(nodes)
    }

    // ## Imports

    pub fn parse_import(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let mut specifiers = Vec::new();
        if self.token != Token::String {
            specifiers = self.parse_import_specifiers()?;
            self.expect_contextual("from")?;
        }
        let source = Box::new(self.parse_module_source()?);
        let attributes = self.parse_with_clause()?;
        self.semicolon()?;
        Ok(self.finish(
            mark,
            NodeKind::ImportDeclaration {
                specifiers,
                source,
                attributes,
            },
        ))
    }

    fn parse_import_specifiers(&mut self) -> Parse<Vec<Node<'a>>> {
        let mut nodes = Vec::new();
        if self.token == Token::Name {
            let mark = self.mark();
            let local = self.parse_import_binding()?;
            nodes.push(self.finish(mark, NodeKind::ImportDefaultSpecifier(local)));
            if !self.eat(Token::Comma)? {
                return Ok(nodes);
            }
        }
        if self.token == Token::Star {
            let mark = self.mark();
            self.next()?;
            self.expect_contextual("as")?;
            let local = self.parse_import_binding()?;
            nodes.push(self.finish(mark, NodeKind::ImportNamespaceSpecifier(local)));
            return Ok(nodes);
        }
        nodes.extend(self.parse_braced_list(Self::parse_import_specifier)?);
        Ok(nodes)
    }

    fn parse_import_binding(&mut self) -> Parse<Box<Node<'a>>> {
        let local = self.parse_ident(false)?;
        self.check_lval_simple(&local, Some(Binding::Lexical), None)?;
        Ok(Box::new(local))
    }

    fn parse_import_specifier(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        let imported = self.parse_module_export_name()?;
        let local = if self.eat_contextual("as")? {
            self.parse_ident(false)?
        } else {
            self.check_unreserved(&imported)?;
            imported.clone()
        };
        self.check_lval_simple(&local, Some(Binding::Lexical), None)?;
        Ok(self.finish(
            mark,
            NodeKind::ImportSpecifier {
                imported: Box::new(imported),
                local: Box::new(local),
            },
        ))
    }

    /// `with { type: "json" }`
    fn parse_with_clause(&mut self) -> Parse<Vec<Node<'a>>> {
        if self.options.ecma_version < 16 || !self.eat(Token::With)? {
            return Ok(Vec::new());
        }
        let mut keys = HashSet::new();
        self.parse_braced_list(|parser| {
            let mark = parser.mark();
            let key = if parser.token == Token::String {
                parser.parse_literal()?
            } else {
                parser.parse_ident(true)?
            };
            parser.expect(Token::Colon)?;
            let value = Box::new(parser.parse_module_source()?);
            let attribute = parser.finish(
                mark,
                NodeKind::ImportAttribute {
                    key: Box::new(key.clone()),
                    value,
                },
            );
            let name = specifier_name(&key);
            if keys.contains(&name) {
                return parser.raise(key.start, &format!("Duplicate attribute key '{name}'"));
            }
            keys.insert(name);
            Ok(attribute)
        })
    }

    fn parse_module_export_name(&mut self) -> Parse<Node<'a>> {
        if self.options.ecma_version < 13 || self.token != Token::String {
            return self.parse_ident(true);
        }
        let literal = self.parse_literal()?;
        if matches!(&literal.kind, NodeKind::Literal { value: Value::String(text), .. } if !text.is_well_formed())
        {
            return self.raise(
                literal.start,
                "An export name cannot include a lone surrogate.",
            );
        }
        Ok(literal)
    }
}
