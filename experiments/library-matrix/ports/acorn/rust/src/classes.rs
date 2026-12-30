//! Class declarations and expressions, and private names.

use std::borrow::Cow;
use std::mem;

use crate::ast::{Class, ClassMember, Mark, MethodKind, Node, NodeKind, OptionalChild};
use crate::error::Parse;
use crate::objects::PropertyKey;
use crate::parser::{ForInit, Parser};
use crate::scope::{Binding, PrivateElement, PrivateNames, SCOPE_CLASS_FIELD_INIT, SCOPE_SUPER};
use crate::token::{Token, TokenValue};

impl<'a> Parser<'a> {
    pub fn parse_class_declaration(&mut self, mark: Mark, nullable_id: bool) -> Parse<Node<'a>> {
        self.next()?;
        let outer_strict = mem::replace(&mut self.strict, true);
        let mut id = None;
        if self.token == Token::Name {
            let name = self.parse_ident(false)?;
            self.check_lval_simple(&name, Some(Binding::Lexical), None)?;
            id = Some(Box::new(name));
        } else if !nullable_id {
            return self.unexpected();
        }
        let class = self.parse_class_tail(id, outer_strict)?;
        Ok(self.finish(mark, NodeKind::ClassDeclaration(class)))
    }

    pub fn parse_class_expression(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        let outer_strict = mem::replace(&mut self.strict, true);
        let mut id = None;
        if self.token == Token::Name {
            let name = self.parse_ident(false)?;
            self.check_lval_simple(&name, Some(Binding::Outside), None)?;
            id = Some(Box::new(name));
        }
        let class = self.parse_class_tail(id, outer_strict)?;
        Ok(self.finish(mark, NodeKind::ClassExpression(class)))
    }

    /// Parses a class after its name.
    fn parse_class_tail(&mut self, id: OptionalChild<'a>, outer_strict: bool) -> Parse<Class<'a>> {
        let mut super_class = None;
        if self.eat(Token::Extends)? {
            super_class = Some(Box::new(self.parse_expr_subscripts(None, ForInit::No)?));
        }
        self.private_names.push(PrivateNames::default());
        let mark = self.mark();
        let mut members = Vec::new();
        let mut had_constructor = false;
        self.expect(Token::BraceL)?;
        while self.token != Token::BraceR {
            let Some(member) = self.parse_class_element(super_class.is_some())? else {
                continue;
            };
            if matches!(
                member.kind,
                NodeKind::MethodDefinition(MethodKind::Constructor, _)
            ) {
                if had_constructor {
                    return self.raise(member.start, "Duplicate constructor in the same class");
                }
                had_constructor = true;
            } else {
                self.declare_private_name(&member)?;
            }
            members.push(member);
        }
        self.strict = outer_strict;
        self.next()?;
        let body = Box::new(self.finish(mark, NodeKind::ClassBody(members)));
        self.exit_class_body()?;
        Ok(Class {
            id,
            super_class,
            body,
        })
    }

    fn parse_class_element(&mut self, constructor_allows_super: bool) -> Parse<Option<Node<'a>>> {
        if self.eat(Token::Semi)? {
            return Ok(None);
        }
        let version = self.options.ecma_version;
        let mark = self.mark();
        // A modifier that no name follows is the name itself.
        let mut key_name = None;
        let mut is_static = false;
        let mut is_async = false;
        let mut kind = MethodKind::Method;
        if self.eat_contextual("static")? {
            if version >= 13 && self.eat(Token::BraceL)? {
                return Ok(Some(self.parse_class_static_block(mark)?));
            }
            if self.is_class_element_name_start() || self.token == Token::Star {
                is_static = true;
            } else {
                key_name = Some("static");
            }
        }
        if key_name.is_none() && version >= 8 && self.eat_contextual("async")? {
            if (self.is_class_element_name_start() || self.token == Token::Star)
                && !self.can_insert_semicolon()
            {
                is_async = true;
            } else {
                key_name = Some("async");
            }
        }
        let is_generator =
            key_name.is_none() && (version >= 9 || !is_async) && self.eat(Token::Star)?;
        if key_name.is_none() && !is_async && !is_generator {
            for (name, accessor) in [("get", MethodKind::Get), ("set", MethodKind::Set)] {
                if self.eat_contextual(name)? {
                    if self.is_class_element_name_start() {
                        kind = accessor;
                    } else {
                        key_name = Some(name);
                    }
                    break;
                }
            }
        }
        let PropertyKey { key, computed } = match key_name {
            Some(name) => {
                let mark = Mark {
                    start: self.last_start,
                    loc: self.last_start_loc,
                };
                PropertyKey {
                    key: self.finish(mark, NodeKind::Identifier(Cow::Borrowed(name))),
                    computed: false,
                }
            }
            None => self.parse_class_element_name()?,
        };
        if version >= 13
            && self.token != Token::ParenL
            && kind == MethodKind::Method
            && !is_generator
            && !is_async
        {
            return Ok(Some(
                self.parse_class_field(mark, is_static, computed, key)?,
            ));
        }
        let is_constructor = !is_static && !computed && key.is_key("constructor");
        if is_constructor {
            if kind != MethodKind::Method {
                return self.raise(key.start, "Constructor can't have get/set modifier");
            }
            kind = MethodKind::Constructor;
            if is_generator {
                return self.raise(key.start, "Constructor can't be a generator");
            }
            if is_async {
                return self.raise(key.start, "Constructor can't be an async method");
            }
        } else if is_static && !computed && key.is_key("prototype") {
            return self.raise(
                key.start,
                "Classes may not have a static property named prototype",
            );
        }
        let value = self.parse_method(
            is_generator,
            is_async,
            is_constructor && constructor_allows_super,
        )?;
        self.check_accessor_params(kind, &value)?;
        let member = Box::new(ClassMember {
            is_static,
            computed,
            key,
            value: Some(value),
        });
        Ok(Some(
            self.finish(mark, NodeKind::MethodDefinition(kind, member)),
        ))
    }

    fn is_class_element_name_start(&self) -> bool {
        matches!(
            self.token,
            Token::Name | Token::PrivateId | Token::Num | Token::String | Token::BracketL
        ) || self.token.keyword().is_some()
    }

    fn parse_class_element_name(&mut self) -> Parse<PropertyKey<'a>> {
        if self.token != Token::PrivateId {
            return self.parse_property_name();
        }
        if self.value.is_word("constructor") {
            return self.raise(
                self.start,
                "Classes can't have an element named '#constructor'",
            );
        }
        Ok(PropertyKey {
            key: self.parse_private_ident()?,
            computed: false,
        })
    }

    fn parse_class_field(
        &mut self,
        mark: Mark,
        is_static: bool,
        computed: bool,
        key: Node<'a>,
    ) -> Parse<Node<'a>> {
        if !computed && key.is_key("constructor") {
            return self.raise(key.start, "Classes can't have a field named 'constructor'");
        }
        if is_static && !computed && key.is_key("prototype") {
            return self.raise(
                key.start,
                "Classes can't have a static field named 'prototype'",
            );
        }
        let mut value = None;
        if self.eat(Token::Eq)? {
            self.enter_scope(SCOPE_CLASS_FIELD_INIT | SCOPE_SUPER);
            value = Some(self.parse_maybe_assign(ForInit::No, None)?);
            self.exit_scope();
        }
        self.semicolon()?;
        Ok(self.finish(
            mark,
            NodeKind::PropertyDefinition(Box::new(ClassMember {
                is_static,
                computed,
                key,
                value,
            })),
        ))
    }

    /// Checks the parameters of a getter or setter.
    pub fn check_accessor_params(&self, kind: MethodKind, value: &Node<'a>) -> Parse<()> {
        let NodeKind::FunctionExpression(function) = &value.kind else {
            unreachable!("a method is a function")
        };
        match (kind, function.params.as_slice()) {
            (MethodKind::Get, [_, ..]) => self.raise(value.start, "getter should have no params"),
            (
                MethodKind::Set,
                [Node {
                    start,
                    kind: NodeKind::RestElement(_),
                    ..
                }],
            ) => self.raise(*start, "Setter cannot use rest params"),
            (MethodKind::Set, [] | [_, _, ..]) => {
                self.raise(value.start, "setter should have exactly one param")
            }
            _ => Ok(()),
        }
    }

    // ## Private names

    fn declare_private_name(&mut self, member: &Node<'a>) -> Parse<()> {
        let (kind, fields) = match &member.kind {
            NodeKind::MethodDefinition(kind, fields) => (*kind, fields),
            NodeKind::PropertyDefinition(fields) => (MethodKind::Method, fields),
            _ => return Ok(()),
        };
        let NodeKind::PrivateIdentifier(name) = &fields.key.kind else {
            return Ok(());
        };
        let element = match kind {
            MethodKind::Get => PrivateElement::Getter {
                is_static: fields.is_static,
            },
            MethodKind::Set => PrivateElement::Setter {
                is_static: fields.is_static,
            },
            _ => PrivateElement::Other,
        };
        let last = self.private_names.len() - 1;
        let declared = &mut self.private_names[last].declared;
        let merged = match (declared.get(name), element) {
            (None, _) => element,
            (
                Some(PrivateElement::Getter { is_static: first }),
                PrivateElement::Setter { is_static: second },
            )
            | (
                Some(PrivateElement::Setter { is_static: first }),
                PrivateElement::Getter { is_static: second },
            ) if *first == second => PrivateElement::Other,
            _ => {
                return self.raise(
                    fields.key.start,
                    &format!("Identifier '#{name}' has already been declared"),
                )
            }
        };
        declared.insert(name.clone(), merged);
        Ok(())
    }

    /// Passes the names this class did not declare on to the class around it.
    fn exit_class_body(&mut self) -> Parse<()> {
        let Some(PrivateNames { declared, used }) = self.private_names.pop() else {
            return Ok(());
        };
        for (name, start) in used {
            if declared.contains_key(&name) {
                continue;
            }
            match self.private_names.last_mut() {
                Some(outer) => outer.used.push((name, start)),
                None => {
                    return self.raise(
                        start,
                        &format!("Private field '#{name}' must be declared in an enclosing class"),
                    )
                }
            }
        }
        Ok(())
    }

    pub fn parse_private_ident(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        let name = match &self.value {
            TokenValue::Word(name) if self.token == Token::PrivateId => name.clone(),
            _ => return self.unexpected(),
        };
        self.next()?;
        match self.private_names.last_mut() {
            Some(names) => names.used.push((name.clone(), mark.start)),
            None => {
                return self.raise(
                    mark.start,
                    &format!("Private field '#{name}' must be declared in an enclosing class"),
                )
            }
        }
        Ok(self.finish(mark, NodeKind::PrivateIdentifier(name)))
    }
}
