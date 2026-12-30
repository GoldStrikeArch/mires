//! Object literals and patterns.

use std::collections::HashMap;

use mires::JsValue;

use crate::ast::{Mark, MethodKind, Node, NodeKind, Property, PropertyKind, Value};
use crate::error::Parse;
use crate::host;
use crate::parser::{DestructuringErrors, ForInit, Parser};
use crate::token::Token;

pub struct PropertyKey<'a> {
    pub key: Node<'a>,
    pub computed: bool,
}

/// What an object literal has defined so far.
#[derive(Default)]
struct PropertyClashes {
    has_proto: bool,
    /// Used before ES2015, where a property may not be defined twice.
    names: HashMap<String, Definitions>,
}

#[derive(Clone, Copy, Default)]
struct Definitions {
    init: bool,
    get: bool,
    set: bool,
}

impl<'a> Parser<'a> {
    /// Parses an object, which turns out to be a pattern if an assignment follows.
    pub fn parse_obj(
        &mut self,
        is_pattern: bool,
        mut errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let mut clashes = PropertyClashes::default();
        let mut properties = Vec::new();
        self.next()?;
        while !self.eat(Token::BraceR)? {
            if !properties.is_empty() {
                self.expect(Token::Comma)?;
                if self.options.ecma_version >= 5 && self.after_trailing_comma(Token::BraceR)? {
                    break;
                }
            }
            let property = self.parse_property(is_pattern, errors.as_deref_mut())?;
            if !is_pattern {
                self.check_prop_clash(&property, &mut clashes, errors.as_deref_mut())?;
            }
            properties.push(property);
        }
        Ok(self.finish(
            mark,
            if is_pattern {
                NodeKind::ObjectPattern(properties)
            } else {
                NodeKind::ObjectExpression(properties)
            },
        ))
    }

    fn check_prop_clash(
        &self,
        node: &Node<'a>,
        clashes: &mut PropertyClashes,
        errors: Option<&mut DestructuringErrors>,
    ) -> Parse<()> {
        let NodeKind::Property(property) = &node.kind else {
            return Ok(());
        };
        let Property {
            kind,
            method,
            shorthand,
            computed,
            key,
            ..
        } = &**property;
        if self.options.ecma_version < 6 {
            return self.check_redefinition(key, *kind, clashes);
        }
        if *computed
            || *method
            || *shorthand
            || *kind != PropertyKind::Init
            || !key.is_key("__proto__")
        {
            return Ok(());
        }
        if clashes.has_proto {
            match errors {
                Some(errors) => {
                    errors.double_proto.get_or_insert(key.start);
                }
                None => return self.raise(key.start, "Redefinition of __proto__ property"),
            }
        }
        clashes.has_proto = true;
        Ok(())
    }

    fn check_redefinition(
        &self,
        key: &Node<'a>,
        kind: PropertyKind,
        clashes: &mut PropertyClashes,
    ) -> Parse<()> {
        let name = match &key.kind {
            NodeKind::Identifier(name) => String::from(&**name),
            NodeKind::Literal {
                value: Value::String(text),
                ..
            } => text.to_string_lossy().into_owned(),
            NodeKind::Literal {
                value: Value::Number(number),
                ..
            } => host::to_string(JsValue::from(*number)).to_rust_string(),
            _ => return Ok(()),
        };
        let other = clashes.names.entry(name).or_default();
        let is_redefinition = match kind {
            PropertyKind::Init => self.strict && other.init || other.get || other.set,
            PropertyKind::Get => other.init || other.get,
            PropertyKind::Set => other.init || other.set,
        };
        if is_redefinition {
            return self.raise(key.start, "Redefinition of property");
        }
        match kind {
            PropertyKind::Init => other.init = true,
            PropertyKind::Get => other.get = true,
            PropertyKind::Set => other.set = true,
        }
        Ok(())
    }

    fn parse_property(
        &mut self,
        is_pattern: bool,
        mut errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Node<'a>> {
        let version = self.options.ecma_version;
        let mark = self.mark();
        if version >= 9 && self.eat(Token::Ellipsis)? {
            return self.parse_rest_or_spread_property(mark, is_pattern, errors);
        }
        // The start of a shorthand value. An object that cannot become a pattern has none.
        let value_mark = (is_pattern || errors.is_some()).then(|| self.mark());
        let mut is_generator = version >= 6 && !is_pattern && self.eat(Token::Star)?;
        let mut is_async = false;
        let contains_esc = self.contains_esc;
        let mut name = self.parse_property_name()?;
        if !is_pattern
            && !contains_esc
            && version >= 8
            && !is_generator
            && self.is_async_prop(&name)
        {
            is_async = true;
            is_generator = version >= 9 && self.eat(Token::Star)?;
            name = self.parse_property_name()?;
        }
        let is_special = is_generator || is_async;
        if is_special && self.token == Token::Colon {
            return self.unexpected();
        }
        let PropertyKey { key, computed } = name;
        let property = |kind, method, shorthand, key, value| Property {
            kind,
            method,
            shorthand,
            computed,
            key,
            value,
        };
        let property = if self.eat(Token::Colon)? {
            let value = if is_pattern {
                let mark = self.mark();
                let left = self.parse_binding_atom()?;
                self.parse_maybe_default(mark, left)?
            } else {
                self.parse_maybe_assign(ForInit::No, errors)?
            };
            property(PropertyKind::Init, false, false, key, value)
        } else if version >= 6 && self.token == Token::ParenL {
            if is_pattern {
                return self.unexpected();
            }
            let value = self.parse_method(is_generator, is_async, false)?;
            property(PropertyKind::Init, true, false, key, value)
        } else if let Some(kind) = accessor_kind(&key).filter(|_| {
            let ends = matches!(self.token, Token::Comma | Token::BraceR | Token::Eq);
            !is_pattern && !contains_esc && version >= 5 && !computed && !ends
        }) {
            if is_special {
                return self.unexpected();
            }
            let PropertyKey { key, computed } = self.parse_property_name()?;
            let value = self.parse_method(false, false, false)?;
            self.check_accessor_params(
                if kind == PropertyKind::Get {
                    MethodKind::Get
                } else {
                    MethodKind::Set
                },
                &value,
            )?;
            Property {
                kind,
                method: false,
                shorthand: false,
                computed,
                key,
                value,
            }
        } else if version >= 6 && !computed && key.identifier().is_some() {
            if is_special {
                return self.unexpected();
            }
            self.check_unreserved(&key)?;
            if key.is_identifier("await") && self.await_ident_pos.is_none() {
                self.await_ident_pos = value_mark.map(|mark| mark.start);
            }
            let mut value = key.clone();
            if let Some(mark) = value_mark {
                if is_pattern {
                    value = self.parse_maybe_default(mark, value)?;
                } else if self.token == Token::Eq {
                    if let Some(errors) = errors.as_deref_mut() {
                        errors.shorthand_assign.get_or_insert(self.start);
                    }
                    value = self.parse_maybe_default(mark, value)?;
                }
            }
            property(PropertyKind::Init, false, true, key, value)
        } else {
            return self.unexpected();
        };
        Ok(self.finish(mark, NodeKind::Property(Box::new(property))))
    }

    fn parse_rest_or_spread_property(
        &mut self,
        mark: Mark,
        is_pattern: bool,
        mut errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Node<'a>> {
        if is_pattern {
            let argument = Box::new(self.parse_ident(false)?);
            if self.token == Token::Comma {
                return self.raise(self.start, "Comma is not permitted after the rest element");
            }
            return Ok(self.finish(mark, NodeKind::RestElement(argument)));
        }
        let argument = Box::new(self.parse_maybe_assign(ForInit::No, errors.as_deref_mut())?);
        if let Some(errors) = errors.filter(|_| self.token == Token::Comma) {
            errors.trailing_comma.get_or_insert(self.start);
        }
        Ok(self.finish(mark, NodeKind::SpreadElement(argument)))
    }

    /// Whether the name just read is the modifier of the name that follows on the same line.
    fn is_async_prop(&self, name: &PropertyKey<'a>) -> bool {
        !name.computed
            && name.key.is_identifier("async")
            && (matches!(
                self.token,
                Token::Name | Token::Num | Token::String | Token::BracketL
            ) || self.token.keyword().is_some()
                || self.options.ecma_version >= 9 && self.token == Token::Star)
            && !self.line_break_before_token()
    }

    pub fn parse_property_name(&mut self) -> Parse<PropertyKey<'a>> {
        if self.options.ecma_version >= 6 && self.eat(Token::BracketL)? {
            let key = self.parse_maybe_assign(ForInit::No, None)?;
            self.expect(Token::BracketR)?;
            return Ok(PropertyKey {
                key,
                computed: true,
            });
        }
        let is_literal = matches!(self.token, Token::Num | Token::String);
        let key = if is_literal {
            self.parse_literal()?
        } else {
            self.parse_ident(true)?
        };
        Ok(PropertyKey {
            key,
            computed: false,
        })
    }
}

fn accessor_kind(key: &Node) -> Option<PropertyKind> {
    match key.identifier().map(|name| &**name) {
        Some("get") => Some(PropertyKind::Get),
        Some("set") => Some(PropertyKind::Set),
        _ => None,
    }
}
