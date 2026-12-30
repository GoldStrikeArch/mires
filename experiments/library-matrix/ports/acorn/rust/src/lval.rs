//! Patterns: parsing them, converting expressions to them and checking what they assign to.

use std::borrow::Cow;
use std::collections::HashSet;
use std::mem;

use crate::ast::{Mark, Node, NodeKind, PropertyKind};
use crate::error::Parse;
use crate::parser::{DestructuringErrors, ForInit, Parser};
use crate::scope::Binding;
use crate::token::Token;

/// The names of a parameter list so far, if duplicates are an error.
pub type Clashes<'c, 'a> = Option<&'c mut HashSet<Cow<'a, str>>>;

impl<'a> Parser<'a> {
    // ## Conversion

    /// Turns an expression into the pattern it spells, in place. `is_binding` rules out members.
    pub fn to_assignable(
        &mut self,
        node: &mut Node<'a>,
        is_binding: bool,
        errors: Option<&DestructuringErrors>,
    ) -> Parse<()> {
        let check_pattern_errors = |parser: &Self| {
            errors.map_or(Ok(()), |errors| parser.check_pattern_errors(errors, true))
        };
        if self.options.ecma_version < 6 {
            return check_pattern_errors(self);
        }
        node.kind = match mem::replace(&mut node.kind, NodeKind::EmptyStatement) {
            NodeKind::Identifier(name) if self.in_async() && name == "await" => {
                return self.raise(
                    node.start,
                    "Cannot use 'await' as identifier inside an async function",
                );
            }
            kind @ (NodeKind::Identifier(_)
            | NodeKind::ObjectPattern(_)
            | NodeKind::ArrayPattern(_)
            | NodeKind::AssignmentPattern { .. }
            | NodeKind::RestElement(_)) => kind,
            NodeKind::ObjectExpression(mut properties) => {
                check_pattern_errors(self)?;
                for property in &mut properties {
                    self.to_assignable(property, is_binding, None)?;
                    if let NodeKind::RestElement(argument) = &property.kind {
                        if matches!(
                            argument.kind,
                            NodeKind::ArrayPattern(_) | NodeKind::ObjectPattern(_)
                        ) {
                            return self.unexpected_at(argument.start);
                        }
                    }
                }
                NodeKind::ObjectPattern(properties)
            }
            NodeKind::Property(mut property) => {
                if property.kind != PropertyKind::Init {
                    return self.raise(
                        property.key.start,
                        "Object pattern can't contain getter or setter",
                    );
                }
                self.to_assignable(&mut property.value, is_binding, None)?;
                NodeKind::Property(property)
            }
            NodeKind::ArrayExpression(mut elements) => {
                check_pattern_errors(self)?;
                for element in elements.iter_mut().flatten() {
                    self.to_assignable(element, is_binding, None)?;
                }
                self.check_last_binding(elements.last().and_then(Option::as_ref), is_binding)?;
                NodeKind::ArrayPattern(elements)
            }
            NodeKind::SpreadElement(mut argument) => {
                self.to_assignable(&mut argument, is_binding, None)?;
                if matches!(argument.kind, NodeKind::AssignmentPattern { .. }) {
                    return self.raise(argument.start, "Rest elements cannot have a default value");
                }
                NodeKind::RestElement(argument)
            }
            NodeKind::AssignmentExpression {
                operator,
                mut left,
                right,
            } => {
                if operator != "=" {
                    return self.raise(
                        left.end,
                        "Only '=' operator can be used for specifying default value.",
                    );
                }
                self.to_assignable(&mut left, is_binding, None)?;
                NodeKind::AssignmentPattern { left, right }
            }
            NodeKind::ChainExpression(_) => {
                return self.raise(
                    node.start,
                    "Optional chaining cannot appear in left-hand side",
                )
            }
            kind @ NodeKind::MemberExpression { .. } if !is_binding => kind,
            _ => return self.raise(node.start, "Assigning to rvalue"),
        };
        Ok(())
    }

    /// Converts the parameters of an arrow function.
    pub fn to_assignable_params(&mut self, params: &mut [Node<'a>]) -> Parse<()> {
        for param in &mut *params {
            self.to_assignable(param, true, None)?;
        }
        self.check_last_binding(params.last(), true)
    }

    /// ES2015 allows only a name after the dots of a rest binding.
    fn check_last_binding(&self, last: Option<&Node<'a>>, is_binding: bool) -> Parse<()> {
        match last {
            Some(Node {
                kind: NodeKind::RestElement(argument),
                ..
            }) if self.options.ecma_version == 6
                && is_binding
                && argument.identifier().is_none() =>
            {
                self.unexpected_at(argument.start)
            }
            _ => Ok(()),
        }
    }

    // ## Parsing

    pub fn parse_spread(&mut self, errors: Option<&mut DestructuringErrors>) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        let argument = Box::new(self.parse_maybe_assign(ForInit::No, errors)?);
        Ok(self.finish(mark, NodeKind::SpreadElement(argument)))
    }

    pub fn parse_rest_binding(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        if self.options.ecma_version == 6 && self.token != Token::Name {
            return self.unexpected();
        }
        let argument = Box::new(self.parse_binding_atom()?);
        Ok(self.finish(mark, NodeKind::RestElement(argument)))
    }

    pub fn parse_binding_atom(&mut self) -> Parse<Node<'a>> {
        match self.token {
            Token::BracketL if self.options.ecma_version >= 6 => {
                let mark = self.mark();
                self.next()?;
                let elements = self.parse_binding_list(Token::BracketR, Some(|| None), true)?;
                Ok(self.finish(mark, NodeKind::ArrayPattern(elements)))
            }
            Token::BraceL if self.options.ecma_version >= 6 => self.parse_obj(true, None),
            _ => self.parse_ident(false),
        }
    }

    /// Only array patterns have a `hole`.
    pub fn parse_binding_list<E: From<Node<'a>>>(
        &mut self,
        close: Token,
        hole: Option<fn() -> E>,
        allow_trailing_comma: bool,
    ) -> Parse<Vec<E>> {
        let mut elements = Vec::new();
        let mut first = true;
        while !self.eat(close)? {
            if !mem::take(&mut first) {
                self.expect(Token::Comma)?;
            }
            if let Some(hole) = hole.filter(|_| self.token == Token::Comma) {
                elements.push(hole());
            } else if allow_trailing_comma && self.after_trailing_comma(close)? {
                break;
            } else if self.token == Token::Ellipsis {
                elements.push(self.parse_rest_binding()?.into());
                if self.token == Token::Comma {
                    return self.raise(self.start, "Comma is not permitted after the rest element");
                }
                self.expect(close)?;
                break;
            } else {
                let mark = self.mark();
                let left = self.parse_binding_atom()?;
                elements.push(self.parse_maybe_default(mark, left)?.into());
            }
        }
        Ok(elements)
    }

    /// Parses the default value of a binding, if it has one.
    pub fn parse_maybe_default(&mut self, mark: Mark, left: Node<'a>) -> Parse<Node<'a>> {
        if self.options.ecma_version < 6 || !self.eat(Token::Eq)? {
            return Ok(left);
        }
        let right = Box::new(self.parse_maybe_assign(ForInit::No, None)?);
        Ok(self.finish(
            mark,
            NodeKind::AssignmentPattern {
                left: Box::new(left),
                right,
            },
        ))
    }

    // ## Checks

    /// Checks one target of a binding, or of an assignment if `binding` is `None`.
    pub fn check_lval_simple(
        &mut self,
        node: &Node<'a>,
        binding: Option<Binding>,
        clashes: Clashes<'_, 'a>,
    ) -> Parse<()> {
        match &node.kind {
            NodeKind::Identifier(name) => {
                if self.strict && self.reserved_words.strict_bind.contains(&**name) {
                    let action = if binding.is_some() {
                        "Binding"
                    } else {
                        "Assigning to"
                    };
                    return self.raise(node.start, &format!("{action} {name} in strict mode"));
                }
                let Some(binding) = binding else {
                    return Ok(());
                };
                if binding == Binding::Lexical && name == "let" {
                    return self.raise(node.start, "let is disallowed as a lexically bound name");
                }
                if clashes.is_some_and(|names| !names.insert(name.clone())) {
                    return self.raise(node.start, "Argument name clash");
                }
                self.declare_name(name, binding, node.start)
            }
            NodeKind::ChainExpression(_) => self.raise(
                node.start,
                "Optional chaining cannot appear in left-hand side",
            ),
            NodeKind::MemberExpression { .. } if binding.is_some() => {
                self.raise(node.start, "Binding member expression")
            }
            NodeKind::MemberExpression { .. } => Ok(()),
            _ => self.raise(
                node.start,
                if binding.is_some() {
                    "Binding rvalue"
                } else {
                    "Assigning to rvalue"
                },
            ),
        }
    }

    pub fn check_lval_pattern(
        &mut self,
        node: &Node<'a>,
        binding: Option<Binding>,
        mut clashes: Clashes<'_, 'a>,
    ) -> Parse<()> {
        match &node.kind {
            NodeKind::ObjectPattern(properties) => {
                for property in properties {
                    self.check_lval_inner_pattern(property, binding, clashes.as_deref_mut())?;
                }
                Ok(())
            }
            NodeKind::ArrayPattern(elements) => {
                for element in elements.iter().flatten() {
                    self.check_lval_inner_pattern(element, binding, clashes.as_deref_mut())?;
                }
                Ok(())
            }
            _ => self.check_lval_simple(node, binding, clashes),
        }
    }

    pub fn check_lval_inner_pattern(
        &mut self,
        node: &Node<'a>,
        binding: Option<Binding>,
        clashes: Clashes<'_, 'a>,
    ) -> Parse<()> {
        match &node.kind {
            NodeKind::Property(property) => {
                self.check_lval_inner_pattern(&property.value, binding, clashes)
            }
            NodeKind::AssignmentPattern { left, .. } => {
                self.check_lval_pattern(left, binding, clashes)
            }
            NodeKind::RestElement(argument) => self.check_lval_pattern(argument, binding, clashes),
            _ => self.check_lval_pattern(node, binding, clashes),
        }
    }
}
