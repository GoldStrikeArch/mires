//! Member accesses, calls and the atoms they apply to.

use std::borrow::Cow;

use crate::ast::{Mark, Node, NodeKind, Value};
use crate::context::TokContext;
use crate::error::Parse;
use crate::parser::{clear_from, DestructuringErrors, ForInit, Parser};
use crate::text::Text;
use crate::token::{Token, TokenValue};

impl<'a> Parser<'a> {
    pub fn parse_expr_subscripts(
        &mut self,
        mut errors: Option<&mut DestructuringErrors>,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let (old_double_proto, old_shorthand_assign) = match errors.as_deref_mut() {
            Some(errors) => (errors.double_proto.take(), errors.shorthand_assign.take()),
            None => (None, None),
        };
        let atom = self.parse_expr_atom(errors.as_deref_mut(), for_init, false)?;
        if atom.is_arrow() && self.source.slice(self.last_start, self.last_end) != ")" {
            return Ok(atom);
        }
        let atom_end = atom.end;
        let result = self.parse_subscripts(atom, mark, false, for_init)?;
        if let Some(errors) = errors {
            if result.end > atom_end {
                self.check_expression_errors(errors)?;
                clear_from(&mut errors.parenthesized_assign, result.start);
                clear_from(&mut errors.parenthesized_bind, result.start);
                clear_from(&mut errors.trailing_comma, result.start);
            }
            errors.double_proto = old_double_proto.or(errors.double_proto);
            errors.shorthand_assign = old_shorthand_assign.or(errors.shorthand_assign);
        }
        Ok(result)
    }

    fn parse_subscripts(
        &mut self,
        atom: Node<'a>,
        mark: Mark,
        no_calls: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        // `async(..)` with nothing but the name before the parenthesis may be an arrow function.
        let mut maybe_async_arrow = self.options.ecma_version >= 8
            && atom.is_identifier("async")
            && self.last_end == atom.end
            && !self.can_insert_semicolon()
            && atom.end - atom.start == 5
            && self.potential_arrow_at == Some(atom.start);
        let mut in_optional_chain = false;
        let mut base = atom;
        loop {
            let base_end = base.end;
            let element = self.parse_subscript(
                base,
                mark,
                no_calls,
                maybe_async_arrow,
                in_optional_chain,
                for_init,
            )?;
            in_optional_chain |= matches!(
                element.kind,
                NodeKind::MemberExpression { optional: true, .. }
                    | NodeKind::CallExpression { optional: true, .. }
            );
            if element.end != base_end && !element.is_arrow() {
                base = element;
                maybe_async_arrow = false;
                continue;
            }
            if in_optional_chain {
                return Ok(self.finish(mark, NodeKind::ChainExpression(Box::new(element))));
            }
            return Ok(element);
        }
    }

    /// Parses one member access, call or template after `base`, or returns it as it is.
    fn parse_subscript(
        &mut self,
        base: Node<'a>,
        mark: Mark,
        no_calls: bool,
        maybe_async_arrow: bool,
        in_optional_chain: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let optional = self.options.ecma_version >= 11 && self.eat(Token::QuestionDot)?;
        if no_calls && optional {
            return self.raise(
                self.last_start,
                "Optional chaining cannot appear in the callee of new expressions",
            );
        }
        let computed = self.eat(Token::BracketL)?;
        if computed
            || optional && !matches!(self.token, Token::ParenL | Token::BackQuote)
            || self.eat(Token::Dot)?
        {
            let property = if computed {
                let property = self.parse_expression(ForInit::No, None)?;
                self.expect(Token::BracketR)?;
                property
            } else if self.token == Token::PrivateId && !matches!(base.kind, NodeKind::Super) {
                self.parse_private_ident()?
            } else {
                self.parse_ident(true)?
            };
            let kind = NodeKind::MemberExpression {
                object: Box::new(base),
                property: Box::new(property),
                computed,
                optional,
            };
            return Ok(self.finish(mark, kind));
        }
        if !no_calls && self.eat(Token::ParenL)? {
            return self.parse_call(
                base,
                mark,
                maybe_async_arrow && !optional,
                optional,
                for_init,
            );
        }
        if self.token == Token::BackQuote {
            if optional || in_optional_chain {
                return self.raise(
                    self.start,
                    "Optional chaining cannot appear in the tag of tagged template expressions",
                );
            }
            let quasi = Box::new(self.parse_template(true)?);
            return Ok(self.finish(
                mark,
                NodeKind::TaggedTemplateExpression {
                    tag: Box::new(base),
                    quasi,
                },
            ));
        }
        Ok(base)
    }

    /// Parses the arguments of a call, or the rest of an async arrow function.
    fn parse_call(
        &mut self,
        callee: Node<'a>,
        mark: Mark,
        maybe_async_arrow: bool,
        optional: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let mut errors = DestructuringErrors::default();
        let outer = self.take_yield_await_positions();
        let arguments = self.parse_arguments(Some(&mut errors))?;
        if maybe_async_arrow && !self.can_insert_semicolon() && self.eat(Token::Arrow)? {
            self.check_pattern_errors(&errors, false)?;
            self.check_yield_await_in_default_params()?;
            if let Some(pos) = self.await_ident_pos {
                return self.raise(
                    pos,
                    "Cannot use 'await' as identifier inside an async function",
                );
            }
            self.restore_yield_await_positions(outer);
            return self.parse_arrow_expression(mark, arguments, true, for_init);
        }
        self.check_expression_errors(&errors)?;
        self.merge_yield_await_positions(outer);
        Ok(self.finish(
            mark,
            NodeKind::CallExpression {
                callee: Box::new(callee),
                arguments,
                optional,
            },
        ))
    }

    fn parse_arguments(
        &mut self,
        errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Vec<Node<'a>>> {
        self.parse_expr_list(Token::ParenR, self.options.ecma_version >= 8, None, errors)
    }

    /// Parses the elements of an array or the arguments of a call. Only arrays have a `hole`.
    fn parse_expr_list<E: From<Node<'a>>>(
        &mut self,
        close: Token,
        allow_trailing_comma: bool,
        hole: Option<fn() -> E>,
        mut errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Vec<E>> {
        let mut elements = Vec::new();
        while !self.eat(close)? {
            if !elements.is_empty() {
                self.expect(Token::Comma)?;
                if allow_trailing_comma && self.after_trailing_comma(close)? {
                    break;
                }
            }
            if let Some(hole) = hole.filter(|_| self.token == Token::Comma) {
                elements.push(hole());
            } else if self.token == Token::Ellipsis {
                elements.push(self.parse_spread(errors.as_deref_mut())?.into());
                if let Some(errors) = errors.as_deref_mut().filter(|_| self.token == Token::Comma) {
                    errors.trailing_comma.get_or_insert(self.start);
                }
            } else {
                elements.push(
                    self.parse_maybe_assign(ForInit::No, errors.as_deref_mut())?
                        .into(),
                );
            }
        }
        Ok(elements)
    }

    // ## Atoms

    fn parse_expr_atom(
        &mut self,
        errors: Option<&mut DestructuringErrors>,
        for_init: ForInit,
        for_new: bool,
    ) -> Parse<Node<'a>> {
        // The tokenizer took the start of a regular expression for a division.
        if self.token == Token::Slash {
            self.read_regexp()?;
        }
        let mark = self.mark();
        match self.token {
            Token::Super => self.parse_super(),
            Token::This => {
                self.next()?;
                Ok(self.finish(mark, NodeKind::ThisExpression))
            }
            Token::Name => self.parse_name_or_arrow(for_init),
            Token::RegExp | Token::Num | Token::String => self.parse_literal(),
            Token::Null => self.parse_constant(Value::Null, "null"),
            Token::True => self.parse_constant(Value::Boolean(true), "true"),
            Token::False => self.parse_constant(Value::Boolean(false), "false"),
            Token::ParenL => {
                let can_be_arrow = self.potential_arrow_at == Some(self.start);
                let expression =
                    self.parse_paren_and_distinguish_expression(can_be_arrow, for_init)?;
                if let Some(errors) = errors {
                    if !matches!(
                        expression.kind,
                        NodeKind::Identifier(_) | NodeKind::MemberExpression { .. }
                    ) {
                        errors.parenthesized_assign.get_or_insert(mark.start);
                    }
                    errors.parenthesized_bind.get_or_insert(mark.start);
                }
                Ok(expression)
            }
            Token::BracketL => {
                self.next()?;
                let elements =
                    self.parse_expr_list(Token::BracketR, true, Some(|| None), errors)?;
                Ok(self.finish(mark, NodeKind::ArrayExpression(elements)))
            }
            Token::BraceL => {
                self.override_context(TokContext::BraceExpr);
                self.parse_obj(false, errors)
            }
            Token::Function => {
                self.next()?;
                self.parse_function(mark, None, false)
            }
            Token::Class => self.parse_class_expression(),
            Token::New => self.parse_new(),
            Token::BackQuote => self.parse_template(false),
            Token::Import if self.options.ecma_version >= 11 => self.parse_expr_import(for_new),
            _ => self.unexpected(),
        }
    }

    fn parse_super(&mut self) -> Parse<Node<'a>> {
        if !self.allow_super() {
            return self.raise(self.start, "'super' keyword outside a method");
        }
        let mark = self.mark();
        self.next()?;
        // `super` must be followed by a call or a member access.
        match self.token {
            Token::ParenL if !self.allow_direct_super() => {
                self.raise(mark.start, "super() call outside constructor of a subclass")
            }
            Token::Dot | Token::BracketL | Token::ParenL => Ok(self.finish(mark, NodeKind::Super)),
            _ => self.unexpected(),
        }
    }

    /// Parses a name, an arrow function with one bare parameter, or an async function.
    fn parse_name_or_arrow(&mut self, for_init: ForInit) -> Parse<Node<'a>> {
        let can_be_arrow = self.potential_arrow_at == Some(self.start);
        let mark = self.mark();
        let contains_esc = self.contains_esc;
        let id = self.parse_ident(false)?;
        let is_async = self.options.ecma_version >= 8 && !contains_esc && id.is_identifier("async");
        if is_async && self.token == Token::Function && !self.can_insert_semicolon() {
            self.override_context(TokContext::FunctionExpr);
            self.next()?;
            return self.parse_function(mark, None, true);
        }
        if can_be_arrow && !self.can_insert_semicolon() {
            if self.eat(Token::Arrow)? {
                return self.parse_arrow_expression(mark, vec![id], false, for_init);
            }
            let is_for_await_of =
                self.potential_arrow_in_for_await && !self.contains_esc && self.value.is_word("of");
            if is_async && self.token == Token::Name && !is_for_await_of {
                let param = self.parse_ident(false)?;
                if self.can_insert_semicolon() || !self.eat(Token::Arrow)? {
                    return self.unexpected();
                }
                return self.parse_arrow_expression(mark, vec![param], true, for_init);
            }
        }
        Ok(id)
    }

    /// Parses the number, string or regular expression that is the current token.
    pub fn parse_literal(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        let raw = self.source.slice(self.start, self.end);
        let TokenValue::Literal(value) = std::mem::replace(&mut self.value, TokenValue::None)
        else {
            unreachable!("literal tokens have a value")
        };
        self.next()?;
        Ok(self.finish(mark, NodeKind::Literal { value, raw }))
    }

    fn parse_constant(&mut self, value: Value<'a>, raw: &'static str) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        Ok(self.finish(mark, NodeKind::Literal { value, raw }))
    }

    /// Parses a parenthesized expression or an arrow function with parenthesized parameters.
    fn parse_paren_and_distinguish_expression(
        &mut self,
        can_be_arrow: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        if self.options.ecma_version < 6 {
            return self.parse_paren_expression();
        }
        let mark = self.mark();
        self.next()?;
        let inner_mark = self.mark();
        let mut expressions = Vec::new();
        let mut last_is_comma = false;
        let mut spread_start = None;
        let mut errors = DestructuringErrors::default();
        // The positions of the identifier `await` stay as they are, for an async arrow around this.
        let outer_yield_pos = self.yield_pos.take();
        let outer_await_pos = self.await_pos.take();
        while self.token != Token::ParenR {
            if !expressions.is_empty() {
                self.expect(Token::Comma)?;
            }
            if self.options.ecma_version >= 8 && self.token == Token::ParenR {
                last_is_comma = true;
                break;
            }
            if self.token == Token::Ellipsis {
                spread_start = Some(self.start);
                expressions.push(self.parse_rest_binding()?);
                if self.token == Token::Comma {
                    return self.raise(self.start, "Comma is not permitted after the rest element");
                }
                break;
            }
            expressions.push(self.parse_maybe_assign(ForInit::No, Some(&mut errors))?);
        }
        let inner_end = self.last_end;
        let inner_end_loc = self.last_end_loc;
        self.expect(Token::ParenR)?;
        if can_be_arrow && !self.can_insert_semicolon() && self.eat(Token::Arrow)? {
            self.check_pattern_errors(&errors, false)?;
            self.check_yield_await_in_default_params()?;
            self.yield_pos = outer_yield_pos;
            self.await_pos = outer_await_pos;
            return self.parse_arrow_expression(mark, expressions, false, for_init);
        }
        if expressions.is_empty() || last_is_comma {
            return self.unexpected_at(self.last_start);
        }
        if let Some(pos) = spread_start {
            return self.unexpected_at(pos);
        }
        self.check_expression_errors(&errors)?;
        self.yield_pos = outer_yield_pos.or(self.yield_pos);
        self.await_pos = outer_await_pos.or(self.await_pos);
        match expressions.pop() {
            Some(expression) if expressions.is_empty() => Ok(expression),
            last => {
                expressions.extend(last);
                Ok(self.finish_at(
                    inner_mark,
                    NodeKind::SequenceExpression(expressions),
                    inner_end,
                    inner_end_loc,
                ))
            }
        }
    }

    // ## `import` and `new`

    fn parse_meta_keyword(&self, mark: Mark, name: &'static str) -> Box<Node<'a>> {
        Box::new(self.finish(mark, NodeKind::Identifier(Cow::Borrowed(name))))
    }

    fn parse_expr_import(&mut self, for_new: bool) -> Parse<Node<'a>> {
        let mark = self.mark();
        if self.contains_esc {
            return self.raise(self.start, "Escape sequence in keyword import");
        }
        self.next()?;
        match self.token {
            Token::ParenL if !for_new => self.parse_dynamic_import(mark),
            Token::Dot => self.parse_import_meta(mark),
            _ => self.unexpected(),
        }
    }

    fn parse_dynamic_import(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let source = Box::new(self.parse_maybe_assign(ForInit::No, None)?);
        let mut options = None;
        if !self.eat(Token::ParenR)? {
            if self.options.ecma_version < 16 {
                let error_pos = self.start;
                if self.eat(Token::Comma)? && self.eat(Token::ParenR)? {
                    return self.raise(error_pos, "Trailing comma is not allowed in import()");
                }
                return self.unexpected_at(error_pos);
            }
            self.expect(Token::Comma)?;
            if !self.after_trailing_comma(Token::ParenR)? {
                options = Some(Box::new(self.parse_maybe_assign(ForInit::No, None)?));
                if !self.eat(Token::ParenR)? {
                    self.expect(Token::Comma)?;
                    if !self.after_trailing_comma(Token::ParenR)? {
                        return self.unexpected();
                    }
                }
            }
        }
        Ok(self.finish(mark, NodeKind::ImportExpression { source, options }))
    }

    fn parse_import_meta(&mut self, mark: Mark) -> Parse<Node<'a>> {
        let meta = self.parse_meta_keyword(mark, "import");
        self.next()?;
        let contains_esc = self.contains_esc;
        let property = Box::new(self.parse_ident(true)?);
        if !property.is_identifier("meta") {
            return self.raise(
                property.start,
                "The only valid meta property for import is 'import.meta'",
            );
        }
        if contains_esc {
            return self.raise(
                mark.start,
                "'import.meta' must not contain escaped characters",
            );
        }
        if !self.options.in_module {
            return self.raise(mark.start, "Cannot use 'import.meta' outside a module");
        }
        Ok(self.finish(mark, NodeKind::MetaProperty { meta, property }))
    }

    /// Parses `new` with its callee, whose calls belong to the arguments, or `new.target`.
    fn parse_new(&mut self) -> Parse<Node<'a>> {
        if self.contains_esc {
            return self.raise(self.start, "Escape sequence in keyword new");
        }
        let mark = self.mark();
        self.next()?;
        if self.options.ecma_version >= 6 && self.token == Token::Dot {
            return self.parse_new_target(mark);
        }
        let callee_mark = self.mark();
        let atom = self.parse_expr_atom(None, ForInit::No, true)?;
        let callee = Box::new(self.parse_subscripts(atom, callee_mark, true, ForInit::No)?);
        if matches!(callee.kind, NodeKind::Super) {
            return self.raise(callee_mark.start, "Invalid use of 'super'");
        }
        let arguments = if self.eat(Token::ParenL)? {
            self.parse_arguments(None)?
        } else {
            Vec::new()
        };
        Ok(self.finish(mark, NodeKind::NewExpression { callee, arguments }))
    }

    fn parse_new_target(&mut self, mark: Mark) -> Parse<Node<'a>> {
        let meta = self.parse_meta_keyword(mark, "new");
        self.next()?;
        let contains_esc = self.contains_esc;
        let property = Box::new(self.parse_ident(true)?);
        if !property.is_identifier("target") {
            return self.raise(
                property.start,
                "The only valid meta property for new is 'new.target'",
            );
        }
        if contains_esc {
            return self.raise(
                mark.start,
                "'new.target' must not contain escaped characters",
            );
        }
        if !self.allow_new_target() {
            return self.raise(
                mark.start,
                "'new.target' can only be used in functions and class static block",
            );
        }
        Ok(self.finish(mark, NodeKind::MetaProperty { meta, property }))
    }

    // ## Templates

    fn parse_template(&mut self, is_tagged: bool) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        let mut expressions = Vec::new();
        let mut quasis = Vec::new();
        loop {
            let (element, is_tail) = self.parse_template_element(is_tagged)?;
            quasis.push(element);
            if is_tail {
                break;
            }
            if self.token == Token::Eof {
                return self.raise(self.pos, "Unterminated template literal");
            }
            self.expect(Token::DollarBraceL)?;
            expressions.push(self.parse_expression(ForInit::No, None)?);
            self.expect(Token::BraceR)?;
        }
        self.next()?;
        Ok(self.finish(
            mark,
            NodeKind::TemplateLiteral {
                quasis,
                expressions,
            },
        ))
    }

    fn parse_template_element(&mut self, is_tagged: bool) -> Parse<(Node<'a>, bool)> {
        let mark = self.mark();
        let (raw, cooked): (_, Option<Text>) =
            match std::mem::replace(&mut self.value, TokenValue::None) {
                TokenValue::InvalidTemplate(_) if !is_tagged => {
                    return self.raise(
                        self.start,
                        "Bad escape sequence in untagged template literal",
                    );
                }
                TokenValue::InvalidTemplate(raw) => (raw, None),
                TokenValue::Template(cooked) => {
                    (self.source.slice(self.start, self.end), Some(cooked))
                }
                // The source ended after a substitution. The caller reports it.
                _ => ("", None),
            };
        self.next()?;
        let tail = self.token == Token::BackQuote;
        Ok((
            self.finish(
                mark,
                NodeKind::TemplateElement {
                    raw: with_line_feeds(raw),
                    cooked,
                    tail,
                },
            ),
            tail,
        ))
    }
}

/// Template text has its line breaks normalized.
fn with_line_feeds(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}
