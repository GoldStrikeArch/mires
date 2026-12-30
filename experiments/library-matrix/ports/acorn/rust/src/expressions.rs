//! Expressions down to unary operators, and identifiers. Everything that binds tighter is in
//! `subscripts`.

use std::borrow::Cow;

use crate::ast::{Child, Mark, Node, NodeKind};
use crate::error::Parse;
use crate::parser::{clear_from, DestructuringErrors, ForInit, Parser};
use crate::token::{Token, TokenValue};

/// The precedence `parse_expr_op` starts from.
const LOWEST_PRECEDENCE: i32 = -1;

impl<'a> Parser<'a> {
    // `errors` collects what is only valid in a pattern. Without it the caller knows that the
    // expression is not going to be a pattern, and the errors are reported at once.

    pub fn parse_expression(
        &mut self,
        for_init: ForInit,
        mut errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let expression = self.parse_maybe_assign(for_init, errors.as_deref_mut())?;
        if self.token != Token::Comma {
            return Ok(expression);
        }
        let mut expressions = vec![expression];
        while self.eat(Token::Comma)? {
            expressions.push(self.parse_maybe_assign(for_init, errors.as_deref_mut())?);
        }
        Ok(self.finish(mark, NodeKind::SequenceExpression(expressions)))
    }

    pub fn parse_paren_expression(&mut self) -> Parse<Node<'a>> {
        self.expect(Token::ParenL)?;
        let expression = self.parse_expression(ForInit::No, None)?;
        self.expect(Token::ParenR)?;
        Ok(expression)
    }

    /// The text of the current operator token.
    fn operator(&self) -> &'a str {
        match self.value {
            TokenValue::Operator(text) => text,
            _ => self.token.keyword().unwrap_or_default(),
        }
    }

    pub fn parse_maybe_assign(
        &mut self,
        for_init: ForInit,
        errors: Option<&mut DestructuringErrors>,
    ) -> Parse<Node<'a>> {
        if self.is_contextual("yield") {
            if self.in_generator() {
                return self.parse_yield(for_init);
            }
            // The tokenizer takes `yield` for the operator.
            self.expr_allowed = false;
        }
        let owns_errors = errors.is_none();
        let mut own_errors = DestructuringErrors::default();
        let errors = errors.unwrap_or(&mut own_errors);
        let old_paren_assign = errors.parenthesized_assign.take();
        let old_trailing_comma = errors.trailing_comma.take();
        let old_double_proto = errors.double_proto;

        let mark = self.mark();
        if matches!(self.token, Token::ParenL | Token::Name) {
            self.potential_arrow_at = Some(self.start);
            self.potential_arrow_in_for_await = for_init == ForInit::Await;
        }
        let mut left = self.parse_maybe_conditional(for_init, errors)?;
        if self.token.is_assign() {
            let operator = self.operator();
            let is_plain = self.token == Token::Eq;
            if is_plain {
                self.to_assignable(&mut left, false, Some(errors))?;
            }
            if !owns_errors {
                errors.parenthesized_assign = None;
                errors.trailing_comma = None;
                clear_from(&mut errors.shorthand_assign, left.start);
                clear_from(&mut errors.double_proto, left.start);
            }
            if is_plain {
                self.check_lval_pattern(&left, None, None)?;
            } else {
                self.check_lval_simple(&left, None, None)?;
            }
            self.next()?;
            let right = Box::new(self.parse_maybe_assign(for_init, None)?);
            errors.double_proto = old_double_proto.or(errors.double_proto);
            left = self.finish(
                mark,
                NodeKind::AssignmentExpression {
                    operator,
                    left: Box::new(left),
                    right,
                },
            );
        } else if owns_errors {
            self.check_expression_errors(errors)?;
        }
        errors.trailing_comma = old_trailing_comma.or(errors.trailing_comma);
        errors.parenthesized_assign = old_paren_assign.or(errors.parenthesized_assign);
        Ok(left)
    }

    fn parse_maybe_conditional(
        &mut self,
        for_init: ForInit,
        errors: &mut DestructuringErrors,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let test = self.parse_expr_ops(for_init, errors)?;
        if errors.has_expression_errors()
            || test.is_arrow() && test.start == mark.start
            || !self.eat(Token::Question)?
        {
            return Ok(test);
        }
        let consequent = Box::new(self.parse_maybe_assign(ForInit::No, None)?);
        self.expect(Token::Colon)?;
        let alternate = Box::new(self.parse_maybe_assign(for_init, None)?);
        Ok(self.finish(
            mark,
            NodeKind::ConditionalExpression {
                test: Box::new(test),
                consequent,
                alternate,
            },
        ))
    }

    // ## Binary operators

    fn parse_expr_ops(
        &mut self,
        for_init: ForInit,
        errors: &mut DestructuringErrors,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let expression = self.parse_maybe_unary(Some(errors), false, false, for_init)?;
        if errors.has_expression_errors() || expression.is_arrow() && expression.start == mark.start
        {
            return Ok(expression);
        }
        self.parse_expr_op(expression, mark, LOWEST_PRECEDENCE, for_init)
    }

    /// Parses the operators after `left` that bind tighter than `min_precedence`.
    fn parse_expr_op(
        &mut self,
        left: Node<'a>,
        mark: Mark,
        min_precedence: i32,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let precedence = match self.token.binary_precedence() {
            Some(precedence)
                if precedence > min_precedence
                    && (for_init == ForInit::No || self.token != Token::In) =>
            {
                precedence
            }
            _ => return Ok(left),
        };
        let is_logical = matches!(self.token, Token::LogicalOr | Token::LogicalAnd);
        let is_coalesce = self.token == Token::Coalesce;
        let operator = self.operator();
        self.next()?;
        let right_mark = self.mark();
        let operand = self.parse_maybe_unary(None, false, false, for_init)?;
        // `??` takes operands like `&&`, so that a mix of the two is noticed below.
        let right_precedence = if is_coalesce { 2 } else { precedence };
        let right = self.parse_expr_op(operand, right_mark, right_precedence, for_init)?;
        let node = self.build_binary(mark, left, right, operator, is_logical || is_coalesce)?;
        if is_logical && self.token == Token::Coalesce
            || is_coalesce && matches!(self.token, Token::LogicalOr | Token::LogicalAnd)
        {
            return self.raise(self.start, "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses");
        }
        self.parse_expr_op(node, mark, min_precedence, for_init)
    }

    fn build_binary(
        &mut self,
        mark: Mark,
        left: Node<'a>,
        right: Node<'a>,
        operator: &'a str,
        is_logical: bool,
    ) -> Parse<Node<'a>> {
        if matches!(right.kind, NodeKind::PrivateIdentifier(_)) {
            return self.raise(
                right.start,
                "Private identifier can only be left side of binary expression",
            );
        }
        let left = Box::new(left);
        let right = Box::new(right);
        let kind = if is_logical {
            NodeKind::LogicalExpression {
                operator,
                left,
                right,
            }
        } else {
            NodeKind::BinaryExpression {
                operator,
                left,
                right,
            }
        };
        Ok(self.finish(mark, kind))
    }

    // ## Unary operators

    /// `is_operand` is set below another unary operator, which `**` may not follow, and
    /// `of_update` directly below `++` or `--`.
    fn parse_maybe_unary(
        &mut self,
        mut errors: Option<&mut DestructuringErrors>,
        is_operand: bool,
        of_update: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let mut saw_unary = is_operand;
        let expression = if self.is_contextual("await") && self.can_await() {
            saw_unary = true;
            self.parse_await(for_init)?
        } else if self.token.is_prefix() {
            let is_update = self.token == Token::IncDec;
            let operator = self.operator();
            self.next()?;
            let argument = Box::new(self.parse_maybe_unary(None, true, is_update, for_init)?);
            if let Some(errors) = errors {
                self.check_expression_errors(errors)?;
            }
            if is_update {
                self.check_lval_simple(&argument, None, None)?;
                self.finish(
                    mark,
                    NodeKind::UpdateExpression {
                        operator,
                        prefix: true,
                        argument,
                    },
                )
            } else {
                self.check_delete(mark, operator, &argument)?;
                saw_unary = true;
                self.finish(mark, NodeKind::UnaryExpression { operator, argument })
            }
        } else if !is_operand && self.token == Token::PrivateId {
            if for_init != ForInit::No || self.private_names.is_empty() {
                return self.unexpected();
            }
            let name = self.parse_private_ident()?;
            if self.token != Token::In {
                return self.unexpected();
            }
            name
        } else {
            let mut expression = self.parse_expr_subscripts(errors.as_deref_mut(), for_init)?;
            if errors.is_some_and(|errors| errors.has_expression_errors()) {
                return Ok(expression);
            }
            while self.token == Token::IncDec && !self.can_insert_semicolon() {
                let operator = self.operator();
                self.check_lval_simple(&expression, None, None)?;
                self.next()?;
                expression = self.finish(
                    mark,
                    NodeKind::UpdateExpression {
                        operator,
                        prefix: false,
                        argument: Box::new(expression),
                    },
                );
            }
            expression
        };
        if of_update
            || expression.is_arrow() && expression.start == mark.start
            || !self.eat(Token::StarStar)?
        {
            return Ok(expression);
        }
        if saw_unary {
            return self.unexpected_at(self.last_start);
        }
        let right = self.parse_maybe_unary(None, false, false, for_init)?;
        self.build_binary(mark, expression, right, "**", false)
    }

    fn check_delete(&self, mark: Mark, operator: &str, argument: &Node<'a>) -> Parse<()> {
        if operator != "delete" {
            return Ok(());
        }
        if self.strict && argument.identifier().is_some() {
            return self.raise(mark.start, "Deleting local variable in strict mode");
        }
        if is_private_field_access(argument) {
            return self.raise(mark.start, "Private fields can not be deleted");
        }
        Ok(())
    }

    fn parse_yield(&mut self, for_init: ForInit) -> Parse<Node<'a>> {
        self.yield_pos.get_or_insert(self.start);
        let mark = self.mark();
        self.next()?;
        let has_argument = self.token != Token::Semi
            && !self.can_insert_semicolon()
            && (self.token == Token::Star || self.token.starts_expr());
        let mut delegate = false;
        let mut argument = None;
        if has_argument {
            delegate = self.eat(Token::Star)?;
            argument = Some(Box::new(self.parse_maybe_assign(for_init, None)?));
        }
        Ok(self.finish(mark, NodeKind::YieldExpression { delegate, argument }))
    }

    fn parse_await(&mut self, for_init: ForInit) -> Parse<Node<'a>> {
        self.await_pos.get_or_insert(self.start);
        let mark = self.mark();
        self.next()?;
        let argument: Child = Box::new(self.parse_maybe_unary(None, true, false, for_init)?);
        Ok(self.finish(mark, NodeKind::AwaitExpression(argument)))
    }

    // ## Identifiers

    /// Parses an identifier. A `liberal` one may be any word, as after a dot.
    pub fn parse_ident(&mut self, liberal: bool) -> Parse<Node<'a>> {
        let mark = self.mark();
        let name = match (&self.value, self.token) {
            (TokenValue::Word(name), Token::Name) => name.clone(),
            (_, token) => {
                let Some(keyword) = token.keyword() else {
                    return self.unexpected();
                };
                // The tokenizer opened a context for a class or function. Here the word is a name.
                let after_dot = matches!(
                    self.source.slice(self.last_start, self.last_end),
                    "." | "?."
                );
                if matches!(token, Token::Class | Token::Function) && !after_dot {
                    self.context.pop();
                }
                self.token = Token::Name;
                Cow::Borrowed(keyword)
            }
        };
        self.advance()?;
        let node = self.finish(mark, NodeKind::Identifier(name));
        if !liberal {
            self.check_unreserved(&node)?;
            if node.is_identifier("await") {
                self.await_ident_pos.get_or_insert(node.start);
            }
        }
        Ok(node)
    }

    /// Checks that a name is not reserved where it is used.
    pub fn check_unreserved(&self, node: &Node<'a>) -> Parse<()> {
        let Some(name) = node.identifier() else {
            return Ok(());
        };
        if self.in_generator() && name == "yield" {
            return self.raise(
                node.start,
                "Cannot use 'yield' as identifier inside a generator",
            );
        }
        if self.in_async() && name == "await" {
            return self.raise(
                node.start,
                "Cannot use 'await' as identifier inside an async function",
            );
        }
        // `arguments:` is a label.
        let is_arguments = name == "arguments"
            && !(node.start == self.statement_start && self.token == Token::Colon);
        if self.in_class_field_init() && is_arguments {
            return self.raise(
                node.start,
                "Cannot use 'arguments' in class field initializer",
            );
        }
        if self.in_class_static_block() && (is_arguments || name == "await") {
            return self.raise(
                node.start,
                &format!("Cannot use {name} in class static initialization block"),
            );
        }
        if self.keywords.contains(&**name) {
            return self.raise(node.start, &format!("Unexpected keyword '{name}'"));
        }
        if self.options.ecma_version < 6 && self.source.slice(node.start, node.end).contains('\\') {
            return Ok(());
        }
        if self.reserved_words.contains(name, self.strict) {
            if !self.in_async() && name == "await" {
                return self.raise(
                    node.start,
                    "Cannot use keyword 'await' outside an async function",
                );
            }
            return self.raise(node.start, &format!("The keyword '{name}' is reserved"));
        }
        Ok(())
    }
}

fn is_private_field_access(node: &Node) -> bool {
    match &node.kind {
        NodeKind::MemberExpression { property, .. } => {
            matches!(property.kind, NodeKind::PrivateIdentifier(_))
        }
        NodeKind::ChainExpression(expression) => is_private_field_access(expression),
        _ => false,
    }
}
