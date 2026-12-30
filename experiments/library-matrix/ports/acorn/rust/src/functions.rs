//! Functions, methods and arrow functions.

use std::borrow::Cow;
use std::collections::HashSet;
use std::mem;

use crate::ast::{Function, Mark, Node, NodeKind, OptionalChild};
use crate::error::Parse;
use crate::parser::{ForInit, Parser};
use crate::scope::{function_flags, Binding, SCOPE_ARROW, SCOPE_DIRECT_SUPER, SCOPE_SUPER};
use crate::token::Token;

/// Where a function statement appears.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FunctionStatement {
    Declaration,
    /// The body of an `if` or a label, which declares nothing.
    Hanging,
    /// The name is optional after `export default`.
    ExportDefault,
}

/// The positions a function's parameters and body start without.
pub struct YieldAwaitPositions {
    yield_pos: Option<usize>,
    await_pos: Option<usize>,
    await_ident_pos: Option<usize>,
}

/// What distinguishes the kinds of function when their bodies are parsed.
struct BodyOptions {
    is_arrow: bool,
    is_method: bool,
    for_init: ForInit,
}

impl<'a> Parser<'a> {
    pub fn take_yield_await_positions(&mut self) -> YieldAwaitPositions {
        YieldAwaitPositions {
            yield_pos: self.yield_pos.take(),
            await_pos: self.await_pos.take(),
            await_ident_pos: self.await_ident_pos.take(),
        }
    }

    pub fn restore_yield_await_positions(&mut self, outer: YieldAwaitPositions) {
        self.yield_pos = outer.yield_pos;
        self.await_pos = outer.await_pos;
        self.await_ident_pos = outer.await_ident_pos;
    }

    /// Restores the outer positions but keeps the inner ones where there were none.
    pub fn merge_yield_await_positions(&mut self, outer: YieldAwaitPositions) {
        self.yield_pos = outer.yield_pos.or(self.yield_pos);
        self.await_pos = outer.await_pos.or(self.await_pos);
        self.await_ident_pos = outer.await_ident_pos.or(self.await_ident_pos);
    }

    /// Parses a function after its keyword.
    pub fn parse_function(
        &mut self,
        mark: Mark,
        statement: Option<FunctionStatement>,
        is_async: bool,
    ) -> Parse<Node<'a>> {
        let version = self.options.ecma_version;
        let mut generator = false;
        if version >= 9 || version >= 6 && !is_async {
            if self.token == Token::Star && statement == Some(FunctionStatement::Hanging) {
                return self.unexpected();
            }
            generator = self.eat(Token::Star)?;
        }
        let mut id: OptionalChild = None;
        if statement.is_some_and(|statement| {
            statement != FunctionStatement::ExportDefault || self.token == Token::Name
        }) {
            let name = self.parse_ident(false)?;
            if statement != Some(FunctionStatement::Hanging) {
                let is_special = self.strict || generator || is_async;
                let binding = if is_special {
                    self.strict_function_binding()
                } else {
                    Binding::Function
                };
                self.check_lval_simple(&name, Some(binding), None)?;
            }
            id = Some(Box::new(name));
        }
        let outer = self.take_yield_await_positions();
        self.enter_scope(function_flags(is_async, generator));
        if statement.is_none() && self.token == Token::Name {
            id = Some(Box::new(self.parse_ident(false)?));
        }
        let params = self.parse_function_params()?;
        let options = BodyOptions {
            is_arrow: false,
            is_method: false,
            for_init: ForInit::No,
        };
        let (body, expression) = self.parse_function_body(mark, id.as_deref(), &params, options)?;
        self.restore_yield_await_positions(outer);
        let function = Box::new(Function {
            id,
            generator,
            is_async,
            expression,
            params,
            body: Box::new(body),
        });
        let kind = if statement.is_some() {
            NodeKind::FunctionDeclaration(function)
        } else {
            NodeKind::FunctionExpression(function)
        };
        Ok(self.finish(mark, kind))
    }

    fn parse_function_params(&mut self) -> Parse<Vec<Node<'a>>> {
        self.expect(Token::ParenL)?;
        let params =
            self.parse_binding_list(Token::ParenR, None, self.options.ecma_version >= 8)?;
        self.check_yield_await_in_default_params()?;
        Ok(params)
    }

    /// Parses the parameters and body of an object or class method.
    pub fn parse_method(
        &mut self,
        generator: bool,
        is_async: bool,
        allow_direct_super: bool,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        let outer = self.take_yield_await_positions();
        let direct_super = if allow_direct_super {
            SCOPE_DIRECT_SUPER
        } else {
            0
        };
        self.enter_scope(function_flags(is_async, generator) | SCOPE_SUPER | direct_super);
        let params = self.parse_function_params()?;
        let options = BodyOptions {
            is_arrow: false,
            is_method: true,
            for_init: ForInit::No,
        };
        let (body, expression) = self.parse_function_body(mark, None, &params, options)?;
        self.restore_yield_await_positions(outer);
        let function = Function {
            id: None,
            generator,
            is_async,
            expression,
            params,
            body: Box::new(body),
        };
        Ok(self.finish(mark, NodeKind::FunctionExpression(Box::new(function))))
    }

    /// Parses an arrow function after its arrow. The parameters were parsed as expressions.
    pub fn parse_arrow_expression(
        &mut self,
        mark: Mark,
        mut params: Vec<Node<'a>>,
        is_async: bool,
        for_init: ForInit,
    ) -> Parse<Node<'a>> {
        let outer = self.take_yield_await_positions();
        self.enter_scope(function_flags(is_async, false) | SCOPE_ARROW);
        self.to_assignable_params(&mut params)?;
        let options = BodyOptions {
            is_arrow: true,
            is_method: false,
            for_init,
        };
        let (body, expression) = self.parse_function_body(mark, None, &params, options)?;
        self.restore_yield_await_positions(outer);
        let function = Function {
            id: None,
            generator: false,
            is_async,
            expression,
            params,
            body: Box::new(body),
        };
        Ok(self.finish(mark, NodeKind::ArrowFunctionExpression(Box::new(function))))
    }

    /// Returns the body and whether it is an expression. Checks the parameters too: a directive in
    /// the body decides the mode they are read in.
    fn parse_function_body(
        &mut self,
        mark: Mark,
        id: Option<&Node<'a>>,
        params: &[Node<'a>],
        options: BodyOptions,
    ) -> Parse<(Node<'a>, bool)> {
        if options.is_arrow && self.token != Token::BraceL {
            let body = self.parse_maybe_assign(options.for_init, None)?;
            self.check_params(params, false)?;
            self.exit_scope();
            return Ok((body, true));
        }
        let outer_strict = self.strict;
        let non_simple = self.options.ecma_version >= 7 && !is_simple_param_list(params);
        let mut use_strict = false;
        if !outer_strict || non_simple {
            use_strict = self.strict_directive(self.end);
            if use_strict && non_simple {
                return self.raise(
                    mark.start,
                    "Illegal 'use strict' directive in function with non-simple parameter list",
                );
            }
        }
        let outer_labels = mem::take(&mut self.labels);
        if use_strict {
            self.strict = true;
        }
        let allow_duplicates = !outer_strict
            && !use_strict
            && !options.is_arrow
            && !options.is_method
            && is_simple_param_list(params);
        self.check_params(params, allow_duplicates)?;
        if let Some(id) = id.filter(|_| self.strict) {
            self.check_lval_simple(id, Some(Binding::Outside), None)?;
        }
        let mut body = self.parse_block(self.mark(), false, use_strict && !outer_strict)?;
        if let NodeKind::BlockStatement(statements) = &mut body.kind {
            self.adapt_directive_prologue(statements);
        }
        self.labels = outer_labels;
        self.exit_scope();
        Ok((body, false))
    }

    fn check_params(&mut self, params: &[Node<'a>], allow_duplicates: bool) -> Parse<()> {
        let mut names: HashSet<Cow<'a, str>> = HashSet::new();
        for param in params {
            self.check_lval_inner_pattern(
                param,
                Some(Binding::Var),
                if allow_duplicates {
                    None
                } else {
                    Some(&mut names)
                },
            )?;
        }
        Ok(())
    }
}

fn is_simple_param_list(params: &[Node]) -> bool {
    params
        .iter()
        .all(|param| matches!(param.kind, NodeKind::Identifier(_)))
}
