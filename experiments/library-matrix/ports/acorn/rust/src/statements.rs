//! Statements and variable declarations.

use crate::ast::{Mark, Node, NodeKind, OptionalChild, Value, VariableKind};
use crate::chars::{is_identifier_part, is_identifier_start};
use crate::error::Parse;
use crate::functions::FunctionStatement;
use crate::modules::Exports;
use crate::parser::{DestructuringErrors, ForInit, Label, LabelKind, Parser};
use crate::scope::{
    Binding, SCOPE_CLASS_STATIC_BLOCK, SCOPE_SIMPLE_CATCH, SCOPE_SUPER, SCOPE_SWITCH,
};
use crate::token::Token;

/// The statement whose single-statement body is being parsed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StatementContext {
    /// A statement list, where declarations are allowed.
    Block,
    If,
    Label,
    /// A loop, `with`, or a label inside one of the others.
    Other,
}

impl<'a> Parser<'a> {
    pub fn parse_top_level(&mut self, mark: Mark) -> Parse<Node<'a>> {
        let mut exports = Exports::default();
        let mut body = Vec::new();
        while self.token != Token::Eof {
            body.push(self.parse_statement(StatementContext::Block, Some(&mut exports))?);
        }
        if self.options.in_module {
            if let Some((name, start)) = self.undefined_exports.first() {
                return self.raise(start, &format!("Export '{name}' is not defined"));
            }
        }
        self.adapt_directive_prologue(&mut body);
        self.next()?;
        let source_type = if self.options.in_module {
            "module"
        } else {
            "script"
        };
        Ok(self.finish(mark, NodeKind::Program { source_type, body }))
    }

    // ## Looking ahead

    /// The end of the identifier-like word at `start`.
    fn word_end(&self, start: usize) -> usize {
        let mut end = start;
        while let Some(char) = self
            .source
            .char(end)
            .filter(|&char| end == start || is_identifier_part(char.into(), true))
        {
            end += char.len_utf8();
        }
        end
    }

    fn starts_identifier(&self, offset: usize) -> bool {
        self.source
            .char(offset)
            .is_some_and(|char| is_identifier_start(char.into(), true))
    }

    /// Whether the word that ends at `end` goes on.
    fn continues_word(&self, end: usize) -> bool {
        self.source
            .char(end)
            .is_some_and(|char| char == '\\' || is_identifier_part(char.into(), true))
    }

    /// Whether `let` starts a declaration. `is_body` is set in single-statement positions, where only
    /// `let [` is certainly not an identifier.
    pub fn is_let(&self, is_body: bool) -> bool {
        if self.options.ecma_version < 6 || !self.is_contextual("let") {
            return false;
        }
        let next = self.space_end(self.pos);
        match self.source.byte(next) {
            Some(b'[' | b'\\') => true,
            _ if is_body => false,
            Some(b'{') => true,
            _ if self.starts_identifier(next) => {
                let end = self.word_end(next);
                self.source.byte(end) == Some(b'\\')
                    || !matches!(self.source.slice(next, end), "in" | "instanceof")
            }
            _ => false,
        }
    }

    /// Whether `async` is followed by `function` on the same line.
    pub fn is_async_function(&self) -> bool {
        if self.options.ecma_version < 8 || !self.is_contextual("async") {
            return false;
        }
        let next = self.space_end(self.pos);
        !self.source.has_line_break(self.pos, next)
            && self.source.starts_with(next, "function")
            && !self.continues_word(next + 8)
    }

    fn is_using_keyword(&self, is_await_using: bool, is_for: bool) -> bool {
        if self.options.ecma_version < 17
            || !self.is_contextual(if is_await_using { "await" } else { "using" })
        {
            return false;
        }
        let mut next = self.space_end(self.pos);
        if self.source.has_line_break(self.pos, next) {
            return false;
        }
        if is_await_using {
            let using_end = next + 5;
            if !self.source.starts_with(next, "using")
                || using_end == self.source.len()
                || self.continues_word(using_end)
            {
                return false;
            }
            next = self.space_end(using_end);
            if self.source.has_line_break(using_end, next) {
                return false;
            }
        }
        if !self.starts_identifier(next) && self.source.byte(next) != Some(b'\\') {
            return false;
        }
        let end = self.word_end(next);
        if self.source.byte(end) == Some(b'\\') {
            return true;
        }
        match self.source.slice(next, end) {
            "in" | "instanceof" => false,
            "of" if is_for && !is_await_using => {
                let next = self.space_end(end);
                self.source.byte(next) == Some(b'=')
                    && !matches!(self.source.byte(next + 1), Some(b'=' | b'>'))
            }
            _ => true,
        }
    }

    /// Whether a `using` or `await using` declaration starts here.
    fn using_kind(&self, is_for: bool) -> Option<VariableKind> {
        if self.is_using_keyword(false, is_for) {
            Some(VariableKind::Using)
        } else if self.is_using_keyword(true, is_for) {
            Some(VariableKind::AwaitUsing)
        } else {
            None
        }
    }

    // ## Statements

    pub fn parse_statement(
        &mut self,
        context: StatementContext,
        exports: Option<&mut Exports<'a>>,
    ) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.statement_start = self.start;
        let is_body = context != StatementContext::Block;
        if self.is_let(is_body) {
            return self.parse_var_statement(mark, VariableKind::Let, is_body);
        }
        match self.token {
            Token::Break | Token::Continue => self.parse_break_continue_statement(mark),
            Token::Debugger => {
                self.next()?;
                self.semicolon()?;
                Ok(self.finish(mark, NodeKind::DebuggerStatement))
            }
            Token::Do => self.parse_do_statement(mark),
            Token::For => self.parse_for_statement(mark),
            Token::Function => {
                let is_allowed = match context {
                    StatementContext::Block => true,
                    StatementContext::If | StatementContext::Label => !self.strict,
                    StatementContext::Other => false,
                };
                if !is_allowed && self.options.ecma_version >= 6 {
                    return self.unexpected();
                }
                self.parse_function_statement(mark, false, !is_body)
            }
            Token::Class => {
                if is_body {
                    return self.unexpected();
                }
                self.parse_class_declaration(mark, false)
            }
            Token::If => self.parse_if_statement(mark),
            Token::Return => self.parse_return_statement(mark),
            Token::Switch => self.parse_switch_statement(mark),
            Token::Throw => self.parse_throw_statement(mark),
            Token::Try => self.parse_try_statement(mark),
            Token::Const => self.parse_var_statement(mark, VariableKind::Const, is_body),
            Token::Var => self.parse_var_statement(mark, VariableKind::Var, is_body),
            Token::While => self.parse_while_statement(mark),
            Token::With => self.parse_with_statement(mark),
            Token::BraceL => self.parse_block(mark, true, false),
            Token::Semi => {
                self.next()?;
                Ok(self.finish(mark, NodeKind::EmptyStatement))
            }
            Token::Export | Token::Import => self.parse_module_statement(mark, exports),
            _ => self.parse_other_statement(mark, context),
        }
    }

    fn parse_module_statement(
        &mut self,
        mark: Mark,
        exports: Option<&mut Exports<'a>>,
    ) -> Parse<Node<'a>> {
        let is_import = self.token == Token::Import;
        if is_import
            && self.options.ecma_version > 10
            && matches!(
                self.source.byte(self.space_end(self.pos)),
                Some(b'(' | b'.')
            )
        {
            let expression = self.parse_expression(ForInit::No, None)?;
            return self.parse_expression_statement(mark, expression);
        }
        let Some(exports) = exports else {
            return self.raise(
                self.start,
                "'import' and 'export' may only appear at the top level",
            );
        };
        if !self.options.in_module {
            return self.raise(
                self.start,
                "'import' and 'export' may appear only with 'sourceType: module'",
            );
        }
        if is_import {
            self.parse_import(mark)
        } else {
            self.parse_export(mark, exports)
        }
    }

    /// Statements that start with a name or an expression.
    fn parse_other_statement(&mut self, mark: Mark, context: StatementContext) -> Parse<Node<'a>> {
        let is_body = context != StatementContext::Block;
        if self.is_async_function() {
            if is_body {
                return self.unexpected();
            }
            self.next()?;
            return self.parse_function_statement(mark, true, true);
        }
        if let Some(kind) = self.using_kind(false) {
            if !self.allow_using() {
                return self.raise(self.start, "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement");
            }
            if is_body {
                return self.raise(
                    self.start,
                    "Using declaration is not allowed in single-statement positions",
                );
            }
            self.skip_using_keyword(kind)?;
            let declaration = self.parse_var(kind, false)?;
            self.semicolon()?;
            return Ok(self.finish(mark, declaration));
        }
        let starts_with_name = self.token == Token::Name;
        let expression = self.parse_expression(ForInit::No, None)?;
        if starts_with_name
            && matches!(expression.kind, NodeKind::Identifier(_))
            && self.eat(Token::Colon)?
        {
            return self.parse_labeled_statement(mark, expression, context);
        }
        self.parse_expression_statement(mark, expression)
    }

    fn skip_using_keyword(&mut self, kind: VariableKind) -> Parse<()> {
        if kind == VariableKind::AwaitUsing {
            if !self.can_await() {
                return self.raise(
                    self.start,
                    "Await using cannot appear outside of async function",
                );
            }
            self.next()?;
        }
        self.next()
    }

    fn parse_break_continue_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        let is_break = self.token == Token::Break;
        self.next()?;
        let mut label: OptionalChild = None;
        if !self.eat(Token::Semi)? && !self.can_insert_semicolon() {
            if self.token != Token::Name {
                return self.unexpected();
            }
            label = Some(Box::new(self.parse_ident(true)?));
            self.semicolon()?;
        }
        let name = label.as_ref().and_then(|label| label.identifier());
        let has_target = self.labels.iter().any(|target| match name {
            None => target
                .kind
                .is_some_and(|kind| is_break || kind == LabelKind::Loop),
            Some(name) => {
                target.name.as_ref() == Some(name)
                    && (is_break || target.kind == Some(LabelKind::Loop))
            }
        });
        if !has_target {
            return self.raise(
                mark.start,
                if is_break {
                    "Unsyntactic break"
                } else {
                    "Unsyntactic continue"
                },
            );
        }
        Ok(self.finish(
            mark,
            if is_break {
                NodeKind::BreakStatement(label)
            } else {
                NodeKind::ContinueStatement(label)
            },
        ))
    }

    /// Parses the body of a loop or switch, which unlabeled jumps refer to.
    fn enter_label(&mut self, kind: LabelKind) {
        self.labels.push(Label {
            name: None,
            kind: Some(kind),
            statement_start: None,
        });
    }

    fn parse_do_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        self.enter_label(LabelKind::Loop);
        let body = Box::new(self.parse_statement(StatementContext::Other, None)?);
        self.labels.pop();
        self.expect(Token::While)?;
        let test = Box::new(self.parse_paren_expression()?);
        if self.options.ecma_version >= 6 {
            self.eat(Token::Semi)?;
        } else {
            self.semicolon()?;
        }
        Ok(self.finish(mark, NodeKind::DoWhileStatement { body, test }))
    }

    fn parse_if_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let test = Box::new(self.parse_paren_expression()?);
        let consequent = Box::new(self.parse_statement(StatementContext::If, None)?);
        let mut alternate = None;
        if self.eat(Token::Else)? {
            alternate = Some(Box::new(self.parse_statement(StatementContext::If, None)?));
        }
        Ok(self.finish(
            mark,
            NodeKind::IfStatement {
                test,
                consequent,
                alternate,
            },
        ))
    }

    fn parse_return_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        if !self.in_function() {
            return self.raise(self.start, "'return' outside of function");
        }
        self.next()?;
        let mut argument = None;
        if !self.eat(Token::Semi)? && !self.can_insert_semicolon() {
            argument = Some(Box::new(self.parse_expression(ForInit::No, None)?));
            self.semicolon()?;
        }
        Ok(self.finish(mark, NodeKind::ReturnStatement(argument)))
    }

    fn parse_switch_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let discriminant = Box::new(self.parse_paren_expression()?);
        self.expect(Token::BraceL)?;
        self.enter_label(LabelKind::Switch);
        self.enter_scope(SCOPE_SWITCH);
        let mut cases = Vec::new();
        let mut saw_default = false;
        while self.token != Token::BraceR {
            let case_mark = self.mark();
            let mut test = None;
            match self.token {
                Token::Case => {
                    self.next()?;
                    test = Some(Box::new(self.parse_expression(ForInit::No, None)?));
                }
                Token::Default => {
                    self.next()?;
                    if saw_default {
                        return self.raise(self.last_start, "Multiple default clauses");
                    }
                    saw_default = true;
                }
                _ => return self.unexpected(),
            }
            self.expect(Token::Colon)?;
            let mut consequent = Vec::new();
            while !matches!(self.token, Token::BraceR | Token::Case | Token::Default) {
                consequent.push(self.parse_statement(StatementContext::Block, None)?);
            }
            cases.push(self.finish(case_mark, NodeKind::SwitchCase { test, consequent }));
        }
        self.exit_scope();
        self.next()?;
        self.labels.pop();
        Ok(self.finish(
            mark,
            NodeKind::SwitchStatement {
                discriminant,
                cases,
            },
        ))
    }

    fn parse_throw_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        if self.line_break_before_token() {
            return self.raise(self.last_end, "Illegal newline after throw");
        }
        let argument = Box::new(self.parse_expression(ForInit::No, None)?);
        self.semicolon()?;
        Ok(self.finish(mark, NodeKind::ThrowStatement(argument)))
    }

    fn parse_catch_clause(&mut self) -> Parse<Node<'a>> {
        let mark = self.mark();
        self.next()?;
        let mut param = None;
        if self.eat(Token::ParenL)? {
            let pattern = self.parse_binding_atom()?;
            let is_simple = matches!(pattern.kind, NodeKind::Identifier(_));
            self.enter_scope(if is_simple { SCOPE_SIMPLE_CATCH } else { 0 });
            self.check_lval_pattern(
                &pattern,
                Some(if is_simple {
                    Binding::SimpleCatch
                } else {
                    Binding::Lexical
                }),
                None,
            )?;
            self.expect(Token::ParenR)?;
            param = Some(Box::new(pattern));
        } else {
            if self.options.ecma_version < 10 {
                return self.unexpected();
            }
            self.enter_scope(0);
        }
        let body = Box::new(self.parse_block(self.mark(), false, false)?);
        self.exit_scope();
        Ok(self.finish(mark, NodeKind::CatchClause { param, body }))
    }

    fn parse_try_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let block = Box::new(self.parse_block(self.mark(), true, false)?);
        let mut handler = None;
        if self.token == Token::Catch {
            handler = Some(Box::new(self.parse_catch_clause()?));
        }
        let mut finalizer = None;
        if self.eat(Token::Finally)? {
            finalizer = Some(Box::new(self.parse_block(self.mark(), true, false)?));
        }
        if handler.is_none() && finalizer.is_none() {
            return self.raise(mark.start, "Missing catch or finally clause");
        }
        Ok(self.finish(
            mark,
            NodeKind::TryStatement {
                block,
                handler,
                finalizer,
            },
        ))
    }

    fn parse_while_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let test = Box::new(self.parse_paren_expression()?);
        self.enter_label(LabelKind::Loop);
        let body = Box::new(self.parse_statement(StatementContext::Other, None)?);
        self.labels.pop();
        Ok(self.finish(mark, NodeKind::WhileStatement { test, body }))
    }

    fn parse_with_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        if self.strict {
            return self.raise(self.start, "'with' in strict mode");
        }
        self.next()?;
        let object = Box::new(self.parse_paren_expression()?);
        let body = Box::new(self.parse_statement(StatementContext::Other, None)?);
        Ok(self.finish(mark, NodeKind::WithStatement { object, body }))
    }

    fn parse_labeled_statement(
        &mut self,
        mark: Mark,
        label: Node<'a>,
        context: StatementContext,
    ) -> Parse<Node<'a>> {
        let name = label.identifier().cloned();
        if let Some(name) = name.as_ref().filter(|&name| {
            self.labels
                .iter()
                .any(|other| other.name.as_ref() == Some(name))
        }) {
            return self.raise(label.start, &format!("Label '{name}' is already declared"));
        }
        let kind = match self.token {
            token if token.is_loop() => Some(LabelKind::Loop),
            Token::Switch => Some(LabelKind::Switch),
            _ => None,
        };
        // Labels in a row all name the statement after the last one.
        for outer in self.labels.iter_mut().rev() {
            if outer.statement_start != Some(mark.start) {
                break;
            }
            outer.statement_start = Some(self.start);
            outer.kind = kind;
        }
        self.labels.push(Label {
            name,
            kind,
            statement_start: Some(self.start),
        });
        let body_context = match context {
            StatementContext::Block | StatementContext::Label => StatementContext::Label,
            StatementContext::If | StatementContext::Other => StatementContext::Other,
        };
        let body = Box::new(self.parse_statement(body_context, None)?);
        self.labels.pop();
        Ok(self.finish(
            mark,
            NodeKind::LabeledStatement {
                label: Box::new(label),
                body,
            },
        ))
    }

    fn parse_expression_statement(&mut self, mark: Mark, expression: Node<'a>) -> Parse<Node<'a>> {
        self.semicolon()?;
        Ok(self.finish(
            mark,
            NodeKind::ExpressionStatement {
                expression: Box::new(expression),
                directive: None,
            },
        ))
    }

    /// Parses statements up to the closing brace, which stays the current token.
    fn parse_statement_list(&mut self) -> Parse<Vec<Node<'a>>> {
        let mut body = Vec::new();
        while self.token != Token::BraceR {
            body.push(self.parse_statement(StatementContext::Block, None)?);
        }
        Ok(body)
    }

    /// `exit_strict` ends the strict mode of a function body before the token after it is read.
    pub fn parse_block(
        &mut self,
        mark: Mark,
        creates_scope: bool,
        exit_strict: bool,
    ) -> Parse<Node<'a>> {
        self.expect(Token::BraceL)?;
        if creates_scope {
            self.enter_scope(0);
        }
        let body = self.parse_statement_list()?;
        if exit_strict {
            self.strict = false;
        }
        self.next()?;
        if creates_scope {
            self.exit_scope();
        }
        Ok(self.finish(mark, NodeKind::BlockStatement(body)))
    }

    /// Parses `static { .. }` after its opening brace.
    pub fn parse_class_static_block(&mut self, mark: Mark) -> Parse<Node<'a>> {
        let outer_labels = std::mem::take(&mut self.labels);
        self.enter_scope(SCOPE_CLASS_STATIC_BLOCK | SCOPE_SUPER);
        let body = self.parse_statement_list()?;
        self.next()?;
        self.exit_scope();
        self.labels = outer_labels;
        Ok(self.finish(mark, NodeKind::StaticBlock(body)))
    }

    fn parse_function_statement(
        &mut self,
        mark: Mark,
        is_async: bool,
        is_declaration: bool,
    ) -> Parse<Node<'a>> {
        self.next()?;
        let statement = if is_declaration {
            FunctionStatement::Declaration
        } else {
            FunctionStatement::Hanging
        };
        self.parse_function(mark, Some(statement), is_async)
    }

    // ## Loops

    fn at_of(&self) -> bool {
        self.options.ecma_version >= 6 && self.is_contextual("of")
    }

    /// Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`.
    fn parse_for_statement(&mut self, mark: Mark) -> Parse<Node<'a>> {
        self.next()?;
        let mut await_at = None;
        if self.options.ecma_version >= 9 && self.can_await() && self.eat_contextual("await")? {
            await_at = Some(self.last_start);
        }
        self.enter_label(LabelKind::Loop);
        self.enter_scope(0);
        self.expect(Token::ParenL)?;
        if self.token == Token::Semi {
            if let Some(pos) = await_at {
                return self.unexpected_at(pos);
            }
            return self.parse_for(mark, None);
        }
        let init_mark = self.mark();
        let kind = match self.token {
            Token::Var => Some(VariableKind::Var),
            Token::Const => Some(VariableKind::Const),
            _ if self.is_let(false) => Some(VariableKind::Let),
            _ => None,
        };
        if let Some(kind) = kind {
            self.next()?;
            return self.parse_for_declaration(mark, init_mark, kind, await_at);
        }
        let starts_with_let = self.is_contextual("let");
        if let Some(kind) = self.using_kind(true) {
            self.skip_for_using_keyword(kind)?;
            return self.parse_for_declaration(mark, init_mark, kind, await_at);
        }
        let contains_esc = self.contains_esc;
        let mut errors = DestructuringErrors::default();
        let init_start = self.start;
        let mut init = if await_at.is_some() {
            self.parse_expr_subscripts(Some(&mut errors), ForInit::Await)?
        } else {
            self.parse_expression(ForInit::Yes, Some(&mut errors))?
        };
        let is_for_of = self.token != Token::In && self.at_of();
        if self.token == Token::In || is_for_of {
            if let Some(pos) = await_at {
                if !is_for_of {
                    return self.unexpected_at(pos);
                }
            } else if is_for_of && self.options.ecma_version >= 8 {
                // `for (async of` could start an arrow function.
                if init.start == init_start && !contains_esc && init.is_identifier("async") {
                    return self.unexpected();
                }
            }
            if starts_with_let && is_for_of {
                return self.raise(
                    init.start,
                    "The left-hand side of a for-of loop may not start with 'let'.",
                );
            }
            self.to_assignable(&mut init, false, Some(&errors))?;
            self.check_lval_pattern(&init, None, None)?;
            return self.parse_for_in(mark, init, await_at.is_some());
        }
        self.check_expression_errors(&errors)?;
        if let Some(pos) = await_at {
            return self.unexpected_at(pos);
        }
        self.parse_for(mark, Some(Box::new(init)))
    }

    /// Like `skip_using_keyword`, with the error reported after the `await`.
    fn skip_for_using_keyword(&mut self, kind: VariableKind) -> Parse<()> {
        self.next()?;
        if kind == VariableKind::AwaitUsing {
            if !self.can_await() {
                return self.raise(
                    self.start,
                    "Await using cannot appear outside of async function",
                );
            }
            self.next()?;
        }
        Ok(())
    }

    fn parse_for_declaration(
        &mut self,
        mark: Mark,
        init_mark: Mark,
        kind: VariableKind,
        await_at: Option<usize>,
    ) -> Parse<Node<'a>> {
        let declaration = self.parse_var(kind, true)?;
        let (count, has_initializer) = match &declaration {
            NodeKind::VariableDeclaration { declarations, .. } => {
                (declarations.len(), has_initializer(&declarations[0]))
            }
            _ => unreachable!("parse_var makes declarations"),
        };
        let init = self.finish(init_mark, declaration);
        if count == 1 && (self.token == Token::In || self.at_of()) {
            if self.token == Token::In {
                if kind.is_using() && !has_initializer {
                    return self.raise(
                        self.start,
                        "Using declaration is not allowed in for-in loops",
                    );
                }
                if let Some(pos) = await_at {
                    return self.unexpected_at(pos);
                }
            }
            return self.parse_for_in(mark, init, await_at.is_some());
        }
        if let Some(pos) = await_at {
            return self.unexpected_at(pos);
        }
        self.parse_for(mark, Some(Box::new(init)))
    }

    fn parse_for(&mut self, mark: Mark, init: OptionalChild<'a>) -> Parse<Node<'a>> {
        self.expect(Token::Semi)?;
        let test = self.parse_optional_expression(Token::Semi)?;
        self.expect(Token::Semi)?;
        let update = self.parse_optional_expression(Token::ParenR)?;
        self.expect(Token::ParenR)?;
        let body = self.parse_loop_body()?;
        Ok(self.finish(
            mark,
            NodeKind::ForStatement {
                init,
                test,
                update,
                body,
            },
        ))
    }

    fn parse_optional_expression(&mut self, end: Token) -> Parse<OptionalChild<'a>> {
        if self.token == end {
            return Ok(None);
        }
        Ok(Some(Box::new(self.parse_expression(ForInit::No, None)?)))
    }

    fn parse_loop_body(&mut self) -> Parse<Box<Node<'a>>> {
        let body = Box::new(self.parse_statement(StatementContext::Other, None)?);
        self.exit_scope();
        self.labels.pop();
        Ok(body)
    }

    fn parse_for_in(&mut self, mark: Mark, init: Node<'a>, is_await: bool) -> Parse<Node<'a>> {
        let is_for_in = self.token == Token::In;
        self.next()?;
        if let NodeKind::VariableDeclaration { kind, declarations } = &init.kind {
            // ES2017 allows `for (var name = value in object)` in sloppy mode.
            let may_initialize = is_for_in
                && self.options.ecma_version >= 8
                && !self.strict
                && *kind == VariableKind::Var
                && matches!(&declarations[0].kind, NodeKind::VariableDeclarator { id, .. } if id.identifier().is_some());
            if has_initializer(&declarations[0]) && !may_initialize {
                let statement = if is_for_in { "for-in" } else { "for-of" };
                return self.raise(
                    init.start,
                    &format!("{statement} loop variable declaration may not have an initializer"),
                );
            }
        }
        let left = Box::new(init);
        let right = if is_for_in {
            self.parse_expression(ForInit::No, None)?
        } else {
            self.parse_maybe_assign(ForInit::No, None)?
        };
        let right = Box::new(right);
        self.expect(Token::ParenR)?;
        let body = self.parse_loop_body()?;
        Ok(self.finish(
            mark,
            if is_for_in {
                NodeKind::ForInStatement { left, right, body }
            } else {
                NodeKind::ForOfStatement {
                    is_await,
                    left,
                    right,
                    body,
                }
            },
        ))
    }

    // ## Variable declarations

    fn parse_var_statement(
        &mut self,
        mark: Mark,
        kind: VariableKind,
        is_body: bool,
    ) -> Parse<Node<'a>> {
        if is_body && kind != VariableKind::Var {
            return self.unexpected();
        }
        self.next()?;
        let declaration = self.parse_var(kind, false)?;
        self.semicolon()?;
        Ok(self.finish(mark, declaration))
    }

    /// Parses the declarators after the keyword.
    fn parse_var(&mut self, kind: VariableKind, is_for: bool) -> Parse<NodeKind<'a>> {
        let mut declarations = Vec::new();
        loop {
            let mark = self.mark();
            let id = if kind.is_using() {
                self.parse_ident(false)?
            } else {
                self.parse_binding_atom()?
            };
            self.check_lval_pattern(
                &id,
                Some(if kind == VariableKind::Var {
                    Binding::Var
                } else {
                    Binding::Lexical
                }),
                None,
            )?;
            let is_simple = matches!(id.kind, NodeKind::Identifier(_));
            let mut init = None;
            if self.eat(Token::Eq)? {
                init = Some(Box::new(self.parse_maybe_assign(
                    if is_for { ForInit::Yes } else { ForInit::No },
                    None,
                )?));
            } else if !(is_simple && matches!(kind, VariableKind::Var | VariableKind::Let))
                && !(is_for && (self.token == Token::In || self.at_of()))
            {
                if !is_simple {
                    return self.raise(
                        self.last_end,
                        "Complex binding patterns require an initialization value",
                    );
                }
                return self.raise(
                    self.last_end,
                    &format!("Missing initializer in {} declaration", kind.name()),
                );
            }
            declarations.push(self.finish(
                mark,
                NodeKind::VariableDeclarator {
                    id: Box::new(id),
                    init,
                },
            ));
            if !self.eat(Token::Comma)? {
                return Ok(NodeKind::VariableDeclaration { kind, declarations });
            }
        }
    }

    // ## Directives

    /// Marks the leading string statements of a program or function body as directives.
    pub fn adapt_directive_prologue(&self, statements: &mut [Node<'a>]) {
        if self.options.ecma_version < 5 {
            return;
        }
        for statement in statements {
            let NodeKind::ExpressionStatement {
                expression,
                directive,
            } = &mut statement.kind
            else {
                return;
            };
            match &expression.kind {
                // A parenthesized string starts after its statement.
                NodeKind::Literal {
                    value: Value::String(_),
                    raw,
                } if expression.start == statement.start => {
                    *directive = Some(&raw[1..raw.len() - 1]);
                }
                _ => return,
            }
        }
    }
}

fn has_initializer(declarator: &Node) -> bool {
    matches!(
        declarator.kind,
        NodeKind::VariableDeclarator { init: Some(_), .. }
    )
}
