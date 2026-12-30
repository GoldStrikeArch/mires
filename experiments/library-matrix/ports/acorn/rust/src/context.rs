//! The token context stack. It decides whether a slash starts a regular expression and whether a
//! brace opens a block, without help from the parser.

use crate::parser::Parser;
use crate::token::Token;

/// `Stat` and `Expr` tell whether the bracket or function belongs to a statement or an expression.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TokContext {
    BraceStat,
    BraceExpr,
    BraceTemplate,
    ParenStat,
    ParenExpr,
    Template,
    FunctionStat,
    FunctionExpr,
    GeneratorStat,
    GeneratorExpr,
}

impl TokContext {
    fn is_expr(self) -> bool {
        matches!(
            self,
            Self::BraceExpr
                | Self::ParenExpr
                | Self::Template
                | Self::FunctionExpr
                | Self::GeneratorExpr
        )
    }

    fn is_function(self) -> bool {
        matches!(
            self,
            Self::FunctionStat | Self::FunctionExpr | Self::GeneratorStat | Self::GeneratorExpr
        )
    }

    fn is_generator(self) -> bool {
        matches!(self, Self::GeneratorStat | Self::GeneratorExpr)
    }
}

impl Parser<'_> {
    pub fn cur_context(&self) -> TokContext {
        self.context[self.context.len() - 1]
    }

    pub fn override_context(&mut self, context: TokContext) {
        if let Some(last) = self.context.last_mut() {
            *last = context;
        }
    }

    fn brace_is_block(&self, previous: Token) -> bool {
        let parent = self.cur_context();
        match previous {
            _ if matches!(parent, TokContext::FunctionExpr | TokContext::FunctionStat) => true,
            Token::Colon if matches!(parent, TokContext::BraceStat | TokContext::BraceExpr) => {
                !parent.is_expr()
            }
            Token::Return => self.line_break_before_token(),
            Token::Name if self.expr_allowed => self.line_break_before_token(),
            Token::Else | Token::Semi | Token::Eof | Token::ParenR | Token::Arrow => true,
            Token::BraceL => parent == TokContext::BraceStat,
            Token::Var | Token::Const | Token::Name => false,
            _ => !self.expr_allowed,
        }
    }

    fn in_generator_context(&self) -> bool {
        self.context
            .iter()
            .skip(1)
            .rev()
            .find(|context| context.is_function())
            .is_some_and(|context| context.is_generator())
    }

    pub fn update_context(&mut self, previous: Token) {
        let after_dot = matches!(previous, Token::Dot | Token::QuestionDot);
        match self.token {
            token if after_dot && token.keyword().is_some() => self.expr_allowed = false,
            Token::ParenR | Token::BraceR => self.close_context(),
            Token::BraceL => {
                let context = if self.brace_is_block(previous) {
                    TokContext::BraceStat
                } else {
                    TokContext::BraceExpr
                };
                self.context.push(context);
                self.expr_allowed = true;
            }
            Token::DollarBraceL => {
                self.context.push(TokContext::BraceTemplate);
                self.expr_allowed = true;
            }
            Token::ParenL => {
                let of_statement = matches!(
                    previous,
                    Token::If | Token::For | Token::With | Token::While
                );
                self.context.push(if of_statement {
                    TokContext::ParenStat
                } else {
                    TokContext::ParenExpr
                });
                self.expr_allowed = true;
            }
            // Whether an expression may follow stays as it was.
            Token::IncDec => {}
            Token::Function | Token::Class => {
                let context = if self.is_function_expression(previous) {
                    TokContext::FunctionExpr
                } else {
                    TokContext::FunctionStat
                };
                self.context.push(context);
                self.expr_allowed = false;
            }
            Token::Colon => {
                if self.cur_context().is_function() {
                    self.context.pop();
                }
                self.expr_allowed = true;
            }
            Token::BackQuote => {
                if self.cur_context() == TokContext::Template {
                    self.context.pop();
                } else {
                    self.context.push(TokContext::Template);
                }
                self.expr_allowed = false;
            }
            Token::Star => {
                if previous == Token::Function {
                    let is_expr = self.cur_context() == TokContext::FunctionExpr;
                    self.override_context(if is_expr {
                        TokContext::GeneratorExpr
                    } else {
                        TokContext::GeneratorStat
                    });
                }
                self.expr_allowed = true;
            }
            Token::Name => {
                self.expr_allowed = self.options.ecma_version >= 6
                    && !after_dot
                    && (self.value.is_word("of") && !self.expr_allowed
                        || self.value.is_word("yield") && self.in_generator_context());
            }
            token => self.expr_allowed = token.before_expr(),
        }
    }

    fn close_context(&mut self) {
        if self.context.len() == 1 {
            self.expr_allowed = true;
            return;
        }
        let mut closed = self.cur_context();
        self.context.pop();
        if closed == TokContext::BraceStat && self.cur_context().is_function() {
            closed = self.cur_context();
            self.context.pop();
        }
        self.expr_allowed = !closed.is_expr();
    }

    fn is_function_expression(&self, previous: Token) -> bool {
        let context = self.cur_context();
        previous.before_expr()
            && previous != Token::Else
            && !(previous == Token::Semi && context != TokContext::ParenStat)
            && !(previous == Token::Return && self.line_break_before_token())
            && !(matches!(previous, Token::Colon | Token::BraceL)
                && context == TokContext::BraceStat)
    }
}
