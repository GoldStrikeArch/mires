//! The tokenizer: white space, comments, punctuation and words. Literals are in `literals`.

use std::borrow::Cow;

use crate::chars::{is_identifier_part, is_identifier_start, is_line_break, is_white_space};
use crate::context::TokContext;
use crate::error::Parse;
use crate::parser::{Comment, Parser};
use crate::source::{Position, SourceLocation};
use crate::token::{Token, TokenValue};

impl<'a> Parser<'a> {
    /// Moves to the next token.
    pub fn next(&mut self) -> Parse<()> {
        if let Some(keyword) = self.token.keyword().filter(|_| self.contains_esc) {
            return self.raise(self.start, &format!("Escape sequence in keyword {keyword}"));
        }
        self.advance()
    }

    /// Moves to the next token, whatever escapes the current one has.
    pub fn advance(&mut self) -> Parse<()> {
        self.last_end = self.end;
        self.last_start = self.start;
        self.last_end_loc = self.end_loc;
        self.last_start_loc = self.start_loc;
        self.next_token()
    }

    pub fn next_token(&mut self) -> Parse<()> {
        let context = self.cur_context();
        if context != TokContext::Template {
            self.skip_space()?;
        }
        self.start = self.pos;
        self.start_loc = self.cur_position();
        let Some(char) = self.source.char(self.pos) else {
            return self.finish_token(Token::Eof, TokenValue::None);
        };
        if context == TokContext::Template {
            return self.read_template_token();
        }
        if char == '\\' || is_identifier_start(char.into(), self.options.ecma_version >= 6) {
            return self.read_word();
        }
        self.read_punctuation(char)
    }

    pub fn finish_token(&mut self, token: Token, value: TokenValue<'a>) -> Parse<()> {
        self.end = self.pos;
        self.end_loc = self.cur_position();
        let previous = self.token;
        self.token = token;
        self.value = value;
        self.update_context(previous);
        Ok(())
    }

    // ## White space and comments

    /// Counts the line break that ends at the current position.
    pub fn start_line(&mut self) {
        if self.options.locations {
            self.cur_line += 1;
            self.line_start = self.pos;
        }
    }

    fn skip_space(&mut self) -> Parse<()> {
        while let Some(char) = self.source.char(self.pos) {
            match char {
                '\r' if self.byte_at(1) == Some(b'\n') => {
                    self.pos += 2;
                    self.start_line();
                }
                _ if is_line_break(char) => {
                    self.pos += char.len_utf8();
                    self.start_line();
                }
                '/' => match self.byte_at(1) {
                    Some(b'*') => self.skip_block_comment()?,
                    Some(b'/') => self.skip_line_comment(2),
                    _ => break,
                },
                _ if is_white_space(char) => self.pos += char.len_utf8(),
                _ => break,
            }
        }
        Ok(())
    }

    fn skip_block_comment(&mut self) -> Parse<()> {
        let start = self.pos;
        let start_loc = self.cur_position();
        self.pos += 2;
        let Some(end) = self.source.find(self.pos, "*/") else {
            return self.raise(start, "Unterminated comment");
        };
        self.pos = end + 2;
        if self.options.locations {
            let mut from = start;
            while let Some(line_start) = self.source.next_line_break(from, self.pos) {
                self.cur_line += 1;
                self.line_start = line_start;
                from = line_start;
            }
        }
        self.add_comment(true, start + 2, end, start, start_loc);
        Ok(())
    }

    pub fn skip_line_comment(&mut self, marker_length: usize) {
        let start = self.pos;
        let start_loc = self.cur_position();
        self.pos = self.source.line_end(start + marker_length);
        self.add_comment(false, start + marker_length, self.pos, start, start_loc);
    }

    fn add_comment(
        &mut self,
        block: bool,
        text_start: usize,
        text_end: usize,
        start: usize,
        start_loc: Position,
    ) {
        if !self.options.comments {
            return;
        }
        let loc = self.options.locations.then(|| SourceLocation {
            start: start_loc,
            end: self.cur_position(),
        });
        let range = self.options.ranges.then_some((start, self.pos));
        let text = self.source.slice(text_start, text_end);
        self.comments.push(Comment {
            block,
            text,
            start,
            end: self.pos,
            loc,
            range,
        });
    }

    /// `<!--` and `-->` comments. The token after one replaces the token being read.
    fn skip_html_comment(&mut self, marker_length: usize) -> Parse<()> {
        self.skip_line_comment(marker_length);
        self.skip_space()?;
        self.next_token()
    }

    // ## Punctuation

    pub fn byte_at(&self, distance: usize) -> Option<u8> {
        self.source.byte(self.pos + distance)
    }

    fn finish_punctuation(&mut self, token: Token, size: usize) -> Parse<()> {
        self.pos += size;
        self.finish_token(token, TokenValue::None)
    }

    fn finish_operator(&mut self, token: Token, size: usize) -> Parse<()> {
        let text = self.source.slice(self.pos, self.pos + size);
        self.pos += size;
        self.finish_token(token, TokenValue::Operator(text))
    }

    fn read_punctuation(&mut self, char: char) -> Parse<()> {
        match char {
            '.' => self.read_dot(),
            '(' => self.finish_punctuation(Token::ParenL, 1),
            ')' => self.finish_punctuation(Token::ParenR, 1),
            ';' => self.finish_punctuation(Token::Semi, 1),
            ',' => self.finish_punctuation(Token::Comma, 1),
            '[' => self.finish_punctuation(Token::BracketL, 1),
            ']' => self.finish_punctuation(Token::BracketR, 1),
            '{' => self.finish_punctuation(Token::BraceL, 1),
            '}' => self.finish_punctuation(Token::BraceR, 1),
            ':' => self.finish_punctuation(Token::Colon, 1),
            '`' if self.options.ecma_version >= 6 => self.finish_punctuation(Token::BackQuote, 1),
            '0'..='9' => self.read_numeric_literal(),
            '"' | '\'' => self.read_string(char),
            '/' => self.read_slash(),
            '%' | '*' => self.read_star_or_modulo(char),
            '|' | '&' => self.read_pipe_or_ampersand(char),
            '^' if self.byte_at(1) == Some(b'=') => self.finish_operator(Token::Assign, 2),
            '^' => self.finish_operator(Token::BitwiseXor, 1),
            '+' | '-' => self.read_plus_or_minus(char),
            '<' | '>' => self.read_angle(char),
            '=' | '!' => self.read_equals_or_exclamation(char),
            '?' => self.read_question(),
            '~' => self.finish_operator(Token::Prefix, 1),
            '#' => self.read_number_sign(),
            _ => self.unexpected_character(char),
        }
    }

    fn unexpected_character(&self, char: char) -> Parse<()> {
        self.raise(self.pos, &format!("Unexpected character '{char}'"))
    }

    fn read_dot(&mut self) -> Parse<()> {
        match (self.byte_at(1), self.byte_at(2)) {
            (Some(b'0'..=b'9'), _) => self.read_number(true),
            (Some(b'.'), Some(b'.')) if self.options.ecma_version >= 6 => {
                self.finish_punctuation(Token::Ellipsis, 3)
            }
            _ => self.finish_punctuation(Token::Dot, 1),
        }
    }

    fn read_slash(&mut self) -> Parse<()> {
        if self.expr_allowed {
            self.pos += 1;
            return self.read_regexp();
        }
        if self.byte_at(1) == Some(b'=') {
            return self.finish_operator(Token::Assign, 2);
        }
        self.finish_operator(Token::Slash, 1)
    }

    fn read_star_or_modulo(&mut self, char: char) -> Parse<()> {
        let (token, size) = match char {
            '*' if self.options.ecma_version >= 7 && self.byte_at(1) == Some(b'*') => {
                (Token::StarStar, 2)
            }
            '*' => (Token::Star, 1),
            _ => (Token::Modulo, 1),
        };
        if self.byte_at(size) == Some(b'=') {
            return self.finish_operator(Token::Assign, size + 1);
        }
        self.finish_operator(token, size)
    }

    fn read_pipe_or_ampersand(&mut self, char: char) -> Parse<()> {
        let is_pipe = char == '|';
        match self.byte_at(1) {
            Some(next) if char::from(next) == char => {
                if self.options.ecma_version >= 12 && self.byte_at(2) == Some(b'=') {
                    return self.finish_operator(Token::Assign, 3);
                }
                self.finish_operator(
                    if is_pipe {
                        Token::LogicalOr
                    } else {
                        Token::LogicalAnd
                    },
                    2,
                )
            }
            Some(b'=') => self.finish_operator(Token::Assign, 2),
            _ => self.finish_operator(
                if is_pipe {
                    Token::BitwiseOr
                } else {
                    Token::BitwiseAnd
                },
                1,
            ),
        }
    }

    fn read_plus_or_minus(&mut self, char: char) -> Parse<()> {
        match self.byte_at(1) {
            Some(next) if char::from(next) == char => {
                let at_line_start =
                    || self.last_end == 0 || self.source.has_line_break(self.last_end, self.pos);
                if char == '-'
                    && !self.options.in_module
                    && self.byte_at(2) == Some(b'>')
                    && at_line_start()
                {
                    return self.skip_html_comment(3);
                }
                self.finish_operator(Token::IncDec, 2)
            }
            Some(b'=') => self.finish_operator(Token::Assign, 2),
            _ => self.finish_operator(Token::PlusMin, 1),
        }
    }

    fn read_angle(&mut self, char: char) -> Parse<()> {
        match self.byte_at(1) {
            Some(next) if char::from(next) == char => {
                let size = if char == '>' && self.byte_at(2) == Some(b'>') {
                    3
                } else {
                    2
                };
                if self.byte_at(size) == Some(b'=') {
                    return self.finish_operator(Token::Assign, size + 1);
                }
                self.finish_operator(Token::BitShift, size)
            }
            Some(b'!') if !self.options.in_module && self.source.starts_with(self.pos, "<!--") => {
                self.skip_html_comment(4)
            }
            Some(b'=') => self.finish_operator(Token::Relational, 2),
            _ => self.finish_operator(Token::Relational, 1),
        }
    }

    fn read_equals_or_exclamation(&mut self, char: char) -> Parse<()> {
        match self.byte_at(1) {
            Some(b'=') => self.finish_operator(
                Token::Equality,
                if self.byte_at(2) == Some(b'=') { 3 } else { 2 },
            ),
            Some(b'>') if char == '=' && self.options.ecma_version >= 6 => {
                self.finish_punctuation(Token::Arrow, 2)
            }
            _ => self.finish_operator(
                if char == '=' {
                    Token::Eq
                } else {
                    Token::Prefix
                },
                1,
            ),
        }
    }

    fn read_question(&mut self) -> Parse<()> {
        let version = self.options.ecma_version;
        match (self.byte_at(1), self.byte_at(2)) {
            (Some(b'.'), Some(after)) if version >= 11 && !after.is_ascii_digit() => {
                self.finish_operator(Token::QuestionDot, 2)
            }
            (Some(b'?'), Some(b'=')) if version >= 12 => self.finish_operator(Token::Assign, 3),
            (Some(b'?'), _) if version >= 11 => self.finish_operator(Token::Coalesce, 2),
            _ => self.finish_operator(Token::Question, 1),
        }
    }

    fn read_number_sign(&mut self) -> Parse<()> {
        if self.options.ecma_version < 13 || self.pos + 1 >= self.source.len() {
            return self.unexpected_character('#');
        }
        self.pos += 1;
        match self.source.char(self.pos) {
            Some(char) if char == '\\' || is_identifier_start(char.into(), true) => {
                let name = self.read_word1()?;
                self.finish_token(Token::PrivateId, TokenValue::Word(name))
            }
            Some(char) => self.unexpected_character(char),
            None => unreachable!("the source goes on after the number sign"),
        }
    }

    // ## Words

    /// Reads an identifier or the flags of a regular expression, with its escapes resolved.
    pub fn read_word1(&mut self) -> Parse<Cow<'a, str>> {
        self.contains_esc = false;
        let astral = self.options.ecma_version >= 6;
        let start = self.pos;
        let mut unescaped: Option<String> = None;
        let mut chunk_start = start;
        while let Some(char) = self.source.char(self.pos) {
            if is_identifier_part(char.into(), astral) {
                self.pos += char.len_utf8();
                continue;
            }
            if char != '\\' {
                break;
            }
            self.contains_esc = true;
            let escape_start = self.pos;
            let is_valid = if escape_start == start {
                is_identifier_start
            } else {
                is_identifier_part
            };
            self.pos += 1;
            if self.byte_at(0) != Some(b'u') {
                return self
                    .invalid_string_token(self.pos, "Expecting Unicode escape sequence \\uXXXX");
            }
            self.pos += 1;
            let code = self.read_code_point()?;
            let Some(escaped) = char::from_u32(code).filter(|_| is_valid(code, astral)) else {
                return self.invalid_string_token(escape_start, "Invalid Unicode escape");
            };
            let word = unescaped.get_or_insert_default();
            word.push_str(self.source.slice(chunk_start, escape_start));
            word.push(escaped);
            chunk_start = self.pos;
        }
        let rest = self.source.slice(chunk_start, self.pos);
        Ok(match unescaped {
            None => Cow::Borrowed(rest),
            Some(word) => Cow::Owned(word + rest),
        })
    }

    fn read_word(&mut self) -> Parse<()> {
        let word = self.read_word1()?;
        let keyword = if self.keywords.contains(&*word) {
            Token::from_keyword(&word)
        } else {
            None
        };
        let token = keyword
            .filter(|keyword| {
                !self.contains_esc || !matches!(keyword, Token::In | Token::InstanceOf)
            })
            .unwrap_or(Token::Name);
        self.finish_token(token, TokenValue::Word(word))
    }
}
