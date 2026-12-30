//! The tokenizer's number, string, template and regular expression literals.

use std::borrow::Cow;

use crate::ast::{RegExp, Value};
use crate::chars::{is_identifier_start, is_line_break};
use crate::error::{Failure, Parse};
use crate::host;
use crate::parser::Parser;
use crate::regexp;
use crate::text::{Text, TextBuilder};
use crate::token::{Token, TokenValue};

impl<'a> Parser<'a> {
    // ## Numbers

    /// Reads digits of the radix: `length` of them if given, otherwise as many as there are, with
    /// separators. `None` if there are too few.
    fn read_int(
        &mut self,
        radix: u32,
        length: Option<usize>,
        maybe_legacy_octal: bool,
    ) -> Parse<Option<f64>> {
        let allow_separators = self.options.ecma_version >= 12 && length.is_none();
        let is_legacy_octal = maybe_legacy_octal && self.byte_at(0) == Some(b'0');
        let start = self.pos;
        let mut total = 0.0;
        let mut after_separator = false;
        while length.is_none_or(|length| self.pos - start < length) {
            let byte = self.byte_at(0);
            if allow_separators && byte == Some(b'_') {
                if is_legacy_octal {
                    return self.raise(
                        self.pos,
                        "Numeric separator is not allowed in legacy octal numeric literals",
                    );
                }
                if after_separator {
                    return self
                        .raise(self.pos, "Numeric separator must be exactly one underscore");
                }
                if self.pos == start {
                    return self.raise(
                        self.pos,
                        "Numeric separator is not allowed at the first of digits",
                    );
                }
                after_separator = true;
                self.pos += 1;
                continue;
            }
            let Some(digit) = byte.and_then(|byte| char::from(byte).to_digit(radix)) else {
                break;
            };
            after_separator = false;
            total = total * f64::from(radix) + f64::from(digit);
            self.pos += 1;
        }
        if after_separator {
            return self.raise(
                self.pos - 1,
                "Numeric separator is not allowed at the last of digits",
            );
        }
        if self.pos == start || length.is_some_and(|length| self.pos - start != length) {
            return Ok(None);
        }
        Ok(Some(total))
    }

    pub fn read_numeric_literal(&mut self) -> Parse<()> {
        let radix = match (self.byte_at(0), self.byte_at(1)) {
            (Some(b'0'), Some(b'x' | b'X')) => 16,
            (Some(b'0'), Some(b'o' | b'O')) if self.options.ecma_version >= 6 => 8,
            (Some(b'0'), Some(b'b' | b'B')) if self.options.ecma_version >= 6 => 2,
            _ => return self.read_number(false),
        };
        self.read_radix_number(radix)
    }

    fn read_radix_number(&mut self, radix: u32) -> Parse<()> {
        let start = self.pos;
        self.pos += 2;
        let Some(number) = self.read_int(radix, None, false)? else {
            return self.raise(self.start + 2, &format!("Expected number in radix {radix}"));
        };
        let value = if self.options.ecma_version >= 11 && self.byte_at(0) == Some(b'n') {
            self.read_big_int(start)
        } else {
            self.check_number_end()?;
            Value::Number(number)
        };
        self.finish_token(Token::Num, TokenValue::Literal(value))
    }

    pub fn read_number(&mut self, starts_with_dot: bool) -> Parse<()> {
        let start = self.pos;
        if !starts_with_dot && self.read_int(10, None, true)?.is_none() {
            return self.raise(start, "Invalid number");
        }
        let mut octal = self.pos - start >= 2 && self.source.byte(start) == Some(b'0');
        if octal && self.strict {
            return self.raise(start, "Invalid number");
        }
        if !octal
            && !starts_with_dot
            && self.options.ecma_version >= 11
            && self.byte_at(0) == Some(b'n')
        {
            let value = self.read_big_int(start);
            self.check_number_end()?;
            return self.finish_token(Token::Num, TokenValue::Literal(value));
        }
        octal = octal && !self.source.slice(start, self.pos).contains(['8', '9']);
        if !octal && self.byte_at(0) == Some(b'.') {
            self.pos += 1;
            self.read_int(10, None, false)?;
        }
        if !octal && matches!(self.byte_at(0), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.byte_at(0), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.read_int(10, None, false)?.is_none() {
                return self.raise(start, "Invalid number");
            }
        }
        self.check_number_end()?;
        let text = self.source.slice(start, self.pos);
        let number = if octal {
            host::parse_int(text, 8)
        } else {
            decimal(&without_separators(text))
        };
        self.finish_token(Token::Num, TokenValue::Literal(Value::Number(number)))
    }

    fn read_big_int(&mut self, start: usize) -> Value<'a> {
        let value = host::big_int(&without_separators(self.source.slice(start, self.pos)));
        self.pos += 1;
        Value::BigInt(host::to_string(value).to_rust_string())
    }

    fn check_number_end(&self) -> Parse<()> {
        if self
            .source
            .char(self.pos)
            .is_some_and(|char| is_identifier_start(char.into(), true))
        {
            return self.raise(self.pos, "Identifier directly after number");
        }
        Ok(())
    }

    // ## Strings

    pub fn read_string(&mut self, quote: char) -> Parse<()> {
        self.pos += 1;
        let mut out = None;
        let mut chunk_start = self.pos;
        loop {
            match self.source.char(self.pos) {
                Some(char) if char == quote => break,
                Some('\\') => {
                    self.push_chunk(&mut out, chunk_start);
                    self.read_escaped_char(false, out.get_or_insert_default())?;
                    chunk_start = self.pos;
                }
                Some(char @ ('\u{2028}' | '\u{2029}')) if self.options.ecma_version >= 10 => {
                    self.pos += char.len_utf8();
                    self.start_line();
                }
                Some(char) if !is_line_break(char) => self.pos += char.len_utf8(),
                _ => return self.raise(self.start, "Unterminated string constant"),
            }
        }
        let text = self.finish_text(out, chunk_start);
        self.pos += 1;
        self.finish_token(Token::String, TokenValue::Literal(Value::String(text)))
    }

    fn push_chunk(&self, out: &mut Option<TextBuilder>, chunk_start: usize) {
        out.get_or_insert_default()
            .push_str(self.source.slice(chunk_start, self.pos));
    }

    /// Without escapes the text is a slice of the source.
    fn finish_text(&self, out: Option<TextBuilder>, chunk_start: usize) -> Text<'a> {
        let rest = self.source.slice(chunk_start, self.pos);
        match out {
            None => Text::Utf8(Cow::Borrowed(rest)),
            Some(mut builder) => {
                builder.push_str(rest);
                builder.finish()
            }
        }
    }

    /// Fails with a syntax error, or in a template with a failure that only untagged templates
    /// report.
    pub fn invalid_string_token<T>(&self, pos: usize, message: &str) -> Parse<T> {
        if self.in_template_element && self.options.ecma_version >= 9 {
            return Err(Box::new(Failure::InvalidTemplateEscape));
        }
        self.raise(pos, message)
    }

    fn read_escaped_char(&mut self, in_template: bool, out: &mut TextBuilder) -> Parse<()> {
        self.pos += 1;
        let Some(char) = self.source.char(self.pos) else {
            // The unterminated literal is reported from beyond the end of the text, as in acorn.
            self.pos += 1;
            return Ok(());
        };
        self.pos += char.len_utf8();
        let code = match char {
            'n' => 0x0a,
            'r' => 0x0d,
            't' => 0x09,
            'b' => 0x08,
            'v' => 0x0b,
            'f' => 0x0c,
            'x' => self.read_hex_char(2)? as u32,
            'u' => self.read_code_point()?,
            '0'..='7' => self.read_octal_escape(in_template)?,
            '8' | '9' if self.strict => {
                return self.invalid_string_token(self.pos - 1, "Invalid escape sequence")
            }
            '8' | '9' if in_template => {
                return self.invalid_string_token(
                    self.pos - 1,
                    "Invalid escape sequence in template string",
                );
            }
            _ if is_line_break(char) => {
                if char == '\r' && self.byte_at(0) == Some(b'\n') {
                    self.pos += 1;
                }
                self.start_line();
                return Ok(());
            }
            _ => char.into(),
        };
        out.push_code(code);
        Ok(())
    }

    /// Reads up to three octal digits, of which the first is already consumed, up to `\377`.
    fn read_octal_escape(&mut self, in_template: bool) -> Parse<u32> {
        let first = self.pos - 1;
        self.pos = first;
        let mut octal = 0;
        while let Some(digit) = self
            .byte_at(0)
            .and_then(|byte| char::from(byte).to_digit(8))
        {
            if self.pos - first == 3 || octal * 8 + digit > 255 {
                break;
            }
            octal = octal * 8 + digit;
            self.pos += 1;
        }
        let is_null = self.source.slice(first, self.pos) == "0"
            && !matches!(self.byte_at(0), Some(b'8' | b'9'));
        if !is_null && (self.strict || in_template) {
            let message = if in_template {
                "Octal literal in template string"
            } else {
                "Octal literal in strict mode"
            };
            return self.invalid_string_token(first - 1, message);
        }
        Ok(octal)
    }

    fn read_hex_char(&mut self, length: usize) -> Parse<f64> {
        let code_pos = self.pos;
        match self.read_int(16, Some(length), false)? {
            Some(code) => Ok(code),
            None => self.invalid_string_token(code_pos, "Bad character escape sequence"),
        }
    }

    /// Reads the digits of a `\u` escape, with or without braces.
    pub fn read_code_point(&mut self) -> Parse<u32> {
        if self.byte_at(0) != Some(b'{') {
            return Ok(self.read_hex_char(4)? as u32);
        }
        if self.options.ecma_version < 6 {
            return self.unexpected();
        }
        self.pos += 1;
        let code_pos = self.pos;
        let length = self
            .source
            .find(self.pos, "}")
            .map_or(0, |end| end - self.pos);
        let code = self.read_hex_char(length)?;
        self.pos += 1;
        if code > f64::from(0x10_ffff) {
            return self.invalid_string_token(code_pos, "Code point out of bounds");
        }
        Ok(code as u32)
    }

    // ## Templates

    pub fn read_template_token(&mut self) -> Parse<()> {
        self.in_template_element = true;
        match self.read_template_chunk() {
            Err(failure) if matches!(*failure, Failure::InvalidTemplateEscape) => {
                self.read_invalid_template_chunk()?
            }
            result => result?,
        }
        self.in_template_element = false;
        Ok(())
    }

    fn at_template_end(&self) -> bool {
        self.byte_at(0) == Some(b'`') || self.source.starts_with(self.pos, "${")
    }

    fn read_template_chunk(&mut self) -> Parse<()> {
        let mut out = None;
        let mut chunk_start = self.pos;
        loop {
            let Some(char) = self.source.char(self.pos) else {
                return self.raise(self.start, "Unterminated template");
            };
            if self.at_template_end() {
                if self.pos == self.start
                    && matches!(self.token, Token::Template | Token::InvalidTemplate)
                {
                    let (token, size) = if char == '$' {
                        (Token::DollarBraceL, 2)
                    } else {
                        (Token::BackQuote, 1)
                    };
                    self.pos += size;
                    return self.finish_token(token, TokenValue::None);
                }
                let text = self.finish_text(out, chunk_start);
                return self.finish_token(Token::Template, TokenValue::Template(text));
            }
            if char == '\\' {
                self.push_chunk(&mut out, chunk_start);
                self.read_escaped_char(true, out.get_or_insert_default())?;
                chunk_start = self.pos;
            } else if is_line_break(char) {
                self.push_chunk(&mut out, chunk_start);
                self.pos += char.len_utf8();
                if char == '\r' && self.byte_at(0) == Some(b'\n') {
                    self.pos += 1;
                }
                out.get_or_insert_default().push_code(if char == '\r' {
                    0x0a
                } else {
                    char.into()
                });
                self.start_line();
                chunk_start = self.pos;
            } else {
                self.pos += char.len_utf8();
            }
        }
    }

    /// Skips to the end of a template chunk with a malformed escape.
    fn read_invalid_template_chunk(&mut self) -> Parse<()> {
        while let Some(char) = self.source.char(self.pos) {
            if self.at_template_end() {
                let text = self.source.slice(self.start, self.pos);
                return self
                    .finish_token(Token::InvalidTemplate, TokenValue::InvalidTemplate(text));
            }
            self.pos += char.len_utf8();
            match char {
                '\\' => self.pos += self.source.char(self.pos).map_or(1, char::len_utf8),
                '\r' if self.byte_at(0) == Some(b'\n') => {
                    self.pos += 1;
                    self.start_line();
                }
                _ if is_line_break(char) => self.start_line(),
                _ => {}
            }
        }
        self.raise(self.start, "Unterminated template")
    }

    // ## Regular expressions

    /// Reads a regular expression literal after its opening slash.
    pub fn read_regexp(&mut self) -> Parse<()> {
        let start = self.pos;
        let mut escaped = false;
        let mut in_class = false;
        loop {
            let Some(char) = self
                .source
                .char(self.pos)
                .filter(|&char| !is_line_break(char))
            else {
                return self.raise(start, "Unterminated regular expression");
            };
            if escaped {
                escaped = false;
            } else {
                match char {
                    '[' => in_class = true,
                    ']' => in_class = false,
                    '/' if !in_class => break,
                    _ => {}
                }
                escaped = char == '\\';
            }
            self.pos += char.len_utf8();
        }
        let pattern = self.source.slice(start, self.pos);
        self.pos += 1;
        let flags_start = self.pos;
        let flags = self.read_word1()?;
        if self.contains_esc {
            return self.unexpected_at(flags_start);
        }
        if let Err(message) = regexp::validate_flags(&flags, self.options.ecma_version) {
            return self.raise(start, message);
        }
        if let Err(message) = regexp::validate_pattern(pattern, &flags, self.options.ecma_version) {
            return self.raise(
                start,
                &format!("Invalid regular expression: /{pattern}/: {message}"),
            );
        }
        // The host may know fewer flags and properties than the grammar.
        let value = host::new_regexp(pattern, &flags).ok();
        self.finish_token(
            Token::RegExp,
            TokenValue::Literal(Value::RegExp(RegExp {
                pattern,
                flags,
                value,
            })),
        )
    }
}

fn without_separators(text: &str) -> Cow<'_, str> {
    if text.contains('_') {
        Cow::Owned(text.replace('_', ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// The value of a decimal literal the tokenizer accepted.
fn decimal(text: &str) -> f64 {
    text.parse().unwrap_or(f64::NAN)
}
