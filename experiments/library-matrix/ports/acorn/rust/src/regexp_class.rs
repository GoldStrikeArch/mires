//! The regular expression validator: character classes, their set notation and class escapes.

use crate::regexp::{is_control_letter, is_decimal_digit, is_one_of, Validate, Validator};
use crate::unicode_properties::{is_binary_property, is_property_of_strings, is_property_value};

/// Whether a class construct can match strings of other than one character.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CharSet {
    Chars,
    Strings,
}

/// One side of a class range.
enum ClassAtom {
    Char(u32),
    Class,
}

impl Validator {
    // ## Class escapes

    /// `\d`, `\p{..}` and the like, after the backslash.
    pub fn eat_character_class_escape(&mut self) -> Validate<Option<CharSet>> {
        let Some(code) = self.current() else {
            return Ok(None);
        };
        if is_one_of(code, "dDsSwW") {
            self.advance();
            return Ok(Some(CharSet::Chars));
        }
        if !(self.unicode && self.ecma_version() >= 9 && is_one_of(code, "pP")) {
            return Ok(None);
        }
        let negate = is_one_of(code, "P");
        self.advance();
        if self.eat('{') {
            let set = self.eat_property_expression()?;
            if self.eat('}') && !(negate && set == CharSet::Strings) {
                return Ok(Some(set));
            }
        }
        Err("Invalid property name")
    }

    /// `name=value`, or a lone name or general category.
    fn eat_property_expression(&mut self) -> Validate<CharSet> {
        let start = self.pos;
        let name = self.eat_property_name(|code| is_control_letter(code) || is_one_of(code, "_"));
        if !name.is_empty() && self.eat('=') {
            let value = self.eat_property_value();
            if !value.is_empty() {
                return match is_property_value(&name, &value, self.ecma_version()) {
                    Some(true) => Ok(CharSet::Chars),
                    Some(false) => Err("Invalid property value"),
                    None => Err("Invalid property name"),
                };
            }
        }
        self.pos = start;
        let name = self.eat_property_value();
        if is_binary_property(&name, self.ecma_version()) {
            return Ok(CharSet::Chars);
        }
        if self.unicode_sets && is_property_of_strings(&name, self.ecma_version()) {
            return Ok(CharSet::Strings);
        }
        Err("Invalid property name")
    }

    fn eat_property_value(&mut self) -> String {
        self.eat_property_name(|code| {
            is_control_letter(code) || is_decimal_digit(code) || is_one_of(code, "_")
        })
    }

    fn eat_property_name(&mut self, is_allowed: impl Fn(u32) -> bool) -> String {
        let mut name = String::new();
        while let Some(char) = self
            .current()
            .filter(|&code| is_allowed(code))
            .and_then(char::from_u32)
        {
            name.push(char);
            self.advance();
        }
        name
    }

    // ## Classes

    pub fn eat_character_class(&mut self) -> Validate<bool> {
        if !self.eat('[') {
            return Ok(false);
        }
        let negate = self.eat('^');
        let set = self.class_contents()?;
        if !self.eat(']') {
            return Err("Unterminated character class");
        }
        if negate && set == CharSet::Strings {
            return Err("Negated character class may contain strings");
        }
        Ok(true)
    }

    fn class_contents(&mut self) -> Validate<CharSet> {
        if self.is_at(']') {
            return Ok(CharSet::Chars);
        }
        if self.unicode_sets {
            return self.class_set_expression();
        }
        self.class_ranges()?;
        Ok(CharSet::Chars)
    }

    fn class_ranges(&mut self) -> Validate<()> {
        while let Some(left) = self.eat_class_atom()? {
            if !self.eat('-') {
                continue;
            }
            match (left, self.eat_class_atom()?) {
                (ClassAtom::Char(left), Some(ClassAtom::Char(right))) if left > right => {
                    return Err("Range out of order in character class");
                }
                (ClassAtom::Class, Some(_)) | (_, Some(ClassAtom::Class)) if self.unicode => {
                    return Err("Invalid character class");
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn eat_class_atom(&mut self) -> Validate<Option<ClassAtom>> {
        let start = self.pos;
        if self.eat('\\') {
            if let Some(atom) = self.eat_class_escape()? {
                return Ok(Some(atom));
            }
            if self.unicode {
                let is_class_escape = self
                    .current()
                    .is_some_and(|code| is_one_of(code, "c01234567"));
                return Err(if is_class_escape {
                    "Invalid class escape"
                } else {
                    "Invalid escape"
                });
            }
            self.pos = start;
        }
        Ok(self
            .eat_unless(|code| is_one_of(code, "]"))
            .map(ClassAtom::Char))
    }

    fn eat_class_escape(&mut self) -> Validate<Option<ClassAtom>> {
        let start = self.pos;
        if self.eat('b') {
            return Ok(Some(ClassAtom::Char(0x08)));
        }
        if self.unicode && self.eat('-') {
            return Ok(Some(ClassAtom::Char('-'.into())));
        }
        if !self.unicode && self.eat('c') {
            if let Some(code) =
                self.eat_unless(|code| !(is_decimal_digit(code) || is_one_of(code, "_")))
            {
                return Ok(Some(ClassAtom::Char(code % 0x20)));
            }
            self.pos = start;
        }
        if self.eat_character_class_escape()?.is_some() {
            return Ok(Some(ClassAtom::Class));
        }
        Ok(self.eat_character_escape()?.map(ClassAtom::Char))
    }

    fn eat_unless(&mut self, is_excluded: impl Fn(u32) -> bool) -> Option<u32> {
        let code = self.current().filter(|&code| !is_excluded(code))?;
        self.advance();
        Some(code)
    }

    // ## Set notation, with the `v` flag

    fn class_set_expression(&mut self) -> Validate<CharSet> {
        const INVALID: &str = "Invalid character in character class";
        let mut result = CharSet::Chars;
        if !self.eat_class_set_range()? {
            let Some(first) = self.eat_class_set_operand()? else {
                return Err(INVALID);
            };
            result = first;
            let start = self.pos;
            while self.eat_pair('&', '&') {
                let operand = if self.is_at('&') {
                    None
                } else {
                    self.eat_class_set_operand()?
                };
                match operand {
                    Some(CharSet::Strings) => {}
                    Some(CharSet::Chars) => result = CharSet::Chars,
                    None => return Err(INVALID),
                }
            }
            if self.pos != start {
                return Ok(result);
            }
            while self.eat_pair('-', '-') {
                if self.eat_class_set_operand()?.is_none() {
                    return Err(INVALID);
                }
            }
            if self.pos != start {
                return Ok(result);
            }
        }
        loop {
            if self.eat_class_set_range()? {
                continue;
            }
            match self.eat_class_set_operand()? {
                None => return Ok(result),
                Some(CharSet::Strings) => result = CharSet::Strings,
                Some(CharSet::Chars) => {}
            }
        }
    }

    fn eat_class_set_range(&mut self) -> Validate<bool> {
        let start = self.pos;
        if let Some(left) = self.eat_class_set_character()? {
            if self.eat('-') {
                if let Some(right) = self.eat_class_set_character()? {
                    return if left > right {
                        Err("Range out of order in character class")
                    } else {
                        Ok(true)
                    };
                }
            }
            self.pos = start;
        }
        Ok(false)
    }

    fn eat_class_set_operand(&mut self) -> Validate<Option<CharSet>> {
        if self.eat_class_set_character()?.is_some() {
            return Ok(Some(CharSet::Chars));
        }
        match self.eat_class_string_disjunction()? {
            None => self.eat_nested_class(),
            found => Ok(found),
        }
    }

    fn eat_nested_class(&mut self) -> Validate<Option<CharSet>> {
        let start = self.pos;
        if self.eat('[') {
            let negate = self.eat('^');
            let set = self.class_contents()?;
            if self.eat(']') {
                if negate && set == CharSet::Strings {
                    return Err("Negated character class may contain strings");
                }
                return Ok(Some(set));
            }
            self.pos = start;
        }
        if self.eat('\\') {
            if let Some(set) = self.eat_character_class_escape()? {
                return Ok(Some(set));
            }
            self.pos = start;
        }
        Ok(None)
    }

    /// `\q{abc|d}`
    fn eat_class_string_disjunction(&mut self) -> Validate<Option<CharSet>> {
        let start = self.pos;
        if !self.eat_pair('\\', 'q') {
            return Ok(None);
        }
        if !self.eat('{') {
            return Err("Invalid escape");
        }
        let mut set = self.class_string()?;
        while self.eat('|') {
            if self.class_string()? == CharSet::Strings {
                set = CharSet::Strings;
            }
        }
        if self.eat('}') {
            return Ok(Some(set));
        }
        self.pos = start;
        Ok(None)
    }

    fn class_string(&mut self) -> Validate<CharSet> {
        let mut count = 0;
        while self.eat_class_set_character()?.is_some() {
            count += 1;
        }
        Ok(if count == 1 {
            CharSet::Chars
        } else {
            CharSet::Strings
        })
    }

    fn eat_class_set_character(&mut self) -> Validate<Option<u32>> {
        let start = self.pos;
        if self.eat('\\') {
            if let Some(code) = self.eat_character_escape()? {
                return Ok(Some(code));
            }
            if let Some(code) = self.eat_unless(|code| !is_one_of(code, "!#%&,-:;<=>@`~")) {
                return Ok(Some(code));
            }
            if self.eat('b') {
                return Ok(Some(0x08));
            }
            self.pos = start;
            return Ok(None);
        }
        let Some(code) = self.current() else {
            return Ok(None);
        };
        if self.lookahead() == Some(code) && is_one_of(code, "!#$%&*+,.:;<=>?@^`~") {
            return Ok(None);
        }
        Ok(self.eat_unless(|code| is_one_of(code, "()-/[\\]{|}")))
    }
}
