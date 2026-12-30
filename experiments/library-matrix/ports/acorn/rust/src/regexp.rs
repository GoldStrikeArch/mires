//! The regular expression validator: disjunctions, terms, groups and escapes. Character classes
//! are in `regexp_class`.

use std::collections::HashMap;

use crate::chars::{is_identifier_part, is_identifier_start};

/// A failed check carries its message.
pub type Validate<T> = Result<T, &'static str>;

pub fn validate_flags(flags: &str, ecma_version: u32) -> Validate<()> {
    let is_valid = |flag| match flag {
        'g' | 'i' | 'm' => true,
        'u' | 'y' => ecma_version >= 6,
        's' => ecma_version >= 9,
        'd' => ecma_version >= 13,
        'v' => ecma_version >= 15,
        _ => false,
    };
    for (index, flag) in flags.char_indices() {
        if !is_valid(flag) {
            return Err("Invalid regular expression flag");
        }
        if flags[index + 1..].contains(flag) {
            return Err("Duplicate regular expression flag");
        }
    }
    if flags.contains('u') && flags.contains('v') {
        return Err("Invalid regular expression flag");
    }
    Ok(())
}

pub fn validate_pattern(pattern: &str, flags: &str, ecma_version: u32) -> Validate<()> {
    let unicode_sets = flags.contains('v');
    let unicode = unicode_sets || flags.contains('u');
    let mut validator = Validator {
        ecma_version,
        source: pattern.encode_utf16().collect(),
        unicode,
        unicode_sets,
        named_groups: unicode && ecma_version >= 9,
        pos: 0,
        last_assertion_is_quantifiable: false,
        capturing_groups: 0,
        max_back_reference: 0.0,
        group_names: HashMap::new(),
        back_reference_names: Vec::new(),
        branches: Vec::new(),
        branch: None,
    };
    validator.pattern()?;
    if !validator.named_groups && ecma_version >= 9 && !validator.group_names.is_empty() {
        // A named group turns `\k` into a reference everywhere in the pattern.
        validator.named_groups = true;
        validator.pattern()?;
    }
    Ok(())
}

/// An alternative of a disjunction. Groups of the same name must be in alternatives that exclude
/// each other.
struct Branch {
    parent: Option<usize>,
    /// The last branch that `separated` was asked about below this one.
    mark: Option<usize>,
}

/// Without the `u` or `v` flag the pattern is a sequence of UTF-16 units, so the validator works on
/// those.
pub struct Validator {
    ecma_version: u32,
    source: Vec<u16>,
    pub unicode: bool,
    pub unicode_sets: bool,
    named_groups: bool,
    pub pos: usize,
    last_assertion_is_quantifiable: bool,
    capturing_groups: u32,
    /// Fractional only in type: the digits of a reference may exceed any integer type.
    max_back_reference: f64,
    group_names: HashMap<String, Vec<usize>>,
    back_reference_names: Vec<String>,
    branches: Vec<Branch>,
    branch: Option<usize>,
}

impl Validator {
    pub fn ecma_version(&self) -> u32 {
        self.ecma_version
    }

    // ## Characters

    fn at(&self, index: usize, unicode: bool) -> Option<u32> {
        let unit = u32::from(*self.source.get(index)?);
        if !unicode || !(0xd800..0xdc00).contains(&unit) {
            return Some(unit);
        }
        match self.source.get(index + 1) {
            Some(&next @ 0xdc00..=0xdfff) => {
                Some(0x1_0000 + ((unit - 0xd800) << 10) + (u32::from(next) - 0xdc00))
            }
            _ => Some(unit),
        }
    }

    fn next_index(&self, index: usize, unicode: bool) -> usize {
        match self.at(index, unicode) {
            None => self.source.len(),
            Some(code) if code > 0xffff => index + 2,
            Some(_) => index + 1,
        }
    }

    pub fn current(&self) -> Option<u32> {
        self.at(self.pos, self.unicode)
    }

    pub fn lookahead(&self) -> Option<u32> {
        self.at(self.next_index(self.pos, self.unicode), self.unicode)
    }

    pub fn advance(&mut self) {
        self.pos = self.next_index(self.pos, self.unicode);
    }

    pub fn is_at(&self, char: char) -> bool {
        self.current() == Some(char.into())
    }

    pub fn eat(&mut self, char: char) -> bool {
        let found = self.is_at(char);
        if found {
            self.advance();
        }
        found
    }

    /// Eats two characters or none.
    pub fn eat_pair(&mut self, first: char, second: char) -> bool {
        let start = self.pos;
        let found = self.eat(first) && self.eat(second);
        if !found {
            self.pos = start;
        }
        found
    }

    // ## Pattern

    fn pattern(&mut self) -> Validate<()> {
        self.pos = 0;
        self.last_assertion_is_quantifiable = false;
        self.capturing_groups = 0;
        self.max_back_reference = 0.0;
        self.group_names.clear();
        self.back_reference_names.clear();
        self.branches.clear();
        self.branch = None;

        self.disjunction()?;
        if self.pos != self.source.len() {
            if self.eat(')') {
                return Err("Unmatched ')'");
            }
            if self.eat(']') || self.eat('}') {
                return Err("Lone quantifier brackets");
            }
        }
        if self.max_back_reference > f64::from(self.capturing_groups) {
            return Err("Invalid escape");
        }
        if self
            .back_reference_names
            .iter()
            .any(|name| !self.group_names.contains_key(name))
        {
            return Err("Invalid named capture referenced");
        }
        Ok(())
    }

    fn enter_branch(&mut self, parent: Option<usize>) {
        self.branch = Some(self.branches.len());
        self.branches.push(Branch { parent, mark: None });
    }

    fn disjunction(&mut self) -> Validate<()> {
        let track_branches = self.ecma_version >= 16;
        let parent = self.branch;
        if track_branches {
            self.enter_branch(parent);
        }
        self.alternative()?;
        while self.eat('|') {
            if track_branches {
                self.enter_branch(parent);
            }
            self.alternative()?;
        }
        self.branch = parent;
        if self.eat_quantifier(true)? {
            return Err("Nothing to repeat");
        }
        if self.eat('{') {
            return Err("Lone quantifier brackets");
        }
        Ok(())
    }

    fn alternative(&mut self) -> Validate<()> {
        while self.pos < self.source.len() && self.eat_term()? {}
        Ok(())
    }

    fn eat_term(&mut self) -> Validate<bool> {
        if self.eat_assertion()? {
            if self.last_assertion_is_quantifiable && self.eat_quantifier(false)? && self.unicode {
                return Err("Invalid quantifier");
            }
            return Ok(true);
        }
        let found = if self.unicode {
            self.eat_atom()?
        } else {
            self.eat_extended_atom()?
        };
        if found {
            self.eat_quantifier(false)?;
        }
        Ok(found)
    }

    fn eat_assertion(&mut self) -> Validate<bool> {
        let start = self.pos;
        self.last_assertion_is_quantifiable = false;
        if self.eat('^') || self.eat('$') || self.eat_pair('\\', 'B') || self.eat_pair('\\', 'b') {
            return Ok(true);
        }
        if self.eat_pair('(', '?') {
            let lookbehind = self.ecma_version >= 9 && self.eat('<');
            if self.eat('=') || self.eat('!') {
                self.disjunction()?;
                if !self.eat(')') {
                    return Err("Unterminated group");
                }
                self.last_assertion_is_quantifiable = !lookbehind;
                return Ok(true);
            }
        }
        self.pos = start;
        Ok(false)
    }

    // ## Quantifiers

    fn eat_quantifier(&mut self, no_error: bool) -> Validate<bool> {
        let found = self.eat('*')
            || self.eat('+')
            || self.eat('?')
            || self.eat_braced_quantifier(no_error)?;
        if found {
            self.eat('?');
        }
        Ok(found)
    }

    fn eat_braced_quantifier(&mut self, no_error: bool) -> Validate<bool> {
        let start = self.pos;
        if !self.eat('{') {
            return Ok(false);
        }
        if let Some(min) = self.eat_decimal_digits() {
            let max = if self.eat(',') {
                self.eat_decimal_digits()
            } else {
                None
            };
            if self.eat('}') {
                if max.is_some_and(|max| max < min) && !no_error {
                    return Err("numbers out of order in {} quantifier");
                }
                return Ok(true);
            }
        }
        if self.unicode && !no_error {
            return Err("Incomplete quantifier");
        }
        self.pos = start;
        Ok(false)
    }

    // ## Atoms

    fn eat_atom(&mut self) -> Validate<bool> {
        Ok(self.eat_pattern_characters()
            || self.eat('.')
            || self.eat_atom_escape_sequence()?
            || self.eat_character_class()?
            || self.eat_uncapturing_group()?
            || self.eat_capturing_group()?)
    }

    fn eat_extended_atom(&mut self) -> Validate<bool> {
        if self.eat('.')
            || self.eat_atom_escape_sequence()?
            || self.eat_character_class()?
            || self.eat_uncapturing_group()?
            || self.eat_capturing_group()?
        {
            return Ok(true);
        }
        if self.eat_braced_quantifier(true)? {
            return Err("Nothing to repeat");
        }
        Ok(self.eat_extended_pattern_character())
    }

    fn eat_pattern_characters(&mut self) -> bool {
        let start = self.pos;
        while self
            .current()
            .is_some_and(|code| !is_syntax_character(code))
        {
            self.advance();
        }
        self.pos != start
    }

    fn eat_extended_pattern_character(&mut self) -> bool {
        let found = self
            .current()
            .is_some_and(|code| !is_one_of(code, "$()*+.?[^|"));
        if found {
            self.advance();
        }
        found
    }

    // ## Groups

    fn eat_uncapturing_group(&mut self) -> Validate<bool> {
        let start = self.pos;
        if self.eat_pair('(', '?') {
            if self.ecma_version >= 16 {
                self.modifiers()?;
            }
            if self.eat(':') {
                self.disjunction()?;
                return if self.eat(')') {
                    Ok(true)
                } else {
                    Err("Unterminated group")
                };
            }
        }
        self.pos = start;
        Ok(false)
    }

    fn modifiers(&mut self) -> Validate<()> {
        let added = self.eat_modifiers();
        let has_hyphen = self.eat('-');
        if has_duplicates(&added) {
            return Err("Duplicate regular expression modifiers");
        }
        if has_hyphen {
            let removed = self.eat_modifiers();
            if added.is_empty() && removed.is_empty() && self.is_at(':') {
                return Err("Invalid regular expression modifiers");
            }
            if has_duplicates(&removed) || removed.iter().any(|modifier| added.contains(modifier)) {
                return Err("Duplicate regular expression modifiers");
            }
        }
        Ok(())
    }

    fn eat_modifiers(&mut self) -> Vec<u32> {
        let mut modifiers = Vec::new();
        while let Some(code) = self.current().filter(|&code| is_one_of(code, "ims")) {
            modifiers.push(code);
            self.advance();
        }
        modifiers
    }

    fn eat_capturing_group(&mut self) -> Validate<bool> {
        if !self.eat('(') {
            return Ok(false);
        }
        if self.ecma_version >= 9 {
            self.group_specifier()?;
        } else if self.is_at('?') {
            return Err("Invalid group");
        }
        self.disjunction()?;
        if !self.eat(')') {
            return Err("Unterminated group");
        }
        self.capturing_groups += 1;
        Ok(true)
    }

    fn group_specifier(&mut self) -> Validate<()> {
        if !self.eat('?') {
            return Ok(());
        }
        let Some(name) = self.eat_group_name()? else {
            return Err("Invalid group");
        };
        let branches = self.group_names.get(&name).cloned();
        let is_duplicate = match (&branches, self.branch) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(known), Some(branch)) => {
                known.iter().any(|&other| !self.separated(other, branch))
            }
        };
        if is_duplicate {
            return Err("Duplicate capture group name");
        }
        self.group_names
            .entry(name)
            .or_default()
            .extend(self.branch);
        Ok(())
    }

    /// Whether two branches are different alternatives of one disjunction, or inside such.
    fn separated(&mut self, first: usize, second: usize) -> bool {
        let mut mark = Some(first);
        while let Some(branch) = mark {
            self.branches[branch].mark = Some(first);
            mark = self.branches[branch].parent;
        }
        let mut scan = Some(second);
        while let Some(branch) = scan {
            if self.branches[branch].mark == Some(first) {
                return branch != second && branch != first;
            }
            scan = self.branches[branch].parent;
        }
        second != first
    }

    /// `<name>`
    fn eat_group_name(&mut self) -> Validate<Option<String>> {
        if !self.eat('<') {
            return Ok(None);
        }
        match self.eat_identifier_name()? {
            Some(name) if self.eat('>') => Ok(Some(name)),
            _ => Err("Invalid capture group name"),
        }
    }

    fn eat_identifier_name(&mut self) -> Validate<Option<String>> {
        let Some(start) = self.eat_identifier_char(|code| is_identifier_start(code, true))? else {
            return Ok(None);
        };
        let mut name = String::from(start);
        while let Some(part) = self.eat_identifier_char(|code| {
            is_identifier_part(code, true) || matches!(code, 0x200c | 0x200d)
        })? {
            name.push(part);
        }
        Ok(Some(name))
    }

    /// Names take whole characters even without the `u` flag, since ES2020.
    fn eat_identifier_char(&mut self, is_allowed: impl Fn(u32) -> bool) -> Validate<Option<char>> {
        let start = self.pos;
        let unicode = self.unicode || self.ecma_version >= 11;
        let mut code = self.at(self.pos, unicode);
        self.pos = self.next_index(self.pos, unicode);
        if code == Some('\\'.into()) {
            code = self.eat_unicode_escape(self.ecma_version >= 11)?.or(code);
        }
        let char = code
            .filter(|&code| is_allowed(code))
            .and_then(char::from_u32);
        if char.is_none() {
            self.pos = start;
        }
        Ok(char)
    }

    // ## Escapes

    fn eat_atom_escape_sequence(&mut self) -> Validate<bool> {
        let start = self.pos;
        let found = self.eat('\\') && self.eat_atom_escape()?;
        if !found {
            self.pos = start;
        }
        Ok(found)
    }

    fn eat_atom_escape(&mut self) -> Validate<bool> {
        if self.eat_back_reference()
            || self.eat_character_class_escape()?.is_some()
            || self.eat_character_escape()?.is_some()
            || (self.named_groups && self.eat_named_back_reference()?)
        {
            return Ok(true);
        }
        if self.unicode {
            return Err(if self.is_at('c') {
                "Invalid unicode escape"
            } else {
                "Invalid escape"
            });
        }
        Ok(false)
    }

    fn eat_back_reference(&mut self) -> bool {
        let start = self.pos;
        if !matches!(self.current(), Some(0x31..=0x39)) {
            return false;
        }
        let reference = self.eat_decimal_digits().unwrap_or_default();
        if self.unicode {
            self.max_back_reference = self.max_back_reference.max(reference);
            return true;
        }
        let found = reference <= f64::from(self.capturing_groups);
        if !found {
            self.pos = start;
        }
        found
    }

    fn eat_named_back_reference(&mut self) -> Validate<bool> {
        if !self.eat('k') {
            return Ok(false);
        }
        let Some(name) = self.eat_group_name()? else {
            return Err("Invalid named reference");
        };
        self.back_reference_names.push(name);
        Ok(true)
    }

    /// The character an escape stands for.
    pub fn eat_character_escape(&mut self) -> Validate<Option<u32>> {
        if let Some(code) = self
            .eat_control_escape()
            .or_else(|| self.eat_control_letter_escape())
            .or_else(|| self.eat_zero())
        {
            return Ok(Some(code));
        }
        if let Some(code) = self.eat_hex_escape()? {
            return Ok(Some(code));
        }
        if let Some(code) = self.eat_unicode_escape(false)? {
            return Ok(Some(code));
        }
        if let Some(code) = self.eat_legacy_octal_escape() {
            return Ok(Some(code));
        }
        Ok(self.eat_identity_escape())
    }

    fn eat_control_escape(&mut self) -> Option<u32> {
        let code = match char::from_u32(self.current()?)? {
            't' => 0x09,
            'n' => 0x0a,
            'v' => 0x0b,
            'f' => 0x0c,
            'r' => 0x0d,
            _ => return None,
        };
        self.advance();
        Some(code)
    }

    fn eat_control_letter_escape(&mut self) -> Option<u32> {
        let start = self.pos;
        if self.eat('c') {
            if let Some(code) = self.current().filter(|&code| is_control_letter(code)) {
                self.advance();
                return Some(code % 0x20);
            }
        }
        self.pos = start;
        None
    }

    fn eat_zero(&mut self) -> Option<u32> {
        if !self.is_at('0') || self.lookahead().is_some_and(is_decimal_digit) {
            return None;
        }
        self.advance();
        Some(0)
    }

    fn eat_hex_escape(&mut self) -> Validate<Option<u32>> {
        let start = self.pos;
        if !self.eat('x') {
            return Ok(None);
        }
        let code = self.eat_fixed_hex_digits(2);
        if code.is_none() {
            if self.unicode {
                return Err("Invalid escape");
            }
            self.pos = start;
        }
        Ok(code)
    }

    fn eat_unicode_escape(&mut self, force_unicode: bool) -> Validate<Option<u32>> {
        let start = self.pos;
        let unicode = force_unicode || self.unicode;
        if !self.eat('u') {
            return Ok(None);
        }
        if let Some(lead) = self.eat_fixed_hex_digits(4) {
            if unicode && (0xd800..=0xdbff).contains(&lead) {
                let lead_end = self.pos;
                if self.eat_pair('\\', 'u') {
                    if let Some(trail @ 0xdc00..=0xdfff) = self.eat_fixed_hex_digits(4) {
                        return Ok(Some((lead - 0xd800) * 0x400 + (trail - 0xdc00) + 0x1_0000));
                    }
                }
                self.pos = lead_end;
            }
            return Ok(Some(lead));
        }
        if unicode {
            if self.eat('{') {
                if let Some(code) = self
                    .eat_hex_digits()
                    .filter(|&code| code <= f64::from(0x10_ffff))
                {
                    if self.eat('}') {
                        return Ok(Some(code as u32));
                    }
                }
            }
            return Err("Invalid unicode escape");
        }
        self.pos = start;
        Ok(None)
    }

    fn eat_legacy_octal_escape(&mut self) -> Option<u32> {
        if self.unicode {
            return None;
        }
        let first = self.eat_octal_digit()?;
        let Some(second) = self.eat_octal_digit() else {
            return Some(first);
        };
        if first > 3 {
            return Some(first * 8 + second);
        }
        Some(
            self.eat_octal_digit()
                .map_or(first * 8 + second, |third| first * 64 + second * 8 + third),
        )
    }

    fn eat_identity_escape(&mut self) -> Option<u32> {
        let code = self.current()?;
        let is_allowed = if self.unicode {
            is_syntax_character(code) || is_one_of(code, "/")
        } else {
            !is_one_of(code, "c") && !(self.named_groups && is_one_of(code, "k"))
        };
        if !is_allowed {
            return None;
        }
        self.advance();
        Some(code)
    }

    // ## Digits

    fn eat_digit(&mut self, radix: u32) -> Option<u32> {
        let digit = char::from_u32(self.current()?)?.to_digit(radix)?;
        self.advance();
        Some(digit)
    }

    /// The value is a float because any number of digits may follow.
    fn eat_digits(&mut self, radix: u32) -> Option<f64> {
        let mut value = f64::from(self.eat_digit(radix)?);
        while let Some(digit) = self.eat_digit(radix) {
            value = f64::from(radix) * value + f64::from(digit);
        }
        Some(value)
    }

    fn eat_decimal_digits(&mut self) -> Option<f64> {
        self.eat_digits(10)
    }

    fn eat_hex_digits(&mut self) -> Option<f64> {
        self.eat_digits(16)
    }

    fn eat_octal_digit(&mut self) -> Option<u32> {
        self.eat_digit(8)
    }

    fn eat_fixed_hex_digits(&mut self, length: usize) -> Option<u32> {
        let start = self.pos;
        let mut value = 0;
        for _ in 0..length {
            let Some(digit) = self.eat_digit(16) else {
                self.pos = start;
                return None;
            };
            value = 16 * value + digit;
        }
        Some(value)
    }
}

pub fn is_one_of(code: u32, chars: &str) -> bool {
    char::from_u32(code).is_some_and(|char| chars.contains(char))
}

fn is_syntax_character(code: u32) -> bool {
    is_one_of(code, "$()*+.?[\\]^{|}")
}

pub fn is_control_letter(code: u32) -> bool {
    matches!(code, 0x41..=0x5a | 0x61..=0x7a)
}

pub fn is_decimal_digit(code: u32) -> bool {
    matches!(code, 0x30..=0x39)
}

fn has_duplicates(modifiers: &[u32]) -> bool {
    modifiers
        .iter()
        .enumerate()
        .any(|(index, modifier)| modifiers[index + 1..].contains(modifier))
}
