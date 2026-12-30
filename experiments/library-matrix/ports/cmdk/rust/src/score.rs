//! command-score: how well a typed text matches a command.

use std::collections::HashMap;

const CONTINUE_MATCH: f64 = 1.0;
const SPACE_WORD_JUMP: f64 = 0.9;
const NON_SPACE_WORD_JUMP: f64 = 0.8;
const CHARACTER_JUMP: f64 = 0.17;
const TRANSPOSITION: f64 = 0.1;
const SKIPPED: f64 = 0.999;
const CASE_MISMATCH: f64 = 0.9999;
const NOT_COMPLETE: f64 = 0.99;

/// The white space of JavaScript's `\s` and `trim`, which is not quite Rust's.
fn is_space(char: char) -> bool {
    char == '\u{feff}' || (char.is_whitespace() && char != '\u{85}')
}

pub fn trim(text: &str) -> &str {
    text.trim_matches(is_space)
}

fn is_unit(unit: u16, test: impl Fn(char) -> bool) -> bool {
    char::from_u32(unit.into()).is_some_and(test)
}

fn is_gap(unit: u16) -> bool {
    is_unit(unit, |char| "\\/_+.#\"@[({&".contains(char))
}

fn is_break(unit: u16) -> bool {
    is_unit(unit, |char| char == '-' || is_space(char))
}

fn format_input(text: &str) -> Vec<u16> {
    let lower = text.to_lowercase();
    lower
        .encode_utf16()
        .map(|unit| {
            if is_break(unit) {
                u16::from(b' ')
            } else {
                unit
            }
        })
        .collect()
}

/// Scores count UTF-16 units, and the lower-case text can be longer than the text.
struct Matcher {
    text: Vec<u16>,
    query: Vec<u16>,
    lower_text: Vec<u16>,
    lower_query: Vec<u16>,
    /// Scores by `from,query_at`.
    results: HashMap<String, f64>,
}

impl Matcher {
    fn count(&self, from: usize, to: usize, test: fn(u16) -> bool) -> f64 {
        let skipped = self.text.iter().take(to).skip(from);
        skipped.filter(|unit| test(**unit)).count() as f64
    }

    fn find(&self, wanted: u16, from: usize) -> Option<usize> {
        let rest = self.lower_text.get(from..)?;
        rest.iter()
            .position(|unit| *unit == wanted)
            .map(|at| from + at)
    }

    /// The score of a match at `index` after a jump from `from`.
    fn jump(&self, score: f64, from: usize, index: usize) -> f64 {
        if index == from {
            return score * CONTINUE_MATCH;
        }
        let (factor, skipped) = match self.text.get(index - 1) {
            Some(&unit) if is_gap(unit) => {
                (NON_SPACE_WORD_JUMP, self.count(from, index - 1, is_gap))
            }
            Some(&unit) if is_break(unit) => {
                (SPACE_WORD_JUMP, self.count(from, index - 1, is_break))
            }
            _ => (CHARACTER_JUMP, (index - from) as f64),
        };
        if from > 0 {
            score * factor * SKIPPED.powf(skipped)
        } else {
            score * factor
        }
    }

    fn score(&mut self, from: usize, query_at: usize) -> f64 {
        if query_at == self.query.len() {
            return if from == self.text.len() {
                CONTINUE_MATCH
            } else {
                NOT_COMPLETE
            };
        }
        let key = format!("{from},{query_at}");
        if let Some(&score) = self.results.get(&key) {
            return score;
        }
        let Some(&wanted) = self.lower_query.get(query_at) else {
            return 0.0;
        };
        let after = self.lower_query.get(query_at + 1).copied();
        let mut high_score = 0.0;
        let mut next = self.find(wanted, from);
        while let Some(index) = next {
            let mut score = self.score(index + 1, query_at + 1);
            if score > high_score {
                score = self.jump(score, from, index);
                if self.text.get(index) != self.query.get(query_at) {
                    score *= CASE_MISMATCH;
                }
            }
            let before = index.checked_sub(1).map(|at| self.lower_text[at]);
            if (score < TRANSPOSITION && before == after)
                || (after == Some(wanted) && before != Some(wanted))
            {
                let transposed = self.score(index + 1, query_at + 2) * TRANSPOSITION;
                if transposed > score {
                    score = transposed;
                }
            }
            if score > high_score {
                high_score = score;
            }
            next = self.find(wanted, index + 1);
        }
        self.results.insert(key, high_score);
        high_score
    }
}

pub fn command_score(text: &str, query: &str, aliases: &[String]) -> f64 {
    let text = if aliases.is_empty() {
        text.to_owned()
    } else {
        format!("{text} {}", aliases.join(" "))
    };
    let mut matcher = Matcher {
        text: text.encode_utf16().collect(),
        query: query.encode_utf16().collect(),
        lower_text: format_input(&text),
        lower_query: format_input(query),
        results: HashMap::new(),
    };
    matcher.score(0, 0)
}
