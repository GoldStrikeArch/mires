//! The word lists that acorn tests with regular expressions, as sets.

use std::collections::HashSet;
use std::sync::LazyLock;

pub type WordSet = HashSet<&'static str>;

const ES5_KEYWORDS: [&str; 29] = [
    "break",
    "case",
    "catch",
    "continue",
    "debugger",
    "default",
    "do",
    "else",
    "finally",
    "for",
    "function",
    "if",
    "return",
    "switch",
    "throw",
    "try",
    "var",
    "while",
    "with",
    "null",
    "true",
    "false",
    "instanceof",
    "typeof",
    "void",
    "delete",
    "new",
    "in",
    "this",
];

static ES5: LazyLock<WordSet> = LazyLock::new(|| ES5_KEYWORDS.into());
static ES5_MODULE: LazyLock<WordSet> = LazyLock::new(|| extended(&ES5, &["export", "import"]));
static ES6: LazyLock<WordSet> = LazyLock::new(|| {
    extended(
        &ES5,
        &["const", "class", "extends", "export", "import", "super"],
    )
});

fn extended(words: &WordSet, more: &[&'static str]) -> WordSet {
    words.iter().chain(more).copied().collect()
}

/// The keywords of an edition.
pub fn keywords(ecma_version: u32, in_module: bool) -> &'static WordSet {
    match ecma_version {
        6.. => &ES6,
        _ if in_module => &ES5_MODULE,
        _ => &ES5,
    }
}

/// Words that cannot name a variable although they are no keywords of the edition.
pub struct ReservedWords {
    pub sloppy: WordSet,
    pub strict: WordSet,
    /// The words that strict mode forbids to bind or assign to.
    pub strict_bind: WordSet,
}

impl ReservedWords {
    pub fn new(ecma_version: u32, in_module: bool) -> Self {
        let mut sloppy = match ecma_version {
            // acorn allows reserved words in ES3 unless it is told otherwise.
            0..=4 => WordSet::new(),
            5 => [
                "class", "enum", "extends", "super", "const", "export", "import",
            ]
            .into(),
            _ => ["enum"].into(),
        };
        if in_module && ecma_version >= 5 {
            sloppy.insert("await");
        }
        let strict = extended(
            &sloppy,
            &[
                "implements",
                "interface",
                "let",
                "package",
                "private",
                "protected",
                "public",
                "static",
                "yield",
            ],
        );
        let strict_bind = extended(&strict, &["eval", "arguments"]);
        Self {
            sloppy,
            strict,
            strict_bind,
        }
    }

    pub fn contains(&self, word: &str, strict: bool) -> bool {
        if strict {
            self.strict.contains(word)
        } else {
            self.sloppy.contains(word)
        }
    }
}
