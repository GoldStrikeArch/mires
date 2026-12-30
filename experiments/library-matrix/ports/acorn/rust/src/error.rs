//! Parse failures.

pub struct SyntaxError {
    pub message: String,
    pub pos: usize,
    pub line: u32,
    pub column: usize,
    /// How far the tokenizer had read.
    pub raised_at: usize,
}

pub enum Failure {
    Syntax(SyntaxError),
    /// A malformed escape inside a template, which is only an error if the template is untagged.
    InvalidTemplateEscape,
}

pub type Parse<T> = Result<T, Box<Failure>>;
