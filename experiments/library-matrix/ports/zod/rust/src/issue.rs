//! Issues as parsers raise them, the payload that carries them, and the finished issues.

use std::rc::Rc;

use mires::JsValue;

use crate::host::Text;
use crate::messages;
use crate::ordered::Literal;

/// The `error` parameter of a schema or check.
pub type ErrorText = Option<Rc<str>>;

#[derive(Clone, Copy)]
pub enum PathKey {
    Number(f64),
    Name(Text),
}

#[derive(Clone)]
pub enum Details {
    InvalidType {
        expected: Text,
        received: Option<Text>,
        format: Option<Text>,
    },
    InvalidValue {
        values: Rc<[Literal]>,
    },
    TooBig(Bound),
    TooSmall(Bound),
    InvalidFormat(Format),
    NotMultipleOf {
        divisor: f64,
    },
    UnrecognizedKeys {
        keys: Vec<Text>,
    },
    InvalidKey {
        issues: Vec<ZodIssue>,
    },
    InvalidUnion {
        errors: Vec<Vec<ZodIssue>>,
    },
    NoMatchingDiscriminator {
        discriminator: Text,
        options: Vec<Literal>,
    },
    Custom,
}

#[derive(Clone)]
pub struct Bound {
    pub origin: Text,
    pub limit: f64,
    pub inclusive: bool,
    pub exact: bool,
    pub note: Option<Text>,
}

#[derive(Clone)]
pub enum Format {
    /// A format with a name in the messages; `url` has no pattern.
    Named {
        format: Text,
        label: Text,
        pattern: Option<Text>,
    },
    Regex {
        pattern: Text,
    },
    Includes(Text),
    StartsWith(Text),
    EndsWith(Text),
}

/// An issue on its way out of the parsers.
#[derive(Clone)]
pub struct Issue {
    pub details: Details,
    pub input: JsValue,
    pub path: Option<Vec<PathKey>>,
    pub message: Option<Rc<str>>,
    /// The error parameter of whatever raised the issue, and of the schema a check belongs to.
    pub own_error: ErrorText,
    pub schema_error: Option<ErrorText>,
    /// Zod's `continue`: `None` and `false` both abort, but only `false` stops the length checks.
    pub resume: Option<bool>,
}

impl Issue {
    pub fn new(details: Details, input: JsValue, own_error: &ErrorText) -> Self {
        Self {
            details,
            input,
            path: None,
            message: None,
            own_error: own_error.clone(),
            schema_error: None,
            resume: None,
        }
    }

    pub fn resuming(self, resume: bool) -> Self {
        Self {
            resume: Some(resume),
            ..self
        }
    }

    pub fn at(self, path: Vec<PathKey>) -> Self {
        Self {
            path: Some(path),
            ..self
        }
    }

    pub fn is_unrecognized_keys(&self) -> bool {
        matches!(self.details, Details::UnrecognizedKeys { .. })
    }
}

/// An issue as `safeParse` reports it.
#[derive(Clone)]
pub struct ZodIssue {
    pub details: Details,
    pub path: Vec<PathKey>,
    pub message: Rc<str>,
}

/// Zod's `finalizeIssue`.
pub fn finalize(issue: Issue) -> ZodIssue {
    let message = issue
        .message
        .clone()
        .filter(|message| !message.is_empty())
        .or_else(|| issue.own_error.clone())
        .or_else(|| issue.schema_error.clone().flatten())
        .unwrap_or_else(|| messages::english(&issue).into());
    ZodIssue {
        details: issue.details,
        path: issue.path.unwrap_or_default(),
        message,
    }
}

pub fn finalize_all(issues: Vec<Issue>) -> Vec<ZodIssue> {
    issues.into_iter().map(finalize).collect()
}

pub struct Payload {
    pub value: JsValue,
    pub issues: Vec<Issue>,
    pub aborted: bool,
    /// The value is a container that is still being parsed further up.
    pub memo: bool,
}

impl Payload {
    pub fn new(value: JsValue) -> Self {
        Self {
            value,
            issues: Vec::new(),
            aborted: false,
            memo: false,
        }
    }

    pub fn fail(mut self, issue: Issue) -> Self {
        self.issues.push(issue);
        self
    }

    pub fn is_aborted(&self, start: usize) -> bool {
        self.aborted
            || self.issues[start..]
                .iter()
                .any(|issue| issue.resume != Some(true))
    }

    pub fn is_explicitly_aborted(&self) -> bool {
        self.aborted || self.issues.iter().any(|issue| issue.resume == Some(false))
    }

    /// Takes over the issues of a child at `key`: `push(...prefixIssues(key, issues))`.
    pub fn adopt(&mut self, key: PathKey, issues: Vec<Issue>) {
        self.issues.extend(issues.into_iter().map(|mut issue| {
            issue.path.get_or_insert_with(Vec::new).insert(0, key);
            issue
        }));
    }

    /// Zod's `attachSchema`.
    pub fn attach_schema(&mut self, start: usize, error: &ErrorText) {
        for issue in &mut self.issues[start..] {
            issue.schema_error.get_or_insert_with(|| error.clone());
        }
    }
}
