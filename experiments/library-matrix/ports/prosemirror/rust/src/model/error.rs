use std::fmt;

/// An operation that its input makes impossible.
#[derive(Debug, Clone)]
pub enum Error {
    /// An argument, a schema or serialized data is invalid.
    Range(String),
    /// The content of a replacement does not fit. A step reports it as a failure.
    Replace(String),
    /// An attribute value has the wrong type. Attribute steps report it as a failure.
    Validation(String),
    /// A step that a transform had to apply has failed.
    Transform(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn range(message: impl Into<String>) -> Self {
        Error::Range(message.into())
    }

    pub fn replace(message: impl Into<String>) -> Self {
        Error::Replace(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Error::Range(message)
        | Error::Replace(message)
        | Error::Validation(message)
        | Error::Transform(message)) = self;
        f.write_str(message)
    }
}

impl std::error::Error for Error {}
