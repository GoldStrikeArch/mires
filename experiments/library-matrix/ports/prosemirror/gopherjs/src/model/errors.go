package model

import "strings"

// ErrorKind tells which operation the input made impossible. Everything else that goes wrong is a
// bug, and panics.
type ErrorKind int

const (
	RangeError ErrorKind = iota
	// ReplaceError says that the content of a replacement does not fit. A step reports it as a
	// failure instead.
	ReplaceError
	// ValidationError is about an attribute value of the wrong type.
	ValidationError
	// TransformError says that a step that had to apply has failed.
	TransformError
)

// Error has a Text as its message, as messages quote document text and can cut a pair in half.
type Error struct {
	Kind    ErrorKind
	Message Text
}

func (e *Error) Error() string { return e.Message.String() }

// newError joins the parts of a message.
func newError(kind ErrorKind, parts ...string) error {
	return &Error{kind, NewText(strings.Join(parts, ""))}
}

// NewRangeError joins the parts of a message.
func NewRangeError(parts ...string) error { return newError(RangeError, parts...) }
