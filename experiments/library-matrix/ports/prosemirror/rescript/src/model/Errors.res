// The operations that their input makes impossible. Any other exception is a bug.

exception RangeError(string)

/** The content of a replacement does not fit. A step reports it as a failure instead. */
exception ReplaceError(string)

/** An attribute value of the wrong type. */
exception ValidationError(string)

/** A step that a transform had to apply has failed. */
exception TransformError(string)

let range = message => throw(RangeError(message))
