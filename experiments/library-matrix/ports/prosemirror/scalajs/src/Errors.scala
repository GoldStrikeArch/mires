package prosemirror

/** An operation that its input makes impossible. Anything else that is thrown is a bug. */
class ProseMirrorException(message: String) extends Exception(message)

/** The content of a replacement does not fit. A step reports it as a failure instead. */
class ReplaceException(message: String) extends ProseMirrorException(message)

/** An attribute value of the wrong type. */
class ValidationException(message: String) extends ProseMirrorException(message)

/** A step that a transform had to apply has failed. */
class TransformException(message: String) extends ProseMirrorException(message)

def fail(message: String): Nothing = throw ProseMirrorException(message)
