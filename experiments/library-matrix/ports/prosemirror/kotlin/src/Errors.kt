package prosemirror

/** An operation that its input makes impossible. Anything else that is thrown is a bug. */
open class ProseMirrorException(override val message: String) : Exception(message)

/** The content of a replacement does not fit. A step reports it as a failure instead. */
class ReplaceException(message: String) : ProseMirrorException(message)

/** An attribute value of the wrong type. */
class ValidationException(message: String) : ProseMirrorException(message)

/** A step that a transform had to apply has failed. */
class TransformException(message: String) : ProseMirrorException(message)
