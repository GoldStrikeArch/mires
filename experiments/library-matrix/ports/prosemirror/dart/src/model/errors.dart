/// An operation that its input makes impossible. Anything else that is thrown
/// is a bug.
class ProseMirrorException implements Exception {
  final String message;

  const ProseMirrorException(this.message);

  @override
  String toString() => message;
}

/// The content of a replacement does not fit. A step reports it as a failure
/// instead.
final class ReplaceException extends ProseMirrorException {
  const ReplaceException(super.message);
}

/// An attribute value of the wrong type.
final class ValidationException extends ProseMirrorException {
  const ValidationException(super.message);
}

/// A step that a transform had to apply has failed.
final class TransformException extends ProseMirrorException {
  const TransformException(super.message);
}
