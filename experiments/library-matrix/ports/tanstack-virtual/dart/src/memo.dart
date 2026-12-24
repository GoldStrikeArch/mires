/// `memo` of virtual-core: the result stays until one of the dependencies changes identity.
class Memo<D extends Object, R> {
  Memo(this._same, this.result, [this.deps]);

  final bool Function(D, D) _same;
  D? deps;
  R result;

  /// Stores the dependencies; true when the result has to be computed again.
  bool changed(D next) {
    final previous = deps;
    if (previous != null && _same(previous, next)) return false;
    deps = next;
    return true;
  }
}
