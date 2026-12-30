enum _State { unread, reading, known }

/// Whether the computation in progress read a fact that is itself being computed.
bool _broke = false;

/// Zod's `defineLazyInternal`: a fact about a schema, computed on first read and then kept. A recursive read gives the
/// default, and what was computed from it is not kept.
class LazyProp<T> {
  LazyProp(this._default, this._compute) : _known = _default;

  final T _default;
  final T Function() _compute;
  T _known;
  _State _state = _State.unread;

  T get value {
    switch (_state) {
      case _State.known:
        return _known;
      case _State.reading:
        _broke = true;
        return _default;
      case _State.unread:
        _state = _State.reading;
        final outer = _broke;
        _broke = false;
        final value = _known = _compute();
        _state = _broke ? _State.unread : _State.known;
        _broke = _broke || outer;
        return value;
    }
  }
}
