import 'element.dart';

/// Keeps what was computed for the last version of each element.
final class VersionCache<T extends Object> {
  final _entries = Expando<(int, T)>();

  T getOrCompute(Element element, T Function() compute) {
    if (_entries[element] case (final version, final value)
        when version == element.version) {
      return value;
    }
    final value = compute();
    _entries[element] = (element.version, value);
    return value;
  }
}
