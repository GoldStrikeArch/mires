import 'step_map.dart';

/// A pipeline of step maps. A mirror records that one map undoes another: a
/// position deleted by the first is then recovered at the second.
final class Mapping implements Mappable {
  List<StepMap> _maps;
  List<int>? _mirror;
  final int from;
  int _to;

  /// False while the lists are shared with the mapping that this is a slice of.
  bool _ownData;

  Mapping() : this._([], null, 0, 0, ownData: true);

  Mapping._(
    this._maps,
    this._mirror,
    this.from,
    this._to, {
    required bool ownData,
  }) : _ownData = ownData;

  List<StepMap> get maps => _maps;
  int get to => _to;

  Mapping slice(int from) =>
      Mapping._(_maps, _mirror, from, _maps.length, ownData: false);

  void appendMap(StepMap map, [int? mirrors]) {
    if (!_ownData) {
      _maps = _maps.toList();
      _mirror = _mirror?.toList();
      _ownData = true;
    }
    _maps.add(map);
    _to = _maps.length;
    if (mirrors != null) setMirror(_maps.length - 1, mirrors);
  }

  int? _getMirror(int n) {
    final mirror = _mirror;
    if (mirror == null) return null;
    for (var i = 0; i < mirror.length; i++) {
      if (mirror[i] == n) return mirror[i.isOdd ? i - 1 : i + 1];
    }
    return null;
  }

  void setMirror(int n, int m) => (_mirror ??= []).addAll([n, m]);

  void appendMappingInverted(Mapping mapping) {
    final totalSize = _maps.length + (mapping.to - mapping.from);
    for (var i = mapping.to - 1; i >= mapping.from; i--) {
      final mirror = mapping._getMirror(i);
      final mirrored = mirror != null && mirror > i && mirror < mapping.to;
      appendMap(
        mapping.maps[i].invert(),
        mirrored ? totalSize - (mirror - mapping.from) - 1 : null,
      );
    }
  }

  Mapping invert() => Mapping()..appendMappingInverted(this);

  @override
  int map(int pos, [int assoc = 1]) {
    if (_mirror != null) return mapResult(pos, assoc).pos;
    for (var i = from; i < _to; i++) {
      pos = _maps[i].map(pos, assoc);
    }
    return pos;
  }

  @override
  MapResult mapResult(int pos, [int assoc = 1]) {
    var deletion = 0;
    for (var i = from; i < _to; i++) {
      final result = _maps[i].mapResult(pos, assoc);
      if (result.recover case final recovery?) {
        final mirror = _getMirror(i);
        if (mirror != null && mirror > i && mirror < _to) {
          i = mirror;
          pos = _maps[mirror].recover(recovery);
          continue;
        }
      }
      deletion |= result.deletion;
      pos = result.pos;
    }
    return MapResult(pos, deletion);
  }
}
