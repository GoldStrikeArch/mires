// The digest: node counts by type and a hash over everything the walk reports.

import 'ast.dart';
import 'host.dart';
import 'parser.dart';
import 'walk.dart';

const _prime = 0x01000193;
const _two32 = 4294967296.0;
const _two53 = 9007199254740992.0;

class Digest implements Sink {
  final _counts = List.filled(NodeType.values.length, 0);
  int _hash = 0x811c9dc5;
  int _nodes = 0;

  int get hash => _hash;

  int get nodes => _nodes;

  /// The counts of the node types that occur.
  Iterable<(NodeType, int)> get types => [
    for (final type in NodeType.values)
      if (_counts[type.index] > 0) (type, _counts[type.index]),
  ];

  void _mix(int value) => _hash = imul(_hash ^ value, _prime);

  void _units(String text) {
    for (var i = 0; i < text.length; i++) {
      _mix(text.codeUnitAt(i));
    }
    _mix(text.length + 1);
  }

  void _span(int start, int end, SourceLocation? loc, SourceRange? range) {
    _mix(start);
    _mix(end);
    if (loc != null) {
      _mix(loc.start.line);
      _mix(loc.start.column);
      _mix(loc.end.line);
      _mix(loc.end.column);
    }
    if (range != null) {
      _mix(range.start);
      _mix(range.end);
    }
  }

  void node(Node node) {
    final ordinal = node.type.index;
    _nodes++;
    _counts[ordinal]++;
    _mix(ordinal + 1);
    _span(node.start, node.end, node.loc, node.range);
    node.fields(this);
  }

  void comment(Comment comment) {
    flag('block', comment.isBlock);
    _span(comment.start, comment.end, comment.loc, comment.range);
    _units(comment.text);
  }

  @override
  void text(String name, String text) => _units(text);

  @override
  void optionalText(String name, String? text) => text == null ? _mix(0) : _units(text);

  @override
  void flag(String name, bool value) => _mix(value ? 1 : 0);

  @override
  void child(String name, Node? node) => node == null ? _mix(0) : this.node(node);

  @override
  void list(String name, List<Node?> nodes) {
    _mix(nodes.length);
    for (final node in nodes) {
      child(name, node);
    }
  }

  @override
  void value(LiteralValue value) {
    switch (value) {
      case NullValue():
        _mix(0);
      case BoolValue(:final value):
        _mix(1);
        flag('value', value);
      case NumberValue(:final value):
        _mix(2);
        _number(value);
      case StringValue(:final value):
        _mix(3);
        _units(value);
      case BigIntValue(:final value):
        _mix(4);
        _units(value.toString());
      case RegExpValue(:final pattern, :final flags, :final isValid):
        _mix(5);
        _units(pattern);
        _units(flags);
        flag('value', isValid);
    }
  }

  /// Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be.
  void _number(double value) {
    if (value == double.infinity) {
      _mix(-1);
      return;
    }
    var scaled = value;
    var scale = 0;
    while (scaled >= _two53) {
      scaled /= _two32;
      scale++;
    }
    while (scaled != 0 && scaled < 1) {
      scaled *= _two32;
      scale--;
    }
    final whole = scaled.floorToDouble();
    _mix(scale);
    _mix((whole / _two32).floor());
    _mix((whole % _two32).toInt());
    if (scaled != whole) {
      final high = (scaled - whole) * _two32;
      _mix(high.floor());
      _mix(((high - high.floorToDouble()) * _two32).toInt());
    }
  }
}
