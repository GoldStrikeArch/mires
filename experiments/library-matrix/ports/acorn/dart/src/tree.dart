// The ESTree JSON of the `detail` cases.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'ast.dart';
import 'parser.dart';
import 'walk.dart';

JSObject? nodeToJson(Node? node) {
  if (node == null) return null;
  final json = JSObject()..['type'] = node.type.estree.toJS;
  _span(json, node.start, node.end, node.loc, node.range);
  node.fields(_Tree(json));
  return json;
}

JSObject commentToJson(Comment comment) {
  final json = JSObject()..['type'] = (comment.isBlock ? 'Block' : 'Line').toJS;
  _span(json, comment.start, comment.end, comment.loc, comment.range);
  return json..['value'] = comment.text.toJS;
}

void _span(JSObject json, int start, int end, SourceLocation? loc, SourceRange? range) {
  json['start'] = start.toJS;
  json['end'] = end.toJS;
  if (loc != null) {
    json['loc'] = JSObject()
      ..['start'] = _position(loc.start)
      ..['end'] = _position(loc.end);
  }
  if (range != null) json['range'] = [range.start.toJS, range.end.toJS].toJS;
}

JSObject _position(Position position) => JSObject()
  ..['line'] = position.line.toJS
  ..['column'] = position.column.toJS;

class _Tree implements Sink {
  _Tree(this._json);

  final JSObject _json;

  @override
  void text(String name, String text) => _json[name] = text.toJS;

  @override
  void optionalText(String name, String? text) => _json[name] = text?.toJS;

  @override
  void flag(String name, bool value) => _json[name] = value.toJS;

  @override
  void child(String name, Node? node) => _json[name] = nodeToJson(node);

  @override
  void list(String name, List<Node?> nodes) => _json[name] = [for (final node in nodes) nodeToJson(node)].toJS;

  @override
  void value(LiteralValue value) {
    _json['value'] = switch (value) {
      NullValue() || BigIntValue() || RegExpValue(isValid: false) => null,
      BoolValue(:final value) => value.toJS,
      NumberValue(:final value) => value.toJS,
      StringValue(:final value) => value.toJS,
      RegExpValue() => JSObject(),
    };
    if (value is BigIntValue) _json['bigint'] = value.value.toString().toJS;
    if (value is RegExpValue) {
      _json['regex'] = JSObject()
        ..['pattern'] = value.pattern.toJS
        ..['flags'] = value.flags.toJS;
    }
  }
}
