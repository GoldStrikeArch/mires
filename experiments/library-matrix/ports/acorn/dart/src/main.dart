// acorn 8.19.2's `parse`. Entry of the Dart port: parses every source and walks its AST. dart2js
// cannot emit ES module exports, so main() publishes `run` on globalThis.__matrixExports, which the
// builder's facade reads once and deletes.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'digest.dart';
import 'parser.dart';
import 'tree.dart';

extension type Input._(JSObject _) implements JSObject {
  external JSArray<JSString> get sources;
  external String get sourceType;
  external int get ecmaVersion;
  external bool get locations;
  external bool get ranges;
  external bool get comments;
  external bool get detail;
}

JSObject _parseSource(String source, Input input) {
  final options = Options(
    ecmaVersion: input.ecmaVersion >= 2015 ? input.ecmaVersion - 2009 : input.ecmaVersion,
    inModule: input.sourceType == 'module',
    locations: input.locations,
    ranges: input.ranges,
    comments: input.comments,
  );
  try {
    final parser = Parser(options, source);
    final program = parser.parse();
    final digest = Digest()..node(program);
    parser.comments.forEach(digest.comment);
    final types = JSObject();
    for (final (type, count) in digest.types) {
      types[type.estree] = count.toJS;
    }
    final result = JSObject()
      ..['ok'] = true.toJS
      ..['nodes'] = digest.nodes.toJS
      ..['types'] = types
      ..['comments'] = parser.comments.length.toJS
      ..['hash'] = digest.hash.toJS;
    if (input.detail) {
      result['tree'] = nodeToJson(program);
      result['commentList'] = parser.comments.map(commentToJson).toList().toJS;
    }
    return result;
  } on SourceSyntaxError catch (error) {
    return JSObject()
      ..['ok'] = false.toJS
      ..['message'] = error.message.toJS
      ..['pos'] = error.pos.toJS
      ..['line'] = error.loc.line.toJS
      ..['column'] = error.loc.column.toJS
      ..['raisedAt'] = error.raisedAt.toJS;
  }
}

JSObject run(Input input) =>
    JSObject()..['files'] = [for (final source in input.sources.toDart) _parseSource(source.toDart, input)].toJS;

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
