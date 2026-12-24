// Entry of the Dart port. The input is read in place through a dart:js_interop extension type.
// dart2js emits a classic script, so main() publishes `run` on globalThis.__matrixExports for the
// builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'program.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get rows;
  external int get pageSize;
  external int get repeat;
  external JSArray<JSString> get script;
  external bool get detail;
}

JSAny? _toJS(Object? value) => switch (value) {
      String text => text.toJS,
      num number => number.toJS,
      List<Object?> items => [for (final item in items) _toJS(item)].toJS,
      _ => null,
    };

JSAny? run(Input input) => _toJS(runProgram((
      seed: input.seed,
      salt: input.salt,
      rows: input.rows,
      pageSize: input.pageSize,
      repeat: input.repeat,
      script: [for (final op in input.script.toDart) op.toDart],
      detail: input.detail,
    )));

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
