// Entry of the Dart port. The input is read in place through a dart:js_interop extension type.
// dart2js emits a classic script, so main() publishes `run` on globalThis.__matrixExports for the
// builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'program.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external String get keyStyle;
  external int get stride;
  external int get keys;
  external int get mapOps;
  external int get listOps;
  external int get keep;
  external bool get detail;
}

JSArray<JSArray<JSNumber>> run(Input input) {
  final rows = runProgram((
    seed: input.seed,
    salt: input.salt,
    keyStyle: input.keyStyle,
    stride: input.stride,
    keys: input.keys,
    mapOps: input.mapOps,
    listOps: input.listOps,
    keep: input.keep,
    detail: input.detail,
  ));
  return [for (final row in rows) [for (final number in row) number.toJS].toJS].toJS;
}

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
