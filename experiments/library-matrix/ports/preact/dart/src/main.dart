/// Preact's renderer and hooks in Dart, with the app and driver of libraries/preact.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'driver.dart';

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
