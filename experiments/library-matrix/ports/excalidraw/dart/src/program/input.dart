import 'dart:js_interop';

/// One input of the corpus.
extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get shapes;
  external int get steps;
  external double get spread;
  external double get marquee;
  external int get moves;
  external String get prefix;
  external JSArray<JSNumber> get weights;
  external bool get detail;
}
