// Zod 4.6.7's core parsing. `run` does what libraries/zod/program.mjs does. dart2js cannot emit ES module exports, so
// main() publishes `run` on globalThis.__matrixExports, which the builder's facade reads once and deletes.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'build.dart';
import 'digest.dart';
import 'report.dart';

extension type Input._(JSObject _) implements JSObject {
  external Description get schema;
  external JSObject? get defs;
  external JSArray<JSAny?> get values;
  external int? get repeat;
  external int? get salt;
  external bool? get detail;
}

JSObject run(Input input) {
  final schema = Builder(input.defs ?? JSObject()).build(input.schema);
  final detail = input.detail ?? false;
  final values = input.values;
  final results = JSArray<JSAny?>();
  var valid = 0;
  var invalid = 0;
  var issueCount = 0;
  var data = mix(-2128831035, input.salt ?? 0);
  var errors = data;
  final repeat = input.repeat ?? 1;
  for (var round = 0; round < repeat; round++) {
    for (var index = 0; index < values.length; index++) {
      final result = schema.safeParse(values[index]);
      if (result.issues.isEmpty) {
        valid++;
        data = mixValue(data, result.value);
        if (detail) results.add(success(result.value));
      } else {
        final issues = result.finish();
        invalid++;
        issueCount += issues.length;
        errors = mixIssues(errors, issues);
        if (detail) results.add(failure(issues));
      }
    }
  }
  final summary = JSObject()
    ..['valid'] = valid.toJS
    ..['invalid'] = invalid.toJS
    ..['issues'] = issueCount.toJS
    ..['data'] = data.toJS
    ..['errors'] = errors.toJS;
  if (detail) summary['results'] = results;
  return summary;
}

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
