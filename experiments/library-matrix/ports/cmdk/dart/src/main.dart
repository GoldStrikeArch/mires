/// The boundary: the input is a JS object, and a step's output is a JS array or a string.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'program.dart';
import 'react.dart';

extension type _Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get commands;
  external int get groups;
  external int get distinct;
  external int get disabled;
  external bool get blank;
  external bool get pinned;
  external String get filter;
  external bool get filtering;
  external bool get loop;
  external bool get vim;
  external bool get keyboardOnly;
  external bool get controlled;
  external bool get controlledSearch;
  external int get recall;
  external int get length;
  external int get steps;
  external JSArray<JSString> get script;
  external int get stride;
  external bool get detail;
}

JSArray<JSAny> _run(_Input input) {
  final output = runProgram(
    ProgramInput(
      seed: input.seed,
      salt: input.salt,
      commands: input.commands,
      groups: input.groups,
      distinct: input.distinct,
      disabled: input.disabled,
      blank: input.blank,
      pinned: input.pinned,
      filter: input.filter,
      filtering: input.filtering,
      loop: input.loop,
      vim: input.vim,
      keyboardOnly: input.keyboardOnly,
      controlled: input.controlled,
      controlledSearch: input.controlledSearch,
      recall: input.recall,
      length: input.length,
      steps: input.steps,
      script: [for (final op in input.script.toDart) op.toDart],
      stride: input.stride,
      detail: input.detail,
    ),
  );
  return [
    for (final step in output)
      switch (step) {
        Html(:final html) => html.toJS,
        Row() => [
          step.op.toJS,
          step.typed.toJS,
          step.items.toJS,
          step.footer.toJS,
          step.selected?.toJS,
          step.isActive.toJS,
          step.isEmpty.toJS,
          step.scrollTop.toJS,
          step.rendered.toJS,
          step.selects.toJS,
          step.changes.toJS,
          step.hash.toJS,
        ].toJS,
      },
  ].toJS;
}

void main() {
  loadReact();
  globalContext['__matrixExports'] = JSObject()..['run'] = _run.toJS;
}
