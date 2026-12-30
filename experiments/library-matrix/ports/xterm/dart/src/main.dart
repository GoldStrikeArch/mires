// The xterm.js 6.0.0 terminal core in Dart, driven as libraries/xterm/program.mjs drives the npm
// package. dart2js cannot emit ES module exports, so main() publishes `run` on
// globalThis.__matrixExports, which the builder's facade reads once and deletes.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math';
import 'dart:typed_data';

import 'buffer/buffer.dart';
import 'program/fuzz.dart';
import 'program/generator.dart';
import 'program/session.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get cols;
  external int get rows;
  external int get scrollback;
  external bool get reflowCursorLine;
  external String get encoding;
  external JSArray<JSString> get writes;
  external int get split;
  external int get repeat;
  external JSArray<JSArray<JSNumber>> get sizes;
  external int get salt;
  external JSArray<JSString> get schedule;
  external int get bytes;
  external int get chunk;
  external int get resizeEvery;
  external bool get detail;
}

/// Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input).
void _script(Session session, Input input) {
  final writes = [for (final text in input.writes.toDart) text.toDart];
  final sizes = [
    for (final size in input.sizes.toDart)
      if (size.toDart case [final cols, final rows]) (cols.toDartInt, rows.toDartInt),
  ];
  for (var round = 0; round < input.repeat; round++) {
    for (final text in writes) {
      final size = input.split > 0 ? input.split : max(text.length, 1);
      for (var start = 0; start < text.length; start += size) {
        final part = text.substring(start, min(start + size, text.length));
        if (input.encoding == 'utf16') {
          session.writeText(part);
        } else {
          session.writeBytes(Uint8List.fromList(part.codeUnits));
        }
      }
    }
    for (final (cols, rows) in sizes) {
      session.resize(cols, rows);
    }
  }
}

/// Generated writes: operations in the order of `schedule` until `bytes` are produced, cut into
/// chunks of random size that ignore sequence and character boundaries. Resizes fall between
/// chunks, wherever the output happens to be cut.
void _generate(Session session, Input input) {
  final schedule = [for (final operation in input.schedule.toDart) operation.toDart];
  if (schedule.isEmpty) return;
  final Input(:bytes, :chunk, :resizeEvery) = input;
  final service = session.terminal.input.service;
  final generator = Generator(input.salt);
  final Generator(:out, :random) = generator;
  var produced = 0;
  var size = 1 + random.below(chunk);
  for (var step = 0; produced < bytes; step++) {
    final before = out.length;
    switch (schedule[step % schedule.length]) {
      case 'log':
        generator.log();
      case 'frame':
        generator.frame(service.cols, service.rows);
      case 'unicode':
        generator.unicode();
      case 'long':
        generator.long();
      case 'fuzz':
        generator.fuzz(service.cols, service.rows);
    }
    produced += out.length - before;
    var start = 0;
    while (out.length - start >= size) {
      session.writeBytes(out.slice(start, start + size));
      start += size;
      size = 1 + random.below(chunk);
    }
    out.drop(start);
    if (resizeEvery > 0 && step % resizeEvery == resizeEvery - 1) {
      // Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
      session.resize(
        4 + 4 * ((input.cols >> 3) + random.below(input.cols >> 2)),
        max(input.rows >> 1, 1) + random.below(input.rows + 1),
      );
    }
  }
  if (out.length > 0) session.writeBytes(out.slice(0, out.length));
}

JSArray<JSNumber> _pair(int first, int second) => [first.toJS, second.toJS].toJS;

JSArray<JSString> _strings(Iterable<String> strings) => [for (final string in strings) string.toJS].toJS;

JSObject _result(Session session) {
  final terminal = session.terminal.input;
  final buffers = terminal.service.buffers;
  final active = buffers.active;
  final result = JSObject()
    ..['writes'] = session.writes.toJS
    ..['bytes'] = session.bytes.toJS
    ..['resizes'] = session.resizes.toJS
    ..['cols'] = terminal.service.cols.toJS
    ..['rows'] = terminal.service.rows.toJS
    ..['screen'] = (buffers.isAlternate ? 'alt' : 'normal').toJS
    ..['cursor'] = _pair(active.x, active.y)
    ..['base'] = active.ybase.toJS
    ..['lines'] = _pair(buffers.normal.lines.length, buffers.alternate.lines.length)
    ..['title'] = terminal.windowTitle.toJS
    ..['links'] = terminal.links.links.length.toJS
    ..['replies'] = session.replyCount.toJS
    ..['hash'] = session.hash.toJS;
  if (!session.detail) return result;
  final modes = terminal.modes;
  return result
    ..['icon'] = terminal.iconName.toJS
    ..['answers'] = _strings(session.replies)
    ..['modes'] = (JSObject()
      ..['insert'] = modes.insert.toJS
      ..['convertEol'] = terminal.convertEol.toJS
      ..['applicationCursor'] = modes.applicationCursorKeys.toJS
      ..['applicationKeypad'] = modes.applicationKeypad.toJS
      ..['bracketedPaste'] = modes.bracketedPaste.toJS
      ..['origin'] = modes.origin.toJS
      ..['reverseWraparound'] = modes.reverseWraparound.toJS
      ..['sendFocus'] = modes.sendFocus.toJS
      ..['synchronizedOutput'] = modes.synchronizedOutput.toJS
      ..['wraparound'] = modes.wraparound.toJS
      ..['cursorHidden'] = terminal.cursorHidden.toJS
      ..['cursorBlink'] = terminal.cursorBlink.toJS
      ..['cursorShape'] = (modes.cursorShape?.name ?? 'default').toJS
      ..['cursorShapeBlink'] = modes.cursorShapeBlink.toJS
      ..['mouse'] = terminal.mouseProtocol.label.toJS
      ..['mouseEncoding'] = terminal.mouseEncoding.label.toJS)
    ..['text'] = _strings([for (var y = 0; y < active.lines.length; y++) active.lines[y]!.trimmedText()]);
}

JSObject run(Input input) {
  final options = BufferOptions(scrollback: input.scrollback, reflowCursorLine: input.reflowCursorLine);
  final session = Session(options, input.cols, input.rows, detail: input.detail);
  _script(session, input);
  _generate(session, input);
  session.finish();
  return _result(session);
}

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
