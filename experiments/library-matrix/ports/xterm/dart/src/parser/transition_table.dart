/// The transition table, after <https://vt100.net/emu/dec_ansi_parser>.
library;

import 'dart:typed_data';

enum ParserState {
  ground,
  escape,
  escapeIntermediate,
  csiEntry,
  csiParam,
  csiIntermediate,
  csiIgnore,
  sosPmApcString,
  oscString,
  dcsEntry,
  dcsParam,
  dcsIgnore,
  dcsIntermediate,
  dcsPassthrough,
}

enum ParserAction {
  ignore,
  error,
  print,
  execute,
  oscStart,
  oscPut,
  oscEnd,
  csiDispatch,
  param,
  collect,
  escDispatch,
  clear,
  dcsHook,
  dcsPut,
  dcsUnhook,
}

/// Stands for every printable character outside of ASCII.
const nonAsciiPrintable = 0xa0;

/// One byte per state and character: the action in the upper four bits, the next state below.
class TransitionTable {
  TransitionTable._(int length, ParserAction action, ParserState next)
    : _table = Uint8List(length)..fillRange(0, length, action.index << 4 | next.index);

  final Uint8List _table;

  void _add(int code, ParserState state, ParserAction action, ParserState next) =>
      _table[state.index << 8 | code] = action.index << 4 | next.index;

  void _addMany(Iterable<int> codes, ParserState state, ParserAction action, ParserState next) {
    for (final code in codes) {
      _add(code, state, action, next);
    }
  }

  int lookup(ParserState state, int code) =>
      _table[state.index << 8 | (code < nonAsciiPrintable ? code : nonAsciiPrintable)];

  static ParserAction actionOf(int transition) => ParserAction.values[transition >> 4];
  static ParserState stateOf(int transition) => ParserState.values[transition & 15];
}

Iterable<int> _range(int start, int end) => Iterable.generate(end - start, (i) => start + i);

final vt500TransitionTable = _build();

TransitionTable _build() {
  final printables = _range(0x20, 0x7f);
  final digits = _range(0x30, 0x3c);
  const prefixes = [0x3c, 0x3d, 0x3e, 0x3f];
  final intermediates = _range(0x20, 0x30);
  final finals = _range(0x40, 0x7f);
  final executables = [..._range(0x00, 0x18), 0x19, ..._range(0x1c, 0x20)];

  final table = TransitionTable._(4095, .error, .ground);
  table._addMany(printables, .ground, .print, .ground);
  for (final state in ParserState.values) {
    table._addMany([0x18, 0x1a, 0x99, 0x9a], state, .execute, .ground);
    table._addMany(_range(0x80, 0x90), state, .execute, .ground);
    table._addMany(_range(0x90, 0x98), state, .execute, .ground);
    table._add(0x9c, state, .ignore, .ground);
    table._add(0x1b, state, .clear, .escape);
    table._add(0x9d, state, .oscStart, .oscString);
    table._addMany([0x98, 0x9e, 0x9f], state, .ignore, .sosPmApcString);
    table._add(0x9b, state, .clear, .csiEntry);
    table._add(0x90, state, .clear, .dcsEntry);
  }
  // Executables and DEL.
  table._addMany(executables, .ground, .execute, .ground);
  table._addMany(executables, .escape, .execute, .escape);
  table._add(0x7f, .escape, .ignore, .escape);
  table._addMany(executables, .oscString, .ignore, .oscString);
  table._addMany(executables, .csiEntry, .execute, .csiEntry);
  table._add(0x7f, .csiEntry, .ignore, .csiEntry);
  table._addMany(executables, .csiParam, .execute, .csiParam);
  table._add(0x7f, .csiParam, .ignore, .csiParam);
  table._addMany(executables, .csiIgnore, .execute, .csiIgnore);
  table._addMany(executables, .csiIntermediate, .execute, .csiIntermediate);
  table._add(0x7f, .csiIntermediate, .ignore, .csiIntermediate);
  table._addMany(executables, .escapeIntermediate, .execute, .escapeIntermediate);
  table._add(0x7f, .escapeIntermediate, .ignore, .escapeIntermediate);
  // OSC.
  table._add(0x5d, .escape, .oscStart, .oscString);
  table._addMany(printables, .oscString, .oscPut, .oscString);
  table._add(0x7f, .oscString, .oscPut, .oscString);
  table._addMany([0x9c, 0x1b, 0x18, 0x1a, 0x07], .oscString, .oscEnd, .ground);
  table._addMany(_range(0x1c, 0x20), .oscString, .ignore, .oscString);
  // SOS, PM and APC do nothing.
  table._addMany([0x58, 0x5e, 0x5f], .escape, .ignore, .sosPmApcString);
  table._addMany(printables, .sosPmApcString, .ignore, .sosPmApcString);
  table._addMany(executables, .sosPmApcString, .ignore, .sosPmApcString);
  table._add(0x9c, .sosPmApcString, .ignore, .ground);
  table._add(0x7f, .sosPmApcString, .ignore, .sosPmApcString);
  // CSI.
  table._add(0x5b, .escape, .clear, .csiEntry);
  table._addMany(finals, .csiEntry, .csiDispatch, .ground);
  table._addMany(digits, .csiEntry, .param, .csiParam);
  table._addMany(prefixes, .csiEntry, .collect, .csiParam);
  table._addMany(digits, .csiParam, .param, .csiParam);
  table._addMany(finals, .csiParam, .csiDispatch, .ground);
  table._addMany(prefixes, .csiParam, .ignore, .csiIgnore);
  table._addMany(_range(0x20, 0x40), .csiIgnore, .ignore, .csiIgnore);
  table._add(0x7f, .csiIgnore, .ignore, .csiIgnore);
  table._addMany(finals, .csiIgnore, .ignore, .ground);
  table._addMany(intermediates, .csiEntry, .collect, .csiIntermediate);
  table._addMany(intermediates, .csiIntermediate, .collect, .csiIntermediate);
  table._addMany(_range(0x30, 0x40), .csiIntermediate, .ignore, .csiIgnore);
  table._addMany(finals, .csiIntermediate, .csiDispatch, .ground);
  table._addMany(intermediates, .csiParam, .collect, .csiIntermediate);
  // ESC.
  table._addMany(intermediates, .escape, .collect, .escapeIntermediate);
  table._addMany(intermediates, .escapeIntermediate, .collect, .escapeIntermediate);
  table._addMany(_range(0x30, 0x7f), .escapeIntermediate, .escDispatch, .ground);
  table._addMany(_range(0x30, 0x50), .escape, .escDispatch, .ground);
  table._addMany(_range(0x51, 0x58), .escape, .escDispatch, .ground);
  table._addMany([0x59, 0x5a, 0x5c], .escape, .escDispatch, .ground);
  table._addMany(_range(0x60, 0x7f), .escape, .escDispatch, .ground);
  // DCS.
  table._add(0x50, .escape, .clear, .dcsEntry);
  table._addMany(executables, .dcsEntry, .ignore, .dcsEntry);
  table._add(0x7f, .dcsEntry, .ignore, .dcsEntry);
  table._addMany(_range(0x1c, 0x20), .dcsEntry, .ignore, .dcsEntry);
  table._addMany(intermediates, .dcsEntry, .collect, .dcsIntermediate);
  table._addMany(digits, .dcsEntry, .param, .dcsParam);
  table._addMany(prefixes, .dcsEntry, .collect, .dcsParam);
  table._addMany(executables, .dcsIgnore, .ignore, .dcsIgnore);
  table._addMany(_range(0x20, 0x80), .dcsIgnore, .ignore, .dcsIgnore);
  table._addMany(_range(0x1c, 0x20), .dcsIgnore, .ignore, .dcsIgnore);
  table._addMany(executables, .dcsParam, .ignore, .dcsParam);
  table._add(0x7f, .dcsParam, .ignore, .dcsParam);
  table._addMany(_range(0x1c, 0x20), .dcsParam, .ignore, .dcsParam);
  table._addMany(digits, .dcsParam, .param, .dcsParam);
  table._addMany(prefixes, .dcsParam, .ignore, .dcsIgnore);
  table._addMany(intermediates, .dcsParam, .collect, .dcsIntermediate);
  table._addMany(executables, .dcsIntermediate, .ignore, .dcsIntermediate);
  table._add(0x7f, .dcsIntermediate, .ignore, .dcsIntermediate);
  table._addMany(_range(0x1c, 0x20), .dcsIntermediate, .ignore, .dcsIntermediate);
  table._addMany(intermediates, .dcsIntermediate, .collect, .dcsIntermediate);
  table._addMany(_range(0x30, 0x40), .dcsIntermediate, .ignore, .dcsIgnore);
  table._addMany(finals, .dcsIntermediate, .dcsHook, .dcsPassthrough);
  table._addMany(finals, .dcsParam, .dcsHook, .dcsPassthrough);
  table._addMany(finals, .dcsEntry, .dcsHook, .dcsPassthrough);
  table._addMany(executables, .dcsPassthrough, .dcsPut, .dcsPassthrough);
  table._addMany(printables, .dcsPassthrough, .dcsPut, .dcsPassthrough);
  table._add(0x7f, .dcsPassthrough, .ignore, .dcsPassthrough);
  table._addMany([0x1b, 0x9c, 0x18, 0x1a], .dcsPassthrough, .dcsUnhook, .ground);
  // Printable characters outside of ASCII.
  table._add(nonAsciiPrintable, .ground, .print, .ground);
  table._add(nonAsciiPrintable, .oscString, .oscPut, .oscString);
  table._add(nonAsciiPrintable, .csiIgnore, .ignore, .csiIgnore);
  table._add(nonAsciiPrintable, .dcsIgnore, .ignore, .dcsIgnore);
  table._add(nonAsciiPrintable, .dcsPassthrough, .dcsPut, .dcsPassthrough);
  return table;
}
