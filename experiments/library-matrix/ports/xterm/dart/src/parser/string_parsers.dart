/// Handlers for the two kinds of sequences that carry a string: OSC and DCS.
library;

import 'dart:math';
import 'dart:typed_data';

import 'params.dart';

/// Handlers return whether they handled the sequence; if not, the one registered before is asked.
typedef OscHandler = bool Function(String data);
typedef DcsHandler = bool Function(String data, Params params);

/// Longer payloads are dropped.
const _payloadLimit = 10000000;

/// Collects the payload for one handler.
class _Payload<Handler extends Function> {
  _Payload(this.handler);

  final Handler handler;
  String _data = '';
  bool _hitLimit = false;

  void start() {
    _data = '';
    _hitLimit = false;
  }

  void put(Uint32List codepoints, int start, int end) {
    if (_hitLimit) return;
    _data += String.fromCharCodes(codepoints, start, end);
    if (_data.length > _payloadLimit) {
      _data = '';
      _hitLimit = true;
    }
  }

  /// Runs the handler if the string ended well.
  bool end(bool success, bool Function(Handler handler, String data) run) {
    final handled = !_hitLimit && success && run(handler, _data);
    start();
    return handled;
  }
}

extension<Handler extends Function> on List<_Payload<Handler>> {
  void start() {
    for (final payload in this) {
      payload.start();
    }
  }

  void put(Uint32List codepoints, int start, int end) {
    for (var i = length - 1; i >= 0; i--) {
      this[i].put(codepoints, start, end);
    }
  }

  /// Newest handler first; the ones after the first that handles the sequence are told it failed.
  void end(bool success, bool Function(Handler handler, String data) run) {
    for (var i = length - 1; i >= 0; i--) {
      if (this[i].end(success, run)) success = false;
    }
  }
}

enum _OscState { start, id, payload, abort }

/// `OSC id ; payload ST`.
class OscParser {
  final Map<int, List<_Payload<OscHandler>>> _handlers = {};
  var _state = _OscState.start;
  int _id = -1;

  void register(int id, OscHandler handler) => (_handlers[id] ??= []).add(_Payload(handler));

  List<_Payload<OscHandler>> get _active => _handlers[_id] ?? const [];

  void reset() {
    if (_state == _OscState.payload) _active.end(false, (_, _) => false);
    _id = -1;
    _state = _OscState.start;
  }

  void start() {
    reset();
    _state = _OscState.id;
  }

  void put(Uint32List codepoints, int start, int end) {
    if (_state == _OscState.abort) return;
    if (_state == _OscState.id) {
      while (start < end) {
        final code = codepoints[start++];
        if (code == 0x3b) {
          _state = _OscState.payload;
          _active.start();
          break;
        }
        if (code < 0x30 || 0x39 < code) {
          _state = _OscState.abort;
          return;
        }
        _id = max(_id, 0) * 10 + code - 48;
      }
    }
    if (_state == _OscState.payload && end > start) _active.put(codepoints, start, end);
  }

  void end(bool success) {
    if (_state == _OscState.start) return;
    if (_state != _OscState.abort) {
      if (_state == _OscState.id) _active.start();
      _active.end(success, (handler, data) => handler(data));
    }
    _id = -1;
    _state = _OscState.start;
  }
}

/// `DCS params intermediates final payload ST`.
class DcsParser {
  final Map<int, List<_Payload<DcsHandler>>> _handlers = {};
  List<_Payload<DcsHandler>> _active = const [];
  Params _params = Params();

  void register(int identifier, DcsHandler handler) => (_handlers[identifier] ??= []).add(_Payload(handler));

  void reset() {
    _active.end(false, (_, _) => false);
    _active = const [];
  }

  void hook(int identifier, Params params) {
    reset();
    _active = _handlers[identifier] ?? const [];
    if (_active.isEmpty) return;
    _params = params.clone();
    _active.start();
  }

  void put(Uint32List codepoints, int start, int end) => _active.put(codepoints, start, end);

  void unhook(bool success) {
    _active.end(success, (handler, data) => handler(data, _params));
    _active = const [];
  }
}
